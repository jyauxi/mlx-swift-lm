// Copyright © 2026 Apple Inc.

// Unlimited-OCR-2's DASH sparse attention and page2d RoPE: a port of mlx-vlm 0.8.0
// `unlimited_ocr/dash.py` (authors: `configure_dash_inference`, pack `modeling_deepseekv2.py`).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

private let scoreNeg: Float = -1.0e9
private let activationClamp: Float = 1.0e4
private let entmaxNeg: Float = -1.0e4
private let blockCapacityStep = 64

// MARK: - Configuration

/// The `sparse_attention_config` of an Unlimited-OCR-2 pack.
public struct DashConfiguration: Decodable, Sendable {
    let trainingStage: String?
    let useSparseAttention: Bool?
    let indexDim: Int?
    let attentionFreq: [Int]?
    let scalingFactor: Float?
    let priorFloor: Float?
    let scalePerLayer: [Float]?
    let floorPerLayer: [Float]?
    let mainRopeMode: String?
    let stage0: String?
    let blockSize: Int?
    let localBlock: Int?
    let topkBlocks: Int?
    let sigma: Float?
    let imageOnly: Bool?
    let imageTokenId: Int?
    let pageTokenId: Int?
    let perPageImageTokens: Int?
    let ropeTokTheta: Float?
    let ropePageTheta: Float?
    let ropePagePairs: Int?
    let ropeTokFreqMode: String?
    let ropePageMod: Int?

    enum CodingKeys: String, CodingKey {
        case trainingStage = "training_stage"
        case useSparseAttention = "use_sparse_attention"
        case indexDim = "sparse_index_dim"
        case attentionFreq = "sparse_attention_freq"
        case scalingFactor = "dash_scaling_factor"
        case priorFloor = "dash_prior_floor"
        case scalePerLayer = "dash_scale_per_layer"
        case floorPerLayer = "dash_floor_per_layer"
        case mainRopeMode = "sparse_main_rope_mode"
        case stage0 = "dash_stage0"
        case blockSize = "sparse_block_size"
        case localBlock = "sparse_local_block"
        case topkBlocks = "dash_topk_blocks"
        case sigma = "dash_sigma"
        case imageOnly = "dash_image_only"
        case imageTokenId = "image_token_id"
        case pageTokenId = "page_token_id"
        case perPageImageTokens = "per_page_image_tokens"
        case ropeTokTheta = "sparse_rope_tok_theta"
        case ropePageTheta = "sparse_rope_page_theta"
        case ropePagePairs = "sparse_rope_page_pairs"
        case ropeTokFreqMode = "sparse_main_rope_tok_freq_mode"
        case ropePageMod = "sparse_rope_page_mod"
    }

    /// `is_dash_config`: the DASH inference path applies only to `training_stage: dash` with
    /// `use_sparse_attention` on; any other sparse config runs as Unlimited-OCR.
    public var isDash: Bool { trainingStage == "dash" && useSparseAttention == true }
}

/// Inference knobs, `DashParams.from_config`.
struct DashParams: Sendable {
    let blockSize: Int
    let localBlocks: Int
    let indexDim: Int
    let topk: Int
    let topm = 16
    let sigma: Float
    let imageOnly: Bool
    let imageTokenId: Int
    let pageTokenId: Int?
    let perPageImageTokens: Int
    let page2d: Bool
    let ropeTokTheta: Float
    let ropePageTheta: Float
    let ropePagePairs: Int
    let ropeTokFreqMode: String
    let ropePageMod: Int
    let idxScale: [Float]
    let floor: [Float]

    var localWindow: Int { localBlocks * blockSize }

    init(_ c: DashConfiguration, numLayers: Int, headDim: Int) throws {
        let blockSize = c.blockSize ?? 128
        guard blockSize >= 1 else {
            throw VLMError.processing("Unlimited-OCR-2: sparse_block_size must be at least 1")
        }
        let page2d = (c.mainRopeMode ?? "1d").lowercased() == "page2d"
        let ropePagePairs = c.ropePagePairs ?? (page2d ? 8 : 0)
        let maxPagePairs = headDim / 2
        guard ropePagePairs >= 0, ropePagePairs <= maxPagePairs else {
            throw VLMError.processing(
                "Unlimited-OCR-2: sparse_rope_page_pairs must be between 0 and \(maxPagePairs)")
        }
        let indexDim = c.indexDim ?? headDim
        let freq = c.attentionFreq ?? Array(repeating: 1, count: numLayers)
        func perLayer(_ values: [Float]?, _ slot: Int, _ fallback: Float) -> Float {
            if let values, slot >= 0, slot < values.count { return values[slot] }
            return fallback
        }
        var scales = [Float]()
        var floors = [Float]()
        for layer in 0 ..< numLayers {
            // Per-layer arrays are indexed by the sparse-layer ordinal.
            let slot = freq.prefix(layer).count { $0 != 0 }
            let scale = perLayer(c.scalePerLayer, slot, c.scalingFactor ?? 2.0)
            floors.append(perLayer(c.floorPerLayer, slot, c.priorFloor ?? 1e-2))
            scales.append(Float(Double(scale) / Double(indexDim).squareRoot()))
        }
        let stage0 = (c.stage0 ?? "indexer").lowercased()
        guard stage0 == "head_cls" else {
            throw VLMError.processing(
                "Unlimited-OCR-2: dash_stage0=\(stage0) is not supported (only head_cls is)")
        }
        self.blockSize = blockSize
        self.localBlocks = max(1, c.localBlock ?? 1)
        self.indexDim = indexDim
        self.topk = (c.topkBlocks ?? 0) == 0 ? 12 : c.topkBlocks!
        self.sigma = c.sigma ?? 1.0
        self.imageOnly = c.imageOnly ?? true
        self.imageTokenId = c.imageTokenId ?? 128_815
        self.pageTokenId = c.pageTokenId
        self.perPageImageTokens = c.perPageImageTokens ?? 273
        self.page2d = page2d
        self.ropeTokTheta = c.ropeTokTheta ?? 10_000
        self.ropePageTheta = c.ropePageTheta ?? 256
        self.ropePagePairs = ropePagePairs
        self.ropeTokFreqMode = (c.ropeTokFreqMode ?? "truncate").lowercased()
        self.ropePageMod = c.ropePageMod ?? 0
        self.idxScale = scales
        self.floor = floors
    }
}

func dashBlockCapacity(_ blocks: Int) -> Int {
    (blocks + blockCapacityStep - 1) / blockCapacityStep * blockCapacityStep
}

// MARK: - RoPE

/// The decoder's rotary embedding under DASH: page2d when the prompt carries page markers,
/// otherwise the 1-D (default or YaRN) one (`DashRope`).
struct DashRope {
    let params: DashParams
    let invTok: MLXArray?
    let invPage: MLXArray?
    let inv1d: MLXArray
    let scaling1d: Float

    init(params: DashParams, headDim: Int, text: DeepseekOCRConfiguration.TextConfiguration) {
        self.params = params
        if params.page2d {
            // `page2d_inv_freq`, computed in float32 on the host as numpy does.
            let half = headDim / 2
            let tokCount = half - params.ropePagePairs
            let tok = (0 ..< tokCount).map { i -> Float in
                let exponent =
                    params.ropeTokFreqMode == "truncate"
                    ? Float(i) * (2.0 / Float(headDim)) : Float(i) / Float(tokCount)
                return 1 / powf(params.ropeTokTheta, exponent)
            }
            let page = (0 ..< params.ropePagePairs).map { i -> Float in
                1 / powf(params.ropePageTheta, Float(i) / Float(params.ropePagePairs))
            }
            self.invTok = MLXArray(tok)
            self.invPage = MLXArray(page)
        } else {
            self.invTok = nil
            self.invPage = nil
        }
        (inv1d, scaling1d) = Self.yarnInvFreq(dim: headDim, text: text)
    }

    /// HF `LlamaRotaryEmbedding` inverse frequencies, default or YaRN (`yarn_inv_freq`).
    static func yarnInvFreq(dim: Int, text: DeepseekOCRConfiguration.TextConfiguration)
        -> (MLXArray, Float)
    {
        let base = text.ropeTheta
        let posFreqs = stride(from: 0, to: dim, by: 2).map { powf(base, Float($0) / Float(dim)) }
        let invExtra = posFreqs.map { 1 / $0 }
        guard let yarn = text.ropeScaling, yarn.isYarn else { return (MLXArray(invExtra), 1) }
        let factor = yarn.factor
        let original = Double(yarn.originalMaxPositionEmbeddings ?? text.maxPositionEmbeddings)
        let betaFast = yarn.betaFast ?? 32
        let betaSlow = yarn.betaSlow ?? 1
        let attentionFactor =
            yarn.attentionFactor ?? (factor > 1 ? 0.1 * log(factor) + 1 : 1)
        func correctionDim(_ rotations: Double) -> Double {
            Double(dim) * log(original / (rotations * 2 * Double.pi))
                / (2 * log(Double(base)))
        }
        let low = max(Foundation.floor(correctionDim(betaFast)), 0)
        var high = min(ceil(correctionDim(betaSlow)), Double(dim - 1))
        if low == high { high += 0.001 }
        let inv = (0 ..< dim / 2).map { i -> Float in
            let ramp = min(max((Float(i) - Float(low)) / Float(high - low), 0), 1)
            let extra = 1 - ramp
            let inter = 1 / (Float(factor) * posFreqs[i])
            return inter * (1 - extra) + invExtra[i] * extra
        }
        return (MLXArray(inv), Float(attentionFactor))
    }

    func page2d(tok: MLXArray, page: MLXArray, dtype: DType) -> (MLXArray, MLXArray) {
        var page = page
        if params.ropePageMod > 0 { page = page % params.ropePageMod }
        let angles = concatenated(
            [
                tok.asType(.float32)[0..., .newAxis] * invTok![.newAxis],
                page.asType(.float32)[0..., .newAxis] * invPage![.newAxis],
            ], axis: -1)
        return Self.cosSin(angles, dtype: dtype)
    }

    func linear(positions: MLXArray, dtype: DType) -> (MLXArray, MLXArray) {
        Self.cosSin(
            positions.asType(.float32)[0..., .newAxis] * inv1d[.newAxis], dtype: dtype,
            scaling: scaling1d)
    }

    /// `angles` `[L, half]` float32 → cos and sin `[1, 1, L, 2·half]` in `dtype`.
    static func cosSin(_ angles: MLXArray, dtype: DType, scaling: Float = 1)
        -> (MLXArray, MLXArray)
    {
        let emb = concatenated([angles, angles], axis: -1)
        var c = cos(emb)
        var s = sin(emb)
        if scaling != 1 {
            c = c * scaling
            s = s * scaling
        }
        return (c.asType(dtype)[.newAxis, .newAxis], s.asType(dtype)[.newAxis, .newAxis])
    }
}

func dashApplyRope(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
    let half = x.dim(-1) / 2
    let rotated = concatenated([-x[.ellipsis, half...], x[.ellipsis, ..<half]], axis: -1)
    return x * cos + rotated * sin
}

// MARK: - Prompt pages

/// Page bookkeeping derived from the prompt token ids, once per prompt (`PromptPages`).
final class DashPromptPages {
    let ids: [Int]
    let length: Int
    let pageAware: Bool
    let blockMax: [Int]
    let blockMin: [Int]
    let queryPages: [Int]
    let decodeBlockMin: MLXArray
    let decodeBlockMax: MLXArray
    let decodePromptPages: Int
    let markerCount: Int
    /// page2d coordinates: offset inside the page, and page index, per prompt position.
    let coords: (tok: [Int], page: [Int])?
    let pageCount: Int
    let prefillCounts: MLXArray?

    init(ids: [Int], params p: DashParams) {
        self.ids = ids
        let count = ids.count
        self.length = count
        let bs = p.blockSize
        let isImage = ids.map { $0 == p.imageTokenId }
        let pageId = p.pageTokenId ?? -1
        let isMarker = ids.map { $0 == pageId }
        var cum = [Int](repeating: 0, count: count)
        var running = [Int](repeating: 0, count: count)
        var markers = 0
        var images = 0
        for i in 0 ..< count {
            if isMarker[i] { markers += 1 }
            if isImage[i] { images += 1 }
            cum[i] = markers
            running[i] = images - 1
        }
        let lastImage = isImage.lastIndex(of: true) ?? -1
        let promptPages = lastImage >= 0 ? cum[lastImage] : 0
        let markerMode = promptPages > 0
        let perPage = max(1, p.perPageImageTokens)
        func floorDiv(_ a: Int, _ b: Int) -> Int { Int((Double(a) / Double(b)).rounded(.down)) }
        let inPrefill = (0 ..< count).map { $0 <= lastImage }

        // Prefill candidate pages: a query sees the image blocks of its own page.
        let imagePage = (0 ..< count).map { i -> Int in
            guard isImage[i] else { return -1 }
            return markerMode ? cum[i] - 1 : floorDiv(running[i], perPage)
        }
        let queryPages = (0 ..< count).map { i -> Int in
            let raw = cum[i] - 1
            let page = inPrefill[i] ? raw : raw - (markerMode ? promptPages : 0)
            return page < 0 ? -1 : page
        }
        self.queryPages = queryPages
        self.pageAware = isImage.contains(true) && queryPages.contains { $0 >= 0 }

        func blockRange(_ pages: [Int]) -> (min: [Int], max: [Int]) {
            let blocks = (count + bs - 1) / bs
            var mins = [Int]()
            var maxs = [Int]()
            for b in 0 ..< blocks {
                let slice = pages[(b * bs) ..< min(count, (b + 1) * bs)]
                let padded = Array(slice) + Array(repeating: -1, count: bs - slice.count)
                let hi = padded.max() ?? -1
                let lo = padded.filter { $0 >= 0 }.min() ?? (1 << 30)
                maxs.append(hi)
                mins.append(hi >= 0 ? lo : -1)
            }
            return (mins, maxs)
        }
        (blockMin, blockMax) = blockRange(imagePage)

        // Decode candidate state (pages of the response restart at 0).
        let decodePage = (0 ..< count).map { i -> Int in
            guard isImage[i] else { return -1 }
            return cum[i] > 0 ? cum[i] - 1 : floorDiv(running[i], perPage)
        }
        let decodeRange = blockRange(decodePage)
        self.decodeBlockMin = MLXArray(decodeRange.min.map(Int32.init))
        self.decodeBlockMax = MLXArray(decodeRange.max.map(Int32.init))
        self.decodePromptPages = lastImage >= 0 ? promptPages : 0
        self.markerCount = count > 0 ? cum[count - 1] : 0

        if p.page2d && isImage.contains(true) && isMarker.contains(true) && markerMode {
            let page = (0 ..< count).map { i in max(inPrefill[i] ? cum[i] : cum[i] - promptPages, 0)
            }
            let pageCount = (page.max() ?? 0) + 1
            var tok = [Int](repeating: 0, count: count)
            var counts = [Int](repeating: 0, count: pageCount)
            var prefillCounts = [Int](repeating: 0, count: pageCount)
            for i in 0 ..< count {
                tok[i] = counts[page[i]]
                counts[page[i]] += 1
                if inPrefill[i] { prefillCounts[page[i]] += 1 }
            }
            self.coords = (tok, page)
            self.pageCount = pageCount
            self.prefillCounts = MLXArray(prefillCounts.map(Int32.init))
        } else {
            self.coords = nil
            self.pageCount = 0
            self.prefillCounts = nil
        }
    }

    /// `[L, blocks]` same-page image blocks per prefill query; nil means unconstrained.
    func prefillCandidates(positions: Range<Int>, blocks: Int) -> MLXArray? {
        guard pageAware else { return nil }
        let known = min(blocks, blockMax.count)
        let qp = MLXArray(queryPages[positions].map(Int32.init))[0..., .newAxis]
        let lo = MLXArray(blockMin.prefix(known).map(Int32.init))[.newAxis]
        let hi = MLXArray(blockMax.prefix(known).map(Int32.init))[.newAxis]
        var same = (qp .>= 0) .&& (lo .>= 0) .&& (lo .<= qp) .&& (hi .>= qp)
        if known < blocks {
            same = concatenated(
                [same, zeros([positions.count, blocks - known], dtype: .bool)], axis: 1)
        }
        // A query with no same-page image block may route to any remote block.
        return same .|| logicalNot(same.any(axis: -1, keepDims: true))
    }
}

/// Prompt metadata and decode position shared by every layer's cache (`DashState`).
final class DashState: @unchecked Sendable {
    let params: DashParams
    var prompt: DashPromptPages?
    var page: MLXArray?
    var tok: MLXArray?
    var markers: MLXArray?
    /// Tokens decoded since the prompt, kept on the device until a new prompt needs them.
    var decoded = [MLXArray]()

    init(params: DashParams) { self.params = params }

    func start(promptIds: [Int]) {
        let prompt = DashPromptPages(ids: promptIds, params: params)
        self.prompt = prompt
        if let coords = prompt.coords {
            tok = MLXArray(Int32(coords.tok.last!))
            page = MLXArray(Int32(coords.page.last!))
        }
        markers = MLXArray(Int32(prompt.markerCount))
        decoded = []
    }

    /// The ids of every cached position: the prompt, then the decoded tokens.
    func cachedIds() -> [Int] {
        let tail = decoded.isEmpty ? [] : concatenated(decoded).asArray(Int32.self).map(Int.init)
        return (prompt?.ids ?? []) + tail
    }

    func copy() -> DashState {
        let copy = DashState(params: params)
        copy.prompt = prompt
        copy.page = page
        copy.tok = tok
        copy.markers = markers
        copy.decoded = decoded
        return copy
    }
}

// MARK: - Cache

/// The full KV cache plus the router's block summaries. Not trimmable: removing tokens would
/// leave summaries and page state for tokens that are gone (`dash.py` `is_trimmable`).
final class DashKVCache: BaseKVCache {
    let dashState: DashState
    private var storage = KVCacheSimple()
    /// Index keys of the block still being filled, `[n, d]` float32.
    private(set) var pending: MLXArray?
    private var summaries: MLXArray?
    private(set) var summaryCount = 0

    init(state: DashState) {
        self.dashState = state
        super.init()
    }

    public override func innerState() -> [MLXArray] {
        storage.innerState() + [pending, summaries].compactMap { $0 }
    }

    public override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let result = storage.update(keys: keys, values: values)
        offset = storage.offset
        return result
    }

    public override func currentKeyValues() -> (keys: MLXArray, values: MLXArray)? {
        storage.currentKeyValues()
    }

    /// A copy with its own page state; the router summaries are copied, not shared, since
    /// appending writes into them in place.
    public override func copy() -> any KVCache {
        let copy = DashKVCache(state: dashState.copy())
        copy.storage = storage.copy() as! KVCacheSimple
        copy.offset = offset
        copy.pending = pending
        copy.summaries = summaries.map { $0[.ellipsis] }
        copy.summaryCount = summaryCount
        return copy
    }

    /// Appends index keys `[L, d]` float32 and summarises each block they complete.
    func addIndexKeys(_ indexKeys: MLXArray, headCls: MLXArray) {
        let bs = dashState.params.blockSize
        let all = pending.map { concatenated([$0, indexKeys]) } ?? indexKeys
        let full = all.dim(0) / bs
        if full > 0 {
            let blocks = all[..<(full * bs)].reshaped(full, bs, -1)
            appendSummaries(summarizeBlocks(blocks, headCls: headCls))
        }
        pending = all.dim(0) > full * bs ? all[(full * bs)...] : nil
    }

    private func appendSummaries(_ s: MLXArray) {
        let need = summaryCount + s.dim(0)
        if summaries == nil || need > summaries!.dim(0) {
            var grown = zeros([dashBlockCapacity(need), s.dim(-1)], dtype: s.dtype)
            if let summaries, summaryCount > 0 {
                grown[..<summaryCount] = summaries[..<summaryCount]
            }
            summaries = grown
        }
        summaries![summaryCount ..< need] = s
        summaryCount = need
    }

    /// Summaries zero-padded to `capacity` rows, for decode routing.
    func summaryBuffer(capacity: Int, dim: Int) -> MLXArray {
        if summaries == nil || summaries!.dim(0) < capacity {
            var grown = zeros([capacity, dim], dtype: .float32)
            if let summaries, summaryCount > 0 {
                grown[..<summaryCount] = summaries[..<summaryCount]
            }
            summaries = grown
        }
        return summaries![..<capacity]
    }

    var blockSummaries: MLXArray? {
        summaryCount > 0 ? summaries![..<summaryCount] : nil
    }

    static func makeCaches(params: DashParams, layers: Int) -> [KVCache] {
        let state = DashState(params: params)
        return (0 ..< layers).map { _ in DashKVCache(state: state) }
    }
}

/// `head_cls` attention inside each block: one summary key per block (`_summarize_blocks`).
private func summarizeBlocks(_ blocks: MLXArray, headCls: MLXArray) -> MLXArray {
    let d = blocks.dim(-1)
    var weights = (blocks * headCls.asType(.float32)).sum(axis: -1) * (1 / Float(d).squareRoot())
    weights = clip(weights, min: -activationClamp, max: activationClamp)
    let w = softmax(weights, axis: -1, precise: true)
    return (w[.ellipsis, .newAxis] * blocks).sum(axis: 1)
}

// MARK: - Router

/// Gemma-style RMSNorm (scale `1 + weight`) with the router's float32 clamps.
final class DashRouterNorm: Module {
    let weight: MLXArray
    let eps: Float

    init(dimensions: Int, eps: Float) {
        self.weight = zeros([dimensions])
        self.eps = eps
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var x32 = nanToNum(x.asType(.float32), nan: 0, posInf: 0, negInf: 0)
        x32 = x32 * rsqrt(mean(x32 * x32, axis: -1, keepDims: true) + eps)
        x32 = clip(x32, min: -activationClamp, max: activationClamp)
        let out = clip(
            x32 * (1 + weight.asType(.float32)), min: -activationClamp, max: activationClamp)
        return out.asType(x.dtype)
    }
}

final class DashRouter: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: DashRouterNorm
    @ModuleInfo(key: "k_norm") var kNorm: DashRouterNorm
    @ParameterInfo(key: "head_cls") var headCls: MLXArray

    init(hiddenSize: Int, indexDim: Int, eps: Float) {
        self._qProj.wrappedValue = Linear(hiddenSize, indexDim, bias: false)
        self._kProj.wrappedValue = Linear(hiddenSize, indexDim, bias: false)
        self._qNorm.wrappedValue = DashRouterNorm(dimensions: indexDim, eps: eps)
        self._kNorm.wrappedValue = DashRouterNorm(dimensions: indexDim, eps: eps)
        self._headCls.wrappedValue = zeros([indexDim])
    }

    /// Index query and key `[L, d]` float32 for hidden states `[1, L, hidden]`.
    func indexQK(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> (MLXArray, MLXArray) {
        let hs = nanToNum(x, nan: 0, posInf: 0, negInf: 0)
        let q = dashApplyRope(qNorm(qProj(hs))[.newAxis], cos: cos, sin: sin)
        let k = dashApplyRope(kNorm(kProj(hs))[.newAxis], cos: cos, sin: sin)
        func finish(_ t: MLXArray) -> MLXArray {
            nanToNum(t[0, 0].asType(.float32), nan: 0, posInf: 0, negInf: 0)
        }
        return (finish(q), finish(k))
    }
}

/// 1.5-entmax over the last axis of rows already sorted in descending order.
func dashEntmax15(_ input: MLXArray) -> MLXArray {
    let x = (input - input[.ellipsis, ..<1]) / 2
    let m = x.dim(-1)
    let rho = MLXArray(1 ... m).asType(x.dtype)
    let meanX = cumsum(x, axis: -1) / rho
    let meanSq = cumsum(x * x, axis: -1) / rho
    let ss = rho * (meanSq - meanX * meanX)
    let delta = (1 - ss) / rho
    let tau = meanX - sqrt(maximum(delta, 0))
    let support = maximum((tau .<= x).asType(.int32).sum(axis: -1, keepDims: true), 1)
    let tauStar = takeAlong(tau, support - 1, axis: -1)
    return square(maximum(x - tauStar, 0))
}

/// `[L, blocks]` float32 remote block scores; `scoreNeg` marks a block that is not remote.
func dashBlockScores(
    indexQueries: MLXArray, summaries: MLXArray?, positions: MLXArray, blocks: Int,
    params p: DashParams
) -> MLXArray {
    let count = indexQueries.dim(0)
    guard let summaries else { return full([count, blocks], values: scoreNeg, type: Float.self) }
    let summaryCount = summaries.dim(0)
    var z =
        matmul(indexQueries, summaries.T) * (1 / Float(indexQueries.dim(-1)).squareRoot())
    z = clip(z, min: -activationClamp, max: activationClamp)
    let queryBlock = floorDivide(positions[0..., .newAxis], p.blockSize)
    let keep = MLXArray(0 ..< summaryCount)[.newAxis] .<= (queryBlock - p.localBlocks)
    z = which(keep, z, MLXArray(scoreNeg))
    if summaryCount < blocks {
        z = padded(
            z, widths: [.init((0, 0)), .init((0, blocks - summaryCount))],
            value: MLXArray(scoreNeg))
    }
    return z
}

/// `route_select`: the top-K remote blocks per query, their bias and validity, each `[L, K]`.
func dashRouteSelect(
    scores: MLXArray, candidates: MLXArray?, indexScale: Float, floor: Float, params p: DashParams
) -> (topIndices: MLXArray, bias: MLXArray, valid: MLXArray) {
    let blocks = scores.dim(-1)
    let remote = scores .> (scoreNeg * 0.5)
    var cand = remote
    if let candidates {
        cand = remote .&& candidates
        let hasCandidates = cand.any(axis: -1, keepDims: true)
        cand = which(hasCandidates, cand, remote)
    }
    let x = which(cand, scores * indexScale, MLXArray(entmaxNeg))
    let m = max(1, min(p.topm, blocks))
    let order = argSort(-x, axis: -1)[.ellipsis, ..<m]
    let prior = dashEntmax15(takeAlong(x, order, axis: -1))
    let k = max(1, min(p.topk, m))
    let top = order[.ellipsis, ..<k]
    let valid = takeAlong(cand, top, axis: -1)
    let logp = log(maximum(prior[.ellipsis, ..<k], floor))
    let count = maximum(valid.asType(.int32).sum(axis: -1, keepDims: true), 1)
    let mu = which(valid, logp, MLXArray(Float(0))).sum(axis: -1, keepDims: true) / count
    let bias = which(valid, (logp - mu) * (1 / p.sigma), MLXArray(Float(0)))
    return (top, bias, valid)
}

/// `_decode_select`: routing for one decode query, as the key indices to gather and their
/// additive mask, `[K · block + window]` each.
func dashDecodeSelect(
    indexQuery: MLXArray, summaries: MLXArray, candidates: MLXArray, position: MLXArray,
    indexScale: MLXArray, floor: MLXArray, params p: DashParams
) -> (indices: MLXArray, mask: MLXArray) {
    let bs = p.blockSize
    let window = p.localWindow
    let capacity = summaries.dim(0)
    var z = matmul(indexQuery, summaries.T) * (1 / Float(indexQuery.dim(-1)).squareRoot())
    z = clip(z, min: -activationClamp, max: activationClamp)
    let remote =
        MLXArray(0 ..< capacity)[.newAxis] .<= (floorDivide(position, bs) - p.localBlocks)
    var selected = remote .&& candidates
    selected = which(selected.any(axis: -1, keepDims: true), selected, remote)
    let x = which(selected, z * indexScale, MLXArray(entmaxNeg))
    let m = max(1, min(p.topm, capacity))
    let order = argSort(-x, axis: -1)[.ellipsis, ..<m]
    let prior = dashEntmax15(takeAlong(x, order, axis: -1))
    let k = max(1, min(p.topk, m))
    let top = order[0, ..<k]
    let valid = takeAlong(selected, order[.ellipsis, ..<k], axis: -1)[0]
    let logp = log(maximum(prior[0, ..<k], floor))
    let mu = which(valid, logp, MLXArray(Float(0))).sum() / maximum(valid.asType(.int32).sum(), 1)
    let bias = which(valid, (logp - mu) * (1 / p.sigma), MLXArray(Float(0)))

    let blockIndices = top[0..., .newAxis] * bs + MLXArray(0 ..< bs)[.newAxis]
    // A block token inside the local window is attended there, unbiased.
    let blockOK = valid[0..., .newAxis] .&& (blockIndices .<= (position - window))
    let blockMask = which(blockOK, bias[0..., .newAxis], MLXArray(-Float.infinity)).reshaped(-1)
    let localIndices = position - window + 1 + MLXArray(0 ..< window)
    let localMask = which(localIndices .>= 0, MLXArray(Float(0)), MLXArray(-Float.infinity))
    // Masked slots of a partial or invalid block still need an in-range index.
    let indices = concatenated([
        minimum(blockIndices.reshaped(-1), position), maximum(localIndices, 0),
    ])
    return (indices, concatenated([blockMask, localMask]))
}

// MARK: - Attention

/// Per-forward inputs shared by every layer (`DashContext`).
struct DashContext {
    let cos: MLXArray
    let sin: MLXArray
    let offset: Int
    let length: Int
    let decode: Bool
    /// Prefill `[L, blocks]`, decode `[1, capacity]`.
    let candidates: MLXArray?
    let position: MLXArray?
}

/// DASH attention: the decoder's q/k/v/o projections plus the block router.
final class DashAttention: TextAttention {
    @ModuleInfo(key: "dash_router") var router: DashRouter
    let params: DashParams
    let indexScale: Float
    let floor: Float

    init(
        _ config: DeepseekOCRConfiguration.TextConfiguration, layer: Int, params: DashParams
    ) {
        self.params = params
        self.indexScale = params.idxScale[layer]
        self.floor = params.floor[layer]
        self._router.wrappedValue = DashRouter(
            hiddenSize: config.hiddenSize, indexDim: params.indexDim, eps: config.rmsNormEps)
        super.init(config)
    }

    override func callAsFunction(
        _ x: MLXArray, context: DashContext?, mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        // TextModel always passes both under DASH; any other caller is a programming error.
        guard let context, let cache = cache as? DashKVCache else {
            fatalError("DashAttention needs TextModel's DASH context and a DashKVCache")
        }
        let (batch, length) = (x.dim(0), x.dim(1))
        precondition(batch == 1, "Unlimited-OCR-2 DASH attention supports batch size 1")
        var q = qProj(x).reshaped(batch, length, numHeads, -1).transposed(0, 2, 1, 3)
        var k = kProj(x).reshaped(batch, length, numKVHeads, -1).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(batch, length, numKVHeads, -1).transposed(0, 2, 1, 3)
        q = dashApplyRope(q, cos: context.cos, sin: context.sin)
        k = dashApplyRope(k, cos: context.cos, sin: context.sin)
        let (keys, values) = cache.update(keys: k, values: v)

        let (indexQuery, indexKey) = router.indexQK(x, cos: context.cos, sin: context.sin)
        cache.addIndexKeys(indexKey, headCls: router.headCls)
        let out: MLXArray
        if context.decode, let candidates = context.candidates, let position = context.position {
            let summaries = cache.summaryBuffer(
                capacity: candidates.dim(-1), dim: indexKey.dim(-1))
            let (indices, decodeMask) = dashDecodeSelect(
                indexQuery: indexQuery, summaries: summaries, candidates: candidates,
                position: position, indexScale: MLXArray(indexScale), floor: MLXArray(floor),
                params: params)
            out = MLXFast.scaledDotProductAttention(
                queries: q, keys: take(keys, indices, axis: 2),
                values: take(values, indices, axis: 2), scale: scale,
                mask: .array(decodeMask.asType(q.dtype)[.newAxis, .newAxis, .newAxis]))
        } else {
            let total = context.offset + length
            let blocks = (total + params.blockSize - 1) / params.blockSize
            let scores = dashBlockScores(
                indexQueries: indexQuery, summaries: cache.blockSummaries,
                positions: MLXArray(context.offset ..< total), blocks: blocks, params: params)
            var candidates = context.candidates
            if let c = candidates, c.dim(-1) != blocks { candidates = c[.ellipsis, ..<blocks] }
            let route = dashRouteSelect(
                scores: scores, candidates: candidates, indexScale: indexScale, floor: floor,
                params: params)
            out = prefill(
                q, keys: keys, values: values, route: route, offset: context.offset,
                blocks: blocks)
        }
        return oProj(out.transposed(0, 2, 1, 3).reshaped(batch, length, -1))
    }

    /// The selected blocks (with their bias) united with the local window, as an additive
    /// mask over 2048-query chunks (`_prefill`).
    private func prefill(
        _ q: MLXArray, keys: MLXArray, values: MLXArray,
        route: (topIndices: MLXArray, bias: MLXArray, valid: MLXArray), offset: Int,
        blocks: Int, chunk: Int = 2048
    ) -> MLXArray {
        let length = q.dim(2)
        let total = offset + length
        let keyPositions = MLXArray(0 ..< total)
        let keyBlocks = floorDivide(keyPositions, params.blockSize)
        let blockBias = putAlong(
            full([length, blocks], values: -Float.infinity, type: Float.self), route.topIndices,
            values: which(route.valid, route.bias, MLXArray(-Float.infinity)), axis: -1)
        var outs = [MLXArray]()
        for start in stride(from: 0, to: length, by: chunk) {
            let end = min(start + chunk, length)
            let queryPositions = MLXArray((offset + start) ..< (offset + end))[0..., .newAxis]
            let base = take(blockBias[start ..< end], keyBlocks, axis: 1)
            let causal = keyPositions[.newAxis] .<= queryPositions
            let local = causal .&& (keyPositions[.newAxis] .> (queryPositions - params.localWindow))
            let mask = which(
                local, MLXArray(Float(0)), which(causal, base, MLXArray(-Float.infinity)))
            outs.append(
                MLXFast.scaledDotProductAttention(
                    queries: q[0..., 0..., start ..< end], keys: keys, values: values,
                    scale: scale, mask: .array(mask.asType(q.dtype)[.newAxis, .newAxis])))
        }
        return outs.count == 1 ? outs[0] : concatenated(outs, axis: 2)
    }
}

// MARK: - Per-forward context

/// Builds each forward's `DashContext` from the shared state (`build_context`).
struct DashDecoder {
    let params: DashParams
    let rope: DashRope

    init(params: DashParams, text: DeepseekOCRConfiguration.TextConfiguration) {
        self.params = params
        self.rope = DashRope(
            params: params, headDim: text.hiddenSize / text.numAttentionHeads, text: text)
    }

    /// Starts a prompt before its first chunk, as mlx-vlm stashes the whole prompt's ids: the
    /// page bookkeeping covers the cached ids (an earlier turn), then `tokens`.
    func beginPrompt(cache: KVCache?, tokens: MLXArray) {
        guard let cache = cache as? DashKVCache else { return }
        begin(state: cache.dashState, offset: cache.offset, tokens: tokens)
    }

    private func begin(state: DashState, offset: Int, tokens: MLXArray) {
        let ids = tokens.reshaped(-1).asArray(Int32.self).map(Int.init)
        let all = offset == 0 ? ids : Array(state.cachedIds().prefix(offset)) + ids
        if offset == 0 || all != state.prompt?.ids { state.start(promptIds: all) }
    }

    func makeCaches(layers: Int) -> [KVCache] {
        DashKVCache.makeCaches(params: params, layers: layers)
    }

    /// - Parameters:
    ///   - tokens: this forward's token ids `[1, L]`; at offset 0, the whole prompt.
    ///   - prompt: whether this forward is (part of) a prompt rather than one decoded token.
    func context(
        cache: DashKVCache, tokens: MLXArray, length: Int, dtype: DType, prompt isPrompt: Bool
    )
        -> DashContext
    {
        let state = cache.dashState
        let offset = cache.offset
        if state.prompt == nil || (isPrompt && offset + length > state.prompt!.length) {
            // A prompt forward that `beginPrompt` did not announce (a direct call).
            begin(state: state, offset: offset, tokens: tokens)
        }
        let prompt = state.prompt!
        let p = params
        let total = offset + length
        let blocks = (total + p.blockSize - 1) / p.blockSize

        if total <= prompt.length {
            let positions = offset ..< total
            let (c, s): (MLXArray, MLXArray)
            if let coords = prompt.coords {
                (c, s) = rope.page2d(
                    tok: MLXArray(positions.map { Int32(coords.tok[$0]) }),
                    page: MLXArray(positions.map { Int32(coords.page[$0]) }), dtype: dtype)
            } else {
                (c, s) = rope.linear(positions: MLXArray(positions.map(Int32.init)), dtype: dtype)
            }
            return DashContext(
                cos: c, sin: s, offset: offset, length: length, decode: false,
                candidates: prompt.prefillCandidates(positions: positions, blocks: blocks),
                position: nil)
        }

        precondition(length == 1, "Unlimited-OCR-2 decodes one token at a time")
        let token = tokens.reshaped(-1)[-1].asType(.int32)
        state.decoded.append(token.reshaped(1))
        let isPage = token .== Int32(p.pageTokenId ?? -1)
        state.markers = state.markers! + isPage.asType(.int32)
        let (c, s): (MLXArray, MLXArray)
        if prompt.coords != nil, let page = state.page, let tok = state.tok,
            let prefillCounts = prompt.prefillCounts
        {
            let newPage = which(isPage, minimum(page + 1, Int32(prompt.pageCount - 1)), page)
            let newTok = which(isPage, take(prefillCounts, newPage), tok + 1)
            state.page = newPage
            state.tok = newTok
            (c, s) = rope.page2d(tok: newTok.reshaped(1), page: newPage.reshaped(1), dtype: dtype)
        } else {
            (c, s) = rope.linear(positions: MLXArray([Int32(offset)]), dtype: dtype)
        }

        let capacity = dashBlockCapacity(blocks)
        let candidates: MLXArray
        if p.imageOnly {
            var qp = state.markers! - 1 - Int32(prompt.decodePromptPages)
            qp = which(qp .>= 0, qp, MLXArray(Int32(-1)))
            let lo = prompt.decodeBlockMin
            let hi = prompt.decodeBlockMax
            let same = (lo .>= 0) .&& (lo .<= qp) .&& (hi .>= qp) .&& (qp .>= 0)
            let openRow = (qp .< 0) .|| logicalNot(same.any())
            let known = min(capacity, same.dim(0))
            var allow = same[..<known]
            if known < capacity {
                allow = concatenated([allow, zeros([capacity - known], dtype: .bool)])
            }
            candidates = (allow .|| openRow)[.newAxis]
        } else {
            candidates = ones([1, capacity], dtype: .bool)
        }
        return DashContext(
            cos: c, sin: s, offset: offset, length: 1, decode: true, candidates: candidates,
            position: MLXArray(Int32(offset)))
    }
}
