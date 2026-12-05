// Copyright © 2026 Apple Inc.

// DeepSeek-OCR-2: a port of mlx-vlm 0.8.0 `deepseekocr_2/` (authors: `deepencoderv2.py`,
// `modeling_deepseekocr2.py`), reusing DeepSeek-OCR's SAM, decoder and processor.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configuration

public struct DeepseekOCR2Configuration: Decodable, Sendable {

    /// The Qwen2 decoder-as-encoder. mlx-vlm reads only `dim` from the pack
    /// (`vision_config.width["qwen2-0-5b"].dim`) and fixes the rest (`config.py`).
    public struct EncoderConfiguration: Sendable {
        public let dim: Int
        public let layers: Int
        public let heads: Int
        public let kvHeads: Int
        public let intermediateSize: Int
        public let rmsNormEps: Float
        public let ropeTheta: Float

        public init(
            dim: Int = 896, layers: Int = 24, heads: Int = 14, kvHeads: Int = 2,
            intermediateSize: Int = 4864, rmsNormEps: Float = 1e-6, ropeTheta: Float = 1_000_000
        ) {
            self.dim = dim
            self.layers = layers
            self.heads = heads
            self.kvHeads = kvHeads
            self.intermediateSize = intermediateSize
            self.rmsNormEps = rmsNormEps
            self.ropeTheta = ropeTheta
        }
    }

    public struct ProjectorConfiguration: Decodable, Sendable {
        public let projectorType: String
        public let inputDim: Int
        public let nEmbed: Int

        enum CodingKeys: String, CodingKey {
            case projectorType = "projector_type"
            case inputDim = "input_dim"
            case nEmbed = "n_embed"
        }

        public init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            self.projectorType =
                try container.decodeIfPresent(String.self, forKey: .projectorType) ?? "linear"
            self.inputDim = try container.decodeIfPresent(Int.self, forKey: .inputDim) ?? 896
            self.nEmbed = try container.decodeIfPresent(Int.self, forKey: .nEmbed) ?? 1280
        }
    }

    /// SAM ViT-B; the pack nests its dims under `width.sam_vit_b`, so the flat keys miss and
    /// the defaults (mlx-vlm's hard-coded `SAMViTConfig`) apply, as for DeepSeek-OCR.
    public let visionConfiguration: DeepseekOCRConfiguration.VisionConfiguration
    public let encoderConfiguration: EncoderConfiguration
    public let projectorConfiguration: ProjectorConfiguration
    public let textConfiguration: DeepseekOCRConfiguration.TextConfiguration
    public let baseConfiguration: DeepseekOCRConfiguration.BaseConfiguration
    public let tileTag: String

    enum CodingKeys: String, CodingKey {
        case visionConfiguration = "vision_config"
        case projectorConfiguration = "projector_config"
        case textConfiguration = "text_config"
        case languageConfiguration = "language_config"
        case tileTag = "tile_tag"
    }

    private struct VisionWidth: Decodable {
        struct Qwen2: Decodable { let dim: Int? }
        struct Width: Decodable {
            let qwen2: Qwen2?
            enum CodingKeys: String, CodingKey { case qwen2 = "qwen2-0-5b" }
        }
        let width: Width?
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.visionConfiguration = try container.decode(
            DeepseekOCRConfiguration.VisionConfiguration.self, forKey: .visionConfiguration)
        let width = try container.decode(VisionWidth.self, forKey: .visionConfiguration)
        self.encoderConfiguration = EncoderConfiguration(dim: width.width?.qwen2?.dim ?? 896)
        self.projectorConfiguration = try container.decode(
            ProjectorConfiguration.self, forKey: .projectorConfiguration)
        if let text = try container.decodeIfPresent(
            DeepseekOCRConfiguration.TextConfiguration.self, forKey: .textConfiguration)
        {
            self.textConfiguration = text
        } else {
            self.textConfiguration = try container.decode(
                DeepseekOCRConfiguration.TextConfiguration.self, forKey: .languageConfiguration)
        }
        self.baseConfiguration = try DeepseekOCRConfiguration.BaseConfiguration(from: decoder)
        self.tileTag = try container.decodeIfPresent(String.self, forKey: .tileTag) ?? "2D"

        // mlx-vlm raises for both (`MlpProjector`, `Model.__init__`).
        guard projectorConfiguration.projectorType == "linear" else {
            throw DecodingError.dataCorruptedError(
                forKey: .projectorConfiguration, in: container,
                debugDescription:
                    "DeepSeek-OCR-2: unknown projector type \(projectorConfiguration.projectorType)"
            )
        }
        guard tileTag == "2D" else {
            throw DecodingError.dataCorruptedError(
                forKey: .tileTag, in: container,
                debugDescription:
                    "DeepSeek-OCR-2: only the 2D tile tag is supported, got \(tileTag)"
            )
        }
    }
}

// MARK: - Vision encoder

private enum OCR2Encoder {

    /// Qwen2 RMSNorm as mlx-vlm writes it: normalise in float32, round to the input dtype,
    /// then scale.
    final class RMSNorm: Module {
        let weight: MLXArray
        let eps: Float

        init(dimensions: Int, eps: Float) {
            self.weight = ones([dimensions])
            self.eps = eps
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let x32 = x.asType(.float32)
            let variance = mean(x32 * x32, axis: -1, keepDims: true)
            return weight * (x32 * rsqrt(variance + eps)).asType(x.dtype)
        }
    }

    /// `rotate_half` RoPE with cos and sin computed in float32, as in `Qwen2RotaryEmbedding`.
    static func rotary(positions: Int, headDim: Int, base: Float)
        -> (MLXArray, MLXArray)
    {
        let exponents =
            MLXArray(stride(from: 0, to: headDim, by: 2).map(Float.init)) / Float(headDim)
        let invFreq = 1.0 / pow(MLXArray(base), exponents)
        let freqs =
            MLXArray(0 ..< positions).asType(.float32)[0..., .newAxis] * invFreq[.newAxis, 0...]
        let emb = concatenated([freqs, freqs], axis: -1)
        return (cos(emb), sin(emb))
    }

    static func rotateHalf(_ x: MLXArray) -> MLXArray {
        let half = x.dim(-1) / 2
        return concatenated([-x[.ellipsis, half...], x[.ellipsis, ..<half]], axis: -1)
    }

    final class Attention: Module {
        let heads: Int
        let kvHeads: Int
        let headDim: Int
        let scale: Float

        @ModuleInfo(key: "q_proj") var qProj: Linear
        @ModuleInfo(key: "k_proj") var kProj: Linear
        @ModuleInfo(key: "v_proj") var vProj: Linear
        @ModuleInfo(key: "o_proj") var oProj: Linear

        init(_ config: DeepseekOCR2Configuration.EncoderConfiguration) {
            self.heads = config.heads
            self.kvHeads = config.kvHeads
            self.headDim = config.dim / config.heads
            self.scale = pow(Float(headDim), -0.5)
            self._qProj.wrappedValue = Linear(config.dim, heads * headDim, bias: true)
            self._kProj.wrappedValue = Linear(config.dim, kvHeads * headDim, bias: true)
            self._vProj.wrappedValue = Linear(config.dim, kvHeads * headDim, bias: true)
            self._oProj.wrappedValue = Linear(heads * headDim, config.dim, bias: false)
        }

        func callAsFunction(_ x: MLXArray, mask: MLXArray, cos: MLXArray, sin: MLXArray)
            -> MLXArray
        {
            let (batch, length) = (x.dim(0), x.dim(1))
            var q = qProj(x).reshaped(batch, length, heads, headDim).transposed(0, 2, 1, 3)
            var k = kProj(x).reshaped(batch, length, kvHeads, headDim).transposed(0, 2, 1, 3)
            var v = vProj(x).reshaped(batch, length, kvHeads, headDim).transposed(0, 2, 1, 3)

            q = q * cos + OCR2Encoder.rotateHalf(q) * sin
            k = k * cos + OCR2Encoder.rotateHalf(k) * sin

            // mlx-vlm repeats the KV heads before attention rather than relying on SDPA's GQA.
            if heads > kvHeads {
                k = repeated(k, count: heads / kvHeads, axis: 1)
                v = repeated(v, count: heads / kvHeads, axis: 1)
            }

            let out = MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: v, scale: scale, mask: .array(mask))
            return oProj(out.transposed(0, 2, 1, 3).reshaped(batch, length, -1))
        }
    }

    final class MLP: Module, UnaryLayer {
        @ModuleInfo(key: "gate_proj") var gate: Linear
        @ModuleInfo(key: "up_proj") var up: Linear
        @ModuleInfo(key: "down_proj") var down: Linear

        init(_ config: DeepseekOCR2Configuration.EncoderConfiguration) {
            self._gate.wrappedValue = Linear(config.dim, config.intermediateSize, bias: false)
            self._up.wrappedValue = Linear(config.dim, config.intermediateSize, bias: false)
            self._down.wrappedValue = Linear(config.intermediateSize, config.dim, bias: false)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            down(silu(gate(x)) * up(x))
        }
    }

    final class Layer: Module {
        @ModuleInfo(key: "self_attn") var attention: Attention
        @ModuleInfo(key: "mlp") var mlp: MLP
        @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
        @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm

        init(_ config: DeepseekOCR2Configuration.EncoderConfiguration) {
            self._attention.wrappedValue = Attention(config)
            self._mlp.wrappedValue = MLP(config)
            self._inputNorm.wrappedValue = RMSNorm(dimensions: config.dim, eps: config.rmsNormEps)
            self._postNorm.wrappedValue = RMSNorm(dimensions: config.dim, eps: config.rmsNormEps)
        }

        func callAsFunction(_ x: MLXArray, mask: MLXArray, cos: MLXArray, sin: MLXArray)
            -> MLXArray
        {
            let h = x + attention(inputNorm(x), mask: mask, cos: cos, sin: sin)
            return h + mlp(postNorm(h))
        }
    }

    // Keep the arrays in a struct so Module reflection leaves them out of the checkpoint.
    struct AttentionConstants {
        let mask: MLXArray
        let cos: MLXArray
        let sin: MLXArray

        init(
            imageTokens: Int, queryCount: Int,
            config: DeepseekOCR2Configuration.EncoderConfiguration
        ) {
            self.mask =
                mixedAttentionMask(imageTokens: imageTokens, queries: queryCount)[
                    .newAxis, .newAxis]
            (self.cos, self.sin) = rotary(
                positions: imageTokens + queryCount, headDim: config.dim / config.heads,
                base: config.ropeTheta)
        }
    }

    /// `Qwen2Decoder2Encoder`: the SAM tokens followed by learnable queries run through Qwen2
    /// layers; only the query outputs are kept.
    final class Decoder2Encoder: Module {
        let config: DeepseekOCR2Configuration.EncoderConfiguration
        private let globalAttention: AttentionConstants
        private let tileAttention: AttentionConstants
        @ModuleInfo(key: "layers") var layers: [Layer]
        @ModuleInfo(key: "norm") var norm: RMSNorm
        /// 256 queries for the 1024² global view (16 × 16 SAM tokens).
        @ParameterInfo(key: "query_1024") var query1024: MLXArray
        /// 144 queries for a 768² tile (12 × 12 SAM tokens).
        @ParameterInfo(key: "query_768") var query768: MLXArray

        init(_ config: DeepseekOCR2Configuration.EncoderConfiguration) {
            self.config = config
            let globalAttention = AttentionConstants(
                imageTokens: 256, queryCount: 256, config: config)
            let tileAttention = AttentionConstants(
                imageTokens: 144, queryCount: 144, config: config)
            self.globalAttention = globalAttention
            self.tileAttention = tileAttention
            eval(
                globalAttention.mask, globalAttention.cos, globalAttention.sin,
                tileAttention.mask, tileAttention.cos, tileAttention.sin)
            self._layers.wrappedValue = (0 ..< config.layers).map { _ in Layer(config) }
            self._norm.wrappedValue = RMSNorm(dimensions: config.dim, eps: config.rmsNormEps)
            self._query1024.wrappedValue = zeros([256, config.dim])
            self._query768.wrappedValue = zeros([144, config.dim])
        }

        /// The queries for a view of `imageTokens` SAM tokens: `query_768` for 144,
        /// otherwise `query_1024`, mlx-vlm's default for any other count.
        func queries(forImageTokens imageTokens: Int) -> MLXArray {
            imageTokens == 144 ? query768 : query1024
        }

        func attentionConstants(imageTokens: Int, queryCount: Int) -> AttentionConstants {
            switch (imageTokens, queryCount) {
            case (144, 144): tileAttention
            case (256, 256): globalAttention
            default:
                AttentionConstants(imageTokens: imageTokens, queryCount: queryCount, config: config)
            }
        }

        func callAsFunction(_ samFeatures: MLXArray) -> MLXArray {
            let batch = samFeatures.dim(0)
            let image = samFeatures.reshaped(batch, -1, config.dim)
            let imageTokens = image.dim(1)
            let query = queries(forImageTokens: imageTokens)
            let queryCount = query.dim(0)
            var hidden = concatenated(
                [image, broadcast(query[.newAxis], to: [batch, queryCount, config.dim])], axis: 1)
            let length = hidden.dim(1)

            let constants = attentionConstants(imageTokens: imageTokens, queryCount: queryCount)
            let mask = constants.mask.asType(hidden.dtype)
            let cos = constants.cos.asType(hidden.dtype)
            let sin = constants.sin.asType(hidden.dtype)
            for layer in layers {
                hidden = layer(hidden, mask: mask, cos: cos, sin: sin)
            }
            return norm(hidden)[0..., (length - queryCount)..., 0...]
        }
    }

    /// The additive mask of `Qwen2Decoder2Encoder`: image tokens attend to every image token
    /// and to no query; queries attend to every image token and causally to the queries.
    static func mixedAttentionMask(imageTokens: Int, queries: Int) -> MLXArray {
        let blocked: Float = -1e9
        let imageRows = concatenated(
            [
                zeros([imageTokens, imageTokens], type: Float.self),
                full([imageTokens, queries], values: blocked, type: Float.self),
            ], axis: 1)
        let queryCausal = triu(
            full([queries, queries], values: blocked, type: Float.self), k: 1)
        let queryRows = concatenated(
            [zeros([queries, imageTokens], type: Float.self), queryCausal], axis: 1)
        return concatenated([imageRows, queryRows], axis: 0)
    }

    final class VisionModel: Module {
        @ModuleInfo(key: "qwen2_encoder") var encoder: Decoder2Encoder

        init(_ config: DeepseekOCR2Configuration.EncoderConfiguration) {
            self._encoder.wrappedValue = Decoder2Encoder(config)
        }
    }

    final class Projector: Module {
        @ModuleInfo(key: "layers") var layers: Linear

        init(_ config: DeepseekOCR2Configuration.ProjectorConfiguration) {
            self._layers.wrappedValue = Linear(config.inputDim, config.nEmbed)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray { layers(x) }
    }
}

// MARK: - Model

/// DeepSeek-OCR-2 (`model_type: deepseekocr_2`).
public class DeepseekOCR2: Module, VLMModel, KVCacheDimensionProvider {
    @ModuleInfo(key: "sam_model") private var samModel: VisionEncoder
    @ModuleInfo(key: "vision_model") private var visionModel: OCR2Encoder.VisionModel
    @ModuleInfo(key: "projector") private var projector: OCR2Encoder.Projector
    @ModuleInfo(key: "model") private var languageModel: TextModel
    @ModuleInfo(key: "lm_head") private var lmHead: Linear?
    @ParameterInfo(key: "view_separator") private var viewSeparator: MLXArray

    public let config: DeepseekOCR2Configuration
    public var kvHeads: [Int] { languageModel.kvHeads }
    public var loraLayers: [Module] { languageModel.layers }
    public var vocabularySize: Int { config.textConfiguration.vocabSize }

    public init(_ config: DeepseekOCR2Configuration) {
        self.config = config
        self._samModel.wrappedValue = VisionEncoder(
            config.visionConfiguration, finalChannels: config.encoderConfiguration.dim)
        self._visionModel.wrappedValue = OCR2Encoder.VisionModel(config.encoderConfiguration)
        self._projector.wrappedValue = OCR2Encoder.Projector(config.projectorConfiguration)
        self._languageModel.wrappedValue = TextModel(config.textConfiguration)
        if !config.textConfiguration.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(
                config.textConfiguration.hiddenSize, config.textConfiguration.vocabSize,
                bias: false)
        }
        self._viewSeparator.wrappedValue = zeros([config.projectorConfiguration.nEmbed])
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try kvHeads.map { _ in try makeAttentionKVCache(parameters: parameters) }
    }

    public func prepare(
        _ input: LMInput,
        cache: [any KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        var tokens = input.text.tokens
        if tokens.ndim == 1 { tokens = tokens.expandedDimensions(axis: 0) }
        let embeddings: MLXArray
        if let pixels = input.image?.pixels.asType(samModel.patchEmbed.proj.weight.dtype) {
            let tiles = input.video.map {
                DeepseekOCRShared.nchwToNhwc($0.pixels.asType(pixels.dtype))
            }
            let features = imageFeatures(
                globalPixels: DeepseekOCRShared.nchwToNhwc(pixels), tilePixels: tiles,
                tileGrids: input.image?.frames ?? [])
            embeddings = DeepseekOCRShared.mergeImageFeatures(
                textEmbeddings: languageModel.embedTokens(tokens),
                imageMask: tokens .== config.baseConfiguration.imageTokenId,
                imageFeatures: features)
        } else {
            embeddings = languageModel.embedTokens(tokens)
        }
        let logits = DeepseekOCRShared.logits(
            try DeepseekOCRShared.prefill(
                embeddings, tokens: tokens, languageModel: languageModel,
                cache: cache, prefill: prefill),
            lmHead: lmHead, languageModel: languageModel)
        return .logits(LMOutput(logits: logits, state: state ?? .init()))
    }

    public func callAsFunction(
        _ input: LMInput.Text,
        cache: [any KVCache]?,
        state: LMOutput.State?
    ) -> LMOutput {
        let logits = DeepseekOCRShared.logits(
            languageModel(input.tokens, cache: cache), lmHead: lmHead,
            languageModel: languageModel)
        return LMOutput(logits: logits, state: state ?? .init())
    }

    /// SAM → Qwen2 encoder → projector, for a batch of NHWC views.
    private func encodedViews(_ pixels: MLXArray) -> MLXArray {
        projector(visionModel.encoder(samModel(pixels)))
    }

    /// Per page: its local tiles (144 features each), the global view (256), then the view
    /// separator, the order `Model.get_input_embeddings` assembles them in.
    ///
    /// - Parameter tileGrids: per-page `THW(tiles, tilesHigh, tilesWide)`; a page has tiles
    ///   only when the processor produced any (`tilePixels` is non-nil).
    private func imageFeatures(globalPixels: MLXArray, tilePixels: MLXArray?, tileGrids: [THW])
        -> MLXArray
    {
        var pageFeatures = [MLXArray]()
        var tileIndex = 0
        let separator = viewSeparator[.newAxis, 0...]
        for page in 0 ..< globalPixels.dim(0) {
            var parts = [MLXArray]()
            if let tilePixels, page < tileGrids.count {
                let count = tileGrids[page].t
                let local = encodedViews(tilePixels[tileIndex ..< tileIndex + count])
                tileIndex += count
                parts.append(local.reshaped(-1, local.dim(-1)))
            }
            parts.append(encodedViews(globalPixels[page ..< page + 1])[0])
            parts.append(separator.asType(parts[parts.count - 1].dtype))
            pageFeatures.append(concatenated(parts, axis: 0))
        }
        let merged = concatenated(pageFeatures, axis: 0)
        return merged[.newAxis]
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var renamed = [String: MLXArray]()
        for (key, value) in weights {
            guard !key.contains("rotary_emb.inv_freq"), !key.contains("position_ids") else {
                continue
            }
            renamed[Self.parameterKey(key)] = value
        }
        DeepseekOCRShared.stackExpertsAndGateBias(&renamed, text: config.textConfiguration)

        var result = [String: MLXArray]()
        for (key, value) in renamed {
            result[key] =
                key.hasPrefix("sam_model.") ? DeepseekOCRShared.convWeightToOHWI(value) : value
        }
        if config.textConfiguration.tieWordEmbeddings {
            result["lm_head.weight"] = nil
        }
        return result
    }

    /// Maps a key of either pack layout onto this module tree: the authors' HF keys
    /// (`model.qwen2_model.model.model.*`, `model.sam_model.*`, `model.view_seperator`, …) and
    /// mlx-vlm's converted ones (`language_model.model.*`, `vision_model.qwen2_encoder.*`, …).
    static func parameterKey(_ key: String) -> String {
        let renames: [(String, String)] = [
            ("model.qwen2_model.model.model.", "vision_model.qwen2_encoder."),
            ("model.qwen2_model.query_1024", "vision_model.qwen2_encoder.query_1024"),
            ("model.qwen2_model.query_768", "vision_model.qwen2_encoder.query_768"),
            ("language_model.model.", "model."),
            ("language_model.lm_head.", "lm_head."),
            ("model.sam_model.", "sam_model."),
            ("model.projector.", "projector."),
        ]
        var key = key
        for (from, to) in renames where key.hasPrefix(from) {
            key = to + key.dropFirst(from.count)
            break
        }
        if key.hasSuffix("query_1024.weight") || key.hasSuffix("query_768.weight") {
            key = String(key.dropLast(".weight".count))
        }
        if key == "view_seperator" || key.hasSuffix(".view_seperator")
            || key.hasSuffix(".view_separator")
        {
            key = "view_separator"
        }
        if key.hasPrefix("sam_model.") {
            key = "sam_model." + DeepseekOCRShared.samParameterKey(String(key.dropFirst(10)))
        }
        return key
    }

    @_spi(Testing)
    public static func mixedAttentionMaskForTesting(imageTokens: Int, queries: Int) -> MLXArray {
        OCR2Encoder.mixedAttentionMask(imageTokens: imageTokens, queries: queries)
    }

    /// The query table the encoder uses for a view of `imageTokens` SAM tokens.
    @_spi(Testing)
    public func encoderQueriesForTesting(imageTokens: Int) -> MLXArray {
        visionModel.encoder.queries(forImageTokens: imageTokens)
    }

    func encoderAttentionConstantsForTesting(imageTokens: Int, useCache: Bool)
        -> (mask: MLXArray, cos: MLXArray, sin: MLXArray)
    {
        let encoder = visionModel.encoder
        let queryCount = encoder.queries(forImageTokens: imageTokens).dim(0)
        let constants =
            useCache
            ? encoder.attentionConstants(imageTokens: imageTokens, queryCount: queryCount)
            : OCR2Encoder.AttentionConstants(
                imageTokens: imageTokens, queryCount: queryCount, config: encoder.config)
        return (constants.mask, constants.cos, constants.sin)
    }

    @_spi(Testing)
    public func samFeaturesForTesting(_ pixelValues: MLXArray) -> MLXArray {
        samModel(pixelValues)
    }

    @_spi(Testing)
    public func encodedViewsForTesting(_ pixelValues: MLXArray) -> MLXArray {
        encodedViews(pixelValues)
    }
}
