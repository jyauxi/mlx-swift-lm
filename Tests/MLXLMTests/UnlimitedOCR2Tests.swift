// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon
@testable import MLXVLM

/// Unlimited-OCR-2's DASH attention against mlx-vlm 0.8.0 `unlimited_ocr/dash.py`. Expected
/// values were produced by that module's own functions on the same scripted inputs.
final class UnlimitedOCR2Tests: XCTestCase {

    /// Block size 4, a one-block local window, top-2 routing; `<PAGE>` = 7, `<image>` = 9.
    private static let sparseJSON = #"""
        {"training_stage": "dash", "use_sparse_attention": true, "dash_stage0": "head_cls",
         "sparse_block_size": 4, "sparse_local_block": 1, "sparse_index_dim": 4,
         "dash_topk_blocks": 2, "dash_scaling_factor": 4.0, "dash_prior_floor": 0.01,
         "image_token_id": 9, "page_token_id": 7, "per_page_image_tokens": 4,
         "sparse_main_rope_mode": "page2d", "sparse_main_rope_tok_freq_mode": "resample",
         "sparse_rope_page_pairs": 1, "sparse_rope_page_mod": 2}
        """#

    /// Two pages: `<PAGE>` and four image tokens each, then two text tokens.
    private static let prompt = [0, 7, 9, 9, 9, 9, 7, 9, 9, 9, 9, 5, 6]

    private func params(_ json: String = sparseJSON) throws -> DashParams {
        try DashParams(
            JSONDecoder().decode(DashConfiguration.self, from: Data(json.utf8)), numLayers: 1,
            headDim: 8)
    }

    private func assertEqual(
        _ a: MLXArray, _ b: [Float], accuracy: Float = 1e-5, file: StaticString = #filePath,
        line: UInt = #line
    ) {
        let values = a.asType(.float32).asArray(Float.self)
        XCTAssertEqual(values.count, b.count, file: file, line: line)
        for (x, y) in zip(values, b) {
            if y.isInfinite {
                XCTAssertEqual(x, y, file: file, line: line)
            } else {
                XCTAssertEqual(x, y, accuracy: accuracy, file: file, line: line)
            }
        }
    }

    // MARK: Prompt pages and page2d RoPE

    func testPromptPagesNumberPagesAndTokensAsMlxVlm() throws {
        let pages = DashPromptPages(ids: Self.prompt, params: try params())
        let coords = try XCTUnwrap(pages.coords)
        XCTAssertEqual(coords.tok, [0, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 1, 2])
        XCTAssertEqual(coords.page, [0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 0, 0])
        XCTAssertEqual(pages.pageCount, 3)
        XCTAssertEqual(pages.prefillCounts?.asArray(Int32.self), [1, 5, 5])
        XCTAssertEqual(pages.queryPages, [-1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, -1, -1])
        XCTAssertEqual(pages.blockMin, [0, 0, 1, -1])
        XCTAssertEqual(pages.blockMax, [0, 1, 1, -1])
        XCTAssertEqual(pages.decodePromptPages, 2)
        XCTAssertEqual(pages.markerCount, 2)
    }

    /// A query sees only the image blocks of its own page; rows with none stay open.
    func testPrefillCandidatesAreTheQueryPagesImageBlocks() throws {
        let pages = DashPromptPages(ids: Self.prompt, params: try params())
        let candidates = try XCTUnwrap(pages.prefillCandidates(positions: 0 ..< 13, blocks: 4))
        let rows: [[Int]] = [
            [1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0],
            [0, 1, 1, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 1, 1, 0], [1, 1, 1, 1],
            [1, 1, 1, 1],
        ]
        XCTAssertEqual(
            candidates.asType(.int32).asArray(Int32.self), rows.flatMap { $0 }.map(Int32.init))
    }

    func testPromptWithoutMarkersUsesLinearRoPE() throws {
        let pages = DashPromptPages(ids: [0, 9, 9, 9, 9, 5], params: try params())
        XCTAssertNil(pages.coords)
    }

    func testPage2dRoPEMatchesMlxVlm() throws {
        let rope = DashRope(params: try params(), headDim: 8, text: try textConfiguration())
        let (c, _) = rope.page2d(
            tok: MLXArray([Int32(3)]), page: MLXArray([Int32(1)]), dtype: .float32)
        assertEqual(
            c,
            [
                -0.9899925, 0.9903208, 0.9999792, 0.5403023, -0.9899925, 0.9903208, 0.9999792,
                0.5403023,
            ])
    }

    /// Decode: a `<PAGE>` token moves to the next page and restarts the offset at that
    /// page's prefill count; routing then opens only that page's image blocks.
    func testDecodeAdvancesPageAtTheMarkerAndRestrictsCandidates() throws {
        let decoder = DashDecoder(params: try params(), text: try textConfiguration())
        let cache = try XCTUnwrap(decoder.makeCaches(layers: 1).first as? DashKVCache)
        cache.dashState.start(promptIds: Self.prompt)
        cache.offset = 13
        let expected: [(token: Int32, page: Int32, tok: Int32, markers: Int32, open: [Int32])] = [
            (5, 0, 3, 2, [1, 1, 1, 1]), (7, 1, 5, 3, [1, 1, 0, 0]), (5, 1, 6, 3, [1, 1, 0, 0]),
        ]
        for step in expected {
            let context = decoder.context(
                cache: cache, tokens: MLXArray([step.token]).reshaped(1, 1), length: 1,
                dtype: .float32, prompt: false)
            let state = cache.dashState
            XCTAssertEqual(state.page?.item(Int32.self), step.page)
            XCTAssertEqual(state.tok?.item(Int32.self), step.tok)
            XCTAssertEqual(state.markers?.item(Int32.self), step.markers)
            XCTAssertEqual(
                Array(
                    try XCTUnwrap(context.candidates).asType(.int32).asArray(Int32.self).prefix(4)),
                step.open)
        }
    }

    /// Rebuilds page positions for a follow-up over a live prefix, including decoded tokens.
    func testFollowUpPromptRebuildsPagesFromTheCachedIds() throws {
        let config = try unlimitedConfiguration(sparse: Self.modelSparseJSON, numLayers: 2)
        let dash = try XCTUnwrap(config.dash)
        let model = withRandomState(MLXRandom.RandomState(seed: 1)) {
            TextModel(config.textConfiguration, dash: dash)
        }
        let caches = try XCTUnwrap(model.dash).makeCaches(layers: model.layers.count)

        func tokens(_ ids: [Int]) -> MLXArray {
            MLXArray(ids.map(Int32.init)).reshaped(1, -1)
        }

        func prefill(_ ids: [Int], cache: [KVCache]) throws -> MLXArray {
            let input = tokens(ids)
            let hidden = try DeepseekOCRShared.prefill(
                model.embedTokens(input), tokens: input, languageModel: model, cache: cache,
                prefill: .init(stepSize: 4, chunking: .remainder))
            // Use the tied output projection before DeepseekOCRShared.logits casts to bfloat16.
            let logits = model.embedTokens.asLinear(hidden)
            eval(logits, cache)
            return logits
        }

        _ = try prefill(Self.prompt, cache: caches)
        let decoded = [5, 6, 5]
        for token in decoded {
            let hidden = model(tokens([token]), cache: caches)
            eval(hidden, caches)
        }
        XCTAssertEqual(caches.map(\.offset), [16, 16])
        let copied = caches.map { $0.copy() }

        let suffix = [4, 7, 9, 9, 9, 9, 6]
        let originalLogits = try prefill(suffix, cache: caches)
        let copiedLogits = try prefill(suffix, cache: copied)
        for cache in [caches, copied] {
            let first = try XCTUnwrap(cache.first as? DashKVCache)
            let prompt = try XCTUnwrap(first.dashState.prompt)
            let coords = try XCTUnwrap(prompt.coords)
            XCTAssertEqual(prompt.ids, Self.prompt + decoded + suffix)
            // mlx-vlm 0.8.0 language.py rebuild on these same ids, using dash.py's PromptPages.
            XCTAssertEqual(
                coords.tok, [0, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 3, 4, 1])
            XCTAssertEqual(
                coords.page, [0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 0])
            XCTAssertEqual(cache.map(\.offset), [23, 23])
        }
        XCTAssertEqual(originalLogits.shape, [1, 1, 32])
        XCTAssertEqual(copiedLogits.shape, originalLogits.shape)
        XCTAssertEqual(originalLogits.dtype, .float32)
        XCTAssertEqual(copiedLogits.dtype, .float32)
        let reference = originalLogits.asArray(Float.self)
        XCTAssertTrue(reference.allSatisfy(\.isFinite))
        assertEqual(copiedLogits, reference)
    }

    /// A chunked prefill announces the whole prompt first; later chunks keep its pages.
    func testChunkedPromptKeepsTheWholePromptsPages() throws {
        let decoder = DashDecoder(params: try params(), text: try textConfiguration())
        let cache = try XCTUnwrap(decoder.makeCaches(layers: 1).first as? DashKVCache)
        let tokens = MLXArray(Self.prompt.map(Int32.init)).reshaped(1, -1)
        decoder.beginPrompt(cache: cache, tokens: tokens)
        _ = decoder.context(
            cache: cache, tokens: tokens[0..., ..<5], length: 5, dtype: .float32, prompt: true)
        cache.offset = 5
        let second = decoder.context(
            cache: cache, tokens: tokens[0..., 5...], length: 8, dtype: .float32, prompt: true)
        XCTAssertFalse(second.decode)
        XCTAssertEqual(cache.dashState.prompt?.ids, Self.prompt)
        XCTAssertEqual(second.candidates?.shape, [8, 4])
    }

    func testCopiedCacheKeepsItsOwnPageState() throws {
        let decoder = DashDecoder(params: try params(), text: try textConfiguration())
        let cache = try XCTUnwrap(decoder.makeCaches(layers: 1).first as? DashKVCache)
        cache.dashState.start(promptIds: Self.prompt)
        cache.addIndexKeys(
            MLXArray((0 ..< 16).map { Float($0) }).reshaped(4, 4), headCls: ones([4]))
        let copy = try XCTUnwrap(cache.copy() as? DashKVCache)
        cache.offset = 13
        _ = decoder.context(
            cache: cache, tokens: MLXArray([Int32(7)]).reshaped(1, 1), length: 1,
            dtype: .float32, prompt: false)
        cache.addIndexKeys(
            MLXArray((0 ..< 16).map { Float($0) }).reshaped(4, 4), headCls: ones([4]))
        XCTAssertEqual(cache.dashState.page?.item(Int32.self), 1)
        XCTAssertEqual(copy.dashState.page?.item(Int32.self), 0)
        XCTAssertEqual(cache.summaryCount, 2)
        XCTAssertEqual(copy.summaryCount, 1)
        XCTAssertEqual(copy.blockSummaries?.shape, [1, 4])
    }

    /// Without caches, a DASH forward runs on fresh ones, as mlx-vlm's `make_cache` does.
    func testDashForwardWithoutCachesRuns() throws {
        // The router ropes its index q/k with the decoder's RoPE: index dim = head dim (8).
        let sparse = Self.sparseJSON.replacingOccurrences(
            of: "\"sparse_index_dim\": 4", with: "\"sparse_index_dim\": 8")
        let model = UnlimitedOCR(try unlimitedConfiguration(sparse: sparse))
        let output = model(
            LMInput.Text(tokens: MLXArray([Int32(0), 5, 6]).reshaped(1, 3)), cache: nil,
            state: nil)
        XCTAssertEqual(output.logits.shape, [1, 3, 32])
    }

    // MARK: Routing

    func testEntmaxOfASortedRowMatchesMlxVlm() {
        assertEqual(
            dashEntmax15(MLXArray([3.0, 1.0, 0.5, -1.0, -2.0] as [Float])[.newAxis]),
            [1, 0, 0, 0, 0])
    }

    /// Top-k over the candidate remote blocks, with the mean-centred log prior as the bias; a
    /// row without candidates falls back to every remote block.
    func testRouteSelectPicksTopRemoteCandidatesWithTheirBias() throws {
        let scores = MLXArray([0.9, 0.1, 0.5, -1e9, -1e9, 0.2, 0.8, 0.3, 0.4, -1e9] as [Float])
            .reshaped(2, 5)
        let candidates = MLXArray(
            [true, false, true, true, true, false, false, false, false, false]
        ).reshaped(2, 5)
        let route = dashRouteSelect(
            scores: scores, candidates: candidates, indexScale: 2, floor: 0.01, params: try params()
        )
        XCTAssertEqual(route.topIndices.asType(.int32).asArray(Int32.self), [0, 2, 1, 3])
        assertEqual(route.bias, [0.6078138, -0.6078137, 0.6689191, -0.6689192])
        XCTAssertEqual(route.valid.asArray(Bool.self), [true, true, true, true])
    }

    /// Only blocks at least `local_blocks` behind the query's block are remote.
    func testBlockScoresMarkOnlyEarlierBlocksRemote() throws {
        let q = MLXArray([1.0, 0.0, 0.5, -0.5, 0.2, 0.3, 0.1, 0.0, 0.0, 1.0, 0.0, 1.0] as [Float])
            .reshaped(3, 4)
        let summaries = MLXArray([1.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 1.0] as [Float]).reshaped(2, 4)
        let scores = dashBlockScores(
            indexQueries: q, summaries: summaries, positions: MLXArray([8, 9, 12] as [Int32]),
            blocks: 4, params: try params())
        assertEqual(
            scores, [0.5, -0.125, -1e9, -1e9, 0.25, 0.1, -1e9, -1e9, 0.5, 0.75, -1e9, -1e9])
    }

    /// Decode gathers the routed blocks and the local window; a routed token inside the
    /// window is masked there and attended in the window, unbiased.
    func testDecodeSelectGathersRoutedBlocksAndTheLocalWindow() throws {
        var summaries = zeros([64, 4], dtype: .float32)
        summaries[0] = MLXArray([1.0, 1, 0, 0] as [Float])
        summaries[1] = MLXArray([0, 0.5, 0.5, 1] as [Float])
        summaries[2] = MLXArray([0.3, 0.2, 0.1, 0] as [Float])
        let (indices, mask) = dashDecodeSelect(
            indexQuery: MLXArray([1.0, 0.0, 0.5, -0.5] as [Float]).reshaped(1, 4),
            summaries: summaries, candidates: ones([1, 64], dtype: .bool),
            position: MLXArray(Int32(14)), indexScale: MLXArray(Float(2)),
            floor: MLXArray(Float(0.01)), params: try params())
        XCTAssertEqual(
            indices.asType(.int32).asArray(Int32.self), [0, 1, 2, 3, 8, 9, 10, 11, 11, 12, 13, 14])
        assertEqual(
            mask,
            [
                0.493371, 0.493371, 0.493371, 0.493371, -0.493371, -0.493371, -0.493371,
                -.infinity, 0, 0, 0, 0,
            ])
    }

    // MARK: Cache

    func testBlockSummariesMatchMlxVlmAndSurviveChunking() throws {
        let p = try params()
        let blocks = MLXArray((0 ..< 16).map { Float($0) / 10 }).reshaped(8, 2)
        let headCls = MLXArray([1.0, -1.0] as [Float])

        let whole = DashKVCache(state: DashState(params: p))
        whole.addIndexKeys(blocks, headCls: headCls)
        assertEqual(try XCTUnwrap(whole.blockSummaries), [0.3, 0.4, 1.1, 1.2])
        XCTAssertNil(whole.pending)

        let chunked = DashKVCache(state: DashState(params: p))
        chunked.addIndexKeys(blocks[..<3], headCls: headCls)
        XCTAssertEqual(chunked.summaryCount, 0)
        XCTAssertEqual(chunked.pending?.dim(0), 3)
        chunked.addIndexKeys(blocks[3...], headCls: headCls)
        assertEqual(try XCTUnwrap(chunked.blockSummaries), [0.3, 0.4, 1.1, 1.2])
    }

    func testDashCachesShareOneStateAndAreNotTrimmable() throws {
        let caches = DashKVCache.makeCaches(params: try params(), layers: 3)
        let first = try XCTUnwrap(caches[0] as? DashKVCache)
        XCTAssertTrue(caches.allSatisfy { ($0 as? DashKVCache)?.dashState === first.dashState })
        XCTAssertTrue(caches.allSatisfy { !$0.isTrimmable })
    }

    func testDashAffineKVCacheCompatibility() throws {
        let model = UnlimitedOCR(try unlimitedConfiguration(sparse: Self.modelSparseJSON))
        let text = LMInput.Text(tokens: MLXArray([Int32(0), 5, 6]).reshaped(1, 3))

        func assertRemainsFullPrecision(_ parameters: GenerateParameters) throws {
            var iterator = try TokenIterator(
                input: .init(text: text), model: model, parameters: parameters)
            XCTAssertNotNil(iterator.next())
            XCTAssertEqual(iterator.cache.count, 1)
            XCTAssertTrue(iterator.cache.first is DashKVCache)
        }

        // Legacy kvBits uses allowPartial. Request the same affine format with each typed policy.
        try assertRemainsFullPrecision(.init(maxTokens: 1, kvBits: 8))
        let strategy = KVCacheConfiguration.Strategy.affine(try .init(bits: 8, groupSize: 64))
        try assertRemainsFullPrecision(
            .init(maxTokens: 1, kvCache: .init(strategy: strategy, compatibility: .allowPartial)))
        for policy: KVCacheConfiguration.CompatibilityPolicy in [
            .requireAtLeastOneLayer, .requireAllLayers,
        ] {
            XCTAssertThrowsError(
                try TokenIterator(
                    input: .init(text: text), model: model,
                    parameters: .init(
                        maxTokens: 1, kvCache: .init(strategy: strategy, compatibility: policy)))
            ) { error in
                XCTAssertEqual(
                    error as? KVCacheConfigurationError, .noCompatibleLayers(strategy: .affine))
            }
        }
    }

    func testDashModelSanitizeConsumesPerExpertWeightsWhenStacking() throws {
        let model = UnlimitedOCR(try unlimitedConfiguration(sparse: Self.modelSparseJSON))
        let key = "model.layers.0.mlp.experts.0.gate_proj.weight"
        let weights = model.sanitize(weights: [key: ones([32, 16])])
        let stackedKey = "model.layers.0.mlp.switch_mlp.gate_proj.weight"
        XCTAssertEqual(Set(weights.keys), [stackedKey])
        XCTAssertEqual(weights[stackedKey]?.shape, [1, 32, 16])
    }

    /// Every tensor of a local Unlimited-OCR-2 pack, router weights included, reaches a
    /// parameter, and every parameter is reached. Skips without a pack.
    func testSanitizeOnLocalPackTensorNamesYieldsExactlyTheModuleParameterKeys() throws {
        let snapshots = FileManager.default.homeDirectoryForCurrentUser.appending(
            path: ".cache/huggingface/hub/models--mlx-community--Unlimited-OCR-2-8bit/snapshots")
        let packs =
            ((try? FileManager.default.contentsOfDirectory(
                at: snapshots, includingPropertiesForKeys: nil)) ?? [])
            .filter { !((try? safetensorWeightURLs(in: $0)) ?? []).isEmpty }
        guard !packs.isEmpty else { throw XCTSkip("no local Unlimited-OCR-2 pack") }

        for pack in packs {
            let config = try JSONDecoder().decode(
                DeepseekOCRConfiguration.self,
                from: Data(contentsOf: pack.appending(path: "config.json")))
            XCTAssertNotNil(config.dash)
            let names = try safetensorWeightURLs(in: pack).flatMap {
                try safetensorSpansInFileOrder(url: $0).map(\.name)
            }
            let model = UnlimitedOCR(config)
            let moduleKeys = Set(model.parameters().flattened().map(\.0))
            let sanitized = Set(
                model.sanitize(
                    weights: Dictionary(uniqueKeysWithValues: names.map { ($0, zeros([1, 1])) })
                ).keys)
            let loadable = Set(
                sanitized.compactMap { key -> String? in
                    for companion in [".scales", ".biases"] where key.hasSuffix(companion) {
                        let weight = String(key.dropLast(companion.count)) + ".weight"
                        return moduleKeys.contains(weight) ? nil : key
                    }
                    return key
                })
            XCTAssertEqual(loadable.subtracting(moduleKeys), [])
            XCTAssertEqual(moduleKeys.subtracting(loadable), [])
        }
    }

    // MARK: Configuration and the decoder seam

    func testDashConfigBuildsDashAttentionAndOtherConfigsDoNot() throws {
        let dash = try XCTUnwrap(try unlimitedConfiguration(sparse: Self.modelSparseJSON).dash)
        XCTAssertEqual(dash.blockSize, 4)
        XCTAssertEqual(dash.idxScale, [Float(4 / Double(8).squareRoot())])

        let model = UnlimitedOCR(try unlimitedConfiguration(sparse: Self.modelSparseJSON))
        let routerKey = "model.layers.0.self_attn.dash_router.head_cls"
        XCTAssertTrue(model.parameters().flattened().contains { $0.0 == routerKey })
        XCTAssertTrue(try model.newCache(parameters: nil).allSatisfy { $0 is DashKVCache })

        // mlx-vlm runs a sparse config that is not the DASH stage as Unlimited-OCR.
        let warmup = Self.sparseJSON.replacingOccurrences(of: "\"dash\"", with: "\"warmup\"")
        XCTAssertNil(try unlimitedConfiguration(sparse: warmup).dash)
        let v1 = UnlimitedOCR(try unlimitedConfiguration(sparse: nil))
        XCTAssertFalse(v1.parameters().flattened().contains { $0.0 == routerKey })
        XCTAssertTrue(try v1.newCache(parameters: nil).allSatisfy { $0 is RingSlidingKVCache })
    }

    func testDashStageOtherThanHeadClsIsRefused() {
        let indexer = Self.sparseJSON.replacingOccurrences(of: "head_cls", with: "indexer")
        XCTAssertThrowsError(try unlimitedConfiguration(sparse: indexer))
    }

    func testDashRejectsZeroBlockSize() {
        let sparse = Self.modelSparseJSON.replacingOccurrences(
            of: #""sparse_block_size": 4"#, with: #""sparse_block_size": 0"#)
        XCTAssertThrowsError(try unlimitedConfiguration(sparse: sparse)) { error in
            XCTAssertTrue(error.localizedDescription.contains("sparse_block_size"))
        }
    }

    func testLinearDashDoesNotRequirePagePairs() throws {
        let sparse = Self.modelSparseJSON
            .replacingOccurrences(
                of: #""sparse_main_rope_mode": "page2d""#, with: #""sparse_main_rope_mode": "1d""#
            )
            .replacingOccurrences(of: #""sparse_rope_page_pairs": 1, "#, with: "")
        let dash = try XCTUnwrap(try unlimitedConfiguration(sparse: sparse).dash)
        XCTAssertFalse(dash.page2d)
    }

    func testDashRejectsTooManyPagePairs() {
        let sparse = Self.modelSparseJSON.replacingOccurrences(
            of: #""sparse_rope_page_pairs": 1"#, with: #""sparse_rope_page_pairs": 5"#)
        XCTAssertThrowsError(try unlimitedConfiguration(sparse: sparse)) { error in
            XCTAssertTrue(error.localizedDescription.contains("sparse_rope_page_pairs"))
        }
    }

    func testDashRejectsZeroAttentionHeads() {
        XCTAssertThrowsError(
            try unlimitedConfiguration(sparse: Self.modelSparseJSON, attentionHeads: 0)
        ) { error in
            XCTAssertTrue(error.localizedDescription.contains("num_attention_heads"))
        }
    }

    func testDashRejectsYaRNWithoutFactor() {
        for key in ["type", "rope_type"] {
            XCTAssertThrowsError(
                try unlimitedConfiguration(
                    sparse: Self.modelSparseJSON, ropeScaling: "{\"\(key)\": \"yarn\"}")
            ) { error in
                guard case DecodingError.keyNotFound(let key, _) = error else {
                    return XCTFail("Expected the missing factor, got \(error)")
                }
                XCTAssertEqual(key.stringValue, "factor")
            }
        }
    }

    func testOtherRopeScalingStillDecodesWithoutFactor() throws {
        let nonDash = try unlimitedConfiguration(sparse: nil, ropeScaling: #"{"type": "yarn"}"#)
        XCTAssertNil(nonDash.textConfiguration.ropeScaling)
        let dash = try unlimitedConfiguration(
            sparse: Self.modelSparseJSON, ropeScaling: #"{"rope_type": "linear"}"#)
        XCTAssertNil(dash.textConfiguration.ropeScaling)
    }

    func testDashWithoutSparseAttentionIsRefusedOnDirectConstruction() {
        XCTAssertThrowsError(
            try UnlimitedOCR(unlimitedConfiguration(sparse: Self.disabledSparseJSON))
        ) { error in
            XCTAssertTrue(error.localizedDescription.contains("use_sparse_attention"))
        }
    }

    func testDashWithoutSparseAttentionIsRefusedByFactory() async {
        do {
            _ = try await VLMTypeRegistry.shared.createModel(
                configuration: configurationData(sparse: Self.disabledSparseJSON),
                modelType: "unlimited-ocr")
            XCTFail("Expected DASH without sparse attention to be refused")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("use_sparse_attention"))
        }
    }

    private static var disabledSparseJSON: String {
        modelSparseJSON.replacingOccurrences(
            of: #""use_sparse_attention": true"#, with: #""use_sparse_attention": false"#)
    }

    private func textConfiguration() throws -> DeepseekOCRConfiguration.TextConfiguration {
        try JSONDecoder().decode(
            DeepseekOCRConfiguration.TextConfiguration.self,
            from: Data(
                #"{"hidden_size": 16, "num_attention_heads": 2, "max_position_embeddings": 64}"#
                    .utf8))
    }

    func testDashRejectsIndexWidthThatCannotUseDecoderRoPE() {
        XCTAssertThrowsError(try unlimitedConfiguration(sparse: Self.sparseJSON)) { error in
            XCTAssertTrue(error.localizedDescription.contains("sparse_index_dim"))
        }
    }

    private static var modelSparseJSON: String {
        sparseJSON.replacingOccurrences(
            of: #""sparse_index_dim": 4"#, with: #""sparse_index_dim": 8"#)
    }

    private func unlimitedConfiguration(
        sparse: String?, attentionHeads: Int = 2, ropeScaling: String = "null", numLayers: Int = 1
    ) throws -> DeepseekOCRConfiguration {
        try JSONDecoder().decode(
            DeepseekOCRConfiguration.self,
            from: configurationData(
                sparse: sparse, attentionHeads: attentionHeads, ropeScaling: ropeScaling,
                numLayers: numLayers))
    }

    private func configurationData(
        sparse: String?, attentionHeads: Int = 2, ropeScaling: String = "null", numLayers: Int = 1
    ) -> Data {
        let json = """
            {"model_type": "unlimited-ocr", "vision_config": {},
             "language_config": {"vocab_size": 32, "hidden_size": 16, "intermediate_size": 32,
              "num_hidden_layers": \(numLayers), "num_attention_heads": \(attentionHeads),
              "num_key_value_heads": 2, "rope_scaling": \(ropeScaling)}
             \(sparse.map { ", \"sparse_attention_config\": \($0)" } ?? "")}
            """
        return Data(json.utf8)
    }
}
