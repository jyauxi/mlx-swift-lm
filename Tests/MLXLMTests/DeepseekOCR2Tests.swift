// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon
@_spi(Testing) @testable import MLXVLM

final class DeepseekOCR2Tests: XCTestCase {

    func testRegistryBuildsDeepseekOCR2() async throws {
        let model = try await VLMTypeRegistry.shared.createModel(
            configuration: Data(Self.configJSON.utf8), modelType: "deepseekocr_2")
        XCTAssertTrue(model is DeepseekOCR2)
    }

    /// Image tokens see every image token and no query; queries see every image token and
    /// the queries before them (`Qwen2Decoder2Encoder`).
    func testEncoderMaskIsBidirectionalOverImageAndCausalOverQueries() {
        let mask = DeepseekOCR2.mixedAttentionMaskForTesting(imageTokens: 3, queries: 2)
        let open: Float = 0
        let shut: Float = -1e9
        XCTAssertEqual(mask.shape, [5, 5])
        XCTAssertEqual(
            mask.asArray(Float.self),
            [
                open, open, open, shut, shut,
                open, open, open, shut, shut,
                open, open, open, shut, shut,
                open, open, open, open, shut,
                open, open, open, open, open,
            ])
    }

    func testEncoderPicksQueriesByImageTokenCount() throws {
        let model = try makeModel()
        XCTAssertEqual(model.encoderQueriesForTesting(imageTokens: 144).shape, [144, 896])
        XCTAssertEqual(model.encoderQueriesForTesting(imageTokens: 256).shape, [256, 896])
        XCTAssertEqual(
            model.encoderQueriesForTesting(imageTokens: 100).shape, [256, 896],
            "mlx-vlm falls back to query_1024 for any other count")
    }

    /// SAM's `net_3` emits 896 channels for DeepSeek-OCR-2 (1024 for DeepSeek-OCR), and a
    /// view comes out of the projector as decoder-width features, one per query.
    func testViewRunsSAMAt896ChannelsThroughEncoderAndProjector() throws {
        let model = try makeModel(imageSize: 256)
        let pixels = MLXRandom.normal([1, 256, 256, 3])
        XCTAssertEqual(model.samFeaturesForTesting(pixels).shape, [1, 4, 4, 896])
        XCTAssertEqual(model.encodedViewsForTesting(pixels).shape, [1, 256, 32])
    }

    /// `(checkpoint key, module key)` for both pack layouts: mlx-vlm's converted keys and
    /// the authors' Hugging Face keys.
    private static let leafKeys: [(pack: String, module: String)] = [
        ("view_separator", "view_separator"),
        ("model.view_seperator", "view_separator"),
        ("vision_model.qwen2_encoder.query_1024", "vision_model.qwen2_encoder.query_1024"),
        ("model.qwen2_model.query_768.weight", "vision_model.qwen2_encoder.query_768"),
        (
            "vision_model.qwen2_encoder.layers.0.self_attn.q_proj.bias",
            "vision_model.qwen2_encoder.layers.0.self_attn.q_proj.bias"
        ),
        (
            "model.qwen2_model.model.model.layers.1.mlp.up_proj.weight",
            "vision_model.qwen2_encoder.layers.1.mlp.up_proj.weight"
        ),
        ("model.qwen2_model.model.model.norm.weight", "vision_model.qwen2_encoder.norm.weight"),
        ("sam_model.blocks.0.attn.rel_pos_h", "sam_model.layers.0.attn.rel_pos_h"),
        ("model.sam_model.neck.0.weight", "sam_model.neck.conv1.weight"),
        ("sam_model.net_3.weight", "sam_model.net_3.weight"),
        ("projector.layers.weight", "projector.layers.weight"),
        ("model.projector.layers.bias", "projector.layers.bias"),
        ("language_model.model.norm.weight", "model.norm.weight"),
        ("language_model.lm_head.weight", "lm_head.weight"),
    ]

    func testSanitizeMapsBothPackLayoutsOntoParameterKeys() throws {
        let model = try makeModel()
        let shapes = Dictionary(
            uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
        for (packKey, moduleKey) in Self.leafKeys {
            let shape = try XCTUnwrap(shapes[moduleKey], moduleKey)
            let sanitized = model.sanitize(weights: [packKey: zeros(shape)])
            XCTAssertEqual(Array(sanitized.keys), [moduleKey], packKey)
            XCTAssertEqual(sanitized[moduleKey]?.shape, shape, packKey)
        }
    }

    func testSanitizeConsumesPerExpertWeightsWhenStacking() throws {
        let model = try makeModel()
        let key = "language_model.model.layers.0.mlp.experts.0.gate_proj.weight"
        let weights = model.sanitize(weights: [key: ones([64, 32])])
        let stackedKey = "model.layers.0.mlp.switch_mlp.gate_proj.weight"
        XCTAssertEqual(Set(weights.keys), [stackedKey])
        XCTAssertEqual(weights[stackedKey]?.shape, [1, 64, 32])
    }

    /// Every tensor of a local DeepSeek-OCR-2 pack reaches a parameter, and every parameter
    /// is reached (quantization companions count for their `.weight`). Skips without a pack.
    func testSanitizeOnLocalPackTensorNamesYieldsExactlyTheModuleParameterKeys() throws {
        let snapshots = FileManager.default.homeDirectoryForCurrentUser.appending(
            path: ".cache/huggingface/hub/models--mlx-community--DeepSeek-OCR-2-8bit/snapshots")
        let packs =
            ((try? FileManager.default.contentsOfDirectory(
                at: snapshots, includingPropertiesForKeys: nil)) ?? [])
            .filter { !((try? safetensorWeightURLs(in: $0)) ?? []).isEmpty }
        guard !packs.isEmpty else { throw XCTSkip("no local DeepSeek-OCR-2 pack") }

        for pack in packs {
            let config = try JSONDecoder().decode(
                DeepseekOCR2Configuration.self,
                from: Data(contentsOf: pack.appending(path: "config.json")))
            let names = try safetensorWeightURLs(in: pack).flatMap {
                try safetensorSpansInFileOrder(url: $0).map(\.name)
            }
            let model = DeepseekOCR2(config)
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
            XCTAssertEqual(loadable.subtracting(moduleKeys), [], "\(pack.lastPathComponent)")
            XCTAssertEqual(moduleKeys.subtracting(loadable), [], "\(pack.lastPathComponent)")
        }
    }

    /// Callers that skip the processor can hand `prepare` rank-1 tokens; they must give the
    /// rank-2 logits.
    func testPrepareTreatsRankOneTokensAsOneBatch() throws {
        let model = try makeModel()
        eval(model)
        let ids = MLXArray([Int32(0), Int32(20), Int32(21)])
        func logits(_ tokens: MLXArray) throws -> MLXArray {
            let result = try model.prepare(
                LMInput(text: .init(tokens: tokens)),
                cache: try model.newCache(parameters: nil), state: nil, prefill: .init())
            guard case .logits(let output) = result else {
                struct UnexpectedPrepareResult: Error {}
                throw UnexpectedPrepareResult()
            }
            return output.logits
        }
        let rank2 = try logits(ids.reshaped(1, 3))
        let rank1 = try logits(ids)
        XCTAssertEqual(rank1.shape, rank2.shape)
        XCTAssertTrue(allClose(rank1, rank2).item(Bool.self))
    }

    private func makeModel(imageSize: Int = 1024) throws -> DeepseekOCR2 {
        let json = Self.configJSON.replacingOccurrences(
            of: "\"image_size\": 1024", with: "\"image_size\": \(imageSize)")
        return DeepseekOCR2(
            try JSONDecoder().decode(DeepseekOCR2Configuration.self, from: Data(json.utf8)))
    }

    /// The pack's vision and projector sections, the projector narrowed to a one-layer
    /// 32-wide decoder.
    private static let configJSON = #"""
        {
         "model_type": "deepseekocr_2",
         "tile_tag": "2D",
         "vision_config": {
          "image_size": 1024,
          "model_type": "vision",
          "width": {"qwen2-0-5b": {"dim": 896}}
         },
         "projector_config": {"input_dim": 896, "n_embed": 32, "projector_type": "linear"},
         "language_config": {
          "vocab_size": 32,
          "hidden_size": 32,
          "intermediate_size": 64,
          "num_hidden_layers": 1,
          "num_attention_heads": 4,
          "num_key_value_heads": 4,
          "max_position_embeddings": 32,
          "lm_head": true
         }
        }
        """#
}
