// Copyright © 2026 Apple Inc.

import CoreImage
import CoreImage.CIFilterBuiltins
import Foundation
import IntegrationTestHelpers
import MLX
import MLXHuggingFace
import MLXNN
import MLXVLM
import Testing
import Tokenizers

@testable import MLXLMCommon

private let unlimitedOCR2Directory: URL? = {
    guard
        let directory = hfSnapshotDir(
            modelId: VLMRegistry.unlimitedOCR2EightBit.name,
            revision: "455c2df42a9df93fe4fbd945784d635d74b6261c")
    else { return nil }

    // The pinned checkpoint has one weights file. The Hub can cache metadata separately.
    let requiredFiles = [
        "config.json", "model.safetensors", "processor_config.json",
        "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
    ]
    return requiredFiles.allSatisfy {
        FileManager.default.isReadableFile(atPath: directory.appending(path: $0).path)
    } ? directory : nil
}()

extension ModelLoadingSuite {
    @Suite(
        .serialized,
        .timeLimit(.minutes(15)),
        .enabled(if: unlimitedOCR2Directory != nil))
    struct UnlimitedOCR2IntegrationTests {}
}

extension ModelLoadingSuite.UnlimitedOCR2IntegrationTests {
    /// Check both directions against the unquantized module's parameter tree.
    @Test
    func sanitizeCoversExactlyTheModuleParameters() async throws {
        let directory = try #require(unlimitedOCR2Directory)
        let differences = try await TestModelManager.shared.load(
            "unlimited-ocr-2-coverage", ModelConfiguration(directory: directory)
        ) {
            let config = try JSONDecoder().decode(
                DeepseekOCRConfiguration.self,
                from: Data(contentsOf: directory.appending(path: "config.json")))
            let model = UnlimitedOCR(config)
            let modelKeys = Set(model.parameters().flattened().map(\.0))
            let names = try safetensorWeightURLs(in: directory).flatMap {
                try safetensorSpansInFileOrder(url: $0).map(\.name)
            }
            let placeholder = zeros([1, 1])
            let weights = Dictionary(uniqueKeysWithValues: names.map { ($0, placeholder) })
            let sanitized = model.sanitize(weights: weights)
            let loadable = Set(
                sanitized.keys.filter { key in
                    for suffix in [".scales", ".biases"] where key.hasSuffix(suffix) {
                        let weight = String(key.dropLast(suffix.count)) + ".weight"
                        if modelKeys.contains(weight) { return false }
                    }
                    return true
                })
            return (
                unused: loadable.subtracting(modelKeys).sorted(),
                missing: modelKeys.subtracting(loadable).sorted()
            )
        }

        #expect(differences.unused.isEmpty)
        #expect(differences.missing.isEmpty)
    }

    @Test
    func strictlyLoadsAndRunsTwoChatTurns() async throws {
        let directory = try #require(unlimitedOCR2Directory)
        let container = try await TestModelManager.shared.load(
            "unlimited-ocr-2", ModelConfiguration(directory: directory)
        ) {
            // The normal VLM loader applies the checkpoint with verify: [.all].
            try await VLMModelFactory.shared.loadContainer(
                from: directory, using: #huggingFaceTokenizerLoader())
        }
        #expect(await container.perform { $0.model is UnlimitedOCR })

        let session = ChatSession(
            container,
            generateParameters: GenerateParameters(maxTokens: 32, temperature: 0),
            processing: .init())
        let prompt = VLMRegistry.unlimitedOCR2EightBit.defaultPrompt
        _ = try await session.respond(to: prompt, image: .ciImage(try page("First invoice")))
        let second = try await session.respond(
            to: prompt, image: .ciImage(try page("Second invoice")))
        #expect(!second.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }

    private func page(_ text: String) throws -> CIImage {
        let textFilter = CIFilter.textImageGenerator()
        textFilter.text = text
        textFilter.fontName = "Helvetica"
        textFilter.fontSize = 64
        let letters = try #require(textFilter.outputImage)
        let ink = CIImage(color: .black).cropped(to: letters.extent)
            .applyingFilter(
                "CISourceInCompositing", parameters: [kCIInputBackgroundImageKey: letters])
        let paper = VisionTestImages.solidColor(.white, size: 640)
        return ink.transformed(
            by: .init(translationX: 64 - letters.extent.minX, y: 480 - letters.extent.minY)
        ).composited(over: paper)
    }
}
