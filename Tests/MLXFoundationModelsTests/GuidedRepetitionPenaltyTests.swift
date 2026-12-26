// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXFoundationModels

// MARK: - Fixture

/// Byte-fallback tokenizer: token id = byte value as a `<0xNN>` piece, 255 = EOS.
private struct PenaltyByteTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.utf8.map(Int.init) }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(bytes: tokenIds.filter { $0 != 255 }.map(UInt8.init), encoding: .utf8) ?? ""
    }
    func convertTokenToId(_ token: String) -> Int? {
        if token == "<eos>" { return 255 }
        guard token.hasPrefix("<0x"), token.hasSuffix(">"), token.count == 6 else { return nil }
        return Int(token.dropFirst(3).dropLast(), radix: 16)
    }
    func convertIdToToken(_ id: Int) -> String? {
        if id == 255 { return "<eos>" }
        return id >= 0 && id < 255 ? String(format: "<0x%02X>", id) : nil
    }
    var bosToken: String? { nil }
    var eosToken: String? { "<eos>" }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

/// Returns fixed prompt tokens that contain `A`, so a repetition penalty
/// lowers `A` from the first sampled token on.
private struct FixedPromptProcessor: UserInputProcessor {
    func prepare(input: UserInput) async throws -> LMInput {
        LMInput(tokens: MLXArray([Int32(65), 1, 2]))
    }
}

/// Fixed logits: `A` slightly above `B`, whitespace strongly below the rest,
/// and EOS high so generation ends as soon as the grammar allows it.
private final class PreferAModel: Module, MLXLMCommon.LanguageModel {
    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult { .tokens(input.text) }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] { [] }

    func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let count = input.tokens.size
        var row = [Float](repeating: 0, count: 256)
        for whitespace in [9, 10, 13, 32] { row[whitespace] = -10 }
        row[65] = 1.0
        row[66] = 0.9
        row[255] = 5
        let rows = Array(repeating: row, count: count).flatMap { $0 }
        return LMOutput(logits: MLXArray(rows).reshaped(1, count, 256))
    }
}

/// Counts loader calls across model instances that share one identifier.
private final class LoadCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    func increment() { lock.withLock { count += 1 } }
    var value: Int { lock.withLock { count } }
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private func makePenaltyModel(
    id: String, repetitionPenalty: Float?, counter: LoadCounter
) -> MLXLanguageModel {
    let load: MLXLanguageModel.ProgressContainerLoader = { configuration, _ in
        counter.increment()
        let tokenizer = PenaltyByteTokenizer()
        return ModelContainer(
            context: ModelContext(
                configuration: configuration, model: PreferAModel(),
                processor: FixedPromptProcessor(), tokenizer: tokenizer))
    }
    let location: @Sendable (String) -> URL = { _ in FileManager.default.temporaryDirectory }
    if let repetitionPenalty {
        return MLXLanguageModel(
            configuration: ModelConfiguration(id: id),
            capabilities: [.guidedGeneration],
            configurationResolver: DefaultConfigurationResolver(),
            prefillStepSize: nil,
            repetitionPenalty: repetitionPenalty,
            weightsLocation: location,
            progress: .init(),
            load: load)
    }
    return MLXLanguageModel(
        configuration: ModelConfiguration(id: id),
        capabilities: [.guidedGeneration],
        weightsLocation: location,
        load: load)
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private func pickSchema() throws -> GenerationSchema {
    let key = DynamicGenerationSchema(name: "Key", anyOf: ["A", "B"])
    let root = DynamicGenerationSchema(
        name: "Pick", properties: [.init(name: "key", schema: key)])
    return try GenerationSchema(root: root, dependencies: [])
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private func pick(with model: MLXLanguageModel) async throws -> String {
    let session = LanguageModelSession(model: model, instructions: nil)
    let response = try await session.respond(
        to: "Pick a key.", schema: try pickSchema(), includeSchemaInPrompt: false,
        // Guided generation follows the request's sampling; the likeliest token is what is compared.
        options: GenerationOptions(temperature: 0))
    return try response.content.value(String.self, forProperty: "key")
}

// MARK: - Tests

// Nested under the serialized `FoundationModelsCacheTests` parent so a key-agnostic
// `evictAll()` in the eviction suite cannot drop the shared container mid-test.
extension FoundationModelsCacheTests {

    @Suite("Guided repetition penalty")
    struct GuidedRepetitionPenalty {

        /// Through `LanguageModelSession`, a penalty on the model instance changes
        /// which schema-valid token the standalone schema path chooses, `nil`
        /// keeps the baseline, and instances sharing an identifier reuse one
        /// loaded container.
        @Test func penaltyChangesTheChosenSchemaValidToken() async throws {
            guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
            let id = "guided-penalty-\(UUID().uuidString)"
            let counter = LoadCounter()

            let baseline = try await pick(
                with: makePenaltyModel(id: id, repetitionPenalty: nil, counter: counter))
            let penalized = try await pick(
                with: makePenaltyModel(id: id, repetitionPenalty: 1.5, counter: counter))
            let again = try await pick(
                with: makePenaltyModel(id: id, repetitionPenalty: nil, counter: counter))

            #expect(baseline == "A")
            #expect(penalized == "B")
            #expect(again == "A")
            #expect(counter.value == 1)
        }

        @Test func existingInitializersStoreNoPenalty() {
            guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
            #expect(makeStubModel("org/repo").repetitionPenalty == nil)
            let model = MLXLanguageModel(
                configuration: ModelConfiguration(id: "org/repo"),
                capabilities: [.guidedGeneration],
                configurationResolver: DefaultConfigurationResolver(),
                prefillStepSize: nil,
                repetitionPenalty: 1.3,
                weightsLocation: { _ in URL(fileURLWithPath: "/tmp") },
                load: stubLoad())
            #expect(model.repetitionPenalty == 1.3)
        }
    }

}

#endif
