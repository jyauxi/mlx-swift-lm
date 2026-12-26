// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import MLXScriptedLM
import Testing

@testable import MLXLMCommon

/// Cache-less model that returns well-formed logits until forward call `failAtCall`
/// (1-based), then returns `malformed(sequenceLength)` instead.
private final class FailingLogitsModel: Module, LanguageModel, KVCacheDimensionProvider {
    let vocabularySize: Int
    let failAtCall: Int
    let malformed: @Sendable (Int) -> MLXArray
    let prefillReturnsLogits: Bool
    let failsOnce: Bool
    let usesCache: Bool
    private(set) var calls = 0
    var kvHeads: [Int] { usesCache ? [1] : [] }

    init(
        vocabularySize: Int = 100, failAtCall: Int,
        prefillReturnsLogits: Bool = false,
        failsOnce: Bool = false,
        usesCache: Bool = false,
        malformed: @escaping @Sendable (Int) -> MLXArray = { _ in MLXArray([Float]()) }
    ) {
        self.vocabularySize = vocabularySize
        self.failAtCall = failAtCall
        self.prefillReturnsLogits = prefillReturnsLogits
        self.failsOnce = failsOnce
        self.usesCache = usesCache
        self.malformed = malformed
        super.init()
    }

    func prepare(
        _ input: LMInput, cache: [KVCache], state _: LMOutput.State?, prefill _: PrefillParameters
    ) throws -> PrepareResult {
        guard prefillReturnsLogits else { return .tokens(input.text) }
        return .logits(LMOutput(logits: self(input.text.tokens[.newAxis], cache: nil)))
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        calls += 1
        let tokenIds = inputs.reshaped(-1).asArray(Int.self)
        // A cache-backed model advances its cache on every pass, the failing one included.
        if let layer = cache?.first {
            let rows = MLXArray.zeros([1, 1, tokenIds.count, 4])
            _ = layer.update(keys: rows, values: rows)
        }
        if failsOnce ? calls == failAtCall : calls >= failAtCall {
            return malformed(tokenIds.count)
        }
        var logits = [Float](repeating: -100, count: tokenIds.count * vocabularySize)
        for (position, token) in tokenIds.enumerated() {
            logits[position * vocabularySize + (token * 31 + 7) % vocabularySize] = 100
        }
        return MLXArray(logits, [1, tokenIds.count, vocabularySize])
    }
}

@Suite("Token selection error", .serialized)
struct TokenSelectionErrorTests {

    private let prompt: [Int32] = [0, 7, 24]

    private func isMalformed(_ error: any Error) -> Bool {
        if case .malformedLogits = error as? TokenSelectionError { return true }
        return false
    }

    @Test func validateAcceptsWellFormedLogits() throws {
        try TokenSelectionError.validate(MLXArray.zeros([1, 3, 10]))
        try TokenSelectionError.validate(MLXArray.zeros([1, 3, 10]), positions: 3)
    }

    @Test func validateRejectsEmptyWrongRankAndShortLogits() {
        #expect(throws: TokenSelectionError.self) {
            try TokenSelectionError.validate(MLXArray([Float]()))
        }
        #expect(throws: TokenSelectionError.self) {
            try TokenSelectionError.validate(MLXArray.zeros([1, 10]))
        }
        #expect(throws: TokenSelectionError.self) {
            try TokenSelectionError.validate(MLXArray.zeros([1, 0, 10]))
        }
        let short = TokenSelectionError.malformedLogits(shape: [1, 2, 10], requiredPositions: 3)
        #expect(throws: short) {
            try TokenSelectionError.validate(MLXArray.zeros([1, 2, 10]), positions: 3)
        }
    }

    @Test(arguments: [false, true])
    func prefillThrows(prefillReturnsLogits: Bool) {
        let model = FailingLogitsModel(failAtCall: 1, prefillReturnsLogits: prefillReturnsLogits)
        #expect(throws: TokenSelectionError.self) {
            _ = try TokenIterator(
                input: LMInput(tokens: MLXArray(prompt)), model: model,
                parameters: GenerateParameters(maxTokens: 8, temperature: 0))
        }
    }

    @Test func iteratorStopsAndRecordsTheFailure() throws {
        let model = FailingLogitsModel(failAtCall: 4)
        var iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt)), model: model,
            parameters: GenerateParameters(maxTokens: 8, temperature: 0))
        var tokens = [Int]()
        while let token = iterator.next() { tokens.append(token) }
        #expect(tokens.count == 2)
        #expect(iterator.tokenSelectionFailure != nil)
        #expect(iterator.next() == nil)
    }

    @Test func lowLevelLoopEndsEarly() async throws {
        let model = FailingLogitsModel(failAtCall: 4)
        let processor = TestInputProcessor()
        let context = ModelContext(
            configuration: processor.configuration, model: model,
            processor: processor, tokenizer: processor.tokenizer)
        var tokens = [Int]()
        for await generation in try generateTokens(
            input: LMInput(tokens: MLXArray(prompt)),
            parameters: GenerateParameters(maxTokens: 8, temperature: 0),
            context: context
        ) {
            if let token = generation.token { tokens.append(token) }
        }
        #expect(tokens.count < 8)
    }

    @Test func chatSessionThrowsInsteadOfFinishing() async throws {
        let model = FailingLogitsModel(failAtCall: 4)
        let processor = TestInputProcessor()
        let context = ModelContext(
            configuration: processor.configuration, model: model,
            processor: processor, tokenizer: processor.tokenizer)
        let session = ChatSession(
            context, generateParameters: GenerateParameters(maxTokens: 8, temperature: 0))
        await #expect(throws: TokenSelectionError.self) {
            _ = try await session.respond(to: "hello")
        }
    }

    @Test func chatSessionRecoversOnTheNextReply() async throws {
        let model = FailingLogitsModel(failAtCall: 4, failsOnce: true, usesCache: true)
        let processor = TestInputProcessor()
        let context = ModelContext(
            configuration: processor.configuration, model: model,
            processor: processor, tokenizer: processor.tokenizer)
        let session = ChatSession(
            context, generateParameters: GenerateParameters(maxTokens: 8, temperature: 0))
        await #expect(throws: TokenSelectionError.self) {
            _ = try await session.respond(to: "hello")
        }
        // The failed pass was rolled back, so the next reply starts from a rebuilt cache.
        let reply = try await session.respond(to: "hello again")
        #expect(!reply.isEmpty)
    }

    /// A main model whose verification pass returns one position fewer than it was fed: a
    /// non-empty tensor that is too short for speculative verification.
    @Test(arguments: [false, true])
    func speculativeVerificationRejectsShortLogits(withProcessor: Bool) throws {
        let main = FailingLogitsModel(failAtCall: 2) { count in
            MLXArray.zeros([1, Swift.max(count - 1, 1), 100])
        }
        let draft = FailingLogitsModel(failAtCall: .max)
        var iterator = try SpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray(prompt)),
            mainModel: main, draftModel: draft,
            parameters: GenerateParameters(
                maxTokens: 8, temperature: 0,
                repetitionPenalty: withProcessor ? 1.1 : nil),
            numDraftTokens: 2)
        var tokens = [Int]()
        while let token = iterator.next() { tokens.append(token) }
        // Every streaming caller finalizes, after a failure too.
        iterator.finalizeGeneration()
        #expect(iterator.tokenSelectionFailure != nil)
        #expect(tokens.count < 8)
    }

    @Test func speculativeDraftRejectsEmptyLogits() throws {
        let main = FailingLogitsModel(failAtCall: .max)
        let draft = FailingLogitsModel(failAtCall: 2)
        var iterator = try SpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray(prompt)),
            mainModel: main, draftModel: draft,
            parameters: GenerateParameters(maxTokens: 8, temperature: 0),
            numDraftTokens: 2)
        var tokens = [Int]()
        while let token = iterator.next() { tokens.append(token) }
        // Every streaming caller finalizes, after a failure too.
        iterator.finalizeGeneration()
        #expect(iterator.tokenSelectionFailure != nil)
        #expect(tokens.isEmpty)
    }

    /// The prompt repeats the model's own token cycle, so lookup proposes from the first step
    /// and the failing call is a verification pass, with and without a logit processor.
    @Test(arguments: [false, true])
    func promptLookupStopsAndRecordsTheFailure(withProcessor: Bool) throws {
        var cycle: [Int32] = [0]
        while cycle.count < 60 { cycle.append((cycle.last! * 31 + 7) % 100) }
        let main = FailingLogitsModel(failAtCall: 2, usesCache: true)
        var iterator = try PromptLookupTokenIterator(
            input: LMInput(tokens: MLXArray(cycle)), model: main,
            parameters: GenerateParameters(
                maxTokens: 8, temperature: 0,
                repetitionPenalty: withProcessor ? 1.0001 : nil),
            configuration: .init(
                maxDraftTokens: 3, maxNGramLength: 2, minNGramLength: 1,
                minimumOccurrences: 1, minimumConfidence: 0, adaptive: false))
        var tokens = [Int]()
        while let token = iterator.next() { tokens.append(token) }
        #expect(iterator.tokenSelectionFailure != nil)
        #expect(iterator.lookupMissCount == 0)
        #expect(tokens.isEmpty)
        iterator.finish()
        #expect(iterator.next() == nil)
    }

    @Test func speculativePrefillThrows() {
        let main = FailingLogitsModel(failAtCall: 1, prefillReturnsLogits: true)
        let draft = FailingLogitsModel(failAtCall: .max)
        #expect(throws: TokenSelectionError.self) {
            _ = try SpeculativeTokenIterator(
                input: LMInput(tokens: MLXArray(prompt)),
                mainModel: main, draftModel: draft,
                parameters: GenerateParameters(maxTokens: 8, temperature: 0),
                numDraftTokens: 2)
        }
    }
}
