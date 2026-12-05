//
//  UnlimitedOCR.swift
//  mlx-swift-lm
//
//  Unlimited-OCR delta over DeepSeek-OCR: native model_type registration and
//  Reference Sliding Window Attention (R-SWA) via RingSlidingKVCache.
//  Port of mlx_vlm.models.unlimited_ocr (config + unlimitedocr + processor).
//

import Foundation
import MLXLMCommon

/// Configuration for Unlimited-OCR HF packs (`model_type`: `unlimited-ocr` /
/// `unlimited_ocr`). Same JSON schema as DeepSeek-OCR plus R-SWA window fields.
public typealias UnlimitedOCRConfiguration = DeepseekOCRConfiguration

/// Processor configuration for Unlimited-OCR packs: the same
/// `preprocessor_config.json` schema as DeepSeek-OCR.
public typealias UnlimitedOCRProcessorConfiguration = DeepseekOCRProcessorConfiguration

extension DeepseekOCRProcessor {
    /// The Unlimited-OCR processor: the DeepSeek-OCR pipeline with Unlimited's two pack rules.
    ///
    /// One bare `<image>` whatever the page count (`prompt_utils.py:93`), and a 32-tile gundam
    /// cap (`processing_unlimitedocr.py:175`).
    public static func unlimited(
        _ config: UnlimitedOCRProcessorConfiguration, tokenizer: any Tokenizer
    ) -> DeepseekOCRProcessor {
        unlimited(config, tokenizer: tokenizer, pageLayout: config.pageLayout ?? false)
    }

    /// `max_crops or (16 if page_layout else 32)`; the pack's `page_layout` and `max_crops`
    /// win over the defaults.
    private static func unlimited(
        _ config: UnlimitedOCRProcessorConfiguration, tokenizer: any Tokenizer, pageLayout: Bool
    ) -> DeepseekOCRProcessor {
        DeepseekOCRProcessor(
            config, tokenizer: tokenizer, imagePlaceholder: .single,
            defaultMaxNumTiles: config.maxCrops
                ?? (pageLayout ? unlimited2MaxNumTiles : unlimitedMaxNumTiles),
            pageLayout: pageLayout)
    }

    /// Unlimited-OCR-2's tile cap (`max_crops`, 16 under the page layout).
    public static let unlimited2MaxNumTiles = 16

    /// The Unlimited-OCR-2 processor: Unlimited-OCR's with the page layout on unless the pack
    /// says otherwise, `<PAGE><image>` per page and a 16-tile cap (`processing_unlimitedocr.py`
    /// `from_pretrained` sets `page_layout` for a DASH pack).
    public static func unlimited2(
        _ config: UnlimitedOCRProcessorConfiguration, tokenizer: any Tokenizer
    ) -> DeepseekOCRProcessor {
        unlimited(config, tokenizer: tokenizer, pageLayout: config.pageLayout ?? true)
    }
}

/// Picks the Unlimited-OCR-2 processor for an Unlimited-OCR pack whose `config.json` carries a
/// DASH `sparse_attention_config`, as `UnlimitedOCRHFProcessor.from_pretrained` turns on
/// `page_layout`. Both generations share `model_type` and processor files.
struct UnlimitedOCR2ProcessorResolver: VLMProcessorLoadingResolver {
    private struct Probe: Decodable {
        struct Sparse: Decodable {
            let trainingStage: String?
            enum CodingKeys: String, CodingKey { case trainingStage = "training_stage" }
        }
        let sparse: Sparse?
        enum CodingKeys: String, CodingKey { case sparse = "sparse_attention_config" }
    }

    func processorType(
        for context: VLMProcessorLoadingContext, declaredProcessorType: String?
    ) throws -> String? {
        guard ["unlimited-ocr", "unlimited_ocr"].contains(context.modelType),
            let probe = try? JSONDecoder().decode(Probe.self, from: context.configurationData),
            probe.sparse?.trainingStage == "dash"
        else { return nil }
        return "UnlimitedOCR2Processor"
    }
}

/// Unlimited-OCR VLM: DeepSeek-OCR weights + R-SWA decode cache.
///
/// Python defaults `sliding_window_size` to 128 when unset; native Unlimited
/// routing always uses `RingSlidingKVCache` (never unbounded
/// `KVCacheSimple`).
///
/// ## Optional n-gram no-repeat
///
/// Upstream Unlimited-OCR / mlx-vlm leave the sliding-window no-repeat n-gram
/// logits processor **off** by default. Opt in by attaching the processor
/// through `GenerationComponents`:
///
/// ```swift
/// let parameters = GenerateParameters(temperature: 0, maxTokens: 8192)
/// let components = GenerationComponents(
///     logitProcessorFactory: { SlidingWindowNoRepeatNGramProcessor.unlimitedOCRSingleImage() }
/// )
/// // multi-page/PDF examples often use .unlimitedOCRMultiPage() (window 1024)
/// ```
///
/// Leaving `components` empty matches Python Unlimited defaults (guard off).
public final class UnlimitedOCR: DeepseekOCR {

    public override func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try makeLayerCaches(
            parameters: parameters, slidingWindowSize: config.resolvedSlidingWindowSize ?? 128)
    }
}
