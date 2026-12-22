import type {
  DetectionModel,
  InpaintingModel,
  OcrModel,
  PipelineConfig,
  Stage,
} from '@koharu/bridge/protocol'

export type PipelineModel = DetectionModel | OcrModel | InpaintingModel
export type ModelStage = Exclude<Stage, 'translation'>
export type ModelName = PipelineModel['model']

export const modelOptions = {
  detection: ['koharu-layout-highres', 'koharu-layout-rfdetr-seg-2xl'],
  ocr: ['paddleocr-vl-1.6', 'manga-ocr-ar', 'baberu-ocr', 'hayai-ocr', 'pp-ocrv6-manga'],
  inpainting: ['lama', 'flux3-klein', 'qwen-image', 'qwen-image-uncensored', 'ideogram-4.6'],
} satisfies Record<ModelStage, ModelName[]>

export const modelNames: Record<ModelName, string> = {
  'koharu-layout-highres': 'Koharu Layout HighRes',
  'koharu-layout-rfdetr-seg-2xl': 'Koharu Layout RF-DETR Seg 2XL',
  'paddleocr-vl-1.6': 'PaddleOCR-VL 1.6',
  'manga-ocr-ar': 'Manga OCR AR',
  'baberu-ocr': 'Baberu OCR',
  'hayai-ocr': 'Hayai OCR',
  'pp-ocrv6-manga': 'PP-OCRv6 Manga',
  lama: 'LaMa',
  'flux3-klein': 'FLUX.3 Klein',
  'qwen-image': 'Qwen-Image 2.1 Turbo',
  'qwen-image-uncensored': 'Qwen-Image 2.1 Uncensored',
  'ideogram-4.6': 'Ideogram 4.6',
}

// The instruction the edit models are given unless the user writes another one. It must match
// `ALL_TEXT_PROMPT` of the inpainting stage, which narrows it to the chosen kind of text.
export const defaultEditPrompt =
  'Remove all the text, including dialogue, sound effects, and handwritten notes.\nLeave speech bubbles empty and keep everything else exactly the same.'

export function defaultModel(model: ModelName): PipelineModel {
  switch (model) {
    case 'koharu-layout-highres':
      return {
        model,
        text_threshold: null,
        onomatopoeia_threshold: null,
        bubble_threshold: null,
        panel_threshold: null,
      }
    case 'koharu-layout-rfdetr-seg-2xl':
      return { model, text_threshold: null, bubble_threshold: null, panel_threshold: null }
    case 'paddleocr-vl-1.6':
    case 'manga-ocr-ar':
    case 'baberu-ocr':
    case 'hayai-ocr':
    case 'pp-ocrv6-manga':
    case 'lama':
      return { model }
    case 'flux3-klein':
    case 'qwen-image':
    case 'qwen-image-uncensored':
    case 'ideogram-4.6':
      return { model, prompt: defaultEditPrompt }
  }
}

export function stageModel(config: PipelineConfig, stage: ModelStage): PipelineModel {
  const selected =
    stage === 'detection' ? config.detection : stage === 'ocr' ? config.ocr : config.inpainting
  if (selected) {
    const profile = config.processor?.[selected.model as keyof typeof config.processor]
    return profile ? ({ model: selected.model, ...profile } as PipelineModel) : selected
  }
  return defaultModel(modelOptions[stage][0]!)
}

export function replaceStage(
  config: PipelineConfig,
  stage: ModelStage,
  model: PipelineModel,
): PipelineConfig {
  switch (stage) {
    case 'detection':
      return {
        ...config,
        detection: model as DetectionModel,
        processor: {
          ...config.processor,
          'koharu-layout-highres':
            model.model === 'koharu-layout-highres'
              ? {
                  text_threshold: model.text_threshold ?? null,
                  onomatopoeia_threshold: model.onomatopoeia_threshold ?? null,
                  bubble_threshold: model.bubble_threshold ?? null,
                  panel_threshold: model.panel_threshold ?? null,
                }
              : (config.processor?.['koharu-layout-highres'] ?? null),
          'koharu-layout-rfdetr-seg-2xl':
            model.model === 'koharu-layout-rfdetr-seg-2xl'
              ? {
                  text_threshold: model.text_threshold ?? null,
                  bubble_threshold: model.bubble_threshold ?? null,
                  panel_threshold: model.panel_threshold ?? null,
                }
              : (config.processor?.['koharu-layout-rfdetr-seg-2xl'] ?? null),
        },
      }
    case 'ocr':
      return { ...config, ocr: model as OcrModel }
    case 'inpainting':
      return {
        ...config,
        inpainting: model as InpaintingModel,
        processor: {
          ...config.processor,
          ...(model.model === 'flux3-klein' ||
          model.model === 'qwen-image' ||
          model.model === 'qwen-image-uncensored' ||
          model.model === 'ideogram-4.6'
            ? { [model.model]: { prompt: model.prompt ?? undefined } }
            : {}),
        },
      }
  }
}
