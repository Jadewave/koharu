'use client'

import { Eraser, FileText, Search } from 'lucide-react'
import { useTranslation } from 'react-i18next'

import {
  defaultEditPrompt,
  defaultModel,
  modelNames,
  modelOptions,
  replaceStage,
  stageModel,
  type ModelName,
  type ModelStage,
  type PipelineModel,
} from '@/components/preferences/models'
import {
  NumberField,
  PreferencePage,
  PreferenceRow,
  PreferenceSection,
  TextField,
} from '@/components/preferences/PreferenceFields'
import type { InpaintScope, PipelineConfig } from '@koharu/bridge/protocol'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@koharu/ui/components/select'

const inpaintScopes = ['all', 'no-sfx', 'dialogue', 'free-text'] as const satisfies ReadonlyArray<InpaintScope>

const stages = [
  ['detection', Search],
  ['ocr', FileText],
  ['inpainting', Eraser],
] as const satisfies ReadonlyArray<readonly [ModelStage, typeof Search]>

export function PipelinePreferences({
  value,
  onChange,
}: {
  value: PipelineConfig
  onChange: (value: PipelineConfig) => void
}) {
  const { t } = useTranslation()
  return (
    <PreferencePage
      title={t('settings.pipeline.title')}
      description={t('settings.pipeline.description')}
    >
      <PreferenceSection title={t('settings.pipeline.processing')}>
        {stages.map(([stage, Icon]) => {
          const model = stageModel(value, stage)
          const title = t(`settings.pipeline.stages.${stage}.title`)
          return (
            <PreferenceRow
              key={stage}
              title={title}
              description={t(`settings.pipeline.stages.${stage}.description`)}
              align='start'
            >
              <div className='grid gap-3'>
                <div className='flex items-center gap-2'>
                  <Icon className='size-3.5 shrink-0 text-muted-foreground' />
                  <Select
                    value={model.model}
                    items={Object.fromEntries(
                      modelOptions[stage].map((name) => [name, modelNames[name]]),
                    )}
                    onValueChange={(name) => {
                      if (name) {
                        onChange(replaceStage(value, stage, defaultModel(name as ModelName)))
                      }
                    }}
                  >
                    <SelectTrigger
                      aria-label={t('settings.pipeline.modelLabel', { stage: title })}
                      className='h-8 min-w-0 flex-1 text-[11px]'
                    >
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {modelOptions[stage].map((name) => (
                        <SelectItem key={name} value={name}>
                          {modelNames[name]}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
                <ModelOptions
                  model={model}
                  onChange={(next) => onChange(replaceStage(value, stage, next))}
                />
              </div>
            </PreferenceRow>
          )
        })}
        <PreferenceRow
          title={t('settings.pipeline.inpaintScope.title')}
          description={t('settings.pipeline.inpaintScope.description')}
        >
          <Select
            value={value.inpaint_scope ?? 'all'}
            items={Object.fromEntries(
              inpaintScopes.map((scope) => [scope, t(`settings.pipeline.inpaintScope.${scope}`)]),
            )}
            onValueChange={(scope) => {
              if (scope) {
                onChange({ ...value, inpaint_scope: scope as InpaintScope })
              }
            }}
          >
            <SelectTrigger
              aria-label={t('settings.pipeline.inpaintScope.title')}
              className='h-8 min-w-0 text-[11px]'
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {inpaintScopes.map((scope) => (
                <SelectItem key={scope} value={scope}>
                  {t(`settings.pipeline.inpaintScope.${scope}`)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </PreferenceRow>
      </PreferenceSection>
    </PreferencePage>
  )
}

function ModelOptions({
  model,
  onChange,
}: {
  model: PipelineModel
  onChange: (model: PipelineModel) => void
}) {
  const { t } = useTranslation()
  switch (model.model) {
    case 'koharu-layout-highres':
      return (
        <div className='grid grid-cols-4 gap-2'>
          <NumberField
            label={t('settings.pipeline.options.textThreshold')}
            value={model.text_threshold ?? null}
            min={0}
            max={1}
            step={0.05}
            onChange={(text_threshold) => onChange({ ...model, text_threshold })}
          />
          <NumberField
            label={t('settings.pipeline.options.onomatopoeiaThreshold')}
            value={model.onomatopoeia_threshold ?? null}
            min={0}
            max={1}
            step={0.05}
            onChange={(onomatopoeia_threshold) => onChange({ ...model, onomatopoeia_threshold })}
          />
          <NumberField
            label={t('settings.pipeline.options.bubbleThreshold')}
            value={model.bubble_threshold ?? null}
            min={0}
            max={1}
            step={0.05}
            onChange={(bubble_threshold) => onChange({ ...model, bubble_threshold })}
          />
          <NumberField
            label={t('settings.pipeline.options.panelThreshold')}
            value={model.panel_threshold ?? null}
            min={0}
            max={1}
            step={0.05}
            onChange={(panel_threshold) => onChange({ ...model, panel_threshold })}
          />
        </div>
      )
    case 'koharu-layout-rfdetr-seg-2xl':
      return (
        <div className='grid grid-cols-3 gap-2'>
          <NumberField
            label={t('settings.pipeline.options.textThreshold')}
            value={model.text_threshold ?? null}
            min={0}
            max={1}
            step={0.05}
            onChange={(text_threshold) => onChange({ ...model, text_threshold })}
          />
          <NumberField
            label={t('settings.pipeline.options.bubbleThreshold')}
            value={model.bubble_threshold ?? null}
            min={0}
            max={1}
            step={0.05}
            onChange={(bubble_threshold) => onChange({ ...model, bubble_threshold })}
          />
          <NumberField
            label={t('settings.pipeline.options.panelThreshold')}
            value={model.panel_threshold ?? null}
            min={0}
            max={1}
            step={0.05}
            onChange={(panel_threshold) => onChange({ ...model, panel_threshold })}
          />
        </div>
      )
    case 'flux3-klein':
    case 'qwen-image':
    case 'qwen-image-uncensored':
    case 'ideogram-4.6':
      return (
        <TextField
          label={t('settings.pipeline.options.prompt')}
          value={model.prompt ?? defaultEditPrompt}
          onChange={(prompt) => onChange({ ...model, prompt })}
        />
      )
    case 'paddleocr-vl-1.6':
    case 'manga-ocr-ar':
    case 'baberu-ocr':
    case 'hayai-ocr':
    case 'pp-ocrv6-manga':
    case 'lama':
      return null
  }
}
