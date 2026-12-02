'use client'

import { ChevronDown } from 'lucide-react'
import { useId, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'

import { ModelPicker } from '@/components/controls/ModelPicker'
import { GenerationPreferences } from '@/components/preferences/GenerationPreferences'
import {
  NumberField,
  PreferencePage,
  PreferenceRow,
  PreferenceSection,
  TextField,
} from '@/components/preferences/PreferenceFields'
import { modelKey, orderedLanguageChoices, providerName } from '@/lib/translation'
import type {
  AnalysisSettings,
  LanguageChoice,
  Model,
  ProviderPreference,
  TranslationConfig as TranslationSettings,
} from '@koharu/bridge/protocol'
import { Badge } from '@koharu/ui/components/badge'
import { Popover, PopoverContent, PopoverTrigger } from '@koharu/ui/components/popover'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@koharu/ui/components/select'
import { Switch } from '@koharu/ui/components/switch'
import { Textarea } from '@koharu/ui/components/textarea'

export function TranslationPreferences({
  value,
  modelChoices,
  providers,
  languages,
  onChange,
}: {
  value: TranslationSettings
  modelChoices: Model[]
  providers: ProviderPreference[]
  languages: LanguageChoice[]
  onChange: (value: TranslationSettings) => void
}) {
  const { t } = useTranslation()
  const [modelOpen, setModelOpen] = useState(false)
  const selected =
    modelChoices.find((candidate) => modelKey(candidate) === modelKey(value.model)) ?? null
  const current: Model = selected ?? {
    ...value.model,
    model: value.model.model ?? null,
    name: value.model.model ?? providerName(providers, value.model.provider),
    quantizations: [],
    vision: value.model.vision ?? false,
    reasoning: value.model.reasoning ?? false,
  }
  const choices = selected ? modelChoices : [current, ...modelChoices]
  const quantization =
    current.quantizations.find((quantization) => quantization.id === value.model.quantization) ??
    current.quantizations[0]
  const languageChoices = useMemo(() => orderedLanguageChoices(languages), [languages])
  return (
    <PreferencePage
      title={t('settings.translation.title')}
      description={t('settings.translation.description')}
    >
      <PreferenceSection
        title={t('settings.translation.model')}
        description={t('settings.translation.modelDescription')}
      >
        <PreferenceRow
          title={t('settings.translation.translationModel')}
          description={t('settings.translation.translationModelDescription')}
        >
          <Popover open={modelOpen} onOpenChange={setModelOpen}>
            <PopoverTrigger
              type='button'
              aria-label={t('settings.translation.translationModel')}
              className='flex h-9 w-full min-w-0 items-center justify-between gap-2 rounded-lg border border-input bg-transparent px-2.5 text-[11px] transition-colors outline-none hover:bg-foreground/[0.03] focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50'
            >
              <span className='min-w-0 flex-1 text-left'>
                <ModelLabel
                  model={current}
                  providers={providers}
                  quantization={quantization?.name ?? value.model.quantization}
                />
              </span>
              <ChevronDown className='size-3.5 shrink-0 text-muted-foreground' />
            </PopoverTrigger>
            <PopoverContent
              align='start'
              sideOffset={4}
              className='w-(--anchor-width) min-w-64 gap-0 overflow-hidden rounded-xl border border-border/50 p-1 shadow-sm ring-0'
            >
              <ModelPicker
                value={value.model}
                models={choices}
                providers={providers}
                onBack={() => setModelOpen(false)}
                onSelect={(model) => {
                  onChange({
                    ...value,
                    model,
                  })
                  setModelOpen(false)
                }}
              />
            </PopoverContent>
          </Popover>
        </PreferenceRow>
      </PreferenceSection>

      <GenerationPreferences
        value={value.generation}
        onChange={(generation) => onChange({ ...value, generation })}
      />

      <PreferenceSection
        title={t('settings.translation.requests')}
        description={t('settings.translation.requestsDescription')}
      >
        <PreferenceRow
          title={t('settings.translation.imagesPerRequest')}
          description={t('settings.translation.imagesPerRequestDescription')}
        >
          <NumberField
            label={t('settings.translation.imagesPerRequest')}
            value={value.images_per_request ?? 1}
            min={1}
            max={32}
            step={1}
            placeholder='1'
            onChange={(images) =>
              onChange({ ...value, images_per_request: Math.round(images ?? 1) })
            }
          />
        </PreferenceRow>
        <PreferenceRow
          title={t('settings.translation.maxLinesPerRequest')}
          description={t('settings.translation.maxLinesPerRequestDescription')}
        >
          <NumberField
            label={t('settings.translation.maxLinesPerRequest')}
            value={value.max_lines_per_request ?? null}
            min={1}
            step={1}
            placeholder={t('settings.translation.noLimit')}
            onChange={(lines) =>
              onChange({
                ...value,
                max_lines_per_request: lines === null ? null : Math.round(lines),
              })
            }
          />
        </PreferenceRow>
      </PreferenceSection>

      <AnalysisPreferences
        value={value.analysis ?? {}}
        modelChoices={modelChoices}
        onChange={(analysis) => onChange({ ...value, analysis })}
      />

      <PreferenceSection title={t('settings.translation.output')}>
        <PreferenceRow
          title={t('model.targetLanguage')}
          description={t('settings.translation.targetLanguageDescription')}
        >
          <Select
            value={value.target_language}
            items={Object.fromEntries(
              languageChoices.map((language) => [language.tag, language.name]),
            )}
            onValueChange={(target_language) =>
              target_language && onChange({ ...value, target_language })
            }
          >
            <SelectTrigger
              aria-label={t('model.targetLanguage')}
              className='h-8 w-full text-[11px]'
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {languageChoices.map((language) => (
                <SelectItem key={language.tag} value={language.tag}>
                  {language.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </PreferenceRow>
        <PreferenceRow
          title={t('model.instructions')}
          description={t('settings.translation.instructionsDescription')}
          align='start'
        >
          <Textarea
            aria-label={t('settings.translation.instructionsLabel')}
            value={value.instructions ?? ''}
            className='field-sizing-fixed min-h-24 resize-y overflow-y-auto text-[12px] leading-5'
            placeholder={t('settings.translation.instructionsPlaceholder')}
            onChange={(event) =>
              onChange({ ...value, instructions: event.currentTarget.value || null })
            }
          />
        </PreferenceRow>
      </PreferenceSection>
    </PreferencePage>
  )
}

function ModelLabel({
  model,
  providers,
  quantization,
}: {
  model: Model
  providers: ProviderPreference[]
  quantization: string | null | undefined
}) {
  return (
    <span className='flex min-w-0 items-center gap-2'>
      <Badge variant='outline' className='shrink-0 px-1.5 py-0 text-[9px] font-medium'>
        {providerName(providers, model.provider)}
      </Badge>
      <span className='truncate'>
        {model.name}
        {quantization && <span className='text-muted-foreground'> · {quantization}</span>}
      </span>
    </span>
  )
}

/** Reading the pages with a vision model before they are translated. */
function AnalysisPreferences({
  value,
  modelChoices,
  onChange,
}: {
  value: AnalysisSettings
  modelChoices: Model[]
  onChange: (value: AnalysisSettings) => void
}) {
  const { t } = useTranslation()
  const suggestions = useId()
  const enabled = value.enabled ?? true
  // The models the OpenAI-compatible server lists are what it can read pages with, if they see
  // pictures; any other name can still be typed.
  const names = useMemo(
    () =>
      Array.from(
        new Set(
          modelChoices
            .filter((choice) => choice.provider === 'openai-compatible' && choice.model)
            .map((choice) => choice.model as string),
        ),
      ),
    [modelChoices],
  )
  const blankToNull = (text: string) => (text.trim() === '' ? null : text)
  return (
    <PreferenceSection
      title={t('settings.translation.analysis')}
      description={t('settings.translation.analysisDescription')}
    >
      <PreferenceRow
        title={t('settings.translation.analysisEnabled')}
        description={t('settings.translation.analysisEnabledDescription')}
      >
        <div className='flex h-8 items-center justify-end'>
          <Switch
            aria-label={t('settings.translation.analysisEnabled')}
            checked={enabled}
            onCheckedChange={(checked) => onChange({ ...value, enabled: checked })}
          />
        </div>
      </PreferenceRow>
      <PreferenceRow
        title={t('settings.translation.analysisModel')}
        description={t('settings.translation.analysisModelDescription')}
        align='start'
      >
        <div className='grid gap-2'>
          <TextField
            label={t('settings.translation.analysisModel')}
            value={value.model ?? ''}
            list={suggestions}
            disabled={!enabled}
            placeholder={t('settings.translation.analysisModelPlaceholder')}
            onChange={(model) => onChange({ ...value, model: blankToNull(model) })}
          />
          <TextField
            label={t('settings.translation.analysisFallbackModel')}
            value={value.fallback_model ?? ''}
            list={suggestions}
            disabled={!enabled}
            placeholder={t('settings.translation.analysisFallbackPlaceholder')}
            onChange={(model) => onChange({ ...value, fallback_model: blankToNull(model) })}
          />
          <datalist id={suggestions}>
            {names.map((name) => (
              <option key={name} value={name} />
            ))}
          </datalist>
        </div>
      </PreferenceRow>
      <PreferenceRow
        title={t('settings.translation.analysisImagesPerRequest')}
        description={t('settings.translation.analysisImagesPerRequestDescription')}
      >
        <NumberField
          label={t('settings.translation.analysisImagesPerRequest')}
          value={value.images_per_request ?? null}
          min={1}
          max={64}
          step={1}
          disabled={!enabled}
          placeholder={t('settings.translation.analysisImagesDefault')}
          onChange={(images) =>
            onChange({
              ...value,
              images_per_request: images === null ? null : Math.round(images),
            })
          }
        />
      </PreferenceRow>
    </PreferenceSection>
  )
}
