'use client'

import { ChevronDown } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'

import { ModelPicker } from '@/components/controls/ModelPicker'
import {
  NumberField,
  PreferenceRow,
  PreferenceSection,
} from '@/components/preferences/PreferenceFields'
import { modelKey, providerName } from '@/lib/translation'
import type {
  AnalysisSelection,
  Model,
  ProviderPreference,
} from '@koharu/bridge/protocol'
import { Badge } from '@koharu/ui/components/badge'
import { Popover, PopoverContent, PopoverTrigger } from '@koharu/ui/components/popover'
import { Switch } from '@koharu/ui/components/switch'

const LOCAL_BATCH_PAGES = 4
const HOSTED_BATCH_PAGES = 12
const OVERLAP_PAGES = 2

/** The model that reads the pages before the translation: any local or cloud model, or none. */
export function AnalysisPreferences({
  value,
  modelChoices,
  providers,
  onChange,
}: {
  value: AnalysisSelection | null
  modelChoices: Model[]
  providers: ProviderPreference[]
  onChange: (value: AnalysisSelection | null) => void
}) {
  const { t } = useTranslation()
  const [open, setOpen] = useState(false)
  // Translation services (DeepL, ...) have no named model and cannot read a page.
  const readers = modelChoices.filter((candidate) => candidate.model !== null)
  const selected = value
    ? (readers.find((candidate) => modelKey(candidate) === modelKey(value.model)) ?? null)
    : null
  const current: Model | null = value
    ? (selected ?? {
        ...value.model,
        model: value.model.model ?? null,
        name: value.model.model ?? providerName(providers, value.model.provider),
        quantizations: [],
        vision: value.model.vision ?? false,
        reasoning: value.model.reasoning ?? false,
      })
    : null
  const choices = !current || selected ? readers : [current, ...readers]
  const update = (changes: Partial<AnalysisSelection>) => value && onChange({ ...value, ...changes })
  return (
    <PreferenceSection
      title={t('settings.translation.analysis')}
      description={t('settings.translation.analysisDescription')}
    >
      <PreferenceRow
        title={t('settings.translation.analysisModel')}
        description={t('settings.translation.analysisModelDescription')}
      >
        <Popover open={open} onOpenChange={setOpen}>
          <PopoverTrigger
            type='button'
            aria-label={t('settings.translation.analysisModel')}
            className='flex h-9 w-full min-w-0 items-center justify-between gap-2 rounded-lg border border-input bg-transparent px-2.5 text-[11px] transition-colors outline-none hover:bg-foreground/[0.03] focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50'
          >
            <span className='min-w-0 flex-1 text-left'>
              {current ? (
                <span className='flex min-w-0 items-center gap-2'>
                  <Badge variant='outline' className='shrink-0 px-1.5 py-0 text-[9px] font-medium'>
                    {providerName(providers, current.provider)}
                  </Badge>
                  <span className='truncate'>{current.name}</span>
                </span>
              ) : (
                <span className='text-muted-foreground'>
                  {t('settings.translation.analysisNone')}
                </span>
              )}
            </span>
            <ChevronDown className='size-3.5 shrink-0 text-muted-foreground' />
          </PopoverTrigger>
          <PopoverContent
            align='start'
            sideOffset={4}
            className='w-(--anchor-width) min-w-64 gap-0 overflow-hidden rounded-xl border border-border/50 p-1 shadow-sm ring-0'
          >
            <button
              type='button'
              className='w-full rounded-lg px-2.5 py-2 text-left text-[11px] hover:bg-foreground/[0.05]'
              onClick={() => {
                onChange(null)
                setOpen(false)
              }}
            >
              {t('settings.translation.analysisNone')}
            </button>
            <ModelPicker
              value={value?.model ?? choices[0]}
              models={choices}
              providers={providers}
              onBack={() => setOpen(false)}
              onSelect={(model) => {
                const local = model.provider === 'local'
                onChange({
                  model,
                  vision: model.vision ?? false,
                  reasoning: false,
                  batch_pages: value?.batch_pages ?? (local ? LOCAL_BATCH_PAGES : HOSTED_BATCH_PAGES),
                  overlap_pages: value?.overlap_pages ?? OVERLAP_PAGES,
                })
                setOpen(false)
              }}
            />
          </PopoverContent>
        </Popover>
      </PreferenceRow>
      {value && (
        <>
          <PreferenceRow
            title={t('settings.translation.analysisVision')}
            description={t('settings.translation.analysisVisionDescription')}
          >
            <div className='flex h-8 items-center justify-end'>
              <Switch
                aria-label={t('settings.translation.analysisVision')}
                checked={value.vision}
                onCheckedChange={(vision) => update({ vision })}
              />
            </div>
          </PreferenceRow>
          <PreferenceRow
            title={t('settings.translation.analysisReasoning')}
            description={t('settings.translation.analysisReasoningDescription')}
          >
            <div className='flex h-8 items-center justify-end'>
              <Switch
                aria-label={t('settings.translation.analysisReasoning')}
                checked={value.reasoning}
                onCheckedChange={(reasoning) => update({ reasoning })}
              />
            </div>
          </PreferenceRow>
          <PreferenceRow
            title={t('settings.translation.analysisBatchPages')}
            description={t('settings.translation.analysisBatchPagesDescription')}
          >
            <NumberField
              label={t('settings.translation.analysisBatchPages')}
              value={value.batch_pages}
              min={1}
              step={1}
              onChange={(batch_pages) => update({ batch_pages: batch_pages ?? HOSTED_BATCH_PAGES })}
            />
          </PreferenceRow>
          <PreferenceRow
            title={t('settings.translation.analysisOverlapPages')}
            description={t('settings.translation.analysisOverlapPagesDescription')}
          >
            <NumberField
              label={t('settings.translation.analysisOverlapPages')}
              value={value.overlap_pages}
              min={0}
              step={1}
              onChange={(overlap_pages) => update({ overlap_pages: overlap_pages ?? OVERLAP_PAGES })}
            />
          </PreferenceRow>
        </>
      )}
    </PreferenceSection>
  )
}
