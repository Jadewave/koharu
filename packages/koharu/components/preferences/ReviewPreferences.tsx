'use client'

import { ChevronDown } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'

import { ModelPicker } from '@/components/controls/ModelPicker'
import { PreferenceRow, PreferenceSection } from '@/components/preferences/PreferenceFields'
import { modelKey, providerName } from '@/lib/translation'
import type {
  ReviewSelection,
  Model,
  ProviderPreference,
} from '@koharu/bridge/protocol'
import { Badge } from '@koharu/ui/components/badge'
import { Popover, PopoverContent, PopoverTrigger } from '@koharu/ui/components/popover'
import { Switch } from '@koharu/ui/components/switch'

/** The model that reviews the words of address after the translation: any local or cloud model, or none. */
export function ReviewPreferences({
  value,
  modelChoices,
  providers,
  onChange,
}: {
  value: ReviewSelection | null
  modelChoices: Model[]
  providers: ProviderPreference[]
  onChange: (value: ReviewSelection | null) => void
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
  const update = (changes: Partial<ReviewSelection>) => value && onChange({ ...value, ...changes })
  return (
    <PreferenceSection
      title={t('settings.translation.review')}
      description={t('settings.translation.reviewDescription')}
    >
      <PreferenceRow
        title={t('settings.translation.reviewModel')}
        description={t('settings.translation.reviewModelDescription')}
      >
        <Popover open={open} onOpenChange={setOpen}>
          <PopoverTrigger
            type='button'
            aria-label={t('settings.translation.reviewModel')}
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
                  {t('settings.translation.reviewNone')}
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
              {t('settings.translation.reviewNone')}
            </button>
            <ModelPicker
              value={value?.model ?? choices[0]}
              models={choices}
              providers={providers}
              onBack={() => setOpen(false)}
              onSelect={(model) => {
                onChange({
                  model,
                  vision: model.vision ?? false,
                  reasoning: false,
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
            title={t('settings.translation.reviewVision')}
            description={t('settings.translation.reviewVisionDescription')}
          >
            <div className='flex h-8 items-center justify-end'>
              <Switch
                aria-label={t('settings.translation.reviewVision')}
                checked={value.vision}
                onCheckedChange={(vision) => update({ vision })}
              />
            </div>
          </PreferenceRow>
          <PreferenceRow
            title={t('settings.translation.reviewReasoning')}
            description={t('settings.translation.reviewReasoningDescription')}
          >
            <div className='flex h-8 items-center justify-end'>
              <Switch
                aria-label={t('settings.translation.reviewReasoning')}
                checked={value.reasoning}
                onCheckedChange={(reasoning) => update({ reasoning })}
              />
            </div>
          </PreferenceRow>
        </>
      )}
    </PreferenceSection>
  )
}
