'use client'

import { Eraser, Plus, Trash2 } from 'lucide-react'
import { useEffect, useId, useState } from 'react'
import { useTranslation } from 'react-i18next'

import {
  PreferencePage,
  PreferenceRow,
  PreferenceSection,
  TextField,
} from '@/components/preferences/PreferenceFields'
import type {
  CredentialInput,
  OpenAiCompatibleEndpoint,
  ProviderConfig,
  ProviderPreference,
  ProviderPreferences as ProviderSettings,
} from '@koharu/bridge/protocol'
import { Button } from '@koharu/ui/components/button'
import { Input } from '@koharu/ui/components/input'

type ConfigWithSetting<T, Key extends PropertyKey> = T extends { settings: infer Settings }
  ? Key extends keyof Settings
    ? [Settings[Key]] extends [never]
      ? never
      : T
    : never
  : never

type BaseUrlConfig = ConfigWithSetting<ProviderConfig, 'base_url'>

export function ProviderPreferences({
  value,
  onChange,
}: {
  value: ProviderSettings
  onChange: (value: ProviderSettings) => void
}) {
  const { t } = useTranslation()
  return (
    <PreferencePage
      title={t('settings.providers.title')}
      description={t('settings.providers.description')}
    >
      <PreferenceSection
        title={t('settings.providers.connections')}
        description={t('settings.providers.connectionsDescription')}
      >
        {value.entries.filter(isConfigurable).map((entry) => (
          <PreferenceRow
            key={entry.config.provider}
            title={entry.name}
            description={t(`providerDescriptions.${entry.config.provider}`)}
            align='start'
          >
            <div className='grid gap-2'>
              {entry.credential && (
                <CredentialField
                  label={entry.name}
                  value={entry.credential}
                  onChange={(credential) => onChange(replaceEntry(value, { ...entry, credential }))}
                />
              )}
              {hasBaseUrl(entry.config) && (
                <TextField
                  label={t('model.baseUrl')}
                  type='url'
                  value={entry.config.settings.base_url ?? ''}
                  onChange={(base_url) =>
                    onChange(
                      replaceEntry(value, {
                        ...entry,
                        config: withBaseUrl(entry.config, base_url),
                      }),
                    )
                  }
                />
              )}
              {entry.config.provider === 'openai-compatible' && (
                <EndpointsEditor
                  entry={entry}
                  onChange={(next) => onChange(replaceEntry(value, next))}
                />
              )}
            </div>
          </PreferenceRow>
        ))}
      </PreferenceSection>
    </PreferencePage>
  )
}

const EMPTY_CREDENTIAL: CredentialInput = { configured: false, value: null, clear: false }

/** The other OpenAI-compatible servers: a name, an address and an API key each. */
function EndpointsEditor({
  entry,
  onChange,
}: {
  entry: ProviderPreference
  onChange: (entry: ProviderPreference) => void
}) {
  const { t } = useTranslation()
  if (entry.config.provider !== 'openai-compatible') return null
  const config = entry.config
  const endpoints = config.settings.endpoints ?? []
  const credentialOf = (id: string): CredentialInput =>
    entry.endpoint_credentials.find((item) => item.id === id)?.credential ?? EMPTY_CREDENTIAL
  const save = (
    next: OpenAiCompatibleEndpoint[],
    credentials = entry.endpoint_credentials,
  ): void =>
    onChange({
      ...entry,
      config: { ...config, settings: { ...config.settings, endpoints: next } },
      endpoint_credentials: credentials,
    })
  const add = (): void => {
    let number = endpoints.length + 1
    while (endpoints.some((endpoint) => endpoint.id === `endpoint-${number}`)) number += 1
    save(
      [...endpoints, { id: `endpoint-${number}`, name: `Endpoint ${number}`, base_url: null }],
      [...entry.endpoint_credentials, { id: `endpoint-${number}`, credential: EMPTY_CREDENTIAL }],
    )
  }
  return (
    <div className='grid gap-2'>
      <div className='text-[10px] text-muted-foreground'>
        {t('settings.providers.endpointsDescription')}
      </div>
      {endpoints.map((endpoint) => (
        <div key={endpoint.id} className='grid gap-2 rounded-md border border-border/60 p-2'>
          <div className='flex items-end gap-2'>
            <div className='min-w-0 flex-1'>
              <TextField
                label={t('settings.providers.endpointName')}
                value={endpoint.name}
                onChange={(name) =>
                  save(endpoints.map((item) => (item.id === endpoint.id ? { ...item, name } : item)))
                }
              />
            </div>
            <Button
              type='button'
              variant='outline'
              size='icon'
              aria-label={t('settings.providers.removeEndpoint', { name: endpoint.name })}
              onClick={() =>
                save(
                  endpoints.filter((item) => item.id !== endpoint.id),
                  entry.endpoint_credentials.filter((item) => item.id !== endpoint.id),
                )
              }
            >
              <Trash2 />
            </Button>
          </div>
          <TextField
            label={t('model.baseUrl')}
            type='url'
            value={endpoint.base_url ?? ''}
            onChange={(base_url) =>
              save(
                endpoints.map((item) =>
                  item.id === endpoint.id ? { ...item, base_url: base_url || null } : item,
                ),
              )
            }
          />
          <CredentialField
            label={endpoint.name}
            value={credentialOf(endpoint.id)}
            onChange={(credential) =>
              save(
                endpoints,
                entry.endpoint_credentials.some((item) => item.id === endpoint.id)
                  ? entry.endpoint_credentials.map((item) =>
                      item.id === endpoint.id ? { ...item, credential } : item,
                    )
                  : [...entry.endpoint_credentials, { id: endpoint.id, credential }],
              )
            }
          />
        </div>
      ))}
      <Button type='button' variant='outline' size='sm' className='w-fit' onClick={add}>
        <Plus />
        {t('settings.providers.addEndpoint')}
      </Button>
    </div>
  )
}

function CredentialField({
  label,
  value,
  onChange,
}: {
  label: string
  value: CredentialInput
  onChange: (value: CredentialInput) => void
}) {
  const { t } = useTranslation()
  const inputId = useId()
  const [draftValue, setDraftValue] = useState(value.value ?? '')
  useEffect(() => {
    if (value.value !== null) setDraftValue(value.value)
    else if (!value.configured || value.clear) setDraftValue('')
  }, [value.clear, value.configured, value.value])
  const configured = !value.clear && (value.configured || Boolean(draftValue))
  return (
    <div className='grid gap-1'>
      <label htmlFor={inputId} className='text-[10px] text-muted-foreground'>
        {t('settings.providers.credential')}
      </label>
      <div className='flex gap-2'>
        <Input
          id={inputId}
          aria-label={t('settings.providers.credentialLabel', { provider: label })}
          type='text'
          autoComplete='off'
          autoCapitalize='none'
          spellCheck={false}
          value={draftValue}
          placeholder={
            configured ? t('settings.providers.configured') : t('settings.providers.notConfigured')
          }
          className='h-8 min-w-0 flex-1 text-[12px] [-webkit-text-security:disc] [&::placeholder]:[-webkit-text-security:none]'
          onChange={(event) => {
            const draft = event.currentTarget.value
            setDraftValue(draft)
            onChange({ ...value, value: draft || null, clear: false })
          }}
        />
        {configured && (
          <Button
            type='button'
            variant='outline'
            size='icon'
            aria-label={t('settings.providers.clearCredential', { provider: label })}
            onClick={() => {
              setDraftValue('')
              onChange({ configured: false, value: null, clear: true })
            }}
          >
            <Eraser />
          </Button>
        )}
      </div>
    </div>
  )
}

function isConfigurable(entry: ProviderPreference): boolean {
  return entry.credential !== null || hasBaseUrl(entry.config)
}

function hasBaseUrl(config: ProviderConfig): config is BaseUrlConfig {
  return 'base_url' in config.settings
}

function withBaseUrl(config: ProviderConfig, base_url: string): ProviderConfig {
  if (!hasBaseUrl(config)) return config
  return {
    ...config,
    settings: { ...config.settings, base_url: base_url || null },
  } as ProviderConfig
}

function replaceEntry(
  preferences: ProviderSettings,
  replacement: ProviderPreference,
): ProviderSettings {
  return {
    entries: preferences.entries.map((entry) =>
      entry.config.provider === replacement.config.provider ? replacement : entry,
    ),
  }
}
