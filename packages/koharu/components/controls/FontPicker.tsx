'use client'

import { observeElementRect, useVirtualizer } from '@tanstack/react-virtual'
import type { TFunction } from 'i18next'
import { ChevronDown, ListFilter, Search, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'

import { useFontPreview } from '@/lib/queries'
import type { FontFamily, FontSource } from '@koharu/bridge/protocol'
import { Badge } from '@koharu/ui/components/badge'
import { Button } from '@koharu/ui/components/button'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from '@koharu/ui/components/dropdown-menu'
import { Empty, EmptyTitle } from '@koharu/ui/components/empty'
import {
  InputGroup,
  InputGroupAddon,
  InputGroupButton,
  InputGroupInput,
} from '@koharu/ui/components/input-group'
import { Popover, PopoverContent, PopoverTrigger } from '@koharu/ui/components/popover'
import { ScrollArea } from '@koharu/ui/components/scroll-area'
import { Separator } from '@koharu/ui/components/separator'
import { cn } from '@koharu/ui/lib/utils'

const rowHeight = 38
const headerHeight = 22
const listHeight = 248
const allFonts = '__all_fonts__'

type Filters = {
  source: '' | FontSource
  language: string
  script: string
  category: string
  useCase: string
}

const emptyFilters: Filters = { source: '', language: '', script: '', category: '', useCase: '' }

type LanguageCode = 'vi' | 'en' | 'th' | 'ja' | 'zh' | 'ko' | 'ru' | 'el' | 'ar' | 'he' | 'hi'
type Group = LanguageCode | 'other'

// The languages the list tells apart, in the order its groups come.
const languageList: { code: LanguageCode; label: string; group: string }[] = [
  { code: 'vi', label: 'Vietnamese', group: 'Vietnamese (full diacritics) + Latin' },
  { code: 'en', label: 'English / Latin', group: 'Latin (Vietnamese not confirmed)' },
  { code: 'th', label: 'Thai', group: 'Thai' },
  { code: 'ja', label: 'Japanese', group: 'Japanese' },
  { code: 'zh', label: 'Chinese', group: 'Chinese' },
  { code: 'ko', label: 'Korean', group: 'Korean' },
  { code: 'ru', label: 'Russian / Cyrillic', group: 'Cyrillic' },
  { code: 'el', label: 'Greek', group: 'Greek' },
  { code: 'ar', label: 'Arabic', group: 'Arabic' },
  { code: 'he', label: 'Hebrew', group: 'Hebrew' },
  { code: 'hi', label: 'Hindi / Devanagari', group: 'Devanagari' },
]
const languageOrder = new Map<string, number>(
  languageList.map((item, index): [string, number] => [item.code, index]),
)
const languageNames: Record<string, LanguageCode> = {
  vietnamese: 'vi',
  english: 'en',
  thai: 'th',
  japanese: 'ja',
  chinese: 'zh',
  korean: 'ko',
  russian: 'ru',
  greek: 'el',
  arabic: 'ar',
  hebrew: 'he',
  hindi: 'hi',
}
const scriptLanguages: Record<string, LanguageCode[]> = {
  latn: ['en'],
  cyrl: ['ru'],
  grek: ['el'],
  thai: ['th'],
  hira: ['ja'],
  kana: ['ja'],
  hani: ['zh'],
  hang: ['ko'],
  arab: ['ar'],
  hebr: ['he'],
  deva: ['hi'],
}

type FontEntry = { family: FontFamily; group: Group; languages: LanguageCode[] }

type Row =
  | { kind: 'header'; key: string; group: Group; count: number }
  | { kind: 'font'; key: string; entry: FontEntry }

export function FontPicker({
  value,
  families,
  disabled,
  size = 'default',
  ariaLabel,
  placeholder,
  onChange,
}: {
  value: string
  families: FontFamily[]
  disabled?: boolean
  size?: 'default' | 'sm'
  ariaLabel?: string
  placeholder?: string
  onChange: (family: string) => void
}) {
  const { t } = useTranslation()
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const [filters, setFilters] = useState<Filters>(emptyFilters)
  const input = useRef<HTMLInputElement>(null)
  const entries = useMemo<FontEntry[]>(
    () =>
      families
        .map((family) => ({
          family,
          group: languageGroup(family),
          languages: fontLanguages(family),
        }))
        .sort(
          (left, right) =>
            groupRank(left.group) - groupRank(right.group) ||
            left.family.name.localeCompare(right.family.name, undefined, {
              numeric: true,
              sensitivity: 'base',
            }),
        ),
    [families],
  )
  const orderedFamilies = useMemo(() => entries.map((entry) => entry.family), [entries])
  const facets = useMemo(() => fontFacets(entries), [entries])
  const results = useMemo(() => {
    const normalized = normalizeFontName(query)
    return entries.filter(({ family, languages }) => {
      const matchesQuery =
        !normalized ||
        [family.name, ...family.faces.map((face) => face.postscript_name)].some((name) =>
          normalizeFontName(name).includes(normalized),
        )
      const matchesSource = !filters.source || family.sources.includes(filters.source)
      const matchesLanguage =
        !filters.language || languages.includes(filters.language as LanguageCode)
      const matchesScript =
        !filters.script ||
        family.metadata.primary_script === filters.script ||
        family.metadata.scripts.includes(filters.script)
      const matchesCategory = !filters.category || family.metadata.category === filters.category
      const matchesUse =
        !filters.useCase ||
        family.metadata.classifications.includes(filters.useCase) ||
        family.metadata.use_cases.includes(filters.useCase)
      return (
        matchesQuery &&
        matchesSource &&
        matchesLanguage &&
        matchesScript &&
        matchesCategory &&
        matchesUse
      )
    })
  }, [filters, entries, query])
  const selectedFamily = useMemo(
    () =>
      orderedFamilies.find((family) => normalizeFontName(family.name) === normalizeFontName(value)),
    [orderedFamilies, value],
  )
  const activeFilterCount = Object.values(filters).filter(Boolean).length

  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        setOpen(next)
        if (!next) setQuery('')
      }}
    >
      <PopoverTrigger
        render={
          <Button
            variant='outline'
            size={size === 'sm' ? 'xs' : 'default'}
            className='w-full min-w-0 justify-between font-normal'
          />
        }
        disabled={disabled}
        aria-label={ariaLabel}
        data-testid='type-font-picker'
        className={cn(
          'w-full min-w-0 justify-between font-normal',
          size === 'sm' ? 'h-6 gap-1 px-1.5 text-[11px]' : 'h-8 gap-2 px-2.5 text-[12px]',
        )}
      >
        {selectedFamily ? (
          <FontPreviewLabel
            family={selectedFamily}
            className='min-w-0 flex-1 py-1 [&>img]:max-h-3.5'
          />
        ) : (
          <span className='truncate'>{value || placeholder || t('fontPicker.choose')}</span>
        )}
        <ChevronDown className='size-3.5 shrink-0 text-muted-foreground' />
      </PopoverTrigger>
      <PopoverContent
        align='start'
        className='w-(--anchor-width) min-w-44 gap-0 overflow-hidden rounded-lg p-0'
        initialFocus={input}
      >
        <div className='border-b p-1'>
          <InputGroup className='h-6 border-0 bg-muted/50 shadow-none focus-within:bg-background has-[>[data-align=inline-start]]:[&>input]:pl-0'>
            <InputGroupAddon className='pr-1 pl-1.5'>
              <Search className='size-3' />
            </InputGroupAddon>
            <InputGroupInput
              ref={input}
              value={query}
              aria-label={t('fontPicker.search')}
              placeholder={t('fontPicker.search')}
              className='h-6 px-0 text-[11px]'
              onChange={(event) => setQuery(event.currentTarget.value)}
            />
            <InputGroupAddon align='inline-end' className='gap-0.5 pr-0.5'>
              {query && (
                <InputGroupButton aria-label={t('common.clearSearch')} onClick={() => setQuery('')}>
                  <X />
                </InputGroupButton>
              )}
              <FontFilterMenu
                filters={filters}
                facets={facets}
                onChange={setFilters}
                onClear={() => setFilters(emptyFilters)}
              />
            </InputGroupAddon>
          </InputGroup>
        </div>
        <FontResultSummary
          count={results.length}
          activeFilterCount={activeFilterCount}
          onClear={() => setFilters(emptyFilters)}
        />
        <Separator />
        {open && (
          <FontList
            key={`${query}:${filters.source}:${filters.language}:${filters.script}:${filters.category}:${filters.useCase}`}
            entries={results}
            value={value}
            onSelect={(family) => {
              onChange(family)
              setOpen(false)
            }}
          />
        )}
      </PopoverContent>
    </Popover>
  )
}

function FontFilterMenu({
  filters,
  facets,
  onChange,
  onClear,
}: {
  filters: Filters
  facets: ReturnType<typeof fontFacets>
  onChange: (filters: Filters) => void
  onClear: () => void
}) {
  const { t } = useTranslation()
  const activeFilterCount = Object.values(filters).filter(Boolean).length

  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        render={
          <InputGroupButton
            aria-label={
              activeFilterCount > 0
                ? t('fontPicker.filterActiveLabel', { count: activeFilterCount })
                : t('fontPicker.filter')
            }
            className={cn(activeFilterCount > 0 && 'bg-accent text-foreground')}
          />
        }
      >
        <ListFilter />
        {activeFilterCount > 0 && (
          <Badge className='h-3.5 min-w-3.5 px-1 text-[8px]'>{activeFilterCount}</Badge>
        )}
      </DropdownMenuTrigger>
      <DropdownMenuContent align='end' sideOffset={6} className='w-40'>
        <FilterSubmenu
          label={t('fontPicker.source')}
          allLabel={t('fontPicker.allSources')}
          kind='source'
          value={filters.source}
          options={facets.sources}
          onChange={(source) => onChange({ ...filters, source: source as Filters['source'] })}
        />
        <FilterSubmenu
          label={t('fontPicker.language', { defaultValue: 'Language' })}
          allLabel={t('fontPicker.allLanguages', { defaultValue: 'All languages' })}
          kind='language'
          value={filters.language}
          options={facets.languages}
          onChange={(language) => onChange({ ...filters, language })}
        />
        <FilterSubmenu
          label={t('fontPicker.script')}
          allLabel={t('fontPicker.allScripts')}
          kind='script'
          value={filters.script}
          options={facets.scripts}
          onChange={(script) => onChange({ ...filters, script })}
        />
        <FilterSubmenu
          label={t('fontPicker.style')}
          allLabel={t('fontPicker.allStyles')}
          kind='metadata'
          value={filters.category}
          options={facets.categories}
          onChange={(category) => onChange({ ...filters, category })}
        />
        <FilterSubmenu
          label={t('fontPicker.purpose')}
          allLabel={t('fontPicker.allPurposes')}
          kind='metadata'
          value={filters.useCase}
          options={facets.uses}
          onChange={(useCase) => onChange({ ...filters, useCase })}
        />
        <DropdownMenuSeparator />
        <DropdownMenuItem
          disabled={activeFilterCount === 0}
          className='text-[11px]'
          onClick={onClear}
        >
          {t('fontPicker.clearFilters')}
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

function FilterSubmenu({
  label,
  allLabel,
  kind,
  value,
  options,
  onChange,
}: {
  label: string
  allLabel: string
  kind: 'source' | 'language' | 'script' | 'metadata'
  value: string
  options: string[]
  onChange: (value: string) => void
}) {
  const { t } = useTranslation()
  return (
    <DropdownMenuSub>
      <DropdownMenuSubTrigger className='text-[11px]'>{label}</DropdownMenuSubTrigger>
      <DropdownMenuSubContent className='max-h-60 w-44'>
        <DropdownMenuRadioGroup
          value={value || allFonts}
          onValueChange={(next) => onChange(next === allFonts ? '' : next)}
        >
          <DropdownMenuRadioItem className='text-[11px]' value={allFonts}>
            {allLabel}
          </DropdownMenuRadioItem>
          {options.map((option) => (
            <DropdownMenuRadioItem className='text-[11px]' key={option} value={option}>
              {formatFacet(kind, option, t)}
            </DropdownMenuRadioItem>
          ))}
        </DropdownMenuRadioGroup>
      </DropdownMenuSubContent>
    </DropdownMenuSub>
  )
}

function FontResultSummary({
  count,
  activeFilterCount,
  onClear,
}: {
  count: number
  activeFilterCount: number
  onClear: () => void
}) {
  const { t } = useTranslation()
  return (
    <div className='flex h-6 items-center justify-between px-2 text-[9px] text-muted-foreground'>
      <span>{t('fontPicker.fontCount', { count })}</span>
      {activeFilterCount > 0 ? (
        <Button variant='ghost' size='xs' className='h-5 px-1.5 text-[9px]' onClick={onClear}>
          {t('fontPicker.activeFilterCount', { count: activeFilterCount })}
          <X />
        </Button>
      ) : null}
    </div>
  )
}

function FontList({
  entries,
  value,
  onSelect,
}: {
  entries: FontEntry[]
  value: string
  onSelect: (family: string) => void
}) {
  const { t } = useTranslation()
  const list = useRef<HTMLDivElement>(null)
  // The fonts, each language's under a heading that says which language and how many.
  const rows = useMemo<Row[]>(() => {
    const counts = new Map<Group, number>()
    for (const entry of entries) counts.set(entry.group, (counts.get(entry.group) ?? 0) + 1)
    const built: Row[] = []
    let current: Group | null = null
    for (const entry of entries) {
      if (entry.group !== current) {
        current = entry.group
        built.push({
          kind: 'header',
          key: `header:${current}`,
          group: current,
          count: counts.get(current) ?? 0,
        })
      }
      built.push({
        kind: 'font',
        key: normalizeFontName(entry.family.name),
        entry,
      })
    }
    return built
  }, [entries])
  const sizeOf = (row: Row | undefined) => (row?.kind === 'header' ? headerHeight : rowHeight)
  const totalHeight = rows.reduce((sum, row) => sum + sizeOf(row), 0)
  const selectedIndex = rows.findIndex(
    (row) => row.kind === 'font' && normalizeFontName(row.entry.family.name) === normalizeFontName(value),
  )
  const selectedOffset = rows.slice(0, Math.max(0, selectedIndex)).reduce((sum, row) => sum + sizeOf(row), 0)
  const virtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => list.current,
    getItemKey: (index) => rows[index]?.key ?? String(index),
    estimateSize: (index) => sizeOf(rows[index]),
    overscan: 6,
    initialOffset:
      selectedIndex < 0 ? 0 : Math.max(0, selectedOffset - Math.floor((listHeight - rowHeight) / 2)),
    initialRect: { width: 240, height: listHeight },
    observeElementRect: (instance, callback) =>
      observeElementRect(instance, (rect) =>
        callback({ width: rect.width || 240, height: rect.height || listHeight }),
      ),
  })

  return (
    <ScrollArea
      viewportRef={list}
      role='listbox'
      aria-label={t('fontPicker.fonts')}
      className='relative'
      viewportClassName='overflow-x-hidden'
      style={{
        height:
          entries.length === 0
            ? rowHeight * 2
            : Math.min(listHeight, Math.max(rowHeight, totalHeight)),
      }}
    >
      <div className='relative' style={{ height: virtualizer.getTotalSize() }}>
        {virtualizer.getVirtualItems().map((virtualRow) => {
          const row = rows[virtualRow.index]
          if (!row) return null
          if (row.kind === 'header') {
            return (
              <div
                key={virtualRow.key}
                role='presentation'
                className='absolute inset-x-0 top-0 flex items-center justify-between border-y bg-muted/60 px-2 text-[9px] font-medium text-muted-foreground'
                style={{ height: headerHeight, transform: `translateY(${virtualRow.start}px)` }}
              >
                <span className='truncate'>{groupLabel(row.group, t)}</span>
                <span className='shrink-0'>{row.count}</span>
              </div>
            )
          }
          const { family, languages } = row.entry
          const selected = normalizeFontName(family.name) === normalizeFontName(value)
          const source = t(
            family.sources.includes('bundled')
              ? 'fontPicker.sources.bundled'
              : 'fontPicker.sources.system',
          )
          const supports = languages.slice(0, 6).map((code) => code.toUpperCase()).join(' · ')
          return (
            <button
              key={virtualRow.key}
              type='button'
              role='option'
              aria-label={t('fontPicker.fontLabel', { family: family.name, source })}
              aria-selected={selected}
              className={cn(
                'absolute inset-x-0 top-0 flex h-9.5 w-full items-center px-2 text-left hover:bg-accent focus-visible:bg-accent focus-visible:outline-none',
                selected && 'bg-accent text-accent-foreground',
              )}
              style={{ transform: `translateY(${virtualRow.start}px)` }}
              onClick={() => onSelect(family.name)}
            >
              <div className='flex min-w-0 flex-1 flex-col justify-center gap-px'>
                <FontPreviewLabel family={family} className='h-4.5 w-full min-w-0' />
                <div className='flex min-w-0 items-center justify-between gap-2 text-[8px] leading-none text-muted-foreground'>
                  <span className='min-w-0 truncate'>{family.name}</span>
                  <span className='shrink-0'>
                    {supports ? `${supports} · ${source}` : source}
                  </span>
                </div>
              </div>
            </button>
          )
        })}
      </div>
      {entries.length === 0 && (
        <Empty role='status' className='absolute inset-1 rounded-md p-2'>
          <EmptyTitle className='text-[11px] text-muted-foreground'>
            {t('fontPicker.noResults')}
          </EmptyTitle>
        </Empty>
      )}
    </ScrollArea>
  )
}

function FontPreviewLabel({ family, className }: { family: FontFamily; className?: string }) {
  const previewQuery = useFontPreview(family)
  const preview = previewQuery.data
  const [url, setUrl] = useState<string | null>(null)

  useEffect(() => {
    setUrl(null)
    if (!preview) return
    const next = URL.createObjectURL(new Blob([preview.buffer], { type: 'image/webp' }))
    setUrl(next)
    return () => URL.revokeObjectURL(next)
  }, [preview])

  return url ? (
    <span className={cn('flex h-full min-w-0 items-center', className)}>
      <img
        src={url}
        alt={family.name}
        className='max-h-[18px] max-w-full object-contain object-left dark:invert'
      />
    </span>
  ) : (
    <span className={cn('truncate font-sans', className)}>{family.name}</span>
  )
}

function fontFacets(entries: FontEntry[]) {
  const families = entries.map((entry) => entry.family)
  return {
    sources: unique(families.flatMap((family) => family.sources)),
    languages: languageList
      .filter((item) => entries.some((entry) => entry.languages.includes(item.code)))
      .map((item) => item.code as string),
    scripts: unique(
      families.flatMap((family) => [
        ...(family.metadata.primary_script ? [family.metadata.primary_script] : []),
        ...family.metadata.scripts,
      ]),
    ),
    categories: unique(
      families.flatMap((family) => (family.metadata.category ? [family.metadata.category] : [])),
    ),
    uses: unique(
      families.flatMap((family) => [
        ...family.metadata.classifications,
        ...family.metadata.use_cases,
      ]),
    ),
  }
}

function unique(values: string[]): string[] {
  return [...new Set(values)].sort((left, right) =>
    formatMetadata(left).localeCompare(formatMetadata(right), undefined, {
      numeric: true,
      sensitivity: 'base',
    }),
  )
}

function formatMetadata(value: string): string {
  return value
    .replaceAll('_', ' ')
    .replaceAll('-', ' ')
    .replace(/\b\w/g, (letter) => letter.toUpperCase())
}

function formatFacet(
  kind: 'source' | 'language' | 'script' | 'metadata',
  value: string,
  t: TFunction,
): string {
  if (kind === 'language') {
    const fallback = languageList.find((item) => item.code === value)?.label ?? value
    return t(`fontPicker.languages.${value}`, { defaultValue: fallback })
  }
  if (kind === 'script') {
    return t(`fontPicker.scripts.${value.toLowerCase()}`, { defaultValue: formatMetadata(value) })
  }
  if (kind === 'source') {
    return t(`fontPicker.sources.${value}`, { defaultValue: formatMetadata(value) })
  }
  return formatMetadata(value)
}

function normalizeFontName(value: string): string {
  return value.normalize('NFKC').trim().replace(/\s+/g, ' ').toLowerCase()
}

/** The languages a family sets, from the scripts and languages its metadata lists. */
function fontLanguages(family: FontFamily): LanguageCode[] {
  const found = new Set<LanguageCode>()
  const scripts = [
    ...(family.metadata.primary_script ? [family.metadata.primary_script] : []),
    ...family.metadata.scripts,
  ]
  for (const script of scripts) {
    for (const code of scriptLanguages[script.toLowerCase()] ?? []) found.add(code)
  }
  for (const language of family.metadata.languages) {
    const token = language.toLowerCase().split(/[-_\s]/)[0] ?? ''
    const code = languageNames[token] ?? (languageOrder.has(token) ? (token as LanguageCode) : null)
    if (code) found.add(code)
  }
  return [...found].sort((left, right) => (languageOrder.get(left) ?? 99) - (languageOrder.get(right) ?? 99))
}

/** The one group a family is listed under: the language it is made for, rather than every one it covers. */
function languageGroup(family: FontFamily): Group {
  const languages = fontLanguages(family)
  const has = (code: LanguageCode) => languages.includes(code)
  for (const code of ['th', 'ja', 'ko', 'zh', 'hi'] as const) if (has(code)) return code
  if (has('en')) return has('vi') ? 'vi' : 'en'
  for (const code of ['ru', 'el', 'ar', 'he'] as const) if (has(code)) return code
  return nameGroup(family.name)
}

function groupRank(group: Group): number {
  return group === 'other' ? 99 : (languageOrder.get(group) ?? 99)
}

function groupLabel(group: Group, t: TFunction): string {
  if (group === 'other') return t('fontPicker.groups.other', { defaultValue: 'Other / unknown' })
  const item = languageList.find((entry) => entry.code === group)
  return t(`fontPicker.groups.${group}`, { defaultValue: item?.group ?? group })
}

function nameGroup(name: string): Group {
  for (const character of name) {
    if (/\p{Script=Thai}/u.test(character)) return 'th'
    if (/\p{Script=Hiragana}|\p{Script=Katakana}/u.test(character)) return 'ja'
    if (/\p{Script=Han}/u.test(character)) return 'zh'
    if (/\p{Script=Hangul}/u.test(character)) return 'ko'
    if (/\p{Script=Cyrillic}/u.test(character)) return 'ru'
    if (/\p{Script=Arabic}/u.test(character)) return 'ar'
    if (/\p{Script=Hebrew}/u.test(character)) return 'he'
    if (/\p{Script=Devanagari}/u.test(character)) return 'hi'
  }
  return 'other'
}
