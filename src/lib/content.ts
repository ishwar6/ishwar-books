import manifest from '../generated/manifest.json'

export type TocItem = { depth: number; id: string; text: string; sec?: string }
export type PageMeta = {
  slug: string
  route: string
  title: string
  description: string
  date?: string
  updated?: string
  source?: string
  tags: string[]
  minutes: number
  part?: string
  cover?: string
  motif?: 'graph' | 'code' | 'grid' | 'waves' | 'timeline' | 'kv' | 'blocks'
  series?: string
  seriesPart?: number
  accent?: string
  partNumber?: number
  partLabel?: string
  partOf?: string
  covers?: string
}
export type Book = {
  slug: string
  title: string
  subtitle: string
  description: string
  status: 'planned' | 'in-progress' | 'complete'
  accent: string
  topics: string[]
  plannedChapters: number
  chapters: PageMeta[]
}
export type Rendered = { html: string; toc: TocItem[]; meta?: PageMeta }

export type CompetitionEntry = PageMeta & { order: number }
export type Competition = PageMeta & {
  platform: string
  host: string
  type: string
  url?: string
  start?: string
  deadline?: string
  prize: string
  status: 'active' | 'finished'
  myStatus: string
  bestScore: string
  referenceScore: string
  topics: string[]
  accent: string
  order: number
  entries: CompetitionEntry[]
}

export type Chapter = { t: number; stamp: string; label: string }
export type VideoMeta = PageMeta & { youtube: string; duration?: string; durationSeconds?: number; chapters: Chapter[] }

export type Paper = {
  slug: string
  route: string
  title: string
  short: string
  description: string
  authors: string[]
  org: string
  year?: number
  venue: string
  arxiv?: string
  /** the paper's own web page, for papers that are not on arXiv */
  url?: string
  code?: string
  accent: string
  learn: string[]
  tags: string[]
  date?: string
  plannedParts: number
  /** the map of the side-by-side reader (public/papers/pdf/<paper>.json), when the paper has one */
  reader?: string
  /** the interactive demo (src/demos/<paper>/), when the paper has one */
  demo?: { title: string; description: string }
  minutes: number
  parts: PageMeta[]
}

export const writings = manifest.writings as PageMeta[]
export const papers = ((manifest as { papers?: unknown }).papers ?? []) as Paper[]
export const videos = (manifest as { videos?: VideoMeta[] }).videos ?? []
export const books = manifest.books as Book[]
export const competitions = ((manifest as { competitions?: unknown }).competitions ?? []) as Competition[]

const cache = new Map<string, Promise<Rendered>>()

export function loadPage(route: string): Promise<Rendered> {
  if (!cache.has(route)) {
    const p = fetch(`${import.meta.env.BASE_URL}_content/${route}.json`).then((r) => {
      if (!r.ok) throw new Error(`Could not load ${route}`)
      return r.json() as Promise<Rendered>
    })
    p.catch(() => cache.delete(route))
    cache.set(route, p)
  }
  return cache.get(route)!
}

/** Every part of a series, in order. */
export const seriesOf = (name?: string) =>
  name ? writings.filter((w) => w.series === name).sort((a, b) => (a.seriesPart ?? 0) - (b.seriesPart ?? 0)) : []

export const formatDate = (d?: string) =>
  d ? new Date(d + 'T00:00:00').toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' }) : ''
