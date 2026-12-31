import graph from '../../data/graph.json'
import learning from '../../data/learning-paths.json'
import { books, competitions, papers, videos, writings } from '../../lib/content'

export type AreaId = keyof typeof graph.groups
/** `needs` are the topics to read first. `also` are other pages on the same topic. */
export type Topic = { id: string; label: string; group: AreaId; route: string; blurb: string; needs?: string[]; also?: string[] }
export type Page = { title: string; kind: string; minutes: number }
export type Plan = { steps: Topic[]; skipped: Topic[] }

export const topics = graph.nodes as Topic[]
export const areas = graph.groups as Record<AreaId, { label: string; color: string }>
export const areaIds = Object.keys(graph.groups) as AreaId[]
export const paths = learning
export const byId = new Map(topics.map((t) => [t.id, t]))
/** The plan the page opens with. */
export const EXAMPLE = 'vllm'

const needsOf = (t: Topic) => (t.needs ?? []).map((id) => byId.get(id)!)

/** How many topics deep the reading goes before this one: 0 needs nothing from this map. */
const depth = new Map<string, number>()
export function levelOf(t: Topic): number {
  if (!depth.has(t.id)) depth.set(t.id, Math.max(-1, ...needsOf(t).map(levelOf)) + 1)
  return depth.get(t.id)!
}
/** The topics of an area, the ones that need least first. */
export const topicsIn = (area: AreaId) => topics.filter((t) => t.group === area).sort((a, b) => levelOf(a) - levelOf(b))
export const leadsTo = (t: Topic) => topics.filter((x) => x.needs?.includes(t.id))

/** Everything to read for a goal, each topic after the topics it needs. A known topic is left out, with whatever only it needed. */
export function planFor(goal: Topic, known: ReadonlySet<string>): Plan {
  const steps: Topic[] = [], skipped: Topic[] = [], seen = new Set<string>()
  const visit = (t: Topic) => {
    if (seen.has(t.id)) return
    seen.add(t.id)
    if (t !== goal && known.has(t.id)) { skipped.push(t); return }
    needsOf(t).forEach(visit)
    steps.push(t)
  }
  visit(goal)
  return { steps, skipped }
}

/** A learning path keeps its own order. */
export function planForPath(ids: string[], known: ReadonlySet<string>): Plan {
  const stops = ids.map((id) => byId.get(id)!)
  return { steps: stops.filter((t) => !known.has(t.id)), skipped: stops.filter((t) => known.has(t.id)) }
}
/** What a stop needs that its path does not hold. */
export const missingFor = (t: Topic, stops: Topic[], known: ReadonlySet<string>) => needsOf(t).filter((x) => !stops.includes(x) && !known.has(x.id))

// ---- pages ----

const sum = (list: { minutes: number }[]) => list.reduce((n, p) => n + p.minutes, 0)
const pages = new Map<string, Page>()
writings.forEach((w) => pages.set(w.route, { title: w.title, kind: 'Article', minutes: w.minutes }))
videos.forEach((v) => pages.set(v.route, { title: v.title, kind: 'Video', minutes: v.durationSeconds ? Math.round(v.durationSeconds / 60) : v.minutes }))
books.forEach((b) => {
  pages.set(`books/${b.slug}`, { title: b.title, kind: `Book of ${b.chapters.length} chapters`, minutes: sum(b.chapters) })
  b.chapters.forEach((c) => pages.set(c.route, { title: c.title, kind: 'Book chapter', minutes: c.minutes }))
})
papers.forEach((p) => {
  pages.set(p.route, { title: p.title, kind: `Paper in ${p.parts.length} parts`, minutes: p.minutes })
  p.parts.forEach((x) => pages.set(x.route, { title: `${p.short}: ${x.title}`, kind: 'Paper part', minutes: x.minutes }))
  if (p.demo) pages.set(`${p.route}/demo`, { title: p.demo.title, kind: 'Demo', minutes: 0 })
})
competitions.forEach((c) => {
  pages.set(c.route, { title: c.title, kind: 'Competition', minutes: c.minutes })
  c.entries.forEach((e) => pages.set(e.route, { title: e.title, kind: 'Build log', minutes: e.minutes }))
})

export const pageRoute = (route: string) => route.split('#')[0]
export const pageAt = (route: string) => pages.get(pageRoute(route))
/** `writings/x#part` in the graph file is `/writings/x/#part` on the site. */
export const hrefOf = (route: string) => {
  const [page, hash] = route.split('#')
  return `/${page}/${hash ? `#${hash}` : ''}`
}

/** The manifest knows the length of a page, not of a section, so a page counts once and in full. */
export function timeOf(steps: Topic[]) {
  const routes = [...new Set(steps.map((t) => pageRoute(t.route)))]
  return { pages: routes.length, minutes: routes.reduce((n, r) => n + (pages.get(r)?.minutes ?? 0), 0) }
}
export const inHours = (minutes: number) => {
  const h = Math.floor(minutes / 60), m = minutes % 60
  return h ? `${h} h${m ? ` ${m} min` : ''}` : `${m} min`
}

// ---- search ----

/** Small letters, no signs, and no plural s: "Language models?" and "language model" are the same search. */
export const normalize = (value: string) => value.toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g, '').replace(/[^a-z0-9]+/g, ' ').trim().replace(/([a-z]{2}[^s\Wiu])s\b/g, '$1')
/** Words that readers use and the topic itself does not. */
const SAID: Record<string, string> = {
  'modern-llm': 'how chat models work, how language models work, ChatGPT, GPT, large language model, LLM',
  'prefill-decode': 'how an LLM answers, ChatGPT, generate text, inference',
  'training-pipeline': 'how ChatGPT was trained, chatbot, chat model',
  'next-token-loss': 'loss function, loss',
}
const FILLER = new Set(['doe', ...'a about an and are do does for how i in is it learn me of on the to understand want what why with work'.split(' ')])
const tagsOf = new Map([...writings, ...videos, ...papers, ...competitions].map((p) => [p.route, p.tags]))
const index = topics.map((t) => ({
  t,
  label: normalize(t.label),
  said: normalize(SAID[t.id] ?? ''),
  text: normalize([t.label, SAID[t.id] ?? '', t.blurb, areas[t.group].label, ...[t.route, ...(t.also ?? [])].flatMap((r) => [pageAt(r)?.title ?? '', ...(tagsOf.get(pageRoute(r)) ?? [])])].join(' ')),
}))

/** Topics that hold every word, best match first. When there are none, the topics that hold the most words. */
export function search(query: string): { found: Topic[]; exact: boolean } {
  const all = normalize(query).split(' ').filter(Boolean)
  const words = all.some((w) => !FILLER.has(w)) ? all.filter((w) => !FILLER.has(w)) : all
  if (!words.length) return { found: [], exact: true }
  const phrase = words.join(' ')
  const scored = index.map(({ t, label, said, text }) => {
    const hits = words.filter((w) => (w.length < 3 ? ` ${text} `.includes(` ${w} `) : text.includes(w))).length
    const named = words.filter((w) => ` ${label}`.includes(` ${w}`)).length
    return { t, hits, rank: (label === phrase ? 100 : 0) + (` ${label} `.includes(` ${phrase} `) ? 20 : 0) + (` ${said} `.includes(` ${phrase} `) ? 10 : 0) + named * 4 - levelOf(t) * 3 }
  })
  const exact = scored.some((s) => s.hits === words.length)
  const most = Math.max(...scored.map((s) => s.hits))
  return {
    exact,
    found: scored.filter((s) => s.hits > 0 && s.hits === most).sort((a, b) => b.rank - a.rank).map((s) => s.t),
  }
}
