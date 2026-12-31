import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent as ReactKey, type PointerEvent as ReactPointer } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import * as pdfjs from 'pdfjs-dist'
import workerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url'
import { loadPage, papers, type Paper } from '../lib/content'
import { useFontSize, useTheme, useTitle } from '../lib/hooks'
import { FontSizeControl } from '../components/Layout'
import { accentStyle } from '../components/PaperBits'
import { Arrow, Chevron } from '../components/icons'
import Prose from '../components/Prose'
import PdfPage, { type Box, type ReaderMap, type Region } from '../components/reader/PdfPage'
import { Glide } from '../components/reader/glide'
import NotFound from './NotFound'
import '../styles/reader.css'

pdfjs.GlobalWorkerOptions.workerSrc = workerUrl
const BASE = import.meta.env.BASE_URL
const SCROLL_KEYS = new Set(['ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End', ' '])
const NARROW = '(max-width: 900px)'

type Side = 'paper' | 'notes'
type Passage = { top: number; bot: number; left: number; x: number; order: number }
/** One box in scroll coordinates: its span in the notes, and its passages in the paper (x: centre, 0..1 of the page;
 *  order: place in reading order, the left column of a page before the right one).
 *  part: the index of its part. aside: the box quotes a passage out of the paper's order (a footnote, an appendix,
 *  a figure already shown), so scrolling does not send the paper there; the box shows its own picture of the passage. */
type Spot = { n: number; el: HTMLElement; top: number; bot: number; part: number; aside: boolean; regs: Passage[] }

/** The boxes of one part that follow the paper's order: the longest run whose passages go down the paper.
 *  The others are asides. Returns the box numbers on the run. */
function inOrder(list: Spot[]) {
  const pos = list.map((s) => s.regs[0]?.order ?? -1)
  const len = pos.map(() => 1), prev = pos.map(() => -1)
  for (let i = 0; i < pos.length; i++) {
    if (pos[i] < 0) continue
    for (let j = 0; j < i; j++) if (pos[j] >= 0 && pos[j] <= pos[i] && len[j] + 1 > len[i]) { len[i] = len[j] + 1; prev[i] = j }
  }
  const keep = new Set<number>()
  let i = len.reduce((b, l, k) => (pos[k] >= 0 && l > (len[b] ?? 0) ? k : b), -1)
  for (; i >= 0; i = prev[i]) keep.add(list[i].n)
  return keep
}

/** Where the eye reads: a line at this fraction of the pane. Near both ends it moves to the edge, so that the first
 *  and the last passage are reached too. */
function readingLine(el: HTMLElement, at: number) {
  const h = el.clientHeight, before = el.scrollTop, after = el.scrollHeight - h - el.scrollTop
  return before + Math.min(before, h * at) + Math.max(0, h * (1 - at) - after)
}

const store = {
  get<T extends object>(key: string, fallback: T): T { try { return { ...fallback, ...JSON.parse(localStorage.getItem(key) ?? '{}') } } catch { return fallback } },
  set(key: string, value: object) { try { localStorage.setItem(key, JSON.stringify(value)) } catch { /* storage unavailable */ } },
}
const VIEW = { split: 0.47, stack: 0.38, zoom: 1, dark: false, brief: false }
const clampZoom = (z: number) => Math.min(3, Math.max(0.6, Math.round(z * 100) / 100))

function Zoom({ zoom, set }: { zoom: number; set: (z: number) => void }) {
  return (
    <span className="pr-zoom" role="group" aria-label="Paper size">
      <button type="button" onClick={() => set(zoom - 0.1)} disabled={zoom <= 0.6} aria-label="Smaller paper">−</button>
      <button type="button" onClick={() => set(1)} aria-label="Fit the paper to its pane">{Math.round(zoom * 100)}%</button>
      <button type="button" onClick={() => set(zoom + 0.1)} disabled={zoom >= 3} aria-label="Larger paper">+</button>
    </span>
  )
}

function Choice({ label, options, value, set }: { label: string; options: [string, string]; value: boolean; set: (on: boolean) => void }) {
  return (
    <div className="pr-row">
      <span>{label}</span>
      <span className="pr-choice" role="group" aria-label={label}>
        {options.map((o, i) => <button key={o} type="button" aria-pressed={value === !!i} onClick={() => set(!!i)}>{o}</button>)}
      </span>
    </div>
  )
}

function Reader({ paper }: { paper: Paper }) {
  const [params] = useSearchParams()
  const [map, setMap] = useState<ReaderMap | null>(null)
  const [doc, setDoc] = useState<pdfjs.PDFDocumentProxy | null>(null)
  const [html, setHtml] = useState<(string | null)[]>([])
  const [failed, setFailed] = useState(false)
  const [active, setActiveState] = useState(0)
  const [view, setView] = useState(() => store.get('reader', VIEW))
  const [panel, setPanel] = useState(false)
  const [resumed, setResumed] = useState(false)
  const [narrow, setNarrow] = useState(() => window.matchMedia(NARROW).matches)
  const [paneWidth, setPaneWidth] = useState(0)
  const [theme, nextTheme] = useTheme()
  const [size, setSize] = useFontSize()
  const paperPane = useRef<HTMLDivElement>(null)
  const notesPane = useRef<HTMLDivElement>(null)
  const panelBox = useRef<HTMLDivElement>(null)
  const parts = useMemo(() => paper.parts.filter((p) => p.partNumber), [paper])
  const saveKey = `read:${paper.slug}`

  /** What moves the panes, kept outside React: it changes on every frame. */
  const live = useRef({
    spots: [] as Spot[],
    lead: null as Side | null,       // the pane under the reader's hand; the other one follows
    pin: 0,                          // the box that both panes must show until the reader moves one (a link, a resume, Next)
    title: '',                       // the same for the start of a part, whose title stays at the top of the notes
    active: 0,
    pointerX: 0.25,                  // two columns: the reader looks at the column under the pointer
    from: 0,                         // the box at the reading line when the paper was taken: it does not count as a move
    wait: 0, url: 0,                 // timers: the notes follow a paper scroll, and the address follows the passage
    aimP: null as { n: number; share: number } | null,       // where each pane is going, to aim again when the sizes change on the way
    aimN: null as { n: number } | { part: string } | null,
    paper: null as Glide | null, notes: null as Glide | null,
    anchorP: null as { page: number; at: number; left: number } | null,
    anchorN: null as { el: Element; at: number } | null,
    started: false,
  }).current

  /** The passage being read. The browser remembers it at once; the address follows when the reading rests.
   *  part: the start of this part was opened, so the address keeps ?part= until the reader moves on. */
  const setActive = useCallback((n: number, part = '') => {
    live.active = n
    setActiveState(n)
    store.set(saveKey, { n })
    clearTimeout(live.url)
    live.url = window.setTimeout(() => {
      const url = new URL(location.href)
      url.searchParams.delete(part ? 'at' : 'part')
      url.searchParams.set(part ? 'part' : 'at', part || String(n))
      history.replaceState(history.state, '', url)
    }, 400)
  }, [live, saveKey])
  const update = (part: Partial<typeof VIEW>) => setView((v) => ({ ...v, ...part }))
  useEffect(() => store.set('reader', view), [view])

  // the reader fills the window; the page itself does not scroll
  useLayoutEffect(() => {
    document.documentElement.classList.add('pr-lock')
    live.paper = new Glide(paperPane.current!)
    live.notes = new Glide(notesPane.current!)
    const mq = window.matchMedia(NARROW), onNarrow = () => setNarrow(mq.matches)
    mq.addEventListener('change', onNarrow)
    notesPane.current!.focus({ preventScroll: true })      // the arrow keys and Space scroll at once
    return () => { document.documentElement.classList.remove('pr-lock'); mq.removeEventListener('change', onNarrow); live.paper?.stop(); live.notes?.stop(); clearTimeout(live.wait); clearTimeout(live.url) }
  }, [live])

  useEffect(() => {
    let on = true
    const mapUrl = `${BASE}${paper.reader}`
    const task = pdfjs.getDocument({ url: mapUrl.replace(/\.json$/, '.pdf'), verbosity: pdfjs.VerbosityLevel.ERRORS })       // the map and the paper have the same name
    task.promise.then((d) => on && setDoc(d)).catch(() => on && setFailed(true))
    fetch(mapUrl).then((r) => r.json() as Promise<ReaderMap>).then((m) => on && setMap(m)).catch(() => on && setFailed(true))
    Promise.all(parts.map((p) => loadPage(p.route).then((r) => r.html).catch(() => null))).then((h) => on && setHtml(h))
    return () => { on = false; task.destroy() }
  }, [paper, parts])

  const retry = (i: number) => { loadPage(parts[i].route).then((r) => setHtml((h) => h.map((x, k) => (k === i ? r.html : x)))).catch(() => { /* the button stays */ }) }

  const byN = useMemo(() => new Map((map?.boxes ?? []).map((b) => [b.n, b])), [map])
  const onPage = useMemo(() => {
    const out: { box: Box; r: Region }[][] = (map?.pages ?? []).map(() => [])
    for (const box of map?.boxes ?? []) for (const r of box.regions) out[r.page]?.push({ box, r })
    return out
  }, [map])
  const cut = useMemo<[number, number]>(() => map?.view ?? [0, map?.pages[0]?.[0] ?? 612], [map])

  // 100% shows the printed width of the page. On a phone it shows one text column, and the pane moves between the columns.
  const printed = cut[1] - cut[0]
  const fit = narrow && map?.col && paneWidth ? Math.max(1, Math.min(printed / map.col, (1.6 * printed) / paneWidth)) : 1
  const width = view.zoom * fit

  /** Where each box is in both panes, in scroll coordinates. */
  const measure = useCallback(() => {
    const P = paperPane.current, N = notesPane.current
    if (!P || !N || !map) return
    const pr = P.getBoundingClientRect(), nr = N.getBoundingClientRect()
    const pages = [...P.querySelectorAll<HTMLElement>('[data-page]')].map((el) => el.getBoundingClientRect())
    const list: Spot[] = []
    for (const el of N.querySelectorAll<HTMLElement>('[data-box]')) {
      const box = byN.get(Number(el.dataset.box))
      if (!box) continue
      // only the passages next to the first one; a footnote or appendix far away would make the paper jump
      const regs = box.regions.filter((r) => Math.abs(r.page - box.regions[0].page) <= 1 && pages[r.page]).map((r) => {
        const page = pages[r.page], [w, h] = map.pages[r.page]
        const y = (v: number) => page.top - pr.top + P.scrollTop + (v / h) * page.height
        const ink = Math.min(r.clip[2], ...r.hl.map((q) => q[0]).filter((x) => x >= r.clip[0] - 2))      // some marks lie in the other column
        const unit = page.width / (cut[1] - cut[0]), spare = P.clientWidth - (r.clip[2] - r.clip[0]) * unit       // the whole passage fits: show its left edge
        const from = spare >= 0 || ink >= r.clip[2] ? r.clip[0] : ink
        const right = r.clip[2] - r.clip[0] < 0.55 * w && r.clip[0] > 0.45 * w
        return { top: y(r.clip[1]), bot: y(r.clip[3]), order: 2 * r.page + (right ? 1 : 0) + r.clip[1] / h, x: (r.clip[0] + r.clip[2]) / 2 / w, left: page.left - pr.left + P.scrollLeft + (from - cut[0]) * unit - (spare >= 0 ? Math.min(14, spare / 2) : 14) }
      })
      const er = el.getBoundingClientRect()
      list.push({ n: box.n, el, top: er.top - nr.top + N.scrollTop, bot: er.bottom - nr.top + N.scrollTop, part: parts.findIndex((p) => p.slug === box.part), aside: false, regs })
    }
    for (let p = 0; p < parts.length; p++) {
      const mine = list.filter((s) => s.part === p), keep = inOrder(mine)
      for (const s of mine) { s.aside = s.regs.length > 0 && !keep.has(s.n); s.el.classList.toggle('pr-aside', s.aside) }
    }
    live.spots = list
  }, [map, byN, parts, cut, live])

  /** Bring a passage into the middle of the paper pane. A passage that is already easy to see does not move. */
  const showPassage = useCallback((s: Spot, share = 0, instant = false) => {
    const P = paperPane.current, r = s.regs[Math.min(s.regs.length - 1, Math.floor(share * s.regs.length))]
    if (!P || !r) return
    live.aimP = { n: s.n, share }
    const H = P.clientHeight, tall = r.bot - r.top, at = live.paper!.top
    const seen = r.top >= at + 0.08 * H && r.bot <= at + 0.7 * H
    const top = seen ? at : tall < 0.8 * H ? r.top - Math.max(20, (H - tall) * 0.3) : r.top - 20
    const room = P.scrollWidth - P.clientWidth
    live.paper!.to(top, room > 4 ? (r.left < 0.2 * P.clientWidth && room < 0.2 * P.clientWidth ? 0 : r.left) : 0, instant)
  }, [live])

  const showNotes = useCallback((s: Spot, instant = false) => {
    const N = notesPane.current
    if (!N) return
    live.aimN = { n: s.n }
    live.notes!.to(s.top - Math.max(14, 0.18 * N.clientHeight - (s.bot - s.top) / 2), 0, instant)
  }, [live])

  /** The start of a part in the notes. */
  const showTitle = useCallback((slug: string, instant = false) => {
    const N = notesPane.current, sec = N?.querySelector<HTMLElement>(`[data-part="${slug}"]`)
    if (!N || !sec) return
    live.aimN = { part: slug }
    live.notes!.to(sec.getBoundingClientRect().top - N.getBoundingClientRect().top + N.scrollTop, 0, instant)
  }, [live])

  /** The passage at the reading line of the paper. */
  const atLine = useCallback((): Spot | undefined => {
    const P = paperPane.current
    if (!P) return
    const line = readingLine(P, 0.35), v0 = P.scrollTop, v1 = v0 + P.clientHeight
    const cur = live.spots.find((s) => s.n === live.active)?.part ?? -1
    // Two parts may explain the same page. Stay with the part being read while it has a passage at the line or on both
    // sides of it; past its last passage on screen, the part of the next lines takes over.
    const mine = live.spots.flatMap((s) => (s.part === cur && !s.aside ? s.regs : [])).filter((r) => r.bot >= v0 && r.top <= v1)
    const below = mine.some((r) => r.bot >= line), above = mine.some((r) => r.top <= line)
    const ok = (s: Spot) => !mine.length || s.part === cur || (!below && s.part > cur) || (!above && s.part < cur)
    const hits = live.spots.flatMap((s) => (s.aside || !ok(s) ? [] : s.regs.map((r) => ({ s, r })))).filter(({ r }) => r.top <= line && line <= r.bot)
    // two columns can both cross the line: take the one under the pointer, else the part nearest the one being read
    const far = (s: Spot) => (cur < 0 ? s.part : s.part >= cur ? 2 * (s.part - cur) : 2 * (cur - s.part) + 1)
    hits.sort((a, b) => Math.abs(a.r.x - live.pointerX) - Math.abs(b.r.x - live.pointerX) || far(a.s) - far(b.s) || a.s.n - b.s.n)
    return hits[0]?.s
  }, [live])

  /** The pane that the reader moves leads. The other one stays still while the reader is inside one passage, and glides
   *  once to the next: an explanation is many times longer than its passage, so an equal pace would race past. */
  const follow = useCallback((from: Side) => {
    const P = paperPane.current, N = notesPane.current
    if (!P || !N) return
    if (from === 'paper') {
      const s = atLine()
      if (!s || s.n === live.from) return
      live.from = 0
      if (s.n === live.active) return
      setActive(s.n)
      clearTimeout(live.wait)       // a fast scroll passes many passages: the notes move when it slows down
      live.wait = window.setTimeout(() => { const now = live.spots.find((x) => x.n === s.n); if (now && live.lead === 'paper') showNotes(now) }, 130)
    } else {
      const line = readingLine(N, 0.18)
      let cur: Spot | undefined
      for (const s of live.spots) { if (s.top > line) break; cur = s }
      // at the start of a part, before its first box: that part's first box, not the last box of the part before
      const y = N.getBoundingClientRect().top - N.scrollTop
      let partAt = -1
      N.querySelectorAll<HTMLElement>('[data-part]').forEach((sec, i) => { if (sec.getBoundingClientRect().top - y <= line) partAt = i })
      if (partAt >= 0 && partAt !== cur?.part) cur = live.spots.find((s) => s.part === partAt) ?? cur
      if (!cur) return
      if (!cur.aside && cur.regs.length) showPassage(cur, Math.min(0.999, Math.max(0, (line - cur.top) / Math.max(1, cur.bot - cur.top))))
      if (cur.n !== live.active) setActive(cur.n)
    }
  }, [live, atLine, setActive, showNotes, showPassage])

  /** Remember what is at the reading line, so that a new width, text size or loaded picture does not lose the place. */
  const remember = useCallback(() => {
    const P = paperPane.current, N = notesPane.current
    if (!P || !N) return
    const pr = P.getBoundingClientRect(), nr = N.getBoundingClientRect(), py = pr.top + 0.35 * pr.height, ny = nr.top + 0.18 * nr.height
    for (const el of P.querySelectorAll<HTMLElement>('[data-page]')) {
      const r = el.getBoundingClientRect()
      if (r.bottom >= py) { live.anchorP = { page: Number(el.dataset.page), at: (py - r.top) / r.height, left: (P.clientWidth / 2 - (r.left - pr.left)) / r.width }; break }
    }
    const el = document.elementsFromPoint(nr.left + nr.width / 2, ny).find((e) => N.contains(e) && e !== N && !e.matches('.pr-notes-in, .pr-part, .prose'))
    if (el) { const r = el.getBoundingClientRect(); live.anchorN = { el, at: (ny - r.top) / Math.max(1, r.height) } }
  }, [live])

  const settle = useCallback(() => {
    const P = paperPane.current, N = notesPane.current
    if (!P || !N) return
    measure()
    const pinned = live.pin ? live.spots.find((s) => s.n === live.pin) : undefined
    if (pinned) {        // still on its way, or just arrived: aim again at the measured place
      showPassage(pinned, 0, !live.paper!.moving)
      showNotes(pinned, !live.notes!.moving)
      return
    }
    const { anchorP: a, anchorN: b, aimP, aimN } = live
    if (live.title) {
      const s = live.spots.find((x) => x.n === aimP?.n)
      if (s) showPassage(s, 0, !live.paper!.moving)
      showTitle(live.title, !live.notes!.moving)
      return
    }
    if (live.paper!.moving && aimP) { const to = live.spots.find((s) => s.n === aimP.n); if (to) showPassage(to, aimP.share) }
    if (live.notes!.moving && aimN) { if ('part' in aimN) showTitle(aimN.part); else { const to = live.spots.find((s) => s.n === aimN.n); if (to) showNotes(to) } }
    if (a && !live.paper!.moving) {
      const r = P.querySelector(`[data-page="${a.page}"]`)?.getBoundingClientRect(), pr = P.getBoundingClientRect()
      if (r) P.scrollTo({ top: P.scrollTop + r.top + a.at * r.height - pr.top - 0.35 * pr.height, left: P.scrollLeft + (r.left - pr.left) + a.left * r.width - P.clientWidth / 2, behavior: 'instant' })
    }
    if (b?.el.isConnected && !live.notes!.moving && live.started) {
      const r = b.el.getBoundingClientRect(), nr = N.getBoundingClientRect()
      if (r.height) N.scrollTop += r.top + b.at * r.height - nr.top - 0.18 * nr.height
    }
  }, [live, measure, showNotes, showPassage, showTitle])

  // the notes: give each box of this paper its number, and mark what the short notes leave out
  useEffect(() => {
    const N = notesPane.current
    if (!N || !map || !html.length) return
    const byId = new Map(map.boxes.map((b) => [`${b.part}/${b.id}`, b]))
    for (const sec of N.querySelectorAll<HTMLElement>('[data-part]')) {
      for (const aside of sec.querySelectorAll<HTMLElement>('.callout-paper')) {
        if (aside.dataset.box) continue
        const src = aside.querySelector('.pp-shot img')?.getAttribute('src') ?? ''
        const box = byId.get(`${sec.dataset.part}/${src.split('/').pop()?.replace(/\.png$/, '')}`)
        if (!box) continue
        aside.dataset.box = String(box.n)
        aside.classList.add('pr-box')
        const tag = document.createElement('button')
        tag.type = 'button'
        tag.className = 'pr-tag'
        tag.dataset.go = String(box.n)
        tag.innerHTML = `<b>${box.n}</b><span>Page ${box.regions[0].page + 1}</span>`
        tag.title = 'Show this passage in the paper'
        aside.querySelector('.pp-head')?.prepend(tag)
        for (const pill of aside.querySelectorAll('.pp-pill')) if (/^page \d+$/i.test(pill.textContent ?? '')) pill.remove()     // the tag says it
      }
      // short notes: the boxes, the summary sketches, and the headings that have one of these under them
      let used = false
      for (const el of [...(sec.querySelector('.prose')?.children ?? [])].reverse()) {
        const box = el.matches('.pr-box') || !!el.querySelector('.pr-box'), head = /^H[1-6]$/.test(el.tagName)
        const keep = box || el.matches('.sketch')
        el.classList.toggle('pr-extra', !(keep || (head && used)))
        if (keep) used = true
        else if (head) used = false
      }
    }
    settle()
  }, [map, html, settle])

  // pictures, maths, a new width or text size change the heights: keep the place, before the change is painted
  useEffect(() => {
    const P = paperPane.current, N = notesPane.current
    if (!P || !N) return
    const ro = new ResizeObserver(() => { setPaneWidth(P.clientWidth); settle() })
    for (const el of [P, N, P.firstElementChild!, N.firstElementChild!]) ro.observe(el)
    return () => ro.disconnect()
  }, [settle])

  /** Show box n in both panes, or only in the one that was not clicked. */
  const go = useCallback((n: number, only?: Side, instant = false) => {
    const s = live.spots.find((x) => x.n === n)
    if (!s) return
    clearTimeout(live.wait)
    live.lead = null                 // both panes move by themselves now, so nothing may echo
    live.started = true
    live.pin = only ? 0 : n
    live.title = ''
    setActive(n)
    setResumed(false)
    if (only !== 'notes') showPassage(s, 0, instant)
    if (only !== 'paper') showNotes(s, instant)
  }, [live, setActive, showNotes, showPassage])
  /** A click on a passage. If more than one part explains it: the part being read, else the nearest. */
  const pick = useCallback((ns: number[]) => {
    const part = (n: number) => live.spots.find((s) => s.n === n)?.part ?? 0, cur = part(live.active)
    if (ns.includes(live.active)) return go(live.active, 'notes')
    go([...ns].sort((a, b) => Math.abs(part(a) - cur) - Math.abs(part(b) - cur))[0], 'notes')
  }, [go, live])
  const total = map?.boxes.length ?? 0
  const step = useCallback((d: number) => { 
    const ns = live.spots.map((s) => s.n).filter((n) => (n - live.active) * d > 0)       // a part that did not load has no passages here
    if (ns.length) go(d > 0 ? Math.min(...ns) : Math.max(...ns))
  }, [go, live])

  /** Open the notes at the start of a part, and the paper at the first passage that the part explains. */
  const showPart = useCallback((slug: string, instant = false) => {
    const mine = live.spots.filter((x) => parts[x.part]?.slug === slug), s = mine.find((x) => !x.aside && x.regs.length) ?? mine[0]
    clearTimeout(live.wait)
    live.lead = null
    live.pin = 0
    live.title = slug
    live.started = true
    setResumed(false)
    if (s) { setActive(s.n, slug); showPassage(s, 0, instant) }
    showTitle(slug, instant)
  }, [live, parts, setActive, showPassage, showTitle])

  // open at ?at=24 (a passage), at ?part=part-2-the-task, or where the reader stopped the last time
  const opened = useRef(false)
  useEffect(() => {
    if (opened.current || !html.length || !live.spots.length || !paneWidth) return
    opened.current = true
    const at = Number(params.get('at')), part = params.get('part'), last = store.get(saveKey, { n: 0 }).n
    if (byN.has(at)) go(at, undefined, true)
    else if (part) showPart(part, true)
    else if (last > 1 && byN.has(last)) { go(last, undefined, true); setResumed(true) }
  }, [params, html, map, paneWidth, byN, go, showPart, saveKey, live])

  const lead = (side: Side) => () => {
    live[side]?.stop()
    live.pin = 0
    live.title = ''
    if (live.lead === side) return
    clearTimeout(live.wait)
    live.lead = side
    live.started = true
    live.from = side === 'paper' ? atLine()?.n ?? 0 : 0
    remember()
  }
  const frames = useRef<Record<Side, number>>({ paper: 0, notes: 0 })
  const onScroll = (side: Side) => () => {
    if (frames.current[side]) return
    frames.current[side] = requestAnimationFrame(() => {
      frames.current[side] = 0
      if (live.lead === side) follow(side)
      if (!live.pin && !live.title) remember()
    })
  }

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') { setPanel(false); return }
      if (e.metaKey || e.ctrlKey || e.altKey || (e.target as HTMLElement).closest('input, select, textarea, [role=dialog], [role=separator], .pp-lightbox')) return
      const d = e.key === 'j' || e.key === 'ArrowRight' ? 1 : e.key === 'k' || e.key === 'ArrowLeft' ? -1 : 0
      const P = paperPane.current
      if (d && e.key.startsWith('Arrow') && P?.contains(e.target as Node) && P.scrollWidth > P.clientWidth + 4) { lead('paper')(); return }      // a zoomed page moves sideways
      if (d) { e.preventDefault(); step(d) }
    }
    const onDown = (e: PointerEvent) => { if (!panelBox.current?.contains(e.target as Node)) setPanel(false) }
    window.addEventListener('keydown', onKey)
    window.addEventListener('pointerdown', onDown)
    return () => { window.removeEventListener('keydown', onKey); window.removeEventListener('pointerdown', onDown) }
  }, [step, live])

  const setZoom = useCallback((z: number) => setView((v) => ({ ...v, zoom: clampZoom(z) })), [])
  useEffect(() => {
    // a pinch on the trackpad arrives as a wheel with ctrl: it sizes the paper, not the whole page
    const P = paperPane.current!
    const onWheel = (e: WheelEvent) => { if (e.ctrlKey) { e.preventDefault(); live.pin = 0; live.title = ''; remember(); setView((v) => ({ ...v, zoom: clampZoom(v.zoom * Math.exp(-e.deltaY / 120)) })) } }
    P.addEventListener('wheel', onWheel, { passive: false })
    // a click on a number in the notes shows that passage in the paper
    const N = notesPane.current!
    const onClick = (e: MouseEvent) => { const t = (e.target as HTMLElement).closest<HTMLElement>('[data-go]'); if (t) go(Number(t.dataset.go), 'paper') }
    N.addEventListener('click', onClick)
    return () => { P.removeEventListener('wheel', onWheel); N.removeEventListener('click', onClick) }
  }, [go, live, remember])

  useEffect(() => {
    const N = notesPane.current
    N?.querySelector('.pr-box.on')?.classList.remove('on')
    N?.querySelector(`[data-box="${active}"]`)?.classList.add('on')
  }, [active, html, map])

  // the bar between the panes: drag it, use the arrow keys, or double-click for the normal place
  const key = narrow ? 'stack' : 'split'
  const setSplit = (v: number) => update({ [key]: Math.min(0.72, Math.max(narrow ? 0.18 : 0.28, v)) })
  const drag = (e: ReactPointer<HTMLDivElement>) => {
    const root = e.currentTarget.parentElement!.getBoundingClientRect(), bar = e.currentTarget
    bar.setPointerCapture(e.pointerId)
    const move = (ev: PointerEvent) => setSplit(narrow ? (ev.clientY - root.top) / root.height : (ev.clientX - root.left) / root.width)
    const up = () => { bar.removeEventListener('pointermove', move); bar.removeEventListener('lostpointercapture', up) }
    bar.addEventListener('pointermove', move)
    bar.addEventListener('lostpointercapture', up)
  }
  const nudge = (e: ReactKey) => {
    const d = { ArrowLeft: -0.03, ArrowUp: -0.03, ArrowRight: 0.03, ArrowDown: 0.03 }[e.key]
    if (d) { e.preventDefault(); e.stopPropagation(); setSplit(view[key] + d) }
  }

  const box = byN.get(active)
  const partAt = box?.part ?? parts[0]?.slug
  const pane = (side: Side) => ({ onScroll: onScroll(side), onWheel: lead(side), onTouchStart: lead(side), onPointerDown: lead(side), onKeyDown: (e: ReactKey) => { if (SCROLL_KEYS.has(e.key)) lead(side)() }, tabIndex: 0, role: 'region' })
  return (
    <div className={`pr-root paper-theme${view.dark ? ' dark-page' : ''}${view.brief ? ' brief' : ''}`} style={{ ...accentStyle(paper), '--split': `${view.split * 100}%`, '--stack': `${view.stack * 100}%` } as CSSProperties}>
      <h1 className="sr-only">{paper.short}, read beside the paper</h1>
      <div className="pr-bar">
        <Link to={`/${paper.route}`} className="pr-back" aria-label={`Back to ${paper.short}`}><Chevron /><span>{paper.short}</span></Link>
        <select className="pr-jump" aria-label="Part" value={partAt} onChange={(e) => showPart(e.target.value)}>
          {parts.map((p) => <option key={p.slug} value={p.slug}>{p.partLabel}: {p.title}</option>)}
        </select>
        <div className="pr-step" role="group" aria-label="Passages">
          <button type="button" onClick={() => step(-1)} disabled={active <= 1} aria-keyshortcuts="k ArrowLeft"><Chevron />Previous</button>
          <span aria-live="polite">{active ? <><b>{active}</b> of {total}</> : total ? `${total} passages` : ''}</span>
          <button type="button" onClick={() => step(1)} disabled={!total || active >= total} aria-keyshortcuts="j ArrowRight">Next<Chevron /></button>
        </div>
        <Zoom zoom={view.zoom} set={setZoom} />
        <div className="pr-view" ref={panelBox}>
          <button type="button" className="pr-view-btn" aria-expanded={panel} aria-controls="pr-panel" onClick={() => setPanel((o) => !o)}>View</button>
          {panel && (
            <div className="pr-panel" id="pr-panel">
              <Choice label="Notes" options={['Full', 'Short']} value={view.brief} set={(brief) => { live.pin = live.active; live.title = ''; update({ brief }) }} />
              <Choice label="Paper" options={['White', 'Dark']} value={view.dark} set={(dark) => update({ dark })} />
              <div className="pr-row pr-only-narrow"><span>Paper size</span><Zoom zoom={view.zoom} set={setZoom} /></div>
              <div className="pr-row"><span>Text size</span><FontSizeControl size={size} setSize={setSize} /></div>
              <div className="pr-row"><span>Theme</span><button type="button" className="pr-theme" onClick={nextTheme}>{{ dark: 'Dark', dim: 'Dim', light: 'Light' }[theme]}</button></div>
              <p className="pr-keys"><kbd>J</kbd> next passage, <kbd>K</kbd> previous</p>
              {map && <a className="pr-dl" href={`${BASE}${map.pdf.replace(/^\//, '')}`} target="_blank" rel="noreferrer">Open the annotated PDF <Arrow /></a>}
            </div>
          )}
        </div>
        <div className="pr-progress" aria-hidden="true">
          {parts.map((p) => {
            const mine = map?.boxes.filter((b) => b.part === p.slug) ?? []
            return <i key={p.slug} style={{ flexGrow: mine.length || 1 }}><u style={{ transform: `scaleX(${mine.length ? Math.min(1, Math.max(0, (active - mine[0].n + 1) / mine.length)) : 0})` }} /></i>
          })}
        </div>
      </div>
      <div className="pr-split">
        <div ref={paperPane} className="pr-paper" {...pane('paper')} aria-label="The paper"
          onPointerMove={(e) => { const r = e.currentTarget.querySelector('.pr-page')?.getBoundingClientRect(); if (r) live.pointerX = (cut[0] + ((e.clientX - r.left) / r.width) * printed) / (map?.pages[0][0] ?? 612) }}>
          <div className="pr-pages" style={{ width: `${width * 100}%` }}>
            {failed && <div className="pr-msg">The paper could not be loaded. Refresh the page to try again.</div>}
            {map?.pages.map((s, i) => <PdfPage key={i} doc={doc} index={i} size={s} view={cut} boxes={onPage[i]} active={active} onPick={pick} />)}
          </div>
        </div>
        <div className="pr-handle" onPointerDown={drag} onKeyDown={nudge} onDoubleClick={() => update({ [key]: VIEW[key] })} tabIndex={0}
          role="separator" aria-orientation={narrow ? 'horizontal' : 'vertical'} aria-valuenow={Math.round(view[key] * 100)} aria-valuemin={narrow ? 18 : 28} aria-valuemax={72} aria-label="Size of the paper" />
        <div ref={notesPane} className="pr-notes" {...pane('notes')} aria-label="The explanation">
          <div className="pr-notes-in">
            {parts.map((p, i) => (
              <section key={p.slug} data-part={p.slug} className="pr-part">
                <h2 className="pr-part-title"><Link to={`/${p.route}`}>{p.partLabel}: {p.title}</Link></h2>
                {html[i] ? <Prose html={html[i]!} /> : html.length ? <div className="pr-msg">This part could not be loaded. <button type="button" className="btn" onClick={() => retry(i)}>Try again</button></div> : <div className="skeleton" />}
              </section>
            ))}
          </div>
        </div>
      </div>
      {resumed && (
        <div className="pr-resumed" role="status">
          You are back at passage {active}.
          <button type="button" onClick={() => go(1)}>Start again</button>
          <button type="button" onClick={() => setResumed(false)}>Stay here</button>
        </div>
      )}
    </div>
  )
}

export default function PaperRead() {
  const { paper: slug } = useParams()
  const paper = papers.find((p) => p.slug === slug)
  useTitle(paper ? `${paper.short}, read beside the paper` : undefined, paper ? `Read the ${paper.short} paper with its explanation beside it.` : undefined)
  if (!paper?.reader) return <NotFound />
  return <Reader key={paper.slug} paper={paper} />
}
