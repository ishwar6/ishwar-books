import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { Link, useLocation, useNavigate, useSearchParams } from 'react-router-dom'
import { SearchIcon, Close } from '../components/icons'
import MapCanvas from '../components/map/MapCanvas'
import PlanPanel, { TopicLinks } from '../components/map/PlanPanel'
import TopicList from '../components/map/TopicList'
import { EXAMPLE, areaIds, areas, byId, inHours, paths, planFor, planForPath, search, timeOf, topicsIn, type AreaId, type Topic } from '../components/map/plan'
import { readIds, useKnown } from '../components/map/useKnown'
import { useTitle } from '../lib/hooks'
import type { View } from '../three/map/mapScene'
import '../styles/topic-map.css'

export default function TopicMap() {
  useTitle('Topic map', 'Say what you want to understand and get a reading plan: what to read first, in which order, and how long it takes.')
  const [params, setParams] = useSearchParams()
  const navigate = useNavigate()
  const location = useLocation()
  const [mine, mark] = useKnown()
  const [no3d, setNo3d] = useState(false)
  const [pointed, setPointed] = useState<string | null>(null)
  const work = useRef<HTMLDivElement>(null), heading = useRef<HTMLHeadingElement>(null), box = useRef<HTMLInputElement>(null)
  const pane = useRef<HTMLElement>(null), toList = useRef(false)
  const move = useRef(false)      // a link in the page was used: bring its result into view

  // ---- the address says what the page shows ----
  const query = params.get('q') ?? ''
  const path = paths.find((p) => p.id === params.get('path'))
  const asked = byId.get(params.get('topic') ?? '')
  const area = areaIds.find((id) => id === params.get('group'))
  const list = params.get('view') === 'list' || no3d
  const shared = params.get('known')
  const known = useMemo(() => (shared === null ? mine : readIds(shared)), [shared, mine])

  const results = useMemo(() => (!path && !asked && query ? search(query) : undefined), [path, asked, query])
  const browse = !path && !asked && !query ? area : undefined
  const goal = path || results || browse ? undefined : asked ?? byId.get(EXAMPLE)!
  const plan = useMemo(() => (path ? planForPath(path.topics, known) : goal ? planFor(goal, known) : undefined), [path, goal, known])
  // the stop the reader is at, or the next one when that stop is known
  const at = path && asked ? path.topics.indexOf(asked.id) : -1
  const stop = at < 0 ? undefined : plan!.steps.find((t) => path!.topics.indexOf(t.id) >= at)

  const view = useMemo<View>(() => {
    const route = plan?.steps.map((t) => t.id) ?? []
    const links = path ? route.slice(1).map((id, i) => [route[i], id] as [string, string])
      : (plan?.steps ?? []).flatMap((t) => (t.needs ?? []).filter((id) => route.includes(id)).map((id) => [id, t.id] as [string, string]))
    const lit = results?.found.map((t) => t.id) ?? (browse ? topicsIn(browse).map((t) => t.id) : [])
    const main = goal?.id ?? stop?.id
    return { key: [path?.id, main, browse, ...route, '/', ...lit].join(), route, links, lit, main, area: browse, wide: !asked && !path && !results && !browse }
  }, [plan, path, asked, goal, stop, results, browse])

  /** An address on this page. List or map stays as it is. */
  const address = (next: Record<string, string>) => {
    const p = new URLSearchParams(next)
    if (params.get('view') === 'list') p.set('view', 'list')
    return `?${p}`   // no path: a new path would send the page back to its top
  }
  const toTopic = (t: Topic) => address({ topic: t.id })
  /** On a learning path its own stops are places on the path, for the same reader. */
  const toStop = (t: Topic) => (path?.topics.includes(t.id) ? address({ path: path.id, topic: t.id, ...(shared !== null && { known: shared }) }) : toTopic(t))
  const toArea = (id: AreaId) => address({ group: id })

  const now = path?.id ?? goal?.id ?? browse ?? ''
  useEffect(() => {
    setPointed(null)
    if (!move.current) return
    move.current = false
    heading.current?.focus({ preventScroll: true })
    // on a phone the list is above the plan
    const phone = window.matchMedia('(max-width: 960px)').matches, target = phone && list ? heading.current : work.current
    const top = target?.getBoundingClientRect().top ?? 0
    if (top < 60 || top > window.innerHeight * 0.45) target?.scrollIntoView({ block: 'start', behavior: 'instant' })
  }, [now, list])
  useEffect(() => {
    if (!toList.current || query) return
    toList.current = false
    pane.current?.focus({ preventScroll: true })
    if ((pane.current?.getBoundingClientRect().top ?? 0) < 60) pane.current?.scrollIntoView({ block: 'start', behavior: 'instant' })
  }, [query])
  const onPick = () => { move.current = true }

  function type(value: string) {
    // the search remembers where it began, and clearing it goes back there
    const begun: string | undefined = query ? location.state?.begun : params.toString()
    if (!value && begun !== undefined && new URLSearchParams(begun).get('view') === params.get('view')) { navigate(-1); return }
    const next = new URLSearchParams(value ? { q: value } : begun)
    if (params.get('view') === 'list') next.set('view', 'list'); else next.delete('view')
    setParams(next, { replace: !!query, preventScrollReset: true, state: value ? { begun } : null })
  }
  function clear() { type(''); box.current?.focus() }
  const resultLinks = () => [...(work.current?.querySelectorAll<HTMLElement>('.tm-results a') ?? [])]
  function onSearchKey(e: KeyboardEvent) {
    if (e.key === 'Escape' && query) { e.preventDefault(); clear() }
    if (e.key === 'ArrowDown' && results) { e.preventDefault(); resultLinks()[0]?.focus() }
  }
  function onResultKey(e: KeyboardEvent) {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return
    const all = resultLinks(), i = all.indexOf(e.target as HTMLElement) + (e.key === 'ArrowDown' ? 1 : -1)
    e.preventDefault()
    if (i < 0) box.current?.focus(); else all[Math.min(i, all.length - 1)]?.focus()
  }

  function pick(id: string) {
    navigate(toStop(byId.get(id)!))
  }
  function setKnown(ids: string[], on: boolean) {
    if (shared === null) { mark(ids, on); return }
    const next = new Set(known), p = new URLSearchParams(params)   // a shared plan keeps its own list, in the address only
    ids.forEach((id) => (on ? next.add(id) : next.delete(id)))
    p.set('known', [...next].join(','))
    setParams(p, { replace: true, preventScrollReset: true })
  }
  const share = () => {
    const p = new URLSearchParams(path ? { path: path.id } : { topic: goal!.id })
    if (stop) p.set('topic', stop.id)
    // empty means: the whole plan, whatever the other reader knows
    const outside = path ? path.topics.flatMap((id) => byId.get(id)!.needs ?? []).filter((id) => known.has(id)) : []
    p.set('known', [...new Set([...plan!.skipped.map((t) => t.id), ...outside])].join(','))
    const base = typeof window === 'undefined' ? '' : window.location.origin
    return `${base}${import.meta.env.BASE_URL}map/?${p}`
  }
  const setView = (value: 'map' | 'list') => {
    const p = new URLSearchParams(params)
    if (value === 'list') p.set('view', 'list'); else p.delete('view')
    setNo3d(false)
    setParams(p, { replace: true, preventScrollReset: true, state: location.state })
  }
  /** From a search without results to the list. */
  const seeAll = () => {
    toList.current = true
    navigate('?view=list')
  }

  const said = plan ? `${path?.title ?? goal!.label}: ${plan.steps.length} steps, ${inHours(timeOf(plan.steps).minutes)}${stop ? `. You are at ${stop.label}` : ''}` : results ? `${results.found.length} topics found` : `${areas[browse!].label}: ${topicsIn(browse!).length} topics`
  return (
    <div className="topic-map">
      <header className="tm-ask">
        <h1><label htmlFor="tm-goal">What do you want to understand?</label></h1>
        <form className="tm-search" role="search" onSubmit={(e) => { e.preventDefault(); if (results?.exact && results.found.length) { onPick(); navigate(toTopic(results.found[0])) } else resultLinks()[0]?.focus() }}>
          <SearchIcon />
          <input id="tm-goal" ref={box} type="search" enterKeyHint="go" autoComplete="off" placeholder="Try KV cache or RAG" value={query} onChange={(e) => type(e.target.value)} onKeyDown={onSearchKey} />
          {query && <button type="button" onClick={clear} aria-label="Clear search"><Close /></button>}
        </form>
        <nav className="tm-paths" aria-label="Learning paths">
          {paths.map((p) => <Link key={p.id} to={address({ path: p.id })} onClick={onPick} aria-current={path?.id === p.id ? 'true' : undefined}>{p.title}</Link>)}
        </nav>
      </header>

      <div className={`tm-work${results ? ' is-searching' : ''}`} ref={work}>
        <section ref={pane} tabIndex={-1} className={`tm-pane${list ? ' is-list' : ''}`} aria-label={list ? 'All topics' : 'Map'}>
          <div className="tm-bar">
            <select data-keep aria-label="Browse an area" value={browse ?? ''} onChange={(e) => navigate(e.target.value ? toArea(e.target.value as AreaId) : address({}))}>
              <option value="">Browse an area</option>
              {areaIds.map((id) => <option key={id} value={id}>{areas[id].label}</option>)}
            </select>
            <div className="tm-switch" data-keep role="group" aria-label="View">
              <button aria-pressed={!list} onClick={() => setView('map')}>Map</button>
              <button aria-pressed={list} onClick={() => setView('list')}>List</button>
            </div>
          </div>
          {no3d && <p className="tm-no3d" role="status">This browser cannot show the 3D map. The list has every topic.</p>}
          {list
            ? <TopicList steps={plan?.steps ?? []} main={goal?.id ?? stop?.id} area={browse} to={toStop} onPick={onPick} />
            : <MapCanvas view={view} pointed={pointed} onTopic={pick} onArea={(id) => navigate(toArea(id))} onFail={() => setNo3d(true)} />}
        </section>

        <section className="tm-panel" aria-labelledby="tm-topic-title">
          <span className="visually-hidden" role="status">{said}</span>
          {plan && <PlanPanel
            key={now} title={path?.title ?? goal!.label} text={path?.description ?? goal!.blurb} plan={plan} heading={heading}
            goal={goal} stop={stop} stops={path?.topics.map((id) => byId.get(id)!)}
            example={!asked && !path} known={known} share={share()} to={toTopic} onPick={onPick} onPoint={setPointed} onKnown={setKnown}
          />}
          {results && <div className="tm-results" onKeyDown={onResultKey}>
            <h2 id="tm-topic-title" ref={heading} tabIndex={-1}>{results.found.length ? (results.exact ? 'Choose a topic' : 'Closest topics') : 'No topics found'}</h2>
            {results.found.length ? <TopicLinks list={results.found} notes to={toTopic} onPick={onPick} onPoint={setPointed} />
              : <p>Try a shorter word, or <button className="tm-text" onClick={seeAll}>see every topic</button>.</p>}
          </div>}
          {browse && <div className="tm-browse">
            <h2 id="tm-topic-title" ref={heading} tabIndex={-1}>{areas[browse].label}</h2>
            <TopicLinks list={topicsIn(browse)} notes to={toTopic} onPick={onPick} onPoint={setPointed} />
          </div>}
        </section>
      </div>
    </div>
  )
}
