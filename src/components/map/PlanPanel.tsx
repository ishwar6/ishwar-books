import { Fragment, useEffect, useRef, useState, type CSSProperties, type Ref } from 'react'
import { Link } from 'react-router-dom'
import { Arrow, Chevron } from '../icons'
import { areas, hrefOf, inHours, leadsTo, missingFor, pageAt, pageRoute, timeOf, type AreaId, type Plan, type Topic } from './plan'

export const areaStyle = (area: AreaId) => ({ '--c': areas[area].color }) as CSSProperties
const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`

/** Kind and length of the page a topic opens. The length is always that of the whole page. */
export function pageNote(route: string) {
  const { kind, minutes } = pageAt(route)!
  return minutes ? `${kind}, ${inHours(minutes)}` : kind
}

/** Topics as links to their own plan. */
export function TopicLinks({ list, to, onPick, onPoint, notes = false }: { list: Topic[]; to(t: Topic): string; onPick(): void; onPoint(id: string | null): void; notes?: boolean }) {
  return (
    <ul className="tm-links">
      {list.map((t) => (
        <li key={t.id}>
          <Link to={to(t)} style={areaStyle(t.group)} data-topic={t.id} onClick={onPick} onPointerEnter={() => onPoint(t.id)} onPointerLeave={() => onPoint(null)}>
            <span><b>{t.label}</b>{notes && <small>{t.blurb}</small>}</span><Chevron />
          </Link>
        </li>
      ))}
    </ul>
  )
}

interface Props {
  title: string
  text: string
  plan: Plan
  heading: Ref<HTMLHeadingElement>
  /** the topic the plan is for. A learning path has none. */
  goal?: Topic
  /** the stop of a learning path the reader is at */
  stop?: Topic
  stops?: Topic[]
  example?: boolean
  known: ReadonlySet<string>
  share: string
  to(t: Topic): string
  onPick(): void
  onPoint(id: string | null): void
  onKnown(ids: string[], on: boolean): void
}

export default function PlanPanel({ title, text, plan, heading, goal, stop, stops, example, known, share, to, onPick, onPoint, onKnown }: Props) {
  const [copied, setCopied] = useState<'no' | 'yes' | 'by hand'>('no')
  const [all, setAll] = useState(false)
  const root = useRef<HTMLDivElement>(null)
  useEffect(() => setCopied('no'), [share])
  const { steps, skipped } = plan, { pages, minutes } = timeOf(steps)
  const next = stop ?? steps[0]
  const later = goal ? leadsTo(goal) : []
  // the button that was pressed goes away with its step: focus moves to the button that undoes it
  const setKnown = (t: Topic, on: boolean) => {
    onKnown([t.id], on)
    requestAnimationFrame(() => root.current?.querySelector<HTMLElement>(`[data-${on ? 'back' : 'know'}="${t.id}"]`)?.focus())
  }
  async function copy() {
    try { await navigator.clipboard.writeText(share); setCopied('yes') } catch { setCopied('by hand') }
  }
  return (
    <div className="tm-plan" ref={root}>
      <h2 ref={heading} tabIndex={-1} id="tm-topic-title">{title}</h2>
      <p className="tm-blurb">{text}</p>
      {steps.length ? (
        <p className="tm-time">
          {example && 'Example plan: '}{plural(steps.length, 'step')}{pages < steps.length && ` on ${plural(pages, 'page')}`}, <b>{inHours(minutes)}</b> {pages > 1 ? 'if you read each page in full' : 'for the whole page'}
          {stop && <span>You are at stop {steps.indexOf(stop) + 1} of {steps.length}</span>}
        </p>
      ) : <p className="tm-time">You know every stop on this path.</p>}
      <div className="tm-act">
        {next && <Link className="btn primary" to={hrefOf(next.route)}><span>{stop ? 'Continue' : 'Start'} with {next.label}</span><Arrow /></Link>}
        <button className="btn" onClick={copy}>Copy link</button>
        <span className="tm-copied" role="status">{copied === 'yes' && 'Link copied'}</span>
      </div>
      {copied === 'by hand' && <label className="tm-share">Copy this address<input readOnly value={share} onFocus={(e) => e.target.select()} autoFocus /></label>}

      {(steps.length > 1 || !goal) && (
        <ol className="tm-steps" aria-label="Reading order">
          {steps.map((t, n) => {
            const missing = stops ? missingFor(t, stops, known) : []
            const same = steps.findIndex((x) => pageRoute(x.route) === pageRoute(t.route))
            return (
              <li key={t.id} data-step={t.id} style={areaStyle(t.group)} aria-current={t === stop ? 'step' : undefined} onPointerEnter={() => onPoint(t.id)} onPointerLeave={() => onPoint(null)}>
                <span className="tm-n" aria-hidden="true">{n + 1}</span>
                <div>
                  <Link className="tm-step" to={hrefOf(t.route)}>{t.label}&nbsp;<Arrow /></Link>
                  {t !== goal && <p>{t.blurb}</p>}
                  <span className="tm-note">{same < n ? `On the same page as step ${same + 1}` : pageNote(t.route)}</span>
                  {missing.length > 0 && <span className="tm-note">Also needs {missing.map((x, i) => <Fragment key={x.id}>{i > 0 && ', '}<Link to={to(x)} onClick={onPick}>{x.label}</Link></Fragment>)}</span>}
                </div>
                {t !== goal && <button className="tm-know" data-know={t.id} onClick={() => setKnown(t, true)} aria-label={`I know this: ${t.label}`}>I know this</button>}
              </li>
            )
          })}
        </ol>
      )}

      {skipped.length > 0 && (
        <div className="tm-skipped">
          <h3>You know</h3>
          <ul>
            {skipped.map((t) => <li key={t.id}><span>{t.label}</span><button data-back={t.id} onClick={() => setKnown(t, false)} aria-label={`Put back: ${t.label}`}>Put back</button></li>)}
          </ul>
        </div>
      )}
      {later.length > 0 && <>
        <h3>Leads to</h3>
        <TopicLinks list={all ? later : later.slice(0, 4)} to={to} onPick={onPick} onPoint={onPoint} />
        {!all && later.length > 4 && <button className="tm-more" onClick={() => setAll(true)}>Show {later.length - 4} more</button>}
      </>}
      {goal?.also && <>
        <h3>More on this topic</h3>
        <ul className="tm-links">
          {goal.also.map((route) => <li key={route}><Link to={hrefOf(route)}><span><b>{pageAt(route)!.title}</b><small>{pageNote(route)}</small></span><Arrow /></Link></li>)}
        </ul>
      </>}
    </div>
  )
}
