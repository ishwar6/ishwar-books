/* Shared pieces of the DeepSeek-R1 demo: controls, a loader hook, SVG charts with a hover and tap readout, and an
   answer viewer that colours the tags. Colours come from classes in deepseek-r1-demo.css (theme tokens and the
   --demo-c1..c6 data colours); one meaning per colour across the whole demo:
   acc = accuracy reward (c1), fmt = format reward (c5), len = thinking and length (c6), kl = KL and the reference
   model (c2), clip = the clip and epsilon (c4), good / bad = right or positive, wrong or negative. */
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type PointerEvent as RPE } from 'react'
import { load } from './data'

export type Cls = 'acc' | 'fmt' | 'len' | 'kl' | 'clip' | 'good' | 'bad' | 'ink' | 'muted' | 'reward'

export function Seg<T extends string | number>({ value, options, onChange, label, small }: {
  value: T; options: { v: T; label: ReactNode; title?: string }[]; onChange: (v: T) => void; label: string; small?: boolean
}) {
  return (
    <div className={`r1-demo-seg${small ? ' is-small' : ''}`} role="radiogroup" aria-label={label}>
      {options.map((o) => (
        <button key={String(o.v)} type="button" role="radio" aria-checked={value === o.v} title={o.title} onClick={() => onChange(o.v)}>
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function Slider({ label, value, min, max, step, onChange, fmt, id }: {
  label: ReactNode; value: number; min: number; max: number; step: number; onChange: (v: number) => void; fmt?: (v: number) => string; id: string
}) {
  // The label is a span, not a <label>: a Tip inside a <label> would hand its tap to the slider.
  return (
    <div className="r1-demo-slider">
      <span className="r1-demo-label" id={`${id}-l`}>{label}</span>
      <input id={id} type="range" min={min} max={max} step={step} value={value} aria-labelledby={`${id}-l`}
        aria-valuetext={fmt ? fmt(value) : String(value)} onChange={(e) => onChange(Number(e.target.value))} />
      <output htmlFor={id}>{fmt ? fmt(value) : value}</output>
    </div>
  )
}

/** Play, pause and single steps for anything with a position (a training step, a stage of the pipeline). */
export function Transport({ playing, onPlay, onPrev, onNext, atStart, atEnd, what }: {
  playing: boolean; onPlay: () => void; onPrev: () => void; onNext: () => void; atStart: boolean; atEnd: boolean; what: string
}) {
  return (
    <div className="r1-demo-transport" role="group" aria-label={`Play or step through the ${what}s`}>
      <button type="button" onClick={onPrev} disabled={atStart} aria-label={`Previous ${what}`}><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M10.5 3 5.5 8l5 5" /></svg></button>
      <button type="button" className={`is-play${playing ? ' is-on' : ''}`} onClick={onPlay} aria-pressed={playing}>
        {playing
          ? <><svg viewBox="0 0 16 16" aria-hidden="true"><path className="is-fill" d="M4 3h3v10H4zM9 3h3v10H9z" /></svg>Pause</>
          : <><svg viewBox="0 0 16 16" aria-hidden="true"><path className="is-fill" d="M4.5 2.5v11l9-5.5z" /></svg>{atEnd ? 'Replay' : 'Play'}</>}
      </button>
      <button type="button" onClick={onNext} disabled={atEnd} aria-label={`Next ${what}`}><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M5.5 3l5 5-5 5" /></svg></button>
    </div>
  )
}

export const Busy = ({ text = 'Loading…' }: { text?: string }) => <div className="r1-demo-busy" role="status">{text}</div>
export const Err = ({ msg }: { msg: string }) => <div className="r1-demo-error" role="alert">{msg}</div>

/** Load one JSON file of public/demos/deepseek-r1/. */
export function useData<T>(name: string): { data: T | null; error: string | null } {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    let live = true
    load<T>(name).then((d) => { if (live) setData(d) }).catch((e) => { if (live) setError(String(e)) })
    return () => { live = false }
  }, [name])
  return { data, error }
}

/** The width of an element in CSS pixels, so charts draw at their real size and keep their text readable. */
export function useWidth<T extends HTMLElement>(fallback = 640): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null)
  const [w, setW] = useState(fallback)
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    const set = () => setW(Math.max(240, Math.round(el.getBoundingClientRect().width)))
    set()
    const ro = new ResizeObserver(set)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  return [ref, w]
}

export const fix = (v: number, d = 3) => (Number.isFinite(v) ? v.toFixed(d) : String(v))
export const sgn = (v: number, d = 3) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(d)
export const pct = (v: number, d = 1) => `${(100 * v).toFixed(d)}%`
/** A number of any size, readable: 0.0123, 1.62, 3.4e+8. */
export function num(v: number, d = 4): string {
  if (!Number.isFinite(v)) return String(v)
  const a = Math.abs(v)
  if (a !== 0 && (a >= 1e5 || a < 1e-4)) return v.toExponential(2).replace('-', '−')
  return v.toFixed(d).replace('-', '−')
}

/* ---------------- hover / tap readout for SVG charts ---------------- */

/** A small box inside the chart (it never leaves the chart), next to the pointer. */
export function ChartTip({ x, width, children }: { x: number | null; width: number; children: ReactNode }) {
  if (x === null) return null
  const right = x > width / 2
  return (
    <div className="r1-demo-charttip" role="status" style={right ? { right: Math.max(0, width - x + 10) } : { left: x + 10 }}>
      {children}
    </div>
  )
}

/* ---------------- line chart ---------------- */

export type Series = { label: string; cls: Cls; values: (number | null)[]; thin?: boolean; dash?: boolean; fmt?: (v: number) => string }

export function LineChart({ x, series, yMin, yMax, yTicks, xTicks, height = 220, cursor, onPick, fmtY = (v) => fix(v, 2), xLabel,
  yLabel, label, logY, marks, tipExtra }: {
  x: number[]; series: Series[]; yMin: number; yMax: number; yTicks: number[]; xTicks?: number[]; height?: number
  cursor?: number | null; onPick?: (i: number) => void; fmtY?: (v: number) => string; xLabel: string; yLabel?: string; label: string
  logY?: boolean; marks?: number[]; tipExtra?: (i: number) => ReactNode
}) {
  const [ref, W] = useWidth<HTMLDivElement>()
  const [hover, setHover] = useState<number | null>(null)
  const m = { l: 46, r: 12, t: 12, b: 34 }
  const H = height
  const x0 = x[0], x1 = x[x.length - 1]
  const sx = (v: number) => m.l + ((v - x0) / Math.max(1e-9, x1 - x0)) * (W - m.l - m.r)
  const ty = (v: number) => (logY ? Math.log10(Math.max(v, 1e-12)) : v)
  const sy = (v: number) => m.t + (1 - (ty(v) - ty(yMin)) / (ty(yMax) - ty(yMin))) * (H - m.t - m.b)
  const clampY = (v: number) => Math.min(Math.max(v, yMin), yMax)
  const paths = useMemo(() => series.map((s) => {
    let d = '', on = false
    s.values.forEach((v, i) => {
      if (v === null || !Number.isFinite(v)) { on = false; return }
      d += `${on ? 'L' : 'M'}${sx(x[i]).toFixed(1)},${sy(clampY(v)).toFixed(1)}`
      on = true
    })
    return d
  }), [series, W, H, yMin, yMax, logY]) // eslint-disable-line react-hooks/exhaustive-deps
  const ticksX = xTicks ?? niceTicks(x0, x1, W < 480 ? 4 : 7)
  const pick = (e: RPE<SVGSVGElement>) => {
    const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect()
    const px = e.clientX - r.left
    const xv = x0 + ((px - m.l) / (W - m.l - m.r)) * (x1 - x0)
    let best = 0
    x.forEach((v, i) => { if (Math.abs(v - xv) < Math.abs(x[best] - xv)) best = i })
    return best
  }
  const shown = hover ?? null
  return (
    <div className="r1-demo-chart" ref={ref}>
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}
        onPointerMove={(e) => setHover(pick(e))}
        onPointerLeave={(e) => { if (e.pointerType === 'mouse') setHover(null) }}
        onPointerDown={(e) => { const i = pick(e); setHover(i); onPick?.(i) }}>
        {yTicks.map((t) => (
          <g key={`y${t}`}>
            <line className="r1-demo-grid" x1={m.l} x2={W - m.r} y1={sy(t)} y2={sy(t)} />
            <text className="r1-demo-axis" x={m.l - 6} y={sy(t) + 4} textAnchor="end">{fmtY(t)}</text>
          </g>
        ))}
        {ticksX.map((t) => (
          <text key={`x${t}`} className="r1-demo-axis" x={sx(t)} y={H - m.b + 15} textAnchor="middle">{t}</text>
        ))}
        <text className="r1-demo-axis is-title" x={(m.l + W - m.r) / 2} y={H - 3} textAnchor="middle">{xLabel}</text>
        {yLabel && <text className="r1-demo-axis is-title" x={m.l} y={m.t - 2}>{yLabel}</text>}
        {marks?.map((v) => <line key={`m${v}`} className="r1-demo-mark" x1={sx(v)} x2={sx(v)} y1={H - m.b} y2={H - m.b + 5} />)}
        {series.map((s, k) => (
          <path key={k} d={paths[k]} className={`r1-demo-line s-${s.cls}${s.thin ? ' is-thin' : ''}${s.dash ? ' is-dash' : ''}`} />
        ))}
        {cursor !== undefined && cursor !== null && x[cursor] !== undefined && (
          <line className="r1-demo-cursor" x1={sx(x[cursor])} x2={sx(x[cursor])} y1={m.t} y2={H - m.b} />
        )}
        {shown !== null && (
          <g>
            <line className="r1-demo-hoverline" x1={sx(x[shown])} x2={sx(x[shown])} y1={m.t} y2={H - m.b} />
            {series.map((s, k) => {
              const v = s.values[shown]
              return v === null || !Number.isFinite(v) ? null
                : <circle key={k} className={`r1-demo-dot s-${s.cls}`} cx={sx(x[shown])} cy={sy(clampY(v))} r={s.thin ? 2.5 : 4} />
            })}
          </g>
        )}
        <rect x={m.l} y={m.t} width={Math.max(0, W - m.l - m.r)} height={H - m.t - m.b} fill="transparent" />
      </svg>
      <ChartTip x={shown === null ? null : sx(x[shown])} width={W}>
        {shown !== null && <>
          <b>{xLabel} {x[shown]}</b>
          {series.map((s, k) => {
            const v = s.values[shown]
            return v === null ? null : <span key={k}><i className={`r1-demo-key s-${s.cls}`} />{s.label}: {(s.fmt ?? fmtY)(v)}</span>
          })}
          {tipExtra?.(shown)}
        </>}
      </ChartTip>
    </div>
  )
}

export function niceTicks(a: number, b: number, n: number): number[] {
  const span = b - a
  const raw = span / Math.max(1, n)
  const p = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 5, 10].map((k) => k * p).find((s) => s >= raw) ?? raw
  const out: number[] = []
  for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(Math.round(v * 1e6) / 1e6)
  return out
}

/* ---------------- horizontal bars (HTML, so long names wrap on a phone) ---------------- */

export type Bar = { label: ReactNode; value: number | null; cls: Cls; note?: ReactNode; text?: string; id?: string }

/** pick / onPick link the bars to something else on the page: bars whose id equals pick are marked, and a click on a
 *  bar with an id reports it. */
export function HBars({ rows, max, fmt = (v) => fix(v, 1), label, unit = '', pick, onPick }: {
  rows: Bar[]; max: number; fmt?: (v: number) => string; label: string; unit?: string; pick?: string; onPick?: (id: string) => void
}) {
  const [active, setActive] = useState<number | null>(null)
  const a = active !== null ? rows[active] : null
  return (
    <div className="r1-demo-hbars" onMouseLeave={() => setActive(null)}>
      <ol aria-label={label}>
        {rows.map((r, i) => (
          <li key={i}>
            <button type="button" className={`${active === i ? 'is-on' : ''}${pick !== undefined && r.id === pick ? ' is-pick' : ''}`}
              onMouseEnter={() => setActive(i)} onFocus={() => setActive(i)}
              onClick={() => { setActive(i); if (r.id && onPick) onPick(r.id) }}
              aria-label={`${r.text ?? ''}: ${r.value === null ? 'not reported' : fmt(r.value) + unit}`}>
              <span className="r1-demo-hname">{r.label}</span>
              <span className="r1-demo-htrack">{r.value !== null && <i className={`f-${r.cls}`} style={{ width: `${Math.max(0.6, (100 * r.value) / max)}%` }} />}</span>
              <span className="r1-demo-hval">{r.value === null ? 'n/a' : fmt(r.value) + unit}</span>
            </button>
          </li>
        ))}
      </ol>
      <p className="r1-demo-readout" aria-live="polite">
        {a ? <><b>{a.text ?? a.label}</b>: {a.value === null ? 'not reported' : fmt(a.value) + unit}{a.note ? <>. {a.note}</> : null}</>
          : 'Hover over or tap a bar to see its exact value and where it comes from.'}
      </p>
    </div>
  )
}

/* ---------------- an answer, with its tags coloured ---------------- */

const TAGS = /<\/?(think|answer)>/g
const REFLECT = /\b(wait|let me check|alternatively|re-?evaluat\w*)\b/gi

/** The text of a completion: the four tags in the format colour, the text the accuracy rule reads (inside the last
 *  answer pair) in the accuracy colour, and, when asked, the reflection words in the thinking colour. */
export function AnswerText({ text, reflect, max }: { text: string; reflect?: boolean; max?: number }) {
  const shown = max && text.length > max ? text.slice(0, max) : text
  const answers = [...shown.matchAll(/<answer>([\s\S]*?)<\/answer>/g)]
  const last = answers.length ? answers[answers.length - 1] : null
  const aStart = last ? last.index! + 8 : -1, aEnd = last ? last.index! + last[0].length - 9 : -1
  const marks: { s: number; e: number; cls: string }[] = []
  for (const m of shown.matchAll(TAGS)) marks.push({ s: m.index!, e: m.index! + m[0].length, cls: 'r1-demo-tag' })
  if (last && aEnd > aStart) marks.push({ s: aStart, e: aEnd, cls: 'r1-demo-ans' })
  if (reflect) for (const m of shown.matchAll(REFLECT)) marks.push({ s: m.index!, e: m.index! + m[0].length, cls: 'r1-demo-reflect' })
  marks.sort((p, q) => p.s - q.s)
  const out: ReactNode[] = []
  let at = 0
  marks.forEach((mk, k) => {
    if (mk.s < at) return
    if (mk.s > at) out.push(shown.slice(at, mk.s))
    out.push(<mark key={k} className={mk.cls}>{shown.slice(mk.s, mk.e)}</mark>)
    at = mk.e
  })
  out.push(shown.slice(at))
  return <div className="r1-demo-answer">{out}{shown !== text && <span className="r1-demo-cut"> … ({text.length - shown.length} more characters)</span>}</div>
}

/** 0/1 chips for the two rules, in their colours. */
export function RewardChips({ acc, fmt, small }: { acc: number; fmt: number; small?: boolean }) {
  return (
    <span className={`r1-demo-chips${small ? ' is-small' : ''}`}>
      <span className={`r1-demo-chip c-acc${acc ? ' is-on' : ''}`} title={`accuracy reward ${acc}`}>acc {acc}</span>
      <span className={`r1-demo-chip c-fmt${fmt ? ' is-on' : ''}`} title={`format reward ${fmt}`}>fmt {fmt}</span>
    </span>
  )
}

/** Colour keys for the demo's own classes (good, bad, muted and the data colours), like the kit's Legend. */
export function Keys({ items }: { items: { cls: Cls; label: ReactNode; outline?: boolean }[] }) {
  return (
    <ul className="demo-legend r1-demo-keys">
      {items.map((it, i) => <li key={i}><i className={`r1-demo-swatch f-${it.cls}${it.outline ? ' is-outline' : ''}`} aria-hidden="true" />{it.label}</li>)}
    </ul>
  )
}

/** The opening of a tab: what you will do, in one or two sentences. */
export const Lead = ({ children }: { children: ReactNode }) => <p className="r1-demo-lead">{children}</p>
/** The first thing in a tab, for a reader who has not read the paper: the idea in everyday words, and one thing to try. */
export function Plain({ children, tryIt }: { children: ReactNode; tryIt?: ReactNode }) {
  return (
    <aside className="r1-demo-plain" aria-label="In plain words">
      <b className="r1-demo-plainhead">In plain words</b>
      <p>{children}</p>
      {tryIt && <p className="r1-demo-try"><b>Try this first:</b> {tryIt}</p>}
    </aside>
  )
}
/** The end of a tab: where the series explains it. */
export const ReadMore = ({ children }: { children: ReactNode }) => <p className="r1-demo-readmore">{children}</p>

export function Step({ n, title, children, id }: { n: string; title: ReactNode; children: ReactNode; id?: string }) {
  return (
    <section className="r1-demo-step" id={id}>
      <div className="r1-demo-stephead"><span className="r1-demo-stepn">{n}</span><h3>{title}</h3></div>
      {children}
    </section>
  )
}
