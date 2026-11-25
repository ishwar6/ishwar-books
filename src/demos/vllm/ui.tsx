/* Small shared pieces of the vLLM demo: controls, counters, a details line that hover and tap fill,
   a play/pause clock, and two SVG charts (lines and grouped bars). Colours come from theme tokens and the
   --demo-* data colours, through classes only. */
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { Tip } from '../../components/DemoTip'

export const fmtInt = (x: number) => Math.round(x).toLocaleString('en-US')
export const fmt = (x: number, d = 1) => x.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d })
/** Bytes in binary units, named as the paper names them (1 KB = 1,024 bytes). */
export function fmtBytes(b: number) {
  const u = [['GB', 1024 ** 3], ['MB', 1024 ** 2], ['KB', 1024]] as const
  for (const [n, s] of u) if (b >= s) { const v = b / s; return `${v >= 100 ? fmtInt(v) : fmt(v, v >= 10 ? 1 : 2)} ${n}` }
  return `${fmtInt(b)} bytes`
}

export function Seg<T extends string | number>({ value, options, onChange, label }: {
  value: T; options: { v: T; label: ReactNode }[]; onChange: (v: T) => void; label: string
}) {
  return (
    <div className="vllm-demo-seg" role="radiogroup" aria-label={label}>
      {options.map((o) => (
        <button key={String(o.v)} type="button" role="radio" aria-checked={value === o.v} onClick={() => onChange(o.v)}>{o.label}</button>
      ))}
    </div>
  )
}

export function Slider({ label, value, min, max, step = 1, onChange, show }: {
  label: ReactNode; value: number; min: number; max: number; step?: number; onChange: (v: number) => void; show?: ReactNode
}) {
  return (
    <label className="vllm-demo-slider">
      <span>{label}</span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(+e.target.value)} />
      <b>{show ?? value}</b>
    </label>
  )
}

export const Btn = ({ children, onClick, on, disabled, title, primary }: { children: ReactNode; onClick: () => void; on?: boolean; disabled?: boolean; title?: string; primary?: boolean }) => (
  <button type="button" className={`vllm-demo-btn${on ? ' is-on' : ''}${primary ? ' is-primary' : ''}`} onClick={onClick} disabled={disabled} title={title}>{children}</button>
)

export const Bar = ({ children }: { children: ReactNode }) => <div className="vllm-demo-bar">{children}</div>
export const Field = ({ label, children }: { label: ReactNode; children: ReactNode }) => (
  <div className="vllm-demo-field"><span className="vllm-demo-fieldlab">{label}</span>{children}</div>
)

export function Stats({ items }: { items: { label: ReactNode; value: ReactNode; tone?: 'good' | 'bad' | 'waste' }[] }) {
  return (
    <dl className="vllm-demo-stats">
      {items.map((it, i) => (
        <div key={i} className={it.tone ? `is-${it.tone}` : undefined}><dt>{it.label}</dt><dd>{it.value}</dd></div>
      ))}
    </dl>
  )
}

/** The details line under a figure: hover, focus or tap a cell or a point to fill it. */
export function useInfo<T = ReactNode>(initial: T) {
  const [info, setInfo] = useState<T>(initial)
  const bind = useCallback((v: T) => ({
    onPointerEnter: () => setInfo(v), onFocus: () => setInfo(v), onClick: () => setInfo(v),
  }), [])
  return [info, bind, setInfo] as const
}
export const Info = ({ children }: { children: ReactNode }) => <p className="vllm-demo-info" aria-live="polite">{children}</p>

/** A clock that calls tick() every `ms` while playing; tick returns false to stop. */
export function usePlayer(tick: () => boolean, ms: number) {
  const [playing, setPlaying] = useState(false)
  const ref = useRef(tick)
  ref.current = tick
  useEffect(() => {
    if (!playing) return
    const id = window.setInterval(() => { if (!ref.current()) setPlaying(false) }, ms)
    return () => window.clearInterval(id)
  }, [playing, ms])
  return [playing, setPlaying] as const
}

export function Part({ id, n, title, lead, children, more }: { id: string; n: number; title: string; lead: ReactNode; children: ReactNode; more: ReactNode }) {
  return (
    <section className="vllm-demo-part" id={id} aria-labelledby={`${id}-h`}>
      <h2 id={`${id}-h`}><span>{n}</span>{title}</h2>
      <div className="vllm-demo-lead">{lead}</div>
      {children}
      <p className="vllm-demo-more">{more}</p>
    </section>
  )
}

export const More = ({ to, children }: { to: string; children: ReactNode }) => <Link to={to}>{children}</Link>

export const Sub = ({ children }: { children: ReactNode }) => <h3 className="vllm-demo-sub">{children}</h3>

// ---------------------------------------------------------------- charts
export type Series = { name: string; cls: string; points: [number, number][]; label?: string }

/** A line chart. Points carry a details string; hover or tap sets it through onPick. Lines that leave the top are cut. */
export function LineChart({ series, xLabel, yLabel, yMax, yMin = 0, xTicks, yTicks, onPick, picked, logX, logY, fmtX = String, fmtY = (v) => fmt(v, 2), aria, hline }: {
  hline?: { y: number; label: string }
  series: Series[]; xLabel: string; yLabel: string; yMax: number; yMin?: number; xTicks: number[]; yTicks: number[]; onPick: (s: Series, i: number) => void
  picked?: [string, number] | null; logX?: boolean; logY?: boolean; fmtX?: (v: number) => string; fmtY?: (v: number) => string; aria: string
}) {
  const W = 640, H = 332, ml = 56, mr = 118, mt = 30, mb = 46
  const xs = series.flatMap((s) => s.points.map((p) => p[0]))
  const x0 = Math.min(...xTicks, ...xs), x1 = Math.max(...xTicks, ...xs)
  const tx = (v: number) => (logX ? Math.log(v) : v)
  const X = (v: number) => ml + ((tx(v) - tx(x0)) / (tx(x1) - tx(x0))) * (W - ml - mr)
  const ty = (v: number) => (logY ? Math.log(Math.max(v, yMin)) : v)
  const Y = (v: number) => mt + (1 - (ty(Math.min(v, yMax)) - ty(yMin)) / (ty(yMax) - ty(yMin))) * (H - mt - mb)
  return (
    <div className="vllm-demo-chartbox"><svg className="vllm-demo-chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={aria}>
      {yTicks.map((t) => (
        <g key={`y${t}`}>
          <line className="vllm-demo-grid" x1={ml} x2={W - mr} y1={Y(t)} y2={Y(t)} />
          <text className="vllm-demo-tick" x={ml - 6} y={Y(t) + 4} textAnchor="end">{fmtY(t)}</text>
        </g>
      ))}
      {xTicks.map((t) => <text key={`x${t}`} className="vllm-demo-tick" x={X(t)} y={H - mb + 16} textAnchor="middle">{fmtX(t)}</text>)}
      <line className="vllm-demo-axis" x1={ml} x2={W - mr} y1={H - mb} y2={H - mb} />
      <text className="vllm-demo-tick" x={(ml + W - mr) / 2} y={H - 8} textAnchor="middle">{xLabel}</text>
      <text className="vllm-demo-tick" x={ml - 6} y={mt - 16} textAnchor="end">{yLabel}</text>
      {hline && <g><line className="vllm-demo-hline" x1={ml} x2={W - mr} y1={Y(hline.y)} y2={Y(hline.y)} /><text className="vllm-demo-tick" x={W - mr + 4} y={Y(hline.y) + 4}>{hline.label}</text></g>}
      {series.map((s) => {
        // cut each line where it leaves the top, as the paper does
        const pts: string[] = []
        for (let i = 0; i < s.points.length; i++) {
          const [x, y] = s.points[i]
          if (y <= yMax) pts.push(`${X(x).toFixed(1)},${Y(y).toFixed(1)}`)
          else {
            if (i > 0 && s.points[i - 1][1] <= yMax) {
              const [xa, ya] = s.points[i - 1], f = (yMax - ya) / (y - ya)
              pts.push(`${X(xa + f * (x - xa)).toFixed(1)},${Y(yMax).toFixed(1)}`)
            }
            break
          }
        }
        const last = s.points.filter((p) => p[1] <= yMax).at(-1)
        return (
          <g key={s.name} className={`vllm-demo-series ${s.cls}`}>
            <polyline points={pts.join(' ')} />
            {s.points.map(([x, y], i) => y <= yMax && (
              <circle key={i} cx={X(x)} cy={Y(y)} r={picked && picked[0] === s.name && picked[1] === i ? 6 : 4}
                tabIndex={0} role="button" aria-label={`${s.name}: ${fmtX(x)}, ${fmtY(y)}`}
                onPointerEnter={() => onPick(s, i)} onFocus={() => onPick(s, i)} onClick={() => onPick(s, i)} />
            ))}
            {last && <text className="vllm-demo-endlab" x={X(last[0]) + 8} y={Y(last[1]) + 4}>{s.label ?? s.name}</text>}
          </g>
        )
      })}
    </svg></div>
  )
}

/** Grouped horizontal bars: one row per group, one bar per series. */
export function Bars({ groups, series, max, unit, onPick, aria }: {
  groups: string[]; series: { name: string; cls: string; values: (number | null)[] }[]; max: number; unit: string
  onPick: (g: number, s: number) => void; aria: string
}) {
  return (
    <div className="vllm-demo-bars" role="list" aria-label={aria}>
      {groups.map((g, gi) => (
        <div key={g} className="vllm-demo-barsrow" role="listitem">
          <span className="vllm-demo-barsname">{g}</span>
          <span className="vllm-demo-barsset">
            {series.map((s, si) => {
              const v = s.values[gi]
              return (
                <span key={s.name} className={`vllm-demo-barsbar ${s.cls}`} tabIndex={0} role="button"
                  aria-label={`${g}, ${s.name}: ${v === null ? 'no value' : fmt(v, 1) + unit}`}
                  onPointerEnter={() => onPick(gi, si)} onFocus={() => onPick(gi, si)} onClick={() => onPick(gi, si)}>
                  <i style={{ width: `${v === null ? 0 : Math.max(0.6, (100 * v) / max)}%` }} />
                  <small>{v === null ? 'none' : fmt(v, v >= 100 ? 0 : 1) + unit}</small>
                </span>
              )
            })}
          </span>
        </div>
      ))}
    </div>
  )
}

/** Colour keys for the memory kinds (and requests), in the kit's legend style. cls: a vllm-demo-sw-* or request class. */
export function Keys({ items }: { items: { cls: string; label: ReactNode; tip?: ReactNode }[] }) {
  return (
    <ul className="demo-legend vllm-demo-keys">
      {items.map((it, i) => (
        <li key={i}><i className={`demo-swatch vllm-demo-sw ${it.cls}`} aria-hidden="true" />{it.tip ? <Tip tip={it.tip}>{it.label}</Tip> : it.label}</li>
      ))}
    </ul>
  )
}

/** One stacked bar: segments in % of the bar; hover or tap a segment to read it. */
export function Stack({ label, parts, onPick, note }: {
  label: ReactNode; parts: { cls: string; v: number; name: string }[]; onPick: (text: string) => void; note?: ReactNode
}) {
  return (
    <div className="vllm-demo-stackrow">
      <span className="vllm-demo-stackname">{label}</span>
      <span className="vllm-demo-stack" role="img" aria-label={parts.map((p) => `${p.name} ${fmt(p.v, 1)}%`).join(', ')}>
        {parts.filter((p) => p.v > 0).map((p) => (
          <i key={p.name} className={`vllm-demo-sw ${p.cls}`} style={{ width: `${p.v}%` }} tabIndex={0}
            onPointerEnter={() => onPick(`${p.name}: ${fmt(p.v, 1)}%`)} onFocus={() => onPick(`${p.name}: ${fmt(p.v, 1)}%`)} onClick={() => onPick(`${p.name}: ${fmt(p.v, 1)}%`)}>
            {p.v >= 9 ? <small>{fmt(p.v, p.v >= 99.95 ? 0 : 1)}</small> : null}
          </i>
        ))}
      </span>
      {note !== undefined && <span className="vllm-demo-stacknote">{note}</span>}
    </div>
  )
}
