import type { ReactNode } from 'react'
import '../../styles/attnlab.css'

/** A small simulator: what the reader can change on the left, the result on the right, the sum with the real numbers below. */
export function Lab({ title, controls, sum, children }: { title: string; controls: ReactNode; sum?: ReactNode; children: ReactNode }) {
  return (
    <div className="attn-lab">
      <h4>{title}</h4>
      <div className="lab-in">{controls}</div>
      <div className="lab-out">{children}</div>
      {sum && <div className="lab-sum">{sum}</div>}
    </div>
  )
}

export function Slide({ label, value, min, max, step = 1, show = String, onChange }: { label: string; value: number; min: number; max: number; step?: number; show?: (n: number) => string; onChange: (n: number) => void }) {
  return (
    <label className="lab-slide">
      <span>{label}</span>
      <output>{show(value)}</output>
      <input type="range" aria-label={label} min={min} max={max} step={step} value={value} aria-valuetext={show(value)} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  )
}

export function Choice<T extends string>({ label, options, on, pick }: { label: string; options: [T, string][]; on: T; pick: (id: T) => void }) {
  return (
    <div className="opt-modes" role="group" aria-label={label}>
      {options.map(([id, text]) => <button key={id} type="button" aria-pressed={on === id} onClick={() => pick(id)}>{text}</button>)}
    </div>
  )
}

/** `part`: 0 to 1, the filled part of the bar. `c`: blue, amber, green, violet or red. */
export function Bar({ name, part, value, c = 'blue' }: { name: ReactNode; part: number; value: ReactNode; c?: string }) {
  return (
    <div className={`lab-bar ${c}`}>
      <span>{name}</span>
      <i aria-hidden="true"><u style={{ transform: `scaleX(${Math.min(1, Math.max(0, part))})` }} /></i>
      <b>{value}</b>
    </div>
  )
}

/** A number for a sentence: a real minus sign, and no "-0.00". */
export const num = (x: number, digits = 2) => { const s = x.toFixed(digits); return (Number(s) === 0 ? s.replace('-', '') : s).replace('-', '\u2212') }
