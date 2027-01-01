import { useState, type ReactNode } from 'react'
import { angle, dot, KEY, length, off, QUERY, RAD, turned, type Pair } from '../../three/attn/part5'
import { Bar, Choice, Lab, num, Slide } from './Lab'

const SET = { far: { q: QUERY, k: KEY }, one: { q: [1, 0], k: [1, 0] } } as const
const whole = (v: Pair) => `(${v.map((x) => num(x, 0)).join(', ')})`, real = (v: Pair) => `(${v.map((x) => num(x, 3)).join(', ')})`
/** A negative number gets brackets when it follows a sign. */
const br = (x: number, digits: number) => { const s = num(x, digits); return s.startsWith('\u2212') ? `(${s})` : s }

/** Words in a drawing. As a style, because the sheet of the simulators sets a large font for every drawing. */
const words = (textAnchor: 'start' | 'end') => ({ fontSize: 13, fontWeight: 400, textAnchor, fill: 'var(--muted)' })
/** One arrow of the dial. The second number of the pair points up, so the drawing turns against the clock. */
function Arrow({ v, unit, c, name, side }: { v: Pair; unit: number; c: string; name: string; side: number }) {
  const a = angle(v), r = length(v) * unit, x = Math.cos(a), y = -Math.sin(a), at = a + (side * 15) / r
  return (
    <g stroke={c} fill={c}>
      <line x1={0} y1={0} x2={x * (r - 8)} y2={y * (r - 8)} strokeWidth={4.5} strokeLinecap="round" />
      <path style={{ fill: c, stroke: 'none' }} d={`M${x * r} ${y * r}L${x * (r - 13) - y * 6.5} ${y * (r - 13) + x * 6.5}L${x * (r - 13) + y * 6.5} ${y * (r - 13) - x * 6.5}Z`} />
      <text stroke="none" x={Math.cos(at) * (r + 9)} y={-Math.sin(at) * (r + 9)} dominantBaseline="central" style={{ fontSize: 16, fontWeight: 700, textAnchor: 'middle', fill: c }}>{name}</text>
    </g>
  )
}

function Rope() {
  const [set, setSet] = useState<keyof typeof SET>('far'), [i, setI] = useState(3), [j, setJ] = useState(1), [step, setStep] = useState(30)
  const { q, k } = SET[set], a = turned(q, i * step), b = turned(k, j * step), score = dot(a, b)
  const g = i - j, plain = dot(q, k), cross = q[1] * k[0] - q[0] * k[1], turn = g * step, cos = Math.cos(turn * RAD), sin = Math.sin(turn * RAD), degrees = turn < 0 ? `(${num(turn, 0)}°)` : `${turn}°`
  const R = 104, unit = 92 / Math.max(length(q), length(k)), from = angle(b), apart = off(angle(a) - from), way = Math.sin(angle(a) - from) < -1e-9 ? -1 : 1
  const arc = length(q) * unit * 0.8, to = from + way * apart * RAD, at = (w: number) => `${Math.cos(w) * arc} ${-Math.sin(w) * arc}`
  return (
    <Lab title="Turn the query and the key" controls={
      <>
        <Choice label="Query and key" options={[['far', 'q = (2, 1), k = (1, 3)'], ['one', 'q = k = (1, 0)']]} on={set} pick={setSet} />
        <Slide label="Place of the query, i" value={i} min={0} max={12} onChange={setI} />
        <Slide label="Place of the key, j" value={j} min={0} max={12} onChange={setJ} />
        <Slide label="Angle for one place, θ" value={step} min={5} max={90} step={5} show={(x) => `${x}°`} onChange={setStep} />
      </>
    } sum={
      <div style={{ display: 'grid', gap: 10 }}>
        <p>Turn: q = {whole(q)} by {i} × {step}° becomes {real(a)}, and k = {whole(k)} by {j} × {step}° becomes {real(b)}.</p>
        <p>Multiply: {br(a[0], 3)} × {br(b[0], 3)} + {br(a[1], 3)} × {br(b[1], 3)} = <b>{num(score)}</b></p>
        <p>Only the distance, g = {i} − {j} = {num(g, 0)}: {num(plain, 0)} × cos {degrees} − {br(cross, 0)} × sin {degrees} = {num(plain, 0)} × {br(cos, 3)} − {br(cross, 0)} × {br(sin, 3)} = <b>{num(plain * cos - cross * sin)}</b></p>
        <Digits />
      </div>
    }>
      <svg viewBox="-130 -122 260 244" role="img" aria-label={`The turned query points to ${num(a[0])} and ${num(a[1])}, the turned key to ${num(b[0])} and ${num(b[1])}. They are ${Math.round(apart)} degrees apart.`} style={{ maxWidth: 340, margin: '0 auto' }}>
        <circle r={R} fill="none" stroke="var(--border)" strokeWidth={1.5} />
        <path d={`M${-R} 0H${R}M0 ${-R}V${R}`} stroke="var(--border-soft)" strokeWidth={1.5} />
        {apart > 0.5 && <path d={`M0 0L${at(from)}A${arc} ${arc} 0 0 ${way > 0 ? 0 : 1} ${at(to)}Z`} style={{ fill: 'var(--h4)' }} opacity={0.4} />}
        <Arrow v={b} unit={unit} c="var(--h2)" name="k" side={apart > 0.5 ? -way : -1} />
        <Arrow v={a} unit={unit} c="var(--c-amber)" name="q" side={apart > 0.5 ? way : 1} />
      </svg>
      <p style={{ textAlign: 'center' }}>The arrows are <b>{num(apart, 0)}°</b> apart.<br />Score <b style={{ color: 'var(--h4)' }}>{num(score)}</b></p>
    </Lab>
  )
}

const BASE = 10000, LOW = 1, HIGH = 32
const SIZES = ['4', '16', '128'] as const
const WAYS = [['Interpolation', 'var(--h3)', 'violet'], ['NTK-aware', 'var(--c-amber)', 'amber'], ['YaRN', 'var(--h4)', 'green']] as const
/** An angle with three digits that count, never in the form 1e-5. */
const small = (x: number) => x.toLocaleString('en-US', { maximumSignificantDigits: 3 })
const fine = (x: number) => x.toLocaleString('en-US', { maximumSignificantDigits: 4 })
const Digits = () => <p style={{ color: 'var(--muted)', fontSize: 13 }}>The lines show rounded numbers. The results use all digits.</p>
function pairOf(r: number, d: number, long: number, kappa: number) {
  const theta = BASE ** ((-2 * (r - 1)) / d), rounds = (long * theta) / (2 * Math.PI), ramp = Math.min(1, Math.max(0, (rounds - LOW) / (HIGH - LOW)))
  const yarn = ((1 - ramp) * theta) / kappa + ramp * theta
  return { theta, rounds, ramp, yarn, slow: [kappa, kappa ** ((2 * (r - 1)) / (d - 2)), theta / yarn] }
}
function Stretch() {
  const [size, setSize] = useState<(typeof SIZES)[number]>('4'), [pick, setPick] = useState(2), [n, setN] = useState(11), [m, setM] = useState(2)
  const d = Number(size), pairs = d / 2, r = Math.min(pick, pairs), long = 2 ** n, kappa = 2 ** m
  const all = Array.from({ length: pairs }, (_, k) => pairOf(k + 1, d, long, kappa)), p = all[r - 1]
  const count = { same: all.filter((x) => x.ramp === 1).length, full: all.filter((x) => x.ramp === 0).length }
  const X = (k: number) => 44 + ((k - 1) / (pairs - 1)) * 300, Y = (slow: number) => 168 - (Math.log2(slow) / m) * 138
  return (
    <Lab title="Which pairs does each method slow down?" controls={
      <>
        <Choice label="Numbers in the key" options={SIZES.map((s) => [s, `d = ${s}`])} on={size} pick={(s) => { setSize(s); setPick(s === '4' ? 2 : s === '16' ? 5 : 33) }} />
        <Slide label="Pair, r" value={r} min={1} max={pairs} show={(x) => `${x} of ${pairs}`} onChange={setPick} />
        <Slide label="Trained length, n₀" value={n} min={9} max={17} show={(x) => `${(2 ** x).toLocaleString('en-US')} words`} onChange={setN} />
        <Slide label="Times longer, κ" value={m} min={1} max={6} show={(x) => `${2 ** x}×`} onChange={setM} />
      </>
    } sum={
      <div style={{ display: 'grid', gap: 10 }}>
        <p>Pair {r} turns by θ = {fine(p.theta)} for each word, so it made {long.toLocaleString('en-US')} × {fine(p.theta)} ÷ 2π = {num(p.rounds)} rounds in training.</p>
        <p>Ramp: ({num(p.rounds)} − 1) ÷ 31{p.ramp === 0 ? ' is not above 0, so it is cut to' : p.ramp === 1 ? ' is at least 1, so it is cut to' : ' ='} {num(p.ramp, p.ramp % 1 ? 3 : 0)}</p>
        <p>YaRN: {num(1 - p.ramp, 3)} × {fine(p.theta)} ÷ {kappa} + {num(p.ramp, 3)} × {fine(p.theta)} = <b>{small(p.yarn)}</b>, which is {num(p.slow[2])} times slower.</p>
        <Digits />
      </div>
    }>
      <svg viewBox="0 0 360 206" role="img" aria-label={`How many times slower each pair turns. Pair ${r}: interpolation ${num(p.slow[0])}, NTK-aware ${num(p.slow[1])}, YaRN ${num(p.slow[2])}.`}>
        {[...new Set([0, m])].map((k) => <g key={k}><line x1={40} x2={350} y1={Y(2 ** k)} y2={Y(2 ** k)} stroke="var(--border-soft)" strokeWidth={1.5} /><text x={32} y={Y(2 ** k) + 4} style={words('end')}>{2 ** k}×</text></g>)}
        <line x1={X(r)} x2={X(r)} y1={22} y2={176} stroke="var(--text)" strokeWidth={1.5} strokeDasharray="4 4" />
        {WAYS.map(([name, c], w) => (
          <g key={name} stroke={c} fill={c}>
            <polyline fill="none" strokeWidth={3 - w * 0.5 + (w === 2 ? 0.5 : 0)} strokeLinejoin="round" points={all.map((x, k) => `${X(k + 1)},${Y(x.slow[w])}`).join(' ')} />
            {all.map((x, k) => (pairs <= 8 || k + 1 === r) && <circle key={k} cx={X(k + 1)} cy={Y(x.slow[w])} r={[6, 5, 4][w]} stroke="none" />)}
          </g>
        ))}
        <text x={44} y={196} style={words('start')}>pair 1, fast</text>
        <text x={350} y={196} style={words('end')}>pair {pairs}, slow</text>
      </svg>
      {WAYS.map(([name, , c], w) => <Bar key={name} name={<span style={{ display: 'block', minWidth: 92 }}>{name}</span>} part={p.slow[w] / kappa} value={`${num(p.slow[w])}×`} c={c} />)}
      <p>The bars: how many times slower pair {r} turns. YaRN leaves {count.same} of {pairs} pairs alone, blends {pairs - count.same - count.full} and slows {count.full} fully.</p>
    </Lab>
  )
}

/** The simulators of the position pages. Key: the name in {{SCENE:attn_lab_key|caption}}. */
export const LABS: Record<string, () => ReactNode> = { attn_lab_rope: Rope, attn_lab_stretch: Stretch }
