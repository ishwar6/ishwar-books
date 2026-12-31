import { TARGET, crossing, track, type Runner } from '../three/optim/maths'

const W = 520, H = 320, L = 34, R = 14, T = 16, B = 34, END = 18, TOP = 3, LOW = 1.9
const x = (v: number) => L + (v / END) * (W - L - R)
const y = (loss: number) => T + ((TOP - loss) / (TOP - LOW)) * (H - T - B)

/** The same race as a flat chart, for browsers without 3D. */
export default function RaceChart() {
  const runs = (['adamw', 'combined'] as Runner[]).map((id) => {
    const path = track(id, 'tokens'), first = crossing(path, TOP), goal = crossing(path)
    const seen = [[first, TOP], ...path.filter(([t]) => t > first && t < Math.min(END, goal + 1.5))]
    return { id, goal, d: seen.map(([t, v], i) => `${i ? 'L' : 'M'}${x(t).toFixed(1)} ${y(v).toFixed(1)}`).join('') }
  })
  return (
    <svg className="race-chart" viewBox={`0 0 ${W} ${H}`} aria-hidden="true">
      {[0, 5, 10, 15].map((v) => <text key={v} x={x(v)} y={H - 12} textAnchor="middle">{v ? `${v}M` : '0 tokens'}</text>)}
      <line x1={L} x2={W - R} y1={y(TARGET)} y2={y(TARGET)} className="goal" />
      <text x={L} y={y(TARGET) - 8} className="goal">Target loss {TARGET}</text>
      {runs.map((r) => (
        <g key={r.id} className={r.id}>
          <path d={r.d} />
          <circle cx={x(r.goal)} cy={y(TARGET)} r="5" />
          <text x={x(r.goal)} y={y(TARGET) + 24} textAnchor="middle">{r.id === 'adamw' ? 'AdamW' : 'My recipe'} {r.goal.toFixed(1)}M</text>
        </g>
      ))}
    </svg>
  )
}
