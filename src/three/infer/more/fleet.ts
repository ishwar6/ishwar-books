import { film, mix, part, v } from './film'

/** The five steps of the plan: how many H100s each limit asks for at 100 requests per second. */
export const NEED: Record<string, number> = { memory: 118 / 53.54, prefill: 1.44, queue: 100 / 30, plan: 100 / 30 }
const USE = 0.7, MAX = 6, X = (i: number) => ((i % 3) - 1) * 0.98, Z = (i: number) => (Math.floor(i / 3) - 0.5) * 0.98, FLOOR = -0.62, TALL = 1.0
export const count = (m: string) => (m === 'plan' ? Math.ceil(NEED.plan / USE) + 1 : Math.ceil(NEED[m]))
/** How full each GPU is. Three limits fill one after the other; the plan spreads the work and keeps one GPU free. */
const level = (m: string, i: number) => (m === 'plan' ? (i < count(m) - 1 ? NEED.plan / (count(m) - 1) : 0) : Math.min(1, Math.max(0, NEED[m] - i)))

export const create = film<{ gpus: number; need: number }>({
  modes: ['memory', 'prefill', 'queue', 'plan'], still: 'plan', view: { fit: [1.8, 1.4], yaw: -0.42, pitch: 0.5 }, speed: 9, length: () => 3, rest: 3,
  build(kit) {
    const tank = kit.drums(MAX), fill = kit.drums(MAX), lid = kit.drums(MAX), glass = tank.mesh.material as unknown as { transparent: boolean; opacity: number; depthWrite: boolean }
    glass.transparent = true; glass.opacity = 0.2; glass.depthWrite = false
    return (mode, t, { c, word }) => {
      const hue = { memory: c.violet, prefill: c.amber, queue: c.pink, plan: c.green }[mode]!, n = count(mode), all = part(t, 0.2, 2.6) * NEED[mode]
      for (let i = 0; i < MAX; i++) {
        const used = i < n, goal = level(mode, i), h = (mode === 'plan' ? goal * part(t, 0.2, 2.6) : Math.min(goal, Math.max(0, all - i))) * TALL, spare = mode === 'plan' && i === n - 1
        tank.set(i, X(i), FLOOR + TALL / 2, Z(i), used ? 0.66 : 0.001, used ? TALL : 0.001, used ? 0.66 : 0.001, spare ? c.blue : c.muted)
        if (used && h > 0.004) fill.set(i, X(i), FLOOR + h / 2, Z(i), 0.56, h, 0.56, hue); else fill.hide(i)
        lid.set(i, X(i), FLOOR - 0.02, Z(i), 0.72, 0.03, 0.72, used ? (spare ? c.blue : c.text) : mix(c.muted, c.bg, 0.75))
        if (spare && t > 1) word('spare', 'spare', v(X(i), FLOOR + TALL * 0.5, Z(i)), c.blue)
      }
      if (mode === 'plan' && t > 1) word('p', '67% full', v(X(3), FLOOR + level('plan', 0) * TALL, Z(3)), c.text, 0, -24)
      return { gpus: n, need: Math.round(NEED[mode] * 100) / 100 }
    }
  },
})
