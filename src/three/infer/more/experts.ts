import { film, mix, part, v } from './film'

/** Twelve tokens on four GPUs: the queues 8, 1, 2, 1, and the same work with a second copy of the popular expert on GPU 4. */
export const QUEUES: Record<string, number[]> = { one: [8, 1, 2, 1], two: [4, 1, 2, 5] }
const HOT: Record<string, number[]> = { one: [8, 0, 0, 0], two: [4, 0, 0, 4] }
const TURN = 0.55, GO = 1.5, X = (g: number) => (g - 1.5) * 0.78, BACK = -0.72, FLOOR = -0.35, MANY = 12
type Ticket = { to: number; rank: number; hot: boolean }
const tickets = (mode: string): Ticket[] => QUEUES[mode].flatMap((n, g) => Array.from({ length: n }, (_, rank) => ({ to: g, rank, hot: rank >= n - HOT[mode][g] })))

/** The tokens walk from their own GPU to the GPU of their expert and wait in line. The layer ends with the last line. */
export const create = film<{ turn: number; idle: number }>({
  modes: ['one', 'two'], still: 'two', view: { fit: [1.95, 1.4], yaw: -0.3, pitch: 0.52 }, speed: 10, rest: 3,
  stillAt: () => GO,
  length: (m) => GO + Math.max(...QUEUES[m]) * TURN,
  build(kit) {
    const ball = kit.balls(MANY), pad = kit.boxes(4, 0.06), expert = kit.boxes(6, 0.08)
    return (mode, t, { c, word }) => {
      const turn = Math.max(0, Math.floor((t - GO) / TURN + 1e-6)), walk = part(t, 0.3, GO - 0.2), q = QUEUES[mode]
      tickets(mode).forEach(({ to, rank, hot }, i) => {
        const place = rank - turn, hue = hot ? c.amber : c.blue, home = i % 4
        if (place < 0) { ball.hide(i); return }
        if (walk <= 0) ball.set(i, X(home), FLOOR + 0.08, 0.5 + Math.floor(i / 4) * 0.17, 0.13, 0.13, 0.13, hue)
        else ball.set(i, X(to), FLOOR + 0.08, BACK + 0.34 + place * 0.16, 0.13, 0.13, 0.13, hue)
      })
      let idle = 0
      q.forEach((n, g) => {
        const rest = t > GO && turn >= n
        idle += Number(rest && turn < Math.max(...q))
        pad.set(g, X(g), FLOOR - 0.04, 0.05, 0.68, 0.05, 1.95, mix(c.muted, c.bg, rest ? 0.82 : 0.66))
        const hot = HOT[mode][g] > 0, own = n > HOT[mode][g]
        if (hot) expert.set(g, X(g) + (own ? 0.16 : 0), FLOOR + 0.16, BACK, own ? 0.28 : 0.42, 0.34, 0.24, rest ? mix(c.amber, c.bg, 0.55) : c.amber); else expert.hide(g)
        if (own && g < 4) { if (hot) expert.set(4, X(g) - 0.16, FLOOR + 0.16, BACK, 0.28, 0.34, 0.24, rest ? mix(c.blue, c.bg, 0.55) : c.blue); else expert.set(g, X(g), FLOOR + 0.16, BACK, 0.42, 0.34, 0.24, rest ? mix(c.blue, c.bg, 0.55) : c.blue) }
        word(`g${g}`, `GPU ${g + 1}`, v(X(g), FLOOR, 1.02), c.text, 0, 16)
        word(`e${g}`, rest ? 'done' : `${n - turn}`, v(X(g), FLOOR + 0.33, BACK), rest ? c.green : hot ? c.amber : c.blue, 0, -14)
      })
      if (mode === 'one') expert.hide(4)
      return { turn, idle }
    }
  },
})
