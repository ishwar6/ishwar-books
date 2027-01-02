import { film, mix, part, v } from './film'

/** The first 32 answers of the batching simulation (code/writings/llm-inference/p3_paging.py, section 10), in tokens. */
const ANSWERS = [234, 255, 255, 958, 112, 280, 905, 137, 325, 61, 101, 291, 109, 350, 275, 15, 25, 969, 1789, 944, 342, 777, 180, 206, 765, 356, 279, 66, 633, 444, 99, 312]
export const SEATS = 8
const PACE = 480   // steps in one second
type Turn = { seat: number; from: number; to: number }
function plan(refill: boolean) {
  const open = Array<number>(SEATS).fill(0), turns: Turn[] = []
  let steps = 0, gate = 0
  ANSWERS.forEach((n, i) => {
    if (!refill && i % SEATS === 0) gate = steps
    const from = refill ? Math.min(...open) : gate, seat = refill ? open.indexOf(from) : i % SEATS
    turns.push({ seat, from, to: from + n })
    open[seat] = from + n
    steps = Math.max(steps, from + n)
  })
  return { turns, steps }
}
const PLANS = { wait: plan(false), refill: plan(true) } as Record<string, ReturnType<typeof plan>>
const R = 0.98, FLOOR = -0.32, TALL = 1.5 / 1789

/** Eight seats in a ring. A column is the part of an answer that is not written yet. */
export const create = film<{ step: number; busy: number; waiting: number; used: number }>({
  modes: ['wait', 'refill'], still: 'refill', view: { fit: [1.93, 1.52], pitch: 0.55, yaw: -0.2 }, speed: 22,
  length: (m) => PLANS[m].steps / PACE,
  stillAt: () => 780 / PACE,
  build(kit) {
    const pads = kit.drums(SEATS), column = kit.drums(SEATS), queue = kit.balls(ANSWERS.length)
    const at = (s: number, r = R) => { const a = (s / SEATS) * Math.PI * 2 + 0.4; return [Math.cos(a) * r, Math.sin(a) * r] as const }
    return (mode, t, { c, word }) => {
      const { turns, steps } = PLANS[mode], step = Math.min(steps, Math.round(t * PACE)), hues = [c.blue, c.green, c.violet, c.amber]
      let busy = 0, waiting = 0, used = 0
      const on = Array<number>(SEATS).fill(-1)
      turns.forEach((r, i) => {
        used += part(step, r.from, r.to) * (r.to - r.from)
        if (step >= r.from && step < r.to) { on[r.seat] = i; busy++ }
        if (step < r.from) {
          const a = (waiting / 24) * Math.PI * 2 * 0.98 + 0.4
          queue.set(i, Math.cos(a) * 1.5, FLOOR + 0.03, Math.sin(a) * 1.5, 0.11, 0.11, 0.11, hues[i % 4])
          waiting++
        } else queue.hide(i)
      })
      on.forEach((i, s) => {
        const [x, z] = at(s), left = i < 0 ? 0 : (turns[i].to - step) * TALL + 0.03
        pads.set(s, x, FLOOR, z, 0.5, 0.04, 0.5, i < 0 ? (step >= steps ? mix(c.green, c.bg, 0.5) : c.pink) : mix(c.muted, c.bg, 0.5))
        if (i < 0) column.hide(s); else column.set(s, x, FLOOR + 0.03 + left / 2, z, 0.36, left, 0.36, hues[i % 4])
      })
      word('step', step >= steps ? 'all done' : `${busy} of ${SEATS} busy`, v(0, FLOOR, 0), step >= steps ? c.green : busy < SEATS ? c.pink : c.text)
      if (waiting) word('queue', 'waiting', v(Math.cos(0.9) * 1.5, FLOOR, Math.sin(0.9) * 1.5), c.text, 0, 30)
      return { step, busy, waiting, used: step ? Math.round((100 * used) / (SEATS * step)) : 100 }
    }
  },
})
