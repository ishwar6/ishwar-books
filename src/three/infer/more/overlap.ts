import { film, mix, v } from './film'

/** The cost model of disagg_sim.py: Llama 3.1 8B on an H100, 32 running answers of 2,000 tokens, and a prompt of 2,000. */
const READ = 0.7 * 3.35e12, CALC = 0.5 * 989e12, W = 16.06e9, V = 32 * 2000 * 131072, PARAMS = 8.03e9, PROMPT = 2000
type Step = { memory: number; cores: number; ms: number }
const ms = (bytes: number, flops: number): Step => { const memory = (bytes / READ) * 1000, cores = (flops / CALC) * 1000; return { memory, cores, ms: Math.max(memory, cores) + 1 } }
const look = (from: number, to: number) => 2 * 32 * 4096 * (to * to - from * from), plain = ms(W + V, 32 * 2 * PARAMS)
function steps(mode: string): Step[] {
  const out: Step[] = []
  if (mode === 'whole') out.push(ms(W, PROMPT * 2 * PARAMS + look(0, PROMPT)))
  else if (mode !== 'split') for (let a = 0; a < PROMPT; a += Number(mode)) { const b = Math.min(PROMPT, a + Number(mode)); out.push(ms(W + V, (32 + b - a) * 2 * PARAMS + look(a, b))) }
  while (out.reduce((s, x) => s + x.ms, 0) < WINDOW) out.push(plain)
  return out
}
const WINDOW = 92, SLOW = 75, MANY = 12, WIDE = 3.0, X = (m: number) => (m / WINDOW - 0.5) * WIDE, FLOOR = -0.42
const RUNS: Record<string, Step[]> = { whole: steps('whole'), '512': steps('512'), '256': steps('256'), split: steps('split') }
/** The longest time between two tokens of a running answer. */
export const pause = (m: string) => (m === 'whole' ? RUNS.whole[0].ms + RUNS.whole[1].ms : Math.max(...RUNS[m].map((s) => s.ms)))

/** Time runs to the right. In each step memory and cores work side by side, and the slower one sets the length. */
export const create = film<{ tokens: number; ms: number }>({
  modes: ['whole', '512', '256', 'split'], still: '256', view: { fit: [1.85, 1.2], yaw: -0.26, pitch: 0.5 }, speed: 20, length: () => (WINDOW * SLOW) / 1000, rest: 3,
  build(kit) {
    const slab = kit.boxes(MANY, 0.03, true), mem = kit.boxes(MANY, 0.04, true), cores = kit.boxes(MANY, 0.04, true), token = kit.balls(MANY), hand = kit.boxes(1, 0.02, true)
    return (mode, t, { c, word, small }) => {
      const now = Math.min(WINDOW, (t * 1000) / SLOW)
      let at = 0, tokens = 0
      for (let i = 0; i < MANY; i++) {
        const s = RUNS[mode][i], from = at
        for (const x of [slab, mem, cores, token]) if (!s || from >= now) x.hide(i)
        if (!s || from >= now) continue
        const lane = (x: typeof mem, len: number, z: number, hue: typeof c.blue) => { const w = ((Math.min(now, from + len) - from) / WINDOW) * WIDE; if (w > 0.002) x.set(i, X(from) + w / 2, FLOOR + 0.1, z, w, 0.17, 0.3, hue); else x.hide(i) }
        const w = ((Math.min(now, from + s.ms, WINDOW) - from) / WINDOW) * WIDE - 0.012
        slab.set(i, X(from) + w / 2, FLOOR - 0.02, 0, Math.max(0.004, w), 0.04, 1.0, mix(c.muted, c.bg, 0.66))
        lane(mem, s.memory, -0.24, c.blue)
        lane(cores, s.cores, 0.24, c.amber)
        at += s.ms
        const ready = now >= at - 1e-6 && at <= WINDOW && !(mode === 'whole' && !i)
        if (ready) { tokens++; token.set(i, X(at) - 0.03, FLOOR + 0.85, 0, 0.13, 0.13, 0.13, c.green) } else token.hide(i)
      }
      if (now < WINDOW) hand.set(0, X(now), FLOOR + 0.03, 0, 0.014, 0.08, 1.1, c.text); else hand.hide(0)
      word('m', small ? 'memory' : 'reading memory', v(X(6), FLOOR + 0.2, -0.4), c.blue, small ? 6 : 20, -14)
      word('c', 'arithmetic', v(X(8), FLOOR, 0.5), c.amber, 10, 18)
      word('t', 'next words', v(X(mode === 'whole' ? 76 : 46), FLOOR + 0.95, 0), c.green, 0, -22)
      word('x', `${WINDOW} ms`, v(X(WINDOW), FLOOR, 0.5), c.text, -12, 18)
      return { tokens, ms: Math.round(now) }
    }
  },
})
