import { film, mix, part, v } from './film'

/** Thirty-two requests, four handbook sections, room for two. Times from the fitted model of the page, in milliseconds. */
const COLD = { ms: 102.04, n: 2112 }, MISS = { ms: 81.54, n: 1600 }, HIT = { ms: 14.05, n: 64 }, NAMES = 'ABCD', SLOW = 3
function run(list: number[]) {
  const kept: number[] = []
  let ms = 0, sum = 0
  return list.map((s, i) => {
    const hit = kept.includes(s), cost = !i ? COLD : hit ? HIT : MISS
    if (hit) kept.splice(kept.indexOf(s), 1)
    kept.push(s)
    if (kept.length > 2) kept.shift()
    ms += cost.ms
    sum += cost.n
    return { s, n: cost.n, ms, sum, kept: [...kept] }
  })
}
const RUNS: Record<string, ReturnType<typeof run>> = { arrival: run(Array.from({ length: 32 }, (_, i) => i % 4)), saved: run(Array.from({ length: 32 }, (_, i) => Math.floor(i / 8))) }
const P = 0.1, X = (i: number) => (i - 15.5) * P, FLOOR = -0.72, TALL = 0.95 / 2112, SHELF = -0.72

export const create = film<{ count: number; tokens: number; ms: number; reads: number }>({
  modes: ['arrival', 'saved'], still: 'saved', view: { fit: [1.85, 1.3], yaw: -0.26, pitch: 0.34 }, speed: 16,
  length: (m) => (RUNS[m][31].ms * SLOW) / 1000,
  build(kit) {
    const bars = kit.boxes(32, 0.08), line = kit.boxes(32, 0.16), shelf = kit.boxes(2, 0.03), book = kit.boxes(4, 0.06)
    return (mode, t, { c, word }) => {
      const r = RUNS[mode], ms = (t * 1000) / SLOW, k = r.findIndex((x) => ms < x.ms - 1e-6), n = k < 0 ? 32 : k, hues = [c.blue, c.green, c.violet, c.amber], last = r[Math.max(0, n - 1)]
      r.forEach((x, i) => {
        const from = i ? r[i - 1].ms : 0, grown = i < n ? 1 : i === n ? part(ms, from, x.ms) : 0, h = x.n * TALL * grown
        line.set(i, X(i), FLOOR - 0.06, 0.25, P * 0.8, 0.07, 0.12, mix(hues[x.s], c.bg, i <= n ? 0 : 0.5))
        if (h > 0.004) bars.set(i, X(i), FLOOR + h / 2, 0, P * 0.74, h, 0.24, hues[x.s]); else bars.hide(i)
      })
      const kept = n ? last.kept : []
      for (let s = 0; s < 2; s++) shelf.set(s, (s - 0.5) * 0.95, 0.38, SHELF, 0.86, 0.04, 0.4, mix(c.muted, c.bg, 0.6))
      // a section keeps its place on the shelf until it is pushed out
      for (let s = 0; s < 4; s++) {
        if (kept.includes(s)) { const bay = mode === 'arrival' ? s % 2 : s % 2; book.set(s, (bay - 0.5) * 0.95, 0.55, SHELF, 0.7, 0.28, 0.3, hues[s]); word(`k${s}`, NAMES[s], v((bay - 0.5) * 0.95, 0.69, SHELF), hues[s], 0, -14) } else book.hide(s)
      }
      word('m', 'saved: room for two sections', v(0, 0.36, SHELF), c.text, 0, 24)
      word('q', 'order of the 32 questions', v(-0.3, FLOOR - 0.06, 0.3), c.text, 0, 34)
      return { count: n, tokens: n ? last.sum : 0, ms: Math.round(Math.min(ms, r[31].ms) / 10) * 10, reads: r.slice(0, n).filter((x) => x.n > 64).length }
    }
  },
})
