import { dice, film, mix, v } from './film'

/** One server, one job at a time, 100 ms for an average job. */
export const RATE = 10, LOADS: Record<string, number> = { '50': 0.5, '90': 0.9, '99': 0.99 }
const SPAN = 9, SLOW = 1.5, POOL = 240
type Job = { in: number; out: number }
/** Random arrivals and random jobs. The line starts at its long-run average. */
function play(rho: number, seed: number): Job[] {
  const roll = dice(seed), wait = (rate: number) => -Math.log(1 - roll()) / rate, jobs: Job[] = []
  let free = 0
  for (let i = 0; i < Math.round(rho / (1 - rho)); i++) { free += wait(RATE); jobs.push({ in: -1, out: free }) }
  for (let t = wait(rho * RATE); t < SPAN; t += wait(rho * RATE)) { free = Math.max(free, t) + wait(RATE); jobs.push({ in: t, out: free }) }
  return jobs
}
const RUNS: Record<string, Job[]> = { '50': play(0.5, 3), '90': play(0.9, 11), '99': play(0.99, 4) }
/** Places along a spiral, all at the same distance from each other. */
const SPIRAL = (() => { const out: [number, number][] = []; let a = 2.2; for (let i = 0; i < POOL; i++) { const r = 0.1 + a * 0.042; out.push([Math.cos(a) * r, Math.sin(a) * r]); a += 0.145 / r } return out })()

export const create = film<{ inside: number; served: number }>({
  modes: ['50', '90', '99'], still: '90', view: { fit: [1.35, 1.2], yaw: 0.1, pitch: 0.95, pitchRange: [0.2, 1.4] }, speed: 10, length: () => SPAN * SLOW, rest: 2.5,
  build(kit) {
    const ball = kit.balls(POOL), desk = kit.drums(1), way = kit.line(SPIRAL.slice(1, 130).map(([x, z]) => v(x, -0.03, z)), 0.007)
    return (mode, t, { c, word }) => {
      const now = t / SLOW, jobs = RUNS[mode]
      let place = 0, served = 0
      for (let i = 0; i < POOL; i++) {
        const j = jobs[i]
        if (!j || now < j.in) { ball.hide(i); continue }
        if (now >= j.out) { served++; if (now < j.out + 0.35) ball.set(i, 0, 0.95, 0, 0.1, 0.1, 0.1, c.green); else ball.hide(i); continue }
        if (!place) ball.set(i, 0, 0.14, 0, 0.17, 0.17, 0.17, c.green)
        else { const [x, z] = SPIRAL[Math.min(POOL - 1, place)]; ball.set(i, x, 0, z, 0.1, 0.1, 0.1, mix(c.amber, c.pink, Math.min(1, place / 60))) }
        place++
      }
      desk.set(0, 0, 0, 0, 0.34, 0.06, 0.34, mix(c.blue, c.bg, 0.2))
      way.mesh.material.color.copy(mix(c.muted, c.bg, 0.6))
      word('s', 'done', v(0, 0.95, 0), c.green, 0, -20)
      return { inside: place, served }
    }
  },
})
