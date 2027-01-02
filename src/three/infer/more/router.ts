import { arc, dice, film, mix, v } from './film'

/** A small model of the router: four copies, each keeps the last 3 of 12 shared beginnings, and 6 in 10 requests use the same one. */
const COPIES = 4, KEEP = 3, MANY = 60, EVERY = 0.2, FLY = 0.55, COST = { hit: 0.72, miss: 1.5 }, LIMIT = 3
type Job = { kind: number; to: number; hit: boolean; at: number; out: number }
function run(rule: string): Job[] {
  const roll = dice(21), free = Array<number>(COPIES).fill(0), kept: number[][] = Array.from({ length: COPIES }, () => []), jobs: Job[] = []
  for (let i = 0; i < MANY; i++) {
    const at = i * EVERY, kind = roll() < 0.6 ? 0 : 1 + Math.floor(roll() * 11), busy = free.map((_, g) => jobs.filter((j) => j.to === g && j.out > at).length)
    const least = busy.indexOf(Math.min(...busy)), warm = kept.map((k, g) => (k.includes(kind) ? g : -1)).filter((g) => g >= 0).sort((a, b) => busy[a] - busy[b])[0] ?? -1
    const to = rule === 'busy' ? least : rule === 'tied' ? kind % COPIES : Math.max(...busy) - Math.min(...busy) > LIMIT || warm < 0 ? least : warm
    const hit = kept[to].includes(kind)
    kept[to] = [...kept[to].filter((k) => k !== kind), kind].slice(-KEEP)
    free[to] = Math.max(free[to], at + FLY) + (hit ? COST.hit : COST.miss) * 0.9
    jobs.push({ kind, to, hit, at, out: free[to] })
  }
  return jobs
}
const RUNS: Record<string, Job[]> = { busy: run('busy'), tied: run('tied'), mixed: run('mixed') }
const X = (g: number) => (g - 1.5) * 0.82, FLOOR = -0.78, FROM = v(0, 0.95, 0), BALL = 0.13
const WAY = Array.from({ length: COPIES }, (_, g) => arc(FROM, v(X(g), FLOOR + 1.0, 0), 0.05, 20))

export const create = film<{ sent: number; warm: number; longest: number }>({
  modes: ['busy', 'tied', 'mixed'], still: 'mixed', view: { fit: [1.85, 1.45], yaw: -0.24, pitch: 0.2 }, speed: 13, length: () => MANY * EVERY + FLY, rest: 3,
  build(kit) {
    const ball = kit.balls(MANY), base = kit.boxes(COPIES, 0.05), hub = kit.drums(1)
    return (mode, t, { c, word }) => {
      const jobs = RUNS[mode], line = Array<number>(COPIES).fill(0)
      let sent = 0, warm = 0, longest = 0
      const tops: number[] = []
      // the longest line up to now
      jobs.forEach((j) => { if (j.at <= t) tops.push(jobs.filter((k) => k.to === j.to && k.at <= j.at && k.out > j.at).length) })
      longest = Math.max(0, ...tops)
      jobs.forEach((j, i) => {
        if (t < j.at || t >= j.out) { if (t >= j.at) { sent++; warm += Number(j.hit) } ball.hide(i); return }
        sent++
        warm += Number(j.hit)
        const hue = j.kind ? mix(c.muted, c.text, 0.25) : c.amber, u = (t - j.at) / FLY
        if (u < 1) { const p = WAY[j.to][Math.floor(u * 20)]; ball.set(i, p.x, p.y, p.z, BALL, BALL, BALL, hue); return }
        const k = line[j.to]++
        ball.set(i, X(j.to) + ((k % 4) - 1.5) * 0.15, FLOOR + 0.13 + Math.floor(k / 8) * 0.15, (Math.floor((k % 8) / 4) - 0.5) * 0.17, BALL, BALL, BALL, hue)
      })
      for (let g = 0; g < COPIES; g++) {
        base.set(g, X(g), FLOOR, 0, 0.7, 0.07, 0.5, mix(line[g] > 11 ? c.pink : c.blue, c.bg, 0.3))
        word(`g${g}`, `copy ${g + 1}`, v(X(g), FLOOR, 0.25), c.text, 0, 20)
      }
      hub.set(0, FROM.x, FROM.y, FROM.z, 0.3, 0.07, 0.3, c.green)
      word('r', 'router', FROM, c.green, 0, -20)
      return { sent, warm: sent ? Math.round((100 * warm) / sent) : 0, longest }
    }
  },
})
