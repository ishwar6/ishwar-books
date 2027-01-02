/** Numbers of the Super-agent scenes. Each one is on its page, or follows from numbers on it. */
export const range = (n: number) => Array.from({ length: n }, (_, i) => i)

// Background: 200 steps, 5,000 tokens of fixed text and 1,000 new tokens for each step
export const REREAD = { steps: 200, fixed: 5000, grow: 1000 }
export const CUTS: Record<string, number> = { k1: 1, k2: 2, k5: 5, k10: 10 }
/** Tokens that all calls together read, when the work is cut into k equal sessions. */
export const reread = (k: number) => REREAD.steps * REREAD.fixed + (REREAD.grow * REREAD.steps * (REREAD.steps / k - 1)) / 2

// Part 1: 8 minutes alone, then 2 minutes of the person. All rounds take the same time here, so they follow each other like a clock
export const ALONE = 8, NEEDS = 2
export const SESSIONS: Record<string, number> = { n3: 3, n5: 5, n12: 12 }
export const cycle = (n: number) => Math.max(ALONE + NEEDS, NEEDS * n)
export type Doing = 'person' | 'works' | 'waits'
/** What session i does at a minute, and how far it is with its work (0 to 1). */
export function doing(n: number, i: number, minute: number): { is: Doing; far: number } {
  const c = cycle(n), t = (((minute - NEEDS * i) % c) + c) % c
  return t < NEEDS ? { is: 'person', far: 1 } : t < NEEDS + ALONE ? { is: 'works', far: (t - NEEDS) / ALONE } : { is: 'waits', far: 1 }
}

// Part 2: 20 tasks within 44 minutes, 3.16 minutes of work each
export const TASKS = 20, WORK = 3.16, ROOMS = 3, TICK = 2, MINUTES = 64
const comes = (i: number) => (i * 44) / TASKS
const PLAN = (() => {
  let free = 0
  const one = range(TASKS).map((i) => { const start = Math.max(free, comes(i)); free = start + WORK; return { start, room: 0 } })
  const rooms = Array<number>(ROOMS).fill(0)
  const two = range(TASKS).map((i) => { const r = rooms.findIndex((t) => t <= comes(i)); rooms[r] = comes(i) + WORK; return { start: comes(i), room: r } })
  return { one, two } as Record<string, { start: number; room: number }[]>
})()
export type Place = 'later' | 'line' | 'work' | 'done'
export function task(mode: string, i: number, minute: number): { at: Place; room: number; far: number } {
  const p = PLAN[mode][i], at: Place = minute < comes(i) ? 'later' : minute < p.start ? 'line' : minute < p.start + WORK ? 'work' : 'done'
  return { at, room: p.room, far: Math.min(1, Math.max(0, (minute - p.start) / WORK)) }
}
export const endOf = (mode: string) => PLAN[mode][TASKS - 1].start + WORK

// Part 3: 40 messages, 10 of them work. Code lets 18 pass. The small model alone raises 4 false alarms
export const MAIL = 40
export const isWork = (i: number) => i < 10
export const passesCode = (i: number) => i < 18
export const isAlarm = (i: number) => i >= 18 && i < 22
/** The gate that stops message i: 1, 2, or 0 when it gets through. */
export function stoppedBy(mode: string, i: number) {
  if (mode !== 'model' && !passesCode(i)) return 1
  return mode !== 'code' && !isWork(i) && !isAlarm(i) ? 2 : 0
}

// Part 4: tokens of each read, and of everything
export const HOPS: [string, number][] = [['Trigger 42', 107], ['Thread 08', 124], ['Worker 03', 103], ['Thread 15', 127]]
export const EVERYTHING = 9657, BLOCK = 100
export const readSoFar = (hops: number) => HOPS.slice(0, hops).reduce((n, h) => n + h[1], 0)

// Part 5: seconds of our run
export const SECONDS = 7, CUT = 10, ASKED = 2, TOOL = [0.3, 6.3]
export const CALLS: Record<string, [number, number][]> = { run: [[0, 0.3], [6.3, 6.6], [6.6, 6.9]], start: [[0, 0.3], [2, 2.3], [6.3, 6.6]] }
export const ANSWERED: Record<string, number> = { run: 6.9, start: 2.3 }

// Part 6: ten steps, killed after step 6
export const STAIRS = 10, KILL = 6
export const again = (mode: string) => (mode === 'memory' ? 1 : KILL + 1)
export const crashSteps = (mode: string) => KILL + 2 + STAIRS - again(mode)
export function climb(mode: string, step: number) {
  if (step <= KILL) return { worker: 1, stair: step, dead: false, total: step }
  if (step === KILL + 1) return { worker: 1, stair: KILL, dead: true, total: KILL }
  const stair = again(mode) + step - KILL - 2
  return { worker: 2, stair, dead: false, total: KILL + stair - again(mode) + 1 }
}

// Part 7: the minutes of 5 runs with 20 tasks each, from sa_part7_tail.py. The last run is done once with helpers and once without
const GOOD = [
  [3.9, 2.7, 3.6, 3.6, 3.8, 4.0, 2.4, 4.0, 3.5, 2.5, 2.7, 4.4, 3.7, 2.7, 3.5, 2.7, 2.4, 3.0, 3.7, 4.1],
  [4.1, 3.3, 2.5, 3.5, 4.1, 3.8, 3.4, 3.0, 2.9, 4.1, 3.8, 4.3, 3.4, 4.0, 2.9, 4.3, 3.9, 4.4, 4.0, 3.1],
  [4.2, 2.9, 3.4, 4.1, 4.3, 4.3, 3.2, 3.2, 3.8, 2.4, 3.7, 3.2, 2.4, 4.3, 2.9, 2.9, 3.3, 3.8, 2.8, 2.3],
  [3.5, 4.4, 4.2, 3.5, 2.5, 3.4, 3.6, 4.1, 2.6, 4.1, 4.2, 3.0, 3.2, 3.5, 3.2, 3.2, 4.3, 3.6, 4.3, 2.7],
]
const LAST: Record<string, number[]> = {
  good: [2.5, 3.4, 4.0, 2.9, 4.3, 3.6, 4.4, 3.6, 4.1, 2.9, 2.5, 2.8, 4.4, 3.6, 3.9, 2.8, 3.1, 4.2, 4.0, 4.1],
  bad: [5.7, 3.7, 34.5, 39.8, 38.1, 12.0, 17.8, 40.2, 12.2, 3.0, 7.9, 6.3, 30.8, 26.5, 23.5, 14.8, 28.0, 22.3, 26.3, 20.9],
}
export const times = (mode: string) => [...GOOD.flat(), ...LAST[mode]]
/** The rank of each task, from the fastest (0) to the slowest. */
export function ranks(t: number[]) { const r = Array<number>(t.length); t.map((_, i) => i).sort((a, b) => t[a] - t[b]).forEach((i, k) => { r[i] = k }); return r }
export function percentile(t: number[], p: number) { const s = [...t].sort((a, b) => a - b), k = (s.length - 1) * p, lo = Math.floor(k); return s[lo] + (s[Math.min(lo + 1, s.length - 1)] - s[lo]) * (k - lo) }

// Part 8: one call takes 2.5 seconds, and (3.9 - 2.5) / (2.8 - 1.0) seconds more for each further message
export const MINUTE = 60, BEAT = 1.25, LOADS: Record<string, number> = { l20: 20, l30: 30, l40: 40 }
export const callTime = (b: number) => 2.5 + ((3.9 - 2.5) / (2.8 - 1)) * (b - 1)
interface Call { start: number; end: number; from: number; to: number }
/** The calls of the Router during one minute of even arrivals. One by one, or everybody who waits. */
function calls(load: number, groups: boolean) {
  const gap = MINUTE / load, out: Call[] = []
  for (let t = 0, next = 0; t < MINUTE && next < load;) {
    t = Math.max(t, next * gap)
    const here = Math.min(load, Math.floor(t / gap + 1e-9) + 1), to = groups ? here : next + 1, end = t + callTime(to - next)
    out.push({ start: t, end, from: next, to })
    t = end; next = to
  }
  return out
}
const CALLS_OF = Object.fromEntries(Object.entries(LOADS).map(([k, n]) => [k, [calls(n, false), calls(n, true)]]))
/** What a lane of the Router looks like at a second. */
export function lane(mode: string, groups: boolean, second: number) {
  const all = CALLS_OF[mode][groups ? 1 : 0], now = all.filter((c) => c.start <= second + 1e-9).at(-1)!, arrived = Math.min(LOADS[mode], Math.floor((second * LOADS[mode]) / MINUTE + 1e-9) + 1)
  const riding = second < now.end
  return { call: now, riding, far: Math.min(1, (second - now.start) / (now.end - now.start)), waiting: arrived - now.to, arrived, size: now.to - now.from }
}
