/** The sums behind the 3D scenes of JEPA page group 6. The same worlds and rules as code/jepa/g6_planning.py and g6_examples.py. No three.js here. */
export type P2 = [number, number]

// ---- 1. State and picture: two films with the same picture "now" ----
const NOW = 5, SPEEDS = [1, -1]
const mean = (x: number[]) => x.reduce((a, b) => a + b, 0) / x.length
/** What a model with a squared error answers: with one picture the average of all futures, with two pictures it can read the speed. */
export const films = (pictures: 1 | 2) => SPEEDS.map((v) => {
  const before = NOW - v, truth = NOW + v
  const guess = pictures === 1 ? mean(SPEEDS.map((u) => NOW + u)) : NOW + (NOW - before)
  return { before, now: NOW, truth, guess, error: (guess - truth) ** 2 }
})

// ---- 2. Planning in two rooms ----
export const ROOM = { size: 10, wall: 5, door: [7, 8.5] as P2, start: [2, 2] as P2 }
export const PLAN = { candidates: 40, keep: 6, rounds: 3, horizon: 5 }
export const TASKS = { near: { goal: [4, 6] as P2, foot: false, moves: 5 }, line: { goal: [8, 2] as P2, foot: false, moves: 6 }, foot: { goal: [8, 2] as P2, foot: true, moves: 14 } }
export type Task = keyof typeof TASKS
const clip = (x: number) => Math.min(ROOM.size, Math.max(0, x)), dist = (a: P2, b: P2) => Math.hypot(a[0] - b[0], a[1] - b[1])

/** One step of the world: at most 1 long. The wall stops the part that touches or crosses it, unless the agent goes through the door. */
function step(s: P2, a: P2): P2 {
  const n = Math.max(1, Math.hypot(...a)), to: P2 = [clip(s[0] + a[0] / n), clip(s[1] + a[1] / n)], w = ROOM.wall
  const left = s[0] < w
  if (left ? to[0] >= w : to[0] < w) {
    const y = s[1] + ((w - s[0]) / (to[0] - s[0])) * (to[1] - s[1])
    if (!(y > ROOM.door[0] && y < ROOM.door[1])) to[0] = left ? Math.max(s[0], w - 0.05) : Math.min(s[0], w + 0.05)
  }
  return to
}
/** The squared distance to the goal: in a straight line, or on foot through the door. */
function energyAt(s: P2, goal: P2, foot: boolean) {
  const door: P2 = [ROOM.wall, mean(ROOM.door)], other = (s[0] - ROOM.wall) * (goal[0] - ROOM.wall) < 0
  return (foot && other ? dist(s, door) + dist(goal, door) : dist(s, goal)) ** 2
}
function dice(seed: number) {   // mulberry32, then Box and Muller
  let t = seed
  const u = () => { t = (t + 0x6d2b79f5) | 0; let r = Math.imul(t ^ (t >>> 15), 1 | t); r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r; return ((r ^ (r >>> 14)) >>> 0) / 4294967296 }
  return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u())
}
/** What is on the floor at one step of the scene. `round` 1 to 3: a cloud of plans. `round` 0: the agent has just moved. */
export interface Look { at: P2; walked: P2[]; round: number; paths: P2[][]; best: boolean[]; spread: number; lowest: number; calls: number; moves: number; done: boolean }
function search(task: Task): Look[] {
  const { goal, foot, moves } = TASKS[task], { candidates, keep, rounds, horizon } = PLAN, g = dice(3), out: Look[] = []
  let at: P2 = ROOM.start, walked: P2[] = [at], calls = 0
  for (let m = 1; m <= moves; m++) {
    let mid = Array.from({ length: horizon }, (): P2 => [0, 0]), sd = mid.map((): P2 => [1, 1]), spread = 0, lowest = 0
    for (let round = 1; round <= rounds; round++) {
      const plans = Array.from({ length: candidates }, () => mid.map((c, h): P2 => [c[0] + sd[h][0] * g(), c[1] + sd[h][1] * g()]))
      const paths = plans.map((p) => p.reduce<P2[]>((w, a) => [...w, step(w[w.length - 1], a)], [at]))
      const e = paths.map((p) => p.slice(1).reduce((a, s) => a + energyAt(s, goal, foot), 0))
      calls += candidates * horizon
      const top = e.map((x, i) => [x, i]).sort((a, b) => a[0] - b[0]).slice(0, keep).map(([, i]) => i)
      mid = mid.map((_, h) => [0, 1].map((k) => mean(top.map((i) => plans[i][h][k]))) as P2)
      sd = sd.map((_, h) => [0, 1].map((k) => Math.sqrt(mean(top.map((i) => (plans[i][h][k] - mid[h][k]) ** 2)))) as P2)
      spread = mean(sd[0]); lowest = e[top[0]]
      out.push({ at, walked, round, paths, best: paths.map((_, i) => top.includes(i)), spread, lowest, calls, moves: m - 1, done: false })
    }
    at = step(at, mid[0]); walked = [...walked, at]
    const done = dist(at, goal) < 0.5
    out.push({ at, walked, round: 0, paths: [], best: [], spread, lowest, calls, moves: m, done })
    if (done) break
  }
  return out
}
const found: Partial<Record<Task, Look[]>> = {}
export const looks = (task: Task) => (found[task] ??= search(task))

// ---- 3. Two eyes and the five loss terms of PLDM ----
export const ACTS = [[1, -1], [-1, 1], [1, -1], [-1, 1]], FIRST = [0, 3, 6, 9], COLOURS = [[1, 1], [1, -1], [-1, 1], [-1, -1]], TIMES = 3
/** Where the agent of film n is at time t. */
export const place = (n: number, t: number) => FIRST[n] + ACTS[n].slice(0, t).reduce((a, b) => a + b, 0)
export type Eye = 'wall' | 'agent'
export const embed = (eye: Eye, n: number, t: number) => (eye === 'wall' ? COLOURS[n] : [place(n, t)])
export function terms(eye: Eye) {
  const N = FIRST.length, d = embed(eye, 0, 0).length, films_ = [0, 1, 2, 3], sq = (a: number[], b: number[]) => a.reduce((s, x, i) => s + (x - b[i]) ** 2, 0)
  const guess = (n: number, t: number) => embed(eye, n, t).map((x) => (eye === 'agent' ? x + ACTS[n][t] : x))
  const act = (n: number, t: number) => (eye === 'agent' ? embed(eye, n, t + 1)[0] - embed(eye, n, t)[0] : mean(ACTS[n]))   // from the colour alone, the best guess is the mean action of the film: 0
  const steps = [0, 1], all = (f: (n: number, t: number) => number) => mean(steps.flatMap((t) => films_.map((n) => f(n, t))))
  const cov = (t: number, i: number, j: number) => { const x = films_.map((n) => embed(eye, n, t)), m = (k: number) => mean(x.map((r) => r[k])); return x.reduce((s, r) => s + (r[i] - m(i)) * (r[j] - m(j)), 0) / (N - 1) }
  const dims = Array.from({ length: d }, (_, i) => i), times = [0, 1, 2]
  return {
    prediction: all((n, t) => sq(guess(n, t), embed(eye, n, t + 1))),
    variance: mean(times.flatMap((t) => dims.map((i) => Math.max(0, 1 - Math.sqrt(cov(t, i, i)))))),
    covariance: mean(times.map((t) => dims.reduce((s, i) => s + dims.reduce((u, j) => u + (i === j ? 0 : cov(t, i, j) ** 2), 0), 0) / d)),
    smoothness: all((n, t) => sq(embed(eye, n, t), embed(eye, n, t + 1))),
    inverse: all((n, t) => (act(n, t) - ACTS[n][t]) ** 2),
  }
}

// ---- 4. Teacher forcing, rollout and the wrong target: world s' = s + a, model s + w a, every action 1 ----
export const W = 0.9, CHAIN = 6
export type Way = 'forced' | 'free' | 'bug'
/** The links of the chain up to `n`. `from` is what the model starts from, `target` the true state that it is compared with. */
export const links = (way: Way, n: number) => {
  const truth = (t: number) => 1 + t
  return Array.from({ length: n }, (_, k) => {
    const t = k + 1, from = way === 'forced' ? truth(k) : 1 + W * k, guess = from + W
    const target = way === 'bug' && t === 2 ? t - 1 : t
    return { t, from, guess, target, truth: truth(target), error: Math.abs(guess - truth(target)) }
  })
}
