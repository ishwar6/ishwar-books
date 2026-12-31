/** A small, real HNSW index over 2-D points: the same idea as a vector database, with fewer dimensions and no link pruning. */
export type Point = [number, number]
export interface Step { layer: number; from: number; looked: number[]; next: number }
export interface Result { steps: Step[]; found: number[]; compared: number; exact: boolean }

export const LAYERS = 3
export const SIZE = 600
const M = 4, EF = 8

function random(seed: number) {
  return () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
}
const dist = (a: Point, b: Point) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2

export function buildIndex(seed = 7) {
  const rnd = random(seed), points: Point[] = [], level: number[] = []
  while (points.length < SIZE) {
    // the best of a few tries keeps the points evenly scattered
    let best: Point = [0, 0], far = -1
    for (let t = 0; t < 5; t++) {
      const p: Point = [rnd() * 2 - 1, rnd() * 2 - 1], d = points.reduce((m, x) => Math.min(m, dist(x, p)), 9)
      if (d > far) { far = d; best = p }
    }
    points.push(best)
    const i = points.length - 1
    level.push(i === 0 ? LAYERS - 1 : Math.min(LAYERS - 1, Math.floor(-Math.log(1 - rnd()) / Math.log(6))))
  }
  const links = Array.from({ length: LAYERS }, () => points.map(() => [] as number[]))
  for (let l = 0; l < LAYERS; l++) {
    const placed: number[] = []
    points.forEach((p, i) => {
      if (level[i] < l) return
      placed.slice().sort((a, b) => dist(points[a], p) - dist(points[b], p)).slice(0, M).forEach((j) => { links[l][i].push(j); links[l][j].push(i) })
      placed.push(i)
    })
  }
  return { points, level, links, entry: 0 }
}
export type Index = ReturnType<typeof buildIndex>

/** Greedy walk on the upper layers, then a careful search with a short candidate list on layer 0. */
export function search({ points, links, entry }: Index, q: Point): Result {
  const steps: Step[] = [], compared = new Set([entry]), d = (i: number) => dist(points[i], q)
  let here = entry
  for (let l = LAYERS - 1; l > 0; l--) {
    for (;;) {
      const looked = links[l][here]
      looked.forEach((i) => compared.add(i))
      const next = looked.reduce((b, i) => (d(i) < d(b) ? i : b), here)
      steps.push({ layer: l, from: here, looked, next })
      if (next === here) break
      here = next
    }
  }
  const visited = new Set([here])
  let queue = [here], best = [here]
  while (queue.length) {
    queue.sort((a, b) => d(a) - d(b))
    const from = queue.shift()!
    if (best.length >= EF && d(from) > d(best[best.length - 1])) break
    const looked = links[0][from].filter((i) => !visited.has(i))
    looked.forEach((i) => { visited.add(i); compared.add(i) })
    queue = queue.concat(looked)
    best = best.concat(looked).sort((a, b) => d(a) - d(b)).slice(0, EF)
    steps.push({ layer: 0, from, looked, next: best[0] })
  }
  // not part of the search: a full scan that checks its answer
  const truth = points.reduce((b, _, i) => (d(i) < d(b) ? i : b), 0)
  return { steps, found: best.slice(0, 5), compared: compared.size, exact: best[0] === truth }
}
