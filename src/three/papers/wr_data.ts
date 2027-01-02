import { buildIndex, LAYERS, search, type Point } from '../hnsw'
import { range } from './sa_data'

// HNSW: a real small index over 600 points in the plane, and two questions
export const INDEX = buildIndex()
export const ASK: Record<string, Point> = { near: [-0.62, 0.66], far: [0.66, 0.62], all: [-0.62, 0.66] }
export const WALK = { near: search(INDEX, ASK.near), far: search(INDEX, ASK.far) }
export const walkOf = (mode: string) => WALK[mode === 'far' ? 'far' : 'near']
export const ON = range(LAYERS).map((l) => INDEX.level.filter((v) => v >= l).length)
/** Vectors compared up to a step of the walk. */
export const comparedAt = (mode: string, steps: number) => new Set([INDEX.entry, ...walkOf(mode).steps.slice(0, steps).flatMap((s) => s.looked)]).size

// GPUs: every token reads the 5 GB of weights once
export const WEIGHTS = 5, FRAME = 2, FRAMES = 20
export const CARDS: Record<string, { name: string; speed: number }> = { spark: { name: 'DGX Spark', speed: 273 }, r80: { name: 'RTX 5080', speed: 960 }, r90: { name: 'RTX 5090', speed: 1792 } }
/** GB that went through the door after some milliseconds. */
export const moved = (card: string, ms: number) => (CARDS[card].speed * ms) / 1000

// Glasses: what each of three partial mirrors reflects
export const MIRRORS: Record<string, number[]> = { same: [1 / 3, 1 / 3, 1 / 3], full: [1 / 3, 1 / 2, 1], clear: [0.2, 0.25, 1 / 3] }
/** The light in front of mirror k, as a share of all light. */
export const before = (mode: string, k: number) => MIRRORS[mode].slice(0, k).reduce((left, r) => left * (1 - r), 1)
export const sent = (mode: string, k: number) => before(mode, k) * MIRRORS[mode][k]

// Quantum circuit: a turn of 1/√x, put together from fixed halves
export const BITS = 10, INPUT: Record<string, number> = { x4: 4, x9: 9, x100: 100 }
export const turn = (x: number) => 1 / Math.sqrt(x)
export const bitsOf = (x: number) => { let left = turn(x) + 1e-12; return range(BITS).map((k) => { const v = 2 ** -(k + 1), on = left >= v; if (on) left -= v; return on }) }
/** The turn after the first n bits. */
export const turned = (x: number, n: number) => bitsOf(x).slice(0, n).reduce((t, on, k) => t + (on ? 2 ** -(k + 1) : 0), 0)
