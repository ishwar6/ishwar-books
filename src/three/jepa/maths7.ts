import scene from '../../../code/jepa/results/g7_scene.json' with { type: 'json' }

// ---- one picture, one point: sizes from arXiv 2603.19312 (and 196 patches for DINO-WM) ----
export const SIDE = 224, PATCH = 14, ROW = SIDE / PATCH, PIXELS = SIDE * SIDE * 3, WIDE = 192, AHEAD = 5
export const DINO_ROW = 14, DINO_WIDE = 384
export const kept = (mode: string) => (mode === 'one' ? WIDE : DINO_ROW * DINO_ROW * DINO_WIDE)
/** A small picture of the two rooms: 0 floor, 1 wall, 2 the agent. u and w go from 0 to 1. */
export const seen = (u: number, w: number) => (Math.abs(u - 0.5) < 0.045 && Math.abs(w - 0.27) > 0.1 ? 1 : Math.hypot(u - 0.24, w - 0.72) < 0.07 ? 2 : 0)

// ---- the grid: our run with seed 0, results of code/jepa/g7_grid.py ----
export interface Frame { update: number; loss: number; spread: number[]; points: number[][] }
export const FILM = scene.film as Record<'alone' | 'sigreg', { success: number; frames: Frame[] }>
export const FRAMES = FILM.alone.frames.length
export const film = (mode: string) => FILM[mode === 'sigreg' ? 'sigreg' : 'alone']
/** How much the picture is enlarged: 1, or so much that the cloud always has the same size. */
export const zoom = (mode: string, k: number) => (mode === 'zoom' ? 0.9 / film(mode).frames[k].spread[0] : 1)
/** The points around their middle, times the zoom. */
export function cloud(mode: string, k: number) {
  const p = film(mode).frames[k].points, mid = [0, 1].map((a) => p.reduce((s, q) => s + q[a], 0) / p.length), z = zoom(mode, k)
  return p.map((q) => [(q[0] - mid[0]) * z, (q[1] - mid[1]) * z])
}

// ---- the floor and its scores: our run sigreg32, seed 0, results of code/jepa/g7_rooms.py ----
export const N = 30, FIRST = 3, WIDTH = 57, GOAL = [50, 46], START = [14, 46], WALL = 32, DOOR = [32, 20], HIT = 3
type Way = 'straight' | 'along' | 'walk'
const land = (scene as unknown as { land: Record<Way, number[]>; paths: Record<'straight' | 'along', number[][]> })
export const score = (mode: string) => land.land[mode as Way]
export const top = (mode: string) => Math.max(...score(mode).filter((x) => x < 5000))
export const path = (mode: string) => (mode === 'walk' ? [START, [23, 33], DOOR, [41, 33], GOAL] : land.paths[mode as 'straight' | 'along'])
/** Height between 0 and 1 at the place (x, y) of the floor. */
export function height(mode: string, x: number, y: number) {
  const s = score(mode), t = top(mode), clip = (k: number) => Math.min(N - 1, Math.max(0, k)), at = (i: number, j: number) => Math.min(1, s[clip(j) * N + clip(i)] / t)
  const a = clip(((x - FIRST) / WIDTH) * (N - 1)), b = clip(((y - FIRST) / WIDTH) * (N - 1)), i = Math.floor(a), j = Math.floor(b), u = a - i, w = b - j
  return (1 - w) * ((1 - u) * at(i, j) + u * at(i + 1, j)) + w * ((1 - u) * at(i, j + 1) + u * at(i + 1, j + 1))
}
export const arrived = (mode: string) => { const e = path(mode).at(-1)!; return Math.hypot(e[0] - GOAL[0], e[1] - GOAL[1]) < HIT }

// ---- three floors: an example trip of 80 steps of the world ----
export const TIME = 80, STRIDE = [5, 10, 20], MOTOR = 8 * 5, MACRO = 4
/** Numbers that are searched at the start: the upper floors plan 4 and 2 macro-actions, the ground floor 2 blocks of 5 actions. */
export const PLANS = [2, 2, 4], searched = (mode: string, floor: number) => (mode === 'flat' ? (floor ? 0 : (TIME / STRIDE[0]) * MOTOR) : PLANS[floor] * (floor ? MACRO : MOTOR))
export const total = (mode: string) => [0, 1, 2].reduce((s, f) => s + searched(mode, f), 0)
/** Where the robot is at time t: a way with two corners. */
export function way(t: number): [number, number] {
  const u = t / TIME
  return [-1 + 2 * u, 0.42 * Math.sin(u * Math.PI * 2)]
}
