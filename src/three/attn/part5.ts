/** Position before RoPE, the picture of the waves: six numbers, base 64, so the three pairs turn by 1, 1/4 and 1/16 radian at each place. */
export const WAVES = [1, 1 / 4, 1 / 16]
export const PLACES = 24
export const APART = 3
/** Longer than trained, the small case of the page: 8 numbers, base 10,000, trained on 256 places, stretched 4 times. */
export const TRAINED = 256, TIMES = 4
export const SPEED = [1, 0.1, 0.01, 0.001]
/** How much slower each pair turns. By parts: the ramp between 1 and 32 turns inside the trained length, as in the YaRN paper. */
const turns = SPEED.map((w) => (TRAINED * w) / (2 * Math.PI))
const ramp = turns.map((t) => Math.min(1, Math.max(0, (t - 1) / 31)))
export const WAYS = {
  none: SPEED.map(() => 1),
  pi: SPEED.map(() => 1 / TIMES),
  parts: ramp.map((g) => (1 - g) / TIMES + g),
}
export type Way = keyof typeof WAYS

/** RoPE, the worked example of the page: 30 degrees for each place. */
export const RAD = Math.PI / 180, STEP = 30
export const KEY = [1, 3] as const, QUERY = [2, 1] as const
export type Pair = readonly [number, number]
export const length = (v: Pair) => Math.hypot(v[0], v[1]), angle = (v: Pair) => Math.atan2(v[1], v[0])
/** The pair after a turn of `degrees`, counter-clockwise. */
export const turned = (v: Pair, degrees: number): Pair => {
  const c = Math.cos(degrees * RAD), s = Math.sin(degrees * RAD)
  return [v[0] * c - v[1] * s, v[0] * s + v[1] * c]
}
export const dot = (a: Pair, b: Pair) => a[0] * b[0] + a[1] * b[1]
/** Every stop of a mode: the place of the key and the place of the query. */
export type Case = 'turn' | 'move' | 'swap'
export const STOPS: Record<Case, [k: number, q: number][]> = {
  turn: [[0, 0], [1, 0], [1, 1], [1, 2], [1, 3]],
  move: [[1, 3], [2, 4], [3, 5], [4, 6], [5, 7], [6, 8], [7, 9]],
  swap: [[1, 3], [2, 2], [3, 1]],
}

/** Many speeds: 8 numbers are 4 pairs. The formula of the page with d = 8 and the base 10,000, in radians for one place. */
export const NUMBERS = 8, BASE = 10000
export const SPEEDS = Array.from({ length: NUMBERS / 2 }, (_, i) => BASE ** ((-2 * i) / NUMBERS))
export const LENGTH = 64, ROUND = 360 / STEP
export type Look = 'one' | 'near' | 'far'
/** Place 44 is 7 turns and 1 degree of the fastest pair. */
export const TO: Record<Look, number> = { one: 2 * ROUND, near: 1, far: 44 }
/** How far a hand points away from where it started, 0 to 180 degrees. */
export const off = (radians: number) => { const a = ((radians / RAD) % 360 + 360) % 360; return Math.min(a, 360 - a) }
/** An angle in degrees for a label. */
export const deg = (x: number) => `${x.toLocaleString('en-US', x < 1 ? { maximumSignificantDigits: 2 } : { maximumFractionDigits: x < 10 ? 1 : 0 })}\u00b0`
/** Below this the picture calls two directions the same. */
export const SAME = 10
