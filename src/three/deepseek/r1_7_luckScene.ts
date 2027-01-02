import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player, type Pin } from './v32_kit'
import { EXAM, spread } from './r1_7'

const LOW = 15, BARS = EXAM - LOW + 1, GAP = 0.19, FLOOR = -0.75, TALL = 1.55, Z = [-0.42, 0.32]
const X = (score: number) => (score - LOW - (BARS - 1) / 2) * GAP

/** Two rows of bars: the chance of each score for model A (back) and model B (front). */
export const createLuckScene = player({
  stage: { fov: 30, distance: 5.6, yaw: 0.34, pitch: 0.36, pitchRange: [0, 1.3], fit: [1.95, 1.15] },
  first: 'k64', speed: 4, waits: (m) => (m === 'k1' ? [1] : [1.6, 1.4]),
  build({ root }) {
    const bars = new Cells(root, BARS * 2, 0.05), a = tag('A', 'is-focus'), b = tag('B', 'is-focus'), marks = [18, 24, 30].map((s) => tag(`${Math.round((s / EXAM) * 100)}%`)), cache: Record<number, number[]> = {}
    const at = (n: number) => (cache[n] ??= spread(n))
    return {
      cells: [bars],
      pins: [[a, () => new Vector3(X(LOW), FLOOR, Z[0]), -18, -8], [b, () => new Vector3(X(LOW), FLOOR, Z[1]), -18, -8], ...marks.map((el, i) => [el, () => new Vector3(X([18, 24, 30][i]), FLOOR, Z[1] + 0.15), 0, 20] as Pin)],
      place({ mode, step, c }) {
        const k = step === 0 ? 1 : Number(mode.slice(1)), rows = [at(EXAM * k), at(EXAM)]
        rows.forEach((p, r) => {
          for (let i = 0; i < BARS; i++) {
            const h = Math.max(0.012, p[LOW + i] * TALL)
            bars.set(r * BARS + i, X(LOW + i), FLOOR + h / 2, Z[r], GAP * 0.8, h, 0.3, r ? c.amber : c.blue)
          }
        })
        paint(a, c.blue); paint(b, c.amber)
        marks.forEach((m) => paint(m, c.muted))
      },
    }
  },
})
