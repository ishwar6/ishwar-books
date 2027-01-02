import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player, see } from './v32_kit'
import { AFTER, BEFORE, changeOf, TILES } from './r1_8'

const GAP = 0.38, UP = 0.5, ORDER = ['before', 'after', 'change']
const X = (i: number) => ((i % 8) - 3.5) * GAP, Z = (i: number) => (Math.floor(i / 8) - 2) * GAP

/** One tile for each question. The last view keeps only the tiles that changed: up for became right, down for became wrong. */
export const createFlipScene = player({
  stage: { fov: 30, distance: 5.6, yaw: -0.36, pitch: 0.56, pitchRange: [-0.3, 1.4], fit: [2.15, 1.2] },
  first: 'change', speed: 5, waits: (m) => ORDER.slice(0, ORDER.indexOf(m) + 1).map(() => 1.9),
  build({ root }) {
    const tiles = new Cells(root, TILES, 0.05), q0 = tag('Q0', 'is-focus'), q2 = tag('Q2', 'is-focus')
    let high = [0, 0]
    return {
      cells: [tiles],
      pins: [[q0, () => new Vector3(X(0), high[0], Z(0)), 0, -18], [q2, () => new Vector3(X(2), high[1], Z(2)), 0, -18]],
      place({ mode, step, c }) {
        const view = ORDER[Math.min(step, ORDER.indexOf(mode))], flat = c.muted.clone().lerp(c.bg, 0.45)
        for (let i = 0; i < TILES; i++) {
          const v = view === 'before' ? Number(BEFORE[i]) : view === 'after' ? Number(AFTER[i]) : changeOf(i), h = v ? UP : 0.06
          tiles.set(i, X(i), v < 0 ? -h / 2 : h / 2, Z(i), GAP * 0.84, h, GAP * 0.84, v > 0 ? c.green : v < 0 ? c.pink : flat)
          if (i === 0) high[0] = v > 0 ? UP : 0.06
          if (i === 2) high[1] = v > 0 ? UP : 0.06
        }
        paint(q0, c.text); paint(q2, c.text); see(q0, true); see(q2, true)
      },
    }
  },
})
