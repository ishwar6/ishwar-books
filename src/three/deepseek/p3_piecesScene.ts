import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player, see } from './v32_kit'

const BASE = -0.85, TALL = 1.15, BIT = 0.055, MAIN = -0.65, SIDE = 0.65
/** A sum of 100 meets ten products of 0.4: one at a time, or as one subtotal. */
export const createPiecesScene = player({
  stage: { fov: 30, distance: 5.4, yaw: -0.32, pitch: 0.34, pitchRange: [0.05, 1.3], fit: [1.5, 1.25] },
  first: 'narrow', speed: 8, waits: () => [0.9, ...Array(10).fill(0.38), 0.9],
  build({ root }) {
    const cells = new Cells(root, 13, 0.06), sum = tag('100', 'is-focus'), tray = tag('0', 'is-focus')
    let top = TALL, pile = 0
    return {
      cells: [cells], pins: [[sum, () => new Vector3(MAIN, BASE + top, 0), 0, -18], [tray, () => new Vector3(SIDE, BASE + pile, 0), 0, -18]],
      place({ mode, step, c }) {
        const parts = mode === 'pieces', gone = Math.min(10, step), end = step > 11, moved = parts && end
        cells.set(10, MAIN, BASE + TALL / 2, 0, 0.5, TALL, 0.5, c.blue)
        cells.set(11, MAIN, BASE - 0.02, 0, 0.66, 0.03, 0.66, c.muted)
        if (parts) cells.set(12, SIDE, BASE - 0.02, 0, 0.66, 0.03, 0.66, c.muted); else cells.hide(12)
        for (let i = 0; i < 10; i++) {
          if (i >= gone) cells.set(i, (i - 4.5) * 0.2, BASE, 0.85, 0.15, BIT, 0.15, c.amber)
          else if (parts) cells.set(i, moved ? MAIN : SIDE, BASE + (moved ? TALL : 0) + BIT * (i + 0.5), 0, 0.48, BIT * 0.86, 0.48, c.green)
          else if (i === gone - 1 && !end) cells.set(i, MAIN, BASE + TALL + 0.06, 0, 0.3, BIT, 0.3, c.pink)
          else cells.hide(i)
        }
        top = TALL + (moved ? BIT * 10 : 0) + (!parts && gone && !end ? 0.1 : 0); pile = parts && !moved ? BIT * gone : 0
        sum.textContent = moved ? '104' : '100'; tray.textContent = (gone * 0.4).toFixed(1)
        paint(sum, moved ? c.green : end ? c.pink : c.blue); paint(tray, c.green); see(tray, parts && !moved)
      },
    }
  },
})
