import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { chance, player } from './v32_kit'

const MOST = 16, SIZE = 0.15
/** Each new token is a row, and each older token is a column. A raised tile is a pair that is read. */
export const createPairsScene = player({
  stage: { fov: 30, distance: 6, yaw: -0.5, pitch: 0.75, pitchRange: [0.1, 1.45], fit: [1.9, 1.35] },
  first: 'a8', waits: () => [0.9],
  build({ root }) {
    const tiles = new Cells(root, 136, 0.06), rows = tag('first token'), last = tag('last token')
    let n = 8
    const at = (t: number, s: number) => new Vector3((s - (n - 1) / 2) * SIZE, 0, (t - (n - 1) / 2) * SIZE)
    return {
      cells: [tiles], pins: [[rows, () => at(0, 0), -46, -8], [last, () => at(n - 1, 0), -4, 26]],
      place({ mode, step, c }) {
        n = Number(mode.slice(1))
        let i = 0
        for (let t = 0; t < MOST; t++) {
          const best = Array.from({ length: t + 1 }, (_, s) => s).sort((a, b) => chance(b + t * 31, 4) - chance(a + t * 31, 4)).slice(0, 2)
          for (let s = 0; s <= t; s++, i++) {
            if (t >= n) { tiles.hide(i); continue }
            const on = step > 0 && (mode[0] === 'a' || best.includes(s)), p = at(t, s), h = on ? 0.2 : 0.03
            tiles.set(i, p.x, -0.1 + h / 2, p.z, 0.125, h, 0.125, on ? (mode[0] === 'a' ? c.pink : c.green) : c.muted.clone().lerp(c.bg, 0.5))
          }
        }
        paint(rows, c.muted); paint(last, c.muted)
      },
    }
  },
})
