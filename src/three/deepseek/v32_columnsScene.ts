import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player, see, type Pin } from './v32_kit'

const N = 5, S = 0.36, D = 0.13, FLOOR = -0.3
/** The place (from 0) of the open square in each row. Rows 1 and 2 are those of the page: third column, first column. */
const OPEN = [2, 0, 4, 1, 3]
const X = (v: number) => (v - 2) * S, Z = (v: number) => (v - 2) * S

/** A board of 5 by 5. Its columns get the name of the row whose open square they hold. Sorted by name they look tidy; in their places they do not. */
export const createColumnsScene = player({
  stage: { fov: 30, distance: 5.2, yaw: -0.24, pitch: 0.78, pitchRange: [0.2, 1.45], fit: [1.5, 1.24] },
  first: 'place', speed: 4, waits: (m) => (m === 'place' ? [0.1] : m === 'name' ? [1.5] : [0.1, 1.6]),
  build({ root }) {
    const board = new Cells(root, N * N, 0.06), tile = new Cells(root, 4, 0.08)
    const names = OPEN.map((_, r) => tag(String(r + 1), 'is-focus')), head = tag(''), hole = tag('open square', 'is-focus')
    const x = OPEN.map((p) => X(p)), to = [...x]
    let tall = 0
    return {
      cells: [board, tile],
      pins: [...names.map((el, r): Pin => [el, () => new Vector3(x[r], FLOOR, Z(-0.9)), 0, -8]), [head, () => new Vector3(0, FLOOR, Z(4.7)), -10, 26], [hole, () => new Vector3(X(OPEN[3]), FLOOR + tall, Z(3)), 0, -30]],
      place({ mode, step, c }) {
        const byName = mode === 'name' || (mode === 'back' && step === 0), torn = mode === 'back' && step > 0, showTile = mode === 'back' || (mode === 'name' && step > 0)
        for (let n = 0; n < N; n++) {                                                // n: the name of a column, which is also the row of its open square
          to[n] = X(byName ? n : OPEN[n])
          for (let r = 0; r < N; r++) {
            const open = r === n
            board.set(n * N + r, to[n], FLOOR - (open ? 0.05 : 0), Z(r), S * 0.92, open ? 0.02 : D, S * 0.92, open ? c.amber : c.muted.clone().lerp(c.bg, n < 2 ? 0.3 : 0.55))
          }
          paint(names[n], n < 2 ? c.green : c.muted)
        }
        // the tile covers the columns named 1 and 2 in the rows 4 and 5
        for (const n of [0, 1]) for (const r of [3, 4]) {
          const i = n * 2 + r - 3
          if (showTile) tile.set(i, to[n], FLOOR + D + 0.02, Z(r), S * (torn ? 0.94 : 1), 0.1, S, torn ? c.pink : c.green)
          else tile.hide(i)
        }
        head.textContent = byName ? 'columns sorted by name' : 'columns in their places'
        tall = 0.1
        see(hole, torn); paint(hole, c.amber); paint(head, c.text)
      },
      glide(a) {
        let busy = false
        to.forEach((v, i) => { if (Math.abs(v - x[i]) > 0.001) { x[i] += (v - x[i]) * a; busy = true } else x[i] = v })
        return busy
      },
    }
  },
})
