import { SphereGeometry, Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player, type Pin } from './v32_kit'
import { ANSWERS, holds, picks } from './r1_7'

const NAMES = ['A', 'B', 'x', 'y', 'z'], R = 0.62, CX = -0.95, FLOOR = -0.75, PILE = [0.6, 1.35], SLAB = 0.13
const spot = (i: number) => (i < 2 ? [CX + (i - 0.5) * R, 0.55] : [CX + (i - 3) * R, -0.55])

/** Every pick of k answers is lifted once and then lies on one of two piles. */
export const createPicksScene = player({
  stage: { fov: 30, distance: 5.6, yaw: 0.06, pitch: 0.52, pitchRange: [0.05, 1.3], fit: [1.95, 1.1] },
  first: 'k2', speed: 8, waits: (m) => picks(Number(m[1])).map(() => 0.62),
  build({ root }) {
    const balls = new Cells(root, 5), pile = new Cells(root, 10, 0.1), pads = new Cells(root, 2, 0.05)
    balls.mesh.geometry.dispose()
    balls.mesh.geometry = new SphereGeometry(0.5, 24, 16)
    const names = NAMES.map((n) => tag(n, 'is-focus')), counts = PILE.map(() => tag('', 'is-focus')), what = ['a right one', 'all wrong'].map((t) => tag(t))
    let up = [0, 0, 0, 0, 0], high = [0, 0]
    return {
      cells: [balls, pile, pads],
      pins: [
        ...names.map((el, i) => [el, () => new Vector3(spot(i)[0], FLOOR + 0.3 + up[i], spot(i)[1]), 0, -18] as Pin),
        ...counts.map((el, i) => [el, () => new Vector3(PILE[i], FLOOR + high[i] * SLAB, 0), 0, -18] as Pin),
        ...what.map((el, i) => [el, () => new Vector3(PILE[i], FLOOR, 0.28), 0, 20] as Pin),
      ],
      place({ mode, step, c }) {
        const all = picks(Number(mode[1])), now = all[step] as number[] | undefined
        up = ANSWERS.map((_, i) => (now?.includes(i) ? 0.45 : 0))
        ANSWERS.forEach((ok, i) => { balls.set(i, spot(i)[0], FLOOR + 0.15 + up[i], spot(i)[1], 0.28, 0.28, 0.28, ok ? c.green : c.pink); paint(names[i], ok ? c.green : c.pink) })
        high = [0, 0]
        for (let n = 0; n < 10; n++) {
          if (n >= Math.min(step, all.length)) { pile.hide(n); continue }
          const k = holds(all[n]) ? 0 : 1
          pile.set(n, PILE[k], FLOOR + (high[k]++ + 0.5) * SLAB, 0, 0.44, SLAB * 0.86, 0.44, k ? c.pink : c.green)
        }
        PILE.forEach((x, i) => { pads.set(i, x, FLOOR - 0.02, 0, 0.56, 0.025, 0.56, c.muted); counts[i].textContent = String(high[i]); paint(counts[i], i ? c.pink : c.green); paint(what[i], c.text) })
      },
    }
  },
})
