import { Vector3 } from 'three'
import { ball, paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player } from './v32_kit'

const X = [-0.62, 0.62], BASE = -0.82, GAP = 0.094, STORE = [2, 8, 14, 20]
const level = (l: number) => BASE + (l % 20) * GAP, side = (l: number) => (l < 20 ? X[0] : X[1])
/** Forty layers in two halves. Four of them keep entries for the rest. */
export const createShareScene = player({
  stage: { fov: 30, distance: 5.6, yaw: -0.3, pitch: 0.28, pitchRange: [0.05, 1.3], fit: [1.75, 1.35] },
  first: 'store', live: true, waits: (m) => [m === 'store' ? 0.8 : m === 'prompt' ? 2.2 : 3.6],
  build({ root }) {
    const layers = new Cells(root, 40, 0.1), stores = new Cells(root, 4, 0.08), token = ball(0.075)
    root.add(token)
    const halves = [tag('layers 0 to 19'), tag('layers 20 to 39')], sizes = STORE.map((l) => tag(l < 20 ? '178 B' : '356 B'))
    const wide = (l: number) => (l < 20 ? 0.16 : 0.32), out = (l: number) => side(l) + (l < 20 ? -1 : 1) * (0.48 + wide(l) / 2)
    return {
      cells: [layers, stores],
      pins: [[halves[0], () => new Vector3(X[0], BASE, 0.3), 0, 24], [halves[1], () => new Vector3(X[1], BASE, 0.3), 0, 24], ...sizes.map((el, i): [HTMLElement, () => Vector3, number, number] => [el, () => new Vector3(out(STORE[i]), level(STORE[i]), 0.1), i < 3 ? -30 : 0, i < 3 ? 0 : -24])],
      place({ mode, k, c }) {
        const end = mode === 'prompt' ? 19 : 39, at = mode === 'store' ? -1 : k * end
        for (let l = 0; l < 40; l++) {
          const keeps = STORE.includes(l), ran = l <= at + 0.01
          layers.set(l, side(l), level(l), 0, 0.74, 0.062, 0.5, keeps ? c.green : ran ? c.amber : c.muted.clone().lerp(c.bg, 0.5))
        }
        STORE.forEach((l, i) => stores.set(i, out(l), level(l), 0, wide(l), 0.16, 0.2, c.green))
        token.visible = mode !== 'store'
        const l = Math.max(0, at), cross = l > 19 && l < 20 ? l - 19 : 0
        token.position.set(cross ? X[0] + (X[1] - X[0]) * cross : side(Math.floor(l)), cross ? level(19) + (level(20) - level(19)) * cross : BASE + (l % 20) * GAP, 0.36)
        token.material.color.copy(c.amber)
        halves.forEach((h) => paint(h, c.muted)); sizes.forEach((s) => paint(s, c.green))
      },
    }
  },
})
