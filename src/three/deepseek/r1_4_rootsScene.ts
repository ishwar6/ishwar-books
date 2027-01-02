import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player, type Pin } from './v32_kit'
import { ROOTS, same, SIDES } from './r1_4'

const UNIT = 0.25, ZERO = -0.3, GAP = 0.92, HALF = 0.2
const X = (i: number, side: number) => (i - 1.5) * GAP + (side ? HALF : -HALF), ORDER = ['e0', 'e1', 'e2']
const text = (v: number, digits = 2) => `${v < 0 ? '\u2212' : ''}${Number(Math.abs(v).toFixed(digits))}`

/** Two posts for each candidate, one for each side of the equation. Squaring folds the posts below zero upwards, and false pairs become equal. */
export const createRootsScene = player({
  stage: { fov: 30, distance: 5.8, yaw: 0.22, pitch: 0.2, pitchRange: [-0.1, 1.1], fit: [2.25, 1.35] },
  first: 'e2', speed: 4, waits: (m) => ORDER.slice(0, ORDER.indexOf(m) + 1).map(() => 1.7),
  build({ root }) {
    const posts = new Cells(root, 9, 0.05), tops = ROOTS.flatMap(() => [tag(''), tag('')]), names = ROOTS.map((x) => tag(`x = ${text(x, 1)}`, 'is-focus'))
    let v: number[] = []
    return {
      cells: [posts],
      pins: [
        ...tops.map((el, n) => [el, () => new Vector3(X(n >> 1, n & 1), ZERO + (v[n] ?? 0) * UNIT - ((v[n] ?? 0) < 0 ? 0.27 : 0), 0.1), 0, -14] as Pin),
        ...names.map((el, i) => [el, () => new Vector3((i - 1.5) * GAP, ZERO - 2.3 * UNIT - 0.34, 0.1), 0, 14] as Pin),
      ],
      place({ mode, step, c }) {
        const level = ORDER[Math.min(step, ORDER.indexOf(mode))]
        v = ROOTS.flatMap((x) => SIDES[level](x))
        posts.set(8, 0, ZERO, 0, GAP * 4, 0.014, 0.5, c.muted)
        ROOTS.forEach((x, i) => {
          const hue = same(SIDES[level](x)) ? c.green : c.pink
          for (const side of [0, 1]) {
            const value = v[i * 2 + side], h = Math.max(0.02, Math.abs(value) * UNIT)
            posts.set(i * 2 + side, X(i, side), ZERO + (Math.sign(value) * h) / 2, 0, 0.27, h, 0.27, side ? hue : hue.clone().lerp(c.bg, 0.3))
            tops[i * 2 + side].textContent = text(value)
            paint(tops[i * 2 + side], c.text)
          }
          paint(names[i], hue)
        })
      },
    }
  },
})
