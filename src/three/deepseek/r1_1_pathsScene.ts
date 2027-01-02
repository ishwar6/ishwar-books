import { SphereGeometry, Vector3 } from 'three'
import { ease } from '../stage'
import { paint, tag, Trail } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player, see } from './v32_kit'
import { right } from './r1_1'

const N = 5, GAP = 0.56, TOP = 1.02, DROP = 0.21, FLOOR = -0.9, TALL = 2.1
const X = (r: number, level: number) => (r - level / 2) * GAP

/** Five samples as five levels. All 32 orders fall at once; the volume of a ball is the chance of its order. */
export const createPathsScene = player({
  stage: { fov: 30, distance: 5.6, yaw: 0.3, pitch: 0.14, pitchRange: [-0.1, 1.1], fit: [1.75, 1.3] },
  first: 'p0.6', live: true, speed: 10, waits: () => [4.2, 0.9],
  build({ root }) {
    const pegs = new Cells(root, 15), balls = new Cells(root, 32), bars = new Cells(root, N + 1, 0.06)
    for (const c of [pegs, balls]) { c.mesh.geometry.dispose(); c.mesh.geometry = new SphereGeometry(0.5, 18, 12) }
    // one line for each step down: its thickness is the chance that passes through it
    const flows = [0.6, 0.4].map((q) => Array.from({ length: 30 }, (_, i) => {
      const level = Math.floor((Math.sqrt(1 + 4 * i) - 1) / 2), at = i - level * (level + 1), r = at >> 1, up = at & 1
      let ways = 1
      for (let n = 0; n < r; n++) ways = (ways * (level - n)) / (n + 1)
      const flow = ways * q ** (r + up) * (1 - q) ** (level - r + 1 - up)
      const line = new Trail([new Vector3(X(r, level), TOP - level * DROP - 0.07, 0), new Vector3(X(r + up, level + 1), TOP - (level + 1) * DROP - 0.07, 0)], 0.004 + 0.034 * flow)
      root.add(line.mesh)
      return { line, up }
    }))
    const tops = Array.from({ length: N + 1 }, () => tag('', 'is-focus')), names = Array.from({ length: N + 1 }, (_, j) => tag(String(j)))
    const axis = tag('right answers of 5')
    let p = 0.6, filled = 0
    return {
      cells: [pegs, balls, bars],
      pins: [
        ...tops.map((el, j) => [el, () => new Vector3(X(j, N), FLOOR + right(j, p) * TALL * filled, 0), 0, -16] as [HTMLElement, () => Vector3, number, number]),
        ...names.map((el, j) => [el, () => new Vector3(X(j, N), FLOOR, 0.16), 0, 15] as [HTMLElement, () => Vector3, number, number]),
        [axis, () => new Vector3(0, FLOOR, 0.16), 0, 36],
      ],
      place({ mode, step, k, c }) {
        p = Number(mode.slice(1))
        flows.forEach((set, n) => set.forEach(({ line, up }) => { line.mesh.visible = p === [0.6, 0.4][n]; line.mesh.material.color.copy(up ? c.green : c.pink).lerp(c.bg, 0.25) }))
        const t = step === 0 ? ease(k) * 0.35 + k * 0.65 : 1, way = t * N
        filled = step === 0 ? 0 : step === 1 ? ease(k) : 1
        let n = 0
        for (let level = 0; level < N; level++) for (let r = 0; r <= level; r++) pegs.set(n++, X(r, level), TOP - level * DROP - 0.07, 0, 0.035, 0.035, 0.035, c.muted)
        for (let i = 0; i < 32; i++) {
          const level = Math.min(N - 1, Math.floor(way)), part = Math.min(1, way - level), bits = Array.from({ length: N }, (_, b) => (i >> b) & 1)
          const r = bits.slice(0, level).reduce((a, b) => a + b, 0), all = bits.reduce((a, b) => a + b, 0), x = X(r, level) + (X(r + bits[level], level + 1) - X(r, level)) * part
          const size = Math.cbrt(p ** all * (1 - p) ** (N - all)) * 0.34 * (1 - filled)
          if (size < 0.004) balls.hide(i)
          else balls.set(i, x, TOP - way * DROP + Math.sin(part * Math.PI) * 0.05 - ease(filled) * 0.5, ((i % 8) - 3.5) * 0.055, size, size, size, all > 2 ? c.green : c.pink)
        }
        for (let j = 0; j <= N; j++) {
          const h = Math.max(0.012, right(j, p) * TALL * filled), hue = j > 2 ? c.green : c.pink
          bars.set(j, X(j, N), FLOOR + h / 2, 0, 0.36, h, 0.3, hue)
          tops[j].textContent = filled ? right(j, p).toFixed(2) : ''
          see(tops[j], filled > 0); paint(tops[j], hue); paint(names[j], c.text)
        }
        paint(axis, c.muted)
      },
    }
  },
})
