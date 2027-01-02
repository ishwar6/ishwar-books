import { COS, degrees, LEN } from './rag_data'
import { Rods } from './rods'
import { range } from './sa_data'
import { stepper } from './v4kit'

/** The direction in which the second arrow leans, seen from above. */
const APART = [0.93, 0.37]
const LOW = -0.5, R = 0.74, OX = -0.42, ARC = 24
const tip = (deg: number, r: number, side = 1) => { const a = (deg * Math.PI) / 180; return [OX + Math.sin(a) * r * side * APART[0], LOW + Math.cos(a) * r, Math.sin(a) * r * APART[1]] }

/** Two arrows from one point. The angle between them is the meaning, and the length plays no part in the cosine. */
export const createSphereScene = stepper(() => {
  let rods: Rods
  return {
    camera: { fov: 30, distance: 4, yaw: -0.35, pitch: 0.3, pitchRange: [-0.1, 1.4], fit: [1.5, 1.2] },
    cells: [[3, 0.5]],
    names: ['is-focus', 'is-focus', 'is-focus'],
    modes: { near: [0.9, 1.2], apart: [0.9, 1.2], long: [0.9, 1.2] },
    first: 'near',
    build(root) { rods = new Rods(root, 2 + ARC * 7) },
    place({ c, cells, mode, step, dim, name }) {
      const deg = degrees(COS[mode]), len = LEN[mode] * R, hue = mode === 'apart' ? c.pink : c.green, a = tip(0, R), b = tip(deg, len), base: [number, number, number] = [OX, LOW, 0]
      rods.set(0, base, a, 0.022, c.blue)
      step ? rods.set(1, base, b, 0.022, hue) : rods.hide(1)
      // the dome of all arrows of length 1, as six thin ribs, and the angle as an arc
      range(6).forEach((k) => range(ARC).forEach((i) => {
        const at = (j: number) => { const t = (j / ARC - 0.5) * Math.PI, w = (k / 6) * Math.PI; return [OX + Math.sin(t) * Math.cos(w) * R, LOW + Math.cos(t) * R, Math.sin(t) * Math.sin(w) * R] }
        rods.set(2 + k * ARC + i, at(i), at(i + 1), 0.004, dim(c.muted, 0.5))
      }))
      range(ARC).forEach((i) => (step > 1 ? rods.set(2 + 6 * ARC + i, tip((deg * i) / ARC, R * 0.42), tip((deg * (i + 1)) / ARC, R * 0.42), 0.014, c.amber) : rods.hide(2 + 6 * ARC + i)))
      cells[0].set(0, ...base, 0.07, 0.07, 0.07, c.text)
      cells[0].set(1, a[0], a[1], a[2], 0.1, 0.1, 0.1, c.blue)
      step ? cells[0].set(2, b[0], b[1], b[2], 0.1, 0.1, 0.1, hue) : cells[0].hide(2)
      name(0, '24 days of PTO', c.blue, a[0], a[1], a[2], -20, -22)
      if (step) name(1, mode === 'apart' ? 'robot payload' : 'carry-over days', hue, b[0], b[1], b[2], 0, 26)
      if (step > 1) { const m = tip(deg / 2, R * 0.42); name(2, `${deg.toFixed(0)}°`, c.amber, m[0], m[1], m[2], 22, -14) }
    },
  }
})
