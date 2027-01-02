import { DOCS, fused, KS, LISTS, part } from './rag_data'
import { stepper } from './v4kit'

const LOW = -0.62, LX = [-1.18, -0.72], H = 0.9, BX = (i: number) => -0.14 + i * 0.3, SHOWN = 5

/** Two ranked lists on the left. On the right each document gets a tower of what both lists give it. */
export const createRrfScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.24, pitch: 0.24, pitchRange: [-0.1, 1.3], fit: [1.56, 1.1] },
  cells: [[10, 0.12], [DOCS.length * 2, 0.06]],
  names: ['is-focus', 'is-focus', '', '', '', '', ''],
  modes: { k0: [1, 1.2, 1.2], k10: [1, 1.2, 1.2], k60: [1, 1.2, 1.2] },
  first: 'k60',
  speed: 5,
  place({ c, cells, mode, step, dim, name }) {
    const k = KS[mode], order = fused(k), max = order[0].s, hue = (d: string) => (d === 'A' ? c.pink : d === 'B' ? c.green : dim(c.muted, 0.3))
    LISTS.forEach((list, l) => list.forEach((d, r) => cells[0].set(l * 5 + r, LX[l], LOW + 0.98 - r * 0.22, 0, 0.36, 0.17, 0.2, hue(d))))
    DOCS.forEach((d, j) => {
      const place = order.findIndex((o) => o.d === d), x = BX(place)
      let y = LOW
      ;[0, 1].forEach((l) => {
        const h = (part(k, l, d) / max) * H, i = j * 2 + l
        if (step <= l || !h || place >= SHOWN) { cells[1].hide(i); return }
        cells[1].set(i, x, y + h / 2, 0, 0.22, h, 0.24, l ? dim(hue(d), 0.35) : hue(d))
        y += h
      })
    })
    name(0, 'words', c.text, LX[0], LOW + 1.1, 0, -10, -22)
    name(1, 'meaning', c.text, LX[1], LOW + 1.1, 0, 22, -22)
    order.slice(0, SHOWN).forEach((o, i) => { if (step > 1 || (step === 1 && part(k, 0, o.d))) name(2 + i, o.d, c.text, BX(i), LOW, 0.12, 0, 16) })
  },
}))
