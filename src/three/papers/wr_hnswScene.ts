import { LAYERS, SIZE } from '../hnsw'
import { Rods } from './rods'
import { range } from './sa_data'
import { stepper, waits } from './v4kit'
import { ASK, comparedAt, INDEX, ON, WALK, walkOf } from './wr_data'

const R = 0.98, Y = [-0.66, 0.02, 0.7], LINKS = 220, PATH = 40
const HOME = range(LAYERS).flatMap((l) => INDEX.points.flatMap((_, i) => (INDEX.level[i] >= l ? [[l, i] as const] : [])))

/** Three floors of one index. The walk starts on the top floor, goes down twice, and ends near the question. */
export const createHnswScene = stepper(() => {
  let rods: Rods, path: Rods
  return {
    camera: { fov: 30, distance: 4, yaw: -0.42, pitch: 0.42, pitchRange: [0, 1.45], fit: [1.54, 1.56] },
    cells: [[HOME.length, 0.3], [LAYERS, 0.01], [LAYERS, 0.5]],
    names: ['is-focus', 'is-focus', 'is-focus', 'is-focus'],
    modes: { near: waits(WALK.near.steps.length + 1, 0.8), far: waits(WALK.far.steps.length + 1, 0.8), all: waits(10, 0.35) },
    first: 'near',
    build(root) { rods = new Rods(root, LINKS); path = new Rods(root, PATH) },
    place({ c, cells, mode, step, dim, name }) {
      const all = mode === 'all', { steps } = walkOf(mode), walk = steps.slice(0, all ? 0 : step), q = ASK[mode], at = (l: number, i: number) => [INDEX.points[i][0] * R, Y[l], INDEX.points[i][1] * R]
      const now = all ? 0 : step ? walk[walk.length - 1].layer : LAYERS - 1, done = !all && step > steps.length, hue = [c.green, c.blue, c.violet]
      const looked = new Set(walk.flatMap((s) => s.looked.map((i) => s.layer * SIZE + i)))
      HOME.forEach(([l, i], k) => {
        const seen = all ? l === 0 && i < (step * SIZE) / 10 : looked.has(l * SIZE + i), hit = (done || (all && step === 10)) && l === 0 && walkOf(mode).found[0] === i
        const s = hit ? 0.1 : seen ? 0.05 : l ? 0.034 : 0.022, [x, y, z] = at(l, i)
        cells[0].set(k, x, y, z, s, s, s, hit ? c.amber : seen ? (all ? c.pink : hue[l]) : dim(hue[l], all && l ? 0.85 : 0.6))
      })
      range(LAYERS).forEach((l) => {
        cells[1].set(l, 0, Y[l] - 0.03, 0, 2.06, 0.008, 2.06, dim(hue[l], l === now ? 0.72 : 0.86))
        l === now ? cells[2].set(l, q[0] * R, Y[l] + 0.05, q[1] * R, 0.085, 0.085, 0.085, c.pink) : cells[2].hide(l)
        name(l, `layer ${l}: ${ON[l]}`, l === now ? hue[l] : c.muted, -1.03, Y[l], 1.03, 30, 14)
      })
      let n = 0, p = 0
      const hop = (a: number[], b: number[]) => { if (p < PATH) path.set(p++, a, b, 0.014, c.amber) }
      walk.forEach((s, k) => {
        s.looked.forEach((i) => { if (n < LINKS && s.from !== i) rods.set(n++, at(s.layer, s.from), at(s.layer, i), 0.004, dim(hue[s.layer], 0.3)) })
        if (s.layer && s.next !== s.from) hop(at(s.layer, s.from), at(s.layer, s.next))
        if (s.layer && walk[k + 1] && walk[k + 1].layer < s.layer) hop(at(s.layer, s.next), at(s.layer - 1, s.next))
      })
      while (n < LINKS) rods.hide(n++)
      while (p < PATH) path.hide(p++)
      const count = all ? step * (SIZE / 10) : comparedAt(mode, step)
      name(3, `${count} compared`, all ? c.pink : c.amber, 0.3, Y[2], -1.03, 0, -24)
    },
  }
})
