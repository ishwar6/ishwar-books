import { EDGES, NODES, ROUTES } from './rag_data'
import { Rods } from './rods'
import { stepper, waits } from './v4kit'

const Y = -0.2, IDS = Object.keys(NODES), TEXT: Record<string, string> = { you: 'you', agent: 'agent', search: 'search', grade: 'grade', rewrite: 'rewrite', answer: 'answer' }

/** A question as a ball on a board of six stations. Bad chunks send it around a second time. */
export const createLoopScene = stepper(() => {
  let rods: Rods
  return {
    camera: { fov: 30, distance: 4, yaw: -0.2, pitch: 0.66, pitchRange: [0.1, 1.45], fit: [1.66, 1.08] },
    cells: [[IDS.length, 0.1], [1, 0.5]],
    names: IDS.map(() => 'is-focus'),
    modes: Object.fromEntries(Object.entries(ROUTES).map(([m, r]) => [m, waits(r.length - 1, 1.05)])),
    first: 'bad',
    speed: 5,
    build(root) { rods = new Rods(root, EDGES.length) },
    place({ c, cells, mode, step, dim, name }) {
      const way = ROUTES[mode].slice(0, step + 1), here = way[step]
      EDGES.forEach(([a, b], i) => {
        const used = way.some((n, k) => k && ((way[k - 1] === a && n === b) || (way[k - 1] === b && n === a)))
        rods.set(i, [NODES[a][0], Y, NODES[a][2]], [NODES[b][0], Y, NODES[b][2]], used ? 0.022 : 0.01, used ? c.amber : dim(c.muted, 0.45))
      })
      IDS.forEach((id, i) => {
        const [x, , z] = NODES[id], hue = id === 'search' ? c.blue : id === 'you' ? c.text : id === 'answer' ? c.green : c.violet, on = id === here
        cells[0].set(i, x, Y, z, 0.34, on ? 0.16 : 0.1, 0.3, on ? hue : dim(hue, 0.5))
        name(i, TEXT[id], on ? hue : c.muted, x, Y, z + 0.15, id === 'grade' ? -14 : id === 'answer' ? 3 : 0, 26)
      })
      const [x, , z] = NODES[here]
      cells[1].set(0, x, Y + 0.24, z, 0.19, 0.19, 0.19, c.amber)
    },
  }
})
