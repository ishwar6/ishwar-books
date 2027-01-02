import { ITEMS, QUEUE, TEAM } from './rag_data'
import { range } from './sa_data'
import { stepper, waits } from './v4kit'

const LOW = -0.4, S = 0.14, WX = -0.06, WZ = (w: number) => (w - (TEAM - 1) / 2) * 0.38

/** Documents wait, a worker borrows one, and it goes to the shelf. What a dead worker held comes back to the line. */
export const createLeaseScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.3, pitch: 0.58, pitchRange: [0.1, 1.4], fit: [1.58, 1.16] },
  cells: [[ITEMS, 0.12], [TEAM, 0.5], [TEAM, 0.05], [2, 0.03]],
  names: ['is-focus', 'is-focus', 'is-focus', 'is-focus'],
  modes: Object.fromEntries(Object.entries(QUEUE).map(([m, q]) => [m, waits(q.frames.length - 1, 1)])),
  first: 'crash',
  speed: 5,
  place({ c, cells, mode, step, dim, name }) {
    const now = QUEUE[mode].frames[step], down = mode === 'crash' && step > 1
    now.forEach((p, i) => {
      const bad = mode === 'poison' && i === 1, hue = p.at === 'done' ? c.green : p.at === 'lost' || bad ? c.pink : p.at === 'work' ? c.amber : c.blue
      const at: [number, number, number] = p.at === 'queue' ? [-0.62 - Math.floor(p.n / 3) * 0.2, LOW + S / 2, ((p.n % 3) - 1) * 0.2] : p.at === 'work' || p.at === 'lost' ? [WX, LOW + 0.03 + S / 2, WZ(p.n)] : p.at === 'done' ? [0.86 + (p.n % 3) * 0.2, LOW + S / 2, -0.52 + Math.floor(p.n / 3) * 0.2] : [0.96, LOW + S / 2, 0.66]
      cells[0].set(i, ...at, S, S, S, hue)
    })
    range(TEAM).forEach((w) => {
      const dead = down && w === 1
      cells[1].set(w, WX + 0.3, LOW + (dead ? 0.05 : 0.12), WZ(w), 0.17, dead ? 0.08 : 0.17, 0.17, dead ? dim(c.pink, 0.3) : c.violet)
      cells[2].set(w, WX, LOW, WZ(w), 0.24, 0.04, 0.24, dim(c.muted, 0.5))
    })
    cells[3].set(0, 1.06, LOW - 0.02, -0.22, 0.66, 0.03, 0.86, dim(c.green, 0.7))
    mode === 'poison' ? cells[3].set(1, 0.96, LOW - 0.02, 0.66, 0.3, 0.03, 0.3, dim(c.pink, 0.6)) : cells[3].hide(1)
    name(0, 'queue', c.blue, -0.9, LOW, 0.34, 0, 20)
    name(1, `${now.filter((p) => p.at === 'done').length} done`, c.green, 1.06, LOW + 0.14, -0.66, 0, -20)
    if (down) name(2, 'worker 2 is dead', c.pink, WX + 0.1, LOW + 0.3, WZ(0), -10, -28)
    if (mode === 'poison') name(3, 'dead letters', c.pink, 0.96, LOW, 0.82, -64, 14)
  },
}))
