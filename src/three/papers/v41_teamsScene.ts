import { EVENTS, schedule } from './v41data'
import { stepper } from './v4kit'

const LOW = -0.4, U = 0.094, X0 = -1.2, H = 0.13, ROW: Record<string, number> = { plan: 0, parser: -0.56, reports: 0, tests: 0.56, review: 0 }

/** Five events along a time line. The chain that decides is amber, and a gate stands where the job ends. */
export const createTeamsScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.26, pitch: 0.86, pitchRange: [0.1, 1.45], fit: [1.54, 1.04] },
  cells: [[EVENTS.length, 0.08], [1, 0.02], [3, 0.1]],
  names: ['', '', '', '', '', 'is-focus'],
  modes: { none: [], parser: [], reports: [] },
  first: 'none',
  tour: 2.8,
  speed: 5,
  place({ c, cells, mode, dim, name }) {
    const { rows, way, total } = schedule(mode), x = (m: number) => X0 + m * U
    rows.forEach((e, i) => {
      const on = way.includes(e.name), hue = on ? c.amber : c.blue
      cells[0].set(i, x(e.from + e.min / 2), LOW + H / 2, ROW[e.name], e.min * U - 0.02, H, 0.3, hue)
      name(i, e.name === 'plan' ? 'plan' : `${e.name} ${e.min}`, hue, x(e.from + e.min / 2), LOW + H, ROW[e.name] - 0.15, 0, -11)
    })
    cells[1].set(0, 0, LOW - 0.02, 0, 2.66, 0.02, 1.5, dim(c.muted, 0.72))
    const hue = c.pink, g = x(total) + 0.03
    cells[2].set(0, g, LOW + 0.3, -0.7, 0.04, 0.6, 0.04, hue); cells[2].set(1, g, LOW + 0.3, 0.7, 0.04, 0.6, 0.04, hue); cells[2].set(2, g, LOW + 0.6, 0, 0.04, 0.04, 1.44, hue)
    name(5, `end: ${total.toFixed(1)} min`, hue, g, LOW + 0.6, -0.7, -10, -22)
  },
}))
