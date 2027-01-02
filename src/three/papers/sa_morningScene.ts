import { MINUTES, range, ROOMS, task, TASKS, TICK } from './sa_data'
import { stepper, waits } from './v4kit'

const LOW = -0.42, S = 0.13, DX = 0.16, BENCH = 0.3, ZROOM = [0, -0.52, 0.52]

/** The same 20 tasks: one pair of hands with a line in front of it, or a desk that sends each task to a room. */
export const createMorningScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.3, pitch: 0.55, pitchRange: [0.1, 1.4], fit: [1.72, 1.16] },
  cells: [[TASKS, 0.12], [ROOMS, 0.05], [1, 0.5], [1, 0.05]],
  names: ['is-focus', 'is-focus', 'is-focus', 'is-focus'],
  modes: { one: waits(MINUTES / TICK, 0.34), two: waits(MINUTES / TICK, 0.34) },
  first: 'one',
  speed: 7,
  place({ c, cells, mode, step, dim, name }) {
    const two = mode === 'two', minute = step * TICK, all = range(TASKS).map((i) => task(mode, i, minute)), line = all.map((t, i) => (t.at === 'line' ? i : -1)).filter((i) => i >= 0)
    all.forEach((t, i) => {
      if (t.at === 'later') { cells[0].hide(i); return }
      if (t.at === 'line') { const k = line.indexOf(i); cells[0].set(i, BENCH - 0.42 - (k % 7) * DX, LOW + S / 2, Math.floor(k / 7) * DX, S, S, S, c.pink); return }
      if (t.at === 'work') { cells[0].set(i, BENCH, LOW + 0.05 + S / 2, ZROOM[t.room], S + 0.03, S + 0.03, S + 0.03, c.amber); return }
      cells[0].set(i, 1.0 + (i % 4) * DX, LOW + S / 2, (Math.floor(i / 4) - 2) * DX, S, S, S, c.green)
    })
    range(ROOMS).forEach((r) => (two || !r ? cells[1].set(r, BENCH, LOW, ZROOM[r], 0.36, 0.05, 0.4, dim(c.muted, 0.4)) : cells[1].hide(r)))
    two ? cells[2].set(0, -0.42, LOW + 0.13, 0, 0.24, 0.24, 0.24, c.blue) : cells[2].hide(0)
    cells[3].set(0, 1.0 + 1.5 * DX, LOW - 0.02, 0, 0.72, 0.03, 0.88, dim(c.muted, 0.55))
    const done = all.filter((t) => t.at === 'done').length
    if (two) { name(0, 'Router', c.blue, -0.42, LOW + 0.26, 0, 0, -20); name(1, 'Workers', c.amber, BENCH, LOW + 0.2, -0.52, 0, -24) }
    else name(1, 'one session', c.amber, BENCH, LOW + 0.25, 0, 0, -26)
    if (line.length) name(2, `${line.length} in line`, c.pink, BENCH - 0.42 - (Math.min(line.length, 7) - 1) * DX * 0.5, LOW, 0.16, 0, 30)
    name(3, `${done} done`, c.green, 1.0 + 1.5 * DX, LOW + 0.1, -0.5, 0, -24)
  },
}))
