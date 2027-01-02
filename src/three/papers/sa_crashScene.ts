import { climb, crashSteps, KILL, range, STAIRS } from './sa_data'
import { stepper, waits } from './v4kit'

const LOW = -0.78, DX = 0.25, DY = 0.1, X = (i: number) => (i - 5.5) * DX, TOP = (i: number) => LOW + 0.06 + i * DY, SHELF = 0.62

/** A ball climbs ten stairs and is killed on the sixth. What is written on the shelf stays. What the ball carries is lost. */
export const createCrashScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.3, pitch: 0.24, pitchRange: [-0.1, 1.2], fit: [1.66, 1.3] },
  cells: [[STAIRS, 0.04], [2, 0.5], [STAIRS, 0.08], [1, 0.05]],
  names: ['is-focus', 'is-focus', ''],
  modes: { memory: waits(crashSteps('memory'), 0.5), database: waits(crashSteps('database'), 0.62) },
  first: 'memory',
  speed: 8,
  place({ c, cells, mode, step, dim, name }) {
    const s = climb(mode, step), base = mode === 'database', high = base || !s.dead ? (s.worker === 2 || !s.dead ? s.stair : KILL) : 0
    range(STAIRS).forEach((i) => {
      const h = 0.06 + (i + 1) * DY, done = i < high
      cells[0].set(i, X(i + 1), LOW + h / 2, 0, DX * 0.94, h, 0.5, done ? dim(c.blue, 0.25) : dim(c.muted, 0.6))
      // a note for each finished step: on the shelf, or carried by the ball
      if (i >= high) { cells[2].hide(i); return }
      if (base) cells[2].set(i, X(i + 1), SHELF + 0.09, -0.5, 0.15, 0.17, 0.04, c.green)
      else cells[2].set(i, X(s.stair), TOP(s.stair) + 0.3 + i * 0.035, 0, 0.15, 0.022, 0.13, c.green)
    })
    const stair = X(s.stair), y = TOP(s.stair) + 0.1
    if (s.worker === 1) cells[1].set(0, stair, s.dead ? LOW + 0.1 : y, s.dead ? 0.62 : 0, 0.2, 0.2, 0.2, s.dead ? c.pink : c.amber)
    else { cells[1].hide(0); cells[1].set(1, stair, y, 0, 0.2, 0.2, 0.2, c.violet) }
    if (s.worker === 1) cells[1].hide(1)
    base ? cells[3].set(0, 0, SHELF, -0.5, STAIRS * DX, 0.03, 0.14, dim(c.text, 0.45)) : cells[3].hide(0)
    if (s.dead) name(0, 'worker 1: killed', c.pink, stair, LOW + 0.1, 0.62, 0, 24)
    else name(0, s.stair ? `worker ${s.worker}: step ${s.stair}` : 'worker 1', s.worker === 1 ? c.amber : c.violet, stair, LOW, 0.26, s.stair > 8 ? -60 : 0, 22)
    if (base) name(1, 'database', c.green, X(1) + 0.1, SHELF + 0.2, -0.5, 10, -20)
    else if (high) name(1, `notes in memory: ${high}`, c.green, stair, TOP(s.stair) + 0.3 + high * 0.035, 0, 0, -20)
  },
}))
