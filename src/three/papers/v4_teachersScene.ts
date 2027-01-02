import { orderOf, SUBJECTS, subjectOf } from './v4data'
import { stepper, waits } from './v4kit'

const N = 12, P = 0.18, LOW = -0.34, DESK = [0, 0.12], X = (i: number) => (i - (N - 1) / 2) * P

/** Twelve pages of the student go to the desk one by one. The teacher of the subject must stand there, and only one fits. */
export const createTeachersScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.18, pitch: 0.52, pitchRange: [0.05, 1.4], fit: [1.5, 1.14] },
  cells: [[N, 0.08], [3, 0.1], [1, 0.05]],
  names: ['is-focus', 'is-focus', 'is-focus', '', ''],
  modes: { mixed: waits(N * 2, 0.42), sorted: waits(N * 2, 0.42) },
  first: 'mixed',
  tour: 2,
  place({ c, cells, mode, step, dim, name }) {
    const hue = [c.amber, c.blue, c.green], order = orderOf(mode), now = Math.floor(step / 2), here = step % 2 === 1
    const active = step ? order[Math.min(N - 1, here ? now : now - 1)] : -1, teacher = active < 0 ? -1 : subjectOf(active)
    order.forEach((page, i) => {
      const k = hue[subjectOf(page)], desk = here && i === now, done = i < now
      cells[0].set(page, desk ? DESK[0] : X(i), LOW + (desk ? 0.09 : done ? 0.1 : 0.012), desk ? DESK[1] + 0.14 : 0.8, 0.15, desk || !done ? 0.022 : 0.2, 0.2, done || desk ? k : dim(k, 0.45))
    })
    SUBJECTS.forEach((s, t) => {
      const on = t === teacher, x = (t - 1) * 0.86, y = on ? LOW + 0.22 : LOW + 0.19, z = on ? DESK[1] - 0.16 : -0.82
      cells[1].set(t, on ? 0 : x, y, z, 0.28, 0.38, 0.24, on ? hue[t] : dim(hue[t], 0.4))
      name(t, s, hue[t], on ? 0 : x, y + 0.19, z, 0, -22)
    })
    cells[2].set(0, DESK[0], LOW - 0.01, DESK[1], 0.72, 0.03, 0.66, dim(c.muted, 0.55))
    name(3, 'GPU', c.text, DESK[0] + 0.36, LOW, DESK[1], 24, 0)
    name(4, 'pages of the student', c.text, 0, LOW, 0.9, 0, 24)
  },
}))
