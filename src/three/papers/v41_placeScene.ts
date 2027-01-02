import { field, ROOM } from './v41data'
import { stepper, waits } from './v4kit'

const NX = 20, NZ = 10, P = 0.132, LOW = -0.66, H = 0.0125

/** 200 machines seen from above. The height is the number of sandboxes. Pink: more than the 40 that fit. */
export const createPlaceScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.4, pitch: 0.46, pitchRange: [0.05, 1.4], fit: [1.72, 1.26] },
  cells: [[NX * NZ, 0.06], [NX * NZ, 0.06]],
  names: ['is-focus', ''],
  modes: { fresh: waits(3, 1.3), old: waits(3, 1.3), refuse: waits(3, 1.3) },
  first: 'fresh',
  tour: 2.2,
  speed: 4,
  place({ c, cells, mode, step, dim, name }) {
    const v = field(mode, step), top = v.indexOf(Math.max(...v)), x = (i: number) => ((i % NX) - (NX - 1) / 2) * P, z = (i: number) => (Math.floor(i / NX) - (NZ - 1) / 2) * P
    v.forEach((n, i) => {
      const low = Math.min(n, ROOM) * H, more = Math.max(0, n - ROOM) * H
      cells[0].set(i, x(i), LOW + low / 2, z(i), P * 0.74, Math.max(0.01, low), P * 0.74, n > ROOM ? c.amber : dim(c.blue, 0.5 - n / 80))
      if (more) cells[1].set(i, x(i), LOW + low + more / 2, z(i), P * 0.74, more, P * 0.74, c.pink); else cells[1].hide(i)
    })
    name(0, `fullest: ${v[top]}`, v[top] > ROOM ? c.pink : c.blue, x(top), LOW + v[top] * H, z(top), 0, -20)
    name(1, '200 machines', c.muted, 0, LOW, z(NX * NZ - 1) + 0.1, 0, 26)
  },
}))
