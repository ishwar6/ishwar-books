import { ANSWERED, ASKED, CALLS, CUT, range, SECONDS, TOOL } from './sa_data'
import { stepper, waits } from './v4kit'

const N = SECONDS * CUT, TALK = 1.08, INNER = 0.66, LOW = -0.12, HALF = 0.5
const at = (s: number, r: number): [number, number] => { const a = Math.PI * 1.02 - (s / SECONDS) * Math.PI * 1.9; return [Math.sin(-a) * r, -Math.cos(a) * r * -1] }
const inside = (t: number, [a, b]: number[]) => t > a && t < b

/** Seven seconds as a round track. The outer ring is the conversation, and the inner ring is the tool. */
export const createDuplexScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: 0, pitch: 0.95, pitchRange: [0.3, 1.45], fit: [1.36, 1.18] },
  cells: [[N, 0.2], [N, 0.2], [1, 0.5]],
  names: ['is-focus', 'is-focus', ''],
  modes: { run: waits(SECONDS / HALF, 0.5), start: waits(SECONDS / HALF, 0.5) },
  first: 'run',
  speed: 8,
  place({ c, cells, mode, step, dim, name }) {
    const now = step * HALF, calls = CALLS[mode], blocked = mode === 'run'
    range(N).forEach((i) => {
      const t = (i + 0.5) / CUT, [x, z] = at(t, TALK), [u, v] = at(t, INNER), gone = t < now, call = calls.findIndex((k) => inside(t, k)), tool = inside(t, TOOL)
      const h = call >= 0 && gone ? 0.34 : 0.05
      cells[0].set(i, x, LOW + h / 2, z, 0.07, h, 0.07, !gone ? dim(c.muted, 0.68) : call >= 0 ? c.blue : tool && blocked ? c.pink : dim(c.green, 0.2))
      cells[1].set(i, u, LOW + 0.03, v, 0.045, gone && tool ? 0.12 : 0.03, 0.045, gone && tool ? c.amber : dim(c.muted, 0.68))
    })
    if (now >= ASKED) {
      const end = ANSWERED[mode], t = Math.min(now, end), [x, z] = at(t, TALK), done = now >= end
      cells[2].set(0, x, LOW + 0.5, z, 0.16, 0.16, 0.16, done ? c.green : c.pink)
      name(0, `message 2 ${done ? 'answered' : 'waits'}`, done ? c.green : c.pink, x, LOW + 0.5, z, 0, -38)
    } else cells[2].hide(0)
    name(1, `${now.toFixed(1)} s`, c.text, 0, LOW, 0)
    name(2, 'the tests', c.amber, 0, LOW, 0, 0, 30)
  },
}))
