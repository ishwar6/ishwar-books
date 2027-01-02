import { Rods } from './rods'
import { stepper } from './v4kit'

type P = [number, number, number]
const LOW = -0.4, Y = LOW + 0.2, AGENT: P = [-1.12, Y, 0], DOOR: P = [0.02, Y, -0.2], GIT: P = [1.14, Y, -0.8], OTHER: P = [1.14, Y, 0.02], CHAT: P = [-0.5, Y, 0.82]

/** A ticket travels from the agent to the guard at the door. Only for the right address does the guard swap it for the key. */
export const createKeyScene = stepper(() => {
  let rods: Rods
  return {
    camera: { fov: 30, distance: 4, yaw: -0.22, pitch: 0.5, pitchRange: [0.1, 1.4], fit: [1.74, 1.2] },
    cells: [[4, 0.1], [3, 0.06], [1, 0.1], [1, 0.1]],
    names: ['is-focus', 'is-focus', 'is-focus', 'is-focus', 'is-focus', 'is-focus'],
    modes: { right: [1, 1.5, 1.4], wrong: [1, 1.5, 1.4], paste: [1, 1.5] },
    first: 'right',
    speed: 4,
    build(root) { rods = new Rods(root, 4) },
    place({ c, cells, mode, step, dim, name }) {
      const path = mode === 'right' ? 1 : mode === 'wrong' ? 2 : 3, dark = dim(c.muted, 0.45)
      ;([[AGENT, DOOR], [DOOR, GIT], [DOOR, OTHER], [AGENT, CHAT]] as [P, P][]).forEach(([a, b], i) => {
        const on = i === path ? step > 1 - +(i === 3) && !(i === 2) : i === 0 && path !== 3 && step > 0
        rods.set(i, [a[0], LOW, a[2]], [b[0], LOW, b[2]], on ? 0.02 : 0.01, on ? c.amber : dark)
      })
      cells[0].set(0, ...AGENT, 0.36, 0.4, 0.36, c.blue)
      cells[0].set(1, ...GIT, 0.34, 0.4, 0.34, mode === 'right' && step >= 3 ? c.green : dim(c.green, 0.5))
      cells[0].set(2, ...OTHER, 0.34, 0.4, 0.34, dim(c.pink, 0.5))
      cells[0].set(3, CHAT[0], LOW + 0.03, CHAT[2], 0.6, 0.06, 0.36, dim(c.violet, 0.3))
      // the door: two posts and a beam. The vault with the real key stands beside it
      const shut = mode === 'wrong' && step >= 3, k = shut ? c.pink : c.text
      cells[1].set(0, DOOR[0], LOW + 0.36, DOOR[2] - 0.3, 0.07, 0.72, 0.07, k)
      cells[1].set(1, DOOR[0], LOW + 0.36, DOOR[2] + 0.3, 0.07, 0.72, 0.07, k)
      cells[1].set(2, DOOR[0], shut ? LOW + 0.3 : LOW + 0.72, DOOR[2], 0.07, 0.07, 0.66, k)
      const swapped = mode === 'right' && step >= 2, at: P = !step ? AGENT : mode === 'paste' ? CHAT : mode === 'right' && step >= 3 ? GIT : step === 1 ? [DOOR[0] - 0.3, Y, DOOR[2]] : mode === 'right' ? [DOOR[0] + 0.3, Y, DOOR[2] - 0.1] : [DOOR[0] - 0.3, Y, DOOR[2]]
      cells[2].set(0, at[0], (mode === 'paste' && step ? LOW + 0.14 : !step || step >= 3 && mode === 'right' ? Y + 0.3 : Y), at[2], 0.2, 0.13, 0.05, swapped ? c.green : c.amber)
      swapped ? cells[3].hide(0) : cells[3].set(0, DOOR[0], LOW + 0.93, DOOR[2], 0.2, 0.13, 0.05, c.green)
      name(0, 'agent', c.blue, AGENT[0], LOW, 0.18, 0, 24)
      name(1, mode === 'right' && step >= 3 ? 'gets the key' : 'git.example', c.green, GIT[0], LOW + 0.4, GIT[2], mode === 'right' && step >= 3 ? -8 : 0, mode === 'right' && step >= 3 ? -58 : -24)
      name(2, mode === 'wrong' && step >= 3 ? 'other.example: nothing' : 'other.example', c.pink, OTHER[0], LOW, OTHER[2] + 0.18, -8, 22)
      name(3, 'public chat', c.violet, CHAT[0], LOW, CHAT[2] + 0.18, 0, 18)
      name(4, shut ? 'guard: refused' : 'guard', shut ? c.pink : c.text, DOOR[0], LOW + (swapped ? 0.76 : 1), DOOR[2], 0, -20)
      if (!swapped) name(5, 'stand-in', c.amber, at[0], (mode === 'paste' && step ? LOW + 0.14 : !step ? Y + 0.3 : Y), at[2], mode === 'paste' && step ? 62 : 0, mode === 'paste' && step ? 0 : -22)
    },
  }
})
