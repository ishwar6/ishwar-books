import { Vector3 } from 'three'
import { ball, paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player } from './v32_kit'

const SPOT = [0, 1, 2, 3, 4].map((i) => new Vector3(-1.3 + i * 0.65, -0.62 + i * 0.24, 0)), NAME = ['goal', '1', '2', '3', 'proved']
/** A proof as stones from the goal to the far side. The checker walks over them. */
export const createStonesScene = player({
  stage: { fov: 30, distance: 5.4, yaw: -0.34, pitch: 0.4, pitchRange: [0.05, 1.3], fit: [1.7, 1.1] },
  first: 'right', speed: 6, waits: (m) => (m === 'wrong' ? [0.8, 1.1] : [0.8, 0.9, 0.9, 0.9, 0.8]),
  build({ root }) {
    let sunk = 0
    const stones = new Cells(root, 5, 0.08), walker = ball(0.1), goal = new Vector3(), names = NAME.map((t) => tag(t, 'is-focus'))
    root.add(walker)
    return {
      cells: [stones], pins: names.map((el, i) => [el, () => SPOT[i].clone().setZ(0.25).setY(SPOT[i].y - (i === 1 ? sunk : 0)), 0, 26] as [HTMLElement, () => Vector3, number, number]),
      place({ mode, step, c }) {
        const fell = mode === 'wrong' && step > 1, done = mode === 'right' && step > 3
        sunk = fell ? 0.25 : 0
        SPOT.forEach((v, i) => {
          const hole = mode === 'hole' && i === 1, bad = mode === 'wrong' && i === 1, passed = step >= i && i > 0 && i < 4 && !(mode === 'wrong' && i > 1)
          const hue = i === 0 ? c.blue : i === 4 ? (done ? c.green : c.muted) : !passed ? c.muted.clone().lerp(c.bg, 0.4) : bad ? c.pink : hole ? c.amber : c.green
          stones.set(i, v.x, v.y - (bad && fell ? 0.25 : 0), v.z, 0.5, hole ? 0.025 : 0.12, 0.5, hue); paint(names[i], i === 4 && !done ? c.muted : hue)
        })
        const last = mode === 'right' ? 4 : mode === 'hole' ? 3 : 1, at = SPOT[Math.min(step, last)]
        goal.set(at.x, at.y + 0.17 - (fell ? 0.25 : 0), 0)
        walker.material.color.copy(c.amber)
      },
      glide(a) { const busy = walker.position.distanceTo(goal) > 0.002; walker.position.lerp(goal, a); return busy },
    }
  },
})
