import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { hit, MIX, mixed } from './v32'
import { player, see } from './v32_kit'

const S = 0.17, FLOOR = -0.6, UP = 0.95, GX = [-0.95, 0.95]
const X = (side: number, i: number) => GX[side] + ((i % 10) - 4.5) * S * 0.98, Z = (i: number) => (Math.floor(i / 10) - 2) * S * 1.5

/** Two sets of 50 tasks with the same score at one try. The height of a tower is the chance that at least one try passes. */
export const createTasksScene = player({
  stage: { fov: 30, distance: 5.6, yaw: -0.16, pitch: 0.42, pitchRange: [0, 1.3], fit: [2.06, 1.12] },
  first: 'k1', speed: 5, waits: () => [0.8],
  build({ root }) {
    const towers = new Cells(root, 100, 0.06), frames = new Cells(root, 2, 0.02), same = tag('', 'is-focus'), mix = tag('', 'is-focus'), a = tag('50 equal tasks'), b = tag('35 easy, 15 hard')
    return {
      cells: [towers, frames],
      pins: [[same, () => new Vector3(GX[0], FLOOR + UP, -0.5), 0, -24], [mix, () => new Vector3(GX[1], FLOOR + UP, -0.5), 0, -24], [a, () => new Vector3(GX[0], FLOOR, 0.6), 0, 18], [b, () => new Vector3(GX[1], FLOOR, 0.6), 0, 18]],
      place({ mode, c }) {
        const k = Number(mode.slice(1))
        for (let i = 0; i < 50; i++) {
          const hard = i % 10 > 6, h = [hit(MIX.same, k), hit(hard ? MIX.pHard : MIX.pEasy, k)]
          h.forEach((v, side) => towers.set(side * 50 + i, X(side, i), FLOOR + (v * UP) / 2, Z(i), S * 0.72, v * UP, S * 0.72, side ? (hard ? c.pink : c.green) : c.blue))
        }
        GX.forEach((x, i) => frames.set(i, x, FLOOR - 0.015, 0, S * 10.4, 0.02, S * 8, c.muted.clone().lerp(c.bg, 0.55)))
        same.textContent = `average ${(100 * hit(MIX.same, k)).toFixed(0)}%`
        mix.textContent = `average ${(100 * mixed(k)).toFixed(0)}%`
        paint(same, c.blue); paint(mix, c.green); paint(a, c.text); paint(b, c.text); see(a, true)
      },
    }
  },
})
