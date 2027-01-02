import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { both } from './v32'
import { player, see } from './v32_kit'

const LO = 21, N = 10, S = 0.2, FLOOR = -0.5, UP = 15.5
const P = (v: number) => (v - LO - (N - 1) / 2) * S

/** Every pair of results in one exam of 30 questions. The height of a tower is how often that pair comes. */
export const createExamsScene = player({
  stage: { fov: 30, distance: 5.6, yaw: 0.72, pitch: 0.5, pitchRange: [0.05, 1.4], fit: [1.72, 1.34] },
  first: 'v32', speed: 5, waits: () => [0.9],
  build({ root }) {
    const towers = new Cells(root, N * N, 0.05), v = tag('V3.2: 30 right', 'is-focus'), g = tag('GPT-5: 30 right', 'is-focus'), low = tag('both 21 right')
    return {
      cells: [towers],
      pins: [[v, () => new Vector3(P(30), FLOOR, -P(LO)), 0, 26], [g, () => new Vector3(P(LO), FLOOR, -P(30)), 0, 26], [low, () => new Vector3(P(LO), FLOOR, -P(LO)), 0, 24]],
      place({ mode, step, c }) {
        for (let a = 0; a < N; a++) for (let b = 0; b < N; b++) {
          const who = a > b ? 'v32' : a === b ? 'tie' : 'gpt', h = Math.max(0.01, both(LO + a, LO + b) * UP), hue = { v32: c.amber, tie: c.violet, gpt: c.blue }[who]
          towers.set(a * N + b, P(LO + a), FLOOR + h / 2, -P(LO + b), S * 0.84, h, S * 0.84, !step || who === mode ? hue : hue.clone().lerp(c.bg, 0.74))
        }
        paint(v, c.amber); paint(g, c.blue); paint(low, c.text); see(low, true)
      },
    }
  },
})
