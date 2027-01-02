import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { left } from './v32'
import { chance, player, see, type Pin } from './v32_kit'

const GX = [-0.95, -0.3, 0.35, 1.0], STOP = [-1.5, -0.62, 0.03, 0.68, 1.5], S = 0.1, FLOOR = -0.62
export const SOLVE: Record<string, number> = { half: 0.5, ten: 0.1, one: 0.01 }
const ORDER = Array.from({ length: 100 }, (_, i) => i).sort((a, b) => chance(a, 3) - chance(b, 3))

/** A wall of 100 questions moves through four gates. A gate is one agent, and a question that it solves falls down. */
export const createGatesScene = player({
  stage: { fov: 30, distance: 5.4, yaw: -0.5, pitch: 0.24, pitchRange: [-0.05, 1.2], fit: [1.9, 1.1] },
  first: 'half', speed: 4.5, waits: () => [1, 1.1, 1.1, 1.1],
  build({ root }) {
    const cubes = new Cells(root, 100, 0.12), frames = new Cells(root, 16, 0.04)
    const names = GX.map((_, i) => tag(`try ${i + 1}`)), count = tag('', 'is-focus')
    let x = STOP[0]
    return {
      cells: [cubes, frames],
      pins: [...names.map((el, i): Pin => [el, () => new Vector3(GX[i], FLOOR, 0.66), 0, 20]), [count, () => new Vector3(x, FLOOR + 1.14, 0), 0, -20]],
      place({ mode, step, c }) {
        const p = SOLVE[mode], now = Math.round(left(p, step)), fallen = [0, 0, 0, 0, 0]
        x = STOP[step]
        ORDER.forEach((spot, rank) => {
          const row = Math.floor(spot / 10), col = spot % 10, alive = rank < now
          if (alive) cubes.set(rank, x, FLOOR + 0.08 + row * S, (col - 4.5) * S, 0.07, 0.07, 0.07, step === 4 ? c.green : c.blue)
          else {
            let g = 0; while (rank < Math.round(left(p, g + 1))) g++                     // the gate that stopped it
            const n = fallen[g]++
            cubes.set(rank, GX[g] + 0.1 + (n % 4) * 0.1, FLOOR + 0.035 + Math.floor(n / 40) * 0.075, (Math.floor((n % 40) / 4) - 4.5) * S, 0.07, 0.07, 0.07, c.muted.clone().lerp(c.bg, 0.35))
          }
        })
        GX.forEach((g, i) => {
          const hue = i < step ? c.amber : c.muted
          frames.set(i * 4, g, FLOOR + 0.55, -0.6, 0.03, 1.14, 0.03, hue); frames.set(i * 4 + 1, g, FLOOR + 0.55, 0.6, 0.03, 1.14, 0.03, hue)
          frames.set(i * 4 + 2, g, FLOOR + 1.12, 0, 0.03, 0.03, 1.2, hue); frames.set(i * 4 + 3, g, FLOOR - 0.01, 0, 0.03, 0.02, 1.2, hue)
          paint(names[i], i < step ? c.amber : c.muted)
        })
        count.textContent = step ? `${now} left` : '100 questions'
        paint(count, step === 4 ? c.green : c.blue); see(count, true)
      },
    }
  },
})
