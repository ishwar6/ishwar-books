import { type MeshStandardMaterial, Vector3 } from 'three'
import { ball, paint, tag, Trail } from '../optim/kit'
import { descent, GOAL, kl, START, type Leash } from './v32'
import { player, see } from './v32_kit'
import { Sheet } from './r1_2_sheet'

const CUP = [-0.75, 0.55], BOX = [-1.65, 0.15], UP = 2.7, BASE = -0.62
const at = (cup: number, box: number, lift = 0) => new Vector3(((box - BOX[0]) / (BOX[1] - BOX[0]) - 0.5) * 2.7, BASE + kl(cup, box) * UP + lift, -((cup - CUP[0]) / (CUP[1] - CUP[0]) - 0.5) * 1.9)
const WALK: Record<Leash, number[][]> = { eq7: descent('eq7'), k3: descent('k3') }

/** The true KL as a valley over two scores. The ball slides to the reference along the slope of Equation 7, or along the slope of plain k3. */
export const createLeashScene = player({
  stage: { fov: 30, distance: 5.6, yaw: 0.34, pitch: 0.62, pitchRange: [0.1, 1.45], fit: [1.9, 1.24] },
  first: 'eq7', live: true, waits: () => [0.8, 4],
  build({ root }) {
    const valley = new Sheet(40, 32), dot = ball(0.075), end = ball(0.05)
    const trails = (['eq7', 'k3'] as Leash[]).map((how) => ({ how, line: new Trail(WALK[how].map((z) => at(z[1], z[2], 0.03)), 0.017) }))
    const level = new Trail(Array.from({ length: 41 }, (_, i) => at(START[1], BOX[0] + (i / 40) * (BOX[1] - BOX[0]), 0.012)), 0.006)
    root.add(valley.mesh, dot, end, level.mesh, ...trails.map((t) => t.line.mesh))
    const home = tag('reference', 'is-focus'), start = tag('new model', 'is-focus'), up = tag('"cup" higher'), same = tag('"cup" at the start')
    return {
      pins: [[home, () => at(GOAL[1], GOAL[2]), 0, 24], [start, () => at(START[1], START[2], 0.1), -4, 26], [up, () => at(CUP[1], -1.1), 0, -16], [same, () => at(START[1], BOX[1]), 0, 16]],
      place({ mode, step, k, c }) {
        const path = WALK[mode as Leash], i = step === 0 ? 0 : step === 1 ? k * 60 : path.length - 1, a = Math.floor(i), b = Math.min(path.length - 1, a + 1), f = i - a
        const low = c.blue.clone().lerp(c.bg, 0.72), high = c.violet.clone().lerp(c.bg, 0.2)
        valley.draw((u, v) => at(CUP[0] + v * (CUP[1] - CUP[0]), BOX[0] + u * (BOX[1] - BOX[0])), (_u, _v, y) => low.clone().lerp(high, Math.min(1, (y - BASE) / 1)))
        dot.position.copy(at(path[a][1] + (path[b][1] - path[a][1]) * f, path[a][2] + (path[b][2] - path[a][2]) * f, 0.075))
        end.position.copy(at(GOAL[1], GOAL[2], 0.03))
        for (const { how, line } of trails) { line.mesh.material.color.copy(how === 'eq7' ? c.green : c.pink); line.show(how === mode ? a + 1 : 0) }
        level.mesh.material.color.copy(c.text)
        ;(dot.material as MeshStandardMaterial).color.copy(c.amber); (end.material as MeshStandardMaterial).color.copy(c.text)
        paint(home, c.text); paint(start, c.amber); paint(up, c.muted); paint(same, c.text); see(start, step === 0 || i < 4 || step === 2)
      },
    }
  },
})
