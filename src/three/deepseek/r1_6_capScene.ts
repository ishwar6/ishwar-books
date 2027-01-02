import { BoxGeometry, Mesh, MeshStandardMaterial, Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player } from './v32_kit'
import { LIMIT, RUNS } from './r1_6'

const GX = 0.2, GZ = 0.3, FLOOR = -0.8, TALL = 1.35
const X = (i: number) => ((i >> 2) - 7.5) * GX, Z = (i: number) => ((i & 3) - 1.5) * GZ

/** 64 saved answers grow with their tokens. The glass ceiling is the limit of the run. */
export const createCapScene = player({
  stage: { fov: 30, distance: 5.6, yaw: -0.4, pitch: 0.52, pitchRange: [0, 1.4], fit: [1.95, 1.2] },
  first: 'distilled', live: true, speed: 16, waits: () => [3.6],
  build({ root }) {
    const towers = new Cells(root, 64, 0.06), glass = new Mesh(new BoxGeometry(GX * 16 + 0.16, 0.014, GZ * 4 + 0.16), new MeshStandardMaterial({ transparent: true, opacity: 0.25, roughness: 0.3, depthWrite: false }))
    glass.position.y = FLOOR + TALL + 0.015
    root.add(glass)
    const limit = tag('limit: 2,048 tokens'), axis = tag('16 problems, 4 answers each')
    return {
      cells: [towers],
      pins: [[limit, () => new Vector3(0, FLOOR + TALL, -GZ * 2), 0, -18], [axis, () => new Vector3(0, FLOOR, GZ * 2), 0, 24]],
      place({ mode, k, step, c }) {
        const { tokens, end } = RUNS[mode], now = step ? LIMIT : k * LIMIT
        tokens.forEach((n, i) => {
          const h = Math.max(0.01, (Math.min(n, now) / LIMIT) * TALL), over = now >= n
          towers.set(i, X(i), FLOOR + h / 2, Z(i), GX * 0.74, h, GX * 0.74, !over ? c.blue : end[i] === '1' ? c.green : end[i] === '0' ? c.amber : c.pink)
        })
        glass.material.color.copy(c.muted)
        paint(limit, c.text); paint(axis, c.muted)
      },
    }
  },
})
