import { CylinderGeometry, Mesh, MeshStandardMaterial, Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player, see } from './v32_kit'
import { GROUP, pushes } from './r1_2'

const R = 1.05, UNIT = 0.21, THIN = 0.02
const spot = (i: number) => { const a = ((i - 0.5) / GROUP) * Math.PI * 2 + 0.3; return [Math.sin(a) * R, Math.cos(a) * R] }
const sign = (v: number) => `${v < 0 ? '\u2212' : '+'}${Math.abs(v) === 1 ? '1' : Math.abs(v).toFixed(3)}`

/** Sixteen answers on a ring. A block above the glass is a push up, a block below it a push down; all of them add up to 0. */
export const createRingScene = player({
  stage: { fov: 30, distance: 5.8, yaw: -0.2, pitch: 0.42, pitchRange: [-0.5, 1.2], fit: [1.6, 1.35] },
  first: 'n1', speed: 4, waits: () => [0.7, 1.3],
  build({ root }) {
    const blocks = new Cells(root, GROUP, 0.06)
    const plate = new Mesh(new CylinderGeometry(R + 0.24, R + 0.24, THIN, 64), new MeshStandardMaterial({ transparent: true, opacity: 0.28, roughness: 0.6, depthWrite: false }))
    root.add(plate)
    const up = tag('', 'is-focus'), down = tag('', 'is-focus')
    let good = 0, bad = 1, high = 0, low = 0
    return {
      cells: [blocks],
      pins: [[up, () => new Vector3(spot(good)[0], Math.max(0.05, high), spot(good)[1]), 0, -18], [down, () => new Vector3(spot(bad)[0], Math.min(-0.05, low), spot(bad)[1]), 0, 18]],
      place({ mode, step, c }) {
        const n = Number(mode.slice(1)), a = pushes(n), on = step > 0
        plate.material.color.copy(c.blue)
        good = Math.floor((n - 1) / 2)
        bad = n === 1 ? 4 : n + Math.floor((GROUP - n - 1) / 2)
        high = on ? a.right * UNIT : 0
        low = on ? a.wrong * UNIT : 0
        for (let i = 0; i < GROUP; i++) {
          const v = i < n ? high : low, h = Math.max(0.06, Math.abs(v)), [x, z] = spot(i)
          blocks.set(i, x, v ? Math.sign(v) * (h / 2 + THIN / 2) : 0.03, z, 0.22, h, 0.22, i < n ? c.green : c.pink)
        }
        up.textContent = n === GROUP ? 'all 0' : sign(a.right)
        down.textContent = sign(a.wrong)
        paint(up, c.green); paint(down, c.pink); see(up, on); see(down, on && n < GROUP)
      },
    }
  },
})
