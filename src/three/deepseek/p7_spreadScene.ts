import { Mesh, BoxGeometry, MeshStandardMaterial, Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { LOAD } from './p_sums'
import { player } from './v32_kit'

const BASE = -1, UP = 0.003
/** Eight GPUs. A tower is the weights on one GPU, and the glass sheet is the memory of an H200. */
export const createSpreadScene = player({
  stage: { fov: 30, distance: 6.2, yaw: -0.4, pitch: 0.34, pitchRange: [0.05, 1.3], fit: [2.1, 1.4] },
  first: 'slice', waits: () => [0.8],
  build({ root }) {
    const floor = new Cells(root, 8, 0.03), low = new Cells(root, 8, 0.05), high = new Cells(root, 8, 0.05)
    const glass = new Mesh(new BoxGeometry(3.1, 0.012, 1.45), new MeshStandardMaterial({ transparent: true, opacity: 0.3, depthWrite: false }))
    glass.position.y = BASE + 141 * UP
    root.add(glass)
    const limit = tag('141 GB'), each = tag('', 'is-focus')
    let top = 0
    return {
      cells: [floor, low, high],
      pins: [[limit, () => new Vector3(-1.55, glass.position.y, 0.72), -14, 16], [each, () => new Vector3(-0.35, BASE + top, -0.35), 0, -20]],
      place({ mode, step, c }) {
        const { copied, part } = LOAD[mode], a = Math.max(0.0001, copied * UP), b = part * UP
        for (let i = 0; i < 8; i++) {
          const x = ((i % 4) - 1.5) * 0.7, z = i < 4 ? -0.35 : 0.35
          floor.set(i, x, BASE - 0.02, z, 0.56, 0.03, 0.56, c.muted)
          if (step && copied) low.set(i, x, BASE + a / 2, z, 0.44, a, 0.44, c.amber); else low.hide(i)
          if (step) high.set(i, x, BASE + a + b / 2, z, 0.44, b, 0.44, mode === 'copy' ? c.pink : c.blue); else high.hide(i)
        }
        top = step ? a + b : 0
        each.textContent = step ? `${(copied + part).toFixed(1)} GB` : ''
        each.style.opacity = step ? '1' : '0'
        glass.material.color.copy(c.green); paint(limit, c.green); paint(each, mode === 'copy' ? c.pink : c.text)
      },
    }
  },
})
