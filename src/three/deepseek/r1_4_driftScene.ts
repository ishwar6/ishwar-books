import { BoxGeometry, Mesh, MeshStandardMaterial, Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player, type Pin } from './v32_kit'
import { AFTER, drift, LENGTHS } from './r1_4'

const WIDE = 2.9, TALL = 1.5 / 1500, FLOOR = -0.75, DEEP = 0.5

/** Width is the chance of an answer, height its length. The glass plate is the mean length, and it goes where the width goes. */
export const createDriftScene = player({
  stage: { fov: 30, distance: 5.6, yaw: -0.34, pitch: 0.24, pitchRange: [0, 1.2], fit: [1.95, 1.15] },
  first: 's10', speed: 3, waits: () => [1.2, 1.2, 1.8],
  build({ root }) {
    const blocks = new Cells(root, 4, 0.03), plate = new Mesh(new BoxGeometry(WIDE + 0.3, 0.015, DEEP + 0.3), new MeshStandardMaterial({ transparent: true, opacity: 0.4, roughness: 0.4 }))
    root.add(plate)
    const names = LENGTHS.map(() => tag('')), mean = tag('', 'is-focus')
    let x = [0, 0, 0, 0], want = 0
    return {
      cells: [blocks],
      pins: [...names.map((el, i) => [el, () => new Vector3(x[i], FLOOR, DEEP / 2), 0, 18] as Pin), [mean, () => new Vector3(-WIDE / 2 + 0.3, plate.position.y, DEEP / 2), 0, -18]],
      place({ mode, step, c }) {
        const [n, turn] = AFTER[mode], now = drift(step === 0 ? 0 : step === 1 ? Math.min(1, n) : n, turn)
        let left = -WIDE / 2
        x = now.p.map((p, i) => {
          const w = p * WIDE, h = LENGTHS[i] * TALL, at = left + w / 2, good = turn > 0 ? i > 1 : i < 2
          blocks.set(i, at, FLOOR + h / 2, 0, w * 0.96, h, DEEP, good ? c.green : c.pink)
          left += w
          names[i].textContent = LENGTHS[i].toLocaleString('en-US')
          paint(names[i], good ? c.green : c.pink)
          names[i].style.opacity = w < 0.3 ? '0' : '1'
          return at
        })
        want = FLOOR + now.mean * TALL
        plate.material.color.copy(c.blue)
        mean.textContent = `mean ${now.mean.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 })}`
        paint(mean, c.text)
      },
      glide(a) { const far = Math.abs(plate.position.y - want) > 0.0005; plate.position.y += (want - plate.position.y) * a; return far },
    }
  },
})
