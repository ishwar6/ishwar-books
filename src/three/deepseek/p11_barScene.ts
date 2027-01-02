import { BoxGeometry, Mesh, MeshStandardMaterial, Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { BLOCKS, scan } from './p_sums'
import { player, see } from './v32_kit'

const BASE = -0.72, UP = 0.14
/** Twelve scores in three blocks, and a glass bar that only rises. */
export const createBarScene = player({
  stage: { fov: 30, distance: 5.6, yaw: -0.26, pitch: 0.34, pitchRange: [0.05, 1.3], fit: [1.8, 1.2] },
  first: '012', speed: 7, waits: () => [0.9, 1.1, 1.1, 1.1, 1.1, 1.1],
  build({ root }) {
    const bars = new Cells(root, 12, 0.06), names = BLOCKS.flat().map((v) => tag(String(v))), level = tag('', 'is-focus')
    const glass = new Mesh(new BoxGeometry(3.3, 0.014, 0.6), new MeshStandardMaterial({ transparent: true, opacity: 0.4, depthWrite: false }))
    root.add(glass)
    const spot = Array.from({ length: 12 }, () => new Vector3()), goal = { y: BASE }
    return {
      cells: [bars], pins: [...names.map((el, i): [HTMLElement, () => Vector3, number, number] => [el, () => spot[i], 0, 18]), [level, () => new Vector3(-1.65, glass.position.y, -0.3), 12, -16]],
      place({ mode, step, c }) {
        const order = [...mode].map(Number), all = scan(order), now = step ? all[step - 1] : null, before = step > 1 ? all[step - 2] : null
        BLOCKS.forEach((b, id) => b.forEach((v, j) => {
          const n = order.indexOf(id), i = id * 4 + j, x = (n - 1) * 1.1 + (j - 1.5) * 0.25, h = Math.max(0.02, v * UP), read = !!now && n <= now.block
          const held = read && !!now?.buffer.includes(v) && (v !== 2)   // the score 2 stands in two blocks and never survives a filter with a bar
          const fresh = held || (read && n === now!.block && n === 0 && step === 1)
          spot[i].set(x, BASE, 0.12)
          bars.set(i, x, BASE + h / 2, 0, 0.19, h, 0.24, fresh ? (now!.buffer.length > 2 ? c.amber : c.green) : read ? c.muted.clone().lerp(c.bg, 0.65) : c.muted)
          paint(names[i], fresh ? c.text : c.muted)
        }))
        const bar = now && Number.isFinite(now.bar) ? now.bar : before && Number.isFinite(before.bar) ? before.bar : 0
        goal.y = BASE + bar * UP; glass.visible = bar > 0
        level.textContent = `bar ${bar}`; see(level, bar > 0)
        glass.material.color.copy(c.blue); paint(level, c.blue)
      },
      glide(a) { const d = goal.y - glass.position.y; glass.position.y += d * a; return Math.abs(d) > 0.002 },
    }
  },
})
