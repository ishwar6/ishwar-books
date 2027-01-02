import { Vector3 } from 'three'
import { paint, tag, Trail } from '../optim/kit'
import { Cells } from '../infer/cells'
import { EXPERTS, routed } from './v32'
import { player, see, type Pin } from './v32_kit'

const X = [-1.05, -0.35, 0.35, 1.05], IN = new Vector3(0, -0.56, 0.75), OUT = new Vector3(0, 0.04, -0.95), BASE = -0.56, UP = 0.3
export const PAIR: Record<string, [number, number]> = { write: [0, 1], free: [0, 2], keep: [0, 1] }
const path = (from: Vector3, to: Vector3, n = 20) => Array.from({ length: n + 1 }, (_, i) => { const u = i / n, e = u * u * (3 - 2 * u); return new Vector3(from.x + (to.x - from.x) * e, from.y + (to.y - from.y) * u + Math.sin(u * Math.PI) * 0.12, from.z + (to.z - from.z) * u) })

/** One token, four experts, two of them work. The height of an expert is its score, and the bar at the back is the output. */
export const createExpertsScene = player({
  stage: { fov: 30, distance: 5.4, yaw: -0.34, pitch: 0.5, pitchRange: [0.05, 1.3], fit: [1.6, 1.16] },
  first: 'write', live: true, speed: 9, waits: () => [0.9, 1.2, 1.2],
  build({ root }) {
    const towers = new Cells(root, 4, 0.08), packets = new Cells(root, 4, 0.2), out = new Cells(root, 2, 0.06)
    const tops = X.map((x, i) => new Vector3(x, BASE + EXPERTS.score[i] * UP + 0.06, 0))
    const goes = tops.map((t) => path(IN, t)), comes = tops.map((t) => path(t, OUT))
    const roads = [...goes, ...comes].map((p) => new Trail(p, 0.01))
    root.add(...roads.map((r) => r.mesh))
    const names = X.map((_, i) => tag(String(i + 1), 'is-focus')), token = tag('token'), result = tag('', 'is-focus')
    let high = 0
    return {
      cells: [towers, packets, out],
      pins: [...names.map((el, i): Pin => [el, () => tops[i].clone().setY(BASE).setZ(0.16), 0, 16]), [token, () => IN, 0, 20], [result, () => new Vector3(0, OUT.y + Math.max(0, high) * 0.24, OUT.z), 0, -18]],
      place({ mode, step, k, c }) {
        const pair = PAIR[mode], y = routed(...pair)
        X.forEach((x, i) => {
          const on = step > 0 && pair.includes(i), h = EXPERTS.score[i] * UP, hue = i === 1 ? c.green : i === 2 ? c.pink : c.blue
          towers.set(i, x, BASE + h / 2, 0, 0.34, h, 0.34, on ? hue : c.muted.clone().lerp(c.bg, step ? 0.6 : 0.3))
          paint(names[i], on ? hue : c.muted)
          roads[i].mesh.visible = on; roads[4 + i].mesh.visible = on && step > 1
          roads[i].mesh.material.color.copy(hue); roads[4 + i].mesh.material.color.copy(hue)
        })
        pair.forEach((i, n) => {
          const p = step === 1 ? goes[i][Math.round(k * 20)] : step === 2 ? comes[i][Math.round(k * 20)] : null
          if (p) packets.set(n, p.x, p.y, p.z, 0.1, 0.1, 0.1, c.amber); else packets.hide(n)
        })
        packets.set(2, IN.x, IN.y, IN.z, 0.16, 0.16, 0.16, c.amber)
        high = y
        out.set(0, OUT.x, OUT.y - 0.02, OUT.z, 0.6, 0.02, 0.3, c.muted)
        if (step > 2) out.set(1, OUT.x, OUT.y + Math.max(0.012, y * 0.24) / 2, OUT.z, 0.3, Math.max(0.012, y * 0.24), 0.2, mode === 'free' ? c.pink : c.green); else out.hide(1)
        result.textContent = step > 2 ? `output ${y.toFixed(2)}` : 'output'
        paint(result, step > 2 ? (mode === 'free' ? c.pink : c.green) : c.muted); paint(token, c.amber); see(result, true)
      },
    }
  },
})
