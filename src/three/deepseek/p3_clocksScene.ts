import { Vector3 } from 'three'
import { ball, paint, tag, Trail } from '../optim/kit'
import { turns } from './p_sums'
import { player } from './v32_kit'

const R = 0.62, N = 240, LEFT = -0.85, RIGHT = 0.85
const on = (x: number, turn: number, r: number, y = 0) => { const a = turn * Math.PI * 2; return new Vector3(x + Math.cos(a) * r, y, -Math.sin(a) * r) }
const arc = (x: number, turn: number, r: number, rise = 0) => Array.from({ length: N + 1 }, (_, i) => on(x, (turn * i) / N, r, (rise * i) / N))
const SEEN = turns(31, 4096), OLD = turns(31, 131072), NEW = turns(31, 131072, 40)

/** Two hands that turn with the position: the fastest pair and the slowest pair. */
export const createClocksScene = player({
  stage: { fov: 30, distance: 5.6, yaw: -0.16, pitch: 0.82, pitchRange: [0.15, 1.45], fit: [1.7, 1.1] },
  first: 'train', live: true, waits: () => [2.6],
  build({ root }) {
    const rings = [LEFT, RIGHT].map((x) => new Trail(arc(x, 1, R), 0.008)), fast = new Trail(arc(LEFT, 1, R - 0.08), 0.035)
    const seen = new Trail(arc(RIGHT, SEEN, R - 0.08), 0.035), old = new Trail(arc(RIGHT, OLD, R + 0.06, 0.55), 0.02), slow = new Trail(arc(RIGHT, NEW, R - 0.2), 0.035)
    const hands = [LEFT, RIGHT].map((x) => { const t = new Trail([new Vector3(0, 0, 0), new Vector3(R * 0.98, 0, 0)], 0.016); t.mesh.position.x = x; return t })
    const hubs = [LEFT, RIGHT].map((x) => { const b = ball(0.045); b.position.x = x; return b })
    root.add(...[...rings, fast, seen, old, slow, ...hands].map((t) => t.mesh), ...hubs)
    const names = [tag('pair 0, the fastest'), tag('pair 31, the slowest')]
    return {
      pins: [[names[0], () => new Vector3(LEFT, 0, R + 0.28)], [names[1], () => new Vector3(RIGHT, 0, R + 0.28)]],
      place({ mode, k, c }) {
        const e = k * k * (3 - 2 * k), goal = mode === 'train' ? SEEN : mode === 'old' ? OLD : NEW
        rings.forEach((r) => r.mesh.material.color.copy(c.muted).lerp(c.bg, 0.4))
        fast.mesh.material.color.copy(c.blue); seen.mesh.material.color.copy(c.blue); old.mesh.material.color.copy(c.pink); slow.mesh.material.color.copy(c.green)
        fast.show(mode === 'train' ? N * Math.min(1, e * 6) : N); seen.show(mode === 'train' ? N * e : N)
        old.mesh.visible = mode === 'old'; slow.mesh.visible = mode === 'yarn'
        old.show(N * e); slow.show(N * e)
        hands[0].mesh.rotation.y = e * 6 * Math.PI * 2; hands[1].mesh.rotation.y = e * goal * Math.PI * 2
        hands[1].mesh.position.y = mode === 'old' ? 0.55 * e : 0
        const hue = mode === 'train' ? c.blue : mode === 'old' ? c.pink : c.green
        hands[0].mesh.material.color.copy(c.blue); hands[1].mesh.material.color.copy(hue)
        hubs[1].position.y = hands[1].mesh.position.y
        hubs.forEach((b) => b.material.color.copy(c.muted)); names.forEach((n) => paint(n, c.text))
      },
    }
  },
})
