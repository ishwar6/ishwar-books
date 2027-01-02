import { Vector3 } from 'three'
import { ball, paint, tag, Trail } from '../optim/kit'
import { Cells } from '../infer/cells'
import { streams } from './p_sums'
import { player } from './v32_kit'

const Z = [-0.28, 0.28], UP = 0.5, FLOOR = -0.85, FINE = 4
const x = (layer: number) => -1.45 + (layer / 40) * 2.9
const line = (mode: string, s: number) => { const v = streams(mode); return Array.from({ length: 40 * FINE + 1 }, (_, i) => { const a = Math.floor(i / FINE), u = (i % FINE) / FINE, w = v[a][s] + ((v[a + 1] ?? v[a])[s] - v[a][s]) * u; return new Vector3(x(i / FINE), FLOOR + Math.log10(w) * UP, Z[s]) }) }
/** Two streams pass 40 mixing layers. The height is the size of the number, one step up for each factor of ten. */
export const createStreamsScene = player({
  stage: { fov: 30, distance: 5.6, yaw: -0.3, pitch: 0.3, pitchRange: [0.05, 1.3], fit: [1.75, 1.2] },
  first: 'free', live: true, waits: () => [3],
  build({ root }) {
    const gates = new Cells(root, 40, 0.02), paths = { free: [line('free', 0), line('free', 1)], fixed: [line('fixed', 0), line('fixed', 1)] } as Record<string, Vector3[][]>
    const trails = Object.fromEntries(Object.entries(paths).map(([m, p]) => [m, p.map((q) => new Trail(q, 0.022))])), heads = [ball(0.055), ball(0.055)]
    const marks = [0, 1, 2, 3].map((d) => new Trail([new Vector3(-1.5, FLOOR + d * UP, -0.5), new Vector3(1.5, FLOOR + d * UP, -0.5)], 0.004)), names = ['1', '10', '100', '1,000'].map((t) => tag(t))
    root.add(...Object.values(trails).flat().map((t) => t.mesh), ...marks.map((t) => t.mesh), ...heads)
    const first = tag('layer 1'), last = tag('layer 40')
    return {
      cells: [gates],
      pins: [...names.map((el, d): [HTMLElement, () => Vector3, number, number] => [el, () => new Vector3(-1.5, FLOOR + d * UP, -0.5), -20, 0]), [first, () => new Vector3(-1.35, FLOOR, 0.5), 0, 20], [last, () => new Vector3(1.45, FLOOR, 0.5), -46, 16]],
      place({ mode, k, c }) {
        const n = Math.round(k * 40 * FINE)
        for (let i = 0; i < 40; i++) gates.set(i, x(i + 0.5), FLOOR - 0.03, 0, 0.03, 0.05, 1, i < n / FINE ? c.muted : c.muted.clone().lerp(c.bg, 0.6))
        for (const [m, pair] of Object.entries(trails)) pair.forEach((t, s) => { t.mesh.visible = m === mode; t.show(n); t.mesh.material.color.copy(m === 'free' ? c.pink : s ? c.green : c.blue) })
        heads.forEach((h, s) => { h.position.copy(paths[mode][s][n]); h.material.color.copy(mode === 'free' ? c.pink : s ? c.green : c.blue) })
        marks.forEach((t) => t.mesh.material.color.copy(c.muted).lerp(c.bg, 0.4)); [...names, first, last].forEach((t) => paint(t, c.muted))
      },
    }
  },
})
