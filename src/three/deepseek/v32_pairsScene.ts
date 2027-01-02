import { CylinderGeometry, Mesh, MeshStandardMaterial, Vector3 } from 'three'
import { paint, tag, Trail } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player, see } from './v32_kit'

const X = [-1.2, -0.4, 0.4, 1.2], FLOOR = -0.64, TALL = 0.62, DIAL = 0.34, Y = 0.66
const DX = [-0.8, 0.8]
const SLOTS: Record<string, [number, number][]> = { near: [[0, 1], [2, 3]], half: [[0, 2], [1, 3]] }

/** Two clock hands turn two pairs of numbers. Each hand writes into two places of the list, and the layout says which two. */
export const createPairsScene = player({
  stage: { fov: 30, distance: 5, yaw: -0.24, pitch: 0.16, pitchRange: [-0.1, 1], fit: [1.78, 1.2] },
  first: 'near', live: true, speed: 14, waits: () => [0.8, 3],
  build({ root }) {
    const bars = new Cells(root, 8, 0.08), mat = () => new MeshStandardMaterial({ roughness: 0.5 })
    const hands = DX.map((x) => { const m = new Mesh(new CylinderGeometry(0.022, 0.022, DIAL, 12).translate(0, DIAL / 2, 0), mat()); m.position.set(x, Y, 0.03); root.add(m); return m })
    const rings = DX.map((x) => new Trail(Array.from({ length: 49 }, (_, i) => new Vector3(x + Math.cos((i / 24) * Math.PI) * DIAL, Y + Math.sin((i / 24) * Math.PI) * DIAL, 0)), 0.014))
    const wires = Object.entries(SLOTS).flatMap(([mode, pairs]) => pairs.flatMap((pair, d) => pair.map((s, n) => ({ mode, d, line: new Trail(Array.from({ length: 17 }, (_, i) => {
      const u = i / 16, e = u * u * (3 - 2 * u)
      return new Vector3(DX[d] + (X[s] - DX[d]) * e, Y - DIAL + (FLOOR + TALL * 0.92 - Y + DIAL) * u, n ? -0.05 : 0.05)
    }), 0.011) }))))
    root.add(...rings.map((r) => r.mesh), ...wires.map((w) => w.line.mesh))
    const value = X.map(() => tag('', 'is-focus')), turn = tag('', 'is-focus'), empty = tag('pair 2: 0 and 0')
    return {
      cells: [bars],
      pins: [...value.map((el, i) => [el, () => new Vector3(X[i], FLOOR, 0.14), 0, 22] as [HTMLElement, () => Vector3, number, number]), [turn, () => new Vector3(DX[0], Y + DIAL, 0), 0, -18], [empty, () => new Vector3(DX[1], Y + DIAL, 0), 0, -18]],
      place({ mode, step, k, c }) {
        const a = step === 0 ? 0 : step === 1 ? k : 1, [cos, sin] = SLOTS[mode][0]
        const v = X.map((_, i) => (i === cos ? Math.cos(a) : i === sin ? Math.sin(a) : 0))
        X.forEach((x, i) => {
          bars.set(i, x, FLOOR - 0.02, 0, 0.46, 0.03, 0.3, c.muted)
          const h = Math.max(0.008, v[i] * TALL)
          bars.set(4 + i, x, FLOOR + h / 2, 0, 0.3, h, 0.2, i === sin ? c.amber : i === cos ? c.blue : c.muted)
          value[i].textContent = v[i] ? v[i].toFixed(2) : '0'
          paint(value[i], i === sin ? c.amber : i === cos ? c.blue : c.muted)
        })
        hands[0].rotation.z = a - Math.PI / 2
        hands[1].rotation.z = -Math.PI / 2
        hands.forEach((h, i) => h.material.color.copy(i ? c.muted : c.blue))
        rings.forEach((r, i) => r.mesh.material.color.copy(i ? c.muted : c.blue))
        for (const w of wires) { w.line.mesh.visible = w.mode === mode; w.line.mesh.material.color.copy(w.d ? c.muted : c.blue) }
        turn.textContent = `pair 1 turned by ${a.toFixed(1)} radian`
        paint(turn, c.blue); paint(empty, c.muted); see(turn, true)
      },
    }
  },
})
