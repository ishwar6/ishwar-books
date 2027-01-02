import { Group, Mesh, BoxGeometry, ConeGeometry, CylinderGeometry, MeshStandardMaterial } from 'three'
import { film, part, v } from './film'
import { ease } from '../../stage'

/** The worked example: keys 0 and 1, values 2 and 6. */
const KEYS = [0, 1], VALUES = [2, 6], QUERY: Record<string, number> = { zero: 0, ln3: Math.log(3) }
export const mixed = (q: number) => { const e = KEYS.map((k) => Math.exp(q * k)), all = e[0] + e[1], w = e.map((x) => x / all); return { w, out: w[0] * VALUES[0] + w[1] * VALUES[1] } }
const UNIT = 0.36, X = (value: number) => (value - 4) * UNIT, BEAM = -0.1

/** Two weights hang at the values 2 and 6. The point where the beam rests in balance is the answer. */
export const create = film<{ w: [number, number]; out: number; phase: number }>({
  modes: ['zero', 'ln3'], still: 'ln3', view: { fit: [1.75, 1.15], yaw: -0.3, pitch: 0.18 }, length: () => 4.4, rest: 3,
  build(kit) {
    const beam = new Group(), skin = () => new MeshStandardMaterial({ roughness: 0.5 })
    const bar = new Mesh(new BoxGeometry(8 * UNIT, 0.05, 0.16), skin()), foot = new Mesh(new ConeGeometry(0.2, 0.42, 4), skin())
    const drum = VALUES.map(() => new Mesh(new CylinderGeometry(0.5, 0.5, 1, 32), skin())), marks = Array.from({ length: 9 }, () => new Mesh(new BoxGeometry(0.02, 0.09, 0.18), skin()))
    beam.add(bar, ...drum, ...marks)
    kit.root.add(beam, foot)
    return (mode, t, { c, word }) => {
      const a = mode === 'zero' ? mixed(QUERY.ln3) : mixed(0), b = mixed(QUERY[mode]), k = ease(part(t, 0.5, 1.5)), go = ease(part(t, 2.4, 3.6))
      const w = [0, 1].map((i) => a.w[i] + (b.w[i] - a.w[i]) * k), want = w[0] * VALUES[0] + w[1] * VALUES[1], foothold = a.out + (b.out - a.out) * go
      const tilt = -Math.max(-0.3, Math.min(0.3, (want - foothold) * 0.24)), px = X(foothold)
      // the beam turns about the foot, which stands at `foothold`
      beam.rotation.z = tilt
      beam.position.set(px - Math.cos(tilt) * px, BEAM - Math.sin(tilt) * px, 0)
      foot.position.set(px, BEAM - 0.24, 0)
      foot.rotation.y = Math.PI / 4
      bar.material.color.copy(c.muted)
      foot.material.color.copy(go >= 1 ? c.green : c.amber)
      marks.forEach((m, i) => { m.position.set(X(i), 0, 0); m.material.color.copy(c.text) })
      drum.forEach((d, i) => {
        const size = 0.42, h = w[i] * 1.1
        d.scale.set(size, h, size)
        d.position.set(X(VALUES[i]), 0.03 + h / 2, 0)
        d.material.color.copy(i ? c.violet : c.blue)
      })
      const on = (x: number, y: number) => v(px + Math.cos(tilt) * (x - px) - Math.sin(tilt) * y, BEAM + Math.sin(tilt) * (x - px) + Math.cos(tilt) * y, 0)
      VALUES.forEach((value, i) => word(`v${i}`, `value ${value}`, on(X(value), 0.03 + w[i] * 1.1), i ? c.violet : c.blue, 0, -18))
      word('o', go >= 1 ? `output ${b.out.toFixed(0)}` : 'output?', v(px, BEAM - 0.45, 0), go >= 1 ? c.green : c.amber, 0, 20)
      word('l', '0', on(X(0), 0), c.text, 0, 22)
      word('h', '8', on(X(8), 0), c.text, 0, 22)
      return { w: [Math.round(w[0] * 100) / 100, Math.round(w[1] * 100) / 100], out: go >= 1 ? b.out : 0, phase: go >= 1 ? 2 : k > 0 ? 1 : 0 }
    }
  },
})
