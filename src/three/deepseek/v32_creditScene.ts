import { type MeshStandardMaterial, Vector3 } from 'three'
import { ball, paint, tag, Trail } from '../optim/kit'
import { Cells } from '../infer/cells'
import { credit } from './v32'
import { player, see } from './v32_kit'

const LO = 0.4, HI = 1.7, N = 53, W = 3, UP = 0.92, BASE = -0.2
const X = (r: number) => ((r - LO) / (HI - LO)) * W - W / 2
const ROW = { good: { a: 0.75, z: -0.34 }, bad: { a: -0.25, z: 0.42 } }
export const CREDIT: Record<string, { row: keyof typeof ROW; to: number }> = { good: { row: 'good', to: 1.5 }, fall: { row: 'bad', to: 0.6 }, rise: { row: 'bad', to: 1.5 } }

/** Two walks along the ratio. The columns are the credit that counts, and the thin line is what it would be without the clip. */
export const createCreditScene = player({
  stage: { fov: 30, distance: 5.2, yaw: -0.3, pitch: 0.26, pitchRange: [-0.2, 1.2], fit: [1.85, 1.2] },
  first: 'good', live: true, speed: 10, waits: () => [0.7, 2.2],
  build({ root }) {
    const cols = new Cells(root, N * 2, 0.06), dot = ball(0.07)
    const free = Object.values(ROW).map(({ a, z }) => new Trail([new Vector3(X(LO), BASE + LO * a * UP, z), new Vector3(X(HI), BASE + HI * a * UP, z)], 0.008))
    root.add(dot, ...free.map((f) => f.mesh))
    const value = tag('', 'is-focus'), good = tag('token of the right answer'), bad = tag('token of a wrong answer'), no = tag('no clip')
    let r = 1, row = ROW.good
    return {
      cells: [cols],
      pins: [[value, () => new Vector3(X(r) - (row === ROW.bad ? Math.max(0, r - 1) * 0.7 : 0), BASE + credit(r, row.a) * UP, row.z), 0, 28], [good, () => new Vector3(X(0.72), BASE + 0.75 * UP, ROW.good.z), 0, -22], [bad, () => new Vector3(X(0.66), BASE, ROW.bad.z), 0, -12], [no, () => new Vector3(X(HI), BASE + HI * 0.75 * UP, ROW.good.z), -34, -10]],
      place({ mode, step, k, c }) {
        const m = CREDIT[mode]; row = ROW[m.row]
        const e = k * k * (3 - 2 * k); r = step === 0 ? 1 : step === 1 ? 1 + (m.to - 1) * e : m.to
        Object.values(ROW).forEach(({ a, z }, j) => {
          const live = ROW[m.row].a === a, hue = (a > 0 ? c.green : c.pink).clone().lerp(c.bg, live ? 0 : 0.62), stop = c.muted.clone().lerp(c.bg, live ? 0.25 : 0.7)
          for (let i = 0; i < N; i++) {
            const q = LO + ((i + 0.5) / N) * (HI - LO), v = credit(q, a) * UP, clipped = a > 0 ? q > 1.2 : q < 0.8
            cols.set(j * N + i, X(q), BASE + v / 2, z, (W / N) * 0.8, Math.abs(v), 0.22, clipped ? stop : hue)
          }
          free[j].mesh.material.color.copy(live ? c.text : c.muted)
        })
        const v = credit(r, row.a)
        dot.position.set(X(r), BASE + v * UP + (v > 0 ? 0.07 : -0.07), row.z + 0.02)
        ;(dot.material as MeshStandardMaterial).color.copy(c.amber)
        value.textContent = `ratio ${r.toFixed(2)}: ${v.toFixed(3).replace('-', '\u2212')}`
        paint(value, c.amber); paint(good, c.green); paint(bad, c.pink); paint(no, c.text)
        see(bad, true); see(good, true)
      },
    }
  },
})
