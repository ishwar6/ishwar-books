import { DoubleSide, Mesh, MeshBasicMaterial, PlaneGeometry, Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { ANSWERS } from './v32'
import { player, see, type Pin } from './v32_kit'

const X = [-1.15, 0, 1.15], BASE = -0.32, UP = 0.7
export const LIMITS: Record<string, { delta: number; both: boolean }> = { d1: { delta: 0.1, both: true }, d5: { delta: 0.5, both: true }, all: { delta: 0.1, both: false } }
export const masked = (i: number, mode: string) => ANSWERS[i].drift > LIMITS[mode].delta && (!LIMITS[mode].both || !ANSWERS[i].good)

/** Three answers with two tokens each. The bars melt into their average, the drift, and a glass plate is the limit. */
export const createDriftScene = player({
  stage: { fov: 30, distance: 5.2, yaw: -0.26, pitch: 0.2, pitchRange: [-0.1, 1.2], fit: [1.85, 1.2] },
  first: 'd1', speed: 5, waits: () => [1.8, 1.8],
  build({ root }) {
    const bars = new Cells(root, 9, 0.06)
    const plate = new Mesh(new PlaneGeometry(3.5, 0.9).rotateX(-Math.PI / 2), new MeshBasicMaterial({ transparent: true, opacity: 0.35, side: DoubleSide, depthWrite: false }))
    root.add(plate)
    const names = ANSWERS.map(() => tag('', 'is-focus')), values = ANSWERS.map(() => tag('', 'is-focus')), limit = tag('', 'is-focus')
    let y = BASE, want = BASE, top = ANSWERS.map(() => 0)
    return {
      cells: [bars],
      pins: [...names.map((el, i): Pin => [el, () => new Vector3(X[i], BASE + top[i] * UP, 0), 0, -48]), ...values.map((el, i): Pin => [el, () => new Vector3(X[i], BASE + top[i] * UP, 0), 0, -18]), [limit, () => new Vector3(0, 0.86, 0), 0, 0]],
      place({ mode, step, c }) {
        want = BASE + LIMITS[mode].delta * UP
        ANSWERS.forEach((a, i) => {
          const gone = step === 2 && masked(i, mode), hue = a.good ? c.green : c.pink, dim = c.muted.clone().lerp(c.bg, 0.5)
          a.far.forEach((v, j) => {
            const h = (step ? a.drift : v) * UP
            bars.set(i * 3 + j, X[i] + (j - 0.5) * (step ? 0.24 : 0.34), BASE + h / 2, 0, step ? 0.24 : 0.26, Math.max(0.012, Math.abs(h)), 0.26, gone ? dim : hue)
          })
          bars.set(i * 3 + 2, X[i], BASE - 0.02, 0, 0.8, 0.02, 0.5, gone ? dim : c.muted)
          names[i].textContent = step < 2 ? `${a.name}: ${a.good ? 'good' : 'bad'}` : `${a.name} ${gone ? 'masked' : 'stays'}`
          values[i].textContent = step ? `drift ${a.drift.toFixed(3)}` : a.far.map((v) => v.toFixed(2).replace('-', '\u2212')).join(' and ')
          top[i] = step ? a.drift : Math.max(...a.far)
          paint(names[i], gone ? c.muted : hue); paint(values[i], gone ? c.muted : hue)
        })
        plate.material.color.copy(c.amber); plate.visible = step === 2
        limit.textContent = `glass plate: limit ${LIMITS[mode].delta}`
        see(limit, step === 2); paint(limit, c.amber)
      },
      glide(a) {
        if (y === want) { plate.position.y = y; return false }
        y = Math.abs(want - y) < 0.002 ? want : y + (want - y) * a
        plate.position.y = y
        return true
      },
    }
  },
})
