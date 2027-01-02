import { DoubleSide, Mesh, MeshBasicMaterial, PlaneGeometry, Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { filling, LIMIT, WINDOW } from './v32'
import { player, type Pin } from './v32_kit'

const X = [-1.15, 0, 1.15], FLOOR = -0.5, TALL = 1.42, SLABS = 40
const RUNS = [filling('summary'), filling('part'), filling('all')]
/** The steps at which each button stops. */
export const STOPS: Record<string, number> = { s86: 86, s87: 87, s175: 175, s300: 300 }
export const resets = (step: number) => RUNS.map((r) => r[step].resets)

/** Three windows fill with the same search. At 80% a rule cleans up, and each rule leaves another rest. */
export const createWindowScene = player({
  stage: { fov: 30, distance: 5.4, yaw: -0.24, pitch: 0.2, pitchRange: [-0.05, 1.2], fit: [1.85, 1.16] },
  first: 's300', live: true, speed: 16, waits: (m) => [m === 's300' ? 9 : 0.9],
  build({ root }) {
    const slabs = new Cells(root, SLABS * 3, 0.06), glass = new Cells(root, 12, 0.02)
    const line = new Mesh(new PlaneGeometry(3.3, 0.8).rotateX(-Math.PI / 2), new MeshBasicMaterial({ transparent: true, opacity: 0.3, side: DoubleSide, depthWrite: false }))
    line.position.y = FLOOR + (LIMIT / WINDOW) * TALL
    root.add(line)
    const names = ['Summary', 'Discard-75%', 'Discard-all'].map((n) => tag(n, 'is-focus')), counts = names.map(() => tag('')), full = tag('80%'), clock = tag('', 'is-focus')
    return {
      cells: [slabs, glass],
      pins: [...names.map((el, i): Pin => [el, () => new Vector3(X[i], FLOOR, 0.3), 0, 20]), ...counts.map((el, i): Pin => [el, () => new Vector3(X[i], FLOOR, 0.3), 0, 46]), [full, () => new Vector3(-1.65, line.position.y, 0.4), 14, -12], [clock, () => new Vector3(0, FLOOR + TALL, 0), 0, -18]],
      place({ mode, step, k, c }) {
        const at = step ? STOPS[mode] : mode === 's300' ? Math.round(k * 300) : Math.round((1 - (1 - k) ** 2) * (STOPS[mode] - 1)), hues = [c.violet, c.amber, c.green]
        RUNS.forEach((run, i) => {
          const { used, resets: n } = run[at], h = (used / WINDOW) * TALL, ask = (1000 / WINDOW) * TALL, each = (TALL - ask) / (SLABS - 1)
          for (let s = 0; s < SLABS; s++) {
            const from = s ? ask + (s - 1) * each : 0, part = Math.min(s ? each : ask, h - from)
            if (part > 0.0005) slabs.set(i * SLABS + s, X[i], FLOOR + from + part / 2, 0, 0.56, part * 0.82, 0.4, s ? hues[i] : c.text); else slabs.hide(i * SLABS + s)
          }
          for (let e = 0; e < 4; e++) glass.set(i * 4 + e, X[i] + (e % 2 ? 0.32 : -0.32), FLOOR + TALL / 2, e > 1 ? 0.24 : -0.24, 0.014, TALL, 0.014, c.muted)
          counts[i].textContent = `${n} clean-up${n === 1 ? '' : 's'}`
          paint(names[i], hues[i]); paint(counts[i], c.text)
        })
        clock.textContent = `step ${at}`
        line.material.color.copy(c.pink); paint(full, c.pink); paint(clock, c.text)
      },
    }
  },
})
