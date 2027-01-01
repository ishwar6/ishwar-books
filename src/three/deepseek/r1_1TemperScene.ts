/* Four tokens at six temperatures: a field of bars. Left to right the tokens, front to back the temperatures, height the
   probability. The chosen row keeps its colours, the others are pale. Top-p removes the tail of every row. */
import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { cut, probs, TEMPS, TOKENS } from './r1_1'

export interface TemperStatus { row: number; cut: boolean }
const N = TOKENS.length, M = TEMPS.length, GX = 0.52, GZ = 0.36, FLOOR = -0.62, TALL = 1.35, STEP = 0.75
const X = (i: number) => (i - (N - 1) / 2) * GX, Z = (r: number) => ((M - 1) / 2 - r) * GZ

export function createTemperScene(host: HTMLElement, o: OptimOptions<TemperStatus>): OptimControls {
  // it walks from the hottest row to 0.6, the value of the paper, and rests there
  let still = o.still, playing = !still, row = still ? 2 : M - 1, filter = false, clock = 0, played = still
  const stage = new Stage(host, { fov: 30, distance: 5.6, yaw: -0.62, pitch: 0.42, pitchRange: [0.02, 1.3], fit: [1.8, 1.2] }), { root } = stage
  const bars = new Cells(root, N * M, 0.05)
  const values = TOKENS.map(() => tag('', 'is-focus')), names = TOKENS.map((t) => tag(`\u201c${t}\u201d`)), temps = TEMPS.map((t) => tag(String(t)))
  o.labels.replaceChildren(...values, ...names, ...temps)
  const report = () => o.onStatus({ row, cut: filter }), shown = (r: number) => (filter ? cut(probs(TEMPS[r])) : probs(TEMPS[r]))

  function place() {
    const c = tint(stage), hue = [c.amber, c.blue, c.violet, c.pink]
    TEMPS.forEach((_, r) => shown(r).forEach((p, i) => {
      const h = Math.max(0.012, p * TALL), k = r * N + i, on = r === row
      if (!p) bars.hide(k)
      else bars.set(k, X(i), FLOOR + h / 2, Z(r), 0.32, h, 0.22, on ? hue[i] : new Color().copy(hue[i]).lerp(c.bg, 0.68))
    }))
    shown(row).forEach((p, i) => { values[i].textContent = p ? p.toFixed(3) : 'cut'; paint(values[i], hue[i]); paint(names[i], c.text) })
    temps.forEach((t, r) => { t.textContent = r === row ? `T = ${TEMPS[r]}` : String(TEMPS[r]); paint(t, r === row ? c.text : c.muted) })
    if (still) bars.jump()
    stage.invalidate()
  }
  const swing = { t: 0 }, at = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing && !played) {
      clock += dt
      if (clock >= STEP * 1.6) { clock = 0; row--; played = row === 2; place(); report() }
    }
    if (playing) sway(stage, dt, swing, 0.05)
    busy = bars.move(dt || 1 / 60, 7) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    shown(row).forEach((p, i) => {
      pin(values[i], stage, at.set(X(i), FLOOR + p * TALL, Z(row)), 0, -15)
      pin(names[i], stage, at.set(X(i), FLOOR, Z(0) + 0.24), 0, 16)
    })
    temps.forEach((t, r) => pin(t, stage, at.set(X(N - 1) + 0.38, FLOOR, Z(r)), 14, 4))
    return busy
  }
  place()
  report()
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { row = still ? 2 : M - 1; filter = false; clock = 0; played = still; place(); report() },
    /** `t0.6`: go to that temperature. `p1` or `p0`: top-p on or off. */
    choose(mode) {
      if (mode[0] === 't') row = Math.max(0, TEMPS.indexOf(Number(mode.slice(1)))); else filter = mode === 'p1'
      played = true
      place()
      report()
    },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
