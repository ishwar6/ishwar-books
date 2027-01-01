import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { CELL, LOSS, PLACES, ROW, real } from './r1_8'

/** beat 0: every place of the table. 1: the mask. 2: one mean for each answer. 3: the loss. */
export interface MeanStatus { beat: number }
const B = 4, GX = 0.6, GZ = 0.66, FLOOR = -0.05, UNIT = 0.42, WIDE = 0.34, WAIT = 2.2
/** where the mean of answer i stands once each answer has one number */
const MX = (i: number) => (i - (B - 1) / 2) * 0.78
const X = (t: number) => (t - (PLACES - 1) / 2) * GX, Z = (i: number) => (i - (B - 1) / 2) * GZ
const sign = (v: number, d = 3) => `${v < 0 ? '\u2212' : '+'}${Math.abs(v).toFixed(d)}`

/** The table of token losses shrinks twice: along the tokens of each answer, then along the answers. */
export function createMeanScene(host: HTMLElement, o: OptimOptions<MeanStatus>): OptimControls {
  let still = o.still, playing = !still, beat = still ? 3 : 0, clock = 0, auto = !still
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.3, pitch: 0.62, pitchRange: [0.05, 1.3], fit: [1.95, 1.35] }), { root } = stage
  const bars = new Cells(root, B * PLACES * 2 + 1, 0.08), SHEET = B * PLACES * 2
  const names = Array.from({ length: B }, (_, i) => tag(`answer ${i + 1}`)), marks = Array.from({ length: B }, () => tag('', 'is-focus')), total = tag(`loss ${sign(LOSS)}`, 'is-focus')
  o.labels.replaceChildren(...names, ...marks, total)
  const report = () => o.onStatus({ beat })

  function place() {
    const c = tint(stage), flat = new Color().copy(c.muted).lerp(c.bg, 0.45), pad = new Color().copy(c.muted), quiet = (q: Color) => (beat === 3 ? new Color().copy(q).lerp(c.bg, 0.55) : q)
    for (let i = 0; i < B; i++) for (let t = 0; t < PLACES; t++) {
      const k = i * PLACES + t, on = real(i, t), v = beat < 2 ? CELL[i][t] : ROW[i]
      if (beat === 1 && !on) bars.set(k, X(t), FLOOR, Z(i), WIDE + 0.08, 0.03, WIDE + 0.08, flat); else bars.hide(k)
      if (beat >= 1 && !on) { bars.hide(B * PLACES + k); continue }
      const h = Math.max(0.025, Math.abs(v) * UNIT)
      // the bars of one answer glide into one place, and the four answers stand side by side
      bars.set(B * PLACES + k, beat < 2 ? X(t) : MX(i), FLOOR + Math.sign(v) * h / 2, beat < 2 ? Z(i) : 0, WIDE, h, WIDE, !on ? pad : quiet(v < 0 ? c.green : c.pink))
    }
    // the loss is one level for all four: the height of their mean
    if (beat === 3) bars.set(SHEET, 0, FLOOR + LOSS * UNIT, 0, 3.3, 0.025, 0.12, c.amber); else bars.hide(SHEET)
    names.forEach((n) => { paint(n, c.text); n.style.opacity = beat < 3 ? '1' : '0' })
    paint(total, c.amber)
    total.style.opacity = beat === 3 ? '1' : '0'
    marks.forEach((n, i) => {
      n.style.opacity = beat >= 2 ? '1' : '0'
      n.textContent = sign(ROW[i])
      paint(n, ROW[i] < 0 ? c.green : c.pink)
    })
    if (still) bars.jump()
    stage.invalidate()
  }
  const swing = { t: 0 }, at = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing && auto) {
      clock += dt
      if (clock >= WAIT) { clock = 0; beat++; auto = beat < 3; place(); report() }
    }
    if (playing) sway(stage, dt, swing, 0.05)
    busy = bars.move(dt || 1 / 60, 5) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    names.forEach((n, i) => (beat < 2 ? pin(n, stage, at.set(X(0) - 0.24, FLOOR, Z(i)), -36, 0) : pin(n, stage, at.set(MX(i), FLOOR, WIDE / 2), 0, ROW[i] < 0 ? -26 : 18)))
    marks.forEach((n, i) => pin(n, stage, at.set(MX(i), FLOOR + ROW[i] * UNIT, 0), 0, ROW[i] < 0 ? 26 : -22))
    pin(total, stage, at.set(-1.45, FLOOR + LOSS * UNIT, 0), 0, -24)
    return busy
  }
  place()
  report()
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { beat = still ? 3 : 0; auto = !still; clock = 0; place(); report() },
    choose(mode) { beat = Number(mode); auto = false; place(); report() },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
