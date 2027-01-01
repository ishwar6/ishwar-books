import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { EXTRA, LOGITS, WRITTEN, shares } from './r1_8'

/** beat 0: the scores. 1: the shares. 2: only the written token of each row. */
export interface LogpsStatus { beat: number }
const V = 4, ROWS = 4, GX = 0.56, GZ = 0.62, FLOOR = -0.4, WIDE = 0.34, WAIT = 2.2
const X = (v: number) => (v - (V - 1) / 2) * GX, Z = (t: number) => (t - (ROWS - 1) / 2) * GZ

/** Rows of scores become rows of shares, and one share is picked from each row. The row after the last token is dropped. */
export function createLogpsScene(host: HTMLElement, o: OptimOptions<LogpsStatus>): OptimControls {
  let still = o.still, playing = !still, beat = still ? 2 : 0, clock = 0, auto = !still
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.32, pitch: 0.68, pitchRange: [0.1, 1.3], fit: [1.95, 1.35] }), { root } = stage
  const bars = new Cells(root, ROWS * V * 2, 0.08)
  const names = Array.from({ length: ROWS }, (_, t) => tag(t < 3 ? `place ${t + 1}` : 'extra row'))
  const marks = Array.from({ length: 3 }, () => tag('', 'is-focus'))
  o.labels.replaceChildren(...names, ...marks)
  const row = (t: number) => (t < 3 ? LOGITS[t] : EXTRA)
  const height = (t: number, v: number) => (beat === 0 ? row(t)[v] * 0.26 : shares(row(t))[v] * 1.1)
  const report = () => o.onStatus({ beat })

  function place() {
    const c = tint(stage), flat = new Color().copy(c.muted).lerp(c.bg, 0.45)
    for (let t = 0; t < ROWS; t++) for (let v = 0; v < V; v++) {
      const i = t * V + v, on = t < 3 && WRITTEN[t] === v, h = height(t, v), size = Math.max(0.02, Math.abs(h))
      if (t === 3 && beat > 0) bars.hide(i)
      else bars.set(i, X(v), FLOOR - 0.03, Z(t), WIDE + 0.08, 0.04, WIDE + 0.08, flat)
      if ((t === 3 && beat > 0) || (beat === 2 && !on)) bars.hide(ROWS * V + i)
      else bars.set(ROWS * V + i, X(v), FLOOR + (Math.sign(h) || 1) * size / 2, Z(t), WIDE, size, WIDE, t === 3 ? flat : on ? c.green : c.blue)
    }
    names.forEach((n, t) => { paint(n, c.text); n.style.opacity = t === 3 && beat > 0 ? '0' : '1' })
    marks.forEach((n, t) => { n.textContent = beat === 0 ? `score ${LOGITS[t][WRITTEN[t]]}` : shares(LOGITS[t])[WRITTEN[t]].toFixed(3); paint(n, c.green) })
    if (still) bars.jump()
    stage.invalidate()
  }
  const swing = { t: 0 }, at = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing && auto) {
      clock += dt
      if (clock >= WAIT) { clock = 0; beat++; auto = beat < 2; place(); report() }
    }
    if (playing) sway(stage, dt, swing, 0.05)
    busy = bars.move(dt || 1 / 60, 6) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    names.forEach((n, t) => pin(n, stage, at.set(X(0) - 0.24, FLOOR, Z(t)), -32, 2))
    marks.forEach((n, t) => pin(n, stage, at.set(X(WRITTEN[t]), FLOOR + height(t, WRITTEN[t]), Z(t)), t === 0 && stage.width < 460 ? -24 : 0, -16))
    return busy
  }
  place()
  report()
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { beat = still ? 2 : 0; auto = !still; clock = 0; place(); report() },
    choose(mode) { beat = Number(mode); auto = false; place(); report() },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
