import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { PICKED, SCORE, TOY } from './p5'

export type PickMode = 'dsa' | 'full'
/** `scored`: tokens the indexer has scored. `read`: tokens the 128 heads read. */
export interface PickStatus { mode: PickMode; scored: number; read: number; done: boolean }
const N = TOY.tokens, GAP = 0.076, FLOOR = -0.5, SWEEP = 3, LIFT = 1.8, UP = 0.46
const X = (i: number) => (i - (N - 1) / 2) * GAP - 0.1
const RANK = SCORE.map((_, i) => PICKED.indexOf(i))

/** A row of earlier tokens. The indexer gives each a height, and only the best few rise to be read. */
export function createPickScene(host: HTMLElement, o: OptimOptions<PickStatus>): OptimControls {
  let still = o.still, playing = !still, mode: PickMode = 'dsa', clock = 0, last = ''
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.34, pitch: 0.3, pitchRange: [-0.1, 1.2], fit: [2.12, 0.98] }), { root } = stage
  const row = new Cells(root, N, 0.1), extra = new Cells(root, 2, 0.1)
  const past = tag(`${N} earlier tokens`), plate = tag('', 'is-focus'), top = tag('', 'is-focus'), fresh = tag('new token', 'is-focus')
  o.labels.replaceChildren(past, plate, top, fresh)
  const end = () => (mode === 'dsa' ? SWEEP + LIFT : SWEEP)
  const swept = () => Math.min(N, Math.floor((clock / SWEEP) * N + 1e-6))
  const lifted = () => (mode === 'full' ? swept() : Math.min(TOY.keep, Math.max(0, Math.floor(((clock - SWEEP) / LIFT) * TOY.keep + 1e-6))))
  const done = () => clock >= end()
  function report() {
    const s: PickStatus = { mode, scored: mode === 'dsa' ? swept() : 0, read: lifted(), done: done() }, key = JSON.stringify(s)
    if (key !== last) { last = key; o.onStatus(s) }
  }

  function place() {
    const c = tint(stage), flat = new Color().copy(c.muted).lerp(c.bg, 0.55), dim = new Color().copy(c.blue).lerp(c.bg, 0.62)
    const n = swept(), up = lifted(), chosen = clock > SWEEP
    for (let i = 0; i < N; i++) {
      if (i >= n) row.set(i, X(i), FLOOR + 0.025, 0, GAP * 0.8, 0.05, 0.3, flat)
      else if (mode === 'full') row.set(i, X(i), FLOOR + UP + 0.25, 0, GAP * 0.8, 0.5, 0.3, c.pink)
      else {
        const h = 0.06 + SCORE[i] * 0.6, isUp = RANK[i] >= 0 && RANK[i] < up
        row.set(i, X(i), FLOOR + h / 2 + (isUp ? UP : 0), 0, GAP * 0.8, h, 0.3, isUp ? c.green : chosen ? dim : c.blue)
      }
    }
    const sweeping = !still && clock < SWEEP, x = X(0) + (Math.min(clock, SWEEP) / SWEEP) * (N - 1) * GAP
    if (sweeping) extra.set(0, x, FLOOR + 0.42, 0, mode === 'full' ? 0.07 : 0.025, 0.9, 0.36, mode === 'full' ? c.pink : c.amber)
    else extra.hide(0)
    extra.set(1, X(N - 1) + 0.24, FLOOR + 0.09, 0, 0.16, 0.18, 0.3, c.amber)
    plate.textContent = mode === 'full' ? '128 heads' : 'indexer'
    plate.style.opacity = sweeping ? '1' : '0'
    paint(plate, mode === 'full' ? c.pink : c.amber)
    top.textContent = mode === 'full' ? 'all are read' : `the best ${TOY.keep} are read`
    top.style.opacity = up > 0 && (mode === 'dsa' || done()) ? '1' : '0'
    paint(top, mode === 'full' ? c.pink : c.green)
    paint(fresh, c.amber)
    paint(past, c.text)
    if (still) { row.jump(); extra.jump() }
  }
  function begin(next: PickMode) {
    mode = next
    clock = still ? end() : 0
    last = ''
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      if (!done()) clock = Math.min(end(), clock + dt)
      report()
      place()
      sway(stage, dt, swing)
    }
    const k = dt || 1 / 60
    busy = row.move(k, 9) || busy
    busy = extra.move(k, 14) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(past, stage, new Vector3(X(N / 2 - 6), FLOOR, 0.15), 0, 24)
    pin(plate, stage, new Vector3(X(0) + (Math.min(clock, SWEEP) / SWEEP) * (N - 1) * GAP, FLOOR + 0.9, 0), 0, -14)
    pin(top, stage, new Vector3(X(N / 2), FLOOR + UP + 0.72, 0), 0, -16)
    pin(fresh, stage, new Vector3(X(N - 1) + 0.24, FLOOR, 0.15), 0, 24)
    return busy
  }
  begin('dsa')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(m) { begin(m as PickMode) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
