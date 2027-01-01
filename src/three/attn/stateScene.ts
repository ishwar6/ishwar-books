import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { faded, GATES, INPUTS, stateAfter, type Step } from './part4'

/** `n`: tokens read. `phase`: the state has just faded, or has just been written. */
export interface StateStatus { step: Step; n: number; phase: 'fade' | 'write'; done: boolean }
const N = INPUTS.length, FLOOR = -0.78, UNIT = 0.15, X = (i: number) => -1.45 + i * 0.3, SX = 1.25

/** Tokens pass one by one. Each one fades the single state pillar, then adds a part of its own value. Behind the pillar, thin bars keep the state after every token. */
export function createStateScene(host: HTMLElement, o: OptimOptions<StateStatus>): OptimControls {
  let still = o.still, playing = !still, step: Step = 'fixed', n = 0, phase: 'fade' | 'write' = 'write', clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.22, pitch: 0.24, pitchRange: [-0.05, 1.2], fit: [1.9, 1.1] }), { root } = stage
  const tokens = new Cells(root, N, 0.06), gates = new Cells(root, N, 0.04), state = new Cells(root, 1, 0.08), trace = new Cells(root, N, 0.04), base = new Cells(root, 1, 0.1)
  const values = INPUTS.map((v) => tag(String(v), 'is-focus')), gs = INPUTS.map(() => tag('')), top = tag('', 'is-focus'), name = tag('state h', 'is-focus')
  o.labels.replaceChildren(...values, ...gs, top, name)
  const h = () => (phase === 'fade' ? faded(step, n) : stateAfter(step, n))
  const report = () => o.onStatus({ step, n, phase, done: n >= N && phase === 'write' })

  function place() {
    const c = tint(stage), now = h()
    INPUTS.forEach((v, i) => {
      const seen = i < n, cur = i === n - 1
      tokens.set(i, X(i), FLOOR + Math.max(v, 0.15) * UNIT / 2, 0, 0.2, Math.max(v, 0.15) * UNIT, 0.2, cur ? c.amber : seen ? new Color().copy(c.violet).lerp(c.bg, 0.45) : c.muted)
      const g = GATES[step][i]
      gates.set(i, X(i), FLOOR - 0.12, 0.22, 0.22 * g + 0.02, 0.03, 0.06, cur ? c.amber : c.muted)
      gs[i].textContent = g.toFixed(2)
      gs[i].style.opacity = i < n || still ? '1' : '0.45'
      paint(values[i], c.text)
      paint(gs[i], cur ? c.amber : c.text)
      if (i < n - (phase === 'fade' ? 1 : 0)) { const t = stateAfter(step, i + 1); trace.set(i, SX - 0.62 + i * 0.09, FLOOR + t * UNIT / 2, -0.35, 0.05, Math.max(t * UNIT, 0.01), 0.05, new Color().copy(c.green).lerp(c.bg, 0.5)) }
      else trace.hide(i)
    })
    base.set(0, SX, FLOOR - 0.03, 0, 0.6, 0.05, 0.6, new Color().copy(c.muted).lerp(c.bg, 0.6))
    if (now > 0.005) state.set(0, SX, FLOOR + now * UNIT / 2, 0, 0.42, now * UNIT, 0.42, phase === 'fade' ? c.pink : c.green)
    else state.hide(0)
    top.textContent = n ? now.toFixed(2) : '0'
    paint(top, phase === 'fade' ? c.pink : c.green)
    paint(name, c.text)
    if (still) for (const cells of [tokens, gates, state, trace, base]) cells.jump()
  }
  function begin(next: Step) {
    step = next
    n = still ? N : 0
    phase = 'write'
    clock = 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing && !(n >= N && phase === 'write')) {
      clock += dt
      if (phase === 'write' && clock > 0.9) { clock = 0; n++; phase = 'fade'; place(); report() }
      else if (phase === 'fade' && clock > 0.6) { clock = 0; phase = 'write'; place(); report() }
    }
    if (playing) sway(stage, dt, swing)
    const k = dt || 1 / 60
    for (const cells of [tokens, gates, state, trace, base]) busy = cells.move(k, 7) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    values.forEach((el, i) => pin(el, stage, new Vector3(X(i), FLOOR + Math.max(INPUTS[i], 0.15) * UNIT, 0), 0, -16))
    gs.forEach((el, i) => pin(el, stage, new Vector3(X(i), FLOOR - 0.12, 0.3), 0, 16))
    pin(top, stage, new Vector3(SX, FLOOR + h() * UNIT, 0), 0, -18)
    pin(name, stage, new Vector3(SX, FLOOR - 0.05, 0.34), 0, 18)
    return busy
  }
  begin('fixed')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(step) },
    choose(mode) { begin(mode as Step) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
