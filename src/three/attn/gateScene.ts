import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { gated, gateShares, headOut, OPEN, VALUES, WORDS, type Gate } from './part4'

/** `step` 0: the shares. 1: the mix, as it is. 2: after the way out (parking, or the gate). */
export interface GateStatus { gate: Gate; step: number; done: boolean }
const N = WORDS.length, FLOOR = -0.72, TALL = 1.35, X = (i: number) => -1.47 + i * 0.39, OUT = [0.7, 1.34], ZERO = -0.12, UNIT = 0.17, DOOR = -1
const WAIT = [1.5, 2.2]
export const two = (v: number) => String(+v.toFixed(2)).replace('-', '−')

/** Left: how one head shares its attention over five words. Right: the two numbers that the head hands on, with a gate below each. */
export function createGateScene(host: HTMLElement, o: OptimOptions<GateStatus>): OptimControls {
  let still = o.still, playing = !still, gate: Gate = 'none', step = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: -0.2, pitch: 0.2, pitchRange: [-0.05, 1.2], fit: [1.72, 1.34] }), { root } = stage
  const shares = new Cells(root, N, 0.06), floor = new Cells(root, 2, 0.02), full = new Cells(root, 2, 0.04), kept = new Cells(root, 2, 0.06), doors = new Cells(root, 4, 0.05), bits = new Cells(root, N, 0.2)
  const words = WORDS.map((w) => tag(w)), pct = WORDS.map(() => tag('')), out = [tag('', 'is-focus'), tag('', 'is-focus')], open = [tag(''), tag('')]
  const left = tag('attention', 'is-focus'), right = tag('output', 'is-focus'), valve = tag('gates', 'is-focus')
  o.labels.replaceChildren(...words, ...pct, ...out, ...open, left, right, valve)
  const report = () => o.onStatus({ gate, step, done: step === 2 })

  function place() {
    const c = tint(stage), a = gateShares(gate, step === 2), raw = step === 0 ? [0, 0] : headOut(gate, gate === 'none' && step === 2), now = step === 0 ? [0, 0] : gated(gate, step === 2)
    const ghost = new Color().copy(c.muted).lerp(c.bg, 0.72), hasGate = gate !== 'none', parked = gate === 'none' && step === 2
    WORDS.forEach((_, i) => {
      const h = a[i] * TALL, hot = parked && i === 0
      shares.set(i, X(i), FLOOR + h / 2, 0, 0.25, h, 0.25, hot ? c.pink : c.blue)
      pct[i].textContent = `${Math.round(a[i] * 100)}%`
      paint(pct[i], hot ? c.pink : c.blue)
      paint(words[i], c.text)
    })
    floor.set(0, X(2), FLOOR - 0.02, 0, 1.94, 0.025, 0.4, ghost)
    floor.set(1, (OUT[0] + OUT[1]) / 2, ZERO, 0, 1.12, 0.02, 0.4, ghost)
    OUT.forEach((x, d) => {
      // the ghost keeps the output before the way out, the solid part is what the head hands on
      const before = step === 2 ? headOut(gate, false)[d] : raw[d]
      if (step === 2 && Math.abs(before - now[d]) > 0.05) full.set(d, x, ZERO + (before * UNIT) / 2, -0.16, 0.34, Math.abs(before) * UNIT, 0.03, ghost)
      else full.hide(d)
      if (step > 0) kept.set(d, x, ZERO + (now[d] * UNIT) / 2, 0, 0.27, Math.max(0.012, Math.abs(now[d]) * UNIT), 0.27, c.green)
      else kept.hide(d)
      out[d].textContent = two(now[d])
      out[d].style.opacity = step ? '1' : '0'
      paint(out[d], c.green)
      // a gate: a track, and the part of it that is open
      const g = step === 2 ? OPEN[gate][d] : 1, y = DOOR
      if (hasGate) {
        doors.set(d * 2, x, y, 0, 0.46, 0.07, 0.08, ghost)
        doors.set(d * 2 + 1, x - 0.23 + (0.46 * g) / 2, y, 0.03, 0.46 * g, 0.075, 0.1, c.amber)
      } else { doors.hide(d * 2); doors.hide(d * 2 + 1) }
      open[d].textContent = hasGate ? `× ${g}` : ''
      open[d].style.opacity = hasGate ? '1' : '0'
      paint(open[d], c.amber)
    })
    paint(left, c.blue)
    paint(right, c.green)
    paint(valve, c.amber)
    valve.style.opacity = hasGate ? '1' : '0'
    if (still) for (const cells of [shares, floor, full, kept, doors, bits]) cells.jump()
  }
  /** While the shares are mixed, a part of every word flies to the output. Its size is the share. */
  function fly(t: number) {
    const c = tint(stage), a = gateShares(gate, false)
    for (let i = 0; i < N; i++) {
      const k = Math.min(1, Math.max(0, t * 1.5 - i * 0.08)), h = FLOOR + a[i] * TALL
      if (still || step !== 0 || t < 0.35 || k >= 1 || VALUES[i].every((v) => !v)) { bits.hide(i); continue }
      bits.set(i, X(i) + (1.02 - X(i)) * k, h + (ZERO - h) * k + Math.sin(k * Math.PI) * 0.5, 0.2, a[i] * 0.5, a[i] * 0.5, a[i] * 0.5, c.violet)
    }
  }
  function begin(next: Gate) {
    gate = next
    step = still ? 2 : 0
    clock = 0
    place()
    fly(0)
    if (still) bits.jump()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing && step < 2) {
      clock += dt
      fly(clock / WAIT[0])
      if (clock > WAIT[step]) { clock = 0; step++; place(); fly(1); report() }
    }
    if (playing) sway(stage, dt, swing)
    const k = dt || 1 / 60
    for (const cells of [shares, floor, full, kept, doors]) busy = cells.move(k, 4.5) || busy
    busy = bits.move(k, 14) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const a = gateShares(gate, step === 2), now = gated(gate, step === 2)
    words.forEach((el, i) => pin(el, stage, new Vector3(X(i), FLOOR, 0.16), 0, 15))
    pct.forEach((el, i) => pin(el, stage, new Vector3(X(i), FLOOR + a[i] * TALL, 0), 0, -14))
    out.forEach((el, d) => pin(el, stage, new Vector3(OUT[d], ZERO + now[d] * UNIT, 0), 0, now[d] < 0 ? 18 : -18))
    open.forEach((el, d) => pin(el, stage, new Vector3(OUT[d], DOOR, 0), 0, 17))
    pin(left, stage, new Vector3(X(2), 1.16, 0), 0, 0)
    pin(right, stage, new Vector3((OUT[0] + OUT[1]) / 2, 1.16, 0), 0, 0)
    pin(valve, stage, new Vector3(0.04, DOOR, 0), 0, 19)
    return busy
  }
  begin('none')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(gate) },
    choose(m) { begin(m as Gate) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
