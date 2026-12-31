import { Color, Vector3 } from 'three'
import { Stage, ease } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from './cells'
import { STEP_MS, TRIP_MS } from './numbers'

export interface BatchStatus { n: number; step: number; steps: number; tokens: number; ms: number; done: boolean }
const STEPS = 8, FLOW = 40, MAX = 128, SLOW = 100   // one second here is ten milliseconds on the GPU
const shape = (n: number) => (n === 1 ? [1, 1] : n === 8 ? [2, 4] : n === 64 ? [8, 8] : [8, 16])
const rnd = (i: number, k: number) => { const v = Math.sin(i * 127.1 + k * 311.7) * 43758.5; return v - Math.floor(v) }

export function createBatchScene(host: HTMLElement, o: OptimOptions<BatchStatus>): OptimControls {
  let still = o.still, playing = !still, n = 1, step = 0, clock = 0, rest = 0, chosen = false
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.5, pitch: 0.3, pitchRange: [-0.1, 1.2], fit: [2.12, 1.2] }), { root } = stage
  const memory = new Cells(root, 125), door = new Cells(root, 4, 0.08), chip = new Cells(root, 1, 0.04), flow = new Cells(root, FLOW), out = new Cells(root, MAX * STEPS)
  const names = [tag('Weights in memory', 'is-focus'), tag('Narrow door', 'is-focus'), tag('1 answer', 'is-focus')]
  o.labels.replaceChildren(...names)
  let c = tint(stage)
  const at = new Vector3()
  const report = () => o.onStatus({ n, step, steps: STEPS, tokens: step * n, ms: step * STEP_MS[n], done: step >= STEPS })

  function paintAll() {
    c = tint(stage)
    for (let i = 0; i < 125; i++) memory.set(i, -1.42 + ((i % 5) - 2) * 0.17, ((Math.floor(i / 5) % 5) - 2) * 0.17, (Math.floor(i / 25) - 2) * 0.17, 0.145, 0.145, 0.145, new Color().copy(c.blue).lerp(c.bg, 0.12 + 0.3 * rnd(i, 1)))
    const wall = new Color().copy(c.muted).lerp(c.bg, 0.45)
    ;[[0, 0.42, 1.2, 0.6], [0, -0.42, 1.2, 0.6]].forEach(([, y], i) => door.set(i, -0.62, y, 0, 0.07, 0.64, 1.1, wall))
    ;[0.34, -0.34].forEach((z, i) => door.set(2 + i, -0.62, 0, z, 0.07, 0.24, 0.42, wall))
    names.forEach((el, i) => paint(el, [c.blue, c.text, c.green][i]))
    lanes()
    if (still) { [memory, door, chip, out].forEach((x) => x.jump()) }
  }
  function lanes() {
    const [rows, deep] = shape(n), gap = n === 128 ? 0.125 : 0.15, size = n === 1 ? 0.17 : n === 8 ? 0.15 : 0.1
    for (let i = 0; i < MAX; i++) for (let t = 0; t < STEPS; t++) {
      const k = i * STEPS + t
      if (i >= n || t >= step) { out.hide(k); continue }
      const y = (Math.floor(i / deep) - (rows - 1) / 2) * (n === 8 ? 0.3 : gap), z = ((i % deep) - (deep - 1) / 2) * (n === 8 ? 0.24 : gap)
      out.set(k, 0.34 + t * 0.19, y, z, size * 1.15, size, size, new Color().copy(c.green).lerp(c.bg, t === step - 1 ? 0 : 0.18 + 0.3 * rnd(i, 3)))
    }
    names[2].textContent = n === 1 ? '1 answer' : `${n} answers`
  }
  function begin(next = n) {
    n = next
    step = still ? STEPS : 0
    clock = rest = 0
    lanes()
    report()
    if (still) out.jump()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    const real = STEP_MS[n] / 1000 * SLOW, trip = Math.min(TRIP_MS, STEP_MS[n]) / 1000 * SLOW
    if (playing) {
      if (step < STEPS) {
        clock += dt
        if (clock >= real) { clock -= real; step++; lanes(); report() }
      } else if ((rest += dt) > 3) { if (chosen) begin(); else begin(n === 1 ? 8 : n === 8 ? 64 : n === 64 ? 128 : 1) }
      sway(stage, dt, swing)
    }
    // the same forty pieces of weight make the same trip in every step
    const going = step < STEPS && !still
    for (let i = 0; i < FLOW; i++) {
      const t = going ? (clock / trip) * 1.35 - 0.35 * (i / FLOW) : -1
      if (t <= 0 || t >= 1) { flow.set(i, t >= 1 ? 0.02 : -1, 0, 0, 0, 0, 0, c.blue); continue }
      const y0 = (rnd(i, 5) - 0.5) * 0.7, z0 = (rnd(i, 6) - 0.5) * 0.7, y1 = (rnd(i, 7) - 0.5) * 0.14, z1 = (rnd(i, 8) - 0.5) * 0.16, y2 = (rnd(i, 9) - 0.5) * 0.9, z2 = (rnd(i, 10) - 0.5) * 0.9
      const a = t < 0.5 ? ease(t * 2) : ease(t * 2 - 1), from = t < 0.5
      at.set(from ? -1 + a * 0.38 : -0.62 + a * 0.6, from ? y0 + (y1 - y0) * a : y1 + (y2 - y1) * a, from ? z0 + (z1 - z0) * a : z1 + (z2 - z1) * a)
      flow.set(i, at.x, at.y, at.z, 0.075, 0.075, 0.075, c.blue)
    }
    // the chip glows while it computes: a little for one answer, a lot for many
    const work = going ? Math.min(1, clock / trip) * (0.12 + 0.88 * (Math.log2(n) / 7)) : 0
    chip.set(0, 0.06, 0, 0, 0.05, 1.12, n === 128 ? 2.05 : 1.2, new Color().copy(c.muted).lerp(c.bg, 0.55).lerp(c.amber, work))
    const k = dt || 1 / 60
    flow.move(k, 60)
    for (const x of [memory, door, chip, out]) busy = x.move(k) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(names[0], stage, new Vector3(-1.5, -0.52, 0), 0, 26)
    pin(names[1], stage, new Vector3(-0.62, 0.84, 0), 0, -14)
    pin(names[2], stage, new Vector3(1.05, n === 1 ? 0.3 : n === 8 ? 0.48 : 0.8, 0))
    return busy
  }
  paintAll()
  begin(still ? 64 : 1)
  stage.start((dt) => update(Math.max(0, dt)), paintAll)
  return {
    again() { begin() },
    choose(mode) { chosen = true; begin(Number(mode)) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && step >= STEPS) begin(); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
