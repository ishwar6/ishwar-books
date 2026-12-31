import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { MODELS, type ModelId } from './p1'

/** `lit`: how many tiles work on the token now. `phase`: the floor is laid, the model reads, the model writes. */
export interface FloorStatus { model: ModelId; lit: number; phase: 'store' | 'read' | 'write'; done: boolean }

const MAX = 1600, SIDE = 40, PITCH = 0.05, TILE = 0.042, FLAT = 0.012, TALL = 0.26, LAY = 0.9, STEP = 1.6
const TABLES = 196, TCOLS = 14

/** A fixed order of the numbers 0..n-1 that looks random, so the same tiles rise every time. */
function shuffled(n: number) {
  const a = Array.from({ length: n }, (_, i) => i)
  let seed = 20250120
  for (let i = n - 1; i > 0; i--) {
    seed = (seed * 1664525 + 1013904223) >>> 0
    const j = seed % (i + 1)
    ;[a[i], a[j]] = [a[j], a[i]]
  }
  return a
}

/** Each tile is one billion parameters. One token arrives, and only the tiles that work on it rise. */
export function createFloorScene(host: HTMLElement, o: OptimOptions<FloorStatus>): OptimControls {
  let still = o.still, playing = !still, model: ModelId = 'v3', clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.5, pitch: 0.62, pitchRange: [0.2, 1.35], fit: [1.5, 0.98] }), { root } = stage
  const floor = new Cells(root, MAX, 0.2), tables = new Cells(root, TABLES, 0.2)
  const name = tag('', 'is-focus'), up = tag('', 'is-focus'), side = tag('lookup tables: 196B', 'is-focus')
  o.labels.replaceChildren(name, up, side)
  let order = shuffled(MODELS[model].total), rank = new Int32Array(MAX)

  const two = () => MODELS[model].read !== undefined
  const end = () => LAY + (two() ? STEP * 2 : STEP)
  const done = () => clock >= end()
  const phase = (): FloorStatus['phase'] => (clock < LAY ? 'store' : two() && clock < LAY + STEP ? 'read' : 'write')
  const lit = () => { const m = MODELS[model], p = phase(); return p === 'store' ? 0 : p === 'read' ? m.read! : m.active }
  const report = () => o.onStatus({ model, lit: lit(), phase: phase(), done: done() })

  /** The floor is a block of `cols` tiles in a row. The lookup tables of V4.1 stand to its right. */
  function shape() {
    const m = MODELS[model], cols = Math.ceil(Math.sqrt(m.total)), rows = Math.ceil(m.total / cols)
    const wide = cols + (m.tables ? 2 + TCOLS : 0)
    return { cols, rows, x0: -((wide - 1) / 2) * PITCH, z0: -((rows - 1) / 2) * PITCH, tx0: (-(wide - 1) / 2 + cols + 2) * PITCH }
  }
  function place() {
    const c = tint(stage), m = MODELS[model], { cols, x0, z0, tx0 } = shape(), n = lit()
    const idle = new Color().copy(c.blue).lerp(c.bg, c.light ? 0.5 : 0.62), table = new Color().copy(c.violet).lerp(c.bg, c.light ? 0.45 : 0.55)
    for (let i = 0; i < MAX; i++) {
      if (i >= m.total) { floor.hide(i); continue }
      const x = x0 + (i % cols) * PITCH, z = z0 + Math.floor(i / cols) * PITCH, on = rank[i] < n
      const h = on ? TALL : FLAT
      floor.set(i, x, h / 2, z, TILE, h, TILE, on ? c.amber : idle)
    }
    for (let i = 0; i < TABLES; i++) {
      if (!m.tables) { tables.hide(i); continue }
      tables.set(i, tx0 + (i % TCOLS) * PITCH, FLAT / 2, -((TCOLS - 1) / 2) * PITCH + Math.floor(i / TCOLS) * PITCH, TILE, FLAT, TILE, table)
    }
    name.textContent = `${m.short}: ${m.total.toLocaleString('en-US')} tiles`
    up.textContent = n ? `${n} work on this token` : ''
    up.style.opacity = n ? '1' : '0'
    side.style.opacity = m.tables ? '1' : '0'
    paint(name, c.text); paint(up, c.amber); paint(side, c.violet)
    if (still) { floor.jump(); tables.jump() }
  }
  function begin(next: ModelId) {
    model = next
    order = shuffled(MODELS[model].total)
    rank = new Int32Array(MAX).fill(MAX)
    order.forEach((tile, k) => { rank[tile] = k })
    clock = still ? end() : 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = stage.dragging
    if (playing && !done()) {
      const before = phase()
      clock += dt
      if (phase() !== before || done()) { place(); report() }
      busy = true
    }
    if (playing) { sway(stage, dt, swing, 0.04); busy = busy || !done() }
    const k = dt || 1 / 60
    busy = floor.move(k, 6) || busy
    busy = tables.move(k, 6) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const { rows, tx0 } = shape(), back = -(rows / 2) * PITCH
    pin(name, stage, new Vector3(0, 0, -back + 0.06), 0, 22)
    pin(up, stage, new Vector3(0, TALL + 0.1, back), 0, -18)
    pin(side, stage, new Vector3(tx0 + ((TCOLS - 1) / 2) * PITCH, 0.06, -(TCOLS / 2) * PITCH), 0, -18)
    return busy
  }
  begin((o.first as ModelId) || 'v3')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(model) },
    choose(mode) { begin(mode as ModelId) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
