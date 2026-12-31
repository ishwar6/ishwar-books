import { Color, MeshStandardMaterial, Vector3 } from 'three'
import { Stage, ease } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from './cells'
import { FILLS, H100, LLAMA_GB, READ_ALL_MS } from './numbers'

export type ChipView = 'sizes' | 'step'
export interface ChipStatus { view: ChipView; fills: number; done: boolean }
const SIDE = 1.4, SLOW = 1000, MOVING = 24, FLIGHT = 0.7, NX = 17, NZ = FILLS / NX   // one second here is one millisecond on the GPU
/** The side of a cube that holds so many GB, on the scale where 80 GB is the large cube. */
const side = (gb: number) => SIDE * Math.cbrt(gb / H100.hbm)
const LAYER = SIDE * (LLAMA_GB / H100.hbm), FLOOR = -SIDE / 2, CX = -0.72
const rnd = (i: number, k: number) => { const v = Math.sin(i * 127.1 + k * 311.7) * 43758.5; return v - Math.floor(v) }

/** Every volume is to scale. In a step, the weights pass through the chip in portions as large as all its own memory. */
export function createChipScene(host: HTMLElement, o: OptimOptions<ChipStatus>): OptimControls {
  let still = o.still, playing = !still, view: ChipView = 'step', clock = 0, rest = 0, fills = 0
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.42, pitch: 0.24, pitchRange: [-0.1, 1.2], fit: [1.85, 1.05] }), { root } = stage
  const shell = new Cells(root, 1, 0.02), weights = new Cells(root, FILLS, 0.03), l2 = new Cells(root, 1, 0.06), sms = new Cells(root, H100.sms, 0.06), board = new Cells(root, 1, 0.02), flow = new Cells(root, MOVING, 0.06)
  for (const [cells, opacity] of [[shell, 0.13], [board, 0.16]] as const) {
    const m = cells.mesh.material as MeshStandardMaterial
    m.transparent = true
    m.opacity = opacity
    m.depthWrite = false
  }
  const names = [tag('HBM, 80 GB', 'is-focus'), tag('Weights, 16.1 GB', 'is-focus'), tag('L2 cache, 50 MB', 'is-focus'), tag('132 SMs, 0.5 MB each', 'is-focus')]
  o.labels.replaceChildren(...names)
  let c = tint(stage)
  const spot = (i: number): [number, number] => [1.08 + ((i % 11) - 5) * 0.085, (Math.floor(i / 11) - 5.5) * 0.085]
  const home = (i: number): [number, number] => [CX + ((i % NX) - (NX - 1) / 2) * (SIDE / NX), (Math.floor(i / NX) - (NZ - 1) / 2) * (SIDE / NZ)]
  const report = () => o.onStatus({ view, fills, done: fills >= FILLS })

  function colours() {
    for (let i = 0; i < FILLS; i++) {
      const [x, z] = home(i)
      weights.set(i, x, FLOOR + LAYER / 2, z, SIDE / NX * 0.94, LAYER, SIDE / NZ * 0.96, new Color().copy(view === 'step' && i < fills ? c.amber : c.blue).lerp(c.bg, 0.12 + 0.16 * rnd(i, 1)))
    }
  }
  function paintAll() {
    c = tint(stage)
    shell.set(0, CX, 0, 0, SIDE, SIDE, SIDE, c.text)
    board.set(0, 1.08, 0, -0.03, 1.02, 1.1, 0.01, c.text)
    const a = side(H100.l2), b = side(H100.onSm)
    l2.set(0, 0.36, 0, 0, a, a, a, c.violet)
    for (let i = 0; i < H100.sms; i++) sms.set(i, ...spot(i), 0, b, b, b, c.green)
    names.forEach((el, i) => paint(el, [c.text, c.blue, c.violet, c.green][i]))
    colours()
    for (const x of [shell, board, l2, sms]) x.jump()
    if (still) weights.jump()
  }
  function begin(next = view) {
    view = next
    clock = rest = 0
    fills = view === 'step' && still ? FILLS : 0
    colours()
    if (still) weights.jump()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }, total = READ_ALL_MS / 1000 * SLOW
  function update(dt: number) {
    let busy = (playing && view === 'step') || stage.dragging
    if (playing) {
      if (view === 'step') {
        clock += dt
        const n = Math.min(FILLS, Math.floor((clock / total) * FILLS))
        if (n !== fills) { fills = n; colours(); report() }
        if (clock > total + 3.5) begin()
      }
      sway(stage, dt, swing)
      busy = true
    }
    // each travelling piece is as large as all the memory on the chip; it goes to the L2 cache and then to the SMs
    const piece = side(0.118)
    for (let i = 0; i < MOVING; i++) {
      const gap = FLIGHT / MOVING, turn = Math.floor((clock - i * gap) / FLIGHT), leave = turn * FLIGHT + i * gap, t = (clock - leave) / FLIGHT
      if (view !== 'step' || still || clock < i * gap || leave >= total) { flow.set(i, 0, 0, 0, 0, 0, 0, c.amber); continue }
      const [x, z] = home(Math.min(FILLS - 1, Math.floor((leave / total) * FILLS))), [sx, sy] = spot((turn * MOVING + i) * 37 % H100.sms)
      const a = t < 0.6 ? ease(t / 0.6) : 1, b = t < 0.6 ? 0 : ease((t - 0.6) / 0.4), y = FLOOR + LAYER, s = piece * (1 - 0.8 * b)
      flow.set(i, x + (0.36 - x) * a + (sx - 0.36) * b, y * (1 - a) + Math.sin(a * Math.PI) * 0.18 + sy * b, z * (1 - a), s, s, s, c.amber)
    }
    flow.jump()
    const k = dt || 1 / 60
    busy = weights.move(k, 14) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(names[0], stage, new Vector3(CX, SIDE / 2, 0), 0, -20)
    pin(names[1], stage, new Vector3(CX, FLOOR, SIDE / 2), 0, 18)
    pin(names[2], stage, new Vector3(0.36, -0.1, 0), -8, 22)
    pin(names[3], stage, new Vector3(1.08, -0.56, 0), 0, 20)
    return busy
  }
  paintAll()
  begin()
  stage.start((dt) => update(Math.max(0, dt)), paintAll)
  return {
    again() { begin() },
    choose(mode) { begin(mode as ChipView) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && still !== o.still) begin(); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
