import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { FULL_TEXT, GEMMA, held } from './part3'

export type ShelfMode = 'mixed' | 'all'
/** `n`: tokens in the text so far. */
export interface ShelfStatus { mode: ShelfMode; n: number; done: boolean }
const ROWS = 6, COLS = Math.ceil(GEMMA.layers / ROWS), STEP = 0.29, FLOOR = -0.72, HIGH = 1.5, FIRST = 1024
const X = (l: number) => (Math.floor(l / ROWS) - (COLS - 1) / 2) * STEP, Z = (l: number) => ((ROWS - 1) / 2 - (l % ROWS)) * STEP

/** One tower for each layer of Gemma 3 27B. The floor says which layer, the height says how many tokens it stores, so the volume is the memory. */
export function createShelfScene(host: HTMLElement, o: OptimOptions<ShelfStatus>): OptimControls {
  let still = o.still, playing = !still, mode: ShelfMode = 'mixed', n = FIRST, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.5, pitch: 0.42, pitchRange: [0.05, 1.3], fit: [1.95, 1.3] }), { root } = stage
  const towers = new Cells(root, GEMMA.layers, 0.05), floor = new Cells(root, 1, 0.02)
  const back = tag('10 global layers', 'is-focus'), front = tag('', 'is-focus')
  o.labels.replaceChildren(back, front)
  const report = () => o.onStatus({ mode, n, done: n >= FULL_TEXT })
  const high = (l: number) => Math.max(0.014, (held(mode === 'all', l, n) / FULL_TEXT) * HIGH)

  function place() {
    const c = tint(stage), pad = new Color().copy(c.muted).lerp(c.bg, 0.8)
    floor.set(0, 0, FLOOR - 0.03, 0, COLS * STEP + 0.12, 0.03, ROWS * STEP + 0.12, pad)
    for (let l = 0; l < GEMMA.layers; l++) {
      const h = high(l), wide = l % ROWS === ROWS - 1
      towers.set(l, X(l), FLOOR + h / 2, Z(l), 0.23, h, 0.23, wide ? c.violet : mode === 'all' ? c.pink : c.blue)
    }
    front.textContent = mode === 'all' ? '52 more global layers' : '52 local layers'
    paint(back, c.violet)
    paint(front, mode === 'all' ? c.pink : c.blue)
    if (still) { towers.jump(); floor.jump() }
  }
  function begin(next: ShelfMode) {
    mode = next
    n = still ? FULL_TEXT : FIRST
    clock = 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      clock += dt
      if (n < FULL_TEXT && clock > 0.8) { clock = 0; n *= 2; place(); report() }
      sway(stage, dt, swing, 0.1)
    }
    busy = towers.move(dt || 1 / 60, 7) || busy
    busy = floor.move(dt || 1 / 60, 9) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(back, stage, new Vector3(0, FLOOR + high(ROWS - 1), Z(ROWS - 1)), 0, -16)
    pin(front, stage, new Vector3(0, FLOOR, Z(0) + STEP * 0.7), 0, 18)
    return busy
  }
  begin('mixed')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(m) { begin(m as ShelfMode) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
