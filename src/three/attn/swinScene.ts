import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { lit, SIDE, SWIN_LAYERS, windowOf, type Windows } from './part3'

/** `step`: how many layers the signal has gone back. */
export interface SwinStatus { mode: Windows; step: number; done: boolean }
const CELL = 0.094, GAP = 0.07, RISE = 0.6, N = SIDE * SIDE
const at = (k: number, w: number) => (k - (SIDE - 1) / 2) * CELL + (w - 1.75) * GAP
const Y = (p: number) => ((SWIN_LAYERS / 2) - p) * RISE

/** Five plates of 16 x 16 patches. The top plate is the result of layer 4, the bottom plate is the picture. Each layer reads whole windows of the plate below. */
export function createSwinScene(host: HTMLElement, o: OptimOptions<SwinStatus>): OptimControls {
  let still = o.still, playing = !still, mode: Windows = 'shifted', step = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5.6, yaw: 0.6, pitch: 0.5, pitchRange: [0.05, 1.4], fit: [1.72, 1.86] }), { root } = stage
  const cells = new Cells(root, N * (SWIN_LAYERS + 1), 0.08)
  const top = tag('one patch after layer 4', 'is-focus'), names = Array.from({ length: SWIN_LAYERS }, (_, p) => tag('', 'is-focus'))
  o.labels.replaceChildren(top, ...names)
  const report = () => o.onStatus({ mode, step, done: step >= SWIN_LAYERS })

  function place() {
    const c = tint(stage), off = new Color().copy(c.muted).lerp(c.bg, 0.5)
    for (let p = 0; p <= SWIN_LAYERS; p++) {
      const on = lit(mode, p)
      for (let y = 0; y < SIDE; y++) for (let x = 0; x < SIDE; x++) {
        const k = p * N + y * SIDE + x, hit = p <= step && on(y, x)
        if (p === 0) { hit ? cells.set(k, at(x, windowOf(mode, 1, x)), Y(0), at(y, windowOf(mode, 1, y)), CELL * 0.9, 0.07, CELL * 0.9, c.amber) : cells.hide(k); continue }
        const w = CELL * (hit ? 0.88 : 0.34)   // small dots for the rest, so the plates below stay visible
        cells.set(k, at(x, windowOf(mode, p, x)), Y(p), at(y, windowOf(mode, p, y)), w, hit ? 0.06 : 0.02, w, hit ? (p === SWIN_LAYERS ? c.green : c.blue) : off)
      }
      if (p) { names[p - 1].textContent = p === SWIN_LAYERS ? 'the picture' : `after layer ${SWIN_LAYERS - p}`; paint(names[p - 1], p === SWIN_LAYERS ? c.green : c.blue) }
    }
    paint(top, c.amber)
    if (still) cells.jump()
  }
  function begin(next: Windows) {
    mode = next
    step = still ? SWIN_LAYERS : 0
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
      if (step < SWIN_LAYERS && clock > 1.2) { clock = 0; step++; place(); report() }
      sway(stage, dt, swing, 0.1)
    }
    busy = cells.move(dt || 1 / 60, 7) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(top, stage, new Vector3(0, Y(0), 0), 0, -20)
    names.forEach((el, k) => pin(el, stage, new Vector3(at(0, 0), Y(k + 1), at(0, 0)), -24, 0))
    return busy
  }
  begin('shifted')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(m) { begin(m as Windows) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
