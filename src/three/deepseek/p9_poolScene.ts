import { Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { BLOCK_BYTES, CUBE_BLOCKS, MAX_CUBES, POOL, SLOT_BYTES, type PoolMode } from './p9'

/** `shown`: how many cubes of 64 blocks stand in the pool now. */
export interface PoolStatus { mode: PoolMode; shown: number; done: boolean }
const SIDE = 0.2, GAP = 0.03, PITCH = SIDE + GAP, FLOOR = -0.5, NX = 8, NZ = 4
const SLOT_H = SIDE * SLOT_BYTES / (CUBE_BLOCKS * BLOCK_BYTES)   // the same footprint as a cube, so the height is the ratio of the bytes
const X0 = -1.1, SLOT_X = X0 + (NX - 1) * PITCH + 0.5
const at = (i: number) => ({ x: X0 + (i % NX) * PITCH, z: (Math.floor(i / NX) % NZ - (NZ - 1) / 2) * PITCH, y: FLOOR + SIDE / 2 + Math.floor(i / (NX * NZ)) * PITCH })

/** Two pools of GPU cache memory to one scale: paged blocks that grow with the context, and one fixed state slot. */
export function createPoolScene(host: HTMLElement, o: OptimOptions<PoolStatus>): OptimControls {
  let still = o.still, playing = !still, mode: PoolMode = 'c131k', shown = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 4.3, yaw: -0.5, pitch: 0.42, pitchRange: [0.1, 1.3], fit: [1.45, 1.0] }), { root } = stage
  const cubes = new Cells(root, MAX_CUBES, 0.08), slot = new Cells(root, 1, 0.08)
  const blocks = tag('block pool', 'is-focus'), state = tag('state slot: 3.32 MiB', 'is-focus')
  o.labels.replaceChildren(blocks, state)
  const done = () => shown >= POOL[mode].cubes
  const report = () => o.onStatus({ mode, shown, done: done() })

  function place() {
    const c = tint(stage)
    for (let i = 0; i < MAX_CUBES; i++) {
      const p = at(i)
      if (i < shown) cubes.set(i, p.x, p.y, p.z, SIDE, SIDE, SIDE, c.blue)
      else cubes.hide(i)
    }
    slot.set(0, SLOT_X, FLOOR + SLOT_H / 2, 0, SIDE, SLOT_H, SIDE, c.amber)
    paint(blocks, c.blue)
    paint(state, c.amber)
    if (still) { cubes.jump(); slot.jump() }
  }
  function begin(next: PoolMode) {
    mode = next
    shown = still ? POOL[mode].cubes : Math.min(shown, POOL[mode].cubes, 1)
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
      const total = POOL[mode].cubes, beat = total > 16 ? 0.012 : 0.16
      if (!done() && clock >= beat) { shown = Math.min(total, shown + Math.max(1, Math.floor(clock / beat))); clock = 0; place(); report() }
      sway(stage, dt, swing)
    }
    const k = dt || 1 / 60
    busy = cubes.move(k, 10) || busy
    busy = slot.move(k, 10) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const rows = Math.ceil(Math.max(1, shown) / (NX * NZ))
    pin(blocks, stage, new Vector3(X0 + (NX - 1) * PITCH / 2, FLOOR + rows * PITCH, 0), 0, -20)
    pin(state, stage, new Vector3(SLOT_X, FLOOR + SLOT_H, 0), 0, -22)
    return busy
  }
  begin((o.first as PoolMode) in POOL ? (o.first as PoolMode) : mode)
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { shown = 0; begin(mode) },
    choose(next) { begin(next as PoolMode) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
