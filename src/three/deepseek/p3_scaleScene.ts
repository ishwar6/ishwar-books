import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { OUT_ROW, OUT_TILE, ROWS, TILES, type Group } from './p3'

export interface ScaleStatus { group: Group; done: boolean }
const FLOOR = -0.42, RISE = 0.7, SPREAD = 2.6
const X = (c: number) => (c - (TILES - 1) / 2) * 0.44, Z = (r: number) => (r - (ROWS - 1) / 2) * 0.17

/** One outlier in a matrix of FP8 numbers. The plates that share its scale are pressed flat. */
export function createScaleScene(host: HTMLElement, o: OptimOptions<ScaleStatus>): OptimControls {
  let still = o.still, playing = !still, group: Group = 'tensor', clock = 0, told = false
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.5, pitch: 0.52, pitchRange: [0.1, 1.3], fit: [2.45, 1.3] }), { root } = stage
  const plates = new Cells(root, ROWS * TILES, 0.1), tower = new Cells(root, 1, 0.06)
  const big = tag('outlier: 100,000', 'is-focus'), rows = tag('rows = tokens', ''), cols = tag('8 tiles of 128 channels', '')
  o.labels.replaceChildren(big, rows, cols)
  const shares = (r: number, c: number) => group === 'tensor' || (c === OUT_TILE && (group === 'block' || r === OUT_ROW))
  const far = (r: number, c: number) => Math.hypot(X(c) - X(OUT_TILE), Z(r) - Z(OUT_ROW))
  const reach = () => Math.max(0, clock - RISE) * SPREAD
  const done = () => reach() > 3.4

  function place() {
    const c = tint(stage), fine = new Color().copy(c.blue).lerp(c.bg, 0.25), hurt = new Color().copy(c.pink).lerp(c.bg, 0.15)
    for (let r = 0; r < ROWS; r++) for (let k = 0; k < TILES; k++) {
      const flat = shares(r, k) && far(r, k) <= reach()
      plates.set(r * TILES + k, X(k), FLOOR + (flat ? 0.012 : 0.06), Z(r), 0.4, flat ? 0.024 : 0.12, 0.135, flat ? hurt : fine)
    }
    const h = 1.15 * Math.min(1, clock / RISE + 0.02)
    tower.set(0, X(OUT_TILE) - 0.1, FLOOR + 0.12 + h / 2, Z(OUT_ROW), 0.09, h, 0.09, c.amber)
    paint(big, c.amber); paint(rows, c.muted); paint(cols, c.muted)
    if (still) { plates.jump(); tower.jump() }
  }
  function begin(next: Group) {
    group = next
    clock = still ? 9 : 0
    told = false
    place()
    o.onStatus({ group, done: done() })
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = (playing && !done()) || stage.dragging
    if (playing && !done()) { clock += dt; place(); sway(stage, dt, swing) }
    if (done() && !told) { told = true; o.onStatus({ group, done: true }) }
    const k = dt || 1 / 60
    busy = plates.move(k, 7) || busy
    busy = tower.move(k, 7) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(big, stage, new Vector3(X(OUT_TILE) - 0.1, FLOOR + 1.36, Z(OUT_ROW)), 0, -8)
    pin(rows, stage, new Vector3(X(0) - 0.3, FLOOR, Z(ROWS - 1) + 0.16), 0, 14)
    pin(cols, stage, new Vector3(X(TILES - 1) - 0.4, FLOOR, Z(ROWS - 1) + 0.16), 0, 14)
    return busy
  }
  begin('tensor')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(group) },
    choose(mode) { begin(mode as Group) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
