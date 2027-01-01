import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { APART, PLACES, score, type Mark } from './part6'

/** `rows`: how many askers have their scores on the table. */
export interface DiagonalStatus { way: Mark; rows: number; done: boolean }
const GAP = 0.18, UNIT = 0.3, FLOOR = -0.3, X = (k: number) => (k - (PLACES - 1) / 2) * GAP

/** One tower for each pair of places: how well the same query and key match there. A pink tower hangs down, because its score is below 0. The green line holds all pairs that are 2 places apart. */
export function createDiagonalScene(host: HTMLElement, o: OptimOptions<DiagonalStatus>): OptimControls {
  let still = o.still, playing = !still, way: Mark = 'turn', rows = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: 0.62, pitch: 0.6, pitchRange: [0.05, 1.4], fit: [1.8, 1.5] }), { root } = stage
  const towers = new Cells(root, PLACES * PLACES, 0.08), names = [tag('place of the key'), tag('place of the query'), tag(`${APART} places apart`, 'is-focus')]
  o.labels.replaceChildren(...names)
  const report = () => o.onStatus({ way, rows, done: rows >= PLACES })

  function place() {
    const c = tint(stage), low = new Color().copy(c.blue).lerp(c.bg, 0.55), hang = new Color().copy(c.pink).lerp(c.bg, 0.25)
    for (let i = 0; i < PLACES; i++) for (let j = 0; j < PLACES; j++) {
      const at = i * PLACES + j, v = score(way, i, j), h = v * UNIT
      if (i >= rows) towers.hide(at)
      else towers.set(at, X(j), FLOOR + h / 2, X(i), GAP * 0.84, Math.max(0.012, Math.abs(h)), GAP * 0.84, i - j === APART ? c.green : v < -0.001 ? hang : new Color().copy(low).lerp(c.blue, Math.min(1, Math.max(0, v))))
    }
    names.forEach((n, k) => paint(n, k === 2 ? c.green : c.muted))
    if (still) towers.jump()
  }
  function begin(next: Mark, keep = false) {
    way = next
    rows = still || keep ? PLACES : 0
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
      if (rows < PLACES && clock > 0.28) { clock = 0; rows++; place(); report() }
      sway(stage, dt, swing)
    }
    busy = towers.move(dt || 1 / 60, 5) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(names[0], stage, new Vector3(0, FLOOR, X(PLACES) + 0.22), 0, 14)
    pin(names[1], stage, new Vector3(X(PLACES) + 0.22, FLOOR, 0), 0, 14)
    pin(names[2], stage, new Vector3(X(PLACES - 1 - APART), FLOOR + Math.max(0, score(way, PLACES - 1, PLACES - 1 - APART)) * UNIT, X(PLACES - 1)), 0, -18)
    names[2].style.opacity = rows >= PLACES ? '1' : '0'
    return busy
  }
  begin('turn')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(way) },
    choose(mode) { begin(mode as Mark, rows >= PLACES) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
