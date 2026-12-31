import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { isGlobal, LAYERS, reads, T, type Pattern } from './part3'

/** `rows`: how many words the text has so far. */
export interface GridStatus { pattern: Pattern; rows: number; done: boolean }
const CELL = 0.108, GAP = 0.42, PER = (T * (T + 1)) / 2
const X = (j: number) => (j - (T - 1) / 2) * CELL, Y = (i: number) => ((T - 1) / 2 - i) * CELL, Z = (l: number) => ((LAYERS - 1) / 2 - l) * GAP
const at = (l: number, i: number, j: number) => l * PER + (i * (i + 1)) / 2 + j

/** Six layers, one plate each. A row is a word, a cell is an earlier word that it reads. The text grows downwards. */
export function createGridScene(host: HTMLElement, o: OptimOptions<GridStatus>): OptimControls {
  let still = o.still, playing = !still, pattern: Pattern = 'full', rows = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: 0.66, pitch: 0.2, pitchRange: [-0.2, 1.2], fit: [1.95, 1.62] }), { root } = stage
  const cells = new Cells(root, PER * LAYERS, 0.12)
  const front = tag('layer 1', 'is-focus'), back = tag('', 'is-focus'), newest = tag('newest word', 'is-focus')
  o.labels.replaceChildren(front, back, newest)
  const report = () => o.onStatus({ pattern, rows, done: rows >= T })

  function place() {
    const c = tint(stage)
    for (let l = 0; l < LAYERS; l++) {
      const far = isGlobal(pattern, l) && pattern === 'mixed', base = pattern === 'chosen' ? c.green : far ? c.violet : c.blue, shade = new Color().copy(base).lerp(c.bg, far ? 0 : l * 0.07)
      for (let i = 0; i < T; i++) {
        const seen = i < rows ? reads(pattern, l, i) : []
        for (let j = 0; j <= i; j++) seen.includes(j) ? cells.set(at(l, i, j), X(j), Y(i), Z(l), CELL * 0.82, CELL * 0.82, 0.07, i === rows - 1 && rows < T ? c.amber : shade) : cells.hide(at(l, i, j))
      }
    }
    back.textContent = pattern === 'mixed' ? 'layer 6: sees all' : 'layer 6'
    paint(front, pattern === 'chosen' ? c.green : c.blue)
    paint(back, pattern === 'mixed' ? c.violet : pattern === 'chosen' ? c.green : c.blue)
    paint(newest, c.amber)
    newest.style.opacity = rows < T && rows > 0 ? '1' : '0'
    if (still) cells.jump()
  }
  function begin(next: Pattern) {
    pattern = next
    rows = still ? T : 1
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
      if (rows < T && clock > 0.36) { clock = 0; rows++; place(); report() }
      sway(stage, dt, swing, 0.1)
    }
    busy = cells.move(dt || 1 / 60, 10) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const top = Y(0) + 0.1
    pin(front, stage, new Vector3(X(0), top, Z(0)), 16, -14)
    pin(back, stage, new Vector3(X(0), top, Z(LAYERS - 1)), 0, -14)
    pin(newest, stage, new Vector3(X(rows - 1) + 0.1, Y(rows - 1), Z(0)), 52, 0)
    return busy
  }
  begin('full')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(pattern) },
    choose(mode) { begin(mode as Pattern) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
