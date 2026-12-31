import { Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { CACHED, type ReadMode } from './p2'

/** `read`: how many cached tokens the new query has been compared with. */
export interface AbsorbStatus { mode: ReadMode; read: number; done: boolean }
const N = CACHED, H = 8, FLOOR = -0.6, UP = 0.14, SIDE = 0.105, BEAT = 0.7
const X = (i: number) => (i - (N - 1) / 2) * 0.54 - 0.32, Y = (h: number) => FLOOR + 0.2 + (h + 0.5) * UP

/** Six cached tokens, each a flat note and a thin position key. Naive: a tower of keys and values is rebuilt from every note. Absorbed: the query changes once and reads the notes as they are. */
export function createAbsorbScene(host: HTMLElement, o: OptimOptions<AbsorbStatus>): OptimControls {
  let still = o.still, playing = !still, mode: ReadMode = 'naive', read = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.4, pitch: 0.26, pitchRange: [-0.1, 1.2], fit: [2.05, 1.02] }), { root } = stage
  const notes = new Cells(root, N * 2, 0.08), towers = new Cells(root, N * H * 2, 0.12), ask = new Cells(root, 1, 0.14)
  const cache = tag('the cache: 512 + 64', 'is-focus'), query = tag('query', 'is-focus')
  o.labels.replaceChildren(cache, query)
  const done = () => read >= N && (still || clock >= BEAT)
  const report = () => o.onStatus({ mode, read, done: done() })
  const QX = X(N - 1) + 0.56, spot = new Vector3()

  function place() {
    const c = tint(stage)
    for (let i = 0; i < N; i++) {
      notes.set(i * 2, X(i), FLOOR + 0.05, 0, 0.44, 0.1, 0.34, c.green)
      notes.set(i * 2 + 1, X(i), FLOOR + 0.05, 0.25, 0.44, 0.1, 0.07, c.amber)
      for (let h = 0; h < H; h++) for (let s = 0; s < 2; s++) {
        const id = (i * H + h) * 2 + s
        if (mode === 'naive' && i < read) towers.set(id, X(i) + (s ? SIDE : -SIDE), Y(h), 0, 0.19, UP * 0.82, 0.3, s ? c.violet : c.blue)
        else towers.hide(id)
      }
    }
    // the query: a small block for one head, or a flat block of the note's width once the matrix is folded into it
    const flat = mode === 'absorb', at = Math.min(N - 1, Math.max(0, read - 1)), home = read === 0 || done()
    spot.set(home ? QX : X(at), home ? FLOOR + 0.5 : flat ? FLOOR + 0.3 : Y(H) + 0.12, 0)
    ask.set(0, spot.x, spot.y, 0, flat ? 0.44 : 0.19, flat ? 0.1 : 0.19, flat ? 0.34 : 0.3, c.amber)
    query.textContent = flat ? 'query, moved into note space once' : 'query'
    paint(query, c.amber)
    paint(cache, c.green)
    if (still) for (const cells of [notes, towers, ask]) cells.jump()
  }
  function begin(next: ReadMode) {
    mode = next
    read = still ? N : 0
    clock = 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      const before = done()
      clock += dt
      if (read < N && clock >= BEAT) { read++; clock = 0; place(); report() }
      if (done() !== before) { place(); report() }
      sway(stage, dt, swing)
    }
    const k = dt || 1 / 60
    busy = notes.move(k, 8) || busy
    busy = towers.move(k, 8) || busy
    busy = ask.move(k, 7) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(cache, stage, new Vector3(X(1), FLOOR, 0.3), 0, 24)
    pin(query, stage, spot, 0, -22)
    return busy
  }
  begin('naive')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(next) { begin(next as ReadMode) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
