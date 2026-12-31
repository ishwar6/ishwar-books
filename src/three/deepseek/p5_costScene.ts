import { Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { cost, CTX, type CostMode } from './p5'

/** `at`: the last context length of the calculator that the curve has reached, as an index of CTX (-1: none yet). */
export interface CostStatus { mode: CostMode; at: number; done: boolean }
const COLS = 32, STEP = 4096, WIDE = 3.3, FLOOR = -0.66, TOP = 1.42, GROW = 4.5, DEEP = 0.26
const X = (i: number) => ((i + 0.5) / COLS) * WIDE - WIDE / 2
const Z = { full: -0.36, dsa: 0.02, rest: 0.4 }

/** Three rows of columns along the context: full attention, DSA (indexer below, selected tokens on top) and the rest of the model. Heights are to scale. */
export function createCostScene(host: HTMLElement, o: OptimOptions<CostStatus>): OptimControls {
  let still = o.still, playing = !still, mode: CostMode = 'decode', clock = 0, last = ''
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: -0.5, pitch: 0.3, pitchRange: [-0.1, 1.2], fit: [2.0, 1.02] }), { root } = stage
  const cells = new Cells(root, COLS * 4, 0.08)
  const full = tag('full attention', 'is-focus'), dsa = tag('DSA', 'is-focus'), rest = tag('rest of the model'), zero = tag('0'), far = tag('128K tokens')
  o.labels.replaceChildren(full, dsa, rest, zero, far)
  const shown = () => Math.min(COLS, Math.floor((clock / GROW) * COLS + 1e-6))
  const done = () => clock >= GROW
  function report() {
    const s: CostStatus = { mode, at: CTX.filter((L) => L <= shown() * STEP).length - 1, done: done() }, key = JSON.stringify(s)
    if (key !== last) { last = key; o.onStatus(s) }
  }
  const tall = (v: number) => Math.max(0.006, (v / cost(mode, COLS * STEP).full) * TOP)

  function place() {
    const c = tint(stage), n = shown(), w = (WIDE / COLS) * 0.78
    for (let i = 0; i < COLS; i++) {
      if (i >= n) { for (let r = 0; r < 4; r++) cells.hide(i * 4 + r); continue }
      const v = cost(mode, (i + 1) * STEP), a = tall(v.full), b = tall(v.idx), m = tall(v.main), e = tall(v.rest)
      cells.set(i * 4, X(i), FLOOR + a / 2, Z.full, w, a, DEEP, c.pink)
      cells.set(i * 4 + 1, X(i), FLOOR + b / 2, Z.dsa, w, b, DEEP, c.amber)
      cells.set(i * 4 + 2, X(i), FLOOR + b + m / 2, Z.dsa, w, m, DEEP, c.green)
      cells.set(i * 4 + 3, X(i), FLOOR + e / 2, Z.rest, w, e, DEEP, c.muted)
    }
    paint(full, c.pink)
    paint(dsa, c.green)
    for (const el of [rest, zero, far]) paint(el, c.text)
    full.style.opacity = dsa.style.opacity = rest.style.opacity = n > 0 ? '1' : '0'
    if (still) cells.jump()
  }
  function begin(next: CostMode) {
    mode = next
    clock = still ? GROW : 0
    last = ''
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      if (!done()) clock = Math.min(GROW, clock + dt)
      report()
      place()
      sway(stage, dt, swing)
    }
    busy = cells.move(dt || 1 / 60, 10) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const n = Math.max(1, shown()), v = cost(mode, n * STEP)
    pin(full, stage, new Vector3(X(n - 1), FLOOR + tall(v.full), Z.full), -8, -16)
    pin(dsa, stage, new Vector3(X(n - 1), FLOOR + tall(v.idx) + tall(v.main), Z.dsa), 30, -14)
    pin(rest, stage, new Vector3(X(Math.max(0, n - 20)), FLOOR, Z.rest + DEEP), 0, 22)
    pin(zero, stage, new Vector3(-WIDE / 2, FLOOR, Z.full - DEEP), -6, -12)
    pin(far, stage, new Vector3(WIDE / 2, FLOOR, Z.rest + DEEP), -64, 26)
    return busy
  }
  begin('decode')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(m) { begin(m as CostMode) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
