import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { quiet, ROW, VIEW, visible, type Cut } from './part3'

/** `n`: how many words the text has so far. */
export interface CutoffStatus { mode: Cut; n: number; done: boolean }
const GAP = 0.235, FLOOR = -0.62, TALL = 1.35, HEAD = 1.62, EDGE = 0.016
const X = (j: number) => (j - (ROW - 1) / 2) * GAP - 0.28

/** One quiet head while the text grows. The bars are its shares. When the window leaves the first word behind, the other words get everything. */
export function createCutoffScene(host: HTMLElement, o: OptimOptions<CutoffStatus>): OptimControls {
  let still = o.still, playing = !still, mode: Cut = 'window', n = 3, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: 0.2, pitch: 0.24, pitchRange: [-0.1, 1.2], fit: [2.02, 1.08] }), { root } = stage
  const bars = new Cells(root, ROW, 0.08), tiles = new Cells(root, ROW, 0.06), out = new Cells(root, 2, 0.06), frame = new Cells(root, 8, 0.02)
  const first = tag('first word', 'is-focus'), share = tag('', 'is-focus'), view = tag('', 'is-focus'), says = tag('', 'is-focus')
  o.labels.replaceChildren(first, share, view, says)
  const done = () => n >= ROW && clock > 0.8
  const report = () => o.onStatus({ mode, n, done: done() })
  let top = 0

  /** A flat frame on the floor around the words a to b. */
  function ring(id: number, a: number, b: number, c: Color) {
    const l = X(a) - GAP * 0.56, r = X(b) + GAP * 0.56, d = 0.27
    frame.set(id, (l + r) / 2, FLOOR, d, r - l, EDGE, EDGE, c)
    frame.set(id + 1, (l + r) / 2, FLOOR, -d, r - l, EDGE, EDGE, c)
    frame.set(id + 2, l, FLOOR, 0, EDGE, EDGE, d * 2, c)
    frame.set(id + 3, r, FLOOR, 0, EDGE, EDGE, d * 2, c)
  }
  function place() {
    const c = tint(stage), faint = new Color().copy(c.muted).lerp(c.bg, 0.55), red = new Color(stage.palette.light ? '#c62828' : '#ff7b72')
    const q = quiet(mode, n), see = visible(mode, n), loud = q.first === null
    for (let j = 0; j < ROW; j++) {
      const on = see.includes(j), h = q.share[j] * TALL
      j < n ? tiles.set(j, X(j), FLOOR - 0.03, 0, GAP * 0.84, 0.045, 0.34, on ? c.blue : faint) : tiles.hide(j)
      on ? bars.set(j, X(j), FLOOR + h / 2, 0, GAP * 0.66, h, 0.2, j === 0 ? c.blue : loud ? red : c.violet) : bars.hide(j)
    }
    const near = see.filter((j) => j > 0 || mode === 'window')
    ring(0, near[0], near[near.length - 1], c.amber)
    mode === 'keep' ? ring(4, 0, 0, c.amber) : [4, 5, 6, 7].forEach((i) => frame.hide(i))
    // the column on the right: what the ordinary words hand over together
    top = q.rest * TALL
    out.set(0, HEAD, FLOOR + top / 2, 0, 0.3, top, 0.3, loud ? red : c.violet)
    out.set(1, HEAD, FLOOR - 0.03, 0, 0.4, 0.045, 0.4, faint)
    share.textContent = loud ? '' : `${Math.round(q.first! * 100)}%`
    share.style.opacity = loud ? '0' : '1'
    first.textContent = loud ? 'first word: cut off' : 'first word'
    says.textContent = `others: ${Math.round(q.rest * 100)}%`
    view.textContent = mode === 'window' ? `window: the last ${VIEW}` : `first word + the last ${VIEW - 1}`
    paint(first, loud ? red : c.blue)
    paint(share, c.blue)
    paint(says, loud ? red : c.violet)
    paint(view, c.amber)
    if (still) for (const cells of [bars, tiles, out, frame]) cells.jump()
  }
  function begin(next: Cut) {
    mode = next
    n = still ? ROW : 3
    clock = still ? 1 : 0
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
      // longer stops just before and just after the first word leaves
      if (n < ROW && clock > (n === VIEW ? 1.9 : n === VIEW + 1 ? 2.4 : 0.8)) { clock = 0; n++; place(); report() }
      if (done() !== before) report()
      sway(stage, dt, swing)
    }
    for (const cells of [bars, tiles, out, frame]) busy = cells.move(dt || 1 / 60, 7) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const q = quiet(mode, n)
    pin(first, stage, new Vector3(X(0), FLOOR - 0.05, 0.3), 8, 20)
    pin(share, stage, new Vector3(X(0), FLOOR + (q.first ?? 0) * TALL, 0), 0, -15)
    pin(says, stage, new Vector3(HEAD, FLOOR + top, 0), -4, -16)
    const see = visible(mode, n), a = see.find((j) => j > 0) ?? 0
    pin(view, stage, new Vector3((X(a) + X(see[see.length - 1])) / 2, FLOOR, 0.3), -8, 62)
    return busy
  }
  begin('window')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(next) { begin(next as Cut) },
    setPlaying(on) { const again = on && still && done(); playing = on; still = o.still && !on; if (again) begin(mode); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
