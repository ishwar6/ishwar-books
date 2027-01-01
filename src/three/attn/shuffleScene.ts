import { Color, Vector3 } from 'three'
import { approach, Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { AFTER, ANSWER, BEFORE, TRIO, type MaskMode } from './part1'

export interface ShuffleStatus { mode: MaskMode; shuffled: boolean }
const GAP = 0.98, FLOOR = -0.62, HIGH = 0.95, LANE = [0.5, 0, -0.5], WAIT = [2.2, 0.5, 1, 3.4]

/** Three words change places. Without a mask each answer moves along unchanged; with the causal mask the answers change. */
export function createShuffleScene(host: HTMLElement, o: OptimOptions<ShuffleStatus>): OptimControls {
  let still = o.still, playing = !still, mode: MaskMode = 'free', step = 0, clock = 0, chosen = false   // step 0 first order, 1 step aside, 2 walk, 3 new order
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: -0.3, pitch: 0.24, pitchRange: [-0.1, 1.2], fit: [1.7, 1.12] }), { root } = stage
  const tiles = new Cells(root, 6, 0.12), bars = new Cells(root, 6, 0.08), plates = new Cells(root, 3, 0.1)
  const words = TRIO.map((t) => tag(t.word, 'is-focus')), marks = TRIO.flatMap(() => [tag('', 'is-focus'), tag('', 'is-focus')]), places = ['place 1', 'place 2', 'place 3'].map((t) => tag(t))
  o.labels.replaceChildren(...places, ...words, ...marks)
  const spot = TRIO.map(() => new Vector3()), want = TRIO.map(() => new Vector3()), tall = TRIO.map(() => [0, 0])
  const report = () => o.onStatus({ mode, shuffled: step === 3 })
  const value = () => ANSWER[mode][step === 3 ? 1 : 0]

  function place() {
    const c = tint(stage), hue = [c.green, c.amber, c.violet], order = step >= 2 ? AFTER : BEFORE
    TRIO.forEach((t, w) => {
      const x = (order.indexOf(w) - 1) * GAP, z = step === 1 || step === 2 ? LANE[w] : 0
      want[w].set(x, 0, z)
      plates.set(w, x, FLOOR - 0.2, z, 0.72, 0.05, 0.5, new Color().copy(hue[w]).lerp(c.bg, 0.72))
      for (const d of [0, 1]) {
        const h = Math.max(0.02, value()[w][d] * HIGH), at = x + (d - 0.5) * 0.3
        tiles.set(w * 2 + d, at, FLOOR - 0.08, z + 0.02, 0.24, 0.16, 0.24, t.x[d] ? c.blue : new Color().copy(c.blue).lerp(c.bg, 0.84))
        bars.set(w * 2 + d, at, FLOOR + 0.06 + h / 2, z, 0.24, h, 0.24, new Color().copy(hue[w]).lerp(c.bg, d ? 0.3 : 0))
        tall[w][d] = h
        marks[w * 2 + d].textContent = value()[w][d].toFixed(2)
        paint(marks[w * 2 + d], hue[w])
      }
      paint(words[w], hue[w])
    })
    places.forEach((p) => paint(p, c.muted))
    if (still) { tiles.jump(); bars.jump(); plates.jump(); spot.forEach((s, i) => s.copy(want[i])) }
  }
  function begin(next: MaskMode) {
    mode = next
    step = still ? 3 : 0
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
      if (clock > WAIT[step]) {
        if (step === 3) begin(chosen ? mode : mode === 'free' ? 'causal' : 'free')
        else { step++; clock = 0; place(); report() }
      }
      sway(stage, dt, swing)
    }
    const k = dt || 1 / 60
    for (const cells of [tiles, bars, plates]) busy = cells.move(k, 7) || busy
    spot.forEach((s, i) => s.lerp(want[i], approach(k, 7)))
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    TRIO.forEach((_, w) => {
      pin(words[w], stage, new Vector3(spot[w].x, FLOOR - 0.24, spot[w].z + 0.2), 0, 18)
      for (const d of [0, 1]) pin(marks[w * 2 + d], stage, new Vector3(spot[w].x + (d - 0.5) * 0.34, FLOOR + 0.06 + tall[w][d], spot[w].z), 0, -13)
    })
    places.forEach((p, i) => pin(p, stage, new Vector3((i - 1) * GAP, FLOOR - 0.24, 0.2), 0, 52))
    return busy
  }
  begin('free')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(next) { chosen = true; begin(next as MaskMode) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && step === 3) begin(mode); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
