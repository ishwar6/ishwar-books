import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { COPIES, EXPERT_LOAD, GPUS, gpuLoads, MEAN, PLACE, type LbMode } from './p9'

export interface LbStatus { mode: LbMode; done: boolean }
const FLOOR = -0.6, TALL = 1.3 / 100, DX = 0.58, W = 0.3, BEAT = 1.1
const X = (g: number) => (g - (GPUS - 1) / 2) * DX
/** One box for each copy an expert can have: expert 0 has 4, expert 6 has 2, the others 1. */
const PIECES = EXPERT_LOAD.flatMap((_, e) => Array.from({ length: COPIES.copies[e] }, (_, k) => ({ e, k })))

/** One expert layer on 4 GPUs. A box is the tokens that one copy of an expert must process; a stack is the load of one GPU. */
export function createEplbScene(host: HTMLElement, o: OptimOptions<LbStatus>): OptimControls {
  let still = o.still, playing = !still, mode: LbMode = 'one', clock = 0
  const stage = new Stage(host, { fov: 30, distance: 4.5, yaw: -0.3, pitch: 0.3, pitchRange: [0.05, 1.2], fit: [1.6, 1.0] }), { root } = stage
  const boxes = new Cells(root, PIECES.length, 0.06), line = new Cells(root, 1, 0.02)
  const tops = Array.from({ length: GPUS }, () => tag('', 'is-focus')), names = Array.from({ length: GPUS }, (_, g) => tag(`GPU ${g}`)), mean = tag(`average ${MEAN}`)
  o.labels.replaceChildren(...tops, ...names, mean)
  const done = () => still || clock >= BEAT
  const report = () => o.onStatus({ mode, done: done() })

  function place() {
    const c = tint(stage), calm = new Color().copy(c.blue).lerp(c.bg, 0.35), warm = new Color().copy(c.green).lerp(c.bg, 0.15)
    const height = Array(GPUS).fill(0), loads = gpuLoads(mode)
    // In the mode with one copy, the pieces of an expert stand on each other on the GPU that holds the expert.
    for (let g = 0; g < GPUS; g++) for (const e of PLACE[mode][g]) {
      PIECES.forEach((p, i) => {
        if (p.e !== e) return
        const mine = mode === 'one' ? true : PLACE.copies.map((es, gg) => es.includes(e) ? gg : -1).filter((gg) => gg >= 0)[p.k] === g
        if (!mine) return
        const h = EXPERT_LOAD[e] / COPIES.copies[e] * TALL
        boxes.set(i, X(g), FLOOR + height[g] + h / 2, 0, W, Math.max(0.01, h - 0.012), W, e === 0 ? c.pink : e === 6 ? warm : calm)
        height[g] += h
      })
    }
    line.set(0, 0, FLOOR + MEAN * TALL, 0, GPUS * DX + 0.1, 0.008, W + 0.16, c.muted)
    tops.forEach((el, g) => { el.textContent = String(loads[g]); paint(el, loads[g] >= MEAN * 1.5 ? c.pink : c.green) })
    if (still) { boxes.jump(); line.jump() }
  }
  function begin(next: LbMode) {
    mode = next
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
      if (done() !== before) report()
      sway(stage, dt, swing)
    }
    const k = dt || 1 / 60
    busy = boxes.move(k, 4) || busy
    busy = line.move(k, 8) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const loads = gpuLoads(mode)
    tops.forEach((el, g) => pin(el, stage, new Vector3(X(g), FLOOR + loads[g] * TALL, 0), 0, -18))
    names.forEach((el, g) => pin(el, stage, new Vector3(X(g), FLOOR, W / 2), 0, 20))
    pin(mean, stage, new Vector3(X(0) - DX / 2 - 0.05, FLOOR + MEAN * TALL, 0), -40, 0)
    return busy
  }
  begin((o.first as LbMode) in PLACE ? (o.first as LbMode) : mode)
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(next) { begin(next as LbMode) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
