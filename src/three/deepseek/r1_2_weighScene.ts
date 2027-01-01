/* Importance sampling. Ten answers of the old model stand in a row, two right and eight wrong. The depth of a block is its
   ratio, so its floor is its weight. The right blocks have height 1, the reward; the wrong ones are flat tiles. */
import { Vector3 } from 'three'
import { Stage } from '../stage'
import { Cells } from '../infer/cells'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { NEWS, RIGHT, weigh } from './r1_2'

export interface WeighStatus { p: number; done: boolean }
const N = 10, GAP = 0.31, WIDE = 0.25, DEEP = 0.5, FLOOR = -0.35, FRONT = 0.55, WAIT = 1.4
const X = (i: number) => (i - (N - 1) / 2) * GAP + (i < RIGHT ? -0.06 : 0.06)

export function createWeighScene(host: HTMLElement, o: OptimOptions<WeighStatus>): OptimControls {
  let still = o.still, playing = !still, p = still ? NEWS[1] : NEWS[0], clock = still ? WAIT : 0
  const stage = new Stage(host, { fov: 30, distance: 5.6, yaw: -0.42, pitch: 0.62, pitchRange: [0.1, 1.4], fit: [1.95, 1.15] }), { root } = stage
  const blocks = new Cells(root, N * 2, 0.06)
  const right = tag('', 'is-focus'), wrong = tag('', 'is-focus'), a = tag('2 right'), b = tag('8 wrong')
  o.labels.replaceChildren(right, wrong, a, b)
  const done = () => clock >= WAIT, report = () => o.onStatus({ p, done: done() })

  function place() {
    const c = tint(stage), w = weigh(p), base = c.muted.clone().lerp(c.bg, 0.55)
    for (let i = 0; i < N; i++) {
      const good = i < RIGHT, deep = (good ? w.right : w.wrong) * DEEP, high = good ? 0.55 : 0.07
      blocks.set(i, X(i), FLOOR - 0.03, FRONT - DEEP / 2, WIDE + 0.04, 0.03, DEEP, base)   // the floor of ratio 1, to compare with
      blocks.set(N + i, X(i), FLOOR + high / 2, FRONT - deep / 2, WIDE, high, deep, good ? c.green : c.pink)
    }
    right.textContent = `ratio ${w.right}`
    wrong.textContent = `ratio ${w.wrong}`
    paint(right, c.green); paint(wrong, c.pink); paint(a, c.muted); paint(b, c.muted)
    if (still) blocks.jump()
    stage.invalidate()
  }
  const swing = { t: 0 }, at = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing && !done()) {
      clock += dt
      if (done()) { p = NEWS[1]; place(); report() }
    }
    if (playing) sway(stage, dt, swing, 0.04)
    busy = blocks.move(dt || 1 / 60, 5) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(right, stage, at.set((X(0) + X(1)) / 2, FLOOR + 0.55, FRONT - weigh(p).right * DEEP), 0, -20)
    pin(wrong, stage, at.set(X(6), FLOOR + 0.07, FRONT - weigh(p).wrong * DEEP), 0, -18)
    pin(a, stage, at.set((X(0) + X(1)) / 2, FLOOR, FRONT), 0, 24)
    pin(b, stage, at.set(X(6), FLOOR, FRONT), 0, 24)
    return busy
  }
  place()
  report()
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { p = still ? NEWS[1] : NEWS[0]; clock = still ? WAIT : 0; place(); report() },
    choose(mode) { p = Number(mode.slice(1)); clock = WAIT; place(); report() },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
