import { Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { scores, softmax } from './p10'

/** `a`: the first score. The other two scores stay at 1 and 0. */
export interface SoftmaxStatus { a: number; done: boolean }
const FLOOR = -0.72, TALL = 1.5, WIDE = 0.34, X = [-1.0, -0.4, 0.2], STACK = 1.05, WAIT = 1.8

/** Three bars are the shares of three scores. A fourth column stacks the three shares: it never changes its height. */
export function createSoftmaxScene(host: HTMLElement, o: OptimOptions<SoftmaxStatus>): OptimControls {
  let still = o.still, playing = !still, a = still ? 3 : 2, clock = 0, played = still
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.38, pitch: 0.2, pitchRange: [-0.1, 1.1], fit: [1.6, 1.08] }), { root } = stage
  const bars = new Cells(root, 6, 0.06)
  const shares = [0, 1, 2].map(() => tag('', 'is-focus')), names = [0, 1, 2].map(() => tag('')), total = tag('always 1', 'is-focus')
  o.labels.replaceChildren(...shares, ...names, total)
  const report = () => o.onStatus({ a, done: played })

  function place() {
    const c = tint(stage), p = softmax(scores(a)), z = scores(a), colour = [c.amber, c.blue, c.violet]
    let base = FLOOR
    p.forEach((share, i) => {
      const h = Math.max(0.012, share * TALL)
      bars.set(i, X[i], FLOOR + h / 2, 0, WIDE, h, WIDE, colour[i])
      bars.set(3 + i, STACK, base + h / 2, 0, WIDE, h, WIDE, colour[i])
      base += h
      shares[i].textContent = share.toFixed(3)
      names[i].textContent = `score ${z[i]}`
      paint(shares[i], colour[i]); paint(names[i], c.text)
    })
    paint(total, c.green)
    if (still) bars.jump()
    stage.invalidate()
  }
  const swing = { t: 0 }, at = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing && !played) {
      clock += dt
      if (clock >= WAIT) { a = 3; played = true; place(); report() }
    }
    if (playing) sway(stage, dt, swing, 0.05)
    busy = bars.move(dt || 1 / 60, 6) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const p = softmax(scores(a))
    p.forEach((share, i) => {
      pin(shares[i], stage, at.set(X[i], FLOOR + Math.max(0.012, share * TALL), 0), 0, -14)
      pin(names[i], stage, at.set(X[i], FLOOR, 0.2), 0, 18)
    })
    pin(total, stage, at.set(STACK, FLOOR + TALL, 0), 0, -14)
    return busy
  }
  place()
  report()
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { a = 2; clock = 0; played = still; if (still) a = 3; place(); report() },
    choose(mode) { a = Number(mode); played = true; place(); report() },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
