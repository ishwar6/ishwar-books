import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { groupOf, KEYS, LEVELS, levels, rounded, type Grouping } from './part2'

/** `exact`: the numbers as they are. `levels`: each group gets its four levels. `round`: every number goes to the nearest level. */
export type RoundStep = 'exact' | 'levels' | 'round'
export interface RoundStatus { by: Grouping; step: RoundStep; done: boolean }
const STEPS: RoundStep[] = ['exact', 'levels', 'round'], WAIT = [1.6, 2.2, 1.6]
const K = KEYS.length, P = KEYS[0].length, FLOOR = -0.72, HIGH = 1.55 / 9, W = 0.275, GAP = 0.1
/** The place of a bar in the row. Grouped by token: key after key. Grouped by place: the first numbers of all keys, then the second. */
function X(by: Grouping, k: number, p: number) {
  const size = by === 'token' ? P : K, groups = (K * P) / size, at = by === 'token' ? k * P + p : p * K + k, all = K * P * W + (groups - 1) * GAP
  return at * W + Math.floor(at / size) * GAP - all / 2 + W / 2
}

/** Twelve numbers of four keys as bars. A group shares four levels, and every bar must take one of them. */
export function createRoundScene(host: HTMLElement, o: OptimOptions<RoundStatus>): OptimControls {
  let still = o.still, playing = !still, by: Grouping = 'token', at = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: -0.2, pitch: 0.16, pitchRange: [-0.05, 1.2], fit: [1.98, 1.1] }), { root } = stage
  const bars = new Cells(root, K * P, 0.06), steps = new Cells(root, K * LEVELS, 0.02)
  const numbers = KEYS.flatMap((k) => k.map(() => tag(''))), names = KEYS.map(() => tag('', 'is-focus')), rule = tag('', 'is-focus')
  o.labels.replaceChildren(...numbers, ...names, rule)
  const done = () => at === 2 && clock >= WAIT[2], report = () => o.onStatus({ by, step: STEPS[at], done: done() })
  const value = (k: number, p: number) => (at === 2 ? rounded(by)[k][p] : KEYS[k][p])

  function place() {
    const c = tint(stage), step = STEPS[at], low = new Color().copy(c.blue).lerp(c.bg, 0.25), groups = by === 'token' ? K : P, size = (K * P) / groups
    KEYS.forEach((key, k) => key.forEach((_, p) => {
      const v = value(k, p), h = Math.max(0.018, v * HIGH), lost = step === 'round' && p > 0 && value(k, 1) === value(k, 2), el = numbers[k * P + p]
      bars.set(k * P + p, X(by, k, p), FLOOR + h / 2, 0, W * 0.74, h, 0.26, lost ? c.pink : p ? c.blue : low)
      el.textContent = String(+v.toFixed(1))
      el.style.fontSize = stage.width < 520 ? '11.5px' : ''
      el.style.color = `#${(lost ? c.pink : c.text).getHexString()}`
    }))
    for (let g = 0; g < K; g++) for (let q = 0; q < LEVELS; q++) {
      const i = g * LEVELS + q
      if (g >= groups || step === 'exact') { steps.hide(i); continue }
      const first = by === 'token' ? X(by, g, 0) : X(by, 0, g), mid = first + ((size - 1) / 2) * W
      steps.set(i, mid, FLOOR + levels(by, g)[q] * HIGH, 0.15, size * W - 0.01, 0.012, 0.02, c.amber)
    }
    names.forEach((el, g) => { el.textContent = by === 'token' ? `key ${g + 1}` : `place ${g + 1}`; el.style.opacity = g < groups ? '1' : '0'; paint(el, c.text) })
    rule.textContent = 'four levels for each group'
    rule.style.opacity = step === 'exact' ? '0' : '1'
    paint(rule, c.amber)
    if (still) { bars.jump(); steps.jump() }
  }
  function begin(next: Grouping) {
    by = next
    for (let i = 0; i < K * LEVELS; i++) steps.hide(i)   // the levels of the other grouping go at once
    steps.jump()
    at = still ? 2 : 0
    clock = still ? WAIT[2] : 0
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
      if (at < 2 && clock >= WAIT[at]) { at++; clock = 0; place(); report() }
      if (done() !== before) report()
      sway(stage, dt, swing, 0.03)
    }
    const k = dt || 1 / 60
    busy = bars.move(k, 6) || busy
    busy = steps.move(k, 8) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const row = Math.max(...KEYS.flatMap((_, k) => [value(k, 1), value(k, 2)]))   // the numbers of all small bars stand in one row
    KEYS.forEach((key, k) => key.forEach((_, p) => pin(numbers[k * P + p], stage, new Vector3(X(by, k, p), FLOOR + (p ? row : value(k, p)) * HIGH, 0.13), 0, -14)))
    const groups = by === 'token' ? K : P
    names.forEach((el, g) => { if (g < groups) pin(el, stage, new Vector3(by === 'token' ? X(by, g, 1) : (X(by, 1, g) + X(by, 2, g)) / 2, FLOOR, 0.14), 0, 20) })
    pin(rule, stage, new Vector3(0, FLOOR + 9 * HIGH, 0), 0, -40)
    return busy
  }
  begin('token')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(by) },
    choose(mode) { begin(mode as Grouping) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && done()) begin(by); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
