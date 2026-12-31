import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { memory, NAMES, STORY, truth, type Rule } from './part4'

/** `n`: how many events of the story have happened. */
export interface RuleStatus { rule: Rule; n: number; done: boolean }
const N = STORY.length, K = NAMES.length, FLOOR = -0.8, UNIT = 0.165, BACK = -0.55
const X = (k: number) => 0.02 + k * 0.58, cardY = (i: number) => FLOOR + 0.1 + i * 0.235

/** The same short story is told to a list, which keeps every line, and to a memory with one pillar for each name. */
export function createRuleScene(host: HTMLElement, o: OptimOptions<RuleStatus>): OptimControls {
  let still = o.still, playing = !still, rule: Rule = 'add', n = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.24, pitch: 0.2, pitchRange: [-0.05, 1.2], fit: [1.8, 1.12] }), { root } = stage
  const cards = new Cells(root, N, 0.06), pillars = new Cells(root, K, 0.06), rings = new Cells(root, K, 0.04), feet = new Cells(root, K, 0.1)
  const says = STORY.map((e) => tag(e.say, 'is-focus')), names = NAMES.map((t) => tag(t, 'is-focus')), tops = NAMES.map(() => tag('', 'is-focus')), list = tag('list', 'is-focus')
  o.labels.replaceChildren(list, ...says, ...names, ...tops)
  const report = () => o.onStatus({ rule, n, done: n >= N })

  function place() {
    const c = tint(stage), pink = c.pink, s = memory(rule, n), t = truth(n), at = STORY[n - 1]?.name
    STORY.forEach((e, i) => {
      if (i < n) cards.set(i, -1.24, cardY(i), 0, 0.9, 0.19, 0.3, i === n - 1 && n < N ? c.amber : e.name === undefined ? c.muted : new Color().copy(c.blue).lerp(c.bg, 0.35))
      else cards.hide(i)
      says[i].style.opacity = i < n ? '1' : '0'
      paint(says[i], c.text)
    })
    for (let k = 0; k < K; k++) {
      const right = s[k] === (t[k] ?? 0), h = s[k] * UNIT
      feet.set(k, X(k), FLOOR - 0.03, 0, 0.46, 0.05, 0.46, new Color().copy(c.muted).lerp(c.bg, 0.6))
      if (h) pillars.set(k, X(k), FLOOR + h / 2, 0, 0.36, h, 0.36, !right ? pink : k === at && n < N ? c.amber : c.green)
      else pillars.hide(k)
      // a thin plate behind each pillar stands at the height of the right answer
      if (t[k]) rings.set(k, X(k), FLOOR + t[k]! * UNIT, BACK + 0.28, 0.54, 0.02, 0.1, c.text)
      else rings.hide(k)
      tops[k].textContent = n ? String(s[k]) : ''
      tops[k].style.opacity = s[k] ? '1' : '0'
      paint(tops[k], right ? c.green : pink)
      paint(names[k], c.text)
    }
    paint(list, c.blue)
    list.style.opacity = '1'
    if (still) for (const cells of [cards, pillars, rings, feet]) cells.jump()
  }
  function begin(next: Rule) {
    rule = next
    n = still ? N : 1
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
      if (n < N && clock > 1.3) { clock = 0; n++; place(); report() }
      sway(stage, dt, swing)
    }
    const k = dt || 1 / 60
    for (const cells of [cards, pillars, rings, feet]) busy = cells.move(k, 7) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const s = memory(rule, n)
    says.forEach((el, i) => pin(el, stage, new Vector3(-1.24, cardY(i), 0.17)))
    pin(list, stage, new Vector3(-1.24, FLOOR - 0.03, 0.17), 0, 20)
    names.forEach((el, i) => pin(el, stage, new Vector3(X(i), FLOOR - 0.05, 0.24), 0, 18))
    tops.forEach((el, i) => pin(el, stage, new Vector3(X(i), FLOOR + s[i] * UNIT, 0), 0, -18))
    return busy
  }
  begin('add')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(rule) },
    choose(mode) { begin(mode as Rule) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
