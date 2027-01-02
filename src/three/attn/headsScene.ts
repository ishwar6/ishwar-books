import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { HEADS, IT, WORDS, type Head } from './part1'

/** `row`: the word that looks back now. */
export interface HeadsStatus { head: Head; row: number; done: boolean }
const N = WORDS.length, G = 0.19, HIGH = 0.78, ORDER: Head[] = ['first', 'before', 'who']

/** One row of towers for each word of the sentence. The height of a tower is the share that the word gives to an earlier word. */
export function createHeadsScene(host: HTMLElement, o: OptimOptions<HeadsStatus>): OptimControls {
  let still = o.still, playing = !still, head = (o.first ?? 'first') as Head, shown = 0, clock = 0, chosen = false
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: -0.5, pitch: 0.62, pitchRange: [0.05, 1.4], fit: [1.72, 1.16] }), { root } = stage
  const towers = new Cells(root, N * N, 0.1)
  const from = tag('', 'is-focus'), to = tag('', 'is-focus')
  o.labels.replaceChildren(from, to)
  const at = (i: number) => (i - (N - 1) / 2) * G, rows = () => HEADS[head].rows
  const done = () => shown > N, row = () => (done() ? IT : Math.max(0, shown - 1))
  const best = (r: number) => rows()[r].indexOf(Math.max(...rows()[r]))
  const report = () => o.onStatus({ head, row: row(), done: done() })

  function place() {
    const c = tint(stage), now = row(), hue = head === 'first' ? c.blue : head === 'before' ? c.amber : c.green
    const pale = c.bg.getHSL({ h: 0, s: 0, l: 0 }).l > 0.5   // on a light page the floor tiles need more colour to be seen
    for (let r = 0; r < N; r++) for (let k = 0; k < N; k++) {
      const i = r * N + k
      if (k > r) { towers.hide(i); continue }
      const v = r < shown ? rows()[r][k] : 0, h = 0.02 + v * HIGH
      const col = new Color().copy(r === now && shown ? hue : c.muted).lerp(c.bg, v > 0.02 ? (r === now ? 0 : 0.35) * (1 - v * 0.4) : r === now ? 0.55 : pale ? 0.45 : 0.76)
      if (v > 0.3 && r !== now) col.copy(hue).lerp(c.bg, 0.5)
      towers.set(i, at(k), h / 2 - 0.36, at(r), G * 0.86, h, G * 0.86, col)
    }
    const b = best(now)
    from.textContent = `\u201c${WORDS[now]}\u201d looks back`
    to.textContent = `${WORDS[b]} ${rows()[now][b].toFixed(2)}`
    from.style.opacity = to.style.opacity = shown ? '1' : '0'
    paint(from, c.text)
    paint(to, hue)
    if (still) towers.jump()
  }
  function begin(next: Head) {
    head = next
    shown = still ? N + 1 : 0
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
      if (!done()) { if (clock > 0.5) { clock = 0; shown++; place(); report() } }
      else if (clock > 3.4) begin(chosen ? head : ORDER[(ORDER.indexOf(head) + 1) % 3])
      sway(stage, dt, swing)
    }
    busy = towers.move(dt || 1 / 60, 8) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const r = row(), b = best(r)
    pin(from, stage, new Vector3(at(r), -0.3, at(r)), 78, 6)
    pin(to, stage, new Vector3(at(b), rows()[r][b] * HIGH - 0.34, at(r)), 0, -16)
    return busy
  }
  if (still) head = 'who'
  begin(head)
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(head) },
    choose(mode) { chosen = true; begin(mode as Head) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && done()) begin(head); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
