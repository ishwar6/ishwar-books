import { Color, Group, MeshStandardMaterial, Vector3 } from 'three'
import { ease, Stage } from '../stage'
import { ball, paint, pin, sway, tag, tint, Trail, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { AGAIN, LIST } from './part1'
import { along, hop } from './hop'

export type CopyMode = 'list' | 'sentence'
export type CopyStep = 'find' | 'step' | 'copy'
/** `at`: the word of the second copy that looks back. */
export interface CopyStatus { mode: CopyMode; at: number; step: CopyStep; done: boolean }
const LONG = 2.05, MID = 0.04, HIGH = 0.4, FLOOR = -0.14, MOST = 11

/** What the head sees in each mode: the words of the first copy, the first and the last word that looks back, and its shares. */
export const CASE = {
  list: { words: LIST.first, from: 0, to: LIST.rows.length - 1, row: (at: number) => LIST.rows[at] },
  sentence: { words: AGAIN.first, from: 1, to: 1, row: () => AGAIN.row },
}

/** Left the first copy, right the second. The present word finds its twin, steps one word further, and that word comes next. */
export function createCopyScene(host: HTMLElement, o: OptimOptions<CopyStatus>): OptimControls {
  let still = o.still, playing = !still, mode: CopyMode = 'list', at = 0, clock = 0, told = ''
  const stage = new Stage(host, { fov: 18, distance: 7.2, yaw: -0.05, pitch: 0.88, pitchRange: [0.1, 1.45], fit: [1.0, 1.18] }), { root } = stage
  const left = new Cells(root, MOST, 0.1), right = new Cells(root, MOST, 0.1), lines = new Group(), bring = ball(0.05)
  root.add(lines, bring)
  const first = Array.from({ length: MOST }, () => tag('')), second = Array.from({ length: MOST }, () => tag('')), me = tag('', 'is-focus'), twin = tag('', 'is-focus'), goal = tag('', 'is-focus'), heads = [tag('first time', 'is-focus'), tag('second time', 'is-focus')]
  o.labels.replaceChildren(...first, ...second, ...heads, me, twin, goal)
  for (const el of [me, twin, goal]) el.style.transition = 'none'   // they jump to the next word, they do not fade there
  const now = () => CASE[mode], n = () => now().words.length, Z = (i: number) => (i / (n() - 1) - 0.5) * LONG + MID
  const pace = () => (mode === 'list' ? (at === 0 ? 1.5 : 1) : 2), t = () => clock / pace()
  const step = (): CopyStep => (t() < 0.7 ? 'find' : t() < 1.4 ? 'step' : 'copy'), done = () => at === now().to && t() >= 2.1
  const half = () => Math.min(0.85, Math.max(0.46, (stage.width / stage.height) * 0.55))
  /** On a phone the right bank stands closer, so its last words stay clear of the pause button. */
  const bank = () => half() - (stage.width < 420 ? 0.2 : 0)
  const spot = new Vector3()
  let over: Trail | null = null, down: Trail | null = null, bow: Trail | null = null, path: Vector3[] = [], built = ''
  /** The three lines of one step: across to the twin, one word further, and the look that the head really makes. */
  function build() {
    const w = half(), key = `${mode} ${at} ${w.toFixed(3)} ${bank().toFixed(3)}`
    if (key === built) return
    built = key
    for (const old of [over, down, bow]) old?.dispose()
    const y = FLOOR + 0.06, share = now().row(at)[at + 1], from = new Vector3(bank() - 0.02, y, Z(at))
    path = hop(from, new Vector3(-w + 0.02, y, Z(at + 1)), 0.34)
    over = new Trail(hop(from, new Vector3(-w + 0.02, y, Z(at)), 0.16), 0.007)
    down = new Trail(hop(new Vector3(-w + 0.13, y, Z(at)), new Vector3(-w + 0.13, y, Z(at + 1)), 0.1, 14), 0.011)
    bow = new Trail(path, 0.008 + share * 0.02)
    lines.add(over.mesh, down.mesh, bow.mesh)
  }

  function place() {
    build()
    const c = tint(stage), k = t(), s = step(), w = half(), row = now().row(at), words = now().words, dark = (q: Color, much: number) => new Color().copy(q).lerp(c.bg, much), came = k >= 1.95
    for (let i = 0; i < MOST; i++) {
      if (i >= n()) { left.hide(i); right.hide(i); first[i].textContent = second[i].textContent = ''; continue }
      const share = s === 'find' ? 0 : row[i], h = 0.05 + share * HIGH * ease((k - 0.7) / 0.5), isTwin = i === at, isGoal = i === at + 1 && s !== 'find'
      left.set(i, -w, FLOOR + h / 2, Z(i), 0.18, h, 0.18, isGoal ? c.green : isTwin ? c.blue : dark(share > 0.1 ? c.text : c.muted, 0.55))
      first[i].textContent = words[i] + (share > 0.1 && !isGoal && !isTwin ? ` ${share.toFixed(2)}` : '')
      first[i].style.opacity = isGoal || isTwin ? '0' : '1'
      const here = i <= at, next = i === at + 1 && came
      if (here || next) right.set(i, bank(), FLOOR + 0.025, Z(i), 0.18, 0.05, 0.18, next ? c.green : i === at ? c.amber : dark(c.muted, 0.4))
      else if (i === at + 1) right.set(i, bank(), FLOOR + 0.012, Z(i), 0.18, 0.024, 0.18, dark(c.muted, 0.72))
      else right.hide(i)
      second[i].textContent = here || next ? words[i] : i === at + 1 ? '?' : ''
      second[i].style.opacity = i === at ? '0' : '1'
      second[i].style.color = `#${(next ? c.green : c.muted).getHexString()}`
    }
    over!.show(ease(k / 0.5) * 28); over!.mesh.material.color.copy(s === 'copy' ? dark(c.blue, 0.6) : c.blue)
    down!.show(ease((k - 0.7) / 0.35) * 14); down!.mesh.material.color.copy(c.green)
    bow!.show(ease((k - 1) / 0.4) * 28); bow!.mesh.material.color.copy(c.amber)
    const back = (k - 1.4) / 0.55
    bring.visible = back > 0 && back < 1
    along(path, 1 - ease(back), spot)
    spot.z += (Z(at + 1) - Z(at)) * ease(back)   // it lands one place further than where the question came from
    bring.position.copy(spot)
    ;(bring.material as MeshStandardMaterial).color.copy(c.violet)
    me.textContent = words[at]
    twin.textContent = words[at]
    goal.textContent = `${words[at + 1]} ${row[at + 1].toFixed(2)}`
    twin.style.opacity = k > 0.35 ? '1' : '0'
    first[at].style.opacity = k > 0.35 ? '0' : '1'
    goal.style.opacity = s === 'find' ? '0' : '1'
    paint(me, c.amber); paint(twin, c.blue); paint(goal, c.green); heads.forEach((el) => paint(el, c.text))
    if (still) { left.jump(); right.jump() }
  }
  function tell() {
    const s: CopyStatus = { mode, at, step: step(), done: done() }, key = JSON.stringify(s)
    if (key !== told) { told = key; o.onStatus(s) }
  }
  function begin(next: CopyMode) {
    mode = next
    at = still ? now().to : now().from
    clock = still ? 99 : 0
    place()
    tell()
    stage.invalidate()
  }
  const swing = { t: 0 }, v = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      clock += dt
      if (at < now().to && t() >= 2.5) { clock = 0; at++ }
      sway(stage, dt, swing, 0.025)
    }
    place()
    tell()
    for (const cells of [left, right]) busy = cells.move(dt || 1 / 60, 10) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const w = half(), r = bank(), side = (el: HTMLElement, x: number, z: number) => pin(el, stage, v.set(x, FLOOR, z), Math.sign(x) * (el.offsetWidth / 2 + 17), 0)
    for (let i = 0; i < n(); i++) { side(first[i], -w, Z(i)); side(second[i], r, Z(i)) }
    side(me, r, Z(at)); side(twin, -w, Z(at)); side(goal, -w, Z(at + 1))
    heads.forEach((el, k) => pin(el, stage, v.set(k ? r : -w, FLOOR, MID - LONG / 2), k ? 6 : -6, -52))
    return busy
  }
  begin('list')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(next) { begin(next as CopyMode) },
    setPlaying(on) { const rested = still || done(); playing = on; still = o.still && !on; if (on && rested) begin(mode); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
