import { Color, Vector3 } from 'three'
import { ease, Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { TEXT, type Keep } from './part2'

/** `step`: the word that the model works on, counted from 1. */
export interface CacheStatus { keep: Keep; step: number; done: boolean }
const N = TEXT.length, FLOOR = -0.5, DEEP = 0.34, WIDE = 0.56, SIDE = 0.12, TALL = 0.26, FLAT = 0.035
const X = (i: number) => (i - (N - 1) / 2) * WIDE, Z = (t: number) => (t - (N - 1) / 2) * DEEP + 0.15
const SHELF = { y: 0.42, z: Z(0) - 0.5 }
const time = (t: number) => 1.15 + 0.14 * t   // a later word has more keys to visit
const id = (t: number, i: number, s: number) => (t * N + i) * 2 + s

/** One row for each step. A tall pair was computed in that step, a flat pair was read from the shelf. */
export function createCacheScene(host: HTMLElement, o: OptimOptions<CacheStatus>): OptimControls {
  let still = o.still, playing = !still, keep: Keep = 'none', step = 1, clock = 0, askX = 0
  const stage = new Stage(host, { fov: 30, distance: 5.6, yaw: -0.2, pitch: 0.62, pitchRange: [0.1, 1.35], fit: [2.08, 1.36] }), { root } = stage
  const pairs = new Cells(root, N * N * 2, 0.12), shelf = new Cells(root, N * 2 + 1, 0.12), query = new Cells(root, 1, 0.45)
  const shown = new Set<number>()
  /** True only once for each box: a box that travels must first appear at its start, and gets its goal in the next frame. */
  const first = (k: number) => !still && !shown.has(k) && !!shown.add(k)
  const names = TEXT.map((t) => tag(t)), ask = tag('query'), store = tag('', 'is-focus'), fresh = tag('computed'), old = tag('')
  o.labels.replaceChildren(...names, store, old, fresh, ask)
  const done = () => step >= N && clock >= time(N)
  const report = () => o.onStatus({ keep, step, done: done() })

  function place() {
    const c = tint(stage), write = (el: HTMLElement, k: Color) => { el.style.color = `#${k.getHexString()}` }, pale = (k: Color, much: number) => new Color().copy(k).lerp(c.bg, much), cached = keep === 'cache'
    shelf.set(N * 2, 0, SHELF.y - 0.03, SHELF.z, N * WIDE + 0.1, 0.035, 0.34, pale(c.muted, cached ? 0.5 : 0.65))
    for (let t = 0; t < N; t++) for (let i = 0; i < N; i++) for (let s = 0; s < 2; s++) {
      const k = id(t, i, s), x = X(i) + (s ? SIDE : -SIDE), hue = s ? c.violet : c.blue
      if (t >= step || i > t) { pairs.hide(k); continue }
      const read = cached && i < t, h = read ? FLAT : TALL, past = t < step - 1 && !done()
      if (read && first(k)) { pairs.set(k, x, SHELF.y + 0.1, SHELF.z, 0.21, 0.2, 0.25, hue); continue }   // a copy of the stored pair comes down from the shelf
      pairs.set(k, x, FLOOR + h / 2, Z(t), 0.21, h, 0.25, read ? pale(hue, 0.45) : past ? pale(hue, 0.35) : hue)
    }
    for (let i = 0; i < N; i++) for (let s = 0; s < 2; s++) {
      const k = i * 2 + s, x = X(i) + (s ? SIDE : -SIDE), hue = s ? c.violet : c.blue
      if (!cached || i >= step || (i === step - 1 && !still && clock < time(step) * 0.6)) { shelf.hide(k); continue }
      if (first(-1 - k)) { shelf.set(k, x, FLOOR + TALL / 2, Z(i), 0.21, TALL, 0.25, hue); continue }   // a new pair goes up and stays
      shelf.set(k, x, SHELF.y + 0.1, SHELF.z, 0.21, 0.2, 0.25, hue)
    }
    const now = step - 1, t = clock / time(step), asking = !still && t > 0.22 && t < 0.9
    askX = X(now) - SIDE + (X(0) - X(now)) * ease((t - 0.3) / 0.5)
    if (asking) query.set(0, askX, FLOOR + TALL + 0.14, Z(now), 0.15, 0.15, 0.15, c.amber)
    else query.hide(0)
    ask.style.opacity = asking ? '1' : '0'
    write(ask, c.amber)
    names.forEach((el, i) => { el.style.opacity = i < step ? '1' : '0.35'; write(el, i === now && !done() ? c.amber : c.text) })
    store.textContent = cached ? 'memory: the KV cache' : 'memory: nothing is kept'
    paint(store, cached ? c.green : c.pink)
    write(fresh, c.text)
    old.textContent = cached ? 'read' : 'again'
    write(old, cached ? c.green : c.pink)
    old.style.opacity = step > 1 ? '1' : '0'
    if (still) for (const cells of [pairs, shelf, query]) cells.jump()
  }
  function begin(next: Keep) {
    keep = next
    step = still ? N : 1
    clock = still ? time(N) : 0
    for (let k = 0; k < N * N * 2; k++) pairs.hide(k)
    for (let k = 0; k < N * 2; k++) shelf.hide(k)
    pairs.jump()
    shelf.jump()
    shown.clear()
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
      if (step < N && clock >= time(step)) { step++; clock = 0; report() }
      if (done() !== before) report()
      place()
      sway(stage, dt, swing, 0.03)
    }
    const k = dt || 1 / 60
    busy = pairs.move(k, 6) || busy
    busy = shelf.move(k, 5) || busy
    busy = query.move(k, 14) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const now = step - 1, front = new Vector3(0, FLOOR, Z(now) + 0.14)
    names.forEach((el, i) => pin(el, stage, new Vector3(X(i), FLOOR + TALL + 0.3, Z(0) - 0.13), 0, -10))   // above its column, below its place on the shelf
    pin(store, stage, new Vector3(0, SHELF.y + 0.2, SHELF.z), 0, -30)
    pin(ask, stage, new Vector3(askX, FLOOR + TALL + 0.14, Z(now)), 26, -2)
    pin(fresh, stage, front.clone().setX(X(now)), now === N - 1 ? -26 : 6, 14)   // the last one makes room for the play button
    pin(old, stage, front.clone().setX((X(0) + X(Math.max(0, now - 1))) / 2), 0, 14)
    return busy
  }
  begin('none')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(keep) },
    choose(mode) { begin(mode as Keep) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && done()) begin(keep); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
