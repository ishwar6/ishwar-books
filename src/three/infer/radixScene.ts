import { BoxGeometry, Color, InstancedMesh, Matrix4, MeshBasicMaterial, Quaternion, Vector3 } from 'three'
import { Stage, approach } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from './cells'
import { LAYERS, LENGTH, SLOTS, play, type Way } from './part5'

export interface RadixStatus { way: Way; n: number; reused: number; computed: number; slots: number; done: boolean }
const APPEAR = 0.8, TICK = 0.22, LAYER = 0.02, HOLD = 1.5, LONG = APPEAR + TICK * LENGTH + LAYER * LAYERS + HOLD
const TILE = 0.21, FRONT = 0.92, DEEP = 0.084, FLOOR = -0.66, TREE = 1.08
const slotX = (s: number) => -1.46 + s * 0.1375
const column = (i: number) => -1.3 + i * 0.27 + (i > 5 ? 0.22 : 0)

/** In front, the index: a tree of tokens. Below and behind it, the memory: one column per token, through every layer of the model. A split bends the tree, and no column moves. */
export function createRadixScene(host: HTMLElement, o: OptimOptions<RadixStatus>): OptimControls {
  let still = o.still, playing = !still, way: Way = 'tree', n = 0, clock = 0, rest = 0, told = ''
  const stage = new Stage(host, { fov: 28, distance: 5.6, yaw: -0.26, pitch: 0.48, pitchRange: [0.05, 1.3], fit: [2.12, 1.42] }), { root } = stage
  const tiles = new Cells(root, SLOTS, 0.14), links = new Cells(root, 12, 0.02), memory = new Cells(root, SLOTS * LAYERS, 0.1), floor = new Cells(root, SLOTS, 0.02)
  // a thin line from each token of the index to its column of memory
  const lines = new InstancedMesh(new BoxGeometry(1, 1, 1), new MeshBasicMaterial(), SLOTS)
  lines.frustumCulled = false
  root.add(lines)
  const top = Array.from({ length: SLOTS }, () => ({ x: 0, y: 0, u: 0, v: 0, on: false }))
  const names = [tag('10 to 15', 'is-focus'), ...Array.from({ length: 5 }, () => tag('', 'is-focus')), tag('layer 1'), tag('layer 24'), tag('', 'is-name')]
  o.labels.replaceChildren(...names)
  const stageLight = () => stage.palette.light
  let c = tint(stage), spots: [number, number, number, number, number][] = []

  /** Where each used slot has its token in the index. Slot and tile have the same number. */
  function places(used: Set<number>) {
    const at = new Map<number, [number, number]>()
    if (way === 'copies') { used.forEach((s) => at.set(s, [column(s % LENGTH), TREE + 0.36 - Math.floor(s / LENGTH) * 0.36])); return at }
    const second = used.has(8), third = used.has(10), y = second ? 0.24 : 0
    for (let s = 0; s < 6; s++) at.set(s, [column(s), TREE])
    at.set(6, [column(6), TREE + y]).set(7, [column(7) + (third ? 0.2 : 0), TREE + y + (third ? 0.2 : 0)])
    at.set(8, [column(6), TREE - 0.32]).set(9, [column(7), TREE - 0.32]).set(10, [column(7) + 0.2, TREE + y - 0.17])
    return at
  }
  const elbow = (k: number, a: [number, number] | false, b: [number, number] | false) => {
    if (!a || !b) { for (let i = 0; i < 3; i++) links.hide(k * 3 + i); return }
    const [x, y] = a, [u, v] = b, m = (x + u) / 2, l = TILE / 2, w = 0.02
    links.set(k * 3, (x + l + m) / 2, y, FRONT, m - x - l, w, w, c.muted)
    links.set(k * 3 + 1, m, (y + v) / 2, FRONT, w, Math.abs(v - y) + w, w, c.muted)
    links.set(k * 3 + 2, (m + u - l) / 2, v, FRONT, u - l - m, w, w, c.muted)
  }
  function draw() {
    const steps = play(way), step = steps[n], before = n ? steps[n - 1].used : 0, since = still ? Infinity : clock - APPEAR
    const seen = Math.max(0, Math.min(LENGTH, Math.floor(since / TICK) + 1)), quiet = new Color().copy(c.blue).lerp(c.bg, 0.5), bare = new Color().copy(c.muted).lerp(c.bg, stageLight() ? 0.6 : 0.8)
    const used = new Set<number>(Array.from({ length: before }, (_, s) => s))
    for (let j = 0; j < seen; j++) used.add(step.slot[j])
    const at = places(used)
    for (let s = 0; s < SLOTS; s++) {
      const j = step.slot.indexOf(s), lit = j >= 0 && j < seen, colour = !lit ? quiet : j < step.reused ? c.green : c.amber, p = at.get(s)
      floor.set(s, slotX(s), FLOOR - 0.07, FRONT - (DEEP * (LAYERS - 1)) / 2, 0.112, 0.012, DEEP * LAYERS, bare)
      if (!used.has(s) || !p) { tiles.hide(s); top[s].on = false; for (let l = 0; l < LAYERS; l++) memory.hide(s * LAYERS + l); continue }
      tiles.set(s, p[0], p[1], FRONT, TILE, TILE, TILE * 0.6, colour)
      if (!top[s].on) { top[s].x = p[0]; top[s].y = p[1] }
      Object.assign(top[s], { u: p[0], v: p[1], on: true })
      lines.setColorAt(s, lit ? colour : bare)
      for (let l = 0; l < LAYERS; l++) {
        // the model works layer after layer, so a new column fills from the front to the back
        const reached = lit && since - j * TICK > l * LAYER, i = s * LAYERS + l
        if (s >= before && !reached) memory.hide(i)
        else memory.set(i, slotX(s), FLOOR, FRONT - l * DEEP, 0.108, 0.1, DEEP * 0.8, reached ? colour : quiet)
      }
    }
    if (lines.instanceColor) lines.instanceColor.needsUpdate = true
    if (way === 'tree') {
      const g = (s: number) => used.has(s) && at.get(s)!
      elbow(0, g(5), g(6)); elbow(1, g(5), g(8)); elbow(2, used.has(10) && g(6), g(7)); elbow(3, g(6), g(10))
    } else for (let k = 0; k < 4; k++) elbow(k, false, false)
    // names: the shared run once, then every token at the end of a branch
    const ends: [string, number][] = way === 'copies' ? [['20 21', 7], ['30 31', 15], ['20 40', 23]] : used.has(10) ? [['20', 6], ['21', 7], ['40', 10], ['30 31', 9]] : [['20 21', 7], ['30 31', 9]]
    const first = at.get(2)
    names[0].hidden = !used.has(5) || !first
    spots = [[column(4), (first?.[1] ?? 0), FRONT, 0, -28]]
    for (let k = 0; k < 5; k++) {
      const e = ends[k], p = e && used.has(e[1]) && at.get(e[1]), above = e?.[0] === '20'
      names[k + 1].hidden = !p
      if (e) names[k + 1].textContent = e[0]
      spots.push(p ? [p[0], p[1], FRONT, above ? -2 : e[0].length > 2 ? 48 : 36, above ? -28 : 0] : [0, 0, 0, 0, 0])
    }
    spots.push([slotX(0), FLOOR, FRONT, 14, 20], [slotX(SLOTS - 1), FLOOR, FRONT - DEEP * (LAYERS - 1), -14, -16], [-1.3, TREE + 0.62, FRONT, 30, 0])
    names[8].textContent = `Request ${n + 1}`
    names.forEach((x) => paint(x, c.text))
    const now: RadixStatus = { way, n: n + 1, reused: Math.min(seen, step.reused), computed: Math.max(0, seen - step.reused), slots: used.size, done: since >= LENGTH * TICK + LAYERS * LAYER && n === steps.length - 1 }
    const key = JSON.stringify(now)
    if (key !== told) { told = key; o.onStatus(now) }
  }
  const from = new Vector3(), to = new Vector3(), along = new Vector3(), up = new Vector3(0, 1, 0), turn = new Quaternion(), m = new Matrix4(), size = new Vector3()
  function wires(k: number) {
    let busy = false
    top.forEach((t, s) => {
      if (Math.abs(t.u - t.x) + Math.abs(t.v - t.y) > 0.001) busy = true
      t.x += (t.u - t.x) * k; t.y += (t.v - t.y) * k
      from.set(t.x, t.y - TILE / 2, FRONT); to.set(slotX(s), FLOOR + 0.05, FRONT)
      along.subVectors(from, to)
      const long = along.length()
      turn.setFromUnitVectors(up, along.normalize())
      lines.setMatrixAt(s, m.compose(from.add(to).multiplyScalar(0.5), turn, t.on ? size.set(0.011, long, 0.011) : size.setScalar(1e-4)))
    })
    lines.instanceMatrix.needsUpdate = true
    return busy
  }
  const all = [tiles, links, memory, floor]
  function begin(at = still ? 2 : 0) {
    n = at; clock = rest = 0; told = ''
    for (const t of top) t.on = false
    draw()
    for (const x of all) x.jump()
    wires(1)
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      const last = n === 2 && clock >= LONG - HOLD
      if (last) { if ((rest += dt) > 5) begin() }
      else {
        clock += dt
        if (clock >= LONG) { clock = 0; n++ }
        draw()
      }
      sway(stage, dt, swing, 0.03)
    }
    const k = dt || 1 / 60
    for (const x of all) busy = x.move(k, 9) || busy
    busy = wires(approach(k, 9)) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    spots.forEach(([x, y, z, dx, dy], i) => pin(names[i], stage, new Vector3(x, y, z), dx, dy))
    return busy
  }
  begin()
  stage.start((dt) => update(Math.max(0, dt)), () => { c = tint(stage); draw(); if (still) for (const x of all) x.jump() })
  return {
    again() { begin() },
    /** a way to store, or the number of a request to go to */
    choose(mode) { if (mode === 'tree' || mode === 'copies') { way = mode; begin() } else begin(Number(mode) - 1) },
    setPlaying(on) { playing = on; const was = still; still = o.still && !on; if (on && was) begin(); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
