import { Color, Vector3 } from 'three'
import { ease, Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { GRID, JOBS, ONE, OTHER, type Job } from './part1'

export type QkvMode = Job | 'next'
/** `row`: the row of the grid that is taken now (0 or 1). `landed`: how many copies of rows have arrived. */
export interface QkvStatus { mode: QkvMode; row: number; landed: number; done: boolean }
const START = 1, FLIGHT = 1.25, AIR = 0.8, CUBE = 0.15, UP = 0.16, W = 0.23, COL = 0.31, LIFT = 0.5
const XIN = -1.2, LANE = (j: number) => -0.72 + j * 0.88, Z = [-0.92, -0.36], OUT = 0.5, FLOOR = -0.34
/** The copies that fly, in order: row 1 once for every unit of the first number, then row 2 for the second. */
const trips = (x: number[]) => x.flatMap((n, i) => Array<number>(n).fill(i))

/** Every number is a pile of cubes. The word's own numbers say how many copies of each row of a grid fall into the answer. */
export function createQkvScene(host: HTMLElement, o: OptimOptions<QkvStatus>): OptimControls {
  let still = o.still, playing = !still, mode: QkvMode = 'query', clock = 0, told = '', chosen = false
  const stage = new Stage(host, { fov: 30, distance: 4.6, yaw: -0.1, pitch: 0.76, pitchRange: [0.05, 1.4], fit: [1.7, 1.1] }), { root } = stage
  const tiles = new Cells(root, 20, 0.1), beams = new Cells(root, 2, 0.1), word = new Cells(root, 8, 0.14), grid = new Cells(root, 24, 0.14), sums = new Cells(root, 48, 0.14), fly = new Cells(root, 16, 0.14)
  const digit = () => tag('', 'opt-mark')
  const xs = [0, 1].map(() => tag('', 'is-focus')), gs = Array.from({ length: 12 }, digit), rs = Array.from({ length: 6 }, digit)
  const title = tag('', 'is-focus'), names = ['Wq', 'Wk', 'Wv'].map((t) => tag(t, 'is-focus')), outs = JOBS.map((t) => tag(t, 'is-focus'))
  o.labels.replaceChildren(...gs, ...rs, ...xs, title, ...names, ...outs)
  const x = () => (mode === 'next' ? OTHER : ONE), order = () => trips(x())
  const landed = () => Math.min(order().length, Math.max(0, Math.floor((clock - START) / FLIGHT + 1 - AIR)))
  const row = () => order()[Math.min(order().length - 1, landed())], done = () => landed() === order().length
  const busyLane = (j: number) => mode === 'next' || JOBS[j] === mode
  /** What stands in the answer of lane j after n copies. A lane that has not had its turn is empty. */
  function pile(j: number, n: number) {
    const sum = [0, 0]
    if (!busyLane(j)) { if (mode === 'next' || (!chosen && !still && j > JOBS.indexOf(mode as Job))) return sum; n = trips(x()).length }
    order().slice(0, n).forEach((r) => GRID[JOBS[j]][r].forEach((v, c) => { sum[c] += v }))
    return sum
  }
  const y = (k: number) => FLOOR + 0.02 + (k + 0.5) * UP
  const spot = new Vector3()

  function place() {
    const c = tint(stage), hue = [c.amber, c.blue, c.violet], dark = (k: Color, much: number) => new Color().copy(k).lerp(c.bg, much), n = landed(), at = row(), lit = clock > 0.25 && !done()
    for (let i = 0; i < 2; i++) {
      tiles.set(i, XIN, FLOOR, Z[i], 0.28, 0.03, 0.28, dark(c.text, 0.72))
      for (let k = 0; k < 4; k++) k < x()[i] ? word.set(i * 4 + k, XIN, y(k), Z[i], W, CUBE, W, dark(c.text, lit && at !== i ? 0.55 : 0.15)) : word.hide(i * 4 + k)
      const far = mode === 'next' ? 2 : JOBS.indexOf(mode), end = LANE(far) + COL + 0.16
      if (lit && at === i) beams.set(i, (XIN + end) / 2, FLOOR - 0.03, Z[i], end - XIN + 0.16, 0.02, 0.36, dark(c.text, 0.6))
      else beams.hide(i)
      xs[i].textContent = lit && at === i ? `${x()[i]} \u00d7` : String(x()[i])
      paint(xs[i], lit && at === i ? c.text : c.muted)
    }
    for (let j = 0; j < 3; j++) {
      const on = busyLane(j), sum = pile(j, n)
      for (let r = 0; r < 2; r++) for (let q = 0; q < 2; q++) {
        const v = GRID[JOBS[j]][r][q], id = j * 4 + r * 2 + q, hot = on && (!lit || r === at)
        tiles.set(2 + id, LANE(j) + q * COL, FLOOR, Z[r], 0.28, 0.03, 0.28, dark(hue[j], on ? 0.66 : 0.84))
        for (let k = 0; k < 2; k++) k < v ? grid.set(id * 2 + k, LANE(j) + q * COL, y(k), Z[r], W, CUBE, W, dark(hue[j], hot ? 0.05 : on ? 0.5 : 0.74)) : grid.hide(id * 2 + k)
        gs[id].textContent = String(v)
        gs[id].style.color = `#${(hot ? c.text : c.muted).getHexString()}`
        gs[id].style.opacity = on ? '1' : '0.45'
      }
      for (let q = 0; q < 2; q++) {
        const id = j * 2 + q
        tiles.set(14 + id, LANE(j) + q * COL, FLOOR, OUT, 0.28, 0.03, 0.28, dark(hue[j], on ? 0.5 : 0.78))
        for (let k = 0; k < 8; k++) k < sum[q] ? sums.set(id * 8 + k, LANE(j) + q * COL, y(k), OUT, W, CUBE, W, dark(hue[j], on ? 0 : 0.5)) : sums.hide(id * 8 + k)
        rs[id].textContent = sum[0] + sum[1] ? String(sum[q]) : ''
        rs[id].style.color = `#${c.text.getHexString()}`
      }
      names[j].style.opacity = on ? '1' : '0.5'
      outs[j].style.opacity = sum[0] + sum[1] ? (on ? '1' : '0.75') : '0'
      paint(names[j], hue[j])
      paint(outs[j], hue[j])
    }
    title.textContent = mode === 'next' ? 'word 2' : 'word 1'
    paint(title, c.text)
    // the copies on their way: each cube of the row rises, moves to the front and lands on its pile
    let used = 0
    const part = ((clock - START) / FLIGHT) % 1, t = ease(part / AIR)   // in the air for the first part of each flight, then a short rest
    if (!done() && clock > START && part < AIR) for (let j = 0; j < 3; j++) if (busyLane(j)) {
      const before = pile(j, n)
      GRID[JOBS[j]][at].forEach((v, q) => { for (let k = 0; k < v; k++) {
        spot.set(LANE(j) + q * COL, y(k) + (before[q]) * UP * t + 4 * LIFT * t * (1 - t), Z[at] + (OUT - Z[at]) * t)
        fly.set(used++, spot.x, spot.y, spot.z, W, CUBE, W, hue[j])
      } })
    }
    for (; used < 16; used++) fly.hide(used)
    fly.jump()
    sums.jump()
    if (still) for (const cells of [tiles, beams, word, grid]) cells.jump()
  }
  function tell() {
    const s: QkvStatus = { mode, row: row(), landed: landed(), done: done() }, key = JSON.stringify(s)
    if (key !== told) { told = key; o.onStatus(s) }
  }
  function begin(next: QkvMode) {
    mode = next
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
      const at = JOBS.indexOf(mode as Job)
      if (!chosen && at >= 0 && at < 2 && clock > START + order().length * FLIGHT + 1.6) begin(JOBS[at + 1])   // the first time: query, key and value one after another
      place()
      tell()
      sway(stage, dt, swing, 0.025)
    }
    for (const cells of [tiles, beams, word, grid]) busy = cells.move(dt || 1 / 60, 9) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const sum = [0, 1, 2].map((j) => pile(j, landed()))
    xs.forEach((el, i) => pin(el, stage, v.set(XIN - 0.16, FLOOR + 0.1, Z[i]), -el.offsetWidth / 2 - 4, 0))
    gs.forEach((el, id) => { const j = id >> 2, r = (id >> 1) & 1, q = id & 1; pin(el, stage, v.set(LANE(j) + q * COL, y(GRID[JOBS[j]][r][q] - 0.5), Z[r]), 0, -14) })
    rs.forEach((el, id) => pin(el, stage, v.set(LANE(id >> 1) + (id & 1) * COL, y(sum[id >> 1][id & 1] - 0.5), OUT), 0, -15))
    names.forEach((el, j) => pin(el, stage, v.set(LANE(j) + COL / 2, y(2), Z[0] - 0.1), 0, -24))
    outs.forEach((el, j) => pin(el, stage, v.set(LANE(j) + COL / 2, FLOOR, OUT + 0.16), 0, 20))
    pin(title, stage, v.set(XIN, y(2), Z[0] - 0.1), stage.width < 300 ? -16 : -2, -24)
    return busy
  }
  begin('query')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(next) { chosen = true; begin(next as QkvMode) },
    setPlaying(on) { const rested = still || done(); playing = on; still = o.still && !on; if (on && rested) begin(mode); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
