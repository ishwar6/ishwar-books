import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from './cells'
import { REQUESTS, ROWS } from './loadTrace'

/** Requests per second offered to the simulated engine. */
export type Load = '4' | '8' | '10'
export interface LoadStatus { load: Load; batch: number; queue: number; wait: number; gap: number; second: number; done: boolean }
export const SEATS = 256, SECONDS = 240, FASTER = 15, GAP_LIMIT = 50
const SIDE = 16, PITCH = 0.082, LINE = 8, QUEUE = 128, EVERY = 2
interface Job { seat: number; arrive: number; join: number; leave: number; tokens: number }

/** Every request takes the first free seat when it joins the batch. */
function plan(load: Load): Job[] {
  const free = new Float64Array(SEATS)
  let at = 0
  const jobs = REQUESTS[Number(load)].split(';').map((s) => {
    const [gap, wait, stay, tokens] = s.split(',').map(Number)
    at += gap
    return { seat: -1, arrive: at / 10, join: (at + wait) / 10, leave: (at + wait + stay) / 10, tokens }
  })
  for (const j of [...jobs].sort((a, b) => a.join - b.join)) {
    j.seat = free.findIndex((t) => t <= j.join + 0.051)
    if (j.seat >= 0) free[j.seat] = j.leave
  }
  return jobs
}

/** A square of 256 seats is the batch. A column is one answer and grows with its words. The queue stands on the left. */
export function createLoadScene(host: HTMLElement, o: OptimOptions<LoadStatus>): OptimControls {
  let still = o.still, playing = !still, load: Load = '4', clock = 0, rest = 0, chosen = false, told = -1, jobs: Job[] = []
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.5, pitch: 0.52, pitchRange: [0.1, 1.35], fit: [1.72, 1.05] }), { root } = stage
  const floor = new Cells(root, 2, 0.01), seats = new Cells(root, SEATS, 0.1), queue = new Cells(root, QUEUE, 0.1)
  const names = [tag('The batch: 256 seats', 'is-focus'), tag('Queue', 'is-focus')]
  o.labels.replaceChildren(...names)
  let c = tint(stage)
  const x0 = -0.28, half = (SIDE - 1) / 2, ground = -0.34
  const row = () => ROWS[Number(load)][Math.min(SECONDS / EVERY, Math.floor(clock / EVERY))]

  function paintAll() {
    c = tint(stage)
    const plate = new Color().copy(c.muted).lerp(c.bg, 0.72)
    floor.set(0, x0 + half * PITCH, ground - 0.02, 0, SIDE * PITCH + 0.05, 0.03, SIDE * PITCH + 0.05, plate)
    floor.set(1, x0 - 0.2 - (QUEUE / LINE / 2) * PITCH, ground - 0.02, 0, (QUEUE / LINE) * PITCH + 0.03, 0.03, LINE * PITCH + 0.05, plate)
    floor.jump()
    draw()
    if (still) { seats.jump(); queue.jump() }
  }
  function draw() {
    const now = clock, gap = row()[3], colour = gap <= GAP_LIMIT ? c.green : c.amber
    const tall = new Float32Array(SEATS)
    let line = 0
    for (const j of jobs) {
      if (j.arrive > now) break
      if (j.leave <= now) continue
      if (j.join > now) line++
      else if (j.seat >= 0) tall[j.seat] = 0.05 + 0.0011 * j.tokens * Math.min(1, (now - j.join) / (j.leave - j.join))
    }
    for (let i = 0; i < SEATS; i++) {
      if (!tall[i]) { seats.hide(i); continue }
      const h = tall[i]
      seats.set(i, x0 + (i % SIDE) * PITCH, ground + h / 2, (half - Math.floor(i / SIDE)) * PITCH, 0.062, h, 0.062, colour)
    }
    for (let i = 0; i < QUEUE; i++) {
      if (i >= line) { queue.hide(i); continue }
      queue.set(i, x0 - 0.2 - (Math.floor(i / LINE) + 0.5) * PITCH, ground + 0.035, ((i % LINE) - (LINE - 1) / 2) * PITCH, 0.06, 0.07, 0.06, c.pink)
    }
    const at = Math.floor(clock / EVERY)
    if (at !== told) {
      told = at
      const wait = row()[2], batch = tall.reduce((n, h) => n + (h ? 1 : 0), 0), waiting = line
      o.onStatus({ load, batch, queue: waiting, wait, gap, second: at * EVERY, done: clock >= SECONDS })
      paint(names[0], colour)
      paint(names[1], waiting ? c.pink : c.muted)
      names[1].textContent = waiting ? 'Queue' : 'No queue'
    }
  }
  function begin(next: Load) {
    if (next !== load || !jobs.length) jobs = plan(next)
    load = next
    clock = still ? SECONDS : 0
    rest = 0
    told = -1
    draw()
    if (still) { seats.jump(); queue.jump() }
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      if (clock < SECONDS) { clock = Math.min(SECONDS, clock + dt * FASTER); draw() }
      else if ((rest += dt) > 3) begin(chosen ? load : load === '4' ? '8' : load === '8' ? '10' : '4')
      sway(stage, dt, swing)
    }
    const k = dt || 1 / 60
    busy = seats.move(k, 16) || busy
    busy = queue.move(k, 12) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(names[0], stage, new Vector3(x0 + half * PITCH, ground, half * PITCH), 24, 44)
    pin(names[1], stage, new Vector3(x0 - 0.2 - 8 * PITCH, ground, 4 * PITCH), 0, 30)
    return busy
  }
  jobs = plan(load)
  paintAll()
  begin(still ? '10' : '4')
  stage.start((dt) => update(Math.max(0, dt)), () => { told = -1; paintAll() })
  return {
    again() { begin(load) },
    choose(mode) { chosen = true; begin(mode as Load) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && clock >= SECONDS) begin(load); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
