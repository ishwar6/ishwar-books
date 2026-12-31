import { Color, MeshStandardMaterial, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from './cells'
import data from './serverLoad.json'

export type Load = '75' | '120'
interface Reading { running: number; waiting: number; kv: number }
export interface ServerStatus extends Reading { load: Load; seconds: number; top: Reading; done: boolean }
/** --max-num-seqs in this run: the batch never held more. */
export const SEATS = 256
export const RUNS = data
/** One second here is eight on the server. Each run plays from its first reading to its last, so the reader also sees it empty. */
const FAST = 8, SIDE = 16, QUEUE = 26, SLABS = 50, GAP = 0.094

/** The readings between two samples: 0.5 s apart at 120% load, 10 s apart at 75%. */
function at(load: Load, t: number) {
  const r = RUNS[load], n = r.t.findIndex((v) => v > t), b = n < 0 ? r.t.length - 1 : n, a = Math.max(0, b - 1), k = r.t[b] > r.t[a] ? Math.min(1, (t - r.t[a]) / (r.t[b] - r.t[a])) : 0
  const mix = (v: number[]) => v[a] + (v[b] - v[a]) * k
  return { running: Math.round(mix(r.running)), waiting: Math.round(mix(r.waiting)), kv: mix(r.kv) }
}

const end = (load: Load) => RUNS[load].t[RUNS[load].t.length - 1]
/** The highest values up to time t, with the one on show between two readings. */
function top(load: Load, t: number): Reading {
  const r = RUNS[load], now = at(load, t), seen = (v: number[], shown: number) => v.reduce((m, x, i) => (r.t[i] <= t ? Math.max(m, x) : m), shown)
  return { running: seen(r.running, now.running), waiting: seen(r.waiting, now.waiting), kv: seen(r.kv, now.kv) }
}
/** The picture for people who prefer less motion: the moment with the most requests in the server. */
function fullest(load: Load) {
  const r = RUNS[load], sum = r.running.map((v, i) => v + r.waiting[i])
  return r.t[sum.indexOf(Math.max(...sum))]
}

/** A batch with 256 places, the queue in front of it, and the KV cache as a stack of 50 slabs of 2% each. */
export function createServerScene(host: HTMLElement, o: OptimOptions<ServerStatus>): OptimControls {
  let still = o.still, playing = !still, load: Load = '75', clock = 0, rest = 0, chosen = false, last = ''
  const stage = new Stage(host, { fov: 30, distance: 5.6, yaw: -0.34, pitch: 0.2, pitchRange: [-0.1, 1.2], fit: [1.8, 1.06] }), { root } = stage
  const places = new Cells(root, SEATS, 0.04), batch = new Cells(root, SEATS), queue = new Cells(root, QUEUE), glass = new Cells(root, 1, 0.02), cache = new Cells(root, SLABS, 0.04)
  const clear = glass.mesh.material as MeshStandardMaterial
  clear.transparent = true
  clear.opacity = 0.16
  clear.depthWrite = false
  const names = [tag('Queue', 'is-focus'), tag('The batch: 256 places', 'is-focus'), tag('KV cache', 'is-focus')]
  o.labels.replaceChildren(...names)
  let c = tint(stage)
  const place = (i: number) => [-0.62 + (i % SIDE) * GAP, (Math.floor(i / SIDE) - (SIDE - 1) / 2) * GAP] as const
  const done = () => clock >= end(load)

  function show() {
    const now = at(load, clock), hot = load === '75' ? c.green : c.amber, key = `${load} ${now.running} ${now.waiting} ${now.kv.toFixed(2)} ${Math.floor(clock)}`
    if (key === last) return
    last = key
    for (let i = 0; i < SEATS; i++) {
      const [x, y] = place(i)
      if (i < now.running) batch.set(i, x, y, 0.05, 0.074, 0.074, 0.13, hot); else batch.hide(i)
    }
    for (let i = 0; i < QUEUE; i++) {
      if (i < now.waiting) queue.set(i, -0.96 - Math.floor(i / 13) * 0.12, (i % 13 - 6) * 0.115, 0.05, 0.08, 0.08, 0.13, c.pink); else queue.hide(i)
    }
    for (let i = 0; i < SLABS; i++) if (i < Math.round(now.kv * SLABS)) cache.set(i, 1.4, -0.75 + (i + 0.5) * 0.03, 0, 0.34, 0.023, 0.34, c.blue); else cache.hide(i)
    o.onStatus({ load, seconds: Math.floor(clock), ...now, top: top(load, clock), done: done() })
  }
  function paintAll() {
    c = tint(stage)
    const floor = new Color().copy(c.muted).lerp(c.bg, 0.8)
    for (let i = 0; i < SEATS; i++) { const [x, y] = place(i); places.set(i, x, y, -0.05, 0.08, 0.08, 0.02, floor) }
    glass.set(0, 1.4, 0, 0, 0.42, 1.5, 0.42, c.muted)
    places.jump()
    glass.jump()
    names.forEach((el, i) => paint(el, [c.pink, load === '75' ? c.green : c.amber, c.blue][i]))
    last = ''
    show()
    if (still) [batch, queue, cache].forEach((x) => x.jump())
  }
  function begin(next: Load) {
    load = next
    clock = still ? fullest(load) : 0
    rest = 0
    paintAll()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      if (!done()) { clock = Math.min(end(load), clock + dt * FAST); show() }
      else if ((rest += dt) > 3.5) begin(chosen ? load : load === '75' ? '120' : '75')
      sway(stage, dt, swing)
    }
    const k = dt || 1 / 60
    for (const x of [batch, queue, cache]) busy = x.move(k, 12) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(names[0], stage, new Vector3(-1.02, -0.78, 0.05), 0, 16)
    pin(names[1], stage, new Vector3(0.08, 0.78, 0.05), 0, -14)
    pin(names[2], stage, new Vector3(1.4, -0.8, 0), 0, 18)
    return busy
  }
  begin(still ? '120' : '75')
  stage.start((dt) => update(Math.max(0, dt)), paintAll)
  return {
    again() { begin(load) },
    choose(mode) { chosen = true; begin(mode as Load) },
    setPlaying(on) { playing = on; const was = still; still = o.still && !on; if (on && (was || done())) begin(load); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
