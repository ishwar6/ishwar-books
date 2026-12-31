import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from './cells'
import { BLOCKS, REQUESTS, SLOTS, type Way } from './numbers'
import { runMemory } from './part3'

export interface PagingStatus { way: Way; step: number; steps: Record<Way, number>; running: number; waiting: number; done: number; used: number; end: boolean; /** the request that the reader follows, and its block table */ follow: number; table: number[] }
const RUNS: Record<Way, ReturnType<typeof runMemory>> = { slabs: runMemory('slabs'), pages: runMemory('pages') }
const GAP = 0.27, TALL = 0.44, PACE = 0.058, STILL = 45   // seconds for one step; the step that the still picture shows

export function createPagingScene(host: HTMLElement, o: OptimOptions<PagingStatus>): OptimControls {
  let still = o.still, playing = !still, way: Way = 'slabs', step = 0, clock = 0, rest = 0, chosen = false, follow = -1
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: 0.5, pitch: 0.78, pitchRange: [0.2, 1.45], fit: [1.95, 1.36] }), { root } = stage
  const floor = new Cells(root, BLOCKS, 0.08), full = new Cells(root, BLOCKS, 0.08), queue = new Cells(root, REQUESTS.length)
  const names = [tag('GPU memory for the KV cache'), tag('Waiting')]
  o.labels.replaceChildren(...names)
  const moment = () => RUNS[way][step], last = () => RUNS[way].length - 1
  const report = () => { const m = moment(); o.onStatus({ way, step, steps: { slabs: RUNS.slabs.length - 1, pages: RUNS.pages.length - 1 }, running: m.running, waiting: m.waiting, done: m.done, used: m.used, end: step >= last(), follow, table: follow < 0 ? [] : m.tables[follow] }) }
  function place() {
    const c = tint(stage), hues = [c.amber, c.blue, c.green, c.violet, c.pink], m = moment(), col = new Color()
    const of = (r: number) => col.copy(hues[r % 5]).lerp(r % 2 ? c.text : c.bg, r >= 5 ? 0.28 : 0).lerp(c.bg, follow < 0 || r === follow ? 0 : 0.8)
    for (let b = 0; b < BLOCKS; b++) {
      const x = ((b % 8) - 3.5) * GAP, z = (Math.floor(b / 8) - 3.5) * GAP, r = m.owner[b], h = (m.fill[b] / SLOTS) * TALL
      floor.set(b, x, -0.02, z, GAP * 0.9, 0.04, GAP * 0.9, r < 0 ? col.copy(c.muted).lerp(c.bg, 0.72) : of(r).lerp(c.bg, 0.58))
      if (r >= 0 && h) full.set(b, x, h / 2 + 0.005, z, GAP * 0.72, h, GAP * 0.72, of(r)); else full.hide(b)
    }
    for (let r = 0; r < REQUESTS.length; r++) {
      const place = r - (REQUESTS.length - m.waiting)
      if (place < 0) queue.hide(r); else queue.set(r, 1.42 + Math.floor(place / 8) * 0.2, 0.08, (place % 8 - 3.5) * GAP, 0.14, 0.14, 0.14, of(r))
    }
    paint(names[0], c.text)
    paint(names[1], c.text)
    names[1].style.opacity = m.waiting ? '1' : '0'
    if (still) [floor, full, queue].forEach((x) => x.jump())
  }
  /** `keep`: the other way to store, at the same step, so the two can be compared. */
  function begin(next = way, keep = false) {
    const at = keep && step < last() ? step : 0
    way = next
    step = still ? STILL : Math.min(at, last() - 1)
    clock = rest = 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      clock += dt
      if (step < last()) { if (clock > (step ? PACE : 1.2)) { clock = 0; step++; place(); report() } }
      else if ((rest += dt) > 3.5) begin(chosen ? way : way === 'slabs' ? 'pages' : 'slabs')
      sway(stage, dt, swing)
    }
    for (const x of [floor, full, queue]) busy = x.move(dt || 1 / 60, 16) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(names[0], stage, new Vector3(-GAP, TALL, -4 * GAP), 0, -30)
    pin(names[1], stage, new Vector3(1.45, 0, 4 * GAP), 0, 16)
    return busy
  }
  begin(still ? 'pages' : 'slabs')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin() },
    choose(mode) {
      chosen = true
      if (mode[0] !== '#') return begin(mode as Way, true)
      follow = Number(mode.slice(1))   // '#3' follows a request, '#-1' shows all
      place()
      report()
      stage.invalidate()
    },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && step >= last()) begin(); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
