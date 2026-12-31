import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { BATCHES, GPUS, PIPE, type Flow } from './p3'

/** `t`: whole time units that have passed. `idle`: idle time units of the four GPUs together. */
export interface PipeStatus { flow: Flow; t: number; idle: number; done: boolean }
const UNIT = 0.38, TOP = 0.34, MAX_IDLE = 9
const X = (d: number) => (d - (GPUS - 1) / 2) * 0.92

/** A pipeline of four GPUs. Blocks are chunks of work on micro-batches; red cubes under a GPU count its idle time. */
export function createPipeScene(host: HTMLElement, o: OptimOptions<PipeStatus>): OptimControls {
  let still = o.still, playing = !still, flow: Flow = 'one', clock = 0, last = -1
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.36, pitch: 0.3, pitchRange: [-0.1, 1.2], fit: [2.05, 0.98] }), { root } = stage
  const plates = new Cells(root, GPUS, 0.08), work = new Cells(root, BATCHES, 0.14), waits = new Cells(root, GPUS * MAX_IDLE, 0.1)
  const names = Array.from({ length: GPUS }, (_, d) => tag(`GPU ${d + 1}`, 'is-focus')), idleTag = tag('idle time', 'is-focus')
  o.labels.replaceChildren(...names, idleTag)
  const time = () => Math.min(PIPE[flow].span, clock / UNIT)
  const done = () => clock / UNIT >= PIPE[flow].span
  const idleOf = (d: number, t: number) => t - PIPE[flow].ops.reduce((sum, op) => sum + (op[2] === d ? Math.max(0, Math.min(t, op[4]) - op[3]) : 0), 0)
  const report = () => {
    const t = Math.floor(time() + 1e-6)
    o.onStatus({ flow, t, idle: Array.from({ length: GPUS }, (_, d) => Math.floor(idleOf(d, t) + 1e-6)).reduce((a, b) => a + b, 0), done: done() })
  }

  function place() {
    const c = tint(stage), t = time(), { ops } = PIPE[flow], quiet = new Color().copy(c.muted).lerp(c.bg, 0.45), plate = new Color().copy(c.muted).lerp(c.bg, 0.7)
    const busy = new Array(GPUS).fill(false)
    for (let m = 0; m < BATCHES; m++) {
      const z = flow === 'one' ? 0 : m < 4 ? 0.2 : -0.2
      let now: (typeof ops)[number] | undefined, before: (typeof ops)[number] | undefined, left = 0
      for (const op of ops) {
        if (op[0] !== m) continue
        if (op[4] > t) left++
        if (op[3] <= t && t < op[4]) now = op
        else if (op[4] <= t && (!before || op[4] > before[4])) before = op
      }
      if (now) {
        busy[now[2]] = true
        work.set(m, X(now[2]), TOP + 0.2, z, 0.6, 0.24, 0.3, now[1] ? c.blue : c.amber)
      } else if (before && left) work.set(m, X(before[2]) + ((m % 4) - 1.5) * 0.15, TOP + 0.1, z, 0.11, 0.11, 0.11, quiet)
      else work.hide(m)
    }
    for (let d = 0; d < GPUS; d++) {
      plates.set(d, X(d), TOP, 0, 0.78, 0.05, 0.86, busy[d] ? new Color().copy(c.muted).lerp(c.bg, 0.3) : plate)
      const idle = Math.floor(idleOf(d, t) + 1e-6)
      for (let i = 0; i < MAX_IDLE; i++) i < idle ? waits.set(d * MAX_IDLE + i, X(d), TOP - 0.16 - i * 0.105, 0, 0.5, 0.075, 0.3, c.pink) : waits.hide(d * MAX_IDLE + i)
      paint(names[d], busy[d] ? c.text : c.muted)
    }
    paint(idleTag, c.pink)
    idleTag.style.opacity = t >= 1 ? '1' : '0'
    if (still) for (const cells of [plates, work, waits]) cells.jump()
  }
  function begin(next: Flow) {
    flow = next
    clock = still ? PIPE[flow].span * UNIT : 0
    last = -1
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = (playing && !done()) || stage.dragging
    if (playing && !done()) {
      clock += dt
      const t = Math.floor(time() + 1e-6)
      if (t !== last || done()) { last = t; report() }
      place()
      sway(stage, dt, swing)
    }
    const k = dt || 1 / 60
    busy = plates.move(k, 8) || busy
    busy = work.move(k, 12) || busy
    busy = waits.move(k, 9) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    names.forEach((el, d) => pin(el, stage, new Vector3(X(d), TOP + 0.5, 0), 0, -6))
    pin(idleTag, stage, new Vector3(X(0) - 0.42, TOP - 0.3, 0), -34, 0)
    return busy
  }
  begin('one')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(flow) },
    choose(mode) { begin(mode as Flow) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
