import { Vector3, type Color } from 'three'
import { Stage } from '../stage'
import { Trail, paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from './cells'
import data from './sharedPrefix.json'

export type Sharing = 'off' | 'on' | 'early'
export interface PrefixStatus { mode: Sharing; asked: number; blocks: number; read: number; done: boolean }
export const PREFIX = data
/** One box is 8 blocks of 16 tokens. A prompt is 16 boxes that all requests have in common, and one of its own. */
export const ROWS = 8, BOX = 8
const COMMON = data.shared / data.block / BOX, WIDE = COMMON + data.own / data.block / BOX
const STEP = 0.95, GAP = 0.142, SIZE = 0.118, DEEP = 0.17, TOP = 0.56, FLOOR = -0.6
export const asks = (mode: Sharing, n: number) => {
  const kept = mode === 'on' && n > 0 ? data.shared * (n - 1) : 0, read = n * (data.shared + data.own) - kept
  return { read, blocks: read / data.block }
}

/** Above: what each request reads as its prompt. Below: the blocks that exist in GPU memory. A line means "use the blocks that are there". */
export function createPrefixScene(host: HTMLElement, o: OptimOptions<PrefixStatus>): OptimControls {
  let still = o.still, playing = !still, mode: Sharing = 'off', clock = 0, rest = 0, chosen = false, last = -1
  const stage = new Stage(host, { fov: 30, distance: 5.8, yaw: -0.42, pitch: 0.42, pitchRange: [-0.1, 1.3], fit: [1.62, 1.16] }), { root } = stage
  const prompts = new Cells(root, ROWS * WIDE, 0.1), memory = new Cells(root, ROWS * WIDE, 0.1), moving = new Cells(root, WIDE, 0.1), slab = new Cells(root, 1, 0.01)
  const names = [tag('8 requests, as sent', 'is-focus'), tag('blocks in GPU memory', 'is-focus')]
  o.labels.replaceChildren(...names)
  const X = (i: number) => (i - (WIDE - 1) / 2) * GAP + (i >= COMMON ? 0.08 : 0), Z = (r: number) => (r - (ROWS - 1) / 2) * DEEP
  /** The one row of shared blocks lies at the back, so that the lines from every prompt to it stay visible. */
  const home = (r: number, i: number): [number, number, number] => [X(i), FLOOR, mode === 'on' && i < COMMON ? Z(0) : Z(r)]
  const links = Array.from({ length: ROWS - 1 }, (_, n) => {
    const l = new Trail([new Vector3(X(3 + n * 1.5), TOP - 0.06, Z(n + 1)), new Vector3(X(3 + n * 1.5), FLOOR + 0.08, Z(0))], 0.009)
    root.add(l.mesh)
    return l
  })
  let c = tint(stage)
  const colour = (i: number): Color => (i >= COMMON ? c.green : mode === 'early' && !i ? c.pink : c.amber)
  const stored = (r: number, i: number) => mode !== 'on' || !r || i >= COMMON
  const asked = () => Math.min(ROWS, Math.floor(clock / STEP + 1e-6)), done = () => asked() >= ROWS

  function show() {
    const n = asked()
    for (let r = 0; r < ROWS; r++) for (let i = 0; i < WIDE; i++) {
      const k = r * WIDE + i
      prompts.set(k, X(i), TOP, Z(r), SIZE, SIZE * 0.8, SIZE, r <= n && (r < n || !done()) ? colour(i) : c.muted)
      if (r < n && stored(r, i)) memory.set(k, ...home(r, i), SIZE, SIZE * 0.8, SIZE, colour(i)); else memory.hide(k)
    }
    links.forEach((l, i) => { l.mesh.visible = mode === 'on' && i + 1 < n })
    if (n !== last) { last = n; o.onStatus({ mode, asked: n, ...asks(mode, n), done: done() }) }
  }
  /** The boxes that this request has to compute fall into the memory. */
  function fall() {
    const r = asked(), k = Math.min(1, Math.max(0, (clock / STEP - r) * 1.5 - 0.3)), e = k * k * (3 - 2 * k)
    for (let i = 0; i < WIDE; i++) {
      if (r >= ROWS || k <= 0 || !stored(r, i)) { moving.hide(i); continue }
      const [x, y, z] = home(r, i)
      moving.set(i, x, TOP + (y - TOP) * e, Z(r) + (z - Z(r)) * e, SIZE, SIZE * 0.8, SIZE, colour(i))
    }
    moving.jump()
  }
  function paintAll() {
    c = tint(stage)
    slab.set(0, 0.04, FLOOR - 0.085, 0, WIDE * GAP + 0.2, 0.03, ROWS * DEEP + 0.08, c.muted.clone().lerp(c.bg, 0.72))
    slab.jump()
    links.forEach((l) => l.mesh.material.color.copy(c.amber))
    paint(names[0], c.text)
    paint(names[1], c.blue)
    last = -1
    show()
    fall()
    if (still) [prompts, memory].forEach((x) => x.jump())
  }
  function begin(next: Sharing) {
    mode = next
    clock = still ? ROWS * STEP : 0
    rest = 0
    for (let k = 0; k < ROWS * WIDE; k++) memory.hide(k)
    memory.jump()
    paintAll()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      if (!done()) { clock = Math.min(ROWS * STEP, clock + dt); show(); fall() }
      else if ((rest += dt) > 4) begin(chosen ? mode : mode === 'off' ? 'on' : mode === 'on' ? 'early' : 'off')
      sway(stage, dt, swing)
    }
    for (const x of [prompts, memory]) busy = x.move(dt || 1 / 60, 14) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(names[0], stage, new Vector3(0, TOP, Z(0)), 0, -34)
    pin(names[1], stage, new Vector3(X(3), FLOOR, Z(ROWS - 1)), 0, 44)
    return busy
  }
  begin(still ? 'on' : 'off')
  stage.start((dt) => update(Math.max(0, dt)), paintAll)
  return {
    again() { begin(mode) },
    choose(next) { chosen = true; begin(next as Sharing) },
    setPlaying(on) { playing = on; const was = still; still = o.still && !on; if (on && (was || done())) begin(mode); stage.invalidate() },
    dispose() { links.forEach((l) => l.dispose()); stage.dispose(); o.labels.replaceChildren() },
  }
}
