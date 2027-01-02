import { Color, CylinderGeometry, Euler, InstancedMesh, Matrix4, MeshStandardMaterial, Quaternion, SphereGeometry, Vector3 } from 'three'
import { ease, Stage, type StageOptions } from '../stage'
import { paint, sway, tag, tint, Trail, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'

/** One line of the side panel: a name, a value and how to colour the value. */
export type Row = [string, string, ('good' | 'bad')?]
export interface Now { mode: string; done: boolean; rows: Row[]; say: string }
export type Tints = ReturnType<typeof tint>
export const at = (x: number, y: number, z: number) => new Vector3(x, y, z)
/** 0 before `from`, 1 after `to`, smooth between them. */
export const part = (t: number, from: number, to: number) => ease((t - from) / (to - from))
export const mix = (a: number, b: number, k: number) => a + (b - a) * k

const UP = new Vector3(0, 1, 0), m = new Matrix4(), q = new Quaternion(), dir = new Vector3(), mid = new Vector3(), size = new Vector3()
/** Straight sticks in one draw call. They are drawn again at every frame, in the order of the calls. */
export class Rods {
  private mesh: InstancedMesh
  private used = 0
  constructor(private f: Film, private n: number) {
    this.mesh = new InstancedMesh(new CylinderGeometry(1, 1, 1, 10), new MeshStandardMaterial({ roughness: 0.6 }), n)
    this.mesh.frustumCulled = false
    f.stage.root.add(this.mesh)
  }
  clear() { this.used = 0 }
  /** `k` is how much of the stick is there, counted from its start. */
  line(a: Vector3, b: Vector3, radius: number, c: Color, k = 1) {
    if (k <= 0.001) return
    if (this.f.seen) { this.f.seen.push({ p: a.clone() }, { p: a.clone().lerp(b, k) }); return }
    if (this.used >= this.n) return
    dir.copy(b).sub(a).multiplyScalar(k)
    const long = dir.length()
    if (long < 1e-5) return
    mid.copy(a).addScaledVector(dir, 0.5)
    this.mesh.setMatrixAt(this.used, m.compose(mid, q.setFromUnitVectors(UP, dir.divideScalar(long)), size.set(radius, long, radius)))
    this.mesh.setColorAt(this.used++, c)
  }
  flush() {
    this.mesh.count = this.used
    this.mesh.instanceMatrix.needsUpdate = true
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true
  }
}

/** A point that must stay in view, and the room in pixels that a name needs around it. */
interface Spot { p: Vector3; name?: { dx: number; dy: number; w: number; h: number } }
/** Boxes that can also be measured: while the film looks for its frame, they only write down where they would be. */
class Boxes extends Cells {
  constructor(private f: Film, n: number, radius: number) { super(f.stage.root, n, radius) }
  set(i: number, x: number, y: number, z: number, w: number, h: number, d: number, c: Color) {
    const { seen } = this.f
    if (!seen) return super.set(i, x, y, z, w, h, d, c)
    for (let k = 0; k < 8; k++) seen.push({ p: at(x + (k & 1 ? w : -w) / 2, y + (k & 2 ? h : -h) / 2, z + (k & 4 ? d : -d) / 2) })
  }
}

interface Name { el: HTMLSpanElement; at: Vector3; dx: number; dy: number; on: boolean }
export class Film {
  c: Tints
  cells: Cells[] = []
  sizes: number[] = []
  sticks: Rods[] = []
  names: Name[] = []
  /** filled only while the film looks for its frame */
  seen: Spot[] | null = null
  fixed: Spot[] = []
  constructor(public stage: Stage, private host: HTMLElement) { this.c = tint(stage) }
  boxes(n: number, radius = 0.1) { const b = new Boxes(this, n, radius); this.cells.push(b); this.sizes.push(n); return b }
  private shaped(n: number, g: SphereGeometry | CylinderGeometry) { const b = this.boxes(n); b.mesh.geometry.dispose(); b.mesh.geometry = g; return b }
  balls(n: number) { return this.shaped(n, new SphereGeometry(0.5, 18, 12)) }
  discs(n: number) { return this.shaped(n, new CylinderGeometry(0.5, 0.5, 1, 48)) }
  rods(n: number) { const r = new Rods(this, n); this.sticks.push(r); return r }
  /** points of an object that the film does not draw itself */
  keep(points: Vector3[]) { this.fixed.push(...points.map((p) => ({ p: p.clone() }))) }
  trail(points: Vector3[], radius: number) { this.keep(points); const t = new Trail(points, radius); this.stage.root.add(t.mesh); return t }
  /** A name. Call the result in every drawing where the name must show. `focus` gives it a frame. */
  name(focus = false) {
    const el = tag('', focus ? 'is-focus' : ''), n: Name = { el, at: new Vector3(), dx: 0, dy: 0, on: false }
    // a plain name gets a soft ground, so that it can be read on top of a bright object
    if (!focus) Object.assign(el.style, { background: 'color-mix(in srgb, var(--bg) 74%, transparent)', borderRadius: '5px', padding: '0 4px' })
    this.names.push(n)
    this.host.append(el)
    return (text: string, c: Color, x: number, y: number, z: number, dx = 0, dy = 0) => {
      if (el.textContent !== text) el.textContent = text
      if (this.seen) { this.seen.push({ p: at(x, y, z), name: { dx, dy, w: el.offsetWidth / 2 + 7, h: el.offsetHeight / 2 + 5 } }); return }
      paint(el, c)
      if (!focus) el.style.color = `#${c.getHexString()}`
      n.at.set(x, y, z); n.dx = dx; n.dy = dy; n.on = true
    }
  }
  dim = (c: Color, k: number) => new Color().copy(c).lerp(this.c.bg, k)
  /** Puts every name beside its point, inside the picture, clear of the other names and of the play button. */
  place() {
    const { stage } = this, all = this.names.filter((n) => n.on).map((n) => {
      const p = stage.toScreen(n.at.clone().applyMatrix4(stage.root.matrixWorld))
      return { el: n.el, x: p.x + n.dx, y: p.y + n.dy, w: n.el.offsetWidth / 2 + 3, h: n.el.offsetHeight / 2 + 2 }
    })
    const inside = () => { for (const a of all) { a.x = Math.min(stage.width - a.w - 3, Math.max(a.w + 3, a.x)); a.y = Math.min(stage.height - a.h - 3, Math.max(a.h + 3, a.y)); if (a.x + a.w > stage.width - 58) a.y = Math.min(a.y, stage.height - 58 - a.h) } }
    inside()
    for (let turn = 0; turn < 6; turn++) {
      let free = true
      all.forEach((a, i) => { for (const b of all.slice(i + 1)) {
        const deep = a.h + b.h - Math.abs(a.y - b.y)
        if (deep <= 0.5 || a.w + b.w <= Math.abs(a.x - b.x)) continue
        const way = a.y <= b.y ? deep / 2 : -deep / 2
        a.y -= way; b.y += way; free = false
      } })
      if (free) break
      inside()
    }
    for (const a of all) a.el.style.transform = `translate(-50%, -50%) translate(${a.x}px, ${a.y}px)`
  }
  get narrow() { return this.stage.width < 380 }
}

export interface Script {
  view: { yaw: number; pitch: number }
  modes: string[]
  /** seconds that one mode plays */
  length: number | ((mode: string) => number)
  /** how fast boxes glide to their place */
  speed?: number
  /** makes the objects, and gives the function that draws one moment */
  build(f: Film): (mode: string, t: number, c: Tints) => { rows: Row[]; say?: string }
}

/** A short film with one button for each mode. It plays every mode once and then rests, so a finished scene costs nothing. */
export const film = (s: Script) => (host: HTMLElement, o: OptimOptions<Now>): OptimControls => {
  let still = o.still, playing = !still, mode = o.first ?? s.modes[0], time = 0, rest = 0, chosen = false, told = ''
  const look: StageOptions = { fov: 30, distance: 5, pitchRange: [-0.1, 1.3], fit: [0, 0], ...s.view }, stage = new Stage(host, look)
  o.labels.replaceChildren()
  const f = new Film(stage, o.labels), paintAt = s.build(f), swing = { t: 0 }
  let wide = 0, high = 0
  const length = () => (typeof s.length === 'number' ? s.length : s.length(mode)), done = () => time >= length()
  function draw() {
    f.cells.forEach((b, i) => { for (let j = 0; j < f.sizes[i]; j++) b.hide(j) })
    f.sticks.forEach((r) => r.clear())
    f.names.forEach((n) => { n.on = false })
    const { rows, say = '' } = paintAt(mode, Math.min(time, length()), f.c), now: Now = { mode, done: done(), rows, say: done() ? say : '' }
    f.sticks.forEach((r) => r.flush())
    f.names.forEach((n) => { n.el.style.opacity = n.on ? '1' : '0' })
    if (still) f.cells.forEach((b) => b.jump())
    const line = JSON.stringify(now)
    if (line !== told) { told = line; o.onStatus(now) }
  }
  /** Plays all modes without drawing them, and puts the camera as near as it can go with everything in view. */
  function frame() {
    wide = stage.width; high = stage.height
    const spots: Spot[] = [...f.fixed]
    for (const one of s.modes) for (let i = 1; i <= 10; i++) { f.seen = []; paintAt(one, ((typeof s.length === 'number' ? s.length : s.length(one)) * i) / 10, f.c); spots.push(...f.seen) }
    f.seen = null
    const turn = new Euler(s.view.pitch, s.view.yaw, 0), tan = Math.tan((look.fov * Math.PI) / 360), pts = spots.map(({ p, name }) => ({ p: p.clone().applyEuler(turn), name }))
    // for one distance: how far the scene may move to each side, and up and down, with everything still inside
    const room = (d: number) => {
      const r = { left: -9, right: 9, low: -9, top: 9 }
      for (const { p, name } of pts) {
        const px = ((d - p.z) * tan * 2) / high, side = name ? name.w : 12, tall = name ? name.h : 12, dx = name?.dx ?? 0, dy = name?.dy ?? 0
        r.left = Math.max(r.left, (-wide / 2 + side - dx) * px - p.x); r.right = Math.min(r.right, (wide / 2 - side - dx) * px - p.x)
        r.low = Math.max(r.low, (-high / 2 + tall + dy) * px - p.y); r.top = Math.min(r.top, (high / 2 - tall + dy) * px - p.y)
      }
      return r
    }
    let near = 2.2, far = 16
    for (let i = 0; i < 22; i++) { const d = (near + far) / 2, r = room(d); if (r.left <= r.right && r.low <= r.top) far = d; else near = d }
    const r = room(far)
    stage.root.position.set((r.left + r.right) / 2, (r.low + r.top) / 2, 0)
    look.distance = far
    stage.camera.position.z = far
    stage.camera.updateMatrixWorld()
    draw()
  }
  function begin(next = mode) {
    mode = next
    time = still ? 1e3 : 0
    rest = 0
    draw()
    stage.invalidate()
  }
  function update(dt: number) {
    let busy = stage.dragging
    if (stage.width !== wide || stage.height !== high) frame()
    if (playing && !done()) { time += dt; draw(); sway(stage, dt, swing, 0.05); busy = true }
    else if (playing && !chosen && s.modes.indexOf(mode) < s.modes.length - 1) {
      busy = true
      if ((rest += dt) > 3) begin(s.modes[s.modes.indexOf(mode) + 1])
    }
    for (const b of f.cells) busy = b.move(dt || 1 / 60, s.speed ?? 9) || busy
    stage.root.rotation.set(stage.pitch, stage.yaw, 0)
    stage.root.updateMatrixWorld()
    f.place()
    return busy
  }
  begin()
  stage.start((dt) => update(Math.max(0, dt)), () => { f.c = tint(stage); draw() })
  return {
    again() { begin() },
    choose(next) { chosen = true; begin(next) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && done() && !chosen && !o.still) begin(s.modes[0]); else if (on && done()) begin(); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
