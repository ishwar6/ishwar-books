import { BufferAttribute, BufferGeometry, Color, CylinderGeometry, DoubleSide, InstancedMesh, Matrix4, Mesh, MeshStandardMaterial, Quaternion, SphereGeometry, Vector3, type Group } from 'three'
import { Cells } from '../infer/cells'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { approach, Stage } from '../stage'

/** What the panel beside a history scene knows. `last`: the scene has reached its result. */
export interface Status { mode: string; step: number; last: boolean }
export type Colours = ReturnType<typeof tint>
export type V3 = [number, number, number]
export const v = (p: V3) => new Vector3(...p)
/** A colour that fades into the background: 0 is the colour itself, 1 is the background. */
export const fade = (k: Color, c: Colours, by: number) => new Color().copy(k).lerp(c.bg, by)

/** Anything with numbered parts: a drawing puts the parts it wants, and the rest disappear. */
interface Part { begin(): void; end(): void; jump(): void; move(dt: number): boolean }

/** Boxes or balls. A part glides to where the last drawing put it. */
class Solids implements Part {
  private cells: Cells
  private used = new Set<number>()
  constructor(root: Group, private n: number, round: number, private speed: number, detail?: number) {
    this.cells = new Cells(root, n, round)
    if (detail) { this.cells.mesh.geometry.dispose(); this.cells.mesh.geometry = new SphereGeometry(0.5, detail, Math.ceil(detail * 0.7)) }
  }
  box(i: number, p: V3, s: V3, c: Color) { this.used.add(i); this.cells.set(i, ...p, ...s, c) }
  ball(i: number, p: V3, size: number, c: Color) { this.box(i, p, [size, size, size], c) }
  begin() { this.used.clear() }
  end() { for (let i = 0; i < this.n; i++) if (!this.used.has(i)) this.cells.hide(i) }
  jump() { this.cells.jump() }
  move(dt: number) { return this.cells.move(dt, this.speed) }
}

const UP = new Vector3(0, 1, 0), m = new Matrix4(), q = new Quaternion(), a = new Vector3(), b = new Vector3(), mid = new Vector3(), size = new Vector3()
/** Round bars from one point to another. */
class Rods implements Part {
  private mesh: InstancedMesh
  private now: Float32Array
  private want: Float32Array
  private used = new Set<number>()
  constructor(root: Group, private n: number, private speed: number, sides: number) {
    this.mesh = new InstancedMesh(new CylinderGeometry(1, 1, 1, sides, 1), new MeshStandardMaterial({ roughness: 0.5 }), n)
    this.mesh.frustumCulled = false
    this.now = new Float32Array(n * 10)
    this.want = new Float32Array(n * 10)
    root.add(this.mesh)
  }
  rod(i: number, from: V3, to: V3, r: number, c: Color) {
    const o = i * 10
    this.used.add(i)
    this.want.set([...from, ...to, r, c.r, c.g, c.b], o)
    if (!this.now[o + 6]) this.now.set([...from, ...from, 0, c.r, c.g, c.b], o)   // a new bar grows out of its first end
  }
  begin() { this.used.clear() }
  end() { for (let i = 0; i < this.n; i++) if (!this.used.has(i)) this.want[i * 10 + 6] = 0 }
  jump() { this.now.set(this.want); this.draw() }
  move(dt: number) {
    const k = approach(dt, this.speed)
    let busy = false
    for (let i = 0; i < this.now.length; i++) { const d = this.want[i] - this.now[i]; if (Math.abs(d) > 0.0006) { this.now[i] += d * k; busy = true } else this.now[i] = this.want[i] }
    this.draw()
    return busy
  }
  private draw() {
    const w = this.now, c = new Color()
    for (let i = 0; i < this.n; i++) {
      const o = i * 10, r = w[o + 6]
      a.set(w[o], w[o + 1], w[o + 2]); b.set(w[o + 3], w[o + 4], w[o + 5])
      mid.addVectors(a, b).multiplyScalar(0.5); b.sub(a)
      const len = b.length()
      if (r < 1e-4 || len < 1e-4) size.set(1e-5, 1e-5, 1e-5)
      else { q.setFromUnitVectors(UP, b.divideScalar(len)); size.set(r, len, r) }
      this.mesh.setMatrixAt(i, m.compose(mid, q, size))
      this.mesh.setColorAt(i, c.setRGB(w[o + 7], w[o + 8], w[o + 9]))
    }
    this.mesh.instanceMatrix.needsUpdate = true
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true
  }
}

/** A bent sheet of nx by nz points. */
class Sheet implements Part {
  private mesh: Mesh<BufferGeometry, MeshStandardMaterial>
  private now: Float32Array
  private want: Float32Array
  private on = false
  constructor(root: Group, private nx: number, private nz: number, private speed: number, private opacity: number) {
    const n = nx * nz, index: number[] = []
    for (let j = 0; j < nz - 1; j++) for (let i = 0; i < nx - 1; i++) { const k = j * nx + i; index.push(k, k + nx, k + 1, k + 1, k + nx, k + nx + 1) }
    const g = new BufferGeometry().setAttribute('position', new BufferAttribute(new Float32Array(n * 3), 3)).setAttribute('color', new BufferAttribute(new Float32Array(n * 3), 3))
    g.setIndex(index)
    this.mesh = new Mesh(g, new MeshStandardMaterial({ vertexColors: true, side: DoubleSide, roughness: 0.75, transparent: true, opacity, depthWrite: opacity > 0.9 }))
    this.mesh.frustumCulled = false
    this.now = new Float32Array(n * 6)
    this.want = new Float32Array(n * 6)
    this.mesh.visible = false
    root.add(this.mesh)
  }
  /** `f` gets u and w from 0 to 1 and gives a point and its colour. */
  shape(f: (u: number, w: number) => { p: V3; c: Color }) {
    this.on = true
    for (let j = 0; j < this.nz; j++) for (let i = 0; i < this.nx; i++) {
      const { p, c } = f(i / (this.nx - 1), j / (this.nz - 1))
      this.want.set([...p, c.r, c.g, c.b], (j * this.nx + i) * 6)
    }
    if (!this.mesh.visible) { this.now.set(this.want); this.fresh = true }
  }
  begin() { this.on = false }
  end() { this.mesh.visible = this.on; this.mesh.material.opacity = this.opacity }
  jump() { this.now.set(this.want); this.draw() }
  move(dt: number) {
    const k = approach(dt, this.speed)
    let busy = false
    for (let i = 0; i < this.now.length; i++) { const d = this.want[i] - this.now[i]; if (Math.abs(d) > 0.0008) { this.now[i] += d * k; busy = true } else this.now[i] = this.want[i] }
    if (busy || this.fresh) this.draw()
    return busy
  }
  private fresh = true
  private draw() {
    const g = this.mesh.geometry, p = g.getAttribute('position') as BufferAttribute, c = g.getAttribute('color') as BufferAttribute
    for (let i = 0; i < this.nx * this.nz; i++) { const o = i * 6; p.setXYZ(i, this.now[o], this.now[o + 1], this.now[o + 2]); c.setXYZ(i, this.now[o + 3], this.now[o + 4], this.now[o + 5]) }
    p.needsUpdate = c.needsUpdate = true
    g.computeVertexNormals()
    this.fresh = false
  }
}

export interface Tools {
  boxes(n: number, round?: number): Solids
  balls(n: number, detail?: number): Solids
  rods(n: number, sides?: number): Rods
  sheet(nx: number, nz: number, opacity?: number): Sheet
  /** A name that follows a point. dx and dy move it, in pixels. */
  label(text: string, at: V3, c: Color, dx?: number, dy?: number): void
  /** A small name without a border, for names that stand close together. They are not moved apart. */
  small(text: string, at: V3, c: Color, dx?: number, dy?: number): void
  /** width of the picture in pixels */
  width(): number
}
export interface Spec {
  yaw: number
  pitch: number
  fit: [number, number]
  pitchRange?: [number, number]
  /** how fast parts glide */
  speed?: number
  first: string
  /** number of the last step of a mode */
  steps(mode: string): number
  /** seconds before the next step */
  wait(mode: string, step: number): number
  /** modes that follow by themselves, once, until a person picks one */
  tour?: string[]
  build(t: Tools): (mode: string, step: number, c: Colours) => void
}

/** A scene that goes through numbered steps, rests at the end, and can be asked for another mode. */
export const lesson = (spec: Spec) => (host: HTMLElement, o: OptimOptions<Status>): OptimControls => {
  let still = o.still, playing = !still, mode = o.first ?? spec.first, step = 0, clock = 0, chosen = false
  const stage = new Stage(host, { fov: 30, distance: 3, yaw: spec.yaw, pitch: spec.pitch, pitchRange: spec.pitchRange ?? [-0.1, 1.4], fit: [spec.fit[0] * 1.1, spec.fit[1] * 1.12] }), { root } = stage
  const parts: Part[] = [], speed = spec.speed ?? 8
  const add = <P extends Part>(p: P) => { parts.push(p); return p }
  const names: { el: HTMLElement; at: Vector3; dx: number; dy: number; free: boolean }[] = []
  let count = 0
  const name = (free: boolean) => (text: string, at: V3, c: Color, dx = 0, dy = 0) => {
    const ink = free && c.equals(stage.palette.bg)   // dark on a bright tile, bright on a dark one
    const old = names[count++], it = old ?? { el: tag(''), at: new Vector3(), dx: 0, dy: 0, free }
    if (!old) { names.push(it); o.labels.append(it.el) }
    it.el.className = `tg-label ${free ? 'opt-goal' : 'is-focus'}`
    it.el.textContent = text
    it.el.style.fontSize = free ? '14px' : ''
    it.el.style.textShadow = ink ? 'none' : ''
    it.at.set(...at)
    Object.assign(it, { dx, dy, free })
    it.el.style.opacity = '1'
    paint(it.el, c)
  }
  const paintAll = spec.build({
    boxes: (n, round = 0.1) => add(new Solids(root, n, round, speed)),
    balls: (n, detail = 16) => add(new Solids(root, n, 0.1, speed, detail)),
    rods: (n, sides = 10) => add(new Rods(root, n, speed, sides)),
    sheet: (nx, nz, opacity = 1) => add(new Sheet(root, nx, nz, speed, opacity)),
    label: name(false), small: name(true), width: () => stage.width,
  })
  const end = () => spec.steps(mode)
  function draw() {
    count = 0
    parts.forEach((p) => p.begin())
    paintAll(mode, step, tint(stage))
    parts.forEach((p) => p.end())
    names.forEach((n, i) => { if (i >= count) n.el.style.opacity = '0' })
    if (still) parts.forEach((p) => p.jump())
  }
  const report = () => o.onStatus({ mode, step, last: step >= end() })
  function begin(next = mode) {
    mode = next
    step = still ? end() : 0
    clock = 0
    draw()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    const next = !chosen && spec.tour ? spec.tour[spec.tour.indexOf(mode) + 1] : undefined
    let busy = (playing && (step < end() || !!next)) || stage.dragging
    if (playing) {
      if (step < end()) {
        clock += dt
        let moved = false
        while (step < end() && clock >= spec.wait(mode, step)) { clock -= spec.wait(mode, step); step++; moved = true }
        if (moved) { draw(); report() }
      } else if (next && (clock += dt) > 4) begin(next)
      if (busy) sway(stage, dt, swing)
    }
    for (const p of parts) busy = p.move(dt || 1 / 60) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    place()
    return busy
  }
  /** Puts each name at its point. A name that would cover an earlier one moves up or down. */
  function place() {
    const taken = [{ x: stage.width - 34, y: stage.height - 34, w: 28, h: 28 }]   // the play button
    for (let i = 0; i < count; i++) {
      const n = names[i], p = pin(n.el, stage, n.at, n.dx, n.dy)
      if (n.free) continue
      const w = n.el.offsetWidth / 2 + 3, h = n.el.offsetHeight / 2 + 2
      const hit = (y: number) => taken.some((t) => Math.abs(t.x - p.x) < t.w + w && Math.abs(t.y - y) < t.h + h)
      let y = p.y
      for (let k = 1; hit(y) && k < 40; k++) { const t = p.y + (k % 2 ? 1 : -1) * Math.ceil(k / 2) * 5; if (t > h && t < stage.height - h) y = t }
      if (y !== p.y) n.el.style.transform = `translate(-50%, -50%) translate(${p.x}px, ${y}px)`
      taken.push({ x: p.x, y, w, h })
    }
  }
  begin()
  stage.start((dt) => update(Math.max(0, dt)), draw)
  return {
    again() { begin() },
    choose(next) { chosen = true; begin(next) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && step >= end()) begin(); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
