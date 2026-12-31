import { AmbientLight, Color, DirectionalLight, Group, PerspectiveCamera, Scene, Vector3, WebGLRenderer } from 'three'

export interface SceneControls { setPlaying(on: boolean): void; dispose(): void }
export interface StageOptions {
  fov: number
  distance: number
  yaw: number
  pitch: number
  pitchRange: [number, number]
  /** half width and half height, in world units, that must always fit */
  fit: [number, number]
  onTap?: (x: number, y: number, touch: boolean) => void
  onHover?: (x: number, y: number) => void
  onLeave?: () => void
  /** a person starts to turn the scene */
  onDrag?: () => void
}

export type Palette = { bg: Color; text: Color; muted: Color; accent: Color; blue: Color; violet: Color; green: Color; light: boolean }

function readPalette(): Palette {
  const css = getComputedStyle(document.documentElement)
  const c = (name: string) => new Color(css.getPropertyValue(name).trim())
  return { bg: c('--bg'), text: c('--text-strong'), muted: c('--faint'), accent: c('--accent'), blue: c('--h2'), violet: c('--h3'), green: c('--h4'), light: document.documentElement.dataset.theme === 'light' }
}

/** One canvas: sizing, theme, turning by hand, and a loop that runs only while the canvas is on screen. */
export class Stage {
  scene = new Scene()
  root = new Group()
  camera: PerspectiveCamera
  palette = readPalette()
  yaw: number
  pitch: number
  dragging = false
  /** the reader asked for less motion: turns happen at once, and nothing coasts */
  readonly still = matchMedia('(prefers-reduced-motion: reduce)').matches
  /** seconds since a person last turned the scene */
  sinceTouch = Infinity
  width = 1
  height = 1
  private renderer: WebGLRenderer
  private raf = 0
  private last = 0
  private spin = 0
  private dirty = true
  private seen = false
  private slow = 0
  private cleanup: (() => void)[] = []
  private update: (dt: number) => boolean = () => false
  private onTheme: () => void = () => {}

  constructor(private host: HTMLElement, private o: StageOptions) {
    this.renderer = new WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'low-power' })
    this.renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2))
    this.yaw = o.yaw
    this.pitch = o.pitch
    this.camera = new PerspectiveCamera(o.fov, 1, 0.1, 60)
    this.scene.add(this.root)
    const key = new DirectionalLight(0xffffff, 2.4), fill = new DirectionalLight(0xffffff, 0.7)
    key.position.set(2, 4, 5)
    fill.position.set(-4, -1, 2)
    this.scene.add(new AmbientLight(0xffffff, 1.5), key, fill)
    const canvas = this.renderer.domElement
    canvas.setAttribute('aria-hidden', 'true')
    host.prepend(canvas)
    this.listen(canvas)
  }

  start(update: (dt: number) => boolean, onTheme: () => void) {
    this.update = update
    this.onTheme = onTheme
    this.resize()
    onTheme()
    this.frame(0)
  }

  /** Ask for a new picture. The loop sleeps when nothing moves, and this wakes it. */
  invalidate() { this.dirty = true; this.wake() }

  /** Screen position (px inside the canvas) of a world point. `z` is the distance in front of the scene centre. */
  toScreen(v: Vector3) {
    const depth = this.camera.position.length() - v.distanceTo(this.camera.position)
    const p = v.clone().project(this.camera)
    return { x: ((p.x + 1) / 2) * this.width, y: ((1 - p.y) / 2) * this.height, z: depth }
  }

  private resize() {
    this.width = Math.max(1, this.host.clientWidth)
    this.height = Math.max(1, this.host.clientHeight)
    this.renderer.setSize(this.width, this.height, false)
    const { camera, o } = this, aspect = this.width / this.height, tan = Math.tan((o.fov * Math.PI) / 360)
    camera.aspect = aspect
    camera.position.set(0, 0, Math.max(o.distance, o.fit[1] / tan, o.fit[0] / (tan * aspect)))
    camera.updateProjectionMatrix()
    camera.updateMatrixWorld()
    this.invalidate()
  }

  private listen(canvas: HTMLCanvasElement) {
    const on = <K extends keyof HTMLElementEventMap>(type: K, fn: (e: HTMLElementEventMap[K]) => void) => {
      canvas.addEventListener(type, fn)
      this.cleanup.push(() => canvas.removeEventListener(type, fn))
    }
    let start: { x: number; y: number; px: number; py: number; id: number } | null = null, moved = false
    const at = (e: PointerEvent) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top] as const }
    on('pointerdown', (e) => {
      if (e.button !== 0) return
      start = { x: e.clientX, y: e.clientY, px: e.clientX, py: e.clientY, id: e.pointerId }
      moved = false
      this.spin = 0
    })
    on('pointermove', (e) => {
      if (start && e.pointerType === 'mouse' && !(e.buttons & 1) && !this.dragging) start = null   // released outside the canvas
      if (!start || e.pointerId !== start.id) { if (e.pointerType === 'mouse') this.o.onHover?.(...at(e)); return }
      const ax = Math.abs(e.clientX - start.x), ay = Math.abs(e.clientY - start.y)
      if (!moved && Math.hypot(ax, ay) < 6) return
      if (!moved && e.pointerType !== 'mouse' && ay >= ax) { start = null; return }   // a finger moving up or down scrolls the page
      if (!moved) { moved = true; this.o.onDrag?.(); this.dragging = true; canvas.setPointerCapture(e.pointerId); canvas.classList.add('is-dragging') }
      const dx = (e.clientX - start.px) / this.width, dy = (e.clientY - start.py) / this.height
      this.yaw += dx * 3.2
      this.spin = this.still ? 0 : dx * 3.2 * 60
      this.pitch = Math.min(this.o.pitchRange[1], Math.max(this.o.pitchRange[0], this.pitch + dy * 2.2))
      start.px = e.clientX
      start.py = e.clientY
      this.sinceTouch = 0
      this.invalidate()
    })
    const end = (e: PointerEvent, tap: boolean) => {
      if (!start || e.pointerId !== start.id) return
      if (tap && !moved) this.o.onTap?.(...at(e), e.pointerType !== 'mouse')
      if (!tap) this.spin = 0
      start = null
      this.dragging = false
      this.wake()
      canvas.classList.remove('is-dragging')
    }
    on('pointerup', (e) => end(e, true))
    on('pointercancel', (e) => end(e, false))
    on('pointerleave', () => { if (!this.dragging) this.o.onLeave?.() })
    canvas.addEventListener('webglcontextlost', this.lost)
    canvas.addEventListener('webglcontextrestored', this.restored)

    const sizes = new ResizeObserver(() => this.resize())
    sizes.observe(this.host)
    const view = new IntersectionObserver(([e]) => { this.seen = e.isIntersecting; this.wake() })
    view.observe(this.host)
    const wake = () => this.wake()
    const theme = () => { this.palette = readPalette(); this.onTheme(); this.invalidate() }
    document.addEventListener('visibilitychange', wake)
    window.addEventListener('themechange', theme)
    this.cleanup.push(() => {
      sizes.disconnect()
      view.disconnect()
      canvas.removeEventListener('webglcontextlost', this.lost)
      canvas.removeEventListener('webglcontextrestored', this.restored)
      document.removeEventListener('visibilitychange', wake)
      window.removeEventListener('themechange', theme)
    })
  }

  // The still drawing behind the canvas takes over when the browser drops the 3D context.
  private broken = false
  private lost = (e: Event) => { e.preventDefault(); this.broken = true; this.wake(); this.host.dispatchEvent(new Event('scenelost')) }
  private restored = () => { this.broken = false; this.invalidate(); this.host.dispatchEvent(new Event('sceneback')) }

  private wake() {
    const run = this.seen && !this.broken && !document.hidden
    if (run && !this.raf) { this.last = performance.now(); this.raf = requestAnimationFrame(this.tick) }
    if (!run && this.raf) { cancelAnimationFrame(this.raf); this.raf = 0 }
  }

  private tick = (now: number) => {
    const real = Math.max(0, now - this.last) / 1000   // after a wake-up the frame's own time can be slightly earlier
    this.last = now
    // nothing moves and nobody touches it: sleep until invalidate()
    this.raf = 0
    if (!this.frame(Math.min(real, 0.05)) && !this.dirty) return
    if (!this.raf) this.raf = requestAnimationFrame(this.tick)
    // a screen this device cannot fill smoothly gets fewer pixels instead of a jerky picture
    this.slow = real > 0.028 && real < 0.5 ? this.slow + 1 : Math.max(0, this.slow - 1)
    if (this.slow > 45 && this.renderer.getPixelRatio() > 1) { this.slow = 0; this.renderer.setPixelRatio(1); this.resize() }
  }

  private frame(dt: number): boolean {
    this.sinceTouch += dt
    if (!this.dragging && Math.abs(this.spin) > 0.02) {
      this.yaw += this.spin * dt
      this.spin *= Math.exp(-dt * 4)
      this.dirty = true
    }
    const spinning = !this.dragging && Math.abs(this.spin) > 0.02
    const moving = this.update(dt) || spinning || this.dragging
    if (!moving && !this.dirty) return false
    this.dirty = false
    this.root.rotation.set(this.pitch, this.yaw, 0, 'XYZ')
    this.root.updateMatrixWorld(true)
    this.renderer.render(this.scene, this.camera)
    return moving
  }

  dispose() {
    cancelAnimationFrame(this.raf)
    this.raf = 0
    this.cleanup.forEach((f) => f())
    this.scene.traverse((node) => {
      const m = node as unknown as { geometry?: { dispose(): void }; material?: { dispose(): void }; isInstancedMesh?: boolean; dispose?: () => void }
      m.geometry?.dispose()
      m.material?.dispose()
      if (m.isInstancedMesh) m.dispose?.()
    })
    this.renderer.dispose()
    this.renderer.forceContextLoss()
    this.renderer.domElement.remove()
  }
}

export const ease = (t: number) => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t))
/** How far to move toward a target in `dt` seconds, the same at every frame rate. */
export const approach = (dt: number, speed: number) => 1 - Math.exp(-dt * speed)
