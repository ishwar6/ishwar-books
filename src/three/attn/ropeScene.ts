import { BufferGeometry, CircleGeometry, Color, ConeGeometry, CylinderGeometry, DoubleSide, Group, Mesh, MeshBasicMaterial, MeshStandardMaterial, TorusGeometry, Vector3 } from 'three'
import { approach, Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { PLACES, STEP } from './part2'

export type RopeStep = 'slide' | 'apart'
export interface RopeStatus { step: RopeStep; from: number; to: number; done: boolean }
const LONG = 0.62, DIAL = 1.3, RAD = (STEP * Math.PI) / 180
const X = (m: number) => -1.8 + m * 0.2
/** Turned about the line of text, counter-clockwise for a reader who looks from the right end. */
const turn = (m: number) => m * RAD

/** The same arrow at every position of a text, turned a little more each time. Two of them are compared on the dial. */
export function createRopeScene(host: HTMLElement, o: OptimOptions<RopeStatus>): OptimControls {
  let still = o.still, playing = !still, step: RopeStep = 'slide', from = 0, to = 2, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: -0.78, pitch: 0.2, pitchRange: [-0.2, 1.2], fit: [1.86, 1.0] }), { root } = stage
  const made: BufferGeometry[] = [], rod = new CylinderGeometry(1, 1, 1, 12), tip = new ConeGeometry(1, 1, 16)
  made.push(rod, tip)
  function arrow(thick: number) {
    const g = new Group(), m = new MeshStandardMaterial({ roughness: 0.45 }), a = new Mesh(rod, m), b = new Mesh(tip, m)
    a.scale.set(thick, LONG - thick * 6, thick)
    a.position.y = (LONG - thick * 6) / 2
    b.scale.set(thick * 3, thick * 6, thick * 3)
    b.position.y = LONG - thick * 3
    g.add(a, b)
    root.add(g)
    return { g, m }
  }
  const steps = Array.from({ length: PLACES }, (_, m) => { const a = arrow(0.012); a.g.position.x = X(m); a.g.rotation.x = turn(m); return a })
  const q = arrow(0.034), k = arrow(0.034), dq = arrow(0.03), dk = arrow(0.03)
  const line = new Mesh(rod, new MeshStandardMaterial({ roughness: 0.6 }))
  line.scale.set(0.014, X(PLACES - 1) - X(0) + 0.3, 0.014)
  line.rotation.z = Math.PI / 2
  line.position.x = (X(0) + X(PLACES - 1)) / 2
  const ringShape = new TorusGeometry(LONG + 0.05, 0.012, 8, 72)
  made.push(ringShape)
  const ring = new Mesh(ringShape, new MeshStandardMaterial({ roughness: 0.6 })), wedge = new Mesh(new BufferGeometry(), new MeshBasicMaterial({ transparent: true, opacity: 0.35, side: DoubleSide, depthWrite: false }))
  ring.position.x = wedge.position.x = dq.g.position.x = dk.g.position.x = DIAL
  ring.rotation.y = Math.PI / 2
  root.add(line, ring, wedge)
  const places = Array.from({ length: PLACES }, (_, m) => tag(String(m))), one = tag('key', 'is-focus'), two = tag('query', 'is-focus'), dial = tag('compare', 'is-focus')
  o.labels.replaceChildren(...places, one, two, dial)
  const last = () => (step === 'slide' ? from >= PLACES - 3 : to >= 6)
  const report = () => o.onStatus({ step, from, to, done: last() })
  const now = { from: 0, to: 2 }
  let shown = NaN

  function colours() {
    const c = tint(stage), faint = new Color().copy(c.muted).lerp(c.bg, 0.45)
    for (const s of steps) s.m.color.copy(faint)
    for (const a of [q, dq]) a.m.color.copy(c.amber)
    for (const a of [k, dk]) a.m.color.copy(c.blue)
    ;(line.material as MeshStandardMaterial).color.copy(faint)
    ;(ring.material as MeshStandardMaterial).color.copy(c.muted)
    ;(wedge.material as MeshBasicMaterial).color.copy(c.green)
    places.forEach((el) => paint(el, c.muted))
    paint(one, c.blue); paint(two, c.amber); paint(dial, c.green)
  }
  /** The green slice between the two arrows of the dial. */
  function slice(apart: number) {
    if (Math.abs(apart - shown) < 0.004) return
    shown = apart
    wedge.geometry.dispose()
    wedge.geometry = new CircleGeometry(LONG * 0.62, 40, Math.PI / 2, Math.max(0.001, apart * RAD))
  }
  function begin(next: RopeStep) {
    step = next
    from = still && next === 'slide' ? PLACES - 3 : 0
    to = next === 'slide' ? from + 2 : still ? 2 : 0
    clock = 0
    if (still) Object.assign(now, { from, to })
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      clock += dt
      if (!last() && clock > (step === 'slide' ? 0.8 : 1.1)) { clock = 0; if (step === 'slide') from++; to++; report() }
      sway(stage, dt, swing)
    }
    const f = approach(dt || 1 / 60, 7)
    for (const key of ['from', 'to'] as const) {
      const d = (key === 'from' ? from : to) - now[key]
      if (Math.abs(d) > 0.002) { now[key] += d * f; busy = true } else now[key] += d
    }
    k.g.position.x = X(now.from); k.g.rotation.x = dk.g.rotation.x = turn(now.from)
    q.g.position.x = X(now.to); q.g.rotation.x = dq.g.rotation.x = turn(now.to)
    slice(now.to - now.from)
    // the slice is drawn in its own plane, so lay it across the line of text and start it at the key
    wedge.rotation.set(turn(now.from), Math.PI / 2, 0, 'XYZ')
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    places.forEach((el, m) => { pin(el, stage, new Vector3(X(m), -LONG - 0.12, 0), 0, 8); el.style.opacity = m % 2 ? '0' : '1' })
    const end = (at: number, x: number, r: number) => new Vector3(x, Math.cos(turn(at)) * r, Math.sin(turn(at)) * r)
    pin(one, stage, end(now.from, X(now.from), LONG + 0.12))
    pin(two, stage, end(now.to, X(now.to), LONG + 0.12), 0, Math.abs(now.to - now.from) < 0.6 ? 20 : 0)
    pin(dial, stage, new Vector3(DIAL, LONG + 0.08, 0), 0, -14)
    return busy
  }
  begin('slide')
  stage.start((dt) => update(Math.max(0, dt)), colours)
  return {
    again() { begin(step) },
    choose(mode) { begin(mode as RopeStep) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { made.forEach((g) => g.dispose()); stage.dispose(); o.labels.replaceChildren() },
  }
}
