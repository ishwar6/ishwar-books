import { BoxGeometry, CircleGeometry, Color, CylinderGeometry, DoubleSide, Group, Mesh, MeshBasicMaterial, MeshStandardMaterial, TorusGeometry, Vector3, type BufferGeometry } from 'three'
import { approach, Stage } from '../stage'
import { ball, paint, pin, sway, tag, tint, Trail, type OptimControls, type OptimOptions } from '../optim/kit'
import { APART, PLACES, WAVES } from './part5'

export type WaveStep = 'read' | 'shift'
export interface WaveStatus { step: WaveStep; at: number; done: boolean }
const R = 0.25, ROW = [0.72, 0, -0.72], DIAL = 1.62, X = (p: number) => -1.78 + p * 0.12
const VIEW: Record<WaveStep, [yaw: number, pitch: number]> = { read: [-0.3, 0.16], shift: [-0.92, 0.3] }   // a spiral needs a view along the text

/** Three waves of the 2017 paper. Seen with its cosine, every wave is a spiral, and a step along the text is a turn of fixed size. */
export function createWaveScene(host: HTMLElement, o: OptimOptions<WaveStatus>): OptimControls {
  let still = o.still, playing = !still, step: WaveStep = 'read', at = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: VIEW.read[0], pitch: VIEW.read[1], pitchRange: [-0.2, 1.2], fit: [1.98, 1.16] }), { root } = stage
  const made: BufferGeometry[] = [], rod = new CylinderGeometry(1, 1, 1, 10), hoop = new TorusGeometry(R, 0.008, 8, 60)
  made.push(rod, hoop)
  const last = () => (step === 'read' ? PLACES : PLACES - APART)
  const rows = WAVES.map((w, i) => {
    const g = new Group(), lift = new Group()
    g.position.y = ROW[i]
    const points = Array.from({ length: PLACES * 8 + 1 }, (_, n) => new Vector3(X(n / 8), Math.sin((w * n) / 8) * R, Math.cos((w * n) / 8) * R))
    const line = new Trail(points, 0.012), axis = new Mesh(rod, new MeshStandardMaterial({ roughness: 0.7 }))
    axis.rotation.z = Math.PI / 2
    axis.scale.set(0.005, X(PLACES) - X(0), 0.005)
    axis.position.x = (X(0) + X(PLACES)) / 2
    lift.add(line.mesh)
    const one = ball(0.05), two = ball(0.05), ring = new Mesh(hoop, new MeshStandardMaterial({ roughness: 0.6 }))
    ring.position.x = DIAL
    ring.rotation.y = Math.PI / 2
    const slice = new CircleGeometry(R * 0.96, 48, 0, Math.max(0.02, (w * APART) % (2 * Math.PI)))
    made.push(slice)
    const wedge = new Mesh(slice, new MeshBasicMaterial({ transparent: true, opacity: 0.5, side: DoubleSide, depthWrite: false }))
    wedge.position.x = DIAL
    const hands = [0, 1].map(() => { const h = new Mesh(rod, new MeshStandardMaterial({ roughness: 0.5 })); h.scale.set(0.014, R, 0.014); g.add(h); return h })
    g.add(lift, axis, one, two, ring, wedge)
    root.add(g)
    return { g, lift, line, axis, one, two, ring, wedge, hands, w }
  })
  const paneShape = new BoxGeometry(0.012, 2.1, 0.62)
  made.push(paneShape)
  const pane = new Mesh(paneShape, new MeshBasicMaterial({ transparent: true, opacity: 0.16, depthWrite: false }))
  root.add(pane)
  const names = ['fast', 'slower', 'slowest'].map((t) => tag(t, 'is-focus')), values = WAVES.map(() => tag('', 'is-focus')), place = tag('', 'is-focus')
  o.labels.replaceChildren(...names, ...values, place)
  const now = { at: 0, lift: 0 }
  let turning = false
  const report = () => o.onStatus({ step, at, done: at >= last() })

  function colours() {
    const c = tint(stage), faint = new Color().copy(c.muted).lerp(c.bg, 0.4), line = [c.blue, c.violet, c.pink]
    rows.forEach((r, i) => {
      r.line.mesh.material.color.copy(line[i])
      ;(r.axis.material as MeshStandardMaterial).color.copy(faint)
      ;(r.ring.material as MeshStandardMaterial).color.copy(faint)
      r.one.material.color.copy(c.amber)
      r.two.material.color.copy(c.green)
      r.wedge.material.color.copy(c.green)
      r.hands[0].material.color.copy(c.amber)
      r.hands[1].material.color.copy(c.green)
      paint(names[i], line[i])
      paint(values[i], step === 'read' ? c.amber : c.green)
    })
    pane.material.color.copy(c.amber)
    paint(place, c.amber)
  }
  function begin(next: WaveStep) {
    step = next
    at = still ? (next === 'read' ? 3 : last()) : 0
    clock = 0
    turning = !still
    if (still) { now.at = at; now.lift = next === 'shift' ? 1 : 0; [stage.yaw, stage.pitch] = VIEW[next] }
    colours()
    report()
    stage.invalidate()
  }
  /** A hand of the dial, from the centre to the angle of a place. Up is the sine, toward the reader is the cosine. */
  function hand(h: Mesh, angle: number) {
    h.position.set(DIAL, (Math.sin(angle) * R) / 2, (Math.cos(angle) * R) / 2)
    h.rotation.set(Math.PI / 2 - angle, 0, 0)
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      clock += dt
      if (at < last() && clock > (at === 0 ? 1.2 : 0.42)) { clock = 0; at++; report() }
      if (!turning) sway(stage, dt, swing)
    }
    if (stage.dragging) turning = false
    if (turning) {
      const [yaw, pitch] = VIEW[step], k = approach(dt || 1 / 60, 2.5)
      stage.yaw += (yaw - stage.yaw) * k
      stage.pitch += (pitch - stage.pitch) * k
      turning = Math.abs(yaw - stage.yaw) > 0.005
      busy = true
    }
    const f = approach(dt || 1 / 60, 8), lift = step === 'shift' ? 1 : 0
    if (Math.abs(at - now.at) > 0.002) { now.at += (at - now.at) * f; busy = true } else now.at = at
    if (Math.abs(lift - now.lift) > 0.002) { now.lift += (lift - now.lift) * approach(dt || 1 / 60, 3); busy = true } else now.lift = lift
    const two = step === 'shift'
    pane.visible = !two
    pane.position.x = X(now.at)
    rows.forEach((r) => {
      const a = r.w * now.at, b = r.w * (now.at + APART)
      r.lift.scale.z = Math.max(0.001, now.lift)
      r.one.position.set(X(now.at), Math.sin(a) * R, Math.cos(a) * R * now.lift)
      r.two.position.set(X(now.at + APART), Math.sin(b) * R, Math.cos(b) * R * now.lift)
      r.two.visible = r.ring.visible = r.wedge.visible = r.hands[0].visible = r.hands[1].visible = two
      hand(r.hands[0], a)
      hand(r.hands[1], b)
      // the slice lies across the text: its first edge is the hand of the first place
      r.wedge.rotation.set(-a, -Math.PI / 2, 0, 'XYZ')
    })
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    rows.forEach((r, i) => {
      if (two) pin(names[i], stage, new Vector3(X(0), ROW[i], 0), -36, 0)
      else pin(names[i], stage, new Vector3(X(PLACES), ROW[i], 0), 42, 0)
      values[i].textContent = two ? `${Math.round((r.w * APART * 180) / Math.PI)}\u00b0` : Math.sin(r.w * at).toFixed(2).replace('-', '\u2212')
      if (two) pin(values[i], stage, new Vector3(DIAL, ROW[i] + R, 0), 0, -14)
      else pin(values[i], stage, new Vector3(X(now.at), ROW[i] + Math.sin(r.w * now.at) * R, 0), now.at > PLACES / 2 ? -32 : 32, -12)
    })
    place.textContent = two ? `places ${at} and ${at + APART}` : `place ${at}`
    pin(place, stage, new Vector3(two ? X(7) : X(now.at), -1.06, 0), 0, two ? 20 : 8)
    return busy
  }
  begin('read')
  stage.start((dt) => update(Math.max(0, dt)), colours)
  return {
    again() { begin(step) },
    choose(mode) { begin(mode as WaveStep) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { rows.forEach((r) => r.line.dispose()); made.forEach((g) => g.dispose()); stage.dispose(); o.labels.replaceChildren() },
  }
}
