import { BufferAttribute, BufferGeometry, Color, CylinderGeometry, DoubleSide, Mesh, MeshBasicMaterial, MeshStandardMaterial, Vector3 } from 'three'
import { approach, Stage } from '../stage'
import { ball, paint, pin, sway, tag, tint, Trail, type OptimControls, type OptimOptions } from '../optim/kit'
import { shares, TAU, type Heat } from './part6'

export interface SharesStatus { heat: Heat; done: boolean }
const SIZE = 1.5, OFF = -0.5
/** Share 1 runs to the right, share 2 up, share 3 to the front. */
const at = (a: number[]) => new Vector3(a[0] * SIZE + OFF, a[1] * SIZE + OFF, a[2] * SIZE + OFF)

/** Every list of three shares is a point of one flat triangle. The temperature moves the point of softmax along a curve. */
export function createSharesScene(host: HTMLElement, o: OptimOptions<SharesStatus>): OptimControls {
  let still = o.still, playing = !still, heat: Heat = 'one', done = false, log = Math.log(TAU.cold)
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: -0.5, pitch: 0.36, pitchRange: [-0.1, 1.3], fit: [1.5, 1.3] }), { root } = stage
  const corners = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(at), zero = at([0, 0, 0])
  const shape = new BufferGeometry().setAttribute('position', new BufferAttribute(new Float32Array(corners.flatMap((v) => v.toArray())), 3))
  const plate = new Mesh(shape, new MeshBasicMaterial({ transparent: true, opacity: 0.2, side: DoubleSide, depthWrite: false }))
  const edge = new Trail([...corners, corners[0]], 0.009), road = new Trail(Array.from({ length: 121 }, (_, i) => at(shares(Math.exp(-3 + i * 0.06)))), 0.011)
  const rod = new CylinderGeometry(1, 1, 1, 12)
  const bars = [0, 1, 2].map((k) => { const m = new Mesh(rod, new MeshStandardMaterial({ roughness: 0.5 })); if (k === 0) m.rotation.z = Math.PI / 2; if (k === 2) m.rotation.x = Math.PI / 2; root.add(m); return m })
  const axes = [0, 1, 2].map((k) => { const m = new Mesh(rod, new MeshStandardMaterial({ roughness: 0.8 })); if (k === 0) m.rotation.z = Math.PI / 2; if (k === 2) m.rotation.x = Math.PI / 2; m.scale.set(0.006, SIZE, 0.006); m.position.copy(zero).lerp(corners[k], 0.5); root.add(m); return m })
  const dot = ball(0.065), middle = ball(0.028)
  middle.position.copy(at([1 / 3, 1 / 3, 1 / 3]))
  root.add(plate, edge.mesh, road.mesh, dot, middle)
  const names = ['word 1', 'word 2', 'word 3'].map((t) => tag(t, 'is-focus')), centre = tag('equal shares')
  o.labels.replaceChildren(...names, centre)
  const report = () => o.onStatus({ heat, done })

  function colours() {
    const c = tint(stage), hue = [c.blue, c.violet, c.pink], faint = new Color().copy(c.muted).lerp(c.bg, 0.45)
    plate.material.color.copy(c.green)
    edge.mesh.material.color.copy(c.green)
    road.mesh.material.color.copy(c.amber)
    dot.material.color.copy(c.amber)
    middle.material.color.copy(c.muted)
    hue.forEach((h, k) => { bars[k].material.color.copy(h); axes[k].material.color.copy(faint); paint(names[k], h) })
    paint(centre, c.muted)
  }
  function begin(next: Heat) {
    heat = next
    done = still
    if (still) log = Math.log(TAU[heat])
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    const goal = Math.log(TAU[heat]), gap = goal - log
    let busy = playing || stage.dragging
    if (Math.abs(gap) > 0.004) { log += gap * approach(dt || 1 / 60, 2.2); busy = true } else { log = goal; if (!done) { done = true; report() } }
    const a = shares(Math.exp(log))
    dot.position.copy(at(a))
    bars.forEach((b, k) => { const len = Math.max(0.001, a[k] * SIZE); b.scale.set(0.03, len, 0.03); b.position.copy(zero).lerp(corners[k], a[k] / 2) })
    if (playing) sway(stage, dt, swing)
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    names.forEach((n, k) => pin(n, stage, corners[k], 0, k === 1 ? -18 : 20))
    pin(centre, stage, middle.position, 0, -18)
    return busy
  }
  colours()
  begin('one')
  stage.start((dt) => update(Math.max(0, dt)), colours)
  return {
    again() { log = Math.log(heat === 'hot' ? TAU.cold : TAU.hot); begin(heat) },
    choose(mode) { begin(mode as Heat) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { shape.dispose(); rod.dispose(); edge.dispose(); road.dispose(); stage.dispose(); o.labels.replaceChildren() },
  }
}
