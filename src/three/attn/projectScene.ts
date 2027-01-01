import { Color, CylinderGeometry, Mesh, MeshStandardMaterial, Quaternion, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { BETA, type Beta } from './part6'

export interface ProjectStatus { beta: Beta; done: boolean }
const N = 260, KEY = new Vector3(0.5, 0.78, 0.38).normalize()
/** Directions spread evenly over a ball. */
const dots = Array.from({ length: N }, (_, i) => { const y = 1 - (2 * (i + 0.5)) / N, r = Math.sqrt(1 - y * y), a = i * 2.399963; return new Vector3(Math.cos(a) * r, y, Math.sin(a) * r) })

/** I - beta k k^T acts on a ball of directions. Only the part along the key changes. */
export function createProjectScene(host: HTMLElement, o: OptimOptions<ProjectStatus>): OptimControls {
  let still = o.still, playing = !still, beta: Beta = 'one', done = false, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: 0.5, pitch: 0.1, pitchRange: [-0.6, 1.3], fit: [1.55, 1.42] }), { root } = stage
  const cloud = new Cells(root, N, 0.3), rod = new CylinderGeometry(1, 1, 1, 14), disc = new CylinderGeometry(1.08, 1.08, 0.008, 72)
  const turn = new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), KEY)
  const key = new Mesh(rod, new MeshStandardMaterial({ roughness: 0.5 })), plane = new Mesh(disc, new MeshStandardMaterial({ roughness: 0.8, transparent: true, opacity: 0.28, depthWrite: false }))
  key.quaternion.copy(turn)
  key.scale.set(0.022, 1.3, 0.022)
  key.position.copy(KEY).multiplyScalar(0.65)
  plane.quaternion.copy(turn)
  root.add(key, plane)
  const names = [tag('key', 'is-focus'), tag('the plane at a right angle')]
  o.labels.replaceChildren(...names)
  const report = () => o.onStatus({ beta, done })

  function place() {
    const c = tint(stage), b = done ? BETA[beta] : 0
    dots.forEach((x, i) => {
      const along = x.dot(KEY), p = x.clone().addScaledVector(KEY, -b * along)
      cloud.set(i, p.x, p.y, p.z, 0.055, 0.055, 0.055, along > 0 ? c.amber : c.blue)
    })
    key.material.color.copy(c.green)
    plane.material.color.copy(new Color().copy(c.muted).lerp(c.bg, 0.3))
    paint(names[0], c.green)
    paint(names[1], c.muted)
    if (still) cloud.jump()
  }
  function begin(next: Beta) {
    beta = next
    done = still || !playing
    clock = 0
    place()
    if (done) cloud.jump()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }, side = new Vector3(1, 0, 0).addScaledVector(KEY, -KEY.x).normalize()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      clock += dt
      if (!done && clock > 1.3) { done = true; place(); report() }
      sway(stage, dt, swing)
    }
    if (playing) busy = cloud.move(dt || 1 / 60, 3.2) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(names[0], stage, KEY.clone().multiplyScalar(1.3), 0, -14)
    pin(names[1], stage, side.clone().multiplyScalar(-1.2), -10, 30)
    return busy
  }
  begin('one')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(beta) },
    choose(mode) { begin(mode as Beta) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { rod.dispose(); disc.dispose(); stage.dispose(); o.labels.replaceChildren() },
  }
}
