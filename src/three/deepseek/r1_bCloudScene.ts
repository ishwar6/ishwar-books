/* The REINFORCE estimate as a cloud of points. The four entries of an estimate add up to 0, so three directions hold it
   in full. Up is "answer 2 more likely". One dot is the mean of 100 estimates; the arrow is the true gradient. */
import { Color, ConeGeometry, InstancedMesh, Matrix4, Mesh, MeshStandardMaterial, SphereGeometry, Vector3 } from 'three'
import { Stage, approach } from '../stage'
import { ball, paint, pin, sway, tag, tint, Trail, type OptimControls, type OptimOptions } from '../optim/kit'
import { CLOUD, DOTS, TRUE, type CloudMode } from './r1_b'

export interface CloudStatus { mode: CloudMode; done: boolean }
const SCALE = 1.35, WAIT = 2.2

export function createCloudScene(host: HTMLElement, o: OptimOptions<CloudStatus>): OptimControls {
  let still = o.still, playing = !still, mode: CloudMode = still ? 'base' : 'shift', clock = 0, played = still
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.5, pitch: 0.16, pitchRange: [-1.2, 1.2], fit: [1.45, 1.35] }), { root } = stage
  const dots = new InstancedMesh(new SphereGeometry(0.02, 10, 8), new MeshStandardMaterial({ roughness: 0.4 }), DOTS)
  dots.frustumCulled = false
  const now = Float32Array.from(CLOUD[mode].dots), tip = new Vector3(...TRUE).multiplyScalar(SCALE), dir = tip.clone().normalize()
  const start = ball(0.03), shaft = new Trail([new Vector3(), tip.clone().multiplyScalar(0.7)], 0.016)
  const cone = new Mesh(new ConeGeometry(0.045, tip.length() * 0.34, 18), new MeshStandardMaterial({ roughness: 0.4 }))
  cone.quaternion.setFromUnitVectors(new Vector3(0, 1, 0), dir)
  cone.position.copy(dir).multiplyScalar(tip.length() * 0.83)
  root.add(dots, start, shaft.mesh, cone)
  const goal = tag('true gradient', 'is-focus'), up = tag('answer 2 up'), down = tag('answer 2 down')
  o.labels.replaceChildren(goal, up, down)
  const report = () => o.onStatus({ mode, done: played }), m = new Matrix4()

  function draw() {
    const c = tint(stage), away = c.pink, near = c.blue, tone = new Color()
    for (let i = 0; i < DOTS; i++) {
      const x = now[i * 3], y = now[i * 3 + 1], z = now[i * 3 + 2]
      dots.setMatrixAt(i, m.makeTranslation(x * SCALE, y * SCALE, z * SCALE))
      dots.setColorAt(i, tone.copy(x * TRUE[0] + y * TRUE[1] + z * TRUE[2] < 0 ? away : near))
    }
    dots.instanceMatrix.needsUpdate = true
    if (dots.instanceColor) dots.instanceColor.needsUpdate = true
  }
  function colours() {
    const c = tint(stage)
    ;(start.material as MeshStandardMaterial).color.copy(c.text)
    shaft.mesh.material.color.copy(c.amber)
    cone.material.color.copy(c.amber)
    paint(goal, c.amber); paint(up, c.text); paint(down, c.text)
    if (still) now.set(CLOUD[mode].dots)
    draw()
    stage.invalidate()
  }
  const swing = { t: 0 }, at = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging, moved = false
    if (playing && !played) {
      clock += dt
      if (clock >= WAIT) { mode = 'base'; played = true; report() }
    }
    if (playing) sway(stage, dt, swing, 0.09)
    const want = CLOUD[mode].dots, k = approach(dt || 1 / 60, 3.4)
    for (let i = 0; i < now.length; i++) {
      const d = want[i] - now[i]
      if (Math.abs(d) > 0.0004) { now[i] += d * k; moved = true } else now[i] = want[i]
    }
    if (moved) { draw(); busy = true }
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(goal, stage, at.copy(tip), 74, -16)
    pin(up, stage, at.set(0, 1.12, 0))
    pin(down, stage, at.set(0, -1.12, 0))
    return busy
  }
  colours()
  report()
  stage.start((dt) => update(Math.max(0, dt)), colours)
  return {
    again() { mode = still ? 'base' : 'shift'; clock = 0; played = still; colours(); report() },
    choose(next) { mode = next as CloudMode; played = true; if (still) colours(); report(); stage.invalidate() },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { shaft.dispose(); stage.dispose(); o.labels.replaceChildren() },
  }
}
