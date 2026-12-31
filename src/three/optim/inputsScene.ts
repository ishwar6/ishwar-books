import { Color, ConeGeometry, CylinderGeometry, Group, InstancedMesh, Matrix4, Mesh, MeshBasicMaterial, MeshStandardMaterial, SphereGeometry, Vector3 } from 'three'
import { Stage, approach, ease } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from './kit'
import { BUSY, WANTED, dataAware, type V3 } from './maths'

export interface InputsStatus { share: number; muonOff: number; awareOff: number; aware: boolean }
const UP = new Vector3(0, 1, 0), LONG = 1.12, vec = (a: V3) => new Vector3(...a)

export function createInputsScene(host: HTMLElement, o: OptimOptions<InputsStatus>): OptimControls {
  let still = o.still, playing = !still, share = 0.5, run = dataAware(share), clock = 0, turned = still ? 1 : 0, told = false
  const stage = new Stage(host, { fov: 30, distance: 4.8, yaw: -0.3, pitch: 0.24, pitchRange: [-0.9, 1.2], fit: [1.4, 1.26] }), { root } = stage
  const dots = new InstancedMesh(new SphereGeometry(0.0145, 8, 6), new MeshStandardMaterial({ roughness: 0.5, transparent: true, opacity: 0.8 }), run.inputs.length)
  dots.frustumCulled = false
  root.add(dots)
  const spot = run.inputs.map((p) => vec(p).multiplyScalar(0.36))
  const arrow = (thick: number) => {
    const g = new Group(), mat = new MeshStandardMaterial({ roughness: 0.4 })
    const rod = new Mesh(new CylinderGeometry(thick, thick, LONG - 0.12, 12).translate(0, (LONG - 0.12) / 2, 0), mat), tip = new Mesh(new ConeGeometry(thick * 2.9, 0.15, 18).translate(0, LONG - 0.06, 0), mat)
    g.add(rod, tip)
    root.add(g)
    return { g, mat, aim(v: Vector3) { g.quaternion.setFromUnitVectors(UP, v) } }
  }
  const want = arrow(0.018), muon = arrow(0.018), aware = arrow(0.023)
  want.aim(vec(WANTED))
  const busy = new Mesh(new CylinderGeometry(0.004, 0.004, 2.7, 6), new MeshBasicMaterial({ transparent: true, opacity: 0.55 }))
  busy.quaternion.setFromUnitVectors(UP, vec(BUSY))
  root.add(busy)
  const names = [tag('Wanted change', 'is-focus'), tag('Muon', 'is-focus'), tag('Data-aware', 'is-focus'), tag('Busy input direction')]
  o.labels.replaceChildren(...names)

  const report = () => o.onStatus({ share: run.share, muonOff: run.muonOff, awareOff: run.awareOff, aware: turned > 0.5 })
  function begin(next: number) {
    share = next
    run = dataAware(share)
    clock = 0
    turned = still ? 1 : 0
    report()
    stage.invalidate()
  }
  const near = new Vector3(), aim = vec(run.muon), aimAware = vec(run.muon), v = new Vector3(), m = new Matrix4(), swing = { t: 0 }
  function theme() {
    const c = tint(stage)
    want.mat.color.copy(c.green); muon.mat.color.copy(c.amber); aware.mat.color.copy(c.blue)
    ;(busy.material as MeshBasicMaterial).color.copy(c.muted)
    ;[c.green, c.amber, c.blue].forEach((h, i) => paint(names[i], h))
    const k = new Color(), low = new Color().copy(c.muted).lerp(c.bg, 0.3)
    run.inputs.forEach((p, i) => { const a = Math.abs(p[0] * BUSY[0] + p[1] * BUSY[1] + p[2] * BUSY[2]) / Math.hypot(...p); dots.setColorAt(i, k.copy(low).lerp(c.violet, a * a)) })
    dots.instanceColor!.needsUpdate = true
  }
  function update(dt: number) {
    if (playing) {
      clock += dt
      // Muon's step first, then the data-aware step swings out of it, holds, and starts again
      const cycle = clock % 9
      turned = ease((cycle - 2.6) / 1.4) * (1 - ease((cycle - 8.2) / 0.7))
      if (turned > 0.5 !== told) { told = turned > 0.5; report() }
      sway(stage, dt, swing, 0.16)
    }
    const k = dt ? approach(dt, 5) : 1
    let busyNow = playing || stage.dragging
    spot.forEach((p, i) => {
      near.set(...run.inputs[i]).multiplyScalar(0.36)
      if (near.distanceToSquared(p) > 1e-5) busyNow = true
      p.lerp(near, k)
      dots.setMatrixAt(i, m.makeTranslation(p))
    })
    dots.instanceMatrix.needsUpdate = true
    aim.lerp(near.set(...run.muon), k).normalize()
    muon.aim(aim)
    near.set(...run.muon).lerp(v.set(...run.aware), turned).normalize()
    if (aimAware.distanceToSquared(near) > 1e-6 || aim.distanceToSquared(v.set(...run.muon)) > 1e-6) busyNow = true
    aimAware.lerp(near, dt ? approach(dt, 9) : 1).normalize()
    aware.aim(aimAware)
    aware.g.visible = turned > 0.02
    names[2].style.opacity = turned > 0.3 ? '1' : '0'
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    // the wanted change and the data-aware step nearly touch, so their names stand on two sides
    pin(names[0], stage, v.set(...WANTED).multiplyScalar(LONG + 0.06), 0, -20)
    pin(names[1], stage, v.copy(aim).multiplyScalar(LONG + 0.06), 34, 18)
    pin(names[2], stage, v.copy(aimAware).multiplyScalar(LONG * 0.9), -66, 6)
    pin(names[3], stage, v.set(...BUSY).multiplyScalar(-1.3), 0, 18)
    return busyNow
  }
  report()
  stage.start((dt) => update(Math.max(0, dt)), theme)
  return {
    again() { begin(share) },
    choose(mode) { begin(Number(mode)) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
