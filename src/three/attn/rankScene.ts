import { BoxGeometry, Color, CylinderGeometry, InstancedMesh, Matrix4, Mesh, MeshStandardMaterial, Quaternion, SphereGeometry, Vector3 } from 'three'
import { ease, Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { CLOUD, DIRS, POINTS, type Keep } from './part7'

export interface RankStatus { keep: Keep; done: boolean }
const HOLD = 1.5, GLIDE = 1.5, UP = new Vector3(0, 1, 0)
const DIR = DIRS.map((d) => new Vector3(...d.dir)), WORDS = CLOUD.map((p) => new Vector3(...p))
if (DIR[0].x < 0) DIR[0].negate()   // the sign of a direction is free; the names then stand on the right and in front
if (DIR[1].z < 0) DIR[1].negate()
DIR[2].crossVectors(DIR[1], DIR[0])
/** How far the words reach along each direction. */
const REACH = DIR.map((d) => Math.max(...WORDS.map((p) => Math.abs(p.dot(d)))) + 0.16)
const m4 = new Matrix4(), q4 = new Quaternion(), size = new Vector3(), mid = new Vector3(), way = new Vector3()

/** Words with three numbers. They drop onto their best plane, and from there onto its best line. */
export function createRankScene(host: HTMLElement, o: OptimOptions<RankStatus>): OptimControls {
  let still = o.still, playing = !still, keep: Keep = '2', clock = 0, told = false
  let flat = 0, thin = 0   // 0 to 1: how far the words have moved to the plane, and then to the line
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.3, pitch: 0.34, pitchRange: [-0.5, 1.3], fit: [2.2, 1.25] }), { root } = stage
  const matt = (opacity = 1) => new MeshStandardMaterial({ roughness: 0.5, transparent: opacity < 1, opacity, depthWrite: opacity === 1 })
  const rod = new CylinderGeometry(1, 1, 1, 12), dots = new InstancedMesh(new SphereGeometry(0.044, 18, 12), matt(), POINTS), lost = new InstancedMesh(rod, matt(), POINTS)
  const plane = new Mesh(new BoxGeometry(2, 1, 2), matt(0.24)), lines = [0, 1].map(() => new Mesh(rod, matt())), axes = [0, 1, 2].map(() => new Mesh(rod, matt()))
  dots.frustumCulled = lost.frustumCulled = false
  plane.quaternion.setFromRotationMatrix(new Matrix4().makeBasis(DIR[0], DIR[2], DIR[1]))
  plane.scale.set(REACH[0], 0.006, REACH[1])
  lines.forEach((l, k) => { l.quaternion.setFromUnitVectors(UP, DIR[k]); l.scale.set(0.014, REACH[k] * 2, 0.014) })
  const ends = [new Vector3(1.25, 0, 0), new Vector3(0, 0.95, 0), new Vector3(0, 0, 1.1)]
  axes.forEach((a, k) => { a.quaternion.setFromUnitVectors(UP, ends[k].clone().normalize()); a.scale.set(0.007, ends[k].length() * 2, 0.007) })
  root.add(...axes, lost, dots, ...lines, plane)
  const numbers = ['number 1', 'number 2', 'number 3'].map((t) => tag(t)), names = [tag('direction 1', 'is-focus'), tag('direction 2', 'is-focus')], gone = tag('red: what is lost', 'is-focus')
  o.labels.replaceChildren(...numbers, ...names, gone)
  const goal = () => [keep === '3' ? 0 : 1, keep === '1' ? 1 : 0]
  const report = () => o.onStatus({ keep, done: told })

  function colours() {
    const c = tint(stage), bad = new Color(stage.palette.light ? '#c62f2f' : '#ff7b72')
    ;(dots.material as MeshStandardMaterial).color.copy(c.blue)
    ;(lost.material as MeshStandardMaterial).color.copy(bad)
    plane.material.color.copy(c.green)
    for (const l of lines) l.material.color.copy(c.green)
    for (const a of axes) a.material.color.copy(c.muted)
    numbers.forEach((n) => paint(n, c.muted))
    names.forEach((n) => paint(n, c.green))
    paint(gone, bad)
  }
  function draw() {
    const a = ease(flat), b = ease(thin)
    WORDS.forEach((p, i) => {
      const now = mid.copy(p).addScaledVector(DIR[2], -a * p.dot(DIR[2])).addScaledVector(DIR[1], -b * p.dot(DIR[1]))
      dots.setMatrixAt(i, m4.makeTranslation(now))
      way.copy(p).sub(now)
      const long = way.length(), thick = long > 0.01 ? 0.009 : 1e-4
      if (long > 0.01) q4.setFromUnitVectors(UP, way.clone().normalize())
      lost.setMatrixAt(i, m4.compose(now.addScaledVector(way, 0.5), q4, size.set(thick, Math.max(1e-4, long), thick)))
    })
    dots.instanceMatrix.needsUpdate = lost.instanceMatrix.needsUpdate = true
    const on = Math.min(1, flat * 3 + (keep === '3' ? 0 : ease(Math.min(1, clock / 0.9))))
    plane.visible = lines[0].visible = on > 0.02
    plane.material.opacity = 0.24 * on * (1 - 0.6 * b)
    lines[1].visible = on > 0.02 && thin < 0.6
    for (const [l, r] of [[lines[0], REACH[0]], [lines[1], REACH[1]]] as const) l.scale.y = Math.max(1e-3, r * 2 * on)
    for (const a of axes) a.visible = flat < 0.5
    numbers.forEach((n) => { n.style.opacity = flat < 0.5 ? '1' : '0' })
    names[0].style.opacity = on > 0.6 && flat > 0.5 ? '1' : '0'
    names[1].style.opacity = on > 0.6 && flat > 0.5 && thin < 0.5 ? '1' : '0'
    gone.style.opacity = flat > 0.5 ? '1' : '0'
  }
  function begin(next: Keep, fromStart = true) {
    keep = next
    clock = 0
    if (still) [flat, thin] = goal()
    else if (fromStart) flat = thin = 0
    told = still || keep === '3'
    draw()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      const [f, t] = goal()
      clock += dt
      if (clock > HOLD && flat < f) flat = Math.min(1, flat + dt / GLIDE)
      else if (flat >= 1 && t && thin < 1 && clock > HOLD * 1.8 + GLIDE) thin = Math.min(1, thin + dt / GLIDE)
      if (!told && flat >= f && thin >= t) { told = true; report() }
      draw()
      sway(stage, dt, swing)
    }
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    numbers.forEach((n, k) => pin(n, stage, ends[k], k === 0 ? 8 : 0, k === 1 ? -14 : 16))
    pin(names[0], stage, DIR[0].clone().multiplyScalar(REACH[0]), 0, -18)
    pin(names[1], stage, DIR[1].clone().multiplyScalar(REACH[1]), 0, 18)
    pin(gone, stage, new Vector3(-REACH[0] * 0.5, 1.05, 0), 0, 0)
    return busy
  }
  begin('2')
  stage.start((dt) => update(Math.max(0, dt)), colours)
  return {
    again() { begin(keep) },
    choose(mode) { begin(mode as Keep) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { rod.dispose(); stage.dispose(); o.labels.replaceChildren() },
  }
}
