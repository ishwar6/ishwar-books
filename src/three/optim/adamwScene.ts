import { BufferAttribute, Color, DoubleSide, Float32BufferAttribute, BufferGeometry, InstancedMesh, LineBasicMaterial, LineSegments, Matrix4, Mesh, MeshBasicMaterial, MeshStandardMaterial, PlaneGeometry, SphereGeometry, Vector3 } from 'three'
import { Stage } from '../stage'
import { Trail, ball, paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from './kit'
import { VALLEY, adamw, gradientDescent, valley, type V2, type Walk } from './maths'

export interface AdamwStatus { step: number; steps: number; grad: V2; gd: V2; adam: V2; done: boolean }
const STARTS: V2[] = [[0.86, 0.9], [-0.7, 0.95], [0.92, -0.6], [-0.9, -0.9]]
const TOP = 0.95 / (VALLEY.steep / 2), CUTS = 7, PACE = 0.17
const on = ([x, y]: V2, lift = 0.016, out = new Vector3()) => out.set(x, valley([x, y]) * TOP - 0.42 + lift, y)

export function createAdamwScene(host: HTMLElement, o: OptimOptions<AdamwStatus>): OptimControls {
  let still = o.still, playing = !still, turnNo = 0, at = 0, rest = 0
  const stage = new Stage(host, { fov: 30, distance: 4.6, yaw: 0.62, pitch: 0.62, pitchRange: [0.15, 1.35], fit: [1.6, 1.1] }), { root } = stage

  const geo = new PlaneGeometry(2, 2, 60, 24).rotateX(-Math.PI / 2), pos = geo.attributes.position
  for (let i = 0; i < pos.count; i++) pos.setY(i, valley([pos.getX(i), pos.getZ(i)]) * TOP - 0.42)
  geo.computeVertexNormals()
  geo.setAttribute('color', new BufferAttribute(new Float32Array(pos.count * 3), 3))
  const land = new Mesh(geo, new MeshStandardMaterial({ vertexColors: true, roughness: 0.9, side: DoubleSide, transparent: true, opacity: 0.86, polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 2 }))
  // lines of equal loss, each one a real ellipse of the toy loss
  const rings: number[] = []
  for (const level of [0.004, 0.02, 0.06, 0.2, 0.8, 2.5, 6, 11, 16]) {
    const rx = Math.sqrt((2 * level) / VALLEY.steep), ry = Math.sqrt((2 * level) / VALLEY.flat), n = 260
    for (let i = 0; i < n; i++) {
      const p = [i, i + 1].map((k) => [rx * Math.cos((k / n) * 2 * Math.PI), ry * Math.sin((k / n) * 2 * Math.PI)] as V2)
      if (p.every(([x, y]) => Math.abs(x) <= 1 && Math.abs(y) <= 1)) rings.push(...on(p[0], 0.006).toArray(), ...on(p[1], 0.006).toArray())
    }
  }
  const contours = new LineSegments(new BufferGeometry().setAttribute('position', new Float32BufferAttribute(rings, 3)), new LineBasicMaterial({ transparent: true, opacity: 0.5 }))
  const goal = new Mesh(new SphereGeometry(0.03, 16, 12), new MeshBasicMaterial())
  on([0, 0], 0.02, goal.position)
  root.add(land, contours, goal)

  const dot = new SphereGeometry(1, 10, 8), m = new Matrix4(), v = new Vector3()
  const makeRunner = (big: number) => {
    const head = ball(big), marks = new InstancedMesh(dot, new MeshBasicMaterial(), VALLEY.steps + 1)
    marks.frustumCulled = false
    root.add(head, marks)
    return { head, marks, walk: null as unknown as Walk, line: null as Trail | null }
  }
  const gd = makeRunner(0.05), adam = makeRunner(0.05)
  const names = [tag('Gradient descent', 'is-focus'), tag('AdamW', 'is-focus'), tag('Steep direction'), tag('Flat direction'), tag('Lowest loss')]
  o.labels.replaceChildren(...names)

  const point = (w: Walk, t: number): V2 => {
    const i = Math.min(w.at.length - 1, Math.floor(t)), n = Math.min(w.at.length - 1, i + 1), f = t - i
    return [w.at[i][0] + (w.at[n][0] - w.at[i][0]) * f, w.at[i][1] + (w.at[n][1] - w.at[i][1]) * f]
  }
  const report = () => {
    const i = at >= VALLEY.steps ? 0 : Math.floor(at)   // at the end, show the first step again: it tells the story
    o.onStatus({ step: Math.floor(at), steps: VALLEY.steps, grad: adam.walk.grad[i], gd: gd.walk.move[i], adam: adam.walk.move[i], done: at >= VALLEY.steps })
  }
  function begin() {
    const start = STARTS[turnNo % STARTS.length]
    gd.walk = gradientDescent(start)
    adam.walk = adamw(start)
    for (const r of [gd, adam]) {
      r.line?.dispose()
      const pts: Vector3[] = []
      for (let i = 0; i <= VALLEY.steps * CUTS; i++) pts.push(on(point(r.walk, i / CUTS)))
      r.line = new Trail(pts, 0.0075)
      root.add(r.line.mesh)
      r.walk.at.forEach((p, i) => r.marks.setMatrixAt(i, m.makeScale(0.0165, 0.0165, 0.0165).setPosition(on(p, 0.018, v))))
      r.marks.instanceMatrix.needsUpdate = true
    }
    at = still ? VALLEY.steps : 0
    rest = 0
    colour()
    report()
    stage.invalidate()
  }
  function colour() {
    const c = tint(stage)
    ;[[gd, c.amber], [adam, c.blue]].forEach(([r, k]) => {
      const x = r as typeof gd, col = k as Color
      ;(x.head.material as MeshStandardMaterial).color.copy(col)
      ;(x.marks.material as MeshBasicMaterial).color.copy(col)
      x.line?.mesh.material.color.copy(col)
    })
    paint(names[0], c.amber)
    paint(names[1], c.blue)
  }
  function theme() {
    const c = tint(stage), col = geo.attributes.color, k = new Color()
    for (let i = 0; i < pos.count; i++) {
      const h = Math.min(1, (pos.getY(i) + 0.42) / 0.95)
      k.copy(c.bg).lerp(c.violet, (c.light ? 0.12 : 0.14) + 0.3 * h).toArray(col.array, i * 3)
    }
    col.needsUpdate = true
    ;(contours.material as LineBasicMaterial).color.copy(c.text)
    ;(contours.material as LineBasicMaterial).opacity = c.light ? 0.3 : 0.34
    ;(goal.material as MeshBasicMaterial).color.copy(c.green)
    paint(names[4], c.green)
    colour()
  }

  const clock = { t: 0 }
  let told = -1
  function update(dt: number) {
    if (playing) {
      if (at < VALLEY.steps) {
        // the first steps show the difference: take them slowly
        at = Math.min(VALLEY.steps, at + (dt / PACE) * (at < 6 ? 0.45 : 1))
        if (Math.floor(at) !== told) { told = Math.floor(at); report() }
      } else if ((rest += dt) > 3.5) { turnNo++; begin() }
      sway(stage, dt, clock)
    }
    for (const r of [gd, adam]) {
      on(point(r.walk, at), 0.04, r.head.position)
      r.line!.show(at * CUTS)
      r.marks.count = Math.floor(at) + 1
    }
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const flip = stage.toScreen(v.copy(gd.head.position).applyMatrix4(root.matrixWorld)).y < stage.toScreen(adam.head.position.clone().applyMatrix4(root.matrixWorld)).y ? 1 : -1
    pin(names[0], stage, gd.head.position, 0, -26 * flip)
    pin(names[1], stage, adam.head.position, 0, 26 * flip)
    pin(names[2], stage, v.set(0.72, valley([0.72, 1]) * TOP - 0.42, 1), 30, 22)
    pin(names[3], stage, v.set(0, valley([0, -1]) * TOP - 0.42, -1), 0, -14)
    pin(names[4], stage, goal.position, 0, 16)
    names[4].style.opacity = at > VALLEY.steps * 0.5 ? '0' : '1'
    return playing || stage.dragging
  }
  begin()
  stage.start((dt) => update(Math.max(0, dt)), theme)
  return {
    again() { turnNo++; begin() },
    choose() {},
    setPlaying(on) { playing = on; still = o.still && !on; if (on && at >= VALLEY.steps) begin(); stage.invalidate() },
    dispose() { gd.line?.dispose(); adam.line?.dispose(); stage.dispose(); o.labels.replaceChildren() },
  }
}
