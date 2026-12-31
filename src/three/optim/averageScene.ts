import { BufferAttribute, BufferGeometry, Color, DoubleSide, Float32BufferAttribute, LineBasicMaterial, LineSegments, Mesh, MeshStandardMaterial, RingGeometry, Vector3 } from 'three'
import { Stage } from '../stage'
import { Trail, ball, paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from './kit'
import { BOWL, bowl, jitter, type V2 } from './maths'

export interface AverageStatus { d: number; step: number; steps: number; weights: number; average: number; done: boolean }
const TOP = 1.5, BASE = -0.42, RATE = 34
const on = ([x, y]: V2, lift = 0.012) => new Vector3(x, bowl([x, y]) * TOP + BASE + lift, y)

export function createAverageScene(host: HTMLElement, o: OptimOptions<AverageStatus>): OptimControls {
  let still = o.still, playing = !still, d = 0.99, seed = 5, at = 0, rest = 0, told = -1, run = jitter(d, seed)
  const stage = new Stage(host, { fov: 30, distance: 4.4, yaw: 0.5, pitch: 0.7, pitchRange: [0.1, 1.45], fit: [1.28, 1.02] }), { root } = stage
  const geo = new RingGeometry(0.0001, 1.12, 72, 20).rotateX(-Math.PI / 2), pos = geo.attributes.position
  for (let i = 0; i < pos.count; i++) pos.setY(i, bowl([pos.getX(i), pos.getZ(i)]) * TOP + BASE)
  geo.computeVertexNormals()
  geo.setAttribute('color', new BufferAttribute(new Float32Array(pos.count * 3), 3))
  const land = new Mesh(geo, new MeshStandardMaterial({ vertexColors: true, roughness: 0.9, side: DoubleSide, transparent: true, opacity: 0.86, polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 2 }))
  const rings: number[] = []
  for (const r of [0.14, 0.3, 0.46, 0.62, 0.78, 0.94, 1.1]) for (let i = 0; i < 96; i++) for (const k of [i, i + 1]) rings.push(...on([r * Math.cos((k / 96) * 2 * Math.PI), r * Math.sin((k / 96) * 2 * Math.PI)], 0.004).toArray())
  const contours = new LineSegments(new BufferGeometry().setAttribute('position', new Float32BufferAttribute(rings, 3)), new LineBasicMaterial({ transparent: true, opacity: 0.3 }))
  const weights = ball(0.042), average = ball(0.055)
  root.add(land, contours, weights, average)
  let lines: Trail[] = []
  const names = [tag('Weights', 'is-focus'), tag('Average', 'is-focus')]
  o.labels.replaceChildren(...names)

  const mean = (path: V2[], i: number) => { const from = Math.max(0, i - 99), part = path.slice(from, i + 1); return part.reduce((s, p) => s + bowl(p), 0) / part.length }
  const report = () => { const i = Math.floor(at); o.onStatus({ d, step: i, steps: BOWL.steps, weights: mean(run.w, i), average: mean(run.avg, i), done: i >= BOWL.steps }) }
  function begin() {
    run = jitter(d, seed)
    lines.forEach((l) => l.dispose())
    lines = [new Trail(run.w.map((p) => on(p)), 0.0045), new Trail(run.avg.map((p) => on(p, 0.02)), 0.0125)]
    root.add(...lines.map((l) => l.mesh))
    at = still ? BOWL.steps : 0
    rest = 0
    told = -1
    theme()
    report()
    stage.invalidate()
  }
  function theme() {
    const c = tint(stage), col = geo.attributes.color, k = new Color()
    for (let i = 0; i < pos.count; i++) k.copy(c.bg).lerp(c.violet, (c.light ? 0.1 : 0.13) + 0.27 * ((pos.getY(i) - BASE) / (0.63 * TOP))).toArray(col.array, i * 3)
    col.needsUpdate = true
    ;(contours.material as LineBasicMaterial).color.copy(c.text)
    ;[c.amber, c.green].forEach((h, i) => { lines[i]?.mesh.material.color.copy(h); ((i ? average : weights).material as MeshStandardMaterial).color.copy(h); paint(names[i], h) })
  }
  const swing = { t: 0 }, between = (path: V2[]): V2 => { const i = Math.min(BOWL.steps, Math.floor(at)), n = Math.min(BOWL.steps, i + 1), f = at - i; return [path[i][0] + (path[n][0] - path[i][0]) * f, path[i][1] + (path[n][1] - path[i][1]) * f] }
  function update(dt: number) {
    if (playing) {
      if (at < BOWL.steps) {
        at = Math.min(BOWL.steps, at + dt * (at < 24 ? 9 : RATE))
        if (Math.floor(at / 8) !== told || at === BOWL.steps) { told = Math.floor(at / 8); report() }
      } else if ((rest += dt) > 4) { d = d === 0.99 ? 0.9 : 0.99; seed++; begin() }
      sway(stage, dt, swing)
    }
    weights.position.copy(on(between(run.w), 0.035))
    average.position.copy(on(between(run.avg), 0.045))
    lines.forEach((l) => l.show(at))
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const side = stage.toScreen(weights.position.clone().applyMatrix4(root.matrixWorld)).x >= stage.toScreen(average.position.clone().applyMatrix4(root.matrixWorld)).x ? 1 : -1
    pin(names[0], stage, weights.position, 52 * side, -18)
    pin(names[1], stage, average.position, 0, 30)
    return playing || stage.dragging
  }
  begin()
  stage.start((dt) => update(Math.max(0, dt)), theme)
  return {
    again() { seed++; begin() },
    choose(mode) { d = Number(mode); begin() },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && at >= BOWL.steps) begin(); stage.invalidate() },
    dispose() { lines.forEach((l) => l.dispose()); stage.dispose(); o.labels.replaceChildren() },
  }
}
