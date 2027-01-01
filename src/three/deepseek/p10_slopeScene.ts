import { BufferAttribute, BufferGeometry, Color, DoubleSide, Mesh, MeshStandardMaterial, Vector3 } from 'three'
import { Stage, approach } from '../stage'
import { ball, paint, pin, sway, tag, tint, Trail, type OptimControls, type OptimOptions } from '../optim/kit'
import { loss, walk } from './p10'

/** `n`: how many training steps were made. `eta`: the learning rate. */
export interface SlopeStatus { n: number; eta: number; done: boolean }
// the floor: score 1 minus score 3, and score 2 minus score 3 (only differences count)
const A0 = -0.5, A1 = 5, B0 = -1.5, B1 = 3, NA = 44, NB = 36, WAIT = 1.4
const PX = (a: number) => (a - (A0 + A1) / 2) * 0.46, PZ = (b: number) => ((B0 + B1) / 2 - b) * 0.42, PY = (l: number) => l * 0.42 - 0.62
const spot = (z: number[], lift = 0) => { const a = z[0] - z[2], b = z[1] - z[2]; return new Vector3(PX(a), PY(loss([a, b, 0])) + lift, PZ(b)) }

/** The cross-entropy loss over two score differences. A ball takes the training steps of the page. */
export function createSlopeScene(host: HTMLElement, o: OptimOptions<SlopeStatus>): OptimControls {
  let still = o.still, playing = !still, n = still ? 1 : 0, eta = 1, clock = 0, played = still, shown = n
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: -0.55, pitch: 0.42, pitchRange: [-0.2, 1.3], fit: [1.6, 1.15] }), { root } = stage
  const count = (NA + 1) * (NB + 1), pos = new Float32Array(count * 3), col = new Float32Array(count * 3), index: number[] = []
  for (let i = 0; i < NA; i++) for (let j = 0; j < NB; j++) { const u = i * (NB + 1) + j, v = u + NB + 1; index.push(u, v, u + 1, u + 1, v, v + 1) }
  for (let i = 0; i <= NA; i++) for (let j = 0; j <= NB; j++) { const a = A0 + ((A1 - A0) * i) / NA, b = B0 + ((B1 - B0) * j) / NB; pos.set([PX(a), PY(loss([a, b, 0])), PZ(b)], (i * (NB + 1) + j) * 3) }
  const geo = new BufferGeometry().setAttribute('position', new BufferAttribute(pos, 3)).setAttribute('color', new BufferAttribute(col, 3))
  geo.setIndex(index); geo.computeVertexNormals()
  const surface = new Mesh(geo, new MeshStandardMaterial({ vertexColors: true, side: DoubleSide, roughness: 0.75, transparent: true, opacity: 0.92 }))
  surface.frustumCulled = false
  const marks = Array.from({ length: 6 }, () => ball(0.032)), dotBall = ball(0.06)
  root.add(surface, dotBall, ...marks)
  let path: Trail | null = null
  const value = tag('', 'is-focus'), xName = tag('score 1 higher \u2192'), zName = tag('score 2 higher')
  o.labels.replaceChildren(value, xName, zName)
  const report = () => o.onStatus({ n, eta, done: played })
  const along = (t: number) => { const zs = walk(6, eta), i = Math.min(5, Math.floor(t)), f = t - i; return zs[i].map((v, k) => v + (zs[i + 1][k] - v) * f) }

  function trace() {
    path?.dispose(); path = null
    const pts: Vector3[] = []
    for (let i = 0; i <= Math.max(1, shown * 14); i++) pts.push(spot(along(Math.min(shown, i / 14)), 0.014))
    if (shown > 0.01) { path = new Trail(pts, 0.013); path.mesh.material.color.copy(stage.palette.text); root.add(path.mesh) }
    marks.forEach((m, i) => { m.visible = i <= shown + 0.001; m.position.copy(spot(walk(5, eta)[i], 0.02)) })
  }
  function theme() {
    const c = tint(stage), tone = new Color()
    for (let k = 0; k < count; k++) { const l = (pos[k * 3 + 1] + 0.62) / 0.42; tone.copy(c.green).lerp(c.pink, Math.min(1, l / 2.6)).lerp(c.bg, 0.25); col.set([tone.r, tone.g, tone.b], k * 3) }
    geo.attributes.color.needsUpdate = true
    marks.forEach((m) => (m.material as MeshStandardMaterial).color.copy(c.text));
    (dotBall.material as MeshStandardMaterial).color.copy(c.amber)
    paint(value, c.amber); paint(xName, c.muted); paint(zName, c.muted)
    trace()
    stage.invalidate()
  }
  const swing = { t: 0 }, at = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing && !played) { clock += dt; if (clock >= WAIT) { n = 1; played = true; report() } }
    if (playing) sway(stage, dt, swing, 0.04)
    if (Math.abs(n - shown) > 0.002) { shown += (n - shown) * approach(dt || 1 / 60, 2.6); busy = true; trace() } else if (shown !== n) { shown = n; trace() }
    const z = along(shown)
    dotBall.position.copy(spot(z, 0.06))
    value.textContent = `loss ${loss(along(n)).toFixed(3)}`
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(value, stage, at.copy(dotBall.position), 0, -26)
    pin(xName, stage, at.set(PX(2.6), PY(loss([2.6, B0, 0])), PZ(B0)), 0, 24)
    pin(zName, stage, at.set(PX(A0), PY(loss([A0, B1, 0])), PZ(B1)), 0, -16)
    return busy
  }
  theme()
  report()
  stage.start((dt) => update(Math.max(0, dt)), theme)
  const go = () => { if (still) shown = n; trace(); report(); stage.invalidate() }
  return {
    again() { n = still ? 1 : 0; shown = n; clock = 0; played = still; go() },
    /** `n5`: go to that step. `e2`: set the learning rate. */
    choose(mode) { if (mode[0] === 'n') n = Number(mode.slice(1)); else eta = Number(mode.slice(1)); played = true; go() },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { path?.dispose(); stage.dispose(); o.labels.replaceChildren() },
  }
}
