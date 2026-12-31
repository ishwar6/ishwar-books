import { BufferAttribute, BufferGeometry, Color, DoubleSide, Mesh, MeshStandardMaterial, Vector3 } from 'three'
import { Stage, approach } from '../stage'
import { ball, paint, pin, sway, tag, tint, Trail, type OptimControls, type OptimOptions } from '../optim/kit'
import { A, term } from './p10'

/** `rho`: the ratio of the token in focus. `good`: its advantage is +1.414 (if not, -1.414). `eps`: the clip range. */
export interface ClipStatus { rho: number; good: boolean; eps: number; done: boolean }
const R0 = 0.4, R1 = 1.6, AMAX = 1.6, NX = 48, NZ = 16, WAIT = 1.4
const PX = (rho: number) => (rho - 1) * 2.3, PZ = (a: number) => a * 0.42, PY = (v: number) => v * 0.4

/** The clipped objective as a surface over the ratio and the advantage. A ball marks one token. */
export function createClipScene(host: HTMLElement, o: OptimOptions<ClipStatus>): OptimControls {
  let still = o.still, playing = !still, rho = still ? 1.5 : 1, shown = rho, good = true, eps = 0.2, clock = 0, played = still
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.5, pitch: 0.1, pitchRange: [-0.4, 1.2], fit: [1.75, 1.2] }), { root } = stage
  const n = (NX + 1) * (NZ + 1), pos = new Float32Array(n * 3), col = new Float32Array(n * 3), index: number[] = []
  for (let i = 0; i < NX; i++) for (let j = 0; j < NZ; j++) { const u = i * (NZ + 1) + j, v = u + NZ + 1; index.push(u, v, u + 1, u + 1, v, v + 1) }
  const geo = new BufferGeometry().setAttribute('position', new BufferAttribute(pos, 3)).setAttribute('color', new BufferAttribute(col, 3))
  geo.setIndex(index)
  const surface = new Mesh(geo, new MeshStandardMaterial({ vertexColors: true, side: DoubleSide, roughness: 0.7, transparent: true, opacity: 0.9 }))
  surface.frustumCulled = false
  const dot = ball(0.07)
  root.add(surface, dot)
  let path: Trail | null = null
  const value = tag('', 'is-focus'), lo = tag('', ''), hi = tag('', ''), goodName = tag('good token'), badName = tag('bad token')
  o.labels.replaceChildren(value, lo, hi, goodName, badName)
  const adv = () => (good ? A : -A)
  const report = () => o.onStatus({ rho, good, eps, done: played })

  function shape() {
    const c = tint(stage), live = new Color().copy(c.blue), flat = new Color().copy(c.amber), tone = new Color()
    for (let i = 0; i <= NX; i++) for (let j = 0; j <= NZ; j++) {
      const r = R0 + ((R1 - R0) * i) / NX, a = -AMAX + (2 * AMAX * j) / NZ, k = (i * (NZ + 1) + j) * 3
      pos.set([PX(r), PY(term(r, a, eps)), PZ(a)], k)
      const clipped = (a > 0 && r > 1 + eps) || (a < 0 && r < 1 - eps)
      tone.copy(clipped ? flat : live).lerp(c.bg, 0.2)
      col.set([tone.r, tone.g, tone.b], k)
    }
    geo.attributes.position.needsUpdate = true
    geo.attributes.color.needsUpdate = true
    geo.computeVertexNormals()
    path?.dispose()
    const pts: Vector3[] = []
    for (let i = 0; i <= 96; i++) { const r = R0 + ((R1 - R0) * i) / 96; pts.push(new Vector3(PX(r), PY(term(r, adv(), eps)) + 0.012, PZ(adv()))) }
    path = new Trail(pts, 0.014)
    path.mesh.material.color.copy(c.text)
    root.add(path.mesh)
    ;(dot.material as MeshStandardMaterial).color.copy(good ? c.green : c.pink)
    lo.textContent = (1 - eps).toFixed(1)
    hi.textContent = (1 + eps).toFixed(1)
    paint(lo, c.amber); paint(hi, c.amber); paint(goodName, c.green); paint(badName, c.pink)
    paint(value, good ? c.green : c.pink)
    if (still) shown = rho
    stage.invalidate()
  }
  const swing = { t: 0 }, at = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing && !played) {
      clock += dt
      if (clock >= WAIT) { rho = 1.5; played = true; report() }
    }
    if (playing) sway(stage, dt, swing, 0.04)
    if (Math.abs(rho - shown) > 0.0008) { shown += (rho - shown) * approach(dt || 1 / 60, 3.2); busy = true } else shown = rho
    const v = term(shown, adv(), eps)
    dot.position.set(PX(shown), PY(v) + 0.07, PZ(adv()))
    value.textContent = `${v > 0 ? '+' : '\u2212'}${Math.abs(v).toFixed(3)}`
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(value, stage, at.copy(dot.position), 0, -26)
    pin(lo, stage, at.set(PX(1 - eps), PY(term(1 - eps, adv(), eps)), PZ(adv())), 0, good ? 20 : -20)
    pin(hi, stage, at.set(PX(1 + eps), PY(term(1 + eps, adv(), eps)), PZ(adv())), 0, good ? 20 : -20)
    pin(goodName, stage, at.set(PX(R0), PY(term(R0, AMAX, eps)), PZ(AMAX)), -30, -12)
    pin(badName, stage, at.set(PX(R0), PY(term(R0, -AMAX, eps)), PZ(-AMAX)), -30, 14)
    return busy
  }
  shape()
  report()
  stage.start((dt) => update(Math.max(0, dt)), shape)
  return {
    again() { rho = still ? 1.5 : 1; shown = rho; good = true; clock = 0; played = still; shape(); report() },
    /** `r1.5`: move the token to that ratio. `e0.2`: set the clip range. `a+` or `a-`: a good or a bad token. */
    choose(mode) {
      const v = mode.slice(1)
      if (mode[0] === 'r') rho = Number(v)
      else if (mode[0] === 'e') eps = Number(v)
      else good = v === '+'
      played = true
      if (mode[0] !== 'r') shape()
      report()
      stage.invalidate()
    },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { path?.dispose(); stage.dispose(); o.labels.replaceChildren() },
  }
}
