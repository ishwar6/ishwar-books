import { ConeGeometry, Mesh, MeshStandardMaterial, Vector3 } from 'three'
import { Stage, approach } from '../stage'
import { ball, paint, pin, sway, tag, tint, Trail, type OptimControls, type OptimOptions } from '../optim/kit'
import { ARROWS, Q, dot, len, type Vec } from './p10'

/** `id`: which arrow k is shown. */
export interface ShadowStatus { id: string; done: boolean }
const U = 0.27, WAIT = 1.4, UP = new Vector3(0, 1, 0)
// a frame with the line of q lying flat, so that a shadow on it falls straight down for most arrows
const X = new Vector3(...Q).normalize(), Y = new Vector3(2, 1, -2).normalize(), Z = new Vector3().crossVectors(X, Y)
const place = (v: Vec) => { const a = new Vector3(...v); return new Vector3(a.dot(X), a.dot(Y), a.dot(Z)).multiplyScalar(U) }

/** Two arrows in space and the shadow of one on the line of the other. */
export function createShadowScene(host: HTMLElement, o: OptimOptions<ShadowStatus>): OptimControls {
  let still = o.still, playing = !still, id = still ? 'near' : 'right', clock = 0, played = still
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.35, pitch: 0.22, pitchRange: [-0.4, 1.2], fit: [1.5, 1.05] }), { root } = stage
  const pick = () => ARROWS.find(([k]) => k === id)![2]
  const tip = place(pick()), goal = tip.clone(), qTip = place(Q)
  const parts: Trail[] = []
  const cone = () => new Mesh(new ConeGeometry(0.055, 0.15, 20), new MeshStandardMaterial({ roughness: 0.4 }))
  const qHead = cone(), kHead = cone(), end = ball(0.05), centre = ball(0.045)
  root.add(qHead, kHead, end, centre)
  const qName = tag('q', 'is-focus'), kName = tag('k', 'is-focus'), shade = tag('', 'is-focus')
  o.labels.replaceChildren(qName, kName, shade)
  const report = () => o.onStatus({ id, done: played })

  function draw() {
    for (const p of parts.splice(0)) p.dispose()
    const c = tint(stage), zero = new Vector3(), foot = new Vector3(tip.x, 0, 0)
    const line = (a: Vector3, b: Vector3, r: number, col: typeof c.blue) => {
      if (a.distanceTo(b) < 0.01) return
      const t = new Trail([a, b], r); t.mesh.material.color.copy(col); root.add(t.mesh); parts.push(t)
    }
    line(new Vector3(-1.75, 0, 0), new Vector3(1.75, 0, 0), 0.006, c.muted)
    line(zero, qTip, 0.018, c.amber)
    line(zero, tip, 0.02, c.blue)
    line(new Vector3(0, -0.05, 0), new Vector3(foot.x, -0.05, 0), 0.04, c.green)
    const n = 9   // the ray of the lamp, dashed
    for (let i = 0; i < n; i++) line(tip.clone().lerp(foot, i / n), tip.clone().lerp(foot, (i + 0.5) / n), 0.007, c.muted)
    const head = (m: Mesh, at: Vector3, col: typeof c.blue) => {
      const d = at.clone().normalize()
      m.position.copy(at).addScaledVector(d, -0.05); m.quaternion.setFromUnitVectors(UP, d); (m.material as MeshStandardMaterial).color.copy(col)
    }
    head(qHead, qTip, c.amber); head(kHead, tip, c.blue)
    end.position.copy(foot).setY(-0.05); (end.material as MeshStandardMaterial).color.copy(c.green);
    (centre.material as MeshStandardMaterial).color.copy(c.text)
    paint(qName, c.amber); paint(kName, c.blue); paint(shade, c.green)
    const s = goal.x / U   // the end value, also while the arrow still moves
    shade.textContent = `shadow ${s < -0.0005 ? '\u2212' : ''}${Math.abs(s).toFixed(3).replace('.000', '')}`
  }
  const swing = { t: 0 }, at = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing && !played) { clock += dt; if (clock >= WAIT) { id = 'near'; goal.copy(place(pick())); played = true; report() } }
    if (playing) sway(stage, dt, swing, 0.06)
    if (tip.distanceTo(goal) > 0.0008) { tip.lerp(goal, approach(dt || 1 / 60, 3.4)); busy = true; draw() } else if (!tip.equals(goal)) { tip.copy(goal); draw() }
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(qName, stage, at.copy(qTip), 6, 24)
    pin(kName, stage, at.copy(tip), 16, -18)
    pin(shade, stage, at.set(tip.x / 2, -0.05, 0), 0, 46)
    return busy
  }
  const go = (snap: boolean) => { goal.copy(place(pick())); if (snap) tip.copy(goal); draw(); report(); stage.invalidate() }
  draw()
  report()
  stage.start((dt) => update(Math.max(0, dt)), () => { draw(); stage.invalidate() })
  return {
    again() { id = still ? 'near' : 'right'; clock = 0; played = still; go(true) },
    choose(mode) { id = mode; played = true; go(still) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { for (const p of parts) p.dispose(); stage.dispose(); o.labels.replaceChildren() },
  }
}
