/* The KL estimate of one token as a landscape over two chances: under the policy (left to right) and under the reference
   (back to front). Equation 2 is a valley that touches the zero plane on the diagonal; k1 is a slope through the plane. */
import { DoubleSide, Mesh, MeshBasicMaterial, MeshStandardMaterial, PlaneGeometry, Vector3 } from 'three'
import { Stage, approach } from '../stage'
import { ball, paint, pin, sway, tag, tint, Trail, type OptimControls, type OptimOptions } from '../optim/kit'
import { estimate, SPOTS, type Estimate } from './r1_2'
import { Sheet } from './r1_2_sheet'

export interface ValleyStatus { kind: Estimate; spot: string; done: boolean }
const LO = 0.2, HI = 0.8, HALF = 1.05, UP = 0.42, BASE = -0.12, WAIT = 2
const S = (v: number) => ((v - LO) / (HI - LO)) * 2 * HALF - HALF

export function createValleyScene(host: HTMLElement, o: OptimOptions<ValleyStatus>): OptimControls {
  let still = o.still, playing = !still, kind: Estimate = 'k3', spot = still ? 's28' : 's55', clock = still ? WAIT : 0
  let mix = 1                                                       // 1: the valley of k3, 0: the slope of k1
  const stage = new Stage(host, { fov: 30, distance: 5.6, yaw: -0.66, pitch: 0.4, pitchRange: [0.02, 1.3], fit: [1.95, 1.2] }), { root } = stage
  const sheet = new Sheet(36, 36), dot = ball(0.075)
  const zero = new Mesh(new PlaneGeometry(HALF * 2.16, HALF * 2.16).rotateX(-Math.PI / 2), new MeshBasicMaterial({ transparent: true, opacity: 0.28, side: DoubleSide, depthWrite: false }))
  zero.position.y = BASE
  const same = new Trail(Array.from({ length: 25 }, (_, i) => new Vector3(S(LO + (i / 24) * (HI - LO)), BASE + 0.012, S(LO + (i / 24) * (HI - LO)))), 0.013)
  root.add(sheet.mesh, zero, same.mesh, dot)
  const value = tag('', 'is-focus'), xName = tag('policy 0.2 to 0.8'), zName = tag('reference 0.2 to 0.8'), equal = tag('equal')
  o.labels.replaceChildren(value, xName, zName, equal)

  const height = (p: number, r: number) => BASE + UP * (mix * estimate('k3', p, r) + (1 - mix) * estimate('k1', p, r))
  const goal = () => { const [, p, r] = SPOTS.find(([id]) => id === spot)!; return { p, r } }
  const pos = goal()
  const done = () => clock >= WAIT, report = () => o.onStatus({ kind, spot, done: done() })

  function draw() {
    const c = tint(stage), above = c.blue.clone().lerp(c.bg, 0.2), below = c.pink.clone().lerp(c.bg, 0.1), far = c.violet.clone().lerp(c.bg, 0.1)
    sheet.draw((u, v) => { const p = LO + u * (HI - LO), r = LO + v * (HI - LO); return new Vector3(S(p), height(p, r), S(r)) },
      (_u, _v, y) => (y < BASE - 0.004 ? below.clone() : above.clone().lerp(far, Math.min(1, (y - BASE) / 0.6))))
    dot.position.set(S(pos.p), height(pos.p, pos.r) + 0.07, S(pos.r))
  }
  function colours() {
    const c = tint(stage), { p, r } = goal(), v = estimate(kind, p, r)
    zero.material.color.copy(c.muted); same.mesh.material.color.copy(c.text)
    ;(dot.material as MeshStandardMaterial).color.copy(c.amber)
    value.textContent = `${kind} = ${Math.abs(v) < 1e-9 ? '0' : v.toFixed(3).replace('-', '\u2212')}`
    paint(value, c.amber); paint(xName, c.muted); paint(zName, c.muted); paint(equal, c.text)
    draw()
  }
  function settle() { if (still) { Object.assign(pos, goal()); mix = kind === 'k3' ? 1 : 0 } colours(); report(); stage.invalidate() }
  const swing = { t: 0 }, at = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing && !done()) {
      clock += dt
      if (clock >= WAIT / 2 && spot === 's55') { spot = 's28'; colours(); report() }
      if (done()) report()
    }
    if (playing) sway(stage, dt, swing, 0.04)
    const g = goal(), a = approach(dt || 1 / 60, 4), want = kind === 'k3' ? 1 : 0
    const off = Math.abs(g.p - pos.p) + Math.abs(g.r - pos.r) + Math.abs(want - mix)
    if (off > 0) {
      if (off > 0.002) { pos.p += (g.p - pos.p) * a; pos.r += (g.r - pos.r) * a; mix += (want - mix) * a } else { Object.assign(pos, g); mix = want }
      draw()
      busy = true
    }
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(value, stage, dot.position, 0, -26)
    pin(xName, stage, at.set(0, BASE, HALF * 1.08), -20, 26)
    pin(zName, stage, at.set(HALF * 1.08, BASE, 0), 24, 26)
    pin(equal, stage, at.set(HALF, BASE, HALF), 0, 22)
    return busy
  }
  settle()
  stage.start((dt) => update(Math.max(0, dt)), colours)
  return {
    again() { kind = 'k3'; spot = still ? 's28' : 's55'; clock = still ? WAIT : 0; settle() },
    /** `k1`, `k3`: the estimate. `s28`: put the ball on policy 0.2 and reference 0.8. */
    choose(mode) { if (mode === 'k1' || mode === 'k3') { kind = mode; if (!done()) spot = 's28' } else spot = mode; clock = WAIT; settle() },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { same.dispose(); stage.dispose(); o.labels.replaceChildren() },
  }
}
