import { Color, CylinderGeometry, IcosahedronGeometry, InstancedMesh, LineBasicMaterial, LineSegments, Matrix4, Mesh, MeshBasicMaterial, MeshStandardMaterial, Quaternion, SphereGeometry, Vector3, WireframeGeometry } from 'three'
import { Stage, ease } from '../stage'
import { ball, paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from './kit'
import { U, orthogonalize, random, stretches, withStretches, type M3, type V3 } from './maths'

export interface MuonStatus { step: number; start: V3; now: V3; done: boolean }
const FIRST: V3 = [3, 1, 0.2], HOLD = 1.5, MORPH = 0.9, UP = new Vector3(0, 1, 0)

export function createMuonScene(host: HTMLElement, o: OptimOptions<MuonStatus>): OptimControls {
  let still = o.still, playing = !still, start: V3 = FIRST, states: M3[] = [], step = 0, clock = 0, rounds = 0
  const rnd = random(3)
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.35, pitch: 0.28, pitchRange: [-1.2, 1.2], fit: [1.5, 1.22] }), { root } = stage

  // a ball of input vectors; the matrix sends every one of them somewhere
  const skin = new Mesh(new SphereGeometry(1, 48, 32), new MeshStandardMaterial({ transparent: true, opacity: 0.2, roughness: 0.6, depthWrite: false }))
  const ghost = new LineSegments(new WireframeGeometry(new IcosahedronGeometry(1, 2)), new LineBasicMaterial({ transparent: true, opacity: 0.2 }))
  skin.matrixAutoUpdate = ghost.matrixAutoUpdate = false
  const N = 700, seeds = Array.from({ length: N }, (_, i) => { const y = 1 - ((i + 0.5) / N) * 2, r = Math.sqrt(1 - y * y), a = i * Math.PI * (3 - Math.sqrt(5)); return new Vector3(Math.cos(a) * r, y, Math.sin(a) * r) })
  const dots = new InstancedMesh(new SphereGeometry(0.0125, 8, 6), new MeshBasicMaterial(), N)
  dots.frustumCulled = false
  root.add(skin, ghost, dots)
  const axes = [0, 1, 2].map((k) => new Vector3(U[0][k], U[1][k], U[2][k]))
  const rods = axes.map(() => { const r = new Mesh(new CylinderGeometry(0.014, 0.014, 1, 8), new MeshStandardMaterial({ roughness: 0.4 })); root.add(r); return r })
  const tips = axes.map(() => { const b = ball(0.036); root.add(b); return b })
  const tags = ['Direction 1', 'Direction 2', 'Direction 3'].map((t) => tag(t))
  o.labels.replaceChildren(...tags)

  const blend = (f: number): M3 => {
    const a = states[step], b = states[Math.min(states.length - 1, step + 1)]
    return a.map((r, i) => r.map((x, j) => x + (b[i][j] - x) * f)) as M3
  }
  const report = () => o.onStatus({ step, start, now: stretches(states[step]), done: step >= states.length - 1 })
  function begin(d: V3) {
    start = d
    states = orthogonalize(withStretches(d))
    step = still ? states.length - 1 : 0
    clock = 0
    ghost.matrix.copy(full(states[0]))
    report()
    stage.invalidate()
  }
  const full = (x: M3) => new Matrix4().set(x[0][0], x[0][1], x[0][2], 0, x[1][0], x[1][1], x[1][2], 0, x[2][0], x[2][1], x[2][2], 0, 0, 0, 0, 1)
  // another matrix of the same kind: one strong direction and two weaker ones
  const other = (): V3 => { const r = (a: number, b: number) => Math.round((a + rnd() * (b - a)) * 10) / 10; return [r(2, 4), r(0.6, 1.9), r(0.2, 0.5)] }

  const hue = [new Color(), new Color(), new Color()]
  function theme() {
    const c = tint(stage)
    hue[0].copy(c.amber); hue[1].copy(c.blue); hue[2].copy(c.green)
    ;(skin.material as MeshStandardMaterial).color.copy(c.violet)
    ;(skin.material as MeshStandardMaterial).opacity = c.light ? 0.16 : 0.2
    ;(ghost.material as LineBasicMaterial).color.copy(c.muted)
    ;[0, 1, 2].forEach((k) => { (rods[k].material as MeshStandardMaterial).color.copy(hue[k]); (tips[k].material as MeshStandardMaterial).color.copy(hue[k]); tags[k].style.color = `#${hue[k].getHexString()}`; paint(tags[k], hue[k]) })
    // every dot takes the colour of the stretch direction it lies closest to
    const back = full(withStretches([1, 1, 1])), k = new Color(), p = new Vector3()
    seeds.forEach((s, i) => {
      p.copy(s).applyMatrix4(back)
      const w = axes.map((a) => p.dot(a) ** 2)
      k.setRGB(0, 0, 0)
      w.forEach((x, n) => { k.r += hue[n].r * x; k.g += hue[n].g * x; k.b += hue[n].b * x })
      dots.setColorAt(i, k)
    })
    dots.instanceColor!.needsUpdate = true
  }

  const m = new Matrix4(), v = new Vector3(), q = new Quaternion(), swing = { t: 0 }
  function update(dt: number) {
    if (playing) {
      clock += dt
      const last = step >= states.length - 1
      if (last) { if (clock > 4.5) begin(++rounds % 2 ? other() : FIRST) }
      else if (clock > (step === 0 ? HOLD * 2.2 : HOLD)) { step++; clock = 0; report() }
      sway(stage, dt, swing, 0.12)
    }
    // the picture reaches a step just as its numbers appear
    const last = step >= states.length - 1, wait = step === 0 ? HOLD * 2.2 : HOLD
    const x = last ? states[step] : blend(ease((clock - (wait - MORPH)) / MORPH)), all = full(x), size = stretches(x)
    skin.matrix.copy(all)
    skin.matrixWorldNeedsUpdate = true
    seeds.forEach((s, i) => dots.setMatrixAt(i, m.makeTranslation(v.copy(s).applyMatrix4(all))))
    dots.instanceMatrix.needsUpdate = true
    axes.forEach((a, k) => {
      const len = Math.max(0.02, Math.abs(size[k]))
      rods[k].quaternion.copy(q.setFromUnitVectors(UP, a))
      rods[k].scale.set(1, len, 1)
      rods[k].position.copy(a).multiplyScalar(len / 2)
      tips[k].position.copy(a).multiplyScalar(len)
    })
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const centre = stage.toScreen(new Vector3())
    tags.forEach((el, k) => {
      const p = stage.toScreen(v.copy(tips[k].position).applyMatrix4(root.matrixWorld)), dx = p.x - centre.x, dy = p.y - centre.y, n = Math.hypot(dx, dy) || 1
      // two short directions can sit side by side: push each name out along its own arrow
      pin(el, stage, tips[k].position, (dx / n) * 56, (dy / n) * 22)
    })
    return playing || stage.dragging
  }
  begin(FIRST)
  stage.start((dt) => update(Math.max(0, dt)), theme)
  return {
    again() { begin(other()) },
    choose() { begin(FIRST) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && step >= states.length - 1) begin(start); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
