import { Color, Group, Mesh, MeshStandardMaterial, TorusGeometry, Vector3, type BufferGeometry } from 'three'
import { approach, Stage } from '../stage'
import { ball, paint, pin, sway, tag, tint, Trail, type OptimControls, type OptimOptions } from '../optim/kit'
import { deg, LENGTH, off, RAD, ROUND, SAME, SPEEDS, STEP, TO, type Look } from './part5'
import { turnKit } from './turnKit'

export interface SpeedsStatus { look: Look; at: number; done: boolean }
const LOW = -0.62, HIGH = 1.0, FLOOR = -0.86, X = [-1.38, -0.46, 0.46, 1.38]

/** Every pair of a vector is a spiral around its own pole, and the text runs upward. The dial below a pole compares the place of the glass floor with place 0. */
export function createSpeedsScene(host: HTMLElement, o: OptimOptions<SpeedsStatus>): OptimControls {
  let still = o.still, playing = !still, look: Look = 'one', at = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: -0.16, pitch: 0.5, pitchRange: [0.05, 1.5], fit: [2.02, 1.3] }), { root } = stage
  const made: BufferGeometry[] = [], kit = turnKit(made), trails: Trail[] = []
  /** One pole with its spiral. `speed` in radians for one place. */
  function tower(x: number, speed: number, R: number, long: number) {
    const g = new Group(), y = (p: number) => LOW + ((HIGH - LOW) * p) / long
    g.position.x = x
    const line = new Trail(Array.from({ length: long * 12 + 1 }, (_, n) => { const p = n / 12; return new Vector3(Math.cos(speed * p) * R, y(p), -Math.sin(speed * p) * R) }), 0.009)
    line.mesh.material.transparent = true
    trails.push(line)
    const pole = kit.bar(0.008, HIGH - FLOOR), hoop = new TorusGeometry(R, 0.008, 8, 72)
    made.push(hoop)
    pole.position.y = (HIGH + FLOOR) / 2
    const ring = new Mesh(hoop, new MeshStandardMaterial({ roughness: 0.6 }))
    ring.rotation.x = Math.PI / 2
    ring.position.y = FLOOR
    const first = kit.arrow(R, 0.016), now = kit.arrow(R, 0.024), low = [kit.arrow(R, 0.016), kit.arrow(R, 0.016)], wedge = kit.slice(R * 0.9, 0.5)
    first.g.position.y = y(0)
    low.forEach((a, k) => { a.g.position.y = FLOOR + 0.01 + k * 0.02 })
    wedge.m.position.y = FLOOR
    g.add(line.mesh, pole, ring, first.g, now.g, ...low.map((a) => a.g), wedge.m)
    root.add(g)
    return { g, x, R, speed, y, line, pole, ring, first, now, low, wedge }
  }
  const many = SPEEDS.map((w, i) => tower(X[i], w, 0.34, LENGTH)), single = tower(0, STEP * RAD, 0.62, TO.one)
  const dots = Array.from({ length: TO.one + 1 }, (_, p) => { const b = ball(p % ROUND ? 0.026 : 0.05); b.position.set(Math.cos(STEP * RAD * p) * 0.62, single.y(p), -Math.sin(STEP * RAD * p) * 0.62); single.g.add(b); return b })
  const same = kit.bar(0.012, HIGH - LOW)
  same.position.set(0.62, (HIGH + LOW) / 2, 0)
  single.g.add(same)
  const names = SPEEDS.map((_, i) => tag(`pair ${i + 1}`, 'is-focus')), values = SPEEDS.map(() => tag('', 'is-focus')), marks = [0, 1, 2].map((n) => tag(`place ${n * ROUND}`, 'is-focus')), top = tag('', 'is-focus')
  o.labels.replaceChildren(...names, ...values, ...marks, top)
  const now = { at: 0 }
  const towers = () => (look === 'one' ? [single] : many)
  let done = false
  const end = () => at >= TO[look]
  const report = () => o.onStatus({ look, at, done })
  let bad = new Color()

  function colours() {
    const c = tint(stage), faint = new Color().copy(c.muted).lerp(c.bg, 0.4)
    bad = new Color(stage.palette.light ? '#c62f2f' : '#ff7b72')
    for (const t of [...many, single]) {
      t.line.mesh.material.color.copy(c.violet)
      for (const m of [t.pole, t.ring]) (m.material as MeshStandardMaterial).color.copy(faint)
      for (const a of [t.first, t.low[0]]) a.m.color.copy(c.blue)
      for (const a of [t.now, t.low[1]]) a.m.color.copy(c.amber)
      t.wedge.m.material.color.copy(c.green)
    }
    dots.forEach((d, p) => d.material.color.copy(p % ROUND ? c.violet : bad))
    ;(same.material as MeshStandardMaterial).color.copy(bad)
    names.forEach((el) => paint(el, c.text))
    marks.forEach((el) => paint(el, bad))
    paint(top, c.amber)
  }
  function begin(next: Look) {
    look = next
    at = still ? TO[look] : 0
    now.at = at
    done = still
    clock = 0
    single.g.visible = look === 'one'
    many.forEach((t) => { t.g.visible = look !== 'one' })
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      clock += dt
      if (!end() && clock > (at === 0 ? 1.5 : look === 'one' ? 0.34 : 0.2)) { clock = 0; at++; report() }
      sway(stage, dt, swing, 0.035)
    }
    if (Math.abs(at - now.at) > 0.002) { now.at += (at - now.at) * approach(dt || 1 / 60, look === 'near' ? 2.5 : 11); busy = true } else now.at = at
    if (!done && end() && now.at === at) { done = true; report() }   // first the arrows arrive, then the words
    const c = tint(stage), show = towers()
    for (const t of show) {
      const a = t.speed * now.at, w = off(a)
      t.now.g.position.y = t.y(now.at)
      t.now.g.rotation.y = t.low[1].g.rotation.y = a
      // the slice takes the short way round, as the eye does
      t.wedge.set(0, (a / (2 * Math.PI)) % 1 > 0.5 ? -w * RAD : w * RAD)
    }
    same.visible = now.at > ROUND - 0.3
    same.scale.y = Math.max(0.01, single.y(Math.min(now.at, TO.one)) - LOW)
    same.position.y = LOW + same.scale.y / 2
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const one = look === 'one'
    many.forEach((t, i) => {
      names[i].style.opacity = values[i].style.opacity = one ? '0' : '1'
      const w = off(t.speed * now.at), few = w < SAME
      values[i].textContent = deg(w)
      paint(values[i], at === 0 ? c.muted : !few ? c.green : look === 'far' && i === 0 ? bad : c.muted)
      pin(names[i], stage, new Vector3(t.x, HIGH, 0), 0, -20)
      pin(values[i], stage, new Vector3(t.x, FLOOR, t.R), 0, 18)
    })
    marks.forEach((el, n) => {
      el.style.opacity = one && (n === 0 || at >= n * ROUND) ? '1' : '0'
      pin(el, stage, new Vector3(0.62, single.y(n * ROUND), 0), 46, 0)
    })
    top.textContent = `place ${at}`
    top.style.opacity = one && at % ROUND === 0 ? '0' : '1'
    if (one) { const a = single.speed * now.at; pin(top, stage, new Vector3(Math.cos(a) * 0.72, single.y(now.at), -Math.sin(a) * 0.72), Math.cos(a) < 0 ? -30 : 30, 0) }
    else pin(top, stage, new Vector3(0, HIGH, 0), 0, -54)
    return busy
  }
  begin('one')
  stage.start((dt) => update(Math.max(0, dt)), colours)
  return {
    again() { begin(look) },
    choose(next) { begin(next as Look) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { trails.forEach((t) => t.dispose()); made.forEach((g) => g.dispose()); stage.dispose(); o.labels.replaceChildren() },
  }
}
