import { Color, Mesh, MeshStandardMaterial, TorusGeometry, Vector3, type BufferGeometry } from 'three'
import { approach, ease, Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { angle, KEY, length, QUERY, RAD, STEP, STOPS, type Case } from './part5'
import { turnKit } from './turnKit'

export interface TurnStatus { mode: Case; k: number; q: number; down: boolean; done: boolean }
const PLACES = 10, UNIT = 0.31, UP = 0.2, Y = (m: number) => -0.86 + m * UP, FLOOR = -1.02, RIM = UNIT * length(KEY) + 0.05
const SIDE: [yaw: number, pitch: number] = [-0.95, 0.38], ABOVE: [yaw: number, pitch: number] = [0, 1.5]
const A = angle(KEY), B = angle(QUERY), turn = (m: number) => m * STEP * RAD

/** A spiral stair. Each place of the text is one step higher and 30 degrees further round. Seen from above the heights vanish, and only the angle between key and query is left. */
export function createTurnScene(host: HTMLElement, o: OptimOptions<TurnStatus>): OptimControls {
  let still = o.still, playing = !still, mode: Case = 'turn', at = 0, above = false, done = false, clock = 0, guided = false, down = false
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: SIDE[0], pitch: SIDE[1], pitchRange: [0, 1.55], fit: [1.36, 1.34] }), { root } = stage
  const made: BufferGeometry[] = [], kit = turnKit(made)
  const stair = ([[KEY, A], [QUERY, B]] as const).map(([v, own]) => Array.from({ length: PLACES }, (_, m) => {
    const s = kit.slice(length(v) * UNIT, 0.3)
    s.set(own + turn(m) - 0.19, 0.38)
    root.add(s.m)
    return s.m
  }))
  const pole = kit.bar(0.018, Y(PLACES - 1) - FLOOR + 0.12), hoop = new TorusGeometry(RIM, 0.01, 8, 90)
  made.push(hoop)
  const ring = new Mesh(hoop, new MeshStandardMaterial({ roughness: 0.6 }))
  ring.rotation.x = Math.PI / 2
  ring.position.y = FLOOR
  const axes = [0, 1].map((k) => { const b = kit.bar(0.005, 2 * RIM); b.rotation.set(k ? Math.PI / 2 : 0, 0, k ? 0 : Math.PI / 2); b.position.y = FLOOR; return b })
  const k = kit.arrow(length(KEY) * UNIT, 0.03), q = kit.arrow(length(QUERY) * UNIT, 0.03), shade = [kit.arrow(length(KEY) * UNIT, 0.012), kit.arrow(length(QUERY) * UNIT, 0.012)]
  const between = kit.slice(length(KEY) * UNIT * 0.94, 0.5)
  shade.forEach((s) => { s.g.position.y = FLOOR; s.m.opacity = 0.6 })
  between.m.position.y = FLOOR + 0.02
  root.add(pole, ring, ...axes, k.g, q.g, ...shade.map((s) => s.g), between.m)
  const places = Array.from({ length: PLACES }, (_, m) => tag(m ? String(m) : 'place 0')), one = tag('', 'is-focus'), two = tag('', 'is-focus'), gap = tag('', 'is-focus')
  o.labels.replaceChildren(...places, one, two, gap)
  const now = { k: 0, q: 0, top: 0 }

  function colours() {
    const c = tint(stage), faint = new Color().copy(c.muted).lerp(c.bg, 0.35)
    stair[0].forEach((s) => s.material.color.copy(c.blue))
    stair[1].forEach((s) => s.material.color.copy(c.amber))
    for (const a of [k, shade[0]]) a.m.color.copy(c.blue)
    for (const a of [q, shade[1]]) a.m.color.copy(c.amber)
    for (const m of [pole, ring, ...axes]) (m.material as MeshStandardMaterial).color.copy(faint)
    between.m.material.color.copy(c.green)
    places.forEach((el) => paint(el, c.muted))
    paint(one, c.blue); paint(two, c.amber); paint(gap, c.green)
  }
  const report = () => o.onStatus({ mode, k: STOPS[mode][at][0], q: STOPS[mode][at][1], down, done })
  function begin(next: Case) {
    mode = next
    above = done = still
    at = still ? STOPS[mode].length - 1 : 0
    clock = 0
    guided = true
    down = still
    if (still) { [now.k, now.q] = STOPS[mode][at]; now.top = 1; [stage.yaw, stage.pitch] = ABOVE }
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    const stops = STOPS[mode]
    if (stage.dragging) guided = false
    if (playing) {
      clock += dt
      if (at < stops.length - 1) { if (clock > (at === 0 ? 1.6 : mode === 'move' ? 0.7 : 1.15)) { clock = 0; at++; report() } }
      else if (!above) { if (clock > 1.3) { clock = 0; above = true; report() } }
      else if (!done && clock > 1.6) { done = true; report() }
      if (!guided) sway(stage, dt, swing)
    }
    const f = approach(dt || 1 / 60, 6)
    for (const [key, to] of [['k', stops[at][0]], ['q', stops[at][1]], ['top', above ? 1 : 0]] as const) {
      if (Math.abs(to - now[key]) > 0.002) { now[key] += (to - now[key]) * f; busy = true } else now[key] = to
    }
    if (guided && !still) {
      const [yaw, pitch] = above ? ABOVE : SIDE, g = approach(dt || 1 / 60, 2.6)
      if (Math.abs(yaw - stage.yaw) + Math.abs(pitch - stage.pitch) > 0.004) { stage.yaw += (yaw - stage.yaw) * g; stage.pitch += (pitch - stage.pitch) * g; busy = true }
    }
    // the words of the panel follow the real view, also when a person turns it
    if (stage.pitch > 1.2 !== down) { down = !down; report() }
    const a = A + turn(now.k), b = B + turn(now.q)
    // the closer the view is to straight down, the flatter the stair: all steps sink to the floor, and lengths and angles are exact
    const sink = ease((stage.pitch - 0.95) / 0.5), H = (y: number) => FLOOR + 0.04 + (y - FLOOR - 0.04) * (1 - sink)
    k.g.position.y = H(Y(now.k)); q.g.position.y = H(Y(now.q)) + 0.01
    stair.forEach((set) => set.forEach((s, m) => { s.position.y = H(Y(m) - 0.012) }))
    pole.scale.y = Math.max(0.08, (Y(PLACES - 1) - FLOOR + 0.12) * (1 - sink))
    pole.position.y = FLOOR + pole.scale.y / 2
    root.position.set(0, 0.1 * (1 - sink), -FLOOR * 0.9 * sink)
    k.g.rotation.y = shade[0].g.rotation.y = a
    q.g.rotation.y = shade[1].g.rotation.y = b
    between.set(a, b - a)
    stair.flat().forEach((s) => { s.material.opacity = 0.3 - 0.25 * sink })
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    places.forEach((el, m) => {
      pin(el, stage, new Vector3(-Math.cos(stage.yaw) * (RIM + 0.12), Y(m), -Math.sin(stage.yaw) * (RIM + 0.12)))
      el.style.opacity = String(1 - sink)
    })
    one.textContent = `key at ${stops[at][0]}`
    two.textContent = `query at ${stops[at][1]}`
    const end = (r: number, w: number, y: number) => new Vector3(Math.cos(w) * r, y, -Math.sin(w) * r), away = Math.sign(b - a) || 1
    const p = pin(one, stage, end(RIM + 0.06, a - away * 0.1, H(Y(now.k))), 0, -8)
    const tip = end(length(QUERY) * UNIT + 0.15, b + away * 0.42, H(Y(now.q))), r = pin(two, stage, tip, 0, -8), close = 34 - Math.abs(r.y - p.y)
    // two names that would cover each other: the query goes up or down, away from the key
    if (close > 0 && Math.abs(r.x - p.x) < r.half + p.half) pin(two, stage, tip, 0, -8 + (r.y > p.y ? close : -close))
    gap.textContent = `${Math.round(Math.abs(b - a) / RAD)}\u00b0 apart`
    gap.style.opacity = above ? '1' : '0'
    pin(gap, stage, new Vector3(0, FLOOR, 0), 0, Math.sin((a + b) / 2) > 0 ? 26 : -26)
    return busy
  }
  begin('turn')
  stage.start((dt) => update(Math.max(0, dt)), colours)
  return {
    again() { begin(mode) },
    choose(next) { begin(next as Case) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { made.forEach((g) => g.dispose()); stage.dispose(); o.labels.replaceChildren() },
  }
}
