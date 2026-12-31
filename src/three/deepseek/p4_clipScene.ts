/* The clipped term of GRPO as a surface. Left to right: the probability ratio of one token, from 0.5 to 2. Front to back:
   the advantage of its answer, from -1.414 to +1.414. Height: what the objective counts. The surface is a tilted sheet
   with two flat wings. A ball starts at ratio 1 and moves the way an update would move it, and rests on its result. */
import { BufferAttribute, BufferGeometry, Color, DoubleSide, Mesh, MeshStandardMaterial, Vector3 } from 'three'
import { Stage, ease } from '../stage'
import { ball, paint, pin, sway, tag, tint, Trail, type OptimControls, type OptimOptions } from '../optim/kit'
import { ADV, counted, EPS, MOVES, type Move } from './p4'

export interface ClipStatus { move: Move; ratio: number; done: boolean }
const R0 = 0.5, NR = 15, NA = 8, TIME = 3.6, LIFT = 0.012
const X = (r: number) => ((r - 1.25) / 0.75) * 1.5, Z = (a: number) => (-a / ADV) * 0.72, Y = (v: number) => v * 0.27 + 0.2
const on = (r: number, a: number, up = 0) => new Vector3(X(r), Y(counted(r, a)) + up, Z(a))
const flat = (r: number, a: number) => (a > 0 && r > 1 + EPS) || (a < 0 && r < 1 - EPS)

export function createClipScene(host: HTMLElement, o: OptimOptions<ClipStatus>): OptimControls {
  let still = o.still, playing = !still, move: Move = 'good', clock = 0, shown = -1
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.5, pitch: 0.34, pitchRange: [0.02, 1.2], fit: [1.9, 1.08] }), { root } = stage

  // the surface: one quad for each step of the ratio (0.1) and of the advantage, so the folds at 0.8 and 1.2 are exact
  const pos: number[] = [], mid: [number, number][] = []
  for (let i = 0; i < NR; i++) for (let j = 0; j < NA; j++) {
    const r0 = R0 + i * 0.1, r1 = r0 + 0.1, a0 = -ADV + (j * 2 * ADV) / NA, a1 = a0 + (2 * ADV) / NA
    const p = [on(r0, a0), on(r1, a0), on(r1, a1), on(r0, a1)]
    for (const k of [0, 1, 2, 0, 2, 3]) { pos.push(p[k].x, p[k].y, p[k].z); mid.push([(r0 + r1) / 2, (a0 + a1) / 2]) }
  }
  const geometry = new BufferGeometry().setAttribute('position', new BufferAttribute(new Float32Array(pos), 3))
  const shade = new BufferAttribute(new Float32Array(pos.length), 3)
  geometry.setAttribute('color', shade)
  geometry.computeVertexNormals()
  const sheet = new Mesh(geometry, new MeshStandardMaterial({ vertexColors: true, side: DoubleSide, roughness: 0.75, flatShading: true }))
  root.add(sheet)

  const edge = (r: number) => new Trail([on(r, -ADV, LIFT), on(r, ADV, LIFT)], 0.011)
  const folds = [edge(1 - EPS), edge(1 + EPS)], start = edge(1)
  const dot = ball(0.075)
  root.add(folds[0].mesh, folds[1].mesh, start.mesh, dot)
  let path: Trail | null = null, plain: Trail | null = null

  const lo = tag('ratio 0.8'), one = tag('1'), hi = tag('1.2'), up = tag('good answer, A = +1.414'), down = tag('bad answer, A = \u22121.414'), value = tag('', 'is-focus')
  o.labels.replaceChildren(lo, one, hi, up, down, value)

  const m = () => MOVES[move]
  const ratio = () => 1 + (m().to - 1) * ease(clock / TIME)
  const done = () => clock >= TIME
  const report = () => { shown = Math.round(ratio() * 100); o.onStatus({ move, ratio: shown / 100, done: done() }) }

  function colours() {
    const c = tint(stage), live = new Color().copy(c.blue).lerp(c.bg, 0.25), rest = new Color().copy(c.muted).lerp(c.bg, 0.35), row = new Color()
    mid.forEach(([r, a], k) => {
      const mine = Math.sign(a) === Math.sign(m().adv) && Math.abs(a) > ADV * 0.74
      row.copy(flat(r, a) ? rest : live)
      if (!mine) row.lerp(c.bg, 0.3)
      shade.setXYZ(k, row.r, row.g, row.b)
    })
    shade.needsUpdate = true
    for (const f of folds) f.mesh.material.color.copy(c.text)
    start.mesh.material.color.copy(c.muted)
    path?.mesh.material.color.copy(m().adv > 0 ? c.green : c.pink)
    plain?.mesh.material.color.copy(c.amber)
    ;(dot.material as MeshStandardMaterial).color.copy(m().adv > 0 ? c.green : c.pink)
    paint(lo, c.text); paint(hi, c.text); paint(one, c.muted)
    paint(up, move === 'good' ? c.green : c.muted)
    paint(down, move === 'good' ? c.muted : c.pink)
    paint(value, m().adv > 0 ? c.green : c.pink)
  }

  const STEPS = 48
  function begin(next: Move) {
    move = next
    clock = still ? TIME : 0
    path?.dispose(); plain?.dispose()
    const { adv, to } = m(), at = (k: number) => 1 + ((to - 1) * k) / STEPS
    path = new Trail(Array.from({ length: STEPS + 1 }, (_, k) => on(at(k), adv, LIFT * 2)), 0.02)
    // the plain term, ratio times advantage, where the clip cut it off
    plain = new Trail(Array.from({ length: STEPS + 1 }, (_, k) => new Vector3(X(at(k)), Y(at(k) * adv) + LIFT * 2, Z(adv))), 0.009)
    root.add(path.mesh, plain.mesh)
    colours()
    draw()
    report()
    stage.invalidate()
  }
  function draw() {
    const r = ratio(), { adv } = m(), part = ease(clock / TIME) * STEPS
    path!.show(part)
    plain!.show(move === 'wrong' ? 0 : part)
    dot.position.copy(on(r, adv, 0.075))
    value.textContent = `counts ${counted(r, adv).toFixed(3).replace('-', '\u2212')}`
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = stage.dragging
    if (playing && !done()) {
      clock = Math.min(TIME, clock + dt)
      draw()
      if (Math.round(ratio() * 100) !== shown || done()) report()
      busy = true
    } else if (playing) { sway(stage, dt, swing, 0.04); busy = true }
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const edgeZ = ADV * 1.02
    pin(lo, stage, on(1 - EPS, -edgeZ), 0, 18)
    pin(one, stage, on(1, -edgeZ), 0, 34)
    pin(hi, stage, on(1 + EPS, -edgeZ), 0, 18)
    pin(up, stage, on(R0, ADV), -6, -22)
    pin(down, stage, on(1.62, -edgeZ), 0, 22)
    pin(value, stage, dot.position, 0, -26)
    return busy
  }
  begin((o.first as Move) || 'good')
  stage.start((dt) => update(Math.max(0, dt)), colours)
  return {
    again() { begin(move) },
    choose(mode) { begin(mode as Move) },
    setPlaying(next) { playing = next; still = o.still && !next; stage.invalidate() },
    dispose() { path?.dispose(); plain?.dispose(); stage.dispose(); o.labels.replaceChildren() },
  }
}
