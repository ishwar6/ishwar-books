import { CylinderGeometry, Mesh, MeshStandardMaterial, Quaternion, Vector3 } from 'three'
import { Stage } from '../stage'
import { ball, paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { RIGHT, ROUNDS, RUNS, type SearchMode } from './r1_7'

export interface SearchStatus { mode: SearchMode; round: number; done: boolean }
const RATE = 11, TOP = 1.0, STEP = 0.5, UP = new Vector3(0, 1, 0)
const kids = (p: string) => [0, 1, 2].map((a) => p + a)
const NODES = ['', ...kids(''), ...kids('').flatMap(kids), ...kids('').flatMap(kids).flatMap(kids)]
/** Where a node stands: the root is on top, and each level is a wider ring below it. */
function spot(p: string) {
  if (!p) return new Vector3(0, TOP, 0)
  let turn = 0
  ;[...p].forEach((d, i) => { turn += (Number(d) - 1) * (Math.PI * 2) / 3 ** (i + 1) })
  const r = [0, 0.5, 0.88, 1.12][p.length]
  return new Vector3(Math.sin(turn) * r, TOP - STEP * p.length, Math.cos(turn) * r)
}

/** Tree search over 27 answers. A branch gets thicker with every visit; the ball at its end grows too. */
export function createSearchScene(host: HTMLElement, o: OptimOptions<SearchStatus>): OptimControls {
  let still = o.still, playing = !still, mode: SearchMode = 'good', clock = still ? ROUNDS / RATE : 0, told = -1
  const stage = new Stage(host, { fov: 30, distance: 6.2, yaw: -0.25, pitch: 0.24, pitchRange: [-0.1, 1.45], fit: [1.5, 1.5] }), { root } = stage
  const at = new Map(NODES.map((p) => [p, spot(p)]))
  const dots = new Map(NODES.map((p) => { const b = ball(1); b.position.copy(at.get(p)!); root.add(b); return [p, b] }))
  const tube = new CylinderGeometry(1, 1, 1, 10), rods = new Map(NODES.slice(1).map((p) => {
    const a = at.get(p.slice(0, -1))!, b = at.get(p)!, m = new Mesh(tube, new MeshStandardMaterial({ roughness: 0.5 }))
    m.position.copy(a).add(b).multiplyScalar(0.5)
    m.quaternion.copy(new Quaternion().setFromUnitVectors(UP, b.clone().sub(a).normalize()))
    m.scale.y = a.distanceTo(b)
    root.add(m)
    return [p, m]
  }))
  const start = tag('question'), goal = tag('', 'is-focus'), firsts = kids('').map(() => tag(''))
  o.labels.replaceChildren(start, goal, ...firsts)
  const round = () => Math.min(ROUNDS, Math.floor(clock * RATE))
  const report = () => { told = round(); o.onStatus({ mode, round: told, done: told >= ROUNDS }) }

  function place() {
    const c = tint(stage), seen = RUNS[mode].frames[round()], faint = c.muted.clone().lerp(c.bg, 0.55)
    for (const p of NODES) {
      const n = seen.get(p) ?? 0, good = RIGHT.startsWith(p), gone = mode === 'cap' && p.includes('2')
      const col = p === RIGHT ? c.green : !n ? faint : good ? c.green : c.blue, dot = dots.get(p)!
      dot.material.color.copy(col)
      dot.scale.setScalar(p === '' ? 0.09 : p === RIGHT ? 0.06 + 0.07 * Math.sqrt(n / ROUNDS) : 0.026 + 0.1 * Math.sqrt(n / ROUNDS))
      dot.visible = !gone || p === RIGHT
      const rod = rods.get(p)
      if (!rod) continue
      const w = n ? 0.012 + 0.06 * Math.sqrt(n / ROUNDS) : 0.004
      rod.scale.x = rod.scale.z = w
      rod.material.color.copy(n && good ? c.green : col)
      rod.visible = !gone
    }
    const hits = seen.get(RIGHT) ?? 0
    goal.textContent = hits ? `right answer: ${hits}` : 'right answer'
    paint(goal, c.green); paint(start, c.text)
    firsts.forEach((el, a) => { el.textContent = String(seen.get(String(a)) ?? 0); paint(el, a === 1 ? c.green : c.blue); el.style.visibility = mode === 'cap' && a === 2 ? 'hidden' : '' })
  }
  const swing = { t: 0 }
  function update(dt: number) {
    if (playing) {
      clock = Math.min(ROUNDS / RATE + 0.01, clock + dt)
      if (round() !== told) { place(); report() }
      sway(stage, dt, swing, 0.12)
    }
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(start, stage, at.get('')!, 0, -20)
    pin(goal, stage, at.get(RIGHT)!, 0, 22)
    firsts.forEach((el, a) => pin(el, stage, at.get(String(a))!, a === 0 ? -26 : 28, -10))
    return playing || stage.dragging
  }
  function begin(next: SearchMode) { mode = next; clock = still ? ROUNDS / RATE + 0.01 : 0; place(); report(); stage.invalidate() }
  begin((o.first as SearchMode) in RUNS ? (o.first as SearchMode) : 'good')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(next) { begin(next as SearchMode) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
