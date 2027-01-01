import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { asked, NOTES, type Way } from './part2'

/** `uses`: how often the matrix was used. `built`: keys that were built. `scored`: notes that have a score. */
export interface AbsorbStatus { way: Way; uses: number; built: number; scored: number; query: [number, number]; done: boolean }
const FLOOR = -0.58, X = (i: number) => (i - (NOTES - 1) / 2) * 0.46 + 0.22, HOME = X(0) - 0.62, HIGH = 0.5, UNIT = 0.11
const VISIT = 0.5, CHANGE = 1.1, SWEEP = 0.24, TURN = 0.62

/** One query and eight closed notes. Open every note with the matrix, or change the query once. */
export function createAbsorbScene(host: HTMLElement, o: OptimOptions<AbsorbStatus>): OptimControls {
  let still = o.still, playing = !still, way: Way = 'open', clock = 0, told = ''
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.34, pitch: 0.24, pitchRange: [-0.1, 1.2], fit: [2.16, 1.02] }), { root } = stage
  const notes = new Cells(root, NOTES, 0.1), keys = new Cells(root, NOTES, 0.1), scores = new Cells(root, NOTES, 0.4), query = new Cells(root, 2, 0.12), matrix = new Cells(root, 1, 0.06)
  const qTag = tag('query', 'is-focus'), mTag = tag('matrix', 'is-focus'), nTag = tag('stored notes', 'is-focus'), kTag = tag('rebuilt keys', 'is-focus')
  o.labels.replaceChildren(qTag, mTag, nTag, kTag)
  const first = () => (way === 'open' ? NOTES * VISIT : way === 'absorb' ? CHANGE : 0)
  const total = () => first() + NOTES * (way === 'turn' ? TURN : SWEEP) + 0.3
  function now(): AbsorbStatus & { at: number } {
    const t = clock - first(), each = way === 'turn' ? TURN : SWEEP
    const at = t < 0 ? -1 : Math.min(NOTES - 1, Math.floor(t / each)), scored = t < 0 ? 0 : Math.min(NOTES, Math.floor(t / each + 0.35))
    const built = way === 'open' ? Math.min(NOTES, Math.floor(clock / VISIT + 0.4)) : 0
    const uses = way === 'open' ? built : way === 'absorb' ? Number(clock > CHANGE * 0.6) : at + 1
    const q: [number, number] = way === 'open' || !uses ? [1, 2] : way === 'absorb' ? asked(0) : asked(at)
    return { way, uses, built, scored, query: q, done: clock >= total(), at }
  }
  const report = () => {
    const { at: _, ...s } = now(), key = JSON.stringify(s)
    if (key !== told) { told = key; o.onStatus(s) }
  }

  function place() {
    const c = tint(stage), s = now(), x = s.at < 0 ? HOME : X(s.at), changed = way !== 'open' && s.uses > 0
    for (let i = 0; i < NOTES; i++) {
      notes.set(i, X(i), FLOOR, 0, 0.34, 0.1, 0.34, c.green)
      i < s.built ? keys.set(i, X(i), FLOOR + 0.27, 0, 0.26, 0.4, 0.26, c.blue) : keys.hide(i)
      const top = FLOOR + (way === 'open' ? 0.56 : 0.15)
      i < s.scored ? scores.set(i, X(i), top, 0, 0.12, 0.12, 0.12, c.amber) : scores.hide(i)
    }
    s.query.forEach((v, k) => query.set(k, x + (k ? 0.08 : -0.08), HIGH + (v * UNIT) / 2, 0, 0.14, Math.max(0.03, Math.abs(v) * UNIT), 0.2, changed ? c.pink : c.amber))
    if (way === 'open' && clock < first()) { const i = Math.min(NOTES - 1, Math.floor(clock / VISIT)); matrix.set(0, X(i), FLOOR + 0.66, 0, 0.36, 0.06, 0.36, c.violet) }
    else if (way === 'absorb' && clock < first()) matrix.set(0, HOME, HIGH + (clock < CHANGE * 0.5 ? 0.62 : 0.42), 0, 0.42, 0.06, 0.36, c.violet)
    else if (way === 'turn' && !s.done) matrix.set(0, x, HIGH + 0.46, 0, 0.42, 0.06, 0.36, c.violet)
    else matrix.hide(0)
    qTag.textContent = changed ? `query [${s.query.join(', ')}]`.replaceAll('-', '\u2212') : 'query [1, 2]'
    paint(qTag, changed ? c.pink : c.amber)
    paint(mTag, c.violet)
    paint(nTag, c.green)
    paint(kTag, c.blue)
    mTag.style.opacity = (way === 'turn' ? !s.done : clock < first()) ? '1' : '0'
    kTag.style.opacity = way === 'open' && s.at >= 0 ? '1' : '0'
    if (still) for (const cells of [notes, keys, scores, query, matrix]) cells.jump()
  }
  function begin(next: Way) {
    way = next
    clock = still ? total() : 0
    told = ''
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }, v = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      clock = Math.min(total(), clock + dt)
      report()
      place()
      sway(stage, dt, swing)
    }
    const k = dt || 1 / 60
    for (const [cells, speed] of [[notes, 9], [keys, 9], [scores, 12], [query, 13], [matrix, 11]] as [Cells, number][]) busy = cells.move(k, speed) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const s = now(), x = s.at < 0 ? HOME : X(s.at)
    pin(qTag, stage, v.set(x, way === 'open' ? HIGH + 0.24 : HIGH - (way === 'turn' ? 0.3 : 0.02), 0.12).clone(), 0, way === 'open' ? -16 : 16)
    pin(mTag, stage, v.set(way === 'open' ? X(Math.min(NOTES - 1, Math.floor(clock / VISIT))) : x, way === 'open' ? FLOOR + 0.7 : HIGH + 0.6, 0).clone(), 0, -14)
    pin(nTag, stage, v.set(X(1.2), FLOOR - 0.06, 0.2).clone(), 0, 18)
    pin(kTag, stage, v.set(X(0), FLOOR + 0.3, 0).clone(), -64, 0)
    return busy
  }
  begin('open')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(way) },
    choose(mode) { begin(mode as Way) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
