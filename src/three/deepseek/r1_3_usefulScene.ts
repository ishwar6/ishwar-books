/* The chance that a group of answers has a difference to learn from. Left to right: the chance that one answer is right, 0 to 1.
   Back to front: the size of the group, 2 to 64, each step a doubling. Height: the chance that both kinds are in the group. */
import { MeshStandardMaterial, Vector3 } from 'three'
import { Stage, approach } from '../stage'
import { ball, paint, pin, sway, tag, tint, Trail, type OptimControls, type OptimOptions } from '../optim/kit'
import { SIZES, useful } from './r1_3'
import { Sheet } from './r1_2_sheet'

export interface UsefulStatus { p: number; size: number; done: boolean }
const WIDE = 1.35, DEEP = 0.8, UP = 0.95, FLOOR = -0.5, WAIT = 1.6
const X = (p: number) => (p * 2 - 1) * WIDE, Z = (log: number) => ((log - 1) / 5) * 2 * DEEP - DEEP
const on = (p: number, log: number, up = 0) => new Vector3(X(p), FLOOR + UP * useful(p, 2 ** log) + up, Z(log))
/** More grid lines near the two edges, where the land is steep. */
const spread = (u: number) => (u < 0.5 ? 4 * u ** 3 : 1 - 4 * (1 - u) ** 3)

export function createUsefulScene(host: HTMLElement, o: OptimOptions<UsefulStatus>): OptimControls {
  let still = o.still, playing = !still, p = 0.01, size = still ? 64 : 16, clock = still ? WAIT : 0
  const stage = new Stage(host, { fov: 30, distance: 5.6, yaw: 0.5, pitch: 0.42, pitchRange: [0.02, 1.3], fit: [1.85, 1.1] }), { root } = stage
  const sheet = new Sheet(60, 30), dot = ball(0.075)
  const lines = SIZES.map((n) => new Trail(Array.from({ length: 81 }, (_, i) => on(spread(i / 80), Math.log2(n), 0.01)), 0.01))
  root.add(sheet.mesh, dot, ...lines.map((l) => l.mesh))
  const value = tag('', 'is-focus'), never = tag('never right'), always = tag('always right'), names = SIZES.map((n) => tag(n === 2 ? 'group of 2' : String(n)))
  o.labels.replaceChildren(value, never, always, ...names)
  const pos = { p, log: Math.log2(size) }
  const done = () => clock >= WAIT, report = () => o.onStatus({ p, size, done: done() })
  function colours() {
    const c = tint(stage), low = c.pink.clone().lerp(c.bg, 0.25), high = c.green.clone().lerp(c.bg, 0.2)
    sheet.draw((u, v) => on(spread(u), 1 + v * 5), (_u, _v, y) => low.clone().lerp(high, Math.min(1, (y - FLOOR) / UP)))
    lines.forEach((l, i) => l.mesh.material.color.copy(SIZES[i] === size ? c.text : c.muted))
    ;(dot.material as MeshStandardMaterial).color.copy(c.amber)
    value.textContent = useful(p, size).toFixed(3)
    paint(value, c.amber); paint(never, c.muted); paint(always, c.muted)
    names.forEach((t, i) => paint(t, SIZES[i] === size ? c.text : c.muted))
  }
  function settle() { if (still) { pos.p = p; pos.log = Math.log2(size) } colours(); report(); stage.invalidate() }
  const n = (i: number) => (i ? -16 : -30)
  const swing = { t: 0 }, at = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing && !done()) { clock += dt; if (done()) { size = 64; colours(); report() } }
    if (playing) sway(stage, dt, swing, 0.04)
    const a = approach(dt || 1 / 60, 3), log = Math.log2(size), off = Math.abs(p - pos.p) + Math.abs(log - pos.log)
    if (off > 0.0005) { pos.p += (p - pos.p) * a; pos.log += (log - pos.log) * a; busy = true } else { pos.p = p; pos.log = log }
    dot.position.copy(on(pos.p, pos.log, 0.07))
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(value, stage, dot.position, 0, -26)
    pin(never, stage, at.set(X(0), FLOOR, DEEP), 34, 24)
    pin(always, stage, at.set(X(1), FLOOR, DEEP), 0, 26)
    names.forEach((t, i) => pin(t, stage, at.set(X(0) - 0.08, FLOOR, Z(Math.log2(SIZES[i]))), n(i), 6))
    return busy
  }
  settle()
  stage.start((dt) => update(Math.max(0, dt)), colours)
  return {
    again() { p = 0.01; size = still ? 64 : 16; clock = still ? WAIT : 0; settle() },
    /** `p0.25`: the chance of one answer. `g16`: the size of the group. */
    choose(mode) { if (mode[0] === 'p') p = Number(mode.slice(1)); else size = Number(mode.slice(1)); clock = WAIT; settle() },
    setPlaying(next) { playing = next; still = o.still && !next; stage.invalidate() },
    dispose() { lines.forEach((l) => l.dispose()); stage.dispose(); o.labels.replaceChildren() },
  }
}
