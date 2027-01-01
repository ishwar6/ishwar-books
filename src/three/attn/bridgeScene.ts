import { Color, Group, MeshStandardMaterial, Vector3 } from 'three'
import { ease, Stage } from '../stage'
import { ball, paint, pin, sway, tag, tint, Trail, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { CROSS, ENGLISH, GERMAN } from './part1'
import { along, hop } from './hop'

export type BridgeMode = 'all' | 'sie' | 'müde'
/** `at`: the German word that is being written. */
export interface BridgeStatus { mode: BridgeMode; at: number; done: boolean }
const E = ENGLISH.length, G = GERMAN.length, LONG = 2.2, MID = 0, HIGH = 0.42, SEEN = 0.1, STAY = 0.2, FLOOR = -0.12
const ZE = (i: number) => (i / (E - 1) - 0.5) * LONG + MID, ZG = (i: number) => (i / (G - 1) - 0.5) * LONG + MID

/** English stands on one bank, German on the other. Each German word reaches back over the gap, and the height of a tower is the share of an English word. */
export function createBridgeScene(host: HTMLElement, o: OptimOptions<BridgeStatus>): OptimControls {
  let still = o.still, playing = !still, mode: BridgeMode = 'all', at = 0, clock = 0
  const stage = new Stage(host, { fov: 18, distance: 7.2, yaw: -0.05, pitch: 0.9, pitchRange: [0.1, 1.45], fit: [1.0, 1.21] }), { root } = stage
  const english = new Cells(root, E, 0.1), german = new Cells(root, G, 0.1), arcs = new Group(), bring = ball(0.045)
  root.add(arcs, bring)
  const bows = CROSS.flatMap((row, g) => row.flatMap((share, e) => {
    if (share < SEEN) return []
    const path = hop(new Vector3(0.9, 0, ZG(g)), new Vector3(-0.88, 0, ZE(e)), 0.24 + share * 0.34), trail = new Trail(path, 0.006 + share * 0.024)
    arcs.add(trail.mesh)
    return [{ g, e, share, path, trail }]
  }))
  const en = ENGLISH.map((t) => tag(t)), de = GERMAN.map((t) => tag(t)), now = tag('', 'is-focus'), to = tag('', 'is-focus'), heads = [tag('English', 'is-focus'), tag('German', 'is-focus')]
  o.labels.replaceChildren(...en, ...de, ...heads, now, to)
  for (const el of [now, to]) el.style.transition = 'none'   // they jump to the next word, they do not fade there
  const pace = () => (mode === 'all' ? 1 : 2.2), last = () => at >= G - 1 || mode !== 'all', done = () => last() && clock >= 1.3 * pace()
  const best = (g: number) => CROSS[g].indexOf(Math.max(...CROSS[g]))
  const rest = () => mode === 'all' && done()   // the whole sentence is written: show who looked at whom
  const report = () => o.onStatus({ mode, at, done: done() })
  /** Half the width of the gap: a wide picture gets a wide river. */
  const half = () => Math.min(0.92, Math.max(0.48, (stage.width / stage.height) * 0.62))
  /** On a phone the German bank stands closer, so its last words stay clear of the pause button. */
  const bank = () => half() - (stage.width < 420 ? 0.2 : 0)
  const spot = new Vector3()

  function place() {
    const c = tint(stage), t = clock / pace(), w = half(), r = bank(), wide = (w + r) / 1.8, mid = (r - w) / 2, all = rest(), dark = (k: Color, much: number) => new Color().copy(k).lerp(c.bg, much), top = best(at)
    for (let e = 0; e < E; e++) {
      const share = all || t < 0.3 ? 0 : CROSS[at][e], h = 0.05 + share * HIGH
      english.set(e, -w, FLOOR + h / 2, ZE(e), 0.16, h, 0.16, share >= SEEN ? (e === E - 1 ? c.muted : e === top ? c.green : dark(c.green, 0.4)) : dark(c.blue, 0.45))
      en[e].style.opacity = !all && e === top && t >= 0.3 ? '0' : '1'
      en[e].style.color = `#${(all || share >= SEEN ? c.text : c.muted).getHexString()}`
    }
    for (let g = 0; g < G; g++) {
      const here = g <= at || mode !== 'all', me = g === at && !all
      german.set(g, r, FLOOR + 0.025, ZG(g), 0.16, 0.05, 0.16, me ? c.amber : dark(here ? c.amber : c.muted, here ? 0.5 : 0.75))
      de[g].style.opacity = here && !me ? (mode === 'all' ? '1' : '0.55') : '0'
      de[g].style.color = `#${(all ? c.text : c.muted).getHexString()}`
    }
    for (const b of bows) {
      const grow = b.g === at && !all ? ease(t / 0.4) : mode === 'all' && b.g < at + (all ? 1 : 0) && b.share >= STAY ? 1 : 0
      b.trail.show(grow * (b.path.length - 1))
      b.trail.mesh.visible = grow > 0
      const end = b.e === E - 1
      b.trail.mesh.material.color.copy(b.g === at && !all ? (end ? c.muted : c.amber) : all ? (end ? dark(c.muted, c.light ? 0.7 : 0.88) : dark(c.amber, 0.1)) : dark(c.amber, c.light ? 0.78 : 0.93))
    }
    const way = bows.find((b) => b.g === at && b.e === top)!, back = (t - 0.5) / 0.55
    bring.visible = !all && back > 0 && back < 1
    along(way.path, 1 - ease(back), spot)
    bring.position.set(spot.x * wide + mid, spot.y + FLOOR + 0.05, spot.z)
    ;(bring.material as MeshStandardMaterial).color.copy(c.violet)
    arcs.scale.x = wide
    arcs.position.x = mid
    arcs.position.y = FLOOR + 0.05
    now.textContent = GERMAN[at]
    to.textContent = `${ENGLISH[top]} ${Math.round(CROSS[at][top] * 100)}%`
    now.style.opacity = all ? '0' : '1'
    to.style.opacity = !all && t >= 0.3 ? '1' : '0'
    paint(now, c.amber); paint(to, top === E - 1 ? c.muted : c.green); paint(heads[0], c.blue); paint(heads[1], c.amber)
    if (still) { english.jump(); german.jump() }
  }
  function begin(next: BridgeMode) {
    mode = next
    at = mode === 'all' ? (still ? G - 1 : 0) : GERMAN.indexOf(mode)
    clock = still ? 99 : 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }, v = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      const was = done()
      clock += dt
      if (!last() && clock >= 1.15) { at++; clock = 0; report() }
      if (done() !== was) report()
      sway(stage, dt, swing, 0.025)
    }
    place()
    busy = english.move(dt || 1 / 60, 9) || busy
    busy = german.move(dt || 1 / 60, 9) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const w = half(), r = bank(), side = (el: HTMLElement, x: number, z: number, h = 0) => pin(el, stage, v.set(x, FLOOR + h, z), Math.sign(x) * (el.offsetWidth / 2 + 16), 0)
    en.forEach((el, e) => side(el, -w, ZE(e)))
    de.forEach((el, g) => side(el, r, ZG(g)))
    side(now, r, ZG(at))
    side(to, -w, ZE(best(at)))
    heads.forEach((el, k) => pin(el, stage, v.set(k ? r : -w, FLOOR, MID - LONG / 2), k ? 6 : -6, -34))
    return busy
  }
  begin('all')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(next) { begin(next as BridgeMode) },
    setPlaying(on) { const rested = still || done(); playing = on; still = o.still && !on; if (on && rested) begin(mode); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
