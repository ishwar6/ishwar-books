import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { SKY, usersOf, type Design } from './part4'

/** `lit`: how many towers of this design are lit so far, from the highest down. */
export interface SkylineStatus { design: Design; lit: number; done: boolean }
const HIGH = 1.75, TOP = SKY[0].bytes, FLOOR = -0.86, STEP = 0.4, LINE = 0.42
/** Streets from the back to the front: full attention, windows, notes and sparse reading, then the hybrids in two lines. */
const hybrids = SKY.filter((m) => m.uses[0] === 'hybrids')
const STREETS = [usersOf('full'), usersOf('windows'), SKY.filter((m) => m.uses[0] === 'sparse' || m.uses[0] === 'notes'), hybrids.slice(0, 6), hybrids.slice(6)]
const WHERE = SKY.map((m) => { const z = STREETS.findIndex((s) => s.includes(m)); return { z, x: STREETS[z].indexOf(m) } })
const COLS = Math.max(...STREETS.map((s) => s.length))
const X = (i: number) => (WHERE[i].x - (COLS - 1) / 2) * STEP, Z = (i: number) => (WHERE[i].z - (STREETS.length - 1) / 2) * LINE, H = (i: number) => (SKY[i].bytes / TOP) * HIGH

/** Thirty towers, one for each model. The height is the memory that one more token takes. A mode lights the models of one design. */
export function createSkylineScene(host: HTMLElement, o: OptimOptions<SkylineStatus>): OptimControls {
  let still = o.still, playing = !still, design: Design = 'full', lit = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5.6, yaw: -0.42, pitch: 0.42, pitchRange: [0.05, 1.3], fit: [1.95, 1.34] }), { root } = stage
  const towers = new Cells(root, SKY.length, 0.05), floor = new Cells(root, 1, 0.02), plates = new Cells(root, SKY.length, 0.05)
  const high = tag('', 'is-focus'), low = tag('', 'is-focus')
  o.labels.replaceChildren(high, low)
  let mine = usersOf(design).map((m) => SKY.indexOf(m))
  const report = () => o.onStatus({ design, lit, done: lit >= mine.length })

  function place() {
    const c = tint(stage), off = new Color().copy(c.muted).lerp(c.bg, 0.55), pad = new Color().copy(c.muted).lerp(c.bg, 0.84)
    floor.set(0, 0, FLOOR - 0.035, 0, COLS * STEP + 0.12, 0.03, STREETS.length * LINE + 0.1, pad)
    SKY.forEach((_, i) => {
      const on = mine.indexOf(i) >= 0 && mine.indexOf(i) < lit
      towers.set(i, X(i), FLOOR + H(i) / 2, Z(i), 0.25, H(i), 0.25, on ? c.amber : off)
      // a plate under each tower, so that the lowest ones can be found as well
      plates.set(i, X(i), FLOOR - 0.012, Z(i), 0.33, 0.02, 0.33, on ? c.amber : new Color().copy(off).lerp(c.bg, 0.5))
    })
    const first = mine[0], last = mine[mine.length - 1]
    high.textContent = SKY[first].name
    low.textContent = SKY[last].name
    high.style.opacity = lit ? '1' : '0'
    low.style.opacity = lit >= mine.length ? '1' : '0'
    paint(high, c.amber)
    paint(low, c.amber)
    if (still) for (const cells of [towers, floor, plates]) cells.jump()
  }
  function begin(next: Design) {
    design = next
    mine = usersOf(design).map((m) => SKY.indexOf(m))
    lit = still ? mine.length : 0
    clock = 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      clock += dt
      if (lit < mine.length && clock > (lit ? 0.4 : 0.7)) { clock = 0; lit++; place(); report() }
      sway(stage, dt, swing, 0.08)
    }
    const k = dt || 1 / 60
    for (const cells of [towers, floor, plates]) busy = cells.move(k, 9) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const a = mine[0], b = mine[mine.length - 1]
    pin(high, stage, new Vector3(X(a), FLOOR + H(a), Z(a)), 0, -18)
    const foot = new Vector3(X(b), FLOOR, Z(b) + 0.2), p = pin(low, stage, foot, 0, 18), over = p.x + p.half - (stage.width - 62)
    if (p.y > stage.height - 72 && over > 0) pin(low, stage, foot, p.x - over - stage.toScreen(foot.clone().applyMatrix4(root.matrixWorld)).x, 18)   // not below the play button
    return busy
  }
  begin('full')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(design) },
    choose(m) { begin(m as Design) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
