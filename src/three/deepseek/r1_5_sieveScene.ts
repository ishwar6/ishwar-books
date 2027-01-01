import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { PROBLEMS, SIEVES, left } from './r1_5'

/** `level`: how many sieves the answers have met. 5 means that the run is over. */
export interface SieveStatus { level: number; done: boolean }
const COLS = PROBLEMS.length, ROWS = PROBLEMS[0].stops.length, LAST = SIEVES.length
const GAP = 0.2, SIZE = 0.13, TOP = 1.15, STEP = 0.4, HOLD = 1.1, WIRE = 0.012
const X = (p: number) => (p - (COLS - 1) / 2) * GAP
const Z = (a: number) => (a - (ROWS - 1) / 2) * GAP
/** Height of sieve number n, 1 to 5. The kept answers land one step below the last one. */
const Y = (n: number) => TOP - n * STEP

/** 80 answers stand in 10 columns, one for each problem, and fall through five sieves. An answer that fails stays on the sieve that caught it. */
export function createSieveScene(host: HTMLElement, o: OptimOptions<SieveStatus>): OptimControls {
  let still = o.still, playing = !still, level = still ? LAST : 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 7.2, yaw: -0.5, pitch: 0.24, pitchRange: [0, 1.2], fit: [2.0, 1.85] }), { root } = stage
  const cubes = new Cells(root, COLS * ROWS, 0.14), wires = new Cells(root, (LAST + 1) * (COLS + ROWS + 2), 0.02)
  const counts = Array.from({ length: LAST + 1 }, () => tag('')), easy = tag('GSM8K'), hard = tag('MATH-500')
  o.labels.replaceChildren(...counts, easy, hard)
  const report = () => o.onStatus({ level, done: level === LAST })

  function place() {
    const c = tint(stage), wire = new Color().copy(c.muted).lerp(c.bg, 0.45), w = COLS * GAP, d = ROWS * GAP
    let k = 0
    for (let n = 1; n <= LAST + 1; n++) {
      const y = Y(n) - SIZE / 2 - WIRE
      const colour = n > LAST ? c.green : n === level ? c.amber : wire
      for (let i = 0; i <= COLS; i++) wires.set(k++, (i - COLS / 2) * GAP, y, 0, WIRE, WIRE, d, colour)
      for (let i = 0; i <= ROWS; i++) wires.set(k++, 0, y, (i - ROWS / 2) * GAP, w, WIRE, WIRE, colour)
    }
    PROBLEMS.forEach((p, i) => p.stops.forEach((stop, a) => {
      // An answer that passes n sieves rests on sieve n + 1, the one that caught it. A kept one lands on the floor.
      const caught = stop < level, at = caught ? stop + 1 : level === LAST ? LAST + 1 : level
      cubes.set(i * ROWS + a, X(i), Y(at), Z(a), SIZE, SIZE, SIZE, caught ? c.pink : level === LAST ? c.green : c.blue)
    }))
    counts.forEach((el, n) => {
      const reached = n < level || (n === LAST && level === LAST), stopped = left(n) - left(n + 1)
      el.textContent = n === LAST ? `${left(LAST)} kept` : `${stopped} stopped`
      el.style.opacity = reached ? '1' : '0'
      paint(el, n === LAST ? c.green : stopped ? c.pink : c.muted)
    })
    paint(easy, c.muted); paint(hard, c.muted)
    if (still) { cubes.jump(); wires.jump() }
    stage.invalidate()
  }
  const swing = { t: 0 }, at = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing && level < LAST) {
      clock += dt
      if (clock >= HOLD) { clock = 0; level++; place(); report() }
    }
    if (playing) sway(stage, dt, swing, 0.05)
    const k = dt || 1 / 60
    busy = cubes.move(k, 6) || busy
    busy = wires.move(k, 9) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    counts.forEach((el, n) => pin(el, stage, at.set(-(COLS / 2) * GAP, Y(n + 1), (ROWS / 2) * GAP), -34, 4))
    pin(easy, stage, at.set(X(2), TOP + 0.16, Z(0)), 0, -8)
    pin(hard, stage, at.set(X(7), TOP + 0.16, Z(0)), 0, -8)
    return busy
  }
  place()
  report()
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { clock = 0; level = still ? LAST : 0; place(); report() },
    /** `0` to `5`: show the answers after that many sieves, and stay there while paused. */
    choose(m) { level = Number(m); clock = 0; place(); report() },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
