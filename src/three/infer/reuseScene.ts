import { Color, Vector3 } from 'three'
import { Stage, ease } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from './cells'
import { STEP_MS } from './numbers'

export interface ReuseStatus { n: number; step: number; done: boolean }
export const TRIPS = 3
const MAX = 16, SLOW = 300, GAP = 0.27, HOME = -1.28, TOP = 0.86, LOW = -0.6
const rnd = (i: number) => { const v = Math.sin(i * 127.1) * 43758.5; return v - Math.floor(v) }

/** The 3 x 3 matrix of the article. Depth is the tokens of one step: every weight is one bar that reaches all of them. */
export function createReuseScene(host: HTMLElement, o: OptimOptions<ReuseStatus>): OptimControls {
  let still = o.still, playing = !still, n = 1, step = 0, clock = 0, rest = 0, chosen = false
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.55, pitch: 0.34, pitchRange: [-0.1, 1.2], fit: [1.95, 1.15] }), { root } = stage
  const memory = new Cells(root, 9), weights = new Cells(root, 9, 0.1), tokens = new Cells(root, 3 * MAX), out = new Cells(root, 3 * MAX * TRIPS)
  const names = [tag('Memory', 'is-focus'), tag('9 weights', 'is-focus'), tag('1 token', 'is-focus'), tag('Results', 'is-focus')]
  o.labels.replaceChildren(...names)
  let c = tint(stage)
  const deep = () => (n === 16 ? 0.1 : 0.2), z = (t: number) => (t - (n - 1) / 2) * deep(), rowY = (i: number) => (1 - i) * GAP - 0.06, colX = (j: number) => -0.14 + (j - 1) * GAP
  const report = () => o.onStatus({ n, step, done: step >= TRIPS })
  const glow = new Color()

  /** `u` runs from 0 to 1 in each step: the weights arrive, stretch over all tokens, and the tokens pass the three rows. */
  function draw(u: number) {
    const trip = ease(Math.min(1, u / 0.38)), wide = ease(Math.min(1, Math.max(0, (u - 0.38) / 0.12))), fall = Math.min(1, Math.max(0, (u - 0.52) / 0.4)), gone = u > 0.94 && step < TRIPS - 1 ? 1 - (u - 0.94) / 0.06 : 1
    const y = TOP + (LOW - TOP) * fall, size = deep() * 0.74
    for (let w = 0; w < 9; w++) {
      const i = Math.floor(w / 3), j = w % 3, near = fall > 0 && fall < 1 ? Math.max(0, 1 - Math.abs(y - rowY(i)) / 0.15) : 0
      weights.set(w, HOME + (colX(j) - HOME) * trip, rowY(i) + Math.sin(trip * Math.PI) * 0.12, 0, 0.17 * gone, 0.17 * gone, (0.17 + ((n - 1) * deep()) * wide) * gone, near > 0.2 ? c.amber : c.blue)
    }
    for (let t = 0; t < MAX; t++) for (let j = 0; j < 3; j++) {
      const k = t * 3 + j
      if (t >= n || fall >= 1) { tokens.set(k, 0, 0, 0, 0, 0, 0, c.amber); continue }
      tokens.set(k, colX(j), y, z(t), 0.1, 0.1, size, c.amber)
    }
    for (let s = 0; s < TRIPS; s++) for (let t = 0; t < MAX; t++) for (let i = 0; i < 3; i++) {
      const k = (s * MAX + t) * 3 + i, ready = s < step || (s === step && fall > 0 && y < rowY(i))
      if (t >= n || !ready) { out.hide(k); continue }
      out.set(k, 0.62 + s * 0.3, rowY(i), z(t), 0.17, 0.17, size, glow.copy(c.green).lerp(c.bg, 0.05 + 0.28 * rnd(k)))
    }
    weights.jump()
    tokens.jump()
  }
  function paintAll() {
    c = tint(stage)
    for (let w = 0; w < 9; w++) memory.set(w, HOME + ((w % 3) - 1) * 0.2, rowY(Math.floor(w / 3)), 0, 0.17, 0.17, 0.17, new Color().copy(c.blue).lerp(c.bg, 0.55))
    memory.jump()
    names.forEach((el, i) => paint(el, [c.blue, c.blue, c.amber, c.green][i]))
    draw(still ? 0.5 : 0)
    if (still) out.jump()
  }
  function begin(next = n) {
    n = next
    step = still ? TRIPS : 0
    clock = rest = 0
    names[2].textContent = n === 1 ? '1 token' : `${n} tokens`
    draw(still ? 0.5 : 0)
    if (still) out.jump()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    const real = STEP_MS[n] / 1000 * SLOW
    if (playing) {
      if (step < TRIPS) {
        clock += dt
        if (clock >= real) { clock -= real; step++; report() }
      } else if ((rest += dt) > 3) { if (chosen) begin(); else begin(n === 1 ? 4 : n === 4 ? 16 : 1) }
      sway(stage, dt, swing)
    }
    draw(step >= TRIPS ? 0.5 : still ? 0.5 : clock / real)
    busy = out.move(dt || 1 / 60, 16) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(names[0], stage, new Vector3(HOME, rowY(2) - 0.12, 0), 0, 22)
    pin(names[1], stage, new Vector3(colX(1), rowY(2) - 0.12, ((n - 1) * deep()) / 2), 0, 24)
    pin(names[2], stage, new Vector3(colX(1), TOP + 0.06, 0), 0, -20)
    pin(names[3], stage, new Vector3(0.92, rowY(0) + 0.1, 0), 0, -24)
    return busy
  }
  paintAll()
  begin(still ? 16 : 1)
  stage.start((dt) => update(Math.max(0, dt)), paintAll)
  return {
    again() { begin() },
    choose(mode) { chosen = true; begin(Number(mode)) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && step >= TRIPS) begin(); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
