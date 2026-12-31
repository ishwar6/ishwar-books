import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from './cells'
import { GPUS, allReduce, follow, type Shape } from './part7'

export interface RingStatus { shape: Shape; step: number; steps: number; add: boolean; done: boolean; piece: number; sum: string }
const PLACE = [[-0.86, -0.66], [0.86, -0.66], [0.86, 0.66], [-0.86, 0.66]], GAP = 0.24, WIDE = 0.17, TALL = 0.72 / 40
const TRAVEL = 1.15, HOLD = 0.55, MOST = 12, LINKS = 6
const PAIRS = [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3]]

/** Four GPUs with four bars each. A bar is one piece of the vector, and its height is the number it holds. One piece is followed, the others are pale. */
export function createRingScene(host: HTMLElement, o: OptimOptions<RingStatus>): OptimControls {
  let still = o.still, playing = !still, shape: Shape = 'ring', piece = 0, at = 0, clock = 0, rest = 0, chosen = false
  const stage = new Stage(host, { fov: 30, distance: 5.6, yaw: -0.24, pitch: 0.62, pitchRange: [0.1, 1.3], fit: [1.72, 1.22] }), { root } = stage
  const plates = new Cells(root, GPUS, 0.06), bars = new Cells(root, GPUS * GPUS, 0.08), movers = new Cells(root, MOST, 0.12), dots = new Cells(root, LINKS * 14, 0.3)
  const names = Array.from({ length: GPUS }, () => tag('', 'is-focus'))
  o.labels.replaceChildren(...names)
  let c = tint(stage), rounds = allReduce(shape)
  const last = () => rounds.length - 1, done = () => at >= last()
  const X = (g: number, p: number) => PLACE[g][0] + (p - (GPUS - 1) / 2) * GAP, Z = (g: number) => PLACE[g][1]
  const report = () => o.onStatus({ shape, step: at, steps: last(), add: rounds[Math.min(last(), at + 1)].add, done: done(), piece, sum: follow(shape, piece, at) })
  function place() {
    c = tint(stage)
    const { held, ready } = rounds[at], col = new Color()
    for (let g = 0; g < GPUS; g++) {
      plates.set(g, PLACE[g][0], -0.03, Z(g), GAP * 4 + 0.1, 0.05, 0.36, col.copy(c.muted).lerp(c.bg, 0.45))
      for (let p = 0; p < GPUS; p++) {
        const h = Math.max(0.03, held[g][p] * TALL)
        bars.set(g * GPUS + p, X(g, p), h / 2, Z(g), WIDE, h, WIDE, col.copy(ready[g][p] ? c.green : c.blue).lerp(c.bg, p === piece ? 0 : 0.68))
      }
      names[g].textContent = `GPU ${g}: ${held[g].join(' ')}`
      paint(names[g], ready[g].every(Boolean) ? c.green : c.text)
    }
    PAIRS.forEach(([a, b], i) => {
      for (let k = 0; k < 14; k++) {
        const t = (k + 0.5) / 14
        if (shape === 'ring' && i > 3) { dots.hide(i * 14 + k); continue }
        dots.set(i * 14 + k, PLACE[a][0] + (PLACE[b][0] - PLACE[a][0]) * t, -0.05, Z(a) + (Z(b) - Z(a)) * t, 0.025, 0.012, 0.025, col.copy(c.muted).lerp(c.bg, 0.2))
      }
    })
    if (still) { plates.jump(); bars.jump(); dots.jump() }
  }
  const shade = new Color()
  function fly(t: number) {
    const next = done() || t < 0 ? null : rounds[at + 1], e = t * t * (3 - 2 * t)
    for (let i = 0; i < MOST; i++) {
      const m = next?.moves[i]
      if (!m) { movers.hide(i); continue }
      const h = Math.max(0.03, rounds[at].held[m.from][m.piece] * TALL)
      const thin = m.piece === piece ? 0.86 : 0.3
      movers.set(i, X(m.from, m.piece) + (X(m.to, m.piece) - X(m.from, m.piece)) * e, h / 2 + 0.1 + Math.sin(Math.PI * e) * 0.3, Z(m.from) + (Z(m.to) - Z(m.from)) * e, WIDE * thin, h, WIDE * thin, shade.copy(next!.add ? c.amber : c.green).lerp(c.bg, m.piece === piece ? 0 : 0.6))
    }
    movers.jump()
  }
  function begin(next = shape) {
    shape = next
    rounds = allReduce(shape)
    at = still ? last() : 0
    clock = rest = 0
    place()
    fly(-1)
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      if (!done()) {
        clock += dt
        if (clock >= HOLD + TRAVEL) { clock = 0; at++; place(); report() }
      } else if ((rest += dt) > 3) begin(chosen ? shape : shape === 'ring' ? 'two' : 'ring')
      sway(stage, dt, swing)
    }
    fly(clock > HOLD ? (clock - HOLD) / TRAVEL : -1)
    const k = dt || 1 / 60
    busy = plates.move(k) || busy
    busy = bars.move(k, 14) || busy
    busy = dots.move(k) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    names.forEach((el, g) => pin(el, stage, new Vector3(PLACE[g][0], g < 2 ? 0.98 : 0, Z(g) + (g < 2 ? 0 : 0.22)), 0, g < 2 ? 0 : 20))
    return busy
  }
  begin()
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin() },
    choose(mode) { chosen = true; if (mode.startsWith('n')) piece = +mode[1]; begin(mode.startsWith('n') ? shape : (mode as Shape)) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && done()) begin(); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
