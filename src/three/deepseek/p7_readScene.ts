import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { EXPERTS, PICK, TOKENS, type ReadMode } from './p7'

/** `token`: how many tokens have been written, from 1. */
export interface ReadStatus { mode: ReadMode; token: number; done: boolean }
const SIDE = 16, PITCH = 0.112, STEP = 1.15
const X = (i: number) => ((i % SIDE) - (SIDE - 1) / 2) * PITCH, Y = (i: number) => ((SIDE - 1) / 2 - Math.floor(i / SIDE)) * PITCH - 0.04

/** The 8 experts of each token. They are random here (a fixed seed), because the scene shows how many are read, not which. */
const PICKS: number[][] = []
{
  let seed = 20270101
  const next = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296
  for (let t = 0; t < TOKENS; t++) {
    const set = new Set<number>()
    while (set.size < PICK) set.add(Math.floor(next() * EXPERTS))
    PICKS.push([...set])
  }
}

/** One layer as a wall of 256 experts. Each token lights the blocks it reads: 8 in a mixture of experts, all of them in a dense model. */
export function createReadScene(host: HTMLElement, o: OptimOptions<ReadStatus>): OptimControls {
  let still = o.still, playing = !still, mode: ReadMode = 'moe', token = 1, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.46, pitch: 0.2, pitchRange: [-0.2, 1.1], fit: [1.12, 1.08] }), { root } = stage
  const wall = new Cells(root, EXPERTS, 0.1)
  const count = tag('', 'is-focus')
  o.labels.replaceChildren(count)
  const done = () => token >= TOKENS && clock >= STEP
  const report = () => o.onStatus({ mode, token, done: done() })

  function place() {
    const c = tint(stage), rest = new Color().copy(c.blue).lerp(c.bg, 0.62)
    // between two tokens the wall goes dark for a moment, so each token is seen as its own read
    const on = still || done() || clock / STEP < 0.78, lit = new Set(mode === 'moe' ? PICKS[token - 1] : [])
    for (let i = 0; i < EXPERTS; i++) {
      const hot = on && (mode === 'dense' || lit.has(i))
      wall.set(i, X(i), Y(i), hot ? 0.16 : 0, 0.09, 0.09, hot ? 0.3 : 0.07, hot ? c.amber : rest)
    }
    count.textContent = `token ${token} of ${TOKENS}`
    paint(count, c.amber)
    if (still) wall.jump()
  }
  function begin(next: ReadMode) {
    mode = next
    token = still ? TOKENS : 1
    clock = still ? STEP : 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      const before = done()
      clock += dt
      if (token < TOKENS && clock >= STEP) { token++; clock = 0; report() }
      if (done() !== before) report()
      place()
      sway(stage, dt, swing)
    }
    busy = wall.move(dt || 1 / 60, 9) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(count, stage, new Vector3(0, Y(0) + 0.16, 0), 0, -12)
    return busy
  }
  begin('moe')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(next) { begin(next as ReadMode) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
