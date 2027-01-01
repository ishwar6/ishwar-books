import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { HEADS } from './part1'

/** The first eight words of the sentence, and the shares of layer 5, head 5 of Qwen2.5-0.5B (a later word never changes them). */
export const SIZE = 8, EDGE = 4
const SHARES = HEADS.who.rows.slice(0, SIZE)
/** The blocks that hold at least one allowed pair: [block of questions, block of keys]. The fourth block is only the future. */
const BLOCKS = [[0, 0], [1, 0], [1, 1]]
export type BlockMode = 'table' | 'blocks'
/** `held`: cells in memory now; `got`: how much of its total the row of "it" has collected. */
export interface BlocksStatus { mode: BlockMode; step: number; held: number; most: number; got: number; done: boolean }
const G = 0.25, HIGH = 0.62, FLOOR = -0.42, LEFT = -0.42

/** The same shares in two ways: a whole table that stays in memory, or one block at a time with a running sum for each row. */
export function createBlocksScene(host: HTMLElement, o: OptimOptions<BlocksStatus>): OptimControls {
  let still = o.still, playing = !still, mode: BlockMode = 'table', step = 0, clock = 0, chosen = false
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: -0.46, pitch: 0.66, pitchRange: [0.05, 1.4], fit: [1.72, 1.3] }), { root } = stage
  const cells = new Cells(root, SIZE * SIZE, 0.1), sums = new Cells(root, SIZE, 0.1)
  const now = tag('', 'is-focus'), sum = tag('sum so far', 'is-focus'), it = tag('', 'is-focus')
  o.labels.replaceChildren(now, sum, it)
  const X = (k: number) => LEFT + (k - (SIZE - 1) / 2) * G, Z = (r: number) => (r - (SIZE - 1) / 2) * G, SUM = X(SIZE - 1) + G * 1.9
  const last = () => (mode === 'table' ? 2 : BLOCKS.length + 1)
  /** Share of its total that row r has collected after the blocks that are done. */
  const got = (r: number) => {
    if (mode === 'table') return step >= 2 ? 1 : 0
    return SHARES[r].reduce((a, v, k) => a + (BLOCKS.slice(0, step).some(([q, b]) => Math.floor(r / EDGE) === q && Math.floor(k / EDGE) === b) ? v : 0), 0)
  }
  const report = () => o.onStatus({ mode, step, held: mode === 'table' ? (step ? SIZE * SIZE : 0) : step >= 1 && step <= BLOCKS.length ? EDGE * EDGE : 0, most: mode === 'table' ? SIZE * SIZE : EDGE * EDGE, got: got(SIZE - 1), done: step === last() })

  function place() {
    const c = tint(stage), block = mode === 'blocks' && step >= 1 && step <= BLOCKS.length ? BLOCKS[step - 1] : null
    for (let r = 0; r < SIZE; r++) {
      for (let k = 0; k < SIZE; k++) {
        const i = r * SIZE + k, here = mode === 'table' ? step >= 1 : !!block && Math.floor(r / EDGE) === block[0] && Math.floor(k / EDGE) === block[1]
        const v = here && k <= r ? SHARES[r][k] : 0, h = here ? 0.03 + v * HIGH : 0.012
        cells.set(i, X(k), FLOOR + h / 2, Z(r), G * 0.86, h, G * 0.86, here ? (v > 0.02 ? new Color().copy(mode === 'table' ? c.amber : c.blue).lerp(c.bg, 0.3 * (1 - v)) : new Color().copy(mode === 'table' ? c.amber : c.blue).lerp(c.bg, 0.62)) : new Color().copy(c.muted).lerp(c.bg, 0.84))
      }
      const s = got(r), h = Math.max(0.02, s * HIGH)
      sums.set(r, SUM, FLOOR + h / 2, Z(r), G * 0.86, h, G * 0.86, s ? c.green : new Color().copy(c.green).lerp(c.bg, 0.8))
    }
    now.textContent = mode === 'table' ? (step ? 'whole table in memory' : '') : block ? `block ${step} of ${BLOCKS.length}` : ''
    now.style.opacity = now.textContent ? '1' : '0'
    it.textContent = got(SIZE - 1) ? `\u201cit\u201d ${got(SIZE - 1).toFixed(2)}` : ''
    it.style.opacity = it.textContent ? '1' : '0'
    paint(now, mode === 'table' ? c.amber : c.blue)
    paint(sum, c.green)
    paint(it, c.green)
    if (still) { cells.jump(); sums.jump() }
  }
  function begin(next: BlockMode) {
    mode = next
    step = still ? (next === 'table' ? 2 : BLOCKS.length) : 0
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
      if (step < last()) { if (clock > (step ? 1.9 : 1)) { clock = 0; step++; place(); report() } }
      else if (clock > 3.2) begin(chosen ? mode : mode === 'table' ? 'blocks' : 'table')
      sway(stage, dt, swing)
    }
    for (const x of [cells, sums]) busy = x.move(dt || 1 / 60, 7) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const b = mode === 'blocks' && step >= 1 && step <= BLOCKS.length ? BLOCKS[step - 1] : null
    pin(now, stage, b ? new Vector3(X(b[1] * EDGE + 1.5), FLOOR, Z(b[0] * EDGE + 3.6)) : new Vector3(X(3.5), FLOOR, Z(7.6)), 0, 20)
    pin(sum, stage, new Vector3(SUM, FLOOR + HIGH, Z(0)), 0, -20)
    pin(it, stage, new Vector3(SUM, FLOOR + 0.05, Z(7.7)), 0, 20)
    return busy
  }
  begin('table')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(next) { chosen = true; begin(next as BlockMode) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && step >= BLOCKS.length) begin(mode); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
