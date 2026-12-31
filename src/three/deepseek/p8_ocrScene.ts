import { Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { MODES, TEXT_TOKENS, type Mode } from './p8'

/** `step` 0: the page as patches. 1: every 16 patches are one token. 2: the tokens beside the same page as text, to scale. */
export interface OcrStatus { mode: Mode; step: number; done: boolean }
const PAGE = 1.15, LOW = -0.5, HIGH = 0.12, LEFT = -0.82, RIGHT = 0.82, WAIT = 1.5
/** one token, as text or as vision, has this side in the comparison: 995 text tokens fill a square of 32 in a row */
const UNIT = PAGE / 32

/** A page goes in as patches, 16 patches become one vision token, and the tokens are set beside the page's text tokens. */
export function createOcrScene(host: HTMLElement, o: OptimOptions<OcrStatus>): OptimControls {
  let still = o.still, playing = !still, mode: Mode = 'small', clock = 0, last = -1
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: -0.3, pitch: 0.62, pitchRange: [0.15, 1.3], fit: [1.72, 1.0] }), { root } = stage
  const patches = new Cells(root, 6400, 0.02), tokens = new Cells(root, 400, 0.05), text = new Cells(root, TEXT_TOKENS, 0.05)
  const page = tag('', 'is-focus'), vision = tag('', 'is-focus'), words = tag(`${TEXT_TOKENS} text tokens`, 'is-focus')
  o.labels.replaceChildren(page, vision, words)
  const step = () => (still ? 2 : Math.min(2, Math.floor(clock / WAIT)))
  const report = () => { if (step() !== last) { last = step(); o.onStatus({ mode, step: last, done: last === 2 }) } }

  function place() {
    const c = tint(stage), m = MODES[mode], n = m.side / 16, k = n / 4, s = step(), a = PAGE / n
    for (let i = 0; i < 6400; i++) {
      const x = i % n, z = Math.floor(i / n)
      if (i < n * n) patches.set(i, LEFT + (x - (n - 1) / 2) * a, LOW, (z - (n - 1) / 2) * a, a * 0.8, 0.012, a * 0.8, c.muted); else patches.hide(i)
    }
    for (let i = 0; i < 400; i++) {
      const x = i % k, z = Math.floor(i / k), b = PAGE / k
      if (i >= k * k) tokens.hide(i)
      else if (s < 1) tokens.set(i, LEFT + (x - (k - 1) / 2) * b, LOW, (z - (k - 1) / 2) * b, b * 0.86, 0.001, b * 0.86, c.green)
      else if (s < 2) tokens.set(i, LEFT + (x - (k - 1) / 2) * b, HIGH, (z - (k - 1) / 2) * b, b * 0.86, 0.03, b * 0.86, c.green)
      else tokens.set(i, RIGHT + (x - 15.5) * UNIT, LOW + 0.07, (15.5 - z) * UNIT, UNIT * 0.86, 0.05, UNIT * 0.86, c.green)   // on a corner of the text, to scale
    }
    for (let i = 0; i < TEXT_TOKENS; i++) {
      const x = i % 32, z = Math.floor(i / 32)
      text.set(i, RIGHT + (x - 15.5) * UNIT, LOW, (z - 15.5) * UNIT, UNIT * 0.86, 0.03, UNIT * 0.86, c.blue)
    }
    page.textContent = `${m.side} px page, ${m.patches.toLocaleString('en-US')} patches`
    vision.textContent = `${m.tokens} vision tokens`
    paint(page, c.text)
    paint(vision, c.green)
    paint(words, c.blue)
    vision.style.opacity = s >= 1 ? '1' : '0'
    if (still) for (const cells of [patches, tokens, text]) cells.jump()
  }
  function begin(next: Mode) {
    mode = next
    clock = 0
    last = -1
    for (let i = 0; i < 400; i++) tokens.hide(i)
    tokens.jump()
    place()
    patches.jump()
    text.jump()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      const before = step()
      if (before < 2) clock += dt
      if (step() !== before) { place(); report() }
      sway(stage, dt, swing)
    }
    busy = tokens.move(dt || 1 / 60, 5) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(page, stage, new Vector3(LEFT, LOW, PAGE / 2), 0, 22)
    pin(words, stage, new Vector3(RIGHT + PAGE / 4, LOW, -PAGE / 2), 0, -18)
    pin(vision, stage, step() < 2 ? new Vector3(LEFT, HIGH, -PAGE / 2) : new Vector3(RIGHT - PAGE / 2, LOW + 0.07, PAGE / 2), 0, step() < 2 ? -20 : 44)
    return busy
  }
  begin('small')
  stage.start((dt) => update(Math.max(0, dt)), () => { place(); patches.jump(); text.jump() })
  return {
    again() { begin(mode) },
    choose(next) { begin(next as Mode) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
