import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from './cells'
import { KV_HEADS, LAYERS, TOKENS, type Cutting } from './part3'

export interface BlockStatus { cut: Cutting; tokens: number; end: boolean }
const NEXT: Record<Cutting, Cutting> = { whole: 'layers', layers: 'gpus', gpus: 'whole' }
const WIDE = 0.13, HIGH = 0.045, FLOOR = -0.36
const DEEP: Record<Cutting, number> = { whole: 0.036, layers: 0.082, gpus: 0.05 }   // distance from layer to layer

/** One block of the KV cache. Left to right: heads. Bottom to top: tokens. Front to back: layers. */
export function createBlockScene(host: HTMLElement, o: OptimOptions<BlockStatus>): OptimControls {
  let still = o.still, playing = !still, cut: Cutting = 'whole', tokens = 0, clock = 0, rest = 0, chosen = false
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: 0.62, pitch: 0.42, pitchRange: [0.05, 1.3], fit: [1.75, 1.2] }), { root } = stage
  const parts = new Cells(root, LAYERS * KV_HEADS, 0.06), plates = new Cells(root, 2, 0.04)
  const names = [tag('', 'is-focus'), tag('', 'is-focus'), tag('8 KV heads'), tag('16 tokens'), tag('32 layers')]
  o.labels.replaceChildren(...names)
  const end = () => tokens >= TOKENS
  const report = () => o.onStatus({ cut, tokens, end: end() })
  const X = (h: number) => (h - (KV_HEADS - 1) / 2) * WIDE + (cut === 'gpus' ? (h < KV_HEADS / 2 ? -0.42 : 0.42) : 0)
  const Z = (l: number) => (l - (LAYERS - 1) / 2) * DEEP[cut]
  function place() {
    const c = tint(stage), col = new Color(), tall = Math.max(0.01, tokens * HIGH), deep = LAYERS * DEEP[cut] + 0.1
    for (let l = 0; l < LAYERS; l++) for (let h = 0; h < KV_HEADS; h++) {
      const two = cut === 'gpus' && h >= KV_HEADS / 2
      parts.set(l * KV_HEADS + h, X(h), FLOOR + tall / 2, Z(l), WIDE * 0.9, tall, DEEP[cut] * (cut === 'whole' ? 1 : 0.55), col.copy(two ? c.amber : c.blue).lerp(h % 2 ? c.text : c.bg, 0.16))
    }
    for (let g = 0; g < 2; g++) {
      if (cut === 'gpus') plates.set(g, g ? 0.68 : -0.68, FLOOR - 0.05, 0, 0.72, 0.05, deep, col.copy(g ? c.amber : c.blue).lerp(c.bg, 0.68))
      else if (g) plates.hide(1)
      else plates.set(0, 0, FLOOR - 0.05, 0, KV_HEADS * WIDE + 0.16, 0.05, deep, col.copy(c.blue).lerp(c.bg, 0.68))
    }
    const two = cut === 'gpus'
    names[0].textContent = two ? 'GPU 0: block 7' : 'block 7'
    names[1].textContent = two ? 'GPU 1: block 7' : ''
    names[2].textContent = two ? '4 KV heads on each' : '8 KV heads'
    names[1].style.opacity = two ? '1' : '0'
    paint(names[0], c.blue)
    paint(names[1], c.amber)
    names.slice(2).forEach((n) => paint(n, c.text))
    if (still) { parts.jump(); plates.jump() }
  }
  function begin(next = cut, keep = false) {
    cut = next
    if (still) tokens = TOKENS; else if (!keep) tokens = 0
    clock = rest = 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      clock += dt
      if (!end()) { if (clock > 0.13) { clock = 0; tokens++; place(); report() } }
      else if ((rest += dt) > 4 && !chosen) begin(NEXT[cut], NEXT[cut] !== 'whole')
      sway(stage, dt, swing)
    }
    for (const x of [parts, plates]) busy = x.move(dt || 1 / 60, 7) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const front = Z(LAYERS - 1) + DEEP[cut], back = Z(0) - DEEP[cut], top = FLOOR + TOKENS * HIGH, left = X(0) - WIDE, middle = cut === 'gpus' ? -0.68 : 0
    pin(names[0], stage, new Vector3(middle, top, Z(0)), 0, -20)
    pin(names[1], stage, new Vector3(0.68, top, Z(0)), 0, -20)
    // each measure stands at the edge that it measures
    pin(names[2], stage, new Vector3(middle, FLOOR - 0.08, front), cut === 'gpus' ? 58 : 36, 20)
    pin(names[3], stage, new Vector3(left, FLOOR + (TOKENS * HIGH) / 2, back), -42, 0)
    pin(names[4], stage, new Vector3(left, FLOOR - 0.08, 0), -34, 20)
    return busy
  }
  begin()
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin() },
    choose(mode) { chosen = true; begin(mode as Cutting, true) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
