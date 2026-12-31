import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from './cells'
import { LAYERS } from './numbers'

export interface CacheStatus { heads: number; tokens: number; prompt: number; done: boolean }
const TOKENS = 26, PROMPT = 12, GAP = 0.094, HIGH = 1.7 / LAYERS, OUT = 0.2, PANEL = 0.62, MID = -(OUT + PANEL) / 2

/** One slice for each token. A slice has 32 layers; its depth is the number of key and value heads. At the end the newest slice
    leaves the block, turns to the reader and grows, so its separate vectors can be counted: one key and one value for every head. */
export function createCacheScene(host: HTMLElement, o: OptimOptions<CacheStatus>): OptimControls {
  let still = o.still, playing = !still, heads = 8, tokens = 0, clock = 0, rest = 0, chosen = false
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.62, pitch: 0.32, pitchRange: [-0.1, 1.2], fit: [1.98, 1.36] }), { root } = stage
  const keys = new Cells(root, TOKENS * LAYERS, 0.05), values = new Cells(root, TOKENS * LAYERS, 0.05), open = new Cells(root, LAYERS * 64, 0.05)
  const names = [tag('One slice per token'), tag('32 layers'), tag('Keys', 'is-focus'), tag('Values', 'is-focus'), tag('One token, magnified')]
  o.labels.replaceChildren(...names)
  const depth = () => (heads / 32) * 0.62   // of the keys; the values take the same again
  const report = () => o.onStatus({ heads, tokens, prompt: PROMPT, done: tokens >= TOKENS })
  function place() {
    const c = tint(stage), d = Math.max(0.02, depth()), col = new Color()
    for (let t = 0; t < TOKENS; t++) for (let l = 0; l < LAYERS; l++) {
      const i = t * LAYERS + l
      if (t >= tokens || t === TOKENS - 1) { keys.hide(i); values.hide(i); continue }
      const x = MID + (t - (TOKENS - 1) / 2) * GAP, y = (l - (LAYERS - 1) / 2) * HIGH, late = t >= PROMPT, dim = 0.08 + 0.1 * (l % 2) + (late ? 0 : 0.22)
      keys.set(i, x, y, d / 2 + 0.012, GAP * 0.8, HIGH * 0.86, d, col.copy(c.blue).lerp(c.bg, dim))
      values.set(i, x, y, -d / 2 - 0.012, GAP * 0.8, HIGH * 0.86, d, col.copy(c.violet).lerp(c.bg, dim))
    }
    // the newest slice, magnified: keys on the left, values on the right
    const full = tokens >= TOKENS, x = MID + ((TOKENS - 1) / 2) * GAP, wide = (PANEL - 0.03) / (2 * heads)
    for (let i = 0; i < LAYERS * 64; i++) {
      const h = i % 64, value = h >= 32, k = h % 32, l = Math.floor(i / 64)
      if (!full || k >= heads) { open.hide(i); continue }
      const y = (l - (LAYERS - 1) / 2) * HIGH, at = x + OUT + (k + 0.5) * wide + (value ? PANEL / 2 + 0.015 : 0)
      col.copy(value ? c.violet : c.blue).lerp(c.bg, 0.04 + 0.2 * ((l + k) % 2))
      open.set(i, x, y, 0, GAP * 0.4, HIGH * 0.8, 0.05, col)
      open.set(i, at, y, 0, wide * 0.84, HIGH * 0.8, 0.05, col)
    }
    names[3].style.opacity = tokens ? '1' : '0'
    names[4].style.opacity = full ? '1' : '0'
    names.forEach((el, i) => paint(el, [c.text, c.text, c.blue, c.violet, c.text][i]))
    if (still) { keys.jump(); values.jump(); open.jump() }
  }
  function begin(next = heads, keep = false) {
    heads = next
    if (!keep) tokens = still ? TOKENS : 0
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
      if (tokens < TOKENS) {
        // the prompt is read in one go, then every step adds one slice
        if (tokens === 0 ? clock > 0.5 : clock > (tokens === PROMPT ? 1.1 : 0.32)) { tokens = tokens === 0 ? PROMPT : tokens + 1; clock = 0; place(); report() }
      } else if ((rest += dt) > 4.2) {
        if (chosen) begin(); else begin(heads === 8 ? 32 : heads === 32 ? 1 : 8, heads !== 1)
      }
      sway(stage, dt, swing)
    }
    busy = keys.move(dt || 1 / 60, 7) || busy
    busy = values.move(dt || 1 / 60, 7) || busy
    busy = open.move(dt || 1 / 60, 5) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const x = (TOKENS / 2) * GAP, d = depth()
    pin(names[0], stage, new Vector3(MID, 0.85, -d), 0, -26)
    pin(names[1], stage, new Vector3(MID - x, 0, d), -36, 0)
    pin(names[2], stage, new Vector3(MID - x * 0.35, -0.85, d * 0.5), 0, 22)
    if (tokens < TOKENS) pin(names[3], stage, new Vector3(MID - x + tokens * GAP, 0.35, -d * 0.6), 38, 0)
    else pin(names[3], stage, new Vector3(MID + x * 0.8, -0.85, -d * 0.5), 0, 26)
    pin(names[4], stage, new Vector3(MID + x + OUT + PANEL / 2, 0.85, 0), 0, -24)
    return busy
  }
  begin()
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin() },
    // only the thickness changes, so the tokens that are already there stay
    choose(mode) { chosen = true; begin(Number(mode), tokens > PROMPT) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && tokens >= TOKENS) begin(); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
