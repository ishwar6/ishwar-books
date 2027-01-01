import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'

/** One word with 8 numbers, as on the page "Many heads". The heights are made up; the last step really multiplies by a mixing matrix. */
export const WIDTH = 8
const WORD = [0.7, 0.35, 0.55, 0.9, 0.4, 0.75, 0.3, 0.6], FOUND = [0.95, 0.5, 0.25, 0.7, 0.85, 0.3, 0.6, 0.4]
const sign = (i: number, k: number) => { let b = i & k, s = 1; while (b) { s *= b & 1 ? -1 : 1; b >>= 1 } return s }
/** Every number of the output is a mix of all eight (a fixed matrix of +1 and -1, divided by the square root of 8). */
const MIXED = WORD.map((_, k) => Math.abs(FOUND.reduce((sum, v, i) => sum + v * sign(i, k), 0)) / Math.sqrt(WIDTH))

export type SplitStep = 'whole' | 'cut' | 'answer' | 'join' | 'mix'
export interface SplitStatus { heads: number; step: SplitStep }
const STEPS: SplitStep[] = ['whole', 'cut', 'answer', 'join', 'mix'], WAIT = [1.4, 1.6, 2, 1.6, 3.6], FLOOR = -0.5, HIGH = 0.85, W = 0.29

/** A word's vector is cut into short pieces. Each head answers with its own piece, the pieces stand side by side again, and one matrix mixes them. */
export function createSplitScene(host: HTMLElement, o: OptimOptions<SplitStatus>): OptimControls {
  let still = o.still, playing = !still, heads = Number(o.first ?? 2), at = 0, clock = 0, chosen = false
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: -0.32, pitch: 0.3, pitchRange: [-0.1, 1.2], fit: [1.72, 1.1] }), { root } = stage
  const bars = new Cells(root, WIDTH, 0.1), plates = new Cells(root, 4, 0.08)
  const names = [0, 1, 2, 3].map((i) => tag(`head ${i + 1}`, 'is-focus')), title = tag('', 'is-focus')
  o.labels.replaceChildren(...names, title)
  const report = () => o.onStatus({ heads, step: STEPS[at] })
  const apart = () => STEPS[at] === 'cut' || STEPS[at] === 'answer'
  const group = (i: number) => Math.floor(i / (WIDTH / heads))
  const X = (i: number) => (i - (WIDTH - 1) / 2) * W + (apart() ? (group(i) - (heads - 1) / 2) * (heads === 4 ? 0.2 : 0.34) : 0)

  function place() {
    const c = tint(stage), hue = [c.green, c.amber, c.violet, c.blue], step = STEPS[at]
    const all = hue.slice(0, heads).reduce((a, h) => a.add(new Color().copy(h).multiplyScalar(1 / heads)), new Color(0, 0, 0))
    for (let i = 0; i < WIDTH; i++) {
      const h = (step === 'whole' || step === 'cut' ? WORD[i] : step === 'mix' ? MIXED[i] : FOUND[i]) * HIGH
      bars.set(i, X(i), FLOOR + h / 2, 0, W * 0.8, h, 0.3, step === 'whole' ? new Color().copy(c.muted).lerp(c.bg, 0.2) : step === 'mix' ? all : step === 'cut' ? new Color().copy(hue[group(i)]).lerp(c.bg, 0.45) : hue[group(i)])
    }
    for (let g = 0; g < 4; g++) {
      if (g >= heads || !apart()) { plates.hide(g); continue }
      const n = WIDTH / heads, mid = (X(g * n) + X(g * n + n - 1)) / 2
      plates.set(g, mid, FLOOR - 0.06, 0, n * W + 0.06, 0.05, 0.5, new Color().copy(hue[g]).lerp(c.bg, 0.7))
    }
    names.forEach((el, g) => { el.style.opacity = g < heads && apart() ? '1' : '0'; paint(el, hue[g]) })
    title.textContent = { whole: 'one word: 8 numbers', cut: '', answer: '', join: 'side by side: 8 numbers', mix: 'mixed by Wo: 8 numbers' }[step]
    title.style.opacity = title.textContent ? '1' : '0'
    paint(title, c.text)
    if (still) { bars.jump(); plates.jump() }
  }
  function begin(n: number) {
    heads = n
    at = still ? 2 : 0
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
      if (clock > WAIT[at]) {
        if (at === STEPS.length - 1) begin(chosen ? heads : heads === 4 ? 1 : heads * 2)
        else { at++; clock = 0; place(); report() }
      }
      sway(stage, dt, swing)
    }
    for (const cells of [bars, plates]) busy = cells.move(dt || 1 / 60, 7) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const n = WIDTH / heads
    names.forEach((el, g) => { if (g < heads) pin(el, stage, new Vector3((X(g * n) + X(g * n + n - 1)) / 2, FLOOR - 0.1, 0.25), 0, 24) })
    pin(title, stage, new Vector3(0, FLOOR - 0.1, 0.25), 0, 24)
    return busy
  }
  begin(heads)
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(heads) },
    choose(n) { chosen = true; begin(Number(n)) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && at === STEPS.length - 1) begin(heads); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
