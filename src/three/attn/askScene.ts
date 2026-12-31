import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { ASK, MIX, QUERY, SCORE, SHARE } from './part1'

export type AskStep = 'score' | 'share' | 'mix'
/** `seen`: how many keys the query has met. */
export interface AskStatus { step: AskStep; seen: number }
const N = ASK.length, D = QUERY.length, CELL = 0.13, FLOOR = -0.82, TOP = FLOOR + D * CELL + 0.06, HIGH = 1.35, SLOT = [0.92, 1.36]
const X = (i: number) => -1.5 + i * 0.58

/** The number of the answer that word i adds to: cat gives "living", mat gives "flat", the others give nothing. */
const PLACE = ASK.map((a) => a.value.findIndex((v) => v > 0))

/** The query of one word visits every key. The scores become shares, and the shares bring in the values. */
export function createAskScene(host: HTMLElement, o: OptimOptions<AskStatus>): OptimControls {
  let still = o.still, playing = !still, step: AskStep = 'score', seen = 0, clock = 0, chosen = false
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: -0.34, pitch: 0.2, pitchRange: [-0.1, 1.2], fit: [1.82, 1.1] }), { root } = stage
  const keys = new Cells(root, N * D, 0.14), query = new Cells(root, D, 0.14), bars = new Cells(root, N, 0.06)
  const words = ASK.map((a) => tag(a.word, 'is-focus')), marks = ASK.map(() => tag('', 'is-focus')), ask = tag('query of \u201cit\u201d', 'is-focus'), outs = ['living', 'flat'].map((t) => tag(t, 'is-focus'))
  o.labels.replaceChildren(...words, ...marks, ask, ...outs)
  const report = () => o.onStatus({ step, seen })
  const y = (d: number) => FLOOR + (D - 1 - d) * CELL

  function place() {
    const c = tint(stage), dark = (k: Color, much: number) => new Color().copy(k).lerp(c.bg, much), colour = [c.green, c.muted, c.violet, c.muted]
    const at = step === 'score' ? Math.min(seen, N - 1) : -1
    for (let i = 0; i < N; i++) {
      for (let d = 0; d < D; d++) {
        const on = ASK[i].key[d] > 0, hit = i === at && on && QUERY[d] > 0
        keys.set(i * D + d, X(i), y(d), 0, 0.3, CELL * 0.84, 0.16, hit ? c.blue : dark(c.blue, on ? 0.35 : 0.86))
      }
      const share = step !== 'score', high = share ? SHARE[i] * HIGH : i < seen ? (SCORE[i] / 4) * 0.95 : 0
      const h = Math.max(high, i < seen || share ? 0.02 : 0)
      if (step === 'mix' && PLACE[i] >= 0) bars.set(i, SLOT[PLACE[i]], FLOOR + h / 2, 0, 0.32, h, 0.3, colour[i])
      else if (step === 'mix') bars.hide(i)
      else if (h) bars.set(i, X(i), TOP + h / 2, 0, 0.3, h, 0.16, share ? colour[i] : c.amber)
      else bars.hide(i)
      paint(words[i], i === 3 ? c.amber : c.text)
      paint(marks[i], share ? colour[i] : c.amber)
      marks[i].textContent = step === 'mix' ? (PLACE[i] < 0 ? '' : MIX[PLACE[i]].toFixed(1)) : share ? SHARE[i].toFixed(2) : i < seen ? String(SCORE[i]) : ''
      marks[i].style.opacity = !marks[i].textContent ? '0' : '1'
    }
    for (let d = 0; d < D; d++) {
      if (at < 0) query.hide(d)
      else query.set(d, X(at), y(d), 0.3, 0.3, CELL * 0.84, 0.16, QUERY[d] > 0 ? c.amber : dark(c.amber, 0.8))
    }
    ask.style.opacity = at < 0 ? '0' : '1'
    outs.forEach((el) => { el.style.opacity = step === 'mix' ? '1' : '0'; paint(el, c.text) })
    paint(ask, c.amber)
    if (still) { keys.jump(); query.jump(); bars.jump() }
  }
  function begin(next: AskStep) {
    step = next
    seen = next === 'score' && !still ? 0 : N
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
      if (step === 'score' && seen < N) { if (clock > 1) { clock = 0; seen++; place(); report() } }
      else if (clock > (step === 'score' ? 1.6 : step === 'share' ? 2.6 : 3.6)) begin(chosen ? step : step === 'score' ? 'share' : step === 'share' ? 'mix' : 'score')
      sway(stage, dt, swing)
    }
    const k = dt || 1 / 60
    for (const cells of [keys, query, bars]) busy = cells.move(k, 6) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    ASK.forEach((_, i) => {
      pin(words[i], stage, new Vector3(X(i), FLOOR - 0.06, 0.1), 0, 22)
      if (step === 'mix') pin(marks[i], stage, new Vector3(SLOT[Math.max(0, PLACE[i])], FLOOR + SHARE[i] * HIGH, 0), 0, -14)
      else pin(marks[i], stage, new Vector3(X(i), TOP + (step === 'share' ? SHARE[i] * HIGH : (SCORE[i] / 4) * 0.95), 0), 0, -14)
    })
    pin(ask, stage, new Vector3(X(Math.min(seen, N - 1)), FLOOR - 0.06, 0.34), 0, 46)
    outs.forEach((el, k) => pin(el, stage, new Vector3(SLOT[k], FLOOR - 0.06, 0.1), 0, 22))
    return busy
  }
  begin(still ? 'mix' : 'score')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(step) },
    choose(mode) { chosen = true; begin(mode as AskStep) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
