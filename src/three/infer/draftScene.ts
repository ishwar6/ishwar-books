import { Color, MeshStandardMaterial, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from './cells'
import { DRAFT_MS, K, LAST, ONE_MS, ROUND_MS, ROUNDS, TEXT } from './part4'

export type Way = 'draft' | 'plain'
export interface DraftStatus { way: Way; passes: number; written: number; ms: number; done: boolean }
/** After each of the first rounds the clock stands still for HOLD seconds, so that the two columns can be compared. */
const HOLD = 1.6, HELD = 3
const SLOW = 30, IN = -0.88, OUT = 0.9, SMALL = 4, BIG = 12, SIZE = 0.15
const rowY = (i: number) => 0.74 - i * 0.29

/** The big model reads the last word of the text and four guesses in one pass. Row i on the right is its choice after row i on the left. */
export function createDraftScene(host: HTMLElement, o: OptimOptions<DraftStatus>): OptimControls {
  let still = o.still, playing = !still, way: Way = 'draft', turn = 0, clock = 0, rest = 0, hold = 0, chosen = false
  const stage = new Stage(host, { fov: 30, distance: 5.6, yaw: -0.3, pitch: 0.16, pitchRange: [-0.1, 1.1], fit: [1.9, 1.16] }), { root } = stage
  const small = new Cells(root, SMALL, 0.02), big = new Cells(root, BIG, 0.02), guess = new Cells(root, K + 1), move = new Cells(root, K + 1), out = new Cells(root, K + 1), text = new Cells(root, TEXT.length)
  for (const plates of [small, big]) {
    const glass = plates.mesh.material as MeshStandardMaterial
    glass.transparent = true
    glass.opacity = 0.22
    glass.depthWrite = false
  }
  const names = [tag('Small model', 'is-focus'), tag('Big model', 'is-focus'), tag('The answer', 'is-focus')]
  const inWords = Array.from({ length: K + 1 }, () => tag('')), outWords = Array.from({ length: K + 1 }, () => tag(''))
  o.labels.replaceChildren(...names, ...inWords, ...outWords)
  let c = tint(stage)
  const red = new Color()
  const turns = () => (way === 'draft' ? ROUNDS.length : TEXT.length), length = () => (way === 'draft' ? ROUND_MS : ONE_MS)
  const written = (n: number) => (way === 'draft' ? ROUNDS.slice(0, n).reduce((sum, r) => sum + r.kept + 1, 0) : n)
  const done = () => turn >= turns()
  const say = (el: HTMLElement, word: string, colour: Color, gone = false) => {
    el.textContent = word
    el.style.opacity = word ? '1' : '0'
    el.style.fontSize = stage.width < 420 ? '13px' : '14.5px'
    el.style.color = `#${colour.getHexString()}`
    el.style.textDecoration = gone ? 'line-through' : ''
  }
  const report = () => o.onStatus({ way, passes: turn, written: written(turn), ms: turn * length(), done: done() })

  /** The big model's choice after each token that it read in the last pass. */
  function result(show = true) {
    for (let i = 0; i <= K; i++) { out.hide(i); say(outWords[i], '', c.text) }
    if (!turn || !show) return
    if (way === 'plain') {
      out.set(2, OUT, rowY(2), 0, SIZE, SIZE, SIZE, c.blue)
      say(outWords[2], TEXT[turn - 1].word, c.text)
      return
    }
    const r = ROUNDS[turn - 1]
    for (let i = 0; i <= K; i++) {
      if (i < r.kept) { out.set(i, OUT, rowY(i), 0, SIZE, SIZE, SIZE, c.green); say(outWords[i], r.guesses[i], c.text) }
      else if (i === r.kept) { out.set(i, OUT, rowY(i), 0, SIZE, SIZE, SIZE, c.blue); say(outWords[i], r.own, c.text) }
      else { out.set(i, OUT, rowY(i), 0, 0.08, 0.08, 0.08, c.muted); say(outWords[i], 'not used', c.muted) }
    }
  }
  function answer() {
    const n = written(turn)
    TEXT.forEach((t, i) => (i < n ? text.set(i, -1.43 + i * 0.13, -1.08, 0, 0.1, 0.1, 0.1, way === 'draft' && t.guessed ? c.green : c.blue) : text.hide(i)))
  }
  /** What the big model reads: the last word of the text, then the first `n` guesses. `judged`: this round is checked. */
  function reads(n: number, judged = false) {
    const at = judged ? turn - 1 : Math.min(turn, ROUNDS.length - 1), r = ROUNDS[at]
    for (let i = 0; i <= K; i++) {
      const gone = judged && i > r.kept, kept = judged && i > 0 && !gone
      if (i <= n) guess.set(i, IN, rowY(i), 0, SIZE, SIZE, SIZE, i === 0 ? c.blue : gone ? red : kept ? c.green : c.amber); else guess.hide(i)
      say(inWords[i], i > n ? '' : i ? r.guesses[i - 1] : LAST[at], gone ? c.muted : c.text, gone)
    }
  }
  function paintAll() {
    c = tint(stage)
    red.set(stage.palette.light ? '#c62828' : '#ff7b72')
    names.forEach((el, i) => paint(el, [c.amber, c.blue, c.green][i]))
    result()
    answer()
    if (way === 'draft' && turn && (still || hold > 0)) reads(K, true)
    if (still) for (const cells of [guess, move, out, text]) cells.jump()
  }
  function begin(next: Way) {
    way = next
    turn = still ? turns() : 0
    clock = rest = hold = 0
    names[0].style.opacity = way === 'draft' ? '1' : '0'
    for (let i = 0; i <= K; i++) { guess.hide(i); move.hide(i); say(inWords[i], '', c.text) }
    if (!still) for (const cells of [guess, move]) cells.jump()
    paintAll()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      if (hold > 0) hold -= dt
      else if (!done()) {
        clock += (dt * 1000) / SLOW
        if (clock >= length()) {
          clock = 0
          turn++
          for (let i = 0; i <= K; i++) move.hide(i)
          move.jump()
          if (way === 'draft') { reads(K, true); hold = turn <= HELD || done() ? HOLD : 0.01 }
          result()
          answer()
          report()
        }
      } else if ((rest += dt) > 3.5) {
        if (chosen) begin(way); else begin(way === 'draft' ? 'plain' : 'draft')
      }
      sway(stage, dt, swing)
    }
    const live = !done(), drafting = K * DRAFT_MS
    let pass = -1, writing = -1
    if (hold > 0) pass = -1
    else if (live && way === 'draft') {
      if (clock < drafting) { writing = (clock % DRAFT_MS) / DRAFT_MS; reads(Math.floor(clock / DRAFT_MS)) }
      else { pass = (clock - drafting) / (ROUND_MS - drafting); reads(K) }
    } else if (live) {
      pass = clock / ONE_MS
      for (let i = 0; i <= K; i++) guess.hide(i)
      guess.set(2, IN, rowY(2), 0, SIZE, SIZE, SIZE, c.blue)
      say(inWords[2], turn ? TEXT[turn - 1].word : LAST[0], c.text)
    }
    // what was read stays on the left; copies of its cubes go through the big model
    const WAIT = 0.2, go = Math.max(0, pass - WAIT) / (1 - WAIT), x = (OUT - IN) * go
    for (let i = 0; i <= K; i++) {
      if (go > 0 && (way === 'draft' || i === 2)) move.set(i, IN + x, rowY(i), 0, 0.12, 0.12, 0.12, i === 0 || way === 'plain' ? c.blue : c.amber); else move.hide(i)
    }
    move.jump()
    if (go > 0.35 && turn) result(false)
    const rest1 = new Color().copy(c.muted).lerp(c.amber, 0.45), rest2 = new Color().copy(c.muted).lerp(c.blue, 0.45)
    for (let i = 0; i < SMALL; i++) {
      const near = writing < 0 ? 0 : Math.max(0, 1 - Math.abs(i / (SMALL - 1) - writing) * 2)
      if (way === 'draft') small.set(i, -1.6 + i * 0.07, 0.5, 0, 0.014, 0.7, 0.62, new Color().copy(rest1).lerp(c.amber, near)); else small.hide(i)
    }
    for (let i = 0; i < BIG; i++) {
      const at = 0.1 + i * 0.042, near = go <= 0 ? 0 : Math.max(0, 1 - Math.abs(at - (IN + x)) / 0.14)
      big.set(i, at, 0.16, 0, 0.014, 1.44, 1.3, new Color().copy(rest2).lerp(c.blue, near))
    }
    const k = dt || 1 / 60
    for (const cells of [small, big]) busy = cells.move(k, 24) || busy
    for (const cells of [guess, out, text]) busy = cells.move(k, 16) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(names[0], stage, new Vector3(-1.5, 0.98, 0), 0, -10)
    pin(names[1], stage, new Vector3(0.33, 0.98, 0), 0, -12)
    pin(names[2], stage, new Vector3(-1.4, -0.9, 0), 14, -8)
    const beside = (el: HTMLElement, x: number, y: number) => pin(el, stage, new Vector3(x + SIZE / 2, y, 0.05), el.offsetWidth / 2 + 7, 0)
    inWords.forEach((el, i) => beside(el, IN, rowY(i)))
    outWords.forEach((el, i) => beside(el, OUT, rowY(i)))
    return busy
  }
  stage.start((dt) => update(Math.max(0, dt)), paintAll)
  begin('draft')
  return {
    again() { begin(way) },
    choose(mode) { chosen = true; begin(mode as Way) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && done()) begin(way); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
