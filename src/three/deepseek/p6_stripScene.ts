import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { STRIP, TOKENS as N, WINDOW, type Mode } from './p6'

/** `step`: 0 the tokens arrive, 1 the entries are written, 2 the query reads. */
export interface StripStatus { mode: Mode; step: number; done: boolean }
const DX = 0.074, TOP = 0.3, LOW = -0.2, ASK = 0.66, WAIT = [1.0, 1.4]
const X = (i: number) => (i - (N - 1) / 2) * DX

/** A strip of 48 tokens. Groups of tokens are written as one stored entry, and the query reads only some entries. */
export function createStripScene(host: HTMLElement, o: OptimOptions<StripStatus>): OptimControls {
  let still = o.still, playing = !still, mode: Mode = 'csa', step = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.22, pitch: 0.36, pitchRange: [-0.1, 1.2], fit: [1.98, 0.92] }), { root } = stage
  const tokens = new Cells(root, N, 0.14), entries = new Cells(root, N, 0.1), ask = new Cells(root, 1, 0.2)
  const tTok = tag('tokens', 'is-focus'), tEnt = tag('', 'is-focus'), tWin = tag('last tokens, exact', 'is-focus'), tAsk = tag('query', 'is-focus')
  o.labels.replaceChildren(tTok, tEnt, tWin, tAsk)
  const report = () => o.onStatus({ mode, step, done: step === 2 })

  function place() {
    const c = tint(stage), s = STRIP[mode], dim = (k: Color, by: number) => new Color().copy(k).lerp(c.bg, by)
    const base = mode === 'hca' ? c.green : mode === 'csa' ? c.amber : c.violet, win = mode !== 'all'
    for (let i = 0; i < N; i++) {
      const exact = win && step === 2 && i >= N - WINDOW
      tokens.set(i, X(i), TOP, 0, 0.054, 0.054, 0.054, exact ? c.blue : step ? dim(c.muted, 0.35) : c.text)
    }
    const count = N / s.group
    for (let k = 0; k < N; k++) {
      if (k >= count || !step) { entries.hide(k); continue }
      const x = (X(k * s.group) + X((k + 1) * s.group - 1)) / 2, picked = s.picks.includes(k)
      entries.set(k, x, LOW, 0, s.group * DX - 0.02, s.group > 1 ? 0.11 : 0.054, 0.24, step < 2 || picked ? base : dim(base, 0.72))
    }
    step === 2 ? ask.set(0, X(N - 1), ASK, 0, 0.1, 0.1, 0.1, c.pink) : ask.hide(0)
    tEnt.textContent = s.group > 1 ? `stored: 1 entry for ${s.group} tokens` : 'stored: 1 entry for each token'
    paint(tTok, c.text); paint(tEnt, base); paint(tWin, c.blue); paint(tAsk, c.pink)
    tEnt.style.opacity = step ? '1' : '0'
    tWin.style.opacity = win && step === 2 ? '1' : '0'
    tAsk.style.opacity = step === 2 ? '1' : '0'
    if (still) for (const cells of [tokens, entries, ask]) cells.jump()
  }
  function begin(next: Mode) {
    mode = next
    step = still ? 2 : 0
    clock = 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = (playing && step < 2) || stage.dragging
    if (playing && step < 2) {
      clock += dt
      if (clock >= WAIT[step]) { step++; clock = 0; place(); report() }
    }
    if (playing) sway(stage, dt, swing, 0.04)
    const k = dt || 1 / 60
    busy = tokens.move(k, 7) || busy
    busy = entries.move(k, 6) || busy
    busy = ask.move(k, 7) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(tTok, stage, new Vector3(X(4), TOP, 0), 0, -20)
    pin(tEnt, stage, new Vector3(X(10), LOW, 0.12), 0, 30)
    pin(tWin, stage, new Vector3(X(N - 6), TOP, 0), 0, -20)
    pin(tAsk, stage, new Vector3(X(N - 1), ASK, 0), 0, -20)
    return busy
  }
  begin(mode)
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(next) { begin(next as Mode) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
