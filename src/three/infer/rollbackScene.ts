import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from './cells'
import { BIG_LAYERS, K, LAST, ROUNDS, SMALL_LAYERS } from './part4'

export type Case = 'some' | 'all'
/** Round 2 keeps two guesses, round 3 keeps all four. */
export const CASE: Record<Case, number> = { some: 1, all: 2 }
export interface RollbackStatus { mode: Case; step: number; small: number; big: number; cut: boolean; done: boolean }
/** Seconds: a pause, the small model reads four tokens, the big one reads five at once, the check, the cut. */
const START = 0.7, EACH = 0.65, BIG = 1.5, CHECK = 1.7, CUT = 1.3
const T1 = START + K * EACH, T2 = T1 + BIG, T3 = T2 + CHECK, END = T3 + CUT
const GAP = 0.37, WIDE = 0.29, THIN = 0.036, FRONT = 0.64, Y = [0.56, -0.56], DEEP = [BIG_LAYERS, SMALL_LAYERS]
const px = (t: number) => -0.62 + t * GAP, pz = (l: number) => FRONT - l * THIN

/** Two caches, seen from the front: left to right are the tokens, front to back are the layers. */
export function createRollbackScene(host: HTMLElement, o: OptimOptions<RollbackStatus>): OptimControls {
  let still = o.still, playing = !still, mode: Case = 'some', clock = 0, rest = 0, chosen = false, told = ''
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: -0.22, pitch: 0.5, pitchRange: [0, 1.3], fit: [1.36, 1.16] }), { root } = stage
  const cells = DEEP.map((n) => new Cells(root, (K + 2) * n, 0.1))   // column 0 is the text before this round
  const names = [tag('Big model', 'is-focus'), tag('Small model', 'is-focus')]
  const words = DEEP.map(() => Array.from({ length: K + 1 }, () => tag('')))
  o.labels.replaceChildren(...names, ...words.flat())
  let c = tint(stage)
  const red = new Color(), col = new Color(), done = () => clock >= END

  function draw() {
    const r = ROUNDS[CASE[mode]], text = [LAST[CASE[mode]], ...r.guesses], checked = clock >= T2, cut = clock >= T3
    // how many tokens each model has read, with the part of a pass that runs now
    const read = [clock >= T1 ? K + 1 : 0, Math.min(K, Math.max(0, (clock - START) / EACH))]
    DEEP.forEach((n, m) => {
      for (let t = -1; t <= K; t++) {
        const gone = t > r.kept, behind = m === 1 && t === K && !gone && cut
        const reach = t < 0 ? 1 : m === 0 ? (t < read[0] ? Math.min(1, (clock - T1) / (BIG * 0.8)) : 0) : Math.min(1, Math.max(0, (read[1] - t) / 0.85))
        const base = t < 0 ? c.muted : checked && gone ? red : checked ? c.green : m ? c.amber : c.blue
        for (let l = 0; l < n; l++) {
          const i = (t + 1) * n + l
          if (behind) cells[m].set(i, px(t), Y[m], pz(l), WIDE, 0.012, THIN * 0.5, col.copy(c.amber).lerp(c.bg, 0.35))   // the empty place
          else if (l >= reach * n || (cut && gone)) cells[m].hide(i)
          else cells[m].set(i, px(t), Y[m] + (checked && gone ? 0.13 : 0), pz(l), WIDE, 0.07, THIN * 0.78, col.copy(base).lerp(c.bg, (t < 0 ? 0.4 : 0.1) + 0.12 * (l % 2)))
        }
        if (t < 0) continue
        const el = words[m][t]
        el.textContent = text[t]
        el.style.opacity = behind ? '0.6' : reach > 0 ? '1' : '0'
        el.style.fontSize = stage.width < 420 ? '12px' : '14px'
        el.style.color = `#${(checked && gone ? c.muted : behind ? c.amber : c.text).getHexString()}`
        el.style.textDecoration = checked && gone ? 'line-through' : ''
      }
    })
    const step = clock < T1 ? 0 : clock < T2 ? 1 : clock < T3 ? 2 : 3, small = Math.floor(read[1] + 0.15), now = `${mode}${step}${small}${done()}`
    if (now !== told) { told = now; o.onStatus({ mode, step, small, big: read[0], cut, done: done() }) }
  }
  function begin(next = mode) {
    mode = next
    clock = still ? END : 0
    rest = 0
    told = ''
    draw()
    if (still) cells.forEach((x) => x.jump())
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      if (!done()) { clock = Math.min(END, clock + dt); draw() }
      else if ((rest += dt) > 4) begin(chosen ? mode : mode === 'some' ? 'all' : 'some')
      sway(stage, dt, swing, 0.04)
    }
    for (const x of cells) busy = x.move(dt || 1 / 60, 14) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    names.forEach((el, m) => pin(el, stage, new Vector3(px(-0.7), Y[m], pz(DEEP[m])), 0, -17))
    words.forEach((row, m) => row.forEach((el, t) => pin(el, stage, new Vector3(px(t), Y[m] - 0.04, FRONT + 0.03), 0, 14)))
    return busy
  }
  function paintAll() {
    c = tint(stage)
    red.set(stage.palette.light ? '#c62828' : '#ff7b72')
    names.forEach((el, m) => paint(el, m ? c.amber : c.blue))
    draw()
    if (still) cells.forEach((x) => x.jump())
  }
  paintAll()
  begin()
  stage.start((dt) => update(Math.max(0, dt)), paintAll)
  return {
    again() { begin() },
    choose(next) { chosen = true; begin(next as Case) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && done()) begin(); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
