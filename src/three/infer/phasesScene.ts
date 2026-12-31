import { Color, MeshStandardMaterial, Vector3 } from 'three'
import { Stage, ease } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from './cells'
import { MODEL_LAYERS, PROMPT, READ_MS, WRITE_MS } from './numbers'

export type Phase = 'read' | 'write'
export interface PhasesStatus { phase: Phase; written: number; done: boolean }
export const WORDS = 8
const SLOW = 100, ROWS = 16, COLS = PROMPT / ROWS, START = -1.5, END = 0.72   // one second here is ten milliseconds on the GPU

/** A sheet of 512 tokens passes all the layers in one step. Then single tokens make the same trip, one after another. */
export function createPhasesScene(host: HTMLElement, o: OptimOptions<PhasesStatus>): OptimControls {
  let still = o.still, playing = !still, phase: Phase = 'read', written = 0, clock = 0, rest = 0, chosen = false
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.62, pitch: 0.26, pitchRange: [-0.1, 1.2], fit: [1.95, 1.08] }), { root } = stage
  const layers = new Cells(root, MODEL_LAYERS, 0.02), prompt = new Cells(root, PROMPT), sheet = new Cells(root, PROMPT), one = new Cells(root, 1), out = new Cells(root, WORDS + 1), notes = new Cells(root, MODEL_LAYERS, 0.2)
  const glass = layers.mesh.material as MeshStandardMaterial
  glass.transparent = true
  glass.opacity = 0.11
  glass.depthWrite = false
  const names = [tag('512 prompt tokens', 'is-focus'), tag('24 layers', 'is-focus'), tag('Answer', 'is-focus'), tag('Saved notes', 'is-focus')]
  o.labels.replaceChildren(...names)
  let c = tint(stage)
  const plateX = (i: number) => -0.72 + i * 0.052
  const step = () => (phase === 'read' ? READ_MS : WRITE_MS) / 1000 * SLOW
  const report = () => o.onStatus({ phase, written, done: phase === 'read' ? written > 0 : written > WORDS })

  function answers() {
    for (let i = 0; i <= WORDS; i++) {
      if (i >= written) { out.hide(i); continue }
      out.set(i, 0.86 + i * 0.13, 0, 0, 0.1, 0.1, 0.1, new Color().copy(c.green).lerp(c.bg, i === written - 1 ? 0 : 0.25))
    }
  }
  function paintAll() {
    c = tint(stage)
    const quiet = new Color().copy(c.blue).lerp(c.bg, 0.62)
    for (let i = 0; i < PROMPT; i++) {
      const y = (Math.floor(i / COLS) - (ROWS - 1) / 2) * 0.055, z = ((i % COLS) - (COLS - 1) / 2) * 0.04
      prompt.set(i, START, y, z, 0.03, 0.038, 0.028, quiet)
      sheet.set(i, 0, y, z, 0.034, 0.042, 0.031, c.blue)
    }
    prompt.jump()
    sheet.jump()
    names.forEach((el, i) => paint(el, [c.blue, c.text, c.green, c.violet][i]))
    answers()
    if (still) out.jump()
  }
  function begin(next: Phase, from = next === 'read' ? 0 : 1) {
    phase = next
    written = still ? (next === 'read' ? 1 : WORDS + 1) : from
    clock = rest = 0
    answers()
    if (still) out.jump()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }, done = () => (phase === 'read' ? written > 0 : written > WORDS)
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      if (!done()) {
        clock += dt
        if (clock >= step()) { clock -= step(); written++; answers(); report() }
      } else if ((rest += dt) > (phase === 'read' ? (chosen ? 2.5 : 0.7) : 3)) {
        if (chosen) begin(phase); else begin(phase === 'read' ? 'write' : 'read')
      }
      sway(stage, dt, swing)
    }
    const t = done() || still ? -1 : clock / step(), x = START + (END - START) * t
    sheet.mesh.visible = phase === 'read' && t >= 0
    // at the end of the step the whole sheet becomes one token
    const small = t > 0.9 ? 1 - (t - 0.9) / 0.1 : 1
    sheet.mesh.position.x = x
    sheet.mesh.scale.set(1, Math.max(0.05, small), Math.max(0.05, small))
    // the last token goes over the layers, back to the start, and then through all of them
    const back = Math.min(1, t / 0.22), go = Math.max(0, (t - 0.22) / 0.78), last = 0.86 + (written - 1) * 0.13
    const oneX = back < 1 ? last + (START - last) * ease(back) : START + (END - START) * go
    one.mesh.visible = phase === 'write' && t >= 0
    one.set(0, oneX, back < 1 ? Math.sin(back * Math.PI) * 0.82 : 0, 0, 0.1, 0.1, 0.1, c.amber)
    one.jump()
    const front = phase === 'write' ? (back < 1 ? START : oneX) : x, light = phase === 'read' ? c.blue : c.amber
    for (let i = 0; i < MODEL_LAYERS; i++) {
      const near = t < 0 ? 0 : Math.max(0, 1 - Math.abs(plateX(i) - front) / 0.09)
      layers.set(i, plateX(i), 0, 0, 0.012, 1.12, 1.5, new Color().copy(c.muted).lerp(light, near))
      // notes appear where the prompt has passed, and light up when a new token uses them
      if (phase === 'read' && t >= 0 && front < plateX(i)) notes.hide(i)
      else notes.set(i, plateX(i), -0.64, 0, 0.03, 0.09, 1.5, new Color().copy(c.violet).lerp(phase === 'write' ? c.amber : c.violet, near).lerp(c.bg, near > 0 ? 0 : 0.3))
    }
    const k = dt || 1 / 60
    busy = layers.move(k, 24) || busy
    busy = out.move(k, 14) || busy
    busy = notes.move(k, 24) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const a = pin(names[0], stage, new Vector3(START, -0.52, 0), -8, 38)
    pin(names[1], stage, new Vector3(plateX(12), 0.62, 0), 0, -18)
    const b = pin(names[3], stage, new Vector3(plateX(12), -0.74, 0.75), 0, 16)
    // on a narrow screen one name stands above the other
    if (Math.abs(a.y - b.y) < 34 && Math.abs(a.x - b.x) < a.half + b.half) names[0].style.transform = `translate(-50%, -50%) translate(${a.x}px, ${Math.max(14, b.y - 34)}px)`
    pin(names[2], stage, new Vector3(1.36, 0.1, 0), 0, -20)
    return busy
  }
  paintAll()
  begin(still ? 'write' : 'read')
  stage.start((dt) => update(Math.max(0, dt)), paintAll)
  return {
    again() { begin(phase) },
    choose(mode) { chosen = true; begin(mode as Phase) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && done()) begin(phase); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
