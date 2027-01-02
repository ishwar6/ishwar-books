/* One small player for the scenes of the DeepSeek-V3.2 pages: a mode, a few timed steps, boxes that glide, and names that follow points. */
import type { Vector3 } from 'three'
import { Stage, type StageOptions } from '../stage'
import { pin, sway, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import type { Cells } from '../infer/cells'

export interface V32Status { mode: string; step: number; done: boolean }
/** What to draw now. `k` runs from 0 to 1 inside the current step. */
export interface Look { mode: string; step: number; k: number; c: ReturnType<typeof tint> }
/** A name, the point that it follows, and its shift in pixels. */
export type Pin = [el: HTMLElement, at: () => Vector3, dx?: number, dy?: number]
export interface Parts {
  pins: Pin[]
  cells?: Cells[]
  place(l: Look): void
  /** glides by hand: `a` is the part of the way to go in this frame. Returns true while something still moves. */
  glide?(a: number): boolean
}
export interface Play {
  stage: StageOptions
  first: string
  /** seconds of each step; the last step stays */
  waits(mode: string): number[]
  /** draw again in every frame of a step, for a scene that uses `k` */
  live?: boolean
  speed?: number
  build(stage: Stage): Parts
}

export const player = (p: Play) => (host: HTMLElement, o: OptimOptions<V32Status>): OptimControls => {
  let still = o.still, playing = !still, mode = p.first, step = 0, clock = 0
  const stage = new Stage(host, p.stage), parts = p.build(stage), swing = { t: 0 }, { root } = stage
  o.labels.replaceChildren(...parts.pins.map(([el]) => el))
  const end = () => p.waits(mode).length, done = () => step >= end()
  const place = () => {
    parts.place({ mode, step, k: done() ? 1 : Math.min(1, clock / p.waits(mode)[step]), c: tint(stage) })
    if (still) { parts.cells?.forEach((c) => c.jump()); parts.glide?.(1) }
  }
  const report = () => o.onStatus({ mode, step, done: done() })
  function begin(next: string) {
    mode = next
    step = still ? end() : 0
    clock = 0
    place()
    report()
    stage.invalidate()
  }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing && !done()) {
      clock += dt
      if (clock >= p.waits(mode)[step]) { step++; clock = 0; place(); report() } else if (p.live) place()
    }
    if (playing) sway(stage, dt, swing, 0.035)
    const t = dt || 1 / 60, v = p.speed ?? 7
    for (const c of parts.cells ?? []) busy = c.move(t, v) || busy
    if (parts.glide) busy = parts.glide(1 - Math.exp(-t * v)) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    for (const [el, at, dx, dy] of parts.pins) pin(el, stage, at(), dx, dy)
    return busy
  }
  begin(mode)
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(next) { begin(next) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
export const see = (el: HTMLElement, on: boolean) => { el.style.opacity = on ? '1' : '0' }
/** The same "random" number between 0 and 1 for the same whole number, on every visit. */
export const chance = (i: number, salt = 1) => { const v = Math.sin((i + 1) * 12.9898 + salt * 78.233) * 43758.5453; return v - Math.floor(v) }
