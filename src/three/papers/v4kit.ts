import { Color, Vector3, type Group } from 'three'
import { Stage, type StageOptions } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'

/** `mode` is the button that is on, `step` counts inside it. */
export interface StepStatus { mode: string; step: number; done: boolean }
export interface Draw {
  c: ReturnType<typeof tint>
  cells: Cells[]
  mode: string
  step: number
  /** a colour on its way to the background */
  dim(k: Color, by: number): Color
  /** shows name number i at a point of the scene, moved by dx, dy pixels */
  name(i: number, text: string, k: Color, x: number, y: number, z: number, dx?: number, dy?: number): void
}
export interface Plan {
  camera: StageOptions
  /** how many boxes, and how round they are (0.5 is a ball), for each group */
  cells: [number, number][]
  /** one CSS class for each name: 'is-focus' has a frame, '' has none */
  names: string[]
  /** for each button, in order: the seconds before each next step */
  modes: Record<string, number[]>
  first: string
  /** play the buttons one after the other, with this many seconds between them, until somebody picks one */
  tour?: number
  /** another button keeps the step: only the colours change */
  keep?: boolean
  speed?: number
  /** adds things that are not boxes */
  build?(root: Group): void
  place(d: Draw): void
  /** moves them: called for each frame, true while they move */
  frame?(dt: number, still: boolean): boolean
}

/** A scene that goes forward in steps. `place` says where everything is at a step, and the boxes glide there. */
export function stepper(make: () => Plan) {
  return (host: HTMLElement, o: OptimOptions<StepStatus>): OptimControls => {
    const plan = make(), stage = new Stage(host, plan.camera), { root } = stage, order = Object.keys(plan.modes)
    plan.build?.(root)
    let still = o.still, playing = !still, auto = !!plan.tour, mode = still && auto ? order[order.length - 1] : plan.first, step = 0, clock = 0
    const cells = plan.cells.map(([n, r]) => new Cells(root, n, r)), names = plan.names.map((k) => tag('', k))
    const pins: ({ at: Vector3; dx: number; dy: number } | null)[] = names.map(() => null)
    o.labels.replaceChildren(...names)
    const last = () => plan.modes[mode].length

    function place() {
      const c = tint(stage)
      pins.fill(null)
      plan.place({
        c, cells, mode, step,
        dim: (k, by) => new Color().copy(k).lerp(c.bg, by),
        name(i, text, k, x, y, z, dx = 0, dy = 0) {
          if (names[i].textContent !== text) names[i].textContent = text
          if (names[i].className.includes('is-focus')) paint(names[i], k); else names[i].style.color = `#${k.getHexString()}`
          pins[i] = { at: new Vector3(x, y, z), dx, dy }
        },
      })
      names.forEach((el, i) => { el.style.opacity = pins[i] ? '1' : '0' })
      if (still) cells.forEach((k) => k.jump())
    }
    function show() { place(); o.onStatus({ mode, step, done: step >= last() }); stage.invalidate() }
    function begin(next: string, from = 0) { mode = next; step = still ? last() : from; clock = 0; show() }
    const swing = { t: 0 }
    function update(dt: number) {
      const ends = step >= last(), more = auto && order.indexOf(mode) < order.length - 1
      let busy = stage.dragging || (playing && (!ends || more))
      if (playing && (!ends || more)) {
        clock += dt
        if (ends) { if (clock >= plan.tour!) begin(order[order.indexOf(mode) + 1]) }
        else if (clock >= plan.modes[mode][step]) { clock = 0; step++; show() }
      }
      if (playing) sway(stage, dt, swing, 0.04)
      const k = dt || 1 / 60
      for (const x of cells) busy = x.move(k, plan.speed ?? 8) || busy
      if (plan.frame) busy = plan.frame(k, still) || busy
      root.rotation.set(stage.pitch, stage.yaw, 0)
      root.updateMatrixWorld()
      pins.forEach((p, i) => { if (p) pin(names[i], stage, p.at, p.dx, p.dy) })
      return busy
    }
    begin(mode)
    stage.start((dt) => update(Math.max(0, dt)), place)
    return {
      again() { auto = !!plan.tour; begin(plan.first) },
      choose(next) { auto = false; begin(next, plan.keep ? step : 0) },
      setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
      dispose() { stage.dispose(); o.labels.replaceChildren() },
    }
  }
}
export const waits = (n: number, seconds: number) => Array<number>(n).fill(seconds)
