import { Color, CylinderGeometry, SphereGeometry, Vector3, type BufferGeometry, type Group } from 'three'
import { Stage, type StageOptions } from '../../stage'
import { Trail, paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../../optim/kit'
import { Cells } from '../cells'

export type Colours = ReturnType<typeof tint>
/** What every film tells the panel beside it. */
export interface Shot { mode: string; done: boolean }

export interface Pen {
  c: Colours
  /** the canvas is narrow: use short words */
  small: boolean
  /** Writes a word at a point of the scene, for this picture only. */
  word(id: string, text: string, at: Vector3, colour?: Color, dx?: number, dy?: number): void
}
export interface Kit {
  root: Group
  /** Boxes that glide to their places. `exact`: they stand where they are put, for things that move by themselves. */
  boxes(n: number, radius?: number, exact?: boolean): Cells
  balls(n: number, exact?: boolean): Cells
  drums(n: number, exact?: boolean): Cells
  line(points: Vector3[], radius?: number): Trail
}
export interface Film<S extends object> {
  modes: string[]
  view: Partial<StageOptions> & { fit: [number, number] }
  /** seconds from the start to the result */
  length(mode: string): number
  /** seconds to rest on the result */
  rest?: number
  /** the mode for people who prefer less motion */
  still: string
  /** the moment that says most, for people who prefer less motion; without it the result is shown */
  stillAt?(mode: string): number
  /** how fast the boxes glide */
  speed?: number
  /** Builds the bodies. What it returns draws the picture at `t` seconds and says what the panel shows. */
  build(kit: Kit): (mode: string, t: number, pen: Pen) => S
}

export const v = (x: number, y: number, z: number) => new Vector3(x, y, z)
export const mix = (a: Color, b: Color, t: number) => new Color().copy(a).lerp(b, t)
/** 0 before `a`, 1 after `b`. */
export const part = (t: number, a: number, b: number) => Math.min(1, Math.max(0, (t - a) / (b - a)))
export const arc = (a: Vector3, b: Vector3, lift: number, n = 24) => Array.from({ length: n + 1 }, (_, i) => a.clone().lerp(b, i / n).add(v(0, Math.sin((i / n) * Math.PI) * lift, 0)))
/** The same random numbers at every visit. */
export function dice(seed: number) {
  let s = seed
  return () => { s = (s + 0x6d2b79f5) | 0; let r = Math.imul(s ^ (s >>> 15), 1 | s); r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r; return ((r ^ (r >>> 14)) >>> 0) / 4294967296 }
}

/** A scene that is a short film with a few versions: each version plays, rests on its result, and then the next one starts, until the reader picks one. */
export function film<S extends object>(f: Film<S>) {
  return (host: HTMLElement, o: OptimOptions<S & Shot>): OptimControls => {
    let still = o.still, playing = !still, mode = still ? f.still : f.modes[0], t = 0, rest = 0, chosen = false, told = ''
    const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.4, pitch: 0.42, pitchRange: [-0.1, 1.3], ...f.view }), { root } = stage
    const glide: Cells[] = [], exact: Cells[] = [], lines: Trail[] = []
    const add = (n: number, radius: number, here: boolean, shape?: BufferGeometry) => { const x = new Cells(root, n, radius, shape); (here ? exact : glide).push(x); return x }
    const draw = f.build({
      root,
      boxes: (n, radius = 0.1, here = false) => add(n, radius, here),
      balls: (n, here = false) => add(n, 0, here, new SphereGeometry(0.5, 16, 12)),
      drums: (n, here = false) => add(n, 0, here, new CylinderGeometry(0.5, 0.5, 1, 32)),
      line: (points, radius = 0.01) => { const l = new Trail(points, radius); root.add(l.mesh); lines.push(l); return l },
    })
    const words = new Map<string, HTMLElement>()
    let now: { id: string; at: Vector3; dx: number; dy: number }[] = []
    o.labels.replaceChildren()
    const pen: Pen = {
      c: tint(stage),
      small: false,
      word(id, text, at, colour = pen.c.text, dx = 0, dy = 0) {
        let el = words.get(id)
        if (!el) { el = tag(''); words.set(id, el); o.labels.append(el) }
        if (el.textContent !== text) el.textContent = text
        el.style.fontSize = pen.small ? '12.5px' : '13.5px'
        el.style.color = `#${colour.getHexString()}`
        paint(el, colour)
        now.push({ id, at, dx, dy })
      },
    }
    const end = () => f.length(mode)
    function show() {
      now = []
      pen.small = stage.width < 400
      const s = { mode, done: t >= end(), ...draw(mode, Math.min(t, end()), pen) }, line = JSON.stringify(s)
      if (line !== told) { told = line; o.onStatus(s) }
      exact.forEach((x) => x.jump())
      if (still) glide.forEach((x) => x.jump())
      words.forEach((el, id) => { el.style.opacity = now.some((w) => w.id === id) ? '1' : '0' })
    }
    function begin(next = mode) {
      mode = next
      t = still ? (f.stillAt?.(mode) ?? end()) : 0
      rest = 0
      show()
      stage.invalidate()
    }
    const swing = { t: 0 }
    function update(dt: number) {
      let busy = playing || stage.dragging
      if (playing) {
        if (t < end()) { t += dt; show() }
        else if ((rest += dt) > (f.rest ?? 3.5)) begin(chosen ? mode : f.modes[(f.modes.indexOf(mode) + 1) % f.modes.length])
        sway(stage, dt, swing)
      }
      for (const x of glide) busy = x.move(dt || 1 / 60, f.speed ?? 12) || busy
      root.rotation.set(stage.pitch, stage.yaw, 0)
      root.updateMatrixWorld()
      now.forEach((w) => pin(words.get(w.id)!, stage, w.at, w.dx, w.dy))
      return busy
    }
    begin()
    stage.start((dt) => update(Math.max(0, dt)), () => { pen.c = tint(stage); show() })
    return {
      again() { begin() },
      choose(next) { chosen = true; begin(next) },
      setPlaying(on) { const was = still; playing = on; still = o.still && !on; if (on && (was || t >= end())) begin(); stage.invalidate() },
      dispose() { lines.forEach((l) => l.dispose()); stage.dispose(); o.labels.replaceChildren() },
    }
  }
}
