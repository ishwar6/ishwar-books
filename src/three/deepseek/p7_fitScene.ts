import { BoxGeometry, EdgesGeometry, LineBasicMaterial, LineSegments, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { fits, MACHINES, MODELS, need, SHARE, type ModelId } from './p7'

export interface FitStatus { model: ModelId; file: number; done: boolean }
/** Volume is memory: the side of a cube is K times the cube root of its GB. */
const K = 0.07, side = (gb: number) => K * Math.cbrt(gb), FLOOR = -0.42, GAP = 0.1, BLOCK = -1.56, SETTLE = 0.9
const SIDES = MACHINES.map((m) => side(m.gb))
const XS: number[] = []
SIDES.reduce((x, s) => { XS.push(x + s / 2); return x + s + GAP }, -1.02)

/** The memory a model needs as one block, beside five machines drawn to the same scale. A copy sits inside every machine it fits. */
export function createFitScene(host: HTMLElement, o: OptimOptions<FitStatus>): OptimControls {
  let still = o.still, playing = !still, model: ModelId = 'v3', file = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.3, pitch: 0.22, pitchRange: [-0.05, 1.1], fit: [2.06, 0.74] }), { root } = stage
  const cells = new Cells(root, 1 + MACHINES.length, 0.04)
  const wires = SIDES.map((s, i) => {
    const w = new LineSegments(new EdgesGeometry(new BoxGeometry(s, s, s)), new LineBasicMaterial())
    w.position.set(XS[i], FLOOR + s / 2, 0)
    root.add(w)
    return w
  })
  const names = MACHINES.map((m) => tag(m.tag)), needs = tag('', 'is-focus')
  o.labels.replaceChildren(...names, needs)
  const done = () => clock >= SETTLE
  const report = () => o.onStatus({ model, file, done: done() })

  function place() {
    const c = tint(stage), gb = need(model, file), s = side(gb), ok = fits(model, file)
    cells.set(0, BLOCK, FLOOR + s / 2, 0, s, s, s, c.blue)
    MACHINES.forEach((_, i) => {
      // inside a machine the copy shows the share that is used, so it never pokes through the frame
      const inner = Math.min(s, SIDES[i] * Math.cbrt(SHARE))
      if (ok[i]) cells.set(1 + i, XS[i], FLOOR + inner / 2, 0, inner, inner, inner, c.green)
      else cells.hide(1 + i)
      wires[i].material.color.copy(ok[i] ? c.green : c.muted)
      names[i].style.opacity = ok[i] ? '1' : '0.5'
      paint(names[i], ok[i] ? c.green : c.text)
    })
    needs.textContent = `needs ${gb.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 })} GB`
    paint(needs, c.blue)
    if (still) cells.jump()
  }
  function begin(m: ModelId, f: number) {
    model = m
    file = Math.min(f, MODELS[m].files.length - 1)
    clock = still ? SETTLE : 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = stage.dragging
    if (playing) {
      const before = done()
      clock += dt
      if (done() !== before) report()
      if (!done()) busy = true
      sway(stage, dt, swing)
      busy = busy || !stage.still
    }
    busy = cells.move(dt || 1 / 60, 6) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    names.forEach((el, i) => pin(el, stage, new Vector3(XS[i], FLOOR - 0.03, SIDES[i] / 2), 0, i === 1 ? 38 : 18))
    pin(needs, stage, new Vector3(BLOCK, FLOOR + side(need(model, file)), 0), 0, -18)
    return busy
  }
  begin('v3', 0)
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(model, file) },
    choose(mode) {
      const [kind, value] = mode.split(':')
      if (kind === 'm') begin(value as ModelId, 0)
      else begin(model, +value)
    },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
