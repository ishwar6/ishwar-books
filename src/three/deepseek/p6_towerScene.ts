import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { GENS, ORDER, slabs, type Gen } from './p6'

export interface TowerStatus { gen: Gen; done: boolean }
const MAX = 95, T = 0.0138, FLOOR = -0.68, SIDE = 0.92, HOLD = 1.9
const Y = (l: number) => FLOOR + (l + 0.5) * T

/** The memory of one token of context: one slab for each layer. The area of a slab is the bytes that layer stores. */
export function createTowerScene(host: HTMLElement, o: OptimOptions<TowerStatus>): OptimControls {
  let still = o.still, playing = !still, tour = !still, gen: Gen = still ? 'v41' : 'g67', clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.55, pitch: 0.32, pitchRange: [-0.1, 1.2], fit: [0.98, 0.88] }), { root } = stage
  const cells = new Cells(root, MAX, 0.1)
  const name = tag('', 'is-focus'), size = tag('', 'is-focus')
  o.labels.replaceChildren(name, size)
  const report = () => o.onStatus({ gen, done: !tour })

  function place() {
    const c = tint(stage), ghost = new Color().copy(c.muted).lerp(c.bg, 0.45), list = slabs(gen)
    const colour = { kv: c.blue, mla: c.violet, csa: c.amber, hca: c.green, full: c.pink, none: ghost }
    for (let l = 0; l < MAX; l++) {
      const s = list[l]
      if (!s) { cells.hide(l); continue }
      const w = s.bytes ? Math.max(0.04, SIDE * Math.sqrt(s.bytes / 4096)) : 0.03
      cells.set(l, 0, Y(l), 0, w, T * (s.bytes ? 0.84 : 0.4), w, colour[s.kind])
    }
    name.textContent = `${GENS[gen].name}, ${GENS[gen].year}`
    size.textContent = `${GENS[gen].bytes.toLocaleString('en-US')} bytes`
    paint(name, c.text)
    paint(size, gen === 'v41' ? c.pink : c.amber)
    if (still) cells.jump()
  }
  function begin(next: Gen, touring: boolean) {
    gen = next
    tour = touring
    clock = 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = (playing && tour) || stage.dragging
    if (playing && tour) {
      clock += dt
      if (clock >= HOLD) {
        const at = ORDER.indexOf(gen)
        begin(ORDER[Math.min(ORDER.length - 1, at + 1)], at + 1 < ORDER.length - 1)
      }
    }
    if (playing) sway(stage, dt, swing)
    busy = cells.move(dt || 1 / 60, 5) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(name, stage, new Vector3(0, Y(GENS[gen].layers) + 0.02, 0), 0, -18)
    pin(size, stage, new Vector3(0, FLOOR, 0), 0, 22)
    return busy
  }
  begin(gen, tour)
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(still ? 'v41' : 'g67', !still) },
    choose(mode) { begin(mode as Gen, false) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
