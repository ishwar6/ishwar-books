import { BoxGeometry, Color, Vector3 } from 'three'
import { approach, Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { LENGTHS, ONE_MEMORY, PER_TOKEN, pileSides, size, type Blend } from './part4'

/** `n`: tokens in the text so far. */
export interface MixedStatus { blend: Blend; n: number; done: boolean }
const SLOTS = 4, SIDE = 8, ALL = SIDE ** 3, GAP = 1.25, FLOOR = -0.86, WIDTH = 3.3, LARGEST = 0.34

/** One block of four layers. Every brick is 1 MiB, so the volume of a layer is its memory. A memory layer is one brick for ever; a list is a pile that doubles with the text. */
export function createMixedScene(host: HTMLElement, o: OptimOptions<MixedStatus>): OptimControls {
  let still = o.still, playing = !still, blend: Blend = 'mixed', at = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: 0.42, pitch: 0.3, pitchRange: [0, 1.3], fit: [1.95, 1.24] }), { root } = stage
  const bricks = new Cells(root, SLOTS * ALL, 0.05), pads = new Cells(root, SLOTS, 0.02)
  bricks.mesh.geometry.dispose()
  bricks.mesh.geometry = new BoxGeometry(1, 1, 1)   // thousands of bricks: plain boxes are enough
  const small = tag('', 'is-focus'), large = tag('', 'is-focus')
  o.labels.replaceChildren(small, large)
  const spot = [new Vector3(), new Vector3()], goal = [new Vector3(), new Vector3()]
  const n = () => LENGTHS[at], last = () => at === LENGTHS.length - 1
  const report = () => o.onStatus({ blend, n: n(), done: last() })

  function place() {
    const c = tint(stage), pad = new Color().copy(c.muted).lerp(c.bg, 0.78), amount = (n() * PER_TOKEN) / ONE_MEMORY, pile = pileSides(amount)
    const listed = (s: number) => blend === 'lists' || s === SLOTS - 1, wide = (s: number) => (listed(s) ? pile.wide : 1)
    const total = [0, 1, 2, 3].reduce((w, s) => w + wide(s), 0) + GAP * (SLOTS - 1)
    const u = Math.min(LARGEST, WIDTH / (total + pile.deep * 0.5)), front = (pile.deep * u) / 2
    let x = (-total * u) / 2
    for (let s = 0; s < SLOTS; s++) {
      const list = listed(s), w = wide(s), deep = list ? pile.deep : 1, high = list ? pile.high : 1
      pads.set(s, x + (w * u) / 2, FLOOR - 0.02, front - (deep * u) / 2, (w + 0.5) * u, 0.025, (deep + 0.5) * u, pad)
      for (let i = 0; i < ALL; i++) {
        const a = i % SIDE, b = Math.floor(i / SIDE) % SIDE, h = Math.floor(i / SIDE / SIDE), id = s * ALL + i
        if (a >= w || b >= deep || h >= high) { bricks.hide(id); continue }
        const tall = Math.min(1, high - h)
        bricks.set(id, x + (a + 0.5) * u, FLOOR + (h + tall / 2) * u, front - (b + 0.5) * u, u * 0.93, u * tall * 0.93, u * 0.93, list ? c.blue : c.green)
      }
      if (s === 0) goal[0].set(x + (w * u) / 2, FLOOR, front + u * 0.3)
      if (s === 3) goal[1].set(blend === 'lists' ? 0 : x + (w * u) / 2, FLOOR + high * u, blend === 'lists' ? 0 : front - (deep * u) / 2)
      x += (w + GAP) * u
    }
    const each = size(n() * PER_TOKEN)
    small.textContent = blend === 'lists' ? '' : `3 memory layers: ${size(ONE_MEMORY)} each`
    large.textContent = blend === 'lists' ? `4 attention layers: ${each} each` : `attention layer: ${each}`
    small.style.opacity = blend === 'lists' ? '0' : '1'
    paint(small, c.green)
    paint(large, c.blue)
    if (still) { bricks.jump(); pads.jump(); spot.forEach((v, i) => v.copy(goal[i])) }
  }
  function begin(next: Blend) {
    blend = next
    at = still ? LENGTHS.length - 1 : 0
    clock = 0
    place()
    spot.forEach((v, i) => v.copy(goal[i]))
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      clock += dt
      // the moment when both are equal stays longer
      if (!last() && clock > (n() * PER_TOKEN === ONE_MEMORY ? 2.2 : 0.95)) { clock = 0; at++; place(); report() }
      sway(stage, dt, swing, 0.07)
    }
    const k = dt || 1 / 60
    busy = bricks.move(k, 7) || busy
    busy = pads.move(k, 7) || busy
    spot.forEach((v, i) => { if (v.distanceTo(goal[i]) > 0.002) { v.lerp(goal[i], approach(k, 7)); busy = true } })
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(small, stage, spot[0], 40, 26)
    pin(large, stage, spot[1], 0, -34)
    return busy
  }
  begin('mixed')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(blend) },
    choose(m) { begin(m as Blend) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
