import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { D, keyOf, valueOf } from './part4'

export type Length = '8' | '24'
export interface FoldStatus { words: number; of: number; done: boolean }
const MAX = 24, LIST = -0.98, MEM = 0.92, FLOOR = -0.62, C = 0.27
const mx = (c: number) => MEM + (c - (D - 1) / 2) * C, mz = (r: number) => (r - (D - 1) / 2) * C

/** Left: a list that keeps the key and the value of every word. Right: one matrix that every word is added into. */
export function createFoldScene(host: HTMLElement, o: OptimOptions<FoldStatus>): OptimControls {
  let still = o.still, playing = !still, of = 8, words = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.3, pitch: 0.34, pitchRange: [0, 1.3], fit: [1.82, 1.2] }), { root } = stage
  const list = new Cells(root, MAX * D * 2, 0.1), base = new Cells(root, D * D, 0.08), plate = new Cells(root, D * D, 0.1)
  const left = tag('list', 'is-focus'), right = tag('memory S', 'is-focus'), fresh = tag('key × value', 'is-focus')
  o.labels.replaceChildren(left, right, fresh)
  const wait = () => (of === 8 ? 1.25 : 0.5)
  const report = () => o.onStatus({ words, of, done: words >= of && clock >= wait() })

  function place() {
    const c = tint(stage), shade = (k: Color, much: number) => new Color().copy(k).lerp(c.bg, (1 - much) * 0.75)
    // while a plate is on its way down, the matrix below still shows the sum without it
    const landed = still || clock > wait() * 0.55 ? words : words - 1, sum = new Array<number>(D * D).fill(0)
    for (let i = 0; i < landed; i++) { const k = keyOf(i), v = valueOf(i); for (let r = 0; r < D; r++) for (let s = 0; s < D; s++) sum[r * D + s] += k[r] * v[s] }
    for (let i = 0; i < MAX; i++) {
      const k = keyOf(i), v = valueOf(i), step = of === 8 ? 0.085 : 0.066, y = FLOOR + 0.06 + i * step
      for (let d = 0; d < D; d++) {
        const key = i * D * 2 + d, val = key + D
        if (i < words) {
          const hot = i === words - 1 && words < of
          list.set(key, LIST - 0.62 + d * 0.14, y, 0, 0.125, step * 0.82, 0.3, hot ? c.amber : shade(c.blue, k[d]))
          list.set(val, LIST + 0.06 + d * 0.14, y, 0, 0.125, step * 0.82, 0.3, hot ? c.amber : shade(c.violet, v[d]))
        } else { list.hide(key); list.hide(val) }
      }
    }
    const k = keyOf(Math.max(0, words - 1)), v = valueOf(Math.max(0, words - 1)), high = of === 8 ? 0.15 : 0.06
    for (let r = 0; r < D; r++) for (let s = 0; s < D; s++) {
      const id = r * D + s, h = 0.05 + sum[id] * high, up = FLOOR + 1.35
      base.set(id, mx(s), FLOOR + h / 2, mz(r), C * 0.88, h, C * 0.88, shade(c.green, 0.45 + 0.55 * Math.min(1, (sum[id] * high) / 0.7)))
      if (!still && words > 0 && landed < words) plate.set(id, mx(s), clock < wait() * 0.25 ? up : FLOOR + h, mz(r), C * 0.7, 0.05 + k[r] * v[s] * high, C * 0.7, c.amber)
      else plate.hide(id)
    }
    paint(left, c.blue); paint(right, c.green); paint(fresh, c.amber)
    fresh.style.opacity = !still && words > 0 && landed < words ? '1' : '0'
    if (still) for (const cells of [list, base, plate]) cells.jump()
  }
  function begin(next: number) {
    of = next
    words = still ? of : 1
    clock = still ? wait() : 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      const before = clock >= wait()
      clock += dt
      if (words < of && clock >= wait()) { words++; clock = 0; report() }
      else if (!before && clock >= wait()) report()
      place()
      sway(stage, dt, swing)
    }
    const k = dt || 1 / 60
    busy = list.move(k, 9) || busy
    busy = base.move(k, 7) || busy
    busy = plate.move(k, of === 8 ? 6 : 12) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(left, stage, new Vector3(LIST - 0.06, FLOOR, 0.2), 0, 20)
    pin(right, stage, new Vector3(MEM, FLOOR, 0.6), 0, 18)
    pin(fresh, stage, new Vector3(MEM, FLOOR + 1.62, 0), 0, -8)
    return busy
  }
  begin(8)
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(of) },
    choose(mode) { begin(Number(mode)) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
