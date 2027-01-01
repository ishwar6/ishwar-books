import { Color, CylinderGeometry, Group, Mesh, MeshBasicMaterial, Vector3 } from 'three'
import { ease, Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { HEADS, startOf, WEIGHT } from './part2'

/** `merged`: the old pairs of a group have become one. */
export interface GroupsStatus { pairs: number; merged: boolean; done: boolean }
const WIDE = 0.46, TOP = 0.62, LOW = -0.42, WAIT = 1.3, SLIDE = 1.5, ASK = 1.9, END = WAIT + SLIDE + ASK
const X = (h: number) => (h - (HEADS - 1) / 2) * WIDE
const up = new Vector3(0, 1, 0)

/** Eight query heads above, key/value pairs below. The old pairs of a group slide together and become one. */
export function createGroupsScene(host: HTMLElement, o: OptimOptions<GroupsStatus>): OptimControls {
  let still = o.still, playing = !still, pairs = 4, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: -0.24, pitch: 0.2, pitchRange: [-0.1, 1.2], fit: [1.98, 1.12] }), { root } = stage
  const heads = new Cells(root, HEADS, 0.3), store = new Cells(root, HEADS * 2, 0.12), asks = new Cells(root, HEADS, 0.45)
  const rod = new CylinderGeometry(1, 1, 1, 8), ink = new MeshBasicMaterial(), lines = new Group(), rods = WEIGHT.map(() => new Mesh(rod, ink))
  lines.add(...rods)
  root.add(lines)
  const names = WEIGHT.map((_, h) => tag(String(h))), numbers = WEIGHT.map(() => tag('')), top = tag('query heads', 'is-focus'), low = tag('', 'is-focus')
  o.labels.replaceChildren(...names, ...numbers, top, low)
  const merged = () => clock >= WAIT + SLIDE * 0.8, done = () => clock >= END
  const report = () => o.onStatus({ pairs, merged: merged(), done: done() })
  const size = () => HEADS / pairs, group = (h: number) => Math.floor(h / size())
  /** Where the pair of head h stands now: first under its own head, then in the middle of its group. */
  const at = (h: number) => { const mid = X(group(h) * size()) + ((size() - 1) / 2) * WIDE; return X(h) + (mid - X(h)) * ease((clock - WAIT) / SLIDE) }
  const from = new Vector3(), to = new Vector3()

  function place() {
    const c = tint(stage), one = merged()
    ink.color.copy(c.amber).lerp(c.bg, 0.35)
    for (let h = 0; h < HEADS; h++) {
      heads.set(h, X(h), TOP, 0, 0.3, 0.26, 0.26, c.amber)
      const first = h % size() === 0, x = at(h)
      for (let s = 0; s < 2; s++) {
        if (one && !first) store.hide(h * 2 + s)
        else store.set(h * 2 + s, x + (s ? 0.1 : -0.1), LOW, (h % size()) * -0.006, 0.18, 0.34, 0.3, s ? c.violet : c.blue)
      }
      from.set(X(h), TOP - 0.14, 0)
      to.set(x, LOW + 0.19, 0)
      rods[h].position.copy(from).add(to).multiplyScalar(0.5)
      rods[h].quaternion.setFromUnitVectors(up, to.clone().sub(from).normalize())
      rods[h].scale.set(0.011, from.distanceTo(to), 0.011)
      const t = (clock - WAIT - SLIDE) / (ASK * 0.75)
      if (!still && t > 0.02 && t < 1) { from.lerp(to, ease(t)); asks.set(h, from.x, from.y, 0, 0.1, 0.1, 0.1, c.amber) } else asks.hide(h)
      numbers[h].textContent = one ? String(+startOf(group(h), pairs).toFixed(2)) : String(WEIGHT[h])
      numbers[h].style.opacity = pairs < HEADS && (one ? !first : clock > WAIT + SLIDE * 0.25) ? '0' : '1'   // numbers that slide into each other cannot be read
      numbers[h].style.color = `#${(one && pairs < HEADS ? c.green : c.text).getHexString()}`
      names[h].style.color = `#${c.text.getHexString()}`
    }
    low.textContent = one ? (pairs === 1 ? '1 key and 1 value' : `${pairs} keys and ${pairs} values`) : 'the finished model: 8 pairs'
    paint(top, c.amber)
    paint(low, c.text)
    for (const cells of [heads, store, asks]) if (still) cells.jump()
  }
  function begin(next: number) {
    pairs = next
    clock = still ? END : 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      const before = [merged(), done()].join()
      clock += dt
      if ([merged(), done()].join() !== before) report()
      place()
      sway(stage, dt, swing, 0.03)
    }
    const k = dt || 1 / 60
    busy = heads.move(k, 9) || busy
    busy = store.move(k, 18) || busy
    busy = asks.move(k, 22) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    for (let h = 0; h < HEADS; h++) {
      pin(names[h], stage, new Vector3(X(h), TOP + 0.14, 0), 0, -10)
      pin(numbers[h], stage, new Vector3(at(h), LOW - 0.18, 0.16), 0, 16)
    }
    pin(top, stage, new Vector3(0, TOP + 0.14, 0), 0, -40)
    pin(low, stage, new Vector3(0, LOW - 0.18, 0.16), 0, 50)
    return busy
  }
  begin(4)
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(pairs) },
    choose(mode) { begin(Number(mode)) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && done()) begin(pairs); stage.invalidate() },
    dispose() { lines.removeFromParent(); rod.dispose(); ink.dispose(); stage.dispose(); o.labels.replaceChildren() },
  }
}
