import { BoxGeometry, EdgesGeometry, LineBasicMaterial, LineSegments, Vector3 } from 'three'
import { ease, Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { DRAWS, NAMES, TEACHER } from './r1_6'

export interface SamplesStatus { n: number; done: boolean }
const FLOOR = -0.8, TALL = 1.9, W = 0.5, X = [-0.85, 0, 0.85], TIME = 2.2, SIDE = 5

/** Tokens fall from the teacher into three frames. A frame is the teacher's probability; the pile in it is the share of the samples. */
export function createSamplesScene(host: HTMLElement, o: OptimOptions<SamplesStatus>): OptimControls {
  let still = o.still, playing = !still, n = 10, clock = still ? TIME : 0, told = false
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.36, pitch: 0.22, pitchRange: [0, 1.1], fit: [1.6, 1.4] }), { root } = stage
  // one layer of a pile is SIDE x SIDE small cubes for large n, one slab for n = 10
  const cubes = new Cells(root, 1000, 0.08), frames = TEACHER.map((p, i) => {
    const f = new LineSegments(new EdgesGeometry(new BoxGeometry(W + 0.05, p * TALL, W + 0.05)), new LineBasicMaterial())
    f.position.set(X[i], FLOOR + (p * TALL) / 2, 0)
    root.add(f)
    return f
  })
  const tops = NAMES.map(() => tag('', 'is-focus')), names = NAMES.map((t, i) => tag(`${t}: ${TEACHER[i]}`))
  o.labels.replaceChildren(...tops, ...names)
  const done = () => clock >= TIME
  const report = () => o.onStatus({ n, done: done() })
  /** The token order of the fall: the three piles grow together, in proportion. */
  let order: [number, number][] = []
  const sizeOf = () => n === 10 ? { a: 1, layer: 1 } : n === 100 ? { a: 2, layer: 4 } : { a: SIDE, layer: SIDE * SIDE }

  function place() {
    const c = tint(stage), col = [c.blue, c.amber, c.violet], { a, layer } = sizeOf(), unit = TALL / n
    const shown = Math.round(n * ease(Math.min(1, clock / TIME)))
    for (let i = 0; i < 1000; i++) {
      if (i >= n || i >= shown) { cubes.hide(i); continue }
      const [k, at] = order[i], inLayer = at % layer, w = W / a, h = unit * layer, count = DRAWS[n][k], y = Math.floor(at / layer) * h
      // the last layer may be part full: its pieces are lower, so the volume of a pile is its exact share
      const rest = count % layer, top = rest && at >= count - rest, cells = top ? rest : layer, thin = h * (cells / layer)
      const span = top ? W / cells : w
      const x = top ? X[k] - W / 2 + (inLayer + 0.5) * span : X[k] - W / 2 + (inLayer % a + 0.5) * w, z = top ? 0 : -W / 2 + (Math.floor(inLayer / a) + 0.5) * w
      cubes.set(i, x, FLOOR + y + thin / 2, z, span * 0.93, thin * 0.9, top ? W * 0.93 : w * 0.93, col[k])
    }
    const counts = [0, 0, 0]
    for (let i = 0; i < shown; i++) counts[order[i][0]]++
    tops.forEach((el, k) => { el.textContent = String(counts[k]); paint(el, col[k]) })
    names.forEach((el) => paint(el, c.text))
    frames.forEach((f) => f.material.color.copy(c.text))
  }
  function begin(next: number) {
    n = next
    clock = still ? TIME : 0
    told = false
    const left = [...DRAWS[n]], used = [0, 0, 0]
    order = Array.from({ length: n }, () => {
      const k = [0, 1, 2].reduce((b, j) => (left[j] / DRAWS[n][j] > left[b] / DRAWS[n][b] + 1e-9 ? j : b), 0)
      left[k]--
      return [k, used[k]++] as [number, number]
    })
    for (let i = 0; i < 1000; i++) cubes.hide(i)
    if (still) told = true
    place()
    cubes.jump()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }, at = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      if (!done()) { clock += dt; place() }
      if (done() && !told) { told = true; report() }
      sway(stage, dt, swing, 0.05)
    }
    busy = cubes.move(dt || 1 / 60, 12) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    tops.forEach((el, k) => pin(el, stage, at.set(X[k], FLOOR + Math.max(TEACHER[k], DRAWS[n][k] / n) * TALL, 0), 0, -20))
    names.forEach((el, k) => pin(el, stage, at.set(X[k], FLOOR, W / 2), 0, 22))
    return busy
  }
  begin(still ? 1000 : 10)
  stage.start((dt) => update(Math.max(0, dt)), () => { place(); if (still) cubes.jump() })
  return {
    again() { begin(n) },
    choose(mode) { begin(Number(mode)) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
