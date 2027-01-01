import { BoxGeometry, Color, InstancedMesh, Matrix4, Mesh, MeshBasicMaterial, MeshStandardMaterial, PlaneGeometry, Quaternion, SphereGeometry, Vector3, DoubleSide } from 'three'
import { approach, Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { DRAW, SIZES, softmax, type Size } from './part6'

/** `there`: the picture stands at the size d, and is not on its way to it. */
export interface SpreadStatus { d: Size; there: boolean; done: boolean }
const SIDE = 8, GAP = 0.185, MID = [-0.93, 0.93], HIGH = 0.82 / (Math.max(...DRAW.map(Math.abs)) * 32), R = 0.21, HOLD = 1.1
const X = (i: number) => ((i % SIDE) - (SIDE - 1) / 2) * GAP, Z = (i: number) => (Math.floor(i / SIDE) - (SIDE - 1) / 2) * GAP
const winner = DRAW.indexOf(Math.max(...DRAW)), log = (d: Size) => Math.log(Number(d))

/** The same 64 scores twice. Height of a bar: the score. Volume of a ball: the share that softmax gives to the key. */
export function createSpreadScene(host: HTMLElement, o: OptimOptions<SpreadStatus>): OptimControls {
  let still = o.still, playing = !still, aim = 0, last = SIZES.length - 1, wait = 0, now = log(SIZES[0]), there = false, done = false
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.14, pitch: 0.36, pitchRange: [-0.1, 1.3], fit: [1.95, 1.3] }), { root } = stage
  root.position.y = -0.18
  const n = DRAW.length, bars = new InstancedMesh(new BoxGeometry(1, 1, 1), new MeshStandardMaterial({ roughness: 0.55 }), n * 2), balls = new InstancedMesh(new SphereGeometry(1, 24, 16), new MeshStandardMaterial({ roughness: 0.35 }), n * 2)
  const sheet = new PlaneGeometry(SIDE * GAP + 0.06, SIDE * GAP + 0.06)
  const floors = MID.map((x) => { const m = new Mesh(sheet, new MeshBasicMaterial({ transparent: true, opacity: 0.3, side: DoubleSide, depthWrite: false })); m.rotation.x = -Math.PI / 2; m.position.x = x; root.add(m); return m })
  bars.frustumCulled = balls.frustumCulled = false
  root.add(bars, balls)
  const names = [tag('not divided', 'is-focus'), tag('divided by √d', 'is-focus')], tops = [tag('', 'is-focus'), tag('', 'is-focus')], size = tag('', 'is-focus')
  o.labels.replaceChildren(...names, ...tops, size)
  const m = new Matrix4(), q = new Quaternion(), p = new Vector3(), s = new Vector3(), tip = [new Vector3(), new Vector3()]
  let red = new Color()
  const report = () => o.onStatus({ d: SIZES[aim], there, done })

  function draw() {
    const root = Math.exp(now / 2)
    MID.forEach((mid, f) => {
      const score = DRAW.map((z) => (f ? z : z * root)), a = softmax(score)
      score.forEach((v, i) => {
        const h = v * HIGH, r = R * Math.cbrt(a[i]), id = f * n + i
        bars.setMatrixAt(id, m.compose(p.set(mid + X(i), h / 2, Z(i)), q, s.set(0.1, Math.max(0.004, Math.abs(h)), 0.1)))
        balls.setMatrixAt(id, m.compose(p.set(mid + X(i), Math.max(0, h) + r, Z(i)), q, s.setScalar(Math.max(1e-4, r))))
        if (i === winner) tip[f].set(mid + X(i), Math.max(0, h) + r * 2, Z(i))
      })
      tops[f].textContent = `top share ${(a[winner] * 100).toFixed(1)}%`
      paint(tops[f], a[winner] > 0.5 ? red : tint(stage).green)
    })
    bars.instanceMatrix.needsUpdate = balls.instanceMatrix.needsUpdate = true
    size.textContent = `d = ${Math.round(Math.exp(now)).toLocaleString('en-US')}`
  }
  function colours() {
    const c = tint(stage)
    red = new Color(stage.palette.light ? '#c62f2f' : '#ff7b72')
    bars.material.color.copy(c.blue)
    balls.material.color.copy(c.green)
    floors.forEach((f) => f.material.color.copy(c.muted))
    names.forEach((t) => paint(t, c.text))
    paint(size, c.text)
    draw()
  }
  /** Walks from one size to another, and stops for a moment at each size between them. */
  function begin(from: number, to: number) {
    aim = still ? to : from
    last = to
    wait = 0
    done = there = still
    if (still) now = log(SIZES[to])
    report()
    draw()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    const gap = log(SIZES[aim]) - now
    if (playing && Math.abs(gap) > 0.003) { now += gap * approach(dt || 1 / 60, 3.2); draw() }
    else if (playing && !done) {
      now = log(SIZES[aim])
      draw()
      if (!there) { there = true; report() }
      if (aim === last) { done = true; report() } else if ((wait += dt) > HOLD) { wait = 0; aim += Math.sign(last - aim); there = false; report() }
    }
    if (playing) sway(stage, dt, swing)
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    names.forEach((t, f) => pin(t, stage, new Vector3(MID[f], -0.1, (SIDE / 2) * GAP), 0, 48))
    pin(tops[0], stage, tip[0], 0, -18)
    pin(tops[1], stage, new Vector3(MID[1], 0.3, (-SIDE / 2) * GAP), 0, -18)
    pin(size, stage, new Vector3(0, 1.25, 0), 0, -8)
    return playing || stage.dragging
  }
  begin(0, last)
  stage.start((dt) => update(Math.max(0, dt)), colours)
  return {
    again() { now = log(SIZES[0]); begin(0, SIZES.length - 1) },
    choose(mode) { const k = SIZES.indexOf(mode as Size); begin(k, k) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
