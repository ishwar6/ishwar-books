import { Color, Mesh, MeshStandardMaterial, Vector3 } from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { FACT, frames, LINE, type Frame, type Rule } from './part2'

/** `stored`: tokens on the shelf now. `done`: the question has looked for the fact. */
export interface ForgetStatus { rule: Rule; read: number; stored: number; step: Frame['step'] | 'ask'; done: boolean }
const N = LINE.length, SHELF = -0.12, SIZE = 0.25, ASK = 1.5
const X = (i: number) => (i - (N - 1) / 2) * 0.335
const TIME = { read: 0.42, drop: 0.46, vote: 1.5 }

/** Tokens arrive on a shelf with room for six. The rule decides which one falls. At the end the question looks for the fact. */
export function createForgetScene(host: HTMLElement, o: OptimOptions<ForgetStatus>): OptimControls {
  let still = o.still, playing = !still, rule: Rule = 'window', film = frames(rule), at = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.3, pitch: 0.22, pitchRange: [-0.1, 1.2], fit: [2.12, 1.0] }), { root } = stage
  const tokens = new Cells(root, N, 0.14), towers = new Cells(root, N, 0.1), eye = new Cells(root, 1, 0.45)
  const plate = new Mesh(new RoundedBoxGeometry(N * 0.335 + 0.1, 0.04, 0.5, 2, 0.02), new MeshStandardMaterial({ roughness: 0.8 }))
  plate.position.y = SHELF - 0.03
  root.add(plate)
  const names = LINE.map((t) => tag(t, 'is-focus')), end = tag('', 'is-focus'), pool = tag('dropped')
  o.labels.replaceChildren(...names, end, pool)
  const asking = () => at >= film.length, done = () => asking() && clock >= ASK
  const report = () => {
    const f = film[Math.min(at, film.length - 1)]
    o.onStatus({ rule, read: f.arrived, stored: f.kept.filter(Boolean).length, step: asking() ? 'ask' : f.step, done: done() })
  }

  function place() {
    const c = tint(stage), ghost = new Color().copy(c.muted).lerp(c.bg, 0.55), f = film[Math.min(at, film.length - 1)], found = f.kept[FACT]
    ;(plate.material as MeshStandardMaterial).color.copy(c.muted).lerp(c.bg, 0.72)
    for (let i = 0; i < N; i++) {
      const here = i < f.arrived, kept = here && f.kept[i], lost = done() && i === FACT && !kept
      if (!here) tokens.hide(i)
      else if (kept) tokens.set(i, X(i), SHELF + SIZE / 2, 0, SIZE, SIZE, SIZE, i === FACT ? c.green : c.blue)
      else tokens.set(i, X(i), SHELF - 0.5, 0.1, SIZE * 0.55, SIZE * 0.55, SIZE * 0.55, lost ? c.pink : ghost)
      const h = kept ? f.tower[i] * 0.17 : 0
      h > 0.01 ? towers.set(i, X(i), SHELF + SIZE + h / 2 + 0.01, 0, SIZE * 0.5, h, SIZE * 0.5, c.amber) : towers.hide(i)
      names[i].style.opacity = !here ? '0' : kept || i === FACT ? '1' : '0.4'
      names[i].style.visibility = stage.width < 520 && ![0, FACT, 10].includes(i) ? 'hidden' : 'visible'
      paint(names[i], i === FACT ? (lost ? c.pink : c.green) : i >= 10 ? c.amber : c.text)
    }
    if (asking()) {
      const t = Math.min(1, clock / (ASK * 0.7)), go = t * t * (3 - 2 * t), y = found ? SHELF + SIZE + f.tower[FACT] * 0.17 + 0.12 : SHELF + 0.14
      eye.set(0, X(10) + (X(FACT) - X(10)) * go, y + Math.sin(go * Math.PI) * 0.62, 0, 0.13, 0.13, 0.13, c.amber)
    } else eye.hide(0)
    end.textContent = found ? 'found' : 'gone'
    end.style.opacity = done() ? '1' : '0'
    paint(end, found ? c.green : c.pink)
    pool.style.opacity = f.arrived && f.kept.filter(Boolean).length < f.arrived ? '1' : '0'
    if (still) for (const cells of [tokens, towers, eye]) cells.jump()
  }
  function begin(next: Rule) {
    rule = next
    film = frames(rule)
    at = still ? film.length : 0
    clock = still ? ASK : 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      const before = done()
      clock += dt
      if (!asking() && clock >= TIME[film[at].step]) { at++; clock = 0; report() }
      if (done() !== before) report()
      place()
      sway(stage, dt, swing)
    }
    const k = dt || 1 / 60
    busy = tokens.move(k, 9) || busy
    busy = towers.move(k, 9) || busy
    busy = eye.move(k, 16) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const f = film[Math.min(at, film.length - 1)]
    names.forEach((el, i) => pin(el, stage, new Vector3(X(i), f.kept[i] ? SHELF - 0.05 : SHELF - 0.58, 0.27), 0, f.kept[i] ? 14 : i % 2 ? 12 : 34))
    pin(end, stage, new Vector3(X(FACT), SHELF + SIZE + (f.kept[FACT] ? f.tower[FACT] * 0.17 + 0.2 : 0.24), 0), 0, -16)
    pin(pool, stage, new Vector3(X(10.9), SHELF - 0.5, 0.1), 0, 0)
    return busy
  }
  begin('window')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(rule) },
    choose(mode) { begin(mode as Rule) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { plate.geometry.dispose(); (plate.material as MeshStandardMaterial).dispose(); stage.dispose(); o.labels.replaceChildren() },
  }
}
