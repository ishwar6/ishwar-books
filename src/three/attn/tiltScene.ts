import { Color, CylinderGeometry, Mesh, MeshStandardMaterial, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { answer, FACTS, sheet, type Way } from './part4'

/** `n`: how many of the two facts are written. */
export interface TiltStatus { way: Way; n: number; done: boolean }
const SIDE = 15, R = 1.05, UNIT = 0.066, UP = -0.12
const dots: [number, number][] = []
for (let a = 0; a < SIDE; a++) for (let b = 0; b < SIDE; b++) { const k: [number, number] = [(a / (SIDE - 1)) * 2 - 1, (b / (SIDE - 1)) * 2 - 1]; if (Math.hypot(...k) <= 1.01) dots.push(k) }

/** The floor holds every key of two numbers. The dots above it show what the memory answers for each key. Writing a fact tilts them. */
export function createTiltScene(host: HTMLElement, o: OptimOptions<TiltStatus>): OptimControls {
  let still = o.still, playing = !still, way: Way = 'add', n = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: 0.85, pitch: 0.34, pitchRange: [0, 1.3], fit: [1.6, 1.2] }), { root } = stage
  const field = new Cells(root, dots.length, 0.3), posts = new Cells(root, 2, 0.1), goals = new Cells(root, 2, 0.1)
  const rod = new CylinderGeometry(1, 1, 1, 12), disc = new CylinderGeometry(R + 0.06, R + 0.06, 0.02, 64)
  const floor = new Mesh(disc, new MeshStandardMaterial({ roughness: 0.8, transparent: true, opacity: 0.5 }))
  floor.position.y = UP - 0.02
  const keys = FACTS.map((f) => {
    const m = new Mesh(rod, new MeshStandardMaterial({ roughness: 0.5 }))
    m.scale.set(0.022, R, 0.022)
    m.rotation.set(0, Math.atan2(f.key[1], f.key[0]), -Math.PI / 2, 'YXZ')
    m.position.set((f.key[0] * R) / 2, UP, (-f.key[1] * R) / 2)
    root.add(m)
    return m
  })
  root.add(floor)
  const feet = FACTS.map((f) => tag(`key ${f.name}`, 'is-focus')), tops = FACTS.map(() => tag('', 'is-focus'))
  o.labels.replaceChildren(...feet, ...tops)
  const report = () => o.onStatus({ way, n, done: n >= FACTS.length })

  function place() {
    const c = tint(stage), hue = [c.blue, c.violet], w = sheet(way, n), soft = new Color().copy(c.green).lerp(c.bg, 0.35)
    dots.forEach(([a, b], i) => field.set(i, a * R, UP + (w[0] * a + w[1] * b) * UNIT, -b * R, 0.055, 0.055, 0.055, soft))
    FACTS.forEach((f, i) => {
      const h = answer(way, n, i) * UNIT, x = f.key[0] * R, z = -f.key[1] * R, right = Math.abs(answer(way, n, i) - f.value) < 0.005
      if (Math.abs(h) > 0.001) posts.set(i, x, UP + h / 2, z, 0.06, Math.abs(h), 0.06, hue[i]); else posts.hide(i)
      goals.set(i, x, UP + f.value * UNIT, z, 0.26, 0.022, 0.26, c.text)
      ;(keys[i].material as MeshStandardMaterial).color.copy(hue[i])
      tops[i].textContent = n ? String(Number(answer(way, n, i).toFixed(1))) : ''
      tops[i].style.opacity = n ? '1' : '0'
      paint(tops[i], n <= i ? c.muted : right ? c.green : c.pink)
      paint(feet[i], hue[i])
    })
    ;(floor.material as MeshStandardMaterial).color.copy(c.muted).lerp(c.bg, 0.6)
    if (still) for (const cells of [field, posts, goals]) cells.jump()
  }
  function begin(next: Way) {
    way = next
    n = still ? FACTS.length : 0
    clock = 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      clock += dt
      if (n < FACTS.length && clock > (n ? 2.8 : 1.2)) { clock = 0; n++; place(); report() }
      sway(stage, dt, swing)
    }
    for (const cells of [field, posts, goals]) busy = cells.move(dt || 1 / 60, 4) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    FACTS.forEach((f, i) => {
      const x = f.key[0] * R, z = -f.key[1] * R
      pin(feet[i], stage, new Vector3(x * 1.08, UP, z * 1.08), 0, 18)
      pin(tops[i], stage, new Vector3(x, UP + Math.max(answer(way, n, i), f.value) * UNIT, z), 0, -16)
    })
    return busy
  }
  begin('add')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(way) },
    choose(mode) { begin(mode as Way) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { rod.dispose(); disc.dispose(); stage.dispose(); o.labels.replaceChildren() },
  }
}
