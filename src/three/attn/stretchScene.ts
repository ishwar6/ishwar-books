import { CircleGeometry, Color, CylinderGeometry, DoubleSide, Group, Mesh, MeshBasicMaterial, MeshStandardMaterial, TorusGeometry, Vector3, type BufferGeometry } from 'three'
import { approach, Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { SPEED, TIMES, TRAINED, WAYS, type Way } from './part5'

export interface StretchStatus { way: Way; place: number; done: boolean }
const R = 0.4, X = [-1.42, -0.47, 0.47, 1.42], END = TRAINED * TIMES, FULL = 2 * Math.PI, STEPS = 40, TIME = 7

/** Four pairs of one key as four clocks. Green is every angle met in training; red is an angle that is new. */
export function createStretchScene(host: HTMLElement, o: OptimOptions<StretchStatus>): OptimControls {
  let still = o.still, playing = !still, way: Way = 'none', t = 0, hold = 0, told = -1, ended = false
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: -0.22, pitch: 0.86, pitchRange: [0.1, 1.4], fit: [1.95, 0.9] }), { root } = stage
  const made: BufferGeometry[] = [], rod = new CylinderGeometry(1, 1, 1, 12), plate = new CylinderGeometry(R + 0.03, R + 0.03, 0.05, 64), hoop = new TorusGeometry(R + 0.03, 0.012, 8, 72)
  made.push(rod, plate, hoop)
  /** A flat slice of the clock, from angle 0, counter-clockwise as seen from above. */
  const fan = (r: number, angle: number) => new CircleGeometry(r, 72, 0, Math.max(0.002, Math.min(FULL, angle)))
  const clocks = SPEED.map((w, i) => {
    const g = new Group(), base = new Mesh(plate, new MeshStandardMaterial({ roughness: 0.7 })), ring = new Mesh(hoop, new MeshStandardMaterial({ roughness: 0.6 }))
    g.position.x = X[i]
    ring.rotation.x = Math.PI / 2
    ring.position.y = 0.03
    const layer = (y: number, opacity: number) => { const m = new Mesh(fan(R, 0.01), new MeshBasicMaterial({ transparent: true, opacity, side: DoubleSide, depthWrite: false })); m.rotation.x = -Math.PI / 2; m.position.y = y; g.add(m); return m }
    const seen = layer(0.032, 0.42), fresh = layer(0.036, 0.62)
    seen.geometry.dispose()
    seen.geometry = fan(R, w * TRAINED)
    const arms = [0, 1].map((k) => { const pivot = new Group(), m = new Mesh(rod, new MeshStandardMaterial({ roughness: 0.45 })); m.rotation.z = -Math.PI / 2; m.scale.set(k ? 0.012 : 0.024, R, k ? 0.012 : 0.024); m.position.x = R / 2; pivot.position.y = k ? 0.1 : 0.07; pivot.add(m); g.add(pivot); return { pivot, m } })
    const post = new Mesh(rod, new MeshStandardMaterial({ roughness: 0.5 }))
    post.scale.set(0.03, 0.12, 0.03)
    post.position.y = 0.06
    g.add(base, ring, post)
    root.add(g)
    return { w, base, ring, post, seen, fresh, arms, shown: -1 }
  })
  const names = SPEED.map((_, i) => tag(`pair ${i + 1}`, 'is-focus')), notes = SPEED.map(() => tag('', 'is-focus')), top = tag('', 'is-focus')
  o.labels.replaceChildren(...names, ...notes, top)
  const slow = [...WAYS.none]

  function colours() {
    const c = tint(stage), bad = new Color(stage.palette.light ? '#c62f2f' : '#ff7b72'), faint = new Color().copy(c.muted).lerp(c.bg, 0.72)
    clocks.forEach((k, i) => {
      ;(k.base.material as MeshStandardMaterial).color.copy(faint)
      for (const m of [k.ring, k.post]) (m.material as MeshStandardMaterial).color.copy(c.muted)
      k.seen.material.color.copy(c.green)
      k.fresh.material.color.copy(bad)
      k.arms[0].m.material.color.copy(c.amber)
      k.arms[1].m.material.color.copy(c.text)
      paint(names[i], c.text)
    })
    paint(top, c.amber)
  }
  const place = () => Math.round(t * END)
  function report(force = false) {
    const p = Math.round((t * END) / 32) * 32, done = t >= 1
    if (p === told && done === ended && !force) return
    told = p
    ended = done
    o.onStatus({ way, place: p, done })
  }
  function begin(next: Way) {
    way = next
    t = still ? 1 : 0
    hold = 0
    if (still) WAYS[way].forEach((v, i) => { slow[i] = v })
    report(true)
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      hold += dt
      if (hold > 0.8 && t < 1) { t = Math.min(1, t + dt / TIME); report() }
      sway(stage, dt, swing)
    }
    const f = approach(dt || 1 / 60, 6), c = tint(stage), bad = clocks[0].fresh.material.color
    WAYS[way].forEach((v, i) => { if (Math.abs(v - slow[i]) > 0.001) { slow[i] += (v - slow[i]) * f; busy = true } else slow[i] = v })
    // the hand of a fast pair would only flicker, so it moves in whole places that the eye can follow
    const m = Math.round(t * STEPS * 4) / (STEPS * 4) * END
    clocks.forEach((k, i) => {
      const w = k.w * slow[i], angle = w * (i < 2 ? Math.round(m / 8) * (i ? 8 : 1) : t * END), most = k.w * TRAINED, far = w * t * END
      k.arms[0].pivot.rotation.y = angle % FULL
      k.arms[1].pivot.rotation.y = (angle + w) % FULL
      k.arms[1].pivot.visible = i < 2
      const over = most >= FULL ? 0 : Math.max(0, Math.min(far, FULL) - most)
      if (Math.abs(over - k.shown) > 0.004) {
        k.shown = over
        k.fresh.geometry.dispose()
        k.fresh.geometry = new CircleGeometry(R, 72, most, Math.max(0.002, over))
        k.fresh.visible = over > 0
      }
      const narrow = i < 2 && slow[i] < 0.5
      notes[i].textContent = i < 2 ? `+${((w * 180) / Math.PI).toFixed(i ? 1 : 0)}\u00b0` : over > 0 ? 'new' : 'seen'
      paint(notes[i], i < 2 ? (narrow && i === 0 ? bad : c.text) : over > 0 ? bad : c.green)
    })
    top.textContent = `place ${place().toLocaleString('en-US')}`
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    X.forEach((x, i) => {
      pin(names[i], stage, new Vector3(x, 0, -R - 0.1), 0, -12)
      pin(notes[i], stage, new Vector3(x, 0, R + 0.1), 0, 16)
    })
    pin(top, stage, new Vector3(0, 0, -R - 0.1), 0, -56)
    return busy
  }
  begin('none')
  stage.start((dt) => update(Math.max(0, dt)), colours)
  return {
    again() { begin(way) },
    choose(mode) { begin(mode as Way) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { made.forEach((g) => g.dispose()); stage.dispose(); o.labels.replaceChildren() },
  }
}
