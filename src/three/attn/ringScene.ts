import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { SLOTS, STORY } from './part3'

export type RingMode = 'ring' | 'list'
/** `i`: the newest token, counted from 0. */
export interface RingStatus { mode: RingMode; i: number; done: boolean }
const N = STORY.length, R = 1.02, LOW = -0.34
/** The list has no places: the words stand in rows, one after another. */
const line = (k: number) => [(k % 6 - 2.5) * 0.47, (Math.floor(k / 6) - 1) * 0.62] as const
const spot = (s: number, r = R) => { const a = Math.PI / 2 - (s / SLOTS) * Math.PI * 2; return [Math.cos(a) * r, -Math.sin(a) * r] as const }

/** A table with eight places. Word i sits down at place i mod 8 and sends the word that sat there away. The list has no such rule. */
export function createRingScene(host: HTMLElement, o: OptimOptions<RingStatus>): OptimControls {
  let still = o.still, playing = !still, mode: RingMode = 'ring', i = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: 0.16, pitch: 0.72, pitchRange: [0.1, 1.4], fit: [1.6, 1.12] }), { root } = stage
  const pads = new Cells(root, SLOTS, 0.1), notes = new Cells(root, N, 0.1)
  const words = STORY.map((w) => tag(w, 'is-focus')), nums = Array.from({ length: SLOTS }, (_, s) => tag(String(s)))
  o.labels.replaceChildren(...nums, ...words)
  const report = () => o.onStatus({ mode, i, done: i >= N - 1 })
  const home = (k: number) => (mode === 'list' ? line(k) : spot(k % SLOTS))
  const alive = (k: number) => k <= i && (mode === 'list' || k > i - SLOTS)

  function place() {
    const c = tint(stage), pad = new Color().copy(c.muted).lerp(c.bg, 0.7)
    for (let s = 0; s < SLOTS; s++) { const [x, z] = spot(s); mode === 'ring' ? pads.set(s, x, LOW, z, 0.5, 0.05, 0.5, pad) : pads.hide(s); nums[s].style.opacity = mode === 'ring' ? '1' : '0'; paint(nums[s], c.muted) }
    for (let k = 0; k < N; k++) {
      const [x, z] = home(k)
      if (alive(k)) notes.set(k, x, LOW + 0.16, z, mode === 'list' ? 0.36 : 0.4, 0.24, 0.4, k === i && !(i >= N - 1) ? c.amber : new Color().copy(c.blue).lerp(c.bg, mode === 'ring' ? ((i - k) / SLOTS) * 0.5 : 0.1))
      else notes.hide(k)
      words[k].style.opacity = alive(k) ? '1' : '0'
      paint(words[k], k === i ? c.amber : c.text)
    }
    if (still) { pads.jump(); notes.jump() }
  }
  function begin(next: RingMode) {
    mode = next
    i = still ? N - 1 : 0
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
      if (i < N - 1 && clock > (i < SLOTS - 1 ? 0.45 : 0.85)) { clock = 0; i++; place(); report() }
      sway(stage, dt, swing, 0.1)
    }
    const k = dt || 1 / 60
    busy = pads.move(k, 9) || busy
    busy = notes.move(k, 8) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    nums.forEach((el, s) => { const [x, z] = spot(s, R * 0.58); pin(el, stage, new Vector3(x, LOW, z)) })
    words.forEach((el, n) => { const [x, z] = home(n); pin(el, stage, new Vector3(x, LOW + 0.3, z), 0, -10) })
    return busy
  }
  begin('ring')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(m) { begin(m as RingMode) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
