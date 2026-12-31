import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { TEXT, type Design } from './part2'

/** `words`: how many words have left their notes. */
export interface StoreStatus { design: Design; words: number; done: boolean }
const N = TEXT.length, H = 8, FLOOR = -0.62, UP = 0.15, SIDE = 0.115, STEP = 1.25
const X = (i: number) => (i - (N - 1) / 2) * 0.56, Y = (h: number) => FLOOR + (h + 0.5) * UP

/** Every word asks with eight heads and leaves its keys and values. The design decides how much stays. */
export function createStoreScene(host: HTMLElement, o: OptimOptions<StoreStatus>): OptimControls {
  let still = o.still, playing = !still, design: Design = 'mha', words = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.42, pitch: 0.24, pitchRange: [-0.1, 1.2], fit: [1.88, 1.02] }), { root } = stage
  const store = new Cells(root, N * H * 2, 0.12), notes = new Cells(root, N * 2, 0.08), asks = new Cells(root, H, 0.2)
  const names = TEXT.map((t) => tag(t, 'is-focus')), ask = tag('8 queries', 'is-focus'), stays = tag('', 'is-focus')
  o.labels.replaceChildren(...names, ask, stays)
  const done = () => words >= N && clock >= STEP
  const report = () => o.onStatus({ design, words, done: done() })

  function place() {
    const c = tint(stage), ghost = new Color().copy(c.muted).lerp(c.bg, 0.82), pairs = design === 'mha' ? H : design === 'gqa' ? 2 : design === 'mqa' ? 1 : 0
    for (let i = 0; i < N; i++) {
      const here = i < words
      for (let h = 0; h < H; h++) for (let s = 0; s < 2; s++) {
        const id = (i * H + h) * 2 + s, real = h < pairs, x = X(i) + (s ? SIDE : -SIDE)
        if (!here || (design === 'mla' && h < 3)) store.hide(id)
        else if (real) store.set(id, x, Y(h), 0, 0.2, UP * 0.84, 0.3, s ? c.violet : c.blue)
        else store.set(id, x, Y(h), 0, 0.05, 0.05, 0.05, ghost)
      }
      if (here && design === 'mla') {
        notes.set(i * 2, X(i), FLOOR + UP, 0, 0.43, UP * 1.88, 0.3, c.green)
        notes.set(i * 2 + 1, X(i) - SIDE, FLOOR + UP * 2.25, 0, 0.2, UP * 0.42, 0.3, c.amber)
      } else { notes.hide(i * 2); notes.hide(i * 2 + 1) }
      names[i].style.opacity = here ? '1' : '0.35'
      paint(names[i], i === words - 1 && !done() ? c.amber : c.text)
    }
    const now = words - 1, t = clock / STEP, asking = !still && words > 0 && t < 0.86
    for (let h = 0; h < H; h++) asking ? asks.set(h, X(t < 0.24 ? now : Math.max(0, now - Math.floor(((t - 0.24) / 0.62) * (now + 1)))), Y(h), 0.42, 0.13, UP * 0.66, 0.13, c.amber) : asks.hide(h)
    ask.style.opacity = asking ? '1' : '0'
    paint(ask, c.amber)
    stays.textContent = design === 'mla' ? 'note + place' : 'keys, values'
    paint(stays, design === 'mla' ? c.green : c.blue)
    stays.style.opacity = words > 1 ? '1' : '0'
    if (still) for (const cells of [store, notes, asks]) cells.jump()
  }
  function begin(next: Design) {
    design = next
    words = still ? N : 1
    clock = still ? STEP : 0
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
      if (words < N && clock >= STEP) { words++; clock = 0; report() }
      if (done() !== before) report()
      place()
      sway(stage, dt, swing)
    }
    const k = dt || 1 / 60
    busy = store.move(k, 8) || busy
    busy = notes.move(k, 8) || busy
    busy = asks.move(k, 7) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    names.forEach((el, i) => pin(el, stage, new Vector3(X(i), FLOOR - 0.04, 0.16), 0, 20))
    pin(ask, stage, new Vector3(X(Math.max(0, words - 1)), Y(H - 0.4), 0.42), 0, -14)
    pin(stays, stage, new Vector3(X(0), Y(design === 'mha' ? H : design === 'mla' ? 2.6 : design === 'gqa' ? 2 : 1), 0), 0, -14)
    return busy
  }
  begin('mha')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(design) },
    choose(mode) { begin(mode as Design) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
