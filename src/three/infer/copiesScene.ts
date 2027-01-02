import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from './cells'
import { HALF_WEIGHTS, ROOM, WAYS, fits, share, type Way } from './part7'

export interface CopiesStatus { way: Way; chats: number; most: number; used: number; done: boolean }
const HEADS = 8, LAYERS = 6, TOKENS = 4, ALL = HEADS * LAYERS * TOKENS   // a layer box stands for 21 layers, a token box for 1,024 tokens
const SIDE = 0.98, PITCH = 0.142, DEEP = 0.24, LOW = -0.62, TALL = 1.28, BAR = 0.17
const ARRIVE = 1.5, PER_SECOND = 32

/** Two servers. In each one: the part of one chat's KV cache that it stores, and a column with its memory. */
export function createCopiesScene(host: HTMLElement, o: OptimOptions<CopiesStatus>): OptimControls {
  let still = o.still, playing = !still, way: Way = 'tp16', time = 0, rest = 0, chosen = false, told = ''
  const stage = new Stage(host, { fov: 30, distance: 5.6, yaw: -0.3, pitch: 0.5, pitchRange: [-0.1, 1.25], fit: [2.12, 1.06] }), { root } = stage
  const parts = new Cells(root, ALL * 2, 0.1), bars = new Cells(root, 6, 0.05)
  const names = [tag('', 'is-focus'), tag('', 'is-focus'), tag('server 1'), tag('server 2')]
  o.labels.replaceChildren(...names)
  let c = tint(stage)
  const X = (s: number, h: number) => (s ? 1 : -1) * (SIDE - 0.26) + (h - (HEADS - 1) / 2) * PITCH, Y = (l: number) => LOW + TALL - (l + 0.5) * (TALL / LAYERS), Z = (t: number) => ((TOKENS - 1) / 2 - t) * DEEP
  const column = (s: number) => (s ? 1 : -1) * 1.68
  /** does server s store this part? */
  const holds = (s: number, l: number, h: number) => way === 'tp16' || (way === 'both' ? Math.floor(l / (LAYERS / 2)) === s : Math.floor(h / (HEADS / 2)) === s)
  const most = () => fits(way), chats = () => Math.min(most(), Math.max(0, Math.floor((time - ARRIVE) * PER_SECOND))), done = () => chats() >= most()
  function draw() {
    const col = new Color(), pale = new Color().copy(c.muted).lerp(c.bg, 0.5), n = chats(), hue = (second: boolean) => (way === 'tp16' && second ? c.amber : c.blue)   // amber: the second copy of a head
    for (let s = 0; s < 2; s++) {
      let i = s * ALL
      for (let l = 0; l < LAYERS; l++) for (let h = 0; h < HEADS; h++) for (let t = 0; t < TOKENS; t++, i++) {
        const own = holds(s, l, h), here = own && time > (t + 0.4) * (ARRIVE / (TOKENS + 1)), k = here ? 1 : 0.2
        parts.set(i, X(s, h), Y(l), Z(t), PITCH * 0.84 * k, (TALL / LAYERS) * 0.84 * k, DEEP * 0.84 * k, here ? col.copy(hue(h % 2 === 1)).lerp(c.bg, (way === 'tp16' ? h >> 1 : h) % 2 ? 0.26 : 0.06) : pale)
      }
      const x = column(s), w = (HALF_WEIGHTS / ROOM) * TALL, f = (Math.max(n * share(way), 0.5) / ROOM) * TALL
      bars.set(s * 3, x, LOW + w / 2, 0, BAR, w - 0.01, BAR, col.copy(c.muted).lerp(c.bg, 0.15))
      bars.set(s * 3 + 1, x, LOW + w + f / 2, 0, BAR, f, BAR, c.blue)
      bars.set(s * 3 + 2, x, LOW + TALL + 0.012, 0, BAR * 1.5, 0.016, BAR * 1.5, done() ? c.amber : c.text)
    }
    names.forEach((el, i) => { if (i < 2) { el.textContent = WAYS[way].names[i]; paint(el, c.blue) } else paint(el, c.text) })
    const line = `${way} ${n}`
    if (line !== told) { told = line; o.onStatus({ way, chats: n, most: most(), used: HALF_WEIGHTS + n * share(way), done: done() }) }
    if (still) { parts.jump(); bars.jump() }
  }
  function begin(next = way) {
    way = next
    time = still ? 1e3 : 0
    rest = 0
    told = ''
    draw()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      if (!done()) { time += dt; draw() }
      else if ((rest += dt) > 3.5) begin(chosen ? way : way === 'tp16' ? 'both' : way === 'both' ? 'tokens' : 'tp16')
      sway(stage, dt, swing)
    }
    const k = dt || 1 / 60
    busy = parts.move(k, 10) || busy
    busy = bars.move(k, 18) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    names.forEach((el, i) => (i < 2 ? pin(el, stage, new Vector3(X(i, 3.5), LOW + TALL, 0), 0, i === 0 && stage.width < 340 ? -62 : -34) : pin(el, stage, new Vector3(column(i - 2), LOW, 0), 0, 24)))
    return busy
  }
  begin()
  stage.start((dt) => update(Math.max(0, dt)), () => { c = tint(stage); draw() })
  return {
    again() { begin() },
    choose(mode) { chosen = true; begin(mode as Way) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && done()) begin(); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
