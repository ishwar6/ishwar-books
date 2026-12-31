import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { EXPERTS, FAIR, LOAD, NODES, PER_NODE, TOKEN, type RouteMode } from './p2'

/** `stage`: token mode 0 scores, 1 nodes kept, 2 experts chosen; bias mode 0 step 1, 1 step 400. */
export interface RouteStatus { mode: RouteMode; stage: number; done: boolean }
const FLOOR = -0.55, DX = 0.1, DZ = 0.17, TALL = 1.35 / 678, BEAT = 1.5
const X = (i: number) => ((i % PER_NODE) - (PER_NODE - 1) / 2) * DX, Z = (i: number) => (Math.floor(i / PER_NODE) - (NODES - 1) / 2) * DZ
const LAST: Record<RouteMode, number> = { token: 2, free: 0, bias: 1 }
const kept = new Set(TOKEN.nodes), chosen = new Set(TOKEN.experts)

/** One MoE layer: 256 routed experts in 8 rows of 32, one row for each node, and the shared expert in front. */
export function createRouteScene(host: HTMLElement, o: OptimOptions<RouteStatus>, first: RouteMode = 'token'): OptimControls {
  let still = o.still, playing = !still, mode: RouteMode = first, step = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.38, pitch: 0.52, pitchRange: [0.1, 1.3], fit: [2.15, 1.1] }), { root } = stage
  const bars = new Cells(root, EXPERTS, 0.1), extra = new Cells(root, 2, 0.14)
  // rows that lie side by side share one name, so the names never overlap
  const groups = TOKEN.nodes.reduce<number[][]>((g, n) => { const last = g[g.length - 1]; if (last && n === last[last.length - 1] + 1) last.push(n); else g.push([n]); return g }, [])
  const rows = groups.map((g) => tag(g.length > 1 ? `nodes ${g.join(', ')}` : `node ${g[0]}`)), shared = tag('shared expert', 'is-focus'), token = tag('token', 'is-focus'), peak = tag('', 'is-focus')
  o.labels.replaceChildren(...rows, shared, token, peak)
  const done = () => step >= LAST[mode] && (still || clock >= BEAT * 0.6)
  const report = () => o.onStatus({ mode, stage: step, done: done() })
  let top = 0

  function place() {
    const c = tint(stage), ghost = new Color().copy(c.muted).lerp(c.bg, 0.72), calm = new Color().copy(c.blue).lerp(c.bg, 0.45)
    const load = mode === 'free' ? LOAD.free : step ? LOAD.last : LOAD.first
    top = 0
    for (let i = 0; i < EXPERTS; i++) {
      const node = Math.floor(i / PER_NODE)
      let h: number, colour: Color
      if (mode === 'token') {
        const lit = step >= 2 && chosen.has(i), out = step >= 1 && !kept.has(node)
        h = lit ? 0.62 : step >= 2 ? 0.05 : TOKEN.s[i] * 0.5
        colour = lit ? c.amber : out ? ghost : step >= 2 ? calm : c.blue
      } else {
        h = Math.max(0.012, load[i] * TALL)
        colour = load[i] >= FAIR * 2 ? c.pink : load[i] <= FAIR / 2 ? ghost : c.green
        if (load[i] > load[top]) top = i
      }
      bars.set(i, X(i), FLOOR + h / 2, Z(i), DX * 0.78, h, DZ * 0.62, colour)
    }
    if (mode === 'token') {
      extra.set(0, -0.55, FLOOR + 0.31, Z(EXPERTS - 1) + 0.42, 0.3, 0.62, 0.2, c.green)
      extra.set(1, 0.55, FLOOR + 0.09, Z(EXPERTS - 1) + 0.42, 0.18, 0.18, 0.18, c.amber)
    } else { extra.hide(0); extra.hide(1) }
    rows.forEach((el) => { el.style.opacity = mode === 'token' && step >= 1 ? '1' : '0' })
    shared.style.opacity = token.style.opacity = mode === 'token' ? '1' : '0'
    paint(shared, c.green)
    paint(token, c.amber)
    peak.textContent = mode === 'token' ? '8 chosen' : `busiest: ${load[top]}`
    peak.style.opacity = mode === 'token' && step < 2 ? '0' : '1'
    paint(peak, mode === 'token' ? c.amber : load[top] >= FAIR * 2 ? c.pink : c.green)
    if (still) { bars.jump(); extra.jump() }
  }
  function begin(next: RouteMode) {
    mode = next
    step = still ? LAST[mode] : 0
    clock = 0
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
      if (step < LAST[mode] && clock >= BEAT) { step++; clock = 0; place(); report() }
      if (done() !== before) report()
      sway(stage, dt, swing)
    }
    const k = dt || 1 / 60
    busy = bars.move(k, 6) || busy
    busy = extra.move(k, 8) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    rows.forEach((el, n) => pin(el, stage, new Vector3(X(PER_NODE - 1) + 0.1, FLOOR, (Z(groups[n][0] * PER_NODE) + Z(groups[n][groups[n].length - 1] * PER_NODE)) / 2), 38, 0))
    pin(shared, stage, new Vector3(-0.55, FLOOR, Z(EXPERTS - 1) + 0.42), 0, 22)
    pin(token, stage, new Vector3(0.55, FLOOR, Z(EXPERTS - 1) + 0.42), 0, 22)
    const at = mode === 'token' ? TOKEN.experts[3] : top
    pin(peak, stage, new Vector3(X(at), FLOOR + (mode === 'token' ? 0.62 : (mode === 'free' ? LOAD.free : step ? LOAD.last : LOAD.first)[top] * TALL), Z(at)), 0, -16)
    return busy
  }
  begin(first)
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(next) { begin(next as RouteMode) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}

/** The same field of bars, opened on the load of every expert. */
export const createLoadScene = (host: HTMLElement, o: OptimOptions<RouteStatus>) => createRouteScene(host, o, 'free')
