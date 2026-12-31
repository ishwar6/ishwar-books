import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from './cells'
import { CUTS, STACK, WIDTH, type Cut } from './numbers'

export interface SplitStatus { cut: Cut; layer: number; talks: number; /** all-reduces between slices, and hand-offs to the next stage */ inside: number; on: number; done: boolean }
const W = 0.42, H = 0.2, PACE = 0.55
const LINKS = STACK * (WIDTH - 1) + 3 * WIDTH

interface Frame { layer: number; talk: boolean; hop: boolean; talks: number; on: number }

/** Eight layers, four pieces wide. A token goes through them from top to bottom. */
export function createSplitScene(host: HTMLElement, o: OptimOptions<SplitStatus>): OptimControls {
  let still = o.still, playing = !still, cut: Cut = 'tp', at = 0, clock = 0, rest = 0, chosen = false
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.42, pitch: 0.26, pitchRange: [-0.2, 1.2], fit: [1.5, 1.36] }), { root } = stage
  const parts = new Cells(root, STACK * WIDTH, 0.1), links = new Cells(root, LINKS, 0.2)
  const names = Array.from({ length: 4 }, () => tag('', 'is-focus'))
  o.labels.replaceChildren(...names)
  const across = () => cut !== 'pp'
  /** the group of layers (stage) that holds this layer */
  const group = (l: number) => (cut === 'tp' ? 0 : cut === 'pp' ? Math.floor(l / 2) : Math.floor(l / 4))
  const groups = () => (cut === 'tp' ? 1 : cut === 'pp' ? 4 : 2)
  /** What happens, moment by moment: a layer works, its pieces exchange results, or a result moves to the next stage. */
  const plan = () => {
    let talks = 0, on = 0
    const list: Frame[] = [{ layer: -1, talk: false, hop: false, talks, on }]
    for (let l = 0; l < STACK; l++) {
      if (across()) for (let k = 0; k < 2; k++) list.push({ layer: l, talk: false, hop: false, talks, on }, { layer: l, talk: true, hop: false, talks: ++talks, on })
      else list.push({ layer: l, talk: false, hop: false, talks, on })
      if (l < STACK - 1 && group(l + 1) !== group(l)) list.push({ layer: l, talk: false, hop: true, talks: ++talks, on: ++on })
    }
    return [...list, { layer: STACK, talk: false, hop: false, talks, on }]
  }
  let frames = plan()
  const end = () => at >= frames.length - 1
  const report = () => o.onStatus({ cut, layer: Math.min(STACK, frames[at].layer + 1), talks: frames[at].talks, inside: frames[at].talks - frames[at].on, on: frames[at].on, done: end() })
  const X = (w: number) => (w - (WIDTH - 1) / 2) * (W + (across() ? 0.14 : 0))
  const Y = (l: number) => ((STACK - 1) / 2 - l) * H - (group(l) - (groups() - 1) / 2) * (cut === 'tp' ? 0 : cut === 'pp' ? 0.17 : 0.52)
  function place() {
    const c = tint(stage), hues = [c.amber, c.blue, c.green, c.violet], col = new Color(), { layer, talk, hop } = frames[at]
    for (let l = 0; l < STACK; l++) for (let w = 0; w < WIDTH; w++) {
      const g = across() ? w : group(l), on = l === layer && !hop
      parts.set(l * WIDTH + w, X(w), Y(l), 0, across() ? W : W * 1.002, H * 0.84, 0.62, col.copy(hues[g]).lerp(on ? c.text : c.bg, on ? 0.4 : layer >= STACK ? 0.12 : 0.42))
    }
    let k = 0
    // inside a layer: all pieces exchange their results, twice
    for (let l = 0; l < STACK; l++) for (let w = 0; w < WIDTH - 1; w++, k++) {
      if (talk && l === layer) links.set(k, (X(w) + X(w + 1)) / 2, Y(l), 0, 0.2, 0.1, 0.4, c.green); else links.hide(k)
    }
    // between two stages: the result moves down once
    for (let g = 0; g < 3; g++) for (let w = 0; w < WIDTH; w++, k++) {
      const l = cut === 'pp' ? g * 2 + 1 : 3
      if (hop && l === layer) links.set(k, X(w), (Y(l) + Y(l + 1)) / 2, 0, 0.14, Y(l) - Y(l + 1) - H * 0.7, 0.14, c.amber); else links.hide(k)
    }
    const text = cut === 'tp' ? ['GPU 1', 'GPU 2', 'GPU 3', 'GPU 4'] : cut === 'pp' ? ['GPU 1', 'GPU 2', 'GPU 3', 'GPU 4'] : ['Server 1: 4 GPUs', 'Server 2: 4 GPUs', '', '']
    names.forEach((el, i) => { el.textContent = text[i]; el.style.opacity = text[i] ? '1' : '0'; paint(el, cut === 'both' ? c.text : hues[i]) })
    if (still) { parts.jump(); links.jump() }
  }
  function begin(next = cut) {
    cut = next
    frames = plan()
    at = still ? frames.length - 1 : 0
    clock = rest = 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      if (!end()) {
        clock += dt
        if (clock > (at === 0 ? 1.1 : across() && !frames[at].hop ? PACE * 0.5 : PACE)) { clock = 0; at++; place(); report() }
      } else if ((rest += dt) > 3) begin(chosen ? cut : cut === 'tp' ? 'pp' : cut === 'pp' ? 'both' : 'tp')
      sway(stage, dt, swing)
    }
    busy = parts.move(dt || 1 / 60, 8) || busy
    busy = links.move(dt || 1 / 60, 22) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    names.forEach((el, i) => {
      if (cut === 'tp') pin(el, stage, new Vector3(X(i), Y(0) + 0.1, 0), 0, -26)
      else if (cut === 'pp') pin(el, stage, new Vector3(X(3) + W / 2, (Y(i * 2) + Y(i * 2 + 1)) / 2, 0.3), 40, 0)
      else if (i < 2) pin(el, stage, new Vector3(0, i ? Y(7) - 0.1 : Y(0) + 0.1, 0), 0, i ? 46 : -28)
    })
    return busy
  }
  begin()
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin() },
    choose(mode) { chosen = true; begin(mode as Cut) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && end()) begin(); stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
