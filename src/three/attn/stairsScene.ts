import { Color, Group, Vector3 } from 'three'
import { ease, Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { sees, WINDOW } from './part7'

/** `rows`: how many words have been read. `joined`: the second staircase stands in its place. */
export interface StairsStatus { n: 8 | 16; windowed: boolean; rows: number; done: boolean }
const MOST = 16, WIDE = 2.5, LIFT = 0.5
const at = (r: number, j: number) => (r * (r + 1)) / 2 + j

/** Row r holds one cube for each word that word r + 1 looks at. Two of these staircases make a rectangle. */
export function createStairsScene(host: HTMLElement, o: OptimOptions<StairsStatus>): OptimControls {
  let still = o.still, playing = !still, n: 8 | 16 = 8, windowed = false, rows = 0, clock = 0, turn = 0, done = false
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.34, pitch: 0.2, pitchRange: [-0.3, 1.2], fit: [2.05, 1.55] }), { root } = stage
  const copy = new Group(), first = new Cells(root, (MOST * (MOST + 1)) / 2, 0.12), second = new Cells(copy, (MOST * (MOST + 1)) / 2, 0.12)
  root.add(copy)
  root.position.x = 0.24   // room for the names on the left
  const top = tag('', 'is-focus'), side = tag('', 'is-focus'), start = tag('word 1', 'is-focus'), end = tag('', 'is-focus'), skipped = tag('grey: not read')
  o.labels.replaceChildren(top, side, start, end, skipped)
  const cell = () => WIDE / (n + 1), X = (j: number) => (j - n / 2) * cell(), Y = (r: number) => ((n - 1) / 2 - r) * cell()
  const report = () => o.onStatus({ n, windowed, rows, done })

  function place() {
    const c = tint(stage), s = cell() * 0.86, ghost = new Color().copy(c.muted).lerp(c.bg, 0.6)
    for (let r = 0; r < MOST; r++) for (let j = 0; j <= r; j++) {
      const i = at(r, j)
      if (r < rows && r < n) {
        if (sees(r, j, windowed)) first.set(i, X(j), Y(r), 0, s, s, s, windowed && r >= WINDOW ? c.blue : c.amber)
        else first.set(i, X(j), Y(r), 0, s * 0.3, s * 0.3, s * 0.3, ghost)
      } else first.hide(i)
      r < n ? second.set(i, X(j), Y(r), 0, s, s, s, c.blue) : second.hide(i)
    }
    second.jump()
    top.textContent = `${n + 1} columns`
    side.textContent = `${n} rows`
    end.textContent = `word ${n}`
    for (const t of [top, side]) paint(t, c.text)
    for (const t of [start, end]) paint(t, c.amber)
    if (windowed) paint(end, c.blue)
    paint(skipped, c.muted)
    if (still) first.jump()
  }
  /** The copy comes forward, turns upside down in front of the first staircase, and goes into the gap. */
  function pose() {
    const out = ease(turn / 0.25), back = ease((turn - 0.72) / 0.28)
    copy.visible = !windowed && turn > 0
    copy.position.z = 0.02 + LIFT * out * (1 - back) - 0.02 * back
    copy.rotation.z = Math.PI * ease((turn - 0.22) / 0.5)
    const joined = turn >= 1
    for (const t of [top, side]) t.style.opacity = joined ? '1' : '0'
    start.style.opacity = joined ? '0' : '1'
    end.style.opacity = joined || rows < n ? '0' : '1'
    skipped.style.opacity = windowed && rows >= n ? '1' : '0'
  }
  function begin() {
    rows = still ? n : 1
    clock = 0
    turn = still && !windowed ? 1 : 0
    done = still
    place()
    pose()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      clock += dt
      if (rows < n) { if (clock > (n === 8 ? 0.3 : 0.17)) { clock = 0; rows++; place(); report() } }
      else if (windowed) { if (!done && clock > 0.6) { done = true; report() } }
      else if (clock > 0.9 && turn < 1) { turn = Math.min(1, turn + dt / 3.2); if (turn >= 1) { done = true; report() } }
      pose()
      sway(stage, dt, swing)
    }
    busy = first.move(dt || 1 / 60, 10) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const edge = X(0) - cell() / 2
    pin(top, stage, new Vector3(0, Y(0) + cell() / 2, 0), 0, -16)
    pin(side, stage, new Vector3(edge, 0, 0), -34, 0)
    pin(start, stage, new Vector3(edge, Y(0), 0), -34, 0)
    pin(end, stage, new Vector3(edge, Y(n - 1), 0), -38, 0)
    pin(skipped, stage, new Vector3(X((n - WINDOW) / 2 - 0.5), Y(n - 1) - cell() / 2, 0), 10, 20)
    return busy
  }
  begin()
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin() },
    choose(mode) { if (mode === '8' || mode === '16') n = mode === '8' ? 8 : 16; else windowed = mode === 'window'; begin() },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
