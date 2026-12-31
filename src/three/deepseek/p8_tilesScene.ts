import { Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { LINE, PICTURES, THUMB, TILE, tokensSoFar, type Picture } from './p8'

/** `tiles`: how many tiles are in the stack of tokens. `lines`: how many rows of tiles are complete. */
export interface TilesStatus { picture: Picture; cut: boolean; thumb: boolean; tiles: number; lines: number; tokens: number; done: boolean }
const S = 0.3, STEP = 0.42, FLOOR = -0.8, FULL = 1.6, TOP = 2017, LEFT = -0.92, RIGHT = 1.08
const up = (n: number) => (n / TOP) * FULL

/** An image is cut into tiles. Each tile and the thumbnail become a slab of tokens; the stack is to scale. */
export function createTilesScene(host: HTMLElement, o: OptimOptions<TilesStatus>): OptimControls {
  let still = o.still, playing = !still, picture: Picture = 'screen', clock = 0, last = ''
  const stage = new Stage(host, { fov: 30, distance: 5.4, yaw: -0.36, pitch: 0.2, pitchRange: [-0.1, 1.1], fit: [1.75, 1.08] }), { root } = stage
  // 9 tiles at most, 1 thumbnail, 1 whole image, 4 slivers of new-line tokens
  const cells = new Cells(root, 15, 0.06), ghosts = new Cells(root, 10, 0.06)
  const whole = tag('', 'is-focus'), small = tag('thumbnail', 'is-focus'), count = tag('', 'is-focus')
  o.labels.replaceChildren(whole, small, count)
  const grid = () => PICTURES[picture]
  const steps = () => 3 + grid().cols * grid().rows
  const at = () => (still ? steps() : Math.min(steps(), Math.floor(clock / STEP)))
  function state(): TilesStatus {
    const { cols, rows } = grid(), k = at(), tiles = Math.max(0, k - 3), lines = Math.floor(tiles / cols)
    return { picture, cut: k >= 1, thumb: k >= 3, tiles, lines, tokens: tokensSoFar(k >= 3, tiles, lines), done: k >= steps() && tiles === cols * rows }
  }
  function report() {
    const s = state(), key = `${s.picture}${s.cut}${s.thumb}${s.tiles}`
    if (key !== last) { last = key; o.onStatus(s) }
  }
  function place() {
    const c = tint(stage), p = grid(), { cols, rows } = p, s = state(), k = at()
    const scale = Math.min((cols * S) / p.w, (rows * S) / p.h)
    // the whole image, before the cut
    if (k < 1) cells.set(0, LEFT, -0.12, 0, p.w * scale, p.h * scale, 0.05, c.blue); else cells.hide(0)
    // the stack of tokens: the thumbnail first, then each row of tiles and its new-line tokens
    let top = FLOOR
    const slab = (id: number, n: number, colour: typeof c.blue, on: boolean, x: number, y: number, w: number, h: number) => {
      if (on) { cells.set(id, RIGHT, top + up(n) / 2, 0, 0.62, Math.max(0.008, up(n) * 0.9), 0.62, colour); top += up(n) }
      else if (k >= 1) cells.set(id, x, y, 0, w, h, 0.05, colour)
      else cells.hide(id)
    }
    // where each tile came from stays visible, pale
    const pale = c.muted.clone().lerp(c.bg, 0.6)
    const ghost = (id: number, on: boolean, x: number, y: number, w: number) => (on ? ghosts.set(id, x, y, -0.02, w, w, 0.02, pale) : ghosts.hide(id))
    ghost(0, k >= 1, LEFT - (cols * S) / 2 + S * 0.3, -0.12 + (rows * S) / 2 + 0.3, S * 0.6)
    for (let i = 0; i < 9; i++) ghost(1 + i, k >= 1 && i < cols * rows, LEFT + ((i % cols) - (cols - 1) / 2) * S, -0.12 + ((rows - 1) / 2 - Math.floor(i / cols)) * S, S * 0.92)
    slab(1, THUMB, c.violet, s.thumb, LEFT - (cols * S) / 2 + S * 0.3, -0.12 + (rows * S) / 2 + 0.3, S * 0.6, S * 0.6)
    for (let r = 0; r < rows; r++) {
      for (let q = 0; q < cols; q++) {
        const i = r * cols + q
        slab(2 + i, TILE, c.blue, i < s.tiles, LEFT + (q - (cols - 1) / 2) * S, -0.12 + ((rows - 1) / 2 - r) * S, S * 0.92, S * 0.92)
      }
      if (r < s.lines) { cells.set(11 + r, RIGHT, top + up(LINE) / 2, 0, 0.66, up(LINE), 0.66, c.amber); top += up(LINE) } else cells.hide(11 + r)
    }
    for (let r = rows; r < 4; r++) cells.hide(11 + r)
    for (let i = cols * rows; i < 9; i++) cells.hide(2 + i)
    whole.textContent = k < 1 ? p.size : `${cols} x ${rows} tiles`
    paint(whole, c.blue)
    paint(small, c.violet)
    small.style.opacity = k >= 1 && !s.thumb ? '1' : '0'
    count.textContent = `${s.tokens.toLocaleString('en-US')} tokens`
    paint(count, s.done ? c.green : c.text)
    count.style.opacity = s.tokens ? '1' : '0'
    if (still) { cells.jump(); ghosts.jump() }
    return top
  }
  let top = FLOOR
  function begin(next: Picture) {
    picture = next
    clock = 0
    last = ''
    for (let i = 0; i < 15; i++) cells.hide(i)
    for (let i = 0; i < 10; i++) ghosts.hide(i)
    cells.jump()
    ghosts.jump()
    top = place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      if (at() < steps()) clock += dt
      top = place()
      report()
      sway(stage, dt, swing)
    }
    busy = cells.move(dt || 1 / 60, 7) || busy
    busy = ghosts.move(dt || 1 / 60, 7) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const p = grid()
    pin(whole, stage, new Vector3(LEFT, -0.12 - (p.rows * S) / 2, 0), 0, 22)
    pin(small, stage, new Vector3(LEFT - (p.cols * S) / 2 + S * 0.3, -0.12 + (p.rows * S) / 2 + 0.3 + S * 0.3, 0), 0, -16)
    pin(count, stage, new Vector3(RIGHT, top, 0), 0, -20)
    return busy
  }
  begin('screen')
  stage.start((dt) => update(Math.max(0, dt)), () => { top = place() })
  return {
    again() { begin(picture) },
    choose(mode) { begin(mode as Picture) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
