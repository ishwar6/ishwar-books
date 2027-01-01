import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { FT, row, totals, type Family } from './part3'

/** `rows`: how many words the text has so far. */
export interface FamilyStatus { family: Family; rows: number; reads: number; scores: number; done: boolean }
const CELL = 0.17, FLOOR = -0.42, TALL = 0.42, FLAT = 0.03
const X = (j: number) => (j - (FT - 1) / 2) * CELL, Z = (i: number) => (i - (FT - 1) / 2) * CELL
const PICKS: Family[] = ['blocks', 'tokens', 'notes']

/** One plate. A line of cells is a word, a cell is an earlier word. A tall block is a full read, a flat tile is only a quick score, and an empty place is never touched. */
export function createFamilyScene(host: HTMLElement, o: OptimOptions<FamilyStatus>): OptimControls {
  let still = o.still, playing = !still, family: Family = 'strided', rows = 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.5, pitch: 0.82, pitchRange: [0.1, 1.45], fit: [2, 1.62] }), { root } = stage
  const tall = new Cells(root, FT * FT, 0.1), flat = new Cells(root, FT * FT, 0.1)
  const first = tag('first word', 'is-focus'), newest = tag('newest word', 'is-focus')
  o.labels.replaceChildren(first, newest)
  const report = () => o.onStatus({ family, rows, ...totals(family, rows), done: rows >= FT })

  function place() {
    const c = tint(stage), base = PICKS.includes(family) ? c.green : family === 'hash' ? c.violet : c.blue, quick = new Color().copy(c.muted).lerp(c.bg, 0.45)
    for (let i = 0; i < FT; i++) {
      const r = i < rows ? row(family, i) : { reads: [], scores: [] }, now = i === rows - 1 && rows < FT
      for (let n = 0; n < FT; n++) {
        const a = r.reads[n], b = r.scores[n], k = i * FT + n
        a ? tall.set(k, X(a[0] + (a[1] - 1) / 2), FLOOR + TALL / 2, Z(i), CELL * (a[1] - 0.16), TALL, CELL * 0.8, now ? c.amber : a[1] > 1 ? new Color().copy(base).lerp(c.text, 0.18) : base) : tall.hide(k)
        b ? flat.set(k, X(b[0] + (b[1] - 1) / 2), FLOOR, Z(i), CELL * (b[1] - 0.16), FLAT, CELL * 0.8, quick) : flat.hide(k)
      }
    }
    paint(first, c.text)
    paint(newest, c.amber)
    newest.style.opacity = rows < FT && rows > 0 ? '1' : '0'
    if (still) { tall.jump(); flat.jump() }
  }
  function begin(next: Family) {
    family = next
    rows = still ? FT : 1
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
      if (rows < FT && clock > 0.42) { clock = 0; rows++; place(); report() }
      sway(stage, dt, swing, 0.08)
    }
    busy = tall.move(dt || 1 / 60, 10) || busy
    busy = flat.move(dt || 1 / 60, 10) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(first, stage, new Vector3(X(0), FLOOR + TALL, Z(0)), 0, -16)
    pin(newest, stage, new Vector3(X(Math.max(0, rows - 1)) + CELL, FLOOR + TALL / 2, Z(Math.max(0, rows - 1))), -16, 30)
    return busy
  }
  begin('strided')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(family) },
    choose(mode) { begin(mode as Family) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
