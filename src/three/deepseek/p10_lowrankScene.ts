import { Color, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { SIDE, full, strips } from './p10'

/** `rank`: 0 shows the full grid, 1 to 3 show the two strips of that rank. */
export interface LowrankStatus { rank: number; done: boolean }
const C = 0.2, GAP = 0.16, MAXR = 3, WAIT = 1.8
// the grid sits at the lower right; the tall strip stands to its left and the wide strip lies above it
const GX = (k: number) => (k - (SIDE - 1) / 2) * C + 0.3, GY = (r: number) => ((SIDE - 1) / 2 - r) * C - 0.3
const LEFT = GX(0) - C / 2 - GAP, TOP = GY(0) + C / 2 + GAP

/** A grid of 6 by 6 numbers, and the same job done by a tall strip times a wide strip. */
export function createLowrankScene(host: HTMLElement, o: OptimOptions<LowrankStatus>): OptimControls {
  let still = o.still, playing = !still, rank = still ? 1 : 0, clock = 0, played = still
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: -0.3, pitch: 0.28, pitchRange: [-0.2, 1.1], fit: [1.5, 1.12] }), { root } = stage
  const grid = new Cells(root, full, 0.1), tall = new Cells(root, SIDE * MAXR, 0.1), wide = new Cells(root, SIDE * MAXR, 0.1)
  const gridName = tag('', 'is-focus'), tallName = tag('', 'is-focus'), wideName = tag('', 'is-focus')
  o.labels.replaceChildren(gridName, tallName, wideName)
  const report = () => o.onStatus({ rank, done: played })

  function place() {
    const c = tint(stage), ghost = new Color().copy(c.muted).lerp(c.bg, 0.7)
    for (let r = 0; r < SIDE; r++) for (let k = 0; k < SIDE; k++) {
      if (rank) grid.set(r * SIDE + k, GX(k), GY(r), -0.12, C * 0.3, C * 0.3, 0.03, ghost)
      else grid.set(r * SIDE + k, GX(k), GY(r), 0, C * 0.86, C * 0.86, 0.1, c.blue)
    }
    for (let r = 0; r < SIDE; r++) for (let j = 0; j < MAXR; j++) {
      // column j of the tall strip counts from the grid outwards
      if (j < rank) tall.set(r * MAXR + j, LEFT - C / 2 - j * C, GY(r), 0.1, C * 0.86, C * 0.86, 0.1, c.amber); else tall.hide(r * MAXR + j)
      if (j < rank) wide.set(r * MAXR + j, GX(r), TOP + C / 2 + j * C, 0.1, C * 0.86, C * 0.86, 0.1, c.green); else wide.hide(r * MAXR + j)
    }
    gridName.textContent = rank ? 'the grid is never built' : `${full} numbers`
    tallName.textContent = `${SIDE * rank}`
    wideName.textContent = `${SIDE * rank}`
    paint(gridName, rank ? c.muted : c.blue); paint(tallName, c.amber); paint(wideName, c.green)
    tallName.style.opacity = wideName.style.opacity = rank ? '1' : '0'
    if (still) for (const cells of [grid, tall, wide]) cells.jump()
    stage.invalidate()
  }
  const swing = { t: 0 }, at = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing && !played) {
      clock += dt
      if (clock >= WAIT) { rank = 1; played = true; place(); report() }
    }
    if (playing) sway(stage, dt, swing, 0.05)
    const k = dt || 1 / 60
    busy = grid.move(k, 6) || busy
    busy = tall.move(k, 6) || busy
    busy = wide.move(k, 6) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    pin(gridName, stage, at.set(0.3, GY(SIDE - 1) - C / 2, 0), 0, 20)
    pin(tallName, stage, at.set(LEFT - (rank * C) / 2, GY(SIDE - 1) - C / 2, 0.1), 0, 20)
    pin(wideName, stage, at.set(GX(SIDE - 1) + C / 2, TOP + (rank * C) / 2, 0.1), 22, 0)
    return busy
  }
  place()
  report()
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { rank = still ? 1 : 0; clock = 0; played = still; place(); report() },
    choose(mode) { rank = Number(mode); played = true; place(); report() },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
