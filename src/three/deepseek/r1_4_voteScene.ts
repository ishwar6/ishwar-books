import { BoxGeometry, Color, InstancedMesh, Matrix4, MeshStandardMaterial, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { BALLOTS, DEEP, K, PILES, RIGHT, WIDE, top, type VoteMode } from './r1_4'

/** `cast`: how many of the 64 ballots have fallen. `right` and `rival`: ballots in the two towers that matter. */
export interface VoteStatus { mode: VoteMode; cast: number; right: number; rival: number; done: boolean }
const CELL = 0.085, H = 0.052, FLOOR = -0.72, PER_SECOND = 14
const X = (v: number) => ((v % WIDE) - (WIDE - 1) / 2) * CELL
const Z = (v: number) => (Math.floor(v / WIDE) - (DEEP - 1) / 2) * CELL

/** A board with one square for each answer from 000 to 999. Ballots fall on it and pile up; the tallest tower wins the vote. */
export function createVoteScene(host: HTMLElement, o: OptimOptions<VoteStatus>): OptimControls {
  let still = o.still, playing = !still, mode: VoteMode = 'scatter', clock = 0, cast = still ? K : 0
  const stage = new Stage(host, { fov: 30, distance: 6.4, yaw: -0.5, pitch: 0.5, pitchRange: [0.1, 1.3], fit: [2.05, 1.5] }), { root } = stage
  // 1,000 flat squares that never move: plain boxes, so the board stays cheap on a phone.
  const board = new InstancedMesh(new BoxGeometry(CELL * 0.86, 0.03, CELL * 0.86), new MeshStandardMaterial({ roughness: 0.6 }), WIDE * DEEP)
  const m = new Matrix4()
  for (let v = 0; v < WIDE * DEEP; v++) { board.setMatrixAt(v, m.makeTranslation(X(v), FLOOR - 0.02, Z(v))); board.setColorAt(v, new Color()) }
  root.add(board)
  const ballots = new Cells(root, K, 0.1)
  const good = tag('', 'is-focus'), bad = tag('', 'is-focus'), first = tag('000'), last = tag('999')
  o.labels.replaceChildren(good, bad, first, last)
  const count = (pile: number) => BALLOTS[mode].slice(0, cast).filter((b) => b.pile === pile).length
  const rivalPile = () => PILES[mode].indexOf(top(mode))
  const report = () => o.onStatus({ mode, cast, right: count(0), rival: count(rivalPile()), done: cast === K })

  function place() {
    const c = tint(stage), tile = new Color().copy(c.muted).lerp(c.bg, 0.62), lit = new Map(PILES[mode].map(([v], i) => [v, i]))
    for (let v = 0; v < WIDE * DEEP; v++) {
      const i = lit.get(v)
      board.setColorAt(v, i === undefined ? tile : i === 0 ? c.green : c.pink)
    }
    if (board.instanceColor) board.instanceColor.needsUpdate = true
    BALLOTS[mode].forEach((b, i) => {
      if (i >= cast) { ballots.hide(i); return }
      const v = PILES[mode][b.pile][0]
      ballots.set(i, X(v), FLOOR + (b.level + 0.5) * H, Z(v), CELL * 1.15, H * 0.86, CELL * 1.15, b.pile ? c.pink : c.green)
    })
    const r = count(0), w = count(rivalPile())
    good.textContent = `right value: ${r}`
    bad.textContent = mode === 'agree' ? `one wrong value: ${w}` : `best wrong value: ${w}`
    paint(good, c.green); paint(bad, c.pink); paint(first, c.muted); paint(last, c.muted)
    bad.style.opacity = w ? '1' : '0'
    good.style.opacity = r ? '1' : '0'
    if (still) ballots.jump()
    stage.invalidate()
  }
  const swing = { t: 0 }, at = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing && cast < K) {
      clock += dt
      const next = Math.min(K, Math.floor(clock * PER_SECOND))
      if (next !== cast) { cast = next; place(); report() }
    }
    if (playing) sway(stage, dt, swing, 0.05)
    const k = dt || 1 / 60
    busy = ballots.move(k, 12) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const rival = PILES[mode][rivalPile()][0]
    pin(good, stage, at.set(X(RIGHT), FLOOR + count(0) * H, Z(RIGHT)), 0, -14)
    pin(bad, stage, at.set(X(rival), FLOOR + count(rivalPile()) * H, Z(rival)), 0, -14)
    pin(first, stage, at.set(X(0), FLOOR, Z(0)), -14, -8)
    pin(last, stage, at.set(X(999), FLOOR, Z(999)), 10, 16)
    return busy
  }
  place()
  report()
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { clock = 0; cast = still ? K : 0; place(); report() },
    choose(m) { mode = m as VoteMode; clock = 0; cast = still ? K : 0; place(); report() },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
