/* One round of GRPO as a picture, for the first tab of the DeepSeek-R1 demo. Eight pillars are the eight answers of a
   real saved group. The round has four beats: the answers are written, the two rules stack a block for each point,
   a sheet shows the group's average, and arrows show what one real update did to each answer. */
import { Color, ConeGeometry, DoubleSide, Mesh, MeshBasicMaterial, MeshStandardMaterial, PlaneGeometry, Vector3 } from 'three'
import { Stage, approach } from '../stage'
import { paint, pin, sway, tag, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'

/** change: the change of the log-probability of each whole answer after one real update on this group */
export interface RoundGroup { step: number; acc: number[]; fmt: number[]; change: number[] }
export interface RoundStatus { beat: number; group: number }
export const BEATS = 4

const N = 8, GAP = 0.47, FLOOR = -0.8, UNIT = 0.5, WIDE = 0.3, HOLD = [2.4, 3, 3.4, 6]
const X = (i: number) => (i - (N - 1) / 2) * GAP

export function createRoundScene(host: HTMLElement, o: OptimOptions<RoundStatus>, groups: RoundGroup[], first = 0): OptimControls {
  let still = o.still, playing = !still, held = false, group = first, beat = still ? BEATS - 1 : 0, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5.6, yaw: -0.42, pitch: 0.3, pitchRange: [0.02, 1.2], fit: [2.25, 1.12] }), { root } = stage
  const cells = new Cells(root, N * 3, 0.1)
  const sheet = new Mesh(new PlaneGeometry(N * GAP + 0.5, 0.95).rotateX(-Math.PI / 2), new MeshBasicMaterial({ transparent: true, opacity: 0, side: DoubleSide, depthWrite: false }))
  const cone = new ConeGeometry(0.5, 1, 20)
  const arrows = Array.from({ length: N }, () => new Mesh(cone, new MeshStandardMaterial({ roughness: 0.4 })))
  const size = new Float32Array(N), wantSize = new Float32Array(N)
  root.add(sheet, ...arrows)
  const marks = Array.from({ length: N }, () => tag('', 'opt-mark')), avg = tag('', 'is-focus')
  o.labels.replaceChildren(...marks, avg)
  let good = new Color(), bad = new Color(), flat = new Color(), accC = new Color(), fmtC = new Color()

  const rewards = () => groups[group].acc.map((a, i) => a + groups[group].fmt[i])
  const mean = () => rewards().reduce((p, q) => p + q, 0) / N
  const top = (i: number) => FLOOR + rewards()[i] * UNIT
  const report = () => o.onStatus({ beat, group })

  function colours() {
    const css = getComputedStyle(host), p = stage.palette
    const read = (name: string, fallback: Color) => { const v = css.getPropertyValue(name).trim(); return v ? new Color(v) : fallback.clone() }
    good = read('--demo-good', p.green)
    bad = read('--demo-bad', p.accent)
    accC = read('--demo-c1', p.blue)
    fmtC = read('--demo-c5', p.violet)
    flat = new Color().copy(p.muted).lerp(p.bg, 0.35)
    sheet.material.color.copy(p.text)
    paint(avg, p.text)
  }
  function layout() {
    const g = groups[group], r = rewards(), m = mean(), big = Math.max(...g.change.map(Math.abs), 1e-9)
    for (let i = 0; i < N; i++) {
      const side = r[i] > m + 1e-9 ? good : r[i] < m - 1e-9 ? bad : flat, judged = beat >= 2
      // the answer itself: a flat tile on the floor
      cells.set(i, X(i), FLOOR - 0.035, 0, WIDE + 0.08, 0.05, WIDE + 0.08, judged ? new Color().copy(side).lerp(stage.palette.bg, 0.35) : flat)
      // one block for each rule the answer passes: accuracy below, format above
      if (beat >= 1 && g.acc[i]) cells.set(N + i, X(i), FLOOR + UNIT / 2, 0, WIDE, UNIT * 0.94, WIDE, judged ? side : accC); else cells.hide(N + i)
      if (beat >= 1 && g.fmt[i]) cells.set(2 * N + i, X(i), FLOOR + (g.acc[i] ? UNIT : 0) + UNIT / 2, 0, WIDE, UNIT * 0.94, WIDE, judged ? new Color().copy(side).lerp(stage.palette.bg, 0.22) : fmtC); else cells.hide(2 * N + i)
      marks[i].textContent = beat >= 1 ? String(r[i]) : `#${i + 1}`
      const share = Math.abs(g.change[i]) / big
      wantSize[i] = beat >= 3 && share > 0.03 ? 0.11 + 0.17 * share : 0
      arrows[i].rotation.z = g.change[i] < 0 ? Math.PI : 0
      arrows[i].material.color.copy(g.change[i] < 0 ? bad : good)
    }
    avg.textContent = `group average ${m.toFixed(2)}`
    avg.style.opacity = beat >= 2 ? '1' : '0'
    sheet.position.set(0, FLOOR + m * UNIT, 0)
    if (still) { cells.jump(); size.set(wantSize); sheet.material.opacity = beat >= 2 ? 0.3 : 0 }
    stage.invalidate()
  }
  const swing = { t: 0 }, at = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing && !held) {
      clock += dt
      if (clock >= HOLD[beat]) { clock = 0; beat = (beat + 1) % BEATS; layout(); report() }
    }
    if (playing) sway(stage, dt, swing, 0.05)
    const k = dt || 1 / 60, a = approach(k, 7)
    busy = cells.move(k, 7) || busy
    const want = beat >= 2 ? 0.3 : 0
    if (Math.abs(want - sheet.material.opacity) > 0.004) { sheet.material.opacity += (want - sheet.material.opacity) * a; busy = true } else sheet.material.opacity = want
    sheet.visible = sheet.material.opacity > 0.004
    for (let i = 0; i < N; i++) {
      if (Math.abs(wantSize[i] - size[i]) > 0.0005) { size[i] += (wantSize[i] - size[i]) * a; busy = true } else size[i] = wantSize[i]
      arrows[i].visible = size[i] > 0.001
      arrows[i].scale.set(size[i] * 1.05, size[i] * 1.5, size[i] * 1.05)
      arrows[i].position.set(X(i), top(i) + 0.3 + size[i] * 0.75, 0)
    }
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    for (let i = 0; i < N; i++) pin(marks[i], stage, at.set(X(i), (beat >= 1 ? top(i) : FLOOR) + 0.14, 0))
    pin(avg, stage, at.set(X(N - 1) + 0.2, FLOOR + mean() * UNIT, 0.48), 0, -20)
    return busy
  }
  colours()
  layout()
  report()
  stage.start((dt) => update(Math.max(0, dt)), () => { colours(); layout() })
  return {
    again() { held = false; beat = 0; clock = 0; layout(); report() },
    /** `b2`: show beat 2 and stay there. `g3`: start the round of group 3. */
    choose(mode) {
      const v = Number(mode.slice(1))
      if (mode[0] === 'b') { beat = Math.min(BEATS - 1, Math.max(0, v)); held = true } else { group = Math.min(groups.length - 1, Math.max(0, v)); held = false; beat = still ? BEATS - 1 : 0 }
      clock = 0
      layout()
      report()
    },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { cone.dispose(); stage.dispose(); o.labels.replaceChildren() },
  }
}
