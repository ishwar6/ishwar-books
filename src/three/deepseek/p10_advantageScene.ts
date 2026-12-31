import { Color, DoubleSide, Mesh, MeshBasicMaterial, PlaneGeometry, Vector3 } from 'three'
import { Stage, approach } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { advantage, GROUPS } from './p10'

/** `r`: the rewards of the four answers, each 0, 1 or 2. `judged`: the mean is shown. */
export interface AdvantageStatus { r: number[]; judged: boolean }
const N = 4, GAP = 0.62, FLOOR = -0.7, UNIT = 0.55, WIDE = 0.36, WAIT = 1.6
const X = (i: number) => (i - (N - 1) / 2) * GAP

/** Four bars are four rewards. A sheet lies at their mean. Each bar's distance from the sheet, in units of the spread, is its advantage. */
export function createAdvantageScene(host: HTMLElement, o: OptimOptions<AdvantageStatus>): OptimControls {
  let still = o.still, playing = !still, r = [...GROUPS[0][1]], judged = still, clock = 0
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: -0.4, pitch: 0.26, pitchRange: [0, 1.15], fit: [1.75, 1.1] }), { root } = stage
  const bars = new Cells(root, N * 2, 0.08)
  const sheet = new Mesh(new PlaneGeometry(N * GAP + 0.5, 1.0).rotateX(-Math.PI / 2), new MeshBasicMaterial({ transparent: true, opacity: 0, side: DoubleSide, depthWrite: false }))
  root.add(sheet)
  let sheetY = FLOOR
  const marks = Array.from({ length: N }, () => tag('', 'is-focus')), names = Array.from({ length: N }, (_, i) => tag(`answer ${i + 1}`)), avg = tag('', 'is-focus')
  o.labels.replaceChildren(...marks, ...names, avg)
  const report = () => o.onStatus({ r: [...r], judged })
  const sign = (v: number) => `${v > 0 ? '+' : v < 0 ? '\u2212' : ''}${Math.abs(v).toFixed(3)}`

  function place() {
    const c = tint(stage), { mean, adv } = advantage(r), flat = new Color().copy(c.muted).lerp(c.bg, 0.3)
    for (let i = 0; i < N; i++) {
      const side = !judged ? c.blue : adv[i] > 1e-9 ? c.green : adv[i] < -1e-9 ? c.pink : flat
      bars.set(i, X(i), FLOOR - 0.03, 0, WIDE + 0.08, 0.05, WIDE + 0.08, flat)   // the answer itself: a tile on the floor
      if (r[i]) bars.set(N + i, X(i), FLOOR + (r[i] * UNIT) / 2, 0, WIDE, r[i] * UNIT, WIDE, side); else bars.hide(N + i)
      marks[i].textContent = judged ? sign(adv[i]) : `reward ${r[i]}`
      paint(marks[i], judged ? (adv[i] > 1e-9 ? c.green : adv[i] < -1e-9 ? c.pink : c.text) : c.text)
      paint(names[i], c.muted)
    }
    avg.textContent = `mean ${mean.toFixed(2)}`
    avg.style.opacity = judged ? '1' : '0'
    paint(avg, c.amber)
    sheet.material.color.copy(c.amber)
    if (still) { bars.jump(); sheetY = FLOOR + mean * UNIT; sheet.material.opacity = judged ? 0.34 : 0 }
    stage.invalidate()
  }
  const swing = { t: 0 }, at = new Vector3()
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing && !judged) {
      clock += dt
      if (clock >= WAIT) { judged = true; place(); report() }
    }
    if (playing) sway(stage, dt, swing, 0.05)
    const k = dt || 1 / 60, a = approach(k, 6), want = judged ? 0.34 : 0, y = FLOOR + advantage(r).mean * UNIT
    busy = bars.move(k, 7) || busy
    if (Math.abs(want - sheet.material.opacity) > 0.004) { sheet.material.opacity += (want - sheet.material.opacity) * a; busy = true } else sheet.material.opacity = want
    if (Math.abs(y - sheetY) > 0.0005) { sheetY += (y - sheetY) * a; busy = true } else sheetY = y
    sheet.visible = sheet.material.opacity > 0.004
    sheet.position.set(0, sheetY, 0)
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    for (let i = 0; i < N; i++) {
      pin(marks[i], stage, at.set(X(i), FLOOR + r[i] * UNIT, 0), 0, -16)
      pin(names[i], stage, at.set(X(i), FLOOR, 0.26), 0, 20)
    }
    pin(avg, stage, at.set(X(N - 1) + 0.42, sheetY, 0.5), 0, -14)
    return busy
  }
  place()
  report()
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { judged = still; clock = 0; place(); report() },
    /** `g2110`: show that group. `t2`: give answer 3 the next reward of 0, 1, 2. */
    choose(mode) {
      if (mode[0] === 'g') r = [...(GROUPS.find(([id]) => id === mode.slice(1)) ?? GROUPS[0])[1]]
      else { const i = Number(mode.slice(1)); r[i] = (r[i] + 1) % 3 }
      judged = true
      place()
      report()
    },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
