import { Color, CylinderGeometry, Mesh, MeshStandardMaterial, Vector3 } from 'three'
import { approach, ease, Stage } from '../stage'
import { ball, paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { chosen, indexScore, OLD, readSome } from './part3'

/** `step`: 0 score, 1 pick, 2 read. `word`: the word that the scout scores now. */
export interface ScoutStatus { k: number; step: number; word: number; done: boolean }
const N = OLD.length, GAP = 0.42, ZERO = 0, UNIT = 0.16, KEY = -0.72, UP = 1.02
const X = (i: number) => (i - (N - 1) / 2) * GAP
/** The words of the table get more time than the others. */
const TIME = OLD.map((_, i) => (i < 3 ? 2 : 0.75)), FROM = TIME.map((_, i) => TIME.slice(0, i).reduce((a, b) => a + b, 0))
const PICK = FROM[N - 1] + TIME[N - 1], READ = PICK + 2.6, MIX = READ + 2.2, END = MIX + 0.9

/** A small scout gives each word a score. The best stay, the others sink, and the large attention makes its own shares for those that stay. */
export function createScoutScene(host: HTMLElement, o: OptimOptions<ScoutStatus>): OptimControls {
  let still = o.still, playing = !still, k = 2, t = 0, said = ''
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: 0.24, pitch: 0.2, pitchRange: [-0.1, 1.2], fit: [1.86, 1.2] }), { root } = stage
  const bars = new Cells(root, N * 3, 0.1), keys = new Cells(root, N, 0.12), values = new Cells(root, N, 0.12), zero = new Cells(root, 1, 0.02)
  const scout = ball(0.06), large = ball(0.15), rod = new CylinderGeometry(1, 1, 1, 12)
  const beams = OLD.map(() => { const m = new Mesh(rod, new MeshStandardMaterial({ roughness: 0.5 })); root.add(m); return m })
  root.add(scout, large)
  const names = OLD.map((w) => tag(w.name, 'is-name')), tops = OLD.map(() => tag('', 'is-focus')), who = tag('scout', 'is-focus'), cut = tag('', 'is-focus')
  o.labels.replaceChildren(...names, ...tops, who, cut)
  const mid = new Vector3(), dir = new Vector3(), axis = new Vector3(0, 1, 0)
  const topAt = OLD.map(() => ZERO), lift = OLD.map(() => 0), side = OLD.map((_, i) => X(i)), goTo = [...side]

  const stepAt = () => (t < PICK ? 0 : t < READ ? 1 : 2)
  const wordAt = () => { let i = 0; while (i < N - 1 && t >= FROM[i + 1]) i++; return i }
  function report() {
    const s: ScoutStatus = { k, step: stepAt(), word: wordAt(), done: t >= END }, key = Object.values(s).join()
    if (key !== said) { said = key; o.onStatus(s) }
  }
  function place() {
    const c = tint(stage), step = stepAt(), now = wordAt(), set = chosen(k), { shares, out } = readSome(set)
    const faint = new Color().copy(c.muted).lerp(c.bg, 0.55), soft = new Color().copy(c.amber).lerp(c.bg, 0.35)
    OLD.forEach((w, i) => {
      const at = set.indexOf(i), stays = at >= 0, out = step > 0 && !stays, seen = step > 0 || i <= now
      const inside = (t - FROM[i]) / TIME[i], raw = step === 0 && i === now && inside < 0.55, scored = step > 0 || i < now || (i === now && inside >= 0.55)
      // the two matches of the small heads: above the line they count, below it ReLU cuts them
      w.m.forEach((m, j) => {
        const id = i * 3 + j
        raw && inside > 0.1 ? bars.set(id, X(i) + (j ? 0.07 : -0.07), ZERO + (m * UNIT) / 2, 0, 0.11, Math.max(0.02, Math.abs(m) * UNIT), 0.16, m > 0 ? (j ? soft : c.amber) : faint) : bars.hide(id)
      })
      const score = indexScore(i), share = stays ? shares[at] : 0, reading = step === 2 && t > READ + 0.9
      if (scored && step < 2) bars.set(i * 3 + 2, X(i), ZERO + Math.max(0.02, score * UNIT) / 2, 0, 0.2, Math.max(0.02, score * UNIT), 0.2, out ? faint : c.amber)
      else bars.hide(i * 3 + 2)
      lift[i] = step === 2 && stays ? 0.6 : step > 0 && !stays ? -0.12 : 0
      goTo[i] = step === 2 && stays ? (at - (k - 1) / 2) * 0.86 : X(i)   // the chosen words step forward into the middle
      const y = KEY + lift[i], low = out ? 0.09 : 0.18
      keys.set(i, goTo[i], y, step === 2 && stays ? 0.3 : 0, 0.3, low, 0.3, out ? faint : c.blue)
      const tall = 0.02 + share * 0.95
      reading && stays ? values.set(i, goTo[i], y + 0.11 + tall / 2, 0.3, 0.24, tall, 0.24, c.violet) : values.hide(i)
      topAt[i] = raw ? ZERO + Math.max(0.05, relMax(w.m) * UNIT) : step < 2 ? ZERO + score * UNIT : y + 0.11 + tall
      tops[i].textContent = step < 2 ? (scored ? `${score}` : '') : reading && stays ? `${Math.round(share * 100)}%` : ''
      tops[i].style.opacity = tops[i].textContent && !(step === 1 && out) ? '1' : '0'
      paint(tops[i], step < 2 ? c.amber : c.violet)
      names[i].style.opacity = out ? '0.4' : seen ? '1' : '0.6'
      paint(names[i], out ? c.muted : c.text)
      beams[i].material.color.copy(c.amber)
    })
    const mixed = t >= MIX, worst = Math.min(...OLD[now].m)
    step < 2 ? zero.set(0, 0, ZERO - 0.008, -0.02, N * GAP, 0.012, 0.03, faint) : zero.hide(0)
    cut.textContent = `${worst} counts as 0`.replace('-', '\u2212')
    cut.style.opacity = step === 0 && worst < 0 && now < 3 && t - FROM[now] > 0.25 && t - FROM[now] < TIME[now] * 0.55 ? '1' : '0'
    paint(cut, c.muted)
    scout.material.color.copy(c.amber)
    large.material.color.copy(mixed ? c.green : c.amber)
    who.textContent = step === 0 ? 'scout' : step === 1 ? `the best ${k} stay` : mixed ? `result ${out.toFixed(1)}` : 'large attention'
    paint(who, mixed ? c.green : step === 1 ? c.text : c.amber)
    if (still) for (const cells of [bars, keys, values, zero]) cells.jump()
  }
  const relMax = (m: number[]) => Math.max(0, ...m)
  function begin() {
    t = still ? END : 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }, head = new Vector3(X(0), UP, 0)
  function update(dt: number) {
    let busy = (playing && t < END) || playing || stage.dragging
    if (playing) {
      if (t < END) { t = Math.min(END, t + dt); place(); report() }
      sway(stage, dt, swing)
    }
    const f = dt || 1 / 60, step = stepAt()
    busy = bars.move(f, 9) || busy
    busy = keys.move(f, 6) || busy
    busy = values.move(f, 6) || busy
    busy = zero.move(f, 6) || busy
    // the scout walks over all the words; the large reader stands in the middle of the chosen ones
    goTo.forEach((x, i) => { side[i] = still ? x : side[i] + (x - side[i]) * approach(f, 6); if (Math.abs(x - side[i]) > 0.002) busy = true })
    const goal = step === 0 ? X(wordAt()) : 0
    head.x = still ? goal : head.x + (goal - head.x) * approach(f, 9)
    if (Math.abs(goal - head.x) > 0.002) busy = true
    scout.visible = step === 0
    scout.position.set(head.x, UP, 0)
    large.visible = step === 2
    large.scale.setScalar(ease((t - READ) / 0.5))
    large.position.set(0, UP, 0.3)
    const set = chosen(k), { shares } = readSome(set)
    beams.forEach((b, i) => {
      const at = set.indexOf(i), a = step === 0 ? scout.position : large.position, grow = step === 0 ? 1 : ease((t - READ - 0.4) / 0.6)
      b.visible = (step === 0 && i === wordAt()) || (step === 2 && at >= 0 && grow > 0)
      if (!b.visible) return
      const thick = step === 0 ? 0.008 : 0.006 + shares[at] * 0.05
      dir.set(side[i], step === 0 ? KEY : topAt[i], step === 0 ? 0 : 0.3).sub(a).multiplyScalar(grow)
      mid.copy(a).addScaledVector(dir, 0.5)
      b.position.copy(mid)
      b.scale.set(thick, dir.length(), thick)
      b.quaternion.setFromUnitVectors(axis, dir.normalize())
    })
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    names.forEach((el, i) => pin(el, stage, new Vector3(side[i], KEY + lift[i] - 0.1, step === 2 && goTo[i] !== X(i) ? 0.45 : 0.15), 0, 14))
    tops.forEach((el, i) => pin(el, stage, new Vector3(side[i], topAt[i], step === 2 ? 0.3 : 0), step === 2 ? 36 : 0, step === 2 ? 8 : -13))
    pin(cut, stage, new Vector3(X(wordAt()) + 0.2, ZERO - 0.25, 0), 62, 0)
    pin(who, stage, new Vector3(step === 0 ? head.x : 0, UP, 0), 0, step === 2 ? -26 : -18)
    return busy
  }
  begin()
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin() },
    choose(mode) { k = Number(mode); begin() },
    setPlaying(on) { const again = on && still && t >= END; playing = on; still = o.still && !on; if (again) begin(); stage.invalidate() },
    dispose() { rod.dispose(); stage.dispose(); o.labels.replaceChildren() },
  }
}
