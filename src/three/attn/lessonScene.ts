import { Color, ConeGeometry, Mesh, MeshStandardMaterial, Vector3 } from 'three'
import { Stage } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from '../infer/cells'
import { LESSON_STEPS, lessonRun, LINE, TARGET, type Lesson } from './part3'

/** `at`: how many training steps are done. */
export interface LessonStatus { mode: Lesson; at: number; done: boolean }
const N = LINE.length, GAP = 0.4, SHARE = 0.16, TALL = 2.1, ZERO = -0.76, UNIT = 0.14, WIDE = 0.27, EDGE = 0.014, WAIT = 1.6, PACE = 18
const X = (i: number) => (i - (N - 1) / 2) * GAP

/** Below: the matches of the scout (a match above 0 is the score), with the push that the loss gives to each. Above: its shares (solid) inside the shares of the real attention (outlines). */
export function createLessonScene(host: HTMLElement, o: OptimOptions<LessonStatus>): OptimControls {
  let still = o.still, playing = !still, mode: Lesson = 'learns', run = lessonRun(mode), t = 0, said = ''
  const stage = new Stage(host, { fov: 30, distance: 5, yaw: 0.16, pitch: 0.16, pitchRange: [-0.1, 1.2], fit: [1.86, 1.36] }), { root } = stage
  const lines = new Cells(root, N * 12, 0.02), plates = new Cells(root, 2, 0.02), guess = new Cells(root, N, 0.08), scores = new Cells(root, N, 0.08)
  const cone = new ConeGeometry(0.075, 0.13, 20), arrows = LINE.map(() => { const m = new Mesh(cone, new MeshStandardMaterial({ roughness: 0.5 })); root.add(m); return m })
  const names = LINE.map((w) => tag(w)), real = tag('outline: real attention', 'is-focus'), mine = tag('solid: guess of the scout', 'is-focus'), low = tag('', 'is-focus')
  o.labels.replaceChildren(...names, real, mine, low)
  const at = () => Math.max(0, Math.min(LESSON_STEPS, Math.floor((t - WAIT) * PACE))), END = WAIT + LESSON_STEPS / PACE
  function report() {
    const s: LessonStatus = { mode, at: at(), done: t >= END }, key = Object.values(s).join()
    if (key !== said) { said = key; o.onStatus(s) }
  }
  function place() {
    const c = tint(stage), now = run[at()], faint = new Color().copy(c.muted).lerp(c.bg, 0.6), red = new Color(stage.palette.light ? '#c62828' : '#ff7b72')
    plates.set(0, 0, SHARE - 0.012, 0, N * GAP + 0.05, 0.02, 0.5, faint)
    plates.set(1, 0, ZERO - 0.008, 0, N * GAP + 0.05, 0.012, 0.3, faint)
    TARGET.forEach((p, i) => {
      const h = p * TALL, w = WIDE + 0.03, r = w / 2, y = SHARE + h / 2
      for (let e = 0; e < 4; e++) {
        const a = e & 1 ? r : -r, b = e & 2 ? 1 : 0
        lines.set(i * 12 + e, X(i) + a, y, b ? r : -r, EDGE, h, EDGE, c.green)
        lines.set(i * 12 + 4 + e, X(i), SHARE + b * h, a, w, EDGE, EDGE, c.green)
        lines.set(i * 12 + 8 + e, X(i) + a, SHARE + b * h, 0, EDGE, EDGE, w, c.green)
      }
      const g = now.guess[i] * TALL, m = now.match[i] * UNIT, off = m < 0
      guess.set(i, X(i), SHARE + g / 2, 0, WIDE - 0.05, g, WIDE - 0.05, c.amber)
      scores.set(i, X(i), ZERO + m / 2, 0, WIDE - 0.05, Math.abs(m), WIDE - 0.05, off ? red : c.amber)
      // the push on a score: up where the guess is too small, down where it is too large
      const push = now.push[i], size = Math.min(1.25, Math.sqrt(Math.abs(push)) * 2.6), a = arrows[i]
      a.visible = Math.abs(push) > 0.004
      a.scale.setScalar(Math.max(0.001, size))
      a.rotation.z = push < 0 ? Math.PI : 0
      a.position.set(X(i), ZERO + Math.max(0, m) + 0.1, 0)
      a.material.color.copy(c.text)
    })
    names.forEach((n) => paint(n, c.text))
    paint(real, c.green)
    paint(mine, c.amber)
    const dead = mode === 'dead'
    low.textContent = dead ? 'all below 0: no push' : t >= END ? 'matches: no push is left' : 'matches, pushed up or down'
    paint(low, dead ? red : c.text)
    if (still) for (const cells of [lines, plates, guess, scores]) cells.jump()
  }
  function begin(next: Lesson) {
    mode = next
    run = lessonRun(mode)
    t = still ? END : 0
    place()
    report()
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      if (t < END) { t = Math.min(END, t + dt); place(); report() }
      sway(stage, dt, swing)
    }
    for (const cells of [lines, plates, guess, scores]) busy = cells.move(dt || 1 / 60, 12) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    names.forEach((el, i) => pin(el, stage, new Vector3(X(i), ZERO - (mode === 'dead' ? 0.4 : 0.14), 0.1), 0, 12))
    pin(real, stage, new Vector3(0, SHARE + 0.86, 0), 0, -48)
    pin(mine, stage, new Vector3(0, SHARE + 0.86, 0), 0, -17)
    pin(low, stage, new Vector3(0, ZERO - (mode === 'dead' ? 0.4 : 0.14), 0.1), -12, 46)
    return busy
  }
  begin('learns')
  stage.start((dt) => update(Math.max(0, dt)), place)
  return {
    again() { begin(mode) },
    choose(next) { begin(next as Lesson) },
    setPlaying(on) { const again = on && still && t >= END; playing = on; still = o.still && !on; if (again) begin(mode); stage.invalidate() },
    dispose() { cone.dispose(); stage.dispose(); o.labels.replaceChildren() },
  }
}
