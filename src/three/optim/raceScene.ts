import { BufferAttribute, BufferGeometry, Color, DoubleSide, LineBasicMaterial, LineSegments, Mesh, MeshBasicMaterial, MeshStandardMaterial, PlaneGeometry, Float32BufferAttribute, Vector3 } from 'three'
import { Stage } from '../stage'
import { Trail, ball, paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from './kit'
import { TARGET, crossing, lossAt, track, type Clock, type Runner } from './maths'

export interface RaceStatus { clock: Clock; now: number; loss: Record<Runner, number>; finish: Record<Runner, number>; home: Record<Runner, boolean>; done: boolean }
const CUTS = 240, WIDE = 3.4, HIGH = 1.5, MAX = 3, MIN = 1.95, TIME = 11
const Y = (loss: number) => ((Math.min(MAX, Math.max(MIN, loss)) - MIN) / (MAX - MIN)) * HIGH - 0.7
const LANE: Record<Runner, number> = { adamw: -0.42, combined: 0.42 }

export function createRaceScene(host: HTMLElement, o: OptimOptions<RaceStatus>): OptimControls {
  let still = o.still, playing = !still, clock: Clock = 'tokens', now = 0, rest = 0, end = 1, told = 0
  const stage = new Stage(host, { fov: 28, distance: 6, yaw: -0.42, pitch: 0.36, pitchRange: [0, 1.2], fit: [2.06, 1.2] }), { root } = stage
  const X = (v: number) => (v / end - 0.5) * WIDE
  const lanes = (['adamw', 'combined'] as Runner[]).map((id) => {
    const wall = new Mesh(new BufferGeometry(), new MeshBasicMaterial({ transparent: true, opacity: 0.22, side: DoubleSide, depthWrite: false }))
    const head = ball(0.062), flag = ball(0.05)
    wall.frustumCulled = false
    root.add(wall, head, flag)
    return { id, wall, head, flag, line: null as Trail | null, ghost: null as Trail | null, path: track(id, 'tokens'), finish: 1, last: 1, first: 0, name: tag(id === 'adamw' ? 'AdamW' : o.once ? 'My recipe' : 'Combined method', 'is-focus'), mark: tag('', 'is-name opt-mark') }
  })
  const plane = new Mesh(new PlaneGeometry(WIDE, 1.5).rotateX(-Math.PI / 2), new MeshBasicMaterial({ transparent: true, opacity: 0.13, side: DoubleSide, depthWrite: false }))
  plane.position.y = Y(TARGET)
  const floor = new LineSegments(new BufferGeometry(), new LineBasicMaterial({ transparent: true, opacity: 0.5 }))
  const rim = new LineSegments(new BufferGeometry().setAttribute('position', new Float32BufferAttribute([[-1, -1], [1, -1], [1, -1], [1, 1], [1, 1], [-1, 1], [-1, 1], [-1, -1]].flatMap(([a, b]) => [(a * WIDE) / 2, Y(TARGET), b * 0.75]), 3)), new LineBasicMaterial({ transparent: true, opacity: 0.8 }))
  root.add(floor, plane, rim)
  const goal = tag(`Target loss ${TARGET}`, 'opt-goal'), ticks = Array.from({ length: 5 }, () => tag(''))
  let steps: number[] = []

  function begin(which: Clock) {
    clock = which
    lanes.forEach((l) => { l.path = track(l.id, which); l.finish = crossing(l.path); l.first = crossing(l.path, MAX); l.last = l.path[l.path.length - 1][0] })
    end = Math.max(...lanes.map((l) => l.finish)) * 1.06
    lanes.forEach((l) => {
      l.last = Math.min(end, l.last)
      const pts: Vector3[] = [], wall = new Float32Array((CUTS + 1) * 6), index: number[] = []
      for (let i = 0; i <= CUTS; i++) {
        const v = l.first + (i / CUTS) * (l.last - l.first), p = new Vector3(X(v), Y(lossAt(l.path, v)), LANE[l.id])
        pts.push(p)
        wall.set([p.x, p.y, p.z, p.x, -0.7, p.z], i * 6)
        if (i < CUTS) index.push(i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 2, i * 2 + 1, i * 2 + 3)
      }
      l.line?.dispose()
      l.line = new Trail(pts, 0.017)
      l.wall.geometry.dispose()
      l.wall.geometry = new BufferGeometry().setAttribute('position', new BufferAttribute(wall, 3))
      l.wall.geometry.setIndex(index)
      l.flag.position.set(X(l.finish), Y(TARGET), LANE[l.id])
      l.mark.textContent = which === 'tokens' ? `${l.finish.toFixed(1)}M` : `${Math.round(l.finish)} s`
      root.add(l.line.mesh)
      if (o.once) {   // the whole curve, faint, so the result is there before the race is over
        l.ghost?.dispose()
        l.ghost = new Trail(pts, 0.011)
        Object.assign(l.ghost.mesh.material, { transparent: true, opacity: 0.38, depthWrite: false })
        root.add(l.ghost.mesh)
      }
    })
    const gap = which === 'tokens' ? 5 : 100
    steps = Array.from({ length: 5 }, (_, i) => i * gap).filter((v) => v <= end)
    ticks.forEach((t, i) => { t.textContent = i < steps.length ? (which === 'tokens' ? (i ? `${steps[i]}M` : '0 tokens') : `${steps[i]} s`) : '' })
    const lines = steps.flatMap((v) => [X(v), -0.7, -0.75, X(v), -0.7, 0.75])
    lines.push(-WIDE / 2, -0.7, -0.75, WIDE / 2, -0.7, -0.75, -WIDE / 2, -0.7, 0.75, WIDE / 2, -0.7, 0.75)
    floor.geometry.dispose()
    floor.geometry = new BufferGeometry().setAttribute('position', new Float32BufferAttribute(lines, 3))
    now = still ? end : o.once ? Math.min(...lanes.map((l) => l.first)) : 0   // no wait for the curves to enter
    rest = 0
    if (ready) theme()
    report()
    stage.invalidate()
  }
  const report = () => {
    const of = <T,>(f: (l: (typeof lanes)[number]) => T) => Object.fromEntries(lanes.map((l) => [l.id, f(l)])) as Record<Runner, T>
    o.onStatus({ clock, now, loss: of((l) => lossAt(l.path, Math.min(now, l.last))), finish: of((l) => l.finish), home: of((l) => now >= l.finish), done: now >= end })
  }
  function theme() {
    const c = tint(stage), hue: Record<Runner, Color> = { adamw: c.amber, combined: c.blue }
    lanes.forEach((l) => {
      l.wall.material.color.copy(hue[l.id])
      l.line!.mesh.material.color.copy(hue[l.id])
      l.ghost?.mesh.material.color.copy(hue[l.id])
      ;(l.head.material as MeshStandardMaterial).color.copy(hue[l.id])
      ;(l.flag.material as MeshStandardMaterial).color.copy(c.green)
      paint(l.name, hue[l.id])
      paint(l.mark, c.green)
    })
    ;(plane.material as MeshBasicMaterial).color.copy(c.green)
    ;(rim.material as LineBasicMaterial).color.copy(c.green)
    ;(floor.material as LineBasicMaterial).color.copy(c.muted)
    paint(goal, c.green)
  }
  const swing = { t: 0 }, v = new Vector3()
  let ready = false
  const resting = () => !!o.once && now >= end
  function update(dt: number) {
    const moving = playing && !resting()   // asked first, so the frame that ends the race is drawn
    if (playing) {
      if (now < end) {
        now = Math.min(end, now + (dt * end) / TIME)
        if ((told += dt) > 0.1 || now === end) { told = 0; report() }
      } else if (!o.once && (rest += dt) > 4.5) begin(clock === 'tokens' ? 'seconds' : 'tokens')
      if (!resting()) sway(stage, dt, swing, 0.05)
    }
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    lanes.forEach((l) => {
      // the curve enters the picture when the loss drops below 3
      const t = Math.max(l.first, Math.min(now, l.last)), home = now >= l.finish, seg = ((t - l.first) / (l.last - l.first)) * CUTS
      l.line!.show(seg)
      l.wall.geometry.setDrawRange(0, Math.floor(seg) * 6)
      l.head.position.set(X(t), Y(lossAt(l.path, t)), LANE[l.id])
      l.flag.visible = home || !!o.once
      l.mark.style.opacity = home || o.once ? '1' : '0'
      pin(l.mark, stage, l.flag.position, 0, l.id === 'combined' ? 24 : -24)
      // AdamW stops just after its mark, so its name moves below the line there
      pin(l.name, stage, l.head.position, 0, l.id === 'adamw' && home ? 30 : -28)
    })
    pin(goal, stage, v.set(-WIDE / 2, Y(TARGET), 0.75), 46, 14)
    ticks.forEach((el, i) => { if (i < steps.length) pin(el, stage, v.set(X(steps[i]), -0.7, 0.75), 0, 16) })
    return moving || stage.dragging
  }
  o.labels.replaceChildren(goal, ...ticks, ...lanes.flatMap((l) => [l.mark, l.name]))
  begin('tokens')
  ready = true
  stage.start((dt) => update(Math.max(0, dt)), theme)
  return {
    again() { begin(clock) },
    choose(mode) { begin(mode as Clock) },
    setPlaying(on) { playing = on; still = o.still && !on; if (on && now >= end && !o.once) begin(clock); stage.invalidate() },
    dispose() { lanes.forEach((l) => { l.line?.dispose(); l.ghost?.dispose() }); stage.dispose(); o.labels.replaceChildren() },
  }
}
