import { BufferAttribute, BufferGeometry, Color, Fog, IcosahedronGeometry, InstancedMesh, LineBasicMaterial, LineSegments, Matrix4, Mesh, MeshBasicMaterial, MeshStandardMaterial, QuadraticBezierCurve3, Quaternion, TubeGeometry, Vector3 } from 'three'
import { Stage, approach, type SceneControls } from './stage'
import { VIEW, edges, facing, groups, neighbors, positions, radius, topics, type GroupId } from './topicLayout'

export interface TopicControls extends SceneControls {
  focus(i: number): void
  /** Draw a learning path over the globe and turn to one of its topics. */
  route(stops: number[], at: number): void
}
interface Options { labels: HTMLElement; start: number; playing: boolean; onFocus(i: number): void; onOpen(i: number): void }

const STEPS = 14, PULSES = 26, LEG = 0.55, LEG_CUTS = 28, LEG_SIDES = 7
const at = positions.map((p) => new Vector3(...p))
/** Links bend outward, over the surface of the globe. */
const curves = edges.map(([a, b]) => {
  const mid = at[a].clone().add(at[b]).multiplyScalar(0.5), len = at[a].distanceTo(at[b])
  return new QuadraticBezierCurve3(at[a], mid.setLength(Math.max(mid.length(), 0.72) + len * 0.16), at[b])
})

export function createTopicScene(host: HTMLElement, o: Options): TopicControls {
  let focus = o.start, playing = o.playing, hovering = false, clock = 0, aiming = true
  const stage = new Stage(host, {
    ...VIEW, pitchRange: [-1.1, 1.1], fit: [1.22, 1.22],
    onDrag() { aiming = false },
    onHover(x, y) {
      const i = pick(x, y, 24)
      hovering = i >= 0
      host.classList.toggle('over-topic', hovering)
      if (i >= 0 && i !== focus) { setFocus(i); aiming = false }
    },
    onLeave() { hovering = false; host.classList.remove('over-topic') },
    onTap(x, y, touch) {
      const i = pick(x, y, touch ? 40 : 24)
      if (i < 0) return
      if (touch) { setFocus(i); aiming = true; stage.sinceTouch = 0 } else o.onOpen(i)
    },
  })
  const { root, scene } = stage

  const ball = new IcosahedronGeometry(1, 3)
  const nodes = new InstancedMesh(ball, new MeshStandardMaterial({ roughness: 0.38, metalness: 0.05 }), topics.length)
  const pulses = new InstancedMesh(ball, new MeshBasicMaterial({ transparent: true, opacity: 0.95 }), PULSES)
  nodes.frustumCulled = pulses.frustumCulled = false

  const count = edges.length * STEPS * 2
  const linkPos = new Float32Array(count * 3), linkCol = new Float32Array(count * 3)
  curves.forEach((c, e) => {
    const pts = c.getPoints(STEPS)
    for (let s = 0; s < STEPS; s++) { pts[s].toArray(linkPos, (e * STEPS + s) * 6); pts[s + 1].toArray(linkPos, (e * STEPS + s) * 6 + 3) }
  })
  const linkGeo = new BufferGeometry()
  linkGeo.setAttribute('position', new BufferAttribute(linkPos, 3))
  linkGeo.setAttribute('color', new BufferAttribute(linkCol, 3))
  const links = new LineSegments(linkGeo, new LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.55 }))
  links.frustumCulled = false
  root.add(links, nodes, pulses)
  scene.fog = new Fog(0, 1, 2)

  const topicColor = {} as Record<GroupId, Color>
  const shade = topics.map(() => new Color()), size = topics.map((_, i) => radius(i))
  let tubes: Mesh[] = []
  const pulse = Array.from({ length: PULSES }, (_, i) => ({ e: (i * 37) % edges.length, t: (i * 0.381) % 1, back: i % 2 === 1, speed: 0.22 + (i % 5) * 0.05 }))

  const tag = document.createElement('span')
  tag.className = 'tg-label is-focus'
  const areaTags = (Object.keys(groups) as GroupId[]).map((g) => {
    const mine = topics.flatMap((t, i) => (t.group === g ? [at[i]] : []))
    const el = document.createElement('span')
    el.className = 'tg-label'
    el.textContent = groups[g].label
    return { g, el, w: 0, home: mine.reduce((s, v) => s.add(v), new Vector3()).setLength(1.2) }
  })
  o.labels.replaceChildren(...areaTags.map((a) => a.el), tag)

  // ---- the learning path: one bright line through its stops, with a number at each ----
  let route: number[] = [], drawn = 0, runner = 0, middle = new Vector3()
  let legs: { line: Mesh; curve: QuadraticBezierCurve3 }[] = [], stops: { i: number; el: HTMLElement }[] = []
  const comet = new Mesh(ball, new MeshBasicMaterial())
  comet.scale.setScalar(0.022)
  comet.visible = false
  root.add(comet)

  function clearRoute() {
    legs.forEach(({ line }) => { root.remove(line); line.geometry.dispose(); (line.material as MeshBasicMaterial).dispose() })
    stops.forEach((s) => s.el.remove())
    legs = []
    stops = []
  }
  function setRoute(next: number[]) {
    clearRoute()
    route = next
    middle = next.reduce((s, i) => s.add(at[i]), new Vector3()).divideScalar(Math.max(1, next.length))
    drawn = playing ? 0 : route.length
    runner = 0
    legs = route.slice(1).map((b, n) => {
      const a = route[n], mid = at[a].clone().add(at[b]).multiplyScalar(0.5)
      const curve = new QuadraticBezierCurve3(at[a], mid.setLength(Math.max(mid.length(), 0.8) + at[a].distanceTo(at[b]) * 0.3), at[b])
      const line = new Mesh(new TubeGeometry(curve, LEG_CUTS, 0.0095, LEG_SIDES), new MeshBasicMaterial({ color: stage.palette.text }))
      root.add(line)
      return { line, curve }
    })
    stops = route.map((i, n) => {
      const el = document.createElement('span')
      el.className = 'tg-label tg-stop'
      el.textContent = String(n + 1)
      el.style.opacity = '0'   // until it has a place
      o.labels.insertBefore(el, tag)
      return { i, el }
    })
    comet.visible = legs.length > 0 && playing
    drawFocus()
    stage.invalidate()
  }
  /** The line grows from stop to stop, then a light keeps running along it. */
  function moveRoute(dt: number) {
    const growing = playing && drawn < legs.length
    if (growing) drawn = Math.min(legs.length, drawn + dt / LEG)
    legs.forEach(({ line }, n) => line.geometry.setDrawRange(0, Math.floor(LEG_CUTS * Math.min(1, Math.max(0, drawn - n))) * LEG_SIDES * 6))
    if (!legs.length) return false
    if (playing) runner = (runner + dt * 0.5) % (legs.length + 0.6)
    const head = growing ? drawn : runner, n = Math.min(legs.length - 1, Math.floor(head))
    legs[n].curve.getPoint(Math.min(1, head - n), comet.position)
    comet.visible = playing && head <= legs.length
    return growing
  }

  function pick(x: number, y: number, reach: number) {
    let best = -1, near = reach
    const v = new Vector3()
    // a number you can see is a button: it wins over the dots around it
    for (const { i, el } of stops) {
      if (+el.style.opacity < 0.5) continue
      const s = stage.toScreen(v.copy(at[i]).multiplyScalar(1.09).applyMatrix4(root.matrixWorld)), d = Math.hypot(s.x - x, s.y - y)
      if (d < Math.max(15, reach * 0.6) && d < near) { near = d; best = i }
    }
    if (best >= 0) return best
    at.forEach((p, i) => {
      const s = stage.toScreen(v.copy(p).applyMatrix4(root.matrixWorld))
      if (s.z < -0.15) return
      const d = Math.hypot(s.x - x, s.y - y)
      if (d < near) { near = d; best = i }
    })
    return best
  }

  function drawFocus() {
    tubes.forEach((t) => { root.remove(t); t.geometry.dispose(); (t.material as MeshBasicMaterial).dispose() })
    tubes = edges.flatMap(([a, b], e) => {
      if ((a !== focus && b !== focus) || route.includes(focus)) return []   // on a path, the path is the line to follow
      const m = new Mesh(new TubeGeometry(curves[e], 24, 0.0065, 6), new MeshBasicMaterial({ color: topicColor[topics[a === focus ? b : a].group] }))
      root.add(m)
      return [m]
    })
    const stop = route.indexOf(focus)
    tag.textContent = stop < 0 ? topics[focus].label : `${stop + 1}. ${topics[focus].label}`
    tag.style.setProperty('--c', `#${topicColor[topics[focus].group].getHexString()}`)
  }

  function setFocus(i: number) {
    if (i === focus) return
    focus = i
    clock = 0
    // lights travel out of the topic in focus
    const mine = edges.flatMap(([a, b], e) => (a === i || b === i ? [{ e, back: b === i }] : []))
    pulse.slice(0, mine.length ? 10 : 0).forEach((p, n) => Object.assign(p, mine[n % mine.length], { t: -n * 0.09 }))
    drawFocus()
    stage.invalidate()
    o.onFocus(i)
  }

  function theme() {
    const { bg, text, light } = stage.palette
    for (const g of Object.keys(groups) as GroupId[]) topicColor[g] = light ? new Color(groups[g].color).lerp(new Color(0x101018), 0.28) : new Color(groups[g].color)
    ;(scene.fog as Fog).color.copy(bg)
    edges.forEach(([a, b], e) => {
      const ca = topicColor[topics[a].group], cb = topicColor[topics[b].group], c = new Color()
      for (let s = 0; s < STEPS * 2; s++) c.copy(ca).lerp(cb, Math.ceil(s / 2) / STEPS).toArray(linkCol, (e * STEPS * 2 + s) * 3)
    })
    linkGeo.attributes.color.needsUpdate = true
    ;(pulses.material as MeshBasicMaterial).color.copy(text)
    ;(comet.material as MeshBasicMaterial).color.copy(stage.palette.accent)
    legs.forEach(({ line }) => (line.material as MeshBasicMaterial).color.copy(text))
    areaTags.forEach((a) => a.el.style.setProperty('--c', `#${topicColor[a.g].getHexString()}`))
    topics.forEach((t, i) => shade[i].copy(topicColor[t.group]))
    drawFocus()
  }

  const m = new Matrix4(), q = new Quaternion(), v = new Vector3(), s = new Vector3(), c = new Color()
  function placeLabels() {
    const f = stage.toScreen(v.copy(at[focus]).applyMatrix4(root.matrixWorld))
    const half = tag.offsetWidth / 2 + 4
    const fx = Math.min(stage.width - half, Math.max(half, f.x)), above = Math.max(18, f.y - 26)
    const spots = stops.map(({ i, el }) => ({ i, el, ...stage.toScreen(v.copy(at[i]).multiplyScalar(1.09).applyMatrix4(root.matrixWorld)) }))
    // the name goes under its topic when another stop is just above it
    const fy = spots.some((p) => p.i !== focus && p.z > -0.35 && Math.abs(p.x - fx) < half + 14 && Math.abs(p.y - above) < 30) ? Math.min(stage.height - 18, f.y + 32) : above
    tag.style.transform = `translate(-50%, -50%) translate(${fx}px, ${fy}px)`
    tag.style.opacity = f.z > -0.1 ? '1' : '0'
    const taken = f.z > -0.1 ? [{ x: fx, y: fy, w: half * 2 }] : []
    taken.push({ x: 115, y: stage.height - 28, w: 230 })   // the hint in the corner
    spots.forEach(({ i, el, ...p }, n) => {
      el.style.transform = `translate(-50%, -50%) translate(${p.x}px, ${p.y}px)`
      const show = i !== focus && p.z > -0.35 && drawn >= n - 0.05
      el.style.opacity = show ? String(Math.min(1, 0.6 + (p.z + 0.35))) : '0'
      if (show) taken.push({ x: p.x, y: p.y, w: 24 })
    })
    for (const a of areaTags.map((x) => ({ ...x, p: stage.toScreen(v.copy(x.home).applyMatrix4(root.matrixWorld)) })).sort((x, y) => y.p.z - x.p.z)) {
      const w = a.el.offsetWidth, x = Math.min(stage.width - w / 2 - 2, Math.max(w / 2 + 2, a.p.x)), y = Math.min(stage.height - 12, Math.max(12, a.p.y))
      const free = a.p.z > 0.2 && !(route.length && a.g === topics[focus].group) && taken.every((b) => Math.abs(b.x - x) > (b.w + w) / 2 + 8 || Math.abs(b.y - y) > 26)
      if (free) taken.push({ x, y, w })
      a.el.style.opacity = free ? String(Math.min(1, 0.35 + (a.p.z - 0.12) * 2)) : '0'
      a.el.style.transform = `translate(-50%, -50%) translate(${x}px, ${y}px)`
    }
  }

  function update(dt: number) {
    let busy = playing || stage.dragging
    const fog = scene.fog as Fog, far = stage.camera.position.z
    fog.near = far - 0.55
    fog.far = far + (stage.palette.light ? 1.7 : 1.45)
    const auto = playing && !hovering && !stage.dragging && stage.sinceTouch > 5
    if (auto) {
      clock += dt
      if (!aiming) stage.yaw += dt * 0.05
    }
    if (aiming && !stage.dragging && (auto || stage.sinceTouch < 5)) {
      // turn the topic in focus toward the reader, a little below the centre so its label has room
      // on a path, look between the stop and the middle of the path, so the line stays in view
      const to = route.includes(focus) ? v.copy(at[focus]).multiplyScalar(0.45).add(middle).toArray() : positions[focus]
      const { yaw, pitch } = facing(to), aim = yaw + Math.sin(clock * 0.4) * 0.05
      const turn = Math.atan2(Math.sin(aim - stage.yaw), Math.cos(aim - stage.yaw))
      const k = stage.still ? 1 : approach(dt, 1.7)
      stage.yaw += turn * k
      stage.pitch += (pitch - stage.pitch) * k
      if (Math.abs(turn) + Math.abs(pitch - stage.pitch) > 0.002) busy = true
    }
    if (moveRoute(dt)) busy = true
    const near = route.includes(focus) ? new Set(route) : neighbors[focus], k = dt && !stage.still ? approach(dt, 7) : 1
    topics.forEach((t, i) => {
      const on = i === focus, link = near.has(i)
      const want = radius(i) * (on ? 1.75 : link ? 1.25 : 0.92)
      if (Math.abs(want - size[i]) > 0.0004) busy = true
      size[i] += (want - size[i]) * k
      c.copy(topicColor[t.group])
      if (!on && !link) c.lerp(stage.palette.bg, 0.34)
      shade[i].lerp(c, k)
      nodes.setMatrixAt(i, m.compose(at[i], q, s.setScalar(size[i])))
      nodes.setColorAt(i, shade[i])
    })
    pulse.forEach((p, i) => {
      if (playing) p.t += dt * p.speed
      if (p.t > 1) { p.t = 0; p.e = (p.e + 31) % edges.length; p.back = !p.back }
      const t = Math.max(0, p.t)
      curves[p.e].getPoint(p.back ? 1 - t : t, v)
      pulses.setMatrixAt(i, m.compose(v, q, s.setScalar(p.t < 0 ? 0 : 0.011 * Math.sin(Math.PI * t))))
    })
    nodes.instanceMatrix.needsUpdate = pulses.instanceMatrix.needsUpdate = true
    if (nodes.instanceColor) nodes.instanceColor.needsUpdate = true
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    placeLabels()
    return busy
  }

  stage.start(update, theme)
  return {
    focus(i) { setFocus(i); aiming = true; stage.sinceTouch = 0 },
    route(next, i) { setRoute(next); clock = 0; this.focus(i) },
    setPlaying(on) { playing = on; stage.invalidate() },
    dispose() { clearRoute(); stage.dispose(); o.labels.replaceChildren() },
  }
}
