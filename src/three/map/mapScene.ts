import { BufferAttribute, BufferGeometry, CircleGeometry, Color, ConeGeometry, DoubleSide, IcosahedronGeometry, InstancedMesh, LineBasicMaterial, LineSegments, Matrix4, Mesh, MeshBasicMaterial, MeshStandardMaterial, QuadraticBezierCurve3, Quaternion, RingGeometry, TubeGeometry, Group, Vector3 } from 'three'
import { Stage, approach, type SceneControls } from '../stage'
import { areaIds, areas, topics, type AreaId } from '../../components/map/plan'
import { FLOOR, placeLabels, plates, positions, turn, turnBack, type Box, type Label, type Vec3 } from './layout'

/** What the map shows: a plan in reading order with its links, or a set of topics. */
export type View = {
  key: string
  /** ids in reading order, each with a number */
  route: string[]
  /** pairs of ids, from what comes first to what needs it */
  links: [string, string][]
  /** the topic the plan is for, or the stop the reader is at */
  main?: string
  /** topics to light without a number */
  lit: string[]
  area?: AreaId
  /** keep the whole map in view */
  wide?: boolean
}
export interface MapControls extends SceneControls {
  show(view: View): void
  point(id: string | null): void
  zoom(factor: number): void
  turn(by: number): void
  reset(): void
}
interface Options { labels: HTMLElement; onTopic(id: string): void; onArea(id: AreaId): void }

const at = positions.map((p) => new Vector3(...p))
const indexOf = new Map(topics.map((t, i) => [t.id, i]))
const FOV = 13, YAW = 0.32, CUTS = 26, SIDES = 7, GROW = 0.55
const INK = new Color(0x101018)
/** The colour of an area, dark enough to see on a white page. */
const inkOf = (area: AreaId, light: boolean) => (light ? new Color(areas[area].color).lerp(INK, 0.32) : new Color(areas[area].color))

export function createMapScene(host: HTMLElement, o: Options): MapControls {
  let view: View = { key: '', route: [], links: [], lit: [] }
  let zoom = 1, centre = new Vector3(), aim: { yaw: number; pitch: number; zoom: number; centre: Vector3 } | null = null
  let hover = -1, pointed = -1, drawn = 1, framed = false

  const stage = new Stage(host, {
    fov: FOV, distance: 12, yaw: YAW, pitch: 0.4, pitchRange: [0.08, 1.2], fit: [5.5, 3.3],
    onDrag() { aim = null; setHover(-1) },
    onHover(x, y) {
      setHover(pick(x, y, 15))
      host.classList.toggle('over-topic', hover >= 0 || !!areaAt(x, y))
    },
    onLeave() { setHover(-1); host.classList.remove('over-topic') },
    onTap(x, y, touch) {
      const area = areaAt(x, y), i = pick(x, y, touch ? 26 : 15)
      if (area) o.onArea(area)
      else if (i >= 0) o.onTopic(topics[i].id)
    },
  })
  const { root } = stage
  // a narrow screen puts the camera far back: the far side of the map must stay in sight
  stage.camera.near = 1
  stage.camera.far = 200
  stage.camera.updateProjectionMatrix()
  // the root turns; the world inside it moves the point to look at into the middle, and zooms
  const world = new Group()
  root.add(world)

  // ---- the floor plates, the topics and every "read first" link, quiet ----
  const floor = areaIds.map((area) => {
    const { x, z, r } = plates[area]
    const disc = new Mesh(new CircleGeometry(r, 48), new MeshBasicMaterial({ transparent: true, side: DoubleSide, depthWrite: false }))
    const rim = new Mesh(new RingGeometry(r - 0.022, r, 64), new MeshBasicMaterial({ transparent: true, side: DoubleSide, depthWrite: false }))
    for (const m of [disc, rim]) { m.rotation.x = -Math.PI / 2; m.position.set(x, FLOOR, z); world.add(m) }
    return { area, disc: disc.material, rim: rim.material }
  })
  const ball = new IcosahedronGeometry(1, 3)
  const nodes = new InstancedMesh(ball, new MeshStandardMaterial({ roughness: 0.42, metalness: 0.02 }), topics.length)
  nodes.frustumCulled = false
  world.add(nodes)
  const needs = topics.flatMap((t, i) => (t.needs ?? []).map((id) => [indexOf.get(id)!, i] as const))
  const web = new LineSegments(new BufferGeometry(), new LineBasicMaterial({ transparent: true, depthWrite: false }))
  web.geometry.setAttribute('position', new BufferAttribute(new Float32Array(needs.flatMap(([a, b]) => [...positions[a], ...positions[b]])), 3))
  const stems = new LineSegments(new BufferGeometry(), new LineBasicMaterial({ transparent: true, depthWrite: false }))
  stems.geometry.setAttribute('position', new BufferAttribute(new Float32Array(topics.length * 6), 3))
  stems.frustumCulled = web.frustumCulled = false
  world.add(web, stems)

  // ---- the plan: one line per "read first" link, with an arrow at the end ----
  let legs: { line: Mesh; tip: Mesh; from: number; to: number }[] = []
  const lineMat = new MeshBasicMaterial(), cone = new ConeGeometry(0.045, 0.13, 14)

  // ---- labels ----
  const chip = (cls: string, text = '') => {
    const el = document.createElement('span')
    el.className = `m3-label ${cls}`
    el.textContent = text
    o.labels.append(el)
    return el
  }
  type Tag = { el: HTMLElement; w: number; h: number; last?: number; box?: Box | null }
  const areaTags = areaIds.map((area) => {
    const el = chip('m3-area', areas[area].label)
    el.style.setProperty('--c', areas[area].color)
    return { area, el, w: 0, h: 0 } as Tag & { area: AreaId }
  })
  const hoverTag: Tag = { el: chip('m3-hover'), w: 0, h: 0 }
  let badges: (Tag & { i: number; n: number; seen: boolean })[] = [], names: (Tag & { i: number })[] = []
  const measure = (list: Tag[]) => list.forEach((t) => { t.w = t.el.offsetWidth; t.h = t.el.offsetHeight; t.last = undefined })
  const measureAll = () => measure([...areaTags, ...badges, ...names])

  const lit = new Set<number>()
  const size = topics.map(() => 0.075), shade = topics.map(() => new Color())

  function clearPlan() {
    legs.forEach(({ line, tip }) => { world.remove(line, tip); line.geometry.dispose() })
    ;[...badges, ...names].forEach((t) => t.el.remove())
    legs = []
    badges = []
    names = []
  }
  function setHover(i: number) {
    if (i === hover) return
    hover = i
    showName()
  }
  function showName() {
    const i = hover >= 0 ? hover : pointed
    if (i >= 0) hoverTag.el.textContent = topics[i].label
    measure([hoverTag])
    stage.invalidate()
  }

  const v = new Vector3()
  const screen = (p: Vector3) => stage.toScreen(v.copy(p).applyMatrix4(world.matrixWorld))
  const under = <T extends Tag>(tags: T[], x: number, y: number, pad: number) => tags.find(({ box: b }) => b && Math.abs(b.x - x) < b.w / 2 && Math.abs(b.y - y) < b.h / 2 + pad)
  function pick(x: number, y: number, reach: number) {
    const named = under(badges, x, y, 0) ?? under(names, x, y, 0)   // a name opens its own topic, not one that is near it
    if (named) return named.i
    let best = -1, near = Infinity
    at.forEach((p, i) => {
      const s = screen(p), d = Math.hypot(s.x - x, s.y - y)
      if (d > reach) return
      const rank = d - (lit.has(i) ? 8 : 0) - s.z * 0.4   // a topic of the plan, or one in front, wins
      if (rank < near) { near = rank; best = i }
    })
    return best
  }
  const areaAt = (x: number, y: number) => (under(badges, x, y, 0) || under(names, x, y, 0) ? undefined : under(areaTags, x, y, 5)?.area)

  // ---- the camera ----
  /** A narrow screen has more height to use, so it looks from higher up. */
  const tilt = () => (stage.width < stage.height * 1.25 ? 0.62 : 0.4)
  const half = () => { const h = stage.camera.position.z * Math.tan((FOV * Math.PI) / 360); return { h, w: h * (stage.width / stage.height) } }
  /** Look at these points from this side, with room for their names. */
  function frame(points: Vec3[], yaw: number, pitch: number, most: number) {
    const seen = points.map((p) => turn(p, yaw, pitch)), { w, h } = half()
    const span = (k: 0 | 1) => { const all = seen.map((p) => p[k]); return [Math.min(...all), Math.max(...all)] }
    const [x0, x1] = span(0), [y0, y1] = span(1)
    const padX = Math.min(0.6, 280 / stage.width), padY = Math.min(0.5, 170 / stage.height)
    const fit = Math.min((2 * w * (1 - padX)) / Math.max(0.1, x1 - x0), (2 * h * (1 - padY)) / Math.max(0.1, y1 - y0))
    return { yaw, pitch, zoom: Math.min(most, fit), centre: new Vector3(...turnBack([(x0 + x1) / 2, (y0 + y1) / 2, 0], yaw, pitch)) }
  }
  /** Where a point lands on screen for a camera that is not there yet. */
  function preview(p: Vec3, cam: NonNullable<typeof aim>) {
    const [x, y, z] = turn([p[0] - cam.centre.x, p[1] - cam.centre.y, p[2] - cam.centre.z], cam.yaw, cam.pitch).map((k) => k * cam.zoom)
    const { w, h } = half(), s = stage.camera.position.z / (stage.camera.position.z - z)
    return { x: ((x * s) / w + 1) * stage.width / 2, y: (1 - (y * s) / h) * stage.height / 2 }
  }
  const everything = () => {
    const pts: Vec3[] = [...positions]
    for (const a of areaIds) { const { x, z, r } = plates[a]; for (let k = 0; k < 8; k++) pts.push([x + Math.cos(k * 0.785) * r, FLOOR, z + Math.sin(k * 0.785) * r]) }
    return pts
  }
  function overview(yaw = YAW) {
    const pitch = tilt(), all = everything().map((p) => turn(p, yaw, pitch)), { w, h } = half()
    const xs = all.map((p) => p[0]), ys = all.map((p) => p[1])
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys)
    return { yaw, pitch, zoom: Math.min((2 * w * 0.94) / (x1 - x0), (2 * h * 0.9) / (y1 - y0)), centre: new Vector3(...turnBack([(x0 + x1) / 2, (y0 + y1) / 2, 0], yaw, pitch)) }
  }
  /** Of all the sides to look from, the one that leaves room for the most names. */
  function bestSide(ids: number[], wide = false) {
    const points = ids.map((i) => positions[i]), whole = overview().zoom
    let best = overview(), low = Infinity
    for (let k = 0; k < 24; k++) {
      const yaw = (k / 24) * Math.PI * 2 - Math.PI, cam = wide ? overview(yaw) : frame(points, yaw, tilt(), whole * 1.55)
      if (!wide) cam.zoom = Math.max(cam.zoom, whole * 0.9)
      const spots = ids.map((i) => preview(positions[i], cam))
      const taken: Box[] = [...reserved(), ...spots.map((s) => ({ ...s, w: 22, h: 22 }))]
      const crowd = spots.reduce((n, a, i) => n + spots.slice(i + 1).filter((b) => Math.hypot(a.x - b.x, a.y - b.y) < 26).length, 0)
      const placed = placeLabels(names.map((t) => ({ ...preview(positions[t.i], cam), w: t.w, h: t.h, off: 18 })), taken, stage.width, stage.height)
      const turnBy = Math.abs(Math.atan2(Math.sin(yaw - stage.yaw), Math.cos(yaw - stage.yaw)))
      const cost = crowd * 4 + placed.filter((p) => !p).length * 3 + turnBy * 0.7 - (wide ? (cam.zoom / whole) * 8 : 0)
      if (cost < low) { low = cost; best = cam }
    }
    return best
  }
  function go(to: NonNullable<typeof aim>) {
    aim = to
    stage.sinceTouch = 0
    if (stage.still || !framed) { arrive(1); aim = null; framed = true }
    stage.invalidate()
  }
  function arrive(k: number) {
    if (!aim) return 0
    const turnBy = Math.atan2(Math.sin(aim.yaw - stage.yaw), Math.cos(aim.yaw - stage.yaw))
    stage.yaw += turnBy * k
    stage.pitch += (aim.pitch - stage.pitch) * k
    zoom += (aim.zoom - zoom) * k
    centre.lerp(aim.centre, k)
    return Math.abs(turnBy) + Math.abs(aim.pitch - stage.pitch) + Math.abs(aim.zoom - zoom) + centre.distanceTo(aim.centre)
  }

  /** Parts of the picture that belong to the buttons on top of it. */
  const reserved = (): Box[] => {
    const box = host.getBoundingClientRect()
    return [...host.parentElement!.querySelectorAll<HTMLElement>('[data-keep]')].map((el) => { const r = el.getBoundingClientRect(); return { x: r.left - box.left + r.width / 2, y: r.top - box.top + r.height / 2, w: r.width, h: r.height } })
  }
  let keep: Box[] = []

  const m = new Matrix4(), q = new Quaternion(), s3 = new Vector3(), c = new Color()
  function draw(tag: Tag, box: Box | null) {
    tag.box = box
    tag.el.style.opacity = box ? '1' : '0'
    if (box) tag.el.style.transform = `translate(${Math.round(box.x - box.w / 2)}px, ${Math.round(box.y - box.h / 2)}px)`
  }
  function drawLabels() {
    const { width, height } = stage, taken: Box[] = [...keep]
    const inside = (p: { x: number; y: number }) => p.x > 8 && p.x < width - 8 && p.y > 8 && p.y < height - 8
    const spot = (tag: Tag, p: { x: number; y: number }, off: number): Label => ({ ...p, w: tag.w, h: tag.h, off, last: tag.last })
    // the numbers sit on their topics. The one the plan is for, then the first ones, win a crowded place.
    const order = [...badges].sort((a, b) => Number(topics[b.i].id === view.main) - Number(topics[a.i].id === view.main) || a.n - b.n)
    for (const b of order) {
      const p = screen(at[b.i]), box = { ...p, w: b.w, h: b.h }
      b.seen = drawn >= (b.n - 1) / Math.max(1, badges.length) && inside(p) && !taken.some((t) => Math.abs(t.x - p.x) < (t.w + b.w) / 2 - 3 && Math.abs(t.y - p.y) < (t.h + b.h) / 2 - 3)
      if (b.seen) taken.push(box)
      draw(b, b.seen ? box : null)
    }
    const put = (tag: Tag, label: Label | null) => {
      const box = label && placeLabels([label], taken, width, height)[0]
      tag.last = box?.spot
      draw(tag, box)
      return box
    }
    const i = hover >= 0 ? hover : pointed
    const first = names.find((t) => t.i === i)
    if (i < 0 || first) draw(hoverTag, null)
    else put(hoverTag, spot(hoverTag, screen(at[i]), 14))
    // without a plan the names of the areas come first, or only the one that is open. No name covers a lit topic.
    if (!badges.length) { drawAreas(put, spot, view.area ? areaTags.filter((a) => a.area === view.area) : areaTags); lit.forEach((n) => { const p = screen(at[n]); if (inside(p)) taken.push({ ...p, w: 16, h: 16 }) }) }
    const ready = (t: { i: number }) => { const b = badges.find((x) => x.i === t.i); return b ? b.seen : inside(screen(at[t.i])) }
    for (const t of [...names].sort((a, b) => Number(b === first) - Number(a === first) || Number(topics[b.i].id === view.main) - Number(topics[a.i].id === view.main))) put(t, ready(t) ? spot(t, screen(at[t.i]), badges.length ? (badges.find((b) => b.i === t.i)?.w ?? 22) / 2 + 4 : 12) : null)
    if (badges.length) drawAreas(put, spot, areaTags)
    else if (view.area) drawAreas(put, spot, areaTags.filter((a) => a.area !== view.area))
  }
  function drawAreas(put: (tag: Tag, label: Label | null) => Box | null | undefined, spot: (tag: Tag, p: { x: number; y: number }, off: number) => Label, tags: typeof areaTags) {
    const { width, height } = stage, front = turnBack([0, 0, 1], stage.yaw, 0)
    for (const a of tags) {
      const { x, z, r } = plates[a.area]
      // the name lies at the front edge of its plate
      const p = screen(s3.set(x + front[0] * r, FLOOR, z + front[2] * r)), here = p.x > -40 && p.x < width + 40 && p.y > 0 && p.y < height + 20
      put(a, here ? { ...spot(a, { x: p.x, y: Math.min(height - 16, p.y + 4) }, 4), floor: true } : null)
    }
  }

  function theme() {
    const { light, muted, accent } = stage.palette
    floor.forEach(({ area, disc, rim }) => {
      const on = !view.area || view.area === area
      disc.color.copy(inkOf(area, light))
      rim.color.copy(disc.color)
      disc.opacity = (light ? 0.1 : 0.12) * (on ? 1 : 0.5)
      rim.opacity = on ? 0.55 : 0.25
    })
    ;(web.material as LineBasicMaterial).color.copy(muted)
    ;(web.material as LineBasicMaterial).opacity = light ? 0.16 : 0.13
    ;(stems.material as LineBasicMaterial).color.copy(muted)
    ;(stems.material as LineBasicMaterial).opacity = 0.5
    lineMat.color.copy(accent)
    paint(1)
  }
  /** Colour and size move toward what the view asks for. */
  function paint(k: number) {
    let busy = false
    const active = hover >= 0 ? hover : pointed
    topics.forEach((t, i) => {
      const main = t.id === view.main, on = lit.has(i)
      const want = main ? 0.15 : on ? 0.12 : i === active ? 0.11 : 0.075
      if (Math.abs(want - size[i]) > 0.0005) busy = true
      size[i] += (want - size[i]) * k
      c.copy(inkOf(t.group, stage.palette.light))
      if (!on && i !== active) c.lerp(stage.palette.bg, lit.size ? (stage.palette.light ? 0.58 : 0.8) : 0.1)
      shade[i].lerp(c, k)
      nodes.setMatrixAt(i, m.compose(at[i], q, s3.setScalar(size[i] / Math.max(1, zoom ** 0.5))))
      nodes.setColorAt(i, shade[i])
    })
    nodes.instanceMatrix.needsUpdate = true
    if (nodes.instanceColor) nodes.instanceColor.needsUpdate = true
    return busy
  }

  let width = 0, height = 0
  function update(dt: number) {
    let busy = false
    if (stage.width !== width || stage.height !== height) {   // a new size: frame the same thing again
      const first = !width
      width = stage.width
      height = stage.height
      keep = reserved()
      measureAll()   // a narrow page has other sizes, and a hidden one has none
      if (!first && width > 1 && view.key) { framed = false; look() }
    }
    if (aim && !stage.dragging) {
      if (arrive(approach(dt, 7)) < 0.004) { arrive(1); aim = null } else busy = true
    }
    if (drawn < 1) { drawn = Math.min(1, drawn + dt / GROW); busy = true }
    legs.forEach(({ line, tip, to }) => {
      const n = badges.findIndex((b) => b.i === to), start = Math.max(0, n - 1) / Math.max(1, badges.length), done = Math.min(1, Math.max(0, (drawn - start) * badges.length))
      line.geometry.setDrawRange(0, Math.floor(CUTS * done) * SIDES * 6)
      tip.visible = done >= 1
      tip.scale.setScalar(1 / Math.max(1, zoom ** 0.5))
    })
    if (paint(stage.still || !dt ? 1 : approach(dt, 9))) busy = true
    world.scale.setScalar(zoom)
    world.position.copy(centre).multiplyScalar(-zoom)
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    drawLabels()
    return busy
  }

  function look() {
    if (view.wide) { go(bestSide([...lit], true)); return }
    const ids = view.area && !view.route.length ? topics.flatMap((t, i) => (t.group === view.area ? [i] : [])) : [...lit]
    go(ids.length && ids.length < 40 && !(view.lit.length && !view.area) ? bestSide(ids) : overview(stage.yaw))
  }

  function show(next: View) {
    if (next.key === view.key) return
    const grown = next.route.length > 0 && next.route.join() !== view.route.join()
    view = next
    clearPlan()
    lit.clear()
    ;[...view.route, ...view.lit].forEach((id) => lit.add(indexOf.get(id)!))
    const stem = stems.geometry.attributes.position as BufferAttribute
    topics.forEach((_, i) => {
      const [x, y, z] = positions[i]
      stem.setXYZ(i * 2, x, FLOOR, z)
      stem.setXYZ(i * 2 + 1, x, lit.has(i) ? y : FLOOR, z)
    })
    stem.needsUpdate = true
    const numbered = view.route.length > 1
    if (numbered) badges = view.route.map((id, n) => {
      const el = chip('m3-number', String(n + 1)), i = indexOf.get(id)!
      el.style.setProperty('--c', areas[topics[i].group].color)
      el.classList.toggle('is-main', id === view.main)
      return { el, i, n, w: 0, h: 0, seen: true }
    })
    names = [...view.route, ...(view.lit.length < 40 ? view.lit : [])].map((id) => {
      const i = indexOf.get(id)!, el = chip('m3-name', topics[i].label)
      el.classList.toggle('is-main', id === view.main)
      return { el, i, w: 0, h: 0 }
    })
    o.labels.append(hoverTag.el)
    legs = view.links.map(([a, b]) => {
      const from = indexOf.get(a)!, to = indexOf.get(b)!, p = at[from], r = at[to]
      const mid = p.clone().lerp(r, 0.5)
      mid.y = Math.max(p.y, r.y) - Math.abs(r.y - p.y) * 0.25 + p.distanceTo(r) * 0.06
      const curve = new QuadraticBezierCurve3(p, mid, r), end = 1 - 0.27 / Math.max(0.6, curve.getLength())
      const cut = new QuadraticBezierCurve3(p, p.clone().lerp(mid, end), curve.getPoint(end))
      const line = new Mesh(new TubeGeometry(cut, CUTS, 0.014, SIDES), lineMat), tip = new Mesh(cone, lineMat)
      tip.position.copy(curve.getPoint(end))
      tip.quaternion.setFromUnitVectors(new Vector3(0, 1, 0), curve.getTangent(end).normalize())
      line.frustumCulled = false
      world.add(line, tip)
      return { line, tip, from, to }
    })
    measureAll()
    keep = reserved()
    drawn = grown && framed && !stage.still ? 0 : 1
    theme()
    look()
  }

  stage.start(update, theme)
  let gone = false
  document.fonts?.ready.then(() => { if (!gone) { measureAll(); stage.invalidate() } })
  return {
    show,
    point(id) { pointed = id ? indexOf.get(id) ?? -1 : -1; showName() },
    zoom(factor) {
      const base = aim ?? { yaw: stage.yaw, pitch: stage.pitch, zoom, centre: centre.clone() }, whole = overview().zoom
      go({ ...base, zoom: Math.min(whole * 4, Math.max(whole * 0.8, base.zoom * factor)) })
    },
    turn(by) {
      const base = aim ?? { yaw: stage.yaw, pitch: stage.pitch, zoom, centre: centre.clone() }
      go({ ...base, yaw: base.yaw + by })
    },
    reset() { go(overview()) },
    setPlaying() { /* nothing here plays by itself */ },
    dispose() { gone = true; clearPlan(); lineMat.dispose(); cone.dispose(); stage.dispose(); o.labels.replaceChildren() },
  }
}
