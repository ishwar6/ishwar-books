import { BufferGeometry, Color, CylinderGeometry, DoubleSide, Float32BufferAttribute, IcosahedronGeometry, InstancedMesh, LineBasicMaterial, LineSegments, Matrix4, Mesh, MeshBasicMaterial, MeshStandardMaterial, Plane, PlaneGeometry, Quaternion, Raycaster, Vector2, Vector3 } from 'three'
import { Stage, approach, ease, type SceneControls } from './stage'
import { LAYERS, SIZE, buildIndex, search, type Point, type Result } from './hnsw'

export interface SearchStatus { layer: number; compared: number; done: boolean; exact: boolean; total: number }
export interface SearchControls extends SceneControls { again(): void }
interface Options { labels: HTMLElement; still: boolean; onAsk(): void; onStatus(s: SearchStatus): void }

const HEIGHT = [-0.72, 0.12, 0.92], SPAN = 1.15, UP = new Vector3(0, 1, 0)
const QUERIES: Point[] = [[0.62, 0.48], [-0.7, 0.2], [0.15, -0.72], [0.78, -0.35], [-0.35, 0.74], [-0.55, -0.6]]

export function createSearchScene(host: HTMLElement, o: Options): SearchControls {
  const index = buildIndex()
  const where = (id: number, layer: number, out = new Vector3()) => out.set(index.points[id][0] * SPAN, HEIGHT[layer], index.points[id][1] * SPAN)
  let still = o.still, playing = !still, turn = 0, step = 0, clock = 0, rest = 0, query: Point = QUERIES[0], result: Result = search(index, query)
  const looked = Array.from({ length: LAYERS }, () => new Set<number>())
  const seen = new Set<number>()

  const stage = new Stage(host, {
    fov: 30, distance: 6, yaw: -0.5, pitch: 0.5, pitchRange: [0.12, 1.2], fit: [1.95, 1.72],
    onTap(x, y) {
      const ray = new Raycaster()
      ray.setFromCamera(new Vector2((x / stage.width) * 2 - 1, 1 - (y / stage.height) * 2), stage.camera)
      const floor = new Plane().setFromNormalAndCoplanarPoint(UP, new Vector3(0, HEIGHT[0], 0)).applyMatrix4(stage.root.matrixWorld)
      const hit = ray.ray.intersectPlane(floor, new Vector3())
      if (!hit) return
      stage.root.worldToLocal(hit).divideScalar(SPAN)
      if (Math.max(Math.abs(hit.x), Math.abs(hit.z)) <= 1) { begin([hit.x, hit.z]); o.onAsk() }
    },
  })
  const { root } = stage

  const ball = new IcosahedronGeometry(1, 2)
  const members = Array.from({ length: LAYERS }, (_, l) => index.points.flatMap((_, i) => (index.level[i] >= l ? [i] : [])))
  const layers = members.map((ids, l) => {
    const dots = new InstancedMesh(ball, new MeshStandardMaterial({ roughness: 0.45 }), ids.length)
    dots.frustumCulled = false
    const sheet = new Mesh(new PlaneGeometry(SPAN * 2.14, SPAN * 2.14).rotateX(-Math.PI / 2), new MeshBasicMaterial({ transparent: true, opacity: 0.07, side: DoubleSide, depthWrite: false }))
    sheet.position.y = HEIGHT[l] - 0.03
    const pts: number[] = [], v = new Vector3()
    ids.forEach((i) => index.links[l][i].forEach((j) => { if (j > i) pts.push(...where(i, l, v).toArray(), ...where(j, l, v).toArray()) }))
    const web = new LineSegments(new BufferGeometry().setAttribute('position', new Float32BufferAttribute(pts, 3)), new LineBasicMaterial({ transparent: true, opacity: 0.3 }))
    root.add(sheet, web, dots)
    return { ids, dots, sheet, web, size: ids.map(() => 0) }
  })

  // the question: a bright marker on every layer, joined by a thin line
  const pin = new Mesh(new CylinderGeometry(0.004, 0.004, HEIGHT[2] - HEIGHT[0], 6), new MeshBasicMaterial({ transparent: true, opacity: 0.7 }))
  const marks = HEIGHT.map(() => new Mesh(ball, new MeshBasicMaterial()))
  const head = new Mesh(ball, new MeshBasicMaterial())
  root.add(pin, head, ...marks)
  let trail: Mesh[] = [], ground: Mesh[] = []
  const parent = new Map<number, number>()

  const tags = HEIGHT.map((_, l) => {
    const el = document.createElement('span')
    el.className = 'tg-label'
    el.textContent = l === 0 ? `Layer 0: all ${SIZE} points` : `Layer ${l}: ${members[l].length} points`
    return el
  })
  const ask = document.createElement('span')
  ask.className = 'tg-label is-focus'
  ask.textContent = 'Your question'
  o.labels.replaceChildren(...tags, ask)

  const remove = (rods: Mesh[]) => rods.forEach((t) => { root.remove(t); t.geometry.dispose(); (t.material as MeshBasicMaterial).dispose() })
  const clearTrail = () => { remove(trail); remove(ground); trail = []; ground = [] }
  function rod(a: Vector3, b: Vector3) {
    const len = a.distanceTo(b), mesh = new Mesh(new CylinderGeometry(0.014, 0.014, len, 8), new MeshBasicMaterial({ color: stage.palette.green }))
    mesh.position.copy(a).add(b).multiplyScalar(0.5)
    mesh.quaternion.setFromUnitVectors(UP, b.clone().sub(a).normalize())
    root.add(mesh)
    return mesh
  }

  const total = SIZE
  const report = () => {
    const s = result.steps[Math.max(0, step - 1)], done = step >= result.steps.length
    o.onStatus({ layer: s.layer, compared: seen.size, done, exact: result.exact, total })
  }
  function begin(q: Point) {
    query = q
    result = search(index, q)
    step = clock = rest = 0
    looked.forEach((s) => s.clear())
    seen.clear()
    seen.add(index.entry)
    clearTrail()
    parent.clear()
    pin.position.set(q[0] * SPAN, (HEIGHT[0] + HEIGHT[2]) / 2, q[1] * SPAN)
    marks.forEach((m, l) => { m.position.set(q[0] * SPAN, HEIGHT[l], q[1] * SPAN); m.scale.setScalar(l === 0 ? 0.045 : 0.028) })
    where(index.entry, LAYERS - 1, head.position)
    placed = index.entry
    placedLayer = LAYERS - 1
    if (still) while (step < result.steps.length) take()   // reduced motion: show the finished search
    report()
    stage.invalidate()
  }
  let placed = index.entry, placedLayer = LAYERS - 1
  function take() {
    const s = result.steps[step++]
    s.looked.forEach((i) => { looked[s.layer].add(i); seen.add(i) })
    if (placedLayer !== s.layer) { trail.push(rod(where(placed, placedLayer), where(placed, s.layer))); placedLayer = s.layer }
    if (s.layer > 0) {
      if (s.next !== placed) { trail.push(rod(where(placed, s.layer), where(s.next, s.layer))); placed = s.next }
    } else {
      // the marker stands on the point being explored; the line follows real links back from the best point so far
      s.looked.forEach((i) => parent.set(i, s.from))
      remove(ground)
      ground = []
      for (let i = s.next; parent.has(i); i = parent.get(i)!) ground.push(rod(where(parent.get(i)!, 0), where(i, 0)))
      placed = step < result.steps.length ? s.from : s.next
    }
    report()
  }

  function theme() {
    const { accent, violet, blue, text, light, muted } = stage.palette, tint = [blue, violet, accent]
    layers.forEach((x, l) => {
      ;(x.sheet.material as MeshBasicMaterial).color.copy(tint[l])
      ;(x.sheet.material as MeshBasicMaterial).opacity = light ? 0.09 : 0.075
      ;(x.web.material as LineBasicMaterial).color.copy(muted)
      ;(x.web.material as LineBasicMaterial).opacity = l === 0 ? (light ? 0.24 : 0.2) : 0.42
    })
    const ask = new Color(light ? '#c2410c' : '#ffb84d')
    ;[pin, ...marks].forEach((m) => (m.material as MeshBasicMaterial).color.copy(ask))
    ;(head.material as MeshBasicMaterial).color.copy(text)
    ;[...trail, ...ground].forEach((t) => (t.material as MeshBasicMaterial).color.copy(stage.palette.green))
    o.labels.style.setProperty('--c', `#${ask.getHexString()}`)
  }

  const m = new Matrix4(), q = new Quaternion(), v = new Vector3(), s = new Vector3(), c = new Color()
  let sway = 0
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      clock += dt
      const done = step >= result.steps.length
      const pace = done ? 0 : result.steps[step].layer > 0 ? 0.95 : 0.42
      if (!done && clock > pace) { clock = 0; take() }
      if (done && (rest += dt) > 4.5) begin(QUERIES[++turn % QUERIES.length])
      if (!stage.dragging && stage.sinceTouch > 2) { sway += dt; stage.yaw += Math.cos(sway * 0.25) * dt * 0.07 }
    }
    const done = step >= result.steps.length, k = dt && !still ? approach(dt, 9) : 1, { muted, accent, green, bg } = stage.palette
    layers.forEach((x, l) => {
      const found = done && l === 0 ? new Set(result.found) : null
      x.ids.forEach((id, n) => {
        const hit = found?.has(id), was = looked[l].has(id)
        const want = hit ? 0.036 : was ? 0.024 : l === 0 ? 0.0125 : 0.019
        if (Math.abs(want - x.size[n]) > 0.0003) busy = true
        x.size[n] += (want - x.size[n]) * k
        x.dots.setMatrixAt(n, m.compose(where(id, l, v), q, s.setScalar(x.size[n])))
        x.dots.setColorAt(n, hit ? green : was ? accent : c.copy(muted).lerp(bg, 0.15))
      })
      x.dots.instanceMatrix.needsUpdate = true
      if (x.dots.instanceColor) x.dots.instanceColor.needsUpdate = true
    })
    where(placed, placedLayer, v)
    if (head.position.distanceTo(v) > 0.002) busy = true
    head.position.lerp(v, k)
    head.scale.setScalar(0.034 + (playing ? 0.006 * Math.sin(clock * 6) : 0))
    marks[0].scale.setScalar(0.045 * (1 + 0.12 * ease(done ? 1 : 0)))
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    // each layer's name sits at whichever corner is lowest on screen, so it never covers the layer
    tags.forEach((el, l) => {
      const p = [[-1, -1], [-1, 1], [1, 1], [1, -1]].map(([a, b]) => stage.toScreen(v.set(a * SPAN, HEIGHT[l], b * SPAN).applyMatrix4(root.matrixWorld))).sort((a, b) => a.x - b.x)[0]
      const half = el.offsetWidth / 2
      el.style.transform = `translate(-50%, -50%) translate(${Math.max(half + 8, p.x - half * 0.4)}px, ${p.y - 17}px)`
    })
    const p = stage.toScreen(v.set(query[0] * SPAN, HEIGHT[2], query[1] * SPAN).applyMatrix4(root.matrixWorld))
    ask.style.transform = `translate(-50%, -50%) translate(${p.x}px, ${Math.max(14, p.y - 20)}px)`
    return busy
  }

  begin(query)
  stage.start(update, theme)
  return {
    again() { begin(QUERIES[++turn % QUERIES.length]) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { clearTrail(); stage.dispose(); o.labels.replaceChildren() },
  }
}
