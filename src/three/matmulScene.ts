import { Color, InstancedMesh, Matrix4, MeshStandardMaterial, Quaternion, Vector3 } from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import { Stage, approach, type SceneControls } from './stage'

export type MatmulMode = 'one' | 'many'
export interface MatmulStatus { mode: MatmulMode; step: number; done: boolean }
export interface MatmulControls extends SceneControls { run(mode: MatmulMode): void }
interface Options { labels: HTMLElement; still: boolean; onStatus(s: MatmulStatus): void }

export const N = 4
/** Multiply-adds in a 4 x 4 by 4 x 4 product, and the steps each way of doing them takes. */
export const STEPS: Record<MatmulMode, number> = { one: N * N * N, many: N }
const PACE: Record<MatmulMode, number> = { one: 0.085, many: 0.85 }
const A = [[3, 1, 2, 1], [1, 3, 1, 2], [2, 1, 3, 1], [1, 2, 1, 3]], B = [[2, 1, 3, 1], [1, 3, 1, 2], [3, 1, 2, 1], [1, 2, 1, 3]]
const GAP = 0.36, OUT = 0.62, mid = (N - 1) / 2

export function createMatmulScene(host: HTMLElement, o: Options): MatmulControls {
  let still = o.still, playing = !still, mode: MatmulMode = 'one', step = 0, clock = 0, rest = 0
  const stage = new Stage(host, { fov: 30, distance: 6, yaw: -0.62, pitch: 0.46, pitchRange: [-0.2, 1.1], fit: [1.62, 1.6] })
  const { root } = stage
  const box = new RoundedBoxGeometry(1, 1, 1, 3, 0.16)
  const make = (n: number) => {
    const mesh = new InstancedMesh(box, new MeshStandardMaterial({ roughness: 0.42 }), n)
    mesh.frustumCulled = false
    root.add(mesh)
    return { mesh, size: new Float32Array(n), color: Array.from({ length: n }, () => new Color()) }
  }
  // A stands on the left, B lies on top, and the answer C comes out at the front
  const a = make(N * N), b = make(N * N), c = make(N * N), cube = make(N ** 3)
  const pos = (i: number, j: number, k: number) => new Vector3((j - mid) * GAP, (mid - i) * GAP, (mid - k) * GAP)
  const tags = ([['A', 'left'], ['B', 'top'], ['C = A × B', 'front']] as const).map(([text]) => {
    const el = document.createElement('span')
    el.className = 'tg-label is-name'
    el.textContent = text
    return el
  })
  o.labels.replaceChildren(...tags)

  /** The multiply-adds that happen at this step. */
  const works = (i: number, j: number, k: number, at: number) => (mode === 'many' ? k === at : i * N * N + j * N + k === at)
  const finished = (i: number, j: number, k: number) => (mode === 'many' ? k : i * N * N + j * N + k) < step
  const report = () => o.onStatus({ mode, step: Math.min(step, STEPS[mode]), done: step >= STEPS[mode] })
  function run(next: MatmulMode) {
    mode = next
    clock = rest = 0
    step = still ? STEPS[mode] : 0
    report()
    stage.invalidate()
  }

  const m = new Matrix4(), q = new Quaternion(), s = new Vector3(), col = new Color(), v = new Vector3()
  const amber = new Color()
  function theme() { amber.set(stage.palette.light ? '#e8870e' : '#ffb84d') }

  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      const done = step >= STEPS[mode]
      clock += dt
      if (!done && clock > PACE[mode]) { clock = 0; step++; report() }
      if (done && (rest += dt) > 2.8) run(mode === 'one' ? 'many' : 'one')
      if (!stage.dragging && stage.sinceTouch > 2) stage.yaw += Math.cos(performance.now() / 4000) * dt * 0.06
    }
    const { blue, violet, green, muted, bg, light } = stage.palette, k = dt && !still ? approach(dt, 12) : 1, active = step < STEPS[mode]
    const put = (x: typeof a, n: number, p: Vector3, want: number, tint: Color) => {
      if (Math.abs(want - x.size[n]) > 0.001) busy = true
      x.size[n] += (want - x.size[n]) * k
      x.color[n].lerp(tint, k)
      x.mesh.setMatrixAt(n, m.compose(p, q, s.setScalar(Math.max(0.0001, x.size[n]))))
      x.mesh.setColorAt(n, x.color[n])
    }
    const quiet = (base: Color, value: number) => col.copy(base).lerp(bg, 0.62 - value * 0.14)
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
      let usedA = false, usedB = false, sum = 0, full = 0, hot = false
      for (let x = 0; x < N; x++) {
        usedA ||= active && works(i, x, j, step) || (mode === 'many' && active && j === step)
        usedB ||= active && works(x, j, i, step) || (mode === 'many' && active && i === step)
        full += A[i][x] * B[x][j]
        if (finished(i, j, x)) sum += A[i][x] * B[x][j]
        hot ||= active && works(i, j, x, step)
        const now = active && works(i, j, x, step), was = finished(i, j, x), value = (A[i][x] * B[x][j]) / 9
        put(cube, i * N * N + j * N + x, pos(i, j, x), now ? 0.25 : was ? 0.08 + value * 0.05 : 0.05, now ? amber : was ? col.copy(green).lerp(bg, 0.25) : col.copy(muted).lerp(bg, light ? 0.5 : 0.35))
      }
      // A[i][k]: row i, depth k. B[k][j]: depth k, column j.
      v.copy(pos(i, 0, j)).x = -mid * GAP - OUT
      put(a, i * N + j, v, usedA ? 0.31 : 0.25, usedA ? col.copy(blue) : quiet(blue, A[i][j]))
      v.copy(pos(0, j, i)).y = mid * GAP + OUT
      put(b, i * N + j, v, usedB ? 0.31 : 0.25, usedB ? col.copy(violet) : quiet(violet, B[i][j]))
      v.copy(pos(i, j, 0)).z = mid * GAP + OUT
      put(c, i * N + j, v, 0.1 + 0.19 * (sum / full) + (hot ? 0.03 : 0), col.copy(green).lerp(bg, 0.55 * (1 - sum / full)))
    }
    for (const x of [a, b, c, cube]) { x.mesh.instanceMatrix.needsUpdate = true; if (x.mesh.instanceColor) x.mesh.instanceColor.needsUpdate = true }
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const edge = mid * GAP
    const spots = [new Vector3(-edge - OUT - 0.12, edge + 0.34, edge + 0.1), new Vector3(0, edge + OUT + 0.3, -edge - 0.1), new Vector3(0, -edge - 0.32, edge + OUT)]
    tags.forEach((el, n) => {
      const p = stage.toScreen(spots[n].applyMatrix4(root.matrixWorld)), half = el.offsetWidth / 2 + 4
      el.style.setProperty('--c', `#${[blue, violet, green][n].getHexString()}`)
      el.style.transform = `translate(-50%, -50%) translate(${Math.min(stage.width - half, Math.max(half, p.x))}px, ${Math.min(stage.height - 14, Math.max(14, p.y))}px)`
    })
    return busy
  }

  run('one')
  stage.start(update, theme)
  return { run, setPlaying(on) { playing = on; still = o.still && !on; if (on && step >= STEPS[mode]) run(mode); stage.invalidate() }, dispose() { stage.dispose(); o.labels.replaceChildren() } }
}
