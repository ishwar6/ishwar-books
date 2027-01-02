import { type MeshStandardMaterial, Vector3 } from 'three'
import { ball, paint, tag, Trail } from '../optim/kit'
import { full, K, sparse } from './v32'
import { player, see } from './v32_kit'
import { Sheet } from './r1_2_sheet'

const T = 6000, KS = [256, 4096], W = 3.1, D = 1.5, BASE = -0.82, UP = 1.62 / full(T)
const X = (t: number) => (t / T) * W - W / 2, Z = (k: number) => ((k - KS[0]) / (KS[1] - KS[0]) - 0.5) * D
const at = (t: number, k: number, how: 'full' | 'sparse') => new Vector3(X(t), BASE + UP * (how === 'full' ? full(t) : sparse(t, k)), Z(k))
const line = (n: number, f: (u: number) => Vector3, r: number) => new Trail(Array.from({ length: n + 1 }, (_, i) => f(i / n)), r)
const lift = (v: Vector3) => v.setY(v.y + 0.012)

/** The work of one new token as two sheets: left to right its place in the text, front to back how many tokens may be read. */
export const createCrossScene = player({
  stage: { fov: 30, distance: 5.6, yaw: -0.5, pitch: 0.62, pitchRange: [0, 1.3], fit: [1.95, 1.16] },
  first: 't1000', speed: 4, waits: () => [1.2],
  build({ root }) {
    const old = new Sheet(24, 2), lean = new Sheet(96, 24), dots = [ball(0.06), ball(0.06)]
    const bend = line(40, (u) => { const k = KS[0] + u * (KS[1] - KS[0]); return lift(at(k, k, 'sparse')) }, 0.012)
    const cross = line(40, (u) => { const k = KS[0] + u * (KS[1] - KS[0]); return lift(at((17 * k) / 16, k, 'sparse')) }, 0.012)
    const walks = [line(60, (u) => lift(at(u * T, K, 'full')), 0.009), line(90, (u) => lift(at(u * T, K, 'sparse')), 0.009)]
    old.mesh.material.transparent = true; old.mesh.material.opacity = 0.4; old.mesh.material.depthWrite = false
    root.add(lean.mesh, old.mesh, bend.mesh, cross.mesh, ...walks.map((w) => w.mesh), ...dots)
    const names = { full: tag('full attention', 'is-focus'), sparse: tag('sparse attention', 'is-focus'), bend: tag('bend'), cross: tag('crossing', 'is-focus'), t: tag('place in the text: 0 to 6,000') }
    let now = 300, goal = 300
    const sit = () => { dots[0].position.copy(at(now, K, 'full')); dots[1].position.copy(at(now, K, 'sparse')) }
    return {
      pins: [[names.full, () => at(5200, KS[0], 'full'), -76, -6], [names.sparse, () => at(5000, KS[1], 'sparse'), 0, 24], [names.bend, () => at(KS[1] * 0.75, KS[1] * 0.75, 'sparse'), 26, 20], [names.cross, () => at((17 * K) / 16, K, 'full'), -46, -40], [names.t, () => new Vector3(X(2300), BASE, Z(KS[1])), 0, 26]],
      place({ mode, step, c }) {
        goal = step ? Number(mode.slice(1)) : Math.min(now, 300)
        const pink = c.pink.clone().lerp(c.bg, 0.1), green = c.green.clone().lerp(c.bg, 0.3), deep = c.green.clone().lerp(c.bg, 0.55)
        old.draw((u, v) => at(u * T, KS[0] + v * (KS[1] - KS[0]), 'full'), () => pink.clone())
        lean.draw((u, v) => at(u * T, KS[0] + v * (KS[1] - KS[0]), 'sparse'), (u, v) => (u * T > KS[0] + v * (KS[1] - KS[0]) ? green.clone() : deep.clone()))
        bend.mesh.material.color.copy(c.text); cross.mesh.material.color.copy(c.amber)
        walks[0].mesh.material.color.copy(c.pink); walks[1].mesh.material.color.copy(c.green)
        ;(dots[0].material as MeshStandardMaterial).color.copy(c.pink); (dots[1].material as MeshStandardMaterial).color.copy(c.green)
        paint(names.full, c.pink); paint(names.sparse, c.green); paint(names.bend, c.text); paint(names.cross, c.amber); paint(names.t, c.muted)
        see(names.cross, true)
        sit()
      },
      glide(a) {
        if (now === goal) return false
        now = Math.abs(goal - now) < 4 ? goal : now + (goal - now) * a
        sit()
        return true
      },
    }
  },
})
