import { DoubleSide, Mesh, MeshBasicMaterial, type MeshStandardMaterial, PlaneGeometry, Vector3 } from 'three'
import { ball, paint, tag, Trail } from '../optim/kit'
import { Cells } from '../infer/cells'
import { mark, WORDS } from './v32'
import { player, see } from './v32_kit'
import { Sheet } from './r1_2_sheet'

const R = 3.2, HALF = 1.12, UP = 0.066, BASE = 0.06
const S = (v: number) => (v / R) * HALF

/** The score as a roof over the two matches. With the ReLU it is folded and never dips; without it, it is one flat slope. */
export const createJudgesScene = player({
  stage: { fov: 30, distance: 5.6, yaw: 0.5, pitch: 0.36, pitchRange: [0.02, 1.3], fit: [1.8, 1.3] },
  first: 'relu', speed: 4, waits: () => [0.9, 0.9, 0.9],
  build({ root }) {
    const roof = new Sheet(72, 72), posts = new Cells(root, 3, 0.02), balls = WORDS.map(() => ball(0.075))
    const zero = new Mesh(new PlaneGeometry(HALF * 2.1, HALF * 2.1).rotateX(-Math.PI / 2), new MeshBasicMaterial({ transparent: true, opacity: 0.25, side: DoubleSide, depthWrite: false }))
    zero.position.y = BASE - 0.014
    const axes = [new Trail([new Vector3(-HALF, BASE, 0), new Vector3(HALF, BASE, 0)], 0.009), new Trail([new Vector3(0, BASE, -HALF), new Vector3(0, BASE, HALF)], 0.009)]
    root.add(roof.mesh, zero, ...balls, ...axes.map((a) => a.mesh))
    const names = WORDS.map(() => tag('', 'is-focus')), one = tag('better for judge 1 \u2192'), two = tag('better for judge 2 \u2197')
    let fold = 1, want = 1, redraw = () => {}
    const y = (a: number, b: number) => BASE + UP * mark(a, b, fold)
    return {
      cells: [posts],
      pins: [...WORDS.map(([, a, b], i) => [names[i], () => new Vector3(S(a), y(a, b) + 0.08, -S(b)), 0, -22] as [HTMLElement, () => Vector3, number, number]), [one, () => new Vector3(S(1.6), BASE, HALF * 1.04), 0, 20], [two, () => new Vector3(-HALF * 1.04, BASE, S(0.5)), -10, 22]],
      place({ mode, step, c }) {
        want = mode === 'relu' ? 1 : 0
        const hues = [c.green, c.amber, c.muted]
        redraw = () => {
          const low = c.pink.clone().lerp(c.bg, 0.15), flat = c.blue.clone().lerp(c.bg, 0.55), high = c.blue
          roof.draw((u, v) => { const a = (u * 2 - 1) * R, b = (v * 2 - 1) * R; return new Vector3(S(a), y(a, b), -S(b)) }, (_u, _v, h) => (h < BASE ? flat.clone().lerp(low, Math.min(1, (BASE - h) / 0.045)) : flat.clone().lerp(high, Math.min(1, (h - BASE) / 0.6))))
          WORDS.forEach(([, a, b], i) => { const h = y(a, b); balls[i].position.set(S(a), h + 0.07, -S(b)); posts.set(i, S(a), (BASE + h) / 2, -S(b), 0.018, Math.max(0.004, Math.abs(h - BASE)), 0.018, hues[i]) })
        }
        WORDS.forEach(([w, a, b], i) => {
          names[i].textContent = `${w}: ${String(mark(a, b, want)).replace('-', '\u2212')}`
          see(names[i], step > i); balls[i].visible = step > i
          paint(names[i], hues[i]); (balls[i].material as MeshStandardMaterial).color.copy(hues[i])
        })
        axes.forEach((a) => a.mesh.material.color.copy(c.text)); zero.material.color.copy(c.muted)
        paint(one, c.text); paint(two, c.text)
        redraw()
      },
      glide(a) {
        if (fold === want) return false
        fold = Math.abs(want - fold) < 0.004 ? want : fold + (want - fold) * a
        redraw()
        return true
      },
    }
  },
})
