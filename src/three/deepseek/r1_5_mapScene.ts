import { SphereGeometry, Vector3 } from 'three'
import { paint, tag, Trail } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player, see, type Pin } from './v32_kit'
import { MODELS } from './r1_5'

const FLOOR = -0.66, L = 1.15
const P = ([, a, b, d]: (typeof MODELS)[number]) => new Vector3(((a - 65) / 25) * L, FLOOR + ((b - 50) / 35) * 1.75, ((55 - d) / 35) * L)

/** Five models as points over three tests. The path is the R1 branch, one piece for each stage after the cold start. */
export const createMapScene = player({
  stage: { fov: 30, distance: 5.8, yaw: -0.48, pitch: 0.3, pitchRange: [0, 1.4], fit: [1.8, 1.3] },
  first: 's4', speed: 5, waits: (m) => Array.from({ length: Math.max(1, Number(m[1]) - 1) }, () => 1.3),
  build({ root }) {
    const balls = new Cells(root, 5), stalks = new Cells(root, 10, 0.2)
    balls.mesh.geometry.dispose()
    balls.mesh.geometry = new SphereGeometry(0.5, 24, 16)
    const at = MODELS.map(P), lines = [1, 2, 3].map((i) => new Trail([at[i], at[i + 1]], 0.018)), floor = new Cells(root, 1, 0.01)
    root.add(...lines.map((l) => l.mesh))
    const names = MODELS.map(([n]) => tag(n, 'is-focus')), x = tag('IF-Eval \u2192'), y = tag('\u2191 AIME'), z = tag('AlpacaEval \u2192')
    const shift = [[0, -20], [0, 20], [-34, 2], [-34, -8], [22, -16]]
    return {
      cells: [balls, stalks, floor],
      pins: [...names.map((el, i) => [el, () => at[i], ...shift[i]] as Pin), [x, () => new Vector3(0, FLOOR, L), 0, 22], [y, () => new Vector3(-L, FLOOR + 0.3, -L), 0, 0], [z, () => new Vector3(L, FLOOR, -0.35), 30, 14]],
      place({ mode, step, c }) {
        const n = Number(mode[1]), shown = Math.min(n, step + 1 + (n === 1 ? 1 : 0))
        floor.set(0, 0, FLOOR - 0.01, 0, L * 2, 0.012, L * 2, c.muted.clone().lerp(c.bg, 0.72))
        at.forEach((p, i) => {
          const on = i === 0 || i <= shown, now = i === shown, hue = i === 0 ? c.violet : now ? c.amber : c.green
          see(names[i], on)
          if (!on) { balls.hide(i); stalks.hide(i); stalks.hide(5 + i); return }
          const s = now ? 0.17 : 0.13
          balls.set(i, p.x, p.y, p.z, s, s, s, hue)
          stalks.set(i, p.x, (p.y + FLOOR) / 2, p.z, 0.014, p.y - FLOOR, 0.014, c.muted)
          stalks.set(5 + i, p.x, FLOOR, p.z, 0.1, 0.012, 0.1, c.muted)
          paint(names[i], hue)
        })
        lines.forEach((l, i) => { l.mesh.visible = i + 2 <= shown; l.mesh.material.color.copy(c.green) })
        for (const el of [x, y, z]) paint(el, c.muted)
      },
    }
  },
})
