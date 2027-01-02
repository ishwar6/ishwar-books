import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { PASSES, SAID } from './p_sums'
import { player, see, type Pin } from './v32_kit'

const at = (word: number, pass: number) => new Vector3((word - 1.8) * 0.56, 0.62 - pass * 0.3, -0.75 + pass * 0.36)
/** Each stair is one pass of the main model. A word stands on the stair that settled it. */
export const createDraftsScene = player({
  stage: { fov: 30, distance: 5.6, yaw: -0.3, pitch: 0.42, pitchRange: [0.05, 1.3], fit: [1.75, 1.25] },
  first: 'good', waits: (m) => PASSES[m].map(() => 1.2),
  build({ root }) {
    const stairs = new Cells(root, 5, 0.03), words = new Cells(root, 15, 0.12)
    const names = SAID.map((w) => tag(w, 'is-focus')), rows = PASSES.plain.map((_, i) => tag(String(i + 1)))
    return {
      cells: [stairs, words],
      pins: [...names.map((el, i): Pin => [el, () => at(i, 0).setY(1.0), 0, -4]), ...rows.map((el, i): Pin => [el, () => at(-0.9, i), 0, 0])],
      place({ mode, step, c }) {
        const all = PASSES[mode], seen = Math.min(step + 1, all.length), hue = { main: c.blue, kept: c.green, guess: c.amber, lost: c.pink }
        for (let p = 0; p < 5; p++) {
          const q = at(1.9, p), on = p < seen
          if (on) stairs.set(p, q.x, q.y - 0.14, q.z, 2.95, 0.03, 0.34, c.muted.clone().lerp(c.bg, 0.6)); else stairs.hide(p)
          see(rows[p], on)
          for (let n = 0; n < 3; n++) {
            const w = on ? all[p][n] : undefined
            if (!w) { words.hide(p * 3 + n); continue }
            const v = at(w[0], p), sure = w[1] === 'main' || w[1] === 'kept', h = sure ? 0.24 : 0.09
            words.set(p * 3 + n, v.x, v.y - 0.12 + h / 2, v.z, 0.4, h, 0.26, hue[w[1]])
          }
        }
        const sure = new Set(all.slice(0, seen).flat().filter(([, g]) => g === 'main' || g === 'kept').map(([w]) => w))
        names.forEach((el, i) => paint(el, sure.has(i) ? c.text : c.muted))
        rows.forEach((el) => paint(el, c.muted))
      },
    }
  },
})
