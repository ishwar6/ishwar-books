import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { COLD, good, GROUPS, TRIES } from './v32'
import { player, see } from './v32_kit'

const S = 0.06, G = 0.3, FLOOR = -0.06
const GX = (g: number) => ((g % 10) - 4.5) * G, GZ = (g: number) => (Math.floor(g / 10) - 4.5) * G

/** One hundred groups of 16 tries. A group rises when it holds a good try, because only then can it teach. */
export const createStartScene = player({
  stage: { fov: 30, distance: 5.6, yaw: -0.5, pitch: 0.6, pitchRange: [0.15, 1.45], fit: [2.05, 1.5] },
  first: 'p1', speed: 6, waits: () => [0.9, 1],
  build({ root }) {
    const tries = new Cells(root, GROUPS * TRIES, 0.2), plates = new Cells(root, GROUPS, 0.04), one = tag('one group: 16 tries', 'is-focus'), teach = tag('', 'is-focus')
    let star = -1
    return {
      cells: [tries, plates],
      pins: [[one, () => new Vector3(GX(90), FLOOR, GZ(90)), 20, 26], [teach, () => new Vector3(GX(Math.max(0, star)), FLOOR + 0.42, GZ(Math.max(0, star))), 0, -14]],
      place({ mode, step, c }) {
        const p = COLD[mode], dim = c.muted.clone().lerp(c.bg, 0.45), base = c.muted.clone().lerp(c.bg, 0.75)
        star = -1
        for (let g = 0; g < GROUPS; g++) {
          const wins = Array.from({ length: TRIES }, (_, t) => good(g * TRIES + t, p)), any = wins.includes(true), up = any && step > 1 ? 0.26 : 0
          if (any && star < 0) star = g
          plates.set(g, GX(g), FLOOR + up / 2, GZ(g), G * 0.88, 0.02 + up, G * 0.88, up ? c.green.clone().lerp(c.bg, 0.55) : base)
          wins.forEach((w, t) => tries.set(g * TRIES + t, GX(g) + ((t % 4) - 1.5) * S, FLOOR + up + 0.05, GZ(g) + (Math.floor(t / 4) - 1.5) * S, S * 0.72, w && step ? 0.1 : S * 0.72, S * 0.72, w && step ? c.amber : dim))
        }
        teach.textContent = 'has a good try'
        see(teach, star >= 0 && step > 1); paint(teach, c.green); paint(one, c.text)
      },
    }
  },
})
