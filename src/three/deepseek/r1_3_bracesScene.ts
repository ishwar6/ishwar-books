import { Vector3 } from 'three'
import { ball, paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player, see, type Pin } from './v32_kit'
import { depths, READS } from './r1_3'

const STEP = 0.34, FLOOR = -0.5, MOST = 13, WIDE = 3.5
const width = (t: string) => (t.length > 1 ? t.length * 0.34 : 0.72)
/** The left edge and the width of every piece, so that the whole text fills the picture. */
function layout(text: string[]) {
  const all = text.reduce((a, t) => a + width(t), 0), unit = Math.min(0.29, WIDE / all)
  let x = (-all * unit) / 2
  return text.map((t) => { const w = width(t) * unit, at = x + w / 2; x += w; return [at, w] })
}

/** The text of an answer as a flight of steps: the height is the number of open braces. A ball is the reader. */
export const createBracesScene = player({
  stage: { fov: 30, distance: 5.6, yaw: -0.16, pitch: 0.24, pitchRange: [0, 1.2], fit: [1.92, 1] },
  first: 'first', speed: 9, waits: (m) => READS[m].text.slice(0, READS[m].last + 1).map(() => 0.42),
  build({ root }) {
    const steps = new Cells(root, MOST, 0.05), dot = ball(0.075)
    root.add(dot)
    const names = Array.from({ length: MOST }, () => tag('')), depth = tag('', 'is-focus'), want = new Vector3()
    let at: number[][] = []
    return {
      cells: [steps],
      pins: [...names.map((el, i) => [el, () => new Vector3(at[i]?.[0] ?? 0, FLOOR, 0.22), 0, 16] as Pin), [depth, () => dot.position, 0, -24]],
      place({ mode, step, c }) {
        const { text, last, ok } = READS[mode], d = depths(text), i = Math.min(step, last), over = step > last, hue = ok ? c.green : c.pink
        at = layout(text)
        for (let n = 0; n < MOST; n++) {
          see(names[n], n < text.length)
          if (n >= text.length) { steps.hide(n); continue }
          const h = 0.05 + d[n] * STEP, seen = n <= i
          steps.set(n, at[n][0], FLOOR + h / 2, 0, at[n][1] * 0.94, h, 0.42, seen ? (over ? hue : c.blue) : c.muted.clone().lerp(c.bg, 0.5))
          names[n].textContent = text[n]
          paint(names[n], seen ? c.text : c.muted)
        }
        want.set(at[i][0], FLOOR + 0.05 + d[i] * STEP + 0.08, 0)
        dot.material.color.copy(c.amber)
        depth.textContent = `${d[i]} open`
        paint(depth, c.text)
      },
      glide(a) { const far = dot.position.distanceTo(want) > 0.002; dot.position.lerp(want, a); return far },
    }
  },
})
