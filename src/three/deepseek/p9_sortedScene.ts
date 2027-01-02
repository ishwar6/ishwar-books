import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { ORDER, PLAN } from './p_sums'
import { player, see } from './v32_kit'

const BASE = -0.5, UP = 1.05, NAME = ['A', 'B', 'C', 'D']
/** Twenty guesses of four requests go into one row, the safest first. Then the engine checks the front of the row. */
export const createSortedScene = player({
  stage: { fov: 30, distance: 5.6, yaw: -0.28, pitch: 0.42, pitchRange: [0.05, 1.3], fit: [1.75, 1.1] },
  first: 'g16', speed: 5, waits: () => [1.5, 1.6],
  build({ root }) {
    const bars = new Cells(root, 21, 0.05), names = NAME.map((n) => tag(n, 'is-focus')), yes = tag('checked', 'is-focus'), no = tag('left out')
    let cut = 0
    const x = (i: number) => (i - 9.5) * 0.152
    return {
      cells: [bars],
      pins: [...names.map((el, r): [HTMLElement, () => Vector3, number, number] => [el, () => new Vector3(0.85, BASE, (r - 1.5) * 0.42), 16, 0]), [yes, () => new Vector3(x((cut - 1) / 2), BASE, 0.15), 0, 24], [no, () => new Vector3(x((cut + 19) / 2), BASE, 0.15), 0, 24]],
      place({ mode, step, c }) {
        const hue = [c.blue, c.violet, c.pink, c.green]
        cut = PLAN[mode].checked
        ORDER.forEach(({ r, j, v }, i) => {
          const h = Math.max(0.02, v * UP), rest = step > 1 && i >= cut
          bars.set(i, step ? x(i) : (j - 2) * 0.34, BASE + h / 2, step ? 0 : (r - 1.5) * 0.42, 0.12, h, step ? 0.3 : 0.2, rest ? c.muted.clone().lerp(c.bg, 0.45) : hue[r])
        })
        if (step > 1 && cut < 20) bars.set(20, x(cut - 0.5), BASE + 0.5, 0, 0.018, 1.15, 0.6, c.amber); else bars.hide(20)
        names.forEach((n, r) => { paint(n, hue[r]); see(n, !step) })
        see(yes, step > 1); see(no, step > 1 && cut < 20); paint(yes, c.text); paint(no, c.muted)
      },
    }
  },
})
