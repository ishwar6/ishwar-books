import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { ASK, reused, sent } from './p_sums'
import { player } from './v32_kit'

const LONG = 2.9 / 39000, LEFT = -1.45
/** Twenty requests, one behind the other. Each one sends the whole text again. */
export const createPrefixScene = player({
  stage: { fov: 30, distance: 5.6, yaw: -0.3, pitch: 0.66, pitchRange: [0.1, 1.4], fit: [1.9, 1.2] },
  first: 'end', speed: 10, waits: () => Array(ASK.n).fill(0.2),
  build({ root }) {
    const bars = new Cells(root, ASK.n * 2, 0.02), one = tag('request 1'), end = tag('request 20')
    const z = (i: number) => (i - 9.5) * 0.1
    return {
      cells: [bars], pins: [[one, () => new Vector3(LEFT, -0.2, z(0)), 24, -24], [end, () => new Vector3(LEFT, -0.2, z(19)), 30, 28]],
      place({ mode, step, c }) {
        for (let i = 0; i < ASK.n; i++) {
          const old = reused(mode, i) * LONG, all = sent(i) * LONG
          if (i > step) { bars.hide(i * 2); bars.hide(i * 2 + 1); continue }
          if (old) bars.set(i * 2, LEFT + old / 2, -0.2, z(i), old, 0.05, 0.078, c.blue); else bars.hide(i * 2)
          bars.set(i * 2 + 1, LEFT + (old + all) / 2, -0.15, z(i), all - old, 0.15, 0.078, c.pink)
        }
        paint(one, c.muted); paint(end, c.muted)
      },
    }
  },
})
