import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player, type Pin } from './v32_kit'
import { DOMAINS, shareOf, TABLE5 } from './r1_5'

const WIDE = 2.9, GAP = 0.1, TALL = 1.35 / 7435.7, FLOOR = -0.7, DEEP = 0.75

/** Width: samples. Height: mean tokens of a sample. So the volume of a block is its share of the tokens. */
export const createVolumeScene = player({
  stage: { fov: 30, distance: 5.6, yaw: -0.42, pitch: 0.28, pitchRange: [0, 1.3], fit: [1.95, 1.15] },
  first: 'tokens', speed: 3.5, waits: (m) => (m === 'tokens' ? [1.8, 1.4] : [1]),
  build({ root }) {
    const blocks = new Cells(root, 4, 0.02), names = DOMAINS.map(() => tag('')), shares = DOMAINS.map(() => tag('', 'is-focus'))
    let left = -(WIDE + GAP * 3) / 2
    const x = DOMAINS.map((_, i) => { const w = shareOf(i, false) * WIDE, at = left + w / 2; left += w + GAP; return at })
    let high = DOMAINS.map(() => 0)
    return {
      cells: [blocks],
      pins: [...names.map((el, i) => [el, () => new Vector3(x[i], FLOOR, DEEP / 2), 0, i === 2 ? 46 : 18] as Pin), ...shares.map((el, i) => [el, () => new Vector3(x[i], FLOOR + high[i], 0), 0, i === 2 && high[0] === high[1] ? -46 : -18] as Pin)],
      place({ mode, step, c }) {
        const tokens = mode === 'tokens' && step > 0, hue = [c.blue, c.violet, c.amber, c.green]
        high = DOMAINS.map(([, , l]) => (tokens ? l : TABLE5.mean) * TALL)
        DOMAINS.forEach(([name], i) => {
          blocks.set(i, x[i], FLOOR + high[i] / 2, 0, shareOf(i, false) * WIDE, high[i], DEEP, hue[i])
          names[i].textContent = name
          shares[i].textContent = `${(shareOf(i, tokens) * 100).toFixed(1)}%`
          paint(names[i], c.text); paint(shares[i], hue[i])
        })
      },
    }
  },
})
