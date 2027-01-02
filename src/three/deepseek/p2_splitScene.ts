import { Cells } from '../infer/cells'
import { player } from './v32_kit'

const USED: Record<string, number[]> = { big: [20, 21, 22, 23, 40, 41, 42, 43], small: [3, 14, 21, 26, 36, 43, 49, 62], shared: [0, 14, 21, 26, 36, 43, 49, 62] }
/** 16 experts, each built from 4 quarters. Cutting only moves the quarters apart, so the size stays the same. */
export const createSplitScene = player({
  stage: { fov: 30, distance: 6.6, yaw: -0.5, pitch: 0.72, pitchRange: [0.1, 1.4], fit: [2, 1.5] },
  first: 'big', waits: () => [1.1],
  build({ root }) {
    const cells = new Cells(root, 64, 0.06)
    return {
      cells: [cells], pins: [],
      place({ mode, step, c }) {
        const gap = mode === 'big' ? 0.13 : 0.17, side = mode === 'big' ? 0.262 : 0.26
        for (let i = 0; i < 64; i++) {
          const e = i >> 2, x = ((e % 4) - 1.5) * 0.72 + (i & 1 ? gap : -gap), z = ((e >> 2) - 1.5) * 0.72 + (i & 2 ? gap : -gap)
          const always = mode === 'shared' && i === 0, on = step > 0 && USED[mode].includes(i)
          cells.set(i, x, on ? 0.12 : -0.22, z, side, 0.34, side, always ? c.green : on ? c.amber : c.muted.clone().lerp(c.bg, 0.35))
        }
      },
    }
  },
})
