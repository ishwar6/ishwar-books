import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player, see } from './v32_kit'

const WIDE = 16, DEEP = 8, N = WIDE * DEEP
/** The first block, the two newest, and 13 more. The places of the 13 are an example. */
const PICK = new Set([0, 9, 22, 23, 37, 44, 58, 59, 71, 77, 86, 93, 101, 108, 126, 127])
/** 8,192 tokens as 128 blocks of 64, and three ways to read them. */
export const createThreeScene = player({
  stage: { fov: 30, distance: 5.9, yaw: -0.42, pitch: 0.62, pitchRange: [0.1, 1.4], fit: [1.85, 1.25] },
  first: 'cmp', waits: () => [0.9],
  build({ root }) {
    const floor = new Cells(root, N, 0.08), cards = new Cells(root, N, 0.08), recent = new Cells(root, 8, 0.08)
    const at = (i: number) => [((i % WIDE) - 7.5) * 0.19, ((i / WIDE) | 0) * 0.19 - 0.665]
    const old = tag('oldest'), now = tag('newest')
    return {
      cells: [floor, cards, recent],
      pins: [[old, () => new Vector3(-1.43, -0.35, -0.68), -36, 2], [now, () => new Vector3(1.43, -0.35, 0.85), -44, 14]],
      place({ mode, step, c }) {
        const go = (m: string) => step > 0 && (mode === m || mode === 'all'), dim = c.muted.clone().lerp(c.bg, 0.55)
        for (let i = 0; i < N; i++) {
          const [x, z] = at(i), pick = go('slc') && PICK.has(i), h = pick ? 0.3 : 0.05
          floor.set(i, x, -0.4 + h / 2, z, 0.155, h, 0.155, pick ? c.green : dim)
          if (go('cmp')) cards.set(i, x, 0.6, z, 0.08, 0.025, 0.08, c.blue); else cards.hide(i)
          if (i < N - 8) continue
          const low = pick ? 0.32 : 0.06
          if (go('win')) recent.set(i - N + 8, x, -0.4 + low + 0.09, z, 0.155, 0.18, 0.155, c.amber); else recent.hide(i - N + 8)
        }
        see(old, mode === 'slc' || mode === 'win'); paint(old, c.muted); paint(now, c.muted)
      },
    }
  },
})
