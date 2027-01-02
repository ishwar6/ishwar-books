import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player } from './v32_kit'

const BASE = -0.45, UP = 0.065
/** 32 GPUs that read, 144 GPUs that write. The height is the number of routed experts on a GPU. */
export const createHandScene = player({
  stage: { fov: 30, distance: 5.8, yaw: -0.3, pitch: 0.58, pitchRange: [0.1, 1.4], fit: [1.85, 1.15] },
  first: 'read', live: true, waits: () => [1.8],
  build({ root }) {
    const read = new Cells(root, 32, 0.06), write = new Cells(root, 144, 0.06), moving = new Cells(root, 12, 0.15)
    const a = tag('prefill, 32 GPUs'), b = tag('decode, 144 GPUs')
    return {
      cells: [read, write, moving],
      pins: [[a, () => new Vector3(-1.35, BASE, 0.72), 6, 22], [b, () => new Vector3(0.62, BASE, 0.72), 0, 22]],
      place({ mode, k, c }) {
        const dim = c.muted.clone().lerp(c.bg, 0.45)
        for (let i = 0; i < 32; i++) read.set(i, -1.58 + (i % 4) * 0.15, BASE + 4.5 * UP, ((i >> 2) - 3.5) * 0.15, 0.12, 9 * UP, 0.12, mode === 'read' ? c.blue : dim)
        for (let i = 0; i < 144; i++) write.set(i, -0.4 + (i % 18) * 0.122, BASE + UP, (((i / 18) | 0) - 3.5) * 0.15, 0.1, 2 * UP, 0.1, mode === 'write' ? c.green : dim)
        for (let i = 0; i < 12; i++) {
          if (mode === 'read') {   // the prompt comes in as one big batch
            if (i < 8) moving.set(i, -1.35 + ((i % 4) - 1.5) * 0.15, 0.95 - 0.6 * k + 0.09, (i >> 2) * 0.2 - 0.1, 0.11, 0.11, 0.11, c.amber); else moving.hide(i)
          } else if (mode === 'send') {
            if (i) moving.hide(i); else moving.set(0, -1.35 + 1.95 * k, 0.4 + Math.sin(k * Math.PI) * 0.45, 0, 0.3, 0.2, 0.3, c.amber)
          } else {                 // one token after the other comes out
            const on = i < k * 12
            if (on) moving.set(i, -0.35 + i * 0.18, 0.25, 0, 0.11, 0.11, 0.11, c.amber); else moving.hide(i)
          }
        }
        paint(a, mode === 'read' ? c.blue : c.muted); paint(b, mode === 'write' ? c.green : c.muted)
      },
    }
  },
})
