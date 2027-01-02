import { fade, lesson, type V3 } from '../history/kit'
import { BLOCKS, GRID, H, HOLES, W, inBlock, inContext, owner, role } from './maths4'
import CLOUD_DATA from './data4.json'

type Check = { epoch: number; loss: number | null; std: number; linear: number; p: number[][] }
export const CLOUD = CLOUD_DATA as unknown as { names: string[]; each: number; arms: Record<string, Check[]> }
const N = GRID * GRID, D = 0.1, X = (i: number) => ((i % GRID) - (GRID - 1) / 2) * D, Z = (i: number) => (Math.floor(i / GRID) - (GRID - 1) / 2) * D
/** A small picture for the photo: a ball on a table, beside a box. 0 wall, 1 table, 2 ball, 3 box. */
const photo = (i: number) => { const r = Math.floor(i / GRID), c = i % GRID; return (r - 7) ** 2 + (c - 4) ** 2 < 6 ? 2 : c >= 8 && c <= 11 && r >= 4 && r <= 9 ? 3 : r >= 10 ? 1 : 0 }
export const LAST = 8

/** One photo goes through I-JEPA. Bottom: the photo. Top: the target encoder's embeddings. Middle: context, then the guesses in the holes. */
export const createBlocksScene = lesson({
  yaw: -0.55, pitch: 0.42, fit: [1.05, 1.18], first: 'output', speed: 5.5,
  steps: () => LAST, wait: (_, s) => (s < 4 ? 2.1 : 1.3),
  build(t) {
    const low = t.boxes(N, 0.08), mid = t.boxes(N, 0.08), top = t.boxes(N, 0.08), springs = t.rods(8), LOW = -0.72, MID = -0.02, TOP = 0.62
    return (mode, step, c) => {
      const grey = [fade(c.muted, c, 0.62), fade(c.muted, c, 0.35), c.text, fade(c.text, c, 0.45)], filled = Math.max(0, step - 4)
      for (let i = 0; i < N; i++) {
        const b = owner(i), x = X(i), z = Z(i)
        const ink = step === 0 ? grey[photo(i)] : b >= 0 ? c.green : inContext(i) ? c.blue : fade(c.muted, c, 0.7)
        low.box(i, [x, LOW + (step === 1 && b >= 0 ? 0.14 : 0), z], [0.088, 0.03, 0.088], step === 0 ? ink : fade(ink, c, [0.3, 0.12, 0, 0.1][photo(i)]))
        if (step >= 2 && inContext(i)) mid.box(i, [x, MID, z], [0.084, 0.05, 0.084], c.blue)
        if (b >= 0 && BLOCKS.some((_, k) => k < filled && inBlock(k, i))) mid.box(i, [x, MID, z], [0.084, 0.05, 0.084], c.amber)
        if (mode === 'output' ? step === 3 || (step > 3 && b >= 0) : step >= 3 && (step === 3 ? inBlock(0, i) : b >= 0)) top.box(i, [x, TOP, z], [0.084, 0.05, 0.084], b >= 0 ? c.green : fade(c.green, c, 0.55))
      }
      const mark = (k: number): V3 => { const [r, q] = BLOCKS[k]; return [(q + (W - 1) / 2 - (GRID - 1) / 2) * D, 0, (r + (H - 1) / 2 - (GRID - 1) / 2) * D] }
      for (let k = 0; k < filled; k++) { const [x, , z] = mark(k); springs.rod(k, [x, MID + 0.03, z], [x, TOP - 0.03, z], 0.011, c.pink) }
      const edge = (GRID / 2) * D
      t.label('the photo', [-edge, LOW, edge], c.text, 10, 22)
      if (step >= 2) t.label(filled ? 'context and guesses' : 'context', [-edge, MID, edge], filled ? c.amber : c.blue, 10, 16)
      if (step >= 3) t.label('targets', [-edge, TOP, edge], c.green, 10, -4)
      if (filled) t.label('loss', [mark(filled - 1)[0], (MID + TOP) / 2, mark(filled - 1)[2]], c.pink, 30, 0)
    }
  },
})

/** The same photo with four kinds of hole. The tower is the score that the paper measured for this kind. */
export const createHolesScene = lesson({
  yaw: -0.5, pitch: 0.6, fit: [1.42, 0.85], first: 'multi', tour: ['multi', 'block', 'random', 'quad'], speed: 6,
  steps: () => 1, wait: () => 1.2,
  build(t) {
    const tiles = t.boxes(N, 0.08), towers = t.boxes(4, 0.06), keys = Object.keys(HOLES), L = -0.3, K = 0.0125
    return (mode, step, c) => {
      for (let i = 0; i < N; i++) {
        const k = role(mode, i), h = k === 'seen' ? 0.16 : 0.03
        tiles.box(i, [X(i) - 0.62, L + h / 2, Z(i)], [0.088, h, 0.088], k === 'seen' ? c.blue : k === 'hidden' ? fade(c.green, c, 0.35) : fade(c.muted, c, 0.7))
      }
      keys.forEach((k, i) => {
        const on = k === mode, s = HOLES[k].score, h = on && !step ? 0.02 : s * K, x = 0.52 + i * 0.27
        towers.box(i, [x, L + h / 2, 0], [0.2, h, 0.2], on ? c.green : fade(c.muted, c, 0.45))
        if (on && step) t.label(s.toFixed(1) + '%', [x, L + h, 0], c.green, 0, -18)
      })
      t.label('the encoder sees blue', [-0.62, L, 0.72], c.blue, 0, 22)
    }
  },
})


/** Ninety test pictures as balls at their real places, for two training runs. One scale for both, so a shrinking cloud is a real collapse. */
export const createCloudScene = lesson({
  yaw: -0.5, pitch: 0.3, fit: [1.2, 1.15], first: 'collapse', tour: ['collapse', 'ijepa'], speed: 3.5,
  steps: (m) => CLOUD.arms[m].length - 1, wait: (_, s) => (s ? 1.1 : 2),
  build(t) {
    const dots = t.balls(90, 14), floor = t.boxes(1, 0.02), K = 0.13
    return (mode, step, c) => {
      const ink = [c.blue, c.green, c.amber]
      floor.box(0, [0, -0.82, 0], [1.9, 0.015, 1.1], fade(c.muted, c, 0.65))
      CLOUD.arms[mode][step].p.forEach(([x, y, z], i) => dots.ball(i, [x * K, y * K, z * K], 0.07, ink[Math.floor(i / CLOUD.each)]))
      t.label(CLOUD.names[0], [-0.8, -0.82, 0.55], c.blue, 0, 14)
      t.label(CLOUD.names[1], [0, -0.82, 0.55], c.green, 0, 14)
      t.label(CLOUD.names[2], [0.8, -0.82, 0.55], c.amber, 0, 14)
    }
  },
})
