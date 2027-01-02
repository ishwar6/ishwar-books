import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { FIELD, KEPT, LOSS, type Pick } from './v32'
import { player, see } from './v32_kit'

const COLS = 48, ROWS = FIELD.n / COLS, S = 0.056, FLOOR = -0.42
const X = (i: number) => ((i % COLS) - (COLS - 1) / 2) * S - 0.28, Z = (i: number) => (Math.floor(i / COLS) - (ROWS - 1) / 2) * S
const LX = 1.42, TALL = 0.15

/** 1,536 tokens as a field of tiles, oldest at the back left. 64 rise, by one of four rules. A column beside the field is the loss. */
export const createFieldScene = player({
  stage: { fov: 30, distance: 5.4, yaw: -0.3, pitch: 0.62, pitchRange: [0.1, 1.4], fit: [1.85, 1.1] },
  first: 'best', speed: 6, waits: () => [1.1, 1.2],
  build({ root }) {
    const tiles = new Cells(root, FIELD.n, 0.1), loss = new Cells(root, 2, 0.06)
    const first = tag('first token'), last = tag('newest token'), lost = tag('', 'is-focus'), base = tag('all: 2.350')
    let mode: Pick = 'best'
    return {
      cells: [tiles, loss],
      pins: [[first, () => new Vector3(X(0), FLOOR, Z(0)), 14, -34], [last, () => new Vector3(X(FIELD.n - 1), FLOOR, Z(FIELD.n - 1)), -40, 22], [lost, () => new Vector3(LX, FLOOR + LOSS[mode] * TALL, 0), 0, -18], [base, () => new Vector3(LX, FLOOR, 0.1), 0, 26]],
      place({ mode: m, step, c }) {
        mode = m as Pick
        const kept = KEPT[mode], dim = c.muted.clone().lerp(c.bg, 0.62), good = mode === 'best' ? c.green : mode === 'random' ? c.pink : c.amber
        for (let i = 0; i < FIELD.n; i++) {
          const up = step > 0 && kept.has(i), h = up ? 0.2 : 0.03
          tiles.set(i, X(i), FLOOR + h / 2, Z(i), S * 0.8, h, S * 0.8, up ? good : step ? dim : c.blue)
        }
        const b = LOSS.all * TALL, h = LOSS[mode] * TALL
        loss.set(0, LX, FLOOR + b / 2, 0, 0.2, b, 0.2, c.blue)
        if (step > 1) loss.set(1, LX, FLOOR + (b + h) / 2, 0, 0.2, Math.max(0.012, h - b), 0.2, good)
        else loss.hide(1)
        lost.textContent = `loss ${LOSS[mode].toFixed(3)}`
        see(lost, step > 1)
        paint(lost, good); paint(first, c.text); paint(last, c.text); paint(base, c.blue)
      },
    }
  },
})
