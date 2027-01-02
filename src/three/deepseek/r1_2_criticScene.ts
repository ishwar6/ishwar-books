import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { player, see, type Pin } from './v32_kit'
import { GUESS, REWARD, surprises } from './r1_2'

const TALL = 1.25, FLOOR = -0.6, POST = [-1.66, -1.24, -0.82, -0.4], SUM = [0.2, 0.68, 1.18], TOTAL = 1.68
const LEVELS = [...GUESS, REWARD], sign = (v: number) => `${v < 0 ? '\u2212' : '+'}${Number(Math.abs(v).toFixed(3))}`

/** The outlook of the critic before each token. The changes slide to the right and stack up to the advantage of token 1. */
export const createCriticScene = player({
  stage: { fov: 30, distance: 5.6, yaw: -0.3, pitch: 0.2, pitchRange: [-0.05, 1.1], fit: [2.05, 1.1] },
  first: 'l1', speed: 5, waits: () => [1.1, 1.3, 1.4],
  build({ root }) {
    const posts = new Cells(root, 5, 0.06), jumps = new Cells(root, 3, 0.06)
    const tops = LEVELS.map(() => tag('')), marks = GUESS.map(() => tag('', 'is-focus')), sum = tag('', 'is-focus')
    const left = tag('guesses, then the reward'), right = tag('advantage')
    let spots = GUESS.map(() => [0, 0])
    let total = 0
    return {
      cells: [posts, jumps],
      pins: [
        ...tops.map((el, i) => [el, () => new Vector3(POST[i], FLOOR + LEVELS[i] * TALL, 0), 0, -15] as Pin),
        ...marks.map((el, i) => [el, () => new Vector3(spots[i][0], spots[i][1], 0), 0, 0] as Pin),
        [sum, () => new Vector3(TOTAL, FLOOR + total * TALL, 0), 0, -18],
        [left, () => new Vector3((POST[0] + POST[3]) / 2, FLOOR, 0.15), 0, 22], [right, () => new Vector3(TOTAL, FLOOR, 0.15), -2, 22],
      ],
      place({ mode, step, c }) {
        const lambda = Number(mode.slice(1)) / (mode.length > 2 ? 100 : 1), part = surprises(lambda), plain = surprises(1), moved = step > 1
        LEVELS.forEach((v, i) => {
          posts.set(i, POST[i], FLOOR + (v * TALL) / 2, 0, 0.24, v * TALL, 0.24, i === 3 ? c.green : c.blue)
          tops[i].textContent = String(v)
          paint(tops[i], i === 3 ? c.green : c.blue)
        })
        let at = 0
        part.forEach((v, i) => {
          const size = moved ? v : plain[i], low = moved ? Math.min(at, at + v) : Math.min(LEVELS[i], LEVELS[i + 1]), h = Math.abs(size) * TALL
          const x = moved ? SUM[i] : (POST[i] + POST[i + 1]) / 2, y = FLOOR + low * TALL + h / 2
          if (step === 0) jumps.hide(i)
          else jumps.set(i, x, y, moved ? 0 : 0.22, moved ? 0.3 : 0.16, h, moved ? 0.24 : 0.14, size < 0 ? c.pink : c.amber)
          // below the block for a fall, above it for a rise, so that the names stay apart
          spots[i] = moved ? i === 2 ? [x, y] : [x, y + (v < 0 ? -h / 2 - 0.17 : h / 2 + 0.16)] : [x, y]
          marks[i].textContent = sign(size)
          paint(marks[i], size < 0 ? c.pink : c.amber)
          see(marks[i], moved)
          at += v
        })
        total = at
        if (step > 2) posts.set(4, TOTAL, FLOOR + (at * TALL) / 2, 0, 0.3, at * TALL, 0.24, c.violet)
        else posts.hide(4)
        sum.textContent = Number(at.toFixed(3)).toString()
        paint(sum, c.violet); see(sum, step > 2); see(right, step > 2)
        paint(left, c.muted); paint(right, c.muted)
      },
    }
  },
})
