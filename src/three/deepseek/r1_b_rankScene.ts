import { Vector3 } from 'three'
import { ball, paint, tag, Trail } from '../optim/kit'
import { Sheet } from './r1_2_sheet'
import { player } from './v32_kit'
import { PAIR_SCORES, rankLoss } from './r1_b'

const TOP = 3.2, SIZE = 1.9, TALL = 0.36, FLOOR = -0.55
const P = (w: number, l: number) => new Vector3((w / TOP - 0.5) * SIZE, FLOOR + rankLoss(w, l) * TALL, (0.5 - l / TOP) * SIZE)

/** The loss of one ranked pair over the score of the winner and the score of the loser. Along a line of equal gap it does not change. */
export const createRankScene = player({
  stage: { fov: 30, distance: 5.2, yaw: -0.5, pitch: 0.5, pitchRange: [0.05, 1.4], fit: [1.55, 1.15] },
  first: 'lead', speed: 4, waits: () => [1.4],
  build({ root }) {
    const sheet = new Sheet(40, 40), dot = ball(0.065), now = [...PAIR_SCORES.swap]
    const lines = [0.8, -0.8].map((gap) => new Trail(Array.from({ length: 41 }, (_, i) => {
      const t = ((TOP - 0.8) * i) / 40
      return P(gap > 0 ? t + gap : t, gap > 0 ? t : t - gap).add(new Vector3(0, 0.012, 0))
    }), 0.011))
    root.add(sheet.mesh, dot, ...lines.map((l) => l.mesh))
    const loss = tag('', 'is-focus'), win = tag('winner\u2019s score \u2192'), lose = tag('loser\u2019s score \u2191')
    let want = PAIR_SCORES.lead
    return {
      pins: [[loss, () => dot.position, 0, -24], [win, () => P(TOP / 2, 0).setY(FLOOR), 0, 26], [lose, () => P(0, TOP * 0.72), -46, -4]],
      place({ mode, c }) {
        want = PAIR_SCORES[mode]
        sheet.draw((u, v) => P(u * TOP, v * TOP), (_u, _v, y) => c.green.clone().lerp(c.pink, Math.min(1, (y - FLOOR) / TALL / 2.2)))
        dot.material.color.copy(c.amber)
        lines.forEach((l) => l.mesh.material.color.copy(c.text))
        loss.textContent = `loss ${rankLoss(...want).toFixed(3)}`
        paint(loss, c.text); paint(win, c.muted); paint(lose, c.muted)
      },
      glide(a) {
        const far = Math.abs(now[0] - want[0]) + Math.abs(now[1] - want[1]) > 0.002
        now[0] += (want[0] - now[0]) * a
        now[1] += (want[1] - now[1]) * a
        dot.position.copy(P(now[0], now[1])).y += 0.06
        return far
      },
    }
  },
})
