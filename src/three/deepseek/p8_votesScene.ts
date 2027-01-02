import { Vector3 } from 'three'
import { paint, tag, Trail } from '../optim/kit'
import { Cells } from '../infer/cells'
import { counts, odds } from './p_sums'
import { player } from './v32_kit'

const S = 0.62, corner = (i: number) => new Vector3(i & 1 ? S : -S, i & 2 ? S : -S, i & 4 ? S : -S)
/** Three answers, each right or wrong: eight corners of a cube. The volume of a box is the chance of its corner. */
export const createVotesScene = player({
  stage: { fov: 30, distance: 5.6, yaw: -0.5, pitch: 0.36, pitchRange: [-0.6, 1.3], fit: [1.35, 1.3] },
  first: 'maj6', waits: () => [1],
  build({ root }) {
    const boxes = new Cells(root, 8, 0.12), edges: Trail[] = []
    for (let i = 0; i < 8; i++) for (const b of [1, 2, 4]) if (!(i & b)) edges.push(new Trail([corner(i), corner(i | b)], 0.007))
    root.add(...edges.map((e) => e.mesh))
    const none = tag('all wrong', 'is-focus'), all = tag('all right', 'is-focus')
    return {
      cells: [boxes], pins: [[none, () => corner(0), 0, 0], [all, () => corner(7), 0, 0]],
      place({ mode, step, c }) {
        const rule = mode.slice(0, -1), p = Number(mode.slice(-1)) / 10
        for (let i = 0; i < 8; i++) { const v = corner(i), d = Math.cbrt(odds(i, p)) * 0.95; boxes.set(i, v.x, v.y, v.z, d, d, d, step && counts(i, rule) ? c.green : c.muted.clone().lerp(c.bg, 0.3)) }
        edges.forEach((e) => e.mesh.material.color.copy(c.muted).lerp(c.bg, 0.3)); paint(none, c.muted); paint(all, c.text)
      },
    }
  },
})
