import { TREES } from './ag_data'
import { Rods } from './rods'
import { stepper, waits } from './v4kit'

const MOST = Math.max(...Object.values(TREES).map((t) => t.length)), Y = (level: number) => 0.72 - level * 0.44

/** A search goes down level by level. Each kept thought has five proposals, and a score decides which ones live on. */
export const createTreeScene = stepper(() => {
  let rods: Rods
  return {
    camera: { fov: 30, distance: 4, yaw: -0.4, pitch: 0.26, pitchRange: [-0.1, 1.3], fit: [1.5, 1.1] },
    cells: [[MOST, 0.5]],
    names: ['is-focus', 'is-focus', 'is-focus'],
    modes: { chain: waits(3, 1), tree1: waits(6, 0.9), tree5: waits(6, 0.9) },
    first: 'tree5',
    speed: 6,
    build(root) { rods = new Rods(root, MOST) },
    place({ c, cells, mode, step, dim, name }) {
      const all = TREES[mode], chain = mode === 'chain', level = chain ? step : Math.ceil(step / 2)
      for (let i = 0; i < MOST; i++) {
        const n = all[i]
        if (!n || n.level > level) { cells[0].hide(i); rods.hide(i); continue }
        const scored = chain || n.level < level || step % 2 === 0, hue = !scored ? c.blue : n.kept ? c.green : dim(c.pink, 0.45), s = n.kept || !scored ? 0.13 : 0.085
        cells[0].set(i, n.x, Y(n.level), n.z, s, s, s, i ? hue : c.text)
        if (i) { const up = all[n.up]; rods.set(i, [up.x, Y(up.level), up.z], [n.x, Y(n.level), n.z], n.kept && scored ? 0.012 : 0.005, n.kept && scored ? c.green : dim(c.muted, 0.4)) } else rods.hide(i)
      }
      name(0, 'the puzzle', c.text, 0, Y(0), 0, 0, -24)
      name(1, `${all.filter((n) => n.level && n.level <= level).length} thoughts written`, c.blue, 0, Y(3) - 0.1, 0.4, -20, 26)
      if (!chain && step) name(2, step % 2 ? 'propose' : 'keep the best', step % 2 ? c.blue : c.green, 0.9, Y(0), 0, 8, 6)
    },
  }
})
