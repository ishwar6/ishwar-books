import { dice, film, mix, v } from './film'

/** "The kernel follows the table": 37 tokens in physical blocks 7, 1 and 3 of a small pool. */
const TOKENS = 37, B = 16, WHERE: Record<string, number[]> = { paged: [7, 1, 3], array: [0, 1, 2] }
const CELL = 0.125, BLOCK = 0.62, FLOOR = -0.72, TOP = 0.62
const block = (b: number) => [((b % 4) - 1.5) * BLOCK * 1.06, (Math.floor(b / 4) - 0.5) * BLOCK * 1.1] as const
const roll = dice(5), SCORE = Array.from({ length: TOKENS }, () => 0.06 + roll() ** 2 * 0.34)
const TURN = 1.5

export const create = film<{ blocks: number; looked: number; scored: number }>({
  modes: ['paged', 'array'], still: 'paged', view: { fit: [1.8, 1.45], yaw: -0.32, pitch: 0.48 }, speed: 16,
  length: () => TURN * 3 + 0.8,
  build(kit) {
    const floor = kit.boxes(8, 0.04), cell = kit.boxes(8 * B, 0.12), bar = kit.boxes(TOKENS, 0.1)
    const rays = [0, 1, 2, 3, 7].map((b) => { const [x, z] = block(b); return { b, line: kit.line([v(0, TOP - 0.08, 0), v(x, FLOOR + 0.1, z)], 0.014) } })
    return (mode, t, { c, word, small }) => {
      const list = WHERE[mode], turn = Math.min(2, Math.floor(t / TURN)), over = t >= TURN * 3, hues = [c.blue, c.green, c.violet]
      const scored = over ? TOKENS : Math.min(TOKENS, turn * B + Math.floor(Math.min(1, Math.max(0, (t - turn * TURN - 0.4) / 0.9)) * B))
      for (let b = 0; b < 8; b++) {
        const [x, z] = block(b), k = list.indexOf(b), mine = k >= 0
        floor.set(b, x, FLOOR, z, BLOCK * 0.98, 0.04, BLOCK * 0.98, mine && (over || k === turn) ? mix(hues[k], c.bg, 0.45) : mix(c.muted, c.bg, 0.74))
        for (let i = 0; i < B; i++) {
          const n = k * B + i, here = mine && n < TOKENS
          if (here) cell.set(b * B + i, x + ((i % 4) - 1.5) * CELL, FLOOR + 0.07, z + (Math.floor(i / 4) - 1.5) * CELL, CELL * 0.8, 0.09, CELL * 0.8, n < scored ? hues[k] : mix(hues[k], c.bg, 0.55)); else cell.hide(b * B + i)
        }
        if (k >= 0) word(`b${b}`, `block ${b}`, v(x, FLOOR, z + (b < 4 ? -BLOCK / 2 : BLOCK / 2)), hues[k], 0, b < 4 ? -14 : 14)
      }
      for (let i = 0; i < TOKENS; i++) {
        const x = (i - (TOKENS - 1) / 2) * 0.078
        if (i < scored) bar.set(i, x, TOP + SCORE[i] / 2, 0, 0.056, SCORE[i], 0.12, hues[Math.floor(i / B)]); else bar.set(i, x, TOP, 0, 0.056, 0.012, 0.12, mix(c.muted, c.bg, 0.4))
      }
      rays.forEach(({ b, line }) => { line.mesh.visible = !over && list[turn] === b; line.mesh.material.color.copy(c.amber) })
      word('s', over ? (small ? 'one softmax' : 'one softmax over all 37 scores') : 'scores', v(0, TOP + 0.4, 0), over ? c.amber : c.text, 0, -24)
      return { blocks: over ? 3 : turn + 1, looked: mode === 'paged' ? (over ? 3 : turn + 1) : 0, scored }
    }
  },
})
