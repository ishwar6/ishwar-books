import { arc, film, mix, part, v } from './film'

/** Copy-on-write, as in the figure: a prompt of 20 tokens in block 7 and block 1, and a free block 3. */
const SPOT: Record<number, number> = { 7: -1.12, 1: 0, 3: 1.12 }, CELL = 0.17, FLOOR = -0.66, TOP = 0.72
const S = [v(-0.55, TOP, 0), v(0.55, TOP, 0)]
const place = (b: number, i: number) => v(SPOT[b] + ((i % 4) - 1.5) * CELL, FLOOR + 0.1, (Math.floor(i / 4) - 1.5) * CELL)

export const create = film<{ counts: [number, number, number]; stored: number }>({
  modes: ['share', 'copy', 'write'], still: 'copy', view: { fit: [1.85, 1.3], yaw: -0.28, pitch: 0.46 }, speed: 13, length: () => 2.6, rest: 2.4,
  build(kit) {
    const floor = kit.boxes(3, 0.04), cells = kit.boxes(48, 0.12), heads = kit.boxes(2, 0.16), fly = kit.boxes(4, 0.12, true)
    const link = ([[0, 7], [1, 7], [0, 1], [1, 1], [0, 3]] as const).map(([s, b]) => ({ s, b, line: kit.line([S[s].clone().add(v(0, -0.12, 0)), v(SPOT[b] + (s ? 0.12 : -0.12), FLOOR + 0.16, -0.1)], 0.013) }))
    return (mode, t, { c, word }) => {
      const copied = mode === 'write' || (mode === 'copy' && t > 1.4), moving = mode === 'copy' && !copied
      const own1 = mode === 'write' || (mode === 'copy' && t > 2), own2 = mode === 'write' && t > 1
      const uses = (b: number) => (b === 7 ? 2 : b === 1 ? (copied ? 1 : 2) : copied ? 1 : 0)
      ;[7, 1, 3].forEach((b, k) => {
        const n = uses(b), hue = n === 2 ? c.amber : n ? c.blue : c.muted
        floor.set(k, SPOT[b], FLOOR, 0, 0.84, 0.05, 0.84, mix(hue, c.bg, n ? 0.45 : 0.74))
        for (let i = 0; i < 16; i++) {
          const full = b === 7 || i < 4 && (b === 1 || copied), new1 = b === 3 && i === 4 && own1, new2 = b === 1 && i === 4 && own2, p = place(b, i)
          if (full || new1 || new2) cells.set(k * 16 + i, p.x, p.y, p.z, CELL * 0.8, 0.13, CELL * 0.8, new1 ? c.green : new2 ? c.violet : c.text.clone().lerp(c.bg, 0.3)); else cells.hide(k * 16 + i)
        }
        word(`b${b}`, `block ${b}`, v(SPOT[b], FLOOR, 0.42), c.text, 0, 18)
        word(`n${b}`, n === 2 ? '2 users' : n ? '1 user' : 'free', v(SPOT[b], FLOOR, 0.42), n ? hue : c.text, 0, 36)
      })
      for (let i = 0; i < 4; i++) {
        if (!moving || t < 0.4) { fly.hide(i); continue }
        const p = arc(place(1, i), place(3, i), 0.45, 40)[Math.round(part(t, 0.4, 1.4) * 40)]
        fly.set(i, p.x, p.y, p.z, CELL * 0.8, 0.13, CELL * 0.8, c.amber)
      }
      S.forEach((p, s) => { heads.set(s, p.x, p.y, p.z, 0.3, 0.2, 0.3, s ? c.violet : c.green); word(`s${s}`, `sample ${s + 1}`, p, s ? c.violet : c.green, 0, -28) })
      link.forEach(({ s, b, line }) => {
        line.mesh.visible = b === 7 || (b === 1 ? s === 1 || !copied : copied)
        line.mesh.material.color.copy(s ? c.violet : c.green)
      })
      return { counts: [uses(7), uses(1), uses(3)], stored: copied ? 3 : 2 }
    }
  },
})
