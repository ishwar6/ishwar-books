import { film, mix, part, v } from './film'

/** "What rounding costs": two requests of eight tokens. The IDs are invented. */
const OLD = [10, 11, 12, 13, 14, 15, 20, 21], NEW = [10, 11, 12, 13, 14, 15, 30, 31], P = 0.4
const X = (i: number) => (i - 3.5) * P, BACK = -0.42, FRONT = 0.42, FLOOR = -0.3
const SET: Record<string, { text: number[]; block: number }> = { one: { text: NEW, block: 1 }, four: { text: NEW, block: 4 }, same: { text: OLD, block: 4 } }
export const match = (mode: string) => { const { text, block } = SET[mode], l = text.findIndex((x, i) => x !== OLD[i]), hit = l < 0 ? 8 : l; return { hit, block, reused: block * Math.floor(Math.min(hit, 7) / block) } }

/** The saved prompt is behind, the new one in front. A gate walks along both while the tokens agree, then steps back to the end of a block. */
export const create = film<{ seen: number; reused: number; phase: number }>({
  modes: ['one', 'four', 'same'], still: 'four', view: { fit: [1.95, 1.35], yaw: -0.22, pitch: 0.6 }, speed: 12, length: () => 5.2,
  build(kit) {
    const old = kit.boxes(8, 0.12), now = kit.boxes(8, 0.12), trays = kit.boxes(16, 0.03), gate = kit.boxes(3, 0.03)
    return (mode, t, { c, word, small }) => {
      const { text, block } = SET[mode], { hit, reused } = match(mode), seen = Math.min(hit, Math.floor(part(t, 0.4, 3) * hit + 1e-6)), back = t > 3.4, at = back ? reused : seen
      for (let i = 0; i < 16; i++) {
        const k = Math.floor(i / 2), z = i % 2 ? FRONT : BACK
        if (k * block < 8) trays.set(i, X(k * block + (block - 1) / 2), FLOOR - 0.13, z, block * P - 0.05, 0.05, 0.5, mix(c.muted, c.bg, 0.68)); else trays.hide(i)
      }
      for (let i = 0; i < 8; i++) {
        const good = back && i < reused, miss = back && i >= reused, h = miss ? 0.42 : 0.2
        old.set(i, X(i), FLOOR, BACK, 0.3, 0.2, 0.36, mix(c.blue, c.bg, i < at ? 0 : 0.5))
        now.set(i, X(i), FLOOR + (h - 0.2) / 2, FRONT, 0.3, h, 0.36, good ? c.green : miss ? c.amber : i < seen ? mix(c.green, c.bg, 0.35) : mix(c.muted, c.bg, 0.3))
        word(`o${i}`, String(OLD[i]), v(X(i), FLOOR + 0.1, BACK), c.text, 0, -14)
        word(`n${i}`, String(text[i]), v(X(i), FLOOR - 0.1, FRONT + 0.2), i >= hit ? c.pink : c.text, 0, 20)
      }
      const g = X(at) - P / 2, hue = back ? c.amber : c.text
      gate.set(0, g, FLOOR + 0.18, BACK - 0.28, 0.035, 0.75, 0.035, hue)
      gate.set(1, g, FLOOR + 0.18, FRONT + 0.28, 0.035, 0.75, 0.035, hue)
      gate.set(2, g, FLOOR + 0.56, 0, 0.035, 0.035, FRONT - BACK + 0.56, hue)
      word('g', back ? `${reused} reused` : `${seen} the same`, v(g, FLOOR + 0.6, -0.5), back ? c.green : c.text, small && at > 6 ? -16 : 0, -16)
      word('r', 'the new request', v(X(0.9), FLOOR - 0.1, FRONT + 0.2), c.text, 0, 54)
      word('s', 'saved', v(X(0.5), FLOOR + 0.1, BACK), c.blue, 0, -34)
      return { seen, reused: back ? reused : 0, phase: back ? 2 : seen >= hit ? 1 : 0 }
    }
  },
})
