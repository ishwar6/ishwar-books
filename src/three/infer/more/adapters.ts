import { film, mix, part, v } from './film'

/** One layer, 32 requests, 32 adapters. A loop starts two small products for each adapter; gathered, there are two in all. */
export const LAYERS = 168, USERS = 32
const TURN = 0.2, COLS = 8, X = (i: number) => ((i % COLS) - 3.5) * 0.36, Z = (i: number) => (Math.floor(i / COLS) - 1.5) * 0.36, BASE = -0.62, HIGH = 0.5

export const create = film<{ jobs: number; served: number }>({
  modes: ['loop', 'gathered'], still: 'gathered', view: { fit: [1.95, 1.4], yaw: -0.45, pitch: 0.46 }, speed: 15,
  length: (m) => (m === 'loop' ? USERS * TURN + 0.4 : 1.9),
  build(kit) {
    const base = kit.boxes(1, 0.03), token = kit.boxes(USERS, 0.16), sheet = kit.boxes(USERS, 0.03)
    return (mode, t, { c, word, small }) => {
      const hues = [c.amber, c.green, c.violet, c.pink], loop = mode === 'loop', now = loop ? Math.min(USERS, Math.floor(t / TURN)) : t > 1.1 ? USERS : 0
      base.set(0, 0, BASE, 0, COLS * 0.36 + 0.12, 0.2, 4 * 0.36 + 0.12, mix(c.blue, c.bg, 0.15))
      for (let i = 0; i < USERS; i++) {
        const hue = mix(hues[i % 4], c.text, (Math.floor(i / 4) % 4) * 0.12), done = i < now, active = loop && i === now
        const near = loop ? (active ? part(t / TURN - now, 0, 0.5) : 0) : part(t, 0.3, 1)
        token.set(i, X(i), BASE + 0.2, Z(i), 0.2, 0.16, 0.2, done ? hue : mix(c.muted, c.bg, 0.25))
        sheet.set(i, X(i), done && !active ? HIGH : HIGH - near * 0.72, Z(i), 0.3, 0.035, 0.3, done ? mix(hue, c.bg, 0.45) : hue)
      }
      word('b', small ? 'base model' : 'base model, shared by all', v(0, BASE, 0.78), c.blue, 0, 26)
      word('a', '32 adapters', v(0, HIGH, -0.72), c.text, 0, -18)
      return { jobs: loop ? now * 2 : now ? 2 : 0, served: now }
    }
  },
})
