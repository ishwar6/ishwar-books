import { film, mix, part, v } from './film'

/** Llama 3.1 70B, a prompt of 8,192 tokens: 314.4 ms to read on 8 H100s, 53.69 ms for the cache over one 400 Gb/s card. */
export const LAYERS = 80, READ = 314.4, TRIP = 53.69, EACH = READ / LAYERS, SEND = TRIP / LAYERS
const SLOW = 17, FLY = 0.4, LEFT = -1.0, LOW = -0.88, THIN = 0.0225
const Y = (i: number) => LOW + (i + 0.5) * THIN
/** The moment, in milliseconds, at which layer `i` has arrived. */
const landed = (mode: string, i: number) => (mode === 'end' ? READ + (i + 1) * SEND : (i + 1) * EACH + SEND)
const finish = (mode: string) => landed(mode, LAYERS - 1)

/** A slice of the left tower is the cache of one layer. It flies to the other GPU as soon as it may leave. */
export const create = film<{ read: number; arrived: number; ms: number }>({
  modes: ['end', 'layers'], still: 'layers', view: { fit: [1.75, 1.5], yaw: -0.36, pitch: 0.2 }, rest: 3.5,
  length: (m) => (finish(m) * SLOW) / 1000 + FLY,
  build(kit) {
    const from = kit.boxes(LAYERS, 0.02, true), to = kit.boxes(LAYERS, 0.02, true), fly = kit.boxes(LAYERS, 0.02, true), pad = kit.boxes(2, 0.04)
    return (mode, t, { c, word }) => {
      const ms = Math.min((t * 1000) / SLOW, finish(mode)), sec = (x: number) => (x * SLOW) / 1000
      let read = 0, arrived = 0
      for (let i = 0; i < LAYERS; i++) {
        const done = ms >= (i + 1) * EACH - 1e-6, leave = sec(landed(mode, i) - SEND), u = part(t, leave, leave + FLY), hue = mix(c.blue, c.violet, i / LAYERS)
        read += Number(done)
        arrived += Number(ms >= landed(mode, i) - 1e-6)
        from.set(i, LEFT, Y(i), 0, 0.72, THIN * 0.72, 0.72, done ? (u > 0 ? mix(hue, c.bg, 0.55) : hue) : mix(c.muted, c.bg, 0.72))
        if (u > 0 && u < 1) fly.set(i, LEFT - 2 * LEFT * u, Y(i) + Math.sin(u * Math.PI) * 0.12, 0, 0.72, THIN * 1.1, 0.72, c.amber); else fly.hide(i)
        if (u >= 1) to.set(i, -LEFT, Y(i), 0, 0.72, THIN * 0.72, 0.72, hue); else to.hide(i)
      }
      pad.set(0, LEFT, LOW - 0.03, 0, 0.9, 0.04, 0.9, mix(c.blue, c.bg, 0.4))
      pad.set(1, -LEFT, LOW - 0.03, 0, 0.9, 0.04, 0.9, mix(c.violet, c.bg, 0.4))
      word('a', 'reads', v(LEFT, LOW, 0.45), c.blue, 0, 22)
      word('b', 'writes', v(-LEFT, LOW, 0.45), c.violet, 0, 22)
      word('l', read < LAYERS ? `layer ${read + 1} of ${LAYERS}` : 'prompt read', v(LEFT, Y(LAYERS), 0), c.text, 0, -20)
      if (arrived >= LAYERS && t >= sec(finish(mode)) + FLY - 0.02) word('r', 'can start', v(-LEFT, Y(LAYERS), 0), c.green, 0, -20)
      return { read, arrived, ms: Math.round(ms) }
    }
  },
})
