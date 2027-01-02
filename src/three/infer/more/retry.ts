import { dice, film, mix, part, v } from './film'

/** Every attempt fails with the chance p, and a client tries again up to 3 times. */
export const REAL = 13, TRIES = 4, CHANCE: Record<string, number> = { '0': 0, '50': 0.5, '100': 1 }
export const layer = (p: number, k: number) => REAL * p ** k
const EVERY = 0.28, LAP = 2.4, LEN = 11, MANY = Math.ceil((LEN + LAP * TRIES) / EVERY), roll = dice(8)
const LUCK = Array.from({ length: MANY }, () => Array.from({ length: TRIES }, () => roll()))
const A = 1.18, LOW = -0.45

/** Requests go over the top to the server. The ones that run out of time come back below and are sent again. */
export const create = film<{ traffic: number; round: number }>({
  modes: ['0', '50', '100'], still: '100', view: { fit: [1.75, 1.2], yaw: -0.25, pitch: 0.34 }, speed: 7, length: () => LEN, rest: 1,
  build(kit) {
    const dot = kit.balls(MANY, true), load = kit.drums(TRIES), pad = kit.drums(2)
    const ring = (from: number, to: number) => Array.from({ length: 41 }, (_, i) => { const a = from + ((to - from) * i) / 40; return v(-Math.cos(a) * A, LOW + Math.sin(a) * 0.75, 0.35) })
    const over = kit.line(ring(0, Math.PI), 0.008), under = kit.line(Array.from({ length: 41 }, (_, i) => v(A - (i / 40) * 2 * A, LOW - 0.02, 0.35 + Math.sin((i / 40) * Math.PI) * 0.5)), 0.008)
    return (mode, t, { c, word }) => {
      const p = CHANCE[mode], round = Math.min(TRIES, 1 + Math.floor(t / LAP)), hues = [c.blue, c.amber, mix(c.amber, c.pink, 0.55), c.pink]
      over.mesh.material.color.copy(mix(c.muted, c.bg, 0.4))
      under.mesh.material.color.copy(mix(c.muted, c.bg, 0.4))
      for (let i = 0; i < MANY; i++) {
        const age = t - i * EVERY, k = Math.floor(age / LAP), x = age / LAP - k
        if (age < 0 || k >= TRIES || LUCK[i].slice(0, k).some((u) => u >= p)) { dot.hide(i); continue }
        const fails = LUCK[i][k] < p && k < TRIES - 1
        if (x < 0.6) { const a = (x / 0.6) * Math.PI; dot.set(i, -Math.cos(a) * A, LOW + Math.sin(a) * 0.75, 0.35, 0.1, 0.1, 0.1, hues[k]) }
        else if (fails) { const u = part(x, 0.6, 1); dot.set(i, A - u * 2 * A, LOW - 0.02, 0.35 + Math.sin(u * Math.PI) * 0.5, 0.1, 0.1, 0.1, c.pink) }
        else dot.hide(i)
      }
      // the load on the server: one layer for the first tries, and one for each round of retries
      let y = LOW + 0.03
      for (let k = 0; k < TRIES; k++) {
        const h = (layer(p, k) / REAL) * 0.34, here = k < round && h > 0.001
        if (here) { load.set(k, A, y + h / 2, 0, 0.44, h - 0.012, 0.44, hues[k]); y += h } else load.hide(k)
      }
      pad.set(0, -A, LOW, 0.1, 0.5, 0.05, 0.5, mix(c.blue, c.bg, 0.4))
      pad.set(1, A, LOW, 0, 0.56, 0.05, 0.56, mix(c.muted, c.bg, 0.5))
      const traffic = Array.from({ length: round }, (_, k) => layer(p, k)).reduce((a, b) => a + b, 0)
      word('c', 'users', v(-A, LOW, 0.1), c.blue, 0, 30)
      word('s', 'server', v(A, LOW, 0.1), c.text, 0, 30)
      word('l', `${Math.round(traffic)} per second`, v(A, y, 0), p ? c.pink : c.blue, -14, -30)
      if (p) word('r', 'sent again', v(0, LOW - 0.02, 0.85), c.pink, 0, 22)
      return { traffic: Math.round(traffic), round }
    }
  },
})
