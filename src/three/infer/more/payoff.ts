import { film, mix, part, v } from './film'

/** Measured: one step of the big model, one of the draft, and one check of K guesses, in milliseconds. */
const ONE = 30.9, DRAFT = 9.9, CHECK: Record<number, number> = { 1: 32.7, 2: 33.5, 4: 33.7, 8: 34.4 }
const KS = [1, 2, 4, 8], RATES = 10
export const round = (k: number) => k * DRAFT + CHECK[k]
export const tokens = (k: number, a: number) => Array.from({ length: k + 1 }, (_, i) => a ** i).reduce((x, y) => x + y, 0)
const speed = (k: number, a: number) => (tokens(k, a) * ONE) / round(k)
const X = (r: number) => (r - (RATES - 1) / 2) * 0.28, Z = (i: number) => (1.5 - i) * 0.42, TALL = 0.72, ZERO = -0.18

/** A bar above the glass is faster than plain decoding, a bar below it is slower. */
export const create = film<{ rate: number; tokens: number; speed: number }>({
  modes: ['1', '2', '4', '8'], still: '8', view: { fit: [1.8, 1.25], yaw: -0.5, pitch: 0.28 }, speed: 14, length: () => 5,
  build(kit) {
    const bars = kit.boxes(RATES * 4, 0.08), glass = kit.boxes(1, 0.01)
    const m = glass.mesh.material as unknown as { transparent: boolean; opacity: number; depthWrite: boolean }
    m.transparent = true; m.opacity = 0.28; m.depthWrite = false
    return (mode, t, { c, word, small }) => {
      const at = Math.min(RATES - 1, Math.floor(part(t, 0.2, 4.6) * RATES)), pick = Number(mode)
      KS.forEach((k, i) => {
        for (let r = 0; r < RATES; r++) {
          const s = speed(k, (r + 1) / 10), h = (s - 1) * TALL, mine = k === pick, hue = h > 0 ? c.green : c.pink
          bars.set(i * RATES + r, X(r), ZERO + h / 2, Z(i), 0.2, Math.max(0.012, Math.abs(h)), 0.26, mine ? (r <= at ? hue : mix(hue, c.bg, 0.4)) : mix(hue, c.bg, 0.74))
        }
      })
      glass.set(0, 0, ZERO, 0, RATES * 0.28 + 0.15, 0.008, 4 * 0.42 + 0.1, c.muted)
      const a = (at + 1) / 10, s = speed(pick, a)
      word('now', `${s.toFixed(2)}x`, v(X(at), ZERO + Math.max(0, (s - 1) * TALL), Z(KS.indexOf(pick))), s > 1 ? c.green : c.pink, 0, -18)
      word('one', small ? '1x' : '1x, plain', v(-RATES * 0.14, ZERO, 0.84), c.text, small ? 10 : 28, 30)
      word('x', 'guesses right: 10% to 100%', v(0.1, ZERO - 0.55, 0.84), c.text, 0, 22)
      return { rate: at + 1, tokens: Math.round(tokens(pick, a) * 100) / 100, speed: Math.round(s * 100) / 100 }
    }
  },
})
