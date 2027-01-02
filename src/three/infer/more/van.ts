import { film, mix, part, v } from './film'

/** One message over NVLink: 5 microseconds before any byte moves (assumed), then 450 GB/s. */
export const FIXED = 5, LINK = 450e3   // bytes in one microsecond
export const SIZES: Record<string, { bytes: number; crates: number; name: string }> = { small: { bytes: 16384, crates: 1, name: '16 KiB' }, even: { bytes: 2.25e6, crates: 9, name: '2.25 MB' }, big: { bytes: 9e6, crates: 36, name: '9 MB' } }
export const data = (m: string) => SIZES[m].bytes / LINK
const PACE = 4, FAR = 1.15, ROAD = -0.5, BAR = 0.62, UNIT = 2.9 / 25   // microseconds in one second; world units for one microsecond

export const create = film<{ us: number; phase: number }>({
  modes: ['small', 'even', 'big'], still: 'even', view: { fit: [1.85, 1.3], yaw: -0.3, pitch: 0.38 }, speed: 16, rest: 3,
  length: (m) => (FIXED + data(m)) / PACE,
  build(kit) {
    const gpu = kit.boxes(2, 0.05), road = kit.boxes(1, 0.02), crate = kit.boxes(36, 0.1), cart = kit.boxes(1, 0.05, true), clock = kit.boxes(3, 0.05, true)
    return (mode, t, { c, word, small }) => {
      const { crates, name } = SIZES[mode], us = t * PACE, drive = part(us, 0, FIXED), out = part(us, FIXED, FIXED + data(mode)), s = mode === 'small' ? 0.05 : 0.13
      const x = -FAR + 0.5 + drive * (2 * FAR - 1)
      gpu.set(0, -FAR, ROAD + 0.1, 0, 0.5, 0.3, 0.9, mix(c.blue, c.bg, 0.2))
      gpu.set(1, FAR, ROAD + 0.1, 0, 0.5, 0.3, 0.9, mix(c.violet, c.bg, 0.2))
      road.set(0, 0, ROAD - 0.06, 0, 2 * FAR, 0.03, 0.62, mix(c.muted, c.bg, 0.7))
      cart.set(0, x, ROAD + 0.03, 0, 0.54, 0.07, 0.56, c.amber)
      for (let i = 0; i < 36; i++) {
        if (i >= crates) { crate.hide(i); continue }
        const gone = i < Math.round(out * crates), a = ((i % 3) - 1) * 0.15, b = ((Math.floor(i / 3) % 3) - 1) * 0.15, h = Math.floor(i / 9) * 0.15 + s / 2
        if (gone) crate.set(i, FAR + a, ROAD + 0.26 + h, b, s, s, s, c.blue); else crate.set(i, x + (crates > 1 ? a : 0), ROAD + 0.08 + h, crates > 1 ? b : 0, s, s, s, c.blue)
      }
      const left = -1.45, wait = Math.min(us, FIXED) * UNIT, move = out * data(mode) * UNIT
      clock.set(0, left + 1.45, BAR - 0.05, 0, 2.94, 0.015, 0.16, mix(c.muted, c.bg, 0.5))
      if (wait > 0.003) clock.set(1, left + wait / 2, BAR + 0.02, 0, wait, 0.12, 0.12, c.amber); else clock.hide(1)
      if (move > 0.0005) clock.set(2, left + FIXED * UNIT + Math.max(0.012, move) / 2, BAR + 0.02, 0, Math.max(0.012, move), 0.12, 0.12, c.blue); else clock.hide(2)
      word('f', '5 µs', v(left + 2.5 * UNIT, BAR, 0), c.amber, 0, -26)
      if (out > 0) { const d = data(mode); word('d', `${d < 1 ? d.toFixed(2) : d.toFixed(0)} µs`, v(left + (FIXED + Math.max(mode === 'small' ? 4.4 : 2.5, d / 2)) * UNIT, BAR, 0), c.blue, 0, -26) }
      word('a', small ? 'sender' : 'GPU that sends', v(-FAR, ROAD, 0.45), c.blue, 0, 24)
      word('b', small ? 'receiver' : 'GPU that receives', v(FAR, ROAD, 0.45), c.violet, 0, 24)
      word('m', name, v(x, ROAD + 0.1 + (crates > 1 ? Math.ceil(crates / 9) * 0.15 : 0.05), 0), c.text, 0, -18)
      return { us: Math.round(us * 100) / 100, phase: out >= 1 ? 2 : drive >= 1 ? 1 : 0 }
    }
  },
})
