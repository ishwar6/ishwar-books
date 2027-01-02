import { film, mix, part, v } from './film'

const SLOTS = 24, P = 0.142, TALL = 0.34, FLOOR = -0.3
const X = (slot: number) => (slot - (SLOTS - 1) / 2) * P
/** Three rows of 24 slots, as in code/writings/llm-inference/p2_kv_numbers.py, section 5. */
const MIXED = 'PPPWWRRI___PPWRIIII_____'

export const create = film<{ booked: number; held: number; phase: number }>({
  modes: ['seats', 'gaps', 'all'], still: 'gaps', view: { fit: [1.95, 1.0], yaw: -0.24, pitch: 0.5 }, speed: 11,
  length: (m) => (m === 'seats' ? 6 : m === 'gaps' ? 7 : 2),
  build(kit) {
    const floor = kit.boxes(SLOTS, 0.08), token = kit.boxes(SLOTS, 0.1), slab = kit.boxes(1, 0.03)
    return (mode, t, { c, word, small }) => {
      const empty = mix(c.muted, c.bg, 0.72)
      let booked = 0, held = 0, phase = 0
      const slot = (i: number, tray: typeof empty | null, full: typeof empty | null) => {
        floor.set(i, X(i), FLOOR, 0, P * 0.9, 0.05, 0.5, tray ?? empty)
        if (tray) booked++
        if (full) { held++; token.set(i, X(i), FLOOR + 0.03 + TALL / 2, 0, P * 0.72, TALL, 0.36, full) } else token.hide(i)
      }
      slab.hide(0)
      if (mode === 'seats') {
        // two requests book 8 slots each. A needs all of them, B stops after 4
        const a = 3 + Math.floor(part(t, 0.8, 4.3) * 5 + 1e-6), b = 2 + Math.floor(part(t, 0.8, 2.2) * 2 + 1e-6), over = t >= 4.6
        for (let i = 0; i < SLOTS; i++) {
          const inA = i >= 2 && i < 10, inB = i >= 14 && i < 22, k = inA ? i - 2 : i - 14
          if (inA) slot(i, mix(c.blue, c.bg, 0.55), k < a ? c.blue : null)
          else if (inB) slot(i, over && k >= 4 ? c.pink : mix(c.green, c.bg, 0.55), k < b ? c.green : null)
          else slot(i, null, null)
        }
        phase = over ? 2 : b >= 4 ? 1 : 0
        word('a', over ? 'A: all used' : 'request A', v(X(5.5), FLOOR, 0.25), c.blue, 0, 28)
        word('b', over ? 'B: 4 never used' : b >= 4 ? 'B has finished' : 'request B', v(X(17.5), FLOOR, 0.25), over ? c.pink : c.green, 0, 28)
      } else if (mode === 'gaps') {
        const gone = t > 1.2, owner = 'AAAAAAAABBBBCCCCCCDDDDDD', hue: Record<string, typeof empty> = { A: c.blue, B: c.green, C: c.violet, D: c.green }
        for (let i = 0; i < SLOTS; i++) {
          const who = owner[i], free = gone && (who === 'B' || who === 'D')
          slot(i, free ? null : mix(hue[who], c.bg, 0.55), free ? null : hue[who])
        }
        // request E is one piece of 7 slots. It tries the gap of 4, then the gap of 6
        if (t > 1.8) {
          const first = t < 3.9, dip = first ? part(t, 2.5, 3) - part(t, 3.2, 3.7) : part(t, 4.6, 5.1) - part(t, 5.3, 5.8), home = t > 5.9
          slab.set(0, home ? 0 : first ? X(9.5) : X(20), FLOOR + 1.0 - dip * 0.5, 0, 7 * P - 0.02, 0.14, 0.4, dip > 0.6 ? c.pink : c.amber)
          word('e', home ? 'E must wait' : small ? 'E: 7 slots' : 'E needs 7 in one piece', v(home ? 0 : first ? X(9.5) : X(19), FLOOR + 1.1 - dip * 0.5, 0), c.amber, 0, -22)
          phase = home ? 4 : first ? 2 : 3
        } else phase = gone ? 1 : 0
        if (gone) { word('g1', 'free: 4', v(X(9.5), FLOOR, 0.25), c.text, 0, 28); word('g2', 'free: 6', v(X(20.5), FLOOR, 0.25), c.text, 0, 28) }
      } else {
        for (let i = 0; i < SLOTS; i++) {
          const k = MIXED[i], show = t > 0.05 * i
          slot(i, !show || k === '_' ? null : k === 'R' ? c.amber : k === 'I' ? c.pink : mix(c.blue, c.bg, 0.5), show && (k === 'P' || k === 'W') ? c.blue : null)
        }
        word('t', 'tokens', v(X(2), FLOOR + TALL, 0), c.blue, 0, -24)
        word('r', 'used later', v(X(5.5), FLOOR, 0.25), c.amber, 0, 28)
        word('i', 'never used', v(X(16.5), FLOOR, 0.25), c.pink, 0, 28)
        word('f', 'gap', v(X(9.5), FLOOR, 0.25), c.text, 0, 46)
        word('f2', 'gap', v(X(21), FLOOR, 0.25), c.text, 0, 28)
      }
      return { booked, held, phase }
    }
  },
})
