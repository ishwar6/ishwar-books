import { stepper, waits } from './v4kit'

/** 32 tokens, 8 cards, a window of 4. The scores are invented. */
export const SCORES = [0.3, 0, 1, 0.2, 0.45, 0, 0.8, 0.35], PICKS = [2, 6]
const N = 32, G = 4, CARDS = N / G, DX = 0.076, BACK = -0.72, MID = 0, FRONT = 0.78, LOW = -0.3
const X = (i: number) => (i - (N - 1) / 2) * DX, CX = (k: number) => (X(k * G) + X(k * G + G - 1)) / 2
/** Each card is made from its own 4 tokens and the 4 before: one copy for each. */
const COPIES = Array.from({ length: CARDS }, (_, k) => Array.from({ length: k ? 2 * G : G }, (_, j) => ({ k, from: (k ? k - 1 : 0) * G + j }))).flat()

/** Press, score, read: three pictures of one CSA layer. */
export const createPressScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.2, pitch: 0.62, pitchRange: [0.1, 1.4], fit: [1.36, 1.1] },
  cells: [[N, 0.12], [CARDS, 0.1], [COPIES.length, 0.12], [CARDS, 0.1], [7, 0.12], [1, 0.5]],
  names: ['is-focus', 'is-focus', 'is-focus', 'is-focus'],
  modes: { press: waits(CARDS * 2, 0.36), score: [], read: [1.1] },
  first: 'press',
  tour: 2.4,
  place({ c, cells, mode, step, dim, name }) {
    const press = mode === 'press', read = mode === 'read', now = press ? Math.floor(step / 2) : CARDS, flying = press && step % 2 === 1
    const made = press ? now + (flying ? 1 : 0) : CARDS
    for (let i = 0; i < N; i++) {
      const block = Math.floor(i / G), own = press && block === now, before = press && block === now - 1, window = read && i >= N - G
      cells[0].set(i, X(i), LOW + (own || before ? 0.05 : 0), BACK, 0.056, 0.056, 0.056, own ? c.amber : before ? c.violet : window ? c.blue : press && block > now ? c.text : dim(c.text, 0.5))
    }
    COPIES.forEach(({ k, from }, i) => {
      const own = Math.floor(from / G) === k, hue = own ? c.amber : c.violet
      if (!press || k !== now) cells[2].hide(i)
      else if (!flying) cells[2].set(i, X(from), LOW + 0.05, BACK, 0.05, 0.05, 0.05, hue)
      else cells[2].set(i, CX(k), LOW + 0.03, MID, 0.03, 0.03, 0.03, hue)
    })
    for (let k = 0; k < CARDS; k++) {
      const hit = PICKS.includes(k)
      if (k < made) cells[1].set(k, CX(k), LOW, MID, 0.25, 0.05, 0.2, read && !hit ? dim(c.amber, 0.72) : c.amber); else cells[1].hide(k)
      if (mode === 'score') cells[3].set(k, CX(k), LOW + 0.03 + Math.max(0.006, SCORES[k] * 0.3), MID, 0.09, Math.max(0.012, SCORES[k] * 0.6), 0.09, hit ? c.pink : c.muted); else cells[3].hide(k)
    }
    // the pile: two cards and the four newest tokens, in front of the token that asks
    for (let j = 0; j < 6; j++) {
      const card = j < 2, from = card ? [CX(PICKS[j]), MID] : [X(N - G + j - 2), BACK], to = card ? [-0.74 + j * 0.32, FRONT] : [-0.08 + (j - 2) * 0.085, FRONT]
      if (!read) { cells[4].hide(j); continue }
      const [x, z] = step ? to : from, s = card ? 0.25 : 0.06
      cells[4].set(j, x, LOW + 0.03, z, s, 0.055, card ? 0.2 : 0.06, card ? c.amber : c.blue)
    }
    if (read) cells[5].set(0, 0.5, LOW + 0.05, FRONT, 0.13, 0.13, 0.13, c.pink); else cells[5].hide(0)
    name(0, read ? 'newest tokens, in full' : '32 tokens', read ? c.blue : c.text, read ? 0.72 : 0, LOW, BACK, 0, -26)
    if (made && !(press && made < CARDS)) name(1, mode === 'score' ? 'one score for each card' : read ? 'the best 2 cards' : '8 cards', mode === 'score' ? c.pink : c.amber, read ? -0.62 : 0, LOW, MID, 0, read ? -24 : 34)
    if (read && step) { name(2, 'the token that asks', c.pink, 0.5, LOW, FRONT, -26, 28); name(3, 'the pile', c.text, -0.74, LOW, FRONT, 0, 34) }
  },
}))
