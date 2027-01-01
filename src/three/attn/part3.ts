export type Pattern = 'full' | 'window' | 'mixed' | 'chosen'
/** The toy model of the scene: words, layers, and how many words a short view holds. */
export const T = 20, LAYERS = 6, W = 4
/** Every sixth layer of the mixed model looks at everything. It stands at the back. */
export const isGlobal = (p: Pattern, layer: number) => p === 'full' || (p === 'mixed' && layer === LAYERS - 1)
/** Which earlier words row `i` reads in one layer. The chosen words are an illustration: itself, the word before, the first word, and one far word. */
export function reads(p: Pattern, layer: number, i: number): number[] {
  if (isGlobal(p, layer) || i < W) return Array.from({ length: i + 1 }, (_, j) => j)
  if (p !== 'chosen') return Array.from({ length: W }, (_, k) => i - k)
  return [i, i - 1, 0, 1 + ((i * 7 + layer * 5) % (i - 2))]
}
export const looks = (p: Pattern, rows: number) => {
  let n = 0
  for (let l = 0; l < LAYERS; l++) for (let i = 0; i < rows; i++) n += reads(p, l, i).length
  return n
}
/** One head at 131,072 tokens, averaged over the layers: window 1,024, top-k 2,048. */
export const REAL: Record<Pattern, string> = { full: '8.6 billion', window: '134 million', mixed: '1.5 billion', chosen: '266 million' }

export const SLOTS = 8
export const STORY = ['A', 'ring', 'never', 'grows', 'because', 'each', 'new', 'word', 'takes', 'the', 'place', 'of', 'the', 'oldest', 'word', 'that', 'it', 'holds']

/** Gemma 3 27B: every sixth layer is global, the others keep the last 1,024 tokens. One token takes 2 x 16 heads x 128 numbers x 2 bytes in one layer. */
export const GEMMA = { layers: 62, window: 1024, bytes: 8192 }
export const FULL_TEXT = 131072
/** Tokens that layer `l` stores after `n` tokens. */
export const held = (all: boolean, l: number, n: number) => (all || l % 6 === 5 ? n : Math.min(n, GEMMA.window))
/** Bytes of the global rows at the back and of the other layers. */
export function shelfBytes(all: boolean, n: number) {
  let back = 0, front = 0
  for (let l = 0; l < GEMMA.layers; l++) l % 6 === 5 ? (back += held(all, l, n)) : (front += held(all, l, n))
  return { back: back * GEMMA.bytes, front: front * GEMMA.bytes }
}

/** The sparse family: 16 words, and for each word what it reads in full and what it only scores. A pair is [first word, how many words in one piece]. */
export type Family = 'strided' | 'bigbird' | 'hash' | 'blocks' | 'tokens' | 'notes'
export const FT = 16
type Piece = [number, number]
const one = (js: number[]): Piece[] => [...new Set(js)].filter((j) => j >= 0).map((j) => [j, 1])
const upTo = (n: number) => Array.from({ length: n }, (_, j) => j)
/** Illustrations: the buckets of the hash, the random links, and the choices of the model. */
const BUCKET = [0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 2, 0, 1, 3, 2, 0], RANDOM = [0, 0, 0, 0, 1, 2, 1, 4, 3, 5, 2, 7, 4, 9, 6, 3], BLOCK = [0, 0, 0, 1, 0, 2, 1, 0]
export function row(f: Family, i: number): { reads: Piece[]; scores: Piece[] } {
  const own = Math.floor(i / 4), mine = one(upTo(i % 4 + 1).map((k) => own * 4 + k))
  if (f === 'strided') return { reads: one(upTo(i + 1).filter((j) => i - j < 4 || (i - j) % 4 === 0)), scores: [] }
  if (f === 'bigbird') return { reads: one([i, i - 1, i - 2, 0, RANDOM[i]]), scores: [] }
  if (f === 'hash') return { reads: one(upTo(i + 1).filter((j) => BUCKET[j] === BUCKET[i])), scores: [] }
  if (f === 'tokens') return { reads: one(i < 4 ? upTo(i + 1) : [i, i - 1, 0, 1 + ((i * 7) % (i - 2))]), scores: one(upTo(i + 1)) }
  const done: Piece[] = upTo(own).map((b) => [b * 4, 4]), pick = own ? BLOCK[i % 8] % own : -1
  if (f === 'blocks') return { reads: own ? [...mine, ...one(upTo(4).map((k) => pick * 4 + k))] : mine, scores: done }
  const old = Math.max(0, Math.floor((i - 3) / 4))   // the notes that end before the last four words
  return { reads: [...one([i, i - 1, i - 2, i - 3]), ...(old ? [[BLOCK[i % 8] % old * 4, 4] as Piece] : [])], scores: done }
}
export function totals(f: Family, rows: number) {
  let reads = 0, scores = 0
  for (let i = 0; i < rows; i++) { const r = row(f, i); reads += r.reads.length; scores += r.scores.length }
  return { reads, scores }
}

/** Swin: a picture of 16 x 16 patches, windows of 4 x 4, and four layers. Layers 2 and 4 shift their windows by 2. */
export type Windows = 'shifted' | 'fixed'
export const SIDE = 16, WIN = 4, SWIN_LAYERS = 4
/** The window that holds patch `k` in the layer that reads plate `p`. Plate 1 is read by layer 4. */
export const windowOf = (m: Windows, p: number, k: number) => Math.floor((k + (m === 'shifted' && p % 2 ? WIN / 2 : 0)) / WIN)
/** The patches of plate `p` that reach the patch in the middle of the top plate. */
export function lit(m: Windows, p: number) {
  let lo = SIDE / 2, hi = SIDE / 2
  for (let q = 1; q <= p; q++) {
    const s = m === 'shifted' && q % 2 ? WIN / 2 : 0
    lo = Math.max(0, windowOf(m, q, lo) * WIN - s)
    hi = Math.min(SIDE - 1, windowOf(m, q, hi) * WIN - s + WIN - 1)
  }
  return (y: number, x: number) => y >= lo && y <= hi && x >= lo && x <= hi
}
export const litCount = (m: Windows, p: number) => { const on = lit(m, p); let n = 0; for (let y = 0; y < SIDE; y++) for (let x = 0; x < SIDE; x++) n += +on(y, x); return n }

/** The scout of DeepSeek Sparse Attention. A, B and C are the words of the table on the page; the other five are filled in. `m`: q · k of the two small heads, `v`: the value, `z`: the own score of the large attention. */
export const INDEX_W = [1, 0.5]
export const OLD: { name: string; m: [number, number]; v: number; z: number }[] = [
  { name: 'A', m: [2, -3], v: 1, z: Math.log(2) }, { name: 'B', m: [-1, 1], v: 10, z: Math.log(5) }, { name: 'C', m: [3, 2], v: 3, z: Math.log(3) },
  { name: 'D', m: [-2, -1], v: 6, z: -4 }, { name: 'E', m: [-1, 0.5], v: 5, z: -4 }, { name: 'F', m: [-3, -1], v: 7, z: -4 }, { name: 'G', m: [0.25, -2], v: 6, z: -4 }, { name: 'H', m: [-1, -2], v: 6, z: -4 },
]
const relu = (x: number) => Math.max(0, x)
export const softmax = (s: number[]) => { const top = Math.max(...s), e = s.map((x) => Math.exp(x - top)), all = e.reduce((a, b) => a + b, 0); return e.map((x) => x / all) }
export const indexScore = (i: number) => INDEX_W.reduce((a, w, j) => a + w * relu(OLD[i].m[j]), 0)
/** The places of the k largest numbers, in the order of the text. */
export const best = (s: number[], k: number) => s.map((x, i) => [x, i]).sort((a, b) => b[0] - a[0]).slice(0, k).map(([, i]) => i).sort((a, b) => a - b)
export const chosen = (k: number) => best(OLD.map((_, i) => indexScore(i)), k)
/** The large attention over some of the words: its own softmax, then the mix of the values. */
export function readSome(set: number[]) {
  const p = softmax(set.map((i) => OLD[i].z))
  return { shares: p, out: p.reduce((a, x, n) => a + x * OLD[set[n]].v, 0) }
}

/** Training a scout on one line: the target shares of the real attention, and the matches (q · k) it starts with. A score is ReLU(match). */
export type Lesson = 'learns' | 'dead'
export const LINE = ['The', 'old', 'cat', 'sat', 'on', 'the', 'red', 'mat'], TARGET = [0.34, 0.03, 0.15, 0.03, 0.02, 0.06, 0.12, 0.25]
export const LESSON_STEPS = 160, RATE = 0.8
const START: Record<Lesson, number[]> = { learns: [1.6, 2.5, 1.5, 2.6, 2.2, 2.3, 1.7, 1.4], dead: [-1.2, -2.1, -1.5, -2.4, -1, -1.9, -1.6, -1.3] }
/** One state of the training: scores, guess, and the push (minus the gradient) that arrives at each match. */
export function lessonAt(match: number[]) {
  const scores = match.map(relu), guess = softmax(scores)
  const push = match.map((m, i) => (m > 0 ? TARGET[i] - guess[i] : 0))   // ReLU passes the gradient (guess - target) only where the match is above 0
  const loss = -TARGET.reduce((a, p, i) => a + p * Math.log(guess[i]), 0)
  const flat = scores.every((s) => s === scores[0])
  return { match, scores, guess, push, loss, caught: flat ? null : best(scores, 3).reduce((a, i) => a + TARGET[i], 0) }
}
/** Gradient descent: every step moves each match by rate x push. */
export function lessonRun(mode: Lesson) {
  const out = [lessonAt(START[mode])]
  for (let n = 0; n < LESSON_STEPS; n++) { const now = out[n]; out.push(lessonAt(now.match.map((m, i) => m + RATE * now.push[i]))) }
  return out
}
/** The loss of a perfect copy: what is left when the guess is the target. */
export const LEAST = -TARGET.reduce((a, p) => a + p * Math.log(p), 0)

/** A quiet head that rests on the first word. The score of the first word gives it 90% beside five others with the score 0. */
export type Cut = 'window' | 'keep'
export const ROW = 12, VIEW = 6, REST = Math.log(45)
/** What the newest word `n - 1` may see: the last six words, or the first word and the last five. */
export const visible = (m: Cut, n: number) => Array.from({ length: n }, (_, j) => j).filter((j) => (m === 'window' ? n - 1 - j < VIEW : j === 0 || n - 1 - j < VIEW - 1))
export function quiet(m: Cut, n: number) {
  const see = visible(m, n), p = softmax(see.map((j) => (j ? 0 : REST))), share = Array<number>(ROW).fill(0)
  see.forEach((j, k) => { share[j] = p[k] })
  return { share, first: see[0] === 0 ? p[0] : null, rest: p.reduce((a, x, k) => a + (see[k] ? x : 0), 0) }
}
/** Measured on Qwen2.5-0.5B with 1,024 visible tokens (results/part3_qwen.json and part3_first.json). */
export const MEASURED: Record<Cut, string> = { window: '508.9', keep: '17.81' }
