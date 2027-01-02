import type { ReactNode } from 'react'
import { Key } from '../SceneBox'
import { SLOW, SPAN, STEP } from '../../three/infer/more/numbers'
import { card } from './card'

const whole = (n: number) => Math.round(n).toLocaleString('en-US')

const Batch = card({
  load: async () => (await import('../../three/infer/more/batch')).create,
  label: 'A field of 128 places. Every conversation in the batch has one column, and each step adds one token to every column. With one conversation a single tall column grows. With 128 the whole field grows, more slowly.',
  title: 'One step, many answers', ask: 'Conversations in the batch', options: [['1', '1'], ['8', '8'], ['32', '32'], ['128', '128']],
  first: { mode: '1', done: false, steps: 0 },
  rows: (s) => [
    ['One step takes', `${STEP[s.mode].toFixed(1)} ms`],
    ['Tokens for each user', s.steps],
    [<Key c="green">Tokens for all</Key>, whole(s.steps * Number(s.mode)), 'good'],
  ],
  result: (s) => (s.done ? <><b>{whole(s.steps * Number(s.mode))}</b> tokens from {s.steps} reads of the weights</> : <>Each pass of the <Key c="amber">orange bar</Key> is one step</>),
  note: <>The first {SPAN} ms of writing, played {SLOW} times slower. Step times measured on our small model. Only whole steps count.</>,
})

const Seats = card({
  load: async () => (await import('../../three/infer/more/seats')).create,
  label: 'Eight seats in a ring. The column on a seat is the part of an answer that is still to be written, so it gets shorter. In one mode the free seats stay empty until all eight are done. In the other a waiting answer takes a free seat at once.',
  title: 'Who takes the free seat?', options: [['wait', 'Wait for all'], ['refill', 'Refill each step']],
  first: { mode: 'wait', done: false, step: 0, busy: 8, waiting: 24, used: 100 },
  rows: (s) => [
    ['Step', whole(s.step)],
    ['Seats that write', `${s.busy} of 8`, s.busy < 8 && !s.done ? 'bad' : ''],
    ['Answers that wait', s.waiting],
    ['Seat time used so far', `${s.used}%`, s.mode === 'refill' ? 'good' : ''],
  ],
  result: (s) => (s.done ? <>All 32 answers after <b>{whole(s.step)}</b> steps</> : s.mode === 'wait' ? <>A pink seat is empty and waits for the others</> : <>A free seat is taken at the next step</>),
  note: 'The same 32 answers as in the picture above. A column is what is left of an answer. Reading the prompts is left out.',
})

const Roof = card({
  load: async () => (await import('../../three/infer/more/roof')).create,
  label: 'A landscape. To the right the batch grows, to the front the conversations get longer, and the height is the share of the compute that decode can use. Short conversations climb to a flat roof. Long ones stay in a low plain.',
  title: 'The roofline as a landscape', ask: 'Tokens in each conversation', options: [['128', '128'], ['4096', '4,096'], ['32768', '32,768']],
  first: { mode: '128', done: false, batch: 1, work: 1, part: 0.3 },
  rows: (s) => [
    ['Batch', whole(s.batch)],
    ['FLOPs for each byte', s.work.toFixed(1)],
    ['Compute it can use', `${s.part.toFixed(1)}%`, s.part >= 100 ? 'good' : ''],
  ],
  result: (s) => (!s.done ? <>The ball walks to bigger batches</> : s.mode === '128' ? <>Short chats reach the <b>roof</b></> : s.mode === '4096' ? <>The notes stop the climb near <b>32</b> FLOPs per byte</> : <>Long chats stay in the <b>plain</b></>),
  note: 'Llama 3.1 8B on an H100, from the formula above. The ridge is at 295 FLOPs per byte. Best cases, and memory for so many notes is not checked.',
})

const WASTE: Record<string, string[]> = {
  seats: ['Each request books 8 slots', 'B stops early, A writes on', 'A used its empty slots later. B never will'],
  gaps: ['Four slabs fill the memory', 'B and D finish and leave two gaps', 'The gap of 4 is too short', 'The gap of 6 is too short', '10 slots are free, and E still waits'],
  all: ['All three kinds at one moment: 8 of 24 slots hold a token'],
}
const Waste = card({
  load: async () => (await import('../../three/infer/more/waste')).create,
  label: 'A row of 24 memory slots. Two requests book eight slots each, and one of them leaves four empty for ever. In another mode two slabs leave gaps of four and six slots, and a bar of seven slots fits into neither.',
  title: 'Empty, but not free', options: [['seats', 'Two bookings'], ['gaps', 'Two gaps'], ['all', 'All three']],
  first: { mode: 'seats', done: false, booked: 16, held: 5, phase: 0 },
  rows: (s) => [
    ['Slots booked', `${s.booked} of 24`],
    ['Slots with a token', s.held],
    ['Free slots', 24 - s.booked],
  ],
  result: (s) => WASTE[s.mode][s.phase],
  note: 'A tall box is the notes of one token. A coloured tile without a box is booked and empty. Small examples from this page.',
})

const Lookup = card({
  load: async () => (await import('../../three/infer/more/lookup')).create,
  label: 'A pool of eight memory blocks. The query visits blocks 7, 1 and 3 in the order of the block table. The scores of their tokens line up in one row of 37, and one softmax covers them all.',
  title: 'One query, three places', options: [['paged', 'In blocks'], ['array', 'One array']],
  first: { mode: 'paged', done: false, blocks: 1, looked: 0, scored: 0 },
  rows: (s) => [
    ['Block table entries read', s.looked],
    ['Tokens with a score', `${s.scored} of 37`],
    ['Softmax', s.done ? 'one, over all' : 'waits'],
  ],
  result: (s) => (!s.done ? <>The query reads 16, 16 and then 5 tokens</> : s.mode === 'paged' ? <>Scattered blocks, <b>one</b> row of scores</> : <>The same scores, without a table</>),
  note: 'The scores are invented. The blocks come one after another here so that you can follow them. A GPU can read them at the same time.',
})

const MS: Record<string, [number, string]> = { '1': [42.6, '1.38'], '2': [53.3, '1.72'], '4': [73.3, '2.37'], '8': [113.6, '3.68'] }
const Payoff = card({
  load: async () => (await import('../../three/infer/more/payoff')).create,
  label: 'Forty bars on a sheet of glass. The glass is the speed of plain decoding. Four rows stand for one, two, four and eight guesses, and to the right more guesses are correct. Bars above the glass are faster, bars below it are slower.',
  title: 'Above the glass it pays', ask: 'Guesses in each round', options: [['1', '1'], ['2', '2'], ['4', '4'], ['8', '8']],
  first: { mode: '1', done: false, rate: 1, tokens: 1.1, speed: 0.8 },
  rows: (s) => [
    ['One round takes', `${MS[s.mode][0]} ms`],
    ['It must give', `${MS[s.mode][1]} tokens`],
    [`It gives, at ${s.rate * 10}% right`, `${s.tokens.toFixed(2)}`, s.speed > 1 ? 'good' : 'bad'],
    ['Estimated speed', `${s.speed.toFixed(2)}x`, s.speed > 1 ? 'good' : 'bad'],
  ],
  result: (s) => (s.speed > 1 ? <>Faster than plain decoding</> : <>Slower than plain decoding</>),
  note: 'From the two equations above and our measured step times. The extra time of a real loop is left out, so real speeds are a little lower.',
})

const Cow = card({
  load: async () => (await import('../../three/infer/more/cow')).create,
  label: 'Two samples point at memory blocks. First both use blocks 7 and 1. Then sample 1 wants to write, so the four tokens of block 1 are copied to block 3. In the end sample 2 writes into block 1 itself.',
  title: 'Share until someone writes', options: [['share', '1. Share'], ['copy', '2. Copy'], ['write', '3. Write']],
  first: { mode: 'share', done: false, counts: [2, 2, 0], stored: 2 },
  rows: (s) => [
    ['Tables that use block 7', s.counts[0]],
    ['Tables that use block 1', s.counts[1]],
    ['Tables that use block 3', s.counts[2]],
    ['Blocks in memory', s.stored],
  ],
  result: (s) => (s.mode === 'share' ? <>One prompt, stored <b>once</b></> : s.mode === 'copy' ? <>Sample 1 writes into its <b>own copy</b></> : <>Block 1 has one user, so <b>no copy</b> is needed</>),
  note: 'The example above: a prompt of 20 tokens, so block 7 is full and block 1 holds 4. Orange marks a block with two users.',
})

const Rails = card({
  load: async () => (await import('../../three/infer/more/rails')).create,
  label: 'A saved prompt of eight tokens behind, and a new one in front. A gate moves along both while the tokens agree. Then it steps back to the end of the last full block. The tokens before the gate are reused, and the others are computed.',
  title: 'The gate steps back', options: [['one', 'Pages of 1'], ['four', 'Blocks of 4'], ['same', 'All saved']],
  first: { mode: 'one', done: false, seen: 0, reused: 0, phase: 0 },
  rows: (s) => [
    ['Tokens that match', s.seen],
    [<Key c="green">Reused</Key>, s.phase === 2 ? s.reused : '...', 'good'],
    [<Key c="amber">Computed</Key>, s.phase === 2 ? 8 - s.reused : '...'],
  ],
  result: (s) => (s.phase < 2 ? <>The gate looks for the first difference</> : s.mode === 'one' ? <>Nothing is lost</> : s.mode === 'four' ? <>Tokens 14 and 15 are computed <b>again</b></> : <>The last token must run, and it takes its <b>whole block</b> along</>),
  note: 'The two small requests of this page. The third button sends the saved prompt once more, with blocks of 4.',
})

/** Scenes of the pages from Parts 1 to 5. Key: the name in {{SCENE:key|caption}}. */
export const SCENES: Record<string, () => ReactNode> = { batch: Batch, seats: Seats, roof: Roof, waste: Waste, lookup: Lookup, payoff: Payoff, cow: Cow, rails: Rails }
