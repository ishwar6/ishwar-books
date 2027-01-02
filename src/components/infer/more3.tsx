import type { ReactNode } from 'react'
import { Key } from '../SceneBox'
import { card } from './card'

const whole = (n: number) => Math.round(n).toLocaleString('en-US')

const DATA: Record<string, [string, string]> = { small: ['0.036 µs', '99%'], even: ['5 µs', '50%'], big: ['20 µs', '20%'] }
const Van = card({
  load: async () => (await import('../../three/infer/more/van')).create,
  label: 'A cart drives from one GPU to another and then unloads its crates. A bar above shows the time. For 16 KiB almost the whole bar is the drive. For 2.25 MB the drive and the unloading take equally long. For 9 MB the unloading takes most of it.',
  title: 'First the drive, then the load', ask: 'Size of the message', options: [['small', '16 KiB'], ['even', '2.25 MB'], ['big', '9 MB']],
  first: { mode: 'small', done: false, us: 0, phase: 0 },
  rows: (s) => [
    [<Key c="amber">Fixed cost</Key>, '5 µs'],
    [<Key c="blue">Moving the bytes</Key>, DATA[s.mode][0]],
    ['Time so far', `${s.us.toFixed(2)} µs`],
    ['Share of the fixed cost', DATA[s.mode][1], s.mode === 'small' ? 'bad' : ''],
  ],
  result: (s) => (s.phase < 1 ? <>No byte has moved yet</> : s.phase < 2 ? <>Now the bytes move</> : s.mode === 'small' ? <>Almost all of it was <b>waiting</b></> : s.mode === 'even' ? <>Half waiting, half moving</> : <>The fixed cost hardly matters now</>),
  note: 'The formula above for NVLink at 450 GB/s. The 5 µs are assumed. One microsecond lasts a quarter of a second here. A large crate is 0.25 MB.',
})

const STAGES = ['The hidden numbers, before the function', 'ReLU turns every negative number into 0', 'Times 2 and 5, added inside each GPU']
const Cut = card({
  load: async () => (await import('../../three/infer/more/cut')).create,
  label: 'Numbers drawn as bars, up for positive and down for negative. One GPU gets 6. Two GPUs with one whole hidden unit each also get 6 together. Two GPUs with a part of each unit get 10, because ReLU removed the negative parts too early.',
  title: 'Where the cut is safe', options: [['alone', 'One GPU'], ['good', 'Whole units'], ['bad', 'Split units']],
  first: { mode: 'alone', done: false, stage: 0, out: [], sum: -1 },
  rows: (s) => [
    ['GPU 0 gives', s.out.length ? s.out[0] : '...'],
    ['GPU 1 gives', s.mode === 'alone' ? 'not used' : s.out.length ? s.out[1] : '...'],
    ['Output', s.sum < 0 ? '...' : s.sum, s.sum === 10 ? 'bad' : 'good'],
  ],
  result: (s) => (s.stage < 3 ? STAGES[s.stage] : s.mode === 'bad' ? <>10 is wrong: the −2 was lost before the sum</> : s.mode === 'good' ? <>One sum at the end gives the same <b>6</b></> : <>The right answer is <b>6</b></>),
  note: 'The example above, with two hidden units. Pink bars are negative numbers, and a wrong result.',
})

const Experts = card({
  load: async () => (await import('../../three/infer/more/experts')).create,
  label: 'Twelve tokens walk to the experts on four GPUs and stand in line. With one copy of the popular expert the lines are 8, 1, 2 and 1. With a second copy on GPU 4 they are 4, 1, 2 and 5, and the layer ends sooner.',
  title: 'The longest line sets the time', options: [['one', 'One copy'], ['two', 'Two copies']],
  first: { mode: 'one', done: false, turn: 0, idle: 0 },
  rows: (s) => [
    ['Longest line at the start', s.mode === 'one' ? 8 : 5],
    ['Turns so far', s.turn],
    ['GPUs that only wait', s.idle, s.idle ? 'bad' : ''],
    ['Useful time, at best', s.mode === 'one' ? '37.5%' : '60%', s.mode === 'one' ? '' : 'good'],
  ],
  result: (s) => (!s.done ? <><Key c="amber">Orange</Key> tokens all want the same expert</> : s.mode === 'one' ? <>The layer took <b>8</b> turns</> : <>The layer took <b>5</b> turns</>),
  note: 'A small example with 12 tokens. Every token costs one turn. Real layers have many more experts and tokens.',
})

const Handoff = card({
  load: async () => (await import('../../three/infer/more/handoff')).create,
  label: 'Two towers with 80 thin slices, one for each layer. The left group of GPUs reads the prompt from the first layer to the last. In one mode the slices fly to the right tower after the last layer. In the other each slice leaves as soon as it is ready.',
  title: 'Send it while you read', options: [['end', 'At the end'], ['layers', 'Layer by layer']],
  first: { mode: 'end', done: false, read: 0, arrived: 0, ms: 0 },
  rows: (s) => [
    ['Time', `${s.ms} ms`],
    [<Key c="blue">Layers read</Key>, `${s.read} of 80`],
    ['Layers that arrived', `${s.arrived} of 80`],
    ['Extra wait for the user', s.mode === 'end' ? '54 ms' : '0.67 ms', s.mode === 'end' ? 'bad' : 'good'],
  ],
  result: (s) => (s.done ? (s.mode === 'end' ? <>The whole trip came after the reading</> : <>79 of 80 trips were hidden behind the reading</>) : s.read < 80 ? <>The prompt is being read</> : <>The prompt is read, and the user waits</>),
  note: 'The example above: Llama 3.1 70B, 8,192 tokens, one 400 Gb/s card, ideal timing. Played 17 times slower. Each flight is drawn longer than it is.',
})

const GAP: Record<string, [string, string]> = { whole: ['79.2 ms', 'One long stop, then the normal speed'], '512': ['19.3 ms', 'Arithmetic is the longer bar, so each step grows'], '256': ['11.4 ms', 'The slice fits behind the reading, so it costs the others nothing'], split: ['11.4 ms', 'No prompt here, and the cores are mostly idle'] }
const Overlap = card({
  load: async () => (await import('../../three/infer/more/overlap')).create,
  label: 'A tape of 92 milliseconds. Each step has a blue bar for reading memory and an orange bar for arithmetic, side by side, and the longer one sets its length. A whole prompt makes one very long step. Slices of 256 tokens hide behind the blue bar.',
  title: 'The longer bar sets the step', ask: 'How a prompt of 2,000 tokens is read', options: [['whole', 'Whole'], ['512', '512'], ['256', '256'], ['split', 'Elsewhere']],
  first: { mode: 'whole', done: false, tokens: 0, ms: 0 },
  rows: (s) => [
    ['Time', `${s.ms} ms`],
    [<Key c="green">New words for a reader</Key>, s.tokens],
    ['Longest gap between words', GAP[s.mode][0], s.mode === 'whole' ? 'bad' : ''],
  ],
  result: (s) => GAP[s.mode][1],
  note: 'The cost model above, where both kinds of work overlap perfectly: 32 answers of 2,000 tokens, Llama 3.1 8B on an H100. Without that overlap, slices of 256 would cost time too.',
})

const Places = card({
  load: async () => (await import('../../three/infer/more/places')).create,
  label: 'A tape of 24 seconds with one row for each place in the server. With 8 places each row holds seven answers, drawn as high green walls. With 128 places each row holds one answer, and the walls are low.',
  title: 'Few fast rows, many slow ones', ask: 'Requests in flight', options: [['8', '8'], ['128', '128']],
  first: { mode: '8', done: false, seconds: 0, finished: 0, written: 0 },
  rows: (s) => [
    ['One request holds its place', s.mode === '8' ? '3.32 s' : '24.35 s'],
    [<Key c="amber">Wait for the first token</Key>, s.mode === '8' ? '0.6 s' : '3.1 s'],
    ['Answers finished', s.finished],
    [<Key c="green">Tokens written</Key>, whole(s.written), 'good'],
  ],
  result: (s) => (!s.done ? <>After <b>{s.seconds}</b> seconds</> : s.mode === '8' ? <>About <b>308</b> tokens per second in all</> : <>16 times more places, about <b>673</b> tokens per second</>),
  note: 'Drawn from the average times of our two runs. The green volume is the number of tokens. All places start together here, which a real run does not do.',
})

const Jump = card({
  load: async () => (await import('../../three/infer/more/jump')).create,
  label: 'A winding stair with 22 stones, one for each token of a JSON answer. Orange stones are forced by the format, blue ones are chosen by the model. In one mode a ball steps on every stone. In the other it leaps over each run of orange stones.',
  title: 'Leap over what is forced', options: [['one', 'Token by token'], ['jump', 'Jump-forward']],
  first: { mode: 'one', done: false, step: 0, written: '' },
  rows: (s) => [
    [s.mode === 'one' ? 'Steps' : 'Groups', `${s.step} of ${s.mode === 'one' ? 22 : 11}`, s.mode === 'jump' ? 'good' : ''],
    [<Key c="amber">Forced tokens</Key>, '15, in 4 runs'],
    [<Key c="blue">Chosen tokens</Key>, 7],
  ],
  result: (s) => <span style={{ display: 'block', minHeight: '3em', overflowWrap: 'anywhere' }}>{s.written || <>&nbsp;</>}</span>,
  note: 'The answer and the tokens of this page. A group is not always one exact call of the model in a real engine.',
})

/** Scenes of the pages from Parts 5, 7 and 8. Key: the name in {{SCENE:key|caption}}. */
export const SCENES: Record<string, () => ReactNode> = { van: Van, cut: Cut, experts: Experts, handoff: Handoff, overlap: Overlap, places: Places, jump: Jump }
