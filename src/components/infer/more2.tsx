import type { ReactNode } from 'react'
import { Key } from '../SceneBox'
import { card } from './card'

const whole = (n: number) => Math.round(n).toLocaleString('en-US')

const Balance = card({
  load: async () => (await import('../../three/infer/more/balance')).create,
  label: 'A beam with a scale from 0 to 8. Two drums stand on it at the values 2 and 6. With query 0 both are equal and the beam rests at 4. With query ln 3 the drum at 6 is three times heavier, and the beam rests at 5.',
  title: 'Same notes, new question', options: [['zero', 'Query 0'], ['ln3', 'Query ln 3']],
  first: { mode: 'zero', done: false, w: [0.5, 0.5], out: 0, phase: 0 },
  rows: (s) => [
    ['Saved values', '2 and 6'],
    [<Key c="blue">Weight of the 2</Key>, s.w[0].toFixed(2)],
    ['Weight of the 6', s.w[1].toFixed(2)],
    ['Output', s.phase === 2 ? s.out.toFixed(0) : '...', 'good'],
  ],
  result: (s) => (s.phase < 2 ? <>The query sets how heavy each value is</> : <>The beam rests at <b>{s.out.toFixed(0)}</b></>),
  note: 'The worked example above. The drums never move, because the keys and values are saved. Only their weights change.',
})

const Order = card({
  load: async () => (await import('../../three/infer/more/order')).create,
  label: 'Thirty-two questions in a row, coloured by handbook section. A bar shows how many tokens each one has to compute. In arrival order all bars are tall. With the longest saved prefix first only four are tall.',
  title: 'The order decides what is read', options: [['arrival', 'Arrival order'], ['saved', 'Saved first']],
  first: { mode: 'arrival', done: false, count: 0, tokens: 0, ms: 0, reads: 0 },
  rows: (s) => [
    ['Questions done', `${s.count} of 32`],
    ['A section was read', `${s.reads} times`, s.done ? (s.mode === 'saved' ? 'good' : 'bad') : ''],
    ['Tokens computed', whole(s.tokens)],
    ['Time', `${whole(s.ms)} ms`],
  ],
  result: (s) => (!s.done ? <>A short bar found its section on the shelf</> : s.mode === 'arrival' ? <>Each section is gone before it is needed again</> : <>Each section is read <b>once</b></>),
  note: 'The simulation of this page, played 3 times slower. The height of a bar is the number of tokens that the question computes.',
})

const LINE: Record<string, [number, string]> = { '50': [1, '200 ms'], '90': [9, '1 s'], '99': [99, '10 s'] }
const Queue = card({
  load: async () => (await import('../../three/infer/more/queue')).create,
  label: 'One server in the middle and a line that winds around it. At 50 percent load the line is often empty. At 90 percent about nine requests are inside. At 99 percent about a hundred wind around the server.',
  title: 'The line around the server', ask: 'How busy the server is', options: [['50', '50%'], ['90', '90%'], ['99', '99%']],
  first: { mode: '50', done: false, inside: 1, served: 0 },
  rows: (s) => [
    ['Inside now', s.inside],
    ['Inside, long-run average', LINE[s.mode][0]],
    ['Average time in the system', LINE[s.mode][1]],
    ['Served in this clip', s.served],
  ],
  result: (s) => (s.mode === '50' ? <>A free moment comes often</> : s.mode === '90' ? <>The line comes and goes in <b>waves</b></> : <>A line this long needs minutes to clear</>),
  note: 'Random arrivals and random jobs of 100 ms on average, played 1.5 times slower. Each clip starts at the long-run average of the formula. The server is the blue disc.',
})

const Retry = card({
  load: async () => (await import('../../three/infer/more/retry')).create,
  label: 'Requests move from the users over an arc to the server. The ones that time out return below and are sent again. The load on the server grows by one layer for each round of retries.',
  title: 'The load feeds itself', ask: 'Attempts that time out', options: [['0', 'None'], ['50', 'Half'], ['100', 'All']],
  first: { mode: '0', done: false, traffic: 13, round: 1 },
  rows: (s) => [
    ['New requests', '13 per second'],
    ['Rounds of retries so far', s.mode === '0' ? 'none' : s.round - 1],
    ['The server receives', `${s.traffic} per second`, s.mode === '0' ? 'good' : 'bad'],
  ],
  result: (s) => (s.mode === '0' ? <>Nobody has to ask twice</> : s.round < 4 ? <>The next round comes on top</> : <><b>{(s.traffic / 13).toFixed(s.mode === '50' ? 1 : 0)} times</b> the normal traffic</>),
  note: 'The formula above with up to 3 retries. Real chances change from attempt to attempt. The balls are a sample, not every request.',
})

const SCALE: Record<string, string> = { one: 'one for all four', pairs: 'one for each pair', eight: 'one for all four' }
const Ruler = card({
  load: async () => (await import('../../three/infer/more/ruler')).create,
  label: 'Four weights stand above four rulers. Each one falls to the nearest mark. With 4 bits and one scale two of them fall to zero. With a scale for each pair one of these survives. With 8 bits the marks are so close that all four stay.',
  title: 'Fall to the nearest mark', options: [['one', '4 bits'], ['pairs', '4 bits, pairs'], ['eight', '8 bits']],
  first: { mode: 'one', done: false, got: ['0.129', '0', '0', '0.900'], lost: 2 },
  rows: (s) => [
    ['Scale', SCALE[s.mode], 'opt-words'],
    ['0.12 and −0.03', `${s.got[0]}, ${s.got[1]}`],
    ['0.05 and 0.90', `${s.got[2]}, ${s.got[3]}`],
    ['Weights lost', s.lost, s.lost ? 'bad' : 'good'],
  ],
  result: (s) => (s.lost === 2 ? <>The 0.90 sets the marks for everybody</> : s.lost ? <>The −0.03 survives, and the 0.05 does not</> : <>127 marks on each side, and nothing is lost</>),
  note: 'The row of the worked example. The 8-bit values use the same rule with 127 in place of 7. The left end of each ruler is cut off.',
})

const Adapters = card({
  load: async () => (await import('../../three/infer/more/adapters')).create,
  label: 'Thirty-two requests stand on one shared base model. Above them hang 32 thin sheets, one adapter for each. In the loop the sheets come down one at a time. Gathered, they all come down together.',
  title: 'One sheet for each request', options: [['loop', 'A loop'], ['gathered', 'Gathered']],
  first: { mode: 'loop', done: false, jobs: 0, served: 0 },
  rows: (s) => [
    ['Requests done', `${s.served} of 32`],
    ['Small jobs in this layer', s.jobs],
    ['Jobs in one step, 168 layers', s.mode === 'loop' ? '10,752' : '336', s.mode === 'loop' ? 'bad' : 'good'],
  ],
  result: (s) => (!s.done ? <>The base product is shared in both cases</> : s.mode === 'loop' ? <>The whole step took <b>3,425.8 ms</b></> : <>The whole step took <b>52.7 ms</b></>),
  note: 'Step times measured on our small model with 32 different adapters. The speed of the picture is not to scale.',
})

const LIMIT: Record<string, ReactNode> = {
  memory: <>118 GB of notes, and 53.5 GB of room on each</>, prefill: <>1.44 seconds of reading in every second</>,
  queue: <>100 requests per second, and one GPU keeps up with 30</>, plan: <>5 GPUs at no more than 70%, and <b>one spare</b></>,
}
const Fleet = card({
  load: async () => (await import('../../three/infer/more/fleet')).create,
  label: 'Six places for GPUs, drawn as glass tanks. The notes in memory fill 2.2 tanks, the reading of prompts 1.44, and the traffic 3.33. The plan spreads the traffic over five tanks and leaves a sixth one empty as a spare.',
  title: 'The largest need decides', options: [['memory', 'Memory'], ['prefill', 'Reading'], ['queue', 'Traffic'], ['plan', 'The plan']],
  first: { mode: 'memory', done: false, gpus: 3, need: 2.2 },
  rows: (s) => [
    ['Work, counted in GPUs', s.need.toFixed(2)],
    ['GPUs to buy', s.gpus, s.mode === 'plan' ? 'good' : ''],
  ],
  result: (s) => LIMIT[s.mode],
  note: 'The example of this page: Llama 3.1 8B in BF16 on H100s, with assumed traffic. A full tank is a GPU with no room left.',
})

const Router = card({
  load: async () => (await import('../../three/infer/more/router')).create,
  label: 'A router above four copies of a model. Requests fly to a copy and wait there. Six in ten are orange and begin with the same text. Sent to the least busy copy they often find nothing saved. Tied to one copy they build a long line. The mixed rule avoids both.',
  title: 'Warm copy or short line?', options: [['busy', 'Least busy'], ['tied', 'Tied'], ['mixed', 'Mixed']],
  first: { mode: 'busy', done: false, sent: 0, warm: 0, longest: 0 },
  rows: (s) => [
    ['Requests sent', `${s.sent} of 60`],
    ['Found a warm copy', `${s.warm}%`],
    ['Longest line so far', s.longest, s.longest > 12 ? 'bad' : ''],
  ],
  result: (s) => (s.mode === 'busy' ? <>It looks only at the lines</> : s.mode === 'tied' ? <>One beginning, one copy, whatever its line</> : <>Warm first, until the lines differ by more than 3</>),
  note: <>A small model made for this picture, not the simulation below. <Key c="amber">Orange</Key> requests share one beginning, and grey ones have 11 others.</>,
})

/** Scenes of the pages from Parts 5 and 6. Key: the name in {{SCENE:key|caption}}. */
export const SCENES: Record<string, () => ReactNode> = { balance: Balance, order: Order, queue: Queue, retry: Retry, ruler: Ruler, adapters: Adapters, fleet: Fleet, router: Router }
