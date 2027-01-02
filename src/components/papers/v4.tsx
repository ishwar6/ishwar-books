import type { ReactNode } from 'react'
import type { StepStatus } from '../../three/papers/v4kit'
import { BALANCE, BILL, columnSums, entries, farWays, GROW, GROW_BY, isFast, kindOf, loads, MODELS, picksOf, rowSums, sees, STARTS, stops, strengths, TEXTS, tokenAt, WAVES, WAYS, WINS } from '../../three/papers/v4data'
import { Modes, Scene, type Create } from '../SceneBox'

const n = (x: number) => x.toLocaleString('en-US')
type Row = [string, ReactNode, string?]
interface Panel { title: string; rows: Row[]; say: ReactNode; note: ReactNode }

/** One scene with its buttons, a small table, one sentence that changes, and a note. */
function Steps({ load, label, pick, options, first, panel }: { load: () => Promise<Create<StepStatus>>; label: string; pick: string; options: [string, string][]; first: string; panel: (s: StepStatus) => Panel }) {
  return (
    <Scene<StepStatus> load={load} label={label}>
      {(now, act, ready) => {
        const s = now ?? { mode: first, step: 0, done: false }, p = panel(s)
        return (
          <>
            <h4>{p.title}</h4>
            <Modes label={pick} options={options} on={s.mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table><tbody>{p.rows.map(([a, b, k]) => <tr key={a}><th>{a}</th><td className={k}>{b}</td></tr>)}</tbody></table>
            <p className="opt-result" style={{ minHeight: 46 }}>{p.say || <>&nbsp;</>}</p>
            <p className="opt-note">{p.note}</p>
          </>
        )
      }}
    </Scene>
  )
}

function Grow() {
  return <Steps load={async () => (await import('../../three/papers/v4_growScene')).createGrowScene} first="t1024" pick="Length of the text" options={[['t128', '128'], ['t512', '512'], ['t1024', '1,024 tokens']]}
    label="Three coils that grow while a text gets longer. One box is one stored entry in one layer. The first coil has a box for every token and grows tall. The CSA coil has a blue part of 128 recent tokens and one card for every 4 tokens. The HCA coil has the same blue part and only one card for every 128 tokens, so it hardly grows."
    panel={({ mode, step, done }) => {
      const e = entries(step * GROW_BY)
      return {
        title: 'One layer, one text',
        rows: [['Tokens so far', `${n(e.all)} of ${n(GROW[mode])}`], ['Every token kept', n(e.all), 'bad'], ['CSA: cards + recent', `${n(e.csa)} + ${e.window}`], ['HCA: cards + recent', `${n(e.hca)} + ${e.window}`, 'good']],
        say: done && (mode === 't128' ? 'At 128 tokens, the cards come on top of the full tokens. Nothing is saved yet.' : 'The blue part stays at 128. Only the cards grow.'),
        note: 'Blue: the newest 128 tokens, kept in full. We count entries, not bytes. The short keys of CSA are not drawn.',
      }
    }} />
}

const KIND = { window: 'recent window only', csa: 'CSA', hca: 'HCA' }
function Tower() {
  return <Steps load={async () => (await import('../../three/papers/v4_towerScene')).createTowerScene} first="pro" pick="Model" options={[['pro', 'V4-Pro'], ['flash', 'V4-Flash']]}
    label="A winding stair with one step for each layer of the model. A ball, the token, climbs it. The colour of a step is the kind of attention: after the first two layers, CSA and HCA take turns. Beside the stair is a wall with all experts of the layer. Six of them light up, and the shared expert below the wall is always on."
    panel={({ mode, step, done }) => {
      const m = MODELS[mode]
      return {
        title: 'One token climbs',
        rows: [['Layer', `${step + 1} of ${m.layers}`], ['Attention', KIND[kindOf(mode, step)]], ['Who picks', step < 3 ? 'a fixed table' : 'the scores'], ['Experts at work', `6 of ${m.experts}, and 1`]],
        say: done ? 'At the top, the token has visited all layers, with 7 experts in each.' : mode === 'flash' && !step ? <>The token “ key”: experts {picksOf(mode, 0).join(', ')}.</> : '',
        note: 'Amber: CSA. Green: HCA. Blue: recent window only. The six experts are drawn by chance. Only those in layer 1 of V4-Flash are real, for the token “ key”.',
      }
    }} />
}

const show = (v: number) => (Math.abs(v - 1) < 5e-4 ? '1' : v.toFixed(3).replace(/\.?0+$/, ''))
const BALANCE_SAY: Record<string, string> = { raw: 'All numbers are positive, but no sum is 1 yet.', columns: 'Both columns are right. Now the rows are off.', rows: 'Both rows are right. The columns are off again, but only a little.', twenty: 'After 20 rounds, all four sums are 1 to three decimals.' }
function Balance() {
  return <Steps load={async () => (await import('../../three/papers/v4_balanceScene')).createBalanceScene} first="raw" pick="Step" options={[['raw', 'Start'], ['columns', 'Columns'], ['rows', 'Rows'], ['twenty', '20 rounds']]}
    label="A table of two rows and two columns, drawn as four posts. Flat posts beside them show the sum of each row and each column. At the start the sums are 4 and 2. After the columns are scaled, both column sums are 1. After the rows are scaled, both row sums are 1 and the column sums are close to 1. After 20 rounds all four sums are 1."
    panel={({ mode }) => {
      const m = BALANCE[mode]
      return {
        title: 'Scale, and scale again',
        rows: [['First row', m[0].map(show).join(' and ')], ['Second row', m[1].map(show).join(' and ')], ['Row sums', rowSums(m).map(show).join(' and ')], ['Column sums', columnSums(m).map(show).join(' and ')]],
        say: BALANCE_SAY[mode],
        note: 'The table that we just balanced by hand. A flat post turns green when its sum is 1. V4 does the same with 4 × 4 numbers.',
      }
    }} />
}

const PRESS_SAY: Record<string, string> = { press: 'Each card takes its own 4 tokens (amber) and the 4 before (violet).', score: 'The scorer rates every finished card.', read: 'Only the pile is read with care.' }
function Press() {
  return <Steps load={async () => (await import('../../three/papers/v4_pressScene')).createPressScene} first="press" pick="Step" options={[['press', 'Press'], ['score', 'Score'], ['read', 'Read']]}
    label="A row of 32 tokens. In the first picture, groups of tokens are pressed into 8 cards, and each card after the first also uses the 4 tokens before its own. In the second picture, a post on each card shows its score. In the third picture, the two best cards and the newest tokens move together in front of the token that asks."
    panel={({ mode, step, done }) => {
      const card = Math.min(8, Math.floor(step / 2) + 1)
      return {
        title: 'Press, score, read',
        rows: mode === 'press' ? [['Card', `${card} of 8`], ['Made from', card === 1 ? 'tokens 1 to 4' : `tokens ${card * 4 - 7} to ${card * 4}`], ['In V4-Pro, at most', '262,144 cards']]
          : mode === 'score' ? [['Cards rated', '8 of 8'], ['Best cards here', '3 and 7'], ['V4-Pro keeps', 'up to 1,024']]
            : [['Cards read', '2 of 8'], ['Recent tokens', '4'], ['V4-Pro reads', 'up to 1,024 + 128']],
        say: mode === 'press' && done ? '32 tokens, 8 cards. The overlap makes no extra card.' : PRESS_SAY[mode],
        note: 'A small drawing: 32 tokens, and a window of 4 in place of 128. The scores are invented.',
      }
    }} />
}

const MONTH_SAY: Record<string, string> = { t127: 'No card is ready. Only the window helps.', t128: 'The block is full, and its card is ready at once.', t200: 'The window covers the open block and the end of the one before.', t384: 'Three cards for 384 tokens. The last block is still in the window too.' }
function Month() {
  return <Steps load={async () => (await import('../../three/papers/v4_monthScene')).createMonthScene} first="t127" pick="The token that asks" options={[['t127', '127'], ['t128', '128'], ['t200', '200'], ['t384', '384']]}
    label="Three sheets of 128 small boxes, filled one after the other. Each box is a token. When a sheet is full, one green card appears above it. The newest 128 tokens stand up as full boxes. Older tokens lie flat, because only their card is left. Tokens of a sheet that is not full are amber: they have no card yet, but they are always among the newest 128."
    panel={({ mode, step, done }) => {
      const t = tokenAt(mode, step), s = sees(t)
      return {
        title: t ? `What token ${t} can read` : 'What a token can read',
        rows: [['Finished cards', s.cards, s.cards ? 'good' : 'bad'], ['Recent tokens, in full', s.window], ['Of these, without a card', s.open]],
        say: done && MONTH_SAY[mode],
        note: 'One box is one token, and the block size is the real one. Pink: the token that asks. Amber: no card yet. Blue: in the window, with a card. Flat: only the card is left.',
      }
    }} />
}

function Bill() {
  return <Steps load={async () => (await import('../../three/papers/v4_billScene')).createBillScene} first="k128" pick="Length of the text" options={[['k128', '128K'], ['k512', '512K'], ['m1', '1M tokens']]}
    label="Three piles of blocks. One block is one gigabyte of cache. At 131,072 tokens, V3.2 needs a little more than 6 blocks, and the V4 models less than one. At 1,048,576 tokens, V3.2 needs more than 50 blocks, V4-Pro a little more than 5 and V4-Flash less than 4."
    panel={({ mode }) => {
      const t = TEXTS[mode], gb = BILL.map((b) => b.gb(t))
      return {
        title: 'One block is one GB',
        rows: [['Tokens', n(t)], ...BILL.map((b, i): Row => [b.name, `${gb[i].toFixed(2)} GB`, i ? 'good' : 'bad'])],
        say: <>V4-Pro needs {(gb[0] / gb[1]).toFixed(1)} times less than V3.2, V4-Flash {(gb[0] / gb[2]).toFixed(1)} times.</>,
        note: 'Our estimate with the formula above, window included. A part of a block is drawn lower. V3.2 supports only 128K tokens, so its larger piles are for comparison.',
      }
    }} />
}

const EVEN_SAY: Record<string, string> = { mix: 'The fast steps lift the quiet directions. The calm ones bring all three close to 1.', fast: 'Without calm steps, the values never settle.', calm: 'Without fast steps, the quietest direction is still too short.' }
function Even() {
  return <Steps load={async () => (await import('../../three/papers/v4_evenScene')).createEvenScene} first="mix" pick="Ten steps" options={[['mix', '8 + 2'], ['fast', '10 fast'], ['calm', '10 calm']]}
    label="A flat, stretched shape with three axes of length 0.5, 0.05 and 0.001. In ten steps it grows toward a wire ball of radius 1. With 8 fast and 2 calm steps, it becomes an even ball. With ten fast steps it keeps jumping around the size of the ball. With ten calm steps one axis is still shorter."
    panel={({ mode, step, done }) => {
      const s = strengths(mode, step), f = (v: number) => v.toFixed(3)
      return {
        title: 'From stretched to even',
        rows: [['Step', step ? `${step} of 10, ${isFast(mode, step) ? 'fast' : 'calm'}` : 'start'], ...s.map((v, i): Row => [`Started at ${STARTS[i]}`, f(v), done ? (Math.abs(v - 1) < 0.01 ? 'good' : 'bad') : undefined])],
        say: done && EVEN_SAY[mode],
        note: 'The shape is what a matrix makes of a ball. Its three half axes are three singular values, and the wire ball is the goal, 1. Turn it: the directions never change.',
      }
    }} />
}

function Waves() {
  return <Steps load={async () => (await import('../../three/papers/v4_wavesScene')).createWavesScene} first="w1" pick="Number of waves" options={[['w1', '1 wave'], ['w3', '3 waves'], ['w32', '32 waves']]}
    label="Blocks of work move from a pile on the left over a network plate to a chip plate, then over the network again to a pile on the right. With one wave, the network waits while the chip works and the chip waits while the network works. With 3 or 32 smaller waves, both plates are busy most of the time and the work is done sooner."
    panel={({ mode, step, done }) => {
      const t = TOTAL[mode]
      return {
        title: 'Cut the work into waves',
        rows: [['Waves', WAVES[mode]], ['Time passed', done ? t.toFixed(1) : step], ['All done after', t.toFixed(1)], ['Speedup', `${(100 / t).toFixed(2)} times`, mode === 'w1' ? undefined : 'good']],
        say: done && (mode === 'w1' ? 'One of the two always waits for the other.' : mode === 'w3' ? 'The network brings the next wave while the chip works.' : 'The network is almost never idle. More waves bring little.'),
        note: 'Our simulation, not a measurement. One wave takes 100. Blue: on the way in. Amber: computing. Green: on the way out.',
      }
    }} />
}
/** The times of our simulation with 1, 3 and 32 waves, as printed on the page (v4_part8_waves.py). */
const TOTAL: Record<string, number> = { w1: 100, w3: 65.5, w32: 52.2 }

function Prefix() {
  return <Steps load={async () => (await import('../../three/papers/v4_prefixScene')).createPrefixScene} first="tools" pick="Kind of chat" options={[['tools', 'With tools'], ['chat', 'Without tools']]}
    label="Two rows of blocks. The upper row is the text so far: the start, a question, a thought and an answer. The lower row is the next prompt. With tools, the next prompt repeats the whole upper row, and only the new question is pink. Without tools, the old thought is missing, so the last answer moves to the left and is pink too."
    panel={({ mode, step }) => {
      const tools = mode === 'tools', asked = step % 2 === 1
      return {
        title: 'What must be read again?',
        rows: [['Finished rounds', step < 2 ? 1 : 2], ['Old thoughts', tools ? 'kept' : 'dropped'], ['Not in the shared part', tools ? '8 to 10 tokens' : '19 to 21 tokens', tools ? 'good' : 'bad']],
        say: asked && (tools ? 'The old text is the beginning of the new one. Only the question is new.' : 'The thought is gone, so the last answer stands in another place.'),
        note: 'Green: the same beginning, word for word. Pink: after the shared beginning. The token counts are from our run. The widths of the blocks are not to scale.',
      }
    }} />
}

function Teachers() {
  return <Steps load={async () => (await import('../../three/papers/v4_teachersScene')).createTeachersScene} first="mixed" pick="Order of the pages" options={[['mixed', 'Mixed order'], ['sorted', 'Sorted by teacher']]}
    label="Twelve pages of a student lie in a row, in three colours for maths, coding and writing. One page after the other goes to a desk, the GPU. Behind the desk stands the teacher of that subject, and only one teacher fits. In the mixed order the teachers change all the time. In the sorted order, each teacher comes only once."
    panel={({ mode, step, done }) => {
      const begun = Math.ceil(step / 2)
      return {
        title: 'One desk, three teachers',
        rows: [['Pages corrected', `${Math.floor(step / 2)} of 12`], ['Teacher heads loaded', loads(mode, begun), mode === 'sorted' ? 'good' : 'bad'], ['At the desk at once', '1 head']],
        say: done && (mode === 'sorted' ? 'The same 12 pages, and each head was loaded once.' : `The same 3 heads were loaded ${loads(mode, 12)} times.`),
        note: 'Invented: one mini-batch of 12 pages and 3 subjects. V4 has more than ten teachers. Only their heads are loaded here, the last part that makes the list of chances.',
      }
    }} />
}

const FRESH_SAY = ['200 answers begin, half short and half long.', 'The stop comes. 60 answers are lost, and 50 of them are long.', 'The 60 begin again with new answers: 30 short, 30 long.', 'Again the long ones are hit more often. The share of short ones stays too high.']
const LOG_SAY = ['200 answers begin, half short and half long.', 'The stop comes. The 60 open answers wait, and no token is lost.', 'They go on with the next token. Half and half, as it should be.']
function Stops() {
  return <Steps load={async () => (await import('../../three/papers/v4_stopsScene')).createStopsScene} first="fresh" pick="After a stop" options={[['fresh', 'New answers'], ['log', 'With a log']]}
    label="Two fields of posts. The low blue posts on the left are short answers, the high amber posts on the right are long ones. A stop hits 10 of 100 short and 50 of 100 long answers. If new answers are begun, the field of short answers grows and the field of long ones stays thin. With a log, the stopped answers go on, and both fields are full at the end."
    panel={({ mode, step }) => {
      const s = stops(mode, step), all = s.short + s.long
      return {
        title: 'Who gets finished?',
        rows: [['Short, finished', s.short], ['Long, finished', s.long], ['Not finished', s.open], ['Short, of the finished', all ? `${Math.round((100 * s.short) / all)}%` : '…', all ? (mode === 'log' && !s.open ? 'good' : 'bad') : undefined]],
        say: (mode === 'log' ? LOG_SAY : FRESH_SAY)[step],
        note: 'The example above with 200 answers: 90% of the short and 50% of the long ones are finished before a stop. Pink: hit by the stop.',
      }
    }} />
}

function Coin() {
  return <Steps load={async () => (await import('../../three/papers/v4_coinScene')).createCoinScene} first="w8" pick="The real result" options={[['w7', '7 of 10'], ['w8', '8 of 10'], ['w9', '9 of 10']]}
    label="A board with ten rows of pegs. 1,024 small balls fall through it, one for each way in which ten coin tosses can end. They collect in eleven piles, from 0 to 10 wins, and the middle piles are the highest. The balls that are at least as far from 5 as the real result are pink."
    panel={({ mode, done }) => {
      const wins = WINS[mode], far = farWays(wins)
      return {
        title: 'Could a coin do it?',
        rows: [['Wins in ten decisions', wins], ['As far from 5, or farther', `0 to ${10 - wins}, ${wins} to 10`], ['Ways', `${far} of ${n(WAYS)}`], ['Chance with a fair coin', `${((100 * far) / WAYS).toFixed(far / WAYS < 0.1 ? 1 : 0)}%`, far / WAYS > 0.05 ? 'bad' : 'good']],
        say: done && (mode === 'w9' ? 'A coin does this only rarely.' : 'The pink piles are not small. A coin does this quite often.'),
        note: 'One ball is one of the 1,024 ways. At each peg, right is a win and left is a loss. Pink: as far from 5 as the real result, or farther.',
      }
    }} />
}

/** The 3D scenes of the DeepSeek-V4 pages. Key: the name in {{SCENE:key|caption}}; every key starts with pp_v4_. */
export const SCENES: Record<string, () => ReactNode> = {
  pp_v4_grow: Grow, pp_v4_tower: Tower, pp_v4_balance: Balance, pp_v4_press: Press, pp_v4_month: Month, pp_v4_bill: Bill,
  pp_v4_even: Even, pp_v4_waves: Waves, pp_v4_prefix: Prefix, pp_v4_teachers: Teachers, pp_v4_stops: Stops, pp_v4_coin: Coin,
}
