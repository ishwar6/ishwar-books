import type { ReactNode } from 'react'
import type { StepStatus } from '../../three/papers/v4kit'
import { ASKS, balanced, bestLength, CHECKED, columnSize, EVENTS, field, FRAMES, gained, LAYERS, largest, layerSteps, listOf, moved, numbersOf, places, price, REPLAY, ROOM, rowSize, scaleOf, schedule, solved, squeeze, TILES, WALKS, width } from '../../three/papers/v41data'
import { Modes, Scene, type Create } from '../SceneBox'

const n = (x: number) => Math.round(x).toLocaleString('en-US')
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

function House() {
  return <Steps load={async () => (await import('../../three/papers/v41_houseScene')).createHouseScene} first="read" pick="The token is" options={[['read', 'Read'], ['write', 'Written']]}
    label="A house with 40 floors. The lower 20 are blue, the upper 20 violet. Beside it hang four cabinets, at layers 2, 8, 14 and 20. A ball, the token, climbs at the front. A read token leaves after the lower half, when its last entry is in the cabinet of layer 20. A written token climbs to the top."
    panel={({ mode, step, done }) => {
      const read = mode === 'read', all = read ? 20 : LAYERS
      return {
        title: 'One token climbs',
        rows: [['Layers passed', `${Math.min(step, all)} of 40`], ['Entries stored', [2, 8, 14, 20].filter((k) => (read || k < 20 ? step > k : step > 20)).length], ['Work', read ? 'half of the house' : 'the whole house', read ? 'good' : undefined]],
        say: done ? (read ? 'The upper half will find its entry in the cabinet of layer 20.' : 'At the top, the model chooses the next token.') : '',
        note: 'We count layers from 0. The last 128 tokens of a prompt also pass the upper half. They are not drawn here.',
      }
    }} />
}

function Half() {
  return <Steps load={async () => (await import('../../three/papers/v41_halfScene')).createHalfScene} first="usual" pick="Way" options={[['usual', 'Usual'], ['ced', 'V4.1'], ['write', 'V4.1, then write']]}
    label="A wall of 12 tokens and 8 layers. In the usual way, all tokens pass all layers. In the way of V4.1, all tokens pass the lower four layers and leave green entries between the halves. Only the newest three go on. A written token, pink, passes all eight layers."
    panel={({ mode, step, done }) => ({
      title: 'Which cells must work?',
      rows: [['Layer steps so far', layerSteps(mode, step)], ['At the end', mode === 'usual' ? '96' : mode === 'ced' ? '60' : '60 + 8', mode === 'usual' ? 'bad' : 'good'], ['Tokens in the upper half', mode === 'usual' ? '12' : mode === 'ced' ? '3' : '3 + 1']],
      say: done && (mode === 'usual' ? 'Each token passed each layer.' : mode === 'ced' ? 'The list is complete, although nine tokens never saw the upper half.' : 'The written token needs all layers, and reads the same list.'),
      note: 'A small copy with a window of 3. The real model has 40 layers and a window of 128. One cell is one token in one layer.',
    })} />
}

function Cabinets() {
  return <Steps load={async () => (await import('../../three/papers/v41_cabinetsScene')).createCabinetsScene} first="own" pick="Who has a list?" options={[['own', 'Each layer'], ['shared', 'V4.1: four']]}
    label="40 posts in an open ring, one for each layer. Inside the ring lie the lists as amber blocks. If each layer has its own list, there are 38 small blocks. In the plan of V4.1 there are four, at layers 2, 8, 14 and 20. A pink layer asks, and beads show the way to its list."
    panel={({ mode, step }) => {
      const own = mode === 'own', ask = ASKS[Math.min(step, ASKS.length - 1)], src = listOf(ask, own)
      return {
        title: 'Where is my list?',
        rows: [['Lists', own ? 38 : 4, own ? 'bad' : 'good'], ['Bytes for each token', own ? '10,324' : '890', own ? 'bad' : 'good'], [`Layer ${ask} reads`, own ? 'its own list' : `the list of layer ${src}`]],
        say: own ? 'Short ways, but a list beside each layer.' : src === 20 ? 'All 20 upper layers use the list of layer 20.' : 'The nearest list below is used by six layers.',
        note: 'Blue: lower half. Violet: upper half. Grey: layers 0 and 1, which have only a window. The list of layer 20 is higher, because it has an entry for every token.',
      }
    }} />
}

function Replay() {
  return <Steps load={async () => (await import('../../three/papers/v41_replayScene')).createReplayScene} first="exact" pick="Make the windows again" options={[['exact', 'Exact'], ['bounded', 'Bounded']]}
    label="A floor with 24 old tokens from left to right and 6 layers from front to back. In the exact way, standing posts form a staircase: 24 tokens in layer 1, and 4 in layer 6. In the bounded way, only the last 4 tokens stand in each layer. The first three of them are lower and amber, because they see only a part of their window."
    panel={({ mode, step, done }) => {
      const sum = Array.from({ length: step }, (_, l) => width(mode, l)).reduce((a, b) => a + b, 0), exact = mode === 'exact'
      return {
        title: 'Old tokens, read again',
        rows: [['Old tokens read', exact ? '6 × 4 = 24' : 4, exact ? 'bad' : 'good'], ['Layer steps so far', sum], ['Tokens with a cut window', exact ? 0 : `${REPLAY.window - 1} of 4`, exact ? 'good' : 'bad']],
        say: done && (exact ? 'All windows are right. In V4.1 this would be 40 × 128 = 5,120 tokens.' : 'Much less work, and windows that are only nearly the same. In V4.1: 128 tokens.'),
        note: 'The height of a post is the number of window places that the token can see, at most 4. Layers from front to back.',
      }
    }} />
}

const BITS_SAY: Record<string, string> = { before: 'Most numbers are small. The largest is 2.4.', after: 'The large ones are nearly right. The very small ones become 0.', big: 'One number is now 10. The picture is drawn smaller, so that it fits.', bigafter: 'The scale must serve the 10. So many neighbours become 0.' }
function Bits() {
  return <Steps load={async () => (await import('../../three/papers/v41_bitsScene')).createBitsScene} first="before" pick="State" options={[['before', '16 numbers'], ['after', 'In 4 bits'], ['big', 'One large'], ['bigafter', 'In 4 bits']]}
    label="Sixteen columns that go up or down from a middle plate. After the trip through 4 bits, green columns stand in front of the old ones and are nearly as high. Then one number becomes 10. After the trip, the large one is right, but many small ones are zero and pink."
    panel={({ mode }) => {
      const x = numbersOf(mode), y = squeeze(x), done = mode.endsWith('after'), rest = x.map((v, i) => (i === 3 ? 0 : Math.abs(v - y[i]))).reduce((a, b) => a + b, 0) / 15
      return {
        title: 'One scale for 16 numbers',
        rows: [['Largest', Math.max(...x.map(Math.abs))], ['Scale', scaleOf(x).toFixed(4)], ['Became 0', done ? `${y.filter((v) => v === 0).length} of 16` : '…', done ? (mode === 'after' ? 'good' : 'bad') : undefined], ['Average error of the other 15', done ? rest.toFixed(2) : '…', done ? (mode === 'after' ? 'good' : 'bad') : undefined]],
        say: BITS_SAY[mode],
        note: 'The first eight numbers are those of the table on this page. Blue: before. Green: read back. Pink: the large one, or a number that became 0.',
      }
    }} />
}

function Stream() {
  return <Steps load={async () => (await import('../../three/papers/v41_streamScene')).createStreamScene} first="v4" pick="Version" options={[['v4', 'V4: 4 walks'], ['v41', 'V4.1: one walk']]}
    label="Four rows of eight tiles are the four streams. Behind them lies the result of the last block, in front is room for the input of the next block. A gate walks over the tiles and lifts those that it reads. In V4 it walks four times. In V4.1 it walks once and does everything on the way."
    panel={({ mode, step, done }) => {
      const w = WALKS[mode], i = Math.min(w.length - 1, Math.floor(step / TILES)), m = moved(mode, step)
      return {
        title: 'How much is carried?',
        rows: [['Walk', `${i + 1} of ${w.length}: ${w[i].name}`], ['Rows read', w[i].read.length], ['Rows written', w[i].write.length], ['Moved so far', `${m.toFixed(1).replace('.0', '')} d`, done ? (mode === 'v4' ? 'bad' : 'good') : undefined]],
        say: done && (mode === 'v4' ? '20 d, twice the least.' : '10 d, the least that is possible.'),
        note: 'One row is d numbers. The norm walk is drawn as writing the input again. Amber: being read. Green: newly written. The few numbers of the recipe are not counted.',
      }
    }} />
}

const DRAFT_SAY: Record<string, string> = { quiet: 'Checks are almost free, so all guesses are checked.', busy: 'Only guesses with a good chance are worth a place.', very: 'Even for code, only the first three are checked.' }
function Draft() {
  return <Steps load={async () => (await import('../../three/papers/v41_draftScene')).createDraftScene} first="quiet" pick="Load of the server" options={[['quiet', 'Quiet'], ['busy', 'Busy'], ['very', 'Very busy']]}
    label="Three rows of five posts: guesses for code, a chat and a poem. The height is the chance that a guess is still alive, so it falls from left to right, slowly for code and fast for the poem. When the server is busier, more and more posts lie flat, because those guesses are not checked."
    panel={({ mode }) => ({
      title: 'Which guesses get a check?',
      rows: [['Requests', mode === 'quiet' ? '3' : mode === 'busy' ? '300' : '1,500'], ['Checked: code', `${CHECKED[mode][0]} of 5`], ['Checked: chat', `${CHECKED[mode][1]} of 5`], ['Checked: poem', `${CHECKED[mode][2]} of 5`], ['Tokens for one step', [0, 1, 2].map((k) => gained(mode, k).toFixed(1)).join(' / ')]],
      say: DRAFT_SAY[mode],
      note: 'The plan of our example server. The chances are invented. The thin plates show how high the unchecked guesses would stand.',
    })} />
}

const TURNS: Record<string, number> = { start: 0, rows: 1, columns: 2, again: 3, many: 21 }
const TABLE_SAY: Record<string, string> = { start: 'The first row is about a hundred times larger than the last.', rows: 'All rows have size 1. The columns are not even yet.', columns: 'The columns are even. The rows are a little off again.', again: 'An odd number of turns ends with the rows: exactly 1, and the columns close to it.', many: 'After 21 turns, all sizes are 1.' }
function Table() {
  return <Steps load={async () => (await import('../../three/papers/v41_tableScene')).createTableScene} first="start" pick="Turns" options={[['start', 'Start'], ['rows', '1: rows'], ['columns', '2: columns'], ['again', '3: rows'], ['many', '21']]}
    label="A table of three rows and two columns, drawn as posts. Flat posts at the edges show the typical size of each row and column. At the start the first row is very high and the others can hardly be seen. After one turn all rows have size 1. After three turns the columns are close to 1 too."
    panel={({ mode }) => {
      const m = balanced(TURNS[mode]), show = (v: number[]) => v.map((x) => (x >= 5 ? x.toFixed(1) : x.toFixed(2))).join(' and ').replace(' and ', v.length > 2 ? ', ' : ' and ')
      return {
        title: 'Rows and columns take turns',
        rows: [['Turns', TURNS[mode]], ['Size of the rows', show(rowSize(m))], ['Size of the columns', show(columnSize(m))]],
        say: TABLE_SAY[mode],
        note: 'Size is the root of the average square (RMS). An edge turns green when its size is within 0.05 of 1. The first picture is drawn at a smaller scale.',
      }
    }} />
}

function Share() {
  return <Steps load={async () => (await import('../../three/papers/v41_shareScene')).createShareScene} first="order" pick="Give out the pictures" options={[['order', 'In order'], ['plan', 'With a plan']]}
    label="Eight towers of boxes. Each box is a picture, and its height is the size of the file. In order, the towers end at different heights, and two go far over the line of a fair share. With the plan, large pictures are placed first and always on the lowest tower, so all towers end at the line."
    panel={({ mode, done }) => ({
      title: '328 real pictures, 8 machines',
      rows: [['Rule', mode === 'plan' ? 'largest first, to the smallest load' : 'cut the list into 8 parts'], ['Largest load', done ? `${largest(mode).toFixed(mode === 'plan' ? 3 : 2)} × the average` : '…', done ? (mode === 'plan' ? 'good' : 'bad') : undefined]],
      say: done && (mode === 'plan' ? 'All loads are nearly the same.' : 'All machines wait for the highest tower.'),
      note: 'The picture files of this website. The line is a fair share. Pink: what stands above it.',
    })} />
}

function Place() {
  return <Steps load={async () => (await import('../../three/papers/v41_placeScene')).createPlaceScene} first="fresh" pick="News and rule" options={[['fresh', 'Fresh news'], ['old', 'Old news'], ['refuse', 'Old, may refuse']]}
    label="A field of 200 posts, one for each machine. The height is the number of sandboxes. With fresh news, a few posts go a little over 40. With old news, some become very high and pink, because all decisions use the same old numbers. If machines may refuse, no post is higher than 40."
    panel={({ mode, step }) => {
      const v = field(mode, step), top = Math.max(...v)
      return {
        title: 'Planners who do not talk',
        rows: [['News', mode === 'fresh' ? '1 step old' : '20 steps old'], ['Moment', ['start', 'step 21', 'step 61', 'step 400'][step]], ['Fullest machine', top, top > ROOM ? 'bad' : 'good'], ['Machines over 40', v.filter((x) => x > ROOM).length, top > ROOM ? 'bad' : 'good']],
        say: step > 0 && (mode === 'fresh' ? 'A few machines get too much, but not by far.' : mode === 'old' ? 'All planners run to machines that had room a while ago.' : 'The same old news, but a full machine says no.'),
        note: 'One moment of each simulation above. Amber and pink: more than 40, the room of one machine.',
      }
    }} />
}

function Dial() {
  return <Steps load={async () => (await import('../../three/papers/v41_dialScene')).createDialScene} first="e25" pick="Effort" options={[['e25', '25'], ['e50', '50'], ['e75', '75'], ['e100', '100']]}
    label="A landscape of reward. From left to right the thinking gets longer, from back to front the effort grows. Each slice is a hill with one top. Small green balls mark the tops, and seen from above they lie on a straight line: more effort, longer thinking."
    panel={({ mode }) => {
      const b = Number(mode.slice(1)), l = bestLength(b)
      return {
        title: 'Where is the top of the hill?',
        rows: [['Price at 10,000 tokens', price(b).toFixed(3)], ['Best length', `${n(l)} tokens`], ['Solved at this length', `${(100 * solved(l)).toFixed(0)}%`]],
        say: b === 25 ? 'Tokens are dear, so the top comes early.' : `The top has moved by ${n(l - bestLength(25))} tokens. That is 200 for each step of the dial.`,
        note: 'Our example problem and settings. Look from above: the green balls lie on a straight line. Slices in front of the chosen one are laid flat.',
      }
    }} />
}

const DISPATCH_SAY: Record<string, string> = { all: 'The long answers burn on, and the rest of the house is dark.', batch: 'A new batch comes, and soon most places are dark again.', group: 'Groups wait for their longest answer, and their places stay dark.', any: 'A place is dark only for a moment.' }
const SHARE: Record<string, string> = { all: '5%', batch: '23%', group: '30%', any: '99%' }
function Dispatch() {
  return <Steps load={async () => (await import('../../three/papers/v41_dispatchScene')).createDispatchScene} first="all" pick="New question when" options={[['all', 'All done'], ['batch', 'Batch done'], ['group', 'Group done'], ['any', 'Any 8 done']]}
    label="A wall of 256 small windows. A bright window is a place where an answer is being written. With the first three rules, the wall gets dark again and again, because a few long answers hold up the next question. With the last rule, nearly all windows stay bright."
    panel={({ mode, step }) => {
      const on = places(mode, step).filter(Boolean).length
      return {
        title: 'Which places are in use?',
        rows: [['Time', `${n(step * 1000)} ticks`], ['In use now', `${on} of 256`, on > 200 ? 'good' : on < 100 ? 'bad' : undefined], ['On average, 10 runs', SHARE[mode], mode === 'any' ? 'good' : 'bad']],
        say: step > 4 && DISPATCH_SAY[mode],
        note: `The first ${n((FRAMES - 1) * 1000)} ticks of one run of our simulation. With “All done”, one batch has only 128 answers.`,
      }
    }} />
}

function Teams() {
  const before = schedule('none').total
  return <Steps load={async () => (await import('../../three/papers/v41_teamsScene')).createTeamsScene} first="none" pick="Take half the time for" options={[['none', 'Nothing'], ['parser', 'Parser'], ['reports', 'Reports']]}
    label="Five blocks along a time line: a plan, then parser, reports and tests side by side, then a review. The blocks of the longest way are amber, and a gate shows the end. If the parser is twice as fast, the gate stays. If the reports are twice as fast, the gate moves to the left and the parser becomes part of the longest way."
    panel={({ mode }) => {
      const s = schedule(mode), work = EVENTS.reduce((a, e) => a + (e.name === mode ? e.min / 2 : e.min), 0)
      return {
        title: 'Which chain decides?',
        rows: [['All work together', `${work.toFixed(1)} minutes`], ['The team is done after', `${s.total.toFixed(1)} minutes`, s.total < before ? 'good' : undefined], ['Longest way', s.way.join(', ')]],
        say: mode === 'none' ? 'The review waits for the reports.' : mode === 'parser' ? 'Less work, but the end does not move.' : 'The end moves by 8 minutes, not by 9. Now the parser is the slowest.',
        note: 'Our example job. Amber: on the longest way. Blue: beside it. The pink gate is the end.',
      }
    }} />
}

/** The 3D scenes of the DeepSeek-V4.1 pages. Key: the name in {{SCENE:key|caption}}; every key starts with pp_v41_. */
export const SCENES: Record<string, () => ReactNode> = {
  pp_v41_house: House, pp_v41_half: Half, pp_v41_cabinets: Cabinets, pp_v41_replay: Replay, pp_v41_bits: Bits, pp_v41_stream: Stream, pp_v41_draft: Draft,
  pp_v41_table: Table, pp_v41_share: Share, pp_v41_place: Place, pp_v41_dial: Dial, pp_v41_dispatch: Dispatch, pp_v41_teams: Teams,
}
