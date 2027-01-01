import type { ReactNode } from 'react'
import type { AbsorbStatus } from '../../three/attn/absorbScene'
import type { CacheStatus } from '../../three/attn/cacheScene'
import type { ForgetStatus } from '../../three/attn/forgetScene'
import type { GroupsStatus } from '../../three/attn/groupsScene'
import type { RopeStatus } from '../../three/attn/ropeScene'
import type { RoundStatus } from '../../three/attn/roundScene'
import type { StoreStatus } from '../../three/attn/storeScene'
import { bytesOf, computed, HEADS, KEYS, LINE, NOTES, readBack, ROOM, rounded, score, scores, startOf, STEP, STORE, TEXT, WEIGHT } from '../../three/attn/part2'
import { Modes, Scene } from '../SceneBox'

const SAY = { mha: 'The notes of 8 heads pile up.', gqa: 'Two pairs: 4 times less.', mqa: 'One pair: 8 times less.', mla: 'One note: 3.6 times less in this toy, 71 times in DeepSeek-V3.' }
function Store() {
  return (
    <Scene<StoreStatus> load={async () => (await import('../../three/attn/storeScene')).createStoreScene} label="Six words arrive one after another. Each asks with eight query heads, which then disappear. With MHA each word leaves a tower of eight keys and eight values, with GQA two of each, with MQA one of each, and with MLA one flat note and a thin position key.">
      {(now, act, ready) => {
        const design = now?.design ?? 'mha', s = STORE[design], words = now?.words ?? 0
        return (
          <>
            <h4>What stays in memory?</h4>
            <Modes label="Design" options={[['mha', 'MHA'], ['mqa', 'MQA'], ['gqa', 'GQA'], ['mla', 'MLA']]} on={design} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>One word leaves</th><td>{s.size} vectors</td></tr>
                <tr><th>{words} of {TEXT.length} words leave</th><td className={design === 'mha' ? 'bad' : 'good'}>{s.size * words}</td></tr>
                <tr><th>Each query head sees</th><td>{s.sees}</td></tr>
                <tr><th>{s.model}, per token</th><td>{s.real}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? SAY[design] : <>&nbsp;</>}</p>
            <p className="opt-note">A toy model with 8 heads and one layer. A “vector” is one key or one value of one head. The MLA note has the proportions of DeepSeek-V2: 4 vectors, plus half a vector for the place.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Rope() {
  return (
    <Scene<RopeStatus> load={async () => (await import('../../three/attn/ropeScene')).createRopeScene} label="Thirteen arrows along a line of text, each turned 30 degrees more than the one before, like a spiral stair. An orange query and a blue key are compared on a dial. When both slide along the text, the angle on the dial does not change.">
      {(now, act, ready) => {
        const step = now?.step ?? 'slide', from = now?.from ?? 0, to = now?.to ?? 2, s = score(to - from)
        return (
          <>
            <h4>Turned by position</h4>
            <Modes label="Move" options={[['slide', 'Slide both'], ['apart', 'Move apart']]} on={step} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Key at {from}, turned by</th><td>{from * STEP}°</td></tr>
                <tr><th>Query at {to}, turned by</th><td>{to * STEP}°</td></tr>
                <tr><th>Angle between them</th><td>{(to - from) * STEP}°</td></tr>
                <tr><th>Score</th><td className="good">{(Math.abs(s) < 1e-9 ? 0 : s).toFixed(2)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>&nbsp;</> : step === 'slide' ? 'Same distance, same score.' : 'A new distance can change the score.'}</p>
            <p className="opt-note">One pair of numbers, (1, 0) for both words before the turn. A real vector has many pairs, and each pair turns at its own speed.</p>
          </>
        )
      }}
    </Scene>
  )
}

const WAYS = { open: 'Eight keys built for one question.', absorb: 'The same scores, and no key was built.', turn: 'A new query for every note: nothing saved.' }
function Absorb() {
  return (
    <Scene<AbsorbStatus> load={async () => (await import('../../three/attn/absorbScene')).createAbsorbScene} label="Eight flat green notes in a row and one query of two numbers, 1 and 2. In the first mode a matrix visits every note and a tall blue key grows on each. In the second the matrix changes the query once, to 1 and 3, and the query passes over the closed notes. In the third the query must be changed again above every note.">
      {(now, act, ready) => {
        const way = now?.way ?? 'open'
        return (
          <>
            <h4>Open the notes, or change the question?</h4>
            <Modes label="Way" options={[['open', 'Open all'], ['absorb', 'Change the query'], ['turn', 'With a turn']]} on={way} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>The matrix was used</th><td className={way === 'absorb' ? 'good' : 'bad'}>{now?.uses === 1 ? 'once' : `${now?.uses ?? 0} times`}</td></tr>
                <tr><th>Keys built</th><td>{now?.built ?? 0}</td></tr>
                <tr><th>Query</th><td>[{(now?.query ?? [1, 2]).join(', ').replaceAll('-', '\u2212')}]</td></tr>
                <tr><th>Notes with a score</th><td>{now?.scored ?? 0} of {NOTES}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? WAYS[way] : <>&nbsp;</>}</p>
            <p className="opt-note">The query and the matrix are those of the example. A real chat has thousands of notes, and still one change of the query. In the last mode each step back turns the key by 90°.</p>
          </>
        )
      }}
    </Scene>
  )
}

const RULES = { window: 'The fact was too old.', h2o: 'The fact was not popular in time.', snapkv: 'The question itself voted for the fact.' }
const DOING = { read: 'Reads the next token', drop: 'One more than six: drop', vote: 'The last two tokens vote', ask: 'The question looks for the code' }
function Forget() {
  return (
    <Scene<ForgetStatus> load={async () => (await import('../../three/attn/forgetScene')).createForgetScene} label="Twelve tokens arrive on a shelf with room for six. The fifth is the code 4821. With a window the oldest fall, with H2O the least read fall, and in both cases the code is gone when the question comes. With SnapKV all tokens stay until the question has voted, and the code is found.">
      {(now, act, ready) => {
        const rule = now?.rule ?? 'window', found = rule === 'snapkv'
        return (
          <>
            <h4>Who may stay?</h4>
            <Modes label="Rule" options={[['window', 'Window'], ['h2o', 'H2O'], ['snapkv', 'SnapKV']]} on={rule} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Tokens read</th><td>{now?.read ?? 0} of {LINE.length}</td></tr>
                <tr><th>On the shelf</th><td>{now?.stored ?? 0}, room for {ROOM}</td></tr>
                <tr><th>The code 4821</th><td className={now?.done ? (found ? 'good' : 'bad') : ''}>{now?.done ? (found ? 'found' : 'gone') : ' '}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? RULES[rule] : DOING[now?.step ?? 'read']}</p>
            <p className="opt-note">Made-up attention numbers. An orange tower is the attention that a token has received: from all later tokens with H2O, from the last two with SnapKV. SnapKV needs more room until the prompt is read.</p>
          </>
        )
      }}
    </Scene>
  )
}

const WITH = { none: (n: number) => `${computed('none', n)} pairs computed, and ${n} were enough.`, cache: (n: number) => `${n} pairs computed. The price: memory, and reading.` }
function Cache() {
  const n = TEXT.length
  return (
    <Scene<CacheStatus> load={async () => (await import('../../three/attn/cacheScene')).createCacheScene} label="Six words, one step for each. Every step is a row, and a tall blue and violet block is a key and a value that were computed in that step. Without a cache the rows fill a triangle of 21 tall pairs. With a cache only the 6 pairs on the diagonal are tall. The other 15 are flat, because they were read from a shelf above, where every pair is kept.">
      {(now, act, ready) => {
        const keep = now?.keep ?? 'none', t = now?.step ?? 1
        return (
          <>
            <h4>Compute again, or keep?</h4>
            <Modes label="Memory" options={[['none', 'Without a cache'], ['cache', 'With a cache']]} on={keep} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Step {t} of {n}, for the word</th><td>{TEXT[t - 1]}</td></tr>
                <tr><th>Pairs computed so far</th><td className={keep === 'none' ? 'bad' : 'good'}>{computed(keep, t)}</td></tr>
                <tr><th>Read from the cache so far</th><td>{readBack(keep, t)}</td></tr>
                <tr><th>Pairs kept for the next step</th><td>{keep === 'none' ? 0 : t}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? WITH[keep](n) : <>&nbsp;</>}</p>
            <p className="opt-note">An old word never sees a later word, so its key and value never change. That is why keeping them is allowed. A toy with one layer and one head.</p>
          </>
        )
      }}
    </Scene>
  )
}

const two = (x: number) => String(+x.toFixed(2))
function Groups() {
  return (
    <Scene<GroupsStatus> load={async () => (await import('../../three/attn/groupsScene')).createGroupsScene} label="Eight orange query heads in a row, each joined by a line to a key and a value below. First every head has its own pair. Then the pairs of a group slide together and become one, and all lines of the group end at it. The number under a pair becomes the average of its group: 0.2 and 0.6 become 0.4.">
      {(now, act, ready) => {
        const pairs = now?.pairs ?? 4, g = HEADS / pairs, own = WEIGHT.slice(0, g)
        return (
          <>
            <h4>Who shares a pair?</h4>
            <Modes label="Number of pairs" options={[['8', '8 pairs'], ['4', '4'], ['2', '2'], ['1', '1 pair']]} on={String(pairs)} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Query heads for each pair</th><td>{g}</td></tr>
                <tr><th>Stored for one token</th><td className={pairs < HEADS ? 'good' : ''}>{bytesOf(pairs)} bytes</td></tr>
                <tr><th>The first pair starts with</th><td>{two(startOf(0, pairs))}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.merged ? <>&nbsp;</> : pairs === HEADS ? 'MHA: nobody shares.' : pairs === 1 ? `MQA: the average of all ${g} is ${two(startOf(0, pairs))}.` : `GQA: (${own.join(' + ')}) \u00f7 ${g} = ${two(startOf(0, pairs))}`}</p>
            <p className="opt-note">The toy model of this page: 1 layer, 8 query heads, 4 numbers in a key, 2 bytes each. The number under a pair stands for one number of its key matrix. These eight are made up.</p>
          </>
        )
      }}
    </Scene>
  )
}

const signed = (x: number) => { const s = Math.abs(x).toFixed(1); return s === '0.0' ? '0' : `${x < 0 ? '\u2212' : ''}${s}` }
const ROUNDED = { token: 'All four scores are 0. The keys look the same.', place: 'Only one score changed, and only by 0.1.' }
function Round() {
  return (
    <Scene<RoundStatus> load={async () => (await import('../../three/attn/roundScene')).createRoundScene} label="Four keys with three numbers each, drawn as twelve bars. The first number of each key is large, the others are small. Grouped by token, the four levels of a group are far apart, and both small bars of every key fall to the lowest level. Grouped by place, the small bars have close levels of their own and stay different.">
      {(now, act, ready) => {
        const by = now?.by ?? 'token', after = now?.step === 'round'
        return (
          <>
            <h4>Two bits: four levels</h4>
            <Modes label="Group" options={[['token', 'By token'], ['place', 'By place']]} on={by} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>Score of key</th>{KEYS.map((_, k) => <th key={k}>{k + 1}</th>)}</tr></thead>
              <tbody>
                <tr><th>exact</th>{scores(KEYS).map((s, k) => <td key={k}>{signed(s)}</td>)}</tr>
                <tr><th>rounded</th>{scores(rounded(by)).map((s, k) => <td key={k} className={by === 'token' ? 'bad' : 'good'}>{after ? signed(s) : '\u00a0'}</td>)}</tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? ROUNDED[by] : <>&nbsp;</>}</p>
            <p className="opt-note">The four keys of the example. The query is [0, 1, {'\u2212'}1], so a score is the second number minus the third.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of source 2. Key: the name in {{SCENE:attn_key|caption}}; it starts with attn_. */
export const SCENES: Record<string, () => ReactNode> = { attn_cache: Cache, attn_store: Store, attn_groups: Groups, attn_round: Round, attn_rope: Rope, attn_absorb: Absorb, attn_forget: Forget }
