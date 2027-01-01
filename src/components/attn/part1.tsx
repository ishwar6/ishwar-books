import type { ReactNode } from 'react'
import type { AskStatus } from '../../three/attn/askScene'
import type { HeadsStatus } from '../../three/attn/headsScene'
import { AGAIN, ANSWER, ASK, CROSS, ENGLISH, GERMAN, GRID, HEADS, JOBS, LIST, MIX, ONE, OTHER, SCORE, SHARE, taken, times, TRIO, WORDS } from '../../three/attn/part1'
import type { BridgeStatus } from '../../three/attn/bridgeScene'
import type { CopyStatus } from '../../three/attn/copyScene'
import type { QkvStatus } from '../../three/attn/qkvScene'
import type { ShuffleStatus } from '../../three/attn/shuffleScene'
import type { SplitStatus } from '../../three/attn/splitScene'
import type { BlocksStatus } from '../../three/attn/blocksScene'
import { Modes, Scene } from '../SceneBox'

function Ask() {
  return (
    <Scene<AskStatus> load={async () => (await import('../../three/attn/askScene')).createAskScene} label="The query of the word it moves past the keys of cat, sat, mat and it. The scores are 4, 0, 2 and 0. Softmax turns them into the shares 0.61, 0.08, 0.22 and 0.08, and with these shares the values bring it 6.1 of living and 2.2 of flat.">
      {(now, act, ready) => {
        const step = now?.step ?? 'score', seen = now?.seen ?? 0
        return (
          <>
            <h4>What does “it” mean?</h4>
            <Modes label="Step" options={[['score', 'Score'], ['share', 'Share'], ['mix', 'Mix']]} on={step} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>Word</th><th>Score</th><th>÷ √4</th><th>Share</th></tr></thead>
              <tbody>
                {ASK.map((a, i) => (
                  <tr key={a.word}>
                    <th>{a.word}</th>
                    <td>{i < seen ? SCORE[i] : ' '}</td>
                    <td>{step !== 'score' ? SCORE[i] / 2 : ' '}</td>
                    <td className={i === 0 ? 'good' : ''}>{step !== 'score' ? SHARE[i].toFixed(2) : ' '}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="opt-result">{!now ? <>&nbsp;</> : step === 'mix' ? <>“it” receives <b>{MIX[0].toFixed(1)}</b> living, {MIX[1].toFixed(1)} flat</> : step === 'share' ? <>The shares add up to 1</> : seen === 0 ? <>The query meets the first key</> : <>“{ASK[seen - 1].word}” scores <b>{SCORE[seen - 1]}</b></>}</p>
            <p className="opt-note">The worked example, with four words and made-up vectors of 4 numbers. A bright cell is a number above zero. “sat” and “it” have the value [0, 0], so their shares bring nothing.</p>
          </>
        )
      }}
    </Scene>
  )
}

const TELL = { first: 'Every word rests on the first one.', before: 'Most attention goes one step back.', who: '“it” finds the cat.' }
function Heads() {
  return (
    <Scene<HeadsStatus> load={async () => (await import('../../three/attn/headsScene')).createHeadsScene} label="A staircase of towers for the eleven tokens of the sentence. In one head all high towers stand in the first column, in one they follow the diagonal, and in one the word it has its tower at cat.">
      {(now, act, ready) => {
        const head = now?.head ?? 'first', h = HEADS[head], r = now?.row ?? 0, row = h.rows[r], b = row.indexOf(Math.max(...row))
        return (
          <>
            <h4>Three heads, one sentence</h4>
            <Modes label="Head" options={[['first', 'First'], ['before', 'Before'], ['who', 'Who']]} on={head} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Place in the model</th><td>layer {h.layer}, head {h.head}</td></tr>
                <tr><th>This word looks back</th><td>{WORDS[r]}</td></tr>
                <tr><th>It looks most at</th><td className="good">{WORDS[b]}</td></tr>
                <tr><th>Share</th><td>{row[b].toFixed(2)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? TELL[head] : <>&nbsp;</>}</p>
            <p className="opt-note">Weights read from Qwen2.5-0.5B. The model computes all rows at the same moment; here they appear one after another.</p>
          </>
        )
      }}
    </Scene>
  )
}

const pair = (v: number[]) => `${v[0].toFixed(2)}, ${v[1].toFixed(2)}`
function Shuffle() {
  return (
    <Scene<ShuffleStatus> load={async () => (await import('../../three/attn/shuffleScene')).createShuffleScene} label="Three words, cat, sat and mat, each with an answer of two numbers. The words change places. Without a mask each answer moves along with its word and stays the same. With the causal mask the answers change, because each word now sees other words.">
      {(now, act, ready) => {
        const mode = now?.mode ?? 'free', done = now?.shuffled ?? false
        return (
          <>
            <h4>Shuffle the words</h4>
            <Modes label="Mask" options={[['free', 'No mask'], ['causal', 'Causal mask']]} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>Word</th><th>Before</th><th>After</th></tr></thead>
              <tbody>
                {TRIO.map((t, i) => (
                  <tr key={t.word}><th>{t.word}</th><td>{pair(ANSWER[mode][0][i])}</td><td className={mode === 'free' ? 'good' : ''}>{done ? pair(ANSWER[mode][1][i]) : ' '}</td></tr>
                ))}
              </tbody>
            </table>
            <p className="opt-result">{!done ? <>The words change places</> : mode === 'free' ? <>The same answers, in <b>new places</b></> : <>Every answer changed</>}</p>
            <p className="opt-note">The three-word example. Blue cubes are the vector of a word, the towers are its answer. The order is first cat, sat, mat and then mat, cat, sat.</p>
          </>
        )
      }}
    </Scene>
  )
}

const DO = { whole: 'One word comes in', cut: 'Cut into short pieces', answer: 'Each head finds its own answer', join: 'The answers stand side by side', mix: 'Wo mixes the heads' }
function Split() {
  return (
    <Scene<SplitStatus> load={async () => (await import('../../three/attn/splitScene')).createSplitScene} label="A vector of 8 numbers is cut into pieces for 1, 2 or 4 heads. Each head turns its piece into an answer of the same length. The answers stand side by side as 8 numbers again, and one matrix mixes them. The multiplications for the scores stay 128.">
      {(now, act, ready) => {
        const n = now?.heads ?? 2, step = now?.step ?? 'whole'
        return (
          <>
            <h4>Cut, answer, join, mix</h4>
            <Modes label="Heads" options={[['1', '1 head'], ['2', '2 heads'], ['4', '4 heads']]} on={String(n)} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Numbers for each head</th><td>{8 / n}</td></tr>
                <tr><th>Different patterns</th><td className="good">{n}</td></tr>
                <tr><th>Multiplications for the scores</th><td>128</td></tr>
                <tr><th>Shares to compute</th><td>{16 * n}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{DO[step]}{step === 'mix' && <>: <b>done</b></>}</p>
            <p className="opt-note">Counts for 4 words with 8 numbers each, without a mask. The heights are made up.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Blocks() {
  return (
    <Scene<BlocksStatus> load={async () => (await import('../../three/attn/blocksScene')).createBlocksScene} label="A table of 8 by 8 shares. In one way the whole table of 64 cells stands in memory. In the other way only one block of 16 cells stands there at a time, and a running sum for each row keeps what the blocks gave. Both end with the same sums.">
      {(now, act, ready) => {
        const mode = now?.mode ?? 'table', got = now?.got ?? 0
        return (
          <>
            <h4>A table, or a running sum</h4>
            <Modes label="Way" options={[['table', 'Whole table'], ['blocks', 'In blocks']]} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Cells in memory now</th><td>{now?.held ?? 0}</td></tr>
                <tr><th>Most at one time</th><td className={mode === 'blocks' ? 'good' : ''}>{now?.most ?? 64}</td></tr>
                <tr><th>“it” has collected</th><td>{got.toFixed(2)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? mode === 'table' ? <>All sums ready, 64 cells kept</> : <>The same sums, <b>16 cells</b> at a time</> : <>&nbsp;</>}</p>
            <p className="opt-note">Shares of the first eight words in layer 5, head 5 of Qwen2.5-0.5B. The fourth block holds only the hidden future, so it is skipped.</p>
          </>
        )
      }}
    </Scene>
  )
}

const list = (v: number[]) => `[${v.join(', ')}]`
const MEANS = { query: 'what the word looks for', key: 'what it is', value: 'what it hands over' }, GRIDS = { query: 'Wq', key: 'Wk', value: 'Wv' }
function Qkv() {
  return (
    <Scene<QkvStatus> load={async () => (await import('../../three/attn/qkvScene')).createQkvScene} label="One word with the numbers 1 and 2 stands beside three grids of 2 by 2 numbers. Its first number takes row 1 of a grid once, its second number takes row 2 twice. The taken rows fall on top of each other. The three grids give the query [2, 2], the key [2, 1] and the value [1, 3]. The next word, [2, 1], goes through the same grids and gets other answers.">
      {(now, act, ready) => {
        const mode = now?.mode ?? 'query', landed = now?.landed ?? 0, done = now?.done ?? false, x = mode === 'next' ? OTHER : ONE
        return (
          <>
            <h4>One word, three jobs</h4>
            <Modes label="Grid" options={[['query', 'Query'], ['key', 'Key'], ['value', 'Value'], ['next', 'Next word']]} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            {mode === 'next' ? (
              <table>
                <thead><tr><th>Word</th><th>1: {list(ONE)}</th><th>2: {list(OTHER)}</th></tr></thead>
                <tbody>{JOBS.map((j) => <tr key={j}><th>{j}</th><td>{list(times(ONE, GRID[j]))}</td><td className="good">{done ? list(times(OTHER, GRID[j])) : ' '}</td></tr>)}</tbody>
              </table>
            ) : (
              <table>
                <thead><tr><th>Number of x</th><th>Row of {GRIDS[mode]}</th><th>Taken</th></tr></thead>
                <tbody>
                  {x.map((n, i) => <tr key={i}><th>{n} ×</th><td>{list(GRID[mode][i])}</td><td>{landed >= x.slice(0, i + 1).reduce((a, b) => a + b) ? list(taken(x, GRID[mode])[i]) : ' '}</td></tr>)}
                  <tr><th>Added up</th><td /><td className="good">{done ? list(times(x, GRID[mode])) : ' '}</td></tr>
                </tbody>
              </table>
            )}
            <p className="opt-result">{!done ? <>{x[now?.row ?? 0]} times this row</> : mode === 'next' ? <>The same grids, <b>other answers</b></> : <>The {mode}: <b>{MEANS[mode]}</b></>}</p>
            <p className="opt-note">A number is a pile of cubes. The word and the grids are made up, with 2 numbers for each word. A real model has far larger grids, and it learned them.</p>
          </>
        )
      }}
    </Scene>
  )
}

const percent = (x: number) => `${Math.round(x * 100)}%`
const PAIRS = ['Katze', 'weil', 'sie', 'müde'].map((g) => GERMAN.indexOf(g))
function Bridge() {
  return (
    <Scene<BridgeStatus> load={async () => (await import('../../three/attn/bridgeScene')).createBridgeScene} label="The English sentence stands on the left, its German translation on the right. Each German word sends bows back to the English words, and a tower shows the share of each. Katze looks at cat with 85 percent, sie at it with 63 percent, and müde at tired with 70 percent. The bows of müde and war cross, because the two words stand in the other order.">
      {(now, act, ready) => {
        const mode = now?.mode ?? 'all', at = now?.at ?? 0, done = now?.done ?? false
        const look = CROSS[at].map((share, e) => ({ word: ENGLISH[e], share })).sort((a, b) => b.share - a.share)
        return (
          <>
            <h4>German asks, English answers</h4>
            <Modes label="Word" options={[['all', 'Whole sentence'], ['sie', 'sie'], ['müde', 'müde']]} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            {mode === 'all' && done ? (
              <table><tbody>{PAIRS.map((g) => { const e = CROSS[g].indexOf(Math.max(...CROSS[g])); return <tr key={g}><th>{GERMAN[g]} → {ENGLISH[e]}</th><td className="good">{percent(CROSS[g][e])}</td></tr> })}</tbody></table>
            ) : (
              <table>
                <tbody>
                  <tr><th>Writes now</th><td>{GERMAN[at]}</td></tr>
                  {look.slice(0, 3).map((l, i) => <tr key={i}><th>{['Looks most at', 'Then at', 'Then at'][i]}</th><td className={i === 0 && l.word !== '(end)' ? 'good' : ''}>{l.word} {percent(l.share)}</td></tr>)}
                </tbody>
              </table>
            )}
            <p className="opt-result">{!done ? <>“{GERMAN[at]}” looks back at the English words</> : mode === 'all' ? <>The bows of “müde” and “war” <b>cross</b></> : <>“{GERMAN[at]}” takes most from <b>“{look[0].word}”</b></>}</p>
            <p className="opt-note">Real shares of a small translation model: fifth decoder layer, mean of 8 heads. Bows show shares of 10% or more, in the finished sentence 20% or more. Grey bows go to the end mark, a place to rest.</p>
          </>
        )
      }}
    </Scene>
  )
}

const MOVE = { find: 'finds the same word', step: 'steps one word further', copy: 'brings that word back' }
function Copy() {
  return (
    <Scene<CopyStatus> load={async () => (await import('../../three/attn/copyScene')).createCopyScene} label="The first copy of a list of words stands on the left, the second copy on the right. Each word on the right finds the same word on the left, steps one word further and looks there. The word it finds is the one that comes next. In our sentence, the second cat gives 0.33 to sat and 0.62 to the first word.">
      {(now, act, ready) => {
        const mode = now?.mode ?? 'list', at = now?.at ?? 0, done = now?.done ?? false, step = now?.step ?? 'find'
        const words = mode === 'list' ? LIST.first : AGAIN.first, row = mode === 'list' ? LIST.rows[at] : AGAIN.row
        return (
          <>
            <h4>Find it, step on, copy</h4>
            <Modes label="Text" options={[['list', 'Random words'], ['sentence', 'Our sentence']]} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>The word now</th><td>{words[at]}</td></tr>
                <tr><th>What followed it before</th><td className="good">{words[at + 1]}</td></tr>
                <tr><th>Share for that word</th><td>{step === 'find' ? ' ' : row[at + 1].toFixed(2)}</td></tr>
                {mode === 'sentence' && <tr><th>Share for the first word</th><td>{step === 'find' ? ' ' : row[0].toFixed(2)}</td></tr>}
              </tbody>
            </table>
            <p className="opt-result">{!done ? <>“{words[at]}” {MOVE[step]}</> : mode === 'list' ? <>The place it looks at is <b>always what comes next</b></> : <>The model now gives “sat” <b>{AGAIN.after.toFixed(2)}</b>, and {AGAIN.before.toFixed(3)} the first time</>}</p>
            <p className="opt-note">Real shares of layer 16, head 3 of Qwen2.5-0.5B. This head finds the place. Writing the word is the work of several heads together.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of code/attention/part1.md. Key: the name in {{SCENE:attn_key|caption}}; it starts with attn_. */
export const SCENES: Record<string, () => ReactNode> = { attn_qkv: Qkv, attn_ask: Ask, attn_heads: Heads, attn_shuffle: Shuffle, attn_split: Split, attn_blocks: Blocks, attn_copy: Copy, attn_bridge: Bridge }
