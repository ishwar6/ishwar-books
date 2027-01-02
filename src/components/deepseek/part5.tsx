import type { ReactNode } from 'react'
import type { CostStatus } from '../../three/deepseek/p5_costScene'
import type { PickStatus } from '../../three/deepseek/p5_pickScene'
import { C_IDX, C_MAIN, cost, CTX, K, TOY, work } from '../../three/deepseek/p5'
import { Modes, Scene } from '../SceneBox'
import { far, LEARN, TARGET } from '../../three/deepseek/p_sums'
import { V32Scene, signed } from './v32_panel'

const n = (v: number) => v.toLocaleString('en')
const f1 = (v: number) => v.toLocaleString('en', { minimumFractionDigits: 1, maximumFractionDigits: 1 })
const FULL = work(0, TOY.tokens), DSA = work(TOY.tokens, TOY.keep)

function Pick() {
  return (
    <Scene<PickStatus> load={async () => (await import('../../three/deepseek/p5_pickScene')).createPickScene} label={`A row of ${TOY.tokens} earlier tokens and one new token. With DSA a thin plate, the indexer, passes over the row and gives every token a height, its score. Then the ${TOY.keep} highest tokens rise, and only they are read by the 128 heads. With full attention all ${TOY.tokens} tokens rise and are read.`}>
      {(now, act, ready) => {
        const mode = now?.mode ?? 'dsa', scored = now?.scored ?? 0, read = now?.read ?? 0, full = mode === 'full'
        return (
          <>
            <h4>Which tokens get read?</h4>
            <Modes label="Attention" options={[['dsa', 'DSA'], ['full', 'Full attention']]} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Scored by the indexer</th><td>{scored} of {TOY.tokens}</td></tr>
                <tr><th>Read by the 128 heads</th><td className={full ? 'bad' : 'good'}>{read} of {TOY.tokens}</td></tr>
                <tr><th>Multiply-adds, one layer</th><td>{n(work(scored, read))}</td></tr>
                <tr><th>V3.2 at 128K reads</th><td>{full ? '131,072' : n(K)} of 131,072</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>&nbsp;</> : full ? 'Every token is read by all 128 heads.' : `${(FULL / DSA).toFixed(1)} times less work, and the ${TOY.keep} can be anywhere.`}</p>
            <p className="opt-note">A toy with {TOY.tokens} earlier tokens and k = {TOY.keep}. The heights are invented scores. The costs are the real ones of one layer of DeepSeek-V3.2: {n(C_IDX)} multiply-adds to score a token and {n(C_MAIN)} to read it.</p>
          </>
        )
      }}
    </Scene>
  )
}

const SAY = { decode: '13.4 times less at 128K. The indexer is now the larger part.', prefill: '3.3 times less at 128K. At 8K, DSA costs more.' }
function Cost() {
  return (
    <Scene<CostStatus> load={async () => (await import('../../three/deepseek/p5_costScene')).createCostScene} label="Three rows of columns along the context length, from 0 to 128K tokens, with heights to scale. The back row is full attention and it grows far above the others. The middle row is DSA, with the indexer below and the selected tokens on top. The front row is the rest of the model.">
      {(now, act, ready) => {
        const mode = now?.mode ?? 'decode', at = now?.at ?? -1, L = CTX[Math.max(0, at)], v = cost(mode, L), unit = mode === 'decode' ? 'GFLOP' : 'TFLOP', on = at >= 0
        return (
          <>
            <h4>Full against sparse, to scale</h4>
            <Modes label="Phase" options={[['decode', 'One new token'], ['prefill', 'A whole prompt']]} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Context</th><td>{on ? `${n(L)} tokens` : '0'}</td></tr>
                <tr><th>Full attention</th><td className="bad">{on ? `${f1(v.full)} ${unit}` : ''}</td></tr>
                <tr><th>DSA: indexer + selected</th><td className="good">{on ? `${f1(v.idx)} + ${f1(v.main)} = ${f1(v.idx + v.main)}` : ''}</td></tr>
                <tr><th>Rest of the model</th><td>{on ? `${f1(v.rest)} ${unit}` : ''}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? SAY[mode] : <>&nbsp;</>}</p>
            <p className="opt-note">Our count of the attention core in all 61 layers, from the published sizes of DeepSeek-V3.2. {mode === 'decode' ? 'Full attention here is MLA in MQA mode.' : 'Full attention here is MLA in MHA mode, the cheaper form for a prompt.'} It is a count of operations, not a measured time.</p>
          </>
        )
      }}
    </Scene>
  )
}

const TEACH_SAY: Record<string, string> = {
  n0: 'The indexer starts beside the teacher. Token 1 has too little, so its score will go up.',
  n1: 'One step: token 1 gains, and the other two lose.',
  n5: 'The slope gets flatter near the goal, so the steps get shorter.',
  n20: 'The shares are almost equal to the teacher\u2019s, and the push is almost 0.',
}
const Teach = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/p5_teachScene')).createTeachScene} first="n0" title="Down to the teacher" group="Training steps"
    label="A bowl over a triangle. At each corner one of three tokens gets the whole share. The lowest point is the teacher, with the shares 0.7, 0.2 and 0.1. A ball starts at 0.5, 0.3 and 0.2 and rolls down to it, step by step."
    options={[['n0', 'Start'], ['n1', '1'], ['n5', '5'], ['n20', '20']]}
    rows={(m) => { const q = LEARN[Number(m.slice(1))]; return [['Teacher', TARGET.join(', ')], ['Indexer', q.map((v) => v.toFixed(3)).join(', ')], ['Slope for token 1', signed(q[0] - TARGET[0])], ['Distance (KL)', m === 'n20' ? 'below 0.0001' : far(q).toFixed(4), 'good']] }}
    say={(m) => TEACH_SAY[m]}
    note="Each point of the triangle is one way to share 1 between three tokens; at a corner one token has it all. The bowl shows the KL distance, pressed together near the top. The steps are our own sum, with a step size of 1." />
)

const THREE: Record<string, { keys: string; say: string }> = {
  cmp: { keys: '8,192 / 16 = 512', say: 'One summary for every 16 tokens: the whole text, without its details.' },
  slc: { keys: '16 \u00d7 64 = 1,024', say: 'Sixteen blocks are read word by word. The summaries chose 13 of them.' },
  win: { keys: '512', say: 'The newest 512 tokens, always read in full.' },
  all: { keys: '2,048', say: 'All three together. Full attention would read four times as many keys.' },
}
const Three = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/p5_threeScene')).createThreeScene} first="cmp" title="Three ways to look back" group="Branch"
    label="A floor of 128 tiles, each a block of 64 tokens. Compression puts a small card above every tile. Selection raises 16 tiles: the first, the two newest and 13 others. The window raises the last 8 tiles. The last state shows all three at once."
    options={[['cmp', 'Compression'], ['slc', 'Selection'], ['win', 'Window'], ['all', 'All three']]}
    rows={(m) => [['Tokens in the text', '8,192'], ['Keys that are read', THREE[m].keys, 'good'], ['Keys for full attention', '8,192']]}
    say={(m) => THREE[m].say}
    note="One tile is one selection block of 64 tokens. One floating card stands for its 4 summaries. The places of the 13 chosen blocks are an example." />
)

/** The 3D scenes of DeepSeek Part 5. Key: the name in {{SCENE:key|caption}}; every key starts with ds_p5_. */
export const SCENES: Record<string, () => ReactNode> = { ds_p5_pick: Pick, ds_p5_cost: Cost, ds_p5_teach: Teach, ds_p5_three: Three }
