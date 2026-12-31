import type { ReactNode } from 'react'
import type { CostStatus } from '../../three/deepseek/p5_costScene'
import type { PickStatus } from '../../three/deepseek/p5_pickScene'
import { C_IDX, C_MAIN, cost, CTX, K, TOY, work } from '../../three/deepseek/p5'
import { Modes, Scene } from '../SceneBox'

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

/** The 3D scenes of DeepSeek Part 5. Key: the name in {{SCENE:key|caption}}; every key starts with ds_p5_. */
export const SCENES: Record<string, () => ReactNode> = { ds_p5_pick: Pick, ds_p5_cost: Cost }
