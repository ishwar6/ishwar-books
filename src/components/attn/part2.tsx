import type { ReactNode } from 'react'
import type { RopeStatus } from '../../three/attn/ropeScene'
import type { StoreStatus } from '../../three/attn/storeScene'
import { score, STEP, STORE, TEXT } from '../../three/attn/part2'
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

/** The 3D scenes of Attention Part 2. Key: the name in {{SCENE:attn_key|caption}}; it starts with attn_. */
export const SCENES: Record<string, () => ReactNode> = { attn_store: Store, attn_rope: Rope }
