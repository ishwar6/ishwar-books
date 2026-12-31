import type { ReactNode } from 'react'
import type { AskStatus } from '../../three/attn/askScene'
import type { HeadsStatus } from '../../three/attn/headsScene'
import { ASK, HEADS, MIX, SCORE, SHARE, WORDS } from '../../three/attn/part1'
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

/** The 3D scenes of Attention Part 1. Key: the name in {{SCENE:attn_key|caption}}; it starts with attn_. */
export const SCENES: Record<string, () => ReactNode> = { attn_ask: Ask, attn_heads: Heads }
