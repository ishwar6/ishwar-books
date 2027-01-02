import type { ReactNode } from 'react'
import type { TemperStatus } from '../../three/deepseek/r1_1TemperScene'
import { cut, LOGITS, probs, TEMPS, TOKENS, right, wins } from '../../three/deepseek/r1_1'
import { Modes, Scene } from '../SceneBox'
import { V32Scene } from './v32_panel'

function Temper() {
  return (
    <Scene<TemperStatus> load={async () => (await import('../../three/deepseek/r1_1TemperScene')).createTemperScene} label="A field of bars: four tokens from left to right and six temperatures from front to back. At a low temperature one bar is tall and the others are almost flat. At a high temperature the four bars are close in height. Top-p removes the smallest bars.">
      {(now, act, ready) => {
        const t = TEMPS[now?.row ?? 5], on = now?.cut ?? false, p = probs(t), q = cut(p), kept = q.filter(Boolean).length
        return (
          <>
            <h4>From sharp to flat</h4>
            <p className="opt-step">Temperature</p>
            <Modes label="Temperature" options={TEMPS.map((v) => [`t${v}`, String(v)])} on={`t${t}`} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <p className="opt-step" style={{ marginTop: 10 }}>Top-p</p>
            <Modes label="Top-p" options={[['p0', 'Off'], ['p1', '0.95']]} on={on ? 'p1' : 'p0'} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>Token</th><th>Logit</th><th>Softmax</th><th>After top-p</th></tr></thead>
              <tbody>
                {TOKENS.map((k, i) => <tr key={k}><th>{k}</th><td>{LOGITS[i] < 0 ? `\u2212${-LOGITS[i]}` : LOGITS[i]}</td><td>{p[i].toFixed(3)}</td><td className={on ? 'good' : ''}>{!on ? 'off' : q[i] ? q[i].toFixed(3) : 'cut'}</td></tr>)}
              </tbody>
            </table>
            <p className="opt-result">{on ? `Top-p keeps ${kept} of 4 tokens at this temperature.` : `The first token is ${(p[0] / p[1]).toFixed(2)} times as likely as the second.`}</p>
            <p className="opt-note">The logits never change. The paper samples with a temperature of 0.6 and top-p 0.95.</p>
          </>
        )
      }}
    </Scene>
  )
}

const Paths = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/r1_1_pathsScene')).createPathsScene} first="p0.6" title="Five samples, one vote" group="Chance that one sample is right"
    label="A triangle of pegs with five levels. Thirty-two balls fall through it, one for each order of five right or wrong samples. Below, six bars show the chance of 0 to 5 right samples. The bars for 3, 4 and 5 are green and win the vote."
    options={[['p0.6', '0.6'], ['p0.4', '0.4']]}
    rows={(m) => { const p = Number(m.slice(1)); return [['One sample right', p], ...[3, 4, 5].map((j): [string, string] => [`${j} of 5 right`, right(j, p).toFixed(4)]), ['The vote is right', wins(p).toFixed(3), p > 0.5 ? 'good' : 'bad']] }}
    say={(m) => (m === 'p0.6' ? 'The vote lifts 60% to 68%.' : 'Now the vote is worse than one sample: 32% against 40%.')}
    note="The hardest case: all wrong answers agree. A step to the right is a right sample. A thicker line is a more likely step. The digits under the bars count the right samples." />
)

/** The 3D scenes of the R1 paper pages, source part1.md. Every key starts with ds_r1_. */
export const SCENES: Record<string, () => ReactNode> = { ds_r1_temper: Temper, ds_r1_paths: Paths }
