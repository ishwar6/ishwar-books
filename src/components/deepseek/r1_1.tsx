import type { ReactNode } from 'react'
import type { TemperStatus } from '../../three/deepseek/r1_1TemperScene'
import { cut, LOGITS, probs, TEMPS, TOKENS } from '../../three/deepseek/r1_1'
import { Modes, Scene } from '../SceneBox'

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

/** The 3D scenes of the R1 paper pages, source part1.md. Every key starts with ds_r1_. */
export const SCENES: Record<string, () => ReactNode> = { ds_r1_temper: Temper }
