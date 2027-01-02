import type { ReactNode } from 'react'
import type { SamplesStatus } from '../../three/deepseek/r1_6_samplesScene'
import { DRAWS, loss, NAMES, SIZES, STUDENT, TEACHER, WORD, countOf, RUNS } from '../../three/deepseek/r1_6'
import { Modes, Scene } from '../SceneBox'
import { num, V32Scene } from './v32_panel'

function Samples() {
  return (
    <Scene<SamplesStatus> load={async () => (await import('../../three/deepseek/r1_6_samplesScene')).createSamplesScene} label="Three tall frames show the probabilities that the teacher gives to the tokens A, B and C: 0.7, 0.2 and 0.1. Sampled tokens pile up inside the frames. With 10 tokens the piles miss the frames. With 1,000 tokens they fill them almost exactly.">
      {(now, act, ready) => {
        const n = now?.n ?? 10, c = DRAWS[n]
        return (
          <>
            <h4>Copy the text, get the list</h4>
            <Modes label="Sampled tokens" options={SIZES.map((v) => [String(v), v.toLocaleString('en-US')])} on={String(n)} pick={(m) => act((x) => x.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>Token</th><th>Teacher</th><th>Share sampled</th><th>Loss of one</th></tr></thead>
              <tbody>
                {NAMES.map((t, i) => <tr key={t}><th>{t}</th><td>{TEACHER[i]}</td><td>{(c[i] / n).toFixed(3)}</td><td>{(-Math.log(STUDENT[i])).toFixed(3)}</td></tr>)}
                <tr><th>Mean loss</th><td>{WORD.toFixed(3)}</td><td className="good">{loss(c).toFixed(3)}</td><td /></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? `${n.toLocaleString('en-US')} sampled tokens: ${loss(c).toFixed(3)}. The full list: ${WORD.toFixed(3)}.` : <>&nbsp;</>}</p>
            <p className="opt-note">A frame is the teacher's probability, a pile is the share of the samples. The student gives 0.5, 0.3 and 0.2. One fixed random draw (r1_part6_maths.py).</p>
          </>
        )
      }}
    </Scene>
  )
}

const mean = (run: string) => RUNS[run].tokens.reduce((a, b) => a + b, 0) / RUNS[run].tokens.length
const Cap = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/r1_6_capScene')).createCapScene} first="distilled" title="Who reaches the end in time?" group="Model"
    label="Sixty-four towers in 16 rows of 4 grow under a glass plate, the limit of 2,048 tokens. A tower that stops below the plate is a finished answer, green if it is right and orange if it is wrong. A tower that reaches the plate turns pink: the answer was cut off."
    options={[['base', 'Base model'], ['distilled', 'Distilled']]}
    rows={(m) => [['Finished and right', countOf(m, '1'), 'good'], ['Finished and wrong', countOf(m, '0')], ['Cut off', countOf(m, 'c'), 'bad'], ['Mean tokens', num(Math.round(mean(m)))]]}
    say={(m) => (m === 'base' ? 'Short right answers, some wrong ones, and many that were cut off.' : 'Every answer that ended is right. The limit takes the rest.')}
    note="Our own run: 16 problems from left to right, 4 answers to each from front to back. Under our rule a cut answer counts as wrong." />
)

/** The 3D scenes of the R1 paper pages, source part6.md. Every key starts with ds_r6_. */
export const SCENES: Record<string, () => ReactNode> = { ds_r6_samples: Samples, ds_r6_cap: Cap }
