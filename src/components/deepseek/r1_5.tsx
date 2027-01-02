import type { ReactNode } from 'react'
import type { SieveStatus } from '../../three/deepseek/r1_5_sieveScene'
import { SIEVES, left, problemsLeft, DOMAINS, MODELS, shareOf } from '../../three/deepseek/r1_5'
import { Modes, Scene } from '../SceneBox'
import { num, V32Scene } from './v32_panel'

const TESTS = ['Finished in 2,048 tokens', 'Right answer', 'One language', 'No long paragraph', 'No code block']

function Sieve() {
  return (
    <Scene<SieveStatus> load={async () => (await import('../../three/deepseek/r1_5_sieveScene')).createSieveScene} label="80 cubes in 10 columns fall through five sieves. The first holds back 38 answers that did not finish, the second 1 wrong answer, the third none, the fourth 1 and the fifth 1. 39 cubes reach the floor, and four columns are empty there.">
      {(now, act, ready) => {
        const level = now?.level ?? 0
        return (
          <>
            <h4>80 answers, five sieves</h4>
            <Modes label="Start" options={[['0', 'From the top'], ['1', 'After the length limit']]} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>Sieve</th><th>Answers left</th><th>Problems left</th></tr></thead>
              <tbody>
                <tr><th>Sampled</th><td>{left(0)}</td><td>{problemsLeft(0)}</td></tr>
                {SIEVES.map((s, i) => <tr key={s}><th>{TESTS[i]}</th><td className={level === SIEVES.length && i === SIEVES.length - 1 ? 'good' : ''}>{level > i ? left(i + 1) : '\u2026'}</td><td>{level > i ? problemsLeft(i + 1) : '\u2026'}</td></tr>)}
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? '39 of 80 kept. Four problems have no answer left.' : <>&nbsp;</>}</p>
            <p className="opt-note">Our run of DeepSeek-R1-Distill-Qwen-1.5B. Each column is one problem, with 8 answers. Pink cubes stay on the sieve that stopped them.</p>
          </>
        )
      }}
    </Scene>
  )
}

const Stages = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/r1_5_mapScene')).createMapScene} first="s4" title="What each stage moved" group="After stage"
    label="Five balls in a box with three axes: IF-Eval to the right, AIME 2024 upwards and AlpacaEval 2.0 to the back. A green path joins Dev-1, Dev-2, Dev-3 and R1. R1-Zero is a separate violet ball, high on AIME and low on the other two."
    options={['1', '2', '3', '4'].map((n): [string, string] => [`s${n}`, n])}
    rows={(m) => { const [name, a, b, d] = MODELS[Number(m[1])], z = MODELS[0]; return [['Model', `${name} (R1-Zero)`, 'opt-words'], ['AIME 2024', `${b.toFixed(1)} (${z[2]})`], ['IF-Eval', `${a.toFixed(1)} (${z[1]})`], ['AlpacaEval 2.0', `${d} (${z[3]})`]] }}
    say={(m) => (m === 's1' ? 'Good at instructions, behind on AIME.' : m === 's2' ? 'RL on reasoning lifts AIME.' : m === 's3' ? 'Retrained on 800k: up and to the right.' : 'RL on all prompts: most of the move is to the back.')}
    note="The path joins models, not one set of weights: stage 3 starts again from DeepSeek-V3-Base. R1-Zero is a separate branch." />
)

const Volume = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/r1_5_volumeScene')).createVolumeScene} first="tokens" title="Samples are not tokens" group="Height of the blocks"
    label="Four blocks: maths, code, a thin one for STEM and logic, and general. The width is the number of samples. With equal heights the general block holds 22.1 percent of the space. With the mean length as the height it becomes flat and holds 5.9 percent."
    options={[['samples', 'All the same'], ['tokens', 'Mean length']]}
    rows={(m) => DOMAINS.map(([name, , l], i) => [`${name}${m === 'tokens' ? `, ${num(Math.round(l))} tokens each` : ''}`, `${(shareOf(i, m === 'tokens') * 100).toFixed(1)}%`, name === 'General' ? 'good' : undefined])}
    say={(m) => (m === 'samples' ? 'Space = share of the samples.' : 'Space = share of the tokens: general text almost goes away.')}
    note="From the long version's Table 5. STEM and logic together are what is left of the two totals." />
)

/** The 3D scenes of the R1 paper pages, source part5.md. Every key starts with ds_r5_. */
export const SCENES: Record<string, () => ReactNode> = { ds_r5_sieve: () => <Sieve />, ds_r5_map: Stages, ds_r5_volume: Volume }
