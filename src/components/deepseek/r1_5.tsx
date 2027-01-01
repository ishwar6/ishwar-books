import type { ReactNode } from 'react'
import type { SieveStatus } from '../../three/deepseek/r1_5_sieveScene'
import { SIEVES, left, problemsLeft } from '../../three/deepseek/r1_5'
import { Modes, Scene } from '../SceneBox'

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

/** The 3D scenes of the R1 paper pages, source part5.md. Every key starts with ds_r5_. */
export const SCENES: Record<string, () => ReactNode> = { ds_r5_sieve: () => <Sieve /> }
