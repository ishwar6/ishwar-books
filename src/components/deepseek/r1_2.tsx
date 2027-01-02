import type { ReactNode } from 'react'
import type { ValleyStatus } from '../../three/deepseek/r1_2_valleyScene'
import type { WeighStatus } from '../../three/deepseek/r1_2_weighScene'
import { estimate, GROUP, NEWS, pushes, SPOTS, surprises, weigh } from '../../three/deepseek/r1_2'
import { Modes, Scene } from '../SceneBox'
import { signed as plus, V32Scene } from './v32_panel'

const signed = (v: number) => (Math.abs(v) < 1e-9 ? '0' : `${v < 0 ? '\u2212' : ''}${Math.abs(v).toFixed(3)}`)

function Weigh() {
  return (
    <Scene<WeighStatus> load={async () => (await import('../../three/deepseek/r1_2_weighScene')).createWeighScene} label="Ten blocks in a row are ten answers of the old model, two right and eight wrong. The depth of a block is its ratio. When the new model gives more chance to the right answer, the two right blocks grow deeper and the eight wrong ones get shorter.">
      {(now, act, ready) => {
        const p = now?.p ?? NEWS[0], w = weigh(p)
        return (
          <>
            <h4>Old answers, new weights</h4>
            <p className="opt-step">The new chance of the right answer</p>
            <Modes label="The new chance of the right answer" options={NEWS.map((v) => [`p${v}`, v.toFixed(2)])} on={`p${p}`} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>Answers</th><th>Ratio</th><th>Weight</th></tr></thead>
              <tbody>
                <tr><th>2 right</th><td>{w.right}</td><td className="good">{(2 * w.right).toFixed(1)}</td></tr>
                <tr><th>8 wrong</th><td>{w.wrong}</td><td>{(8 * w.wrong).toFixed(1)}</td></tr>
                <tr><th>All 10</th><td /><td>{w.all.toFixed(1)}</td></tr>
                <tr><th>Average reward</th><td /><td className="good">{w.reward.toFixed(2)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>&nbsp;</> : p === 0.2 ? 'The two models agree: every ratio is 1.' : p === 0.6 ? 'Right on average, but two answers carry 6 of the 10.' : 'The average reward is that of the new model.'}</p>
            <p className="opt-note">The old model gives the right answer the chance 0.20. The pale floor under each block is ratio 1.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Valley() {
  return (
    <Scene<ValleyStatus> load={async () => (await import('../../three/deepseek/r1_2_valleyScene')).createValleyScene} label="A landscape over two chances of one token, under the policy and under the reference. For Equation 2 it is a valley that touches a flat plane at height zero along the diagonal. For the plain estimate it is a slope that goes through the plane.">
      {(now, act, ready) => {
        const kind = now?.kind ?? 'k3', spot = now?.spot ?? 's55', [, p, ref] = SPOTS.find(([id]) => id === spot)!, v = estimate(kind, p, ref)
        return (
          <>
            <h4>A valley or a slope</h4>
            <Modes label="Estimate" options={[['k3', 'k3, Equation 2'], ['k1', 'k1, plain']]} on={kind} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <p className="opt-step" style={{ marginTop: 10 }}>Policy, reference</p>
            <Modes label="Policy and reference" options={SPOTS.map(([id, a, b]) => [id, `${a}, ${b}`])} on={spot} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>x = reference / policy</th><td>{ref / p}</td></tr>
                <tr><th>k1 = {'\u2212'}log x</th><td>{signed(estimate('k1', p, ref))}</td></tr>
                <tr><th>k3 = x {'\u2212'} log x {'\u2212'} 1</th><td className="good">{signed(estimate('k3', p, ref))}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>&nbsp;</> : p === ref ? 'The models agree: both estimates are 0.' : v < 0 ? 'Below the plane: this sample pays the policy for moving away.' : kind === 'k3' ? 'Above the plane, as everywhere off the diagonal.' : 'Above the plane here, but below it on the other side.'}</p>
            <p className="opt-note">The grey plane is height 0. The line on it marks equal chances. Pink parts lie below 0.</p>
          </>
        )
      }}
    </Scene>
  )
}

const Critic = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/r1_2_criticScene')).createCriticScene} first="l1" title="Surprises add up" group="Lambda"
    label="Three blue posts are the guesses of a critic before three tokens: 0.5, 0.6 and 0.3. A green post is the reward, 1. The steps between the posts are blocks: plus 0.1, minus 0.3 and plus 0.7. The blocks move to the right and stack up to the advantage of the first token."
    options={[['l1', '\u03bb = 1'], ['l95', '\u03bb = 0.95']]}
    rows={(m) => { const s = surprises(m === 'l1' ? 1 : 0.95); return [...s.map((v, i): [string, string] => [`Surprise ${i + 1}, as it counts`, plus(v)]), ['Advantage of token 1', plus(s.reduce((a, b) => a + b, 0)), 'good']] }}
    say={(m) => (m === 'l1' ? 'The middle guesses cancel: 1 \u2212 0.5 = 0.5.' : 'Later surprises shrink, so the early guesses count more.')}
    note="Orange blocks go up, pink ones go down. At λ = 0.95 the second block counts 0.95 times and the third 0.95² times." />
)

const Ring = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/r1_2_ringScene')).createRingScene} first="n1" title="How loud is each answer?" group="Right answers of 16"
    label="Sixteen blocks on a ring around a glass plate. The blocks of right answers rise above the plate and those of wrong answers hang below it. A single right answer towers over fifteen small wrong ones, and a single wrong answer among fifteen right ones hangs just as deep."
    options={['1', '8', '15', '16'].map((n): [string, string] => [`n${n}`, n])}
    rows={(m) => { const n = Number(m.slice(1)), a = pushes(n); return [['Share of right answers', String(n / GROUP)], ['Each right answer', plus(a.right), 'good'], ['Each wrong answer', n < GROUP ? plus(a.wrong) : 'none'], ['Sum of all 16', '0']] }}
    say={(m) => (m === 'n1' ? 'A rare success gets by far the largest push.' : m === 'n8' ? 'Half and half: every push has size 1.' : m === 'n15' ? 'A rare slip is just as loud, downwards.' : 'All the same: the reward gives no push.')}
    note="Rewards of 0 and 1, and a std that divides by 16. With 16 right the code adds a small number below the line, so 0/0 becomes 0." />
)

/** The 3D scenes of the R1 paper pages, source part2.md. Every key starts with ds_r2_. */
export const SCENES: Record<string, () => ReactNode> = { ds_r2_weigh: Weigh, ds_r2_valley: Valley, ds_r2_critic: Critic, ds_r2_ring: Ring }
