import type { ReactNode } from 'react'
import type { AdvantageStatus } from '../../three/deepseek/p10_advantageScene'
import type { ClipStatus } from '../../three/deepseek/p10_clipScene'
import type { LowrankStatus } from '../../three/deepseek/p10_lowrankScene'
import type { ShadowStatus } from '../../three/deepseek/p10_shadowScene'
import type { SlopeStatus } from '../../three/deepseek/p10_slopeScene'
import type { SoftmaxStatus } from '../../three/deepseek/p10_softmaxScene'
import { A, ARROWS, EPS, FIRST, GROUPS, Q, RATES, RATIOS, STEPS, V3, advantage, clip, dot, full, len, loss, scores, softmax, strips, term, walk } from '../../three/deepseek/p10'
import { Modes, Scene } from '../SceneBox'
import { pairs } from '../../three/deepseek/p_sums'
import { V32Scene } from './v32_panel'

const signed = (v: number, d = 3) => `${v > 0 ? '+' : v < 0 ? '\u2212' : ''}${Math.abs(v).toFixed(d)}`

function Softmax() {
  return (
    <Scene<SoftmaxStatus> load={async () => (await import('../../three/deepseek/p10_softmaxScene')).createSoftmaxScene} label="Three bars show the shares that softmax gives to three scores. When the first score rises, its bar grows and the other two shrink. A fourth column stacks the three shares and always has the same height, 1.">
      {(now, act, ready) => {
        const a = now?.a ?? 2, z = scores(a), e = z.map(Math.exp), p = softmax(z)
        return (
          <>
            <h4>Scores to shares</h4>
            <p className="opt-step">First score</p>
            <Modes label="First score" options={FIRST.map((v) => [String(v), v < 0 ? `\u2212${-v}` : String(v)])} on={String(a)} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>Score</th><th>e to the score</th><th>Share</th></tr></thead>
              <tbody>
                {z.map((v, i) => <tr key={i}><th>{v < 0 ? `\u2212${-v}` : v}</th><td>{e[i].toFixed(3)}</td><td className={i === 0 ? 'good' : ''}>{p[i].toFixed(3)}</td></tr>)}
                <tr><th>Sum</th><td>{e.reduce((s, v) => s + v, 0).toFixed(3)}</td><td>1.000</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? `One more point for the first score multiplies its e-value by 2.718.` : <>&nbsp;</>}</p>
            <p className="opt-note">The other two scores stay at 1 and 0. Each share is its e-value divided by the sum of the three.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Lowrank() {
  return (
    <Scene<LowrankStatus> load={async () => (await import('../../three/deepseek/p10_lowrankScene')).createLowrankScene} label="A grid of 6 by 6 numbers. It is replaced by a tall strip on its left and a wide strip above it. At rank 1 the two strips hold 12 numbers, at rank 2 they hold 24, and at rank 3 they hold 36, as many as the grid.">
      {(now, act, ready) => {
        const rank = now?.rank ?? 0, two = strips(rank)
        return (
          <>
            <h4>One grid or two strips?</h4>
            <Modes label="Rank" options={[['0', 'Full grid'], ['1', 'Rank 1'], ['2', 'Rank 2'], ['3', 'Rank 3']]} on={String(rank)} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Full grid, 6 × 6</th><td>{full}</td></tr>
                <tr><th>Two strips, 6 × {rank || 'r'} + {rank || 'r'} × 6</th><td className={rank && two < full ? 'good' : ''}>{rank ? two : '\u2026'}</td></tr>
                <tr><th>Numbers that pass through the middle</th><td>{rank || 6}</td></tr>
                <tr><th>DeepSeek-V3 keys, direct</th><td>{V3.direct.toLocaleString('en-US')}</td></tr>
                <tr><th>DeepSeek-V3 keys, rank 512</th><td className="good">{V3.two.toLocaleString('en-US')}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>&nbsp;</> : rank === 0 ? 'Every input number meets every output number.' : rank === 3 ? '36 against 36: at half the side, nothing is saved.' : `${two} numbers in place of ${full}. The input must fit through ${rank}.`}</p>
            <p className="opt-note">The V3 rows count the matrix from the 7,168 numbers of a token to its 128 keys of 128 numbers, our count from the config.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Advantage() {
  return (
    <Scene<AdvantageStatus> load={async () => (await import('../../three/deepseek/p10_advantageScene')).createAdvantageScene} label="Four bars are the rewards of four answers to one question. A flat sheet lies at the mean of the four. Bars above the sheet get a positive advantage, bars below it a negative one, and bars at the sheet get zero.">
      {(now, act, ready) => {
        const r = now?.r ?? GROUPS[0][1], { mean, std, adv } = advantage(r), id = GROUPS.find(([, g]) => g.join() === r.join())?.[0]
        return (
          <>
            <h4>Reward minus the group mean</h4>
            <Modes label="Group" options={GROUPS.map(([g, v]) => [`g${g}`, v.join(', ')])} on={id ? `g${id}` : undefined} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <p className="opt-step" style={{ marginTop: 10 }}>Or change one reward</p>
            <Modes label="Change one reward" options={r.map((_, i) => [`t${i}`, `Answer ${i + 1}`])} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>Answer</th><th>Reward</th><th>Advantage</th></tr></thead>
              <tbody>
                {r.map((v, i) => <tr key={i}><th>{i + 1}</th><td>{v}</td><td className={adv[i] > 0 ? 'good' : ''}>{std ? signed(adv[i]) : '0'}</td></tr>)}
                <tr><th>Mean, std</th><td>{mean.toFixed(2)}</td><td>{std.toFixed(4)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.judged ? <>&nbsp;</> : std ? 'The advantages add up to 0.' : 'All the same: the std is 0, and the reward pushes nobody.'}</p>
            <p className="opt-note">A reward is 0, 1 or 2: one point for the right result in a box and one for the right format, as on the R1 page. The std divides by 4.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Clip() {
  return (
    <Scene<ClipStatus> load={async () => (await import('../../three/deepseek/p10_clipScene')).createClipScene} label="A surface over two axes, the probability ratio and the advantage. For a good token the surface rises with the ratio and then goes flat above 1 plus epsilon. For a bad token it is flat below 1 minus epsilon and falls above it. A ball marks one token and moves along the surface.">
      {(now, act, ready) => {
        const rho = now?.rho ?? 1, good = now?.good ?? true, eps = now?.eps ?? 0.2, a = good ? A : -A
        const plain = rho * a, cut = clip(rho, eps) * a, flat = good ? rho > 1 + eps : rho < 1 - eps
        return (
          <>
            <h4>Where the push stops</h4>
            <Modes label="Token" options={[['a+', 'Good, +1.414'], ['a-', 'Bad, \u22121.414']]} on={good ? 'a+' : 'a-'} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <p className="opt-step" style={{ marginTop: 10 }}>Ratio</p>
            <Modes label="Ratio" options={RATIOS.map((v) => [`r${v}`, v.toFixed(1)])} on={`r${rho}`} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <p className="opt-step" style={{ marginTop: 10 }}>Epsilon</p>
            <Modes label="Epsilon" options={EPS.map((v) => [`e${v}`, String(v)])} on={`e${eps}`} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Ratio × advantage</th><td>{signed(plain)}</td></tr>
                <tr><th>Clipped ratio ({clip(rho, eps).toFixed(1)}) × advantage</th><td>{signed(cut)}</td></tr>
                <tr><th>The smaller of the two</th><td className="good">{signed(term(rho, a, eps))}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>&nbsp;</> : flat ? 'Flat here: more push earns nothing.' : 'The surface still slopes: the push goes on.'}</p>
            <p className="opt-note">Orange marks the flat parts. The advantage ±1.414 is the one of the group with rewards 2, 1, 1 and 0.</p>
          </>
        )
      }}
    </Scene>
  )
}

const list = (v: number[]) => `(${v.map((x) => (x < 0 ? `\u2212${-x}` : x)).join(', ')})`
const plainNumber = (v: number) => `${v < 0 ? '\u2212' : ''}${Number.isInteger(v) ? Math.abs(v) : Math.abs(v).toFixed(3)}`

function Shadow() {
  return (
    <Scene<ShadowStatus> load={async () => (await import('../../three/deepseek/p10_shadowScene')).createShadowScene} label="Two arrows in space start at one point. A dashed line falls from the tip of k at a right angle onto the line of q, and the part of that line between the centre and the foot is the shadow of k. The dot product is the length of q times the length of the shadow.">
      {(now, act, ready) => {
        const id = now?.id ?? 'near', k = ARROWS.find(([n]) => n === id)![2], score = dot(Q, k)
        return (
          <>
            <h4>The dot product is a shadow</h4>
            <p className="opt-step">Arrow k</p>
            <Modes label="Arrow k" options={ARROWS.map(([n, text]) => [n, text])} on={id} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>q, length {len(Q)}</th><td>{list(Q)}</td></tr>
                <tr><th>k, length {len(k)}</th><td>{list(k)}</td></tr>
                <tr><th>Multiply and add</th><td>{plainNumber(score)}</td></tr>
                <tr><th>{len(Q)} × shadow {plainNumber(score / len(Q))}</th><td className="good">{plainNumber(score)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>&nbsp;</> : score === 0 ? 'A right angle: no shadow, score 0.' : score < 0 ? 'The shadow falls on the far side: a score below 0.' : id === 'long' ? 'Twice as long, so twice the shadow and twice the score.' : 'Both ways give the same score.'}</p>
            <p className="opt-note">Green is the shadow of k on the line of q. The dashed line meets that line at a right angle.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Slope() {
  return (
    <Scene<SlopeStatus> load={async () => (await import('../../three/deepseek/p10_slopeScene')).createSlopeScene} label="A curved surface shows the loss for every pair of scores. It is high where the score of the right token is low, and it goes down and gets flat where that score is high. A ball walks down the surface, one training step at a time.">
      {(now, act, ready) => {
        const n = now?.n ?? 1, eta = now?.eta ?? 1, z = walk(n, eta)[n], p = softmax(z)
        return (
          <>
            <h4>Training steps on the loss</h4>
            <p className="opt-step">Steps made</p>
            <Modes label="Steps made" options={STEPS.map((v) => [`n${v}`, String(v)])} on={`n${n}`} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <p className="opt-step" style={{ marginTop: 10 }}>Learning rate</p>
            <Modes label="Learning rate" options={RATES.map((v) => [`e${v}`, String(v)])} on={`e${eta}`} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>Token</th><th>Score</th><th>Share</th><th>Slope</th></tr></thead>
              <tbody>
                {z.map((v, i) => <tr key={i}><th>{i + 1}{i ? '' : ', right'}</th><td>{signed(v)}</td><td className={i ? '' : 'good'}>{p[i].toFixed(3)}</td><td>{signed(p[i] - (i ? 0 : 1))}</td></tr>)}
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? `Loss ${loss(z).toFixed(3)}, from 0.408 at the start.` : <>&nbsp;</>}</p>
            <p className="opt-note">The start is the example of the page: scores 2, 1 and 0. Only differences count, so the floor shows score 1 and score 2, both measured from score 3.</p>
          </>
        )
      }}
    </Scene>
  )
}

const Pairs = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/p10_pairsScene')).createPairsScene} first="a8" title="From a full triangle to two in a row" group="Attention and length"
    label="A triangle of tiles. Each row is a new token, and each tile in it is an older token or the token itself. With plain attention all tiles are raised: 36 for 8 tokens and 136 for 16. With a top-2 at most two tiles in each row are raised: 15 and 31."
    options={[['a8', 'All, 8 tokens'], ['k8', 'Top 2, 8'], ['a16', 'All, 16'], ['k16', 'Top 2, 16']]}
    rows={(m) => { const n = Number(m.slice(1)); return [['Tokens', n], ['Pairs, all', pairs(n), m[0] === 'a' ? 'bad' : undefined], ['Pairs, top 2', pairs(n, 2), m[0] === 'k' ? 'good' : undefined]] }}
    say={(m) => ({ a8: 'Every token reads itself and everything before it.', k8: 'At most two tiles in each row are left.', a16: 'Twice the text, almost four times the pairs.', k16: 'Twice the text, about twice the pairs.' })[m]}
    note="Which two tiles win is only an example here. The scorer must still look at every flat tile, but that look is much cheaper." />
)

/** The 3D scenes of the six maths pages (source part 10). Key: the name in {{SCENE:key|caption}}; every key starts with ds_p10_. */
export const SCENES: Record<string, () => ReactNode> = { ds_p10_shadow: Shadow, ds_p10_softmax: Softmax, ds_p10_slope: Slope, ds_p10_lowrank: Lowrank, ds_p10_advantage: Advantage, ds_p10_clip: Clip, ds_p10_pairs: Pairs }
