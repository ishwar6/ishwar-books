import type { ReactNode } from 'react'
import type { DiagonalStatus } from '../../three/attn/diagonalScene'
import { BETA, DRAW, MEASURED, onDiagonal, PLACES, SCORES, shares, SIZES, softmax, spread, spreadOf, TAU, type Beta, type Heat, type Mark, type Size } from '../../three/attn/part6'
import type { ProjectStatus } from '../../three/attn/projectScene'
import type { SharesStatus } from '../../three/attn/sharesScene'
import type { SpreadStatus } from '../../three/attn/spreadScene'
import { Modes, Scene } from '../SceneBox'

const HEATS: [Heat, string][] = [['cold', '¼'], ['one', '1'], ['hot', '5']]
const FEEL: Record<Heat, string> = { cold: 'Almost everything goes to word 1.', one: 'Word 1 leads, and the others count.', hot: 'The three shares are nearly equal.' }
function Shares() {
  return (
    <Scene<SharesStatus> load={async () => (await import('../../three/attn/sharesScene')).createSharesScene} label="Three axes, one for the share of each word. All lists of shares lie on the triangle between the ends of the axes. With the scores 2, 1 and 0, a low temperature puts the point near the corner of word 1, and a high temperature moves it to the centre.">
      {(now, act, ready) => {
        const heat = now?.heat ?? 'one', a = shares(TAU[heat])
        return (
          <>
            <h4>Where softmax lands</h4>
            <Modes label="Temperature" options={HEATS} on={heat} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>Word</th><th>Score</th><th>Share</th></tr></thead>
              <tbody>{a.map((x, k) => <tr key={k}><th>word {k + 1}</th><td>{SCORES[k]}</td><td className={k === 0 ? 'good' : ''}>{x < 0.0005 ? '< 0.001' : x.toFixed(3)}</td></tr>)}</tbody>
            </table>
            <p className="opt-result">{now?.done ? <>Like looking at <b>{spread(a).toFixed(2)}</b> words</> : <>&nbsp;</>}</p>
            <p className="opt-note">{FEEL[heat]} The orange curve holds every temperature. The last line is e to the power of the entropy.</p>
          </>
        )
      }}
    </Scene>
  )
}

const two = (x: number) => x.toFixed(2).replace('-', '−')
function Diagonal() {
  return (
    <Scene<DiagonalStatus> load={async () => (await import('../../three/attn/diagonalScene')).createDiagonalScene} label="A field of towers: one for each place of the query and each place of the key. With turned arrows, all towers on a diagonal have the same height. With added waves, their heights differ.">
      {(now, act, ready) => {
        const way: Mark = now?.way ?? 'turn', [low, high] = onDiagonal(way)
        return (
          <>
            <h4>One query, one key, {PLACES} places</h4>
            <Modes label="Position" options={[['add', 'Added'], ['turn', 'Turned']]} on={way} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Distance</th><td>2 places</td></tr>
                <tr><th>Lowest score</th><td>{now?.done ? two(low) : ' '}</td></tr>
                <tr><th>Highest score</th><td className={way === 'turn' ? 'good' : ''}>{now?.done ? two(high) : ' '}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>&nbsp;</> : way === 'turn' ? <>Only the distance counts</> : <>The place counts too</>}</p>
            <p className="opt-note">Query and key are both (1, 0), and one step is 30°. Green: every pair that is 2 places apart. Pink: a score below 0.</p>
          </>
        )
      }}
    </Scene>
  )
}

const BETAS: [Beta, string][] = [['half', '½'], ['one', '1'], ['two', '2']]
const DOES: Record<Beta, string> = { half: 'Half of the old content is left', one: 'This direction is empty', two: 'The correction went too far' }
function Project() {
  return (
    <Scene<ProjectStatus> load={async () => (await import('../../three/attn/projectScene')).createProjectScene} label="A ball of dots and one key. At one half, the ball is squeezed to half its height along the key. At 1 it is a flat disc at a right angle to the key. At 2 every dot is mirrored to the other side.">
      {(now, act, ready) => {
        const beta = now?.beta ?? 'one', b = BETA[beta]
        return (
          <>
            <h4>Clear one direction</h4>
            <Modes label="β" options={BETAS} on={beta} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Along the key</th><td className={beta === 'one' ? 'good' : ''}>× {two(1 - b).replace('.00', '')}</td></tr>
                <tr><th>At a right angle</th><td>× 1</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? DOES[beta] : <>&nbsp;</>}</p>
            <p className="opt-note">Each dot is a direction of length 1. The colour shows on which side of the plane it started. The key has length 1.</p>
          </>
        )
      }}
    </Scene>
  )
}

const NAMED: [Size, string][] = SIZES.map((d) => [d, Number(d).toLocaleString('en-US')])
const cent = (x: number) => `${(x * 100).toFixed(1)}%`
function Spread() {
  return (
    <Scene<SpreadStatus> load={async () => (await import('../../three/attn/spreadScene')).createSpreadScene} label="Two fields with the same 64 random scores as bars, and a ball on each bar for its share. Without the division the bars grow with d, and one ball takes nearly everything. Divided by the root of d, the bars and the balls stay the same.">
      {(now, act, ready) => {
        const d = now?.d ?? '16', root = Math.sqrt(Number(d)), raw = DRAW.map((z) => z * root), one = [raw, DRAW].map((s) => [spreadOf(s), Math.max(...softmax(s))])
        return (
          <>
            <h4>64 random keys</h4>
            <Modes label="Numbers in a key, d" options={NAMED} on={d} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>d = {Number(d).toLocaleString('en-US')}</th><th>As it is</th><th>÷ √d</th></tr></thead>
              <tbody>
                <tr><th>Spread, this draw</th><td>{now?.there ? one[0][0].toFixed(1) : ' '}</td><td>{one[1][0].toFixed(1)}</td></tr>
                <tr><th>Top share, this draw</th><td>{now?.there ? cent(one[0][1]) : ' '}</td><td className="good">{cent(one[1][1])}</td></tr>
                <tr><th>Top share, average of 10,000</th><td>{cent(MEASURED[d][0])}</td><td className="good">{cent(MEASURED[d][1])}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? <>Divided, the top share stays <b>{cent(one[1][1])}</b></> : <>&nbsp;</>}</p>
            <p className="opt-note">The picture is one draw: 64 fixed numbers from a bell curve, times √d. The last row is measured with real dot products.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of code/attention/part6.md. Key: the name in {{SCENE:attn_key|caption}}; it starts with attn_. */
export const SCENES: Record<string, () => ReactNode> = { attn_shares: Shares, attn_diagonal: Diagonal, attn_project: Project, attn_spread: Spread }
