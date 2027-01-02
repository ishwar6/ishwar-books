import type { ReactNode } from 'react'
import type { VoteStatus } from '../../three/deepseek/r1_4_voteScene'
import { CHANCE, K, PILES, top, AFTER, drift, ROOTS, same, SIDES } from '../../three/deepseek/r1_4'
import { Modes, Scene } from '../SceneBox'
import { signed as plus, V32Scene } from './v32_panel'

function Vote() {
  return (
    <Scene<VoteStatus> load={async () => (await import('../../three/deepseek/r1_4_voteScene')).createVoteScene} label="A board of 1,000 small squares, one for each answer from 000 to 999. 64 ballots fall on it and pile up into towers. The right value always gets 26. When the wrong answers scatter, no other tower is higher than 2. When 29 wrong answers agree on one square, that tower is the tallest.">
      {(now, act, ready) => {
        const mode = now?.mode ?? 'scatter', others = K - 26 - top(mode)[1]
        return (
          <>
            <h4>64 answers, one vote</h4>
            <Modes label="Wrong answers" options={[['scatter', 'They scatter'], ['agree', 'They agree']]} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Answers so far</th><td>{now?.cast ?? 0} of {K}</td></tr>
                <tr><th>Votes for the right value</th><td className="good">{now?.right ?? 0}</td></tr>
                <tr><th>Votes for the best wrong value</th><td>{now?.rival ?? 0}</td></tr>
                <tr><th>Different wrong values</th><td>{PILES[mode].length - 1}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>&nbsp;</> : mode === 'scatter' ? '26 against 2: the vote is right.' : '26 against 29: the vote is wrong.'}</p>
            <p className="opt-note">One answer is right 40% of the time in both cases. The other {others} wrong answers {mode === 'scatter' ? 'are spread over the remaining values' : 'are spread over five values'}. Exact chance that the vote is right: {CHANCE[mode]}.</p>
          </>
        )
      }}
    </Scene>
  )
}

const Drift = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/r1_4_driftScene')).createDriftScene} first="s10" title="Length goes where the wins go" group="Updates"
    label="Four blocks side by side. The width is the chance of an answer and the height is its length. A glass plate lies at the mean length. When the two long answers win, their blocks get wider and the plate rises. When the two short ones win, it falls."
    options={[['s0', 'Start'], ['s1', '1'], ['s10', '10'], ['short', '10, flipped']]}
    rows={(m) => { const d = drift(...AFTER[m]); return [['Chance of the two long answers', `${(d.long * 100).toFixed(1)}%`], ['Mean length', `${d.mean.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 })} tokens`, 'good'], ['Change from the start', plus(d.mean - drift(0).mean, 1)]] }}
    say={(m) => (m === 's0' ? 'All four have the same chance.' : m === 's1' ? 'A small step, toward the longer answers.' : m === 's10' ? 'Nobody paid for length, yet the mean grew.' : 'Now the short answers win: the same rule makes the mean smaller.')}
    note="Our small model: the advantages stay at +1 and −1, and one update has the strength 0.1. In real training the group changes after each step." />
)

const Roots = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/r1_4_rootsScene')).createRootsScene} first="e2" title="Squaring makes false roots" group="Step"
    label="Four pairs of posts, one pair for each candidate root at a = 3. A pair shows the left and the right side of the equation. In the first equation only the pair of x = 1 is equal. After one squaring two pairs are equal, and after two squarings all four are."
    options={[['e0', 'First equation'], ['e1', 'Squared once'], ['e2', 'Squared twice']]}
    rows={(m) => [['The two sides', m === 'e0' ? '\u221a(3 \u2212 \u221a(3 + x)) and x' : m === 'e1' ? '\u221a(3 + x) and 3 \u2212 x\u00b2' : '3 + x and (3 \u2212 x\u00b2)\u00b2', 'opt-words'], ['Equal pairs', `${ROOTS.filter((x) => same(SIDES[m](x))).length} of 4`, m === 'e0' ? 'good' : 'bad']]}
    say={(m) => (m === 'e0' ? 'Only x = 1 is a true solution.' : m === 'e1' ? 'The sign of \u22121.3028 is lost, so it passes now.' : 'All four pass, and three of them are false.')}
    note="a = 3, and 2.3 and −1.3 are short for 2.3028 and −1.3028. The pale post is the left side and the full one the right side. Posts below the plate are negative. Green pairs are equal." />
)

/** The 3D scenes of the R1 paper pages, source part4.md. Every key starts with ds_r4_. */
export const SCENES: Record<string, () => ReactNode> = { ds_r4_vote: () => <Vote />, ds_r4_drift: Drift, ds_r4_roots: Roots }
