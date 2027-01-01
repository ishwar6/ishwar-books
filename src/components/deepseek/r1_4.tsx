import type { ReactNode } from 'react'
import type { VoteStatus } from '../../three/deepseek/r1_4_voteScene'
import { CHANCE, K, PILES, top } from '../../three/deepseek/r1_4'
import { Modes, Scene } from '../SceneBox'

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

/** The 3D scenes of the R1 paper pages, source part4.md. Every key starts with ds_r4_. */
export const SCENES: Record<string, () => ReactNode> = { ds_r4_vote: () => <Vote /> }
