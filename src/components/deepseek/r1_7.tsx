import type { ReactNode } from 'react'
import type { SearchStatus } from '../../three/deepseek/r1_7_searchScene'
import { RIGHT, ROUNDS, RUNS, type SearchMode, errorA, ERROR_B, holds, picks } from '../../three/deepseek/r1_7'
import { Modes, Scene } from '../SceneBox'
import { V32Scene } from './v32_panel'

const SAY: Record<SearchMode, string> = {
  good: 'The judge pulls the search toward the right branch.',
  blind: 'The judge gives no hint, so the search spreads out and arrives later.',
  cap: 'The right answer needs a third child. The search never sees it.',
}
function Search() {
  return (
    <Scene<SearchStatus> load={async () => (await import('../../three/deepseek/r1_7_searchScene')).createSearchScene} label="A tree that hangs from one question. Each node has three children, and three levels give 27 answers. Branches get thicker each time the search visits them. With a good judge the path to the right answer becomes the thickest. With a blind judge the visits spread out. With two children for each node the right answer hangs alone, with no branch to it.">
      {(now, act, ready) => {
        const mode = now?.mode ?? 'good', round = now?.round ?? 0, seen = RUNS[mode].frames[round], first = RUNS[mode].first
        return (
          <>
            <h4>Search with a judge</h4>
            <Modes label="Value model" options={[['good', 'Good judge'], ['blind', 'Blind judge'], ['cap', 'Only 2 children']]} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Round</th><td>{round} of {ROUNDS}</td></tr>
                <tr><th>Visits of the three first steps</th><td>{['0', '1', '2'].map((k) => seen.get(k) ?? 0).join(', ')}</td></tr>
                <tr><th>Right answer first reached</th><td className={first && round >= first ? 'good' : ''}>{first && round >= first ? `round ${first}` : now?.done ? 'never' : 'not yet'}</td></tr>
                <tr><th>Visits of the right answer</th><td>{seen.get(RIGHT) ?? 0}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? SAY[mode] : <>&nbsp;</>}</p>
            <p className="opt-note">A toy that we made up (r1_part7_stats.py), not the authors' system. The policy gives 0.5, 0.3 and 0.2 at every node. A good judge says 0.8 on the right path and 0.2 off it.</p>
          </>
        )
      }}
    </Scene>
  )
}

const points = (v: number) => `${(v * 100).toFixed(1)} points`
const Luck = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/r1_7_luckScene')).createLuckScene} first="k64" title="Two kinds of luck" group="Answers to each question"
    label="Two rows of bars over the score of an exam with 30 questions. With one answer to each question both rows are the same wide hill around 80 percent. With more answers the back row, model A, becomes a narrow peak, and the front row, model B, stays as it is."
    options={[['k1', '1'], ['k8', '8'], ['k64', '64']]}
    rows={(m) => [['Error of model A', points(errorA(Number(m.slice(1)))), 'good'], ['Error of model B', points(ERROR_B), 'bad']]}
    say={(m) => (m === 'k1' ? 'With one answer, nobody can tell them apart.' : m === 'k8' ? 'The luck of the answers shrinks, so A gets narrower.' : 'Only the luck of the questions is left, and that is all of B.')}
    note="A: a chance of 0.8 on every question. B: always right on 80% of all questions, never on the rest. Each exam draws 30 new questions. Scores of A are put on the nearest step of 1/30." />
)

const Picks = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/r1_7_picksScene')).createPicksScene} first="k2" title="Count every pick" group="Size of a pick, k"
    label="Five balls, two green ones in front for right answers and three pink ones behind for wrong answers. Every possible pick of k balls is lifted in turn. Then one slab goes onto the green pile if the pick holds a right answer, or onto the pink pile if it does not."
    options={['1', '2', '3'].map((k): [string, string] => [`k${k}`, `k = ${k}`])}
    rows={(m) => { const all = picks(Number(m[1])), good = all.filter(holds).length; return [['All picks', all.length], ['Only wrong answers', all.length - good, 'bad'], ['At least one right', good], [`Estimate of pass@${m[1]}`, (good / all.length).toFixed(1), 'good']] }}
    say={(m) => (m === 'k1' ? 'One try: the share of right answers.' : m === 'k2' ? 'Only x-y, x-z and y-z miss.' : 'Only x-y-z misses.')}
    note="The example of the text: answers A and B are right, x, y and z are wrong." />
)

/** The 3D scenes of the R1 paper pages, source part7.md. Every key starts with ds_r7_. */
export const SCENES: Record<string, () => ReactNode> = { ds_r7_search: Search, ds_r7_luck: Luck, ds_r7_picks: Picks }
