import type { ReactNode } from 'react'
import type { SearchStatus } from '../../three/deepseek/r1_7_searchScene'
import { RIGHT, ROUNDS, RUNS, type SearchMode } from '../../three/deepseek/r1_7'
import { Modes, Scene } from '../SceneBox'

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

/** The 3D scenes of the R1 paper pages, source part7.md. Every key starts with ds_r7_. */
export const SCENES: Record<string, () => ReactNode> = { ds_r7_search: Search }
