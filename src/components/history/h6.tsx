import type { ReactNode } from 'react'
import { GROUPS, judge } from '../../three/history/maths5'
import { Lesson, num } from './Lesson'

function Group() {
  return (
    <Lesson load={async () => (await import('../../three/history/p5')).createGroupScene} title="Graded against the group" group="Right answers" modes={[['some', '3 of 8'], ['most', '7 of 8'], ['all', '8 of 8']]}
      label="Eight posts, tall for a right answer and flat for a wrong one. A sheet lies at the average of the group. Arrows go up from the sheet for right answers and down for wrong ones. When all eight are right, the sheet touches every top and there are no arrows."
      rows={(m, k) => { const r = GROUPS[m], j = judge(r); return [
        ['Average', k ? j.mean.toFixed(3) : '...'], ['Standard deviation', k ? (j.std ? j.std.toFixed(4) : '0') : '...'],
        ['A right answer gets', k > 1 ? (j.std ? `+${j.adv[r.indexOf(1)].toFixed(3)}` : '0') : '...', k > 1 && j.std ? 'good' : undefined],
        ['A wrong answer gets', k > 1 ? (j.std ? num(j.adv[r.indexOf(0)], 3) : 'none here') : '...', k > 1 && j.std ? 'bad' : 'opt-words'],
      ] }}
      say={(m, k) => k < 2 ? 'The average of the group is the baseline.' : m === 'some' ? 'Right answers are pushed up, wrong ones down.' : m === 'most' ? 'The question is easy: the one mistake counts most.' : 'All the same: the question teaches nothing.'}
      note="The three groups of the text. An arrow is the advantage, divided by the standard deviation." />
  )
}

/** The 3D scenes of source part 6 of the history section. Every key starts with ds_h6_. */
export const SCENES: Record<string, () => ReactNode> = { ds_h6_group: Group }
