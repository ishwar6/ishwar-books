import type { ReactNode } from 'react'
import { JUICE, LIGHT, LOOKS, MOVES, SEARCH, SURPRISE, TRIALS, batch, bonus, places, values } from '../../three/history/maths5'
import { Lesson, num } from './Lesson'

const scenes = () => import('../../three/history/p5')

function Corridor() {
  return (
    <Lesson load={async () => (await scenes()).createCorridorScene} title="Good news walks back" group="Policy" modes={[['random', 'Random steps'], ['best', 'Best steps']]}
      label="Five cells in a row with a pit at the left end and a goal at the right end. A pillar on each cell shows its value. With random steps the values are minus 0.5, 0 and 0.5. With the best steps they grow one after the other from the goal: 1, 0.9 and 0.81."
      rows={(m, k) => { const v = values(m, k), old = values(m, Math.max(0, k - 1)), same = k > 0 && v.every((x, i) => x === old[i]); return [['Sweep', k ? k : 'start'], ...[1, 2, 3].map((s): [string, string] => [`Value of cell ${s}`, num(v[s], v[s] === 0 ? undefined : 2)]), ['Changed', k ? (same ? 'nothing' : 'yes') : '...', same ? 'good' : 'opt-words']] }}
      say={(m, k, last) => !k ? 'Every value starts at 0.' : m === 'random' ? 'Pit and goal are equally far from the middle, so they cancel there.' : last ? 'Nothing changes any more. In every cell, the best step is to the right.' : `Cell ${4 - k} now knows about the goal${k > 1 ? ', one step later and a little less' : ''}.`}
      note="One sweep updates all cells once. The height of a pillar is the value, with γ = 0.9. Orange: where the news came from." />
  )
}

function Surprise() {
  return (
    <Lesson load={async () => (await scenes()).createSurpriseScene} title="The surprise moves to the light" group="Trial" modes={[['learn', 'Learning'], ['none', 'No juice']]}
      label="Rows of bars, one row for each trial. In the first trial the only tall bar stands at the juice. From trial to trial it moves back in time, and at the end it stands at the light. In a last trial without juice, a bar points down at the moment when the juice was due."
      rows={(m, k) => [['Trial', k === TRIALS ? 'without juice' : m === 'none' ? 'after training' : `${k + 1} of ${TRIALS}`, 'opt-words'], ['Surprise at the light', num(SURPRISE[k][LIGHT], 2)], ['Surprise at the juice', num(Math.abs(SURPRISE[k][JUICE]) < 0.005 ? 0 : SURPRISE[k][JUICE], 2), SURPRISE[k][JUICE] < -0.5 ? 'bad' : undefined]]}
      say={(m, k, last) => m === 'none' ? (last ? 'The promised juice does not come: the bar points down.' : 'The juice is expected now.') : !k ? 'Nobody expected the juice, so the whole surprise is there.' : last ? 'The light is the news now. The juice itself is no surprise.' : 'The surprise moves back, one moment after the other.'}
      note="Our calculation with the TD rule, α = 0.5 and γ = 0.9, and four moments between light and juice. It is not a recording. The light gets less than 1, because the juice comes later." />
  )
}

function Diary() {
  return (
    <Lesson load={async () => (await scenes()).createDiaryScene} title="Eight pages for one lesson" group="How to pick" modes={[['order', 'In order'], ['mixed', 'At random']]}
      label="A diary of 40 pages in five colours, one colour for each place in the game. In order, a lesson takes eight pages that follow each other, all of one colour. At random, the eight pages come from several colours."
      rows={(m, k) => [['Lesson', `${k + 1} of 5`], ['Pages', [...batch(m, k)].sort((a, b) => a - b).map((p) => p + 1).join(', '), 'opt-words'], ['Different places', `${places(m, k)} of 5`, m === 'order' ? 'bad' : 'good']]}
      say={(m) => m === 'order' ? 'All eight pages show nearly the same thing. The network leans to this place and forgets the last one.' : 'Each lesson brings something different, and an old page can be used again.'}
      note="A toy diary: 5 places with 8 pages each. The real memory holds 1 million frames." />
  )
}

function Scores() {
  return (
    <Lesson load={async () => (await scenes()).createScoresScene} title="The next look goes to the tallest" group="Show" modes={[['run', 'Let it search'], ['now', 'After 12 visits']]}
      label="Three towers for the moves a, b and c. The lower part of a tower is the average value of the move, the upper part is its bonus. Beside each tower lie its visits. Every look goes to the tallest tower, and then its bonus shrinks."
      rows={(_, k) => { const { n } = SEARCH[k], all = n[0] + n[1] + n[2]; return [['Visits so far', all], ...MOVES.map((m, i): [string, string, ('good' | undefined)?] => [`${'abc'[i]}: visits, score`, `${n[i]}, ${(m.q + bonus(m.p, n[i], all)).toFixed(4)}`, i === SEARCH[k].pick ? 'good' : undefined])] }}
      say={(_, k, last) => k === 0 ? 'Move b is next: its value is lower, but it was hardly tried.' : last && k === LOOKS ? 'Move a has the most visits again. It is the one to play.' : `The next look goes to move ${'abc'[SEARCH[k].pick]}.`}
      note="Blue is Q, orange is the bonus, violet balls are visits. We keep Q fixed here. In a real search every look also changes Q." />
  )
}

/** The 3D scenes of source part 5 of the history section. Every key starts with ds_h5_. */
export const SCENES: Record<string, () => ReactNode> = { ds_h5_corridor: Corridor, ds_h5_surprise: Surprise, ds_h5_diary: Diary, ds_h5_scores: Scores }
