import type { ReactNode } from 'react'
import { BANK, CHAINS, MOMENTS, P, RIVER, RUNS, SENTENCE, TOTAL, cost, vote } from '../../three/history/maths3'
import { Lesson } from './Lesson'

const scenes = () => import('../../three/history/p3')

function Meet() {
  return (
    <Lesson load={async () => (await scenes()).createMeetScene} title="From hand to hand, or all at once" group="Reader" modes={[['rnn', 'RNN'], ['att', 'Attention']]}
      label="The nine words of the sentence I arrived at the bank after crossing the river stand in a half circle. In the first view a ball, the memory, goes from word to word. In the second view lines join every pair of words at the same moment."
      rows={(m, k) => [['Words read', m === 'rnn' ? `${k + 1} of ${SENTENCE.length}` : k ? `${SENTENCE.length} of ${SENTENCE.length}` : '0 of 9'], ['Steps one after the other', m === 'rnn' ? k + 1 : k, m === 'att' ? 'good' : undefined], ['From “bank” to “river”', m === 'rnn' ? `${RIVER - BANK} hand-overs` : '1 look', m === 'att' ? 'good' : undefined]]}
      say={(m, k, last) => m === 'att' ? (k ? 'All pairs meet in one step, so a GPU can work on them together. The thick line joins “bank” and “river”.' : 'Everybody is ready.') : last ? 'Done after nine steps. “Bank” had to survive four hand-overs.' : `The memory reads “${SENTENCE[k]}”. The next word must wait.`}
      note="One layer, and only the order of the work. The lines show who can look at whom, not how much." />
  )
}

function Field() {
  return (
    <Lesson load={async () => (await scenes()).createFieldScene} title="One budget, two shapes" group="Model" modes={[['gopher', 'Gopher'], ['chinchilla', 'Chinchilla']]}
      label="A field of small cells. Its depth is the number of parameters and its width is the number of tokens. For Gopher the field is deep and narrow. The cells then move into a wide and shallow field for Chinchilla, with nearly the same area."
      rows={(m) => [['Parameters', `${RUNS[m].params} billion`], ['Tokens read', m === 'gopher' ? '300 billion' : '1.4 trillion'], ['Calculations', <>{cost(m).toFixed(1)} × 10<sup>23</sup></>], ['Tokens for each parameter', m === 'gopher' ? 'about 1' : '20', m === 'gopher' ? 'bad' : 'good']]}
      say={(m) => m === 'gopher' ? 'A large model that read little.' : 'A quarter of the size, and almost five times the reading. This one was better on nearly every test.'}
      note="One cell is 10 billion parameters times 50 billion tokens. The area of the field is the cost, by the rule C ≈ 6ND." />
  )
}

function Roll() {
  return (
    <Lesson load={async () => (await scenes()).createRollScene} title="From a cloud to a spiral" group="Direction" modes={[['draw', 'Remove noise'], ['noise', 'Back to noise']]}
      label="Four sheets of points stand one behind the other. The first is a round cloud of random points. Each later sheet has less noise, and on the last one the points form a thin spiral."
      rows={(m, k) => { const left = m === 'draw' ? MOMENTS[k] : MOMENTS[3 - k]; return [['Noise steps left', `${left} of 100`], ['Points', '420'], ['What you see', left === 0 ? 'a spiral' : left === 5 ? 'almost' : 'a cloud', left ? 'opt-words' : 'good']] }}
      say={(m, k) => { const left = m === 'draw' ? MOMENTS[k] : MOMENTS[3 - k]; return left === 100 ? 'Only random points. They have nothing to do with the spiral.' : left === 15 ? '85 steps are done, and it still looks like a cloud.' : left === 5 ? 'The arms of the spiral begin to show.' : 'The same 420 points now lie on the spiral.' }}
      note="The points of our own run. Turn the picture to look at one sheet from the front. “Back to noise” shows the same four moments in the other order. A few points far outside are not drawn." />
  )
}

function Vote() {
  return (
    <Lesson load={async () => (await scenes()).createVoteScene} title="Three tries in one cube" group="Chance that one try is right" modes={[['strong', '0.6'], ['weak', '0.4']]}
      label="A cube that holds every outcome of three tries. Each of its three directions is one try, cut at the chance of being right. That makes eight boxes. The four boxes with at least two right tries are coloured, and their volume is the chance that the vote is right."
      rows={(m, k) => { const r = vote(P[m]); return [['All three right', k > 2 ? r.three.toFixed(3) : '...'], ['Exactly two right', k > 2 ? r.two.toFixed(3) : '...'], ['The vote is right', k > 2 ? r.all.toFixed(3) : '...', k > 2 ? (m === 'strong' ? 'good' : 'bad') : undefined]] }}
      say={(m, k) => k < 1 ? 'The whole cube is every possible outcome: volume 1.' : k < 3 ? `Cut it for try ${k}: one side is right, the other wrong.` : m === 'strong' ? 'Green and blue fill more than 0.6 of the cube. The vote helps.' : 'Now green and blue fill less than 0.4. The vote makes it worse.'}
      note="Green: three right. Blue: two right, in three ways. Grey: the vote fails. Two possible answers and independent tries, as in the text." />
  )
}

function Chain() {
  return (
    <Lesson load={async () => (await scenes()).createChainScene} title="200 chains walk 20 steps" group="Is each step checked?" modes={[['plain', 'No check'], ['checked', 'With a check']]}
      label="A wall of 200 green balls moves to the right, one step at a time. At every step some balls turn pink and fall to the floor, because their chain made a mistake. After 20 steps only a few green balls are left."
      rows={(m, k) => [['Step', `${k} of 20`], ['Fell at this step', k ? CHAINS[m][k - 1] - CHAINS[m][k] : 0], ['Chains still right', `${CHAINS[m][k]} of ${TOTAL}`, k > 15 ? 'bad' : undefined]]}
      say={(m, k, last) => last ? (m === 'plain' ? 'Each step is right in 85% of the cases, and still only 4 chains arrive.' : 'With up to three more tries after a mistake, 9 arrive. The model often repeats its mistake.') : k ? 'One wrong step, and the whole chain is lost.' : 'All 200 chains start together.'}
      note="The counts are from our run. Which ball falls is drawn at random." />
  )
}

/** The 3D scenes of source part 3 of the history section. Every key starts with ds_h3_. */
export const SCENES: Record<string, () => ReactNode> = { ds_h3_meet: Meet, ds_h3_field: Field, ds_h3_roll: Roll, ds_h3_vote: Vote, ds_h3_chain: Chain }
