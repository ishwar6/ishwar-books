import type { ReactNode } from 'react'
import { AHEAD, CAPTIONS, FLAGS, HELPS, LOSSES, TRIP, TRUTH, WAY, WHAT_IF, covered, gains, gap, signalLeft, top } from '../../three/jepa/maths8'
import { Lesson, num } from '../history/Lesson'

const scenes = () => import('../../three/jepa/g8')
const point = (p: readonly number[]) => `(${p.map((x) => num(x, 1)).join(', ')})`

function Stream() {
  return (
    <Lesson load={async () => (await scenes()).createStreamScene} title="Six captions for one minute" group="When to write" modes={[['clock', 'Every 10 seconds'], ['meaning', 'When it changes']]}
      label="Sixty beads on a string, one for each second of a video. Their height and depth show the meaning, and they form six groups. With a fixed clock, six captions reach four groups. Placed by meaning, they reach all six."
      rows={(m, k) => [['Captions written', `${k} of ${CAPTIONS}`], ['Scenes described', `${covered(m, k)} of 6`, k === CAPTIONS ? (covered(m, k) === 6 ? 'good' : 'bad') : 'opt-words']]}
      say={(m, k, last) => !k ? 'Beads at the same place mean the same thing. The video has six scenes, two of them very short.' : !last ? (m === 'clock' ? 'The clock does not look at the beads.' : 'One caption for the middle of each group.') : m === 'clock' ? 'The long first scene got two captions. The two short ones got none.' : 'Each scene got one caption, also the one of 2 seconds.'}
      note="An invented video. The groups are found by joining neighbours that differ least, the method named in the paper. We asked for six groups, and the video has six scenes." />
  )
}

function Seeds() {
  return (
    <Lesson load={async () => (await scenes()).createSeedsScene} title="The winner that was only lucky" group="Truth" modes={[['none', 'Nothing helps'], ['real', 'One helps']]}
      label="Twenty-two pillars, one for each extra loss. Their height is the mean gain. With one seed the best pillar stands above the line of 2.5 points although no loss helps. With ten seeds all pillars shrink towards zero. In the second mode one loss truly helps, and its pillar stays."
      rows={(m, k) => { const g = gains(m, k + 1), b = top(g); return [['Seeds so far', k + 1], ['Best loss', `number ${b + 1}`, 'opt-words'], ['Its gain', `${g[b] > 0 ? '+' : ''}${num(g[b], 2)}`, g[b] >= 2.5 ? (m === 'real' && b === HELPS ? 'good' : 'bad') : undefined]] }}
      say={(m, k, last) => m === 'none' ? (!k ? `All ${LOSSES} losses are useless, yet one shows a gain that looks publishable.` : last ? 'The gains have melted, and another loss is in front.' : 'Over many seeds, luck averages out.') : !k ? 'One loss truly adds 3 points, but a useless one is ahead of it.' : last ? 'The true gain is still there. No lucky one is above 2.5 any more.' : top(gains(m, k + 1)) === HELPS ? 'Now the true one leads.' : 'The true one is not yet in front.'}
      note="Our simulation, one draw. The spread between seeds is 1.68 points, as measured in the 2026 paper. No model is trained." />
  )
}

function Leads() {
  return (
    <Lesson load={async () => (await scenes()).createLeadsScene} title="What to hide in a heartbeat" group="Hide" modes={[['one', 'One patch'], ['all', 'A moment in all leads']]}
      label="Eight rows of bars, one for each lead of a heart recording, over twelve moments. When one patch is hidden, the neighbouring leads at the same moment nearly give the answer away. When the moment is hidden in all leads, the answer must come from other beats."
      rows={(m, k) => [['Hidden patches', k ? (m === 'one' ? '1' : '8') : '0', 'opt-words'], ['Same moment still visible', m === 'one' ? 'in 7 leads' : k ? 'nowhere' : 'in 8 leads', k ? (m === 'one' ? 'bad' : 'good') : undefined]]}
      say={(m, k) => !k ? 'All leads see the same beat at the same time, each with its own strength.' : k === 1 ? (m === 'one' ? 'A single patch is missing.' : 'The whole moment is missing.') : m === 'one' ? 'The lead beside it shows the same spike. The model can copy and learns little.' : 'Nothing to copy. The model must know how this heart beats.'}
      note="An invented recording, with leads that are more alike than real ones. ECG-JEPA uses 8 leads and 50 moments of 0.2 seconds, and hides many moments, each in all leads." />
  )
}

function Noise() {
  return (
    <Lesson load={async () => (await scenes()).createNoiseScene} title="Keep only one direction" group="Method" modes={[['rebuild', 'Rebuild'], ['predict', 'Predict'], ['same', 'Predict, same clutter']]}
      label="Pairs of points, two views of the same thing. Across is the signal, up is the clutter. Rebuilding keeps the tall direction, the clutter. Predicting keeps the direction in which the two views agree, the signal. If the clutter is the same in both views, predicting keeps the clutter."
      rows={(m, k) => [['Keeps the direction', k ? (m === 'rebuild' ? 'of most spread' : 'of best agreement') : '...', 'opt-words'], ['Signal left', k === 2 ? `${Math.round(100 * signalLeft(m))}%` : '...', k === 2 ? (m === 'predict' ? 'good' : 'bad') : undefined]]}
      say={(m, k) => !k ? (m === 'same' ? 'Now the clutter is equal in both views, like a wall that never changes.' : 'Blue and green are two views of one thing. They agree across and disagree up and down.') : k === 1 ? 'The orange bar is the one direction that the method may keep.' : m === 'rebuild' ? 'The tall clutter won. The signal is gone.' : m === 'predict' ? 'The clutter cannot be foretold, so it was dropped.' : 'The wall can be foretold best of all. The signal is gone.'}
      note="A simplified drawing: 26 things, two numbers each, clutter twice as strong as the signal. The directions are computed from the points you see." />
  )
}

function Reach() {
  return (
    <Lesson load={async () => (await scenes()).createReachScene} title="The target behind the wall" group="Target" modes={[['near', '5 steps away'], ['far', '20 steps away'], ['flags', 'With sub-goals']]}
      label="A ball on a path of 20 steps that goes round a wall. The planner imagines five steps in many directions. A target five steps away is reached. A target behind the wall pulls the ball straight against the wall. With sub-goals along the path, the ball arrives."
      rows={(m, k, last) => { const goal = WAY[FLAGS[m][FLAGS[m].length - 1]]; return [['Imagined steps', AHEAD], ['Straight distance left', `${(gap(TRIP[m][k], goal) / 0.12).toFixed(1)} steps`, 'opt-words'], ['Result', last ? (m === 'far' ? 'stuck' : 'arrived') : '...', last ? (m === 'far' ? 'bad' : 'good') : undefined]] }}
      say={(m, k, last) => m === 'near' ? (last ? 'The target lies inside what the planner imagines, so near also means nearly there.' : 'Sixteen directions, five steps each. The planner keeps the end that is nearest to the target.') : m === 'far' ? (!k ? 'As the crow flies, the target is only about 3 steps away. The marked way has 20.' : 'Every step back towards the gap would make the distance larger, so the planner stays.') : last ? 'Five short plans did what one short plan could not.' : 'Each flag is close enough to be seen.'}
      note="Our drawing, with perfect predictions. It shows one way in which a short plan fails. The measured success rates are in the text." />
  )
}

function WhatIf() {
  return (
    <Lesson load={async () => (await scenes()).createWhatIfScene} title="What if it had gone east?" group="Hidden current" modes={[['same', 'Same everywhere'], ['other', 'Different in the east']]}
      label="A boat heads north and a hidden current moves it. The model alone predicts the average place. After one real outcome, the drift from the average is known and can be added to the prediction for another heading. This is exact when the current is the same everywhere, and off by half a unit when it is not."
      rows={(m, k) => [['North, average', '(0, 2)'], ['North, real', k ? '(0.6, 1.5)' : '...', k ? 'good' : undefined], ['East, what if', k > 2 ? point(WHAT_IF) : '...', 'opt-words'], ['East, truth', k > 2 ? point(TRUTH(m)) : '...', k > 2 ? (m === 'same' ? 'good' : 'bad') : undefined]]}
      say={(m, k) => !k ? 'Violet dots: where different currents could take the boat. The model answers with the middle.' : k === 1 ? 'One real outcome shows the drift from the average: 0.6 to the east and 0.5 to the south.' : k === 2 ? 'For the other heading, the model alone again gives an average.' : m === 'same' ? 'Add the drift that was seen, and the answer is exact.' : 'The drift in the east was another one. The answer is off by 0.5.'}
      note="The same numbers as in the worked example of this page." />
  )
}

/** The 3D scenes of JEPA page group 8. Every key starts with jp_g8_. */
export const SCENES: Record<string, () => ReactNode> = { jp_g8_stream: Stream, jp_g8_seeds: Seeds, jp_g8_leads: Leads, jp_g8_noise: Noise, jp_g8_reach: Reach, jp_g8_whatif: WhatIf }
