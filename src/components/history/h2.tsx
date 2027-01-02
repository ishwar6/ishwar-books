import type { ReactNode } from 'react'
import { DEEP, DIGITS, EXAMPLES, LAYER, LOOK, fit, layer, looked, working } from '../../three/history/maths2'
import { Lesson } from './Lesson'

const scenes = () => import('../../three/history/p2')

function Team() {
  return (
    <Lesson load={async () => (await scenes()).createTeamScene} title="Another team for each example" group="When" modes={[['train', 'In training'], ['use', 'In use']]}
      label="A small network with two hidden layers of nine neurons and three outputs. In training, about half of the hidden neurons are switched off for each example, and their links vanish. In use, all neurons work and every link is half as strong."
      rows={(m, k) => [['Example', m === 'use' ? 'any' : `${k + 1} of ${EXAMPLES}`], ['Working in hidden 1', `${working(m, k, 0)} of ${LAYER}`], ['Working in hidden 2', `${working(m, k, 1)} of ${LAYER}`], ['Outgoing weights', m === 'use' ? 'halved' : 'as they are', 'opt-words']]}
      say={(m) => m === 'use' ? 'Everybody works. The links are halved, so the sums keep their size.' : 'A coin decides for each neuron. Nobody can rely on one neighbour.'}
      note="A toy network. The coins are random, so a team is only about half on average." />
  )
}

function Slide() {
  return (
    <Lesson load={async () => (await scenes()).createSlideScene} title="One detector, every place" group="Picture" modes={[['edge', 'An edge'], ['moved', 'Edge moved'], ['flat', 'All bright']]}
      label="A picture of 6 by 6 pixels lies on the floor. A 3 by 3 window slides over it, row by row. Above it a map of 4 by 4 cells grows, one cell for each place of the window. The cells are tall where the window covers the edge from dark to bright."
      rows={(m, k) => [['Place', `${k + 1} of 16`], ['Row, column', `${Math.floor(k / 4) + 1}, ${(k % 4) + 1}`], ['Output', fit(m, Math.floor(k / 4), k % 4), fit(m, Math.floor(k / 4), k % 4) ? 'good' : undefined]]}
      say={(m, k, last) => !last ? (fit(m, Math.floor(k / 4), k % 4) ? 'Dark on the left, bright on the right: it fits.' : 'No change from left to right under the window.') : m === 'edge' ? 'Two columns of 3: the window met the edge from two positions.' : m === 'moved' ? 'The edge moved by one, and so did the map. The weights are the same.' : 'A flat picture gives 0 everywhere.'}
      note="The kernel has three rows of −1, 0, 1. Blue pixels are 1, grey ones 0. The height of a map cell is the output." />
  )
}

function Look() {
  return (
    <Lesson load={async () => (await scenes()).createLookScene} title="Squeeze it, or look back" group="How the writer remembers" modes={[['one', 'One vector'], ['back', 'Look back']]}
      label="A row of eight digits below, and the same digits written backwards above. In the first view all links meet in one ball in the middle. In the second view each written digit has its own link down to the place where the network looked."
      rows={(m, k) => [
        ['Digit written', k ? DIGITS[DIGITS.length - k] : '...'],
        ['Looks at place', m === 'one' ? 'cannot look' : k ? `${LOOK[k - 1][0] + 1} of 8` : '...', 'opt-words'],
        ['Share of that place', m === 'one' || !k ? '...' : LOOK[k - 1][1].toFixed(3)],
        ['Rows of 20 all right', m === 'one' ? '0.4%' : '97%', m === 'one' ? 'bad' : 'good'],
      ]}
      say={(m, k, last) => m === 'one' ? 'All digits must fit into one list of 64 numbers. That works for short rows, and fails for long ones.' : last ? 'The path runs from the right end to the left. Nobody told it to.' : k ? 'It looks at one state and writes one digit.' : 'Every state of the reader is kept.'}
      note="The example of the picture above, with the shares that we measured. Links below 1% are not drawn. After the first digit it reads one place to the right of the digit it writes." />
  )
}

function Tree() {
  return (
    <Lesson load={async () => (await scenes()).createTreeScene} title="Cut the tree twice" group="Help for the search" modes={[['all', 'No help'], ['policy', 'Policy'], ['both', 'Policy, value']]}
      label="A tree of game positions that grows downwards, like a cone. Without help the search looks at 780 positions. With the policy network it follows two moves of five and looks at 30. With the value network it also stops after two turns and looks at 6."
      rows={(m, k) => [['Turns ahead', `${k} of ${DEEP}`], ['New positions here', layer(m, k) && k ? layer(m, k) : '...'], ['Positions in all', looked(m, k), m === 'all' ? 'bad' : 'good']]}
      say={(m, k) => m === 'all' ? 'Every turn has five times more positions than the one before.' : m === 'policy' ? 'Only the two moves that look best are followed. The tree gets narrow.' : k >= 2 ? 'The value network judges the board here. No need to go deeper.' : 'Narrow, and soon also short.'}
      note="A toy game with 5 moves at each turn and 4 turns. Go has far more of both, and the real search also shares its looks by the formula below." />
  )
}

/** The 3D scenes of source part 2 of the history section. Every key starts with ds_h2_. */
export const SCENES: Record<string, () => ReactNode> = { ds_h2_team: Team, ds_h2_slide: Slide, ds_h2_look: Look, ds_h2_tree: Tree }
