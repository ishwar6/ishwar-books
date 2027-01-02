import type { ReactNode } from 'react'
import { CONTEXT, H, HIDDEN, HOLES, W } from '../../three/jepa/maths4'
import CLOUD from '../../three/jepa/data4.json'
import { Lesson } from '../history/Lesson'

const scenes = () => import('../../three/jepa/g4')

function Blocks() {
  const say = (m: string, k: number) => k === 0 ? 'One photo, cut into 196 patches.' : k === 1 ? 'Four blocks become targets. They may overlap. What they cover leaves the context.'
    : k === 2 ? 'Only the blue patches go through the context encoder. Nobody tells it what it missed.'
    : m === 'output' ? (k === 3 ? 'The slow copy reads the whole photo, so each patch knows its surroundings.' : k === 4 ? 'Now we cut. Only the embeddings of the four blocks are kept as targets.' : k < 8 ? 'The predictor fills one block at a time. The pink line is the error.' : 'All four blocks are guessed. The loss is the mean over them.')
    : k === 3 ? 'Cut first, and the target encoder sees 30 patches without their surroundings.' : k === 4 ? 'It must run once for each block.' : k < 8 ? 'The predictor does the same work, for poorer targets.' : 'In the paper this choice costs 11 points.'
  return (
    <Lesson load={async () => (await scenes()).createBlocksScene} title="One photo, one training step" group="Where to cut the target" modes={[['output', 'Cut the output'], ['input', 'Cut the input']]}
      label="Three layers of tiles. Below lies the photo with four target blocks. In the middle are the embeddings of the visible patches; the predictor fills the holes with orange guesses, one block after the other. Above are the green targets of the slow copy. Lines join each guess to its target."
      rows={(m, k) => [['Context encoder reads', k < 2 ? '...' : `${CONTEXT} patches`], ['Target encoder reads', k < 3 ? '...' : m === 'output' ? 'all 196' : `${H * W} at a time`, k < 3 ? undefined : m === 'output' ? 'good' : 'bad'], ['Targets', k < 1 ? '...' : `4 × ${H * W}, ${HIDDEN} different`], ['Score in the paper', m === 'output' ? '67.3%' : '56.1%', m === 'output' ? 'good' : 'bad']]}
      say={say} note="The blocks are the example of this page. Score: linear probe with 1% of the ImageNet labels, ViT-H/16, 300 epochs (Table 11)." />
  )
}

function Holes() {
  return (
    <Lesson load={async () => (await scenes()).createHolesScene} title="Change only the hole" group="Shape of the hole" modes={Object.entries(HOLES).map(([k, h]): [string, string] => [k, h.name])}
      label="A grid of 196 patches. Tall blue tiles are what the encoder sees, flat green tiles are hidden. Beside it stand four towers with the scores: four blocks 54.2, one block 20.2, random patches 17.6, three quadrants 15.5 percent."
      rows={(m) => [['Hidden', HOLES[m].hole, 'opt-words'], ['The encoder sees', `${Math.round(100 * HOLES[m].seen)}% on average`], ['Score, 1% of labels', `${HOLES[m].score.toFixed(1)}%`, m === 'multi' ? 'good' : 'bad']]}
      say={(m) => m === 'multi' ? 'Large holes, and a context that is spread over the photo.' : m === 'block' ? 'One large hole. The context is only a frame around it.' : m === 'random' ? 'Almost every hole has a visible neighbour. Its content is easy to guess from nearby.' : 'One corner must explain the rest of the photo.'}
      note="Table 6 of the paper: ViT-B/16, 300 epochs, linear probe. The masks are our drawings of the four rules. The sentence above is our reading; the paper gives the scores." />
  )
}

function Cloud() {
  const arms = CLOUD.arms as unknown as Record<string, { epoch: number; loss: number | null; std: number; linear: number }[]>
  const say = (m: string, k: number) => m === 'collapse'
    ? (k === 0 ? 'Before training. Ninety test pictures, and random weights.' : k === 1 ? 'Half an epoch later the cloud is a point. The loss looks perfect.' : 'The cloud stays a point, and the linear probe still climbs. It rescales what is left.')
    : k === 0 ? 'The same start: random weights.' : k === 1 ? 'The cloud shrinks a little, then recovers.' : k === arms[m].length - 1 ? 'The cloud is still wide. The three kinds overlap in this view of three directions.' : 'The loss goes up, and the model gets better.'
  return (
    <Lesson load={async () => (await scenes()).createCloudScene} title="Ninety pictures, two training runs" group="Recipe" modes={[['collapse', 'No protection'], ['ijepa', 'I-JEPA']]}
      label="Ninety balls, one for each test picture: aeroplanes, frogs and cars. Without protection the whole cloud falls into one point within half an epoch. With the I-JEPA recipe the cloud stays wide."
      rows={(m, k) => { const r = arms[m][Math.min(k, arms[m].length - 1)]; return [['Epoch', `${r.epoch}`], ['Loss', r.loss === null ? '...' : r.loss.toFixed(5)], ['Spread', r.std.toFixed(4), r.std < 0.05 ? 'bad' : 'good'], ['Linear probe', `${r.linear.toFixed(1)}%`]] }}
      say={say} note="Real embeddings of our two runs, seed 0. Each run is drawn along its own three widest directions, and both use one scale." />
  )
}

/** The 3D scenes of JEPA page group 4. Every key starts with jp_g4_. */
export const SCENES: Record<string, () => ReactNode> = { jp_g4_blocks: Blocks, jp_g4_holes: Holes, jp_g4_cloud: Cloud }
