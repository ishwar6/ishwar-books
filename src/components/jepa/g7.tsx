import type { ReactNode } from 'react'
import { AHEAD, DINO_ROW, DINO_WIDE, FRAMES, PIXELS, TIME, arrived, film, kept, path, searched, total, zoom } from '../../three/jepa/maths7'
import { Lesson, num } from '../history/Lesson'

const scenes = () => import('../../three/jepa/g7')
const whole = (n: number) => n.toLocaleString('en-US')
/** 0.000000039 as 0.00000004: one digit that counts. */
const small = (x: number) => (x < 1e-9 ? 'below 0.000000001' : x < 0.001 ? x.toFixed(Math.min(12, 1 - Math.ceil(Math.log10(x)))) : x.toFixed(3))

function Frame() {
  return (
    <Lesson load={async () => (await scenes()).createFrameScene} title="One picture, one vector" group="What is kept" modes={[['one', 'LeWorldModel'], ['all', 'DINO-WM']]}
      label="A picture of two rooms made of tiles. In the first mode it becomes one small plate of 192 numbers, and five more plates follow for five imagined steps. In the second mode all 196 patches are kept, and five more walls of patches follow."
      rows={(m, k) => [['Numbers in the picture', m === 'one' ? whole(PIXELS) : '...'], ['Numbers kept', k > 1 ? whole(kept(m)) : '...', 'opt-words'], [`Vectors to imagine, ${AHEAD} steps`, k > 2 ? whole(m === 'one' ? AHEAD : AHEAD * DINO_ROW * DINO_ROW) : '...', k > 2 ? (m === 'one' ? 'good' : 'bad') : undefined]]}
      say={(m, k) => !k ? 'The camera gives one picture.' : k === 1 ? 'The encoder cuts it into patches.' : k === 2 ? (m === 'one' ? 'Only one vector leaves the encoder.' : `A frozen encoder keeps every patch, with ${DINO_WIDE} numbers each.`) : m === 'one' ? 'Each imagined step makes one new vector of 192 numbers.' : 'Each imagined step must make 196 new vectors, 392 times as many numbers.'}
      note="Sizes from the two papers. The picture is a drawing. LeWorldModel cuts 16 × 16 patches, DINO-WM 14 × 14." />
  )
}

function Fold() {
  return (
    <Lesson load={async () => (await scenes()).createFoldScene} title="A map, or a lump" group="Training" modes={[['alone', 'Prediction alone'], ['zoom', 'The same, enlarged'], ['sigreg', 'With SIGReg']]}
      label="Above, the 64 squares of the world. Below, the points that the model learned for them, joined like a net. With the prediction loss alone the net shrinks into one dot. With SIGReg it opens into a flat sheet of 8 by 8."
      rows={(m, k) => { const f = film(m).frames[k]; return [['Updates', whole(f.update)], ['Prediction loss', small(f.loss), 'opt-words'], ['Spread of the cloud', f.spread[0] < 0.01 ? small(f.spread[0]) : num(f.spread[0], 2), k ? (m === 'sigreg' ? 'good' : 'bad') : undefined], m === 'zoom' ? ['Enlarged', `${whole(Math.round(zoom(m, k)))} times`] : ['Trips that arrive', k === FRAMES - 1 ? `${num(film(m).success, 0)}%` : '...', k === FRAMES - 1 ? (m === 'sigreg' ? 'good' : 'bad') : undefined]] }}
      say={(m, k, last) => !k ? 'Every square starts at a random point. The strings show which point belongs to which square. The net joins neighbours of the real world.' : m === 'sigreg' ? (last ? 'A flat sheet. The model was never told about rows and columns.' : 'The cloud is pushed apart, and the net unfolds.') : m === 'zoom' ? (last ? 'The magnifier shows that the order is gone as well.' : 'Under the magnifier, the small cloud still has an order for a while.') : last ? 'An almost perfect loss, and all squares look the same.' : 'The loss falls, because everything moves together.'}
      note="Our run with seed 0, saved after 0, 10, 25, 50, 100, 200, 400 and 800 updates. Both parts have true scale, except in the enlarged view." />
  )
}

function Land() {
  return (
    <Lesson load={async () => (await scenes()).createLandScene} title="What the planner sees" group="Ruler" modes={[['straight', 'Straight line'], ['along', 'Along the cloud'], ['walk', 'On foot']]}
      label="The floor of two rooms as a landscape. The height of each place is its distance from the goal. With the straight distance in the embedding space the landscape is rough and high nearly everywhere. Measured along the cloud of embeddings it slopes towards the door and then to the goal, like the true walking distance."
      rows={(m, k, last) => [['Height shows', m === 'walk' ? 'true walking distance' : 'distance in the head', 'opt-words'], ['Actions so far', m === 'walk' ? 'no model' : `${k} of 40`], ['Arrives', last ? (arrived(m) ? 'yes' : 'no') : '...', last ? (arrived(m) ? 'good' : 'bad') : undefined]]}
      say={(m, k, last) => m === 'walk' ? 'This is the landscape that a planner needs: it goes down through the door.' : !k ? 'The agent wants to walk downhill to the goal. The door is the only way.' : last ? (arrived(m) ? 'The slope leads through the door.' : 'After 40 actions the agent is still not there.') : 'It plans 10 steps, does one, and looks again.'}
      note={`Our model with 32 numbers and SIGReg, seed 0, and one trip (${path('straight').length - 1} actions with the straight line). Each landscape is scaled to its own highest point. The way on foot is drawn by hand, through the middle of the door.`} />
  )
}

function Floors() {
  return (
    <Lesson load={async () => (await scenes()).createFloorsScene} title="One trip, three clocks" group="Planner" modes={[['flat', 'One floor'], ['three', 'Three floors']]}
      label="A curved way of 80 steps. With one floor, 16 blocks of 5 steps are planned at once. With three floors, the top plans 4 long steps, its first point falls down as the goal of the middle floor, and the middle floor gives a goal to the ground floor."
      rows={(m, k, last) => m === 'flat' ? [['The trip', `${TIME} steps`], ['Numbers to search', k ? whole(total(m)) : '...', k ? 'bad' : undefined]] : [['Top floor', k ? `${searched(m, 2)} numbers` : '...'], ['Middle floor', k > 1 ? `${searched(m, 1)} numbers` : '...'], ['Ground floor', k > 2 ? `${searched(m, 0)} numbers` : '...'], ['Together', last ? whole(total(m)) : '...', last ? 'good' : undefined]]}
      say={(m, k) => !k ? 'Blue is now, green is the goal.' : m === 'flat' ? 'All 80 actions of 8 motors, in one search.' : k === 1 ? 'The top floor sees the whole trip, in 4 long steps.' : k === 2 ? 'Its first point becomes the goal of the floor below.' : 'The ground floor only solves the next 10 steps. Then everything is planned again.'}
      note="An example trip, drawn by hand. The strides of 5, 10 and 20 steps, the 8 motors and the 4 numbers of a long step are those of the AntMaze test." />
  )
}

/** The 3D scenes of JEPA page group 7. Every key starts with jp_g7_. */
export const SCENES: Record<string, () => ReactNode> = {
  jp_g7_frame: () => <Frame />, jp_g7_fold: () => <Fold />, jp_g7_land: () => <Land />, jp_g7_floors: () => <Floors />,
}
