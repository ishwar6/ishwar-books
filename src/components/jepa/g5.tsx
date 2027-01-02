import type { ReactNode } from 'react'
import { CUT, DUE, FRAMES, G, LEFT, T, ball, behind, change, leak, mean, places, pull, type Clip, type Mask, type Move, type Pull } from '../../three/jepa/maths5'
import { Lesson, num } from '../history/Lesson'

const scenes = () => import('../../three/jepa/g5')
const share = (a: number, b: number) => `${Math.round((100 * a) / b)}%`

function Tubes() {
  const blocks = (m: string) => m === 'short' || m === 'long'
  return (
    <Lesson load={async () => (await scenes()).createTubesScene} title="Holes in a block of video" group="Mask" modes={[['single', 'Token by token'], ['tube', 'Thin tubes'], ['short', 'Short-range'], ['long', 'Long-range']]}
      label="Eight sheets of 14 by 14 tokens stand one behind the other: a clip of video. When tokens are hidden one by one, the same place is often visible in another sheet. When a place is hidden in all sheets, the holes are tubes and no sheet gives the answer. The masks of V-JEPA are wide blocks that go through all sheets."
      rows={(m, k) => { const l = leak(m as Mask), all = T * G * G; return [['Tokens', all.toLocaleString('en-GB')], ['Hidden', k ? `${l.hidden.toLocaleString('en-GB')} (${share(l.hidden, all)})` : '...'], ['Left for the encoder', k ? (k > 2 ? LEFT[m as Mask]! : l.seen).toLocaleString('en-GB') : '...'], ['Hidden, but the place shows in another frame', k > 1 ? share(l.leaks, l.hidden) : '...', k > 1 ? (l.leaks ? 'bad' : 'good') : undefined]] }}
      say={(m, k) => !k ? 'A clip: 16 frames, two in each sheet.' : k < 2 ? (m === 'single' ? 'Nine of ten tokens are gone.' : m === 'tube' ? 'The same places are gone in every sheet.' : m === 'short' ? 'Eight blocks of 5 × 5, through all sheets.' : 'Two blocks of 12 × 12. Only a rim is left.') : m === 'single' ? 'Follow one hidden place through time. The red tokens are visible: the place is given away.' : k > 2 ? 'The batch is cut to its shortest list, and the list starts with the first frame. The small red tokens are lost: the end of the clip goes dark.' : blocks(m) ? 'No other frame shows the place, and the next visible place is further away.' : 'No other frame shows the place. But thin tubes have visible neighbours close by.'}
      note={`One random draw for each mask. In the real sampler the blocks also change their shape. The cut uses the average of our count for 24 clips in a batch. ${T} × ${G} × ${G} tokens.`} />
  )
}

function Rope() {
  return (
    <Lesson load={async () => (await scenes()).createRopeScene} title="Three dials for one place" group="What moves in time" modes={[['both', 'Query and key'], ['one', 'Only the query']]}
      label="Three dials for time, row and column. Each has a blue hand for the query and an orange hand for the key. When both move one step in time, both hands of the first dial turn and the angle between them stays. When only the query moves, the angle grows and the product falls until half a turn. After a full turn it is back."
      rows={(m, k) => { const p = places(m as Move, k); return [['Query (time, row, column)', p.q.join(', '), 'opt-words'], ['Key (time, row, column)', p.s.join(', '), 'opt-words'], ['Product of query and key', num(p.sum, 2), m === 'both' ? 'good' : undefined]] }}
      say={(m, k, last) => !k ? 'The query is one step later and two columns to the right.' : m === 'both' ? (last ? 'Both hands turned. The angle between them did not change, and so the product did not.' : 'The clip moves on: both hands of the time dial turn.') : last ? 'Ten steps apart, a full turn: this dial cannot tell it from the same time. So a real head has many dials with different speeds.' : k === 4 ? 'Five steps apart in time, half a turn: the product fell from 2.12 to 0.31.' : k < 4 ? 'Only the query moves on. The angle grows, and the product falls.' : 'More than half a turn: the product grows again.'}
      note={`The toy of this page: 36° for each step, and every pair of numbers starts as (1, 0). Below each dial: its part of the product.`} />
  )
}

function Weight() {
  return (
    <Lesson load={async () => (await scenes()).createWeightScene} title="A loss for the visible patches too" group="Context loss" modes={[['none', 'V-JEPA 2: none'], ['same', 'Same for all'], ['near', 'Near counts more']]}
      label="A floor of 14 by 14 patches with a hole of 5 by 6. Without a context loss the visible patches have no pillar. With one weight for all, every pillar is 0.5 high. With the distance weight the pillars are tall around the hole and get lower away from it."
      rows={(m) => [['Patch beside the hole', num(pull(m as Pull, 1), 2)], ['Four patches away', num(pull(m as Pull, 4), 2)], ['Five patches away', num(pull(m as Pull, 5), 2)], ['Mean of all visible patches', num(mean(m as Pull), 2)]]}
      say={(m, _, last) => m === 'none' ? 'Only the hidden patches are checked. What a visible patch says about itself, nobody asks directly.' : m === 'same' ? (last ? 'Every visible patch must describe itself. But copying what you see is easy work.' : 'Every visible patch gets a weight.') : last ? 'The seam between seen and guessed counts most.' : 'The weight falls with the root of the distance.'}
      note="One frame, one hole. The height of a pillar is the weight, with 0.5 as its largest value, as for video." />
  )
}

function Splice() {
  return (
    <Lesson load={async () => (await scenes()).createSpliceScene} title="Two ways to see that it is fake" group="Clip" modes={[['real', 'Possible'], ['spliced', 'Impossible, spliced'], ['repaired', 'Impossible, repaired']]}
      label="A ball rolls behind a box. Behind it stands a wall with faint noise. In the possible clip the ball comes out again. In the spliced clip the film is changed while the ball is hidden: the ball never comes out, and the noise of the wall changes at that moment. In the repaired clip the ball is gone too, but the noise stays the same."
      rows={(m, k) => { const x = ball(m as Clip, k), w = change(m as Clip, k); return [['Frame', `${k + 1} of ${FRAMES}`], ['Ball', x === null ? (k >= DUE ? 'missing' : 'nobody can know') : behind(x) ? 'behind the box' : 'visible', 'opt-words'], ['Change of the wall, in grey levels', num(w, 2), w ? 'bad' : undefined]] }}
      say={(m, k, last) => m === 'real' ? (last ? 'It went in and came out. The wall never changed.' : 'A possible clip.') : k < CUT ? 'So far, this is the same film.' : m === 'spliced' ? (k < DUE ? 'The ball is hidden, and the noise of the wall has just changed. The clip is given away before any physics happens.' : 'Now the physics is broken. The detector knew it earlier.') : k < DUE ? 'The film was changed here as well, but the noise was copied. Nothing to see.' : 'Only the missing ball gives the clip away. That is the test that was meant.'}
      note="The noise goes from −2 to 2 of 255 grey levels. On this wall it is drawn much stronger, so that you can see it." />
  )
}

/** The 3D scenes of JEPA page group 5. Every key starts with jp_g5_. */
export const SCENES: Record<string, () => ReactNode> = { jp_g5_tubes: Tubes, jp_g5_rope: Rope, jp_g5_weight: Weight, jp_g5_splice: Splice }
