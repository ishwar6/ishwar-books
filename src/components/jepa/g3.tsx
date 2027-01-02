import type { ReactNode } from 'react'
import { DRAWS, FOLDS, TRUE, degrees, eppsPulley, foldedTest, miss, probe, rank, sd, shadow, type Cloud, type Shape } from '../../three/jepa/maths3'
import { Lesson } from '../history/Lesson'

const scenes = () => import('../../three/jepa/g3')
const f2 = (x: number) => x.toFixed(2).replace('-', '\u2212')

function Probe() {
  return (
    <Lesson load={async () => (await scenes()).createProbeScene} title="Same noise, different tilts" group="Cloud" modes={[['stretched', 'Stretched'], ['round', 'Round']]}
      label="Twelve points with labels. The place of a point is its embedding and its height is the label. A flat sheet is fitted through them. On a stretched cloud the sheet tilts strongly from one set of labels to the next, on a round cloud it stays near the true one."
      rows={(m, k) => { const w = probe(m as Cloud, k), off = (x: number) => (Math.abs(x - TRUE) > 0.35 ? 'bad' as const : 'good' as const); return [['Set of labels', `${k + 1} of ${DRAWS}`], ['True weights', `${f2(TRUE)}, ${f2(TRUE)}`], ['Learned, first axis', f2(w[0]), off(w[0])], [m === 'round' ? 'Learned, second axis' : 'Learned, thin axis', f2(w[1]), off(w[1])], ['Error on new points', miss(m as Cloud, k).toFixed(3), 'opt-words']] }}
      say={(m) => m === 'round' ? 'The points hold the sheet on all sides. New noise moves it only a little.' : 'The points stand almost in one row. The sheet can swing around this row like a seesaw.'}
      note="Our calculation: 12 points, noise 0.5, least squares. Both clouds have the same total variance, 2. The green frame is the true sheet. New points come from the same cloud, and there both err equally." />
  )
}

function Shadow() {
  return (
    <Lesson load={async () => (await scenes()).createShadowScene} title="Turn the direction, look at the shadow" group="Cloud" modes={[['cross', 'X shape'], ['flat', 'Pancake'], ['round', 'Round']]}
      label="A cloud of 260 points and a direction that turns in steps of 15 degrees. Beside it stands the histogram of the shadow on this direction, with the bell curve. The shadow of the round cloud always fits. The X shape fits at 0 degrees and shows a spike at 45 degrees. The pancake shows a spike at 90 degrees."
      rows={(m, k) => { const x = shadow(m as Shape, k), e = eppsPulley(x); return [['Direction', `${degrees(k)}°`], ['Width of the shadow', f2(sd(x))], ['Epps-Pulley', e.toFixed(1), e > 4 ? 'bad' : e > 2.4 ? undefined : 'good'], ['A fair sample gives', 'about 1.1', 'opt-words']] }}
      say={(m, k) => { const e = eppsPulley(shadow(m as Shape, k)); return e > 4 ? (m === 'cross' ? 'From here the X gives itself away: too many points in the middle.' : 'From here the pancake is thin: a spike in place of a bell.') : m === 'round' ? 'A round Gaussian cloud gives the same bell from every side.' : e > 2.4 ? 'A little high, but single good batches can score this too.' : 'From this side nothing looks wrong.' }}
      note="Calculated live with the same formula and the same 17 points t as the code below. The direction turns in one plane only. In training it is random." />
  )
}

function Fold() {
  return (
    <Lesson load={async () => (await scenes()).createFoldScene} title="One number, folded into three" group="Show" modes={[['fold', 'Fold the line']]}
      label="Below lies a straight line of beads: the encoder keeps one number for each image. Above, the projector folds the same beads into a curve that bends through three directions. Its effective rank grows from 1 to 3, while the line below does not change."
      rows={(_, k) => [['Numbers from the encoder', '1', 'bad'], ['Effective rank after the projector', `${f2(rank(k))} of 3`, k === FOLDS ? 'good' : undefined], ['Covariance after the projector', k === FOLDS ? 'the identity' : 'not yet', 'opt-words'], ['Epps-Pulley, second direction', k === FOLDS ? foldedTest().toFixed(1) : '...', k === FOLDS ? 'bad' : undefined]]}
      say={(_, k, last) => !k ? 'The projector passes the number on, and all see a line.' : last ? 'Variance 1 in three directions, and no correlation. The encoder still knows one number.' : 'The projector adds the square and the cube of the same number.'}
      note="A constructed example, not a trained network. A test of variance and covariance accepts this thin curve. Epps-Pulley does not: a fair sample gives about 1.1." />
  )
}

/** The 3D scenes of JEPA page group 3. Every key starts with jp_g3_. */
export const SCENES: Record<string, () => ReactNode> = { jp_g3_probe: Probe, jp_g3_shadow: Shadow, jp_g3_fold: Fold }
