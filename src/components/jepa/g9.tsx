import type { ReactNode } from 'react'
import cards from '../../data/jepa-cards.json'
import { GOAL, ROUNDS, STEPS, ends, energy, knobs, loss, round, type Rule, type Search } from '../../three/jepa/maths9'
import { makeDeck } from '../attn/Deck'
import { Lesson, num } from '../history/Lesson'

const scenes = () => import('../../three/jepa/g9')
const REST: Record<Rule, string> = {
  agree: 'Number 2 is switched off, because the two looks disagree only there. All along this edge the loss is 0, also in the corner of the collapse.',
  infonce: 'Both numbers grow, and the walk leans on the edge of the picture. Larger distances make the other balls easier to tell apart.',
  vicreg: 'Both numbers stay alive, and the corner is the highest place.',
  lejepa: 'The corner is expensive now, and still number 2 is switched off. Four balls are too few to defend it.',
  many: 'The same four balls, 64 times each. The test counts the batch, the agreement does not. Now number 2 stays.',
}

function Losses() {
  return (
    <Lesson load={async () => (await scenes()).createLossScene} title="One batch, five landscapes" group="Loss" modes={[['agree', 'Agree only'], ['infonce', 'InfoNCE'], ['vicreg', 'VICReg'], ['lejepa', 'LeJEPA, 4 balls'], ['many', 'LeJEPA, 256 balls']]}
      label="A surface over two knobs. One knob multiplies number 1 of every embedding, the other multiplies number 2. The height is the loss of the batch. A ball starts where both knobs are 1 and walks downhill. With agreement alone it switches number 2 off. With VICReg and with LeJEPA on 256 balls both numbers stay."
      rows={(m, k) => { const r = m as Rule, p = knobs(r, k), digits = r === 'vicreg' ? 2 : 3; return [['Loss at the start', num(loss(r, 1, 1), digits)], ['Loss of the collapse', num(loss(r, 0, 0), digits), loss(r, 0, 0) > loss(r, 1, 1) ? 'good' : 'bad'], ['Loss now', num(loss(r, ...p), digits)], ['Knobs now', `${num(p[0], 2)} and ${num(p[1], 2)}`, p[1] < 0.05 ? 'bad' : undefined]] }}
      say={(m, k) => k < STEPS ? 'The ball follows the slope of this loss. Nothing else moves.' : REST[m as Rule]}
      note="Calculated live from the batch of this page. Heights are stretched near the bottom, and their order is kept. Compare the numbers of one loss only." />
  )
}

const HOW: Record<Search, string> = {
  cem: 'Forty plans in each round. The six best make the next cloud.',
  mppi: 'Forty plans in each round. All of them vote, and good plans vote louder.',
  slope: 'One plan only. It follows the slope, and both pushes always stay equal.',
}
function Plans() {
  return (
    <Lesson load={async () => (await scenes()).createPlansScene} title="A plan is a point, its energy a height" group="Search" modes={[['cem', 'CEM'], ['mppi', 'MPPI'], ['slope', 'Gradient']]}
      label="A surface over two pushes. Its height is the energy that the model gives to the plan. The lowest places form a straight valley, where the two pushes add up to 2.5. Beside it runs the valley of the real world, where they add up to 2. All three searches end in the valley of the model."
      rows={(m, k) => { const p = round(m as Search, k).mean, e = energy(p); return [['Round', `${k + 1} of ${ROUNDS + 1}`], ['The plan', `${num(p[0], 2)} and ${num(p[1], 2)}`], ['The model says: ends at', num(ends(p), 2), Math.abs(ends(p) - GOAL) < 0.1 ? 'good' : undefined], ['The world says: ends at', num(p[0] + p[1], 2), Math.abs(p[0] + p[1] - GOAL) < 0.1 ? 'good' : 'bad'], ['Energy in the model', e < 0.0005 ? '< 0.001' : num(e, 3)]] }}
      say={(m, k) => k < ROUNDS ? HOW[m as Search] : 'The search did its job: it found the valley of the model. The world has its valley beside it, and no better search can know that.'}
      note="Calculated live: the lazy model of this page, goal 2, two pushes. The first cloud has the centre 0 and the spread 0.8. MPPI uses the temperature 0.5. Heights are drawn as square roots." />
  )
}

/** The scenes of JEPA page group 9. Every key starts with jp_g9_. */
export const SCENES: Record<string, () => ReactNode> = { jp_g9_losses: Losses, jp_g9_plans: Plans, jp_g9_deck: makeDeck(cards, 'jepa-cards') }
