import type { ReactNode } from 'react'
import { Valley } from './Valley'

const scenes = () => import('../../three/optimizers/o12')
const NOTE = 'Height is the loss (x² + 20y²)/2. The start is (10, 1). Every step is calculated with the real rule.'

const Rate = () => (
  <Valley load={async () => (await scenes()).createRateScene} title="One valley, three learning rates" group="Learning rate" modes={[['slow', '0.05'], ['plain', '0.09'], ['wild', '0.105']]} note={NOTE}
    label="A long narrow valley with a ball that takes steps of gradient descent. With a rate of 0.05 it drops to the floor and creeps. With 0.09 it jumps from wall to wall while it moves along. With 0.105 each jump is higher than the one before."
    says={{ slow: ['The steep weight is at 0 after one step.', 'The flat weight creeps. It needs 84 steps, and here are 50.'], plain: ['It jumps from wall to wall, because the rate is close to the limit of 0.1.', 'It arrives after 46 steps. The jumps shrank on the way.'], wild: ['The rate is above the limit of 0.1.', 'Each jump is 10% longer than the last. It will never come back.'] }} />
)
const Momentum = () => (
  <Valley load={async () => (await scenes()).createMomentumScene} title="A ball with memory" group="Beta" modes={[['plain', 'None'], ['light', '0.5'], ['heavy', '0.9']]} note={NOTE + ' The learning rate is 0.09 for all three.'}
    label="The same valley with and without momentum. Without it the ball jumps between the walls for 46 steps. With a beta of 0.5 it arrives after 17 steps. With 0.9 it rolls past the lowest point and swings back."
    says={{ plain: ['No memory. Each jump is a surprise to it.', 'It needed 46 steps.'], light: ['Half of the old momentum stays at each step.', 'It was there after 17 steps, with the same learning rate.'], heavy: ['90% of the old momentum stays. Watch it at the lowest point.', 'Too heavy: it rolled past the floor and came back. It needs 83 steps.'] }} />
)

/** The 3D scenes of source part 1 of the optimizer section. Every key starts with opt_o1_. */
export const SCENES: Record<string, () => ReactNode> = { opt_o1_rate: Rate, opt_o1_momentum: Momentum }
