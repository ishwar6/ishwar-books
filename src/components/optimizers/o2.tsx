import type { ReactNode } from 'react'
import { Valley } from './Valley'

const scenes = () => import('../../three/optimizers/o12')
const NOTE = 'Height is the loss (x² + 20y²)/2. The start is (10, 1). Every step is calculated with the real rule.'

const Own = () => (
  <Valley load={async () => (await scenes()).createOwnScene} title="A step for each weight" group="Rule" modes={[['plain', 'Plain'], ['ada1', 'AdaGrad, rate 1'], ['ada2', 'AdaGrad, rate 2']]} note={NOTE}
    label="The narrow valley with plain gradient descent and with AdaGrad. The plain ball jumps between the walls. AdaGrad takes equally long first steps in both directions and walks straight along the floor, but its steps get shorter and shorter."
    says={{ plain: ['One rate for both weights. The steep one sets the limit.', 'It arrived after 46 steps.'], ada1: ['The first step is 1 long for both weights, steep or flat.', 'No jumps, but the steps fade. At this rate it needs 121 steps.'], ada2: ['The first step is 2 long for both weights.', 'It arrived after 36 steps. A larger rate helps, because every step shrinks.'] }} />
)
const Adam = () => (
  <Valley load={async () => (await scenes()).createAdamScene} title="Two memories together" group="Rule" modes={[['heavy', 'Momentum'], ['rms', 'RMSProp'], ['adam', 'Adam']]} note={NOTE}
    label="The narrow valley with momentum, RMSProp and Adam. Momentum rolls far past the lowest point. RMSProp walks straight to it and then hops around it. Adam goes a little past it, turns, and settles."
    says={{ heavy: ['Only the memory of the slopes. Beta is 0.9.', 'It is still swinging after 50 steps.'], rms: ['Only the memory of the squares. Each step is near 0.5 long.', 'It came fast. Now it hops around the goal, because its steps do not shrink.'], adam: ['Both memories. The two weights move side by side.', 'It went a little too far, came back, and settled after 77 steps.'] }} />
)

/** The 3D scenes of source part 2 of the optimizer section. Every key starts with opt_o2_. */
export const SCENES: Record<string, () => ReactNode> = { opt_o2_own: Own, opt_o2_adam: Adam }
