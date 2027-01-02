import type { ReactNode } from 'react'
import { HILL_STEPS, PATH, SHOWN, WALK, floor, hill } from '../../three/optimizers/o3_maths'
import { Lesson, num } from '../history/Lesson'

const scenes = () => import('../../three/optimizers/o3')

const HILL: Record<string, [string, string]> = {
  sign: ['Every step is 0.3 long in both directions.', 'It finds the low side, but it keeps jumping around the lowest point.'],
  newton: ['Slope divided by curvature. Across the valley this is perfect.', 'It rests on the saddle. The slope is zero there, but it is not a lowest point.'],
  sophia: ['The curvature along the valley is negative here, so only the sign counts.', 'The clip carried it off the hill. Then the curvature brought it to the lowest point.'],
}
function Hill() {
  return (
    <Lesson load={async () => (await scenes()).createHillScene} title="Off the saddle" group="Rule" modes={[['sign', 'Sign only'], ['newton', 'Newton'], ['sophia', 'Sophia']]}
      label="A valley with a saddle in the middle and a lowest point on each side. With only the sign, a ball jumps around the lowest point. With Newton's step it goes to the saddle and stays. With Sophia it leaves the saddle and comes to rest at the lowest point."
      rows={(m, k) => { const [a, b] = WALK[m][k]; return [
        ['Step', `${k} of ${HILL_STEPS}`],
        ['Along the valley', num(a, 3)],
        ['Across the valley', num(b, 3)],
        ['Loss', num(hill(a, b), 3), hill(a, b) < -0.249 ? 'good' : undefined],
      ] }}
      say={(m, _, last) => HILL[m][last ? 1 : 0]}
      note="Two weights and the loss a⁴/4 − a²/2 + 5b². The lowest loss is −0.25. All numbers are calculated, with no noise." />
  )
}

function Floor() {
  return (
    <Lesson load={async () => (await scenes()).createFloorScene} title="A flat floor" group="Rule" modes={[['plain', 'Plain step'], ['sam', 'SAM']]}
      label="A valley whose floor is equally low everywhere. It is narrow at one end and wide at the other. With plain steps a ball drops to the floor at the narrow end and stays there. With SAM it drops to the floor and then slides along it to the wide end."
      rows={(m, s) => { const k = SHOWN[s], [x, y] = PATH[m].at[k]; return [
        ['Step', `${k} of 200`],
        ['Across, x', num(x, 3)],
        ['Along, y', num(y, 3)],
        ['Loss', num(floor(x, y), 4)],
        ['Curvature of the walls', num(1 + y * y, 2), m === 'sam' && 1 + y * y < 1.5 ? 'good' : undefined],
      ] }}
      say={(m, s, last) => m === 'plain' ? (last ? 'The loss is 0, so the slope is 0. It stays at the narrow end.' : 'It goes straight down to the floor.') : last ? 'The same low floor, but the walls are now about four times less steep.' : s < 4 ? 'It looks up the wall before each step.' : 'The slope on the wall also points to the wide end, so it slides.'}
      note="Two weights and the loss (1 + y²)x²/2, learning rate 0.1, ρ = 0.5. We made this landscape to show one effect." />
  )
}

/** The 3D scenes of source part 3 of the optimizer section. Every key starts with opt_o3_. */
export const SCENES: Record<string, () => ReactNode> = { opt_o3_hill: Hill, opt_o3_floor: Floor }
