import type { ReactNode } from 'react'
import { hit, left, MIX, mixed } from '../../three/deepseek/v32'
import { V32Scene } from './v32_panel'

const CHANCE: Record<string, [number, string, string]> = {
  half: [0.5, '50 of 100 times', 'Easy questions almost vanish.'],
  ten: [0.1, '10 of 100 times', 'Two of three stay.'],
  one: [0.01, '1 of 100 times', 'Hard questions pass almost untouched.'],
}
const Gates = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/v32_gatesScene')).createGatesScene} first="half" title="Four tries, four gates" group="One try solves it"
    label="A wall of 100 questions moves through four gates. Each gate is one agent that tries every question, and a solved question falls to the floor. If one try solves a question half of the time, 6 of 100 reach the end. At 10 of 100 times 66 do, and at 1 of 100 times 96 do."
    options={[['half', '50%'], ['ten', '10%'], ['one', '1%']]}
    rows={(m, step) => [['One try solves it', CHANCE[m][1]], ['Gates passed', `${step} of 4`], ['Questions left', String(Math.round(left(CHANCE[m][0], step))), step > 3 ? 'good' : undefined], ['Exact share after 4', `${left(CHANCE[m][0], 4).toFixed(1)}%`]]}
    say={(m) => CHANCE[m][2]}
    note="The average for 100 questions, rounded to whole ones. We assume that every written answer is right, and that the tries do not influence each other. The paper does not give the number of tries." />
)

const PLANS: Record<string, [string, string, string]> = {
  v1: ['the right city, no repeats', 'all', 'Every point is a tidy plan. Version 1 accepts them all.'],
  v2: ['also the rules of day 2', '46%', 'Nearly half are still right. You can meet these rules by luck.'],
  v3: ['also at most 1,900 CNY', '1 in 37,251', 'One point is left. Turn the block and find it.'],
}
const Plans = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/v32_plansScene')).createPlansScene} first="v1" title="How rare is a right plan?" group="Version of the task"
    label="A block of 37,251 points, one for each tidy plan in a sample. In version 1 all points are lit. In version 2, with the rules of day 2, 46 percent stay lit. In version 3, with the limit for the whole trip, a single green point is left."
    options={[['v1', 'Version 1'], ['v2', 'Version 2'], ['v3', 'Version 3']]}
    rows={(m) => [['The plan must obey', PLANS[m][0], 'opt-words'], ['Right plans', PLANS[m][1], m === 'v3' ? 'good' : undefined], ['Look-ups to check a right plan', '12']]}
    say={(m) => PLANS[m][2]}
    note="The block is an average sample of the 6,635,520,000 tidy plans: 37,251 of them hold one right plan. The real right plans are not spread evenly, and the places of the points here mean nothing." />
)

const pc = (v: number) => (v > 0.99 ? '99.9%' : `${(100 * v).toFixed(0)}%`)
const TRY: Record<string, string> = { k1: 'One try: both sets look the same.', k2: 'The equal tasks gain more.', k4: 'The easy tasks are full, and the hard ones stay low. The average gets stuck.' }
const Tasks = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/v32_tasksScene')).createTasksScene} first="k1" title="Same average, other tasks" group="Tries for each task"
    label="Two sets of 50 towers. On the left all tasks have a chance of 62 percent. On the right 35 tasks have 83 percent and 15 have 12 percent. The height is the chance that at least one try passes. With one try both averages are 62 percent. With four tries the left set reaches 98 percent and the right set only 82."
    options={[['k1', '1 try'], ['k2', '2 tries'], ['k4', '4 tries']]}
    rows={(m) => { const k = Number(m.slice(1)); return [['50 equal tasks', pc(hit(MIX.same, k))], ['35 easy, 15 hard', pc(mixed(k)), 'good'], ['GPT-5 in Table 5', { k1: '62%', k2: '75%', k4: '82%' }[m]!], ['One easy, one hard task', `${pc(hit(MIX.pEasy, k))}, ${pc(hit(MIX.pHard, k))}`]] }}
    say={(m) => TRY[m]}
    note="The mix of 35 tasks with a chance of 83% and 15 with 12% is our example. It fits the three numbers of Table 5, but other mixes do too." />
)

/** The 3D scenes of one page of the DeepSeek-V3.2 paper series. Every key starts with ds_v32_. */
export const SCENES: Record<string, () => ReactNode> = { ds_v32_gates: Gates, ds_v32_plans: Plans, ds_v32_tasks: Tasks }
