import type { ReactNode } from 'react'
import { WINS } from '../../three/deepseek/v32'
import { V32Scene } from './v32_panel'

const pc = (v: number) => `${(100 * v).toFixed(0)} of 100`
const SAY: Record<string, string> = { v32: 'The weaker student wins this often, by luck alone.', tie: 'The same number of right answers.', gpt: 'The stronger student wins not even half of the exams.' }
const Exams = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/v32_examsScene')).createExamsScene} first="v32" title="Who wins one exam?" group="Result"
    label="A field of towers for one exam with 30 questions. One direction is the number of right answers of a student at 93.1 percent, the other that of a student at 94.6 percent. The height is how often this pair of results comes. The weaker student wins in 30 of 100 exams, 22 are ties, and the stronger one wins in 48."
    options={[['v32', '93.1% wins'], ['tie', 'Tie'], ['gpt', '94.6% wins']]}
    rows={() => [['True level 93.1% wins', pc(WINS.v32)], ['Tie', pc(WINS.tie)], ['True level 94.6% wins', pc(WINS.gpt)], ['Questions', '30']]}
    say={(m) => SAY[m]}
    note="The true levels are the AIME scores of V3.2 and GPT-5. We assume that the two do not depend on each other. Computed without simulation. Results below 21 of 30 almost never come, and we leave them out of the picture." />
)

/** The 3D scenes of one page of the DeepSeek-V3.2 paper series. Every key starts with ds_v32_. */
export const SCENES: Record<string, () => ReactNode> = { ds_v32_exams: Exams }
