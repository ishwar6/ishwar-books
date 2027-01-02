import type { ReactNode } from 'react'
import { ANSWERS } from '../../three/deepseek/v32'
import { V32Scene, type Row } from './v32_panel'

const DRIFT: Record<string, string> = {
  d1: 'Only C is bad and far away. A is far away too, but it is a good answer.',
  d5: 'The limit is higher than every drift, so nothing is masked.',
  all: 'A mistake: without the first condition, the best teacher is lost too.',
}
const GONE: Record<string, string[]> = { d1: ['C'], d5: [], all: ['A', 'C'] }
const Drift = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/v32_driftScene')).createDriftScene} first="d1" title="Which answers are masked?" group="Rule"
    label="Three answers, A, B and C, with one bar for each of their two tokens. The bar is the logarithm of old chance divided by new chance. The two bars of an answer melt into their average, the drift: 0.347, 0.020 and 0.458. Then a glass plate shows the limit, and an answer that is bad and above the plate turns grey."
    options={[['d1', 'Limit 0.1'], ['d5', 'Limit 0.5'], ['all', 'Drift alone']]}
    rows={(m, step) => ANSWERS.map((a): Row => [`${a.name}, advantage ${a.good ? '+0.50' : '−0.25'}`, step < 1 ? '' : step < 2 ? a.drift.toFixed(3) : `${a.drift.toFixed(3)}, ${GONE[m].includes(a.name) ? 'masked' : 'stays'}`, step > 1 && GONE[m].includes(a.name) ? 'bad' : undefined])}
    say={(m) => DRIFT[m]}
    note="The three answers of the text. A bar below the floor is a token that became more likely. “Drift alone” uses the limit 0.1 but forgets to ask if the answer was bad." />
)

const ROUTE: Record<string, string> = {
  write: 'Experts 1 and 2 work, and the program saves this choice.',
  free: 'Expert 3 wins by a hair. The output jumps, and the lesson goes to the wrong expert.',
  keep: 'The saved list decides. The same two experts work, and the output is the same.',
}
const Experts = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/v32_expertsScene')).createExpertsScene} first="write" title="One token, two experts" group="Program"
    label="Four experts as towers, with their router scores as heights. Experts 2 and 3 are almost equally tall. A token sends packets to the two experts that work, and they send their answers to the output at the back. While writing, experts 1 and 2 give 1.66. In training with a free choice, experts 1 and 3 give 0.00. With the saved choice the output is 1.66 again."
    options={[['write', 'Writing'], ['free', 'Training, free'], ['keep', 'Training, kept']]}
    rows={(m, step) => [['Score of expert 2', '1.3000'], ['Score of expert 3', m === 'write' ? '1.2999' : '1.3001'], ['Experts that work', step ? (m === 'free' ? '1 and 3' : '1 and 2') : ''], ['Output', step > 2 ? (m === 'free' ? '0.00' : '1.66') : '', m === 'free' ? 'bad' : 'good']]}
    say={(m) => ROUTE[m]}
    note="The toy router of the text: the best two of four. In training, rounding adds 0.0002 to the score of expert 3. That is far too little to see in the towers, and it is enough to swap the two." />
)

/** The 3D scenes of one page of the DeepSeek-V3.2 paper series. Every key starts with ds_v32_. */
export const SCENES: Record<string, () => ReactNode> = { ds_v32_drift: Drift, ds_v32_experts: Experts }
