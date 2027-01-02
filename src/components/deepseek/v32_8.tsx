import type { ReactNode } from 'react'
import { COLD, dropped, hit, lucky, REQUESTS, TALK, type Rule } from '../../three/deepseek/v32'
import { V32Scene } from './v32_panel'

const count = (rule: string, step: number, off: boolean) => TALK.filter(([, kind, from], i) => kind === 'thought' && from <= step && dropped(rule as Rule, i, step) === off).length
const RULE: Record<string, string> = {
  v32: 'The thoughts stay until the user asks something new.',
  r1: 'Each new message throws the thoughts away, even in the middle of the work.',
  v4: 'With tools, V4 keeps every thought, also after a new question.',
}
const Notes = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/v32_notesScene')).createNotesScene} first="v32" title="What is still in the text?" group="Rule"
    label="A pile of blocks is the text that the model reads at four requests, 1.1, 1.2, 1.3 and 2.1. It grows with thoughts, tool calls with results, and answers. Under the V3.2 rule all three thoughts slide out of the pile when question 2 arrives. Under the R1 rule each thought leaves at once. Under the V4 rule none leaves."
    options={[['v32', 'V3.2'], ['r1', 'R1'], ['v4', 'V4, tools']]}
    rows={(m, step) => [['Request', REQUESTS[step]], ['Thoughts it can read', String(count(m, step, false)), count(m, step, false) ? 'good' : undefined], ['Thoughts dropped', String(count(m, step, true)), count(m, step, true) ? 'bad' : undefined], ['Calls and results', String(Math.min(2, step))]]}
    say={(m) => RULE[m]}
    note="Mira’s talk from the text. All blocks have the same height here, but real thoughts are often much longer than a call. Calls, results and answers stay under all three rules." />
)

const START: Record<string, string> = {
  p0: 'No good try, so no group can teach. It stays like this for ever.',
  p01: 'Very few groups teach. The start is slow.',
  p1: 'About one group in seven teaches, although 99 of 100 tries fail.',
  p10: 'Now most groups teach. The snowball rolls.',
}
const Start = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/v32_startScene')).createStartScene} first="p1" title="Which groups can teach?" group="Chance of one good try"
    label="One hundred small squares, each a group of 16 tries. Good tries light up, and a group with at least one good try rises. With a chance of 0 no group rises. With 1% about 15 of 100 rise, and with 10% most of them do."
    options={[['p0', '0'], ['p01', '0.1%'], ['p1', '1%'], ['p10', '10%']]}
    rows={(m, step) => [['Tries in the picture', '1,600'], ['By the formula', `${(100 * hit(COLD[m])).toFixed(1)}% of groups`], ['Groups with a good try', step > 1 ? `${lucky(COLD[m])} of 100` : '', m === 'p0' ? 'bad' : 'good']]}
    say={(m) => START[m]}
    note="One draw, picked because it lies close to the formula 1 − (1 − p)¹⁶. Other draws differ a little more. A group rises when it holds at least one good try. At these chances, a group with 16 good tries practically never happens." />
)

/** The 3D scenes of one page of the DeepSeek-V3.2 paper series. Every key starts with ds_v32_. */
export const SCENES: Record<string, () => ReactNode> = { ds_v32_notes: Notes, ds_v32_start: Start }
