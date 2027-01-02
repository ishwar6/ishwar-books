import type { ReactNode } from 'react'
import { LIMIT } from '../../three/deepseek/v32'
import { V32Scene, num } from './v32_panel'

const BOARD: Record<string, string> = {
  place: 'Each column gets the number of the row whose open square it holds.',
  name: 'Sorted by name, columns 1 and 2 are neighbours. One tile seems to cover both.',
  back: 'Back in their places, a column stands between them. The tile is torn, and the gap holds an open square.',
}
const Columns = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/v32_columnsScene')).createColumnsScene} first="place" title="Names are not places" group="Board"
    label="A board of five by five with one open square in each row and column. Each column carries the number of the row whose open square it holds: 2, 4, 1, 5, 3 from left to right. Sorted by these names, the open squares lie on a diagonal, and one tile covers the columns 1 and 2. Back in their places these columns are apart, and the tile is torn in two."
    options={[['place', 'In place'], ['name', 'By name'], ['back', 'Back again']]}
    rows={(m) => [['Columns from left to right', m === 'name' ? '1, 2, 3, 4, 5' : '2, 4, 1, 5, 3'], ['Columns 1 and 2', m === 'name' ? 'neighbours' : 'apart'], ['One tile for both', m === 'name' ? 'looks fine' : m === 'back' ? 'impossible' : 'not placed yet', m === 'back' ? 'bad' : undefined]]}
    say={(m) => BOARD[m]}
    note="A small board of 5 × 5 in place of 2,025 × 2,025. The open squares of rows 1 and 2 are those of the text, and the other three are our choice. Moving columns is only a way to read names. A real tile cannot move with them." />
)

const STEP: Record<string, [string, [string, string, string], string]> = {
  s86: ['86', ['0', '0', '0'], 'All three windows are just below 80%.'],
  s87: ['87', ['1', '1', '1'], 'Step 87 goes over the line. Each rule leaves another rest.'],
  s175: ['175', ['2', '2', '2'], 'Discard-75% starts from a fuller window, so it was full again sooner.'],
  s300: ['300', ['3', '4', '3'], 'Discard-75% had to clean four times, the others three times.'],
}
const Window = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/v32_windowScene')).createWindowScene} first="s300" title="Fill, clean up, go on" group="Stop at step"
    label="Three glass windows fill with the same search, 1,200 tokens in each step. At 80 percent a rule cleans up. Summary leaves 9,000 tokens, Discard-75% leaves about a quarter, and Discard-all leaves only the question. After 300 steps the clean-ups are 3, 4 and 3."
    options={[['s86', '86'], ['s87', '87'], ['s175', '175'], ['s300', '300']]}
    rows={(m, step) => [['Clean-up starts at', `${num(Math.round(LIMIT))} tokens`], ['Clean-ups: Summary', step ? STEP[m][1][0] : ''], ['Clean-ups: Discard-75%', step ? STEP[m][1][1] : ''], ['Clean-ups: Discard-all', step ? STEP[m][1][2] : '']]}
    say={(m) => STEP[m][2]}
    note="Our round numbers: a question of 1,000 tokens (the thin slab at the bottom), 1,200 tokens for each step, and a summary of 8,000 tokens. Real steps are not all equally long." />
)

/** The 3D scenes of one page of the DeepSeek-V3.2 paper series. Every key starts with ds_v32_. */
export const SCENES: Record<string, () => ReactNode> = { ds_v32_columns: Columns, ds_v32_window: Window }
