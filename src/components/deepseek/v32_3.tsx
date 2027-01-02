/* Parts 3 and 4 of this series do not exist. This slot holds the scenes of Part 1 (ds_v32_field) and Part 2 (ds_v32_judges). */
import type { ReactNode } from 'react'
import { FIELD, LOSS, type Pick } from '../../three/deepseek/v32'
import { V32Scene, num } from './v32_panel'

const FIELD_SAY: Record<Pick, string> = {
  best: 'Almost nothing is lost. But to find these 64, we had to read everything first.',
  first: 'One recent token is given up for the first token of the text. That helps a lot.',
  recent: 'The newest 64 alone are not enough.',
  random: 'The same number of tokens, but the wrong ones. The model is lost.',
}
const Field = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/v32_fieldScene')).createFieldScene} first="best" title="Which 64 get read?" group="How to choose"
    label="A field of 1,536 tiles, one for each token. By one of four rules, 64 tiles rise and the others go dark. A column beside the field shows the loss: 2.413 for the best 64, 2.948 for the first token and the newest 63, 4.874 for the newest 64, and 8.145 for random ones."
    options={[['best', 'Best'], ['first', 'Recent + first'], ['recent', 'Recent'], ['random', 'Random']]}
    rows={(m, step) => [['Tokens in the field', num(FIELD.n)], ['Tokens that may be read', step ? `${FIELD.keep}, about 4%` : 'all'], ['Loss with all tokens', LOSS.all.toFixed(3)], ['Loss with these 64', step > 1 ? LOSS[m as Pick].toFixed(3) : '', m === 'best' ? 'good' : 'bad']]}
    say={(m) => FIELD_SAY[m as Pick]}
    note="The losses are those of our test with Qwen2.5-0.5B, where a token could read 1,536 tokens on average. The places of “best” and “random” are only an example: in the test they are chosen again for each token." />
)

const Judges = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/v32_judgesScene')).createJudgesScene} first="relu" title="The score as a roof" group="ReLU"
    label="A landscape over two directions: how well a word matches judge 1, and how well it matches judge 2. The height is the score. With ReLU the landscape is a folded roof that never goes below zero: teapot stands at 6, silver at 2, and the word and at 0. Without ReLU it is one flat slope: teapot 5, silver minus 2, and minus 3."
    options={[['relu', 'With ReLU'], ['plain', 'Without ReLU']]}
    rows={(m) => [['teapot, key (3, −1)', m === 'relu' ? '6' : '5'], ['silver, key (−2, 2)', m === 'relu' ? '2' : '−2', m === 'relu' ? 'good' : 'bad'], ['and, key (−1, −1)', m === 'relu' ? '0' : '−3']]}
    say={(m) => (m === 'relu' ? 'The folds let each judge speak alone. Silver keeps its clue.' : 'One flat slope: two judges now do the work of one.')}
    note="Two judges with trust 2 and 1, as in the story. The height is Equation 1. A pink part lies below zero. In V3.2 there are 64 judges, and each compares 128 numbers." />
)

/** The 3D scenes of one page of the DeepSeek-V3.2 paper series. Every key starts with ds_v32_. */
export const SCENES: Record<string, () => ReactNode> = { ds_v32_field: Field, ds_v32_judges: Judges }
