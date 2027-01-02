import type { ReactNode } from 'react'
import { V32Scene } from './v32_panel'

const CREDIT: Record<string, { a: string; r: string; free: string; clip: string; say: string }> = {
  good: { a: '0.75', r: '1.5', free: '1.125', clip: '0.9', say: 'Past 1.2 the credit stays at 0.9. Going further brings nothing.' },
  fall: { a: '−0.25', r: '0.6', free: '−0.15', clip: '−0.2', say: 'Below 0.8 the credit stays at −0.2. The push down has stopped.' },
  rise: { a: '−0.25', r: '1.5', free: '−0.375', clip: '−0.3', say: 'No stop on this side. A wrong answer that rises is still pushed down.' },
}
const Credit = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/v32_creditScene')).createCreditScene} first="good" title="Where does the credit stop?" group="Token"
    label="Two rows of columns along the ratio of a token. The row of the right answer climbs until the ratio 1.2 and is then flat at 0.9. The row of a wrong answer is flat at minus 0.2 below the ratio 0.8, and goes down without a limit above it. A ball walks along one row."
    options={[['good', 'Right, rises'], ['fall', 'Wrong, falls'], ['rise', 'Wrong, rises']]}
    rows={(m) => { const v = CREDIT[m]; return [['Advantage', v.a], ['Ratio at the end', v.r], ['Ratio × advantage', v.free], ['Clipped ratio × advantage', v.clip], ['The smaller one counts', m === 'rise' ? v.free : v.clip, m === 'good' ? 'good' : 'bad']] }}
    say={(m) => CREDIT[m].say}
    note="Grey columns are the clipped part. The thin line is the credit without a clip. The limits 0.8 and 1.2 are our example, as in the table." />
)

const Leash = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/v32_leashScene')).createLeashScene} first="eq7" title="Two leashes, one valley" group="Slope"
    label="The true KL as a valley over two scores, the score of cup and the score of box. A ball starts at the new model and slides to the reference, the lowest point. With Equation 7 the score of cup first rises. With plain k3 it falls from the first step, and the path bends the other way."
    options={[['eq7', 'Equation 7'], ['k3', 'Plain k3']]}
    rows={(m) => [['Slope for teapot', m === 'eq7' ? '+0.127' : '+0.331'], ['Slope for cup', m === 'eq7' ? '−0.039' : '+0.057', m === 'eq7' ? 'good' : 'bad'], ['Slope for box', m === 'eq7' ? '−0.088' : '−0.389'], ['Weight of one “box”', m === 'eq7' ? '−0.805' : '−4']]}
    say={(m) => (m === 'eq7' ? 'The pull of the true KL: “cup” goes up first, then home.' : 'Too strong, and the score of “cup” goes the wrong way at once.')}
    note="The numbers are the slopes at the start. Training moves against them. The path is our own small descent with exact averages over three words, so both reach the reference. With real samples, one rare word can pull with its whole weight." />
)

/** The 3D scenes of one page of the DeepSeek-V3.2 paper series. Every key starts with ds_v32_. */
export const SCENES: Record<string, () => ReactNode> = { ds_v32_credit: Credit, ds_v32_leash: Leash }
