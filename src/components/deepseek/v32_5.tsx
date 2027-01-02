import type { ReactNode } from 'react'
import { full, sparse } from '../../three/deepseek/v32'
import { V32Scene, num } from './v32_panel'

const SAY: Record<string, string> = {
  t1000: 'Nothing can be skipped yet, and the scores come on top. Sparse costs more.',
  t2048: 'The bend: from here on, no more tokens are read in full.',
  t2176: 'The crossing: now both cost the same.',
  t6000: 'The gap opens. Only the cheap scores still grow.',
}
const Cross = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/v32_crossScene')).createCrossScene} first="t1000" title="First the bend, then the crossing" group="Place of the new token"
    label="Two sheets show the work for one new token. Left to right is its place in the text, and front to back is how many tokens may be read in full. Full attention is a steep flat sheet. Sparse attention climbs just above it, bends where the limit is full, and then passes below it."
    options={[['t1000', '1,000'], ['t2048', '2,048'], ['t2176', '2,176'], ['t6000', '6,000']]}
    rows={(m) => { const t = Number(m.slice(1)), a = full(t), b = sparse(t); return [['Tokens to read', num(t)], ['Full: 17 × t', `${num(a)} glances`, a > b ? 'bad' : undefined], ['Sparse: t + 17 × min(t, k)', `${num(b)} glances`, a > b ? 'good' : a < b ? 'bad' : undefined]] }}
    say={(m) => SAY[m]}
    note="The two balls walk along k = 2,048, the value of V3.2. Front to back, k goes from 4,096 to 256. Our count of glances, for attention while the model writes. It is not a measured time." />
)

/** The 3D scenes of one page of the DeepSeek-V3.2 paper series. Every key starts with ds_v32_. */
export const SCENES: Record<string, () => ReactNode> = { ds_v32_cross: Cross }
