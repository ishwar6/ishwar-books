import type { ReactNode } from 'react'
import { V32Scene } from './v32_panel'

const Pairs = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/v32_pairsScene')).createPairsScene} first="near" title="Which two are a pair?" group="Pairs"
    label="Two clock hands above a list of four numbers. The first hand turns by one radian and its 1 becomes two numbers, 0.54 and 0.84. With neighbours as a pair, 0.84 lands in the second place. With halves, it lands in the third place."
    options={[['near', 'Neighbours'], ['half', 'First and second half']]}
    rows={(m) => [['The list before', '(1, 0, 0, 0)'], ['The turn at position 1', '1 radian'], ['The list after', m === 'near' ? '(0.54, 0.84, 0, 0)' : '(0.54, 0, 0.84, 0)'], ['V3.2 uses it in', m === 'near' ? 'the main attention' : 'the scorer', 'opt-words']]}
    say={(m) => (m === 'near' ? 'The 0.84 lands in place 2.' : 'The same 0.84 lands in place 3.')}
    note="The example of the text, with four numbers. In the scorer, 64 of the 128 numbers turn. The second pair holds two zeros, so turning it changes nothing, and its hand stays still here." />
)

/** The 3D scenes of one page of the DeepSeek-V3.2 paper series. Every key starts with ds_v32_. */
export const SCENES: Record<string, () => ReactNode> = { ds_v32_pairs: Pairs }
