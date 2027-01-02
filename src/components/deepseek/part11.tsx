import type { ReactNode } from 'react'
import { ASK, scan, sums } from '../../three/deepseek/p_sums'
import { V32Scene, num } from './v32_panel'

const Prefix = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/p11_prefixScene')).createPrefixScene} first="end" title="Twenty requests, one growing text" group="What changes"
    label="Twenty long bars, one behind the other, each a little longer than the last. Blue is text that the cache already holds, and pink is text that the model must process. When text is only added at the end, each bar has a short pink tip. With a clock near the top, every bar is pink."
    options={[['end', 'Only the end'], ['clock', 'A clock at token 51']]}
    rows={(m, step) => { const t = sums(m, Math.min(ASK.n, step + 1)); return [['Tokens sent', num(t.all)], ['Found in the cache', num(t.hit), 'good'], ['Processed again or new', num(t.made), 'bad'], ['Hit rate', `${((100 * t.hit) / t.all).toFixed(1)}%`]] }}
    say={(m) => (m === 'end' ? 'After the first request, only the 1,000 new tokens cost work.' : 'The 50 tokens before the clock still match. Everything after it is processed again.')}
    note="The example of the text: 20,000 tokens at first, and 1,000 more in each request. The 50 tokens that match are too few to see." />
)

const Bar = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/p11_barScene')).createBarScene} first="012" title="The best 2 of 12" group="Order of the blocks"
    label="Twelve columns in three blocks, with their scores as heights. The kernel reads one block at a time. Columns above a glass bar enter the buffer and light up. Then only the best two stay green, and the bar rises to the smaller of them. At the end 10 and 9 are left."
    options={[['012', '0, 1, 2'], ['120', '1, 2, 0'], ['201', '2, 0, 1']]}
    rows={(m, step) => { const s = step ? scan([...m].map(Number))[step - 1] : null; return [['Bar', s && Number.isFinite(s.bar) ? s.bar : 'none yet'], ['Buffer', s ? s.buffer.join(', ') : 'empty'], ['Entered so far', s?.entered ?? 0], ['Given to small top-k calls', s?.work ?? 0]] }}
    say={(m) => `10 and 9, in every order. Here the small top-k calls got ${scan([...m].map(Number))[5].work} numbers.`}
    note="Orange: in the buffer. Green: the best two after a small top-k. The first order is the worked example. The small top-k runs when the buffer holds 4 numbers or more, and once at the end." />
)

/** The 3D scenes of the page on the late-2026 releases. Every key starts with ds_p11_. */
export const SCENES: Record<string, () => ReactNode> = { ds_p11_prefix: Prefix, ds_p11_bar: Bar }
