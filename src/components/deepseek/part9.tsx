import type { ReactNode } from 'react'
import type { LbStatus } from '../../three/deepseek/p9_eplbScene'
import type { PoolStatus } from '../../three/deepseek/p9_poolScene'
import { BLOCK_BYTES, BLOCK_TOKENS, blocksOf, bytesOf, COPIES, CUBE_BLOCKS, GPUS, gpuLoads, MEAN, mib, POOL, ratio, SLOT_BYTES, THREE_STEPS, TOKEN_BYTES, type LbMode, type PoolMode } from '../../three/deepseek/p9'
import { Modes, Scene } from '../SceneBox'
import { PLAN } from '../../three/deepseek/p_sums'
import { V32Scene } from './v32_panel'

const n = (x: number) => x.toLocaleString('en-US')
const POOL_OPTIONS: [PoolMode, string][] = [['c8k', '8,192'], ['c32k', '32,768'], ['c131k', '131,072'], ['c1m', '1,048,576']]
function Pool() {
  return (
    <Scene<PoolStatus> load={async () => (await import('../../three/deepseek/p9_poolScene')).createPoolScene} label="Two pools of GPU cache memory, drawn to one scale. On the left, blue cubes pile up: each cube is 64 blocks of the paged pool. The number of cubes grows with the context, from 1 cube to 128 cubes. On the right, one flat amber box is the state slot of the sequence. It is about half a cube and it never changes.">
      {(now, act, ready) => {
        const mode = now?.mode ?? 'c131k', bytes = bytesOf(mode)
        return (
          <>
            <h4>What one request takes</h4>
            <Modes label="Tokens of context" options={POOL_OPTIONS} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Blocks of {BLOCK_TOKENS} tokens</th><td>{n(blocksOf(mode))}</td></tr>
                <tr><th>Cubes of {CUBE_BLOCKS} blocks</th><td>{now ? `${now.shown} of ${POOL[mode].cubes}` : POOL[mode].cubes}</td></tr>
                <tr><th>Block pool</th><td className="good">{mib(bytes).toFixed(1)} MiB</td></tr>
                <tr><th>State slot</th><td>{mib(SLOT_BYTES).toFixed(2)} MiB</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? `${n(POOL[mode].tokens)} tokens fill ${n(blocksOf(mode))} blocks. The state slot is the same size as before.` : <>&nbsp;</>}</p>
            <p className="opt-note">Our calculation from the sizing rules of DeepInfer at commit cdd32f0 (part9_kv_calc.py), not a measurement. One block is {n(BLOCK_BYTES)} bytes after alignment, {TOKEN_BYTES} bytes for each token before it.</p>
          </>
        )
      }}
    </Scene>
  )
}

const LB_SAY: Record<LbMode, string> = {
  one: 'GPU 0 holds the hot expert. Every other GPU waits for it.',
  copies: 'Each GPU holds one copy of the hot expert, a quarter of its tokens.',
}
function Eplb() {
  return (
    <Scene<LbStatus> load={async () => (await import('../../three/deepseek/p9_eplbScene')).createEplbScene} label="Four stacks of boxes, one stack for each GPU. A box is the tokens that one copy of an expert must process. With one copy of each expert, the pink hot expert makes the stack of GPU 0 twice as tall as the average line. With copies, the pink expert is split into four equal boxes, one on each GPU, and the four stacks end near the average line.">
      {(now, act, ready) => {
        const mode = now?.mode ?? 'one', loads = gpuLoads(mode), r = ratio(mode)
        return (
          <>
            <h4>Copy the busy expert</h4>
            <Modes label="Plan" options={[['one', 'One copy each'], ['copies', 'With copies']]} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Tokens on each of {GPUS} GPUs</th><td>{loads.join(', ')}</td></tr>
                <tr><th>Copies of the hot expert</th><td>{COPIES[mode][0]}</td></tr>
                <tr><th>Busiest GPU / average</th><td className={r > 1.5 ? 'bad' : 'good'}>{Math.max(...loads)} / {MEAN} = {r.toFixed(2)}</td></tr>
                <tr><th>Over all three steps</th><td>{THREE_STEPS[mode].toFixed(2)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? LB_SAY[mode] : <>&nbsp;</>}</p>
            <p className="opt-note">Invented loads for 8 experts, step 1 of our toy (part9_toys.py), which copies the two greedy steps of DeepInfer. Pink: the hot expert with 90 tokens. Green: the expert that gets 2 copies.</p>
          </>
        )
      }}
    </Scene>
  )
}

const SORT_SAY: Record<string, string> = {
  g8: 'Safe, but too careful. Good guesses are left out, and the pass takes almost as long.',
  g16: 'The best plan. Every guess that is checked has a chance of at least 0.59.',
  g24: 'The last eight guesses bring little, and each pass takes longer.',
}
const Sorted = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/p9_sortedScene')).createSortedScene} first="g16" title="Sort the guesses, then cut" group="Tokens in the pass"
    label="Twenty bars in four rows, one row for each request. The height is the chance that a guess survives. The bars move into one row, from high to low. Then a wall cuts the row: the bars in front of it are checked and the others turn grey."
    options={[['g8', '8'], ['g16', '16'], ['g24', '24']]}
    rows={(m) => [['Real tokens + guesses', `4 + ${PLAN[m].checked}`], ['Expected tokens', PLAN[m].expected], ['Time of the pass', `${PLAN[m].ms} ms`], ['Tokens for each ms', PLAN[m].rate, m === 'g16' ? 'good' : 'bad']]}
    say={(m) => SORT_SAY[m]}
    note="The toy of the text: A (blue) is code, D (green) is JSON, B (violet) and C (pink) are chat. The chances and the times are invented." />
)

/** The 3D scenes of DeepSeek Part 9. Key: the name in {{SCENE:key|caption}}; every key starts with ds_p9_. */
export const SCENES: Record<string, () => ReactNode> = { ds_p9_pool: Pool, ds_p9_eplb: Eplb, ds_p9_sorted: Sorted }
