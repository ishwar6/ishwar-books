import type { ReactNode } from 'react'
import type { AbsorbStatus } from '../../three/deepseek/p2_absorbScene'
import type { RouteStatus } from '../../three/deepseek/p2_routeScene'
import { CACHED, EXPERTS, FAIR, HEADS, KEPT, LOAD, NODES, NOTE, PICK, PLACE, READ, SCALE, SHARED, stats, TOKEN } from '../../three/deepseek/p2'
import { Modes, Scene } from '../SceneBox'
import { PASSES, SPLIT } from '../../three/deepseek/p_sums'
import { V32Scene, num } from './v32_panel'

const n = (x: number) => x.toLocaleString('en-US')
const ROUTE_SAY = {
  token: ['Every expert gets a score for this token.', 'Four nodes are kept. The other four are out.', `${PICK} experts and the shared expert run. The other ${EXPERTS - PICK} rest.`],
  free: ['A few experts take most of the tokens, and 6 get none.'],
  bias: ['Step 1: the bias is still 0 for every expert.', 'Step 400: every expert is near the fair share.'],
}
function Route() {
  return (
    <Scene<RouteStatus> load={async () => (await import('../../three/deepseek/p2_routeScene')).createRouteScene} label="One MoE layer of DeepSeek-V3 as a field of 256 bars, in 8 rows of 32, one row for each node. Every bar first shows the score of its expert for one token. Then 4 rows are kept, and then 8 bars light up beside the shared expert.">
      {(now, act, ready) => {
        const stage = now?.stage ?? 0
        return (
          <>
            <h4>256 experts, 8 at work</h4>
            <div className="opt-modes"><button disabled={!ready} onClick={() => act((c) => c.again())}>Route the token again</button></div>
            <table>
              <tbody>
                <tr><th>Experts in the layer</th><td>{EXPERTS} + {SHARED} shared</td></tr>
                <tr><th>Nodes kept</th><td>{stage >= 1 ? `${KEPT} of ${NODES}: ${TOKEN.nodes.join(', ')}` : `at most ${KEPT} of ${NODES}`}</td></tr>
                <tr><th>Experts that run</th><td className="good">{PICK} + {SHARED} shared</td></tr>
                <tr><th>The {PICK} gates add up to</th><td>{SCALE}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{ROUTE_SAY.token[Math.min(stage, 2)]}</p>
            <p className="opt-note">One random token through a router of V3’s shape with random weights (part2_router.py). The height of a bar is first the score, then the choice.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Load() {
  return (
    <Scene<RouteStatus> load={async () => (await import('../../three/deepseek/p2_routeScene')).createLoadScene} label="The 256 routed experts of one MoE layer as a field of bars. The height of a bar is the number of tokens the expert received in one batch. With no balancing a few bars tower over the rest and some are at zero. With the bias rule the field starts as uneven and is nearly flat at step 400.">
      {(now, act, ready) => {
        const mode = now?.mode === 'bias' ? 'bias' : 'free', stage = now?.stage ?? 0
        const load = stats(mode === 'free' ? LOAD.free : stage ? LOAD.last : LOAD.first)
        return (
          <>
            <h4>Who gets the tokens?</h4>
            <Modes label="Rule" options={[['free', 'No balancing'], ['bias', 'Bias rule']]} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Fair share</th><td>{FAIR} tokens</td></tr>
                <tr><th>Busiest expert</th><td className={load.maxvio > 1 ? 'bad' : 'good'}>{load.top}</td></tr>
                <tr><th>Idlest expert</th><td>{load.low}</td></tr>
                <tr><th>MaxVio</th><td className={load.maxvio > 1 ? 'bad' : 'good'}>{load.maxvio.toFixed(2)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{ROUTE_SAY[mode][Math.min(stage, ROUTE_SAY[mode].length - 1)]}</p>
            <p className="opt-note">Our simulation (part2_balance.py): 4,096 random tokens in a batch, no node limit. The rows are only a way to lay out 256 bars. Pink: twice the fair share or more.</p>
          </>
        )
      }}
    </Scene>
  )
}

const READ_SAY = { naive: 'Six towers were rebuilt to read six notes.', absorb: 'The query changed once. No tower was built. The score is the same.' }
function Absorb() {
  return (
    <Scene<AbsorbStatus> load={async () => (await import('../../three/deepseek/p2_absorbScene')).createAbsorbScene} label="Six cached tokens lie in a row. Each is a flat green note with a thin position key. In the naive order a tall tower of keys and values is rebuilt above every note before the query can read it. In the absorbed order the query becomes flat once and then reads the flat notes directly.">
      {(now, act, ready) => {
        const mode = now?.mode ?? 'naive', r = READ[mode], read = now?.read ?? 0
        return (
          <>
            <h4>Read the note, do not open it</h4>
            <Modes label="Order" options={[['naive', 'Rebuild'], ['absorb', 'Absorbed']]} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Stored for each token</th><td>{NOTE} + {PLACE}</td></tr>
                <tr><th>Rebuilt for each token</th><td className={r.rebuilt ? 'bad' : 'good'}>{n(r.rebuilt)}</td></tr>
                <tr><th>Multiply-adds for each token</th><td className={r.rebuilt ? 'bad' : 'good'}>{n(r.ops)}</td></tr>
                <tr><th>Tokens read</th><td>{read} of {CACHED}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? READ_SAY[mode] : <>&nbsp;</>}</p>
            <p className="opt-note">Counts for one layer of DeepSeek-V3 and one cached token (part2_kv.py). A tower stands for the keys (blue) and values (violet) of all {HEADS} heads: {HEADS} × (128 + 128) = {n(READ.naive.rebuilt)} numbers.</p>
          </>
        )
      }}
    </Scene>
  )
}

const SPLIT_SAY: Record<string, string> = {
  big: 'Two large experts do all the work. Each one must know many things.',
  small: 'The same amount of work, spread over eight narrow experts.',
  shared: 'One small expert now runs for every token. The router picks the other seven.',
}
const Split = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/p2_splitScene')).createSplitScene} first="big" title="Cut the experts, keep the work" group="Shape of the layer"
    label="Sixteen large blocks stand in a square. Two of them rise, because one token uses them. Then each block is cut into four small blocks, and eight small blocks rise. In the last state one small block is always raised, and seven others are picked."
    options={[['big', 'Big'], ['small', 'Small'], ['shared', 'Small + shared']]}
    rows={(m) => [['Experts in the layer', SPLIT[m].stored], ['One token uses', SPLIT[m].used], ['Work for one token', 'the same', 'opt-words'], ['Possible teams', num(SPLIT[m].teams), m === 'big' ? 'bad' : 'good']]}
    say={(m) => SPLIT_SAY[m]}
    note="The size of a block is its share of the weights. Which blocks rise is only an example. The last count is ours: 7 experts from the 63 that the router may pick." />
)

const DRAFT_SAY: Record<string, string> = {
  plain: 'One pass, one word. Five words need five passes.',
  good: 'Each pass checks the old guess and writes the next word itself.',
  miss: 'The first guess was wrong. The main model writes its own word, and only the guess is lost.',
}
const Drafts = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/p2_draftsScene')).createDraftsScene} first="good" title="Write one word, guess the next" group="Guesses"
    label="Stairs, one for each pass of the main model. On each stair stand the words of that pass: a tall block for a word that is settled and a flat block for a guess. Without guesses the sentence takes five stairs, with good guesses three, and with one wrong guess four."
    options={[['plain', 'No guesses'], ['good', 'All right'], ['miss', 'First one wrong']]}
    rows={(m, step) => { const seen = PASSES[m].slice(0, step + 1); return [['Passes so far', seen.length], ['Words settled', seen.flat().filter(([, g]) => g === 'main' || g === 'kept').length, 'good'], ['Guesses lost', m === 'miss' ? 1 : 0, m === 'miss' ? 'bad' : undefined]] }}
    say={(m) => DRAFT_SAY[m]}
    note="Blue: written by the main model. Flat: a guess of the MTP module, pink if it turns out wrong. Green: a guess that the next pass accepted. Our example, after the first word “The”." />
)

/** The 3D scenes of DeepSeek Part 2. Key: the name in {{SCENE:key|caption}}; every key starts with ds_p2_. */
export const SCENES: Record<string, () => ReactNode> = { ds_p2_route: Route, ds_p2_load: Load, ds_p2_absorb: Absorb, ds_p2_split: Split, ds_p2_drafts: Drafts }
