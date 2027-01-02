import type { ReactNode } from 'react'
import type { StripStatus } from '../../three/deepseek/p6_stripScene'
import type { TowerStatus } from '../../three/deepseek/p6_towerScene'
import { GENS, STRIP, TOKENS, WINDOW, type Gen, type Mode } from '../../three/deepseek/p6'
import { Modes, Scene } from '../SceneBox'
import { streams } from '../../three/deepseek/p_sums'
import { V32Scene, num } from './v32_panel'

function Tower() {
  return (
    <Scene<TowerStatus> load={async () => (await import('../../three/deepseek/p6_towerScene')).createTowerScene} label="The memory that one token of context needs, drawn as a tower with one slab for each layer of the model. The 2023 model is a tall block of 95 wide slabs. Each later model has thinner slabs, and DeepSeek-V4.1-Flash keeps only four small slabs.">
      {(now, act, ready) => {
        const gen: Gen = now?.gen ?? 'g67', g = GENS[gen]
        return (
          <>
            <h4>One token of context</h4>
            <Modes label="Model" options={[['g67', '67B'], ['v3', 'V3'], ['v32', 'V3.2'], ['v4', 'V4-Flash'], ['v41', 'V4.1-Flash']]} on={gen} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Layers that store</th><td>{g.stores} of {g.layers}</td></tr>
                <tr><th>One of them stores</th><td>{g.one}</td></tr>
                <tr><th>All layers, one token</th><td className={gen === 'v41' ? 'good' : undefined}>{g.bytes.toLocaleString('en-US')} bytes</td></tr>
                <tr><th>1,048,576 tokens</th><td>{g.gb} GB</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? g.say : <>&nbsp;</>}</p>
            <p className="opt-note">One slab is one layer, and its area is the bytes that the layer stores for one token. A dot is a layer that stores nothing for each token. In V4-Flash the wide slabs are CSA layers and the thin ones are HCA layers. Numbers: our script, from the config files.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Strip() {
  return (
    <Scene<StripStatus> load={async () => (await import('../../three/deepseek/p6_stripScene')).createStripScene} label="A strip of 48 tokens. Below it, the stored entries: one for each token, or one for each 4 tokens, or one for each 16 tokens. A query at the end of the strip lights the few entries it reads, and the last 4 tokens that it reads exactly.">
      {(now, act, ready) => {
        const mode: Mode = now?.mode ?? 'csa', s = STRIP[mode]
        return (
          <>
            <h4>What is stored, what is read</h4>
            <Modes label="Layer" options={[['all', 'Every token'], ['csa', 'CSA'], ['hca', 'HCA']]} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Entries drawn</th><td>{s.drawn}</td></tr>
                <tr><th>For 1,048,576 tokens</th><td className={mode === 'all' ? 'bad' : 'good'}>{s.stored}</td></tr>
                <tr><th>A query reads</th><td>{s.reads}</td></tr>
                <tr><th>Bytes per token</th><td>{s.bytes}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? s.say : <>&nbsp;</>}</p>
            <p className="opt-note">The drawing is small: {TOKENS} tokens, a window of {WINDOW} tokens in place of 128, and 16 tokens in one HCA entry in place of 128. The window is the last 128 tokens, read exactly. “Every token” is DeepSeek-V3.2, and the other numbers are for one layer of V4-Flash.</p>
          </>
        )
      }}
    </Scene>
  )
}

const SHARE_SAY: Record<string, string> = {
  store: 'Four layers store entries. The other 36 read what these four keep.',
  prompt: 'The prompt needs only the left half. Its output also fills the store of layer 20.',
  write: 'A new token passes all 40 layers and reads the four stores on its way.',
}
const Share = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/p6_shareScene')).createShareScene} first="store" title="Forty layers, four stores" group="Show"
    label="Two stacks of 20 layers. Layers 2, 8 and 14 on the left and layer 20 on the right are green and have a block beside them: 178, 178, 178 and 356 bytes for each token. A prompt token climbs only the left stack. A new token climbs both."
    options={[['store', 'Who stores'], ['prompt', 'Read the prompt'], ['write', 'Write a token']]}
    rows={(m) => [['Layers that store', '2, 8, 14, 20'], ['Bytes for each token', '3 \u00d7 178 + 356 = 890', 'good'], ['Layers for one token', m === 'store' ? '' : m === 'prompt' ? '20 of 40' : '40 of 40']]}
    say={(m) => SHARE_SAY[m]}
    note="The width of a green block is its number of bytes. Left out: each layer also keeps its own window, and the last 128 tokens of a prompt run through the right half too." />
)

const Streams = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/p6_streamsScene')).createStreamsScene} first="free" title="The same two streams, 40 layers later" group="Mixing matrix"
    label="Two lines run through 40 gates. The height shows the size of the number, with one step for each factor of ten. With rows that sum to 1.2 both lines climb from 4 and 2 to about 4,400. With rows and columns that sum to 1 they meet at 3 and stay there."
    options={[['free', 'Rows sum to 1.2'], ['fixed', 'Rows and columns sum to 1']]}
    rows={(m) => { const v = streams(m), e = v[40]; return [['Start', '4 and 2'], ['After 1 layer', v[1].map((x) => x.toFixed(2)).join(' and ')], ['After 40 layers', e.map((x) => (x > 99 ? num(Math.round(x)) : x.toFixed(2))).join(' and '), m === 'free' ? 'bad' : 'good'], ['The sum grew by', m === 'free' ? `${num(Math.round((e[0] + e[1]) / 6))} times` : 'nothing', 'opt-words']] }}
    say={(m) => (m === 'free' ? 'Only 20% too much in each layer, and the sum is 1,470 times larger.' : 'The streams mix until they are equal. Their sum is still 6.')}
    note="The two matrices of the text, used again in every layer. Only the bypass is shown, without the outputs that real layers add." />
)

/** The 3D scenes of DeepSeek Part 6. Key: the name in {{SCENE:key|caption}}; every key starts with ds_p6_. */
export const SCENES: Record<string, () => ReactNode> = { ds_p6_token: Tower, ds_p6_strip: Strip, ds_p6_share: Share, ds_p6_streams: Streams }
