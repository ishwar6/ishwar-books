import type { ReactNode } from 'react'
import type { StripStatus } from '../../three/deepseek/p6_stripScene'
import type { TowerStatus } from '../../three/deepseek/p6_towerScene'
import { GENS, STRIP, TOKENS, WINDOW, type Gen, type Mode } from '../../three/deepseek/p6'
import { Modes, Scene } from '../SceneBox'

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

/** The 3D scenes of DeepSeek Part 6. Key: the name in {{SCENE:key|caption}}; every key starts with ds_p6_. */
export const SCENES: Record<string, () => ReactNode> = { ds_p6_token: Tower, ds_p6_strip: Strip }
