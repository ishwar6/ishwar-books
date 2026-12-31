import type { ReactNode } from 'react'
import type { FloorStatus } from '../../three/deepseek/p1_floorScene'
import { MODELS, ORDER, share, size } from '../../three/deepseek/p1'
import { Modes, Scene } from '../SceneBox'

function Floor() {
  return (
    <Scene<FloorStatus> load={async () => (await import('../../three/deepseek/p1_floorScene')).createFloorScene} label="A floor of small tiles, one tile for each billion parameters of a DeepSeek model, with the same scale for all six models. One token arrives and only the tiles that work on it rise: all 67 in the dense 67B model, 21 of 236 in V2, 37 of 671 in V3, 13 of 284 in V4-Flash, 49 of 1,600 in V4-Pro, and in V4.1-Flash 8 of 552 when it reads and 16 when it writes, beside 196 flat tiles of lookup tables.">
      {(now, act, ready) => {
        const id = now?.model ?? 'v3', m = MODELS[id], lit = now?.lit ?? 0, reads = m.read !== undefined
        const say = !now?.done ? null
          : m.active === m.total ? 'Dense: every tile works on every token.'
          : reads ? `${m.read} tiles to read a token, ${m.active} to write one. The floor has ${m.total}.`
          : `${m.active} of ${m.total.toLocaleString('en-US')} tiles work on one token: ${share(m.active, m.total)}.`
        return (
          <>
            <h4>How much of the model does one token use?</h4>
            <Modes label="Model" options={ORDER.map((k) => [k, MODELS[k].short])} on={id} pick={(k) => act((c) => c.choose(k))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Stored{m.tables ? ' (backbone)' : ''}</th><td>{size(m.total)}</td></tr>
                {m.tables && <tr><th>Lookup tables, beside it</th><td>{size(m.tables)}</td></tr>}
                <tr><th>Works on one token</th><td className="good">{reads ? `${size(m.read!)} reading, ${size(m.active)} writing` : size(m.active)}</td></tr>
                <tr><th>Share</th><td>{reads ? `${share(m.read!, m.total)}, ${share(m.active, m.total)}` : share(m.active, m.total)}</td></tr>
                <tr><th>Tiles up now</th><td>{lit}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{say ?? <>&nbsp;</>}</p>
            <p className="opt-note">One tile is 1B parameters. Sizes are the published ones ({m.source}); V4-Pro is published as 1.6T, drawn as 1,600 tiles. The scene shows how many tiles work on a token, not which: in the real model a part is the same for every token, and the experts change.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of DeepSeek Part 1. Key: the name in {{SCENE:key|caption}}; every key starts with ds_p1_. */
export const SCENES: Record<string, () => ReactNode> = { ds_p1_floor: Floor }
