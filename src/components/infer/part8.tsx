import type { ReactNode } from 'react'
import type { ServerStatus } from '../../three/infer/serverScene'
import type { PrefixStatus } from '../../three/infer/prefixScene'
import RUNS from '../../three/infer/serverLoad.json'
import PREFIX from '../../three/infer/sharedPrefix.json'
import { Modes, Scene } from '../SceneBox'

const share = (v = 0) => `${(v * 100).toFixed(0)}%`

function Server() {
  return (
    <Scene<ServerStatus> load={async () => (await import('../../three/infer/serverScene')).createServerScene} label="A batch with 256 places, a queue in front of it and the KV cache beside it. At 75 percent load at most 33 places are taken and nobody waits. At 120 percent all 256 fill, up to 25 requests wait, and the cache is never half full.">
      {(now, act, ready) => {
        const load = now?.load ?? '75', run = RUNS[load]
        return (
          <>
            <h4>The batch at two loads</h4>
            <Modes label="Load, as a share of capacity" options={[['75', '75% load'], ['120', '120% load']]} on={load} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th></th><th>now</th><th>highest</th></tr></thead>
              <tbody>
                <tr><th>In the batch</th><td>{now?.running ?? 0}</td><td>{now?.top.running ?? 0}</td></tr>
                <tr><th>Waiting</th><td>{now?.waiting ?? 0}</td><td>{now?.top.waiting ?? 0}</td></tr>
                <tr><th>KV cache in use</th><td>{share(now?.kv)}</td><td>{share(now?.top.kv)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? <>A token every <b>{run.tpot.toFixed(0)}</b> ms. {load === '75' ? 'Every request was fast enough' : 'No request was fast enough'}</> : <><b>{now?.seconds ?? 0}</b> seconds after the first reading</>}</p>
            <p className="opt-note">One small box is one request. Real readings of the T4 server, played 8 times faster. At 75% there is one reading every 10 seconds, and the boxes glide between them. The time for each token is the median of the whole run.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Prefix() {
  return (
    <Scene<PrefixStatus> load={async () => (await import('../../three/infer/prefixScene')).createPrefixScene} label="Eight requests above, the GPU memory below. Without prefix caching every request puts its own 136 blocks in memory, 1,088 in all. With it, the first request stores the 128 shared blocks, the other seven point to them, and memory holds 192 blocks.">
      {(now, act, ready) => {
        const mode = now?.mode ?? 'off'
        return (
          <>
            <h4>Eight prompts, one shared start</h4>
            <Modes label="Prefix caching" options={[['off', 'Cache off'], ['on', 'Cache on'], ['early', 'First token differs']]} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Requests</th><td>{now?.asked ?? 0} of 8</td></tr>
                <tr><th>Prompt tokens computed</th><td>{(now?.read ?? 0).toLocaleString('en-US')}</td></tr>
                <tr><th>Blocks in memory</th><td>{(now?.blocks ?? 0).toLocaleString('en-US')}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>Orange: the shared start. Green: its own part</> : mode === 'early' ? <>One changed token, and nothing is shared</> : <>Median first wait in our test: <b>{mode === 'off' ? `${(PREFIX.waitOff / 1000).toFixed(2)} s` : `${PREFIX.waitOn} ms`}</b></>}</p>
            <p className="opt-note">An illustration of the prompts in our test, counted in blocks of 16 tokens. One box is 8 blocks. The blocks for the answers are left out. The two waits are measured; the third case is not.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of LLM Inference Part 8. Key: the name in {{SCENE:key|caption}}. */
export const SCENES: Record<string, () => ReactNode> = { server: Server, prefix: Prefix }
