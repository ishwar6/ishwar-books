import type { ReactNode } from 'react'
import type { LoadStatus } from '../../three/infer/loadScene'
import { Modes, Scene } from '../SceneBox'

const time = (ms: number) => (ms < 1000 ? `${ms.toFixed(0)} ms` : `${(ms / 1000).toFixed(1)} s`)
const END: Record<string, string> = {
  4: 'No queue, and the words keep coming fast enough',
  8: 'Short queues clear again, but the streams are too slow',
  10: 'The seats are full, and the queue keeps growing',
}

function Load() {
  return (
    <Scene<LoadStatus> load={async () => (await import('../../three/infer/loadScene')).createLoadScene} label="A square of 256 seats, one for each answer the server writes at the same time. At 4 requests per second few seats are taken. At 8 many are. At 10 all seats fill after two minutes and a queue starts to grow.">
      {(now, act, ready) => {
        const load = now?.load ?? '4'
        return (
          <>
            <h4>Seats first, then the queue</h4>
            <p className="opt-step">Requests per second</p>
            <Modes label="Requests per second" options={[['4', '4'], ['8', '8'], ['10', '10']]} on={load} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>In the batch</th><td>{now?.batch ?? 0} of 256</td></tr>
                <tr><th>In the queue</th><td>{now?.queue ?? 0}</td></tr>
                <tr><th>Wait for the first word</th><td>{now && now.wait ? time(now.wait) : '...'}</td></tr>
                <tr><th>Gap between words</th><td className={now && now.gap && now.gap <= 50 ? 'good' : ''}>{now && now.gap ? `${now.gap.toFixed(0)} ms` : '...'}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now ? <>&nbsp;</> : now.done ? <>{END[load]}</> : <>After <b>{Math.floor(now.second / 60)}:{String(now.second % 60).padStart(2, '0')}</b> minutes</>}</p>
            <p className="opt-note">Our simulated server from the load sweep, played 15 times faster. A column is one answer and grows evenly to its final length. The colour is the average gap of the whole batch. Green: at most 50 ms, the limit used here.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of LLM Inference Part 6 that are not in InferenceScenes.tsx. Key: the name in {{SCENE:key|caption}}. */
export const SCENES: Record<string, () => ReactNode> = { load: Load }
