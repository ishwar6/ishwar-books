import type { ReactNode } from 'react'
import type { CloudStatus } from '../../three/deepseek/r1_bCloudScene'
import { CLOUD, DOTS, type CloudMode } from '../../three/deepseek/r1_b'
import { Modes, Scene } from '../SceneBox'

const MODES: [CloudMode, string][] = [['shift', 'Rewards 5 and 6, no baseline'], ['base', 'Rewards 5 and 6, baseline 5.1425'], ['plain', 'Rewards 0 and 1, no baseline']]
const SAY: Record<CloudMode, string> = {
  shift: 'The cloud is much wider than the arrow is long.',
  base: 'Same samples, same average in the long run. Most of the noise is gone.',
  plain: 'With rewards of 0 and 1 the noise is small from the start.',
}

function Cloud() {
  return (
    <Scene<CloudStatus> load={async () => (await import('../../three/deepseek/r1_bCloudScene')).createCloudScene} label="A cloud of 200 dots around a short arrow, the true gradient. With 5 added to every reward and no baseline, the dots are spread wide and 50 of them point away from the arrow. With a baseline, all the dots sit close to the tip of the arrow.">
      {(now, act, ready) => {
        const mode = now?.mode ?? 'shift', c = CLOUD[mode]
        return (
          <>
            <h4>One update, 200 times</h4>
            <Modes label="Rewards and baseline" options={MODES} on={mode} pick={(m) => act((s) => s.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Variance of one estimate</th><td className={mode === 'shift' ? '' : 'good'}>{c.variance.toFixed(mode === 'shift' ? 2 : 4)}</td></tr>
                <tr><th>Mean distance of a dot from the true gradient</th><td>{c.off.toFixed(3)}</td></tr>
                <tr><th>Length of the true gradient</th><td>0.142</td></tr>
                <tr><th>Dots that point away from it</th><td className={c.wrong ? '' : 'good'}>{c.wrong} of {DOTS}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done || mode !== 'shift' ? SAY[mode] : <>&nbsp;</>}</p>
            <p className="opt-note">One dot is the mean of 100 samples. The four numbers of an update add up to 0, so three directions show all of it. Pink dots point away from the true gradient. Computed by r1_partb_cloud.py.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of the R1 paper pages, source partb.md. Every key starts with ds_rb_. */
export const SCENES: Record<string, () => ReactNode> = { ds_rb_cloud: Cloud }
