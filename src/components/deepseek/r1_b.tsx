import type { ReactNode } from 'react'
import type { CloudStatus } from '../../three/deepseek/r1_bCloudScene'
import { CLOUD, DOTS, type CloudMode, PAIR_SCORES, rankLoss, sigma } from '../../three/deepseek/r1_b'
import { Modes, Scene } from '../SceneBox'
import { signed, V32Scene } from './v32_panel'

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

const Rank = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/r1_b_rankScene')).createRankScene} first="lead" title="Only the gap counts" group="Scores of winner and loser"
    label="A surface over the score of the winner and the score of the loser. It is high where the loser scores more and low where the winner scores more. Two lines on it join points with the same gap, and the height along each line does not change."
    options={[['lead', '1.2, 0.4'], ['both', 'Both +1'], ['swap', 'Swapped'], ['far', '3, 0']]}
    rows={(m) => { const [w, l] = PAIR_SCORES[m]; return [['Winner, loser', `${w}, ${l}`], ['Gap', signed(w - l, 1)], ['Chance that the winner wins', sigma(w - l).toFixed(3)], ['Loss', rankLoss(w, l).toFixed(3), 'good'], ['Push on the winner', (1 - sigma(w - l)).toFixed(3)]] }}
    say={(m) => (m === 'lead' ? 'The right order, but some doubt is left.' : m === 'both' ? 'Same gap, same loss: the ball only moved along the line.' : m === 'swap' ? 'The wrong order: a high loss and a strong push.' : 'Almost flat: little is left to learn.')}
    note="The height is the loss. Each line joins pairs of scores with the same gap, 0.8 one way or the other." />
)

/** The 3D scenes of the R1 paper pages, source partb.md. Every key starts with ds_rb_. */
export const SCENES: Record<string, () => ReactNode> = { ds_rb_cloud: Cloud, ds_rb_rank: Rank }
