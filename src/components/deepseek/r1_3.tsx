import type { ReactNode } from 'react'
import type { UsefulStatus } from '../../three/deepseek/r1_3_usefulScene'
import { CHANCES, SIZES, useful } from '../../three/deepseek/r1_3'
import { Modes, Scene } from '../SceneBox'

function Useful() {
  return (
    <Scene<UsefulStatus> load={async () => (await import('../../three/deepseek/r1_3_usefulScene')).createUsefulScene} label="A landscape. One direction is the chance that one answer is right, the other is the size of the group. The height is the chance that the group holds both right and wrong answers. It is 0 at both edges and rises faster for larger groups.">
      {(now, act, ready) => {
        const p = now?.p ?? 0.01, size = now?.size ?? 16, v = useful(p, size)
        return (
          <>
            <h4>Will this group teach anything?</h4>
            <p className="opt-step">Chance that one answer is right</p>
            <Modes label="Chance that one answer is right" options={CHANCES.map((c) => [`p${c}`, String(c)])} on={`p${p}`} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <p className="opt-step" style={{ marginTop: 10 }}>Answers in the group</p>
            <Modes label="Answers in the group" options={SIZES.map((n) => [`g${n}`, String(n)])} on={`g${size}`} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>All right</th><td>{(p ** size).toFixed(3)}</td></tr>
                <tr><th>All wrong</th><td>{((1 - p) ** size).toFixed(3)}</td></tr>
                <tr><th>Both kinds: useful</th><td className="good">{v.toFixed(3)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>&nbsp;</> : v === 0 ? 'Never right: no group of any size helps.' : v > 0.9 ? 'Almost every group teaches something.' : v < 0.2 ? 'Most groups are all wrong and teach nothing.' : 'Some groups teach, some do not.'}</p>
            <p className="opt-note">Accuracy reward alone, 0 or 1, with answers sampled separately. This is our own count, not a result of the paper.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of the R1 paper pages, source part3.md. Every key starts with ds_r3_. */
export const SCENES: Record<string, () => ReactNode> = { ds_r3_useful: Useful }
