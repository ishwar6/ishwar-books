import type { ReactNode } from 'react'
import type { ClipStatus } from '../../three/deepseek/p4_clipScene'
import { ADV, counted, MOVES } from '../../three/deepseek/p4'
import { Modes, Scene } from '../SceneBox'

const num = (v: number, digits = 3) => `${v < 0 ? '\u2212' : '+'}${Math.abs(v).toFixed(digits)}`
const SAY = {
  good: 'Past ratio 1.2 the gain stays at +1.697. Nothing pushes this token further.',
  bad: 'Below ratio 0.8 the gain stays at \u22121.131. Nothing pushes this token further down.',
  wrong: 'No flat part on this side. The penalty grows to \u22122.121.',
}
function Clip() {
  return (
    <Scene<ClipStatus> load={async () => (await import('../../three/deepseek/p4_clipScene')).createClipScene} label="A surface. From left to right the probability ratio of one token goes from 0.5 to 2. From front to back the advantage of its answer goes from minus 1.414 to plus 1.414. The height is what the objective counts. The surface is a tilted sheet with two flat wings: for a good answer it is flat past ratio 1.2, and for a bad answer it is flat below ratio 0.8. A ball starts at ratio 1, moves as an update would move it, and stops on the result.">
      {(now, act, ready) => {
        const move = now?.move ?? 'good', { adv } = MOVES[move], ratio = now?.ratio ?? 1, got = counted(ratio, adv)
        return (
          <>
            <h4>What does the objective count?</h4>
            <Modes label="Update" options={[['good', 'Good answer, more likely'], ['bad', 'Bad answer, less likely'], ['wrong', 'Bad answer, more likely']]} on={move} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Advantage of the answer</th><td>{num(adv === ADV ? 1.414 : -1.414)}</td></tr>
                <tr><th>Ratio after the update</th><td>{ratio.toFixed(2)}</td></tr>
                <tr><th>Ratio × advantage</th><td>{num(ratio * adv)}</td></tr>
                <tr><th>Counted by the objective</th><td className={adv > 0 ? 'good' : undefined}>{num(got)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? SAY[move] : <>&nbsp;</>}</p>
            <p className="opt-note">One token. The advantages are those of our group of four answers. The flat wings start at 0.8 and 1.2 because ε is 0.2 here, the value of the PPO paper. The thin amber line is ratio × advantage, the part that the clip cuts off.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of DeepSeek Part 4. Key: the name in {{SCENE:key|caption}}; every key starts with ds_p4_. */
export const SCENES: Record<string, () => ReactNode> = { ds_p4_clip: Clip }
