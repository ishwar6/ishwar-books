import type { ReactNode } from 'react'
import type { PipeStatus } from '../../three/deepseek/p3_pipeScene'
import type { ScaleStatus } from '../../three/deepseek/p3_scaleScene'
import { PIPE, SCALE, type Flow, type Group } from '../../three/deepseek/p3'
import { Key, Modes, Scene } from '../SceneBox'
import { turns } from '../../three/deepseek/p_sums'
import { V32Scene, num } from './v32_panel'

function Pipe() {
  return (
    <Scene<PipeStatus> load={async () => (await import('../../three/deepseek/p3_pipeScene')).createPipeScene} label="Four GPUs in a row, each one stage of a pipeline. Eight micro-batches pass through them as orange forward blocks and come back as blue backward blocks. Under each GPU, a pink cube appears for every time unit in which it has no work. Fed from one end, each GPU collects nine pink cubes. Fed from both ends, each collects three.">
      {(now, act, ready) => {
        const flow: Flow = now?.flow ?? 'one', p = PIPE[flow]
        return (
          <>
            <h4>Where does a GPU wait?</h4>
            <Modes label="Where the micro-batches enter" options={[['one', 'From one end'], ['two', 'From both ends']]} on={flow} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <p style={{ display: 'flex', flexWrap: 'wrap', gap: '4px 16px', margin: '0 0 12px' }}><Key c="amber">forward</Key><Key c="blue">backward</Key></p>
            <table>
              <tbody>
                <tr><th>Time units so far</th><td>{now?.t ?? 0} of {p.span}</td></tr>
                <tr><th>Idle units, 4 GPUs together</th><td className={flow === 'one' ? 'bad' : 'good'}>{now?.idle ?? 0}</td></tr>
                <tr><th>Idle units, each GPU, at the end</th><td>{p.idle}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? (flow === 'one' ? 'Each GPU waited 9 of 33 time units.' : 'Each GPU waited 3 of 27 time units.') : <>&nbsp;</>}</p>
            <p className="opt-note">Our toy schedule: 4 GPUs, 8 micro-batches, a forward chunk of 1 time unit and a backward chunk of 2. Plain chunks, with no overlap and no split backward, so this is not DeepSeek’s full DualPipe. From both ends, the back row is the second copy of the model.</p>
          </>
        )
      }}
    </Scene>
  )
}

const SAY: Record<Group, string> = {
  tensor: 'Every number shares the scale of the outlier.',
  block: 'Only the block of the outlier is hurt.',
  tile: 'Only 127 numbers share its scale.',
}
function Scale() {
  return (
    <Scene<ScaleStatus> load={async () => (await import('../../three/deepseek/p3_scaleScene')).createScaleScene} label="A floor of small plates: a matrix of numbers, with tokens as rows and eight tiles of 128 channels in each row. One orange tower stands on it, an outlier of 100,000. The plates that share a scale with the tower are pressed flat and turn pink. With one scale for the tensor all plates go flat, with 128 by 128 blocks one column of plates, and with 1 by 128 tiles one plate.">
      {(now, act, ready) => {
        const group: Group = now?.group ?? 'tensor', s = SCALE[group]
        return (
          <>
            <h4>Who shares the outlier’s scale?</h4>
            <Modes label="One scale for each" options={[['tensor', 'Tensor'], ['block', '128 × 128 block'], ['tile', '1 × 128 tile']]} on={group} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Numbers that share its scale</th><td>{s.share.toLocaleString('en-US')}</td></tr>
                <tr><th>Error of the ordinary numbers</th><td className={group === 'tile' ? 'good' : 'bad'}>{s.err}%</td></tr>
                <tr><th>Ordinary numbers turned into 0</th><td className={group === 'tile' ? 'good' : 'bad'}>{s.zero}%</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? SAY[group] : <>&nbsp;</>}</p>
            <p className="opt-note">Our CPU test: a 128 × 1,024 matrix of random normal numbers in FP8 E4M3, with one outlier of 100,000. Each plate is one 1 × 128 tile. 12 of the 128 rows are drawn.</p>
          </>
        )
      }}
    </Scene>
  )
}

const CLOCK_SAY: Record<string, string> = {
  train: 'The fast pair saw the whole circle. The slow pair saw only a small arc.',
  old: 'The slow hand runs far past its small arc, to angles that it never saw in training.',
  yarn: 'Forty times slower, the hand stays inside the arc that it knows. The fast pair is left alone.',
}
const Clocks = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/p3_clocksScene')).createClocksScene} first="train" title="Two hands of 32" group="Window"
    label="Two dials. The hand of pair 0 turns fast and covers its whole circle. The hand of pair 31 moves over a small arc in training. In a window of 131,072 tokens it turns almost three times and climbs as a spiral. With YaRN it stays inside the small arc."
    options={[['train', '4,096 tokens'], ['old', '131,072, as before'], ['yarn', '131,072, YaRN']]}
    rows={(m) => { const t = m === 'train' ? 4096 : 131072; return [['Turns of pair 0', num(Math.round(turns(0, t)))], ['Turns of pair 31', turns(31, t, m === 'yarn' ? 40 : 1).toFixed(m === 'train' ? 3 : 2), m === 'old' ? 'bad' : 'good'], ['Pair 31 in training', turns(31, 4096).toFixed(3)]] }}
    say={(m) => CLOCK_SAY[m]}
    note="Blue is what training covered, and green is the arc with YaRN. The spiral climbs only so that its turns do not hide each other. The fast hand makes far fewer turns here than in the table." />
)

const Pieces = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/p3_piecesScene')).createPiecesScene} first="narrow" title="Ten small products meet a big sum" group="How to add"
    label="A tall tower stands for a running sum of 100. Ten thin plates of 0.4 wait in front of it. Added one at a time, each plate touches the tower and vanishes. Collected on a second pile, they make 4.0, and the pile then goes on the tower: 104."
    options={[['narrow', 'One at a time'], ['pieces', 'In pieces']]}
    rows={(m, step) => { const k = Math.min(10, step), end = step > 11; return [['Products added', k], ['Running sum', m === 'pieces' && end ? '104' : '100', end ? (m === 'pieces' ? 'good' : 'bad') : undefined], ['Fresh register', m === 'pieces' ? (end ? 'empty' : (k * 0.4).toFixed(1)) : 'none'], ['True sum', '104']] }}
    say={(m) => (m === 'narrow' ? '100.4 is cut to 100, ten times. All ten products are lost, an error of 3.8%.' : 'The small numbers first meet each other. Then 4.0 joins a wide total, and nothing is lost.')}
    note="The register keeps 3 digits, as in the example. The plates are drawn too thick for a tower of 100. The real chip works with bits and with pieces of 128 products." />
)

/** The 3D scenes of DeepSeek Part 3. Key: the name in {{SCENE:key|caption}}; every key starts with ds_p3_. */
export const SCENES: Record<string, () => ReactNode> = { ds_p3_pipe: Pipe, ds_p3_scale: Scale, ds_p3_clocks: Clocks, ds_p3_pieces: Pieces }
