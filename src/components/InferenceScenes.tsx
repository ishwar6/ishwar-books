import type { ReactNode } from 'react'
import { createPortal } from 'react-dom'
import type { ReuseStatus } from '../three/infer/reuseScene'
import type { ChipStatus } from '../three/infer/chipScene'
import type { PhasesStatus } from '../three/infer/phasesScene'
import { FILLS, LLAMA_GB, PROMPT, READS, READ_ALL_MS, READ_GB, READ_MS, STEP_MS, WRITE_MS } from '../three/infer/numbers'
import { Key, Modes, Scene } from './SceneBox'
import { SCENES as P2 } from './infer/part2'
import { SCENES as P3 } from './infer/part3'
import { SCENES as P4 } from './infer/part4'
import { SCENES as P5 } from './infer/part5'
import { SCENES as P6 } from './infer/part6'
import { SCENES as P7 } from './infer/part7'
import { SCENES as P8 } from './infer/part8'
import { SCENES as M1 } from './infer/more1'
import { SCENES as M2 } from './infer/more2'
import { SCENES as M3 } from './infer/more3'

function Reuse() {
  return (
    <Scene<ReuseStatus> load={async () => (await import('../three/infer/reuseScene')).createReuseScene} label="Nine weights leave memory once per step and stretch into bars that reach every token of the step. With 16 tokens, the same nine weights give 16 times as many results.">
      {(now, act, ready) => {
        const n = now?.n ?? 1, step = now?.step ?? 0
        return (
          <>
            <h4>Read once, use many times</h4>
            <p className="opt-step">Tokens in one step</p>
            <Modes label="Tokens in one step" options={[['1', '1'], ['4', '4'], ['16', '16']]} on={String(n)} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Weights read in a step</th><td>18 bytes</td></tr>
                <tr><th>Arithmetic in a step</th><td>{18 * n} FLOPs</td></tr>
                <tr><th>For each byte of weights</th><td className={n > 1 ? 'good' : ''}>{n} {n === 1 ? 'FLOP' : 'FLOPs'}</td></tr>
                <tr><th>A step of our real model</th><td>{STEP_MS[n].toFixed(1)} ms</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{step > 0 ? <>{step} {step === 1 ? 'trip' : 'trips'} to memory, <b>{step * n}</b> {step * n === 1 ? 'token' : 'tokens'} done</> : <>&nbsp;</>}</p>
            <p className="opt-note">The 3 × 3 matrix of the example above. Orange numbers go in, green ones come out. The step times are measured with that many conversations, and played 300 times slower.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Phases() {
  return (
    <Scene<PhasesStatus> load={async () => (await import('../three/infer/phasesScene')).createPhasesScene} label="A sheet of 512 tokens passes through 24 layers in one step and becomes the first token of the answer. It leaves a strip of notes at each layer. Then single tokens pass through the same layers, one step for each token, and light up the notes.">
      {(now, act, ready) => {
        const read = (now?.phase ?? 'read') === 'read', n = now?.written ?? 0
        return (
          <>
            <h4>Read at once, write one by one</h4>
            <Modes label="Phase" options={[['read', 'Read'], ['write', 'Write']]} on={now?.phase ?? 'read'} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Tokens in one step</th><td>{read ? PROMPT : 1}</td></tr>
                <tr><th>Time for one step</th><td>{(read ? READ_MS : WRITE_MS).toFixed(1)} ms</td></tr>
                <tr><th>Time for each token</th><td className={read ? 'good' : ''}>{read ? (READ_MS / PROMPT).toFixed(2) : WRITE_MS.toFixed(1)} ms</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now || n === 0 ? <>&nbsp;</> : read || n === 1 ? <>Token 1 after <b>{READ_MS}</b> ms</> : <>{n - 1} more {n === 2 ? 'token' : 'tokens'} in <b>{((n - 1) * WRITE_MS).toFixed(0)}</b> ms</>}</p>
            <p className="opt-note">Step times measured on our small model with a 512-token prompt, played 100 times slower.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Chip() {
  return (
    <Scene<ChipStatus> load={async () => (await import('../three/infer/chipScene')).createChipScene} label="A large cube of memory with the weights of a model as a layer inside it. Beside it, a tiny cube for the L2 cache and 132 specks for the processor units. In every step the whole layer passes through them.">
      {(now, act, ready) => {
        const step = (now?.view ?? 'step') === 'step', part = (now?.fills ?? 0) / READS
        return (
          <>
            <h4>One model, one tiny chip</h4>
            <Modes label="What to show" options={[['step', 'One step'], ['sizes', 'Only the sizes']]} on={now?.view ?? 'step'} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>HBM</th><td>80 GB</td></tr>
                <tr><th>L2 cache</th><td>50 MB</td></tr>
                <tr><th>All 132 SMs</th><td>69 MB</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{step ? <><b>{(part * READ_GB).toFixed(1)}</b> of {READ_GB.toFixed(1)} GB read in {(part * READ_ALL_MS).toFixed(1)} ms</> : <>The weights are <b>{FILLS}</b> times larger than the memory on the chip</>}</p>
            <p className="opt-note">Volumes to scale, sizes from the table above. Each orange piece is as large as all the memory on the chip, and {READS} of them make one step. The blue rest is the input table. The time is the least possible at 3.35 TB/s, played 1,000 times slower.</p>
          </>
        )
      }}
    </Scene>
  )
}

const SCENES: Record<string, () => ReactNode> = { phases: Phases, reuse: Reuse, chip: Chip, ...P2, ...P3, ...P4, ...P5, ...P6, ...P7, ...P8, ...M1, ...M2, ...M3 }

/** Puts each scene into its placeholder in the article. */
export default function InferenceScenes({ boxes }: { boxes: HTMLElement[] }) {
  return boxes.map((box) => {
    const Body = SCENES[box.dataset.scene ?? '']
    return Body ? createPortal(<Body />, box, box.dataset.scene) : null
  })
}
