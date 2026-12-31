import type { ReactNode } from 'react'
import { createPortal } from 'react-dom'
import type { BatchStatus } from '../three/infer/batchScene'
import type { CacheStatus } from '../three/infer/cacheScene'
import type { PagingStatus } from '../three/infer/pagingScene'
import type { ChipStatus } from '../three/infer/chipScene'
import type { PhasesStatus } from '../three/infer/phasesScene'
import type { SplitStatus } from '../three/infer/splitScene'
import { CUTS, FILLS, LLAMA_GB, PROMPT, RATE, READ_ALL_MS, READ_MS, REQUESTS, STEP_MS, WRITE_MS, kvBytes, type Cut } from '../three/infer/numbers'
import { Key, Modes, Scene } from './SceneBox'

const whole = (v: number) => Math.round(v).toLocaleString('en-US')

function Batch() {
  return (
    <Scene<BatchStatus> load={async () => (await import('../three/infer/batchScene')).createBatchScene} label="Small cubes of weights squeeze through a narrow door to the chip. The trip is the same for one answer and for 128, but 128 answers each get a token from it.">
      {(now, act, ready) => {
        const n = now?.n ?? 1, ms = STEP_MS[n]
        return (
          <>
            <h4>One trip, many answers</h4>
            <p className="opt-step">Answers written at once</p>
            <Modes label="Answers written at once" options={[['1', '1'], ['8', '8'], ['64', '64'], ['128', '128']]} on={String(n)} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Time for one step</th><td>{ms.toFixed(1)} ms</td></tr>
                <tr><th>One user gets</th><td>{RATE[n][0]} tokens/s</td></tr>
                <tr><th>All users together</th><td className="good">{whole(RATE[n][1])} tokens/s</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now && now.step > 0 && <>After {now.step} {now.step === 1 ? 'step' : 'steps'}: <b>{whole(now.tokens)}</b> {now.tokens === 1 ? 'token' : 'tokens'} in {now.ms.toFixed(0)} ms</>}</p>
            <p className="opt-note">Measured step times from the table below, played 100 times slower. The number of cubes is only a picture of the weights.</p>
          </>
        )
      }}
    </Scene>
  )
}

const size = (bytes: number) => (bytes >= 2 ** 30 ? `${bytes / 2 ** 30} GiB` : bytes >= 2 ** 20 ? `${bytes / 2 ** 20} MiB` : `${bytes / 1024} KiB`)
function Cache() {
  return (
    <Scene<CacheStatus> load={async () => (await import('../three/infer/cacheScene')).createCacheScene} label="A block that grows by one slice for every token. Each slice has 32 layers. With fewer key and value heads the whole block is thinner.">
      {(now, act, ready) => {
        const heads = now?.heads ?? 32
        return (
          <>
            <h4>The cache is a block</h4>
            <p className="opt-step">Key and value heads in each layer</p>
            <Modes label="Key and value heads in each layer" options={[['32', '32'], ['8', '8'], ['1', '1']]} on={String(heads)} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>One slice, one token</th><td>{size(kvBytes(heads))}</td></tr>
                <tr><th>1,000 tokens</th><td>{((kvBytes(heads) * 1000) / 2 ** 20).toFixed(0)} MiB</td></tr>
                <tr><th>8,192 tokens</th><td>{size(kvBytes(heads) * 8192)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now && now.tokens > 0 && (now.tokens <= now.prompt ? <>The prompt: <b>{now.prompt}</b> slices at once</> : <>Then one slice per step: <b>{now.tokens}</b> tokens</>)}</p>
            <p className="opt-note">Sizes from the formula in this part, for the shape of Llama 3.1 8B, which has 8. The choices 32 and 1 show what the same model would need.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Paging() {
  return (
    <Scene<PagingStatus> load={async () => (await import('../three/infer/pagingScene')).createPagingScene} label="A square memory of 64 blocks. With slabs, four requests book all of it and leave most of it empty. With pages, all twelve requests fit and fill it.">
      {(now, act, ready) => (
        <>
          <h4>Same memory, two ways</h4>
          <Modes label="How memory is given out" options={[['slabs', 'One slab each'], ['pages', 'Block by block']]} on={now?.way ?? 'slabs'} pick={(m) => act((c) => c.choose(m))} ready={ready} />
          <table>
            <tbody>
              <tr><th>Running</th><td>{now?.running ?? '...'}</td></tr>
              <tr><th>Waiting</th><td>{now?.waiting ?? '...'}</td></tr>
              <tr><th>Booked space in use</th><td className={now?.way === 'pages' ? 'good' : ''}>{!now ? '...' : now.end ? 'empty again' : `${Math.round(now.used * 100)}%`}</td></tr>
            </tbody>
          </table>
          <p className="opt-result">{now && (now.end ? <>All {REQUESTS.length} answers done after <b>{now.steps[now.way]}</b> steps</> : <>{now.done} of {REQUESTS.length} answers done</>)}</p>
          <p className="opt-note">A small simulation: 64 blocks of 16 tokens and 12 requests that arrive together. A slab is 16 blocks. A full column is a full block.</p>
        </>
      )}
    </Scene>
  )
}

function Split() {
  return (
    <Scene<SplitStatus> load={async () => (await import('../three/infer/splitScene')).createSplitScene} label="A model of eight layers, cut across every layer, cut between layers, or cut both ways on two servers.">
      {(now, act, ready) => {
        const cut = now?.cut ?? 'tp', c = CUTS[cut]
        return (
          <>
            <h4>Two ways to cut a model</h4>
            <Modes label="Where to cut" options={[['tp', 'Tensor'], ['pp', 'Pipeline'], ['both', 'Both']] satisfies [Cut, string][]} on={cut} pick={(m) => act((x) => x.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Each GPU holds</th><td className="opt-words">{c.holds}</td></tr>
                <tr><th>Busy at one moment</th><td>{c.busy} of {c.gpus} GPUs</td></tr>
                <tr><th>Exchanges so far</th><td>{now?.talks ?? 0} of {c.talks}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now && (now.done ? <>One token is ready</> : now.layer > 0 ? <>Layer <b>{now.layer}</b> of 8</> : <>&nbsp;</>)}</p>
            <p className="opt-note">A toy model with 8 layers that writes one answer. A pipeline keeps all its GPUs busy only when several groups of answers follow each other.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Phases() {
  return (
    <Scene<PhasesStatus> load={async () => (await import('../three/infer/phasesScene')).createPhasesScene} label="A sheet of 512 tokens passes through 24 layers in one step and becomes the first word. Then single tokens pass through the same layers, one step for each word.">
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
            <p className="opt-result">{!now || n === 0 ? <>&nbsp;</> : read || n === 1 ? <>Word 1 after <b>{READ_MS}</b> ms</> : <>{n - 1} more {n === 2 ? 'word' : 'words'} in <b>{((n - 1) * WRITE_MS).toFixed(0)}</b> ms</>}</p>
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
        const step = (now?.view ?? 'step') === 'step', part = (now?.fills ?? 0) / FILLS
        return (
          <>
            <h4>One model, one tiny chip</h4>
            <Modes label="What to show" options={[['step', 'One step'], ['sizes', 'Only the sizes']]} on={now?.view ?? 'step'} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>HBM</th><td>80 GB</td></tr>
                <tr><th>L2 cache</th><td>50 MB</td></tr>
                <tr><th>All 132 SMs</th><td>68 MB</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{step ? <><b>{(part * LLAMA_GB).toFixed(1)}</b> of {LLAMA_GB} GB read in {(part * READ_ALL_MS).toFixed(1)} ms</> : <>The weights are <b>{FILLS}</b> times larger than the memory on the chip</>}</p>
            <p className="opt-note">Volumes to scale, sizes from the table above. The time is the least possible at 3.35 TB/s, played 1,000 times slower.</p>
          </>
        )
      }}
    </Scene>
  )
}

const SCENES: Record<string, () => ReactNode> = { phases: Phases, batch: Batch, chip: Chip, cache: Cache, paging: Paging, split: Split }

/** Puts each scene into its placeholder in the article. */
export default function InferenceScenes({ boxes }: { boxes: HTMLElement[] }) {
  return boxes.map((box) => {
    const Body = SCENES[box.dataset.scene ?? '']
    return Body ? createPortal(<Body />, box, box.dataset.scene) : null
  })
}
