import type { CSSProperties, ReactNode } from 'react'
import type { CacheStatus } from '../../three/infer/cacheScene'
import type { ReadsStatus } from '../../three/infer/readsScene'
import { LAYERS, READ_GB, kvBytes } from '../../three/infer/numbers'
import { BATCHES, SLOW, notesGB, stepMs, vectors } from '../../three/infer/part2'
import { Key, Modes, Scene } from '../SceneBox'

const size = (bytes: number) => (bytes >= 2 ** 30 ? `${bytes / 2 ** 30} GiB` : bytes >= 2 ** 20 ? `${bytes / 2 ** 20} MiB` : `${bytes / 1024} KiB`)
const whole = (n: number) => Math.round(n).toLocaleString('en-US')

function Cache() {
  return (
    <Scene<CacheStatus> load={async () => (await import('../../three/infer/cacheScene')).createCacheScene} label="A block that grows by one slice for every token. Each slice has 32 layers. At the end the newest slice moves out and shows its separate keys and values. With fewer key and value heads the whole block is thinner.">
      {(now, act, ready) => {
        const heads = now?.heads ?? 8
        return (
          <>
            <h4>The cache is a block</h4>
            <p className="opt-step">KV heads in each layer (the real model has 8)</p>
            <Modes label="KV heads in each layer" options={[['32', '32'], ['8', '8'], ['1', '1']]} on={String(heads)} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>One slice, one token</th><td>{size(kvBytes(heads))}</td></tr>
                <tr><th>26 tokens, as drawn</th><td>{size(kvBytes(heads) * 26)}</td></tr>
                <tr><th>8,192 tokens</th><td>{size(kvBytes(heads) * 8192)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now && now.tokens > 0 && (now.done ? <>One token: 2 × {LAYERS} × {heads} = <b>{whole(vectors(heads))}</b> vectors</> : now.tokens <= now.prompt ? <>The prompt: <b>{now.prompt}</b> slices at once</> : <>Then one slice per step: <b>{now.tokens}</b> tokens</>)}</p>
            <p className="opt-note">Sizes from the formula above. Each vector has 128 numbers of 2 bytes. The choices 32 and 1 show what the same model would need.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Reads() {
  return (
    <Scene<ReadsStatus> load={async () => (await import('../../three/infer/readsScene')).createReadsScene} label="A block of weights with 32 layers beside the notes of up to 104 conversations, drawn to scale. A step goes up through the layers. In each layer it reads the weights once and the notes of every conversation. At the top, every conversation gets one new token.">
      {(now, act, ready) => {
        const batch = now?.batch ?? '1', { chats } = BATCHES[batch], ms = stepMs(batch)
        return (
          <>
            <h4>What one step reads</h4>
            <p className="opt-step">Conversations in the batch</p>
            <Modes label="Conversations in the batch" options={[['1', '1'], ['28', '28'], ['104', '104'], ['long', '13 long']]} on={batch} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th><Key c="amber">Weights</Key></th><td>{READ_GB.toFixed(1)} GB</td></tr>
                <tr><th><span className="opt-key" style={{ '--k': 'var(--h3)' } as CSSProperties}>Notes</span></th><td>{notesGB(batch).toFixed(1)} GB</td></tr>
                <tr><th>Least time for the step</th><td>{ms.toFixed(1)} ms</td></tr>
                <tr><th>Tokens per second, each</th><td>{whole(1000 / ms)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now && (now.steps ? <>All together: <b>{whole((1000 * chats) / ms)}</b> tokens per second</> : <>Layer {Math.min(LAYERS, now.layer + 1)} of {LAYERS}</>)}</p>
            <p className="opt-note">Llama 3.1 8B on an H100, volumes to scale. A chat has 4,096 tokens, a long one 32,768. Best cases, from bandwidth alone. The steps play {Math.round(SLOW * 1000)} times slower.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of LLM Inference Part 2. Key: the name in {{SCENE:key|caption}}. */
export const SCENES: Record<string, () => ReactNode> = { cache: Cache, reads: Reads }
