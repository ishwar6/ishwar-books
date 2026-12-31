import type { ReactNode } from 'react'
import type { BlockStatus } from '../../three/infer/blockScene'
import type { PagingStatus } from '../../three/infer/pagingScene'
import { REQUESTS } from '../../three/infer/numbers'
import { KV_HEADS, LAYERS, PIECE, TOKENS, headsOnGpu } from '../../three/infer/part3'
import { Modes, Scene } from '../SceneBox'

const FOLLOW: [string, string][] = [['#-1', 'All'], ['#0', '1st'], ['#1', '2nd'], ['#4', '5th']]

function Paging() {
  return (
    <Scene<PagingStatus> load={async () => (await import('../../three/infer/pagingScene')).createPagingScene} label="A square memory of 64 blocks. The coloured floor is booked memory and the columns are tokens. With slabs, four requests book all of it and leave most of it empty. With pages, all twelve requests start at once.">
      {(now, act, ready) => (
        <>
          <h4>Same memory, two ways</h4>
          <Modes label="How memory is given out" options={[['slabs', 'One slab each'], ['pages', 'Block by block']]} on={now?.way ?? 'slabs'} pick={(m) => act((c) => c.choose(m))} ready={ready} />
          <table>
            <tbody>
              <tr><th>Step</th><td>{now?.step ?? '...'}</td></tr>
              <tr><th>Running, waiting</th><td>{now ? `${now.running}, ${now.waiting}` : '...'}</td></tr>
              <tr><th>Booked space in use</th><td className={now?.way === 'pages' ? 'good' : ''}>{!now ? '...' : now.end ? 'empty again' : `${Math.round(now.used * 100)}%`}</td></tr>
            </tbody>
          </table>
          <p className="opt-step">Follow one request</p>
          <Modes label="Follow one request" options={FOLLOW} on={`#${now?.follow ?? -1}`} pick={(m) => act((c) => c.choose(m))} ready={ready} />
          <p className="opt-result">{now && (now.end ? <>All {REQUESTS.length} answers done after <b>{now.steps[now.way]}</b> steps</>
            : now.follow < 0 ? <>{now.done} of {REQUESTS.length} answers done</>
            : now.table.length ? <>Block table: <b>{now.table.length > 8 ? `${now.table[0]} to ${now.table[now.table.length - 1]}, one slab` : now.table.join(', ')}</b></>
            : <>This request is not in memory now</>)}</p>
          <p className="opt-note">Coloured floor: booked. Column: tokens in the block, up to 16.</p>
        </>
      )}
    </Scene>
  )
}

const size = (bytes: number) => (bytes >= 2 ** 20 ? `${bytes / 2 ** 20} MiB` : `${bytes / 1024} KiB`)
function Block() {
  return (
    <Scene<BlockStatus> load={async () => (await import('../../three/infer/blockScene')).createBlockScene} label="One block of the KV cache as a solid. Its width is 8 heads, its height 16 tokens and its depth 32 layers. It opens into its layers, and then it splits into two halves of 4 heads, one on each GPU, with the same block number.">
      {(now, act, ready) => {
        const cut = now?.cut ?? 'whole', heads = headsOnGpu(cut), layer = PIECE * TOKENS * heads
        return (
          <>
            <h4>Inside one block</h4>
            <Modes label="How to look at the block" options={[['whole', 'Closed'], ['layers', 'Layers'], ['gpus', 'Two GPUs']]} on={cut} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Tokens in the block</th><td>{now ? `${now.tokens} of ${TOKENS}` : '...'}</td></tr>
                <tr><th>KV heads on each GPU</th><td>{heads} of {KV_HEADS}</td></tr>
                <tr><th>Layers on each GPU</th><td>{LAYERS}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.end && (cut === 'whole' ? <>A full block: <b>{size(layer * LAYERS)}</b></> : cut === 'layers' ? <>{LAYERS} layers of <b>{size(layer)}</b> each</> : <>The same number, <b>{size(layer * LAYERS)}</b> on each GPU</>)}</p>
            <p className="opt-note">Sizes for Llama 3.1 8B, computed. Each small column holds the keys and the values of one head in one layer.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of LLM Inference Part 3. Key: the name in {{SCENE:key|caption}}. `paging` replaces the older panel in InferenceScenes.tsx. */
export const SCENES: Record<string, () => ReactNode> = { paging: Paging, block: Block }
