import type { ReactNode } from 'react'
import type { CopiesStatus } from '../../three/infer/copiesScene'
import { CUTS, type Cut } from '../../three/infer/numbers'
import { COST, ROOM, TALKS, WAYS } from '../../three/infer/part7'
import type { RingStatus } from '../../three/infer/ringScene'
import type { SplitStatus } from '../../three/infer/splitScene'
import { Key, Modes, Scene } from '../SceneBox'

function Split() {
  return (
    <Scene<SplitStatus> load={async () => (await import('../../three/infer/splitScene')).createSplitScene} label="A model of eight layers, cut across every layer, cut between layers, or cut both ways on two servers.">
      {(now, act, ready) => {
        const cut = now?.cut ?? 'tp', c = CUTS[cut], t = TALKS[cut]
        return (
          <>
            <h4>Two ways to cut a model</h4>
            <Modes label="Where to cut" options={[['tp', 'Tensor'], ['pp', 'Pipeline'], ['both', 'Both']] satisfies [Cut, string][]} on={cut} pick={(m) => act((x) => x.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Each GPU holds</th><td className="opt-words">{c.holds}</td></tr>
                <tr><th>Busy at one moment</th><td>{c.busy} of {c.gpus} GPUs</td></tr>
                <tr><th><Key c="green">All-reduces inside a layer</Key></th><td>{now?.inside ?? 0} of {t.inside}</td></tr>
                <tr><th><Key c="amber">{cut === 'both' ? 'Trips to the other server' : 'Hand-offs to the next GPU'}</Key></th><td>{now?.on ?? 0} of {t.on}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now && (now.done ? <>One token is ready</> : now.layer > 0 ? <>Layer <b>{now.layer}</b> of 8</> : <>&nbsp;</>)}</p>
            <p className="opt-note">A toy model with 8 layers that writes one answer. "Both" uses two servers with 4 GPUs each.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Copies() {
  return (
    <Scene<CopiesStatus> load={async () => (await import('../../three/infer/copiesScene')).createCopiesScene} label="Two servers. In each one a block shows which layers, KV heads and tokens of the cache it stores, and a column shows its memory filling up with chats.">
      {(now, act, ready) => {
        const way = now?.way ?? 'tp16', w = WAYS[way]
        return (
          <>
            <h4>Where the KV cache goes</h4>
            <Modes label="How to split" options={[['tp16', 'TP=16'], ['both', 'TP=8, PP=2'], ['tokens', 'TP=16, split']]} on={way} pick={(m) => act((x) => x.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Copies of the cache</th><td className={w.copies === 1 ? 'good' : ''}>{w.copies}</td></tr>
                <tr><th>One server stores</th><td className="opt-words">{w.stores}</td></tr>
                <tr><th>Chats</th><td className={now?.done && w.copies === 1 ? 'good' : ''}>{now?.chats ?? 0}</td></tr>
                <tr><th>Memory of one server</th><td>{Math.round(now?.used ?? 406)} of {ROOM} GB</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now && (now.done ? <>Full at about <b>{now.most} chats</b></> : <>Chats of 4,096 tokens arrive</>)}</p>
            <p className="opt-note">Calculated for Llama 3.1 405B: 406 GB of weights in each server (grey), then the cache. "Split" also divides the tokens of each chat, which costs extra talking.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Ring() {
  return (
    <Scene<RingStatus> load={async () => (await import('../../three/infer/ringScene')).createRingScene} label="Four GPUs hold four numbers each, drawn as bars. The GPUs send pieces to each other until every one of them has the sum of all four. One number is followed on its way.">
      {(now, act, ready) => {
        const shape = now?.shape ?? 'ring', c = COST[shape], piece = now?.piece ?? 0
        return (
          <>
            <h4>Add up without a boss</h4>
            <Modes label="Way to add up" options={[['ring', 'Ring'], ['two', 'Two steps']]} on={shape} pick={(m) => act((x) => x.choose(m))} ready={ready} />
            <Modes label="Number to follow" options={[['n0', '1st'], ['n1', '2nd'], ['n2', '3rd'], ['n3', '4th']]} on={`n${piece}`} pick={(m) => act((x) => x.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Steps so far</th><td>{now?.step ?? 0} of {now?.steps ?? 6}</td></tr>
                <tr><th>The number we follow</th><td>{now?.sum ?? 1}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now && (now.done ? <>Every GPU has <b>10 20 30 40</b></> : now.add ? <><Key c="amber">Adding</Key> on the way</> : <><Key c="green">Sharing</Key> the finished sums</>)}</p>
            <p className="opt-note"><b>Communication alone on 8 GPUs:</b> {c.on8} steps for one all-reduce. For one token of the 70B model that adds up to {c.token}, with 2 to 10 µs assumed for each step.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of LLM Inference Part 7. `split` replaces the older panel in InferenceScenes.tsx. Key: the name in {{SCENE:key|caption}}. */
export const SCENES: Record<string, () => ReactNode> = { split: Split, copies: Copies, ring: Ring }
