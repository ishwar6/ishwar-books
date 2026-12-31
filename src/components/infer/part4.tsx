import type { ReactNode } from 'react'
import type { DraftStatus } from '../../three/infer/draftScene'
import type { RollbackStatus } from '../../three/infer/rollbackScene'
import { BIG_LAYERS, CHECK_MS, DRAFT_MS, ONE_MS, SMALL_LAYERS, TEXT } from '../../three/infer/part4'
import { Key, Modes, Scene } from '../SceneBox'

function Draft() {
  return (
    <Scene<DraftStatus> load={async () => (await import('../../three/infer/draftScene')).createDraftScene} label="A small model writes four guesses. The big model reads the last word and the four guesses together in one pass, and gives its own choice after each. The guesses before the first mistake turn green and stay, the big model puts in its own blue word, and the rest is not used.">
      {(now, act, ready) => {
        const plain = now?.way === 'plain'
        return (
          <>
            <h4>Four guesses, one check</h4>
            <Modes label="How the big model writes" options={[['draft', 'With guesses'], ['plain', 'One by one']]} on={now?.way ?? 'draft'} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Passes of the big model</th><td>{now?.passes ?? 0}</td></tr>
                <tr><th>Tokens written</th><td className={plain ? '' : 'good'}>{now?.written ?? 0} of {TEXT.length}</td></tr>
                <tr><th>Time</th><td>{(now?.ms ?? 0).toFixed(0)} ms</td></tr>
              </tbody>
            </table>
            <p className="opt-row"><Key c="amber">a guess</Key> <Key c="green">kept</Key> <Key c="blue">the big model’s own</Key></p>
            <p className="opt-result">{now?.done ? <><b>{now.written}</b> tokens in {now.ms.toFixed(0)} ms, from {now.passes} passes</> : <>&nbsp;</>}</p>
            <p className="opt-note">The first eight rounds of the run in the table below. Times are estimates from the measured averages: {DRAFT_MS} ms for a draft step, {CHECK_MS} ms for a pass over 5 tokens, {ONE_MS} ms for one token. Played 30 times slower. After the first three checks the clock stands still for a moment, so that you can compare.</p>
          </>
        )
      }}
    </Scene>
  )
}

const STEPS = ['1. The small model reads, one by one', '2. The big model reads five at once', '3. The check', '4. The caches after the round']
function Rollback() {
  return (
    <Scene<RollbackStatus> load={async () => (await import('../../three/infer/rollbackScene')).createRollbackScene} label="Two caches, one above the other. Each strip is one token in all the layers of a model. The small model reads four tokens one by one, then the big model reads five at once. The strips of dropped guesses turn red and leave both caches.">
      {(now, act, ready) => {
        const all = now?.mode === 'all', end = now?.done
        return (
          <>
            <h4>Cut both caches back</h4>
            <Modes label="Which round" options={[['some', 'Round 2: two kept'], ['all', 'Round 3: all kept']]} on={now?.mode ?? 'some'} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <p className="opt-step">{STEPS[now?.step ?? 0]}</p>
            <table>
              <thead><tr><th>Tokens</th><th>Big model</th><th>Small model</th></tr></thead>
              <tbody>
                <tr><th>Read</th><td>{now?.big ?? 0}</td><td>{now?.small ?? 0}</td></tr>
                <tr><th>Cut</th><td>{now?.cut ? (all ? 0 : 2) : '...'}</td><td>{now?.cut ? (all ? 0 : 1) : '...'}</td></tr>
                <tr><th>Last one left</th><td className="opt-words">{now?.cut ? (all ? 'refriger' : 'cold') : '...'}</td><td className="opt-words">{now?.cut ? (all ? 'called' : 'cold') : '...'}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{end ? (all ? <>The small model is <b>one token</b> behind</> : <>Both caches end after <b>cold</b></>) : <>&nbsp;</>}</p>
            <p className="opt-note">From left to right: the tokens. From front to back: the {BIG_LAYERS} and {SMALL_LAYERS} layers. The grey strip is the text before this round. {all ? 'The thin strip is missing: the small model has not read that token yet.' : 'The times are not to scale.'}</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of LLM Inference Part 4 that are not in InferenceScenes.tsx. Key: the name in {{SCENE:key|caption}}. */
export const SCENES: Record<string, () => ReactNode> = { draft: Draft, rollback: Rollback }
