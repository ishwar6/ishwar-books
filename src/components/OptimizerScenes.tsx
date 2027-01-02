import type { ReactNode } from 'react'
import { createPortal } from 'react-dom'
import type { AdamwStatus } from '../three/optim/adamwScene'
import type { AverageStatus } from '../three/optim/averageScene'
import type { InputsStatus } from '../three/optim/inputsScene'
import type { MuonStatus } from '../three/optim/muonScene'
import type { RaceStatus } from '../three/optim/raceScene'
import { Key, Modes, Scene } from './SceneBox'
import { SCENES as O1 } from './optimizers/o1'
import { SCENES as O2 } from './optimizers/o2'
import { SCENES as O3 } from './optimizers/o3'

function Race() {
  return (
    <Scene<RaceStatus> load={async () => (await import('../three/optim/raceScene')).createRaceScene} label="Two loss curves fall side by side until each one cuts through a flat sheet at loss 2.09.">
      {(now, act, ready) => {
        const unit = (v: number) => (now?.clock === 'seconds' ? `${Math.round(v)} s` : `${v.toFixed(1)}M`)
        return (
          <>
            <h4>One real race</h4>
            <Modes label="What to count" options={[['tokens', 'Count tokens'], ['seconds', 'Count seconds']]} on={now?.clock ?? 'tokens'} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>Run</th><th>Loss now</th><th>At 2.09 after</th></tr></thead>
              <tbody>
                {([['adamw', 'AdamW', 'amber'], ['combined', 'Combined', 'blue']] as const).map(([id, name, colour]) => (
                  <tr key={id}><th><Key c={colour}>{name}</Key></th><td>{now ? now.loss[id].toFixed(2) : '...'}</td><td className={now?.home[id] ? 'good' : ''}>{now?.home[id] ? unit(now.finish[id]) : '...'}</td></tr>
                ))}
              </tbody>
            </table>
            <p className="opt-result">{now?.done && <>The combined method used <b>{((100 * now.finish.combined) / now.finish.adamw).toFixed(0)}%</b> of AdamW's {now.clock === 'tokens' ? 'tokens' : 'training time'}.</>}</p>
            <p className="opt-note">Measured: 17.4M model, seed 33. This is one pair of the five, so it differs a little from their mean.</p>
          </>
        )
      }}
    </Scene>
  )
}

const small = (n: number) => { const v = Math.abs(n); return v >= 10 ? v.toFixed(0) : v >= 1 ? v.toFixed(1) : v.toFixed(3) }
function Adamw() {
  return (
    <Scene<AdamwStatus> load={async () => (await import('../three/optim/adamwScene')).createAdamwScene} label="A narrow valley. Gradient descent jumps between the steep walls and hardly moves along the floor. AdamW walks straight to the lowest point.">
      {(now, act, ready) => (
        <>
          <h4>One valley, two walkers</h4>
          <table>
            <thead><tr><th>{now?.done ? 'The first step' : `Step ${(now?.step ?? 0) + 1} of ${now?.steps ?? 60}`}</th><th>Steep weight</th><th>Flat weight</th></tr></thead>
            <tbody>
              <tr><th>Slope at AdamW</th><td>{now ? small(now.grad[0]) : '...'}</td><td>{now ? small(now.grad[1]) : '...'}</td></tr>
              <tr><th><Key c="blue">AdamW moves</Key></th><td>{now ? small(now.adam[0]) : '...'}</td><td>{now ? small(now.adam[1]) : '...'}</td></tr>
              <tr><th><Key c="amber">Gradient descent moves</Key></th><td>{now ? small(now.gd[0]) : '...'}</td><td>{now ? small(now.gd[1]) : '...'}</td></tr>
            </tbody>
          </table>
          <button className="opt-btn" disabled={!ready} onClick={() => act((c) => c.again())}>Start somewhere else</button>
          <p className="opt-note">Toy example with two weights and the loss 20x² + 0.1y². Each dot is one step.</p>
        </>
      )}
    </Scene>
  )
}

const HUES = ['amber', 'blue', 'green']
function Muon() {
  return (
    <Scene<MuonStatus> load={async () => (await import('../three/optim/muonScene')).createMuonScene} label="A long thin ellipsoid becomes a ball in five steps, while its three directions stay where they are.">
      {(now, act, ready) => (
        <>
          <h4>Same directions, even push</h4>
          <p className="opt-step">{!now || now.step === 0 ? 'Momentum, scaled to size 1' : `After step ${now.step} of 5`}</p>
          <div className="opt-bars">
            {HUES.map((c, k) => (
              <div key={c}><Key c={c}>Direction {k + 1}</Key><i><u className={c} style={{ transform: `scaleX(${now ? Math.min(1, now.now[k] / 1.2) : 0})` }} /></i><b>{now ? now.now[k].toFixed(2) : '...'}</b></div>
            ))}
          </div>
          <p className="opt-result">{now && <>Stretch at the start: <b>{now.start.join(', ')}</b></>}</p>
          <div className="opt-row">
            <button className="opt-btn" disabled={!ready} onClick={() => act((c) => c.again())}>Another matrix</button>
            <button className="opt-btn" disabled={!ready} onClick={() => act((c) => c.choose('first'))}>3, 1, 0.2 again</button>
          </div>
          <p className="opt-note">A 3 × 3 example. The five steps are the ones the training code runs.</p>
        </>
      )}
    </Scene>
  )
}

function Average() {
  return (
    <Scene<AverageStatus> load={async () => (await import('../three/optim/averageScene')).createAverageScene} label="In a round bowl the weights jump around the lowest point, while their average settles close to it.">
      {(now, act, ready) => (
        <>
          <h4>The average ends lower</h4>
          <Modes label="How slowly the average follows" options={[['0.9', 'd = 0.9'], ['0.99', 'd = 0.99']]} on={String(now?.d ?? 0.99)} pick={(m) => act((c) => c.choose(m))} ready={ready} />
          <table>
            <thead><tr><th>Step {now?.step ?? 0} of {now?.steps ?? 420}</th><th>Height above the lowest point</th></tr></thead>
            <tbody>
              <tr><th><Key c="amber">Weights</Key></th><td>{now ? now.weights.toFixed(4) : '...'}</td></tr>
              <tr><th><Key c="green">Average</Key></th><td>{now ? now.average.toFixed(4) : '...'}</td></tr>
            </tbody>
          </table>
          <button className="opt-btn" disabled={!ready} onClick={() => act((c) => c.again())}>Another random run</button>
          <p className="opt-note">Toy example: two weights, noisy gradients, and steps of fixed length. Heights are means over the last 100 steps.</p>
        </>
      )}
    </Scene>
  )
}

const SHARES: [string, string][] = [[String(1 / 3), 'Even, 33%'], ['0.5', '50%'], ['0.8', '80%']]
function Inputs() {
  return (
    <Scene<InputsStatus> load={async () => (await import('../three/optim/inputsScene')).createInputsScene} label="A stretched cloud of inputs pulls Muon's step towards its long direction. The data-aware step points almost exactly along the wanted change.">
      {(now, act, ready) => (
        <>
          <h4>Busy inputs bend the step</h4>
          <p className="opt-step">Energy in the busy direction</p>
          <Modes label="Energy in the busy direction" options={SHARES} on={SHARES.find(([s]) => Math.abs(Number(s) - (now?.share ?? 0.5)) < 0.05)?.[0]} pick={(m) => act((c) => c.choose(m))} ready={ready} />
          <table>
            <thead><tr><th>Step</th><th>Angle off the wanted change</th></tr></thead>
            <tbody>
              <tr><th><Key c="amber">Muon</Key></th><td>{now ? `${now.muonOff.toFixed(1)}°` : '...'}</td></tr>
              <tr><th><Key c="blue">Data-aware</Key></th><td>{now ? `${now.awareOff.toFixed(1)}°` : '...'}</td></tr>
            </tbody>
          </table>
          <p className="opt-note">Toy layer with three inputs, one output and a squared error, so the gradient is the wanted change times C. Each dot is one input. λ = 0.1.</p>
        </>
      )}
    </Scene>
  )
}

const SCENES: Record<string, () => ReactNode> = { ...O1, ...O2, ...O3, race: Race, adamw: Adamw, muon: Muon, average: Average, inputs: Inputs }

/** Puts each scene into its placeholder in the article. */
export default function OptimizerScenes({ boxes }: { boxes: HTMLElement[] }) {
  return boxes.map((box) => {
    const Body = SCENES[box.dataset.scene ?? '']
    return Body ? createPortal(<Body />, box, box.dataset.scene) : null
  })
}
