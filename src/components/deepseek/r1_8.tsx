import type { ReactNode } from 'react'
import type { LogpsStatus } from '../../three/deepseek/r1_8_logpsScene'
import type { MeanStatus } from '../../three/deepseek/r1_8_meanScene'
import { ADV, LEN, LOGITS, LOSS, NO_MASK, ROW, TOKEN_MEAN, WRITTEN, logp, shares } from '../../three/deepseek/r1_8'
import { Modes, Scene } from '../SceneBox'

const signed = (v: number, d = 3) => `${v < 0 ? '\u2212' : '+'}${Math.abs(v).toFixed(d)}`

function Logps() {
  return (
    <Scene<LogpsStatus> load={async () => (await import('../../three/deepseek/r1_8_logpsScene')).createLogpsScene} label="Rows of four bars. Each row holds the scores of four possible tokens at one place of an answer. The rows turn into shares that add up to 1, then only the bar of the written token stays in each row. The row after the last token is dropped.">
      {(now, act, ready) => {
        const beat = now?.beat ?? 0
        return (
          <>
            <h4>From scores to one number for each token</h4>
            <Modes label="Step" options={[['0', 'Scores'], ['1', 'Shares'], ['2', 'Written tokens']]} on={String(beat)} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>Place</th><th>Score</th><th>Share</th><th>Log</th></tr></thead>
              <tbody>
                {LOGITS.map((z, t) => <tr key={t}><th>{t + 1}</th><td>{z[WRITTEN[t]]}</td><td>{beat > 0 ? shares(z)[WRITTEN[t]].toFixed(3) : '\u2026'}</td><td className={beat === 2 ? 'good' : ''}>{beat === 2 ? signed(logp[t]) : '\u2026'}</td></tr>)}
              </tbody>
            </table>
            <p className="opt-result">{['Green marks the token that was written.', 'Each row of shares adds up to 1.', `The three logs add up to ${signed(logp.reduce((a, b) => a + b, 0))}.`][beat]}</p>
            <p className="opt-note">A made-up vocabulary of four tokens. Qwen has 151,936 scores in each row. The grey extra row predicts a token after the end, so the code drops it.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Mean() {
  return (
    <Scene<MeanStatus> load={async () => (await import('../../three/deepseek/r1_8_meanScene')).createMeanScene} label="A table of four answers by four places. Each bar is the loss of one token, up for a positive and down for a negative value. The padding bars vanish, the bars of each answer join into one mean, and the four means join into the loss.">
      {(now, act, ready) => {
        const beat = now?.beat ?? 0
        return (
          <>
            <h4>From a table to one loss</h4>
            <Modes label="Step" options={[['0', 'All places'], ['1', 'Mask'], ['2', 'Means'], ['3', 'Loss']]} on={String(beat)} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>Answer</th><th>Advantage</th><th>Tokens</th><th>Mean loss</th></tr></thead>
              <tbody>
                {ROW.map((v, i) => <tr key={i}><th>{i + 1}</th><td>{signed(ADV[i])}</td><td>{LEN[i]}</td><td>{beat > 1 ? signed(v) : '\u2026'}</td></tr>)}
                <tr><th>Loss</th><td /><td /><td className={beat === 3 ? 'good' : ''}>{beat === 3 ? signed(LOSS) : '\u2026'}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{['Grey bars are padding. They must not count.', 'Ten real tokens are left.', 'Each answer has one number now, long or short.', `Without the mask: ${signed(NO_MASK)}. One mean over all ten tokens: ${signed(TOKEN_MEAN)}.`][beat]}</p>
            <p className="opt-note">Rewards 2, 0, 1 and 0. The ratios are chosen by hand; the losses are what grpo_loss gives for them. Green lowers the loss, pink raises it.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of the R1 paper pages, source part8.md. Every key starts with ds_r8_. */
export const SCENES: Record<string, () => ReactNode> = { ds_r8_logps: Logps, ds_r8_mean: Mean }
