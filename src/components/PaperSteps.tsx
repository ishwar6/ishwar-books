import type { ReactNode } from 'react'
import type { StepStatus } from '../three/papers/v4kit'
import { Modes, Scene, type Create } from './SceneBox'

/** Name, value, and 'good' or 'bad' for a colour. */
export type Row = [string, ReactNode, string?]
export interface Panel { title: string; rows: Row[]; say: ReactNode; note: ReactNode }

/** One scene that goes in steps, with its buttons, a small table, one sentence that changes, and a note. */
export function Steps({ load, label, pick, options, first, panel }: { load: () => Promise<Create<StepStatus>>; label: string; pick: string; options: [string, string][]; first: string; panel: (s: StepStatus) => Panel }) {
  return (
    <Scene<StepStatus> load={load} label={label}>
      {(now, act, ready) => {
        const s = now ?? { mode: first, step: 0, done: false }, p = panel(s)
        return (
          <>
            <h4>{p.title}</h4>
            <Modes label={pick} options={options} on={s.mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table><tbody>{p.rows.map(([a, b, k]) => <tr key={a}><th>{a}</th><td className={k}>{b}</td></tr>)}</tbody></table>
            <p className="opt-result" style={{ minHeight: 68 }}>{p.say || <>&nbsp;</>}</p>
            <p className="opt-note">{p.note}</p>
          </>
        )
      }}
    </Scene>
  )
}
