import type { ReactNode } from 'react'
import type { Status } from '../../three/history/kit'
import { Modes, Scene, type Create } from '../SceneBox'

export type Row = [name: string, value: ReactNode, look?: 'good' | 'bad' | 'opt-words']
/** A minus sign that has the width of a plus sign. */
export const num = (x: number, digits?: number) => (digits === undefined ? String(x) : x.toFixed(digits)).replace('-', '\u2212')

/** The panel that all history scenes share: a title, the buttons, a few numbers, and one or two sentences for the state. */
export function Lesson({ load, label, title, group, modes, rows, say, note }: {
  load: () => Promise<Create<Status>>; label: string; title: string; group: string; modes: [string, string][]
  rows: (mode: string, step: number, last: boolean) => Row[]; say: (mode: string, step: number, last: boolean) => ReactNode; note: ReactNode
}) {
  return (
    <Scene<Status> load={load} label={label}>
      {(now, act, ready) => {
        const mode = now?.mode ?? modes[0][0], step = now?.step ?? 0, last = now?.last ?? false
        return (
          <>
            <h4>{title}</h4>
            <Modes label={group} options={modes} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>{rows(mode, step, last).map(([name, value, look]) => <tr key={name}><th>{name}</th><td className={look}>{value}</td></tr>)}</tbody>
            </table>
            <p className="opt-result" style={{ minHeight: 68 }}>{say(mode, step, last)}</p>
            <p className="opt-note">{note}</p>
          </>
        )
      }}
    </Scene>
  )
}
