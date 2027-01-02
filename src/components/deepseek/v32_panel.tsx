import type { ReactNode } from 'react'
import type { V32Status } from '../../three/deepseek/v32_kit'
import { Modes, Scene, type Create } from '../SceneBox'

export type Row = [name: string, value: ReactNode, tone?: 'good' | 'bad' | 'opt-words']
/** A scene of the DeepSeek-V3.2 pages with its panel: buttons, a few numbers, one plain sentence for each state, and a note. */
export function V32Scene({ load, label, title, group, options, first, rows, say, note }: {
  load: () => Promise<Create<V32Status>>; label: string; title: string; group: string; options: [string, string][]; first: string
  rows: (mode: string, step: number) => Row[]; say: (mode: string) => ReactNode; note: ReactNode
}) {
  return (
    <Scene<V32Status> load={load} label={label}>
      {(now, act, ready) => {
        const mode = now?.mode ?? first
        return (
          <>
            <h4>{title}</h4>
            <Modes label={group} options={options} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>{rows(mode, now?.step ?? 0).map(([name, value, tone]) => <tr key={name}><th>{name}</th><td className={tone}>{value}</td></tr>)}</tbody>
            </table>
            <p className="opt-result">{now?.done ? say(mode) : <>&nbsp;</>}</p>
            <p className="opt-note">{note}</p>
          </>
        )
      }}
    </Scene>
  )
}
export const num = (v: number) => v.toLocaleString('en-US')
export const signed = (v: number, digits = 3) => v.toFixed(digits).replace('-', '\u2212')
