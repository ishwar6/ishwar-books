import type { ReactNode } from 'react'
import { Modes, Scene, type Create } from '../SceneBox'
import type { Shot } from '../../three/infer/more/film'

/** One line of the table: name, value, and a class for the value. */
export type Row = [name: ReactNode, value: ReactNode, tone?: 'good' | 'bad' | 'opt-words' | '']
interface Card<S extends Shot> {
  load: () => Promise<Create<S>>
  label: string
  title: string
  /** what the buttons choose, when their words alone do not say it */
  ask?: string
  options: [string, string][]
  /** what the panel shows before the scene has loaded */
  first: S
  rows: (s: S) => Row[]
  result: (s: S) => ReactNode
  note: ReactNode
}

/** The usual scene of these pages: a picture, a few buttons, a small table, one sentence about this state, and a note. */
export function card<S extends Shot>(k: Card<S>) {
  return function Body() {
    return (
      <Scene<S> load={k.load} label={k.label}>
        {(now, act, ready) => {
          const s = now ?? k.first
          return (
            <>
              <h4>{k.title}</h4>
              {k.ask && <p className="opt-step">{k.ask}</p>}
              <Modes label={k.ask ?? k.title} options={k.options} on={s.mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
              <table><tbody>{k.rows(s).map(([name, value, tone], i) => <tr key={i}><th>{name}</th><td className={tone}>{value}</td></tr>)}</tbody></table>
              <p className="opt-result" style={{ minHeight: '3.3em' }}>{k.result(s)}</p>
              <p className="opt-note">{k.note}</p>
            </>
          )
        }}
      </Scene>
    )
  }
}
