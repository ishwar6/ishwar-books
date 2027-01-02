import type { ReactNode } from 'react'
import type { Now } from '../three/papers/film'
import { Modes, Scene, type Create } from './SceneBox'

interface Panel {
  load: () => Promise<Create<Now>>
  /** the scene in words, for a screen reader */
  label: string
  title: string
  /** what the buttons choose */
  ask: string
  modes: [string, string][]
  /** how many lines the table has, to keep their place before the scene is there */
  lines: number
  note: ReactNode
}

/** A paper scene with its side panel: a title, one button for each state, a small table, one result line and a note. */
export const paperScene = (p: Panel) => () => (
  <Scene<Now> load={p.load} label={p.label}>
    {(now, act, ready) => (
      <>
        <h4>{p.title}</h4>
        <Modes label={p.ask} options={p.modes} on={now?.mode ?? p.modes[0][0]} pick={(m) => act((c) => c.choose(m))} ready={ready} />
        <table>
          <tbody>
            {Array.from({ length: Math.max(p.lines, now?.rows.length ?? 0) }, (_, i) => now?.rows[i] ?? (['\u00a0', ''] as Now['rows'][number])).map(([name, value, kind], i) => (
              <tr key={i}><th>{name}</th><td className={`opt-words ${kind ?? ''}`}>{value}</td></tr>
            ))}
          </tbody>
        </table>
        <p className="opt-result">{now?.say || <>&nbsp;</>}</p>
        <p className="opt-note">{p.note}</p>
      </>
    )}
  </Scene>
)
