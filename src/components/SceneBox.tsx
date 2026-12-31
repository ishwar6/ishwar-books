import { useEffect, useRef, useState, type ReactNode, type RefObject } from 'react'
import type { OptimControls, OptimOptions } from '../three/optim/kit'
import { prefersStill, useScene } from './useScene'
import { Pause, Play } from './icons'
import '../styles/home.css'
import '../styles/optimizer.css'

/** Changes when the scene is far from the screen, so its 3D context is given back and made again on return. */
function useFar(host: RefObject<HTMLElement | null>) {
  const [round, setRound] = useState(0)
  useEffect(() => {
    let was = false
    const io = new IntersectionObserver(([e]) => {
      if (was && !e.isIntersecting) setRound((r) => r + 1)
      was = e.isIntersecting
    }, { rootMargin: '900px' })
    io.observe(host.current!)
    return () => io.disconnect()
  }, [host])
  return String(round)
}

export type Create<S> = (host: HTMLElement, o: OptimOptions<S>) => OptimControls
/** Does something to the scene. While it is paused this also starts it, unless the person prefers less motion. */
export type Act = (f: (c: OptimControls) => void) => void

/** `children` draws the panel beside the picture; `legend` is one line above the picture, for a scene without a panel. */
export function Scene<S>({ load, label, first, legend, children }: { load: () => Promise<Create<S>>; label: string; first?: string; legend?: (now: S | null) => ReactNode; children?: (now: S | null, act: Act, ready: boolean) => ReactNode }) {
  const host = useRef<HTMLDivElement>(null), labels = useRef<HTMLDivElement>(null)
  const [playing, setPlaying] = useState(() => !prefersStill())
  const [now, setNow] = useState<S | null>(null)
  const { controls, state } = useScene<OptimControls>(host, async () => {
    const create = await load()
    return () => create(host.current!, { labels: labels.current!, still: prefersStill(), first, onStatus: setNow })
  }, useFar(host))
  useEffect(() => { controls.current?.setPlaying(playing) }, [playing, state, controls])
  const act: Act = (f) => {
    if (!controls.current) return
    f(controls.current)
    if (!prefersStill()) setPlaying(true)
  }
  return (
    <div className="opt-scene">
      {legend && <p className="race-legend">{state === 'failed' ? <>&nbsp;</> : legend(now)}</p>}
      <div className="lab-stage opt-stage" ref={host}>
        <div className="tg-labels" ref={labels} role="img" aria-label={label} />
        {state === 'failed' && <p className="lab-failed">Your browser cannot show 3D here. The text around this picture explains the same idea.</p>}
        {state === 'live' && (
          <button className="scene-btn" onClick={() => setPlaying(!playing)} aria-label={playing ? 'Pause the animation' : 'Play the animation'} title={playing ? 'Pause' : 'Play'}>
            {playing ? <Pause /> : <Play />}
          </button>
        )}
      </div>
      {children && <div className="opt-panel">{children(now, act, state === 'live')}</div>}
    </div>
  )
}

export function Modes({ label, options, on, pick, ready }: { label: string; options: [string, string][]; on?: string; pick: (id: string) => void; ready: boolean }) {
  return (
    <div className="opt-modes" role="group" aria-label={label}>
      {options.map(([id, text]) => <button key={id} aria-pressed={on === id} disabled={!ready} onClick={() => pick(id)}>{text}</button>)}
    </div>
  )
}
export const Key = ({ c, children }: { c: string; children: ReactNode }) => <span className={`opt-key ${c}`}>{children}</span>
