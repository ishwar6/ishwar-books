import { useEffect, useRef, type KeyboardEvent } from 'react'
import type { MapControls, View } from '../../three/map/mapScene'
import { useScene } from '../useScene'
import type { AreaId } from './plan'

interface Props { view: View; pointed: string | null; onTopic(id: string): void; onArea(id: AreaId): void; onFail(): void }

/** The 3D map. Everything it shows and does is also in the plan and in the list, as text and links. */
export default function MapCanvas({ view, pointed, onTopic, onArea, onFail }: Props) {
  const host = useRef<HTMLDivElement>(null), labels = useRef<HTMLDivElement>(null)
  const act = useRef({ onTopic, onArea, onFail })
  useEffect(() => { act.current = { onTopic, onArea, onFail } })
  const { controls, state } = useScene<MapControls>(host, async () => {
    if (!document.createElement('canvas').getContext('webgl2')) throw new Error('no WebGL')
    const { createMapScene } = await import('../../three/map/mapScene')
    return () => createMapScene(host.current!, { labels: labels.current!, onTopic: (id) => act.current.onTopic(id), onArea: (id) => act.current.onArea(id) })
  })
  useEffect(() => { if (state === 'failed') act.current.onFail() }, [state])
  useEffect(() => { controls.current?.show(view) }, [view, state, controls])
  useEffect(() => { controls.current?.point(pointed) }, [pointed, state, controls])

  const keys: Record<string, () => void> = {
    ArrowLeft: () => controls.current?.turn(-0.35), ArrowRight: () => controls.current?.turn(0.35),
    '+': () => controls.current?.zoom(1.3), '=': () => controls.current?.zoom(1.3), '-': () => controls.current?.zoom(1 / 1.3), '0': () => controls.current?.reset(),
  }
  const onKey = (e: KeyboardEvent) => {
    if (e.target !== e.currentTarget || e.metaKey || e.ctrlKey || e.altKey || !keys[e.key]) return
    e.preventDefault()
    keys[e.key]()
  }
  return (
    <div className="m3-stage" ref={host} tabIndex={0} role="group" aria-label="3D map. The left and right arrow keys turn it, plus and minus zoom, and 0 shows all of it. The list has the same topics as links." onKeyDown={onKey}>
      <div className="m3-labels" ref={labels} aria-hidden="true" />
      {state === 'waiting' && <p className="m3-wait">Loading the map</p>}
      {state === 'live' && <>
        <p className="m3-axis" data-keep><i /><span>Higher above its area: more to read first</span></p>
        <div className="m3-zoom" data-keep>
          <button onClick={() => controls.current?.zoom(1.3)} aria-label="Zoom in" title="Zoom in">+</button>
          <button onClick={() => controls.current?.zoom(1 / 1.3)} aria-label="Zoom out" title="Zoom out">−</button>
          <button className="m3-reset" onClick={() => controls.current?.reset()}>Whole map</button>
        </div>
      </>}
    </div>
  )
}
