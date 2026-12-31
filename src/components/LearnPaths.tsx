import { useEffect, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import type { TopicControls } from '../three/topicScene'
import { START, VIEW, edges, groups, paths, positions, project, radius, topicHref, topics } from '../three/topicLayout'
import { inHours, planForPath, timeOf } from './map/plan'
import { useKnown } from './map/useKnown'
import { prefersStill, useScene } from './useScene'
import { Pause, Play } from './icons'

const VIEW_HALF = VIEW.distance * Math.tan((VIEW.fov * Math.PI) / 360)

/** The same globe, drawn once as SVG: what you see before the 3D version is ready, or without it. */
function Still() {
  const spots = positions.map((p) => project(p))
  const fade = (z: number) => Math.max(0.12, Math.min(1, 0.62 + z * 0.5))
  return (
    <svg className="tg-still" viewBox={`${-VIEW_HALF} ${-VIEW_HALF} ${VIEW_HALF * 2} ${VIEW_HALF * 2}`} aria-hidden="true">
      {edges.map(([a, b]) => <line key={`${a}-${b}`} x1={spots[a].x} y1={spots[a].y} x2={spots[b].x} y2={spots[b].y} stroke={groups[topics[a].group].color} strokeWidth="0.005" opacity={0.4 * fade((spots[a].z + spots[b].z) / 2)} />)}
      {spots.map((s, i) => ({ s, i })).sort((a, b) => a.s.z - b.s.z).map(({ s, i }) => <circle key={i} cx={s.x} cy={s.y} r={radius(i) * s.s} fill={groups[topics[i].group].color} opacity={fade(s.z)} />)}
    </svg>
  )
}

/** Four short paths. Pick one: the globe draws it, and each stop opens the page that explains it. */
export default function LearnPaths() {
  const host = useRef<HTMLDivElement>(null), labels = useRef<HTMLDivElement>(null)
  const [path, setPath] = useState(0)
  const [at, setAt] = useState(paths[0].stops[0])
  const [playing, setPlaying] = useState(() => !prefersStill())
  const navigate = useNavigate()
  const [known] = useKnown()   // topics that the reader has marked on the map
  const { controls, state } = useScene<TopicControls>(host, async () => {
    const { createTopicScene } = await import('../three/topicScene')
    return () => createTopicScene(host.current!, { labels: labels.current!, start: START, playing: !prefersStill(), onFocus: setAt, onOpen: (i) => navigate(topicHref(topics[i])) })
  })
  useEffect(() => { controls.current?.setPlaying(playing) }, [playing, state, controls])
  const { stops } = paths[path]
  // the globe may arrive late, or come back after a loss: it starts from what the reader has chosen
  const chosen = useRef(at)
  useEffect(() => { chosen.current = at }, [at])
  useEffect(() => { controls.current?.route(stops, chosen.current) }, [stops, state, controls])

  const minutes = timeOf(planForPath(paths[path].topics, known).steps).minutes
  const topic = topics[at], stop = stops.indexOf(at)
  const go = (i: number) => { setAt(i); controls.current?.focus(i) }
  const choose = (n: number) => { setPath(n); go(paths[n].stops[0]) }
  return (
    <div className="learn">
      <div className="learn-text">
        <div className="learn-paths" role="group" aria-label="Learning paths">
          {paths.map((p, n) => <button key={p.id} aria-pressed={path === n} onClick={() => choose(n)}>{p.title}</button>)}
        </div>
        <ol className="learn-stops">
          {stops.map((i, n) => <li key={i}><button aria-current={i === at ? 'step' : undefined} onClick={() => go(i)}><i>{n + 1}</i>{topics[i].label}</button></li>)}
        </ol>
        <div className="learn-now" aria-live="polite">
          {stop < 0 && <h3>{topic.label}</h3>}
          <p>{topic.blurb}</p>
          <div className="lab-actions">
            <Link className="btn primary" to={topicHref(topic)}>{stop < 0 ? 'Read this topic' : `Read stop ${stop + 1}`}</Link>
            {stop < 0 ? <button className="btn" onClick={() => go(stops[0])}>Back to the path</button> : <Link className="btn" to={`/map?path=${paths[path].id}`}>Open the plan{minutes > 0 && `, ${inHours(minutes)}`}</Link>}
          </div>
        </div>
      </div>
      <div className="learn-globe">
        <div className="tg-stage" ref={host}>
          <Still />
          <div className="tg-labels" ref={labels} aria-hidden="true" />
          {state === 'live' && <span className="tg-hint">Drag to turn. Pick a topic.</span>}
          {state === 'live' && (
            <button className="scene-btn" onClick={() => setPlaying((p) => !p)} aria-label={playing ? 'Pause the animation' : 'Play the animation'} title={playing ? 'Pause' : 'Play'}>
              {playing ? <Pause /> : <Play />}
            </button>
          )}
        </div>
      </div>
    </div>
  )
}
