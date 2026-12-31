import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { Link } from 'react-router-dom'
import type { SearchControls, SearchStatus } from '../three/searchScene'
import type { MatmulControls, MatmulMode, MatmulStatus } from '../three/matmulScene'
import { prefersStill, useScene } from './useScene'
import { Pause, Play } from './icons'

function Stage({ host, labels, live, playing, setPlaying, failed, label }: {
  host: React.RefObject<HTMLDivElement | null>; labels: React.RefObject<HTMLDivElement | null>
  live: boolean; failed: boolean; playing: boolean; setPlaying: (on: boolean) => void; label: string
}) {
  return (
    <div className="lab-stage" ref={host}>
      <div className="tg-labels" ref={labels} role="img" aria-label={label} />
      {failed && <p className="lab-failed">Your browser cannot show 3D here. The guide linked here explains the same idea.</p>}
      {live && (
        <button className="scene-btn" onClick={() => setPlaying(!playing)} aria-label={playing ? 'Pause the animation' : 'Play the animation'} title={playing ? 'Pause' : 'Play'}>
          {playing ? <Pause /> : <Play />}
        </button>
      )}
    </div>
  )
}

const SEARCH_STEPS = [
  { layer: 2, title: 'Big jumps', text: 'Few points, so each step goes far.' },
  { layer: 1, title: 'Closer', text: 'More points, so shorter steps.' },
  { layer: 0, title: 'Look around', text: 'Every point is here. Check the near ones.' },
]

type Shared = { playing: boolean; setPlaying: (on: boolean) => void }

function VectorSearch({ playing, setPlaying }: Shared) {
  const host = useRef<HTMLDivElement>(null), labels = useRef<HTMLDivElement>(null)
  const resume = () => { if (!prefersStill()) setPlaying(true) }   // asking for something new plays it
  const [now, setNow] = useState<SearchStatus | null>(null)
  const { controls, state } = useScene<SearchControls>(host, async () => {
    const { createSearchScene } = await import('../three/searchScene')
    return () => createSearchScene(host.current!, { labels: labels.current!, still: prefersStill(), onStatus: setNow, onAsk: resume })
  })
  useEffect(() => { controls.current?.setPlaying(playing) }, [playing, state, controls])
  return (
    <>
      <Stage {...{ host, labels, playing, setPlaying }} live={state === 'live'} failed={state === 'failed'} label="Three stacked layers of points. A search walks from the top layer down to the points nearest your question." />
      <div className="lab-text">
        <h3>How do you search 600 points without checking them all?</h3>
        <p>Many vector databases work this way. An HNSW index stacks layers of links, so a search can skip most points.</p>
        <ol className="lab-steps">
          {SEARCH_STEPS.map((s) => <li key={s.layer} className={now && !now.done && now.layer === s.layer ? 'on' : now && (now.done || now.layer < s.layer) ? 'past' : ''}><b>{s.title}</b><span>{s.text}</span></li>)}
        </ol>
        {state !== 'failed' && <p className="lab-count"><strong>{now?.compared ?? 0}</strong> of {now?.total ?? 600} points compared{now?.done && <em>{now.exact ? 'Found the nearest one' : 'Found a close one'}</em>}</p>}
        <div className="lab-actions">
          <button className="btn" disabled={state !== 'live'} onClick={() => { controls.current?.again(); resume() }}>Ask another</button>
          <Link className="btn primary" to="/writings/hnsw-from-the-ground-up">Read the HNSW guide</Link>
        </div>
        {state !== 'failed' && <p className="lab-hint">Tap anywhere on the bottom layer to ask your own question.</p>}
      </div>
    </>
  )
}

const TOTAL: Record<MatmulMode, number> = { one: 64, many: 4 }

function MatrixMultiply({ playing, setPlaying }: Shared) {
  const host = useRef<HTMLDivElement>(null), labels = useRef<HTMLDivElement>(null)
  const resume = () => { if (!prefersStill()) setPlaying(true) }   // asking for something new plays it
  const [now, setNow] = useState<MatmulStatus>({ mode: 'one', step: 0, done: false })
  const { controls, state } = useScene<MatmulControls>(host, async () => {
    const { createMatmulScene } = await import('../three/matmulScene')
    return () => createMatmulScene(host.current!, { labels: labels.current!, still: prefersStill(), onStatus: setNow })
  })
  useEffect(() => { controls.current?.setPlaying(playing) }, [playing, state, controls])
  return (
    <>
      <Stage {...{ host, labels, playing, setPlaying }} live={state === 'live'} failed={state === 'failed'} label="Two 4 by 4 matrices multiply inside a cube of 64 small cells, and the answer comes out at the front." />
      <div className="lab-text">
        <h3>Why are GPUs good at AI?</h3>
        <p>A language model is mostly matrix multiplication. Each small cell is one multiply and one add, and there are 64 of them here.</p>
        {state !== 'failed' && <><div className="lab-modes" role="group" aria-label="How the work is done">
          {([['one', 'One worker', 'One cell at a time'], ['many', '16 workers', 'A whole slice at a time']] as const).map(([mode, title, text]) => (
            <button key={mode} aria-pressed={now.mode === mode} disabled={state !== 'live'} onClick={() => { controls.current?.run(mode); resume() }}><b>{title}</b><span>{text}</span></button>
          ))}
        </div>
        <p className="lab-count"><strong>{now.step}</strong> of {TOTAL[now.mode]} steps{now.done && <em>Done</em>}</p>
        <div className="lab-bar" aria-hidden="true"><i style={{ transform: `scaleX(${now.step / TOTAL[now.mode]})` }} /></div></>}
        <p className="lab-note">The work is the same both ways. The cells of one slice do not wait for each other, so many workers can share it.</p>
        <div className="lab-actions"><Link className="btn primary" to="/writings/llm-inference-1-prefill-and-decode#the-same-weights-for-one-token-or-for-four">See it inside a language model</Link></div>
      </div>
    </>
  )
}

const TABS = [['search', 'Vector search', VectorSearch], ['matmul', 'Matrix multiply', MatrixMultiply]] as const

/** Two ideas from the site, moving in 3D. Both run the real algorithm. */
export default function IdeaLab() {
  const [tab, setTab] = useState<(typeof TABS)[number][0]>('search')
  const [playing, setPlaying] = useState(() => !prefersStill())   // a pause holds for both
  const Body = TABS.find(([id]) => id === tab)![2]
  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return
    const next = TABS[(TABS.findIndex(([id]) => id === tab) + 1) % TABS.length][0]
    setTab(next)
    document.getElementById(`lab-tab-${next}`)?.focus()
  }
  return (
    <div className="idea-lab">
      <div className="lab-tabs" role="tablist" aria-label="Pick an idea" onKeyDown={onKey}>
        {TABS.map(([id, label]) => <button key={id} id={`lab-tab-${id}`} role="tab" aria-selected={tab === id} aria-controls="lab-panel" tabIndex={tab === id ? 0 : -1} onClick={() => setTab(id)}>{label}</button>)}
      </div>
      <div className="lab-panel" id="lab-panel" role="tabpanel" aria-labelledby={`lab-tab-${tab}`}><Body key={tab} playing={playing} setPlaying={setPlaying} /></div>
    </div>
  )
}
