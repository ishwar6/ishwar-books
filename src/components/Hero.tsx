import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { site } from '../data/site'
import { papers } from '../lib/content'
import { partsOf, sections } from '../lib/sections'
import type { OptimControls } from '../three/optim/kit'
import type { RaceStatus } from '../three/optim/raceScene'
import { GitHub, Mail, Pause, Play, Replay, Titled, X, YouTube } from './icons'
import { prefersStill, useScene } from './useScene'

const RaceChart = lazy(() => import('./RaceChart'))

/** One real pair of training runs. It plays once and rests on the result. */
function Race() {
  const host = useRef<HTMLDivElement>(null), labels = useRef<HTMLDivElement>(null)
  const [playing, setPlaying] = useState(() => !prefersStill())
  const [done, setDone] = useState(false)
  const { controls, state } = useScene<OptimControls>(host, async () => {
    const { createRaceScene } = await import('../three/optim/raceScene')
    return () => createRaceScene(host.current!, { labels: labels.current!, still: prefersStill(), once: true, onStatus: (s: RaceStatus) => setDone(s.done) })
  })
  useEffect(() => { controls.current?.setPlaying(playing) }, [playing, state, controls])
  const press = () => {
    if (!done) return setPlaying(!playing)
    setPlaying(true)
    controls.current?.setPlaying(true)   // before the race begins, also for people who prefer less motion
    controls.current?.again()
  }
  const name = done ? 'Play the race again' : playing ? 'Pause the animation' : 'Play the animation'
  return (
    <div className="race">
      <p className="race-legend">Loss while training: lower is better</p>
      <div className="lab-stage race-stage" ref={host}>
        <div className="tg-labels" ref={labels} role="img" aria-label="Validation loss of two training runs. The combined method reaches the target loss of 2.09 after about half the tokens AdamW needs." />
        {state === 'failed' && <Suspense><RaceChart /></Suspense>}
        {state === 'live' && <button className="scene-btn" onClick={press} aria-label={name} title={name}>{done ? <Replay /> : playing ? <Pause /> : <Play />}</button>}
      </div>
      <Link to="/writings/racing-adamw-on-a-laptop" className="race-text">
        <h2><Titled>Racing AdamW on a Laptop</Titled></h2>
        <p>On a language model of 17.4 million parameters, my training recipe reached the target loss with about half the tokens of tuned AdamW. It won on all five fresh seeds. This is one of those races.</p>
      </Link>
    </div>
  )
}

/** What I do, beside a result I measured. */
export default function Hero() {
  return (
    <section className="hero">
      <div className="hero-text">
        <h1>I build AI&nbsp;systems that run in&nbsp;production.</h1>
        <p className="hero-lead">I am {site.name}, a software engineer. I work on agents, retrieval pipelines and the data platforms underneath them.</p>
        <p className="hero-more">
          I also explain how language models work: <Link to="/inference">inference in {partsOf(sections.inference).length} parts</Link>, <Link to="/attention">attention in {partsOf(sections.attention).length} parts</Link> and <Link to="/papers">{papers.length} research papers</Link>, with 3D scenes and code you can run.
        </p>
        <div className="hero-actions">
          <a className="btn primary" href={`mailto:${site.email}`}><Mail /> Email me</a>
          <Link className="btn" to="#work">See my work</Link>
          <span className="hero-social">
            <a href={site.links.github} target="_blank" rel="noreferrer" aria-label="GitHub" title="GitHub"><GitHub /></a>
            <a href={site.links.youtube} target="_blank" rel="noreferrer" aria-label="YouTube" title="YouTube"><YouTube /></a>
            <a href={site.links.x} target="_blank" rel="noreferrer" aria-label="X" title="X"><X /></a>
          </span>
        </div>
      </div>
      <Race />
    </section>
  )
}
