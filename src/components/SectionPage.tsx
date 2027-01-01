import { Link } from 'react-router-dom'
import { useTitle } from '../lib/hooks'
import { partsOf, stageId, type Section } from '../lib/sections'
import { Arrow } from './icons'
import Prose from './Prose'
import '../styles/inference.css'

/** The front page of one subject: its articles in reading order, in stages, with what to read beside them. */
export default function SectionPage({ section, sketch, map }: { section: Section; sketch: string; map?: string }) {
  useTitle(section.title, section.lead)
  const all = partsOf(section)
  const find = (slug: string) => all.find((p) => p.slug === slug)
  const first = all[0]
  const hours = Math.round(all.reduce((sum, p) => sum + p.minutes, 0) / 60)
  return (
    <div className="container inference">
      <header className="inf-head">
        <div>
          <h1>{section.title}</h1>
          <p>{section.lead}</p>
          <div className="inf-go">
            {first && <Link to={`/${first.route}`} className="btn primary">Start with Part 1 <Arrow /></Link>}
            {section.jump && <Link to={section.jump.to} className="btn">{section.jump.text}</Link>}
            {map && <Link to="#map" className="btn">One map</Link>}
          </div>
          <p className="inf-size">{all.length} parts, about {hours} hours of reading</p>
        </div>
        <div className="prose inf-map"><figure className="fig sketch" dangerouslySetInnerHTML={{ __html: sketch }} /></div>
      </header>
      {section.stages.map((stage) => (
        <section key={stage.title} id={stageId(stage.title)} className="inf-stage">
          <div className="inf-about">
            <h2>{stage.title}</h2>
            <p>{stage.text}</p>
          </div>
          <div>
            {stage.parts.length > 0 && <ol className="inf-parts">
              {stage.parts.map(({ slug, line }) => {
                const part = find(slug)
                return part && (
                  <li key={slug}>
                    <Link to={`/${part.route}`}>
                      <span className="inf-n" aria-hidden="true">{part.seriesPart}</span>
                      <span className="inf-text">
                        <strong>{part.title.replace(/^.*, Part \d+: /, '')}</strong>
                        <span>{line}</span>
                      </span>
                      <span className="inf-min">{part.minutes} min</span>
                    </Link>
                  </li>
                )
              })}
            </ol>}
            {stage.pages && (
              <ul className="inf-parts inf-pages">
                {stage.pages.map((p) => (
                  <li key={p.to}>
                    <Link to={p.to}>
                      <span className="inf-text">
                        <strong>{p.title}</strong>
                        <span>{p.line}</span>
                      </span>
                    </Link>
                  </li>
                ))}
              </ul>
            )}
            {stage.more.length > 0 && (
              <div className="inf-more">
                <h3>Go deeper</h3>
                <ul>{stage.more.map((m) => <li key={m.to}><Link to={m.to}>{m.text}</Link></li>)}</ul>
              </div>
            )}
          </div>
        </section>
      ))}
      {map && (
        <section id="map" className="inf-whole">
          <h2>The whole section on one map</h2>
          <Prose html={map} />
        </section>
      )}
    </div>
  )
}
