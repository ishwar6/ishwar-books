import { Link } from 'react-router-dom'
import { useTitle } from '../lib/hooks'
import { inference, inferenceParts } from '../lib/inference'
import sketch from '../data/inference-sketch.json'
import { Arrow } from '../components/icons'
import '../styles/inference.css'

export default function Inference() {
  useTitle(inference.title, inference.lead)
  const find = (slug: string) => inferenceParts.find((p) => p.slug === slug)
  const first = inferenceParts[0]
  const hours = Math.round(inferenceParts.reduce((sum, p) => sum + p.minutes, 0) / 60)
  return (
    <div className="container inference">
      <header className="inf-head">
        <div>
          <h1>{inference.title}</h1>
          <p>{inference.lead}</p>
          {first && <Link to={`/${first.route}`} className="btn primary">Start with Part 1 <Arrow /></Link>}
          <p className="inf-size">{inferenceParts.length} parts, about {hours} hours of reading</p>
        </div>
        <div className="prose inf-map"><figure className="fig sketch" dangerouslySetInnerHTML={{ __html: sketch.svg }} /></div>
      </header>
      {inference.stages.map((stage) => (
        <section key={stage.title} className="inf-stage">
          <div className="inf-about">
            <h2>{stage.title}</h2>
            <p>{stage.text}</p>
          </div>
          <div>
            <ol className="inf-parts">
              {stage.parts.map(({ slug, line }) => {
                const part = find(slug)
                return part && (
                  <li key={slug}>
                    <Link to={`/${part.route}`}>
                      <span className="inf-n" aria-hidden="true">{part.seriesPart}</span>
                      <span className="inf-text">
                        <strong>{part.title}</strong>
                        <span>{line}</span>
                      </span>
                      <span className="inf-min">{part.minutes} min</span>
                    </Link>
                  </li>
                )
              })}
            </ol>
            {stage.more.length > 0 && (
              <div className="inf-more">
                <h3>Go deeper</h3>
                <ul>{stage.more.map((m) => <li key={m.to}><Link to={m.to}>{m.text}</Link></li>)}</ul>
              </div>
            )}
          </div>
        </section>
      ))}
    </div>
  )
}
