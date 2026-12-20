import type { CSSProperties } from 'react'
import { Link, useParams } from 'react-router-dom'
import { competitions, formatDate } from '../lib/content'
import { useTitle } from '../lib/hooks'
import Article from '../components/Article'
import { CompetitionBreadcrumbs, CompetitionScoreboard } from '../components/CompetitionBits'
import NotFound from './NotFound'

export default function Competition() {
  const { slug } = useParams()
  const competition = competitions.find((c) => c.slug === slug)
  useTitle(competition?.title, competition?.description)
  if (!competition) return <NotFound />
  return (
    <div className="competition-page" style={{ '--competition': competition.accent } as CSSProperties}>
      <Article
        className="competition-overview"
        route={competition.route}
        header={
          <header className="article-head">
            <CompetitionBreadcrumbs />
            <span className="eyebrow">Competition / {competition.type}</span>
            <h1>{competition.title}</h1>
            <p className="lede">{competition.description}</p>
            <div className="tags">{competition.topics.map((topic) => <span className="tag" key={topic}>{topic}</span>)}</div>
            <CompetitionScoreboard competition={competition} />
          </header>
        }
        footer={
          <section className="competition-log" aria-labelledby="competition-build-log">
            <div className="competition-log-head"><h2 id="competition-build-log">Build log</h2><span>{competition.entries.length} {competition.entries.length === 1 ? 'entry' : 'entries'}</span></div>
            {competition.entries.length ? <ol className="competition-timeline">
              {competition.entries.map((entry, i) => (
                <li key={entry.route}>
                  <span className="competition-step" aria-hidden="true">{String(i + 1).padStart(2, '0')}</span>
                  <div>
                    <div className="meta">{entry.date && <time dateTime={entry.date}>{formatDate(entry.date)}</time>}<span>{entry.minutes} min read</span></div>
                    <h3><Link to={`/${entry.route}`}>{entry.title}<span aria-hidden="true"> ↗</span></Link></h3>
                    {entry.description && <p>{entry.description}</p>}
                  </div>
                </li>
              ))}
            </ol> : <div className="empty">The first build-log entry is on its way.</div>}
          </section>
        }
      />
    </div>
  )
}
