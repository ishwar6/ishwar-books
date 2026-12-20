import type { CSSProperties } from 'react'
import { Link } from 'react-router-dom'
import { competitions } from '../lib/content'
import { useTitle } from '../lib/hooks'
import { CompetitionDeadline, CompetitionStatus } from '../components/CompetitionBits'

export default function Competitions() {
  useTitle('Competitions', 'Competitions I enter, the systems I build, and the results: follow each experiment from first run to final submission.')
  const active = competitions.filter((c) => c.status === 'active').length
  return (
    <div className="container competitions">
      <header className="page-head">
        <span className="eyebrow">Competitions</span>
        <h1>Build. Compete. Learn.</h1>
        <p>Real challenges, measured results. Follow what I am building, what fails, and what improves, from the first run to the final submission.</p>
      </header>
      <div className="competition-list-label"><span>{competitions.length} {competitions.length === 1 ? 'competition' : 'competitions'}</span><span>{active} active · {competitions.length - active} finished</span></div>
      <div className="competition-list">
        {competitions.map((c) => (
          <article className="competition-card" key={c.slug} style={{ '--competition': c.accent } as CSSProperties}>
            <div className="competition-card-main">
              <div className="competition-card-kicker"><span>{c.platform}{c.host && <> <span className="competition-separator" aria-hidden="true">/</span> {c.host}</>}</span><CompetitionStatus status={c.status} /></div>
              <span className="competition-label">{c.type}</span>
              <h2><Link to={`/${c.route}`}>{c.title}</Link></h2>
              <p>{c.description}</p>
              <div className="tags">{c.topics.map((topic) => <span key={topic} className="tag">{topic}</span>)}</div>
              <div className="competition-card-foot"><span>{c.entries.length} {c.entries.length === 1 ? 'log entry' : 'log entries'}</span><Link className="competition-link" to={`/${c.route}`}>View build log →</Link></div>
            </div>
            <dl className="competition-card-stats">
              <div><dt>{c.status === 'finished' ? 'Final result' : 'Deadline'}</dt><dd><CompetitionDeadline competition={c} /></dd></div>
              <div><dt>Prize</dt><dd>{c.prize || 'To be announced'}</dd></div>
              <div><dt>{c.status === 'finished' ? 'My final best' : 'My current best'}</dt><dd>{c.bestScore || 'No score yet'}</dd></div>
            </dl>
          </article>
        ))}
      </div>
      {!competitions.length && <div className="empty">The next challenge is on its way. Build logs will appear here.</div>}
    </div>
  )
}
