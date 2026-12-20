import { Link } from 'react-router-dom'
import { formatDate, type Competition } from '../lib/content'
import { deadlineLabel } from '../lib/competitions'
import { Chevron } from './icons'

export function CompetitionStatus({ status }: { status: Competition['status'] }) {
  return <span className={`competition-status ${status}`}><span aria-hidden="true" />{status === 'finished' ? 'Finished' : 'Active'}</span>
}

export function CompetitionBreadcrumbs({ competition, entry = false }: { competition?: Competition; entry?: boolean }) {
  return (
    <nav className="breadcrumbs" aria-label="Breadcrumb">
      <Link to="/">Home</Link><span className="sep"><Chevron /></span>
      <Link to="/competitions">Competitions</Link>
      {entry && competition && <><span className="sep"><Chevron /></span><Link to={`/${competition.route}`}>{competition.title}</Link></>}
    </nav>
  )
}

export function CompetitionDeadline({ competition: c }: { competition: Competition }) {
  return c.status === 'finished' ? (
    <>{c.myStatus || 'Result to be announced'}</>
  ) : (
    <>{c.deadline && <time dateTime={c.deadline}>{formatDate(c.deadline)}</time>}<span className="competition-countdown">{deadlineLabel(c.deadline)}</span></>
  )
}

export function CompetitionScoreboard({ competition: c, compact = false }: { competition: Competition; compact?: boolean }) {
  return (
    <section className={`competition-scoreboard${compact ? ' compact' : ''}`} aria-label={compact ? 'Current competition scores' : 'Competition scoreboard'}>
      <div className="competition-board-head">
        <span>{c.platform}{c.host && <> <span className="competition-separator" aria-hidden="true">/</span> {c.host}</>}</span>
        <CompetitionStatus status={c.status} />
      </div>
      {!compact && <dl className="competition-facts">
        <div><dt>Type</dt><dd>{c.type || 'Competition'}</dd></div>
        <div><dt>Started</dt><dd>{c.start ? <time dateTime={c.start}>{formatDate(c.start)}</time> : 'To be announced'}</dd></div>
        <div><dt>Deadline</dt><dd>{c.deadline ? <time dateTime={c.deadline}>{formatDate(c.deadline)}</time> : 'To be announced'}{c.status === 'active' && <span className="competition-countdown">{deadlineLabel(c.deadline)}</span>}</dd></div>
        <div><dt>Prize</dt><dd>{c.prize || 'To be announced'}</dd></div>
      </dl>}
      <dl className="competition-scores">
        <div><dt>{c.status === 'finished' ? 'My final best' : 'My current best'}</dt><dd>{c.bestScore || 'No score yet'}</dd></div>
        <div><dt>Reference score</dt><dd>{c.referenceScore || 'No reference yet'}</dd></div>
      </dl>
      {!compact && <div className="competition-board-foot">
        <div><span className="competition-label">{c.status === 'finished' ? 'Final result' : 'My status'}</span><p>{c.myStatus || 'No update yet'}</p></div>
        {c.url && <a className="competition-link" href={c.url} target="_blank" rel="noopener noreferrer">View competition ↗</a>}
      </div>}
    </section>
  )
}
