import type { CSSProperties } from 'react'
import { Link, useParams } from 'react-router-dom'
import { competitions, formatDate } from '../lib/content'
import { useTitle } from '../lib/hooks'
import Article from '../components/Article'
import { CompetitionBreadcrumbs, CompetitionScoreboard } from '../components/CompetitionBits'
import NotFound from './NotFound'

export default function CompetitionEntry() {
  const { slug, entry: entrySlug } = useParams()
  const competition = competitions.find((c) => c.slug === slug)
  const index = competition?.entries.findIndex((e) => e.slug === entrySlug) ?? -1
  const entry = competition?.entries[index]
  useTitle(entry && competition ? `${entry.title} · ${competition.title}` : undefined, entry?.description)
  if (!competition || !entry) return <NotFound />
  const prev = competition.entries[index - 1]
  const next = competition.entries[index + 1]
  return (
    <div className="competition-page" style={{ '--competition': entry.accent ?? competition.accent } as CSSProperties}>
      <Article
        route={entry.route}
        header={
          <header className="article-head">
            <CompetitionBreadcrumbs competition={competition} entry />
            <CompetitionScoreboard competition={competition} compact />
            <span className="eyebrow">Build log / Entry {index + 1}</span>
            <h1>{entry.title}</h1>
            {entry.description && <p className="lede">{entry.description}</p>}
            <div className="meta">
              {entry.date && <time dateTime={entry.date}>{formatDate(entry.date)}</time>}
              <span className={entry.date ? 'dot' : ''}>{entry.minutes} min read</span>
              {entry.tags.map((tag) => <span key={tag} className="tag">{tag}</span>)}
            </div>
          </header>
        }
        footer={
          <div className="competition-entry-footer">
            {(prev || next) && <nav className="pager" aria-label="Build-log entries">
              {prev && <Link to={`/${prev.route}`}><span className="dir">← Previous entry</span><span className="t">{prev.title}</span></Link>}
              {next && <Link to={`/${next.route}`} className="next"><span className="dir">Next entry →</span><span className="t">{next.title}</span></Link>}
            </nav>}
            <Link className="competition-link" to={`/${competition.route}`}>← All entries in this competition</Link>
          </div>
        }
      />
    </div>
  )
}
