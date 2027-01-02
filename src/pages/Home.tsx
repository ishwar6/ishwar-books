import { Fragment, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { books, formatDate, papers, videos, writings } from '../lib/content'
import { useTitle } from '../lib/hooks'
import { demos } from '../components/DemoPromo'
import { demoGuides } from '../demos/catalog'
import Hero from '../components/Hero'
import IdeaLab from '../components/IdeaLab'
import LearnPaths from '../components/LearnPaths'
import Subjects from '../components/Subjects'
import Work from '../components/Work'
import '../styles/home.css'

const BASE = import.meta.env.BASE_URL
const SHOWN = 'racing-adamw-on-a-laptop'   // at the top of the page
const VIDEOS = 2
// the series are under "Learn from the ground up"
const latest = writings.filter((w) => !w.series && w.slug !== SHOWN).slice(0, 3)
const done = (b: (typeof books)[number]) => b.chapters.length / Math.max(1, b.plannedChapters)
const finished = [...books].sort((a, b) => done(b) - done(a)).slice(0, 2)

function Section({ title, id, more, children }: { title: string; id?: string; more?: ReactNode; children: ReactNode }) {
  return <section className="section" id={id}><div className="section-head"><h2>{title}</h2>{more}</div>{children}</section>
}
function Shelf({ title, to, count, shown, children }: { title: string; to: string; count: number; shown: number; children: ReactNode }) {
  return <div className="shelf"><div className="shelf-head"><h3>{title}</h3>{count > shown && <Link to={to} className="more-link">All {count} {title.toLowerCase()} →</Link>}</div><ul>{children}</ul></div>
}
function Row({ to, title, note }: { to: string; title: string; note?: ReactNode }) {
  return <li><Link to={`/${to}`}><b>{title}</b><span>{note}</span></Link></li>
}

export default function Home() {
  useTitle()
  return (
    <div className="container home">
      <Hero />

      <Section title="Learn from the ground up" id="subjects"><Subjects /></Section>

      <Section title="Selected work" id="work"><Work /></Section>

      {demos.length > 0 && (
        <Section title="Papers you can play with" more={<Link to="/papers" className="more-link">All {papers.length} papers →</Link>}>
          <div className="tiles">
            {demos.map((p) => (
              <Link key={p.slug} to={`/${p.route}/demo`} className="tile">
                <img src={`${BASE}demos/${p.slug}/thumb.jpg`} alt="" loading="lazy" width={800} height={420} />
                <h3>{p.short}</h3>
                <p>{demoGuides[p.slug]?.title ?? p.demo!.title}</p>
              </Link>
            ))}
          </div>
        </Section>
      )}

      <Section title="Two algorithms, running live"><IdeaLab /></Section>

      <Section title="Learning paths" id="learn"><LearnPaths /></Section>

      <Section title="Library">
        <div className="library">
          <Shelf title="Writings" to="/writings" count={writings.length} shown={latest.length}>
            {latest.map((w) => <Row key={w.route} to={w.route} title={w.title} note={formatDate(w.date)} />)}
          </Shelf>
          <Shelf title="Videos" to="/videos" count={videos.length} shown={VIDEOS}>
            {videos.slice(0, VIDEOS).map((v) => (
              <li key={v.route}><Link to={`/${v.route}`} className="with-picture">{v.cover && <img src={v.cover} alt="" loading="lazy" width={320} height={180} />}<b>{v.title}</b><span>{v.duration}</span></Link></li>
            ))}
          </Shelf>
        </div>
        <p className="books-line">Books: {finished.map((b) => <Fragment key={b.slug}><Link to={`/books/${b.slug}`}>{b.title}</Link>, </Fragment>)}<Link to="/books">and {books.length - finished.length} more</Link></p>
      </Section>
    </div>
  )
}
