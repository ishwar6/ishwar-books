import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { books, formatDate, papers, videos, writings } from '../lib/content'
import { useTitle } from '../lib/hooks'
import { demos } from '../components/DemoPromo'
import { demoGuides } from '../demos/catalog'
import Hero from '../components/Hero'
import IdeaLab from '../components/IdeaLab'
import LearnPaths from '../components/LearnPaths'
import Work from '../components/Work'
import '../styles/home.css'

const BASE = import.meta.env.BASE_URL
const SHOWN = ['racing-adamw-on-a-laptop', 'llm-inference-8-vllm-on-colab']   // already under "Selected work"
// the newest piece of each series, so one long series does not fill the list
const seen = new Set<string>()
const latest = writings.filter((w) => !SHOWN.includes(w.slug) && (!w.series || (!seen.has(w.series) && seen.add(w.series)))).slice(0, 6)
const done = (b: (typeof books)[number]) => b.chapters.length / Math.max(1, b.plannedChapters)
// books you can read today, the most finished first
const readable = books.filter((b) => b.chapters.length).sort((a, b) => done(b) - done(a))

function Section({ title, id, children }: { title: string; id?: string; children: ReactNode }) {
  return <section className="section" id={id}><div className="section-head"><h2>{title}</h2></div>{children}</section>
}
function Shelf({ title, to, count, children }: { title: string; to: string; count: number; children: ReactNode }) {
  return <div className="shelf"><div className="shelf-head"><h3>{title}</h3><Link to={to} className="more-link">All {count} {title.toLowerCase()} →</Link></div><ul>{children}</ul></div>
}
function Row({ to, title, note }: { to: string; title: string; note?: ReactNode }) {
  return <li><Link to={`/${to}`}><b>{title}</b><span>{note}</span></Link></li>
}

export default function Home() {
  useTitle()
  return (
    <div className="container home">
      <Hero />

      <Section title="Selected work" id="work"><Work /></Section>

      {demos.length > 0 && (
        <Section title="Papers you can play with">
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
          <Shelf title="Writings" to="/writings" count={writings.length}>
            {latest.map((w) => <Row key={w.route} to={w.route} title={w.title} note={formatDate(w.date)} />)}
          </Shelf>
          <Shelf title="Papers" to="/papers" count={papers.length}>
            {papers.slice(0, 6).map((p) => <Row key={p.route} to={p.route} title={p.title} note={p.year} />)}
          </Shelf>
          <Shelf title="Books" to="/books" count={books.length}>
            {readable.map((b) => <Row key={b.slug} to={`books/${b.slug}`} title={b.title} note={b.status === 'complete' ? 'Complete' : b.chapters.length < b.plannedChapters ? `${b.chapters.length} of ${b.plannedChapters} chapters` : `${b.chapters.length} chapters`} />)}
          </Shelf>
          <Shelf title="Videos" to="/videos" count={videos.length}>
            {videos.slice(0, 2).map((v) => (
              <li key={v.route}><Link to={`/${v.route}`} className="with-picture">{v.cover && <img src={v.cover} alt="" loading="lazy" width={320} height={180} />}<b>{v.title}</b><span>{v.duration}</span></Link></li>
            ))}
          </Shelf>
        </div>
      </Section>
    </div>
  )
}
