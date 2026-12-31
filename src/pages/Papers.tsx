import { papers } from '../lib/content'
import { useTitle } from '../lib/hooks'
import { PaperCard, ReaderPromo } from '../components/PaperBits'
import { DemoGrid, demos } from '../components/DemoPromo'

export default function Papers() {
  const reader = papers.find((p) => p.reader)
  useTitle('Research Papers', 'Landmark research papers read slowly, section by section: highlighted excerpts, clear explanations, figures, definitions and code you can run.')
  return (
    <div className="container paper-theme">
      <header className="page-head papers-head">
        <span className="eyebrow">Research papers</span>
        <h1>Read the papers, <span className="grad">one section at a time</span></h1>
        <p>
          Each paper is split into a few parts that follow its own sections. Every part shows the exact lines of the paper,
          explains them, defines every new word, draws a picture, and runs real code to check the claims.
        </p>
      </header>
      {papers.length ? (
        <div className="paper-list">{papers.map((p) => <PaperCard key={p.slug} paper={p} />)}</div>
      ) : (
        <div className="empty">The first paper is being written.</div>
      )}
      {reader && <section className="section"><ReaderPromo paper={reader} /></section>}
      {demos.length > 0 && <section className="section papers-demos"><h2>Try a paper in your browser</h2><DemoGrid rail /></section>}
    </div>
  )
}
