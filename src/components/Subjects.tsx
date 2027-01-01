import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import type { HeadsStatus } from '../three/attn/headsScene'
import type { PhasesStatus } from '../three/infer/phasesScene'
import { seriesOf, type PageMeta } from '../lib/content'
import { partsOf, sectionOf, sections, type Section } from '../lib/sections'
import { Arrow, Titled } from './icons'
import { Scene } from './SceneBox'

const HEAD = { first: 'This head rests on the first word', before: 'This head looks one word back', who: 'This head links “it” to “cat”' }

const reading = (parts: PageMeta[]) => Math.round(parts.reduce((sum, p) => sum + p.minutes, 0) / 60)
const short = (title: string) => title.replace(/^.*, Part \d+: /, '').replace(/: .*$/, '')

function Subject({ section, text, children }: { section: Section; text: string; children: ReactNode }) {
  const parts = partsOf(section)
  // a long section is listed by its stages, each with its first part
  const list = parts.length <= 10 ? parts.map((p) => ({ to: p.route, n: p.seriesPart, name: short(p.title) }))
    : section.stages.flatMap((s) => { const p = parts.find((q) => q.slug === s.parts[0]?.slug); return p ? [{ to: p.route, n: p.seriesPart, name: s.title }] : [] })
  return (
    <article className="subject">
      {children}
      <div className="subject-text">
        <Link to={section.path} className="subject-name">
          <h3><Titled>{section.title}</Titled></h3>
          <p>{text}</p>
        </Link>
        <ol className={list.length > 4 ? 'two' : undefined}>
          {list.map((p) => <li key={p.to}><Link to={`/${p.to}`}><i>{p.n}</i>{p.name}</Link></li>)}
        </ol>
      </div>
    </article>
  )
}

const SERIES = [
  { name: 'DeepSeek, From the Ground Up', title: 'DeepSeek', text: 'The models, their training, and how to run them.' },
  { name: 'How AI Got Here', title: 'How AI got here', text: 'From one neuron to the models of today.' },
]

/** The subjects with a page of their own, each with one real scene from its articles, then the other series. */
export default function Subjects() {
  return (
    <>
      <div className="subjects">
        <Subject section={sections.inference} text="What happens between your question and the answer, and how one GPU answers many people at once.">
          <Scene<PhasesStatus> load={async () => (await import('../three/infer/phasesScene')).createPhasesScene} label="512 prompt tokens pass through the 24 layers of a model in one step. That trip gives the first token of the answer. Each later token needs a trip of its own."
            legend={(now) => (now?.phase === 'write' ? 'Writing: one trip for each new token' : 'Reading: 512 tokens in one trip')} />
        </Subject>
        <Subject section={sections.attention} text="How each word in a model decides which other words matter, and how to make that cheap for long texts.">
          <Scene<HeadsStatus> load={async () => (await import('../three/attn/headsScene')).createHeadsScene} first="who" label="Towers show how much each word of a sentence looks at each earlier word. Three attention heads of a real model take turns: one rests on the first word, one looks one word back, and in one the word it gives most of its attention to cat."
            legend={(now) => HEAD[now?.head ?? 'who']} />
        </Subject>
      </div>
      <div className="series-rows">
        {SERIES.map((s) => {
          const parts = seriesOf(s.name)
          return parts[0] && (
            <Link key={s.name} to={sectionOf(s.name)?.path ?? `/${parts[0].route}`} className="work-row">
              <h3>{s.title}</h3>
              <p>{s.text} {parts.length} parts, about {reading(parts)} hours.</p>
              <Arrow />
            </Link>
          )
        })}
      </div>
    </>
  )
}
