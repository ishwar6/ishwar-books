import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import type { HeadsStatus } from '../three/attn/headsScene'
import type { PhasesStatus } from '../three/infer/phasesScene'
import deepseekSketch from '../data/deepseek-sketch.json'
import historySketch from '../data/history-sketch.json'
import { partsOf, sections, type Section } from '../lib/sections'
import { Titled } from './icons'
import { Scene } from './SceneBox'

const HEAD = { first: 'This head rests on the first word', before: 'This head looks one word back', who: 'This head links “it” to “cat”' }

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

/** The subjects with a page of their own, each with a real scene or a drawing from its articles. */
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
        <Subject section={sections.deepseek} text="One lab from the inside: how its models are built, trained, taught to reason and served.">
          <div className="prose subject-sketch"><figure className="fig sketch" dangerouslySetInnerHTML={{ __html: deepseekSketch.svg }} /></div>
        </Subject>
        <Subject section={sections.history} text="From one drawn brain cell to the models of today: who had each idea, and what was stuck before it.">
          <div className="prose subject-sketch"><figure className="fig sketch" dangerouslySetInnerHTML={{ __html: historySketch.svg }} /></div>
        </Subject>
      </div>
    </>
  )
}
