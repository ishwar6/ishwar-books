/* The DeepSeek-R1 demo (/papers/deepseek-r1/demo): six tabs, in the order of the story.
   1. The pipeline: R1-Zero, the four stages of R1 and distillation, with the paper's numbers (Pipeline.tsx).
   2. The two reward rules, live: our minir1 rules ported to TypeScript (Rewards.tsx).
   3. One GRPO step by hand: a real group, a real update made in Python, Eq. 1 to 3 live (Grpo.tsx).
   4. Our Part 8 training run, replayed step by step (Run.tsx).
   5. Thinking longer: the paper's figures and Part 4's real long answers (Think.tsx).
   6. Distillation and results: the paper's tables, and pass@k and cons@k by hand (Results.tsx).
   The maths is in r1Math.ts; check_browser.mjs (code/papers/deepseek-r1/demo/) compares it with Python. */
import { lazy, Suspense, useEffect, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import DemoTabs from '../../components/DemoTabs'
import { Tip } from '../../components/DemoTip'
import { Busy } from './ui'
import { BG, P1 } from './links'
import * as R1 from './r1Math'
import './deepseek-r1-demo.css'

const Pipeline = lazy(() => import('./Pipeline'))
const Rewards = lazy(() => import('./Rewards'))
const Grpo = lazy(() => import('./Grpo'))
const Run = lazy(() => import('./Run'))
const Think = lazy(() => import('./Think'))
const Results = lazy(() => import('./Results'))

function Part({ id, n, title, children }: { id: string; n: string; title: string; children: ReactNode }) {
  return (
    <section className="r1-demo-part" id={id} aria-labelledby={`${id}-h`}>
      <h2 id={`${id}-h`}><span>{n}</span>{title}</h2>
      <Suspense fallback={<Busy />}>{children}</Suspense>
    </section>
  )
}

declare global { interface Window { __r1Demo?: Record<string, unknown> } }

export default function Demo() {
  // The ported functions, for check_browser.mjs (it compares them with Python on saved cases).
  useEffect(() => { window.__r1Demo = { ...(window.__r1Demo ?? {}), math: R1 } }, [])
  return (
    <div className="r1-demo">
      <p className="r1-demo-intro">
        DeepSeek-R1 learned to reason from a <Tip tip={<>A number that says how good an answer was. Training makes answers with a high reward more likely.</>}>reward</Tip>,
        not from worked examples. A model writes several answers to a question, two simple rules score them, and the better
        answers become more likely. Here you can follow that story with real numbers: the whole pipeline, the rules, one
        update by hand, our own training run, longer thinking, and the results. The <Link to={P1}>big idea</Link> is
        in Part 1; new to reinforcement learning? Start with <Link to={BG}>the Background page</Link>.
      </p>
      <DemoTabs id="r1" label="Six steps through DeepSeek-R1" tabs={[
        { id: 'pipeline', label: 'The pipeline', content: <Part id="r1-pipeline" n="1" title="From a base model to R1, and to small models"><Pipeline /></Part> },
        { id: 'rewards', label: 'The reward rules', content: <Part id="r1-rewards" n="2" title="Two rules decide the reward"><Rewards /></Part> },
        { id: 'grpo', label: 'One GRPO step', content: <Part id="r1-grpo" n="3" title="One GRPO step by hand"><Grpo /></Part> },
        { id: 'run', label: 'A real training run', content: <Part id="r1-run" n="4" title="A real training run, replayed"><Run /></Part> },
        { id: 'think', label: 'Thinking longer', content: <Part id="r1-think" n="5" title="Thinking longer, and the word Wait"><Think /></Part> },
        { id: 'results', label: 'Distillation and results', content: <Part id="r1-results" n="6" title="Distillation and the results"><Results /></Part> },
      ]} />
    </div>
  )
}
