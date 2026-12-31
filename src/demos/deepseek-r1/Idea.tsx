/* Tab 1: the whole idea for a reader who has not read the paper. A school picture, then one round of practice as a 3D
   scene (src/three/r1/roundScene.ts), then what the same loop did at DeepSeek's scale, and the words of the other tabs.
   The eight answers of each round, their rewards and the arrows are real: public/demos/deepseek-r1/grpo.json, the
   saved groups of our Part 8 run and one real update on each (grpo_step.py, learning rate 1e-7).
   Paper numbers: paper.json (Table 2), and 15.6% on page 6 (checked by export_paper.py). */
import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { Fig } from '../../components/DemoTip'
import { Scene } from '../../components/SceneBox'
import type { RoundGroup, RoundStatus } from '../../three/r1/roundScene'
import { useData, Busy, Err, Seg, Lead, ReadMore, Step, fix } from './ui'
import type { Grpo as GrpoData, Paper } from './data'
import { BG, P1 } from './links'

const LR = '1e-07'
const BEAT_NAMES = ['1. Write', '2. Score', '3. Compare', '4. Update']

const NEXT: { view: string; name: string; says: string }[] = [
  { view: 'pipeline', name: 'The pipeline', says: 'the full recipe: how DeepSeek got from a raw model to R1, and then to small models' },
  { view: 'rewards', name: 'The reward rules', says: 'the two checks that give the score, running live on real answers' },
  { view: 'grpo', name: 'One GRPO step', says: 'the round above with its real arithmetic, one number at a time' },
  { view: 'run', name: 'A real training run', says: 'the round repeated on a laptop, step by step' },
  { view: 'think', name: 'Thinking longer', says: 'how the answers grew longer and began to say "wait"' },
  { view: 'results', name: 'Distillation and results', says: 'how such models are scored, and what R1 reached' },
]

const WORDS: [string, string][] = [
  ['Model', 'The program that writes the answers. Inside, it is a very large table of numbers called weights.'],
  ['Token', 'A piece of text, about a short word. A model writes one token at a time.'],
  ['Training', 'Changing the weights a little, many times, so that the model writes better answers.'],
  ['Reward', 'The score of one answer. Here it is 0, 1 or 2, given by two rules.'],
  ['Group', 'The answers a model writes to one question in one round. Here a group has 8 answers.'],
  ['Advantage', 'How far an answer scored above or below the average of its group. Green and red in the picture.'],
  ['Reinforcement learning (RL)', 'Learning from a score, with no example answers. This whole page is about it.'],
  ['GRPO', 'The name of the method in the picture: compare each answer with its own group, then update.'],
  ['Fine-tuning', 'The other way to train: show the model example answers and have it copy them.'],
  ['Distillation', 'A big model writes many answers, and a small model is fine-tuned to copy them.'],
]

export default function Idea() {
  const { data, error } = useData<GrpoData>('grpo.json')
  const { data: paper } = useData<Paper>('paper.json')
  const groups: RoundGroup[] | null = useMemo(() => data && data.groups.map((g) => ({
    step: g.step, acc: g.answers.map((a) => a.acc), fmt: g.answers.map((a) => a.fmt), change: g.updates[LR].seq_change,
  })), [data])
  const zero = paper?.table2.rows.find((r) => r.model === 'DeepSeek-R1-Zero')?.v[0]
  return (
    <div className="r1-demo-idea">
      <Lead>
        Most AI models learn by copying examples. DeepSeek-R1 learned to reason in another way: it practised, and a
        simple score told it which of its own answers were good. This page shows that loop once, slowly.
      </Lead>

      <Step n="A" title="Think of a student with an answer key">
        <p>
          A student has a stack of maths problems and an answer key. The key shows only the final answers, with no
          worked solutions. The student tries each problem several times, in different ways, and checks every try
          against the key. Ways of working that ended at the right answer get used more often. Ways that ended wrong get
          dropped. After many problems the student has a method that nobody taught.
        </p>
        <p>R1 was trained like this. Only the names change:</p>
        <ol className="r1-demo-cards3">
          <li><b>Try several times</b><span>The model writes 8 different answers to one question. It picks its words with some randomness, so the answers differ.</span></li>
          <li><b>Check with simple rules</b><span>Two rules in code score each answer: is the final number right, and is the thinking written in its own section?</span></li>
          <li><b>Do more of what beat the average</b><span>Answers that scored above the average of the 8 become more likely next time. Answers below it become less likely.</span></li>
        </ol>
      </Step>

      <Step n="B" title="Watch one round">
        <p>
          The picture below is that loop with real data. Each of the 8 tiles is one answer that a small model wrote during our own
          training run. Press the four buttons in order, or let it play. You can drag the picture to turn it.
        </p>
        {error ? <Err msg={error} /> : !data || !groups ? <Busy text="Loading the eight real answers…" /> : <Round data={data} groups={groups} />}
      </Step>

      <Step n="C" title="The same loop, at DeepSeek's scale">
        <p>
          DeepSeek ran this loop for thousands of steps on a very large model and on hard questions. Three things happened.
        </p>
        <ul className="r1-demo-plainlist">
          <li><b>It got much better at hard maths.</b> On AIME 2024, a set of 30 competition problems, its share of right answers
            rose from 15.6% to {zero !== undefined && zero !== null ? `${fix(zero, 1)}%` : 'far more'}. No one showed it a solution.</li>
          <li><b>It began to think longer, by itself.</b> The reward never asks for long answers. Still the answers grew
            from hundreds of tokens to thousands, and the model started to stop and check its own steps.</li>
          <li><b>Its text was hard to read.</b> It mixed languages and wrote no clear summary. So DeepSeek built the
            final R1 with a longer recipe that adds example answers, and then copied R1 into small models. The smallest one runs on a laptop.</li>
        </ul>
      </Step>

      <Step n="D" title="Where to go from here">
        <p>Each tab takes one part of this story and lets you work it with real numbers. They are in order, but you can jump.</p>
        <ol className="r1-demo-next">
          {NEXT.map((t, i) => (
            <li key={t.view}><Link to={{ search: `?view=${t.view}` }}><b>{i + 2}. {t.name}</b><span>{t.says}</span></Link></li>
          ))}
        </ol>
      </Step>

      <Step n="E" title="Ten words you will meet">
        <dl className="r1-demo-words">
          {WORDS.map(([w, d]) => <div key={w}><dt>{w}</dt><dd>{d}</dd></div>)}
        </dl>
      </Step>
      <ReadMore>
        The same idea in full, with the paper's own words: <Link to={P1}>Part 1, the big idea</Link>. New to
        reinforcement learning? <Link to={BG}>The Background page</Link> starts from zero.
      </ReadMore>
    </div>
  )
}

function Round({ data, groups }: { data: GrpoData; groups: RoundGroup[] }) {
  const first = Math.max(0, groups.findIndex((g) => g.step === 100))
  const [seen, setSeen] = useState<RoundStatus>({ beat: 0, group: first })
  useEffect(() => { window.__r1Demo = { ...(window.__r1Demo ?? {}), idea: seen } }, [seen])
  return (
    <Fig n={1} caption={<>One round of practice, in four beats. The 8 answers and their scores are real: {data.model.split('/').pop()} wrote them at the chosen step of our training run. The arrows show what one real update of the model did to the chance of each whole answer. A taller arrow is a bigger change.</>}>
      <Scene<RoundStatus>
        load={async () => { const m = await import('../../three/r1/roundScene'); return (host, o) => m.createRoundScene(host, { ...o, onStatus: (s) => { setSeen(s); o.onStatus(s) } }, groups, first) }}
        label="Eight tiles in a row, one for each answer. Blocks stack on each tile for the points it scored. A flat sheet marks the average score of the group. Tiles above the sheet turn green and get an arrow up; tiles below turn red and get an arrow down.">
        {(now, act, ready) => {
          const s = now ?? seen, g = data.groups[s.group], r = groups[s.group].acc.map((a, i) => a + groups[s.group].fmt[i])
          const mean = r.reduce((p, q) => p + q, 0) / r.length, same = r.every((v) => v === r[0])
          const up = r.filter((v) => v > mean).length, down = r.filter((v) => v < mean).length
          const text = [
            <>The model reads one question and writes <b>8 answers</b>. They differ, because it picks its words with some randomness.</>,
            <>Two rules score each answer. A <b className="r1-demo-kacc">blue block</b>: the final number is right. A <b className="r1-demo-kfmt">purple block</b>: the answer has the required shape. So an answer scores 0, 1 or 2. Here: {r.join(', ')}.</>,
            same
              ? <>The sheet is the group's average score, {fix(mean, 2)}. All 8 answers scored the same, so none is above or below it. <b>This round teaches the model nothing.</b></>
              : <>The sheet is the group's average score, <b>{fix(mean, 2)}</b>. The {up} answer{up === 1 ? '' : 's'} above it turn{up === 1 ? 's' : ''} <b className="is-good">green</b>, the {down} below turn <b className="is-bad">red</b>. Only this comparison counts, not the score alone.</>,
            same
              ? <>No arrows. With nothing above or below the average, the update has nothing to push. Pick another step to see a round that teaches.</>
              : <>One update of the model. <b className="is-good">Arrow up</b>: the model is now more likely to write that answer again. <b className="is-bad">Arrow down</b>: less likely. Repeat this thousands of times and the model changes how it works.</>,
          ][s.beat]
          return (
            <div className="r1-demo-round">
              <h4>One round of practice</h4>
              <div className="r1-demo-beats" role="group" aria-label="The four beats of a round">
                {BEAT_NAMES.map((name, b) => <button key={b} type="button" aria-pressed={s.beat === b} disabled={!ready} onClick={() => act((c) => c.choose(`b${b}`))}>{name}</button>)}
              </div>
              <p className="r1-demo-beattext" aria-live="polite" data-testid="r1-idea-beat">{text}</p>
              <button type="button" className="r1-demo-btn" disabled={!ready} onClick={() => act((c) => c.again())}>Play the round again</button>
              <div className="r1-demo-ctl"><span className="r1-demo-label">A round from training step</span>
                <Seg small label="Training step of the round" value={s.group} onChange={(v) => act((c) => c.choose(`g${v}`))} options={data.groups.map((x, i) => ({ v: i, label: String(x.step) }))} />
              </div>
              <p className="r1-demo-small"><b>The question:</b> {g.question} <span className="r1-demo-gold">Right answer: <code>{g.gold}</code></span></p>
            </div>
          )
        }}
      </Scene>
    </Fig>
  )
}
