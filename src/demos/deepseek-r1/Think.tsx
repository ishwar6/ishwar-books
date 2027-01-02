/* Tab 6: thinking longer. The paper's Figure 3 and Table 3 (screenshots of the paper), then Part 4's 320 real answers
   of DeepSeek-R1-Distill-Qwen-1.5B and its base model Qwen2.5-Math-1.5B on 20 MATH-500 problems (public/demos/
   deepseek-r1/think.json, made by export_run.py from results/r1_part4_gen_*.jsonl and results/r1_part4.json). */
import { useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { Fig, Tip } from '../../components/DemoTip'
import { useData, useWidth, Busy, Err, Seg, HBars, AnswerText, ChartTip, Keys, Lead, Plain, ReadMore, Step, fix } from './ui'
import type { Think as ThinkData, ThinkAnswer } from './data'
import { P4, P6 } from './links'

const T = {
  distill: <Tip tip={<>DeepSeek-R1-Distill-Qwen-1.5B: Qwen2.5-Math-1.5B fine-tuned on R1's 800k samples. It writes long thinking in R1's style and runs on a laptop.</>}>distilled model</Tip>,
  base: <Tip tip={<>Qwen2.5-Math-1.5B: the same model before distillation, a base model trained on a lot of maths text.</>}>base model</Tip>,
  limit: <Tip tip={<>Each answer could use at most 2,048 new tokens; R1's own evaluation allows 32,768. An answer cut at the limit has no final answer and counts as wrong.</>}>limit</Tip>,
  reflect: <Tip tip={<>Words that mark the model checking or changing its own work: "wait", "let me check", "alternatively", "re-evaluate". Part 4 counts them.</>}>reflection words</Tip>,
  aha: <Tip tip={<>The paper's name for the moment in Table 3 where R1-Zero stops, says "Wait, wait. Wait.", and starts again with a new approach.</>}>aha moment</Tip>,
  testtime: <Tip tip={<>Compute spent while answering, not while training. Every extra token of thinking is one more pass through the network.</>}>test-time computation</Tip>,
}

const NAME = { distill: 'R1-Distill-Qwen-1.5B', base: 'Qwen2.5-Math-1.5B (base)' } as const

export default function Think() {
  const { data, error } = useData<ThinkData>('think.json')
  const [model, setModel] = useState<'distill' | 'base'>('distill')
  const [pick, setPick] = useState<{ idx: number; sample: number }>({ idx: 20, sample: 2 })
  useEffect(() => { window.__r1Demo = { ...(window.__r1Demo ?? {}), think: { model, ...pick } } }, [model, pick])
  if (error) return <Err msg={error} />
  if (!data) return <Busy />
  const S = data.summary[model]
  const O = data.summary[model === 'distill' ? 'base' : 'distill']
  return (
    <div className="r1-demo-think">
      <Plain tryIt={<>in step C, click a cell with a small number in it, then press <b>Next mark</b> to jump to each place where the model stops and checks itself.</>}>
        Nobody told the model to write more. Yet during practice its answers grew longer, and it began to stop and
        check its own work, the way a person says "wait, that cannot be right" in the middle of a sum. Below you can
        read real answers of a small model that learned this habit from R1, next to the same model before it did.
      </Plain>
      <Lead>
        During RL, R1-Zero's answers grew from hundreds to thousands of tokens, and it began to stop and check itself. We
        cannot repeat that run on a laptop, but we can read real long answers of a model trained on R1's output.
      </Lead>

      <Step n="A" title="What the paper saw">
        <div className="r1-demo-two">
          <Fig n={1} caption={<>The paper's Figure 3 (page 8): the mean answer length of R1-Zero on its training questions, over about 8,000 RL steps. Nothing in the reward asks for length; the paper says the model "naturally learns to solve reasoning tasks with more thinking time", using more {T.testtime}.</>}>
            <img className="r1-demo-shot" src="/img/papers/deepseek-r1/p4-figure3.png" alt="Figure 3 of the paper: R1-Zero's average response length rises from a few hundred tokens to almost 10,000 over about 8,000 steps" loading="lazy" />
          </Fig>
          <Fig n={2} caption={<>The paper's Table 3 (page 9), the {T.aha}: in the middle of a derivation an intermediate R1-Zero writes "Wait, wait. Wait. That's an aha moment I can flag here." and checks its steps again. Over the same run, AIME pass@1 rose from 15.6% to 71.0% (page 6).</>}>
            <img className="r1-demo-shot" src="/img/papers/deepseek-r1/p4-table3.png" alt="Table 3 of the paper: an answer of an intermediate R1-Zero that stops with Wait, wait. Wait. and re-evaluates its steps" loading="lazy" />
          </Fig>
        </div>
      </Step>

      <Step n="B" title="Long answers on a laptop">
        <p>
          Part 4 asked the {T.distill} and its {T.base} the same problems, 8 times each. Switch between the two models and
          watch every picture below change. <span className="r1-demo-note">Settings: {data.settings}.</span>
        </p>
        <div className="r1-demo-bar">
          <div className="r1-demo-ctl"><span className="r1-demo-label">Model</span>
            <Seg label="Model" value={model} onChange={setModel}
              options={[{ v: 'distill', label: NAME.distill }, { v: 'base', label: NAME.base }]} />
          </div>
        </div>
        <Keys items={[{ cls: 'good', label: 'right answer' }, { cls: 'bad', label: 'wrong answer' }]} />
        <Fig n={3} caption={model === 'distill'
          ? <>Lengths of the distilled model's 160 answers, in bins of 256 tokens. They are long: the mean is {Math.round(S.len_mean)} tokens, and {S.truncated} answers hit the 2,048-token {T.limit} (the last bin). Right answers are shorter on average ({Math.round(S.len_correct)} tokens) than wrong ones ({Math.round(S.len_wrong)}): a model that is lost goes on the longest.</>
          : <>Lengths of the base model's 160 answers. The mean is {Math.round(S.len_mean)} tokens, against {Math.round(O.len_mean)} for the distilled model, and only {S.truncated} answers hit the {T.limit}. Right answers average {Math.round(S.len_correct)} tokens, wrong ones {Math.round(S.len_wrong)}.</>}>
          <Hist edges={S.hist_edges} right={S.hist_correct} wrong={S.hist_wrong} />
        </Fig>
        <Fig n={4} caption={<>{T.reflect} per answer. The distilled model writes "wait" {fix(data.summary.distill.reflect_per_answer.wait, 2)} times per answer, and {data.summary.distill.has_wait} of its 160 answers contain it at least once. The base model never does: {data.summary.base.has_wait} of 160. Distillation copied R1's habit of checking.</>}>
          <HBars max={5} fmt={(v) => fix(v, 2)} label="Reflection words per answer" rows={(['wait', 'let me check', 'alternatively'] as const).flatMap((w) => [
            { label: <>"{w}", distilled</>, text: `"${w}", ${NAME.distill}`, value: data.summary.distill.reflect_per_answer[w], cls: 'len' as const, note: `${data.summary.distill.reflect_total[w]} times in 160 answers` },
            { label: <>"{w}", base</>, text: `"${w}", ${NAME.base}`, value: data.summary.base.reflect_per_answer[w], cls: 'muted' as const, note: `${data.summary.base.reflect_total[w]} times in 160 answers` },
          ])} />
        </Fig>
      </Step>

      <Step n="C" title="Read the answers">
        <div className="r1-demo-side">
          <div><Grid data={data} model={model} pick={pick} setPick={setPick} /></div>
          <Reader data={data} model={model} pick={pick} />
        </div>
      </Step>

      <Step n="D" title="Why would RL make answers longer?">
        <p>
          One likely reading: a correctness reward pays for right answers. If, on hard problems, the answers that check a step
          or try a second method are right more often, each GRPO update pushes those answers up, with all their
          extra tokens. Over thousands of steps the typical answer can get long.
        </p>
        <p>
          Our snapshot does not show this inside one group. In Part 4's groups with mixed results, the answers GRPO would reward
          were shorter: {Math.round(data.summary.base.grpo_pos_len)} against {Math.round(data.summary.base.grpo_neg_len)} tokens for the base model,
          and {Math.round(data.summary.distill.grpo_pos_len)} against {Math.round(data.summary.distill.grpo_neg_len)} for the distilled one. Careful
          checking makes an answer longer, but so does being lost. {/* results/r1_part8_eval_instruct.json: 115.1 -> 159.8 */}Our own
          Part 8 run grew its answers only from 115 to 160 tokens on the held-out test.
        </p>
      </Step>
      <ReadMore>
        Figure 3, the aha moment and these counts are explained in <Link to={`/papers/deepseek-r1/r1-zero-longer-answers#the-self-evolution-process`}>Part 4, R1-Zero and the aha moment</Link>;
        the distilled model is <Link to={P6}>Part 6</Link>.
      </ReadMore>
    </div>
  )
}

/** Vertical bars: right and wrong answers per length bin, with a hover and tap readout. */
function Hist({ edges, right, wrong }: { edges: number[]; right: number[]; wrong: number[] }) {
  const [ref, W] = useWidth<HTMLDivElement>()
  const [hover, setHover] = useState<number | null>(null)
  const H = 220, m = { l: 36, r: 10, t: 12, b: 40 }
  const nb = right.length
  const max = Math.max(...right, ...wrong, 1)
  const top = Math.ceil(max / 20) * 20
  const bw = (W - m.l - m.r) / nb
  const sy = (v: number) => m.t + (1 - v / top) * (H - m.t - m.b)
  const ticks = [0, top / 2, top]
  return (
    <div className="r1-demo-chart" ref={ref} onMouseLeave={() => setHover(null)}>
      <svg width={W} height={H} role="img" aria-label="Histogram of answer lengths, right and wrong answers">
        {ticks.map((t) => <g key={t}><line className="r1-demo-grid" x1={m.l} x2={W - m.r} y1={sy(t)} y2={sy(t)} /><text className="r1-demo-axis" x={m.l - 6} y={sy(t) + 4} textAnchor="end">{t}</text></g>)}
        {right.map((_, b) => {
          const x = m.l + b * bw, w = Math.max(2, bw / 2 - 3)
          return (
            <g key={b} onPointerEnter={() => setHover(b)} onPointerDown={() => setHover(b)} className={hover === b ? 'is-hover' : ''}>
              <rect x={x} y={m.t} width={bw} height={H - m.t - m.b} fill="transparent" />
              <rect className="r1-demo-barr f-good" x={x + 2} y={sy(right[b])} width={w} height={sy(0) - sy(right[b])} />
              <rect className="r1-demo-barr f-bad" x={x + 2 + w + 2} y={sy(wrong[b])} width={w} height={sy(0) - sy(wrong[b])} />
              <text className="r1-demo-axis" x={x} y={H - m.b + 14} textAnchor="middle">{W < 460 ? `${edges[b] / 1024 >= 1 ? (edges[b] / 1024).toFixed(1) + 'k' : edges[b]}` : `${edges[b]}`}</text>
            </g>
          )
        })}
        <text className="r1-demo-axis is-title" x={(m.l + W - m.r) / 2} y={H - 4} textAnchor="middle">answer length in tokens, in bins of 256</text>
      </svg>
      <ChartTip x={hover === null ? null : m.l + (hover + 0.5) * bw} width={W}>
        {hover !== null && <>
          <b>{edges[hover]} to {edges[hover + 1]} tokens</b>
          <span><i className="r1-demo-key s-good" />right: {right[hover]}</span>
          <span><i className="r1-demo-key s-bad" />wrong: {wrong[hover]}</span>
        </>}
      </ChartTip>
    </div>
  )
}

/** Every answer of one model: a row per problem, a cell per sample. Click a cell to read it (samples 1 to 3 have text). */
function Grid({ data, model, pick, setPick }: { data: ThinkData; model: 'distill' | 'base'; pick: { idx: number; sample: number }; setPick: (p: { idx: number; sample: number }) => void }) {
  const by = useMemo(() => {
    const m = new Map<string, ThinkAnswer>()
    data.answers.filter((a) => a.model === model).forEach((a) => m.set(`${a.idx}-${a.sample}`, a))
    return m
  }, [data, model])
  const [hover, setHover] = useState<ThinkAnswer | null>(null)
  const S = data.summary[model]
  const h = hover ?? by.get(`${pick.idx}-${pick.sample}`) ?? null
  return (
    <>
      <Keys items={[{ cls: 'good', label: 'right' }, { cls: 'bad', label: 'wrong' }, { cls: 'len', label: 'cut at the 2,048-token limit', outline: true }]} />
      <Fig n={5} caption={<>All 160 answers of the {model === 'distill' ? 'distilled' : 'base'} model: a row per problem, a cell per sample. pass@1, the mean of all cells, is {fix(S.pass1, 4)}; at least one of the 8 is right on {Math.round(S.passk * 20)} of the 20 problems. Click a cell to select it. The first three columns (samples 1 to 3) have their full text below; hover over any cell for its numbers.</>}>
        <p className="r1-demo-readout" aria-live="polite">
          {h ? <>Problem {h.idx}, sample {h.sample + 1}: {h.tokens} tokens{h.truncated ? ', cut at the limit' : ''}, final answer {h.pred === null ? 'none' : <code>{h.pred}</code>}, {h.correct ? 'right' : 'wrong'}; "wait" ×{h.wait}</> : 'Hover over a cell.'}
        </p>
        <div className="r1-demo-grid8" role="grid" aria-label="Every answer, by problem and sample" onMouseLeave={() => setHover(null)}>
          <div role="row" className="r1-demo-grow is-head">
            <span className="r1-demo-glab">problem</span>
            {Array.from({ length: 8 }, (_, s) => <span key={s} role="columnheader" className={s <= 2 ? 'is-read' : ''}>{s + 1}</span>)}
          </div>
          {data.problems.map((p) => (
            <div key={p.idx} role="row" className="r1-demo-grow">
              <span className="r1-demo-glab">#{p.idx} <small>L{p.level}</small></span>
              {Array.from({ length: 8 }, (_, s) => {
                const a = by.get(`${p.idx}-${s}`)
                if (!a) return <span key={s} />
                const readable = s <= 2
                const sel = pick.idx === p.idx && pick.sample === s
                return (
                  <button key={s} type="button" role="gridcell"
                    className={`r1-demo-cell8 ${a.correct ? 'f-good' : 'f-bad'}${a.truncated ? ' is-cut' : ''}${sel ? ' is-sel' : ''}${readable ? '' : ' is-noread'}`}
                    aria-label={`problem ${p.idx}, sample ${s + 1}: ${a.correct ? 'right' : 'wrong'}, ${a.tokens} tokens`}
                    onMouseEnter={() => setHover(a)} onFocus={() => setHover(a)}
                    onClick={() => { setHover(a); setPick({ idx: p.idx, sample: s }) }}>
                    {a.wait > 0 ? <small>{a.wait}</small> : null}
                  </button>
                )
              })}
            </div>
          ))}
        </div>
        <p className="r1-demo-small">The small number in a cell counts the times the answer says "wait".</p>
      </Fig>
    </>
  )
}

function Reader({ data, model, pick }: { data: ThinkData; model: 'distill' | 'base'; pick: { idx: number; sample: number } }) {
  const a = data.answers.find((x) => x.model === model && x.idx === pick.idx && x.sample === pick.sample)
  const p = data.problems.find((x) => x.idx === pick.idx)
  const text = data.texts[`${model}-${pick.idx}-${pick.sample}`]
  const box = useRef<HTMLDivElement>(null)
  const [at, setAt] = useState(-1)
  const [marks, setMarks] = useState(0)
  useEffect(() => { setAt(-1); setMarks(box.current?.querySelectorAll('.r1-demo-reflect').length ?? 0); if (box.current) box.current.scrollTop = 0 }, [text])
  if (!a || !p) return null
  // Jump inside the scrolling box to the next reflection word (only the box scrolls, not the page).
  const jump = (d: number) => {
    const el = box.current
    if (!el || !marks) return
    const all = el.querySelectorAll<HTMLElement>('.r1-demo-reflect')
    const next = (at + d + all.length) % all.length
    all.forEach((m, i) => m.classList.toggle('is-current', i === next))
    el.scrollTop += all[next].getBoundingClientRect().top - el.getBoundingClientRect().top - 70
    setAt(next)
  }
  return (
    <Fig n={6} caption={text === undefined
      ? <>Sample {pick.sample + 1} of problem {p.idx}: only its numbers are in the page. Pick a cell in columns 1 to 3 to read a full answer.</>
      : <>Sample {pick.sample + 1} of problem {p.idx}, written by the {model === 'distill' ? 'distilled' : 'base'} model. The {T.reflect} are marked in yellow; the buttons jump from one to the next. {model === 'distill' ? 'Read around them: the model often stops, checks a step, and either keeps it or starts again.' : 'The base model goes straight to an answer and does not stop to check.'}</>}>
      <p className="r1-demo-question"><b>Problem {p.idx}</b> ({p.subject}, level {p.level}): {p.problem} <span className="r1-demo-gold">Gold answer: <code>{p.answer}</code></span></p>
      <p className="r1-demo-small" data-testid="r1-think-stats">{a.tokens} tokens{a.truncated ? ', cut at the limit' : ''} · final answer {a.pred === null ? 'none' : a.pred} · {a.correct ? 'right' : 'wrong'} · "wait" ×{a.wait}, "alternatively" ×{a.alt}, "let me check" ×{a.check}</p>
      {text === undefined
        ? <p className="r1-demo-empty">The text of samples 4 to 8 is not in the page, to keep it small. Samples 1 to 3 of every problem are.</p>
        : <>
          <div className="r1-demo-jump">
            <button type="button" className="r1-demo-btn" onClick={() => jump(-1)} disabled={!marks}>Previous mark</button>
            <button type="button" className="r1-demo-btn" onClick={() => jump(1)} disabled={!marks}>Next mark</button>
            <span className="r1-demo-small">{marks ? (at < 0 ? `${marks} reflection words in this answer` : `mark ${at + 1} of ${marks}`) : 'no reflection words in this answer'}</span>
          </div>
          <div className="r1-demo-longtext" ref={box} tabIndex={0}><AnswerText text={text} reflect /></div>
        </>}
    </Fig>
  )
}
