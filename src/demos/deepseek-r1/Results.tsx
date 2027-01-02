/* Tab 7: how the models are scored (pass@1, pass@k and cons@k, ported from ../r1_part7_passk.py to r1Math.ts) and
   the paper's results (Tables 2, 4, 5 and 6 from public/demos/deepseek-r1/paper.json, every number checked on its
   page by export_paper.py), with our own small distillation test of Part 6. */
import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { Fig, Tip } from '../../components/DemoTip'
import { useData, Busy, Err, Seg, Slider, HBars, LineChart, Keys, Lead, Plain, ReadMore, Step, fix, type Bar } from './ui'
import type { Paper } from './data'
import { passAtK, consAtK } from './r1Math'
import { P6, P7 } from './links'

const T = {
  pass1: <Tip tip={<><b>pass@1.</b> The mean correctness of k sampled answers to a question, then the mean over questions. The paper samples k = 4 to 64 answers at temperature 0.6 and top-p 0.95.</>}>pass@1</Tip>,
  passk: <Tip tip={<><b>pass@k.</b> The chance that at least one of k answers is right. With n samples of which c are right, the unbiased estimate is 1 − C(n − c, k) / C(n, k).</>}>pass@k</Tip>,
  cons: <Tip tip={<><b>cons@k.</b> A majority vote: take the most common final answer among k samples. The question counts as right if that answer is right.</>}>cons@k</Tip>,
  temp: <Tip tip={<>Sampling temperature: above 0 the model picks tokens at random by their probability, so two answers to one question can differ.</>}>temperature</Tip>,
  bench: <Tip tip={<>AIME 2024 and MATH-500 are maths; GPQA Diamond is hard science questions; LiveCodeBench and Codeforces are programming problems.</>}>benchmark</Tip>,
}

// The cases of ../r1_part7_passk.py, section 4
const CASES: { name: string; answers: (string | null)[] }[] = [
  { name: 'plurality right', answers: ['12', '7', '12', '9', '12', '7', '3', '12'] },
  { name: 'plurality wrong', answers: ['7', '12', '7', '7', '12', '9', '7', '3'] },
  { name: 'right but only 3 of 8', answers: ['12', '5', '12', '7', '9', '12', '4', '6'] },
  { name: 'unfinished answers', answers: [null, null, '12', '7', null, '12', null, null] },
]
const CYCLE: (string | null)[] = ['12', '7', '9', '3', null]
const GOLD = '12'

export default function Results() {
  const { data: p, error } = useData<Paper>('paper.json')
  return (
    <div className="r1-demo-results">
      <Plain tryIt={<>in step A, press <b>right but only 3 of 8</b>. Fewer than half of the answers are right, and the vote still picks the right one.</>}>
        This page answers two questions. First: how do you score a model that gives a different answer each time you
        ask? You ask many times, then either count the share of right answers or let the answers vote. Second: how good
        did R1 and its small copies get? The paper's tables are here as bars you can switch between.
      </Plain>
      <Lead>
        How are reasoning models scored, and what did R1 and its small students reach? Work the scores by hand first, then
        switch between the paper's tables.
      </Lead>
      <Votes />
      <PassK />
      {error ? <Err msg={error} /> : !p ? <Busy /> : <Tables p={p} />}
      <Ours />
      <ReadMore>
        The scores are explained in <Link to={`${P7}#evaluation-setup`}>Part 7, results, failures and limits</Link>; the distilled
        models in <Link to={`/papers/deepseek-r1/r1-distilled-models-tested#table-5-row-by-row`}>Part 6, distillation</Link>.
      </ReadMore>
    </div>
  )
}

function Votes() {
  const [ans, setAns] = useState<(string | null)[]>(CASES[0].answers)
  const [ties, setTies] = useState<'fraction' | 'first'>('fraction')
  const right = ans.filter((a) => a === GOLD).length
  const p1 = right / ans.length
  const cons = consAtK(ans, GOLD, ties)
  useEffect(() => { window.__r1Demo = { ...(window.__r1Demo ?? {}), votes: { answers: ans, ties, pass1: p1, cons } } }, [ans, ties, p1, cons])
  return (
    <Step n="A" title={<>{T.pass1} and the majority vote</>}>
      <p>
        At a {T.temp} of 0.6 the model gives different answers to the same question. So the paper samples several answers and
        averages: pass@1 is the share of right answers. {T.cons} lets the answers vote instead. Here are 8 answers to one
        question whose gold answer is 12. Click an answer to change it.
      </p>
      <div className="r1-demo-presets" role="group" aria-label="Cases">
        {CASES.map((c) => <button key={c.name} type="button" className={`r1-demo-pill${JSON.stringify(c.answers) === JSON.stringify(ans) ? ' is-on' : ''}`} onClick={() => setAns(c.answers)}>{c.name}</button>)}
      </div>
      <Keys items={[{ cls: 'good', label: 'right (12)' }, { cls: 'bad', label: 'wrong' }, { cls: 'muted', label: 'no final answer' }]} />
      <Fig n={1} caption={<>Eight sampled answers. pass@1 = (1/k) Σ p<sub>i</sub> = {right}/{ans.length} = <b>{fix(p1, 3)}</b>. The vote picks the most common final answer, so cons@8 = <b>{fix(cons, 2)}</b>{ties === 'fraction' ? ' (a tie between t answers gives 1/t credit if 12 is among them)' : ' (on a tie, the answer seen first wins)'}. An answer that never finished does not vote. The paper does not say how it breaks ties.</>}>
        <div className="r1-demo-votes">
          {ans.map((a, i) => (
            <button key={i} type="button" className={`r1-demo-vote ${a === null ? 'is-none' : a === GOLD ? 'is-right' : 'is-wrong'}`}
              onClick={() => setAns((x) => x.map((v, j) => (j === i ? CYCLE[(CYCLE.indexOf(v) + 1) % CYCLE.length] : v)))}
              aria-label={`answer ${i + 1}: ${a ?? 'no answer'}; click to change`}>
              <small>answer {i + 1}</small><b>{a ?? '…'}</b>
            </button>
          ))}
        </div>
        <div className="r1-demo-ctl"><span className="r1-demo-label">Ties</span>
          <Seg small label="Tie rule" value={ties} onChange={setTies} options={[{ v: 'fraction', label: 'share the credit' }, { v: 'first', label: 'first seen wins' }]} />
        </div>
      </Fig>
      <p>
        Look at "right but only 3 of 8": pass@1 is only 0.375, yet the vote is right, because no wrong answer is repeated as
        often. That is why R1-Zero's AIME score jumps from 71.0 (pass@1) to 86.7 (cons@64) in Table 2.
      </p>
    </Step>
  )
}

function PassK() {
  const [n, setN] = useState(16)
  const [c, setC] = useState(4)
  const [k, setK] = useState(4)
  const cc = Math.min(c, n), kk = Math.min(k, n)
  const v = passAtK(n, cc, kk)
  const ks = useMemo(() => Array.from({ length: n }, (_, i) => i + 1), [n])
  useEffect(() => { window.__r1Demo = { ...(window.__r1Demo ?? {}), passk: { n, c: cc, k: kk, v, fn: passAtK } } }, [n, cc, kk, v])
  return (
    <Step n="B" title={<>{T.passk}: at least one right in k tries</>}>
      <p>
        Code benchmarks often ask: if the model may try k times, how often is one try right? With n samples of which c are right,
        count the ways to pick k samples that are all wrong.
      </p>
      <p className="r1-demo-eq">pass@k = 1 − C(n − c, k) / C(n, k)</p>
      <div className="r1-demo-bar">
        <Slider id="r1-n" label="samples n" value={n} min={1} max={64} step={1} onChange={setN} />
        <Slider id="r1-c" label="right c" value={cc} min={0} max={n} step={1} onChange={setC} />
        <Slider id="r1-k" label="tries k" value={kk} min={1} max={n} step={1} onChange={setK} />
      </div>
      <Fig n={2} caption={<>pass@k for n = {n} samples with c = {cc} right, for every k. At k = 1 it is c / n = {fix(cc / n, 3)}, the same as pass@1. At k = {kk}: <b data-testid="r1-passk">{fix(v, 4)}</b>. The vertical line marks your k. More tries help most when c is small but not 0.</>}>
        <LineChart x={ks} series={[{ label: 'pass@k', cls: 'ink', values: ks.map((x) => passAtK(n, cc, x)), fmt: (y) => fix(y, 4) }]} cursor={kk - 1}
          yMin={0} yMax={1} yTicks={[0, 0.25, 0.5, 0.75, 1]} xLabel="k" label="pass@k against k" fmtY={(y) => fix(y, 2)} height={200} />
      </Fig>
    </Step>
  )
}

type TabKey = 'table2' | 'table4' | 'table5' | 'table6'
const NOTES: Record<TabKey, string> = {
  table2: 'R1-Zero, trained by RL alone, against two OpenAI reasoning models. It matches o1-0912 on maths and falls behind on code.',
  table4: 'The final R1 against strong models of its time. It is level with OpenAI-o1-1217 on maths and competition code.',
  table5: 'The six small students, fine-tuned on R1\'s 800k samples with no RL. Even the 1.5B model beats GPT-4o-0513 on the maths rows.',
  table6: 'The same 32B base model two ways: its own long RL, or distillation from R1. Distillation wins on every column.',
}

function Tables({ p }: { p: Paper }) {
  const [tab, setTab] = useState<TabKey>('table5')
  const [b, setB] = useState(0)
  const benches = tab === 'table4' ? p.table4.rows.map((r) => r.bench) : p[tab].bench
  const bi = Math.min(b, benches.length - 1)
  const isRating = /rating/i.test(benches[bi])
  const page = p[tab].page
  const rows: Bar[] = tab === 'table4'
    ? p.table4.models.map((m, i) => ({ label: m, text: m, value: p.table4.rows[bi].v[i], cls: p.table4.ds[i] ? 'ink' : 'muted', note: `Table 4, page ${page}` }))
    : p[tab].rows.map((r) => ({ label: r.model, text: r.model, value: r.v[bi], cls: r.ds ? 'ink' : 'muted', note: `${p[tab].title}, page ${page}` }))
  rows.sort((x, y) => (y.value ?? -1) - (x.value ?? -1))
  useEffect(() => { window.__r1Demo = { ...(window.__r1Demo ?? {}), table: { tab, bench: benches[bi] } } }, [tab, bi, benches])
  return (
    <Step n="C" title="The paper's tables">
      <div className="r1-demo-bar">
        <div className="r1-demo-ctl"><span className="r1-demo-label">Table</span>
          <Seg label="Table" value={tab} onChange={(v) => { setTab(v); setB(0) }} options={[
            { v: 'table2', label: 'R1-Zero (Table 2)' }, { v: 'table4', label: 'R1 (Table 4)' },
            { v: 'table5', label: 'Distilled (Table 5)' }, { v: 'table6', label: 'RL or distill? (Table 6)' }]} />
        </div>
        <div className="r1-demo-ctl"><span className="r1-demo-label">{T.bench}</span>
          <Seg small label="Benchmark" value={bi} onChange={setB} options={benches.map((x, i) => ({ v: i, label: x }))} />
        </div>
      </div>
      <Fig n={3} caption={<>{NOTES[tab]} Shown: {benches[bi]}{isRating ? ' (a rating, not a per cent)' : ', in per cent'}, from {p[tab].title} on page {page}. Blue bars are DeepSeek models, grey bars other models; OpenAI's numbers are the ones the paper reports.</>}>
        <HBars rows={rows} max={isRating ? 2100 : 100} unit={isRating ? '' : '%'} fmt={(v) => (isRating ? String(v) : fix(v, 1))} label={`${p[tab].title}: ${benches[bi]}`} />
      </Fig>
    </Step>
  )
}

function Ours() {
  // results/part6_regrade_stdout.txt: 16 MATH-500 problems (levels 1 to 3) x 4 samples, at most 2,048 new tokens
  const rows: Bar[] = [
    { label: 'Qwen2.5-Math-1.5B (base)', text: 'Qwen2.5-Math-1.5B, base model', value: 32.8, cls: 'muted', note: '21 of 64 answers right' },
    { label: 'R1-Distill-Qwen-1.5B', text: 'R1-Distill-Qwen-1.5B, distilled', value: 48.4, cls: 'ink', note: '31 of 64 answers right; all 31 answers that finished were right' },
  ]
  return (
    <Step n="D" title="Our own Table 5, on a laptop">
      <p>
        Part 6 asked the 1.5B student and its base model 16 easy MATH-500 problems, 4 times each, with at most 2,048 new tokens
        (the paper allows 32,768). An answer cut at the limit counts as wrong.
      </p>
      <Fig n={4} caption={<>pass@1 of our small test. The student is ahead, the direction of Table 5. Every one of its answers that finished was right; 33 of its 64 answers were cut at the limit, so the limit, not the model, decides most of this score. Sixteen problems is a small test: read it as a direction.</>}>
        <HBars rows={rows} max={100} unit="%" label="pass@1 on 16 MATH-500 problems" />
      </Fig>
    </Step>
  )
}
