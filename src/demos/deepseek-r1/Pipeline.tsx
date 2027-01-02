/* Tab 2: the pipeline of §2 as a clickable diagram. Each box opens what goes in, what comes out, the paper's numbers
   and what this series ran for that stage. Paper numbers: public/demos/deepseek-r1/paper.json (tables) and the
   phrases export_paper.py checks on their page of paper_v1.txt. Our numbers: the saved results named in comments. */
import { useEffect, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { Fig, Tip } from '../../components/DemoTip'
import { useData, Busy, Err, HBars, Lead, Plain, ReadMore, Transport, fix, type Bar } from './ui'
import type { Paper } from './data'
import { P2, P3, P4, P5, P6, P8 } from './links'

type Kind = 'model' | 'rl' | 'sft' | 'data'
type Node = { id: string; kind: Kind; title: string; sub: string }
type Detail = { title: ReactNode; inn: ReactNode; out: ReactNode; paper: ReactNode; ours: ReactNode }

const T = {
  base: <Tip tip={<>A model trained only to continue text from the internet. It was never taught to follow instructions or to answer in a fixed shape.</>}>base model</Tip>,
  rl: <Tip tip={<><b>Reinforcement learning.</b> The model writes answers, a reward scores them, and training makes high-scoring answers more likely. No one shows it a correct answer.</>}>reinforcement learning</Tip>,
  grpo: <Tip tip={<><b>Group Relative Policy Optimization.</b> The RL method of the paper: score a group of answers to one question and compare each answer with its own group. Tab 4 works one step.</>}>GRPO</Tip>,
  rules: <Tip tip={<>Two checks written in code: is the final answer right (accuracy reward), and is the thinking inside the right tags (format reward). Tab 3 runs them.</>}>rule-based rewards</Tip>,
  sft: <Tip tip={<><b>Supervised fine-tuning.</b> Training on example answers: the model learns to copy them, token by token.</>}>fine-tuning (SFT)</Tip>,
  cot: <Tip tip={<><b>Chain of thought.</b> The steps of reasoning the model writes before its final answer.</>}>chains of thought</Tip>,
  cold: <Tip tip={<><b>Cold start.</b> A short fine-tuning on a few thousand good, readable long answers before RL, so RL does not start from a model that writes badly.</>}>cold start</Tip>,
  lang: <Tip tip={<>The share of words in the thinking that are in the language of the question. It is added to the accuracy reward, so mixed-language thinking scores less.</>}>language consistency reward</Tip>,
  reject: <Tip tip={<><b>Rejection sampling.</b> Sample many answers to each question and keep only the good ones (here: the correct, readable ones). The kept answers become training data.</>}>rejection sampling</Tip>,
  rm: <Tip tip={<>A neural network trained on human preferences that gives a score to an answer. Used where no rule can check the answer, as in writing.</>}>reward models</Tip>,
  distill: <Tip tip={<><b>Distillation.</b> Train a small model on the answers of a big one. Here it is plain fine-tuning on R1's 800k samples, with no RL.</>}>distillation</Tip>,
  pass1: <Tip tip={<><b>pass@1.</b> The share of right answers, averaged over several sampled answers per question (the paper samples at temperature 0.6). Tab 7 computes it.</>}>pass@1</Tip>,
  cons: <Tip tip={<><b>cons@64.</b> Sample 64 answers per question and take the most common final answer (a majority vote). The question counts as right if that answer is right.</>}>cons@64</Tip>,
  aime: <Tip tip={<>AIME 2024: 30 hard competition maths problems, each with a whole-number answer.</>}>AIME 2024</Tip>,
}

const LANES: { title: ReactNode; sec: string; nodes: Node[] }[] = [
  { title: 'DeepSeek-R1-Zero: RL only', sec: '§2.2', nodes: [
    { id: 'v3', kind: 'model', title: 'DeepSeek-V3-Base', sub: 'the pre-trained model' },
    { id: 'zero-rl', kind: 'rl', title: 'RL with GRPO', sub: 'two rules, no examples' },
    { id: 'zero', kind: 'model', title: 'DeepSeek-R1-Zero', sub: 'reasons, hard to read' },
  ] },
  { title: 'DeepSeek-R1: four stages', sec: '§2.3', nodes: [
    { id: 'v3b', kind: 'model', title: 'DeepSeek-V3-Base', sub: 'the same start' },
    { id: 's1', kind: 'sft', title: '1. Cold start', sub: 'thousands of long answers' },
    { id: 's2', kind: 'rl', title: '2. Reasoning RL', sub: 'plus a language reward' },
    { id: 's3', kind: 'sft', title: '3. Rejection sampling + SFT', sub: 'about 800k samples' },
    { id: 's4', kind: 'rl', title: '4. RL for all scenarios', sub: 'rules + reward models' },
    { id: 'r1', kind: 'model', title: 'DeepSeek-R1', sub: 'the released model' },
  ] },
  { title: 'Distillation: small models', sec: '§2.4', nodes: [
    { id: 'data', kind: 'data', title: 'The 800k samples', sub: 'from stage 3' },
    { id: 'dist', kind: 'sft', title: 'SFT only', sub: 'no RL stage' },
    { id: 'small', kind: 'model', title: 'Six small models', sub: '1.5B to 70B' },
  ] },
]

function details(p: Paper): Record<string, Detail> {
  const t2 = (m: string, i: number) => p.table2.rows.find((r) => r.model === m)!.v[i]!
  const t4 = (bench: string, m: string) => p.table4.rows.find((r) => r.bench === bench)!.v[p.table4.models.indexOf(m)]!
  const t5 = (m: string, i: number) => p.table5.rows.find((r) => r.model === m)!.v[i]!
  const t6 = (m: string, i: number) => p.table6.rows.find((r) => r.model.startsWith(m))!.v[i]!
  return {
    v3: { title: 'DeepSeek-V3-Base', inn: <>Text from the internet (pre-training).</>,
      out: <>A {T.base} that continues text. It knows a lot of maths, but it was never asked to reason in a fixed shape.</>,
      paper: <>A mixture-of-experts model with 671B parameters, of which 37B work on each token (Table 4, page 13).</>,
      ours: <>On a laptop we used Qwen2.5-0.5B, a base model of 0.5B parameters. <Link to={`/papers/deepseek-r1/r1-reward-hacking-and-the-template#training-template`}>Part 3</Link> shows what a raw base model does with the template.</> },
    'zero-rl': { title: <>RL with {T.grpo} and {T.rules}</>,
      inn: <>The base model, questions with a known answer (maths, code), and the one-paragraph template of Table 1. No example answers.</>,
      out: <>DeepSeek-R1-Zero. It learned to think longer and to check its own steps.</>,
      paper: <>On {T.aime}, {T.pass1} went "from an initial 15.6% to an impressive 71.0%" (page 6). With a vote of 64 answers ({T.cons}) it reached 86.7% (page 7). The thinking "ranges from generating hundreds to thousands of reasoning tokens" (page 8).</>,
      ours: <>Our own GRPO in Python, <Link to={P8}>Part 8</Link>, trained a 0.5B model on a laptop for 80 minutes. Tabs 3, 4 and 5 use that run.</> },
    zero: { title: 'DeepSeek-R1-Zero', inn: <>The base model after RL alone.</>,
      out: <>Strong reasoning, but "poor readability, and language mixing" (page 9): it mixes languages and writes no summary for people.</>,
      paper: <>Table 2 (page 7): AIME 2024 pass@1 {fix(t2('DeepSeek-R1-Zero', 0), 1)}, MATH-500 {fix(t2('DeepSeek-R1-Zero', 2), 1)}, GPQA Diamond {fix(t2('DeepSeek-R1-Zero', 3), 1)}, Codeforces rating {t2('DeepSeek-R1-Zero', 5)}. OpenAI-o1-0912 has AIME {fix(t2('OpenAI-o1-0912', 0), 1)}.</>,
      ours: <><Link to={P4}>Part 4</Link> reads Table 2, Figures 2 and 3 and the "aha moment". Tab 6 shows long answers of a real reasoning model.</> },
    v3b: { title: 'DeepSeek-V3-Base, again', inn: <>The same pre-trained model as R1-Zero.</>,
      out: <>The start of the second pipeline. R1 does not start from R1-Zero.</>,
      paper: <>"We collect thousands of cold-start data to fine-tune the DeepSeek-V3-Base as the starting point for RL" (page 9).</>,
      ours: <><Link to={`${P5}#two-questions-after-r1-zero`}>Part 5</Link> explains why the authors started again.</> },
    s1: { title: <>Stage 1: {T.cold}</>, inn: <>V3-Base and thousands of long {T.cot}: written with few-shot prompts, R1-Zero answers in a readable form, and answers cleaned up by people.</>,
      out: <>A model that writes long, readable reasoning with a summary at the end. It becomes the starting point of RL.</>,
      paper: <>The format is |special_token|&lt;reasoning_process&gt;|special_token|&lt;summary&gt; (page 10). The paper gives no exact count: "thousands".</>,
      ours: <><Link to={`${P5}#stage-1-cold-start`}>Part 5</Link> looks at the readable format and at the chat template of the released model.</> },
    s2: { title: 'Stage 2: reasoning-oriented RL', inn: <>The cold-start model, the same RL as R1-Zero, and a {T.lang}.</>,
      out: <>A strong reasoning model whose thinking stays in one language.</>,
      paper: <>The language reward is "calculated as the proportion of target language words in the CoT" and is added to the accuracy reward (page 10). It costs a little accuracy; people find the text easier to read.</>,
      ours: <>{/* results/r1_part5_lang_stdout.txt, case B */}Our language reward on an English question whose thinking drifts into Chinese: 6 of 11 words are English, so the reward is 0.545 (<Link to={`/papers/deepseek-r1/r1-reasoning-rl-and-rejection-sampling#the-language-consistency-reward`}>Part 5</Link>).</> },
    s3: { title: <>Stage 3: {T.reject} and SFT</>, inn: <>The stage-2 model writes many answers to each prompt. Only the right ones are kept, without mixed languages, long paragraphs or code blocks. Writing, questions and translation data are added.</>,
      out: <>About 800k training samples. Then V3-Base (not the stage-2 model) is fine-tuned on them for two epochs.</>,
      paper: <>"About 600k reasoning related training samples" (page 10) and "approximately 200k training samples that are unrelated to reasoning" (page 11): about 800k in all.</>,
      ours: <>{/* results/r1_part5_reject_stdout.txt, the funnel */}Our run with the 1.5B distilled model: 80 answers sampled, 42 finished, 41 right, 39 kept after the filters (<Link to={`/papers/deepseek-r1/r1-reasoning-rl-and-rejection-sampling#our-rejection-sampling-run`}>Part 5</Link>).</> },
    s4: { title: 'Stage 4: RL for all scenarios', inn: <>The stage-3 model, the rule-based rewards for maths, code and logic, and {T.rm} for everything else.</>,
      out: <>DeepSeek-R1: it reasons, and it is helpful and harmless.</>,
      paper: <>"For helpfulness, we focus exclusively on the final summary"; "for harmlessness, we evaluate the entire response of the model" (page 11).</>,
      ours: <><Link to={`/papers/deepseek-r1/r1-data-mix-and-the-last-rl-stage#stage-4-rl-for-all-scenarios`}>Part 5</Link> explains what a preference reward model is.</> },
    r1: { title: 'DeepSeek-R1', inn: <>V3-Base after the four stages.</>, out: <>The released model, the same size as V3 (671B parameters, 37B active).</>,
      paper: <>Table 4 (page 13): AIME 2024 pass@1 {fix(t4('AIME 2024 pass@1', 'DeepSeek-R1'), 1)} against {fix(t4('AIME 2024 pass@1', 'OpenAI-o1-1217'), 1)} for OpenAI-o1-1217; MATH-500 {fix(t4('MATH-500 pass@1', 'DeepSeek-R1'), 1)}; Codeforces percentile {fix(t4('Codeforces percentile', 'DeepSeek-R1'), 1)}.</>,
      ours: <>Tab 7 lets you switch between the paper's tables.</> },
    data: { title: 'The 800k samples', inn: <>The data of stage 3: R1's own answers (600k) and the other tasks (200k).</>,
      out: <>The training data for the small models. This is how R1's reasoning is copied.</>,
      paper: <>The small models are fine-tuned "using the 800k samples curated with DeepSeek-R1, as detailed in §2.3.3" (page 11).</>,
      ours: <><Link to={`${P6}#the-data-800k-samples`}>Part 6</Link> looks at what such a sample looks like.</> },
    dist: { title: <>{T.distill}: SFT only</>, inn: <>Six open models and the 800k samples.</>,
      out: <>Small models that think in R1's style: long thinking, then a summary.</>,
      paper: <>"We apply only SFT and do not include an RL stage" (page 11). On the same 32B base, RL for over 10K steps reached AIME {fix(t6('R1-Zero', 0), 1)}; distillation reached {fix(t6('R1-Distill', 0), 1)} (Table 6, page 15).</>,
      ours: <>{/* results/part6_regrade_stdout.txt */}On 16 MATH-500 problems with 4 answers each, the 1.5B student scored pass@1 0.484 and its base model 0.328 (<Link to={`/papers/deepseek-r1/r1-distilled-models-tested#our-table-5-on-a-laptop`}>Part 6</Link>).</> },
    small: { title: 'Six distilled models', inn: <>Qwen2.5-Math-1.5B, Qwen2.5-Math-7B, Qwen2.5-14B, Qwen2.5-32B, Llama-3.1-8B and Llama-3.3-70B-Instruct (page 11).</>,
      out: <>DeepSeek-R1-Distill models, released with open weights.</>,
      paper: <>Table 5 (page 14): AIME 2024 pass@1 from {fix(t5('R1-Distill-Qwen-1.5B', 0), 1)} (1.5B) to {fix(t5('R1-Distill-Qwen-32B', 0), 1)} (Qwen 32B). OpenAI-o1-mini has {fix(t5('OpenAI-o1-mini', 0), 1)}.</>,
      ours: <>The 1.5B model runs on a laptop; Tab 6 shows its real answers.</> },
  }
}

const ORDER = LANES.flatMap((l) => l.nodes.map((n) => n.id))
const KIND: Record<Kind, string> = { model: 'a model', rl: 'an RL step', sft: 'a fine-tuning step', data: 'a data set' }

export default function Pipeline() {
  const { data: p, error } = useData<Paper>('paper.json')
  const [sel, setSel] = useState('zero-rl')
  const [playing, setPlaying] = useState(false)
  const at = ORDER.indexOf(sel)
  // Play walks the boxes in order, one every 2.6 s, and stops at the last one.
  useEffect(() => {
    if (!playing) return
    if (at >= ORDER.length - 1) { setPlaying(false); return }
    const t = setTimeout(() => setSel(ORDER[at + 1]), 2600)
    return () => clearTimeout(t)
  }, [playing, at])
  useEffect(() => { window.__r1Demo = { ...(window.__r1Demo ?? {}), pipeline: { sel, playing } } }, [sel, playing])
  if (error) return <Err msg={error} />
  if (!p) return <Busy />
  const D = details(p)
  const d = D[sel]
  const node = LANES.flatMap((l) => l.nodes).find((n) => n.id === sel)!
  const pick = (id: string) => { setPlaying(false); setSel(id) }
  return (
    <div className="r1-demo-pipeline">
      <Plain tryIt={<>press Play and read only the "Comes out" line of each box. That line alone tells the story.</>}>
        Read this page like a recipe card. DeepSeek did not make R1 in one go. First they tried practice alone (the top
        row) and got a model that reasons well but writes messy text. So they started again and took turns between two
        things: showing the model good example answers, and letting it practise for a score (the middle row). Last, the
        big model wrote a large set of answers, and small models were trained to copy them (the bottom row).
      </Plain>
      <Lead>
        R1 is not one training run but a chain of them. Click any box, or press Play to walk the chain, and see what goes
        in, what comes out, and the paper's numbers for that stage.
      </Lead>
      <div className="r1-demo-bar is-sticky">
        <Transport what="stage" playing={playing} atStart={at === 0} atEnd={at === ORDER.length - 1}
          onPlay={() => { if (!playing && at === ORDER.length - 1) setSel(ORDER[0]); setPlaying(!playing) }}
          onPrev={() => pick(ORDER[at - 1])} onNext={() => pick(ORDER[at + 1])} />
        <span className="r1-demo-count" aria-live="polite">Box {at + 1} of {ORDER.length}: <b>{node.title}</b></span>
        <ul className="r1-demo-kinds" aria-label="Kinds of box">
          <li><i className="k-model" />a model</li>
          <li><i className="k-rl" />a {T.rl} step</li>
          <li><i className="k-sft" />a {T.sft} step</li>
          <li><i className="k-data" />a data set</li>
        </ul>
      </div>
      <Fig n={1} caption={<>The training pipeline of §2. The top row is R1-Zero: a base model and RL, nothing else. The middle row adds a short fine-tuning before RL and a second round of data and RL. The bottom row copies R1 into small models with fine-tuning alone. Selected: <b>{node.title}</b>.</>}>
        <div className="r1-demo-lanes">
          {LANES.map((lane, li) => (
            <div key={li} className="r1-demo-lane">
              <div className="r1-demo-lanehead"><b>{lane.title}</b> <span>{lane.sec}</span></div>
              <ol>
                {lane.nodes.map((n, i) => (
                  <li key={n.id}>
                    {i > 0 && <span className={`r1-demo-arrow${lane.nodes.some((x) => x.id === sel) && ORDER.indexOf(n.id) <= at ? ' is-done' : ''}`} aria-hidden="true" />}
                    <button type="button" className={`r1-demo-node k-${n.kind}${sel === n.id ? ' is-sel' : ''}`} aria-pressed={sel === n.id}
                      onClick={() => pick(n.id)}>
                      <b>{n.title}</b><small>{n.sub}</small>
                    </button>
                  </li>
                ))}
              </ol>
            </div>
          ))}
        </div>
      </Fig>
      <div className={`r1-demo-detail k-${node.kind}`} aria-live="polite" key={sel}>
        <div className="r1-demo-detailhead"><span className="r1-demo-kindtag">{KIND[node.kind]}</span><h4>{d.title}</h4></div>
        <dl>
          <div className="is-in"><dt>Goes in</dt><dd>{d.inn}</dd></div>
          <div className="is-out"><dt>Comes out</dt><dd>{d.out}</dd></div>
          <div><dt>The paper's numbers</dt><dd>{d.paper}</dd></div>
          <div><dt>In this series</dt><dd>{d.ours}</dd></div>
        </dl>
      </div>
      <AimeChain p={p} sel={sel} onPick={pick} />
      <ReadMore>
        The stages are explained in <Link to={P5}>Part 5, the R1 pipeline</Link>. R1-Zero's RL is <Link to={P2}>Part 2</Link> (GRPO)
        and <Link to={P3}>Part 3</Link> (the rewards); distillation is <Link to={P6}>Part 6</Link>.
      </ReadMore>
    </div>
  )
}

function AimeChain({ p, sel, onPick }: { p: Paper; sel: string; onPick: (id: string) => void }) {
  const t4 = (m: string) => p.table4.rows[0].v[p.table4.models.indexOf(m)]
  const row = (t: { rows: { model: string; v: (number | null)[] }[] }, m: string, i = 0) => t.rows.find((r) => r.model.startsWith(m))!.v[i]
  const rows: Bar[] = [
    // 15.6: page 6, "jumping from an initial 15.6%" (checked by export_paper.py)
    { label: 'R1-Zero at the start of RL', id: 'zero-rl', text: 'R1-Zero at the start of RL', value: 15.6, cls: 'ink', note: 'page 6 of the paper' },
    { label: 'R1-Zero after RL', id: 'zero', text: 'R1-Zero after RL', value: row(p.table2, 'DeepSeek-R1-Zero'), cls: 'ink', note: 'Table 2, page 7' },
    { label: 'R1-Zero, vote of 64 (cons@64)', id: 'zero', text: 'R1-Zero, majority vote of 64', value: row(p.table2, 'DeepSeek-R1-Zero', 1), cls: 'ink', note: 'Table 2, a vote, not pass@1' },
    { label: 'DeepSeek-R1', id: 'r1', text: 'DeepSeek-R1', value: t4('DeepSeek-R1'), cls: 'ink', note: 'Table 4, page 13' },
    { label: 'OpenAI-o1-1217', text: 'OpenAI-o1-1217', value: t4('OpenAI-o1-1217'), cls: 'muted', note: 'Table 4, as the paper reports it' },
    { label: 'R1-Distill-Qwen-32B', id: 'dist', text: 'R1-Distill-Qwen-32B', value: row(p.table5, 'R1-Distill-Qwen-32B'), cls: 'ink', note: 'Table 5, page 14: fine-tuned on the 800k samples' },
    { label: 'RL on Qwen-32B-Base', id: 'dist', text: 'R1-Zero-Qwen-32B (RL only)', value: row(p.table6, 'R1-Zero-Qwen-32B'), cls: 'ink', note: 'Table 6, page 15: over 10K RL steps on the same base' },
    { label: 'R1-Distill-Qwen-1.5B', id: 'small', text: 'R1-Distill-Qwen-1.5B', value: row(p.table5, 'R1-Distill-Qwen-1.5B'), cls: 'ink', note: 'Table 5, page 14' },
  ]
  return (
    <Fig n={2} caption={<>{T.aime} along the pipeline, in per cent. Look at the two 32B rows: the same base model scores {fix(rows[5].value!, 1)} when it copies R1, and only {fix(rows[6].value!, 1)} after its own long RL. The third bar is a vote of 64 answers, so it is higher than pass@1. Grey is a model from another lab. The bars of the selected box are outlined; click a bar to select its box.</>}>
      <HBars rows={rows} max={100} unit="%" label="AIME 2024 scores along the pipeline" pick={sel} onPick={onPick} />
    </Fig>
  )
}
