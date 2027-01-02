/* Tab 5: our Part 8 training run replayed. Every number is a logged value of results/r1_part8_log_{instruct,base}.jsonl,
   a saved group of r1_part8_samples_*.json or the held-out evaluation r1_part8_eval_*.json, exported by export_run.py
   to public/demos/deepseek-r1/run.json. The 10-step means are computed here from the logged steps. */
import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { Fig, Tip, Legend } from '../../components/DemoTip'
import { useData, Busy, Err, Seg, Slider, Transport, LineChart, HBars, AnswerText, RewardChips, Lead, Plain, ReadMore, Step, fix, pct, type Series } from './ui'
import { column, type Runs, type RunData } from './data'
import { P8 } from './links'

const T = {
  step: <Tip tip={<>One step: sample 8 answers to each of 4 questions, score them, and make 2 updates of the model (one per half of the 32 answers).</>}>step</Tip>,
  heldout: <Tip tip={<>200 GSM8K test questions the model never trained on, answered greedily (the most likely token each time) before and after training.</>}>held-out test</Tip>,
  equal: <Tip tip={<>A group where all 8 answers get the same reward. Every advantage is 0, so the group gives no learning signal; only the KL term acts.</>}>equal-reward groups</Tip>,
  instruct: <Tip tip={<>Qwen2.5-0.5B-Instruct: the same 0.5B model, fine-tuned by its makers to follow instructions. It is closer to R1's start than to R1-Zero's.</>}>Instruct model</Tip>,
  base: <Tip tip={<>Qwen2.5-0.5B: the pre-trained model before any instruction tuning, like R1-Zero's start.</>}>base model</Tip>,
  kl: <Tip tip={<>The mean KL of Eq. 2 per token of the step: how far the policy has moved from the frozen starting model.</>}>KL</Tip>,
  clip: <Tip tip={<>The share of tokens whose ratio left [1 − ε, 1 + ε] in the direction of their advantage, so the clip stopped their push.</>}>clipped share</Tip>,
}

const mean10 = (v: number[]) => v.map((_, i) => { const s = v.slice(Math.max(0, i - 9), i + 1); return s.reduce((p, q) => p + q, 0) / s.length })
const win = (v: number[], a: number, b: number) => { const s = v.slice(a - 1, b); return s.reduce((p, q) => p + q, 0) / s.length }

export default function Run() {
  const { data, error } = useData<Runs>('run.json')
  const [which, setWhich] = useState<'instruct' | 'base'>('instruct')
  const [step, setStep] = useState(1)
  const [playing, setPlaying] = useState(false)
  const run: RunData | null = data ? data[which] : null
  const cols = useMemo(() => {
    if (!run) return null
    const c = { step: column(run, 'step'), acc: column(run, 'acc'), fmt: column(run, 'fmt'), length: column(run, 'length'), kl: column(run, 'kl'),
      clipped: column(run, 'clipped'), zero: column(run, 'zero_std_groups'), reward: column(run, 'reward'), seconds: column(run, 'seconds') }
    return { ...c, acc10: mean10(c.acc), fmt10: mean10(c.fmt), len10: mean10(c.length) }
  }, [run])
  useEffect(() => { if (run) setStep((s) => Math.min(s, run.log.length)) }, [run])
  const last = run ? run.log.length : 1
  // Play moves one training step every 120 ms and stops at the end of the log.
  useEffect(() => {
    if (!playing) return
    if (step >= last) { setPlaying(false); return }
    const t = setTimeout(() => setStep((s) => Math.min(last, s + 1)), 120)
    return () => clearTimeout(t)
  }, [playing, step, last])
  useEffect(() => { window.__r1Demo = { ...(window.__r1Demo ?? {}), run: { which, step, playing } } }, [which, step, playing])
  if (error) return <Err msg={error} />
  if (!data || !run || !cols) return <Busy />
  const N = run.log.length
  const i = Math.min(step, N) - 1
  const saved = run.samples.filter((s) => s.step <= step).pop() ?? run.samples[0]
  const savedSteps = run.samples.map((s) => s.step)
  const accS: Series[] = [
    { label: 'accuracy, this step', cls: 'acc', values: cols.acc, thin: true },
    { label: 'accuracy, mean of 10 steps', cls: 'acc', values: cols.acc10 },
    { label: 'format, this step', cls: 'fmt', values: cols.fmt, thin: true },
    { label: 'format, mean of 10 steps', cls: 'fmt', values: cols.fmt10 },
  ]
  const isI = which === 'instruct'
  const maxLen = Math.max(...cols.length)
  return (
    <div className="r1-demo-run">
      <Plain tryIt={<>press Play, then switch Run to <b>Base</b>. That model learns to write in the right shape and gets worse at the maths: it found a shortcut to the score.</>}>
        One round of practice changes the model very little, so training repeats it many times. This is our own small
        run on a laptop, with {data.instruct.log.length} steps; each step is a round like the one in the first tab, with 4 questions.
        Watch two lines. Purple: how often the answer has the required shape. Blue: how often the final number is right.
        The shape is learned within a few steps. Right answers come slowly and with a lot of noise.
      </Plain>
      <Lead>
        We ran this exact loop on a laptop: our own GRPO, the two rules, 4 questions and 8 answers per {T.step}. Press Play or
        drag the slider to move through the log of the real run, and read the answers the model wrote along the way.
      </Lead>
      <div className="r1-demo-bar is-sticky" data-testid="r1-run-bar">
        <div className="r1-demo-ctl"><span className="r1-demo-label">Run</span>
          <Seg small label="Run" value={which} onChange={(v) => { setPlaying(false); setWhich(v) }} options={[
            { v: 'instruct', label: `Instruct, ${data.instruct.log.length} steps` }, { v: 'base', label: `Base, ${data.base.log.length} steps` }]} />
        </div>
        <Transport what="step" playing={playing} atStart={step <= 1} atEnd={step >= N}
          onPlay={() => { if (!playing && step >= N) setStep(1); setPlaying(!playing) }}
          onPrev={() => { setPlaying(false); setStep(Math.max(1, step - 1)) }} onNext={() => { setPlaying(false); setStep(Math.min(N, step + 1)) }} />
        <Slider id="r1-step" label="Training step" value={step} min={1} max={N} step={1} onChange={(v) => { setPlaying(false); setStep(v) }} fmt={(v) => `${v} of ${N}`} />
        <div className="r1-demo-stats" aria-live="off" data-testid="r1-stepstats">
          <span><i className="r1-demo-key s-acc" />accuracy <b>{fix(cols.acc[i], 3)}</b></span>
          <span><i className="r1-demo-key s-fmt" />format <b>{fix(cols.fmt[i], 3)}</b></span>
          <span><i className="r1-demo-key s-len" />length <b>{fix(cols.length[i], 1)}</b></span>
          <span><i className="r1-demo-key s-kl" />KL <b>{fix(cols.kl[i], 4)}</b></span>
          <span><i className="r1-demo-key s-clip" />clipped <b>{pct(cols.clipped[i], 2)}</b></span>
        </div>
      </div>
      <p className="r1-demo-note">
        {isI ? <>The {T.instruct} trained for {run.cfg.minutes} minutes.</> : <>The {T.base} trained for {run.cfg.minutes} minutes.</>} Settings for both: {run.cfg.questions} questions
        × G = {run.cfg.G}, at most {run.cfg.max_new_tokens} new tokens, learning rate {run.cfg.lr}, ε {run.cfg.eps}, β {run.cfg.beta}, on an Apple laptop (mps).
        At step {cols.step[i]}: total reward {fix(cols.reward[i], 3)}, {T.equal} {pct(cols.zero[i], 0)}, {Math.round(cols.seconds[i])} s since the start.
      </p>

      <Step n="A" title="The two rewards, step by step">
        <Legend items={[{ c: 1, label: 'accuracy reward' }, { c: 5, label: 'format reward' }]} />
        <Fig n={1} caption={isI
          ? <>Mean rewards of the 32 answers of each step; thin lines are single steps, thick lines the mean of the last 10. The format is learned first: its 10-step mean is {fix(win(cols.fmt, 1, 10), 3)} in steps 1 to 10 and {fix(win(cols.fmt, 11, 20), 3)} in steps 11 to 20. Accuracy rises slowly and noisily, from {fix(win(cols.acc, 1, 10), 3)} to {fix(win(cols.acc, 111, 120), 3)} in steps 111 to 120. The ticks under the axis mark the steps with saved answers. Click the chart to jump to a step.</>
          : <>The base model learns the shape and nothing else: the format reward goes from {fix(win(cols.fmt, 1, 10), 3)} in steps 1 to 10 to {fix(win(cols.fmt, 31, 35), 3)} in steps 31 to 35, while accuracy stays between {fix(Math.min(win(cols.acc, 1, 10), win(cols.acc, 11, 20), win(cols.acc, 21, 30), win(cols.acc, 31, 35)), 3)} and {fix(Math.max(win(cols.acc, 1, 10), win(cols.acc, 11, 20), win(cols.acc, 21, 30), win(cols.acc, 31, 35)), 3)}. Click the chart to jump to a step.</>}>
          <LineChart x={cols.step} series={accS} yMin={0} yMax={1} yTicks={[0, 0.25, 0.5, 0.75, 1]} cursor={i} onPick={(k) => setStep(k + 1)}
            xLabel="step" label="Accuracy and format reward per step" marks={savedSteps} fmtY={(v) => fix(v, 2)} height={240} />
        </Fig>
      </Step>

      <Step n="B" title="Answer length, KL and the clip">
        <Legend items={[{ c: 6, label: 'answer length' }, { c: 2, label: 'KL per token' }, { c: 4, label: 'clipped share' }]} />
        <div className="r1-demo-two">
          <Fig n={2} caption={isI
            ? <>Mean answer length in tokens. It dips to about {Math.round(win(cols.length, 11, 20))} in steps 11 to 20, then grows back to about {Math.round(win(cols.length, 81, 120))} (steps 81 to 120). Answers are cut at {run.cfg.max_new_tokens} tokens.</>
            : <>Mean answer length in tokens: {fix(cols.length[0], 1)} at step 1 and {fix(win(cols.length, 31, 35), 1)} in steps 31 to 35. A short, well-formed answer is the cheapest way to earn the format point.</>}>
            <LineChart x={cols.step} series={[{ label: 'length, this step', cls: 'len', values: cols.length, thin: true, fmt: (v) => fix(v, 1) },
              { label: 'length, mean of 10 steps', cls: 'len', values: cols.len10, fmt: (v) => fix(v, 1) }]}
              yMin={0} yMax={Math.ceil(maxLen / 50) * 50} yTicks={[0, 100, 200, 300].filter((t) => t <= Math.ceil(maxLen / 50) * 50)}
              cursor={i} onPick={(k) => setStep(k + 1)} xLabel="step" label="Mean answer length per step" fmtY={(v) => String(Math.round(v))} height={200} />
          </Fig>
          <Fig n={3} caption={<>The {T.kl} to the starting model (log scale) and the {T.clip}. Most steps stay low on both. The largest KL of one step is {fix(Math.max(...cols.kl), 3)}, at step {cols.step[cols.kl.indexOf(Math.max(...cols.kl))]}. Part 8 did not find the cause of such a spike.</>}>
            <LineChart x={cols.step} series={[{ label: 'KL', cls: 'kl', values: cols.kl, fmt: (v) => fix(v, 4) }, { label: 'clipped share', cls: 'clip', values: cols.clipped, fmt: (v) => pct(v, 2) }]}
              yMin={0.0001} yMax={30} logY yTicks={[0.001, 0.01, 0.1, 1, 10]} cursor={i} onPick={(k) => setStep(k + 1)} xLabel="step"
              label="KL and clipped share per step, log scale" fmtY={(v) => (v >= 1 ? String(v) : String(v))} height={200} />
          </Fig>
        </div>
      </Step>

      <Step n="C" title={<>The answers at step {saved.step}</>}>
        <p>
          The run saved the 8 answers to its first question at a few steps. This is the last saved group at or before
          step {step}. {saved.answers.every((a) => a.acc + a.fmt === saved.answers[0].acc + saved.answers[0].fmt)
            ? <b>All 8 rewards are equal here, so this group gave no learning signal. </b> : null}Use the buttons to jump to another saved group.
        </p>
        <div className="r1-demo-presets" role="group" aria-label="Steps with saved answers">
          {savedSteps.map((v) => (
            <button key={v} type="button" className={`r1-demo-pill${saved.step === v ? ' is-on' : ''}`} onClick={() => { setPlaying(false); setStep(v) }}>step {v}</button>
          ))}
        </div>
        <p className="r1-demo-question"><b>Question:</b> {saved.question} <span className="r1-demo-gold">Gold answer: <code>{saved.gold}</code></span></p>
        <div className="r1-demo-group">
          {saved.answers.map((a, k) => (
            <details key={`${which}-${saved.step}-${k}`} className="r1-demo-gans">
              <summary><span>answer {k + 1}</span><RewardChips acc={a.acc} fmt={a.fmt} small /><span className="r1-demo-snipline">{a.text.replace(/<\/?(think|answer)>/g, ' ').trim().slice(0, 90)}…</span></summary>
              <AnswerText text={a.text} />
            </details>
          ))}
        </div>
      </Step>

      <Step n="D" title="The held-out test, before and after">
        <Fig n={4} caption={isI
          ? <>The {T.heldout}: accuracy went from {pct(run.before.acc)} to {pct(run.after.acc)} ({Math.round(run.before.acc * run.before.n)} right answers before, {Math.round(run.after.acc * run.after.n)} after), and format from {pct(run.before.fmt)} to {pct(run.after.fmt)}. One run with one seed: read it as a direction, not a precise size.</>
          : <>The {T.heldout} confirms it on new questions: format went from {pct(run.before.fmt)} to {pct(run.after.fmt)}, but accuracy fell from {pct(run.before.acc)} to {pct(run.after.acc)}, and the mean answer shrank from {fix(run.before.length, 1)} to {fix(run.after.length, 1)} tokens.</>}>
          <HBars max={100} unit="%" label="Held-out accuracy and format before and after training" rows={[
            { label: 'accuracy, before', text: 'Accuracy before training', value: 100 * run.before.acc, cls: 'acc', note: `${run.before.n} questions, greedy` },
            { label: 'accuracy, after', text: 'Accuracy after training', value: 100 * run.after.acc, cls: 'acc', note: `${run.after.n} questions, greedy` },
            { label: 'format, before', text: 'Format before training', value: 100 * run.before.fmt, cls: 'fmt', note: `mean length ${fix(run.before.length, 1)} tokens` },
            { label: 'format, after', text: 'Format after training', value: 100 * run.after.fmt, cls: 'fmt', note: `mean length ${fix(run.after.length, 1)} tokens` },
          ]} />
        </Fig>
        <div className="r1-demo-group">
          {run.heldout.map((h, k) => (
            <details key={`${which}-h${k}`} className="r1-demo-gans">
              <summary><span>held-out question {k + 1}</span><span className="r1-demo-snipline">gold {h.gold}: before <RewardChips acc={h.before.acc} fmt={h.before.fmt} small /> after <RewardChips acc={h.after.acc} fmt={h.after.fmt} small /></span></summary>
              <p className="r1-demo-question"><b>Question:</b> {h.question}</p>
              <p className="r1-demo-label">Before training ({h.before.length} tokens)</p>
              <AnswerText text={h.before.text} />
              <p className="r1-demo-label">After training ({h.after.length} tokens)</p>
              <AnswerText text={h.after.text} />
            </details>
          ))}
        </div>
      </Step>
      <ReadMore>
        The two runs are read in detail in <Link to={`/papers/deepseek-r1/r1-the-laptop-run#the-run-first-try-the-base-model`}>Part 8, GRPO from scratch on a pretrained model</Link>.
      </ReadMore>
    </div>
  )
}
