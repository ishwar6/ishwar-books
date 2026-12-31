/* Tab 3: the template of Table 1 and the two rule-based rewards of §2.2.2, live. The rules are our Python package
   (minir1/template.py and rewards.py) ported to r1Math.ts; check_browser.mjs compares them with Python on 155 cases.
   The real answers come from public/demos/deepseek-r1/rewards.json (export_run.py, from the Part 8 samples). */
import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { Fig, Tip } from '../../components/DemoTip'
import { useData, Busy, Err, AnswerText, Lead, Plain, ReadMore, Step } from './ui'
import type { Preset } from './data'
import { TEMPLATE, PREFILL, makePrompt, extractAnswer, toNumber, fractionFromString, qEq, qStr, formatCheck, pyStrip, type Trace } from './r1Math'
import { P3, P8 } from './links'

// The hand-made cases of ../r1_part8_check.py (section c): one answer each, inside well-formed tags.
const HAND: { label: string; text: string; gold: string }[] = [
  { label: '$1,250.00', text: '<think> 1000 + 250 = 1250 </think> <answer> $1,250.00 </answer>', gold: '1250' },
  { label: '3 + 4 = 7', text: '<think> add them </think> <answer> 3 + 4 = 7 </answer>', gold: '7' },
  { label: '10 - 2', text: '<think> take 2 away </think> <answer> 10 - 2 </answer>', gold: '8' },
  { label: '\\boxed{36/2}', text: '<think> half of 36 </think> <answer> \\boxed{36/2} </answer>', gold: '18' },
  { label: 'two think blocks', text: '<think> a </think><think> b </think><answer> 5 </answer>', gold: '5' },
  { label: 'text after', text: '<think> a </think><answer> 5 </answer> more', gold: '5' },
  { label: 'empty blocks', text: '<think> </think><answer> </answer>', gold: '5' },
]

const T = {
  template: <Tip tip={<>The fixed text around every question. R1-Zero's template (Table 1) asks for the thinking and the answer in two pairs of tags, and nothing more.</>}>template</Tip>,
  prefill: <Tip tip={<>We end the prompt with the opening tag, so the model starts inside the think block. The paper does not do this; a 0.5B model needs it (Part 8).</>}>prefill</Tip>,
  completion: <Tip tip={<>The text the model writes after the prompt. The rules read only this text.</>}>completion</Tip>,
  gold: <Tip tip={<>The known right answer of the question (GSM8K gives one number per question).</>}>gold answer</Tip>,
  acc: <Tip tip={<><b>Accuracy reward.</b> 1 if the number inside the last answer tags equals the gold answer, else 0.</>}>accuracy reward</Tip>,
  fmt: <Tip tip={<><b>Format reward.</b> 1 if the completion is exactly a think block and then an answer block, with nothing else, else 0.</>}>format reward</Tip>,
  total: <Tip tip={<>Version 1 of the paper names the two rules but not how they combine. The later version adds them with the same weight, so one answer earns 0, 1 or 2.</>}>total reward</Tip>,
  fraction: <Tip tip={<>An exact ratio of two whole numbers, as Python's Fraction: 1/2 and 0.5 are the same number, with no rounding.</>}>exact fraction</Tip>,
  hack: <Tip tip={<><b>Reward hacking.</b> When a model finds a way to earn the reward without doing the task the reward was meant to measure.</>}>reward hacking</Tip>,
}

export default function Rewards() {
  const { data: presets, error } = useData<Preset[]>('rewards.json')
  const [question, setQuestion] = useState<string | null>(null)
  const [text, setText] = useState('')
  const [gold, setGold] = useState('')
  const [picked, setPicked] = useState<string>('real-0')
  useEffect(() => {
    if (presets && question === null) { setQuestion(presets[0].question); setText(presets[0].text); setGold(presets[0].gold) }
  }, [presets, question])
  const res = useMemo(() => score(text, gold), [text, gold])
  useEffect(() => { window.__r1Demo = { ...(window.__r1Demo ?? {}), rewards: { text, gold, ...res.summary } } }, [text, gold, res])
  if (error) return <Err msg={error} />
  if (!presets || question === null) return <Busy />
  const prompt = makePrompt(question)
  const qStart = TEMPLATE.indexOf('{prompt}')
  const qText = prompt.slice(qStart, prompt.length - PREFILL.length - '. Assistant:'.length)
  return (
    <div className="r1-demo-rewards">
      <Plain tryIt={<>press <b>Earn 2 with no thinking</b> in step B. The answer gets full marks with no reasoning in it, which shows how little the rules look at.</>}>
        The score comes from two checks that a short program can do, like a teacher who marks with an answer key and one
        layout rule. Check one: is the final number right? Check two: is the work written in the two required sections,
        first the thinking and then the answer? Each check gives 0 or 1. Nothing judges how good the thinking is.
      </Plain>
      <Lead>
        R1-Zero had no neural network to judge its answers. Two rules written in code gave the reward. Pick a real answer
        from our run, or write your own, and see why each rule says 0 or 1.
      </Lead>

      <Step n="A" title="The prompt the model sees">
        <p>
          Every question goes into the same one-paragraph {T.template}. It asks for the thinking inside think tags and the
          answer inside answer tags. It says nothing about how to reason.
        </p>
        <Fig n={1} caption={<>The Table 1 template with the question of the selected answer in blue. The purple tags at the end are our {T.prefill}: the model writes everything after them. This exact string goes into the model, with no chat template and no examples.</>}>
          <p className="r1-demo-prompt" data-testid="r1-prompt">
            {prompt.slice(0, qStart)}<mark className="r1-demo-q">{qText}</mark>{'. Assistant:'}<mark className="r1-demo-tag">{PREFILL}</mark>
          </p>
        </Fig>
      </Step>

      <Step n="B" title="An answer, and its two rewards">
        <p>
          Choose a real {T.completion} from our Part 8 run, or a hand-made case. You can also edit the text and the {T.gold}. Both
          rules run again on every key you press.
        </p>
        <div className="r1-demo-presets" role="group" aria-label="Answers to try">
          <span className="r1-demo-label">Real answers</span>
          {presets.map((p, i) => (
            <button key={i} type="button" className={`r1-demo-pill${picked === `real-${i}` ? ' is-on' : ''}`} title={p.source}
              onClick={() => { setPicked(`real-${i}`); setQuestion(p.question); setText(p.text); setGold(p.gold) }}>{p.label}</button>
          ))}
          <span className="r1-demo-label">Hand-made</span>
          {HAND.map((h, i) => (
            <button key={i} type="button" className={`r1-demo-pill${picked === `hand-${i}` ? ' is-on' : ''}`}
              onClick={() => { setPicked(`hand-${i}`); setText(h.text); setGold(h.gold) }}><code>{h.label}</code></button>
          ))}
          <button type="button" className={`r1-demo-pill is-try${picked === 'cheat' ? ' is-on' : ''}`}
            onClick={() => { setPicked('cheat'); setText(`<think> ok </think> <answer> ${gold} </answer>`) }}>Earn 2 with no thinking</button>
        </div>
        <div className="r1-demo-editor">
          <label htmlFor="r1-completion">Completion</label>
          <textarea id="r1-completion" value={text} rows={5} spellCheck={false} onChange={(e) => { setPicked(''); setText(e.target.value) }} />
          <div className="r1-demo-goldrow">
            <label htmlFor="r1-gold">Gold answer</label>
            <input id="r1-gold" value={gold} onChange={(e) => { setPicked(''); setGold(e.target.value) }} spellCheck={false} />
            {picked.startsWith('real-') && <span className="r1-demo-note">{presets[Number(picked.slice(5))].source}</span>}
          </div>
        </div>
        <Fig n={2} caption={<>The completion as the rules see it. Purple: the four tags the {T.fmt} looks for. Blue: the text inside the last answer pair, the only text the {T.acc} reads. Everything else is ignored.</>}>
          <AnswerText text={text || ' '} />
        </Fig>
        <div className="r1-demo-rules">
          <section className={`r1-demo-rule c-fmt ${res.fmt.reward ? 'is-pass' : 'is-fail'}`} aria-label="Format rule">
            <h4><span>Format rule</span><b data-testid="r1-fmt">{res.fmt.reward}</b></h4>
            <p className="r1-demo-small">Tags found, in order:</p>
            <p className="r1-demo-tagseq">
              {res.fmt.tags.length ? res.fmt.tags.map((t, i) => <code key={i}>{t.tag}</code>) : <em>none</em>}
            </p>
            <ul className="r1-demo-checks">
              {res.checks.map((c, i) => <li key={i} className={c.ok === null ? 'is-skip' : c.ok ? 'is-ok' : 'is-no'}>{c.text}</li>)}
            </ul>
          </section>
          <section className={`r1-demo-rule c-acc ${res.summary.acc === 1 ? 'is-pass' : 'is-fail'}`} aria-label="Accuracy rule">
            <h4><span>Accuracy rule</span><b data-testid="r1-acc">{res.summary.accText}</b></h4>
            <ol className="r1-demo-trace">
              {res.trace.map((s, i) => <li key={i}><span>{s.label}</span><code>{s.text}</code></li>)}
            </ol>
          </section>
        </div>
        <p className="r1-demo-total">
          {T.total} = accuracy + format = <b data-testid="r1-total">{res.summary.total}</b>
          <span className="r1-demo-note"> (0, 1 or 2)</span>
        </p>
        <p>
          Try <b>Earn 2 with no thinking</b>. Both rules pass, though there is no reasoning at all. The rules check the shape and
          the final number, nothing else. A model can learn that shortcut: our base-model run did, and its accuracy fell while
          its format reward rose (Tab 5). This kind of {T.hack} is why the paper kept the rules simple and checkable, and
          why the answer must be checked against a known result.
        </p>
      </Step>
      <ReadMore>
        The two rules are explained in <Link to={`${P3}#reward-modeling`}>Part 3, rewards and the template</Link>; our Python
        version is in <Link to={`${P8}#the-rewards`}>Part 8</Link>.
      </ReadMore>
    </div>
  )
}

type Check = { text: string; ok: boolean | null }

function score(text: string, gold: string) {
  const fmt = formatCheck(text)
  const seqOk = fmt.tags.map((t) => t.tag).join('') === '<think></think><answer></answer>'
  const checks: Check[] = [{ text: 'Exactly <think>, </think>, <answer>, </answer>, each once, in this order', ok: seqOk }]
  if (seqOk) {
    const [t1, t2, a1, a2] = fmt.tags
    checks.push(
      { text: 'Nothing before <think>', ok: !pyStrip(text.slice(0, t1.start)) },
      { text: 'Nothing between </think> and <answer>', ok: !pyStrip(text.slice(t2.end, a1.start)) },
      { text: 'Nothing after </answer>', ok: !pyStrip(text.slice(a2.end)) },
      { text: 'The think block is not empty', ok: !!pyStrip(text.slice(t1.end, t2.start)) },
      { text: 'The answer block is not empty', ok: !!pyStrip(text.slice(a1.end, a2.start)) })
  } else {
    checks.push({ text: 'The other checks need the four tags first', ok: null })
  }
  const trace: Trace = []
  let acc: number | null = 0, accText = '0', value: string | null = null
  const ans = extractAnswer(text)
  if (ans === null) trace.push({ label: 'text inside the last <answer> … </answer>', text: 'none, so the reward is 0' })
  else {
    trace.push({ label: 'text inside the last <answer> … </answer>', text: ans || '(empty)' })
    try {
      const v = toNumber(ans, trace)
      value = v === null ? null : qStr(v)
      if (v === null) trace.push({ label: 'one final number?', text: 'no, so the reward is 0' })
      else {
        trace.push({ label: 'as an exact fraction', text: qStr(v) })
        const g = fractionFromString(gold)
        acc = qEq(v, g) ? 1 : 0
        trace.push({ label: `equal to the gold answer ${qStr(g)}?`, text: acc ? 'yes, reward 1' : 'no, reward 0' })
      }
      accText = String(acc)
    } catch (e) {
      acc = null
      accText = 'error'
      trace.push({ label: 'Python raises an error here', text: String((e as Error).message).split(':')[0] })
    }
  }
  return { fmt, checks, trace, summary: { acc, fmt: fmt.reward, value, accText, total: acc === null ? 'error' : String(acc + fmt.reward) } }
}
