/* Tab 4: one GRPO step by hand. A real group of 8 answers from our Part 8 run, its rewards, Eq. 3 (advantages), Eq. 1
   (ratio, clip, min) and Eq. 2 (the KL), on real per-token log-probabilities: grpo_step.py made one real update on
   each group in Python and saved log pi before and after it (public/demos/deepseek-r1/grpo.json). The maths is
   r1Math.ts (a port of minir1/grpo.py); check_browser.mjs compares the page with Python on 222 settings. */
import { useEffect, useMemo, useState, type PointerEvent as RPE } from 'react'
import { Link } from 'react-router-dom'
import { Fig, Tip, Legend } from '../../components/DemoTip'
import { useData, useWidth, Busy, Err, Seg, Slider, AnswerText, Keys, Lead, Plain, ReadMore, Step, ChartTip, fix, num, sgn } from './ui'
import type { Grpo as GrpoData, GrpoGroup } from './data'
import { groupAdvantages, grpoLoss, tokenTerms } from './r1Math'
import { P2, P8 } from './links'

const T = {
  group: <Tip tip={<><b>Group.</b> G answers sampled from the model for one question. GRPO compares each answer only with the others of its group.</>}>group</Tip>,
  rollout: <Tip tip={<><b>Rollout.</b> The part of RL where the model writes answers to be scored. It is the slow part: our run spent most of its time here.</>}>rollout</Tip>,
  policy: <Tip tip={<><b>Policy.</b> The model being trained, seen as a rule that picks the next token. π<sub>θ</sub> is the policy with weights θ.</>}>policy</Tip>,
  adv: <Tip tip={<><b>Advantage.</b> How much better an answer did than the average of its group, in units of the group's spread (Eq. 3). Positive: push it up. Negative: push it down.</>}>advantage</Tip>,
  std: <Tip tip={<>The standard deviation of the G rewards, with n − 1 in the divisor, as PyTorch and the TRL library compute it. 0.0001 is added so an all-equal group does not divide by zero.</>}>std</Tip>,
  ratio: <Tip tip={<><b>Ratio.</b> π<sub>θ</sub> / π<sub>θold</sub>: how much more likely the token is now than when the answer was sampled. 1 means no change.</>}>ratio</Tip>,
  old: <Tip tip={<><b>Old policy</b> π<sub>θold</sub>: the model as it was when it wrote the answers. Its log-probabilities are computed once, before the update.</>}>old policy</Tip>,
  clip: <Tip tip={<><b>Clip.</b> clip(ratio, 1 − ε, 1 + ε) cuts the ratio to that range. With the min, a token stops pushing once it has moved far enough in the right direction.</>}>clip</Tip>,
  eps: <Tip tip={<>ε (epsilon): how far the ratio may move before the clip stops the push. 0.2 is the usual value of PPO and of our run.</>}>ε</Tip>,
  kl: <Tip tip={<><b>KL penalty.</b> A cost for moving away from a frozen reference model (Eq. 2). It is never negative and is 0 when the two models agree.</>}>KL</Tip>,
  beta: <Tip tip={<>β (beta): the weight of the KL penalty in the loss. Our run used 0.04.</>}>β</Tip>,
  ref: <Tip tip={<><b>Reference model</b> π<sub>ref</sub>: a frozen copy of the model at the start of training. At this first update it equals the old policy.</>}>reference model</Tip>,
  lr: <Tip tip={<>The learning rate: the size of the update. AdamW moves each weight by about this much in its first step, whatever the size of the gradient.</>}>learning rate</Tip>,
  logp: <Tip tip={<>log π(o<sub>t</sub>): the log of the probability the model gave to token o<sub>t</sub>, given the question and the tokens before it.</>}>log-probability</Tip>,
}

export default function Grpo() {
  const { data, error } = useData<GrpoData>('grpo.json')
  const [gi, setGi] = useState(5)
  const [G, setG] = useState(8)
  const [lr, setLr] = useState('1e-07')
  const [eps, setEps] = useState(0.2)
  const [beta, setBeta] = useState(0.04)
  const [flips, setFlips] = useState<number[]>([])
  const [sel, setSel] = useState(0)
  const [hot, setHot] = useState<number | null>(null)
  const g: GrpoGroup | null = data ? data.groups[Math.min(gi, data.groups.length - 1)] : null
  const calc = useMemo(() => {
    if (!g) return null
    const ans = g.answers.slice(0, G)
    const acc = ans.map((a, i) => (flips.includes(i) ? 1 - a.acc : a.acc))
    const r = ans.map((a, i) => acc[i] + a.fmt)
    const { adv, mean, std } = groupAdvantages(r)
    const lp = ans.map((a) => ({ logp: a.new[lr], old: a.old, ref: a.old }))
    const loss = grpoLoss(lp, adv, eps, beta)
    return { ans, acc, r, adv, mean, std, lp, loss }
  }, [g, G, lr, eps, beta, flips])
  const trueAdv = useMemo(() => (g ? groupAdvantages(g.answers.map((y) => y.acc + y.fmt)).adv : []), [g])
  useEffect(() => {
    if (!g || !calc) return
    window.__r1Demo = { ...(window.__r1Demo ?? {}), grpo: { step: g.step, lr, G, eps, beta, flip: [...flips].sort(), adv: calc.adv,
      loss: calc.loss.loss, kl: calc.loss.klSum / calc.loss.tokens, clipped: calc.loss.clippedSum / calc.loss.tokens } }
  }, [g, calc, lr, G, eps, beta, flips])
  if (error) return <Err msg={error} />
  if (!data || !g || !calc) return <Busy text="Loading the saved group and its log-probabilities…" />
  const s = Math.min(sel, G - 1)
  const f = hot !== null && hot < G ? hot : s          // the answer every linked view points at: hovered, else selected
  const a = calc.ans[s]
  const A = calc.adv[s]
  const flip = (i: number) => setFlips((x) => (x.includes(i) ? x.filter((y) => y !== i) : [...x, i]))
  const real = flips.length === 0 && G === 8
  const upd = g.updates[lr]
  const changed = !real || eps !== 0.2 || beta !== 0.04 || lr !== '1e-07'
  const reset = () => { setG(8); setLr('1e-07'); setEps(0.2); setBeta(0.04); setFlips([]) }
  const sign = (v: number) => (v > 0 ? 'is-good' : v < 0 ? 'is-bad' : 'is-zero')
  const rowProps = (i: number) => ({
    className: `${s === i ? 'is-sel' : ''}${f === i ? ' is-hot' : ''}`, onMouseEnter: () => setHot(i), onClick: () => setSel(i),
  })
  return (
    <div className="r1-demo-grpo">
      <Plain tryIt={<>in step A, click a blue chip to change one answer from right to wrong. Every bar moves, because each answer is judged against the others.</>}>
        This is the 3D picture of the first tab again, now with the real arithmetic. It asks three questions. How much
        better than its group did an answer do? (That number is the advantage.) How much did the update change the
        chance of each word of the answer? (The ratio.) Did the model move too far from where it started? (The KL.)
        The last two are safety brakes: they stop one lucky answer from changing the model too much. You can skip the
        equations and still follow the pictures.
      </Plain>
      <Lead>
        GRPO learns from a {T.group} of answers to one question. Here is a real group from our training run, and one real update
        of the model, made in Python. Move a control and every number and picture below follows.
      </Lead>
      <div className="r1-demo-bar is-sticky" data-testid="r1-grpo-bar">
        <div className="r1-demo-ctl"><span className="r1-demo-label">Group from step</span>
          <Seg small label="Group" value={gi} onChange={(v) => { setGi(v); setFlips([]); setSel(0); setHot(null) }} options={data.groups.map((x, i) => ({ v: i, label: String(x.step) }))} />
        </div>
        <div className="r1-demo-ctl"><span className="r1-demo-label">Size G</span>
          <Seg small label="Group size G" value={G} onChange={(v) => { setG(v); setFlips((x) => x.filter((i) => i < v)) }} options={[2, 4, 8].map((v) => ({ v, label: String(v) }))} />
        </div>
        <div className="r1-demo-ctl"><span className="r1-demo-label">{T.lr}</span>
          <Seg small label="Learning rate" value={lr} onChange={setLr} options={data.lrs.map((v) => ({ v, label: v === '1e-07' ? '1e-7' : '3e-6' }))} />
        </div>
        <Slider id="r1-eps" label={<>clip {T.eps}</>} value={eps} min={0.01} max={0.5} step={0.01} onChange={setEps} fmt={(v) => v.toFixed(2)} />
        <Slider id="r1-beta" label={<>KL weight {T.beta}</>} value={beta} min={0} max={0.5} step={0.01} onChange={setBeta} fmt={(v) => v.toFixed(2)} />
        <button type="button" className="r1-demo-btn" onClick={reset} disabled={!changed}>Reset</button>
      </div>

      <Step n="A" title="Score the group, then compare each answer with it (Eq. 3)">
        <p className="r1-demo-question"><b>Question:</b> {g.question} <span className="r1-demo-gold">Gold answer: <code>{g.gold}</code></span></p>
        <p>
          Our {T.rollout} wrote 8 answers to this question at step {g.step}. Each answer gets accuracy + format as its reward.
          The {T.adv} of answer i is its reward minus the group mean, divided by the group's {T.std}.
        </p>
        <p className="r1-demo-eq" data-testid="r1-eq3">
          A<sub>{f + 1}</sub> = (r<sub>{f + 1}</sub> − mean) / std
          <span> = (<i className="t-r">{fix(calc.r[f], 0)}</i> − <i className="t-mean">{fix(calc.mean, 3)}</i>) / <i className="t-std">{fix(calc.std, 3)}</i> = <b className={sign(calc.adv[f])}>{sgn(calc.adv[f], 3)}</b></span>
        </p>
        <Keys items={[{ cls: 'good', label: 'above the group mean' }, { cls: 'bad', label: 'below the mean' }, { cls: 'muted', label: 'equal to the mean' }]} />
        <Fig n={1} caption={<>The {G} rewards on a line from 0 to 2. Each dot is one answer; the vertical line is the group mean and the band is one std on each side. An answer's advantage is its distance from the mean, counted in stds. Hover over a dot and its row, its bar and the equation above light up together.</>}>
          <RewardLine r={calc.r} adv={calc.adv} mean={calc.mean} std={calc.std} hot={f} onHot={setHot} onPick={setSel} />
        </Fig>
        <Legend items={[{ c: 1, label: 'accuracy reward', tip: <>1 if the number in the answer tags equals the gold answer. Click a blue chip in the table to flip it.</> }, { c: 5, label: 'format reward', tip: <>1 if the answer is exactly a think block and then an answer block.</> }]} />
        <Fig n={2} caption={<>The {G} answers and their advantages. Green bars point right: better than the group, so GRPO pushes the answer up. Red bars point left: it pushes the answer down. Click a blue accuracy chip to flip that reward and watch every advantage change; click a row to study that answer in steps B to D. {calc.std === 0 ? <b>All rewards are equal, so every advantage is 0: this group gives no reward signal.</b> : null}</>}>
          <div className="r1-demo-tablewrap">
            <table className="r1-demo-advtab">
              <thead><tr><th>#</th><th>answer</th><th>acc</th><th>fmt</th><th>r</th><th className="is-wide">advantage A</th></tr></thead>
              <tbody onMouseLeave={() => setHot(null)}>
                {calc.ans.map((x, i) => (
                  <tr key={i} {...rowProps(i)}>
                    <td>{i + 1}</td>
                    <td className="r1-demo-snip"><button type="button" onClick={() => setSel(i)} onFocus={() => setHot(i)} onBlur={() => setHot(null)} aria-pressed={s === i}>{x.text.replace(/<\/?(think|answer)>/g, ' ').slice(0, 70).trim()}…</button></td>
                    <td><button type="button" className={`r1-demo-chip c-acc${calc.acc[i] ? ' is-on' : ''}${flips.includes(i) ? ' is-flip' : ''}`}
                      onClick={(e) => { e.stopPropagation(); flip(i) }} aria-label={`Flip the accuracy reward of answer ${i + 1}, now ${calc.acc[i]}`}>{calc.acc[i]}</button></td>
                    <td><span className={`r1-demo-chip c-fmt${x.fmt ? ' is-on' : ''}`}>{x.fmt}</span></td>
                    <td className="r1-demo-mono">{calc.r[i]}</td>
                    <td className="is-wide"><DivBar v={calc.adv[i]} max={2.6} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="r1-demo-small" data-testid="r1-groupstats">mean {fix(calc.mean, 3)} · std {fix(calc.std, 3)} · sum of the advantages {fix(Math.abs(calc.adv.reduce((p, q) => p + q, 0)) < 1e-9 ? 0 : calc.adv.reduce((p, q) => p + q, 0), 3)}{flips.length ? ` · ${flips.length} reward${flips.length > 1 ? 's' : ''} flipped by you` : ''}</p>
        </Fig>
        <details className="r1-demo-details">
          <summary>Read answer {s + 1} in full</summary>
          <AnswerText text={a.text} />
        </details>
      </Step>

      <Step n="B" title={<>The ratio and the clip (Eq. 1), for answer {s + 1}</>}>
        <p>
          For every token of an answer, the {T.ratio} compares the {T.policy} after the update with the {T.old} that wrote it.
          The update multiplies the ratio by A. The {T.clip} limits how far one update can go: once a token has moved far
          enough, the gradient through it becomes 0. Drag ε in the bar above and watch the band and the pink dots.
        </p>
        <p className="r1-demo-eq">term = min( ratio × A, clip(ratio, 1 − ε, 1 + ε) × A )</p>
        <Legend items={[{ c: 4, label: 'clipped token: on the flat part, no gradient' }]} />
        <Fig n={3} caption={<>Every token of answer {s + 1} (A = {sgn(A, 3)}) as a dot: the horizontal position is its ratio, on a log scale, and the height its term. The line is the term for any ratio; the light band is 1 ± ε. {A === 0 ? 'With A = 0 every term is 0: the answer does not push at all.' : A > 0 ? 'A is positive, so the line goes flat above 1 + ε: a token already made more likely stops pushing.' : 'A is negative, so the line goes flat below 1 − ε: a token already made less likely stops pushing.'} Hover over or tap a dot for its token.</>}>
          <ClipChart tokens={a.tokens} logp={calc.lp[s].logp} old={a.old} A={A} eps={eps} beta={beta} />
        </Fig>
        <TokenStrip tokens={a.tokens} logp={calc.lp[s].logp} old={a.old} A={A} eps={eps} beta={beta} />
        <p data-testid="r1-clipshare">
          Over all {calc.loss.tokens} tokens of the {G} answers, <b>{pct(calc.loss.clippedSum / calc.loss.tokens)}</b> are clipped.
          {lr === '3e-06'
            ? ' With the bigger step many ratios fly far from 1, and the clip catches many more tokens. Here the update and the ratios use the same 8 answers, so they move more than in the real run, where the second mini-batch held other questions.'
            : ' With this small step most ratios stay near 1. Make ε smaller and watch the clipped share grow, or switch the learning rate to 3e-6.'}
        </p>
        <p className="r1-demo-note">
          The ratios are real. grpo_step.py computed the {T.logp} of every token of these 8 answers with Qwen2.5-0.5B-Instruct, made
          one GRPO update on this group (ε 0.2, β 0.04, AdamW), and computed them again. The update used the true rewards and all 8
          answers. Flipping a reward or changing G, ε or β changes the advantages and the loss, not the ratios.
        </p>
      </Step>

      <Step n="C" title="The KL leash (Eq. 2)">
        <p>
          The {T.kl} penalty keeps the policy near the {T.ref}. For one token, with x = π<sub>ref</sub> / π<sub>θ</sub>:
        </p>
        <p className="r1-demo-eq">KL = x − ln x − 1 <span>(0 when x = 1, and never negative)</span></p>
        <Fig n={5} caption={<>The five tokens of answer {s + 1} with the largest KL. A token the update made much less likely than the reference (x far above 1) costs the most, because x − ln x − 1 grows like x. The weight β in the bar above decides how much this cost counts in the loss.</>}>
          <KlTop tokens={a.tokens} logp={calc.lp[s].logp} old={a.old} />
        </Fig>
      </Step>

      <Step n="D" title="Put it together: the loss">
        <p>
          Each answer's loss is the mean over its tokens of −(term − β × KL). The loss of the group is the mean over its {G} answers.
          Training makes it smaller, so terms go up and KL goes down.
        </p>
        <p className="r1-demo-eq" data-testid="r1-eqloss">
          loss<sub>{f + 1}</sub> = −(mean term − β × mean KL)
          <span> = −(<i className="t-r">{num(calc.loss.surrogate[f])}</i> − <i className="t-kl">{num(beta * calc.loss.klMean[f])}</i>) = <b>{num(calc.loss.perAnswer[f])}</b></span>
        </p>
        <Fig n={6} caption={<>The loss of each answer and of the whole group, for ε = {eps.toFixed(2)} and β = {beta.toFixed(2)}. Before the update every ratio is 1 and the KL is 0, so the loss is −(1/G) Σ A<sub>i</sub> = 0; these numbers are after it. Hover over a row to put its numbers into the equation above.</>}>
          <div className="r1-demo-tablewrap">
            <table className="r1-demo-losstab">
              <thead><tr><th>#</th><th>A</th><th>mean term</th><th>β × mean KL</th><th>answer loss</th></tr></thead>
              <tbody onMouseLeave={() => setHot(null)}>
                {calc.ans.map((_, i) => (
                  <tr key={i} {...rowProps(i)}>
                    <td>{i + 1}</td><td className={sign(calc.adv[i])}>{sgn(calc.adv[i], 3)}</td>
                    <td>{num(calc.loss.surrogate[i])}</td><td className="is-kl">{num(beta * calc.loss.klMean[i])}</td><td>{num(calc.loss.perAnswer[i])}</td>
                  </tr>
                ))}
              </tbody>
              <tfoot><tr><td colSpan={4}>loss of the group (mean of the answer losses)</td><td data-testid="r1-loss"><b>{num(calc.loss.loss, 6)}</b></td></tr></tfoot>
            </table>
          </div>
          <p className="r1-demo-small">mean KL per token {num(calc.loss.klSum / calc.loss.tokens)} · clipped share {pct(calc.loss.clippedSum / calc.loss.tokens)} · {calc.loss.tokens} tokens</p>
        </Fig>
        <Fig n={7} caption={real
          ? <>What the real update did to each whole answer: the change of log π<sub>θ</sub>(answer), the sum over its tokens. Answers with a positive advantage got more likely and the others less likely{lr === '3e-06' ? ', by a lot' : ''}. This is the whole point of the step.</>
          : <>This is the effect of the real update, made with the true rewards and all 8 answers. Press Reset to compare it with the advantages.</>}>
          <div className={real ? '' : 'r1-demo-dim'} onMouseLeave={() => setHot(null)}>
            {g.answers.map((_, i) => (
              <div key={i} className={`r1-demo-divrow${f === i ? ' is-hot' : ''}`} onMouseEnter={() => setHot(i)}><span>answer {i + 1}</span><DivBar v={upd.seq_change[i]} max={Math.max(...upd.seq_change.map(Math.abs), 1e-9)} fmt={(v) => sgn(v, 2)}
                cls={trueAdv[i] > 0 ? 'good' : trueAdv[i] < 0 ? 'bad' : 'muted'} /></div>
            ))}
          </div>
          <p className="r1-demo-small">gradient norm before clipping {fix(upd.grad_norm, 3)} · Python's loss after the update with ε 0.2 and β 0.04: {num(upd.loss_after, 6)}</p>
        </Fig>
      </Step>
      <ReadMore>
        Each equation is worked term by term in <Link to={`/papers/deepseek-r1/r1-the-grpo-objective#equation-1-term-by-term`}>Part 2, GRPO</Link>; our code is
        in <Link to={`${P8}#group-relative-policy-optimization`}>Part 8</Link>.
      </ReadMore>
    </div>
  )
}

/** Eq. 3 as a picture: the rewards on a line from 0 to 2, the group mean, and a band of one std on each side. */
function RewardLine({ r, adv, mean, std, hot, onHot, onPick }: {
  r: number[]; adv: number[]; mean: number; std: number; hot: number; onHot: (i: number | null) => void; onPick: (i: number) => void
}) {
  const x = (v: number) => `${Math.min(100, Math.max(0, 50 * v))}%`
  const stack = new Map<number, number>()
  const tallest = Math.max(...[0, 1, 2].map((v) => r.filter((x) => x === v).length))
  return (
    <div className="r1-demo-rline" onMouseLeave={() => onHot(null)}>
      <div className="r1-demo-rplot" style={{ height: 44 + tallest * 30 }}>
        {std > 0 && <span className="r1-demo-rband" style={{ left: x(mean - std), width: `calc(${x(mean + std)} - ${x(mean - std)})` }} />}
        <span className="r1-demo-rmean" style={{ left: x(mean) }}><em>mean {fix(mean, 3)}</em></span>
        {r.map((v, i) => {
          const k = stack.get(v) ?? 0
          stack.set(v, k + 1)
          const c = adv[i] > 0 ? 'good' : adv[i] < 0 ? 'bad' : 'muted'
          return (
            <button key={i} type="button" className={`r1-demo-rdot f-${c}${hot === i ? ' is-hot' : ''}`} style={{ left: x(v), bottom: 8 + k * 30 }}
              onMouseEnter={() => onHot(i)} onFocus={() => onHot(i)} onBlur={() => onHot(null)} onClick={() => { onHot(i); onPick(i) }}
              aria-label={`answer ${i + 1}: reward ${v}, advantage ${sgn(adv[i], 3)}`}>{i + 1}</button>
          )
        })}
      </div>
      <div className="r1-demo-raxis" aria-hidden="true">
        <span style={{ left: '0%' }}>0<small>both rules fail</small></span>
        <span style={{ left: '50%' }}>1<small>one rule passes</small></span>
        <span style={{ left: '100%' }}>2<small>both pass</small></span>
      </div>
      <p className="r1-demo-readout" aria-live="polite">answer {hot + 1}: reward {r[hot]}, {fix(Math.abs(r[hot] - mean), 3)} {r[hot] >= mean ? 'above' : 'below'} the mean{std > 0 ? <>, which is {fix(Math.abs(adv[hot]), 3)} stds, so A = <b>{sgn(adv[hot], 3)}</b></> : <>; the std is 0, so A = 0</>}</p>
    </div>
  )
}

const pct = (v: number) => `${(100 * v).toFixed(2)}%`

/** A bar that grows right (positive, good) or left (negative, bad) from a centre line. */
function DivBar({ v, max, fmt = (x) => sgn(x, 3), cls }: { v: number; max: number; fmt?: (v: number) => string; cls?: string }) {
  const w = Math.min(50, (50 * Math.abs(v)) / max)
  const c = cls ?? (v > 0 ? 'good' : v < 0 ? 'bad' : 'muted')
  return (
    <span className="r1-demo-divbar" title={fmt(v)}>
      <span className="r1-demo-divtrack"><i className={`f-${c}`} style={v >= 0 ? { left: '50%', width: `${w}%` } : { right: '50%', width: `${w}%` }} /></span>
      <span className={`r1-demo-divval is-${c}`}>{fmt(v)}</span>
    </span>
  )
}

type TokProps = { tokens: string[]; logp: number[]; old: number[]; A: number; eps: number; beta: number }
const show = (t: string) => (t === '\n' ? '⏎' : t.replace(/\n/g, '⏎'))

function ClipChart({ tokens, logp, old, A, eps, beta }: TokProps) {
  const [ref, W] = useWidth<HTMLDivElement>()
  const [hover, setHover] = useState<number | null>(null)
  const H = 260, m = { l: 54, r: 14, t: 14, b: 38 }
  const pts = tokens.map((_, t) => tokenTerms(logp[t], old[t], old[t], A, eps, beta))
  const rs = pts.map((p) => p.ratio)
  const lo = Math.max(1e-4, Math.min(...rs, 1 - eps) * 0.8), hi = Math.min(1e4, Math.max(...rs, 1 + eps) * 1.25)
  const lx = (r: number) => Math.log10(Math.min(Math.max(r, lo), hi))
  const sx = (r: number) => m.l + ((lx(r) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo))) * (W - m.l - m.r)
  const term = (r: number) => Math.min(r * A, Math.min(Math.max(r, 1 - eps), 1 + eps) * A)
  const curve = Array.from({ length: 161 }, (_, k) => lo * (hi / lo) ** (k / 160))
  const ys = [...curve.map(term), ...pts.map((p) => p.surrogate), 0]
  let y0 = Math.min(...ys), y1 = Math.max(...ys)
  if (y1 - y0 < 1e-9) { y0 -= 1; y1 += 1 }
  const pad = (y1 - y0) * 0.08
  y0 -= pad; y1 += pad
  const sy = (v: number) => m.t + (1 - (v - y0) / (y1 - y0)) * (H - m.t - m.b)
  const d = curve.map((r, k) => `${k ? 'L' : 'M'}${sx(r).toFixed(1)},${sy(term(r)).toFixed(1)}`).join('')
  const decades: number[] = []
  for (let e = Math.ceil(Math.log10(lo)); e <= Math.floor(Math.log10(hi)); e++) decades.push(10 ** e)
  const xt = decades.length >= 2 ? decades : [lo, 1, hi].filter((v) => v >= lo && v <= hi)
  const yt = [y0 + pad, 0, y1 - pad].filter((v, i, arr) => arr.findIndex((u) => Math.abs(u - v) < (y1 - y0) * 0.05) === i)
  const flatA = A > 0 ? [1 + eps, hi] : A < 0 ? [lo, 1 - eps] : null
  const near = (e: RPE<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    const px = e.clientX - r.left, py = e.clientY - r.top
    let best = -1, bd = 400
    pts.forEach((p, i) => { const dd = (sx(p.ratio) - px) ** 2 + (sy(p.surrogate) - py) ** 2; if (dd < bd) { bd = dd; best = i } })
    return best < 0 ? null : best
  }
  const h = hover !== null ? pts[hover] : null
  return (
    <div className="r1-demo-chart" ref={ref}>
      <svg width={W} height={H} role="img" aria-label="Ratio and term of every token of the selected answer"
        onPointerMove={(e) => setHover(near(e))} onPointerDown={(e) => setHover(near(e))}
        onPointerLeave={(e) => { if (e.pointerType === 'mouse') setHover(null) }}>
        <rect className="r1-demo-band" x={sx(1 - eps)} width={Math.max(0, sx(1 + eps) - sx(1 - eps))} y={m.t} height={H - m.t - m.b} />
        {flatA && <rect className="r1-demo-flat" x={sx(flatA[0])} width={Math.max(0, sx(flatA[1]) - sx(flatA[0]))} y={m.t} height={H - m.t - m.b} />}
        {yt.map((v) => <g key={v}><line className="r1-demo-grid" x1={m.l} x2={W - m.r} y1={sy(v)} y2={sy(v)} /><text className="r1-demo-axis" x={m.l - 6} y={sy(v) + 4} textAnchor="end">{num(v, 2)}</text></g>)}
        {xt.map((v) => <text key={v} className="r1-demo-axis" x={sx(v)} y={H - m.b + 15} textAnchor="middle">{v >= 1000 || v < 0.01 ? v.toExponential(0) : String(+v.toFixed(2))}</text>)}
        <line className="r1-demo-one" x1={sx(1)} x2={sx(1)} y1={m.t} y2={H - m.b} />
        <text className="r1-demo-axis is-title" x={(m.l + W - m.r) / 2} y={H - 4} textAnchor="middle">ratio π_θ / π_old (log scale); the light band is 1 ± ε</text>
        <path className="r1-demo-curve" d={d} />
        {pts.map((p, i) => <circle key={i} className={`r1-demo-tok${p.clipped ? ' is-clip' : ''}${hover === i ? ' is-hover' : ''}`} cx={sx(p.ratio)} cy={sy(p.surrogate)} r={hover === i ? 5.5 : 3.2} />)}
      </svg>
      <ChartTip x={h ? sx(h.ratio) : null} width={W}>
        {h && hover !== null && <>
          <b>token {hover + 1}: <code>{show(tokens[hover])}</code></b>
          <span>ratio {num(h.ratio)}</span>
          <span>term {num(h.surrogate)}</span>
          <span>{h.clipped ? 'clipped: no gradient' : 'not clipped'}</span>
        </>}
      </ChartTip>
    </div>
  )
}

function TokenStrip({ tokens, logp, old, A, eps, beta }: TokProps) {
  const [hover, setHover] = useState<number | null>(null)
  const pts = tokens.map((_, t) => tokenTerms(logp[t], old[t], old[t], A, eps, beta))
  const h = hover !== null ? pts[hover] : null
  return (
    <Fig n={4} caption={<>The same tokens as text. A darker background means the ratio moved further from 1 (up or down); a pink outline means the token is clipped. Hover over or tap a token.</>}>
      <p className="r1-demo-readout" aria-live="polite">
        {h && hover !== null ? <>token {hover + 1} <code>{show(tokens[hover])}</code>: ratio {num(h.ratio)} ({h.ratio >= 1 ? 'more' : 'less'} likely after the update), term {num(h.surrogate)}, KL {num(h.kl)}{h.clipped ? ', clipped' : ''}</> : 'Hover over or tap a token to see its ratio.'}
      </p>
      <div className="r1-demo-tokens" onMouseLeave={() => setHover(null)}>
        {tokens.map((t, i) => {
          const w = Math.min(1, Math.abs(Math.log(pts[i].ratio)) / 0.4)
          return <span key={i} className={`r1-demo-tk${pts[i].clipped ? ' is-clip' : ''}${hover === i ? ' is-hover' : ''}`}
            style={{ ['--w' as string]: `${Math.round(w * 70)}%` }} onMouseEnter={() => setHover(i)} onClick={() => setHover(i)}>{show(t)}</span>
        })}
      </div>
    </Fig>
  )
}

function KlTop({ tokens, logp, old }: { tokens: string[]; logp: number[]; old: number[] }) {
  const rows = tokens.map((t, i) => { const lr = old[i] - logp[i]; return { t, i, x: Math.exp(lr), kl: Math.exp(lr) - lr - 1 } })
    .sort((p, q) => q.kl - p.kl).slice(0, 5)
  const max = Math.max(rows[0]?.kl ?? 0, 1e-12)
  return (
    <table className="r1-demo-kltab">
      <thead><tr><th>token</th><th>x = π_ref / π_θ</th><th className="is-wide">KL = x − ln x − 1</th></tr></thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.i}><td><code>{show(r.t)}</code> <small>#{r.i + 1}</small></td><td className="r1-demo-mono">{num(r.x)}</td>
            <td className="is-wide"><span className="r1-demo-klbar"><i style={{ width: `${Math.max(1, (100 * r.kl) / max)}%` }} /></span><span className="r1-demo-mono">{num(r.kl)}</span></td></tr>
        ))}
      </tbody>
    </table>
  )
}
