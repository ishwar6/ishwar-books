/* Tab 2: booking ahead wastes memory (§3.1, Figures 2 and 3). Six toy requests served four ways in one memory of
   48 or 64 slots by the live simulator (sim.ts, simulateWaste); the paper's Figure 2 next to our run. */
import { useMemo, useState } from 'react'
import { Fig, Tip } from '../../components/DemoTip'
import { FIG2, LETTERS, WASTE_REQS, rc } from './data'
import { P1, P2 } from './links'
import { simulateWaste, wasteShares, chunkSize, finalStored, type Slot, type WastePolicy } from './sim'
import { Bar, Btn, Field, Info, Keys, More, Part, Seg, Slider, Stack, Stats, Sub, fmt, useInfo, usePlayer } from './ui'

const T = {
  reserve: <><b>Reservation</b>: slots booked for tokens the request will write later. They are used in the end, but nobody else can use them until then.</>,
  internal: <><b>Internal fragmentation</b>: booked slots that the request never fills, because its answer is shorter than the booking.</>,
  external: <><b>External fragmentation</b>: free slots that no request can use, because the next request needs one unbroken piece and the free slots are in small gaps.</>,
  contiguous: <><b>Contiguous</b>: in one unbroken run of memory addresses. Most deep learning code of 2023 needed each tensor to be contiguous.</>,
  maxlen: <><b>Maximum length</b>: the longest sequence the server allows, prompt and answer together. OPT allows 2,048 tokens.</>,
  pow2: <><b>Power of two</b>: 1, 2, 4, 8, 16, 32 ... Orca (Pow2) books the real length rounded up to the next one, so it books at most twice too much.</>,
  oracle: <><b>Oracle</b>: a system that knows each answer&apos;s length in advance. No real server knows it; the paper uses it as a best case.</>,
  block: <><b>Block</b>: a small fixed piece of the KV cache, here a few slots. vLLM books blocks one at a time, only when a request needs one.</>,
  firstfit: <><b>First fit</b>: put the chunk in the first free gap that is large enough, starting from slot 0.</>,
  fcfs: <><b>First come, first served</b>: requests start in the order they arrive. A request that does not fit makes the ones behind it wait.</>,
}

const POL: { v: WastePolicy; label: string; sys: string }[] = [
  { v: 'max', label: 'Book the maximum', sys: 'Orca (Max)' },
  { v: 'pow2', label: 'Round up to a power of two', sys: 'Orca (Pow2)' },
  { v: 'oracle', label: 'Know the length', sys: 'Orca (Oracle)' },
  { v: 'paged', label: 'Blocks on demand', sys: 'vLLM' },
]
const KIND_CLS = { token: 'is-token', reserved: 'is-reserved', internal: 'is-internal', external: 'is-external', free: 'is-free' }

export default function Waste() {
  const [policy, setPolicy] = useState<WastePolicy>('max')
  const [slots, setSlots] = useState(48)
  const [maxLen, setMaxLen] = useState(32)
  const [bs, setBs] = useState(4)
  const reqs = WASTE_REQS
  const runs = useMemo(() => Object.fromEntries(POL.map((p) => [p.v, simulateWaste(reqs, slots, maxLen, bs, p.v)])) as Record<WastePolicy, ReturnType<typeof simulateWaste>>, [reqs, slots, maxLen, bs])
  const frames = runs[policy]
  const [t, setT] = useState(0)
  const ti = Math.min(t, frames.length - 1)
  const f = frames[ti]
  const [playing, setPlaying] = usePlayer(() => { let go = true; setT((x) => { go = x + 1 < frames.length - 1; return Math.min(frames.length - 1, x + 1) }); return go }, 650)
  const [info, bind] = useInfo<string>('Hover or tap a slot to see what it holds.')
  const [pick, setPick] = useState('Hover or tap a part of a bar to read its share.')
  const [hot, setHot] = useState<number | null>(null)

  const nextNeed = f.waiting.length ? (policy === 'paged' ? bs : chunkSize(policy, reqs[f.waiting[0]], maxLen)) : 0
  const gaps = useMemo(() => {
    let best = 0, run = 0
    for (const s of f.slots) { if (s.r === -1) { run++; best = Math.max(best, run) } else run = 0 }
    return best
  }, [f])
  const describe = (s: Slot, i: number) => {
    const L = s.r >= 0 ? LETTERS[s.r] : ''
    if (s.kind === 'token') return `Slot ${i}: request ${L}, token ${s.k + 1}. It holds a key and a value.`
    if (s.kind === 'reserved') return `Slot ${i}: booked by request ${L} for its token ${s.k + 1}, which comes later (reservation).`
    if (s.kind === 'internal') return `Slot ${i}: booked by request ${L} but never used. ${L} stores ${finalStored(reqs[s.r])} tokens in all (internal fragmentation).`
    if (s.kind === 'external') return `Slot ${i}: free, but request ${LETTERS[f.waiting[0]]} needs ${nextNeed} slots in one piece and the largest free gap is ${gaps} (external fragmentation).`
    return `Slot ${i}: free.`
  }
  const booked = f.count.token + f.count.reserved + f.count.internal + f.count.external || 1
  const share = (k: number) => `${fmt((100 * k) / booked, 0)}%`
  const B = policy === 'paged' ? bs : 0
  const state = (r: number) => f.done.includes(r) ? 'done' : f.running.includes(r) ? 'running' : f.waiting.includes(r) ? 'waiting' : 'not here yet'

  return (
    <Part id="vllm-waste" n={2} title="Booked ahead: where the memory goes" lead={<>
      <p>
        Before vLLM, a server kept each request&apos;s cache in one <Tip tip={T.contiguous}>contiguous</Tip> chunk. It booked the chunk when the request
        started, before anyone knew the answer&apos;s length. Serve six requests four ways and watch where the memory goes.
      </p></>}
      more={<>Read more: <More to={`/papers/vllm/vllm-three-kinds-of-waste#figure-3-three-kinds-of-waste`}>Part 2, three kinds of waste</More> and <More to={`/papers/vllm/vllm-where-the-memory-is-wasted#figure-2-in-miniature`}>Part 1, Figure 2 in miniature</More>.</>}>
      <Bar>
        <Field label="How to book memory">
          <Seg label="How to book memory" value={policy} onChange={(v) => { setPolicy(v); setPlaying(false) }} options={POL.map((p) => ({ v: p.v, label: p.label }))} />
        </Field>
        <div className="vllm-demo-row">
          <Field label="Memory"><Seg label="Memory size" value={slots} onChange={setSlots} options={[{ v: 48, label: '48 slots' }, { v: 64, label: '64 slots' }]} /></Field>
          <Field label={<Tip tip={T.maxlen}>Maximum length</Tip>}><Seg label="Maximum length" value={maxLen} onChange={setMaxLen} options={[24, 32, 40].map((v) => ({ v, label: String(v) }))} /></Field>
          {policy === 'paged' && <Field label={<Tip tip={T.block}>Block size</Tip>}><Seg label="Block size" value={bs} onChange={setBs} options={[2, 4, 8].map((v) => ({ v, label: String(v) }))} /></Field>}
        </div>
        <p className="vllm-demo-note">
          {policy === 'max' && <>Each request books {maxLen} slots, the maximum, in the first free gap (<Tip tip={T.firstfit}>first fit</Tip>). This is Orca (Max) in the paper.</>}
          {policy === 'pow2' && <>Each request books its final length rounded up to a <Tip tip={T.pow2}>power of two</Tip>. This is Orca (Pow2).</>}
          {policy === 'oracle' && <>Each request books exactly what it will store, as if an <Tip tip={T.oracle}>oracle</Tip> told the server. This is Orca (Oracle).</>}
          {policy === 'paged' && <>Each request takes one <Tip tip={T.block}>block</Tip> of {bs} slots at a time, anywhere in memory, only when it needs one. This is vLLM.</>}
          {' '}Requests start <Tip tip={T.fcfs}>first come, first served</Tip>.
        </p>
      </Bar>

      <ul className="vllm-demo-reqs" aria-label="The six requests">
        {reqs.map((r, i) => (
          <li key={i} className={`${rc(i)} is-${state(i).replace(/ /g, '-')}${hot === i ? ' is-focus' : ''}`} tabIndex={0}
            onPointerEnter={() => setHot(i)} onPointerLeave={() => setHot(null)} onFocus={() => setHot(i)} onBlur={() => setHot(null)}>
            <i className="demo-swatch vllm-demo-sw" aria-hidden="true" /><b>{LETTERS[i]}</b>
            <span>prompt {r.p}, answer {r.o}, arrives at step {r.at}</span><em>{state(i)}</em>
          </li>
        ))}
      </ul>

      <div className="vllm-demo-controls">
        <Btn onClick={() => { if (ti >= frames.length - 1) setT(0); setPlaying(!playing) }} on={playing}>{playing ? 'Pause' : 'Play'}</Btn>
        <Btn onClick={() => { setPlaying(false); setT(Math.max(0, ti - 1)) }} disabled={ti === 0}>Back</Btn>
        <Btn onClick={() => { setPlaying(false); setT(Math.min(frames.length - 1, ti + 1)) }} disabled={ti >= frames.length - 1}>Next step</Btn>
        <Slider label="Step" value={ti} min={0} max={frames.length - 1} onChange={(v) => { setPlaying(false); setT(v) }} show={`${ti} of ${frames.length - 1}`} />
      </div>
      <Fig n={4} caption={<>The memory at step {ti}, one cell per slot{B ? `, in blocks of ${B}` : ''}. Solid cells hold tokens in their request&apos;s colour.
        Striped cells are booked for later tokens; red cells are booked and never used; crossed cells are free but cannot be used.
        {f.refusedWithRoom && <> Now request {LETTERS[f.waiting[0]]} waits: it needs {nextNeed} slots in one piece, and there are {f.count.external} free slots in gaps of at most {gaps}.</>}</>}>
        <div className={`vllm-demo-mem${B ? ' is-paged' : ''}${hot !== null ? ' has-focus' : ''}`} onPointerLeave={() => setHot(null)} style={{ ['--b' as string]: B || 1 }} role="img" aria-label={`Memory of ${slots} slots at step ${ti}`}>
          {f.slots.map((s, i) => (
            <span key={i} className={`vllm-demo-slot ${KIND_CLS[s.kind]}${s.r >= 0 ? ' ' + rc(s.r) : ''}${B && i % B === 0 ? ' is-bstart' : ''}${s.r >= 0 && s.r === hot ? ' is-focus' : ''}`} tabIndex={0} {...bind(describe(s, i))}
              onPointerOver={() => setHot(s.r >= 0 ? s.r : null)}>
              {s.r >= 0 && (s.k === 0 || (B > 0 && i % B === 0)) ? LETTERS[s.r] : ''}
            </span>
          ))}
        </div>
        <Keys items={[
          { cls: `is-token ${rc(0)}`, label: 'token' },
          { cls: `is-reserved ${rc(0)}`, label: 'reserved', tip: T.reserve },
          { cls: 'is-internal', label: 'internal fragmentation', tip: T.internal },
          { cls: 'is-external', label: 'external fragmentation', tip: T.external },
          { cls: 'is-free', label: 'free' },
        ]} />
        <Info>{info}</Info>
      </Fig>
      <Stats items={[
        { label: 'running', value: f.running.map((r) => LETTERS[r]).join(' ') || 'none' },
        { label: 'waiting', value: f.waiting.map((r) => LETTERS[r]).join(' ') || 'none' },
        { label: 'booked memory holding tokens', value: share(f.count.token), tone: 'good' },
        { label: 'reserved', value: share(f.count.reserved) },
        { label: 'never used', value: share(f.count.internal + f.count.external), tone: 'waste' },
      ]} />

      <Sub>The whole run, four ways</Sub>
      <p>
        The same six requests, served each way from the first step to the last. Each bar adds up the slots of every step: booked or lost, but not plain free memory.
        The paper&apos;s Figure 2 measures the same split on a real server.
      </p>
      <Fig n={5} caption={<>Left: our six requests in {slots} slots (the live simulator). Right: the paper&apos;s Figure 2, OPT-13B on an A100 with real traffic.
        Only 20.4% to 38.2% of the booked memory held tokens before vLLM; vLLM keeps 96.3%. Blocks also finish the work in fewer steps, because more requests fit at once.</>}>
        <div className="vllm-demo-two">
          <div>
            <p className="vllm-demo-figlab">Our run: share of booked memory, and steps to serve all six</p>
            {POL.map((p) => {
              const s = wasteShares(runs[p.v])
              return <Stack key={p.v} label={p.label} note={`${runs[p.v].length} steps`} onPick={(x) => setPick(`${p.label}, our run: ${x}`)} parts={[
                { cls: 'is-good', v: s.token, name: 'tokens' }, { cls: 'is-reserved is-neutral', v: s.reserved, name: 'reserved' },
                { cls: 'is-internal', v: s.internal, name: 'internal fragmentation' }, { cls: 'is-external', v: s.external, name: 'external fragmentation' }]} />
            })}
          </div>
          <div>
            <p className="vllm-demo-figlab">Paper, Figure 2: share of the KV cache memory</p>
            {FIG2.map((p) => (
              <Stack key={p.sys} label={p.sys} onPick={(x) => setPick(`${p.sys}, paper: ${x}`)} parts={[
                { cls: 'is-good', v: p.token, name: 'token states' }, { cls: 'is-reserved is-neutral', v: p.reserved, name: 'reservation' },
                { cls: 'is-internal', v: p.internal, name: 'internal fragmentation' }, { cls: 'is-external', v: p.external, name: 'external fragmentation and others' },
                { cls: 'is-rest', v: p.rest ?? 0, name: 'the rest, not split in the figure' }]} />
            ))}
          </div>
        </div>
        <Keys items={[
          { cls: 'is-good', label: 'tokens' }, { cls: 'is-reserved is-neutral', label: 'reserved', tip: T.reserve },
          { cls: 'is-internal', label: 'internal fragmentation', tip: T.internal }, { cls: 'is-external', label: 'external fragmentation', tip: T.external },
        ]} />
        <Info>{pick}</Info>
      </Fig>
    </Part>
  )
}
