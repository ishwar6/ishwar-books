/* Tab 5: the scheduler (§4.5). A live run of the TypeScript copy of minivllm's Scheduler and engine loop (sim.ts):
   first come, first served, one token per running sequence per step, preemption of the newest request when blocks run
   out, by recomputation (minivllm) or by swapping (the SwapScheduler of code/papers/vllm/demo/make_reference.py).
   The reader can also act by hand: add a request, end one, fork one, and take blocks away (StubEngine's hand controls).
   Hover or pin a request and its row, its blocks, its block table and its line in the timeline light up together.
   The clock is Part 5's step-time fit and swap timings on our laptop (results/part5.json). */
import { useRef, useState } from 'react'
import { Fig, Tip } from '../../components/DemoTip'
import { CLOCK, LETTERS, R, WORKLOADS, rc } from './data'
import { P4, P5, P6 } from './links'
import { StubEngine, cdiv, type Frame, type Policy, type StepRecord } from './sim'
import { Bar, Btn, Field, Info, Keys, LineChart, More, Part, Seg, Slider, Stats, Sub, fmt, fmtInt, usePlayer, type Series } from './ui'

const T = {
  iteration: <><b>Step</b>: one pass of the model for the whole batch. Each running sequence writes one token; each new request gets its prompt read.</>,
  continuous: <><b>Continuous batching</b>: the batch changes at every step. A finished request leaves at once and a waiting one can join, instead of the whole batch waiting for its longest answer.</>,
  fcfs: <><b>First come, first served</b>: the oldest request goes first. New requests start in arrival order, and the newest is the first to be paused.</>,
  preempt: <><b>Preemption</b>: pausing a running request to free its blocks, because the older requests need room for their next tokens.</>,
  recompute: <><b>Recompute</b>: free the paused request&apos;s blocks. When it comes back, one prefill over its prompt and the tokens it already wrote rebuilds its cache.</>,
  swap: <><b>Swap</b>: copy the paused request&apos;s blocks to CPU memory and back later. Nothing is computed again, but every block crosses the link to the CPU twice.</>,
  gang: <><b>All or nothing</b>: a request with several sequences (answers) is paused or resumed as one, because its sequences share blocks.</>,
  throughput: <><b>Throughput</b>: tokens written per second. More requests in the batch means more tokens per step.</>,
  batch: <><b>Batch</b>: the sequences that write a token in this step.</>,
  fork: <><b>Fork</b>: ask for one more answer. The new sequence points at every block of the old one; nothing is copied until one of them writes.</>,
  table: <><b>Block table</b>: one per sequence. Row j says which physical block holds its logical block j.</>,
  ref: <><b>Reference count</b>: how many block tables point at this physical block. Above 1, the block is shared.</>,
  pressure: <><b>Memory pressure</b>: less free memory than the running requests need. Here another job takes blocks from the GPU.</>,
  prefill: <><b>Prefill</b>: the step that reads a whole prompt at once and stores the keys and values of all its tokens.</>,
}

type WK = keyof typeof WORKLOADS
const SPEED = { slow: 800, normal: 320, fast: 90 }
type Cell = { r: number; seqs: string[]; j: number; filled: number; ref: number }
const letter = (r: number) => LETTERS[r % LETTERS.length]
const names = (xs: number[]) => xs.map(letter).join(' ') || 'none'

function cellsOf(f: Frame, B: number) {
  const m = new Map<number, Cell>()
  for (const [sid, blocks] of Object.entries(f.tables)) blocks.forEach((b, j) => {
    const c = m.get(b)
    if (c) { c.ref += 1; c.seqs.push(sid) } else m.set(b, { r: f.owner[sid], seqs: [sid], j, filled: Math.max(0, Math.min(B, f.toks[sid] - j * B)), ref: 1 })
  })
  return m
}

export default function Scheduler() {
  const [wk, setWk] = useState<WK>('arrivals')
  const W = WORKLOADS[wk]
  const B = W.bs
  const minBlocks = Math.max(...W.reqs.map((r) => (r.n ?? 1) * cdiv(r.p + r.o, B) + (r.n ?? 1)))
  const [blocks, setBlocks] = useState(W.blocks)
  const [policy, setPolicy] = useState<Policy>('recompute')
  const [speed, setSpeed] = useState<keyof typeof SPEED>('normal')
  const eng = useRef<StubEngine | null>(null)
  const [, setV] = useState(0)
  const bump = () => setV((x) => x + 1)
  const [err, setErr] = useState<string | null>(null)
  const [view, setView] = useState<number | null>(null) // a past step on screen; null = now
  const [hot, setHot] = useState<number | null>(null)
  const [sel, setSel] = useState<number | null>(null)
  const [hotBlock, setHotBlock] = useState<number | null>(null)
  const [info, setInfo] = useState('Hover or tap a block, a request or a step of the timeline.')
  const [np, setNp] = useState(6), [no, setNo] = useState(12)
  const key = `${wk}/${policy}/${blocks}`
  const made = useRef('')
  if (made.current !== key || !eng.current) { eng.current = new StubEngine(blocks, B, W.reqs, policy, CLOCK); made.current = key }
  const e = eng.current
  const reset = () => { eng.current = new StubEngine(blocks, B, W.reqs, policy, CLOCK); setErr(null); setView(null); setSel(null); bump() }
  const step = () => {
    if (e.done()) return false
    try { e.step(); setErr(null) } catch (x) { setErr((x as Error).message); bump(); return false }
    bump()
    return !e.done()
  }
  const [playing, setPlaying] = usePlayer(step, SPEED[speed])
  const stop = () => setPlaying(false)
  const fresh = () => { stop(); setView(null); setSel(null); setErr(null) }
  const runAll = () => { stop(); setView(null); try { e.run(); setErr(null) } catch (x) { setErr((x as Error).message) } bump() }
  if (typeof window !== 'undefined') (window as unknown as { __vllmSched?: unknown }).__vllmSched = e

  const recs = e.records
  const live = view === null || view >= recs.length
  const frame: Frame = live ? e.frame() : recs[view!]
  const shownStep = live ? e.stepNo : view! + 1 // steps done at the moment on screen
  const cells = cellsOf(frame, B)
  const taken = new Set(frame.taken)
  const focus = hot ?? sel
  const nReq = e.specs.length
  const act = (f: () => void) => { stop(); setView(null); f(); setErr(null); bump() }

  const state = (r: number) => {
    if (frame.running.includes(r)) return 'running'
    if (frame.waiting.includes(r)) return 'waiting'
    if (frame.swapped.includes(r)) return 'in CPU memory'
    const g = e.group(r)
    if (g && g.finishStep !== null && g.finishStep < shownStep) return 'done'
    return 'not here yet'
  }
  const progress = (r: number) => {
    const spec = e.specs[r], g = e.group(r), st = state(r)
    if (st === 'done') return 1
    if (live && g) return Math.max(...g.seqs.map((s) => s.outputLen)) / spec.o
    const sid = Object.keys(frame.owner).find((k) => frame.owner[k] === r)
    return sid ? Math.max(0, frame.toks[sid] + 1 - spec.p) / spec.o : 0
  }
  const sayReq = (r: number) => {
    const spec = e.specs[r], g = e.group(r), st = state(r)
    const held = [...cells.values()].filter((c) => c.r === r).length
    return `Request ${letter(r)}: prompt ${spec.p} tokens, ${spec.o} new tokens${g && g.n > 1 ? ` in each of ${g.n} answers` : ''}, arrives at step ${spec.at ?? 0}. ${st === 'running' ? `Running, holds ${held} block${held === 1 ? '' : 's'}` : st[0].toUpperCase() + st.slice(1)}${g?.finishStep != null && st === 'done' ? `, left at step ${g.finishStep}` : ''}.`
  }
  const sayCell = (b: number) => {
    const c = cells.get(b)
    if (taken.has(b)) return `GPU block ${b}: held by another job. The scheduler cannot use it.`
    if (!c) return `GPU block ${b} is free.`
    return `GPU block ${b}: request ${letter(c.r)}, logical block ${c.j}, ${c.filled} of ${B} slots filled, reference count ${c.ref}${c.ref > 1 ? ` (${c.ref} answers share it)` : ''}.`
  }
  const sayStep = (r: StepRecord) => `Step ${r.step}: ${r.written} tokens written; running ${names(r.running)}; waiting ${names(r.waiting)}${r.swapped.length ? `; in CPU memory ${names(r.swapped)}` : ''}; ${r.free} free blocks${r.preempted.length ? `; preempted ${names(r.preempted)}` : ''}${r.finished.length ? `; ${names(r.finished)} finished` : ''}.`
  const hover = (r: number | null, b: number | null, text?: string) => { setHot(r); setHotBlock(b); if (text) setInfo(text) }
  const reqProps = (r: number) => ({
    onPointerEnter: () => hover(r, null, sayReq(r)), onPointerLeave: () => hover(null, null), onFocus: () => hover(r, null, sayReq(r)), onBlur: () => hover(null, null),
  })

  // ---- counters
  const done = recs.slice(0, live ? recs.length : view! + 1)
  const last: StepRecord | undefined = done.at(-1)
  const written = done.reduce((a, r) => a + r.written, 0)
  const busy = done.filter((r) => r.written > 0)
  const meanBatch = busy.length ? busy.reduce((a, r) => a + r.decode + r.prefill.length, 0) / busy.length : 0
  const ms = done.reduce((a, r) => a + r.ms, 0)
  const secs = (live ? e.elapsed : ms) / 1000
  const recomputed = done.reduce((a, r) => a + r.recomputed, 0)
  const preemptions = done.reduce((a, r) => a + r.preempted.length, 0) + e.manual.filter((m) => m.kind === 'take' && m.step <= shownStep).reduce((a, m) => a + (m.out?.length ?? 0), 0)
  const finished = Array.from({ length: nReq }, (_, r) => r).filter((r) => state(r) === 'done').length

  // ---- events, newest first
  const events: { step: number; text: string; bad?: boolean }[] = []
  for (const r of done) {
    for (const p of r.preempted) events.push({ step: r.step, bad: true, text: `No free block for the older requests: ${letter(p)}, the newest, is preempted${policy === 'swap' ? ' and its blocks go to CPU memory' : ' and its blocks are freed'}.` })
    for (const p of r.swappedIn) events.push({ step: r.step, text: `${letter(p)} comes back from CPU memory.` })
    for (const [p, n] of r.prefill) {
      const pl = e.specs[p].p
      events.push({ step: r.step, text: n > pl ? `${letter(p)} comes back: one prefill computes ${n} tokens again (${pl} prompt + ${n - pl} written).` : `${letter(p)} starts: prefill of ${n} tokens.` })
    }
    for (const p of r.finished) events.push({ step: r.step, text: `${letter(p)} wrote its last token. Its blocks are free at once.` })
  }
  for (const m of e.manual) if (m.step <= shownStep) events.push({
    step: m.step, bad: m.kind === 'take' && !!m.out?.length,
    text: m.kind === 'add' ? `You added request ${letter(m.r!)}.` : m.kind === 'end' ? `You ended request ${letter(m.r!)}. Its blocks are free.`
      : m.kind === 'fork' ? `You forked request ${letter(m.r!)}: the new answer shares all its blocks.`
        : m.kind === 'take' ? `Another job took ${m.n} blocks${m.out?.length ? `; ${names(m.out)} had to be preempted` : ''}.` : `The other job gave ${m.n} blocks back.`,
  })
  events.sort((a, b) => b.step - a.step)

  // ---- timeline geometry
  const N = Math.max(40, recs.length)
  const track = useRef<HTMLDivElement>(null)
  const colAt = (ev: { clientX: number }) => {
    const box = track.current!.getBoundingClientRect()
    return Math.max(0, Math.min(N - 1, Math.floor(((ev.clientX - box.left) / box.width) * N)))
  }
  const cursor = live ? (recs.length ? recs.length - 1 : null) : view
  const focusSeqs = focus === null ? [] : Object.keys(frame.owner).filter((k) => frame.owner[k] === focus)
  const cpuList = frame.cpu.flatMap(([r, n]) => Array.from({ length: n }, () => r))
  const atStart = e.stepNo === 0 && !e.manual.length

  return (
    <Part id="vllm-sched" n={5} title="The scheduler, live" lead={<>
      <p>
        Requests arrive, wait in a queue, run together one token per <Tip tip={T.iteration}>step</Tip>, and leave. The batch changes at every step
        (<Tip tip={T.continuous}>continuous batching</Tip>). Press Play, then add a request, fork one, or take blocks away and watch who gets paused.
      </p></>}
      more={<>Read more: <More to={`/papers/vllm/vllm-when-memory-runs-out#when-memory-runs-out`}>Part 4, when memory runs out</More> and <More to={`/papers/vllm/vllm-scheduler-and-engine#scheduling-and-preemption`}>Part 6, scheduling and preemption in code</More>.</>}>
      <Bar>
        <div className="vllm-demo-row">
          <Field label="Requests"><Seg label="Workload" value={wk} onChange={(v) => { fresh(); setWk(v); setBlocks(WORKLOADS[v].blocks) }}
            options={(Object.keys(WORKLOADS) as WK[]).map((k) => ({ v: k, label: WORKLOADS[k].label }))} /></Field>
          <Field label={<Tip tip={T.preempt}>When blocks run out</Tip>}><Seg label="Preemption" value={policy} onChange={(v) => { fresh(); setPolicy(v) }}
            options={[{ v: 'recompute', label: 'Recompute' }, { v: 'swap', label: 'Swap to CPU' }]} /></Field>
          <Slider label="GPU blocks" value={blocks} min={minBlocks} max={40} onChange={(v) => { fresh(); setBlocks(v) }} show={`${blocks} × ${B} slots`} />
        </div>
        <p className="vllm-demo-note">{W.note[0].toUpperCase() + W.note.slice(1)}. The order is <Tip tip={T.fcfs}>first come, first served</Tip>. {policy === 'recompute'
          ? <><Tip tip={T.recompute}>Recompute</Tip> throws a paused request&apos;s cache away.</> : <><Tip tip={T.swap}>Swap</Tip> keeps a paused request&apos;s cache in CPU memory.</>} A
          request with several answers is paused <Tip tip={T.gang}>all or nothing</Tip>. A change in this box starts the run again.</p>
      </Bar>

      <div className="vllm-demo-transport" role="group" aria-label="Run the scheduler">
        <Btn onClick={() => { if (e.done()) reset(); setView(null); setPlaying(!playing) }} on={playing} primary>{playing ? 'Pause' : e.done() ? 'Play again' : 'Play'}</Btn>
        <Btn onClick={() => { stop(); setView(null); step() }} disabled={e.done()}>Step</Btn>
        <Btn onClick={runAll} disabled={e.done()}>Run to the end</Btn>
        <Btn onClick={() => { stop(); reset() }} disabled={atStart}>Reset</Btn>
        <Seg label="Speed" value={speed} onChange={setSpeed} options={[{ v: 'slow', label: 'Slow' }, { v: 'normal', label: 'Normal' }, { v: 'fast', label: 'Fast' }]} />
        <span className="vllm-demo-phase">{live ? (e.done() ? `Done after ${e.stepNo} steps` : `Step ${e.stepNo}`) : `Looking back at step ${view}`}</span>
        {!live && <Btn onClick={() => setView(null)}>Back to now</Btn>}
      </div>
      {err && <p className="vllm-demo-warn" role="alert">The run stopped: {err}. {e.taken.length ? 'Give the blocks back, or end a request.' : 'Give the GPU more blocks, or end a request.'}</p>}

      <div className={`vllm-demo-lab${hot !== null ? ' has-focus' : ''}`}>
        <section className="vllm-demo-panel" aria-label="Requests">
          <h3 className="vllm-demo-panelhead">Requests <small>hover to follow one, click to pin it</small></h3>
          <ul className="vllm-demo-queue">
            {Array.from({ length: nReq }, (_, r) => {
              const st = state(r), g = e.group(r)
              return (
                <li key={r} className={`${rc(r)} is-${st.replace(/ /g, '-')}${focus === r ? ' is-focus' : ''}${sel === r ? ' is-pinned' : ''}`} {...reqProps(r)}>
                  <button type="button" className="vllm-demo-qmain" aria-pressed={sel === r} onClick={() => { setSel(sel === r ? null : r); setInfo(sayReq(r)) }}>
                    <b className="vllm-demo-badge">{letter(r)}</b>
                    <span className="vllm-demo-qtext"><em>{st === 'not here yet' ? `arrives at step ${e.specs[r].at ?? 0}` : st}{g && g.n > 1 ? `, ${g.n} answers` : ''}</em>
                      <span className="vllm-demo-prog"><i style={{ width: `${Math.min(100, 100 * progress(r))}%` }} /></span></span>
                  </button>
                  <span className="vllm-demo-qacts">
                    <button type="button" className="vllm-demo-mini" disabled={!live || st !== 'running'} onClick={() => act(() => { e.forkRequest(r); setSel(r) })} aria-label={`Fork request ${letter(r)}`}>Fork</button>
                    <button type="button" className="vllm-demo-mini" disabled={!live || st === 'done' || st === 'not here yet'} onClick={() => act(() => e.endRequest(r))} aria-label={`End request ${letter(r)}`}>End</button>
                  </span>
                </li>
              )
            })}
          </ul>
          <div className="vllm-demo-add">
            <Slider label="Prompt" value={np} min={2} max={24} onChange={setNp} />
            <Slider label="Answer" value={no} min={2} max={32} onChange={setNo} />
            <Btn onClick={() => act(() => { const id = e.addRequest(np, no); setSel(id) })} disabled={!live || nReq >= LETTERS.length || cdiv(np + no, B) + 1 > blocks - e.taken.length}>Add a request</Btn>
          </div>
          <p className="vllm-demo-note"><Tip tip={T.fork}>Fork</Tip> asks a running request for one more answer. End closes a request, as a user who leaves the page.</p>
        </section>

        <section className="vllm-demo-panel is-main" aria-label="GPU memory">
          <Fig n={14} caption={<>The GPU memory {live ? 'now' : `after step ${view}`}: {blocks} blocks of {B} slots. A block takes the colour of its request and fills from the
            bottom as tokens arrive. Stripes and a count mark a block that several answers share. Watch a request lose all its blocks at once when it is preempted.</>}>
            <div className="vllm-demo-maphead">
              <span className="vllm-demo-figlab">GPU memory <small>{frame.free} of {blocks} blocks free</small></span>
              <span className="vllm-demo-mapacts">
                <button type="button" className="vllm-demo-mini" disabled={!live || blocks - e.taken.length <= 2} onClick={() => act(() => e.takeBlocks(2))}>Take 2 blocks away</button>
                <button type="button" className="vllm-demo-mini" disabled={!live || !e.taken.length} onClick={() => act(() => e.giveBlocks())}>Give them back</button>
              </span>
            </div>
            <div className="vllm-demo-gpublocks" role="group" aria-label="GPU blocks">
              {Array.from({ length: blocks }, (_, b) => {
                const c = cells.get(b), tk = taken.has(b)
                return (
                  <span key={b} tabIndex={0} role="img" aria-label={sayCell(b)}
                    className={`vllm-demo-gblock${c ? ' ' + rc(c.r) : tk ? ' is-taken' : ' is-freeblock'}${c && c.ref > 1 ? ' is-sharedmark' : ''}${c && c.r === focus ? ' is-focus' : ''}${hotBlock === b ? ' is-hl' : ''}`}
                    onPointerEnter={() => hover(c ? c.r : null, b, sayCell(b))} onPointerLeave={() => hover(null, null)}
                    onFocus={() => hover(c ? c.r : null, b, sayCell(b))} onBlur={() => hover(null, null)}
                    onClick={() => { setInfo(sayCell(b)); if (c) setSel(sel === c.r ? null : c.r) }}>
                    <i style={{ height: `${c ? (100 * c.filled) / B : 0}%` }} />
                    <small>{c ? letter(c.r) : tk ? '×' : ''}</small>
                    <u>{b}</u>
                    {c && c.ref > 1 && <em>×{c.ref}</em>}
                  </span>
                )
              })}
            </div>
            {policy === 'swap' && (
              <>
                <p className="vllm-demo-figlab">CPU memory <small>{cpuList.length} blocks now, at most {e.scheduler.cpuMax} in this run</small></p>
                <div className="vllm-demo-gpublocks is-cpu" aria-label="Blocks in CPU memory">
                  {cpuList.length ? cpuList.map((r, i) => <span key={i} className={`vllm-demo-gblock is-full ${rc(r)}${r === focus ? ' is-focus' : ''}`}
                    onPointerEnter={() => hover(r, null, `A block of request ${letter(r)}, waiting in CPU memory.`)} onPointerLeave={() => hover(null, null)}><small>{letter(r)}</small></span>)
                    : <span className="vllm-demo-empty">No block is swapped out.</span>}
                </div>
              </>
            )}
            <Keys items={[{ cls: `is-token ${rc(0)}`, label: 'a block of request A, and so on' }, { cls: 'is-shared', label: 'shared by several answers' },
              { cls: 'is-unused', label: 'held by another job' }, { cls: 'is-free', label: 'free block' }]} />
            <Info>{info}</Info>
          </Fig>
          <div className="vllm-demo-tablebox" aria-live="polite">
            <h3 className="vllm-demo-panelhead">{focus === null ? <>Block table</> : <>Block table of request <b className={`vllm-demo-badge ${rc(focus)}`}>{letter(focus)}</b></>}</h3>
            {focus === null ? <p className="vllm-demo-empty">Hover or pin a request to see its <Tip tip={T.table}>block table</Tip> here.</p>
              : !focusSeqs.length ? <p className="vllm-demo-empty">Request {letter(focus)} is {state(focus)}. It holds no GPU block.</p>
                : <div className="vllm-demo-tables">{focusSeqs.map((sid, k) => (
                  <table key={sid} className={`vllm-demo-btable ${rc(focus)}`}>
                    <caption>{focusSeqs.length > 1 ? `answer ${k + 1}, ` : ''}{frame.toks[sid]} tokens stored</caption>
                    <thead><tr><th>logical</th><th>physical</th><th>filled</th><th>refs</th></tr></thead>
                    <tbody>{frame.tables[sid].map((b, j) => (
                      <tr key={j} className={hotBlock === b ? 'is-hl' : ''} onPointerEnter={() => setHotBlock(b)} onPointerLeave={() => setHotBlock(null)}>
                        <td>{j}</td><td>{b}</td><td>{Math.max(0, Math.min(B, frame.toks[sid] - j * B))}/{B}</td><td>{cells.get(b)?.ref ?? 1}</td>
                      </tr>
                    ))}</tbody>
                  </table>
                ))}</div>}
            {focus !== null && focusSeqs.length > 0 && <p className="vllm-demo-note">The last column is the <Tip tip={T.ref}>reference count</Tip>. Point at a row to find its block in the map.</p>}
          </div>
        </section>
      </div>

      <Stats items={[
        { label: 'steps done', value: shownStep },
        { label: <>sequences in the <Tip tip={T.batch}>batch</Tip></>, value: last ? last.decode + last.prefill.length : 0 },
        { label: 'mean batch', value: fmt(meanBatch, 1) },
        { label: 'requests done', value: `${finished} of ${nReq}` },
        { label: <Tip tip={T.preempt}>preemptions</Tip>, value: preemptions, tone: preemptions ? 'waste' : undefined },
        policy === 'recompute' ? { label: 'tokens computed again', value: fmtInt(recomputed) } : { label: 'blocks moved out and in', value: `${done.reduce((a, r) => a + r.swapOut, 0)} + ${done.reduce((a, r) => a + r.swapIn, 0)}` },
        { label: 'tokens written', value: fmtInt(written) },
        { label: <>laptop <Tip tip={T.throughput}>throughput</Tip></>, value: secs ? `${fmtInt(written / secs)} tokens/s` : 'none yet', tone: 'good' },
      ]} />

      <Fig n={15} caption={<>The run so far, one line per request. A thin line is waiting, a bar is a step that wrote a token, and a tall bar is a
        <Tip tip={T.prefill}> prefill</Tip> (a start, or a return that computes a cache again). A faint band is time in CPU memory, and a red mark is a preemption.
        The bottom line shows the blocks in use. Click a step to see the memory as it was. The clock is Part 5&apos;s fit to OPT-125M on our laptop
        ({fmt(1000 * R.step.a, 2)} ms per step plus a little per sequence and per stored token): {fmt(secs, 2)} s so far.</>}>
        {recs.length === 0 ? <p className="vllm-demo-empty is-tall">Nothing has run yet. Press Play or Step.</p> : (
          <div className={`vllm-demo-gantt${hot !== null ? ' has-focus' : ''}`}>
            <div className="vllm-demo-glabels">
              {Array.from({ length: nReq }, (_, r) => <b key={r} className={`vllm-demo-badge ${rc(r)}${focus === r ? ' is-focus' : ''}`} {...reqProps(r)} onClick={() => setSel(sel === r ? null : r)}>{letter(r)}</b>)}
              <span>used</span>
            </div>
            <div className="vllm-demo-gtracks" ref={track} role="slider" tabIndex={0} aria-label="Step shown" aria-valuemin={0} aria-valuemax={recs.length - 1} aria-valuenow={cursor ?? 0}
              onPointerMove={(ev) => { const i = colAt(ev); if (recs[i]) setInfo(sayStep(recs[i])) }}
              onClick={(ev) => { const i = colAt(ev); if (recs[i]) { stop(); setView(i === recs.length - 1 ? null : i); setInfo(sayStep(recs[i])) } }}
              onKeyDown={(ev) => {
                if (ev.key !== 'ArrowLeft' && ev.key !== 'ArrowRight') return
                ev.preventDefault(); stop()
                const i = Math.max(0, Math.min(recs.length - 1, (cursor ?? 0) + (ev.key === 'ArrowLeft' ? -1 : 1)))
                setView(i === recs.length - 1 ? null : i); setInfo(sayStep(recs[i]))
              }}>
              {Array.from({ length: nReq }, (_, r) => (
                <svg key={r} className={`vllm-demo-grow-line ${rc(r)}${focus === r ? ' is-focus' : ''}`} viewBox={`0 0 ${N} 10`} preserveAspectRatio="none" aria-hidden="true"
                  onPointerEnter={() => setHot(r)} onPointerLeave={() => setHot(null)}>
                  {recs.map((x, i) => {
                    const pre = x.preempted.includes(r)
                    const body = x.ran.includes(r) ? (x.prefill.some(([q]) => q === r) ? <rect className="is-run" x={i + 0.06} y={0} width={0.88} height={10} /> : <rect className="is-run" x={i + 0.06} y={2.5} width={0.88} height={5} />)
                      : x.swapped.includes(r) ? <rect className="is-swap" x={i} y={2.5} width={1} height={5} />
                        : x.waiting.includes(r) ? <rect className="is-wait" x={i} y={4.4} width={1} height={1.2} /> : null
                    return (body || pre) && <g key={i}>{body}{pre && <rect className="is-pre" x={i + 0.2} y={0} width={0.6} height={10} />}</g>
                  })}
                </svg>
              ))}
              <svg className="vllm-demo-grow-line is-used" viewBox={`0 0 ${N} 10`} preserveAspectRatio="none" aria-hidden="true">
                {recs.map((x, i) => <rect key={i} x={i + 0.06} y={10 - (10 * x.held) / blocks} width={0.88} height={(10 * x.held) / blocks} />)}
              </svg>
              {cursor !== null && <i className="vllm-demo-gcursor" style={{ left: `${(100 * (cursor + 0.5)) / N}%` }} />}
            </div>
            <div className="vllm-demo-gaxis" aria-hidden="true">
              {Array.from({ length: 5 }, (_, k) => Math.round((k * N) / 4)).map((s) => <span key={s} style={{ left: `${(100 * s) / N}%` }}>{s}</span>)}
            </div>
          </div>
        )}
        {recs.length > 1 && (
          <div className="vllm-demo-scrub">
            <Slider label="Step shown" value={live ? recs.length - 1 : view!} min={0} max={recs.length - 1}
              onChange={(v) => { stop(); setView(v === recs.length - 1 ? null : v); setInfo(sayStep(recs[v])) }} show={live ? `${recs.length - 1}, now` : `${view}`} />
          </div>
        )}
        <Keys items={[{ cls: 'is-gk-run', label: 'wrote a token' }, { cls: 'is-gk-prefill', label: 'prefill' }, { cls: 'is-gk-wait', label: 'waiting' },
          ...(policy === 'swap' ? [{ cls: 'is-gk-swap', label: 'in CPU memory' }] : []), { cls: 'is-gk-pre', label: 'preempted', tip: T.preempt }]} />
      </Fig>

      <div className="vllm-demo-logbox">
        <h3 className="vllm-demo-panelhead">What happened <small>newest first</small></h3>
        {events.length === 0 ? <p className="vllm-demo-empty">No event yet.</p> : (
          <ol className="vllm-demo-log" aria-label="Events">
            {events.slice(0, 7).map((x, i) => <li key={`${events.length - i}`} className={x.bad ? 'is-bad' : ''}><span>step {x.step}</span>{x.text}</li>)}
          </ol>
        )}
      </div>
      {wk === 'part6' && policy === 'recompute' && blocks === 12 && !e.manual.length && <p className="vllm-demo-note">With these settings this is the run of Part 6 on the real OPT-125M: 138 steps and 7 preemptions. Requests 0 to 5 there are A to F here.</p>}
      {e.taken.length > 0 && <p className="vllm-demo-note">You made <Tip tip={T.pressure}>memory pressure</Tip> by hand: another job holds {e.taken.length} blocks.</p>}

      <Sub>Swap or recompute?</Sub>
      <p>Both ways give the same answers. They differ in cost, and the cost depends on the block size.</p>
      <SwapChart />
    </Part>
  )
}

function SwapChart() {
  const S = R.swap.blocks as Record<string, { out: number; in: number }>
  const sizes = Object.keys(S).map(Number)
  const [pick, setPick] = useState<[string, number] | null>(null)
  const series: Series[] = [
    { name: 'swap out and in', cls: 'is-base', points: sizes.map((b) => [b, S[String(b)].out + S[String(b)].in]), label: 'swap' },
    { name: 'recompute', cls: 'is-vllm', points: sizes.map((b) => [b, R.swap.recompute_ms]), label: 'recompute' },
  ]
  const p = pick ? series.find((s) => s.name === pick[0])!.points[pick[1]] : null
  return (
    <Fig n={16} caption={<>Figure 19 of the paper, rebuilt in <More to={`/papers/vllm/vllm-ablations-and-limits#recompute-or-swap`}>Part 5</More> on our laptop. We move the {fmt(R.swap.kv_mb, 1)} MB cache of a
      1,024-token prompt of OPT-125M out of the GPU and back, block by block. One prefill that rebuilds it takes {fmt(R.swap.recompute_ms, 1)} ms. Each copy has a fixed
      start-up cost, so small blocks make swapping slow. Both axes are logarithmic.</>}>
      <LineChart aria="Time to swap a cache out and in, and to recompute it, against the block size" series={series} logX logY yMin={10} yMax={20000}
        xTicks={sizes} yTicks={[10, 100, 1000, 10000]} xLabel="block size (tokens)" yLabel="ms" fmtX={String} fmtY={(v) => fmtInt(v)}
        picked={pick} onPick={(s, i) => setPick([s.name, i])} />
      <Info>{p ? `Block size ${p[0]}: ${pick![0]} takes ${fmt(p[1], 1)} ms.` : 'Hover or tap a point.'}</Info>
    </Fig>
  )
}
