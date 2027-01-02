/* Tab 4: sharing blocks (§4.4). Parallel sampling and a shared prefix run live on the TypeScript BlockManager; beam
   search replays the parent of every beam from the real run of Part 4 (results/part4.json, fig9). The savings chart
   puts the paper's Figure 15 next to our Part 4 runs. */
import { useMemo, useState, type ReactNode } from 'react'
import { Fig, Tip } from '../../components/DemoTip'
import { FIG15, R, SHAREGPT_SAVING, rc } from './data'
import { COLAB, P4, P5, P6 } from './links'
import { BlockManager, type SeqId } from './sim'
import { Bar, Bars, Btn, Field, Info, Keys, More, Part, Seg, Slider, Stats, Sub, fmt, useInfo, usePlayer } from './ui'

const T = {
  parallel: <><b>Parallel sampling</b>: one prompt, several different answers, picked at random. Code assistants show a few answers this way.</>,
  beam: <><b>Beam search</b>: keep the k most likely answers so far (the beams). At each step every beam may split into several, and the weakest are dropped.</>,
  prefix: <><b>Shared prefix</b>: a long start that many prompts have in common, such as instructions and examples. Its cache can be computed once.</>,
  ref: <><b>Reference count</b>: how many block tables point at a physical block. The block is free again only when the count falls to 0.</>,
  cow: <><b>Copy-on-write</b>: when a sequence would write into a block that others share, it first copies the block and writes into its own copy.</>,
  fork: <><b>Fork</b>: make a new sequence that points at all the blocks of an old one. Nothing is copied; the reference counts go up by one.</>,
  saving: <><b>Memory saving</b>: blocks saved by sharing, divided by the blocks needed without sharing (the paper&apos;s definition, §6.3).</>,
}

type View = { tables: { id: SeqId; blocks: number[]; tokens: number }[]; ref: number[]; held: number; unshared: number; B: number }
const snap = (bm: BlockManager, ids: SeqId[]): View => ({
  tables: ids.filter((i) => bm.tables.has(i)).map((i) => ({ id: i, blocks: [...bm.tables.get(i)!.blocks], tokens: bm.tables.get(i)!.numTokens })),
  ref: [...bm.allocator.refCount], held: bm.blocksHeld(), unshared: bm.blocksWithoutSharing(), B: bm.blockSize,
})

/** Rows of block tables and the physical blocks they point at, with reference counts. Hover a row or a block and the
 *  other side lights up: a row shows its blocks, a block shows every row that points at it. */
function Shared({ v, names, prefixBlocks = 0, setInfo, total = 8, actions, col }: {
  v: View; names: string[]; prefixBlocks?: number; setInfo: (s: string) => void; total?: number; actions?: (i: number) => ReactNode; col?: (i: number) => number
}) {
  const c = (i: number) => rc(col ? col(i) : i)
  const [hb, setHb] = useState<number | null>(null)
  const [hs, setHs] = useState<number | null>(null)
  const owners = new Map<number, number[]>()
  v.tables.forEach((t, i) => t.blocks.forEach((b) => owners.set(b, [...(owners.get(b) ?? []), i])))
  const top = Math.max(-1, ...owners.keys()) + 1
  const say = (b: number) => {
    const o = owners.get(b) ?? []
    const r = v.ref[b]
    const t = v.tables[o[0]], j = t ? t.blocks.indexOf(b) : -1
    const filled = t ? Math.min(v.B, t.tokens - j * v.B) : 0
    return o.length === 0 ? `Physical block ${b} is free.`
      : `Physical block ${b}: logical block ${j} of ${o.map((i) => names[i]).join(', ')}; reference count ${r}${prefixBlocks && r > o.length ? ` (the cached prefix holds it too)` : ''}. ${filled} of ${v.B} slots filled.`
  }
  const on = (b: number) => ({
    onPointerEnter: () => { setHb(b); setInfo(say(b)) }, onPointerLeave: () => setHb(null), onFocus: () => { setHb(b); setInfo(say(b)) }, onBlur: () => setHb(null), onClick: () => setInfo(say(b)),
  })
  const lit = hb !== null || hs !== null
  return (
    <div className={`vllm-demo-share${lit ? ' has-focus' : ''}`}>
      <div className="vllm-demo-sharerows">
        <p className="vllm-demo-figlab">Block tables <small>logical blocks, left to right</small></p>
        {v.tables.length === 0 && <p className="vllm-demo-empty">Every sequence has ended. All blocks are free.</p>}
        {v.tables.map((t, i) => (
          <div key={String(t.id)} className={`vllm-demo-lrow ${c(i)}${hs === i ? ' is-focus' : ''}`} onPointerEnter={() => setHs(i)} onPointerLeave={() => setHs(null)}>
            <b className="vllm-demo-seqname">{names[i]}</b>
            <div className="vllm-demo-lblocks">
              {t.blocks.map((b, j) => (
                <span key={j} className={`vllm-demo-chip${v.ref[b] > 1 ? ' is-shared' : ''}${hb === b || hs === i ? ' is-focus' : ''}`} tabIndex={0} {...on(b)}>
                  <i style={{ width: `${(100 * Math.min(v.B, t.tokens - j * v.B)) / v.B}%` }} />
                  <span>{b}</span>{v.ref[b] > 1 && <small>×{v.ref[b]}</small>}
                </span>
              ))}
              {actions && <span className="vllm-demo-rowacts">{actions(i)}</span>}
            </div>
          </div>
        ))}
      </div>
      <div>
        <p className="vllm-demo-figlab">Physical blocks <small>the number at the top right is the reference count</small></p>
        <div className="vllm-demo-physgrid" aria-label="Physical blocks">
          {Array.from({ length: Math.max(top, total) }, (_, b) => {
            const o = owners.get(b) ?? []
            return (
              <span key={b} className={`vllm-demo-phys${o.length ? (v.ref[b] > 1 ? ' is-shared' : ' ' + c(o[0])) : ' is-freeblock'}${hb === b || (hs !== null && o.includes(hs)) ? ' is-focus' : ''}`} tabIndex={0} {...on(b)}>
                <b>{b}</b>
                {v.ref[b] > 1 && <small>×{v.ref[b]}</small>}
                {v.ref[b] > 1 && <span className="vllm-demo-dots">{o.map((i) => <i key={i} className={c(i)} />)}</span>}
              </span>
            )
          })}
        </div>
      </div>
    </div>
  )
}

/** The reader forks, writes and ends sequences by hand on the real BlockManager; every click is replayed from the start. */
type Op = { t: 'fork' | 'write' | 'end'; s: number }
const HAND = { blocks: 16, B: 4, prompt: 6, max: 6 }
function Hand() {
  const [ops, setOps] = useState<Op[]>([])
  const sim = useMemo(() => {
    const bm = new BlockManager(HAND.blocks, HAND.B)
    bm.allocate(0, HAND.prompt)
    let alive = [0], next = 1, copies = 0, last = `One request with a prompt of ${HAND.prompt} tokens holds 2 blocks. Fork it to ask for a second answer.`
    for (const op of ops) {
      if (op.t === 'fork') {
        bm.fork(op.s, next); alive.push(next)
        last = `Fork: answer ${next + 1} points at every block of answer ${op.s + 1}. No block was copied; each reference count went up by 1.`
        next++
      } else if (op.t === 'end') {
        const before = bm.allocator.numFree
        bm.free(op.s); alive = alive.filter((x) => x !== op.s)
        last = `Answer ${op.s + 1} ended. Each of its blocks lost one reference; ${bm.allocator.numFree - before} block${bm.allocator.numFree - before === 1 ? ' is' : 's are'} free again.`
      } else {
        const t = bm.tables.get(op.s)!, nb = t.blocks.length
        bm.appendSlot(op.s)
        if (bm.copies.length) { const [a, b] = bm.copies[0]; copies++; last = `Copy-on-write: block ${a} is shared, so answer ${op.s + 1} copied it to block ${b} and wrote there. Block ${a} lost one reference.` }
        else if (t.blocks.length > nb) last = `Answer ${op.s + 1} had a full last block, so it took a new block, block ${t.blocks.at(-1)}.`
        else last = `Answer ${op.s + 1} wrote into its own last block, block ${t.blocks.at(-1)}. Nobody shares it, so no copy is needed.`
        bm.copies = []
      }
    }
    return { bm, alive, copies, last, view: snap(bm, alive) }
  }, [ops])
  const [info, , setInfo] = useInfo<string>('Hover or tap a block to see who points at it.')
  const { bm, alive, view: v } = sim
  const names = alive.map((s) => `answer ${s + 1}`)
  const full = (s: number) => bm.needsBlock(s) && bm.allocator.numFree === 0
  const total = alive.length + ops.filter((o) => o.t === 'end').length
  return (
    <>
      <div className="vllm-demo-controls">
        <Btn onClick={() => setOps(ops.slice(0, -1))} disabled={!ops.length}>Undo</Btn>
        <Btn onClick={() => setOps([])} disabled={!ops.length}>Start again</Btn>
        <span className="vllm-demo-phase">{ops.length} action{ops.length === 1 ? '' : 's'}</span>
      </div>
      <p className="vllm-demo-event" aria-live="polite">{sim.last}</p>
      <Fig n={9} caption={<>A memory of {HAND.blocks} blocks of {HAND.B} slots, run by the block manager of the series. Each row is the block table of one answer; the number in
        a chip is the physical block. <Tip tip={T.fork}>Fork</Tip> an answer, then write a token to each copy. The first write into a shared, partly filled block makes a
        copy (<Tip tip={T.cow}>copy-on-write</Tip>); full shared blocks stay shared for good.</>}>
        <Shared v={v} names={names} setInfo={setInfo} total={HAND.blocks} col={(i) => alive[i]} actions={(i) => {
          const s = alive[i]
          return <>
            <button type="button" className="vllm-demo-mini" disabled={full(s)} onClick={() => setOps([...ops, { t: 'write', s }])}>Write a token</button>
            <button type="button" className="vllm-demo-mini" disabled={total >= HAND.max} onClick={() => setOps([...ops, { t: 'fork', s }])}>Fork</button>
            <button type="button" className="vllm-demo-mini" onClick={() => setOps([...ops, { t: 'end', s }])}>End</button>
          </>
        }} />
        <Keys items={[{ cls: 'is-shared', label: 'shared block', tip: T.ref }, { cls: `is-token ${rc(0)}`, label: 'block of one answer' }, { cls: 'is-free', label: 'free block' }]} />
        <Info>{info}</Info>
      </Fig>
      <Stats items={[
        { label: 'blocks used, shared', value: v.held, tone: 'good' },
        { label: 'blocks without sharing', value: v.unshared },
        { label: <Tip tip={T.saving}>memory saved</Tip>, value: v.unshared ? `${fmt(100 * (1 - v.held / v.unshared), 1)}%` : 'none' },
        { label: 'copies so far', value: sim.copies },
      ]} />
    </>
  )
}

function Sampling() {
  const [n, setN] = useState(4)
  const [P, setP] = useState(7)
  const [B, setB] = useState(4)
  const [step, setStep] = useState(0)
  const TOK = 24 // tokens per answer, as in Figure 8's run of Part 4
  const sim = useMemo(() => {
    const bm = new BlockManager(256, B)
    const ids = Array.from({ length: n }, (_, i) => `s${i}`)
    bm.allocate('p', P)
    ids.forEach((s) => bm.fork('p', s))
    bm.free('p')
    const views = [snap(bm, ids)], log: string[] = ['Prefill: the prompt is stored once; each sample forks it.']
    let cows = 0
    const cowAt = [0]
    for (let t = 1; t < TOK; t++) {
      ids.forEach((s) => bm.appendSlot(s))
      if (bm.copies.length) log.push(`Step ${t}: ${bm.copies.map(([a, b]) => `block ${a} copied to block ${b}`).join(', ')}.`)
      cows += bm.copies.length
      cowAt.push(cows)
      bm.copies = []
      views.push(snap(bm, ids))
    }
    return { views, log, cowAt }
  }, [n, P, B])
  const s = Math.min(step, sim.views.length - 1)
  const v = sim.views[s]
  const [playing, setPlaying] = usePlayer(() => { let go = true; setStep((x) => { go = x + 1 < sim.views.length - 1; return Math.min(sim.views.length - 1, x + 1) }); return go }, 600)
  const [info, , setInfo] = useInfo<string>('Hover or tap a block to see who points at it.')
  const names = Array.from({ length: n }, (_, i) => `sample ${i + 1}`)
  const isFig8 = n === 4 && P === 7 && B === 4
  return (
    <>
      <Bar>
        <div className="vllm-demo-row">
          <Slider label="Samples" value={n} min={2} max={6} onChange={(x) => { setN(x); setStep(0) }} />
          <Slider label="Prompt tokens" value={P} min={3} max={20} onChange={(x) => { setP(x); setStep(0) }} />
          <Field label="Block size"><Seg label="Block size" value={B} onChange={(x) => { setB(x); setStep(0) }} options={[2, 4, 8].map((x) => ({ v: x, label: String(x) }))} /></Field>
        </div>
        <div className="vllm-demo-controls">
          <Btn onClick={() => { if (s >= sim.views.length - 1) setStep(0); setPlaying(!playing) }} on={playing}>{playing ? 'Pause' : 'Play'}</Btn>
          <Btn onClick={() => { setPlaying(false); setStep(Math.max(0, s - 1)) }} disabled={s === 0}>Back</Btn>
          <Btn onClick={() => { setPlaying(false); setStep(Math.min(sim.views.length - 1, s + 1)) }} disabled={s >= sim.views.length - 1}>Next token</Btn>
          <span className="vllm-demo-phase">{s === 0 ? 'After the prefill' : `${s} new token${s > 1 ? 's' : ''} per sample`}</span>
        </div>
      </Bar>
      <Fig n={10} caption={<>{n} samples of one prompt, blocks of {B}. Each row is a block table; the number is the physical block. Grey striped blocks are
        shared, with their <Tip tip={T.ref}>reference count</Tip>. The first new token lands in the prompt&apos;s last block, which is shared, so
        <Tip tip={T.cow}> copy-on-write</Tip> gives each sample but the last its own copy.{isFig8 && <> These settings are Figure 8&apos;s run in Part 4: after the
        first token, 5 blocks with sharing against 8 without, and 3 copies, as Part 4 printed.</>}</>}>
        <Shared v={v} names={names} setInfo={setInfo} />
        <Keys items={[{ cls: 'is-shared', label: 'shared block', tip: T.ref }, ...names.slice(0, 3).map((x, i) => ({ cls: `is-token ${rc(i)}`, label: x })), { cls: 'is-free', label: 'free block' }]} />
        <Info>{info}</Info>
      </Fig>
      <Stats items={[
        { label: 'blocks used, shared', value: v.held, tone: 'good' },
        { label: 'blocks without sharing', value: v.unshared },
        { label: <Tip tip={T.saving}>memory saved</Tip>, value: `${fmt(100 * (1 - v.held / v.unshared), 1)}%` },
        { label: 'copies so far', value: sim.cowAt[s] },
      ]} />
      <p className="vllm-demo-note">{sim.log.filter((_, i) => i === 0 || i <= s).slice(-2).join(' ')}</p>
    </>
  )
}

function Beams() {
  const F = R.fig9
  const [step, setStep] = useState(1)
  const sim = useMemo(() => {
    const bm = new BlockManager(256, 4)
    bm.allocate('b0', F.prompt_len)
    let beams: string[] = ['b0'], nid = 0, cows = 0, contig = 0
    const views: { v: View; parents: number[]; cows: number; contig: number }[] = []
    F.history.forEach((parents, t) => {
      const fresh: string[] = []
      parents.forEach((p, i) => {
        nid++
        bm.fork(beams[p], `b${nid}`)
        fresh.push(`b${nid}`)
        if (p !== i) contig += bm.tables.get(beams[p])!.numTokens // a contiguous cache copies the parent's whole cache
      })
      beams.forEach((b) => bm.free(b))
      beams = fresh
      if (t === F.history.length - 1) return
      beams.forEach((b) => bm.appendSlot(b))
      cows += bm.copies.length
      bm.copies = []
      views.push({ v: snap(bm, beams), parents, cows, contig })
    })
    return views
  }, [F])
  const s = Math.min(Math.max(1, step), sim.length) - 1
  const cur = sim[s]
  const [info, , setInfo] = useInfo<string>('Hover or tap a block to see which beams share it.')
  const [playing, setPlaying] = usePlayer(() => { let go = true; setStep((x) => { go = x + 1 < sim.length; return Math.min(sim.length, x + 1) }); return go }, 700)
  const names = ['beam 1', 'beam 2', 'beam 3', 'beam 4']
  const same = JSON.stringify(sim.map((x) => [x.v.held, x.v.unshared])) === JSON.stringify(F.steps)
  return (
    <>
      <div className="vllm-demo-controls">
        <Btn onClick={() => { if (step >= sim.length) setStep(1); setPlaying(!playing) }} on={playing}>{playing ? 'Pause' : 'Play'}</Btn>
        <Btn onClick={() => { setPlaying(false); setStep(Math.max(1, step - 1)) }} disabled={step <= 1}>Back</Btn>
        <Btn onClick={() => { setPlaying(false); setStep(Math.min(sim.length, step + 1)) }} disabled={step >= sim.length}>Next step</Btn>
        <span className="vllm-demo-phase">Step {s + 1} of {sim.length}: {cur.parents.map((p, i) => `beam ${i + 1} ← beam ${p + 1}`).join(', ')}</span>
      </div>
      <Fig n={11} caption={<>The real <Tip tip={T.beam}>beam search</Tip> of Part 4 (OPT-125M, 4 beams, blocks of 4): at each step every new beam
        <Tip tip={T.fork}> forks</Tip> its parent and the old beams are freed. The shared blocks are the common start of the beams; they grow and
        shrink as beams split and die. Replayed here, the block counts equal Part 4&apos;s at all {sim.length} steps: {same ? 'yes' : 'no'}.</>}>
        <Shared v={cur.v} names={names} setInfo={setInfo} />
        <Keys items={[{ cls: 'is-shared', label: 'shared block', tip: T.ref }, ...names.map((x, i) => ({ cls: `is-token ${rc(i)}`, label: x }))]} />
        <Info>{info}</Info>
      </Fig>
      <Stats items={[
        { label: 'blocks used, shared', value: cur.v.held, tone: 'good' },
        { label: 'blocks without sharing', value: cur.v.unshared },
        { label: 'block copies so far', value: cur.cows },
        { label: 'tokens a contiguous cache copies', value: cur.contig, tone: 'waste' },
      ]} />
      <p className="vllm-demo-note">
        Over the whole run, blocks needed {F.cow} copies of one block each; a contiguous cache would copy {R.fig9.contiguous_copy.toLocaleString('en-US')} tokens
        to move whole caches between beams. Final best beam: “{F.beams[0].replace(/\n/g, ' ')}”.
      </p>
    </>
  )
}

function Prefix() {
  const [P, setP] = useState(R.prefix.len)
  const [k, setK] = useState(2)
  const [own, setOwn] = useState(6)
  const B = 4
  const v = useMemo(() => {
    const bm = new BlockManager(512, B)
    bm.allocate('prefix', P)
    const ids: string[] = []
    for (let r = 0; r < k; r++) {
      bm.fork('prefix', `r${r}`)
      ids.push(`r${r}`)
      for (let t = 0; t < own; t++) bm.appendSlot(`r${r}`)
    }
    const view = snap(bm, ids)
    return { view, copies: bm.copies.length, prefixBlocks: Math.ceil(P / B) }
  }, [P, k, own])
  const [info, , setInfo] = useInfo<string>('Hover or tap a block.')
  const names = Array.from({ length: k }, (_, i) => `request ${i + 1}`)
  const withShare = v.view.held, without = v.view.unshared + v.prefixBlocks
  return (
    <>
      <Bar>
        <div className="vllm-demo-row">
          <Slider label="Prefix tokens" value={P} min={8} max={64} onChange={setP} />
          <Slider label="Requests" value={k} min={2} max={6} onChange={setK} />
          <Slider label="Own tokens each" value={own} min={1} max={16} onChange={setOwn} />
        </div>
      </Bar>
      <Fig n={12} caption={<>A <Tip tip={T.prefix}>shared prefix</Tip> of {P} tokens is stored once, in {v.prefixBlocks} blocks of {B}; every request maps it.
        {P % B ? <> Its last block is partly empty, so each request copies it once before it writes ({v.copies} copies).</> : <> It ends on a block boundary, so no copy is needed.</>}
        {P === R.prefix.len && <> Part 4 ran this case on OPT-125M: 41 tokens, 11 blocks, each request mapping 10 shared blocks.</>}</>}>
        <Shared v={v.view} names={names} prefixBlocks={v.prefixBlocks} setInfo={setInfo} />
        <Info>{info}</Info>
      </Fig>
      <Stats items={[
        { label: 'blocks with sharing', value: withShare, tone: 'good' },
        { label: 'blocks without sharing', value: without },
        { label: 'memory saved', value: `${fmt(100 * (1 - withShare / without), 1)}%` },
      ]} />
      <p className="vllm-demo-note">
        Real vLLM does this as prefix caching. On our Colab T4 run, 160 requests shared a 2,048-token prefix: {R.colab.prefix.prefix_on.req_s} requests per second with the
        cache on against {R.colab.prefix.prefix_off.req_s} with it off, and the first token came after {R.colab.prefix.prefix_on.ttft} ms against {R.colab.prefix.prefix_off.ttft.toLocaleString('en-US')} ms
        ({fmt(100 * (R.colab.prefix.prefix_on.hit ?? 0), 1)}% of prompt tokens were found in the cache). See <More to={COLAB}>LLM Inference, Part 8</More>.
      </p>
    </>
  )
}

function Savings() {
  const [pick, setPick] = useState('Hover or tap a bar.')
  const ns = ['2', '4', '6'] as const
  const ours = R.ours_sharing as Record<string, Record<string, number>>
  const kinds = [['sampling', 'parallel sampling'], ['beam', 'beam search']] as const
  const groups = kinds.flatMap(([k, name]) => ns.map((x) => `${name}, ${x}`))
  const paperV = kinds.flatMap(([k]) => ns.map((x) => (FIG15[k] as Record<string, number>)[x]))
  const oursV = kinds.flatMap(([k]) => ns.map((x) => ours[k][x]))
  return (
    <Fig n={13} caption={<>Memory saved by sharing, for 2, 4 and 6 samples or beams. Paper: Figure 15, OPT-13B on Alpaca requests; on ShareGPT the paper saw
      {' '}{SHAREGPT_SAVING.sampling} for sampling and {SHAREGPT_SAVING.beam} for beams. Ours: Part 4 on OPT-125M with one prompt and blocks of 16. Beam search
      saves more because beams share most of their answer too, not only the prompt.</>}>
      <Bars aria="Memory saved by sharing" groups={groups} max={60} unit="%"
        series={[{ name: 'paper, Figure 15', cls: 'is-paper', values: paperV }, { name: 'ours, Part 4', cls: 'is-ours', values: oursV }]}
        onPick={(g, s) => setPick(`${groups[g]}: ${s === 0 ? `paper ${fmt(paperV[g], 2)}%` : `ours ${fmt(oursV[g], 1)}%`}`)} />
      <Keys items={[{ cls: 'is-paper', label: 'paper, Figure 15' }, { cls: 'is-ours', label: 'ours, Part 4' }]} />
      <Info>{pick}</Info>
    </Fig>
  )
}

export default function Sharing() {
  const [mode, setMode] = useState<'hand' | 'sample' | 'beam' | 'prefix'>('hand')
  return (
    <Part id="vllm-share" n={4} title="Sharing blocks" lead={<>
      <p>
        Some requests ask for several answers to one prompt. With blocks, the answers point at the prompt&apos;s blocks instead of copying them.
        A block is copied only when someone would write into a shared one.
      </p></>}
      more={<>Read more: <More to={`${P4}#many-answers-from-one-prompt`}>Part 4, many answers from one prompt</More>, <More to={`/papers/vllm/vllm-many-requests-one-pass#parallel-sampling-and-copy-on-write`}>Part 6, copy-on-write in code</More> and <More to={`/papers/vllm/vllm-sharing-measured#parallel-sampling-and-beam-search`}>Part 5, the savings</More>.</>}>
      <Bar>
        <Field label="Case">
          <Seg label="Sharing case" value={mode} onChange={setMode} options={[
            { v: 'hand', label: 'By hand' }, { v: 'sample', label: 'Parallel sampling' }, { v: 'beam', label: 'Beam search' }, { v: 'prefix', label: 'Shared prefix' }]} />
        </Field>
        <p className="vllm-demo-note">
          {mode === 'hand' && <>Start here. You are the block manager&apos;s user: fork an answer, write tokens, end an answer, and read the <Tip tip={T.ref}>reference counts</Tip>.</>}
          {mode === 'sample' && <><Tip tip={T.parallel}>Parallel sampling</Tip>: the samples share the prompt&apos;s blocks and write their own answers.</>}
          {mode === 'beam' && <><Tip tip={T.beam}>Beam search</Tip>: beams share long common starts that change at every step.</>}
          {mode === 'prefix' && <>A <Tip tip={T.prefix}>shared prefix</Tip>: different requests that start with the same text.</>}
        </p>
      </Bar>
      {mode === 'hand' && <Hand />}
      {mode === 'sample' && <Sampling />}
      {mode === 'beam' && <Beams />}
      {mode === 'prefix' && <Prefix />}
      <Sub>How much sharing saves</Sub>
      <Savings />
    </Part>
  )
}
