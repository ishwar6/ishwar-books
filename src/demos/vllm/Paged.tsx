/* Tab 3: PagedAttention. Part A: two requests (Figures 6 and 7 of the paper, words from results/part3.json) written into
   blocks through block tables, by the TypeScript copy of minivllm's BlockManager. Part B: Eq. 4 computed block by block on
   tiny numbers (minivllm's paged_attention_eq4), against ordinary attention on a contiguous copy. */
import { useMemo, useState } from 'react'
import { Fig, Tip } from '../../components/DemoTip'
import { PROMPT_A, PROMPT_B, R, SENT_A, SENT_B, rc } from './data'
import { P3, P6 } from './links'
import { BlockManager, cdiv, pagedAttentionEq4, plainAttention, shuffled } from './sim'
import { Bar, Bars, Btn, Field, Info, Keys, More, Part, Seg, Stats, Sub, fmt, useInfo } from './ui'

const T = {
  block: <><b>Block</b>: a fixed piece of the KV cache that holds the keys and values of B tokens, in every layer. B is the block size.</>,
  logical: <><b>Logical block</b>: block number j of one request, in the order of its tokens: tokens 0 to B−1 are logical block 0, and so on.</>,
  physical: <><b>Physical block</b>: a real place in GPU memory. Any logical block can live in any free physical block.</>,
  table: <><b>Block table</b>: one per request. Row j says where logical block j lives and how many of its slots are filled, like the page table of an operating system.</>,
  filled: <><b># filled</b>: how many slots of the block hold a token. Only the last block of a request can be partly empty.</>,
  query: <><b>Query</b>: the vector of the newest token. Attention compares it with every key to decide how much of each value to take.</>,
  score: <><b>Score</b>: q · k / √d, the dot product of the query and one key, divided by the square root of the vector size d (here d = 2).</>,
  softmax: <><b>Softmax</b>: turn scores into weights: take exp of each score, then divide by the sum of all of them. The weights add up to 1.</>,
  denom: <><b>Shared denominator</b>: the sum of exp(score) over all tokens. Each block adds up its own part; one addition joins them.</>,
  kernel: <><b>Kernel</b>: a program that runs on the GPU. vLLM&apos;s attention kernel reads the blocks through the block table instead of one long array.</>,
}

// ---------------------------------------------------------------- Part A: block tables
function useBlocks(B: number, step: number, seed: number) {
  return useMemo(() => {
    const n = cdiv(SENT_A.length, B) + cdiv(SENT_B.length, B) + 3
    const bm = new BlockManager(n, B, seed ? shuffled(n, seed) : undefined)
    const words = new Map<number, { seq: 'A' | 'B'; pos: number; word: string }>() // slot -> token
    const write = (seq: 'A' | 'B', slots: number[], from: number) => slots.forEach((sl, i) => words.set(sl, { seq, pos: from + i, word: (seq === 'A' ? SENT_A : SENT_B)[from + i] }))
    const events: string[] = []
    if (step >= 1) {
      write('A', bm.allocate('A', PROMPT_A), 0)
      write('B', bm.allocate('B', PROMPT_B), 0)
      events.push(`Prefill: A's ${PROMPT_A} prompt tokens fill ${cdiv(PROMPT_A, B)} blocks; B's ${PROMPT_B} fill ${cdiv(PROMPT_B, B)}.`)
    }
    for (let s = 2; s <= step; s++) {
      for (const [seq, sent] of [['A', SENT_A], ['B', SENT_B]] as const) {
        const t = bm.tables.get(seq)!
        if (t.numTokens >= sent.length) continue
        const nb = t.blocks.length
        const pos = t.numTokens
        write(seq, [bm.appendSlot(seq)], pos)
        events.push(t.blocks.length > nb ? `${seq} writes "${sent[pos]}": its last block was full, so it gets a new block, physical block ${t.blocks.at(-1)}.`
          : `${seq} writes "${sent[pos]}" into the free slot of its last block, physical block ${t.blocks.at(-1)}.`)
      }
    }
    return { bm, n, words, events }
  }, [B, step, seed])
}

function BlockTables() {
  const [B, setB] = useState(4)
  const [step, setStep] = useState(1)
  const [seed, setSeed] = useState(7)
  const maxStep = 1 + Math.max(SENT_A.length - PROMPT_A, SENT_B.length - PROMPT_B)
  const { bm, n, words, events } = useBlocks(B, step, seed)
  const [hl, setHl] = useState<{ seq: 'A' | 'B'; pos: number } | null>(null)
  const [info, bind, setInfo] = useInfo<string>('Hover or tap a token: the page shows where it lives.')
  const tA = bm.tables.get('A'), tB = bm.tables.get('B')
  const seqs = [['A', SENT_A, tA, 0], ['B', SENT_B, tB, 1]] as const
  const held = bm.blocksHeld() * B, stored = bm.tokensStored()
  const pick = (seq: 'A' | 'B', pos: number) => {
    const t = bm.tables.get(seq)!
    const j = Math.floor(pos / B), off = pos % B, phys = t.blocks[j]
    setHl({ seq, pos })
    setInfo(`"${(seq === 'A' ? SENT_A : SENT_B)[pos]}" is token ${pos} of request ${seq}: logical block ${j}, offset ${off}, so physical block ${phys}, slot ${phys} × ${B} + ${off} = ${phys * B + off}.`)
  }
  const tokBind = (seq: 'A' | 'B', pos: number) => ({ onPointerEnter: () => pick(seq, pos), onFocus: () => pick(seq, pos), onClick: () => pick(seq, pos), tabIndex: 0 })

  return (
    <>
      <Bar>
        <div className="vllm-demo-row">
          <Field label={<Tip tip={T.block}>Block size B</Tip>}><Seg label="Block size" value={B} onChange={(v) => { setB(v); setHl(null) }} options={[1, 2, 4, 8].map((v) => ({ v, label: String(v) }))} /></Field>
          <div className="vllm-demo-controls">
            <Btn onClick={() => setStep(Math.max(0, step - 1))} disabled={step === 0}>Back</Btn>
            <Btn onClick={() => setStep(Math.min(maxStep, step + 1))} disabled={step >= maxStep}>Next step</Btn>
            <Btn disabled={step === 0} onClick={() => {
              // the next order that really moves a block that is in use
              const k = Math.max(1, bm.blocksHeld()), now = shuffled(n, seed).slice(0, k).join()
              let next = seed + 1
              while (next < seed + 60 && shuffled(n, next).slice(0, k).join() === now) next++
              setSeed(next); setHl(null)
            }}>Shuffle the free blocks</Btn>
          </div>
        </div>
        <p className="vllm-demo-note">{step === 0 ? 'Step 0: memory is empty.' : <>Step {step}. {events.slice(step === 1 ? 0 : -2).join(' ')}</>}</p>
      </Bar>
      <Fig n={6} caption={<>Two requests share one memory of {n} <Tip tip={T.physical}>physical blocks</Tip>. Each request sees its tokens in order, in
        <Tip tip={T.logical}> logical blocks</Tip>; its <Tip tip={T.table}>block table</Tip> says where each one really is. The blocks sit anywhere, so no
        chunk is booked ahead. Empty slots appear only in the last block of each request.</>}>
        <div className="vllm-demo-ptable">
          <div className="vllm-demo-pcol">
            <p className="vllm-demo-figlab">Logical blocks</p>
            {seqs.map(([seq, sent, t, c]) => (
              <div key={seq} className={`vllm-demo-lrow ${rc(c)}`}>
                <b className="vllm-demo-seqname">{seq}</b>
                <div className="vllm-demo-lblocks">
                  {t ? t.blocks.map((_, j) => (
                    <span key={j} className={`vllm-demo-lblock${hl?.seq === seq && Math.floor(hl.pos / B) === j ? ' is-hl' : ''}`} style={{ ['--b' as string]: B }}>
                      {Array.from({ length: B }, (_, o) => {
                        const pos = j * B + o
                        return pos < t.numTokens
                          ? <span key={o} className={`vllm-demo-tok is-token${hl?.seq === seq && hl.pos === pos ? ' is-hl' : ''}`} {...tokBind(seq, pos)}>{sent[pos]}</span>
                          : <span key={o} className="vllm-demo-tok is-empty" {...bind(`An empty slot in request ${seq}'s last block. The next token goes here.`)} />
                      })}
                    </span>
                  )) : <span className="vllm-demo-note">no blocks yet</span>}
                </div>
              </div>
            ))}
          </div>
          <div className="vllm-demo-pcol">
            <p className="vllm-demo-figlab">Block tables</p>
            {seqs.map(([seq, , t, c]) => (
              <table key={seq} className={`vllm-demo-btable ${rc(c)}`}>
                <caption>{seq}</caption>
                <thead><tr><th>logical</th><th>physical</th><th><Tip tip={T.filled}># filled</Tip></th></tr></thead>
                <tbody>{t ? t.blocks.map((b, j) => (
                  <tr key={j} className={hl?.seq === seq && Math.floor(hl.pos / B) === j ? 'is-hl' : ''}><td>{j}</td><td>{b}</td><td>{t.filled(j, B)}</td></tr>
                )) : <tr><td colSpan={3}>empty</td></tr>}</tbody>
              </table>
            ))}
          </div>
          <div className="vllm-demo-pcol is-wide">
            <p className="vllm-demo-figlab">Physical memory</p>
            <div className="vllm-demo-pblocks">
              {Array.from({ length: n }, (_, b) => {
                const owner = tA?.blocks.includes(b) ? 'A' : tB?.blocks.includes(b) ? 'B' : null
                return (
                  <div key={b} className={`vllm-demo-pblock${owner ? ' ' + rc(owner === 'A' ? 0 : 1) : ' is-freeblock'}${hl && owner === hl.seq && bm.tables.get(hl.seq)!.blocks[Math.floor(hl.pos / B)] === b ? ' is-hl' : ''}`}
                    {...(owner ? {} : bind(`Physical block ${b} is free.`))}>
                    <small>block {b}</small>
                    <span className="vllm-demo-pslots" style={{ ['--b' as string]: B }}>
                      {Array.from({ length: B }, (_, o) => {
                        const w = words.get(b * B + o)
                        return w ? <span key={o} className={`vllm-demo-tok is-token${hl?.seq === w.seq && hl.pos === w.pos ? ' is-hl' : ''}`} {...tokBind(w.seq, w.pos)}>{w.word}</span>
                          : <span key={o} className={`vllm-demo-tok ${owner ? 'is-empty' : 'is-free'}`} />
                      })}
                    </span>
                  </div>
                )
              })}
            </div>
          </div>
        </div>
        <Keys items={[{ cls: `is-token ${rc(0)}`, label: 'request A' }, { cls: `is-token ${rc(1)}`, label: 'request B' },
          { cls: 'is-empty', label: 'empty slot of a last block' }, { cls: 'is-free', label: 'free block' }]} />
        <Info>{info}</Info>
      </Fig>
      <Stats items={[
        { label: 'tokens stored', value: stored },
        { label: 'slots held', value: held },
        { label: 'empty slots', value: held - stored, tone: held - stored ? 'waste' : undefined },
        { label: 'at most, per request', value: `B − 1 = ${B - 1}` },
      ]} />
    </>
  )
}

function BlockSizeChart() {
  const [pick, setPick] = useState('Hover or tap a bar.')
  const sizes = Object.keys(R.block_waste)
  const W = R.block_waste as Record<string, { use: number; mean: number; max: number }>
  return (
    <Fig n={7} caption={<>Bigger blocks waste more: the share of held memory that holds tokens, for 2,000 real Alpaca requests at their full length (Part 3,
      results/part3.json). With blocks of 16, 91.1% holds tokens; chunks of 2,048 slots hold tokens in only 3.7%. Small blocks cost speed instead: the
      <Tip tip={T.kernel}> kernel</Tip> reads more, smaller pieces. vLLM uses 16.</>}>
      <Bars aria="Share of held memory that holds tokens, by block size" groups={sizes.map((b) => `block ${b}`)} max={100} unit="%"
        series={[{ name: 'holds tokens', cls: 'is-good', values: sizes.map((b) => W[b].use) }]}
        onPick={(g) => { const b = sizes[g]; setPick(`Blocks of ${b}: ${fmt(W[b].use, 1)}% of the held slots hold tokens; the mean waste is ${fmt(W[b].mean, 1)} slots per request, the largest ${W[b].max} (B − 1).`) }} />
      <Info>{pick}</Info>
    </Fig>
  )
}

// ---------------------------------------------------------------- Part B: Eq. 4 by hand
type Tok = { k: [number, number]; v: [number, number] }
const START: { q: [number, number]; toks: Tok[] } = { // the Background example (Part 3, results/part3.json "tiny")
  q: [1, 0], toks: [{ k: [1, 0], v: [1, 0] }, { k: [0, 1], v: [0, 1] }, { k: [1, 1], v: [1, 1] }],
}
const EXTRA: Tok[] = [{ k: [-1, 0.5], v: [2, 0] }, { k: [0.5, 0.5], v: [0, 2] }, { k: [2, -1], v: [1, -1] }]

function Num({ v, on, label }: { v: number; on: (x: number) => void; label: string }) {
  const [text, setText] = useState<string | null>(null)
  return <input className="vllm-demo-num" type="number" inputMode="decimal" step={0.1} aria-label={label} value={text ?? String(v)}
    onChange={(e) => { setText(e.target.value); const x = parseFloat(e.target.value); if (Number.isFinite(x)) on(Math.max(-9, Math.min(9, x))) }} onBlur={() => setText(null)} />
}

function Eq4() {
  const [q, setQ] = useState<[number, number]>(START.q)
  const [toks, setToks] = useState<Tok[]>(START.toks)
  const [B, setB] = useState(2)
  const [seed, setSeed] = useState(0)
  const n = toks.length, nb = cdiv(n, B), pool = nb + 2
  const table = useMemo(() => (seed ? shuffled(pool, seed) : Array.from({ length: pool }, (_, i) => i)).slice(0, nb), [pool, nb, seed])
  const [kb, vb] = useMemo(() => {
    const k = Array.from({ length: pool }, () => Array.from({ length: B }, () => [[0, 0]]))
    const v = Array.from({ length: pool }, () => Array.from({ length: B }, () => [[0, 0]]))
    toks.forEach((t, i) => { const p = table[Math.floor(i / B)]; k[p][i % B] = [[...t.k]]; v[p][i % B] = [[...t.v]] })
    return [k, v]
  }, [toks, table, B, pool])
  const eq = pagedAttentionEq4([q], kb, vb, table, n, false)
  const plain = plainAttention([q], toks.map((t) => [t.k]), toks.map((t) => [t.v]))[0]
  const out = eq.out[0]
  const diff = Math.max(Math.abs(out[0] - plain[0]), Math.abs(out[1] - plain[1]))
  const setTok = (i: number, f: 'k' | 'v', d: number, x: number) => setToks(toks.map((t, j) => j === i ? { ...t, [f]: (d === 0 ? [x, t[f][1]] : [t[f][0], x]) as [number, number] } : t))
  const [info, bind] = useInfo<string>('Hover or tap a number to see how it is made.')
  const f3 = (x: number) => fmt(x, 3)
  const isStart = JSON.stringify({ q, toks }) === JSON.stringify(START)

  return (
    <>
      <Bar>
        <div className="vllm-demo-row">
          <Field label="Block size"><Seg label="Block size for attention" value={B} onChange={setB} options={[1, 2, 3].map((v) => ({ v, label: String(v) }))} /></Field>
          <div className="vllm-demo-controls">
            <Btn onClick={() => toks.length < 6 && setToks([...toks, EXTRA[toks.length - 3]])} disabled={toks.length >= 6}>Add a token</Btn>
            <Btn onClick={() => toks.length > 1 && setToks(toks.slice(0, -1))} disabled={toks.length <= 1}>Remove a token</Btn>
            <Btn onClick={() => setSeed(seed + 1)}>Move the blocks</Btn>
            <Btn onClick={() => { setQ(START.q); setToks(START.toks); setSeed(0); setB(2) }}>Reset</Btn>
          </div>
        </div>
      </Bar>
      <div className="vllm-demo-eqin">
        <div className="vllm-demo-matin">
          <span className="vllm-demo-fieldlab"><Tip tip={T.query}>Query q</Tip></span>
          <div className="vllm-demo-matrow"><Num v={q[0]} on={(x) => setQ([x, q[1]])} label="query, number 1" /><Num v={q[1]} on={(x) => setQ([q[0], x])} label="query, number 2" /></div>
        </div>
        <table className="vllm-demo-eqtoks">
          <thead><tr><th>token</th><th>key k</th><th>value v</th><th>lives in</th></tr></thead>
          <tbody>{toks.map((t, i) => (
            <tr key={i} className={`vllm-demo-eqblock-${Math.floor(i / B) % 2}`}>
              <th>{i + 1}</th>
              <td><Num v={t.k[0]} on={(x) => setTok(i, 'k', 0, x)} label={`token ${i + 1}, key 1`} /><Num v={t.k[1]} on={(x) => setTok(i, 'k', 1, x)} label={`token ${i + 1}, key 2`} /></td>
              <td><Num v={t.v[0]} on={(x) => setTok(i, 'v', 0, x)} label={`token ${i + 1}, value 1`} /><Num v={t.v[1]} on={(x) => setTok(i, 'v', 1, x)} label={`token ${i + 1}, value 2`} /></td>
              <td className="vllm-demo-mono">block {Math.floor(i / B)} → {table[Math.floor(i / B)]}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <Fig n={8} caption={<>Eq. 4 in three moves. First, each block scores its own tokens and adds up its own exp(score). Second, one addition joins the block sums
        into the <Tip tip={T.denom}>shared denominator</Tip>. Third, each block divides by it and adds its share of the output. The sum equals ordinary
        attention on one long array{isStart && <>; with these start numbers it is the Background example, (0.802, 0.599)</>}. Move the blocks: the answer does not change.</>}>
        <div className="vllm-demo-eq">
          <div className="vllm-demo-eqcol">
            <p className="vllm-demo-figlab">1. Each block alone</p>
            {eq.blocks.map((b) => (
              <div key={b.j} className={`vllm-demo-eqcard vllm-demo-eqblock-${b.j % 2}`}>
                <b>logical block {b.j} → physical block {b.phys}</b>
                {b.scores[0].map((s, i) => {
                  const t = b.j * B + i
                  return <div key={i} className="vllm-demo-eqline">
                    <span>token {t + 1}</span>
                    <span tabIndex={0} {...bind(`Score of token ${t + 1}: (${q[0]} × ${toks[t].k[0]} + ${q[1]} × ${toks[t].k[1]}) / √2 = ${f3(s)}`)}><Tip tip={T.score}>score</Tip> {f3(s)}</span>
                    <span tabIndex={0} {...bind(`exp(${f3(s)}) = ${f3(b.exps[0][i])}`)}>exp {f3(b.exps[0][i])}</span>
                  </div>
                })}
                <div className="vllm-demo-eqsum" tabIndex={0} {...bind(`Block ${b.j} adds up its own exponentials: ${b.exps[0].map(f3).join(' + ')} = ${f3(b.sum[0])}`)}>block sum {f3(b.sum[0])}</div>
              </div>
            ))}
          </div>
          <div className="vllm-demo-eqcol is-mid">
            <p className="vllm-demo-figlab">2. One addition</p>
            <div className="vllm-demo-eqcard is-join" tabIndex={0} {...bind(`The shared denominator: ${eq.blocks.map((b) => f3(b.sum[0])).join(' + ')} = ${f3(eq.total[0])}`)}>
              <span>{eq.blocks.map((b) => f3(b.sum[0])).join(' + ')}</span>
              <b>= {f3(eq.total[0])}</b>
              <small>the shared denominator</small>
            </div>
          </div>
          <div className="vllm-demo-eqcol">
            <p className="vllm-demo-figlab">3. Each block again</p>
            {eq.blocks.map((b) => (
              <div key={b.j} className={`vllm-demo-eqcard vllm-demo-eqblock-${b.j % 2}`}>
                <span tabIndex={0} {...bind(`Weights of block ${b.j}: each exp divided by ${f3(eq.total[0])}. ${b.weights[0].map(f3).join(', ')}`)}><Tip tip={T.softmax}>weights</Tip> {b.weights[0].map(f3).join(', ')}</span>
                <b tabIndex={0} {...bind(`Block ${b.j} adds weight × value for its tokens: (${f3(b.contrib[0][0])}, ${f3(b.contrib[0][1])})`)}>adds ({f3(b.contrib[0][0])}, {f3(b.contrib[0][1])})</b>
              </div>
            ))}
            <div className="vllm-demo-eqcard is-out" tabIndex={0} {...bind(`Output: the block parts added up. Ordinary attention on a contiguous copy gives (${f3(plain[0])}, ${f3(plain[1])}); the largest difference is ${diff.toExponential(1)}.`)}>
              <b>output ({f3(out[0])}, {f3(out[1])})</b>
              <small>ordinary attention: ({f3(plain[0])}, {f3(plain[1])}), difference {diff < 1e-12 ? '0' : diff.toExponential(1)}</small>
            </div>
          </div>
        </div>
        <Info>{info}</Info>
      </Fig>
    </>
  )
}

export default function Paged() {
  return (
    <Part id="vllm-paged" n={3} title="PagedAttention: blocks and block tables" lead={<>
      <p>
        vLLM cuts the KV cache into small <Tip tip={T.block}>blocks</Tip>. Each request gets a <Tip tip={T.table}>block table</Tip> that says where each of
        its blocks sits, as an operating system maps pages. Step through two requests, then check that attention over scattered blocks gives the same answer.
      </p></>}
      more={<>Read more: <More to={`/papers/vllm/vllm-the-block-table#decoding-step-by-step-figure-6`}>Part 3, decoding step by step</More>, <More to={`/papers/vllm/vllm-attention-block-by-block#eq-4-attention-block-by-block`}>Part 3, Eq. 4</More> and <More to={`${P6}#pagedattention-eq-4`}>Part 6, Eq. 4 in code</More>.</>}>
      <BlockTables />
      <BlockSizeChart />
      <Sub>Attention, block by block</Sub>
      <p>
        Attention needs every key of a request, but the keys now sit in blocks all over memory. Eq. 4 of the paper splits the softmax by blocks.
        Edit any number, change the block size, or move the blocks. The output stays equal to ordinary attention.
      </p>
      <Eq4 />
    </Part>
  )
}
