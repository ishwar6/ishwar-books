/* Tab 1: the KV cache, sized. The formula of §3 on four real setups (paper Table 1 and our Colab run), a GPU memory
   bar that the reader fills with requests, and one request that grows token by token (Figure 6's sentence). */
import { useMemo, useState } from 'react'
import { Fig, Tip } from '../../components/DemoTip'
import { GB, PROMPT_A, SENT_A, SETUPS, rc } from './data'
import { BG, P1, COLAB } from './links'
import { Bar, Btn, Field, Info, Keys, More, Part, Seg, Slider, Stats, Sub, fmt, fmtBytes, fmtInt, useInfo, usePlayer } from './ui'

const T = {
  kv: <><b>KV cache</b>: the keys and values of every token a request has seen, kept in GPU memory so that each new token does not compute them again.</>,
  token: <><b>Token</b>: a piece of text, about three quarters of an English word. The model reads and writes text token by token.</>,
  kvpair: <><b>Key and value</b>: two vectors that attention makes for each token in each layer. Later tokens compare their query with the keys and mix the values.</>,
  layer: <><b>Layer</b>: one block of the model. Each layer has its own attention, so each layer stores its own keys and values.</>,
  kvheads: <><b>KV heads</b>: attention runs in parallel heads. Each head stores its own key and value. OPT has one KV head per head.</>,
  gqa: <><b>Grouped-query attention</b>: several query heads share one key and value head. Qwen2.5-1.5B has 12 query heads and only 2 KV heads, so its cache is 6 times smaller.</>,
  headdim: <><b>Head size</b>: how many numbers one head's key (or value) has. Here it is 128.</>,
  fp16: <><b>FP16</b>: a number stored in 16 bits, that is 2 bytes. The paper serves its models in FP16.</>,
  weights: <><b>Weights</b>: the learned numbers of the model. They are the same for every request and stay in memory all the time.</>,
  slot: <><b>Slot</b>: room for the keys and values of one token, in every layer. Table 1 of the paper counts the slots of each server.</>,
  batch: <><b>Batch</b>: the requests that the GPU serves together in one step. More requests in memory means a bigger batch and more tokens per second.</>,
  prefill: <><b>Prefill</b>: the first step of a request. The model reads the whole prompt at once and stores the keys and values of all its tokens.</>,
  decode: <><b>Decode</b>: every later step. The model writes one new token, and its key and value join the cache.</>,
}

type Seg_ = { name: string; gb: number; cls: string; info: string }

export default function KvSize() {
  const [id, setId] = useState('opt13')
  const s = SETUPS.find((x) => x.id === id)!
  const perToken = 2 * s.layers * s.kvHeads * s.headDim * s.bytes
  const [nReq, setNReq] = useState(4)
  const [len, setLen] = useState(2048)
  const L = Math.min(len, s.maxLen)
  const budget = s.kvGB * GB
  const fits = Math.floor(budget / (L * perToken))
  const need = nReq * L * perToken
  const over = need > budget
  const [info, bind] = useInfo<string>('Hover or tap a part of the bar to see its size.')

  const segs: Seg_[] = [
    { name: 'weights', gb: s.weightsGB, cls: 'is-weights', info: `Weights of ${s.model}: ${fmt(s.weightsGB, 2)} GB, ${fmt((100 * s.weightsGB) / s.totalGB, 0)}% of the GPU memory (${s.source}).` },
    { name: 'kv', gb: s.kvGB, cls: 'is-kv', info: '' },
    { name: 'other', gb: s.otherGB, cls: 'is-other', info: `Other data: ${fmt(s.otherGB, 2)} GB for activations, the short-lived numbers of each step${s.id === 'qwen' ? ', and CUDA graphs' : ''}.` },
  ]
  if (s.unusedGB) segs.push({ name: 'unused', gb: s.unusedGB, cls: 'is-unused', info: `Not used by vLLM: ${fmt(s.unusedGB, 2)} GB. The run set gpu_memory_utilization to 0.85, so vLLM takes 85% of the card.` })

  // one request growing: step 0 = empty, 1 = prefill of the prompt, then one token per step
  const [step, setStep] = useState(0)
  const maxStep = 1 + SENT_A.length - PROMPT_A
  const nTok = step === 0 ? 0 : PROMPT_A + step - 1
  const [playing, setPlaying] = usePlayer(() => { let go = true; setStep((x) => { go = x + 1 < maxStep; return Math.min(maxStep, x + 1) }); return go }, 900)
  const [cell, bindCell] = useInfo<string>('Hover or tap a cell: one cell is the key and the value of one token in one layer.')
  const perLayerToken = 2 * s.kvHeads * s.headDim * s.bytes

  const rows = s.layers
  const rowH = Math.max(1.6, Math.min(5, 170 / rows))
  const GW = 560, lab = 64, colW = (GW - lab) / SENT_A.length, GH = rows * rowH

  const kvSlices = useMemo(() => {
    const n = Math.min(nReq, 64)
    return Array.from({ length: n }, (_, i) => i)
  }, [nReq])

  return (
    <Part id="vllm-size" n={1} title="The KV cache, sized" lead={<>
      <p>
        Every <Tip tip={T.token}>token</Tip> a model reads leaves a <Tip tip={T.kvpair}>key and a value</Tip> in each layer. Together they
        are the <Tip tip={T.kv}>KV cache</Tip>. Pick a model and a GPU, and see how much memory one token takes, and how few long requests fit.
      </p></>}
      more={<>Read more: <More to={`/papers/vllm/vllm-how-large-is-the-cache#how-large-the-kv-cache-is`}>Part 1, how large the KV cache is</More> and <More to={`${BG}#how-large-the-cache-gets`}>the Background page</More>.</>}>
      <Bar>
        <Field label="Model and GPU">
          <Seg label="Model and GPU" value={id} onChange={(v) => { setId(v); setLen(Math.min(len, SETUPS.find((x) => x.id === v)!.maxLen)) }}
            options={SETUPS.map((x) => ({ v: x.id, label: x.label }))} />
        </Field>
      </Bar>

      <Fig n={1} caption={<>The size of one token&apos;s cache, factor by factor ({s.source}). Each factor is a property of the model, so the size is
        fixed before the first request arrives. {s.id === 'opt13' && <>The paper gives the same 800 KB in §3.</>}{s.id === 'qwen' && <>Our Colab log predicts 313,823 tokens of cache from this size; vLLM reported 313,920.</>}</>}>
        <div className="vllm-demo-formula" role="group" aria-label="Bytes per token">
          <span className="vllm-demo-factor"><b>2</b><small><Tip tip={T.kvpair}>key and value</Tip></small></span><i>×</i>
          <span className="vllm-demo-factor"><b>{s.layers}</b><small><Tip tip={T.layer}>layers</Tip></small></span><i>×</i>
          <span className="vllm-demo-factor"><b>{s.kvHeads}</b><small><Tip tip={s.kvHeads < s.heads ? T.gqa : T.kvheads}>KV heads</Tip></small></span><i>×</i>
          <span className="vllm-demo-factor"><b>{s.headDim}</b><small><Tip tip={T.headdim}>head size</Tip></small></span><i>×</i>
          <span className="vllm-demo-factor"><b>{s.bytes}</b><small><Tip tip={T.fp16}>bytes (FP16)</Tip></small></span><i>=</i>
          <span className="vllm-demo-factor is-total"><b>{fmtInt(perToken)}</b><small>bytes per token, {fmtBytes(perToken)}</small></span>
        </div>
      </Fig>

      <Bar>
        <Slider label="Requests in the batch" value={nReq} min={1} max={64} onChange={setNReq} />
        <Slider label="Tokens per request" value={L} min={16} max={s.maxLen} step={16} onChange={setLen} show={fmtInt(L)} />
      </Bar>
      <Fig n={2} caption={<>The memory of {s.gpu}. The <Tip tip={T.weights}>weights</Tip> take a fixed share; the KV cache budget is what is left for requests.
        Each coloured slice is one request of {fmtInt(L)} tokens; together they are the <Tip tip={T.batch}>batch</Tip>. {over ? <>These {nReq} requests need {fmtBytes(need)}, more than the {fmt(s.kvGB, 2)} GB budget: only {fits} fit.</>
          : <>These {nReq} requests use {fmt((100 * need) / budget, 0)}% of the budget. At most {fits} requests of this length fit.</>}</>}>
        <div className="vllm-demo-gpu" role="img" aria-label={`GPU memory: weights ${s.weightsGB} GB, KV cache ${s.kvGB} GB, other ${s.otherGB} GB`}>
          {segs.map((g) => g.name === 'kv' ? (
            <div key="kv" className="vllm-demo-gpuseg is-kv" style={{ flexGrow: g.gb }} {...bind(`KV cache budget: ${fmt(s.kvGB, 2)} GB = ${fmtInt(budget / perToken)} slots of ${fmtBytes(perToken)}${s.tableSlots ? ` (Table 1: ${s.tableSlots})` : ''}. In use: ${fmtBytes(Math.min(need, budget))}.`)}>
              {kvSlices.map((i) => {
                const w = (100 * L * perToken) / budget
                const left = i * w
                if (left >= 100) return null
                return <i key={i} className={`vllm-demo-slice ${rc(i)}`} style={{ left: `${left}%`, width: `${Math.min(w, 100 - left)}%` }}
                  {...bind(`Request ${i + 1}: ${fmtInt(L)} tokens × ${fmtBytes(perToken)} = ${fmtBytes(L * perToken)}${left + w > 100 ? '. It does not fit in the budget.' : '.'}`)} />
              })}
              {over && <span className="vllm-demo-overflow">does not fit</span>}
            </div>
          ) : (
            <div key={g.name} className={`vllm-demo-gpuseg ${g.cls}`} style={{ flexGrow: g.gb }} {...bind(g.info)}>
              {g.name === 'weights' && <span>weights {fmt(g.gb, g.gb < 10 ? 2 : 0)} GB</span>}
            </div>
          ))}
        </div>
        <Keys items={[
          { cls: 'is-weights', label: 'weights', tip: T.weights },
          { cls: rc(0), label: 'one request; each has its own colour', tip: T.kv },
          { cls: 'is-free', label: 'room left in the KV budget' },
          { cls: 'is-other', label: 'other data' },
          ...(s.unusedGB ? [{ cls: 'is-unused', label: 'not used by vLLM' }] : []),
        ]} />
        <Info>{info}</Info>
      </Fig>
      <Stats items={[
        { label: 'one token', value: fmtBytes(perToken) },
        { label: `one request of ${fmtInt(L)} tokens`, value: fmtBytes(L * perToken) },
        { label: <>KV budget in <Tip tip={T.slot}>slots</Tip></>, value: <>{fmtInt(budget / perToken)}{s.tableSlots && <small> Table 1: {s.tableSlots}</small>}</> },
        { label: `requests of ${fmtInt(L)} tokens that fit`, value: fits, tone: fits < 10 ? 'bad' : undefined },
      ]} />

      <Sub>Watch one request grow</Sub>
      <p>
        A request starts with a <Tip tip={T.prefill}>prefill</Tip>: the model reads the 7 prompt tokens at once and stores all their keys and
        values. Then each <Tip tip={T.decode}>decode</Tip> step writes one token, and one more column joins the cache.
      </p>
      <div className="vllm-demo-controls">
        <Btn onClick={() => setPlaying(!playing)} on={playing}>{playing ? 'Pause' : 'Play'}</Btn>
        <Btn onClick={() => { setPlaying(false); setStep((x) => Math.min(maxStep, x + 1)) }} disabled={step >= maxStep}>Next step</Btn>
        <Btn onClick={() => { setPlaying(false); setStep(0) }}>Reset</Btn>
        <span className="vllm-demo-phase">{step === 0 ? 'Not started' : step === 1 ? 'Step 1: prefill, 7 tokens at once' : `Step ${step}: decode, token "${SENT_A[nTok - 1]}"`}</span>
      </div>
      <Fig n={3} caption={<>The cache of one request as a grid: one row per layer ({rows} rows), one column per token. A new column is written in every layer
        at once. Now it holds {nTok} tokens × {fmtBytes(perToken)} = {fmtBytes(nTok * perToken)}. The same request at {fmtInt(s.maxLen)} tokens would hold {fmtBytes(s.maxLen * perToken)}.</>}>
        <svg className="vllm-demo-grow" viewBox={`0 0 ${GW} ${GH + 34}`} role="img" aria-label={`KV cache of one request: ${rows} layers by ${nTok} tokens`}>
          {SENT_A.map((w, t) => (
            <g key={t}>
              <text className={`vllm-demo-tick${t < nTok ? ' is-strong' : ''}`} x={lab + t * colW + colW / 2} y={12} textAnchor="middle">{w}</text>
              <rect className={`vllm-demo-growcol${t < nTok ? (t < PROMPT_A ? ' is-prompt' : ' is-new') : ''}${t === nTok - 1 && step > 1 ? ' is-last' : ''}`}
                x={lab + t * colW + 2} y={20} width={colW - 4} height={GH}
                {...bindCell(t < nTok ? `Token "${w}" (${t < PROMPT_A ? 'prompt, stored by the prefill' : `written in step ${t - PROMPT_A + 2}`}): in each of the ${rows} layers a key and a value of ${s.kvHeads * s.headDim} numbers, ${fmtBytes(perLayerToken)} per layer, ${fmtBytes(perToken)} in all.` : `Token "${w}" is not written yet.`)} />
            </g>
          ))}
          {Array.from({ length: rows + 1 }, (_, l) => l % Math.max(1, Math.round(rows / 8)) === 0 && (
            <g key={l}>
              <line className="vllm-demo-grid" x1={lab - 4} x2={GW} y1={20 + l * rowH} y2={20 + l * rowH} />
              {l < rows && <text className="vllm-demo-tick" x={lab - 8} y={20 + l * rowH + 9} textAnchor="end">layer {l + 1}</text>}
            </g>
          ))}
        </svg>
        <Info>{cell}</Info>
      </Fig>
      <p className="vllm-demo-note">
        Our real vLLM run on a Colab T4 used the same rule: 28,672 bytes per token for Qwen2.5-1.5B and 8.38 GiB of cache gave 313,920 token slots,
        enough for 76 requests of 4,096 tokens. See <More to={COLAB}>LLM Inference, Part 8</More>.
      </p>
    </Part>
  )
}
