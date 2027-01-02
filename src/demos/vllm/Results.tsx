/* Tab 6: the results. The paper's claims (§6.2), our simulator of its test (Part 5, results/part5.json), the paper's
   Figure 13 against our batch sizes, and the real vLLM run on a Colab T4 (code/vllm-colab/vllm_colab_results.json). */
import { useState } from 'react'
import { Fig, Tip } from '../../components/DemoTip'
import { FIG13, R } from './data'
import { COLAB } from './links'
import { Bar, Bars, Field, Info, Keys, LineChart, More, Part, Seg, Stats, fmt, fmtInt, type Series } from './ui'

const T = {
  rate: <><b>Request rate</b>: how many new requests arrive per second, at random times. It is the load on the server.</>,
  norm: <><b>Normalized latency</b>: the time from a request&apos;s arrival to its last token, divided by its number of tokens, averaged over requests. Lower is better.</>,
  orca: <><b>Orca</b>: a serving system with step-by-step batching that keeps each request&apos;s cache in one chunk. The paper tests three ways to size the chunk: Max, Pow2 and Oracle.</>,
  ft: <><b>FasterTransformer</b>: NVIDIA&apos;s fast inference library. It batches whole requests: a batch ends only when its longest answer ends.</>,
  sharegpt: <><b>ShareGPT and Alpaca</b>: the two request traces of the paper. ShareGPT has long chat conversations; Alpaca has short instructions and answers.</>,
  capacity: <><b>Capacity</b>: the highest request rate a system serves before its latency climbs past a limit. We use 0.1 s per token.</>,
  throughput: <><b>Throughput</b>: tokens written per second, over all requests together.</>,
  tpot: <><b>Time per output token</b>: the mean time between two tokens of one answer, as a user sees it.</>,
  conc: <><b>Concurrency</b>: how many requests the test keeps open at once. When one ends, the next starts.</>,
}
const SYS = ['FasterTransformer', 'Orca (Max)', 'Orca (Pow2)', 'Orca (Oracle)', 'vLLM'] as const
const CLS: Record<string, string> = { FasterTransformer: 'is-base is-d4', 'Orca (Max)': 'is-base is-d3', 'Orca (Pow2)': 'is-base is-d2', 'Orca (Oracle)': 'is-base is-d1', vLLM: 'is-vllm' }
const SHORT: Record<string, string> = { FasterTransformer: 'FT', 'Orca (Max)': 'Max', 'Orca (Pow2)': 'Pow2', 'Orca (Oracle)': 'Oracle', vLLM: 'vLLM' }

function Latency() {
  const [ds, setDs] = useState<'ShareGPT' | 'Alpaca'>('ShareGPT')
  const [pick, setPick] = useState<[string, number] | null>(null)
  const rates = R.sim.rates[ds]
  const curves = R.sim.curves[ds] as Record<string, number[]>
  const cap = R.sim.capacity[ds] as Record<string, number>
  const series: Series[] = SYS.map((s) => ({ name: s, cls: CLS[s], label: SHORT[s], points: rates.map((r, i) => [r, curves[s][i]] as [number, number]) }))
  const p = pick ? series.find((s) => s.name === pick[0])!.points[pick[1]] : null
  return (
    <>
      <Bar><Field label={<Tip tip={T.sharegpt}>Requests</Tip>}><Seg label="Dataset" value={ds} onChange={(v) => { setDs(v); setPick(null) }} options={[{ v: 'ShareGPT', label: 'ShareGPT' }, { v: 'Alpaca', label: 'Alpaca' }]} /></Field></Bar>
      <Fig n={17} caption={<>Our simulator of the paper&apos;s Figure 12 test (Part 5): OPT-13B&apos;s memory on one A100 (15,728 slots), 1,000 real {ds} requests
        arriving at random, and a clock from our laptop. Every line is flat, then turns up almost straight. The turn is the <Tip tip={T.capacity}>capacity</Tip>:
        further right is better. Lines that leave the top are cut, as in the paper.</>}>
        <LineChart aria={`Normalized latency against request rate, ${ds}`} series={series} yMax={1} xTicks={rates.filter((_, i) => i % 2 === 0 || i === rates.length - 1)}
          yTicks={[0, 0.25, 0.5, 0.75, 1]} xLabel="request rate (requests per second)" yLabel="s/token" fmtX={(v) => String(v)}
          hline={{ y: R.sim.limit, label: '0.1 s/token' }} picked={pick} onPick={(s, i) => setPick([s.name, i])} />
        <Keys items={[{ cls: 'is-vllm', label: 'vLLM' }, { cls: 'is-base is-d1', label: <Tip tip={T.orca}>Orca (Oracle)</Tip> }, { cls: 'is-base is-d2', label: 'Orca (Pow2)' },
          { cls: 'is-base is-d3', label: 'Orca (Max)' }, { cls: 'is-base is-d4', label: <Tip tip={T.ft}>FasterTransformer</Tip> }]} />
        <Info>{p ? `${pick![0]} at ${p[0]} requests per second: ${fmt(p[1], 3)} s per token (our simulator).` : 'Hover or tap a point to read it.'}</Info>
      </Fig>
      <table className="vllm-demo-table">
        <caption>Capacity in our simulator: the request rate where the line crosses 0.1 s/token</caption>
        <thead><tr><th>system</th><th>requests per second</th><th>vLLM is</th></tr></thead>
        <tbody>{SYS.map((s) => (
          <tr key={s} className={s === 'vLLM' ? 'is-hl' : ''}><td>{s}</td><td>{cap[s] ? fmt(cap[s], 1) : `below ${rates[0]}`}</td>
            <td>{s === 'vLLM' ? '' : cap[s] ? `${fmt(cap.vLLM / cap[s], 1)} times higher` : 'much higher'}</td></tr>
        ))}</tbody>
      </table>
      <p className="vllm-demo-note">
        The paper, on real A100s: on ShareGPT, vLLM sustains 1.7 to 2.7 times the request rate of Orca (Oracle), 2.7 to 8 times that of Orca (Max), and up to
        22 times that of FasterTransformer, at the same latency (§6.2). Our simulator keeps only memory and a laptop clock, so its ratios are smaller on ShareGPT; the order of the systems is the same.
      </p>
    </>
  )
}

function Batch() {
  const [ds, setDs] = useState<'ShareGPT' | 'Alpaca'>('ShareGPT')
  const [pick, setPick] = useState('Hover or tap a bar.')
  const sys = SYS.slice(1)
  const paper = sys.map((s) => FIG13[ds][s])
  const ours = sys.map((s) => (R.sim.batch[ds] as Record<string, number>)[s])
  return (
    <>
      <Bar><Field label="Requests"><Seg label="Dataset" value={ds} onChange={setDs} options={[{ v: 'ShareGPT', label: 'ShareGPT' }, { v: 'Alpaca', label: 'Alpaca' }]} /></Field></Bar>
      <Fig n={18} caption={<>How many requests run at once. Paper: Figure 13, OPT-13B ({ds === 'ShareGPT' ? 'ShareGPT at 2 requests per second' : 'Alpaca at 30 requests per second'}). Ours: the
        simulator of Part 5 with the queue never empty. vLLM fits {fmt(paper[3] / paper[2], 1)} times the requests of Orca (Oracle) in the paper, {fmt(ours[3] / ours[2], 1)} times in
        ours. More requests at once is where the throughput comes from.</>}>
        <Bars aria="Average number of batched requests" groups={sys.map(String)} max={Math.max(...paper, ...ours)} unit=""
          series={[{ name: 'paper, Figure 13', cls: 'is-paper', values: paper }, { name: 'ours, Part 5', cls: 'is-ours', values: ours }]}
          onPick={(g, s) => setPick(`${sys[g]}: ${s === 0 ? `${fmt(paper[g], 2)} requests at once (paper)` : `${fmt(ours[g], 1)} requests at once (our simulator)`}`)} />
        <Keys items={[{ cls: 'is-paper', label: 'paper, Figure 13' }, { cls: 'is-ours', label: 'ours, Part 5' }]} />
        <Info>{pick}</Info>
      </Fig>
    </>
  )
}

function Colab() {
  const C = R.colab
  const [m, setM] = useState<'tok' | 'tpot' | 'rate'>('tok')
  const [pick, setPick] = useState<[string, number] | null>(null)
  const conc = C.conc
  const series: Series[] = m === 'rate'
    ? [{ name: 'time per output token', cls: 'is-vllm', points: C.rate.map((r) => [r.rate, r.tpot] as [number, number]), label: 'ms/token' }]
    : [{ name: m === 'tok' ? 'output tokens per second' : 'time per output token', cls: 'is-vllm', points: conc.map((c) => [c.c, m === 'tok' ? c.out_tok_s : c.tpot] as [number, number]), label: m === 'tok' ? 'tokens/s' : 'ms/token' }]
  const p = pick ? series[0].points[pick[1]] : null
  const yMax = m === 'tok' ? 700 : m === 'tpot' ? 180 : 280
  const detail = (i: number) => {
    if (m === 'rate') { const r = C.rate[i]; return `${r.rate} requests per second offered: ${r.req_s} served per second, ${fmt(r.tpot, 1)} ms per token, first token after ${fmtInt(r.ttft)} ms, ${fmt(r.e2e, 2)} s per request (${r.n} requests).` }
    const c = conc[i]
    return `${c.c} at once: ${fmt(c.out_tok_s, 1)} output tokens per second, ${fmt(c.tpot, 1)} ms per token, first token after ${fmtInt(c.ttft)} ms (${c.n} requests).`
  }
  return (
    <>
      <Bar><Field label="Measure"><Seg label="Measure" value={m} onChange={(v) => { setM(v); setPick(null) }} options={[
        { v: 'tok', label: 'Throughput' }, { v: 'tpot', label: 'Time per token' }, { v: 'rate', label: 'Load test' }]} /></Field></Bar>
      <Fig n={19} caption={<>A real vLLM server ({C.vllm}) with {C.model} on one Colab {C.gpu}; every request has a 512-token prompt and a 128-token answer.
        {m === 'tok' && <> With more requests at once (<Tip tip={T.conc}>concurrency</Tip>), <Tip tip={T.throughput}>throughput</Tip> grows from 60.7 to 667.9 tokens per second: the GPU reads the weights once per step for the whole batch.</>}
        {m === 'tpot' && <> The price is the <Tip tip={T.tpot}>time per output token</Tip> each user sees: it grows from 15.6 ms alone to 167.4 ms with 128 requests at once.</>}
        {m === 'rate' && <> Requests arrive at random at a share of the measured capacity, {C.capacity_req_s} requests per second. Near capacity, the time per token climbs fast, the same bend as Figure 12.</>}</>}>
        <LineChart aria="Real vLLM run on a T4" series={series} yMax={yMax} logX={m !== 'rate'}
          xTicks={m === 'rate' ? [1, 2, 3, 4, 5, 6] : conc.map((c) => c.c)} yTicks={m === 'tok' ? [0, 200, 400, 600] : m === 'tpot' ? [0, 50, 100, 150] : [0, 100, 200]}
          xLabel={m === 'rate' ? 'requests per second offered' : 'requests at once'} yLabel={m === 'tok' ? 'tokens/s' : 'ms'} fmtY={(v) => fmtInt(v)}
          picked={pick} onPick={(s, i) => setPick([s.name, i])} />
        <Info>{p ? detail(pick![1]) : 'Hover or tap a point to read it.'}</Info>
      </Fig>
      <Stats items={[
        { label: 'KV cache on the T4', value: `${C.start.kv_cache_memory_gib} GB` },
        { label: 'token slots', value: fmtInt(C.start.kv_cache_tokens) },
        { label: 'capacity', value: `${C.capacity_req_s} req/s` },
        { label: 'with a cache of 6,144 tokens', value: `${fmtInt(C.preempt.preempt_small_kv.preemptions)} preemptions`, tone: 'waste' },
      ]} />
      <p className="vllm-demo-note">
        The same server with its cache cut to {fmtInt(C.small_kv_tokens)} tokens had to preempt: {C.preempt.preempt_small_kv.req_s} requests per second against {C.preempt.preempt_baseline.req_s},
        and the first token after {fmt(C.preempt.preempt_small_kv.ttft / 1000, 1)} s against {fmt(C.preempt.preempt_baseline.ttft / 1000, 1)} s (512-token prompts and answers, 32 at once).
        The full run is in <More to={COLAB}>LLM Inference, Part 8</More>.
      </p>
    </>
  )
}

export default function Results() {
  const [v, setV] = useState<'latency' | 'batch' | 'colab'>('latency')
  return (
    <Part id="vllm-results" n={6} title="The results" lead={<>
      <p>
        The paper tested vLLM against earlier systems with real request traces. Here are its numbers, our simulator of that test, and a real vLLM server on a free Colab GPU.
        In the first chart, the load is the <Tip tip={T.rate}>request rate</Tip> and the cost is the <Tip tip={T.norm}>normalized latency</Tip>.
      </p></>}
      more={<>Read more: <More to={`/papers/vllm/vllm-latency-against-load#the-papers-plot`}>Part 5, latency against request rate</More> and <More to={COLAB}>LLM Inference, Part 8, vLLM on Colab</More>.</>}>
      <Bar><Field label="Chart"><Seg label="Chart" value={v} onChange={setV} options={[
        { v: 'latency', label: 'Latency against load' }, { v: 'batch', label: 'Requests at once' }, { v: 'colab', label: 'Real vLLM on a T4' }]} /></Field></Bar>
      {v === 'latency' && <Latency />}
      {v === 'batch' && <Batch />}
      {v === 'colab' && <Colab />}
    </Part>
  )
}
