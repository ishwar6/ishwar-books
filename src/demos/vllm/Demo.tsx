/* The vLLM demo (/papers/vllm/demo): six tabs, in the order of the series.
   1. The KV cache, sized (KvSize.tsx)        4. Sharing blocks (Sharing.tsx)
   2. Booked ahead: the waste (Waste.tsx)     5. The scheduler, live (Scheduler.tsx)
   3. PagedAttention (Paged.tsx)              6. The results (Results.tsx)
   The engine is sim.ts, a TypeScript copy of our minivllm package; data.ts and results.json hold the sourced numbers. */
import { useEffect } from 'react'
import { Link } from 'react-router-dom'
import DemoTabs from '../../components/DemoTabs'
import { Tip } from '../../components/DemoTip'
import KvSize from './KvSize'
import Waste from './Waste'
import Paged from './Paged'
import Sharing from './Sharing'
import Scheduler from './Scheduler'
import Results from './Results'
import * as sim from './sim'
import { WORKLOADS } from './data'
import { BG, CODE, DEMO_CODE } from './links'
import './vllm-demo.css'

export default function Demo() {
  useEffect(() => {
    // for code/papers/vllm/demo/check_browser.mjs: the same engine the page runs
    (window as unknown as { __vllmDemo: unknown }).__vllmDemo = { sim, workloads: WORKLOADS }
  }, [])
  return (
    <div className="vllm-demo">
      <p className="vllm-demo-intro">
        A language model on a GPU writes one token at a time and keeps the memory of every request in its <Tip tip={<><b>KV cache</b>: the keys and values of
        every token a request has seen, kept so that each new token does not compute them again.</>}>KV cache</Tip>. vLLM stores that memory in small blocks,
        as an operating system stores pages, and serves 2 to 4 times more requests on the same GPU. Follow it here end to end: size the cache, see the waste,
        then run blocks, sharing and a scheduler live. New to the KV cache? Start with <Link to={BG}>the Background page</Link>.
      </p>
      <DemoTabs id="vllm" label="Six steps through vLLM" tabs={[
        { id: 'size', label: 'The KV cache', content: <KvSize /> },
        { id: 'waste', label: 'The waste', content: <Waste /> },
        { id: 'paged', label: 'PagedAttention', content: <Paged /> },
        { id: 'share', label: 'Sharing', content: <Sharing /> },
        { id: 'schedule', label: 'The scheduler', content: <Scheduler /> },
        { id: 'results', label: 'The results', content: <Results /> },
      ]} />
      <p className="vllm-demo-foot">
        The page runs a TypeScript copy of <a href={CODE}>our minivllm package</a>; a browser check compares it with the Python original step by step.
        Every fixed number comes from the paper, from a saved run of the series, or from our Colab run (<a href={DEMO_CODE}>scripts and checks</a>).
      </p>
    </div>
  )
}
