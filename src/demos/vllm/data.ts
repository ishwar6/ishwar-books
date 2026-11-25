/* Fixed numbers of the vLLM demo, each with its source.
   "paper" = Kwon et al., SOSP 2023 (arXiv 2309.06180); "Part N" = our series, with the saved file in code/papers/vllm/results/;
   "Colab" = our real vLLM run, code/vllm-colab/vllm_colab_results.json. The live simulators make every other number. */
import results from './results.json'
import type { Clock, ReqSpec } from './sim'

export const R = results

/** Bytes are shown in binary units, named as the paper names them: 1 KB = 1,024 bytes, 1 GB = 2^30 bytes (Part 5 shows
 *  that Table 1 reads GB this way). */
export const KB = 1024, MB = 1024 ** 2, GB = 1024 ** 3

export type Setup = {
  id: string; label: string; model: string; gpu: string; source: string
  layers: number; heads: number; kvHeads: number; headDim: number; bytes: number; maxLen: number
  totalGB: number; weightsGB: number; kvGB: number; otherGB: number; unusedGB?: number; tableSlots?: string
}

/** Tab 1. OPT rows: paper Table 1 (GPUs, memory for weights and KV cache, slots) and the layer and hidden sizes of
 *  Part 5's Table 1 check; OPT-13B's 40 heads of 128 give its 5,120 numbers. Qwen: Colab (kv_math, starts[0]). */
export const SETUPS: Setup[] = [
  { id: 'opt13', label: 'OPT-13B on one A100', model: 'OPT-13B', gpu: 'one A100, 40 GB', source: 'paper, Table 1 and §3',
    layers: 40, heads: 40, kvHeads: 40, headDim: 128, bytes: 2, maxLen: 2048, totalGB: 40, weightsGB: 26, kvGB: 12, otherGB: 2, tableSlots: '15.7K' },
  { id: 'opt66', label: 'OPT-66B on 4 A100s', model: 'OPT-66B', gpu: '4 A100s, 160 GB', source: 'paper, Table 1',
    layers: 64, heads: 72, kvHeads: 72, headDim: 128, bytes: 2, maxLen: 2048, totalGB: 160, weightsGB: 132, kvGB: 21, otherGB: 7, tableSlots: '9.7K' },
  { id: 'opt175', label: 'OPT-175B on 8 A100s', model: 'OPT-175B', gpu: '8 A100s of 80 GB, 640 GB', source: 'paper, Table 1',
    layers: 96, heads: 96, kvHeads: 96, headDim: 128, bytes: 2, maxLen: 2048, totalGB: 640, weightsGB: 346, kvGB: 264, otherGB: 30, tableSlots: '60.1K' },
  { id: 'qwen', label: 'Qwen2.5-1.5B on a Colab T4', model: 'Qwen2.5-1.5B-Instruct', gpu: 'one T4, 15 GB', source: 'our Colab run, vLLM 0.33.0',
    layers: 28, heads: 12, kvHeads: 2, headDim: 128, bytes: 2, maxLen: 4096, totalGB: 15, weightsGB: 2.98, kvGB: 8.38,
    otherGB: +(15 * 0.85 - 2.98 - 8.38).toFixed(2), unusedGB: +(15 * 0.15).toFixed(2) },
]

/** Part 3 (results/part3.json, fig6 and fig7): request A of Figure 6 and request B of Figure 7, word by word. */
export const SENT_A = ['Four', 'score', 'and', 'seven', 'years', 'ago', 'our', 'fathers', 'brought', 'forth']
export const SENT_B = ['It', 'was', 'the', 'best', 'of', 'times']
export const PROMPT_A = 7, PROMPT_B = 4

/** Paper, Figure 2: share of the KV cache memory, OPT-13B serving (§6.2). Orca (Oracle) has no internal fragmentation;
 *  for vLLM the figure gives only the 96.3% of token states, so the rest stays one piece. */
export const FIG2: { sys: string; token: number; reserved: number; internal: number; external: number; rest?: number }[] = [
  { sys: 'Orca (Max)', token: 20.4, reserved: 13.3, internal: 57.3, external: 8.9 },
  { sys: 'Orca (Pow2)', token: 26.8, reserved: 17.9, internal: 13.6, external: 41.6 },
  { sys: 'Orca (Oracle)', token: 38.2, reserved: 25.2, internal: 0, external: 36.6 },
  { sys: 'vLLM', token: 96.3, reserved: 0, internal: 0, external: 0, rest: 3.7 },
]

/** Tab 2: six toy requests (prompt p, answer o, arrival step) for the live simulator; the memory has 48 slots. */
export const WASTE_REQS: ReqSpec[] = [
  { p: 4, o: 20, at: 0 }, { p: 6, o: 3, at: 0 }, { p: 3, o: 9, at: 1 }, { p: 8, o: 14, at: 2 }, { p: 5, o: 5, at: 3 }, { p: 4, o: 12, at: 4 },
]

/** Paper, Figure 15 (OPT-13B, Alpaca) and §6.3 (ShareGPT ranges); ours: Part 4 (results/part4.json, sweep, OPT-125M, block 16). */
export const FIG15 = { sampling: { 2: 6.09, 4: 8.53, 6: 9.79 }, beam: { 2: 37.56, 4: 53.13, 6: 55.16 } }
export const SHAREGPT_SAVING = { sampling: '16.2% to 30.5%', beam: '44.3% to 66.3%' }

/** Paper, Figure 13: average number of batched requests, OPT-13B (ShareGPT at 2 req/s, Alpaca at 30 req/s). */
export const FIG13: Record<string, Record<string, number>> = {
  ShareGPT: { 'Orca (Max)': 7.0, 'Orca (Pow2)': 9.81, 'Orca (Oracle)': 13.62, vLLM: 30.42 },
  Alpaca: { 'Orca (Max)': 7.0, 'Orca (Pow2)': 43.24, 'Orca (Oracle)': 72.75, vLLM: 132.44 },
}

/** Part 4 (results/part4.json): the real beam search of Figure 9 (4 beams, blocks of 4, OPT-125M), and the
 *  parent of every beam at each step; and the prefix run of Figure 10 (41 tokens, blocks of 4). */
export const BEAM = { k: 4, B: 4, prompt: 7, contiguousCopy: 1029, cow: 22 }
export const PREFIX = { len: 41, blocks: 11, cow: 2 }

/** Tab 5 workloads. 'part6' is the preemption case of Part 6 (results/part6.json, preempt): 6 requests, 64 tokens each,
 *  12 blocks of 16; the other two are the fixed cases of code/papers/vllm/demo/make_reference.py. */
export const WORKLOADS: Record<string, { label: string; blocks: number; bs: number; reqs: ReqSpec[]; note: string }> = {
  part6: { label: 'Part 6 case', blocks: 12, bs: 16, note: 'six requests of Part 6, all at step 0, 64 new tokens each',
    reqs: [9, 24, 7, 8, 16, 8].map((p) => ({ p, o: 64, n: 1, at: 0 })) },
  arrivals: { label: 'Arrivals', blocks: 16, bs: 4, note: 'ten requests, one every 2 steps',
    reqs: [[8, 8], [9, 24], [3, 6], [11, 7], [8, 22], [3, 20], [6, 5], [4, 17], [9, 6], [6, 6]].map(([p, o], i) => ({ p, o, n: 1, at: 2 * i })) },
  samples: { label: 'Several answers', blocks: 20, bs: 4, note: 'eight requests, one every 3 steps; some ask for 2 or 3 answers',
    reqs: [[8, 12, 1], [10, 15, 1], [5, 16, 3], [8, 6, 3], [8, 12, 1], [5, 6, 3], [10, 8, 2], [7, 8, 3]].map(([p, o, n], i) => ({ p, o, n, at: 3 * i })) },
}

/** Part 5 (results/part5.json): the step-time fit (OPT-125M on our laptop) and the time to move a 1,024-token cache
 *  block by block (Figure 19 rebuilt). One block of B tokens costs out_ms / (1024 / B). */
export const CLOCK: Clock = {
  a: R.step.a, b: R.step.b, c: R.step.c, e: R.step.e,
  swapOutMs: (B) => (R.swap.blocks as Record<string, { out: number; in: number }>)[String(B)].out / (1024 / B),
  swapInMs: (B) => (R.swap.blocks as Record<string, { out: number; in: number }>)[String(B)].in / (1024 / B),
}

export const LETTERS = 'ABCDEFGHIJKLMNOP'
/** Each request keeps one data colour (c1 to c6) in every view. */
export const rc = (r: number) => `vllm-demo-r${r % 6}`
