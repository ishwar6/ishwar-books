---
title: "When to Split Prefill and Decode, and the Flags for Many GPUs"
description: "A simulation of four H100s compares separate prefill and decode GPUs with chunked prefill, and shows what the answer depends on. Then the vLLM and SGLang flags for many GPUs."
date: 2026-10-11
tags: [inference, distributed, parallelism, llm]
series: "LLM Inference from the Ground Up"
series_part: 34
motif: grid
accent: "#ff8a65"
---

You have four H100s and a chat service. You can let every GPU do everything, or keep two for reading prompts and two for writing answers. Which one serves more people on time?

[Separate GPUs for prefill and decode](inference-split-prefill-and-decode.md) stop a long prompt from freezing the answers of others. Prefill is the reading of a prompt, and decode is the writing. But there is a simpler way: **chunked prefill** cuts a long prompt into slices and mixes them with the writing.

This page compares the two in a simulation. The answer turns out to depend on the size of the slices, and on how well a GPU does two jobs at once. Then come the flags for each kind of split in vLLM and SGLang.

## A simulation: when is it worth it?

Engines have improved since the first papers on this split, mostly with [chunked prefill](inference-continuous-batching.md#chunked-prefill). So `disagg_sim.py` compares the options on equal hardware: **4 H100s that serve Llama 3.1 8B**. One iteration of a GPU costs

$$
t_{\text{iter}} = \max\!\left(\frac{W + V}{0.7\,B_{\text{HBM}}},\ \frac{\text{FLOPs}}{0.5\,F}\right) + 1\ \text{ms}
$$

$$W$$ is the 16 GB of weights and $$V$$ the KV cache of all running conversations. FLOPs is the arithmetic: two operations for each of the 8 billion weights, for every token. Attention adds $$2\times32\times4096\times T^2$$ for a whole prompt of $$T$$ tokens. Attention during the writing is left out. An H100 SXM reads $$B_{\text{HBM}}$$ = 3.35 TB/s from its memory and calculates at most $$F$$ = 989 TFLOP/s in BF16. The 70%, the 50% and the 1 ms are assumptions.

Try it for 32 conversations of 2,000 tokens. Each token of Llama 3.1 8B keeps $$2\times32\times8\times128\times2 = 131{,}072$$ bytes of cache, so $$V$$ is 8.4 GB. Reading takes 24.4 GB ÷ 2.345 TB/s = 10.4 ms. The arithmetic for 32 tokens takes only 1.0 ms. The larger one plus 1 ms gives **11.4 ms**.

The GPUs can work in three ways:

- **Shared, prefill first.** Every GPU does both jobs. A waiting prompt goes first and is read whole, while the running answers wait.
- **Shared, chunked.** Every GPU does both jobs. Each step writes one token for every running answer, and also reads from the waiting prompts: at most 512 prompt tokens in all, or at most 256. If one prompt ends early, the next uses the rest.
- **Split.** "2 + 2" means two GPUs that only read prompts and two that only write.

<figure class="scene3d"><div class="scene3d-box" data-scene="overlap"></div><figcaption>What the readers feel when a prompt of 2,000 tokens arrives, in the cost model above. Blue is reading memory, orange is arithmetic, and the longer bar sets the step. Compare slices of 512 with slices of 256, which fit behind the blue bar.</figcaption></figure>

A shared or writing GPU takes a request only if its prompt and its whole answer fit in memory, with 72 GB usable. That leaves room for about 427,000 tokens of cache. A GPU that only reads keeps room for the prompt, until its cache has arrived on a writing GPU.

The chat workload has prompts of 1,000 to 3,000 tokens and answers of 100 to 400. The long workload has prompts of 8,000 to 16,000 and answers of 50 to 200. Every length in a range is equally likely, and requests arrive at random (a Poisson process). I tried a list of request rates. Each rate ran with 20 different samples of traffic, of 120 simulated seconds each. Every sample starts with idle GPUs and ends with its last answer. All requests count together.

**Goodput** here is the highest rate I tried at which at least 90% of the requests meet both limits. This is DistServe's meaning. (In `vllm bench serve` the word means something else: the requests that met the limits, per second of the test.) The first limit is on the time to the first token, which counts here at the end of prefill, before the cache travels. The second is on the average time per token of one request (TPOT):

$$
\text{TPOT} = \frac{t_{\text{last}} - t_{\text{first}}}{O - 1}
$$

$$t_{\text{first}}$$ and $$t_{\text{last}}$$ are the times of the first and the last token, and $$O$$ is the number of tokens in the answer. Single gaps can be longer. The three pairs of limits are:

- **relaxed:** first token in 1 s, then 40 ms per token;
- **fast first token:** 0.5 s, then 15 ms;
- **fast streaming:** 1 s, then 12 ms.

<figure class="fig"><svg viewBox="0 0 760 340" role="img" aria-label="Simulated share of requests that meet both limits as load rises on 4 GPUs. The last rate with 90% on time, in requests per second. Chat with a fast first token: prefill first 16, chunks of 512 28, chunks of 256 40, split 2 + 2 26. Long prompts with fast streaming: prefill first 1, chunks of 512 2, chunks of 256 5, split 2 + 2 2."><defs><marker id="ah7" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-note" x="205.0" y="24.0" text-anchor="middle">chat, fast first token (0.5 s, 15 ms)</text><line class="grid" x1="60.0" y1="250.0" x2="350.0" y2="250.0"/><text class="t-tick" x="54.0" y="254.0" text-anchor="end">0%</text><line class="grid" x1="60.0" y1="150.0" x2="350.0" y2="150.0"/><text class="t-tick" x="54.0" y="154.0" text-anchor="end">50%</text><line class="base-line" x1="60.0" y1="70.0" x2="350.0" y2="70.0"/><text class="t-tick" x="54.0" y="74.0" text-anchor="end">90%</text><line class="grid" x1="60.0" y1="50.0" x2="350.0" y2="50.0"/><text class="t-tick" x="54.0" y="54.0" text-anchor="end">100%</text><text class="t-tick" x="92.2" y="268.0" text-anchor="middle">8</text><text class="t-tick" x="135.2" y="268.0" text-anchor="middle">16</text><text class="t-tick" x="178.1" y="268.0" text-anchor="middle">24</text><text class="t-tick" x="221.1" y="268.0" text-anchor="middle">32</text><text class="t-tick" x="264.1" y="268.0" text-anchor="middle">40</text><text class="t-tick" x="307.0" y="268.0" text-anchor="middle">48</text><text class="t-tick" x="350.0" y="268.0" text-anchor="middle">56</text><text class="t-tick" x="205.0" y="286.0" text-anchor="middle">requests per second;  goodput (90% met):</text><polyline class="l3" points="60.0,50.0 70.7,50.0 81.5,50.0 92.2,50.0 103.0,50.0 113.7,50.0 124.4,50.5 135.2,57.5 145.9,88.7 156.7,157.9 167.4,216.6 178.1,239.9 188.9,245.5 199.6,246.8 210.4,247.7 221.1,248.4 231.9,249.2 242.6,249.9 253.3,250.0 264.1,250.0 274.8,250.0 285.6,250.0 296.3,250.0 307.0,250.0 317.8,250.0 328.5,250.0 339.3,250.0 350.0,250.0"/><g class="mark"><title>prefill first: 96.3% pass at 16 req/s</title><circle class="s3" cx="135.2" cy="57.5" r="5"/></g><rect class="s3" x="60.0" y="297.0" width="10.0" height="10.0" rx="2"/><text class="t-tick" x="76.0" y="306.0" text-anchor="start">prefill first: 16 req/s</text><polyline class="l1" points="60.0,50.0 70.7,50.0 81.5,50.0 92.2,50.0 103.0,50.0 113.7,50.0 124.4,50.0 135.2,50.0 145.9,50.0 156.7,50.0 167.4,50.0 178.1,50.0 188.9,50.6 199.6,55.5 210.4,75.9 221.1,121.8 231.9,176.9 242.6,218.4 253.3,237.2 264.1,243.4 274.8,245.3 285.6,246.0 296.3,246.7 307.0,247.9 317.8,249.0 328.5,249.9 339.3,250.0 350.0,250.0"/><g class="mark"><title>chunks of 512: 97.3% pass at 28 req/s</title><circle class="s1" cx="199.6" cy="55.5" r="5"/></g><rect class="s1" x="210.0" y="297.0" width="10.0" height="10.0" rx="2"/><text class="t-tick" x="226.0" y="306.0" text-anchor="start">chunks of 512: 28 req/s</text><polyline class="l4" points="60.0,50.0 70.7,50.0 81.5,50.0 92.2,50.0 103.0,50.0 113.7,50.0 124.4,50.0 135.2,50.0 145.9,50.0 156.7,50.0 167.4,50.0 178.1,50.0 188.9,50.0 199.6,50.0 210.4,50.0 221.1,50.0 231.9,50.0 242.6,50.2 253.3,51.7 264.1,60.0 274.8,97.0 285.6,184.2 296.3,228.4 307.0,237.8 317.8,241.3 328.5,243.3 339.3,244.5 350.0,245.4"/><g class="mark"><title>chunks of 256: 95.0% pass at 40 req/s</title><circle class="s4" cx="264.1" cy="60.0" r="5"/></g><rect class="s4" x="60.0" y="315.0" width="10.0" height="10.0" rx="2"/><text class="t-tick" x="76.0" y="324.0" text-anchor="start">chunks of 256: 40 req/s</text><polyline class="l2" points="60.0,50.0 70.7,50.0 81.5,50.0 92.2,50.0 103.0,50.0 113.7,50.0 124.4,50.0 135.2,50.0 145.9,50.1 156.7,50.2 167.4,51.0 178.1,54.5 188.9,67.8 199.6,111.7 210.4,206.8 221.1,242.6 231.9,246.5 242.6,247.5 253.3,248.1 264.1,248.5 274.8,248.8 285.6,248.9 296.3,249.0 307.0,249.1 317.8,249.2 328.5,249.3 339.3,249.3 350.0,249.4"/><g class="mark"><title>split 2 + 2: 91.1% pass at 26 req/s</title><circle class="s2" cx="188.9" cy="67.8" r="5"/></g><rect class="s2" x="210.0" y="315.0" width="10.0" height="10.0" rx="2"/><text class="t-tick" x="226.0" y="324.0" text-anchor="start">split 2 + 2: 26 req/s</text><text class="t-note" x="565.0" y="24.0" text-anchor="middle">long prompts, fast streaming (1 s, 12 ms)</text><line class="grid" x1="420.0" y1="250.0" x2="710.0" y2="250.0"/><line class="grid" x1="420.0" y1="150.0" x2="710.0" y2="150.0"/><line class="base-line" x1="420.0" y1="70.0" x2="710.0" y2="70.0"/><text class="t-tick" x="414.0" y="74.0" text-anchor="end">90%</text><line class="grid" x1="420.0" y1="50.0" x2="710.0" y2="50.0"/><text class="t-tick" x="420.0" y="268.0" text-anchor="middle">1</text><text class="t-tick" x="464.6" y="268.0" text-anchor="middle">3</text><text class="t-tick" x="509.2" y="268.0" text-anchor="middle">5</text><text class="t-tick" x="553.8" y="268.0" text-anchor="middle">7</text><text class="t-tick" x="598.5" y="268.0" text-anchor="middle">9</text><text class="t-tick" x="643.1" y="268.0" text-anchor="middle">11</text><text class="t-tick" x="687.7" y="268.0" text-anchor="middle">13</text><text class="t-tick" x="565.0" y="286.0" text-anchor="middle">requests per second;  goodput (90% met):</text><polyline class="l3" points="420.0,56.6 442.3,94.0 464.6,155.2 486.9,206.6 509.2,235.9 531.5,246.7 553.8,249.9 576.2,250.0 598.5,250.0 620.8,250.0 643.1,250.0 665.4,250.0 687.7,250.0 710.0,250.0"/><g class="mark"><title>prefill first: 96.7% pass at 1 req/s</title><circle class="s3" cx="420.0" cy="56.6" r="5"/></g><rect class="s3" x="420.0" y="297.0" width="10.0" height="10.0" rx="2"/><text class="t-tick" x="436.0" y="306.0" text-anchor="start">prefill first: 1 req/s</text><polyline class="l1" points="420.0,51.0 442.3,64.2 464.6,99.5 486.9,154.0 509.2,201.9 531.5,230.9 553.8,244.5 576.2,249.3 598.5,249.9 620.8,250.0 643.1,250.0 665.4,250.0 687.7,250.0 710.0,250.0"/><g class="mark"><title>chunks of 512: 92.9% pass at 2 req/s</title><circle class="s1" cx="442.3" cy="64.2" r="5"/></g><rect class="s1" x="570.0" y="297.0" width="10.0" height="10.0" rx="2"/><text class="t-tick" x="586.0" y="306.0" text-anchor="start">chunks of 512: 2 req/s</text><polyline class="l4" points="420.0,50.0 442.3,50.1 464.6,50.5 486.9,52.6 509.2,59.6 531.5,81.4 553.8,142.7 576.2,229.4 598.5,245.4 620.8,247.4 643.1,248.0 665.4,248.4 687.7,248.6 710.0,248.8"/><g class="mark"><title>chunks of 256: 95.2% pass at 5 req/s</title><circle class="s4" cx="509.2" cy="59.6" r="5"/></g><rect class="s4" x="420.0" y="315.0" width="10.0" height="10.0" rx="2"/><text class="t-tick" x="436.0" y="324.0" text-anchor="start">chunks of 256: 5 req/s</text><polyline class="l2" points="420.0,50.2 442.3,56.8 464.6,82.4 486.9,179.6 509.2,245.5 531.5,247.8 553.8,248.4 576.2,248.9 598.5,249.2 620.8,249.3 643.1,249.4 665.4,249.5 687.7,249.5 710.0,249.5"/><g class="mark"><title>split 2 + 2: 96.6% pass at 2 req/s</title><circle class="s2" cx="442.3" cy="56.8" r="5"/></g><rect class="s2" x="570.0" y="315.0" width="10.0" height="10.0" rx="2"/><text class="t-tick" x="586.0" y="324.0" text-anchor="start">split 2 + 2: 2 req/s</text></svg><figcaption>Simulated share of requests that meet both limits, on 4 GPUs. Such a pair of limits is called an SLO, a service-level objective. The dots mark the last rate I tried where at least 90% pass. That rate is the goodput.</figcaption></figure>

The simulated goodput of the four GPUs together, in requests per second. First the chat workload:

| Chat | Relaxed | Fast first token | Fast streaming |
|---|---|---|---|
| Shared, prefill first | 30 | 16 | 10 |
| Shared, chunks of 512 | **48** | 28 | 18 |
| Shared, chunks of 256 | 42 | **40** | **42** |
| Split, 1 + 3 | 12 | 10 | 12 |
| Split, 2 + 2 | 28 | 26 | 20 |
| Split, 3 + 1 | 24 | 14 | 8 |

Then the long prompts. They have no column for a fast first token, because no layout can reach it. A prompt of 12,000 tokens takes 466 ms to read on an idle GPU, and one of 16,000 takes 654 ms. Up to 12,756 tokens can be read in 0.5 s. That is only about 59% of these prompts, and we ask for 90%.

| Long prompts | Relaxed | Fast streaming |
|---|---|---|
| Shared, prefill first | 4 | 1 |
| Shared, chunks of 512 | **6** | 2 |
| Shared, chunks of 256 | 5 | **5** |
| Split, 1 + 3 | under 1 | under 1 |
| Split, 2 + 2 | 2 | 2 |
| Split, 3 + 1 | 4 | 2 |

- **Splitting removes the freezes that prompts cause, and so do small chunks.** Take chat at 16 requests per second, and look at the longest 1% of the gaps between tokens. They start at 99 ms with prefill first, and at 19 ms with chunks of 512. With 2 + 2 it is 12 ms, and with chunks of 256 it is 10 ms.
- **A split can add another pause.** A finished prompt may wait until a writing GPU has room. Take 3 + 1 at 24 chat requests per second, where 99.5% meet the relaxed limits. Still, 3.2% waited more than a second for their second token, and one waited 2.9 s. TPOT is an average and hides this.
- **The chunk size matters.** With a limit of 12 ms per token, 2 + 2 serves 20 chat requests per second. Chunks of 512 serve 18, so the split wins. Chunks of 256 serve 42, so it loses.
- **Smaller is not always better.** With relaxed limits, chunks of 512 serve more than chunks of 256, because each step reads more of the prompts.
- **The ratio matters too.** The same four GPUs serve 12, 28 or 24 relaxed chat requests, depending only on the split.

Why does sharing do so well here? Writing mostly waits for memory, and reading prompts needs arithmetic. A shared GPU can do both in the same step. In a split, each GPU uses mostly one of the two. And with only four GPUs there are only three ways to split them, so the ratio rarely fits the traffic.

### One assumption can turn the result around

My cost model lets arithmetic and memory reads overlap perfectly, so a step takes only the longer of the two. That flatters small chunks. So I ran the chat workload again with **no overlap**, where a step takes the sum of both:

| Chat, no overlap | Relaxed | Fast first token | Fast streaming |
|---|---|---|---|
| Shared, chunks of 512 | **28** | 14 | 10 |
| Shared, chunks of 256 | 22 | 14 | 10 |
| Split, 2 + 2 | 26 | **22** | **14** |

Now the split wins both fast cases, and the chunk size hardly matters there. A real GPU can also be slower than both models, because the 70%, the 50% and the 1 ms are guesses. So **no simulation can choose for you**. Tune the chunk size on your own engine, then compare it with a split on your own traffic.

Do not copy my 256 or 512 into an engine. In vLLM, `--max-num-batched-tokens` covers the prompt tokens **and** the running answers. In SGLang, `--chunked-prefill-size` sets the slice, and only `--enable-mixed-chunk` mixes it with the writing.

Test more than once, because close results flip. In the first model, take long prompts at 3 requests per second with fast streaming. There 2 + 2 reached 90% in only 3 of the 20 samples.

vLLM's documentation warns: "Disaggregated prefill DOES NOT improve throughput". Throughput counts all finished work, late or not, so it is not the goodput of my tables. The documentation splits for other reasons: separate control of the first token and the later ones, and of the slowest gaps. It adds that the right chunk size is hard to find in practice. At a larger scale some teams do report more throughput. The [llm-d project](https://github.com/llm-d/llm-d) lists results from 10–30% up to 70% higher, on clusters of newer GPUs.

So split the two phases when:

- the streaming must be fast, and no chunk size you tried meets your limits;
- you have enough GPUs to choose the ratio finely;
- the phases need different layouts, like the [EP32 and EP144 of DeepSeek](inference-expert-parallelism.md#deepseek-v3-in-production), experts over 32 GPUs and over 144;
- the network is [fast enough for the KV cache](inference-split-prefill-and-decode.md#hide-the-trip-behind-the-reading).

For one or two servers of a mid-sized model, start with chunked prefill on every GPU. It is simpler, and with relaxed limits it served the most in both of my models.

<details>
<summary>The core of the simulator, its output, and vLLM's documentation page</summary>

```python
def iter_time(decode_reqs, prefill_tokens, extra_flops=0.0, earlier=0):
    kv = (sum(r['ctx'] for r in decode_reqs) + earlier) * KV_TOK   # the running answers, and earlier chunks of a prompt
    toks = len(decode_reqs) + prefill_tokens
    return max((W_BYTES + kv) / HBM, (2 * P * toks + extra_flops) / PEAK) + OVH
```

After a split, the cache of a prompt with $$T$$ tokens reaches a decode GPU after $$T \times 128\ \text{KiB} / 450\ \text{GB/s}$$. Among those with room, it goes to the one with the fewest answers, running or on their way. Overlapping trips do not slow each other. It leaves its prefill GPU only when there is room.

SGLang normally sends the first token later than my simulator: together with the second. With `--disaggregation-decode-first-token-stream admission` it leaves when the decode server takes the request.

[![Terminal output of disagg_sim.py, for the chat and long workloads. It gives the goodput of each layout, with chunks of 512 and 256 for the shared one, under three SLOs. The script calls them loose (relaxed here), tight (fast first token) and strict (fast streaming). For several request rates it also gives the p90 of TTFT and TPOT, the p99 gap between tokens, and SLO attainment.](/img/multigpu/disagg_sim-run.png)](/img/multigpu/disagg_sim-run.png)

> [!PAPER] vLLM documentation · Disaggregated Prefilling (experimental) · Why disaggregated prefilling?
> [![vLLM docs: Why disaggregated prefilling? Two main reasons. Tuning time-to-first-token and inter-token-latency separately: disaggregated prefilling puts prefill and decode phase of LLM inference inside different vLLM instances, which gives you the flexibility to assign different parallel strategies (e.g. tp and pp) to tune TTFT without affecting ITL, or to tune ITL without affecting TTFT. Controlling tail ITL: without disaggregated prefilling, vLLM may insert some prefill jobs during the decoding of one request, which results in higher tail latency; chunked prefill with a proper chunk size also can achieve the same goal, but in practice it is hard to figure out the correct chunk size value. Note: Disaggregated prefill DOES NOT improve throughput.](/img/multigpu/vllm-disagg-doc.png)](/img/multigpu/vllm-disagg-doc.png)
>
> **What it says:** the two reasons are "Tuning time-to-first-token (TTFT) and inter-token-latency (ITL) separately" and "Controlling tail ITL".
>
> [Read the page](https://docs.vllm.ai/en/latest/features/disagg_prefill/)

</details>

## Real systems today

The open-source engines have flags for every way to use many GPUs: [tensor parallelism](inference-tensor-parallelism.md) (TP), [pipeline parallelism](inference-pipeline-parallelism-and-layouts.md) (PP), [expert parallelism](inference-expert-parallelism.md) (EP) and the split of prefill and decode. For most of them, one or two flags are enough. The split also needs separate servers and a router. I checked these against the documentation on 31 December 2026. Flags change, so check the pages for your version.

### vLLM and SGLang

| Idea | vLLM | SGLang |
|---|---|---|
| Tensor parallel | `--tensor-parallel-size 8` | `--tp-size 8` |
| Pipeline parallel | `--pipeline-parallel-size 2` | `--pp-size 2` |
| Copies, or data-parallel attention | `--data-parallel-size 8` | `--dp-size 8` for copies, or `--tp-size 8 --attn-dp-size 8` for 8 attention groups |
| Expert parallel | `--enable-expert-parallel` (EP = TP × DP, without context parallelism) | `--tp-size 8 --ep-size 8` |
| All-to-all method | `--all2all-backend`, default `auto` | `--moe-a2a-backend`, for example `deepep` |
| Move experts by load | `--enable-eplb` | `--enable-eplb` |
| Room for copies, here 8 | `--eplb-config '{"num_redundant_experts":8}'` | `--ep-num-redundant-experts 8` |
| Split prefill and decode | `--kv-transfer-config` on each server, plus a proxy; marked experimental | `--disaggregation-mode prefill` or `decode` |

In vLLM the rows about experts build on each other. `--enable-eplb` needs `--enable-expert-parallel` and a group of more than one GPU. It then moves experts by load. The row below it sets the number of extra places for copies.

In SGLang, `--attn-dp-size` cuts the TP group into attention groups, so it must divide `--tp-size`. It does not work together with `--dp-size` above 1. `--ep-size` also works inside the TP group and must divide `--tp-size`. `--enable-eplb` then moves experts within such a group.

For a split in vLLM, you start one server for prefill and one for decode. In each, the flag names the connector that moves the cache and the role of the server. A proxy then sends every request through both. The [NixlConnector guide](https://docs.vllm.ai/en/latest/features/nixl_connector_usage/) has the full commands.

vLLM's guide gives [the rules for a layout](inference-pipeline-parallelism-and-layouts.md#choosing-a-layout) in the same order: one GPU, then TP inside a node, then PP across nodes. On GPUs without NVLink, "frequent tensor parallel collectives can be expensive", so compare TP and PP at your own load.

Meta's Llama models need permission first. Ask for access on their Hugging Face page, and log in on the server with `hf auth login`.

```bash
# Llama 3.1 70B on one 8-GPU node
vllm serve meta-llama/Llama-3.1-70B-Instruct --host 127.0.0.1 --tensor-parallel-size 8

# A model too big for one node: TP inside each of 2 nodes, PP across them. First join the nodes in a Ray cluster,
# as the docs describe. Put the name of your model in place of MODEL
vllm serve MODEL --host 127.0.0.1 --tensor-parallel-size 8 --pipeline-parallel-size 2 --distributed-executor-backend ray

# DeepSeek-V3 on one node of 8 H200s (141 GB each): attention copied 8 ways, experts spread over 8 GPUs
vllm serve deepseek-ai/DeepSeek-V3-0324 --host 127.0.0.1 --tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel
```

`--host 127.0.0.1` lets only programs on the same machine reach the server. Without it, vLLM listens on every network address and asks for no password. The traffic between nodes is not protected either. So keep the nodes on a private network, and put [a firewall and a login](https://docs.vllm.ai/en/latest/usage/security/) in front of any server that others can reach.

In SGLang, split prefill and decode is three commands, each in its own terminal, with one GPU for each phase. This example moves the cache with Mooncake, the default. It needs a network card with [RDMA](llm-inference-7-beyond-one-gpu.md#inside-a-server-and-between-servers), which copies data straight into the memory of another machine. Put your card's name in place of `mlx5_roce0`. The first line installs Mooncake (for CUDA 13) and the router. First activate SGLang's environment in all three terminals:

```bash
# the router is already in SGLang's Docker images
uv pip install "mooncake-transfer-engine-cuda13==0.3.14" sgl-router

sglang serve --model-path meta-llama/Llama-3.1-8B-Instruct \
  --disaggregation-mode prefill --port 30000 --disaggregation-ib-device mlx5_roce0
sglang serve --model-path meta-llama/Llama-3.1-8B-Instruct \
  --disaggregation-mode decode --port 30001 --base-gpu-id 1 --disaggregation-ib-device mlx5_roce0
sgl-router --model-id meta-llama/Llama-3.1-8B-Instruct --no-tokenizer \
  --worker-urls http://127.0.0.1:30000 http://127.0.0.1:30001 --host 127.0.0.1 --port 8000
```

The router sends each request to both servers. The prefill server then sends the KV cache straight to the decode server. SGLang's own example uses `--host 0.0.0.0`, which opens the router to every network the machine is on. Do that only behind a firewall and a login.

Wait until `http://127.0.0.1:8000/readiness` returns HTTP 200 before you send requests.

<details>
<summary>Two vLLM documentation pages, as they were in October 2026</summary>

> [!PAPER] vLLM documentation · Parallelism and Scaling
> [![vLLM docs: To choose a distributed inference strategy for a single-model replica: Single GPU (no distributed inference) if the model fits on a single GPU. Single-node multi-GPU using tensor parallel inference if the model is too large for a single GPU but fits on a single node with multiple GPUs, for example tensor_parallel_size=4 on a node with 4 GPUs. Multi-node multi-GPU using tensor parallel and pipeline parallel inference if the model is too large for a single node: set tensor_parallel_size to the number of GPUs per node and pipeline_parallel_size to the number of nodes, for example 8 and 2 for 2 nodes with 8 GPUs. Edge case: if the GPUs on the node do not have NVLINK interconnect (e.g. L40S), leverage pipeline parallelism instead of tensor parallelism for higher throughput and lower communication overhead.](/img/multigpu/vllm-parallelism-doc.png)](/img/multigpu/vllm-parallelism-doc.png)
>
> **What it says:** one GPU if the model fits, TP inside a node, and TP with PP across nodes. The "edge case" recommends PP on GPUs without NVLink. The current page is more careful, and asks you to compare both.
>
> [Read the page](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/)

The all-to-all methods in vLLM. Since then a new default, `auto`, picks a method for your hardware:

[![vLLM docs, the communication backends for expert parallelism, selected with the all2all-backend option. The default is allgather_reducescatter, for general use. For multi-node prefill there is deepep_high_throughput, for prefill-dominated workloads. For multi-node decode there is deepep_low_latency, with CUDA graph support, for low-latency workloads.](/img/multigpu/vllm-ep-doc.png)](/img/multigpu/vllm-ep-doc.png)

</details>

### The orchestration layer: Dynamo and llm-d

In a cluster, something must know where each KV cache is, move it between machines, and give more GPUs to the phase that needs them. Two open-source projects do this around the engines:

- **[NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo)** is an "orchestration layer above inference engines" such as SGLang, TensorRT-LLM and vLLM. It scales the prefill and decode groups separately. It prefers a GPU that already has the KV cache of a request, if that GPU is not too busy. Its transfer library, [NIXL](https://github.com/ai-dynamo/nixl), also works inside vLLM and SGLang.
- **[llm-d](https://github.com/llm-d/llm-d)** does the same job on Kubernetes. Its [tested recipes](https://llm-d.ai/docs/well-lit-paths) cover cache-aware routing, split prefill and decode, and wide expert parallelism.

Neither replaces the parallelism inside an engine. They decide which engine gets a request and where its cache goes, like [routing across copies](inference-routing-and-autoscaling.md#routing-across-replicas).

## Summary

> [!TAKEAWAYS]
> - On four simulated H100s, **shared GPUs with chunked prefill serve the most relaxed chat requests**: 48 per second, against 28 for the best split.
> - With a limit of 12 ms per token, a 2 + 2 split serves 20 chat requests per second. It beats chunks of 512 (18) and loses to chunks of 256 (42).
> - If arithmetic and memory reads cannot overlap, the split wins that case: 14 against 10. So **tune the chunks, then measure both** on your own engine.
> - The ratio matters. The same four GPUs serve 12, 28 or 24 relaxed chat requests with 1, 2 or 3 of them on prefill.
> - In vLLM and SGLang, flags turn on each kind of parallelism. A split also needs separate servers and a router. Dynamo and llm-d work one level higher: they choose the engine, and move the KV cache.

**Check yourself**

<details>
<summary>An answer has 101 tokens. The last one comes 1.2 s after the first. What is its TPOT, and does it meet a limit of 12 ms?</summary>

1.2 s ÷ 100 = 12 ms. It just meets the limit.

</details>

<details>
<summary>Why does a split of only four GPUs often lose?</summary>

There are only three ways to split four GPUs, so the ratio rarely fits the traffic, and one side has time to spare. A shared GPU can also read a slice of a prompt while it waits for memory to write the next tokens.

</details>

<details>
<summary>A model is too big for one server, and you have two servers with 8 GPUs each. Which two vLLM flags set the layout?</summary>

`--tensor-parallel-size 8` for the GPUs inside each server, and `--pipeline-parallel-size 2` for the two servers. With a Ray cluster, vLLM also needs `--distributed-executor-backend ray`.

</details>

**Next:** [vLLM on a free GPU](llm-inference-8-vllm-on-colab.md). It starts a real server on a free GPU, and shows what happens to the speed as more users join.

<details>
<summary>Run the code of this page</summary>

The scripts are in [`code/multigpu`](https://github.com/ishwar6/ishwar-books/tree/main/code/multigpu). None of them needs an NVIDIA GPU.

```bash
python code/multigpu/disagg_sim.py      # shared against split, for the two kinds of traffic (about 15 minutes)
python code/multigpu/disagg_overlap.py  # the chat traffic again, with no overlap
```

</details>

## References

1. vLLM documentation. [Parallelism and Scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/), [Expert Parallel Deployment](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/), [Disaggregated Prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/), [Security](https://docs.vllm.ai/en/latest/usage/security/).
2. SGLang documentation. [Server Arguments](https://docs.sglang.io/docs/advanced_features/server_arguments), [PD Disaggregation](https://docs.sglang.io/docs/advanced_features/pd_disaggregation).
3. [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) and its [documentation](https://docs.nvidia.com/dynamo/). [llm-d](https://github.com/llm-d/llm-d) and its [well-lit paths](https://llm-d.ai/docs/well-lit-paths).
4. NVIDIA. [H200](https://www.nvidia.com/en-us/data-center/h200/), for its memory.
5. Y. Zhong et al. [*DistServe*](https://arxiv.org/abs/2401.09670). OSDI 2024. The meaning of goodput.
6. My results: [disaggregation](https://github.com/ishwar6/ishwar-books/blob/main/code/multigpu/results/disagg_sim.json), [the run with no overlap](https://github.com/ishwar6/ishwar-books/blob/main/code/multigpu/results/disagg_overlap.json).
