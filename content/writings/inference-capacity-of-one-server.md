---
title: "How Much Traffic Can One LLM Server Take?"
description: "A batching engine slows down in two stages. Find the traffic at which its promise breaks, and test it without fooling yourself."
date: 2026-10-11
tags: [inference, serving, production, llm]
series: "LLM Inference from the Ground Up"
series_part: 22
motif: graph
accent: "#e8846b"
---

Your chat server runs well at 4 requests per second. Somebody asks: can it take 8? It can finish almost that many, and still nearly every user would be unhappy. This page looks for the highest traffic that one server can really promise, first in a simulation and then with a benchmark you can trust.

From [the page on latency](llm-inference-6-serving-in-production.md) you need these words:

- **TTFT** is the wait for the first token, and **ITL** is one gap between two tokens. **TPOT** is the average gap, and **E2E** the time of the whole answer.
- The **p99** is the value that 99% of requests beat.
- An **SLO** is a promise about these numbers, and **goodput** counts the requests per second that keep it.

The **KV cache** is the engine's notes on every running request, kept in GPU memory. **Prefill** reads the prompt, and **decode** writes the answer. All rates here belong to one small model on an Apple M5 Pro. The shapes are what carries over.

## A batching engine fills its seats first

An LLM engine does not serve one request at a time. With [continuous batching](inference-continuous-batching.md#continuous-batching) it serves many together, and the batch grows with the traffic. To see what that changes, I wrote a small model of an engine, `engine.py`. It follows the main loop of vLLM's scheduler, simplified:

1. Every request that has finished its prefill is chosen to write one token.
2. If the KV cache cannot hold those tokens, normally the newest running request is evicted first and recomputed later.
3. The rest of the step's token budget goes to prompts, in chunks, oldest first. The last chunk of a prompt also gives the first token of the answer. I set the budget to 2,048 tokens per step and the batch to at most 256 requests.
4. The step takes as long as the cost model says. Then its tokens appear, and the clock moves on.

The cost model is a formula fitted to 29 measurements of Qwen2.5-0.5B on the M5 Pro, 18 decode steps and 11 prefills:

$$
t_{\text{step}} \approx a + b \cdot n_{\text{new}} + g \cdot n_{\text{pairs}} + k \cdot n_{\text{read}}
$$

- $$a = 18.2$$ ms is the fixed cost of a step.
- $$n_{\text{new}}$$ is the number of tokens computed, at $$b = 48.0\ \mu$$s each.
- $$n_{\text{pairs}}$$ counts the attention pairs of a prefill, because each prompt token looks at every earlier one. Each costs $$g = 7.62$$ ns. For $$m$$ new prompt tokens after $$c$$ cached ones, $$n_{\text{pairs}} = mc + m(m+1)/2$$.
- $$n_{\text{read}}$$ is the number of positions read from the KV cache, each request's new tokens included. That is $$c + 1$$ for a decode and $$c + m$$ for a prefill chunk. Each costs $$k = 360$$ ns.

**An example.** Twenty requests decode together, each with 800 tokens of context. The step costs 18.2 ms fixed and 20 × 48 µs = 1.0 ms for the new tokens. It reads 20 × 801 = 16,020 positions, and × 360 ns that is 5.8 ms. That is 25 ms, and reading the notes already costs more than computing.

Now a prefill of 512 tokens with nothing cached. It has 512 × 513 ÷ 2 = 131,328 pairs, and reads 512 positions. So it costs 18.2 + 24.6 + 1.0 + 0.2 = 44.0 ms. The measurement was 43.5 ms.

The median error of the fit is 9% and the worst is 46%, so it shows shapes on this machine and no more.

Then I sent it traffic at 1 to 24 requests per second, 4,000 requests per rate. Prompts have a median of 512 tokens and answers a median of 128, some much longer. The SLO is TTFT ≤ 1 s and TPOT ≤ 50 ms, for at least 99% of requests. Latency, SLO share and throughput leave out the first 400 requests, which only warm it up. The batch column is an average over the steps, without the first tenth. Batch and throughput include the slow end, when no new requests come.

<figure class="scene3d"><div class="scene3d-box" data-scene="load"></div><figcaption>Four minutes of the simulated server at three loads. At 4 requests per second a few seats are taken and the words flow. At 8 a short queue appears now and then and clears again, but almost every stream is too slow. At 10 the seats fill up after about two minutes. The queue clears once more, then grows until the end.</figcaption></figure>

Two things happen, at two different loads.

| Requests per second | In the batch (average) | TPOT p50 | TPOT p99 | TTFT p50 | Inside the SLO |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.6 | 20 ms | 24 ms | 57 ms | 100% |
| 4 | 20 | 30 ms | 42 ms | 72 ms | 99.9% |
| 6 | 42 | 43 ms | 61 ms | 93 ms | 83.6% |
| 8 | 95 | 75 ms | 101 ms | 148 ms | 0.8% |
| 10 | 187 | 157 ms | 175 ms | 10.7 s | 0% |
| 16 | 201 | 158 ms | 175 ms | 86.2 s | 0% |

1. **First the streams slow down.** More traffic means a bigger batch, and each step reads the notes of everyone in it. This is [the trade between one user and all users](inference-batching.md#choose-where-to-stop), now set by the traffic instead of by you. The limit of 50 ms breaks between 4 and 6 requests per second. At 6 the typical answer still passes, with 43 ms, but too many slower ones fail.
2. **Then the queue explodes.** The best throughput in the sweep was 8.4 finished requests per second, with the slow end, when the batch empties. In a longer run with 40,000 requests, the full engine finished about 9 per second.

   Beyond that, requests arrive faster than they leave. The batch reaches its limit of 256, and the queue grows for as long as the traffic lasts. The KV cache has no limit in this sweep. A real server may fill its memory first.

[The queueing formula](llm-inference-6-serving-in-production.md#the-last-10-costs-more-than-the-first-90) with $$1/(1-\rho)$$ is for one job at a time and a load $$\rho$$ below 1. The way up looks similar here. Beyond full load there is no average any more, only growth:

$$
L(t) \approx L(0) + (\lambda - \mu)\,t
$$

$$L(t)$$ is the number of requests inside after $$t$$ seconds, $$\lambda$$ the arrival rate and $$\mu$$ the rate at which the engine finishes them. At 10 requests per second against about 9, some 60 more people are inside after every minute, over a long run.

<figure class="fig"><svg viewBox="0 0 760 300" role="img" aria-label="Simulated TTFT and TPOT percentiles against request rate on the M5 Pro-calibrated engine. TPOT rises steadily as the batch grows; TTFT stays low until about 8 requests per second, then the queue explodes."><defs><marker id="ah6" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="70.0" y1="240.0" x2="360.0" y2="240.0"/><text class="t-tick" x="62.0" y="244.0" text-anchor="end">30 ms</text><line class="grid" x1="70.0" y1="215.2" x2="360.0" y2="215.2"/><text class="t-tick" x="62.0" y="219.2" text-anchor="end">100 ms</text><line class="grid" x1="70.0" y1="192.5" x2="360.0" y2="192.5"/><text class="t-tick" x="62.0" y="196.5" text-anchor="end">300 ms</text><line class="grid" x1="70.0" y1="167.7" x2="360.0" y2="167.7"/><text class="t-tick" x="62.0" y="171.7" text-anchor="end">1.00 s</text><line class="grid" x1="70.0" y1="145.0" x2="360.0" y2="145.0"/><text class="t-tick" x="62.0" y="149.0" text-anchor="end">3.00 s</text><line class="grid" x1="70.0" y1="120.2" x2="360.0" y2="120.2"/><text class="t-tick" x="62.0" y="124.2" text-anchor="end">10 s</text><line class="grid" x1="70.0" y1="72.7" x2="360.0" y2="72.7"/><text class="t-tick" x="62.0" y="76.7" text-anchor="end">100 s</text><line class="grid" x1="70.0" y1="50.0" x2="360.0" y2="50.0"/><text class="t-tick" x="62.0" y="54.0" text-anchor="end">300 s</text><text class="t-tick" x="70.0" y="258.0" text-anchor="middle">0</text><text class="t-tick" x="142.5" y="258.0" text-anchor="middle">6</text><text class="t-tick" x="215.0" y="258.0" text-anchor="middle">12</text><text class="t-tick" x="287.5" y="258.0" text-anchor="middle">18</text><text class="t-tick" x="360.0" y="258.0" text-anchor="middle">24</text><line class="axis" x1="70.0" y1="240.0" x2="360.0" y2="240.0"/><text class="t-tick" x="215.0" y="280.0" text-anchor="middle">requests per second</text><text class="t-tick" x="62.0" y="38.0" text-anchor="start">TTFT (simulated)</text><polyline class="l1" points="82.1,226.9 94.2,225.5 118.3,221.8 142.5,216.7 166.7,207.1 190.8,118.8 215.0,90.7 239.2,80.9 263.3,75.7 287.5,72.3 311.7,70.0 335.8,68.2 360.0,66.9"/><g class="mark"><title>1/s: TTFT p50 57 ms</title><circle class="s1" cx="82.1" cy="226.9" r="3"/></g><g class="mark"><title>2/s: TTFT p50 61 ms</title><circle class="s1" cx="94.2" cy="225.5" r="3"/></g><g class="mark"><title>4/s: TTFT p50 72 ms</title><circle class="s1" cx="118.3" cy="221.8" r="3"/></g><g class="mark"><title>6/s: TTFT p50 93 ms</title><circle class="s1" cx="142.5" cy="216.7" r="3"/></g><g class="mark"><title>8/s: TTFT p50 148 ms</title><circle class="s1" cx="166.7" cy="207.1" r="3"/></g><g class="mark"><title>10/s: TTFT p50 10691 ms</title><circle class="s1" cx="190.8" cy="118.8" r="3"/></g><g class="mark"><title>12/s: TTFT p50 41805 ms</title><circle class="s1" cx="215.0" cy="90.7" r="3"/></g><g class="mark"><title>14/s: TTFT p50 66943 ms</title><circle class="s1" cx="239.2" cy="80.9" r="3"/></g><g class="mark"><title>16/s: TTFT p50 86227 ms</title><circle class="s1" cx="263.3" cy="75.7" r="3"/></g><g class="mark"><title>18/s: TTFT p50 101541 ms</title><circle class="s1" cx="287.5" cy="72.3" r="3"/></g><g class="mark"><title>20/s: TTFT p50 113874 ms</title><circle class="s1" cx="311.7" cy="70.0" r="3"/></g><g class="mark"><title>22/s: TTFT p50 124032 ms</title><circle class="s1" cx="335.8" cy="68.2" r="3"/></g><g class="mark"><title>24/s: TTFT p50 132482 ms</title><circle class="s1" cx="360.0" cy="66.9" r="3"/></g><polyline class="l2" points="82.1,195.9 94.2,194.1 118.3,192.0 142.5,186.4 166.7,179.3 190.8,105.2 215.0,76.6 239.2,67.3 263.3,62.2 287.5,59.0 311.7,56.7 335.8,55.0 360.0,53.7"/><g class="mark"><title>1/s: TTFT p99 255 ms</title><circle class="s2" cx="82.1" cy="195.9" r="3"/></g><g class="mark"><title>2/s: TTFT p99 277 ms</title><circle class="s2" cx="94.2" cy="194.1" r="3"/></g><g class="mark"><title>4/s: TTFT p99 307 ms</title><circle class="s2" cx="118.3" cy="192.0" r="3"/></g><g class="mark"><title>6/s: TTFT p99 402 ms</title><circle class="s2" cx="142.5" cy="186.4" r="3"/></g><g class="mark"><title>8/s: TTFT p99 570 ms</title><circle class="s2" cx="166.7" cy="179.3" r="3"/></g><g class="mark"><title>10/s: TTFT p99 20683 ms</title><circle class="s2" cx="190.8" cy="105.2" r="3"/></g><g class="mark"><title>12/s: TTFT p99 82595 ms</title><circle class="s2" cx="215.0" cy="76.6" r="3"/></g><g class="mark"><title>14/s: TTFT p99 129884 ms</title><circle class="s2" cx="239.2" cy="67.3" r="3"/></g><g class="mark"><title>16/s: TTFT p99 165854 ms</title><circle class="s2" cx="263.3" cy="62.2" r="3"/></g><g class="mark"><title>18/s: TTFT p99 194072 ms</title><circle class="s2" cx="287.5" cy="59.0" r="3"/></g><g class="mark"><title>20/s: TTFT p99 216696 ms</title><circle class="s2" cx="311.7" cy="56.7" r="3"/></g><g class="mark"><title>22/s: TTFT p99 235235 ms</title><circle class="s2" cx="335.8" cy="55.0" r="3"/></g><g class="mark"><title>24/s: TTFT p99 250707 ms</title><circle class="s2" cx="360.0" cy="53.7" r="3"/></g><line class="base-line" x1="70.0" y1="167.7" x2="360.0" y2="167.7"/><text class="t-tick" x="360.0" y="161.7" text-anchor="end">SLO 1000 ms</text><line class="grid" x1="440.0" y1="240.0" x2="730.0" y2="240.0"/><text class="t-tick" x="432.0" y="244.0" text-anchor="end">10 ms</text><line class="grid" x1="440.0" y1="196.0" x2="730.0" y2="196.0"/><text class="t-tick" x="432.0" y="200.0" text-anchor="end">20 ms</text><line class="grid" x1="440.0" y1="137.9" x2="730.0" y2="137.9"/><text class="t-tick" x="432.0" y="141.9" text-anchor="end">50 ms</text><line class="grid" x1="440.0" y1="94.0" x2="730.0" y2="94.0"/><text class="t-tick" x="432.0" y="98.0" text-anchor="end">100 ms</text><line class="grid" x1="440.0" y1="50.0" x2="730.0" y2="50.0"/><text class="t-tick" x="432.0" y="54.0" text-anchor="end">200 ms</text><text class="t-tick" x="440.0" y="258.0" text-anchor="middle">0</text><text class="t-tick" x="512.5" y="258.0" text-anchor="middle">6</text><text class="t-tick" x="585.0" y="258.0" text-anchor="middle">12</text><text class="t-tick" x="657.5" y="258.0" text-anchor="middle">18</text><text class="t-tick" x="730.0" y="258.0" text-anchor="middle">24</text><line class="axis" x1="440.0" y1="240.0" x2="730.0" y2="240.0"/><text class="t-tick" x="585.0" y="280.0" text-anchor="middle">requests per second</text><text class="t-tick" x="432.0" y="38.0" text-anchor="start">TPOT (simulated)</text><polyline class="l1" points="452.1,195.2 464.2,188.0 488.3,171.2 512.5,147.6 536.7,112.0 560.8,65.2 585.0,65.0 609.2,65.0 633.3,65.0 657.5,65.0 681.7,65.0 705.8,65.0 730.0,65.0"/><g class="mark"><title>1/s: TPOT p50 20 ms</title><circle class="s1" cx="452.1" cy="195.2" r="3"/></g><g class="mark"><title>2/s: TPOT p50 23 ms</title><circle class="s1" cx="464.2" cy="188.0" r="3"/></g><g class="mark"><title>4/s: TPOT p50 30 ms</title><circle class="s1" cx="488.3" cy="171.2" r="3"/></g><g class="mark"><title>6/s: TPOT p50 43 ms</title><circle class="s1" cx="512.5" cy="147.6" r="3"/></g><g class="mark"><title>8/s: TPOT p50 75 ms</title><circle class="s1" cx="536.7" cy="112.0" r="3"/></g><g class="mark"><title>10/s: TPOT p50 157 ms</title><circle class="s1" cx="560.8" cy="65.2" r="3"/></g><g class="mark"><title>12/s: TPOT p50 158 ms</title><circle class="s1" cx="585.0" cy="65.0" r="3"/></g><g class="mark"><title>14/s: TPOT p50 158 ms</title><circle class="s1" cx="609.2" cy="65.0" r="3"/></g><g class="mark"><title>16/s: TPOT p50 158 ms</title><circle class="s1" cx="633.3" cy="65.0" r="3"/></g><g class="mark"><title>18/s: TPOT p50 158 ms</title><circle class="s1" cx="657.5" cy="65.0" r="3"/></g><g class="mark"><title>20/s: TPOT p50 158 ms</title><circle class="s1" cx="681.7" cy="65.0" r="3"/></g><g class="mark"><title>22/s: TPOT p50 158 ms</title><circle class="s1" cx="705.8" cy="65.0" r="3"/></g><g class="mark"><title>24/s: TPOT p50 158 ms</title><circle class="s1" cx="730.0" cy="65.0" r="3"/></g><polyline class="l2" points="452.1,183.7 464.2,172.3 488.3,148.7 512.5,125.0 536.7,93.3 560.8,58.4 585.0,58.2 609.2,58.7 633.3,58.6 657.5,58.5 681.7,58.4 705.8,58.4 730.0,58.4"/><g class="mark"><title>1/s: TPOT p99 24 ms</title><circle class="s2" cx="452.1" cy="183.7" r="3"/></g><g class="mark"><title>2/s: TPOT p99 29 ms</title><circle class="s2" cx="464.2" cy="172.3" r="3"/></g><g class="mark"><title>4/s: TPOT p99 42 ms</title><circle class="s2" cx="488.3" cy="148.7" r="3"/></g><g class="mark"><title>6/s: TPOT p99 61 ms</title><circle class="s2" cx="512.5" cy="125.0" r="3"/></g><g class="mark"><title>8/s: TPOT p99 101 ms</title><circle class="s2" cx="536.7" cy="93.3" r="3"/></g><g class="mark"><title>10/s: TPOT p99 175 ms</title><circle class="s2" cx="560.8" cy="58.4" r="3"/></g><g class="mark"><title>12/s: TPOT p99 176 ms</title><circle class="s2" cx="585.0" cy="58.2" r="3"/></g><g class="mark"><title>14/s: TPOT p99 174 ms</title><circle class="s2" cx="609.2" cy="58.7" r="3"/></g><g class="mark"><title>16/s: TPOT p99 175 ms</title><circle class="s2" cx="633.3" cy="58.6" r="3"/></g><g class="mark"><title>18/s: TPOT p99 175 ms</title><circle class="s2" cx="657.5" cy="58.5" r="3"/></g><g class="mark"><title>20/s: TPOT p99 175 ms</title><circle class="s2" cx="681.7" cy="58.4" r="3"/></g><g class="mark"><title>22/s: TPOT p99 175 ms</title><circle class="s2" cx="705.8" cy="58.4" r="3"/></g><g class="mark"><title>24/s: TPOT p99 175 ms</title><circle class="s2" cx="730.0" cy="58.4" r="3"/></g><line class="base-line" x1="440.0" y1="137.9" x2="730.0" y2="137.9"/><text class="t-tick" x="730.0" y="131.9" text-anchor="end">SLO 50 ms</text><line class="l1" x1="300.0" y1="18.0" x2="322.0" y2="18.0"/><text class="t-tick" x="328.0" y="22.0" text-anchor="start">p50</text><line class="l2" x1="373.0" y1="18.0" x2="395.0" y2="18.0"/><text class="t-tick" x="401.0" y="22.0" text-anchor="start">p99</text></svg><figcaption>Simulated TTFT and TPOT percentiles against the request rate. TPOT climbs gradually as the batch grows. TTFT grows little until about 8 requests per second. Then it climbs to minutes, because the queue never clears.</figcaption></figure>

## The capacity is where the promise breaks

<figure class="fig"><svg viewBox="0 0 760 320" role="img" aria-label="Simulated throughput, with the slow end of each run, rises to about 8.4 requests per second and then stays flat, while goodput peaks near 6 and falls to zero: past that point the server is busy finishing requests that already missed the SLO."><defs><marker id="ah6" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="80.0" y1="260.0" x2="690.0" y2="260.0"/><text class="t-tick" x="72.0" y="264.0" text-anchor="end">0</text><line class="grid" x1="80.0" y1="228.3" x2="690.0" y2="228.3"/><text class="t-tick" x="72.0" y="232.3" text-anchor="end">2</text><line class="grid" x1="80.0" y1="196.7" x2="690.0" y2="196.7"/><text class="t-tick" x="72.0" y="200.7" text-anchor="end">4</text><line class="grid" x1="80.0" y1="165.0" x2="690.0" y2="165.0"/><text class="t-tick" x="72.0" y="169.0" text-anchor="end">6</text><line class="grid" x1="80.0" y1="133.3" x2="690.0" y2="133.3"/><text class="t-tick" x="72.0" y="137.3" text-anchor="end">8</text><line class="grid" x1="80.0" y1="101.7" x2="690.0" y2="101.7"/><text class="t-tick" x="72.0" y="105.7" text-anchor="end">10</text><line class="grid" x1="80.0" y1="70.0" x2="690.0" y2="70.0"/><text class="t-tick" x="72.0" y="74.0" text-anchor="end">12</text><text class="t-tick" x="80.0" y="278.0" text-anchor="middle">0</text><text class="t-tick" x="181.7" y="278.0" text-anchor="middle">4</text><text class="t-tick" x="283.3" y="278.0" text-anchor="middle">8</text><text class="t-tick" x="385.0" y="278.0" text-anchor="middle">12</text><text class="t-tick" x="486.7" y="278.0" text-anchor="middle">16</text><text class="t-tick" x="588.3" y="278.0" text-anchor="middle">20</text><text class="t-tick" x="690.0" y="278.0" text-anchor="middle">24</text><line class="axis" x1="80.0" y1="260.0" x2="690.0" y2="260.0"/><text class="t-tick" x="385.0" y="300.0" text-anchor="middle">requests per second offered</text><text class="t-tick" x="72.0" y="58.0" text-anchor="start">requests per second</text><polyline class="base-line" points="80.0,260.0 385.0,70.0"/><polyline class="l1" points="105.4,244.8 130.8,229.6 181.7,199.6 232.5,170.2 283.3,142.2 334.2,126.3 385.0,126.3 435.8,127.3 486.7,128.2 537.5,128.9 588.3,129.5 639.2,130.0 690.0,130.4"/><g class="mark"><title>1/s offered: throughput_rps 0.96</title><circle class="s1" cx="105.4" cy="244.8" r="3.5"/></g><g class="mark"><title>2/s offered: throughput_rps 1.92</title><circle class="s1" cx="130.8" cy="229.6" r="3.5"/></g><g class="mark"><title>4/s offered: throughput_rps 3.82</title><circle class="s1" cx="181.7" cy="199.6" r="3.5"/></g><g class="mark"><title>6/s offered: throughput_rps 5.67</title><circle class="s1" cx="232.5" cy="170.2" r="3.5"/></g><g class="mark"><title>8/s offered: throughput_rps 7.44</title><circle class="s1" cx="283.3" cy="142.2" r="3.5"/></g><g class="mark"><title>10/s offered: throughput_rps 8.45</title><circle class="s1" cx="334.2" cy="126.3" r="3.5"/></g><g class="mark"><title>12/s offered: throughput_rps 8.44</title><circle class="s1" cx="385.0" cy="126.3" r="3.5"/></g><g class="mark"><title>14/s offered: throughput_rps 8.38</title><circle class="s1" cx="435.8" cy="127.3" r="3.5"/></g><g class="mark"><title>16/s offered: throughput_rps 8.33</title><circle class="s1" cx="486.7" cy="128.2" r="3.5"/></g><g class="mark"><title>18/s offered: throughput_rps 8.28</title><circle class="s1" cx="537.5" cy="128.9" r="3.5"/></g><g class="mark"><title>20/s offered: throughput_rps 8.24</title><circle class="s1" cx="588.3" cy="129.5" r="3.5"/></g><g class="mark"><title>22/s offered: throughput_rps 8.21</title><circle class="s1" cx="639.2" cy="130.0" r="3.5"/></g><g class="mark"><title>24/s offered: throughput_rps 8.19</title><circle class="s1" cx="690.0" cy="130.4" r="3.5"/></g><polyline class="l2" points="105.4,244.8 130.8,229.6 181.7,199.6 232.5,185.0 283.3,259.1 334.2,260.0 385.0,260.0 435.8,260.0 486.7,260.0 537.5,260.0 588.3,260.0 639.2,260.0 690.0,260.0"/><g class="mark"><title>1/s offered: goodput_rps 0.96</title><circle class="s2" cx="105.4" cy="244.8" r="3.5"/></g><g class="mark"><title>2/s offered: goodput_rps 1.92</title><circle class="s2" cx="130.8" cy="229.6" r="3.5"/></g><g class="mark"><title>4/s offered: goodput_rps 3.81</title><circle class="s2" cx="181.7" cy="199.6" r="3.5"/></g><g class="mark"><title>6/s offered: goodput_rps 4.74</title><circle class="s2" cx="232.5" cy="185.0" r="3.5"/></g><g class="mark"><title>8/s offered: goodput_rps 0.06</title><circle class="s2" cx="283.3" cy="259.1" r="3.5"/></g><g class="mark"><title>10/s offered: goodput_rps 0.00</title><circle class="s2" cx="334.2" cy="260.0" r="3.5"/></g><g class="mark"><title>12/s offered: goodput_rps 0.00</title><circle class="s2" cx="385.0" cy="260.0" r="3.5"/></g><g class="mark"><title>14/s offered: goodput_rps 0.00</title><circle class="s2" cx="435.8" cy="260.0" r="3.5"/></g><g class="mark"><title>16/s offered: goodput_rps 0.00</title><circle class="s2" cx="486.7" cy="260.0" r="3.5"/></g><g class="mark"><title>18/s offered: goodput_rps 0.00</title><circle class="s2" cx="537.5" cy="260.0" r="3.5"/></g><g class="mark"><title>20/s offered: goodput_rps 0.00</title><circle class="s2" cx="588.3" cy="260.0" r="3.5"/></g><g class="mark"><title>22/s offered: goodput_rps 0.00</title><circle class="s2" cx="639.2" cy="260.0" r="3.5"/></g><g class="mark"><title>24/s offered: goodput_rps 0.00</title><circle class="s2" cx="690.0" cy="260.0" r="3.5"/></g><line class="l1" x1="80.0" y1="20.0" x2="102.0" y2="20.0"/><text class="t-tick" x="108.0" y="24.0" text-anchor="start">throughput: requests finished</text><line class="l2" x1="335.0" y1="20.0" x2="357.0" y2="20.0"/><text class="t-tick" x="363.0" y="24.0" text-anchor="start">goodput: finished inside the SLO</text></svg><figcaption>Simulated throughput and goodput. Throughput, with the slow end of each run, grows to about 8.4 requests per second. Goodput peaks near 6 and then falls to zero.</figcaption></figure>

How many requests can we promise to serve? Compare two rows. At 4 requests per second, 99.9% of the answers are on time. At 6, only 83.6% are.

The busier server still gives more people a good answer: 4.74 per second against 3.81. But now one user in six gets a slow one, and our promise allows one in a hundred. So the tested **capacity** is **4 requests per second**, the highest rate in this sweep that passes. It is far below what the engine can finish. Finer steps and other random samples would give a better estimate.

(DistServe calls this number per-GPU goodput. On these pages, goodput is the number of good answers per second, and capacity is the highest traffic that keeps the promise.)

Past saturation the server is fully busy finishing requests that are already late. A dashboard that shows only throughput would say it does its best work at 10 or more requests per second.

One more number deserves attention. The simulated engine was inside a step **97% of the time at 1 request per second**, about a ninth of its maximum. With answers this long, somebody is nearly always decoding. So busy time alone does not tell how much more traffic fits. Look at the queue, the batch, the KV cache and the latency too. The $$\rho$$ of the queueing formula is not the number on your GPU dashboard.

<details>
<summary>Research notes: the output of the load sweep and the measured step times</summary>

[![Terminal output of queueing.py section 3, one row for each rate from 1 to 24 requests per second. The columns give completed requests and output tokens per second, and percentiles of TTFT, TPOT, ITL and end-to-end latency. The last columns give the share inside the SLO, goodput, mean batch size and GPU busy time.](/img/serving/queueing_b-run.png)](/img/serving/queueing_b-run.png)

[![Terminal output of measure.py. It lists decode step times for batch 1 to 128 at contexts of 256, 1,024 and 4,096 tokens. Prefill times for 16 to 4,096 tokens and the fitted cost model follow.](/img/serving/measure-run.png)](/img/serving/measure-run.png)

Each measured time is the fastest of 30 rounds, and every round timed each configuration once, so slow moments were spread evenly. The worst point of the fit is a decode step with batch 32 at 4,096 tokens. It measured slower (123 ms) than batch 64 at the same length (106 ms), and the data do not show why.

</details>

## Benchmarking honestly

Every latency depends on the traffic the server was under. So the first question about any benchmark chart is how that traffic was made. Two designs give very different answers on the same server.

<figure class="fig"><svg viewBox="0 0 760 228" role="img" aria-label="Closed loop: each simulated user sends the next request only after the previous reply. Open loop: requests arrive at scheduled times and overlap when the server is slow."><defs><marker id="ah6" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="190.0" y="22.0" text-anchor="middle">Closed loop: wait for the reply, then send</text><text class="t-title" x="575.0" y="22.0" text-anchor="middle">Open loop: send on a schedule</text><text class="t-tick" x="24.0" y="72.0" text-anchor="start">user 1</text><rect class="box-1" x="80.0" y="54.0" width="60.0" height="26.0" rx="4"/><rect class="box-1" x="146.0" y="54.0" width="90.0" height="26.0" rx="4"/><rect class="box-1" x="242.0" y="54.0" width="50.0" height="26.0" rx="4"/><text class="t-tick" x="24.0" y="118.0" text-anchor="start">user 2</text><rect class="box-1" x="80.0" y="100.0" width="90.0" height="26.0" rx="4"/><rect class="box-1" x="176.0" y="100.0" width="50.0" height="26.0" rx="4"/><rect class="box-1" x="232.0" y="100.0" width="60.0" height="26.0" rx="4"/><text class="t-tick" x="24.0" y="164.0" text-anchor="start">user 3</text><rect class="box-1" x="80.0" y="146.0" width="50.0" height="26.0" rx="4"/><rect class="box-1" x="136.0" y="146.0" width="60.0" height="26.0" rx="4"/><rect class="box-1" x="202.0" y="146.0" width="90.0" height="26.0" rx="4"/><text class="t-tick" x="190.0" y="212.0" text-anchor="middle">one request in flight per user: a slow server slows the arrivals</text><line class="axis" x1="400.0" y1="56.0" x2="740.0" y2="56.0"/><text class="t-tick" x="745.0" y="60.0" text-anchor="start">t</text><circle class="s2" cx="410.0" cy="56.0" r="3.5"/><line class="drop" x1="410.0" y1="56.0" x2="410.0" y2="70.0"/><rect class="box-2" x="410.0" y="70.0" width="70.0" height="24.0" rx="4"/><circle class="s2" cx="432.0" cy="56.0" r="3.5"/><line class="drop" x1="432.0" y1="56.0" x2="432.0" y2="104.0"/><rect class="box-2" x="432.0" y="104.0" width="110.0" height="24.0" rx="4"/><circle class="s2" cx="470.0" cy="56.0" r="3.5"/><line class="drop" x1="470.0" y1="56.0" x2="470.0" y2="138.0"/><rect class="box-2" x="470.0" y="138.0" width="60.0" height="24.0" rx="4"/><circle class="s2" cx="505.0" cy="56.0" r="3.5"/><line class="drop" x1="505.0" y1="56.0" x2="505.0" y2="70.0"/><rect class="box-2" x="505.0" y="70.0" width="120.0" height="24.0" rx="4"/><circle class="s2" cx="522.0" cy="56.0" r="3.5"/><line class="drop" x1="522.0" y1="56.0" x2="522.0" y2="172.0"/><rect class="box-2" x="522.0" y="172.0" width="80.0" height="24.0" rx="4"/><circle class="s2" cx="580.0" cy="56.0" r="3.5"/><line class="drop" x1="580.0" y1="56.0" x2="580.0" y2="104.0"/><rect class="box-2" x="580.0" y="104.0" width="100.0" height="24.0" rx="4"/><circle class="s2" cx="612.0" cy="56.0" r="3.5"/><line class="drop" x1="612.0" y1="56.0" x2="612.0" y2="138.0"/><rect class="box-2" x="612.0" y="138.0" width="70.0" height="24.0" rx="4"/><circle class="s2" cx="640.0" cy="56.0" r="3.5"/><line class="drop" x1="640.0" y1="56.0" x2="640.0" y2="70.0"/><rect class="box-2" x="640.0" y="70.0" width="90.0" height="24.0" rx="4"/><circle class="s2" cx="690.0" cy="56.0" r="3.5"/><line class="drop" x1="690.0" y1="56.0" x2="690.0" y2="104.0"/><rect class="box-2" x="690.0" y="104.0" width="48.0" height="24.0" rx="4"/><text class="t-tick" x="575.0" y="212.0" text-anchor="middle">requests arrive whether or not earlier ones have finished</text><line class="axis" x1="385.0" y1="36.0" x2="385.0" y2="220.0"/></svg><figcaption>A closed loop keeps a fixed number of users, each waiting for its reply before sending again. An open loop sends requests on a schedule, like real independent users.</figcaption></figure>

In a **closed loop**, a fixed number of virtual users each send a request, wait for the reply, and send the next one. In an **open loop**, requests arrive on a schedule, whether or not earlier ones have finished. Real public traffic is close to open: a thousand people do not wait for each other.

A closed loop has a built-in brake. When the server slows down, its users send less. If each of $$N$$ users sends again at once, the average rate is

$$
\text{rate} = \frac{N}{\text{average E2E}}
$$

With $$N = 64$$ users and answers that take 8 s, that is 64 ÷ 8 = 8 requests per second. If the server gets twice as slow, the test sends only 4 per second. If users pause before they send again, add the pause to the E2E. You can see a full server and long waits, but not a queue that grows without end, as in production. A closed loop fits a batch job with a fixed number of workers, not a public API.

### Bursts

The usual model of independent users is the [Poisson arrivals](llm-inference-6-serving-in-production.md#the-last-10-costs-more-than-the-first-90) of the queueing formula: random and independent. They already come in small clumps. `vllm bench serve` draws its gaps this way when you give it a request rate. Then it stretches or shrinks them all a little, so that the requests really come at the target rate. My simulator leaves them as they are.

The tool's `--burstiness` option keeps the target rate. A value below 1 makes the clumps larger, and a value above 1 makes the traffic more regular:

| Simulated arrivals at 5 requests/s | TTFT p50 | TTFT p99 | Requests inside the SLO |
|---|---:|---:|---:|
| Poisson (burstiness 1.0) | 87 ms | 373 ms | 91.3% |
| burstiness 0.5 | 106 ms | 477 ms | 89.6% |
| burstiness 0.25 | 141 ms | 578 ms | 85.6% |

The target rate stayed the same, and the TTFT p99 was 55% higher in the last row than in the first. Each row is one random sample. Its real rate (5.09, 5.00 and 5.04 per second) and its lengths differ a little, so trust the direction more than the exact size. If your real traffic comes in bursts, test with bursts.

### Coordinated omission: the test that hides the problem

Gil Tene, the author of the load generator wrk2, named a trap in closed loops. When the tool waits for a slow reply, it stops sending exactly while the server is slow. The requests it would have sent, and the waits they would have had, never appear in the results. The tool and the server "coordinate" to hide the problem.

To see it, I froze the simulated engine for 6 seconds, with short answers and 5 requests per second.

<figure class="fig"><svg viewBox="0 0 760 310" role="img" aria-label="Simulated end-to-end latency percentiles for the same server: an open and a closed loop without a stall, then three ways of measuring a 6-second stall. The closed-loop client that records from its actual send time reports a p99 as if nothing happened."><defs><marker id="ah6" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-tick" x="250.0" y="44.0" text-anchor="end">no stall, open loop</text><g class="mark"><title>no stall, open loop: p99 1.80 s</title><rect class="s1" x="260.0" y="30.0" width="91.4" height="15.0" rx="3"/></g><text class="t-tick" x="357.4" y="42.0" text-anchor="start">1.80 s</text><g class="mark"><title>no stall, open loop: p999 2.26 s</title><rect class="s2" x="260.0" y="48.0" width="114.3" height="15.0" rx="3"/></g><text class="t-tick" x="380.3" y="60.0" text-anchor="start">2.26 s</text><text class="t-tick" x="250.0" y="96.0" text-anchor="end">no stall, closed loop</text><g class="mark"><title>no stall, closed loop: p99 1.64 s</title><rect class="s1" x="260.0" y="82.0" width="82.9" height="15.0" rx="3"/></g><text class="t-tick" x="348.9" y="94.0" text-anchor="start">1.64 s</text><g class="mark"><title>no stall, closed loop: p999 1.81 s</title><rect class="s2" x="260.0" y="100.0" width="91.7" height="15.0" rx="3"/></g><text class="t-tick" x="357.7" y="112.0" text-anchor="start">1.81 s</text><text class="t-tick" x="250.0" y="148.0" text-anchor="end">closed loop, as recorded</text><g class="mark"><title>closed loop, as recorded: p99 1.71 s</title><rect class="s1" x="260.0" y="134.0" width="86.4" height="15.0" rx="3"/></g><text class="t-tick" x="352.4" y="146.0" text-anchor="start">1.71 s</text><g class="mark"><title>closed loop, as recorded: p999 7.17 s</title><rect class="s2" x="260.0" y="152.0" width="363.2" height="15.0" rx="3"/></g><text class="t-tick" x="629.2" y="164.0" text-anchor="start">7.17 s</text><text class="t-tick" x="250.0" y="200.0" text-anchor="end">closed loop, from intended send</text><g class="mark"><title>closed loop, from intended send: p99 5.11 s</title><rect class="s1" x="260.0" y="186.0" width="258.9" height="15.0" rx="3"/></g><text class="t-tick" x="524.9" y="198.0" text-anchor="start">5.11 s</text><g class="mark"><title>closed loop, from intended send: p999 7.45 s</title><rect class="s2" x="260.0" y="204.0" width="377.5" height="15.0" rx="3"/></g><text class="t-tick" x="643.5" y="216.0" text-anchor="start">7.45 s</text><text class="t-tick" x="250.0" y="252.0" text-anchor="end">open loop (Poisson)</text><g class="mark"><title>open loop (Poisson): p99 3.26 s</title><rect class="s1" x="260.0" y="238.0" width="165.2" height="15.0" rx="3"/></g><text class="t-tick" x="431.2" y="250.0" text-anchor="start">3.26 s</text><g class="mark"><title>open loop (Poisson): p999 7.90 s</title><rect class="s2" x="260.0" y="256.0" width="400.0" height="15.0" rx="3"/></g><text class="t-tick" x="666.0" y="268.0" text-anchor="start">7.90 s</text><rect class="s1" x="260.0" y="285.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="278.0" y="296.0" text-anchor="start">p99</text><rect class="s2" x="323.0" y="285.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="341.0" y="296.0" text-anchor="start">p99.9</text></svg><figcaption>Simulated: the same server without a stall (first two rows) and with a 6-second stall, measured in three ways. Recorded naively, the closed loop's p99 is only 1.71 s, against 1.64 s without the stall.</figcaption></figure>

The closed loop reports a p99 of 1.71 s. Without the freeze the same test gives 1.64 s, so its p99 hardly moved. Of 2,400 requests only 10 took more than 3 seconds, one for each user, because every user stopped sending and waited. In the open loop 26 requests took more than 3 seconds, and the p99 was 3.26 s.

You can also repair the closed loop if its users have a schedule, here one request every 2 s. Measure from the moment each user **wanted** to send. Then its p99 is 5.11 s, because its users fell behind and needed time to catch up.

### A benchmark you can trust

- **Open loop at fixed rates**, from low to past saturation, plus one run with bursts. Report the rate where the SLO breaks.
- **Realistic lengths** for prompts and answers. Check that the server really generates the lengths you asked for.
- **Warm up**, and say what is in the cache. The first requests pay for compilation and an empty prefix cache.
- **Percentiles of TTFT, TPOT, ITL and E2E, and goodput.** Check both limits for each request. In `vllm bench serve`: `--request-rate 5 --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 --goodput ttft:1000 tpot:50`. Without a rate it sends everything at once, and without the list it leaves out E2E. These flags do not set the number of requests, the warm-up or the lengths, so set those too.
- **The share on time.** The tool reports goodput in requests per second, and the screen rounds it. So add `--save-result` and use the saved file: `request_goodput` × `duration` ÷ (`completed` + `failed`). These counts leave out the warm-up. Compare that share with your promise.
- **Everything that changes the result**: engine version and flags, GPU, model, number format, lengths, arrivals, and where the client runs.

Be careful with charts that show throughput without latency, one convenient load, averages, or "concurrency" as if it were user traffic. The same goes for two engines compared with different output lengths.

<details>
<summary>Research notes: the five measurements, and the vLLM options</summary>

The first two runs have no stall: an open loop and a closed loop. The other three have it: a closed loop as recorded, the same loop measured from the intended send time, and an open loop. In the closed loop, 10 users each want one request every 2 s.

[![Terminal output of queueing.py section 6, end-to-end latency for the five runs. Without a stall the p99 is 1.80 s in the open loop and 1.64 s in the closed loop, and no request takes over 3 s. The closed loop as recorded has a p99 of 1.71 s and 10 requests over 3 s. Measured from the intended send, the p99 is 5.11 s, with 47 over 3 s. The open loop has a p99 of 3.26 s and 26 over 3 s.](/img/serving/queueing_d-run.png)](/img/serving/queueing_d-run.png)

[![vLLM documentation for the burstiness option. It takes effect only when the request rate is not infinite, and the default value 1 follows a Poisson process. Other values give a gamma distribution. A value below 1 makes requests more bursty, and a higher value spreads them more evenly.](/img/serving/doc-vllm-burstiness.png)](/img/serving/doc-vllm-burstiness.png)

[![vLLM documentation for the goodput option. It takes service level objectives as KEY:VALUE pairs, separated by spaces, with values in milliseconds. The allowed metric names are ttft, tpot and e2el. For the definition of goodput it refers to the DistServe paper.](/img/serving/doc-vllm-goodput.png)](/img/serving/doc-vllm-goodput.png)

</details>

## Try it yourself

All the code is in [`code/serving/`](https://github.com/ishwar6/ishwar-books/tree/main/code/serving) of this site's repository. The simulations need only Python's standard library. `measure.py` needs NumPy, PyTorch, Transformers and a GPU. `quant.py` also needs PyArrow, and the raw version of WikiText-2 in the default Hugging Face cache: `hf download Salesforce/wikitext --repo-type dataset --include "wikitext-2-raw-v1/*"`.

```bash
python3 code/serving/queueing.py           # M/M/1, M/D/1, the engine under load, benchmarking traps
python3 code/serving/capacity_read.py      # the H100 capacity plan and cost per token
python3 code/serving/failures.py           # retry storms, preemption, long prompts, noisy neighbours
python3 code/serving/route_fallback.py     # seven routing policies
python3 code/serving/autoscale.py          # cold starts and scaling signals
python3 code/serving/walkthrough.py        # the small worked examples
python3 code/serving/measure.py            # needs torch: step costs for your own GPU (then rerun the above)
python3 code/serving/quant.py              # needs torch: quantization quality on WikiText-2
```

`measure.py` writes the cost model of the simulations, so run it first to see your own hardware. To compare with a real engine, start vLLM or SGLang and run `vllm bench serve` at rising request rates. (SGLang listens on port 30000, so add `--port 30000`.) You should see the same shapes with your own numbers.

<details>
<summary>Research notes: what the simulator leaves out</summary>

- **Costs.** The M5 Pro model is a four-term fit. A step with prefill and decode together pays the fixed cost once and the other costs of both. No such mixed step was measured. The largest measured decode batch is 128, and the simulated batch goes up to 256. The H100 model is a pure roofline, so it overstates capacity.
- **Memory.** One pool of KV tokens per engine, without block rounding. It keeps one slot ready for the next token. The prefix cache in `route_fallback.py` is a separate pool. Real engines share one pool between running requests and cached prefixes.
- **Scheduling.** First come, first served, with a token budget and newest-first preemption, close to vLLM's default. Here an evicted request may start again in the same step, and in vLLM it waits. No priorities and no speculative decoding.
- **Clients.** Requests have exact lengths. If cancelling is on, an abandoned request leaves at the start of the next step.
- **What would change the conclusions:** none of this creates the cliffs. They come from queueing and from a limit on the batch or, in the memory test, on the KV cache. The rates at which they happen belong to this machine, this model and this traffic.

</details>

> [!TAKEAWAYS]
> - A batching engine slows down in two stages: first every stream gets slower, then the batch is full and the queue grows without end.
> - The capacity is the highest traffic that keeps the promise. Here the highest tested rate that passed was 4 requests per second, although the engine finished up to 8.4.
> - Busy time alone does not show spare room. With this traffic the simulated engine was 97% busy at 1 request per second.
> - Test with an open loop at fixed rates. In a closed loop, the p99 showed almost nothing of a 6-second freeze.
> - At the same target rate, the burstiest sample had a TTFT p99 55% above the first one.

## Check yourself

<details><summary>Twenty requests decode together, each with 1,600 tokens of context. How long is the step?</summary>

18.2 ms fixed and 20 × 48 µs = 1.0 ms for the new tokens. Reading 20 × 1,601 = 32,020 positions × 360 ns takes 11.5 ms. That is 30.7 ms. Twice the context doubled only the reading.

</details>

<details><summary>At 6 requests per second more users get a good answer than at 4. Why is the tested capacity still 4?</summary>

The promise is for 99% of requests. At 6 only 83.6% are on time, so the promise is broken, even though goodput is higher.

</details>

<details><summary>A closed-loop test has 32 users, and an answer takes 4 s. What traffic does it send, and what happens when answers take 8 s?</summary>

32 ÷ 4 = 8 requests per second, and then only 4. The test slows down with the server. It can show a full server and long waits, but not a queue that grows without end.

</details>

**Next:** [How Many GPUs Do You Need, and What Does a Token Cost?](inference-how-many-gpus.md) It uses the capacity of one GPU to plan a whole service and its price.

## References

1. Y. Zhong et al. [*DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*](https://arxiv.org/abs/2401.09670). OSDI 2024.
2. vLLM. [`vllm bench serve`](https://docs.vllm.ai/en/latest/cli/bench/serve/), and the [benchmark options](https://github.com/vllm-project/vllm/blob/187a0eb98aa42341d703f83421d693fa7585581b/vllm/benchmarks/serve.py) in the source.
3. G. Tene. [wrk2](https://github.com/giltene/wrk2), a constant-throughput load generator, and its notes on coordinated omission.

