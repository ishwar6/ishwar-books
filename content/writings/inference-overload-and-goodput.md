---
title: "How Much Load Is Too Much? Goodput and Overload in vLLM"
description: "Six loads on one vLLM server, from 25% to 120%. Goodput peaks at 75%, the typical stream breaks before the first wait, and the queue stays short."
date: 2026-11-10
tags: [inference, vllm, serving, colab, llm]
series: "LLM Inference from the Ground Up"
series_part: 36
motif: code
accent: "#8bd17c"
---

A server with vLLM on a free GPU can finish 5.22 requests per second. You send it only 20% more than that. It still finishes 5.01 per second, and its queue looks short. Yet not one user gets an answer that is fast enough. What went wrong, and how much load would have been safe?

This page sends requests at six target rates and counts only the answers that are on time. You need two times from the page before. The **TTFT** is the [wait for the first token](llm-inference-8-vllm-on-colab.md#one-user-a-fast-stream-and-a-wasteful-one), and the **TPOT** is the average gap from each token to the next, for one answer. The **p50** is the median, and about 99% of requests are at or below the **p99**. You also need its main result: [every user in the batch makes each step a little longer](llm-inference-8-vllm-on-colab.md#more-users-the-free-lunch-and-its-bill).

Every number comes from one run of a [notebook that you can repeat for free](inference-break-and-ship-vllm.md#run-it-yourself), on 10 November 2026. It served Qwen2.5-1.5B-Instruct with vLLM 0.33.0 on a Colab **Tesla T4**. Each request has 512 prompt tokens and 128 output tokens.

## Past capacity: every stream slows down

In the [first test](llm-inference-8-vllm-on-colab.md#more-users-the-free-lunch-and-its-bill), a new request came only when an old one had finished. Real users do not wait for each other. New people arrive while the server is still busy with the last ones.

So this test fixes the **average arrival rate**. The moments are random, so one second can bring more requests than the next. New requests do not wait for old ones, however slow the server gets. This is an **open loop**. The first test was a closed loop, which [can hide a slow server](inference-capacity-of-one-server.md#coordinated-omission-the-test-that-hides-the-problem). Its best rate, **5.22 requests per second** with 128 in flight, is our 100% load. The notebook sends about a minute of traffic at each of six loads, from 25% to 120%.

Which answers are fast enough? Each request gets two limits. Limits like these are called an **SLO**, a service level objective:

- The first token must arrive within 1 second.
- After that, the TPOT must be 100 ms or less, so at least ten tokens per second.

We count an answer only if it meets both. At 90% load, 201 of 282 did, in a run of 66.6 seconds. That is 201 ÷ 66.6 = 3.02 good answers per second. This rate is the [goodput](llm-inference-6-serving-in-production.md#what-fast-means):

$$
\text{goodput} = \frac{\text{requests with TTFT} \le 1\text{ s and TPOT} \le 100\text{ ms}}{\text{length of the run}}
$$

A request that misses either limit counts as zero, however much work it cost. So does a request that fails.

We set no separate limit for the whole answer. With 128 tokens, an answer that meets both limits takes at most 1 + 127 × 0.1 = 13.7 seconds. A longer answer may take longer. A product that needs whole answers should limit that time too.

This command repeats the 90% test on a running server. The limits are in milliseconds:

```bash
export OPENAI_API_KEY=colab-demo-key   # the key we gave the server
vllm bench serve --backend openai --base-url http://localhost:8000 --model Qwen/Qwen2.5-1.5B-Instruct \
  --dataset-name random --random-input-len 512 --random-output-len 128 --ignore-eos \
  --request-rate 4.7 --num-prompts 282 --seed 12 --goodput ttft:1000 tpot:100 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 --save-result --save-detailed
```

The notebook used seeds 9 to 14 for the six loads. Take a new seed each time, or cached prompts can make the server look too fast. `--save-detailed` also saves the times of every request. The notebook did not use it.

<figure class="fig"><svg viewBox="0 0 760 396" role="img" aria-label="Arrival rate, served rate and goodput at six loads. Goodput peaks at 3.62 requests per second at 75% load and falls to 0.00 at 120%."><defs><marker id="ah8" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-3" x="110.0" y="12.0" width="18.0" height="11.0" rx="2"/><text class="t-tick" x="134.0" y="22.0" text-anchor="start">arrived</text><rect class="box-1" x="205.0" y="12.0" width="18.0" height="11.0" rx="2"/><text class="t-tick" x="229.0" y="22.0" text-anchor="start">served</text><rect class="box-2" x="293.0" y="12.0" width="18.0" height="11.0" rx="2"/><text class="t-tick" x="317.0" y="22.0" text-anchor="start">met the target (goodput)</text><text class="t-note" x="98.0" y="68.0" text-anchor="end">25% load</text><rect class="box-3" x="110.0" y="44.0" width="91.0" height="11.0" rx="2"/><rect class="box-1" x="110.0" y="57.0" width="87.5" height="11.0" rx="2"/><rect class="box-2" x="110.0" y="70.0" width="87.5" height="11.0" rx="2"/><text class="t-tick" x="209.0" y="66.0" text-anchor="start">goodput 1.25 req/s</text><text class="t-note" x="98.0" y="118.0" text-anchor="end">50% load</text><rect class="box-3" x="110.0" y="94.0" width="182.7" height="11.0" rx="2"/><rect class="box-1" x="110.0" y="107.0" width="173.9" height="11.0" rx="2"/><rect class="box-2" x="110.0" y="120.0" width="173.9" height="11.0" rx="2"/><text class="t-tick" x="300.7" y="116.0" text-anchor="start">goodput 2.48 req/s</text><text class="t-note" x="98.0" y="168.0" text-anchor="end">75% load</text><rect class="box-3" x="110.0" y="144.0" width="273.7" height="11.0" rx="2"/><rect class="box-1" x="110.0" y="157.0" width="253.7" height="11.0" rx="2"/><rect class="box-2" x="110.0" y="170.0" width="253.7" height="11.0" rx="2"/><text class="t-tick" x="391.7" y="166.0" text-anchor="start">goodput 3.62 req/s</text><text class="t-note" x="98.0" y="218.0" text-anchor="end">90% load</text><rect class="box-3" x="110.0" y="194.0" width="329.0" height="11.0" rx="2"/><rect class="box-1" x="110.0" y="207.0" width="296.4" height="11.0" rx="2"/><rect class="box-2" x="110.0" y="220.0" width="211.3" height="11.0" rx="2"/><text class="t-tick" x="447.0" y="216.0" text-anchor="start">goodput 3.02 req/s</text><text class="t-note" x="98.0" y="268.0" text-anchor="end">100% load</text><rect class="box-3" x="110.0" y="244.0" width="365.4" height="11.0" rx="2"/><rect class="box-1" x="110.0" y="257.0" width="324.6" height="11.0" rx="2"/><rect class="box-2" x="110.0" y="270.0" width="63.3" height="11.0" rx="2"/><text class="t-tick" x="483.4" y="266.0" text-anchor="start">goodput 0.90 req/s</text><text class="t-note" x="98.0" y="318.0" text-anchor="end">120% load</text><rect class="box-3" x="110.0" y="294.0" width="438.2" height="11.0" rx="2"/><rect class="box-1" x="110.0" y="307.0" width="350.9" height="11.0" rx="2"/><rect class="box-2" x="110.0" y="320.0" width="0.0" height="11.0" rx="2"/><text class="t-tick" x="556.2" y="316.0" text-anchor="start">goodput 0.00 req/s</text><line class="axis" x1="110.0" y1="344.0" x2="670.0" y2="344.0"/><text class="t-tick" x="110.0" y="362.0" text-anchor="middle">0</text><text class="t-tick" x="250.0" y="362.0" text-anchor="middle">2</text><text class="t-tick" x="390.0" y="362.0" text-anchor="middle">4</text><text class="t-tick" x="530.0" y="362.0" text-anchor="middle">6</text><text class="t-tick" x="670.0" y="362.0" text-anchor="middle">8</text><text class="t-tick" x="390.0" y="382.0" text-anchor="middle">requests per second</text></svg><figcaption>Look at the gap between the requests served and the requests served fast enough. Up to 75% load there is none. At 90% it opens, and at 120% all the work is wasted.</figcaption></figure>

| Load | Target arrivals/s | On time | Good/s |
|---|---|---|---|
| 25% | 1.30 | 78/78 | 1.25 |
| 50% | 2.61 | 155/156 | 2.48 |
| 75% | 3.91 | 234/234 | 3.62 |
| 90% | 4.70 | 201/282 | 3.02 |
| 100% | 5.22 | 61/313 | 0.90 |
| 120% | 6.26 | 0/375 | 0.00 |

The last column is the goodput. At 75%, every request was on time. At 90%, only 71% were. At 120%, the server still finished 5.01 requests per second, and **not one of them was fast enough**. The one miss at 50% was a request that failed outright. The saved files do not say why.

<details>
<summary>The full table, with both waits at each load</summary>

| Offered load | Target arrival rate, req/s | Served, req/s | Goodput, req/s | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|---|---|
| 25% | 1.30 | 1.25 | 1.25 | 164 ms | 337 ms | 20.4 ms | 27.3 ms |
| 50% | 2.61 | 2.48 | 2.48 | 182 ms | 434 ms | 28.7 ms | 46.6 ms |
| 75% | 3.91 | 3.62 | 3.62 | 268 ms | 586 ms | 56.1 ms | 72.0 ms |
| 90% | 4.70 | 4.23 | 3.02 | 383 ms | 1.03 s | 83.4 ms | 114.5 ms |
| 100% | 5.22 | 4.64 | 0.90 | 505 ms | 1.38 s | 145.7 ms | 175.2 ms |
| 120% | 6.26 | 5.01 | 0.00 | 1.41 s | 6.46 s | 277.3 ms | 357.3 ms |

</details>

So the useful capacity of this server is not 5.22 requests per second. The highest load that worked was 75%, or 3.91 per second. We ran each load once. Repeat the tests between 75% and 90% before you choose a production limit. (The goodput at 75% reads only 3.62 because the clock also runs while the last answers finish.)

An average can hide a stall. At 75% load every TPOT was good, but 1 gap in 100 was longer than 252 ms. If a smooth stream matters, measure the single gaps too.

### The streams break before the first token does

<figure class="fig"><svg viewBox="0 0 760 330" role="img" aria-label="The median time per token passes its limit of 100 ms between 90% and 100% load. The median time to first token passes its limit of 1 second between 100% and 120% load."><defs><marker id="ah8" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-ghost" x="70.0" y="50.0" width="650.0" height="153.3" rx="0"/><line class="grid" x1="70.0" y1="280.0" x2="720.0" y2="280.0"/><text class="t-tick" x="62.0" y="284.0" text-anchor="end">0</text><line class="grid" x1="70.0" y1="203.3" x2="720.0" y2="203.3"/><text class="t-tick" x="62.0" y="207.3" text-anchor="end">1</text><line class="grid" x1="70.0" y1="126.7" x2="720.0" y2="126.7"/><text class="t-tick" x="62.0" y="130.7" text-anchor="end">2</text><line class="grid" x1="70.0" y1="50.0" x2="720.0" y2="50.0"/><text class="t-tick" x="62.0" y="54.0" text-anchor="end">3</text><text class="t-tick" x="101.0" y="298.0" text-anchor="middle">25%</text><text class="t-tick" x="255.7" y="298.0" text-anchor="middle">50%</text><text class="t-tick" x="410.5" y="298.0" text-anchor="middle">75%</text><text class="t-tick" x="503.3" y="298.0" text-anchor="middle">90%</text><text class="t-tick" x="565.2" y="298.0" text-anchor="middle">100%</text><text class="t-tick" x="689.0" y="298.0" text-anchor="middle">120%</text><line class="axis" x1="70.0" y1="280.0" x2="720.0" y2="280.0"/><text class="t-tick" x="395.0" y="318.0" text-anchor="middle">offered load, as a share of measured capacity</text><text class="t-title" x="20.0" y="22.0" text-anchor="start">Median value, as a share of its limit</text><line class="drop" x1="70.0" y1="203.3" x2="720.0" y2="203.3"/><text class="t-note" x="82.0" y="193.3" text-anchor="start">above this line: too slow</text><polyline class="l2" points="101.0,264.4 255.7,258.0 410.5,237.0 503.3,216.0 565.2,168.3 689.0,67.4"/><polyline class="l1" points="101.0,267.4 255.7,266.0 410.5,259.5 503.3,250.7 565.2,241.3 689.0,172.0"/><g class="mark"><title>25% load: 20 ms per token, limit 100 ms</title><circle class="s2" cx="101.0" cy="264.4" r="5"/></g><g class="mark"><title>50% load: 29 ms per token, limit 100 ms</title><circle class="s2" cx="255.7" cy="258.0" r="5"/></g><g class="mark"><title>75% load: 56 ms per token, limit 100 ms</title><circle class="s2" cx="410.5" cy="237.0" r="5"/></g><g class="mark"><title>90% load: 83 ms per token, limit 100 ms</title><circle class="s2" cx="503.3" cy="216.0" r="5"/></g><g class="mark"><title>100% load: 146 ms per token, limit 100 ms</title><circle class="s2" cx="565.2" cy="168.3" r="5"/></g><g class="mark"><title>120% load: 277 ms per token, limit 100 ms</title><circle class="s2" cx="689.0" cy="67.4" r="5"/></g><g class="mark"><title>25% load: first token after 164 ms, limit 1 s</title><circle class="s1" cx="101.0" cy="267.4" r="5"/></g><g class="mark"><title>50% load: first token after 182 ms, limit 1 s</title><circle class="s1" cx="255.7" cy="266.0" r="5"/></g><g class="mark"><title>75% load: first token after 268 ms, limit 1 s</title><circle class="s1" cx="410.5" cy="259.5" r="5"/></g><g class="mark"><title>90% load: first token after 383 ms, limit 1 s</title><circle class="s1" cx="503.3" cy="250.7" r="5"/></g><g class="mark"><title>100% load: first token after 505 ms, limit 1 s</title><circle class="s1" cx="565.2" cy="241.3" r="5"/></g><g class="mark"><title>120% load: first token after 1.41 s, limit 1 s</title><circle class="s1" cx="689.0" cy="172.0" r="5"/></g><text class="t-tick" x="551.2" y="156.3" text-anchor="end">146 ms per token</text><text class="t-tick" x="673.0" y="63.4" text-anchor="end">277 ms per token</text><text class="t-tick" x="689.0" y="160.0" text-anchor="middle">1.41 s</text><line class="l2" x1="300.0" y1="18.0" x2="322.0" y2="18.0"/><text class="t-tick" x="328.0" y="22.0" text-anchor="start">time per token (limit 100 ms)</text><line class="l1" x1="543.0" y1="18.0" x2="565.0" y2="18.0"/><text class="t-tick" x="571.0" y="22.0" text-anchor="start">time to first token (limit 1 s)</text></svg><figcaption>The median of each measurement, compared with its own limit. Above 1 is too slow. The time per token crosses first, near full load. The first wait crosses only past it.</figcaption></figure>

At 100% load, a typical answer still began in half a second. But its average gap was 146 ms per token, well above our limit of 100. At 120%, even the typical first token was late.

These are medians. Both p99 values had already passed their limits at 90%. So this order belongs to this test, not to every server.

The single gaps also varied a lot. At 100% load, their median was 75.5 ms and their p99 was 479 ms. So the average of an answer can hide long stalls.

That may look odd. If too many people come, should they not wait in a queue?

### The backlog hides inside the batch

Think of a restaurant that seats everyone who walks in. There is no queue at the door, so from the street it looks fine. But the kitchen now cooks for every table at once, and every plate comes late.

vLLM does the same. It lets new requests into the batch as long as they fit. Each one needs room in the **KV cache**, the GPU memory that vLLM reserves for the keys and values of earlier tokens. The percentages below say how full that reserved cache is, not how full the whole GPU is.

During the 120% run, the notebook read the server's own `/metrics` page every half second. Here is that run beside the one at 75%.

<figure class="scene3d"><div class="scene3d-box" data-scene="server"></div><figcaption>The same server at two loads, played 8 times faster. At 75% the batch stays small. At 120% it grows until all 256 places are taken, while the queue stays short and the cache less than half full.</figcaption></figure>

At 75% load, the log never showed more than 33 requests in the batch. At 120%, the batch grew for about 45 seconds and then stopped at **256**. That stop is not the KV cache, which never passed 48.0%. It is a setting, `--max-num-seqs`, the most requests vLLM runs in one batch. The default for a GPU of this size is 256.

<figure class="fig"><svg viewBox="0 0 760 290" role="img" aria-label="During the overload, up to 256 requests ran and up to 25 waited; KV cache use peaked at 48%."><defs><marker id="ah8" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="70.0" y1="240.0" x2="690.0" y2="240.0"/><text class="t-tick" x="62.0" y="244.0" text-anchor="end">0</text><line class="grid" x1="70.0" y1="190.0" x2="690.0" y2="190.0"/><text class="t-tick" x="62.0" y="194.0" text-anchor="end">75</text><line class="grid" x1="70.0" y1="140.0" x2="690.0" y2="140.0"/><text class="t-tick" x="62.0" y="144.0" text-anchor="end">150</text><line class="grid" x1="70.0" y1="90.0" x2="690.0" y2="90.0"/><text class="t-tick" x="62.0" y="94.0" text-anchor="end">225</text><line class="grid" x1="70.0" y1="40.0" x2="690.0" y2="40.0"/><text class="t-tick" x="62.0" y="44.0" text-anchor="end">300</text><text class="t-tick" x="70.0" y="258.0" text-anchor="middle">0</text><text class="t-tick" x="173.3" y="258.0" text-anchor="middle">16</text><text class="t-tick" x="276.7" y="258.0" text-anchor="middle">31</text><text class="t-tick" x="380.0" y="258.0" text-anchor="middle">47</text><text class="t-tick" x="483.3" y="258.0" text-anchor="middle">62</text><text class="t-tick" x="586.7" y="258.0" text-anchor="middle">78</text><text class="t-tick" x="690.0" y="258.0" text-anchor="middle">93</text><line class="axis" x1="70.0" y1="240.0" x2="690.0" y2="240.0"/><text class="t-tick" x="380.0" y="278.0" text-anchor="middle">seconds since the run started</text><text class="t-tick" x="62.0" y="28.0" text-anchor="start">requests</text><line class="drop" x1="70.0" y1="69.3" x2="690.0" y2="69.3"/><text class="t-tick" x="80.0" y="63.3" text-anchor="start">most running at once: 256</text><polyline class="l1" points="70.1,240.0 73.5,240.0 77.0,240.0 80.4,240.0 83.8,240.0 87.2,240.0 90.6,240.0 94.1,240.0 97.4,240.0 100.9,240.0 104.3,240.0 107.7,240.0 111.1,240.0 114.6,240.0 118.0,240.0 121.4,240.0 124.8,240.0 128.3,240.0 131.7,240.0 135.3,240.0 138.9,240.0 142.4,240.0 145.9,240.0 149.4,240.0 152.9,240.0 156.5,240.0 159.9,240.0 163.3,240.0 166.7,240.0 170.2,240.0 173.5,240.0 176.9,240.0 180.4,240.0 183.8,240.0 187.3,240.0 190.7,240.0 194.1,240.0 197.5,237.3 201.0,236.0 204.4,233.3 207.8,230.0 211.2,228.0 214.6,226.7 218.0,224.0 221.5,220.7 224.9,218.7 228.4,216.0 231.9,215.3 235.4,213.3 238.7,210.0 242.2,210.0 245.6,208.0 249.0,206.0 252.4,204.0 255.8,202.7 259.1,200.7 262.5,196.0 265.9,194.7 269.3,192.0 272.7,189.3 276.1,186.7 279.5,181.3 282.9,180.0 286.5,180.0 289.8,178.0 293.2,176.0 296.6,174.0 300.0,172.0 303.4,168.0 306.8,165.3 310.3,164.0 313.7,162.0 317.5,162.0 320.9,158.7 324.4,156.0 328.2,154.0 331.7,150.7 335.1,149.3 338.6,146.7 342.0,144.7 345.3,142.7 348.8,142.7 352.3,142.7 355.6,142.7 359.3,141.3 362.7,140.0 366.1,138.0 369.5,136.7 373.3,134.0 376.8,130.7 380.2,130.0 383.6,127.3 386.9,126.0 390.3,123.3 393.8,121.3 397.2,119.3 400.6,117.3 404.0,116.7 407.4,114.0 410.8,112.7 414.3,111.3 417.6,110.0 421.1,108.0 424.5,107.3 428.0,104.7 431.6,104.7 435.0,102.0 438.4,100.0 441.8,98.7 445.4,96.0 448.8,96.0 452.1,94.0 455.5,91.3 458.9,88.7 462.3,86.7 465.7,83.3 469.1,81.3 472.5,78.7 475.9,76.7 479.3,74.0 483.0,74.0 486.8,72.7 490.6,70.7 494.0,70.0 497.4,70.0 500.9,69.3 504.3,69.3 507.8,69.3 511.6,69.3 515.0,70.0 518.4,70.0 521.9,69.3 525.7,70.7 529.2,70.7 532.6,69.3 536.1,69.3 539.5,70.0 542.9,70.0 546.3,70.7 549.7,71.3 553.0,71.3 556.4,71.3 559.8,72.0 563.2,72.0 566.6,72.0 570.0,72.7 573.4,72.0 576.8,70.7 580.1,69.3 583.6,70.0 587.0,70.0 590.4,70.7 593.8,69.3 597.2,70.7 600.5,70.0 604.0,71.3 607.4,70.0 610.9,71.3 614.6,71.3 618.1,69.3 621.5,71.3 624.9,76.7 628.4,83.3 631.9,89.3 635.3,94.0 638.7,97.3 642.1,102.0 645.7,110.7 649.0,116.0 652.4,124.0 656.0,136.0 659.4,148.0 662.8,160.0 666.1,177.3 669.5,190.7 673.0,190.7 676.4,193.3 679.8,196.7 683.2,201.3 686.5,222.0 690.0,240.0"/><polyline class="l2" points="70.1,240.0 73.5,240.0 77.0,240.0 80.4,240.0 83.8,240.0 87.2,240.0 90.6,240.0 94.1,240.0 97.4,240.0 100.9,240.0 104.3,240.0 107.7,240.0 111.1,240.0 114.6,240.0 118.0,240.0 121.4,240.0 124.8,240.0 128.3,240.0 131.7,240.0 135.3,240.0 138.9,240.0 142.4,240.0 145.9,240.0 149.4,240.0 152.9,240.0 156.5,240.0 159.9,240.0 163.3,240.0 166.7,240.0 170.2,240.0 173.5,240.0 176.9,240.0 180.4,240.0 183.8,240.0 187.3,240.0 190.7,240.0 194.1,240.0 197.5,240.0 201.0,240.0 204.4,240.0 207.8,240.0 211.2,240.0 214.6,240.0 218.0,240.0 221.5,240.0 224.9,240.0 228.4,240.0 231.9,240.0 235.4,240.0 238.7,240.0 242.2,240.0 245.6,240.0 249.0,240.0 252.4,240.0 255.8,240.0 259.1,240.0 262.5,240.0 265.9,240.0 269.3,239.3 272.7,240.0 276.1,238.7 279.5,239.3 282.9,240.0 286.5,240.0 289.8,240.0 293.2,240.0 296.6,240.0 300.0,240.0 303.4,240.0 306.8,240.0 310.3,240.0 313.7,240.0 317.5,240.0 320.9,240.0 324.4,240.0 328.2,240.0 331.7,240.0 335.1,240.0 338.6,240.0 342.0,240.0 345.3,240.0 348.8,240.0 352.3,240.0 355.6,240.0 359.3,240.0 362.7,240.0 366.1,240.0 369.5,240.0 373.3,239.3 376.8,240.0 380.2,240.0 383.6,240.0 386.9,240.0 390.3,240.0 393.8,240.0 397.2,236.0 400.6,236.7 404.0,236.0 407.4,234.7 410.8,234.0 414.3,234.0 417.6,233.3 421.1,234.7 424.5,231.3 428.0,232.0 431.6,232.0 435.0,231.3 438.4,234.0 441.8,234.0 445.4,234.7 448.8,234.7 452.1,235.3 455.5,238.0 458.9,239.3 462.3,240.0 465.7,240.0 469.1,238.0 472.5,237.3 475.9,237.3 479.3,238.0 483.0,238.0 486.8,239.3 490.6,238.0 494.0,236.7 497.4,236.7 500.9,237.3 504.3,234.0 507.8,230.0 511.6,228.7 515.0,228.0 518.4,229.3 521.9,228.7 525.7,227.3 529.2,228.0 532.6,226.7 536.1,224.0 539.5,223.3 542.9,225.3 546.3,225.3 549.7,225.3 553.0,225.3 556.4,227.3 559.8,226.0 563.2,228.0 566.6,228.0 570.0,228.7 573.4,230.7 576.8,231.3 580.1,229.3 583.6,226.0 587.0,226.0 590.4,225.3 593.8,226.7 597.2,228.0 600.5,229.3 604.0,232.0 607.4,234.0 610.9,234.7 614.6,237.3 618.1,239.3 621.5,240.0 624.9,240.0 628.4,240.0 631.9,240.0 635.3,240.0 638.7,240.0 642.1,240.0 645.7,240.0 649.0,240.0 652.4,240.0 656.0,240.0 659.4,240.0 662.8,240.0 666.1,240.0 669.5,240.0 673.0,240.0 676.4,240.0 679.8,240.0 683.2,240.0 686.5,240.0 690.0,240.0"/><polyline class="l3" points="70.1,240.0 73.5,240.0 77.0,240.0 80.4,240.0 83.8,240.0 87.2,240.0 90.6,240.0 94.1,240.0 97.4,240.0 100.9,240.0 104.3,240.0 107.7,240.0 111.1,240.0 114.6,240.0 118.0,240.0 121.4,240.0 124.8,240.0 128.3,240.0 131.7,240.0 135.3,240.0 138.9,240.0 142.4,240.0 145.9,240.0 149.4,240.0 152.9,240.0 156.5,240.0 159.9,240.0 163.3,240.0 166.7,240.0 170.2,240.0 173.5,240.0 176.9,240.0 180.4,240.0 183.8,240.0 187.3,240.0 190.7,240.0 194.1,240.0 197.5,238.7 201.0,238.0 204.4,236.6 207.8,234.9 211.2,233.9 214.6,233.1 218.0,231.7 221.5,230.0 224.9,229.0 228.4,227.6 231.9,227.0 235.4,225.9 238.7,224.1 242.2,223.9 245.6,222.7 249.0,221.5 252.4,220.5 255.8,219.5 259.1,218.4 262.5,216.1 265.9,215.3 269.3,214.0 272.7,212.7 276.1,211.4 279.5,208.7 282.9,207.8 286.5,207.7 289.8,206.6 293.2,205.6 296.6,204.4 300.0,203.2 303.4,201.1 306.8,199.6 310.3,199.0 313.7,198.0 317.5,197.8 320.9,196.1 324.4,194.8 328.2,193.6 331.7,191.9 335.1,190.9 338.6,189.5 342.0,188.6 345.3,187.7 348.8,187.5 352.3,187.5 355.6,187.6 359.3,186.8 362.7,186.2 366.1,185.0 369.5,184.3 373.3,183.0 376.8,181.1 380.2,180.6 383.6,179.1 386.9,178.3 390.3,177.0 393.8,175.8 397.2,174.9 400.6,174.1 404.0,173.6 407.4,172.3 410.8,171.8 414.3,170.8 417.6,170.3 421.1,169.4 424.5,168.8 428.0,167.5 431.6,167.5 435.0,166.1 438.4,165.2 441.8,164.3 445.4,163.0 448.8,163.0 452.1,161.7 455.5,160.4 458.9,159.1 462.3,157.8 465.7,156.5 469.1,155.1 472.5,153.8 475.9,152.4 479.3,151.1 483.0,151.1 486.8,150.1 490.6,148.9 494.0,148.5 497.4,148.6 500.9,148.1 504.3,147.7 507.8,147.2 511.6,146.4 515.0,146.4 518.4,146.3 521.9,145.7 525.7,145.9 529.2,145.8 532.6,144.9 536.1,144.1 539.5,144.3 542.9,144.2 546.3,144.6 549.7,144.9 553.0,145.0 556.4,145.1 559.8,145.6 563.2,145.9 566.6,146.2 570.0,146.4 573.4,146.3 576.8,145.4 580.1,144.5 583.6,144.7 587.0,144.6 590.4,145.0 593.8,144.1 597.2,144.8 600.5,144.4 604.0,145.1 607.4,144.4 610.9,145.1 614.6,145.0 618.1,143.9 621.5,145.0 624.9,147.9 628.4,151.4 631.9,154.4 635.3,156.8 638.7,158.1 642.1,160.5 645.7,165.3 649.0,168.1 652.4,172.6 656.0,179.6 659.4,186.4 662.8,193.4 666.1,203.8 669.5,211.5 673.0,211.1 676.4,212.4 679.8,214.0 683.2,216.6 686.5,229.0 690.0,240.0"/><text class="t-tick" x="700.0" y="244.0" text-anchor="start">0%</text><text class="t-tick" x="700.0" y="144.0" text-anchor="start">50%</text><text class="t-tick" x="700.0" y="44.0" text-anchor="start">100%</text><text class="t-tick" x="745.0" y="24.0" text-anchor="end">KV used</text><line class="l1" x1="170.0" y1="16.0" x2="192.0" y2="16.0"/><text class="t-tick" x="198.0" y="20.0" text-anchor="start">running</text><line class="l2" x1="259.0" y1="16.0" x2="281.0" y2="16.0"/><text class="t-tick" x="287.0" y="20.0" text-anchor="start">waiting</text><line class="l3" x1="348.0" y1="16.0" x2="370.0" y2="16.0"/><text class="t-tick" x="376.0" y="20.0" text-anchor="start">KV cache used (right scale)</text></svg><figcaption>The run at 120% load. The batch climbs for 45 seconds. A few requests wait on the way up. The queue is longest, with 25 waiting, when the batch is almost full. The first 19 seconds are the load tool starting up.</figcaption></figure>

The queue did not need a full batch. Between 49 and 59 seconds on this chart, up to 13 requests waited while only 181 to 227 ran. A likely reason is a second limit, the tokens in one step: `--max-num-batched-tokens`, here 2,048 by default. Running streams take one token each, and prompts share the rest. With 200 streams, that leaves 1,848 tokens, or three and a half of our prompts. We did not test this reason separately.

Why does the batch grow so much, when only 20% too many requests arrive? Count the people in a shop. If 2 walk in every minute and each stays 5 minutes, there are 10 inside. This is **Little's law** ([how many are inside](llm-inference-6-serving-in-production.md#littles-law-how-many-are-inside)). For a run that starts and ends empty, it is exact:

$$
\bar{L} = \frac{\sum_{i=1}^{M} t_i}{T} = \frac{M}{T} \times \bar{t} = \lambda \times \bar{t}
$$

$$\bar{L}$$ is the average number of requests in the server, waiting or running. $$M$$ requests finish in a run of $$T$$ seconds, and request $$i$$ stays $$t_i$$ seconds. So $$\lambda = M/T$$ is the rate served, and $$\bar{t}$$ is the average stay:

- **At 75% load:** 234 ÷ 64.6 s × 7.2 s is about 26 requests.
- **At 120% load:** 375 ÷ 74.8 s × 34.9 s is about 175. The server's own readings also average 175 over the busy time, and their peak is 280: 256 running and 24 waiting.

The rate served went up only 1.4 times, but each request stayed 4.8 times longer. The two feed each other. A larger batch makes each step longer, so requests stay longer, so the batch grows again.

One number may surprise you. Here an average of 26 requests was fine, but the closed loop [just missed the first-token limit](llm-inference-8-vllm-on-colab.md#where-the-totals-come-from) with 8. In a closed loop, requests can start together and wait for each other's prompts. When arrivals are spread out, most of the others are probably writing already. The pattern of arrivals matters, not only the number.

> [!WARNING] A short queue can hide an overload
> A short queue does not mean the server is fine. Watch three things together: `vllm:num_requests_running` against your `--max-num-seqs`, the time per token (`vllm:request_time_per_output_token_seconds`), and `vllm:num_requests_waiting`. Alert on TPOT p99 and TTFT p99, not on GPU use.
>
> Also count the share of **all** requests that succeed and meet both limits. Two p99 values cannot tell you that. Say 1 request in 100 starts late and another one streams slowly. Then each limit has 99 good requests, but only 98 meet both. Failed requests may not appear in the times at all.

### Where to run this server

Add replicas before the share of requests that meet both limits falls below your target. Do not wait for the goodput to fall. It can still rise while more and more answers come too late.

Some products would rather make users wait for the first token than give everyone a slow stream. For them, lower `--max-num-seqs`. That puts the queue back at the door. Then also limit how many may be inside. In this version, `--max-num-queued-reqs` caps the running and waiting requests together, and the server answers the rest with a 503. The [queueing maths](llm-inference-6-serving-in-production.md#queueing-maths-why-latency-explodes-near-full-load) explains the sharp rise.

<details>
<summary>Research notes: what these six runs can and cannot show</summary>

- **The capacity estimate.** The open-loop test takes the best closed-loop request rate (at 128 in flight) as capacity. That row already had a TTFT p99 of 14.40 s, so it is the best rate we measured, not a safe place to run.
- **The average of 175.** From the first busy reading (19.18 s) to the last (92.77 s), each reading counts for the time until the next one. That gives 174.5. The client's times give 174.9.
- **The 3D scene.** It starts at the first busy reading, and the chart starts 19 seconds earlier. The 120% run uses the notebook's own readings, one every half second. For the 75% run there is only the server log, with one line every 10 seconds, so shorter peaks between two lines do not show.
- **Two meanings of goodput.** The DistServe paper uses the word for the highest arrival rate at which a chosen share of requests, say 90%, meets the target. By that rule the 90% load fails, because only 71% of its requests did.
- **Percentiles.** TTFT and TPOT are ranked separately. The median TTFT and the median TPOT need not come from the same request.
- **The two scheduler defaults.** The startup log does not print them. 256 requests and 2,048 tokens per step are the defaults in the vLLM source for a server on a GPU with less than 70 GiB. The `running` gauge never went above 256.
- **One memory warning.** During the 120% run, PyTorch logged a failed allocation of 120 MiB with about 82 MiB free on the GPU. All 375 requests still finished. The KV cache is reserved at the start, so its gauge does not show this kind of pressure. We did not measure whether it slowed the run.

</details>

## Summary

> [!TAKEAWAYS]
> - **Goodput** counts only the answers that meet every limit. Plan with it, not with throughput.
> - The highest load we tested with every request on time was 75%, or 3.91 requests per second. At 90% only 71% were on time, and at 120% none.
> - In this test, the median TPOT passed its limit before the median TTFT did. The batch grew to 256, and the queue stayed short.
> - The loop feeds itself: a larger batch makes longer steps, so requests stay longer, so the batch grows.

## Check yourself

<details>
<summary>In the overload, the queue stayed short while the TPOT broke its limit. Which setting trades slow streams for a longer first wait, and what do you alert on afterwards?</summary>

Lower `--max-num-seqs`. Fewer requests share each step, and the rest wait in the queue. Then alert on the TTFT p99 and on `vllm:num_requests_waiting`, because the trouble now shows there. Keep the alert on the TPOT p99 too.

</details>

<details>
<summary>A run of 50 seconds finishes 200 requests. Of these, 150 meet both limits. What are the throughput and the goodput?</summary>

The server finished $$200/50=4$$ requests per second. The goodput is $$150/50=3$$.

</details>

<details>
<summary>A server finishes 4 requests per second, and each stays 10 seconds. How many are inside on average?</summary>

By Little's law, $$4\times10=40$$ requests, running or waiting.

</details>

**Next:** [Does the KV cache fit?](inference-kv-cache-budget.md) Here the cache was never more than half full. With longer requests it can be the first limit.

## References

1. Y. Zhong et al. [*DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*](https://arxiv.org/abs/2401.09670). OSDI 2024.
2. A. Agrawal et al. [*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*](https://arxiv.org/abs/2403.02310). OSDI 2024. On prompts and streams that share one step.
3. vLLM. [`vllm bench serve`](https://docs.vllm.ai/en/latest/cli/bench/serve/) and [Metrics](https://docs.vllm.ai/en/latest/usage/metrics/), documentation.
4. Companion files: [the notebook](https://github.com/ishwar6/ishwar-books/blob/main/public/notebooks/vllm-on-colab.ipynb), the [saved results](https://github.com/ishwar6/ishwar-books/blob/main/code/vllm-colab/results/colab_run.json) and the [raw benchmark files](https://github.com/ishwar6/ishwar-books/tree/main/code/vllm-colab/results/run).

