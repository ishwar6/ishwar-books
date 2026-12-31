---
title: "Serving LLMs in Production: Latency, Capacity, Cost, and What Breaks"
description: "What fast means, why latency explodes near full load, how many GPUs an 8B model needs, what a token costs, and the failures that keep going by themselves. With equations, simulations and measurements."
date: 2026-10-11
tags: [inference, serving, production, llm]
series: "LLM Inference from the Ground Up"
series_part: 6
motif: graph
accent: "#e8846b"
---

A server answers 13 requests per second without any trouble. Then it freezes for ten seconds. Its clients give up and send the same question again, while the server still works on the old copies. The freeze ends, the server runs at full speed again, and it never recovers. Over the whole run only **18.7% of its users got an answer** before they gave up. One small change, to cancel the abandoned copies, brings that to **100%**.

I ran both cases in a simulator, and they show what this page is about. Parts 1 to 5 made the engine fast at its two jobs: reading the prompt (**prefill**) and writing the answer token by token (**decode**). It writes many answers in one **batch** and keeps its notes on each of them in GPU memory, the **KV cache**.

Once real people use it, other things decide whether they are happy. They are the queue in front of it, the memory inside it, and what everybody does when it is slow.

{{SK:s6_map|The path of this page. The first five stops are the main idea, in order. The other five stand alone: read the one you need.}}

> [!TIP] The whole idea in one minute
> A batching server slows down in two stages. First the batch grows, and every stream gets slower. Then the batch is full, and a queue grows without end. So the useful limit of a server is the highest traffic at which almost every request is still on time. That number tells you how many GPUs you need and what a token costs. Most failures in production are ways to go past it by accident.

> [!NOTE] Three kinds of numbers on this page
> **Measured:** real runs of Qwen2.5-0.5B on an Apple M5 Pro (64 GB) with PyTorch. Each timing is the **fastest** of several runs. Other work ran at the same time, so they are slower than Part 1's. The fastest decode step at batch 1 took 14.1 ms, against 10.0 ms there.
>
> **Simulated:** a model of a batching engine in pure Python. It takes the cost of each step from the M5 Pro measurements, or from the published limits of an H100, which real engines never reach.
>
> **Reported:** from papers and documentation, always named. No NVIDIA GPU was available, so I did not benchmark a vLLM or SGLang server. Flags and metric names come from the source code of vLLM (`187a0eb`) and SGLang (`f9cee8d`), both from 11 October 2026.

## What "fast" means

The user sees nothing for a moment, then the first word, then a steady flow of words, then the end. Each of those moments has its own number, and they measure different parts of the engine.

{{FIG:timeline|One streamed request from the user's side. TTFT covers waiting in the queue and prefill. After that, each gap between tokens is one decode step, or more if something else got in the way.}}

[Part 1](llm-inference-1-prefill-and-decode.md#the-pause-and-the-stream) gave two of them. **TTFT**, the time to first token, now also includes the wait in the server's queue. **TPOT**, the time per output token, is the average gap between the tokens of one request:

$$
\text{TPOT} = \frac{\text{E2E} - \text{TTFT}}{n_{\text{out}} - 1}, \qquad \text{E2E} = \text{TTFT} + (n_{\text{out}} - 1) \times \text{TPOT}
$$

**E2E** is the end-to-end latency, from sending the request to the last token, and $$n_{\text{out}}$$ is the number of generated tokens. There is one gap fewer than there are tokens, so we subtract 1. (An answer of one token has no gap and no TPOT.) E2E is what a user waits for when the answer does not stream.

**An example.** The first token arrives after 0.42 s, and the 128th and last after 6.8 s. Then TPOT is (6.8 − 0.42) ÷ 127 = 50.2 ms, about 20 tokens per second. That is faster than most people read. This user would complain about the 0.42 s first.

One average for the whole answer hides a single long pause. That is the job of the fourth number, **ITL** (inter-token latency): one gap between two streamed tokens. When the engine pauses your answer to read someone else's long prompt, one ITL becomes long and the text visibly stops.

Both engines export all four, and [the names are below](#the-dashboard-and-the-alerts). They start when the request reaches the server. A user also waits for the network, your API gateway and any queue in front of the engine, so measure at the client too.

### Percentiles, because averages lie

A latency is a distribution, not a number. Here is the TTFT of 3,600 requests from the simulated engine that you will meet below, at a steady 6 requests per second.

{{FIG:averages|Simulated TTFT at 6 requests per second. Most requests start quickly, and a long tail does not.}}

A **percentile** describes such a shape. The p50 is the median, the typical request. The p99 is the value that 99% of requests beat, so 1 in 100 waits longer. A user who sends 100 requests a day meets it about once a day.

The mean is 115 ms, above the median of 93 ms, because a few slow requests pull it up. It says nothing about the p99, which is 401 ms.

{{SK:s6_tail|In short: the same average can hide one very unhappy user, so report the p99 beside the median. On the simulated engine the mean TTFT was 115 ms and the p99 was 401 ms.}}

Report p50 and p99 for TTFT, ITL and E2E, and p99.9 when traffic is large. Say how many requests you counted. Of these 3,600, only 36 lie above the p99 and about 4 above the p99.9. Never average percentiles across servers or time windows: the p99 of two halves is not the mean of their p99s. Prometheus histograms keep bucket counts for this reason. You add the counts first and compute the percentile after.

### A promise, and the work that keeps it

An **SLO** (service-level objective) is a promise about these numbers, for example "TTFT under 1 s and TPOT under 50 ms for 99% of requests". The **SLO attainment** is the fraction of requests that met every limit. Count each user's request once, and count timeouts and refusals as failures. Otherwise a server can improve its number by refusing the hard ones. Multiply it by the throughput and you get the number that matters, the **goodput**:

$$
\text{goodput} = \underbrace{\text{throughput}}_{\text{requests finished per second}} \times \underbrace{\text{SLO attainment}}_{\text{fraction on time}}
$$

In the run above, the engine finished 5.67 requests per second, and 83.5% of them were inside the SLO. Its goodput was 5.67 × 0.835 = 4.7 requests per second. If every request finishes late, throughput is high, goodput is zero, and every user is unhappy.

> [!PAPER] Zhong et al. (2024), DistServe · §1 · page 2
> [![DistServe: an effective LLM serving system should balance these needs and maximize per-GPU goodput, defined as the maximum request rate that can be served adhering to the SLO attainment goal (say, 90%) for each GPU provisioned; higher per-GPU goodput directly translates into lower cost per query](/img/serving/paper-distserve-goodput.png)](/img/serving/paper-distserve-goodput.png)
>
> **What it says:** per-GPU goodput is "the maximum request rate that can be served adhering to the SLO attainment goal (say, 90%) for each GPU provisioned".
>
> **What it means:**
>
> The paper turns the idea into the capacity of a server. Raise the traffic until fewer than, say, 90% of requests are on time. The rate just before that is what one GPU is worth.
>
> Its last claim is the reason for the rest of this page. A GPU costs the same per hour whatever it does, so more goodput per GPU means a lower cost for each request.

> [!PAPER] Zhong et al. (2024), DistServe · Figure 1 · page 1
> [![Figure 1 of DistServe: P90 TTFT and P90 TPOT against request rate for a 13B model on one A100 with 512-token inputs and 64-token outputs. Existing systems cross the TTFT limit near 3 requests per second and the TPOT limit at 1.6; a prefill-only GPU reaches 5.6 and a decode-only GPU 10 before crossing their limits](/img/serving/paper-distserve-fig1.png)](/img/serving/paper-distserve-fig1.png)
>
> **What it says:** a 13B model on one A100 stays inside its TPOT limit only up to 1.6 requests per second. A GPU that does only prefill reaches 5.6, and one that does only decode reaches 10.
>
> **What it means:**
>
> Follow one curve from left to right. It rises slowly and then turns sharply upward. The capacity is where it crosses the dashed limit, not where the GPU is fully busy. The next section explains that shape.
>
> The numbers also hint at a trick. Two prefill GPUs and one decode GPU together serve 10 requests per second, or 3.3 per GPU, which is 2.1 times more goodput. [Part 7](llm-inference-7-beyond-one-gpu.md) is about that split.

## Queueing maths: why latency explodes near full load

Every serving system is a queue: requests arrive, wait, get served, and leave. Two short formulas explain most of what you will see on a latency chart.

### Little's law: how many are inside

Think of a café. If 10 people come in per minute and each stays 8 minutes, there are 80 people inside. That is the whole law:

$$
L = \lambda W
$$

$$L$$ is the average number of requests in the system, waiting or being served. $$\lambda$$ (lambda) is the arrival rate in requests per second. $$W$$ is the average time a request spends inside, for us the mean E2E latency.

It holds for any stable system, whatever the arrival pattern, the order or the batching. It turns a traffic estimate into memory, because every request that is being served holds KV cache. At 10 requests per second and 8 seconds of service each, 80 conversations keep their notes in GPU memory at any moment. (A request that still waits in the queue holds none.)

I checked it on the simulated engine at 2, 4 and 7 requests per second. $$\lambda W$$ gives 7.99, 20.97 and 66.89 requests. Counting them directly gives 7.98, 20.93 and 66.39. Look at the growth too: 3.5 times the traffic put 8.3 times as many requests inside, because each one also took longer.

### The last 10% costs more than the first 90%

Take the simplest server there is: one request at a time, in order of arrival. Assume that the average rate, $$\lambda$$ per second, stays the same, and that no arrival depends on another. The chance that a gap is longer than $$t$$ seconds is

$$
P(\text{gap} > t) = e^{-\lambda t}
$$

These are **Poisson arrivals**. At $$\lambda = 5$$ per second the average gap is 0.2 s, but $$e^{-5} = 0.7\%$$ of the gaps are longer than a full second. In other moments several requests arrive almost together.

The server can finish $$\mu$$ (mu) requests per second, so one takes $$1/\mu$$ on average. Let that time vary by the same exponential rule. Queueing theory calls this the **M/M/1 queue**: two random sources, one server.

The fraction of time it is busy is its **utilisation**, $$\rho = \lambda / \mu$$ (rho). For a load that the server can carry, $$\lambda < \mu$$, the average time in the system, waiting plus service, is

$$
W = \frac{1}{\mu - \lambda} = \frac{1/\mu}{1 - \rho}
$$

Read the right side: the time of one job, divided by the share of time the server is free. As that share goes to zero, the time goes to infinity. The wait alone is the same without the job itself:

$$
W_q = W - \frac{1}{\mu} = \frac{\rho}{\mu - \lambda}
$$

**An example.** One job takes 100 ms, so $$\mu = 10$$ per second.

| Utilisation $$\rho$$ | Average time $$W$$ | Compared with the job itself | Requests inside, $$L = \lambda W$$ |
|---|---:|---:|---:|
| 50% | 0.1 ÷ 0.5 = 200 ms | 2 times | 1 |
| 90% | 0.1 ÷ 0.1 = 1 s | 10 times | 9 |
| 99% | 0.1 ÷ 0.01 = 10 s | 100 times | 99 |

At 90%, the wait is $$W_q$$ = 1 s − 0.1 s = 0.9 s, nine times the job.

In this model the time in the system follows an exponential distribution, so its p99 is $$\ln(100) \times W \approx 4.6\,W$$. At 90% that is 4.6 s, and at 99% it is 46 s, for a job of 100 ms.

{{SK:s6_road|In short: a queue is a motorway. Half full, a new car joins and nobody notices. Almost full, one more car stops everybody behind it. Averages of the M/M/1 formula for a 100 ms service time.}}

Why does this happen, if the server is still free 10% of the time? Because arrivals are random. The free time comes in scattered moments, and the server cannot save them up. When several requests arrive together, a queue forms, and a server with little spare time needs long to clear it.

{{FIG:mm1|M/M/1 queue: mean and p99 time in the system against utilisation (log scale). Lines are the formulas, dots a simulation of 2 million requests per point. Near 100% the curve goes vertical.}}

The dots follow the lines closely up to 90% and drift away at 95% and 99%. So close to full load, the queue swings so widely that even 2 million requests are a short sample.

DistServe uses the same reasoning for a real GPU that does only prefill.

> [!PAPER] Zhong et al. (2024), DistServe · §3.1 · page 5
> [![DistServe: disaggregation enables the prefill phase to function analogously to an M/D/1 queue; with uniform prefill length each request's execution time D is constant; with Poisson arrival rate R and RD < 1, the average TTFT is D + R D squared over 2 (1 - RD), where the first term is the execution time and the second the queuing delay](/img/serving/paper-distserve-md1.png)](/img/serving/paper-distserve-md1.png)
>
> **What it says:** when every prompt takes the same time $$D$$, prefill works like an "M/D/1 queue", and
>
> $$
> \text{Avg\_TTFT} = D + \frac{R D^2}{2(1 - RD)}
> $$
>
> **What it means:**
>
> $$R$$ is the arrival rate, so $$RD$$ is the utilisation. The first term is the prefill itself and the second is the wait. The arrivals are still Poisson. The "D" in the name stands for deterministic: every job takes the same time.
>
> The wait has the same $$1/(1 - \text{utilisation})$$ as before. It is half as large as in M/M/1, because the job times no longer vary. Randomness costs time, and this formula has removed one of its two sources.

Try it with our numbers. A 512-token prefill takes $$D = 43.5$$ ms on the M5 Pro. At $$R = 20.7$$ requests per second, $$RD = 0.9$$. The wait is 20.7 × 0.0435² ÷ (2 × 0.1) = 0.196 s, and the average TTFT is about 0.24 s, more than five times the prefill. The simulation matches the formula within 2% from 20% to 95% utilisation.

### A batching engine fills its seats first

An LLM engine does not serve one request at a time. With [continuous batching](llm-inference-3-vllm.md#continuous-batching) it serves many together, and the batch grows with the traffic. To see what that changes, I wrote a small model of an engine, `engine.py`. It repeats the main loop of vLLM's scheduler:

1. Every request that has finished its prefill writes one token.
2. If the KV cache cannot hold those tokens, the newest request is evicted and recomputed later.
3. The rest of the step's token budget goes to prompts, in chunks, oldest first. The budget here is 2,048 tokens per step, and the batch holds at most 256 requests.
4. The step takes as long as the cost model says, and the clock moves on.

The cost model is a formula fitted to 29 measurements of Qwen2.5-0.5B on the M5 Pro, 18 decode steps and 11 prefills:

$$
t_{\text{step}} \approx a + b \cdot n_{\text{new}} + g \cdot n_{\text{pairs}} + k \cdot n_{\text{read}}
$$

- $$a = 18.2$$ ms is the fixed cost of a step.
- $$n_{\text{new}}$$ is the number of tokens computed, at $$b = 48.0\ \mu$$s each.
- $$n_{\text{pairs}}$$ counts the attention pairs of a prefill, because each prompt token looks at every earlier one. Each costs $$g = 7.62$$ ns. For $$m$$ new prompt tokens after $$c$$ cached ones, $$n_{\text{pairs}} = mc + m(m+1)/2$$.
- $$n_{\text{read}}$$ is the number of cached tokens read, because decode reads the whole KV cache of every request. Each costs $$k = 360$$ ns.

**An example.** Twenty requests decode together, each with 800 tokens of context. The step costs 18.2 ms fixed, 20 × 48 µs = 1.0 ms for the new tokens, and 16,000 × 360 ns = 5.8 ms for reading. That is 25 ms, and reading the notes already costs more than computing.

Now a prefill of 512 tokens with nothing cached. It has 512 × 513 ÷ 2 = 131,328 pairs, so it costs 18.2 + 24.6 + 1.0 = 43.8 ms. The measurement was 43.5 ms.

The median error of the fit is 9% and the worst is 46%, so it shows shapes on this machine and no more.

Then I sent it traffic at 1 to 24 requests per second, 4,000 requests per rate. The first 400 only warm it up and are not counted. Prompts have a median of 512 tokens and answers a median of 128, some much longer. The SLO is TTFT ≤ 1 s and TPOT ≤ 50 ms.

{{SCENE:load|Four minutes of the simulated server at three loads. At 4 requests per second a few seats are taken and the words flow. At 8 a short queue appears now and then and clears again, but almost every stream is too slow. At 10 the seats fill up after about two minutes, and a queue grows that does not clear.}}

Two things happen, at two different loads.

| Requests per second | In the batch (average) | TPOT p50 | TPOT p99 | TTFT p50 | Inside the SLO |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.6 | 20 ms | 24 ms | 57 ms | 100% |
| 4 | 20 | 30 ms | 42 ms | 72 ms | 99.9% |
| 6 | 42 | 43 ms | 62 ms | 93 ms | 83.5% |
| 8 | 95 | 75 ms | 101 ms | 150 ms | 0.8% |
| 10 | 187 | 157 ms | 176 ms | 10.8 s | 0% |
| 16 | 201 | 158 ms | 174 ms | 86.4 s | 0% |

1. **First the streams slow down.** More traffic means a bigger batch, and each step reads the notes of everyone in it. This is Part 1's trade between one user and all users, now set by the traffic instead of by you. The limit of 50 ms breaks between 4 and 6 requests per second. At 6 the typical answer still passes, with 43 ms, but too many slower ones fail.
2. **Then the queue explodes.** The most that this engine finished in any run was 8.4 requests per second. Beyond that, requests arrive faster than they leave. The batch fills up, and the queue grows for as long as the traffic lasts.

The formula with $$1/(1-\rho)$$ was for one job at a time and a load below 1. The way up looks similar here. Beyond full load there is no average any more, only growth:

$$
L(t) \approx L(0) + (\lambda - \mu)\,t
$$

$$L(t)$$ is the number of requests inside after $$t$$ seconds. At 10 requests per second against 8.4, about 1.6 × 60 = 96 more people are inside after every minute, over a long run.

{{FIG:sweep|Simulated TTFT and TPOT percentiles against the request rate. TPOT climbs gradually as the batch grows. TTFT barely moves until about 8 requests per second and then leaves the chart.}}

### The capacity is where the promise breaks

{{FIG:goodput|Simulated throughput and goodput. Throughput keeps growing until the engine saturates at about 8.4 requests per second. Goodput peaks near 6 and then falls to zero.}}

How many requests can we promise to serve? Compare two rows. At 4 requests per second, 99.9% of the answers are on time. At 6, only 83.5% are.

The busier server still gives more people a good answer: 4.74 per second against 3.81. But now one user in six gets a slow one, and our promise allows one in a hundred. So the **capacity** is **4 requests per second**, half of what the engine can finish. (DistServe calls this number per-GPU goodput. On this page, goodput is the number of good answers per second, and capacity is the highest traffic that keeps the promise.)

Past saturation the server is fully busy finishing requests that are already late. A dashboard that shows only throughput would say it does its best work at 10 or more requests per second.

One more number deserves attention. The simulated GPU was busy **97% of the time at 1 request per second**, an eighth of its maximum. A batching engine always has something to do, because it decodes whoever is there. So "GPU utilisation" says almost nothing about how much more traffic it can take. The $$\rho$$ of the formula is not the number on your GPU dashboard.

<details>
<summary>Research notes: the output of the load sweep and the checks</summary>

[![Terminal output of queueing.py sections 1 and 2. For M/M/1, the simulated mean and p99 time in the system stand beside the formulas for utilisation 0.1 to 0.99. They match within a few percent up to 0.9. For M/D/1, the simulated average TTFT stands beside DistServe's equation 1. It uses the measured 43.5 ms prefill of a 512-token prompt.](/img/serving/queueing_a-run.png)](/img/serving/queueing_a-run.png)

[![Terminal output of queueing.py section 3, one row for each rate from 1 to 24 requests per second. The columns give completed requests and output tokens per second, and percentiles of TTFT, TPOT, ITL and end-to-end latency. The last columns give the share inside the SLO, goodput, mean batch size and GPU busy time.](/img/serving/queueing_b-run.png)](/img/serving/queueing_b-run.png)

[![Terminal output of queueing.py sections 4 and 5. Little's law is checked on the simulated engine at 2, 4 and 7 requests per second. Lambda times W gives 7.99, 20.97 and 66.89, against a measured L of 7.98, 20.93 and 66.39. The TTFT distribution at 6 requests per second follows.](/img/serving/queueing_c-run.png)](/img/serving/queueing_c-run.png)

[![Terminal output of measure.py. It lists decode step times for batch 1 to 128 at contexts of 256, 1,024 and 4,096 tokens. Prefill times for 16 to 4,096 tokens and the fitted cost model follow.](/img/serving/measure-run.png)](/img/serving/measure-run.png)

Each measured time is the fastest of 30 rounds, and every round timed each configuration once, so slow moments were spread evenly. The worst point of the fit is a decode step with batch 32 at 4,096 tokens. It measured slower (123 ms) than batch 64 at the same length (106 ms), so something disturbed that measurement.

</details>

## Capacity planning on paper

Now the question your manager asks: **how many GPUs?** The example is Llama 3.1 8B on NVIDIA H100s with 80 GB. Assume that you have not measured your own model, settings and traffic yet. Published numbers and five steps give a first answer.

The inputs are the model's configuration, the H100 datasheet (989 TFLOP/s of BF16, 3.35 TB/s) and some **assumptions**. The traffic is one of them: 100 requests per second at the busiest hour. Prompts have 1,000 tokens and answers 250, on average.

{{SK:s6_plan|In short: five questions lead from a traffic guess to a number of GPUs. Llama 3.1 8B in BF16 on H100s, with assumed traffic and a simulated best case for one GPU.}}

### Step 1: what fits in memory

The GPU holds the weights, some working memory, and the KV cache. The KV cache gets what the first two leave ([Part 2](llm-inference-2-kv-cache.md)):

$$
M_{\text{KV}} = u \cdot M_{\text{GPU}} - P \cdot b_w - M_{\text{reserve}}, \qquad N_{\text{tokens}} = \frac{M_{\text{KV}}}{k}
$$

- $$M_{\text{GPU}}$$ is the memory of the GPU, 80 GB, and $$u$$ is the share the engine may use, here 0.92.
- $$P$$ is the number of weights, 8.03 billion, and $$b_w$$ the bytes for each, 2 in BF16.
- $$M_{\text{reserve}}$$ is for activations, CUDA graphs and the runtime. I **assume** 4 GB.
- $$k$$ is the KV cache of one token, 131,072 bytes (128 KiB) from [Part 2](llm-inference-2-kv-cache.md#what-exactly-is-stored).

$$
M_{\text{KV}} = 73.6 - 16.06 - 4 = 53.5\ \text{GB}, \qquad N_{\text{tokens}} = \frac{53.5 \times 10^9}{131{,}072} \approx 408{,}000
$$

{{FIG:memory_budget|Where 80 GB goes for Llama 3.1 8B (arithmetic from published specs; the 4 GB reserve is an assumption). Storing weights and KV cache in FP8 more than doubles the tokens that fit.}}

A request in progress holds 1,125 tokens on average: its 1,000-token prompt plus half of its answer. So about 360 requests fit at once.

> [!NOTE] Where 0.92 comes from
> It was vLLM's default for `--gpu-memory-utilization` for a long time. Its current documentation says that on NVIDIA and AMD GPUs vLLM now measures the free memory after its warm-up. It then gives nearly all of it to the KV cache, and the default is 1.0. The value 0.92 remains where vLLM has to estimate. For a paper plan it is a careful choice.

### Step 2: how much is in flight

Assume 0.5 s to the first token and 30 ms for each of the 249 tokens after it. A request then takes $$W = 0.5 + 249 \times 0.03 \approx 8$$ s, and Little's law gives

$$
L = \lambda W = 100 \times 8 = 800\ \text{requests}, \qquad 800 \times 1{,}125 \times 131{,}072\ \text{bytes} = 118\ \text{GB of KV cache}.
$$

One GPU has room for 53.5 GB. **Memory alone says at least 3 GPUs**: $$\lceil 118 / 53.5 \rceil = 3$$.

This assumes that nobody waits in a queue, and it counts the whole prompt from the first moment, a little too much.

It also treats every request as average. Real lengths vary, and long answers stay longer, so at any moment you find more of them. While they are written, the average answer in progress has

$$
E[\text{tokens written so far}] \approx \frac{E[N^2]}{2\,E[N]}
$$

$$N$$ is the length of an answer and $$E$$ means the average. Take answers of 100 and 400 tokens, equally common. The long one takes four times as long, so 80% of the answers you find are long ones. On average they are half done: 0.2 × 50 + 0.8 × 200 = 170 tokens. The simple rule, half of the mean of 250, gives only 125. The simulation in Step 4 includes this effect.

### Step 3: how much arithmetic, and how much reading

[Part 1's roofline](llm-inference-1-prefill-and-decode.md#the-roofline-both-limits-in-one-picture) gives the least possible time for each phase: the work divided by the peak rate of the chip.

**Prefill** is limited by arithmetic. Each prompt token needs one multiplication and one addition per weight in the layers, plus the attention to the tokens before it:

$$
t_{\text{prompt token}} \ge \frac{2 P_{\ell} + 2\, n_{\ell}\, d\, n}{F} = \frac{(13.96 + 0.26) \times 10^9}{989 \times 10^{12}} = 14.4\ \mu\text{s}
$$

- $$P_{\ell}$$ is the number of weights in the layers, 6.98 billion. The input table (0.53 billion) is only looked up. The output layer (also 0.53 billion) is needed once, for the last token of the prompt.
- $$n_{\ell} = 32$$ is the number of layers, $$d = 4{,}096$$ the width and $$n = 1{,}000$$ the length of the prompt. A token looks at $$n/2$$ earlier tokens on average. Each look costs $$4d$$ operations in every layer.
- $$F$$ is the peak arithmetic rate, 989 TFLOP/s.

The traffic brings 100,000 prompt tokens per second, so prefill needs 100,000 × 14.4 µs = 1.44 seconds of GPU time every second. **That is at least 1.44 GPUs** at a speed that no real kernel reaches.

**Decode** is limited by reading. One step reads the weights once, plus the notes of every request in the batch, and makes one token for each. The input table stays behind, because a step [needs only one row of it](llm-inference-1-prefill-and-decode.md#why-the-weights-cannot-stay-on-the-chip) for each token. So we store 16.06 GB and read 15.0 GB:

$$
t_{\text{step}}(B) \ge \frac{P' \cdot b_w + B \cdot c \cdot k}{\text{BW}}, \qquad t_{\text{token}} = \frac{t_{\text{step}}(B)}{B}
$$

$$P'$$ is the 7.50 billion weights that a step reads, $$B$$ the batch size, $$c$$ the average context in tokens, and BW the memory bandwidth. For $$B = 64$$ and $$c = 1{,}125$$:

$$
t_{\text{step}} = \frac{15.0 \times 10^9 + 64 \times 1{,}125 \times 131{,}072}{3.35 \times 10^{12}} = \frac{24.4 \times 10^9}{3.35 \times 10^{12}} = 7.30\ \text{ms}, \qquad \frac{7.30\ \text{ms}}{64} = 114\ \mu\text{s per token}
$$

{{FIG:roofline|Roofline cost of one generated token for Llama 3.1 8B on an H100 (arithmetic). A bigger batch shares the weight read, but every request still reads its own notes. So the cost flattens out far above the 14 microseconds of a prompt token. (Our memory holds about 360 such requests, so the last point is out of reach.)}}

Keep two times apart. Each of the 64 users waits 7.30 ms for the next token, instead of 4.52 ms alone. But the GPU made 64 tokens in that time, so it **spent** only 114 µs on each. Batching makes one user a little slower and every token much cheaper.

In GPU time, a generated token goes from 4,524 µs alone to 114 µs at batch 64. It can never make it as cheap as a prompt token, because each request's own notes must be read in every step.

Part 1 shows the same limit as [work per byte](llm-inference-1-prefill-and-decode.md#up-the-slope-of-the-roofline). One request adds $$F_1$$ = 15.6 GFLOP of work and $$K$$ = 0.147 GB of notes to a step. However big the batch, a step gets at most $$F_1 / K$$ = 15.6 ÷ 0.147 ≈ 106 FLOPs for each byte. An H100 needs 295 to keep its cores busy, so decode always waits for memory here.

Turn the same formula around and it gives the largest batch that could keep a promise, if nothing else took time. With TPOT ≤ 50 ms, the step may read 0.05 × 3.35 × 10¹² = 167.5 GB:

$$
B_{\max} = \frac{\text{TPOT} \cdot \text{BW} - P' \cdot b_w}{c \cdot k} = \frac{167.5 - 15.0}{0.1475} \approx 1{,}034\ \text{requests}
$$

Step 1 found room for only about 360. On this GPU, with this model and these lengths, **memory fills long before the streams get too slow**. The small model above behaved the other way round. That is why you calculate both.

### Step 4: how much fits inside the SLO

Those are bounds. To find what is possible with random arrivals, I gave the simulator the H100's limits. Each step now takes the larger of its arithmetic time and its reading time. The settings are vLLM's defaults for an H100: 8,192 tokens per step and up to 1,024 requests. The SLO is TTFT ≤ 500 ms and TPOT ≤ 50 ms, for **99%** of requests.

The lengths are random now, as in real traffic. They average 1,106 prompt tokens and 274 answer tokens, about 10% more than in the plan above, so the test is a little harder.

{{FIG:capacity_sim|Simulated on the H100 roofline: share of requests inside the SLO against offered load. The fall is a cliff, not a slope. At 35 requests per second the BF16 server can no longer keep up, its KV cache fills, and the queue never drains.}}

At 30 requests per second, all requests are on time. At 35, only 55.2% are. Between the two, the KV cache fills up and the engine starts to evict requests and compute them again, 145 times in this run. That adds work exactly when there is no time for it.

I tested in steps of 5. So one H100 holds **30 requests per second** of this traffic in BF16, and its limit lies between 30 and 35.

Now store the weights and the KV cache in 8 bits, and compute in 8 bits too (FP8). Each step reads half the bytes, more than twice as many tokens fit, and the cores do 1,979 TFLOP/s instead of 989. The same GPU then holds **80** and fails at 85. All three changes count: at 80 requests per second the prompts alone need more arithmetic than the BF16 cores can do.

This says nothing about quality. The [tests below](#quantization-a-cost-lever-with-a-quality-price) use another, smaller model and change one thing at a time. So a plan with FP8 still needs a test of the whole combination.

### Step 5: the number of GPUs

$$
N_{\text{GPU}} = \left\lceil \frac{\lambda_{\text{peak}}}{\rho_{\text{target}} \cdot \mu_{\text{SLO}}} \right\rceil + N_{\text{spare}}
$$

$$\lambda_{\text{peak}}$$ is the peak traffic. $$\mu_{\text{SLO}}$$ is what one GPU holds inside the SLO, from Step 4. $$\rho_{\text{target}}$$ is the share of that you plan to use. $$N_{\text{spare}}$$ is the number of extra GPUs, so that losing one does not break the promise.

Why not plan for 100%? Because $$\mu_{\text{SLO}}$$ is a best case for one traffic mix, and real traffic comes in bursts. A target of 70% is a common starting point, not a law.

$$
N_{\text{GPU}} = \left\lceil \frac{100}{0.7 \times 30} \right\rceil + 1 = \lceil 4.76 \rceil + 1 = 6, \qquad \text{in FP8:}\ \left\lceil \frac{100}{0.7 \times 80} \right\rceil + 1 = 3
$$

Memory asked for 3 GPUs, prefill arithmetic for 2, and the queue for 4 at full use. The largest one decides, and then you add headroom. One decision about the number format halves the hardware.

> [!WARNING] A paper plan is an upper bound on what one GPU can do
> The roofline assumes perfect kernels and no time lost between steps. Real engines reach a fraction of it. Treat 30 and 80 as optimistic. Then run `vllm bench serve` on one real GPU with your traffic, put the measured value in place of $$\mu_{\text{SLO}}$$, and keep the rest of the formula.

> [!PAPER] Agrawal et al. (2024), Sarathi-Serve · Figure 10 · page 11
> [![Figure 10 of Sarathi-Serve: bar charts of maximum capacity in queries per second for Mistral-7B and Yi-34B with Orca, vLLM and Sarathi-Serve under strict (SLO-S) and relaxed (SLO-R) latency SLOs, on two datasets. Sarathi-Serve reaches 2.78x, 2.15x, 4.00x and 2.44x the capacity on openchat_sharegpt4 and 1.69x to 1.97x on arxiv_summarization](/img/serving/paper-sarathi-capacity.png)](/img/serving/paper-sarathi-capacity.png)
>
> **What it says:** on one A100, Mistral-7B serves about 2 queries per second of chat traffic inside the strict SLO with Sarathi-Serve. With Orca, or with the vLLM of early 2024, it serves fewer than 1.
>
> **What it means:**
>
> "Capacity" here is the same idea as our $$\mu_{\text{SLO}}$$, with another promise. The p99 of the single gaps must stay inside the limit, and the median wait for the first step below 2 seconds. The model and the GPU are the same in each group of bars. Only the scheduler changed, and capacity changed by more than 2.5 times.
>
> So capacity belongs to the whole stack: model, GPU, engine version, settings and traffic. No datasheet contains it. (Their prompts and answers are long, so do not compare the absolute numbers with Step 4.)

<details>
<summary>Research notes: the output of the capacity plan</summary>

This is the output of `capacity_read.py`.

```text
1. MEMORY on one H100 (80 GB), Llama 3.1 8B in BF16
   usable: 80 GB x 0.92 = 73.6 GB
   weights: 8.03 B params x 2 bytes = 16.06 GB
   reserve for activations and runtime (assumption): 4.0 GB
   KV cache space: 53.5 GB / 131,072 bytes per token = 408,478 tokens
   with FP8 weights and FP8 KV: weights 8.03 GB, KV space 61.6 GB / 65,536 B = 939,484 tokens (2.3x)

2. TRAFFIC (assumed): 100 requests/s at peak, 1000 prompt and 250 output tokens on average
   prefill work: 100,000 tokens/s;  decode work: 25,000 tokens/s
   Little's law with W = 0.5 s + 249 x 30 ms = 8.0 s: L = 100 x 8.0 = 800 requests in flight
   their KV cache (prompt + half the answer each): 800 x 1125 x 128 KiB = 118.0 GB (220% of the KV space)

3. ROOFLINE COSTS (H100: 989 TFLOP/s dense BF16, 3.35 TB/s)
   prefill: 2 x 6.98 B + attention = 14.2 GFLOP per token -> 14.4 us per token at 100% of peak (69,546 tokens/s)
   decode step, every sequence with 1,125 tokens of context:
    batch  bytes read  step ms  us/token  tokens/s
        1      15.2GB     4.52    4524.4       221
        8      16.2GB     4.83     604.1     1,655
       32      19.7GB     5.89     184.0     5,434
       64      24.4GB     7.30     114.0     8,770
      128      33.9GB    10.11      79.0    12,655
      256      52.8GB    15.75      61.5    16,255
      512      90.5GB    27.02      52.8    18,951
   lower bound from memory: ceil(118.0 GB / 53.5 GB) = 3 GPUs
   lower bound from prefill arithmetic alone: 100,000 tokens/s x 14.4 us = 1.44 GPU-seconds per second

4. SIMULATED CAPACITY of one H100 at the roofline (engine.py; budget 8,192 tokens/step, up to 1,024 sequences)
   workload: lognormal prompts (mean 1106) and outputs (mean 274); SLO: TTFT <= 500 ms and TPOT <= 50 ms
    format  rate   tok/s  TTFT p99  TPOT p99  batch  preempt  SLO met
      BF16    10    2721     109ms     7.8ms     16        0   100.0%
      BF16    15    3998     126ms     9.7ms     29        0   100.0%
      BF16    20    5216     146ms    12.6ms     46        0   100.0%
      BF16    25    6354     171ms    17.3ms     70        0   100.0%
      BF16    30    7559     185ms    24.7ms    108        0   100.0%
      BF16    35    8452    3456ms    36.0ms    177      145    55.2%
      BF16    40    8605   17439ms    37.1ms    209      299    27.1%
   BF16: highest tested rate with >= 99% of requests inside the SLO: 30 requests/s
       FP8    10    2755      46ms     3.1ms      7        0   100.0%
       FP8    15    4120      48ms     3.5ms     11        0   100.0%
       FP8    20    5443      55ms     3.9ms     16        0   100.0%
       FP8    25    6734      57ms     4.3ms     22        0   100.0%
       FP8    30    8041      62ms     4.8ms     29        0   100.0%
       FP8    35    9599      62ms     5.5ms     39        0   100.0%
       FP8    40   10714      65ms     6.4ms     47        0   100.0%
       FP8    45   12009      69ms     7.2ms     59        0   100.0%
       FP8    50   13340      82ms     8.5ms     75        0   100.0%
       FP8    55   14655      87ms    10.1ms     97        0   100.0%
       FP8    60   15868      95ms    12.0ms    123        0   100.0%
       FP8    65   17054     103ms    14.5ms    157        0   100.0%
       FP8    70   18261     111ms    18.2ms    203        0   100.0%
       FP8    75   19327     128ms    21.9ms    260        0   100.0%
       FP8    80   20524     145ms    27.7ms    357        0   100.0%
       FP8    85   20949    2696ms    34.6ms    471      140    47.8%
   FP8: highest tested rate with >= 99% of requests inside the SLO: 80 requests/s

5. GPUs FOR 100 requests/s AT PEAK (this workload)
   BF16: per-GPU bound 30 req/s, planned at 100% of it -> ceil(100 / 30.0) = 4 GPUs
   BF16: per-GPU bound 30 req/s, planned at 70% of it -> ceil(100 / 21.0) = 5 GPUs, +1 spare for a failure = 6
   FP8: per-GPU bound 80 req/s, planned at 100% of it -> ceil(100 / 80.0) = 2 GPUs
   FP8: per-GPU bound 80 req/s, planned at 70% of it -> ceil(100 / 56.0) = 2 GPUs, +1 spare for a failure = 3
```

The simulated requests have lognormal lengths. The latencies and the output rates skip the first tenth of the requests. The rates also include the slow end of the run, so they lie a little below rate × length. The busy seconds in the cost section count the whole run. Per-step token budget and batch limit were read in `vllm/engine/arg_utils.py`.

</details>

## Cost per million tokens

API price lists show three prices: input tokens, cached input tokens and output tokens, with output the most expensive. The capacity plan already contains the reason.

A GPU costs money every hour, busy or not. A token costs the GPU time it used:

$$
\text{cost per million tokens} = \frac{p_{\text{GPU}}}{3600} \times t_{\text{token}} \times 10^6 \times \frac{1}{\eta}
$$

$$p_{\text{GPU}}$$ is the price of one GPU for one hour. It differs by provider and month, so $2 is an **assumption** here, and the cost scales with whatever you pay. $$t_{\text{token}}$$ is the GPU time of one token in seconds. $$\eta$$ (eta) is the share of the hours you pay for in which the GPU does useful work.

### Reading is cheap, writing is not

Take the simulated H100 at its limit of 30 requests per second, and split its busy time into prefill and decode.

{{FIG:cost_split|How the busy time divides between prompt and generated tokens at 30 requests per second (simulated, roofline). A generated token costs 5.2 times a prompt token, because each decode step reads the weights and all the notes again for one token per request.}}

A prompt token gets the 14.4 µs of Step 3. All the other busy time goes to the generated tokens, 75.4 µs for each, **5.2 times more**. Many steps do both kinds of work at once, so any split needs such a rule.

In dollars, with a GPU that is always busy ($$\eta = 1$$):

$$
\frac{2}{3600} \times 75.4 \times 10^{-6} \times 10^6 = \$0.042\ \text{per million generated tokens}
$$

and $0.008 per million prompt tokens. These are **best-case prices**, at perfect speed and for this mix of traffic. Two divisions bring them closer to reality: by the real speed of your engine against the roofline, and by the average utilisation. At 30% average utilisation every price is 1 ÷ 0.3 = 3.3 times higher.

**Cached input** is cheaper still, because its prefill is skipped. [Part 5](llm-inference-5-sglang-vs-vllm.md) measured 22.3 ms of prefill instead of 462.3 ms with an 8,192-token cached prefix. The notes still occupy memory while they wait for the next request. That is why the discount usually has conditions, such as a minimum length or a limited lifetime.

### Think in requests

Users send requests, not tokens. Add the two kinds separately. A prompt of 1,000 tokens with an answer of 250 costs 1,000 × 14.4 + 250 × 75.4 ≈ 33,200 µs of GPU time.

Do not use the same 75.4 µs for a very long answer. Each new token makes the notes longer, and every later step reads them all. The notes of one request alone cost at least

$$
t_{\text{notes}} \ge \frac{k}{\text{BW}} \left[ (N-1)\,n + \frac{(N-1)(N-2)}{2} \right]
$$

$$n$$ is the length of the prompt, $$N$$ the length of the answer, $$k$$ the bytes of one cached token, and BW the bandwidth. The first term reads the prompt's notes once per step. The second reads the answer's own notes, which grow from step to step.

For 250 tokens that is 11 ms. For 4,000 tokens it is 469 ms: **16 times more tokens, 43 times more reading**. With its prefill, the long request costs at least 484 ms, more than 14 times the short one.

A long document with a short answer is the opposite case, mostly prefill. One average price per token hides all of this. On the simulated GPU, 1,000 requests cost about 2 cents at $2 per hour, again at best.

The bill for the whole plan is higher. Six GPUs cost $12 per hour. At a steady 100 requests per second they serve 360,000 requests in that hour, so 1,000 requests cost **3.3 cents**. At night the same six GPUs cost the same, for fewer requests.

### Four ways to pay less

The formula has a price, a time per token and a utilisation, so every saving works on one of them.

{{SK:s6_levers|In short: four levers lower the cost of a token, and none of them changes the price of the GPU. The prefill times are measured (Part 5). The rest is arithmetic and simulation for Llama 3.1 8B on H100s.}}

**Bigger batches** share each read of the weights: 4,524 µs per token alone, 114 µs at batch 64. **Fewer bits** make each read shorter, at [a price in quality](#quantization-a-cost-lever-with-a-quality-price). **Reused prefixes** skip prefill, if [the router](#routing-across-replicas) finds the server that has them. **Fewer idle hours** are the job of [autoscaling](#autoscaling-and-cold-starts).

<details>
<summary>Research notes: the output of the cost calculation</summary>

```text
6. COST PER MILLION TOKENS at the BF16 SLO operating point (GPU price is an ASSUMPTION; scale linearly)
   GPU busy 132 s for 3,922,012 prompt tokens and 1,002,160 generated tokens
   prompt tokens: 56 s -> 14.4 us each;  generated tokens: 76 s -> 75.4 us each (ratio 5.2x)
   $2.00/GPU-hour: $0.008 per 1M prompt tokens, $0.042 per 1M generated tokens (at the roofline, full utilisation)
   $3.00/GPU-hour: $0.012 per 1M prompt tokens, $0.063 per 1M generated tokens (at the roofline, full utilisation)
   $4.00/GPU-hour: $0.016 per 1M prompt tokens, $0.084 per 1M generated tokens (at the roofline, full utilisation)
   per request at $2/GPU-hour: $0.0000206 ($0.0206 per 1,000 requests)
   GPU time of one request, 1,000 prompt + 250 generated tokens: 1,000 x 14.4 + 250 x 75.4 = 33,222 us
   at 50% average utilisation (traffic is not always at peak): costs x 2.0
   at 30% average utilisation (traffic is not always at peak): costs x 3.3
```

The sum for one request uses the unrounded costs per token.

</details>

## What breaks in production

Most incidents in LLM serving are not about the model. They are about queues, memory and clients, and they follow a few patterns. I reproduced each one in the simulator, so you can recognise it before you meet it.

### Retry storms: a short hiccup that never ends

This is the story from the top of the page. Clients give up after 10 seconds and send the request again, up to 3 times. The server handles 13 requests per second of short answers with ease. At 60 seconds it freezes for 10 seconds.

{{FIG:retry|Simulated: the share of users who got an answer on one of their attempts, by arrival time, after a 10-second freeze at 60 s. Immediate retries against a server that keeps working on abandoned requests never recover. With cancellation, nobody is lost.}}

| Clients | Server | Users who got an answer | Attempts for 3,900 requests |
|---|---|---:|---:|
| do not retry | finishes abandoned requests | 95.8% | 3,900 |
| retry at once | finishes abandoned requests | **18.7%** | 13,413 |
| retry at once | cancels abandoned requests | **100%** | 3,917 |
| wait, then retry | cancels abandoned requests | 100% | 3,917 |

Each attempt has its own limit of 10 seconds. So with cancellation nobody is lost, but the 17 extra attempts belong to users who waited longer than that.

In the second row, each request that times out comes back as a new one, while the server still works on the old one. The extra load keeps the queue long, so more requests time out, so more retries arrive. In this run it generated 425,460 tokens for people who had already left.

The arithmetic of the loop is short. Suppose each attempt times out with the same chance $$p$$, and each client tries again up to $$r$$ times. Then the server receives

$$
\lambda' = \lambda \left(1 + p + p^2 + \dots + p^r\right)
$$

$$\lambda$$ is the traffic from real users, and each further term is the share that failed once more. When all is well, $$p = 0$$ and nothing changes. When everything times out, $$p = 1$$ and with $$r = 3$$ the server gets **4 times** its normal traffic: 52 requests per second instead of 13. In the simulation the average was 13,413 ÷ 3,900 = 3.4 attempts per request, over the healthy minute at the start as well. A server sized for 13 requests per second cannot climb out of that, even though the freeze is long over.

Such a failure, which outlives its cause, is called a **metastable failure** (Bronson et al., 2021). The trigger is gone, and the overload feeds itself.

{{SK:s6_retry|In short: a retry storm feeds itself. The freeze is over, but each retry makes the queue longer, and the long queue causes the next retry. Cancelling abandoned work cuts the loop.}}

Three defences:

1. **Cancel abandoned work.** When the client disconnects, abort the request and free its KV cache. Both engines do this: vLLM with `with_cancellation` around its API handlers, SGLang with `abort_request`. It helps only if every proxy on the way also closes its connection.
2. **Wait before a retry, and limit retries.** Wait longer after each failure, and add a random part so that clients do not come back together. In this run cancellation alone was enough. Be careful once an answer has started: a second try can repeat text, or an action that the model took with a tool. Retry by itself only what is safe to repeat.
3. **Refuse early.** A request that is rejected at once costs nothing. One that is accepted and then abandoned costs its whole prefill and part of its decode.

### Preemption storms: when the KV cache is too small

When the running requests need more KV cache than there is, vLLM evicts the newest one and computes it again later ([Part 3](llm-inference-3-vllm.md#when-memory-runs-out-anyway)). SGLang calls this retraction. A little is harmless. A lot of it is work done twice, and long pauses in the streams of the victims.

I gave the simulated engine a small KV cache on purpose, 100,000 tokens, and longer answers (median 256 tokens).

{{FIG:preempt|Simulated with a small KV cache: preemptions and the longest pause inside a streamed answer, against the request rate. Nothing up to 3 requests per second, then about a thousand preemptions.}}

Up to 3 requests per second there was no preemption, and no stream paused for more than 185 ms. At 4 there were 962, with 1.1 million tokens computed a second time. One stream stopped for 5.9 seconds. Like the queue, this is a cliff.

Watch the **rate** of `vllm:num_preemptions_total` or `sglang:num_retracted_requests_total`. Then give the cache more room: an FP8 KV cache, a lower `--max-num-seqs`, or more replicas. Keep `--max-model-len` no longer than you need.

### Long prompts stop everybody else

One user pastes a 16,000-token document while others are chatting. If the engine reads that prompt in one step, every other stream stops while it does. [Chunked prefill](llm-inference-3-vllm.md#chunked-prefill) cuts it into pieces that share each step with everyone's decode.

In the simulation the other streams stopped for **1.9 seconds** without chunks. With a budget of 2,048 tokens per step, the longest pause was **338 ms**. The long prompt itself waited a little longer for its first token, 2.1 s against 1.9 s. That is the price of fairness.

> [!PAPER] Agrawal et al. (2024), Sarathi-Serve · Figure 7 · page 6
> [![Figure 7 of Sarathi-Serve: timelines of four schedulers as requests C and D enter while A and B are decoding. vLLM runs the prefills of C and D first, stalling the decodes of A and B; Orca mixes them into one long iteration, also stalling them; FasterTransformer finishes A and B's decodes before starting C and D, stalling the prefills; Sarathi-Serve splits the prefills into chunks that share iterations with decodes, with no stalls](/img/serving/paper-sarathi-stall.png)](/img/serving/paper-sarathi-stall.png)
>
> **What it says:** requests C and D arrive while A and B are writing. The vLLM of early 2024 and Orca stall A and B. FasterTransformer makes C and D wait. Sarathi-Serve cuts the prefills into chunks, and nobody stalls.
>
> **What it means:**
>
> The gap in the rows of A and B is our 1.9-second pause. The paper calls it a generation stall: someone else's prefill sits between two of your words.
>
> Chunked prefill is now on by default in vLLM. Its token budget, `--max-num-batched-tokens`, sets the trade. A smaller budget gives shorter pauses for the streams and a slower first word for long prompts.

### Noisy neighbours

Tenant A sends ordinary chats at 4 requests per second. Then tenant B sends 40 prompts of 6,000 tokens within 10 seconds. The order is first come, first served.

For the next 30 seconds, A's median TTFT was **6.8 seconds** instead of 66 ms, and its p99 was 16.8 seconds instead of 320 ms. Nothing was wrong with A's requests. They stood in line behind B's.

The defences are rate limits per tenant, and queues or priorities per tenant. vLLM has `--scheduling-policy priority`, and SGLang has `--enable-priority-scheduling`. Very large tenants can get their own replicas.

### The dashboard and the alerts

Every pattern above has a metric. The names come from the source code of each engine. SGLang exports them only with `--enable-metrics`. "Same name" means with `sglang:` in front.

| Watch | Alert when | vLLM | SGLang |
| --- | --- | --- | --- |
| First-token latency | p99 above the SLO for several minutes | `vllm:time_to_first_token_seconds` | same name |
| Speed of each answer | p99 above the TPOT SLO | `vllm:request_time_per_output_token_seconds` | same name |
| Single long pauses | p99 above its own, higher limit | `vllm:inter_token_latency_seconds` | same name |
| Whole request | p99 drifting up | `vllm:e2e_request_latency_seconds` | same name |
| Queue | above zero and growing (scale out) | `vllm:num_requests_waiting` | `sglang:num_queue_reqs` |
| Batch | near `--max-num-seqs` (SGLang: `--max-running-requests`) | `vllm:num_requests_running` | `sglang:num_running_reqs` |
| KV memory | above about 90% for long periods | `vllm:kv_cache_usage_perc` | `sglang:token_usage` |
| Preemption | rate rising | `vllm:num_preemptions_total` | `sglang:num_retracted_requests_total` |
| Prefix cache | hit rate dropping after a deploy | `vllm:prefix_cache_hits_total` / `vllm:prefix_cache_queries_total` | `sglang:cache_hit_rate` |
| Time in queue | grows while running stays flat | `vllm:request_queue_time_seconds` | `sglang:queue_time_seconds` |

Names that end in `_total` are counters: they only grow. Look at their growth in the last minutes, or an old good week hides a bad day. For the prefix cache:

```promql
sum(rate(vllm:prefix_cache_hits_total[5m])) / sum(rate(vllm:prefix_cache_queries_total[5m]))
```

ITL and TPOT need different limits. In our sweep at 4 requests per second, 99.9% of requests were inside the SLO and the TPOT p99 was 42 ms. But the p99 of the single gaps was 118 ms. An alert at 50 ms on ITL would ring all day.

Two good p99 values also do not prove that 99% of requests met both limits. Count the requests that met both.

Add the view from outside: errors and timeouts at the gateway, TTFT at the client, and retries per request. Alert on what users feel, and use the rest to explain it.

<details>
<summary>Research notes: the output of the failure runs</summary>

[![Terminal output of failures.py sections 1 and 2. Section 1 is the retry storm after a 10-second freeze, with four client and server behaviours. Section 2 has a small KV cache and 2 to 6 requests per second. It lists preemptions, recomputed tokens, and the tails of TPOT, ITL and end-to-end latency.](/img/serving/failures_a-run.png)](/img/serving/failures_a-run.png)

[![Terminal output of failures.py sections 3 and 4. With chunked prefill the longest pause in other streams is 338 ms, against 1,865 ms without. While tenant B bursts, tenant A's TTFT p50 rises from 66 to 6,798 ms. Its p99 rises from 320 to 16,842 ms.](/img/serving/failures_b-run.png)](/img/serving/failures_b-run.png)

Metric names were read in `vllm/v1/metrics/loggers.py` and `python/sglang/srt/observability/metrics_collector.py`. The cancellation code is in vLLM's API handlers and in SGLang's `tokenizer_manager.py`, which checks `request.is_disconnected()`.

</details>

**That is the whole main idea.** A promise about latency sets the capacity, the capacity sets the number of GPUs and the price, and most failures push the server past it. The sections below go deeper into one tool each. You can read them in any order.

## Benchmarking honestly

Every latency depends on the traffic the server was under. So the first question about any benchmark chart is how that traffic was made. Two designs give very different answers on the same server.

{{FIG:loops|A closed loop keeps a fixed number of users, each waiting for its reply before sending again. An open loop sends requests on a schedule, like real independent users.}}

In a **closed loop**, a fixed number of virtual users each send a request, wait for the reply, and send the next one. In an **open loop**, requests arrive on a schedule, whether or not earlier ones have finished. Real public traffic is close to open: a thousand people do not wait for each other.

A closed loop has a built-in brake. When the server slows down, its users send less:

$$
\text{highest possible rate} = \frac{N}{\text{E2E}}
$$

With $$N = 64$$ users and answers that take 8 s, that is 64 ÷ 8 = 8 requests per second. If the server gets twice as slow, the test sends only 4 per second. The overload that would happen in production never appears. A closed loop fits a batch job with a fixed number of workers, not a public API.

### Bursts

The usual model of independent users is the [Poisson arrivals](#the-last-10-costs-more-than-the-first-90) of the queueing formula, which already come in small clumps. `vllm bench serve` makes traffic this way when you give it a request rate. Its `--burstiness` option keeps the average and makes the clumps larger:

| Simulated arrivals at 5 requests/s | TTFT p50 | TTFT p99 | Requests inside the SLO |
|---|---:|---:|---:|
| Poisson (burstiness 1.0) | 86 ms | 374 ms | 91.2% |
| burstiness 0.5 | 107 ms | 476 ms | 89.6% |
| burstiness 0.25 | 140 ms | 579 ms | 85.6% |

Only the clumping changed, and the TTFT p99 grew by more than half. If your real traffic comes in bursts, test with bursts.

### Coordinated omission: the test that hides the problem

Gil Tene, the author of the load generator wrk2, named a trap in closed loops. When the tool waits for a slow reply, it stops sending exactly while the server is slow. The requests it would have sent, and the waits they would have had, never appear in the results. The tool and the server "coordinate" to hide the problem.

To see it, I froze the simulated engine for 6 seconds, with short answers and 5 requests per second.

{{FIG:omission|Simulated: the same 6-second stall, seen by four measurement methods. Recorded naively, the closed loop's p99 (1.71 s) is no worse than that of a server with no stall at all (1.81 s).}}

The closed loop reports a p99 of 1.71 s, no worse than a server that never froze. It saw only 10 slow requests, one for each of its 10 users, because every user stopped sending and waited. In the open loop 26 requests took more than 3 seconds, and the p99 was 3.29 s. You can also repair the closed loop: measure from the moment each user **wanted** to send. Then its p99 is 5.16 s, because its users fell behind and needed time to catch up.

### A benchmark you can trust

- **Open loop at fixed rates**, from low to past saturation, plus one run with bursts. Report the rate where the SLO breaks.
- **Realistic lengths** for prompts and answers. Check that the server really generates the lengths you asked for.
- **Warm up**, and say what is in the cache. The first requests pay for compilation and an empty prefix cache.
- **Percentiles of TTFT, ITL and E2E, and goodput.** In `vllm bench serve`: `--request-rate 5 --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 --goodput ttft:1000 tpot:50`. Without a rate it sends everything at once, and without the list it leaves out E2E.
- **Everything that changes the result**: engine version and flags, GPU, model, number format, lengths, arrivals, and where the client runs.

Be careful with charts that show throughput without latency, one convenient load, averages, or "concurrency" as if it were user traffic. The same goes for two engines compared with different output lengths.

<details>
<summary>Research notes: the four measurement methods, and the vLLM options</summary>

The first run is an open loop with no stall. The other three have the stall: a closed loop as recorded, the same loop measured from the intended send time, and an open loop. In the closed loop, 10 users each want one request every 2 s.

[![Terminal output of queueing.py section 6, end-to-end latency for the four methods. Without a stall the p99 is 1.81 s, and no request takes over 3 s. The closed loop as recorded has a p99 of 1.71 s and 10 requests over 3 s. Measured from the intended send, the p99 is 5.16 s, with 48 over 3 s. The open loop has a p99 of 3.29 s and 26 over 3 s.](/img/serving/queueing_d-run.png)](/img/serving/queueing_d-run.png)

[![vLLM documentation for the burstiness option. It takes effect only when the request rate is not infinite, and the default value 1 follows a Poisson process. Other values give a gamma distribution. A value below 1 makes requests more bursty, and a higher value spreads them more evenly.](/img/serving/doc-vllm-burstiness.png)](/img/serving/doc-vllm-burstiness.png)

[![vLLM documentation for the goodput option. It takes service level objectives as KEY:VALUE pairs, separated by spaces, with values in milliseconds. The allowed metric names are ttft, tpot and e2el. For the definition of goodput it refers to the DistServe paper.](/img/serving/doc-vllm-goodput.png)](/img/serving/doc-vllm-goodput.png)

</details>

## Quantization: a cost lever with a quality price

One decision halved the hardware in the capacity plan: storing and computing in 8 bits instead of 16. **Quantization** stores each number as a short code, plus a shared **scale** that turns codes back into values.

Decode at a small batch waits for the weights to arrive, so fewer bytes mean a shorter step. The weights of Llama 3.1 8B are 16.1 GB in BF16 and 8.0 GB in FP8. In INT4 with group scales they are about 4.3 GB. A step reads all but the input table: 15.0, 7.5 and 4.0 GB. On an H100 that takes 4.5, 2.2 and 1.2 ms. The question is what happens to the answers.

### Rounding with a ruler

Think of measuring with a ruler that has only a few marks. With 4 bits you get 7 marks on each side of zero, and the largest weight must fit on the ruler. So one large weight stretches the marks apart, and all small weights fall between them.

The basic method is round-to-nearest, with one scale for each row of the weight matrix. For $$b$$-bit codes:

$$
s = \frac{\max_j |w_j|}{2^{b-1} - 1}, \qquad q_j = \operatorname{round}\!\left(\frac{w_j}{s}\right), \qquad \hat w_j = s \cdot q_j, \qquad |w_j - \hat w_j| \le \frac{s}{2}
$$

$$w_j$$ are the weights of one row. The scale $$s$$ is the distance between two marks. It is the largest weight divided by the largest code, 127 for 8 bits and 7 for 4 bits. $$q_j$$ is the stored code, and $$\hat w_j$$ is the value the model computes with. The last part says that no weight moves by more than half the distance between two marks.

**An example.** Take the row $$w = (0.12,\ -0.03,\ 0.05,\ 0.90)$$ in 4 bits. The scale is 0.90 ÷ 7 = 0.1286. The codes are (1, 0, 0, 7), and the model now computes with (0.129, 0, 0, 0.900). Two of four weights became zero, because one large weight set the marks for all.

Now give each pair its own scale. The first pair has $$s = 0.12 / 7 = 0.0171$$, codes (7, −2) and values (0.120, −0.034), so the −0.03 survives. The second pair still contains the 0.90, so its 0.05 still becomes zero. A large weight now harms only its own group. This is **group quantization**. The common format "INT4 g128" keeps one scale and one zero point for every 128 weights, about 0.25 bits more for each weight.

{{SK:s6_ruler|In short: the largest weight sets the marks for everybody who shares its scale. A smaller group limits the damage. The four weights of the example in 4 bits, drawn without their signs.}}

### What each format does to a real model

**Perplexity** measures how surprised a model is by real text:

$$
\text{PPL} = \exp\!\left(-\frac{1}{N} \sum_{i=1}^{N} \ln p_i\right)
$$

$$N$$ is the number of predicted tokens, and $$p_i$$ is the probability the model gave to the token that really came next. If every $$p_i$$ is 1/15, the perplexity is exactly 15. Lower is better.

I rounded Qwen2.5-0.5B in several formats and measured each on the WikiText-2 test set of 299,078 tokens. The rounded weights are turned back into floats before the model runs. So the quality is that of the low-bit model, and nothing here says anything about speed.

{{FIG:quant_ppl|Measured on Qwen2.5-0.5B: WikiText-2 perplexity for each format (lower is better; the dashed line is BF16). Start with the 4-bit rows: groups of 128 bring INT4 from 33.18 down to 17.46, and AWQ to 16.76.}}

1. **8-bit weights are almost free.** INT8 adds 0.03 to the 14.65 of BF16, and FP8 adds 0.12. The model still picks the same next token 97% and 95% of the time.
2. **4-bit weights need care.** With one scale per row, INT4 more than doubles perplexity, to 33.2. With groups of 128 it is 17.5, and with the AWQ method below 16.8. That is usable, but it is not the same model. 3 bits is broken at this size (56.1).
3. **Activations are harder than weights.** These are the numbers that flow between the layers. With one scale per token, 8 bits are fine: 14.87 for FP8 and 15.00 for INT8. With one scale for everything, INT8 gives 79.8.
4. **An FP8 KV cache costs more than FP8 weights** on this model. It adds 0.52 with one scale per layer, and 0.48 with a scale for every token and head.

A small model is the hard case. In AWQ's Table 4, INT4 g128 with plain rounding takes Llama-2-70B from 3.32 to 3.46, 4% more, against 19% for our 0.5B model. Measure your own model on your own task before you ship 4 bits.

### AWQ: be gentle with the weights that matter

> [!PAPER] Lin et al. (2024), AWQ · Figure 2 · page 3
> [![Figure 2 of the AWQ paper: (a) round-to-nearest INT3 quantization of a weight matrix gives perplexity 43.2 on OPT-6.7B; (b) keeping the 1% of weight channels that see large activations in FP16 gives 13.0 but mixed precision is not hardware-efficient; (c) scaling those weight channels up before quantization, and the activations down by the same factor, also gives 13.0 with a plain INT3 format](/img/serving/paper-awq-fig2.png)](/img/serving/paper-awq-fig2.png)
>
> **What it says:** plain rounding to 3 bits gives OPT-6.7B a perplexity of 43.2. Keeping the 1% of weight channels that see large activations in FP16 gives 13.0. Scaling those channels up before the rounding also gives 13.0, with every weight in INT3.
>
> **What it means:**
>
> A weight does harm only through what it is multiplied with. Some input channels carry large numbers, so a rounding error in their weights is multiplied by a large number. Those few channels decide the quality.
>
> Keeping them in 16 bits works, but a mixed format is slow on hardware. Panel (c) is the clever step. Make those weights larger before the rounding, so that they use more marks of the ruler. Make their inputs smaller by the same factor.

The trick changes nothing before the rounding, because the two factors cancel:

$$
W x = \left(W \operatorname{diag}(s)\right)\left(\operatorname{diag}(s)^{-1} x\right)
$$

$$W$$ is the weight matrix, $$x$$ the input, and $$\operatorname{diag}(s)$$ multiplies each input channel by its own positive factor. This $$s$$ is not the scale of the ruler. In numbers: a weight of 0.05 times an input of 40 is 2, and so is 0.20 times 10. On the 4-bit ruler above, 0.05 becomes 0 and the result is lost. But 0.20 becomes 0.257, and the result is 2.57.

What remains is to choose the factors. Try several ways to stretch the ruler, run some sample text through each, and keep the one whose outputs are closest to the original:

$$
\min_{s}\ \left\lVert W X - Q\!\left(W \operatorname{diag}(s)\right) \operatorname{diag}(s)^{-1} X \right\rVert^2
$$

$$X$$ holds sample inputs and $$Q$$ is the rounding. AWQ does not search every factor. It takes $$s = \overline{|x|}^{\alpha}$$, the average size of each channel to a power $$\alpha$$. Then it tries a small set of values between 0 and 1 for $$\alpha$$. My shorter version took INT4 g128 from 17.46 to 16.76, a quarter of the way back to BF16, with no extra bits.

<details>
<summary>The paper's results on large models, and GPTQ</summary>

> [!PAPER] Lin et al. (2024), AWQ · Table 4 · page 7
> [![Table 4 of the AWQ paper: WikiText-2 perplexity of Llama-2 7B, 13B, 70B and LLaMA 7B to 65B. FP16 5.47, 4.88, 3.32 for Llama-2. INT4 g128: RTN 5.73, 4.98, 3.46; GPTQ 5.69, 4.98, 3.42; AWQ 5.60, 4.97, 3.41. INT3 g128: RTN 6.66, 5.52, 3.98; AWQ 6.24, 5.32, 3.74](/img/serving/paper-awq-table4.png)](/img/serving/paper-awq-table4.png)
>
> **What it says:** at 4 bits, plain rounding (RTN), GPTQ and AWQ all stay close to FP16 on models from 7B to 70B, and AWQ is slightly best. At 3 bits the gaps open up.
>
> **What it means:**
>
> GPTQ (Frantar et al., 2022) is the other widely used method. It rounds the weights one column at a time and adjusts the ones that are left, so that they cancel the error made so far. Both methods write ordinary INT4 g128 files that serving engines load directly.

</details>

### Why activations are hard: outliers

Weights are fixed and fairly even. Activations change with every input, and in large models a few channels carry values tens of times larger than the rest. Those few set the scale for everybody, and all other values fall on a handful of marks. That is our 79.8.

> [!PAPER] Xiao et al. (2023), SmoothQuant · Figure 4 · page 4
> [![Figure 4 of SmoothQuant: 3D plots of the absolute values of a linear layer's input activations and weights in OPT-13B. Original activations have a few channels with magnitudes above 70 and are hard to quantize; after SmoothQuant the activations are flat and easy, while the weights become slightly less flat but still easy](/img/serving/paper-smoothquant-fig4.png)](/img/serving/paper-smoothquant-fig4.png)
>
> **What it says:** in OPT-13B, a few channels of the activations have values above 70 and the rest are small. After SmoothQuant the activations are flat, and the weights are only a little less flat.
>
> **What it means:**
>
> The spikes stand in the same channels, whatever the input. So part of their size can move from the activation into the weight, with the same free scaling as in AWQ. Then both sides are easy to round.
>
> This matters for speed. With weights and activations in 8 bits, prefill can run on the 8-bit cores of an H100. They do twice as many operations per second as in BF16. Weight-only formats mostly help decode.

### FP8, and the KV cache in FP8

**FP8 (E4M3)** has 1 sign bit, 4 exponent bits and 3 mantissa bits. It reaches 448, and its marks stand closer together near zero, so it handles a wide range better than the even marks of INT8. H100-class GPUs compute in FP8 directly.

The option `--kv-cache-dtype fp8` stores the notes in 8 bits. Twice as many tokens fit, and each step reads half as many bytes of notes. The weights do not change. In the example with 64 requests, a step reads 19.7 GB instead of 24.4 GB, 19% less. The time saved can be smaller, because the notes must also be converted back.

I expected the quality loss to come from outliers. But a separate scale for every token and head helped only a little: the loss went from 0.52 to 0.48. One possible reason is FP8 itself. Its three mantissa bits can move a number by up to 1/16 of its size, and more for very small ones. This test cannot prove it.

In vLLM, plain `fp8` uses the scales in the checkpoint, and 1.0 if there are none. Its documentation recommends calibrating them on a dataset.

<details>
<summary>Research notes: how the formats were measured</summary>

[![Terminal output of quant.py, the perplexity of Qwen2.5-0.5B on WikiText-2 for each scheme. BF16 gives 14.651, INT8 per channel 14.682 and FP8 per channel 14.769. INT4 gives 33.180 per channel, 17.459 with groups of 128, and 16.758 with AWQ scales. INT3 g128 gives 56.083. With activations too, FP8 gives 14.870 and INT8 14.999 per token, but 79.797 per tensor. An FP8 KV cache gives 15.169 with one scale per layer and 15.134 with one per token and head.](/img/serving/quant-run.png)](/img/serving/quant-run.png)

- The text was read in 292 windows of 1,024 tokens, which leaves out the last 70. The first token of each window is not predicted, so $$N$$ = 292 × 1,023 = 298,716. The embedding table, which this model shares with its output layer, stays in BF16.
- The share of equal next tokens compares each format with BF16 on the first 24 windows. The output also has the KL divergence between the two predictions, 0 for identical ones: 0.003 for INT8 weights and 0.20 for INT4 g128.
- The Apple GPU has no FP8 type, so the script rounds to the E4M3 values in software. On 200,000 random values it matches PyTorch's own conversion exactly.
- The AWQ version tries $$\alpha$$ from 0 to 1 in steps of 0.05, on 4,096 tokens of training text. It does so for each group of layers that read the same input.
- The KV runs use a measured scale, which is kinder than a fixed 1.0. They round the keys before the rotary position encoding, while vLLM stores and rounds them after it. So the numbers are close to what a server does, and not the same. vLLM's `fp8_per_token_head` type has a scale per token and head.
- Weight-only INT4 helps speed most at small batches, which wait for memory. At large batches decode depends more on arithmetic.

</details>

## Routing across replicas

The capacity plan ended with six GPUs. Each one runs its own copy of the model, a **replica**, with its own queue and its own prefix cache ([Part 5](llm-inference-5-sglang-vs-vllm.md)). A **router** in front decides where each request goes.

For an ordinary web server the rule is easy: send it to whoever is least busy. Here a second wish pulls the other way. If the system prompt of a request is already cached on replica 2, its prefill is much cheaper there. Part 5 measured 20.7 times faster for an 8,192-token prefix. Yet if everybody wants replica 2, its queue grows.

{{SK:s6_route|In short: the warm server knows your prompt but may be busy, and the free one must read everything again. A good router goes to the warm server until its queue gets too long.}}

I simulated one such router, the Model Gateway of SGLang at commit `f9cee8d`. (SGLang now documents a newer one with other settings; see the notes below.) It first asks whether the replicas are out of balance:

$$
\text{imbalanced if}\quad (n_{\max} - n_{\min}) > 64 \quad\text{and}\quad n_{\max} > 1.5 \times n_{\min}
$$

$$n_{\max}$$ and $$n_{\min}$$ are the requests in progress on the busiest and the least busy replica. Then there are three cases:

1. **Out of balance:** the least busy replica gets the request.
2. **In balance, and more than 30% of the prompt matches:** the replica with the longest matching beginning gets it.
3. **In balance, but no good match:** the least busy replica again.

With 80 and 10 requests in progress, the difference is 70, and 80 is more than 15. So the router stops looking at the cache.

The router does not ask the replicas what they have. It keeps its own rough copy of each prefix tree, built from the text it has sent there.

### Seven rules, two kinds of traffic

I put four simulated replicas behind a router. Every request starts with one of 200 shared prefixes of 2,048 tokens, and each replica can keep 16 of them. Traffic is 20 requests per second in total. In the first case a few prefixes are popular and most are rare: the $$k$$-th most popular one gets traffic in proportion to $$1/k^{1.1}$$. In the second, one prefix gets half of all traffic.

| Policy | Rule | Looks at load | Looks at the cache |
|---|---|:---:|:---:|
| `random` | any replica | no | no |
| `round_robin` | take turns | no | no |
| `least_outstanding` | fewest requests in progress | yes | no |
| `power_of_two` | pick two, take the less busy | yes | no |
| `prefix_hash` | the same prefix always goes to the same replica | no | yes |
| `cache_aware` | the three cases above, threshold 64 | yes | yes |
| `cache_aware (abs 8)` | the same rule, threshold 8 | yes | yes |

{{FIG:routing|Simulated, four replicas: hit rate, first-token p99 and whole-answer p99 for each policy. In the lower half, compare the last two rows. A threshold of 8 hardly changes the first token, but it brings the whole answer from 18.2 s to 10.1 s.}}

1. **Rules that ignore the cache still get hits**, about 47% in the first case. The most popular prefixes end up on every replica by themselves.
2. **Only looking at the cache breaks when one prefix is popular.** `prefix_hash` then reaches 82%, the most of all. But one replica then gets 2.89 times its share, and TTFT p99 goes to 66 seconds. Keeping each session on one server has the same weakness when one session is much larger than the rest.
3. **The mixed rule gets both.** In the first case, `cache_aware` finds as many hits as prefix hashing (73% against 72%). It also has the lowest E2E p99 of all seven, 10.3 s. In the second case it keeps 77% hits without the 66 seconds.
4. **Its threshold matters when one prefix is very popular.** With the default of 64, one replica then carried 2.09 times its share, and the E2E p99 was 18.2 s. A threshold of 8 brought that down to 10.1 s, for 3 points fewer hits. With varied traffic the smaller threshold was slightly worse.

So route for the cache while the replicas are balanced, and for load when they are not. What "balanced" means depends on how many requests a replica normally runs and on how popular your top prefix is.

<details>
<summary>Research notes: the router's source, its defaults, and the full output</summary>

The three cases were read in the code of `sgl-model-gateway/src/policies/cache_aware.rs`. The comment at the top of that file describes the third case differently:

```text
c. If match rate <= cache_threshold:
   Route to the worker with smallest tree size (most available cache capacity)
```

[![SGLang Model Gateway documentation, load balancing policies. The policy random selects uniformly, and round_robin cycles through workers in order. The policy power_of_two samples two workers and picks the lighter one. The default, cache_aware, combines cache locality with load balancing. The policy bucket divides workers into load buckets with dynamic boundaries.](/img/serving/doc-sglang-policies.png)](/img/serving/doc-sglang-policies.png)

[![SGLang Model Gateway documentation, cache-aware parameters. The cache threshold is 0.3, the minimum prefix match ratio for a cache hit. The absolute balance threshold is 64 and the relative one 1.5. The eviction interval is 120 seconds, and the cache tree holds at most 67108864 nodes.](/img/serving/doc-sglang-cacheaware.png)](/img/serving/doc-sglang-cacheaware.png)

The code does something else: "Low cache match: use worker with minimum load. Tie break randomly." The simulation follows the code. This is the output of `route_fallback.py`:

```text
SCENARIO zipf: 4 replicas, 20 requests/s in total,
prefixes of 2048 tokens, 200 prefixes with Zipf(1.1) popularity; each replica caches 16 prefixes
            policy  hit rate  TTFT p50      p99  E2E p99  busiest/mean  preempt
            random     47.2%     218ms    690ms   16.8s          1.05        0
       round_robin     47.9%     188ms    415ms   15.8s          1.00        0
 least_outstanding     46.4%     212ms    542ms   15.6s          1.01        0
      power_of_two     47.4%     214ms    546ms   15.0s          1.01        0
       prefix_hash     72.3%     139ms    639ms   24.5s          1.73        0
       cache_aware     72.7%      71ms    444ms   10.3s          1.30        0
  cache_aware_abs8     62.1%      86ms    490ms   11.7s          1.37        0

SCENARIO hot: 4 replicas, 20 requests/s in total,
prefixes of 2048 tokens, one prefix takes 50% of traffic, the rest Zipf over 200; each replica caches 16 prefixes
            policy  hit rate  TTFT p50      p99  E2E p99  busiest/mean  preempt
            random     70.6%      74ms    422ms   11.1s          1.05        0
       round_robin     70.6%      65ms    321ms   11.0s          1.00        0
 least_outstanding     70.6%      68ms    361ms   10.6s          1.01        0
      power_of_two     70.4%      70ms    400ms   10.6s          1.02        0
       prefix_hash     82.2%   24718ms  65994ms  107.0s          2.89        0
       cache_aware     77.4%     127ms    337ms   18.2s          2.09        0
  cache_aware_abs8     74.0%      68ms    351ms   10.1s          1.37        0
```

The match is measured in characters, not tokens. SGLang's documentation now describes a newer router, `sgl-router`. There the replicas report what they have cached, a match must have a minimum number of tokens, and the fallback is `power_of_two`. The trade is the same, and the numbers here are for the older rule.

The vLLM Production Stack has a router with the choices `roundrobin`, `session`, `kvaware`, `loadaware` and `prefixaware`. Two more modes are for separate prefill (read in its `parser.py`). llm-d's endpoint picker "scores and selects model server pods based on real-time metrics, KV-cache affinity, and configured policies". The words differ and the trade is the same.

</details>

## Many fine-tunes, one base model: multi-LoRA serving

Sooner or later each team wants its own version of the model: one for support tickets, one for legal text, one for each large customer. Separate copies multiply the hardware. If the versions are LoRA fine-tunes of one base, they can share almost all of it.

**LoRA** leaves the base weights $$W$$ as they are and learns a small correction beside them:

$$
W' = W + BA, \qquad A \in \mathbb{R}^{r \times d_{\text{in}}}, \quad B \in \mathbb{R}^{d_{\text{out}} \times r}
$$

$$d_{\text{in}}$$ and $$d_{\text{out}}$$ are the input and output sizes of the layer. The **rank** $$r$$ is small, such as 8 or 16. The pair $$(A, B)$$ is the **adapter**. (Real adapters also multiply $$BA$$ by a fixed number $$\alpha / r$$. Here it is already inside $$B$$.) For a layer of 4,096 by 4,096, $$W$$ has 16.8 million numbers. At rank 16, $$A$$ and $$B$$ have 16 × (4,096 + 4,096) = 131,072 together, 128 times fewer.

{{SK:s6_lora|In short: one base model, and a thin sheet for each team. With a hundred adapters it needs 24.4 GB, against 1.61 TB for a hundred full copies. Llama 3.1 8B in BF16, rank 16.}}

### The memory

Each adapted layer adds $$r(d_{\text{in}} + d_{\text{out}})$$ numbers, so the whole adapter has

$$
P_{\text{adapter}} = r \times L \times \sum_{\ell} (d_{\text{in},\ell} + d_{\text{out},\ell}) = r \times 32 \times 81{,}920 = r \times 2{,}621{,}440
$$

$$L$$ is the number of blocks, 32 for Llama 3.1 8B, and the sum runs over the seven projections of one block. At rank 16 that is 41.9 million numbers, **80 MiB, or 0.52% of the model**. In the terms of [the capacity plan](#capacity-planning-on-paper), one adapter takes the space of 640 tokens of KV cache.

The 81,920 is the sum of inputs and outputs of one block:

$$
\underbrace{2\,(4096 + 4096)}_{q,\ o} + \underbrace{2\,(4096 + 1024)}_{k,\ v} + \underbrace{3\,(4096 + 14336)}_{\text{gate, up, down}} = 81{,}920
$$

### The batch

Memory is the easy part. In one step, request 1 wants adapter A, request 2 adapter B and request 3 adapter C. The large product with $$W$$ can still run for all of them together. The small corrections use different matrices. For a row vector $$x_i$$, the output of request $$i$$ is

$$
y_i = x_i W^\top + \left(x_i A_{a(i)}^\top\right) B_{a(i)}^\top
$$

where $$a(i)$$ is the adapter that request $$i$$ asked for. The first term is one shared multiplication. The second is two thin ones: from 4,096 numbers down to 16, and back up to 4,096.

> [!PAPER] Sheng et al. (2024), S-LoRA · Figure 1 · page 3
> [![Figure 1 of S-LoRA: the input batch x is multiplied by the shared base weight W in one batched computation, while separate parts x1, x2, x3 are multiplied by their own adapters A1 B1, A2 B2, A3 B3 in a batched LoRA computation; the two results are added](/img/serving/paper-slora-batch.png)](/img/serving/paper-slora-batch.png)
>
> **What it says:** the whole batch goes through the shared weights $$W$$ once. Beside it, each part of the batch goes through its own small adapter, also in one batched computation. The two results are added.
>
> **What it means:**
>
> The obvious way is to add $$BA$$ into $$W$$ before serving. That is free when every request uses the same adapter. A batch with 32 adapters would need 32 merged copies of every layer.
>
> Keeping the two apart costs a little arithmetic in every step and saves all those copies. The remaining problem is to run many small products as one job.

I measured that problem on Qwen2.5-0.5B: one decode step, 32 requests with 512 tokens of context, and rank-16 adapters on all 168 linear layers.

| How the adapters run | Decode step (fastest of 10) | Against the base model |
|---|---:|---:|
| Base model, no adapter | 20.4 ms | 1.00x |
| One adapter shared by all 32 requests | 33.1 ms | 1.63x |
| 32 different adapters, gathered and batched | 52.7 ms | 2.59x |
| 32 different adapters, a loop over adapters | 3,425.8 ms | 168x |

The loop does one small product after another, for every adapter in every layer, and turns a step into seconds. "Gathered" collects one matrix per request and does all corrections as one batched product. The script stores both matrices transposed, so $$x$$ can stand on the left:

```python
return out + torch.bmm(torch.bmm(x, A[idx]), B[idx])     # A: (adapters, d_in, r), B: (adapters, r, d_out)
```

It is still not free here, because the base layers of a 0.5B model are tiny. Two more launches per layer cost more than the layers themselves. Special kernels such as Punica's remove most of that. On an 8B model the base work is 16 times larger, and the adapter work grows much less, so the overhead shrinks. If all traffic uses one adapter, merge it and pay nothing.

In vLLM, `--enable-lora` turns this on. `--max-loras` sets how many adapters can share a batch (default 1). `--max-lora-rank` sets the largest rank (default 16), and `--max-cpu-loras` keeps more adapters in CPU memory. A request names its adapter in the `model` field. SGLang supports multi-LoRA batching too.

<details>
<summary>Two more ideas from the papers: one kernel for all adapters, one memory pool for everything</summary>

> [!PAPER] Chen et al. (2024), Punica · Figure 3 · page 3
> [![Figure 3 of Punica: Segmented Gather Matrix-Vector multiplication (SGMV). Segments of the input X, one per adapter, are multiplied by gathered adapter weights W[i] and added into the output Y: Y[s[i]:s[i+1]] += X[s[i]:s[i+1]] @ W[i]](/img/serving/paper-punica-sgmv.png)](/img/serving/paper-punica-sgmv.png)
>
> **What it says:** requests with the same adapter stand next to each other in the batch. One kernel launch then collects the adapter of each segment and multiplies it in place.
>
> **What it means:**
>
> The arithmetic of rank 16 is tiny. The cost is in launching many small jobs and reading many small matrices, and one kernel for all of them removes it. The paper reports 12 times higher throughput than the serving systems of its time when many LoRA models share a cluster. The price is about 2 ms more per token.

> [!PAPER] Sheng et al. (2024), S-LoRA · Figure 3 · page 5
> [![Figure 3 of S-LoRA: a unified memory pool of pages of size H, where KV caches, adapter weights and empty pages are interleaved in one non-contiguous pool to reduce fragmentation](/img/serving/paper-slora-pool.png)](/img/serving/paper-slora-pool.png)
>
> **What it says:** KV caches of different lengths and adapters of different ranks live in one pool of pages with a fixed size.
>
> **What it means:**
>
> This is the idea of [Part 3](llm-inference-3-vllm.md) once more, now for adapters too. With thousands of adapters on disk, only the active ones should take GPU memory, and they compete with the KV cache for the same bytes.

[![Terminal output of lora.py. A Llama 3.1 8B adapter takes 40, 80 or 320 MiB at rank 8, 16 or 64, against 1.61 TB for 100 full copies. Then come measured decode step times on Qwen2.5-0.5B for the base model, one shared adapter, 32 gathered adapters and 32 adapters in a loop. The last line is the correctness check.](/img/serving/lora-run.png)](/img/serving/lora-run.png)

On the first layer, the gathered result matches a separate merged copy for each request within $$1.8 \times 10^{-5}$$, which is float32 rounding.

</details>

## Autoscaling and cold starts

Idle GPUs make every token more expensive. So run fewer replicas at night and more at the peak. For LLMs that has two catches: a new replica needs a long time before it is useful, and the usual signal does not work.

### How long a cold start takes

A **cold start** is everything a new replica must do before its first answer. It starts a process, imports libraries, reads the weights, copies them to the GPU and warms up.

{{FIG:coldstart|Measured: phases of a cold start on the M5 Pro for a 0.5B model, five fresh processes. Each phase is its own median, so the phases add up to a little less than the 13.9 s of the median run. For a small model, starting the software is the largest part.}}

It took **13.9 seconds** for a model with less than 1 GB of weights, and the largest part was importing the software. For a large model the weights take over:

$$
t_{\text{weights}} = \frac{\text{bytes of the weights}}{\text{read speed}}, \qquad \text{for 70B in BF16:}\ \frac{141\ \text{GB}}{1.25\ \text{GB/s}} = 113\ \text{s}
$$

| Model and format | Weights | Local SSD (4.4 GB/s, measured) | 10 Gbit/s network | 100 Gbit/s network |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B, BF16 | 0.99 GB | 0.2 s | 0.8 s | 0.1 s |
| Llama 3.1 8B, BF16 | 16.1 GB | 3.6 s | 12.8 s | 1.3 s |
| Llama 3.1 8B, FP8 | 8.0 GB | 1.8 s | 6.4 s | 0.6 s |
| Llama 3.1 70B, BF16 | 141 GB | 31.7 s | 112.8 s | 11.3 s |

The network speeds are assumptions, and 10 Gbit/s is 1.25 GB/s. Container start, memory profiling and compilation come on top. Until the end, the replica costs money and serves nobody.

### What to watch

GPU utilisation is the wrong signal. The simulated engine was busy 97% of the time at an eighth of its maximum load. Scale on signals that compare demand with capacity:

- requests waiting, or requests in progress per replica;
- KV cache usage, which rises before the queue does;
- the SLO itself: TTFT and TPOT percentiles of the last minutes.

A common rule is **target tracking**: choose how many requests each replica should hold, and ask for as many replicas as that needs.

$$
N_{\text{replicas}} = \min\!\left(N_{\max},\ \left\lceil \frac{\text{requests in progress}}{\text{target per replica}} \right\rceil\right)
$$

"In progress" counts the running and the waiting requests, and $$N_{\max}$$ is the most you allow.

### A traffic jump, simulated

Two replicas serve 6 requests per second. At 120 s the traffic jumps to 24, which needs about 6 replicas. Every 10 seconds the autoscaler applies the rule with a target of 20 requests per replica and a maximum of 8 replicas. A batch of 20 is about where the engine still met its SLO.

{{FIG:autoscale|Simulated: TTFT p99 per 20-second window (top) and serving replicas (bottom) after the traffic quadruples at 120 s. With a 180-second cold start most new replicas arrive at 310 s. Until then users wait as if nothing had been done.}}

**The cold start is the reaction time of your autoscaler.** After the jump, the p99 TTFT was 0.4 s with a 20-second cold start, 1.2 s with 60 seconds and 35.3 s with 180. You can estimate the damage before it happens. It is the [growth beyond full load](#a-batching-engine-fills-its-seats-first) from above, now with $$n$$ replicas:

$$
L(t) \approx L(0) + (\lambda - n \mu)\,t
$$

Here $$\lambda = 24$$, $$n = 2$$, one replica finishes about $$\mu = 8.4$$ per second, and $$t$$ is the time since the jump. At the jump, $$L(0) = 29$$ requests were in progress. After 170 seconds that gives 29 + (24 − 16.8) × 170 = 1,253 requests. The simulation had 1,151 at that moment: 506 in a batch and 645 still waiting for a seat.

**GPU busy is not a load signal.** A second autoscaler added a replica whenever the GPUs were more than 90% busy. It went to 8 replicas on steady traffic, with no jump at all, and paid for 4,290 replica-seconds, with the cold starts. The first one paid for 1,690 there.

**A backlog makes the rule overshoot.** Ten seconds after the jump, 196 requests were in progress, so the rule asked for ⌈196 ÷ 20⌉ = 10 replicas. The limit of 8 stopped it, but the new traffic needs only about 6. Real autoscalers therefore wait for a signal to be stable, and scale down slowly.

In practice, keep the weights on a local disk or in host memory, and keep a few **warm** replicas ready. Plan the base capacity for the jump that you cannot react to in time.

<details>
<summary>Research notes: the output of the cold-start and autoscaling runs</summary>

[![Terminal output of coldstart.py. First comes the SSD read speed on a fresh 2 GiB file. Five cold-start trials follow, with a time for each phase: import, read and build, copy to the GPU, first pass, second pass. The last table gives the time to move the weights of four models from the SSD and over a network.](/img/serving/coldstart-run.png)](/img/serving/coldstart-run.png)

A model file read a second time comes from memory, not from disk. So the SSD speed was measured separately, on a fresh 2 GiB file with the cache of the operating system turned off. Other work ran at the time, which makes the import and build phases longer. The first forward pass took 0.24 s, and the second 28 ms.

[![Terminal output of autoscale.py. For each policy it lists the replicas, when they became ready, TTFT p50 and p99 after the jump, and replica-seconds. The policies are no scaling, load-based scaling with 180, 60 and 20 second cold starts, and busy-based scaling. Under steady traffic, load-based scaling ends with 3 replicas and busy-based scaling with 8.](/img/serving/autoscale-run.png)](/img/serving/autoscale-run.png)

[![vLLM documentation, metrics table. The gauge vllm:kv_cache_usage_perc is the KV-cache usage, where 1 means 100 percent. Running stats on LoRA requests are in vllm:lora_requests_info. The gauges vllm:num_requests_running and vllm:num_requests_waiting count the requests in execution batches and the requests that wait.](/img/serving/doc-vllm-gauges.png)](/img/serving/doc-vllm-gauges.png)

Scaling down is not simulated. A replica that leaves takes its prefix cache with it.

</details>

## Summary

| Question | Answer | Where the number comes from |
|---|---|---|
| What is "fast"? | TTFT, ITL, TPOT and E2E, each as p50 and p99, against a promise (the SLO) | Definitions; metric names from the source code |
| Why does latency explode? | The time in the system grows as $$1/(1-\rho)$$: 10 times the job at 90% utilisation | M/M/1 formula, checked by simulation |
| What limits a batching engine? | First the streams slow down, then the batch is full and the queue grows | Simulated: 4 requests/s with 99% on time, 8.4 at most |
| How many H100s for an 8B model? | At 100 requests/s: 6 in BF16, 3 in FP8, planned at 70% of the limit and with one spare | Published specs and a roofline simulation, a best case |
| Why is output more expensive? | A generated token cost 5.2 times a prompt token | Roofline simulation; the price per hour is an assumption |
| What breaks? | Retries without cancelling, a small KV cache, long prompts, noisy neighbours | Simulated; each has a metric and an alert |
| How do you test it? | Open loop, realistic lengths, percentiles and goodput | A closed loop hid a 6-second stall, simulated |
| Is quantization free? | 8-bit weights nearly (+0.03 to +0.12 perplexity); 4 bits need groups and care | Measured on Qwen2.5-0.5B |
| How should a router choose? | The warm replica while loads are balanced, the least busy one when not | Simulated with SGLang's rule |
| Can one model serve many fine-tunes? | Yes, 80 MiB per rank-16 adapter for an 8B model | Arithmetic, and a measured batch of 32 adapters |
| What should an autoscaler watch? | Queue, requests in progress and KV use, not GPU busy | Simulated; the cold start sets the reaction time |

## Try it yourself

All the code is in [`code/serving/`](https://github.com/ishwar6/ishwar-books/tree/main/code/serving) of this site's repository. The simulations need only Python's standard library. The measurements need PyTorch and a GPU.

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

`measure.py` writes the cost model of the simulations, so run it first to see your own hardware. To compare with a real engine, start vLLM or SGLang and run `vllm bench serve` at rising request rates. You should see the same shapes with your own numbers.

<details>
<summary>Research notes: what the simulator leaves out</summary>

- **Costs.** The M5 Pro model is a four-term fit. A step with prefill and decode together is assumed to cost the sum of its parts, which were measured separately. The H100 model is a pure roofline, so it overstates capacity.
- **Memory.** One pool of KV tokens per engine, without block rounding. The prefix cache in `route_fallback.py` is a separate pool. Real engines share one pool between running requests and cached prefixes.
- **Scheduling.** First come, first served, with a token budget and newest-first preemption, as in vLLM's default. No priorities and no speculative decoding.
- **Clients.** Requests have exact lengths, and cancelling is instant.
- **What would change the conclusions:** none of this creates the cliffs. They come from queueing and from limited memory. The rates at which they happen belong to this machine, this model and this traffic.

</details>

## Next: beyond one GPU

Everything here assumed that one model fits on one GPU, and that each GPU does both prefill and decode. A 70B model in BF16 needs 141 GB for its weights, more than one H100 holds. And DistServe's figure showed what each phase loses when they share a GPU. [Part 7](llm-inference-7-beyond-one-gpu.md) covers both: how to cut a model across GPUs, and when to split reading from writing.

## References

**Papers**

1. Y. Zhong et al. [*DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*](https://arxiv.org/abs/2401.09670). OSDI 2024.
2. A. Agrawal et al. [*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*](https://arxiv.org/abs/2403.02310). OSDI 2024.
3. E. Frantar et al. [*GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*](https://arxiv.org/abs/2210.17323). ICLR 2023.
4. J. Lin et al. [*AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*](https://arxiv.org/abs/2306.00978). MLSys 2024.
5. G. Xiao et al. [*SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*](https://arxiv.org/abs/2211.10438). ICML 2023.
6. P. Micikevicius et al. [*FP8 Formats for Deep Learning*](https://arxiv.org/abs/2209.05433). 2022.
7. E. Hu et al. [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685). ICLR 2022.
8. Y. Sheng et al. [*S-LoRA: Serving Thousands of Concurrent LoRA Adapters*](https://arxiv.org/abs/2311.03285). MLSys 2024.
9. L. Chen et al. [*Punica: Multi-Tenant LoRA Serving*](https://arxiv.org/abs/2310.18547). MLSys 2024.
10. J. D. C. Little. *A Proof for the Queuing Formula: L = λW*. Operations Research 9(3), 1961.
11. N. Bronson et al. [*Metastable Failures in Distributed Systems*](https://sigops.org/s/conferences/hotos/2021/papers/hotos21-s11-bronson.pdf). HotOS 2021.

**Documentation and source**

12. vLLM. [Metrics](https://docs.vllm.ai/en/latest/usage/metrics/), [Metrics design](https://docs.vllm.ai/en/latest/design/metrics/), [`vllm bench serve`](https://docs.vllm.ai/en/latest/cli/bench/serve/), [LoRA adapters](https://docs.vllm.ai/en/latest/features/lora/), [Quantization](https://docs.vllm.ai/en/latest/features/quantization/), [Quantized KV cache](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/), [Optimization and tuning](https://docs.vllm.ai/en/latest/configuration/optimization/).
13. vLLM source at [`187a0eb`](https://github.com/vllm-project/vllm/tree/187a0eb98aa42341d703f83421d693fa7585581b): [metric definitions](https://github.com/vllm-project/vllm/blob/187a0eb98aa42341d703f83421d693fa7585581b/vllm/v1/metrics/loggers.py), [cache config](https://github.com/vllm-project/vllm/blob/187a0eb98aa42341d703f83421d693fa7585581b/vllm/config/cache.py), [LoRA config](https://github.com/vllm-project/vllm/blob/187a0eb98aa42341d703f83421d693fa7585581b/vllm/config/lora.py), [engine defaults](https://github.com/vllm-project/vllm/blob/187a0eb98aa42341d703f83421d693fa7585581b/vllm/engine/arg_utils.py), [benchmark options](https://github.com/vllm-project/vllm/blob/187a0eb98aa42341d703f83421d693fa7585581b/vllm/benchmarks/serve.py).
14. SGLang. [Production metrics](https://docs.sglang.io/docs/references/production_metrics), [SGLang Model Gateway](https://docs.sglang.io/docs/advanced_features/sgl_model_gateway), [sgl-router](https://docs.sglang.io/docs/advanced_features/dp_dpa_router_guide). Source at [`f9cee8d`](https://github.com/sgl-project/sglang/tree/f9cee8d2b2d96a626db1968ba81e4d72bb31794a): [metrics collector](https://github.com/sgl-project/sglang/blob/f9cee8d2b2d96a626db1968ba81e4d72bb31794a/python/sglang/srt/observability/metrics_collector.py), [cache-aware policy](https://github.com/sgl-project/sglang/blob/f9cee8d2b2d96a626db1968ba81e4d72bb31794a/sgl-model-gateway/src/policies/cache_aware.rs).
15. vLLM Production Stack, [repository](https://github.com/vllm-project/production-stack) (router options in `src/vllm_router/parsers/parser.py`). llm-d, [architecture](https://llm-d.ai/docs/architecture).
16. G. Tene. [wrk2](https://github.com/giltene/wrk2), a constant-throughput load generator, and its notes on coordinated omission.
17. NVIDIA. [H100 Tensor Core GPU](https://www.nvidia.com/en-us/data-center/h100/) (80 GB, 3.35 TB/s, 989 dense BF16 TFLOP/s). Meta. [Llama 3.1 8B model card](https://huggingface.co/meta-llama/Llama-3.1-8B) (configuration: 32 layers, hidden size 4,096, 8 KV heads).
18. Dataset: S. Merity et al. [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) (test split, raw).
