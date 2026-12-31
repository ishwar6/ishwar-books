---
title: "vLLM on a Free GPU: Run It, Load It, Break It"
description: "A real vLLM server on a free Colab T4, measured like a production service: KV cache, batching, the latency knee, prefix caching, preemption, failures."
date: 2026-11-10
tags: [inference, vllm, serving, colab, llm]
series: "LLM Inference from the Ground Up"
series_part: 8
motif: code
accent: "#8bd17c"
---

How many people can use one GPU before the answers become painfully slow?

I borrowed a free **T4** from Google Colab, a card from 2018. On it I ran a language model with vLLM, a program that serves many users from one copy of a model. With one user, it wrote **{{R:n0(B('conc_1','output_throughput'))}} tokens per second**. With 8 users, it wrote **{{R:n0(B('conc_8','output_throughput'))}}** in total.

How did the same GPU do {{R:about(B('conc_8','output_throughput')/B('conc_1','output_throughput')).replace('about ','')}} as much? It wrote for several people in the same step. This is called **batching**, and it has a price. With 128 users, the server wrote **{{R:n0(B('conc_128','output_throughput'))}}** tokens per second, but a typical user got only about {{R:n0(1000/B('conc_128','median_tpot_ms'))}}.

This page finds where that slowdown begins, and how many requests this server can take while its users are still happy.

{{SK:s8_map|The path of this page. The first four stops are the main idea: add users to one server until it is too slow for all of them. The other stops look at one part of the server each.}}

> [!TIP] The whole idea in one minute
> Writing for more users in the same step is almost free at first. Then each step gets longer, and every stream slows down. So a server has two capacities: how much it can write, and how much it can write **while every user still finds it fast**. The second is smaller, and it is the one to plan with. Everything here comes from one notebook that you can run yourself, for free, in about an hour.

[![Open the notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ishwar6/ishwar-books/blob/main/public/notebooks/vllm-on-colab.ipynb)

You can also [download the notebook](/notebooks/vllm-on-colab.ipynb).

Every measured number comes from one full run of that notebook, on 10 November 2026. The run served {{R:R['model']}} in float16 on a Colab **{{R:R['gpu']['name']}}**, with vLLM {{R:R['vllm_version']}}. Newer versions use some other flags and defaults, and the page says where. Colab does not promise a free GPU, or which one you get. On another T4, expect somewhat different numbers and curves of a similar shape.

{{SK:s8_path|In short: one Colab machine holds both sides. The notebook plays the users, the vLLM server does the work on the T4, and the answer comes back one token at a time.}}

## Start the server, and read its log

One command starts the server:

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --dtype half --max-model-len 4096 --gpu-memory-utilization 0.85 \
  --api-key colab-demo-key --port 8000
```

The model has {{R:R['kv_math']['layers']}} layers and 1.5 billion weights, about 3 GB. It is small enough to leave most of the T4 free, and it needs no Hugging Face login.

Four settings on that line matter in production:

- `--max-model-len 4096` caps one request at 4,096 tokens, prompt and answer together.
- `--gpu-memory-utilization 0.85` lets vLLM take 85% of the GPU's memory. The default in this version is 0.92. From version 0.34.0 on, vLLM measures the free memory itself, and its [release notes](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) advise leaving this out in most cases.
- `--dtype half` selects float16. Most new models are trained in bfloat16, which the T4 does not have.
- `--api-key` makes every request to `/v1` carry a key. Without it, anyone who can reach the port can use your GPU.

The notebook runs the command in the background, writes its log to a file, and waits until `GET /health` answers. Load balancers use the same URL to find dead servers.

Most of the startup log is noise. These lines are not:

```text
{{R:loglines()}}
```

**The attention backend** is `{{R:S('default','attention_backend')}}`. vLLM goes down a fixed list of attention kernels and takes the first one that works on the GPU. On this old card that is a fallback. [What the T4 cannot do](#what-the-t4-cannot-do) says what it costs.

**The weights** took **{{R:R['starts'][0]['weights_gib_and_load_s'][0]}} GiB**.

**The KV cache** got **{{R:R['starts'][0]['kv_cache_memory_gib']}} GiB**. The model saves some of its work on earlier tokens, their keys and values, and reuses it for every next token. Those saved numbers are the KV cache. This one holds **{{R:n0(S('default','kv_cache_tokens'))}} tokens**, which is the server's whole budget for conversations. [Later](#check-the-kv-cache-by-hand) we check that number by hand.

## One user: a fast stream, and a wasteful one

The server speaks the **OpenAI API**. A program written for OpenAI's service needs three changes: the base URL, the key and the model name. Test the options you use, because vLLM does not support all of them.

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="colab-demo-key")
r = client.chat.completions.create(
    model="Qwen/Qwen2.5-1.5B-Instruct", temperature=0, max_tokens=120,
    messages=[{"role": "user", "content": "Explain in three sentences why an LLM server batches requests."}])
print(r.choices[0].message.content)
```

The model answered:

> {{R:R.get('first_answer','(see the notebook output)')}}

It gave four sentences, not three, and it mixes up batching on one GPU with sharing work between servers. But the server answers. Now we measure it.

A person who waits for an answer notices two delays. The first is the wait until the answer begins. The request may wait for its turn, and then the model reads the prompt, which is called **prefill**. The whole wait is the **time to first token**, or **TTFT**.

Then the model writes the rest, one step for each token. This is called **decode**. The average gap between tokens is the **time per output token**, or **TPOT** ([Part 1](llm-inference-1-prefill-and-decode.md#two-phases-reading-and-writing) explains both phases). Say the first token arrives at 0.1 s and the fifth at 0.5 s. Five tokens have four gaps, so the TPOT is 0.4 ÷ 4 = 0.1 s:

$$
\text{TPOT} = \frac{t_{\text{last}} - t_{\text{first}}}{n - 1}
$$

Here $$t_{\text{first}}$$ and $$t_{\text{last}}$$ are the times when the first and the last token arrive, and $$n$$ is the number of output tokens. The notebook turns on `stream=True` to see each token arrive. This separate test has a prompt of {{R:R['single_user_stream'][0]['prompt_tokens']}} tokens and an answer of {{R:R['single_user_stream'][0]['output_tokens']}}. Three runs gave:

| Run | TTFT | TPOT | Tokens/s |
|---|---|---|---|
{{R:single_rows()}}

So one user waits about {{R:n0(sum(x_['ttft_ms'] for x_ in R['single_user_stream'])/3)}} ms and then gets about **{{R:n0(sum(x_['tokens_per_s'] for x_ in R['single_user_stream'])/3)}} tokens per second**, far faster than anyone reads.

Why not faster still? To write one token, a decode step uses all of the model's weights, about {{R:n1(CKPT_GB())}} GB. The T4 can read at most 320 GB per second from its memory. So one trip through the weights takes about:

$$
t_{\text{read}} = \frac{\text{weight bytes}}{\text{bandwidth}} = \frac{{{R:n1(CKPT_GB())}} \text{ GB}}{320 \text{ GB/s}} \approx {{R:n1(CKPT_GB()/320*1000)}} \text{ ms}
$$

The measured TPOT was **{{R:n1(sum(x_['tpot_ms'] for x_ in R['single_user_stream'])/3)}} ms**, which is not far above that. So reading memory is probably a large part of each step. This is an estimate from the size of the weights and the best possible bandwidth. Only a GPU profiler could show the real share.

All that reading, for a single token. The same trip could serve more users.

## More users: the free lunch, and its bill

Now we send requests of the same shape: 512 random prompt tokens, different each time, and exactly 128 output tokens. We keep a fixed number of them **in flight**: 1, then 2, 4, 8 and so on up to 128. As soon as one finishes, the next one starts. This is a [closed loop](llm-inference-6-serving-in-production.md): a slow server gets fewer requests. The tool is `vllm bench serve`, the load generator that ships with vLLM:

```bash
export OPENAI_API_KEY=colab-demo-key   # the key we gave the server
vllm bench serve --backend openai --base-url http://localhost:8000 --model Qwen/Qwen2.5-1.5B-Instruct \
  --dataset-name random --random-input-len 512 --random-output-len 128 --ignore-eos \
  --max-concurrency 64 --num-prompts 256 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 --save-result
```

`--ignore-eos` makes every answer exactly 128 tokens long, so the work for each request is the same in every run. In the tables, half of the requests beat the **p50**, and 99 in 100 beat the **p99** ([Part 6](llm-inference-6-serving-in-production.md#what-fast-means)).

{{FIG:batching|Follow the curves from 1 to 8 users. The server writes five times as much, and the gap between tokens grows by only {{R:n0(B('conc_8','median_tpot_ms')-B('conc_1','median_tpot_ms'))}} ms. Now follow them from 64 to 128. The server gains just {{R:n0(B('conc_128','output_throughput')-B('conc_64','output_throughput'))}} tokens per second, and the gap almost doubles.}}

| In flight | Server | Stream | Wait |
|---|---|---|---|
{{R:conc_short()}}

Server and stream are in tokens per second. The stream is the p50, and the wait is the TTFT p99. The first row says {{R:n0(B('conc_1','output_throughput'))}} for the server and {{R:n0(1000/B('conc_1','median_tpot_ms'))}} for its only user. The server's number counts all the time, so it includes the waits for first tokens. The user's number is 1,000 ÷ TPOT, the speed once the stream runs.

<details>
<summary>The full table, with the times per token</summary>

| In flight | Server output, tok/s | Speed-up vs 1 | Per-user TPOT, p50 | Per-user tok/s | TTFT p50 | TTFT p99 |
|---|---|---|---|---|---|---|
{{R:conc_rows()}}

</details>

**From 1 to 8 is the free lunch.** The server's output grew {{R:about(B('conc_8','output_throughput')/B('conc_1','output_throughput'))}}. Each user's time per token grew only from {{R:n1(B('conc_1','median_tpot_ms'))}} to {{R:n1(B('conc_8','median_tpot_ms'))}} ms. A decode step reads all the weights once, whether it writes one token or eight. With [continuous batching](llm-inference-3-vllm.md#continuous-batching), the next request takes a freed place at the next step, so the batch stays full.

**From 8 to 128 is the bill.** Throughput grew only {{R:about(B('conc_128','output_throughput')/B('conc_8','output_throughput'))}}. Each user's time per token grew from {{R:n1(B('conc_8','median_tpot_ms'))}} to {{R:n1(B('conc_128','median_tpot_ms'))}} ms. That is slower than many people read. The TTFT p99 grew from {{R:ms(B('conc_8','p99_ttft_ms'))}} to {{R:ms(B('conc_128','p99_ttft_ms'))}}.

{{SK:s8_lunch|In short: from 1 to 8 users, the server writes much more and each stream stays fast. From 8 to 128, the server gains little and each stream becomes slow.}}

Two things end the lunch. The arithmetic and the KV cache reads grow with the batch, until they and not the weights set the step time. And every new request brings 512 prompt tokens into the same steps as everyone else's decodes. [Chunked prefill](llm-inference-3-vllm.md#chunked-prefill) spreads that work over more steps, but the work remains.

### Where the totals come from

A request takes one of the places in flight from the moment it is sent to its last token. So it holds the place for the first wait, and then for one gap after another:

$$
t_{\text{request}} = \text{TTFT} + (n - 1) \times \text{TPOT}
$$

Here $$n$$ is the number of output tokens. The first token ends the TTFT, and the other $$n - 1$$ follow one TPOT apart. In a closed loop, all $$N$$ places are taken until the last few requests, so $$N$$ is also close to the average number in flight. Each place finishes one request of $$n$$ tokens in every $$t_{\text{request}}$$, so the whole server writes about:

$$
\text{output per second} \approx \frac{N \times n}{\text{TTFT} + (n - 1) \times \text{TPOT}}
$$

More places give more output, and a longer wait or a longer step takes it away again. Take 2 places, answers of 11 tokens, a TTFT of 1 second and a TPOT of 0.1 second. Each request takes 2 seconds. So the server writes 2 × 11 ÷ 2 = 11 tokens per second.

The formula needs average times, and the table shows medians. Here are the averages of two runs, with $$n = 128$$:

- **8 in flight:** {{R:n0(B('conc_8','mean_ttft_ms'))}} + 127 × {{R:n1(B('conc_8','mean_tpot_ms'))}} ms is {{R:n2(treq('conc_8'))}} s for each request. That gives {{R:n0(8*128/treq('conc_8'))}} tokens per second, and the tool measured {{R:n0(B('conc_8','output_throughput'))}}.
- **128 in flight:** {{R:n0(B('conc_128','mean_ttft_ms'))}} + 127 × {{R:n1(B('conc_128','mean_tpot_ms'))}} ms is {{R:n1(treq('conc_128'))}} s. That gives {{R:n0(128*128/treq('conc_128'))}}, and the tool measured {{R:n0(B('conc_128','output_throughput'))}}. The places empty at the end of the run, so the average in flight was {{R:n1(B('conc_128','request_throughput')*treq('conc_128'))}}, not 128. That explains the gap.

Sixteen times more places, but each request holds its place {{R:n1(treq('conc_128')/treq('conc_8'))}} times longer. That is why the curve goes flat.

> [!TIP] In production
> Choose the place to run from your targets, not from the biggest throughput number. The right concurrency is the highest one that still meets them. {{R:per_user_claim()}} At 8 in flight, the TTFT p99 was {{R:n0(B('conc_8','p99_ttft_ms'))}} ms, just over the line.
>
> That row has only {{R:B('conc_8','completed')}} requests, so its p99 is close to its slowest one. Repeat a close call like this with many more requests.

## Past capacity: every stream slows down

So far, a new request came only when an old one had finished. Real users do not wait for each other. New people arrive while the server is still busy with the last ones.

So this test fixes the number of requests **sent each second**, at random moments, however slow the server gets. This is an **open loop**. [Part 6](llm-inference-6-serving-in-production.md) shows why a closed loop can hide a slow server. The best rate of the last section, **{{R:n2(R['capacity_req_s'])}} requests per second**, is our 100% load. The notebook sends about a minute of traffic at each of six loads, from 25% to 120%.

Which answers are fast enough? Each request gets two limits, together called an **SLO**:

- The first token must arrive within 1 second.
- After that, the TPOT must be 100 ms or less, so at least ten tokens per second.

We count an answer only if it meets both. At 90% load, {{R:on_time(0.9)[0]}} of {{R:on_time(0.9)[1]}} did, in a run of {{R:n1(R['bench']['rate_0.9']['duration'])}} seconds. That is {{R:on_time(0.9)[0]}} ÷ {{R:n1(R['bench']['rate_0.9']['duration'])}} = {{R:n2(R['bench']['rate_0.9']['request_goodput'])}} good answers per second. This rate is the [goodput](llm-inference-6-serving-in-production.md#what-fast-means):

$$
\text{goodput} = \frac{\text{requests with TTFT} \le 1\text{ s and TPOT} \le 100\text{ ms}}{\text{length of the run}}
$$

A request that misses either limit counts as zero, however much work it cost. The limits say nothing about the whole answer. With 128 tokens it can meet both and still take 1 + 127 × 0.1 = 13.7 seconds. A product that needs whole answers should limit that too.

To repeat the 90% test, take the benchmark command above and change its load settings. The limits are in milliseconds:

```bash
  # in place of --max-concurrency 64 --num-prompts 256
  --request-rate {{R:n1(R['bench']['rate_0.9']['request_rate'])}} --num-prompts {{R:on_time(0.9)[1]}} --goodput ttft:1000 tpot:100 --save-detailed
```

{{FIG:goodput|Look at the gap between the requests served and the requests served fast enough. Up to 75% load there is none. At 90% it opens, and at 120% all the work is wasted.}}

| Load | Sent/s | On time | Good/s |
|---|---|---|---|
{{R:rate_short()}}

The last column is the goodput. At 75%, every request was on time. At 90%, only {{R:n0(100*on_time(0.9)[0]/on_time(0.9)[1])}}% were. At 120%, the server still finished {{R:n2(R['bench']['rate_1.2']['request_throughput'])}} requests per second, and **not one of them was fast enough**. The one miss at 50% was a request that failed outright. The saved files do not say why.

<details>
<summary>The full table, with both waits at each load</summary>

| Offered load | Arrival rate, req/s | Served, req/s | Goodput, req/s | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|---|---|
{{R:rate_rows()}}

</details>

So the useful capacity of this server is not {{R:n2(R['capacity_req_s'])}} requests per second. The highest load that worked was 75%, or {{R:n2(R['bench']['rate_0.75']['request_rate'])}} per second. We ran each load once, so repeat the tests between 75% and 90% before you choose a production limit. (The goodput at 75% reads only {{R:n2(R['bench']['rate_0.75']['request_goodput'])}} because the clock also runs while the last answers finish.)

An average can hide a stall. At 75% load every TPOT was good, but 1 gap in 100 was longer than {{R:n0(B('rate_0.75','p99_itl_ms'))}} ms. If a smooth stream matters, measure the single gaps too.

### The streams break before the first token does

{{FIG:limits|The median of each measurement, compared with its own limit. Above 1 is too slow. The time per token crosses first, near full load. The first wait crosses only past it.}}

At 100% load, a typical answer still began in half a second. But each later token took {{R:n0(R['bench']['rate_1.0']['median_tpot_ms'])}} ms, well above our limit of 100. At 120%, even the first token was late. The slowest 1% of both measurements was already over its limit at 90%.

That may look odd. If too many people come, should they not wait in a queue?

### The backlog hides inside the batch

Think of a restaurant that seats everyone who walks in. There is no queue at the door, so from the street it looks fine. But the kitchen now cooks for every table at once, and every plate comes late.

vLLM does the same. It lets new requests into the batch as long as they fit. During the 120% run, the notebook read the server's own `/metrics` page every half second. Here is that run beside the one at 75%.

{{SCENE:server|The same server at two loads, played 8 times faster. At 75% the batch stays small. At 120% it grows until all 256 places are taken, while the queue stays short and the cache less than half full.}}

At 75% load, the log never showed more than {{R:max(LOAD['75']['running'])}} requests in the batch. At 120%, the batch grew for about 45 seconds and then stopped at **{{R:n0(max(p['running'] for p in R['overload_timeline']))}}**. That stop is not the KV cache, which never passed {{R:pct(max(p['kv_usage'] for p in R['overload_timeline']))}}. It is a setting, `--max-num-seqs`, the most requests vLLM runs in one batch. The default for a GPU of this size is 256.

{{FIG:timeline|The run at 120% load. The batch climbs for 45 seconds. A few requests wait on the way up, and the queue is longest when the batch is full. The first {{R:n0(next(p['t'] for p in R['overload_timeline'] if p['running']>0))}} seconds are the load tool starting up.}}

The queue did not need a full batch. Between {{R:n0(early_queue()[0])}} and {{R:n0(early_queue()[1])}} seconds on this chart, up to {{R:n0(early_queue()[4])}} requests waited while only {{R:n0(early_queue()[2])}} to {{R:n0(early_queue()[3])}} ran. A likely reason is a second limit, the tokens in one step: `--max-num-batched-tokens`, here 2,048 by default. Running streams take one token each, and prompts share the rest. With 200 streams, that leaves 1,848 tokens, or three and a half of our prompts. We did not test this reason separately.

Why does the batch grow so much, when only 20% too many requests arrive? Count the people in a shop. If 2 walk in every minute and each stays 5 minutes, there are 10 inside. This is **Little's law** ([Part 6](llm-inference-6-serving-in-production.md)). For a run that starts and ends empty, it is exact:

$$
\bar{L} = \frac{\sum_{i=1}^{M} t_i}{T} = \frac{M}{T} \times \bar{t} = \lambda \times \bar{t}
$$

$$\bar{L}$$ is the average number of requests in the server, waiting or running. $$M$$ requests finish in a run of $$T$$ seconds, and request $$i$$ stays $$t_i$$ seconds. So $$\lambda = M/T$$ is the rate served, and $$\bar{t}$$ is the average stay:

- **At 75% load:** {{R:B('rate_0.75','completed')}} ÷ {{R:n1(B('rate_0.75','duration'))}} s × {{R:n1(treq('rate_0.75'))}} s is about {{R:n0(B('rate_0.75','request_throughput')*treq('rate_0.75'))}} requests.
- **At 120% load:** {{R:B('rate_1.2','completed')}} ÷ {{R:n1(B('rate_1.2','duration'))}} s × {{R:n1(treq('rate_1.2'))}} s is about {{R:n0(B('rate_1.2','request_throughput')*treq('rate_1.2'))}}. The server's own readings average {{R:n0(gauge_mean())}}, and their peak is {{R:n0(inside_peak()['running']+inside_peak()['waiting'])}}: {{R:n0(inside_peak()['running'])}} running and {{R:n0(inside_peak()['waiting'])}} waiting.

The rate served went up only {{R:n1(B('rate_1.2','request_throughput')/B('rate_0.75','request_throughput'))}} times, but each request stayed {{R:n1(treq('rate_1.2')/treq('rate_0.75'))}} times longer. The two feed each other. A larger batch makes each step longer, so requests stay longer, so the batch grows again.

One number may surprise you. Here an average of {{R:n0(B('rate_0.75','request_throughput')*treq('rate_0.75'))}} requests was fine, but the closed loop just missed the first-token limit with 8. In a closed loop, requests can start together and wait for each other's prompts. When arrivals are spread out, most of the others are probably writing already. The pattern of arrivals matters, not only the number.

> [!WARNING] On vLLM, overload shows up as slow streams first
> A short queue does not mean the server is fine. Watch three things together: `vllm:num_requests_running` against your `--max-num-seqs`, the time per token (`vllm:request_time_per_output_token_seconds`), and `vllm:num_requests_waiting`. Alert on TPOT p99 and TTFT p99, not on GPU use.

### Where to run this server

Keep each server below the load where goodput falls, and add replicas before you reach it, not after.

Some products would rather make users wait for the first token than give everyone a slow stream. For them, lower `--max-num-seqs`. That puts the queue back at the door. Then also limit how many may be inside. In this version, `--max-num-queued-reqs` caps the running and waiting requests together, and the server answers the rest with a 503. [Part 6](llm-inference-6-serving-in-production.md#queueing-maths-why-latency-explodes-near-full-load) explains the queueing maths behind the sharp rise.

**That is the main idea.** The sections below take one part of the server each: its memory, its cache, its failures, and what you need to run it for real.

## Check the KV cache by hand

The log said that the KV cache has {{R:R['starts'][0]['kv_cache_memory_gib']}} GiB and holds {{R:n0(S('default','kv_cache_tokens'))}} tokens. Both numbers can be checked.

First the memory. vLLM sees {{R:MEM['total']}} GiB on this card, and its budget is 85% of that. Take away what is loaded and the scratch space of the largest step. The rest is the cache:

$$
\underbrace{{{R:MEM['budget']}} }_{\text{budget}} - \underbrace{{{R:MEM['consumed']}} }_{\text{weights and libraries}} - \underbrace{{{R:MEM['peak']}} }_{\text{scratch space}} = {{R:n2(MEM['budget']-MEM['consumed']-MEM['peak'])}} \text{ GiB}
$$

The small difference from the log is rounding. The scratch space already includes an estimate for the CUDA graphs, which in the end took {{R:MEM['graphs']}} GiB.

{{SK:s8_memory|In short: the weights and the working memory take their share first. Everything left inside the budget becomes the KV cache.}}

Now the tokens. The cache keeps one key and one value for every token, in every layer, and [Part 2](llm-inference-2-kv-cache.md#what-exactly-is-stored) gives the size formula:

$$
\text{bytes per token} = 2 \times L \times H_{kv} \times d_{\text{head}} \times b
$$

The 2 counts one key and one value. $$L$$ is the number of layers, $$H_{kv}$$ the key/value heads in each layer, and $$d_{\text{head}}$$ the length of one head's vector. $$b$$ is the bytes per number, 2 for float16. The model's `config.json` gives {{R:R['kv_math']['layers']}} layers and {{R:R['kv_math']['kv_heads']}} key/value heads. It does not list the length of a head, but it gives a vector of 1,536 numbers shared by {{R:R['kv_math']['heads']}} query heads:

$$
d_{\text{head}} = \frac{1536}{{{R:R['kv_math']['heads']}} } = {{R:R['kv_math']['head_dim']}}
$$

Put the numbers in:

$$
2 \times {{R:R['kv_math']['layers']}} \times {{R:R['kv_math']['kv_heads']}} \times {{R:R['kv_math']['head_dim']}} \times 2 = {{R:tex(n0(R['kv_math']['bytes_per_token']))}} \text{ bytes} = {{R:tex(n0(R['kv_math']['bytes_per_token']/1024))}} \text{ KiB per token}
$$

{{SK:s8_bytes|In short: each token leaves a small note in each of the 28 layers. The cache has room for 490 of our requests, but the scheduler runs only 256 at once. With requests of 4,096 tokens, the cache would be the first limit.}}

Divide the cache memory by that:

$$
\frac{{{R:R['kv_math']['kv_cache_memory_gib']}} \text{ GiB} \times 2^{30}}{{{R:tex(n0(R['kv_math']['bytes_per_token']))}} \text{ bytes}} \approx {{R:tex(n0(kv_pred()))}} \text{ tokens}
$$

The log said {{R:n0(R['kv_math']['log_tokens'])}}. The gap of {{R:n0(abs(kv_pred()-R['kv_math']['log_tokens']))}} tokens is rounding, because the log prints the memory with only two decimals.

The cache is divided into [blocks](llm-inference-3-vllm.md#the-same-idea-for-the-kv-cache). This run used vLLM {{R:R['vllm_version']}}, where a block holds 16 tokens. Since version 0.34.0, the default is [64 tokens](https://github.com/vllm-project/vllm/releases/tag/v0.34.0), so a newer install will print different block counts. `--block-size 16` gives the old size.

This model has {{R:R['kv_math']['heads']}} query heads and only {{R:R['kv_math']['kv_heads']}} key/value heads, a design called [grouped-query attention](llm-inference-2-kv-cache.md). So its cache is {{R:R['kv_math']['heads']//R['kv_math']['kv_heads']}} times smaller than with one KV head for each query head.

### Is there room for your traffic?

Add up the tokens of the requests you expect at once, each at its longest. Memory comes in whole blocks, so round each request up first:

$$
\text{memory needed} = c \times B \times \sum_{i=1}^{N} \left\lceil \frac{p_i + o_i}{B} \right\rceil
$$

$$c$$ is the bytes per token from above, and $$B$$ is the block size, 16 tokens in this run. $$N$$ is the number of requests at once. Request $$i$$ has $$p_i$$ prompt tokens and $$o_i$$ output tokens, and $$\lceil\ \rceil$$ means "round up". A request of 100 tokens needs 7 blocks, so it takes 112 places. If all requests have the same length, the sum is just $$N$$ times one request.

Ours have 512 + 128 = 640 tokens, exactly 40 blocks. So the cache has room for {{R:n0(R['kv_math']['log_tokens'])}} ÷ 640, or **{{R:n0(R['kv_math']['log_tokens']//640)}}** whole requests. At the full 4,096 tokens it would be {{R:n0(R['kv_math']['log_tokens']//4096)}}. But `--max-num-seqs` allows only 256 at once. Those need at most {{R:n0(max(p['running'] for p in R['overload_timeline'])*640)}} tokens, about half of the cache, and the gauge showed {{R:pct(max(p['kv_usage'] for p in R['overload_timeline']))}}. So with these lengths, the KV cache is not the first limit.

> [!TIP] In production
> Do this sum before you choose a GPU, with the longest prompts and answers you allow. If the answer is close to the log's KV cache size, expect [preemption](#a-kv-cache-too-small) at busy times.

## Prefix caching: pay for the shared prompt once

Many products send the same long start with every request: a system prompt, tool definitions, a document. With [prefix caching](llm-inference-3-vllm.md#prefix-caching-reuse-across-time), the server keeps the KV blocks of that start, and later requests compute only what is new. [Part 5](llm-inference-5-sglang-vs-vllm.md) compares how vLLM and SGLang find them.

In our test, every request starts with the same 2,048 random tokens and adds 128 of its own. It asks for 64 output tokens, with 8 requests in flight. We run it on a normal server, where prefix caching is on by default. Then we restart with `--no-enable-prefix-caching` and run it again.

{{SK:s8_prefix|In short: without the cache, every request reads all 2,176 tokens. With it, only the first one does. The later ones read their own 128. The times are the median wait for the first token.}}

The saving is also in memory. All eight requests can point to the same blocks:

{{SCENE:prefix|Eight requests above, the GPU memory below. Without the cache, each one stores its own copy of the shared start. With it, the first request stores the start and the others point to it. If the first token differs, nothing after it can be shared.}}

| Prefix caching | Cache hit rate | TTFT p50 | TTFT p99 | TPOT p50 | Requests per second |
|---|---|---|---|---|---|
| off | (off) | {{R:ms(B('prefix_off','median_ttft_ms'))}} | {{R:ms(B('prefix_off','p99_ttft_ms'))}} | {{R:n1(B('prefix_off','median_tpot_ms'))}} ms | {{R:n2(B('prefix_off','request_throughput'))}} |
| on | {{R:pct(B('prefix_on','prefix_cache_hit_rate'))}} | {{R:ms(B('prefix_on','median_ttft_ms'))}} | {{R:ms(B('prefix_on','p99_ttft_ms'))}} | {{R:n1(B('prefix_on','median_tpot_ms'))}} ms | {{R:n2(B('prefix_on','request_throughput'))}} |

The median first token came **{{R:about(B('prefix_off','median_ttft_ms')/B('prefix_on','median_ttft_ms'))}}** sooner. The server finished {{R:about(B('prefix_on','request_throughput')/B('prefix_off','request_throughput'))}} as many requests per second. Even the streams got faster, from {{R:n0(B('prefix_off','median_tpot_ms'))}} to {{R:n0(B('prefix_on','median_tpot_ms'))}} ms per token, because fewer long prefills crowded into the decode steps.

The best hit rate you can hope for follows from the lengths. Take $$S$$ shared tokens and then $$U$$ of the request's own. Only whole blocks of $$B$$ tokens can be reused, so round the shared part down ($$\lfloor\ \rfloor$$):

$$
\text{hit rate} \le \frac{B \lfloor S / B \rfloor}{S + U} = \frac{16 \times 128}{2048 + 128} = {{R:pct(2048/2176).replace("%","")}}\%
$$

Here 2,048 is exactly 128 blocks, so nothing is lost. With 2,050 shared tokens, the last 2 would be computed every time. The first of our {{R:B('prefix_on','completed')}} requests also finds an empty cache. That leaves 159 × 2,048 ÷ (160 × 2,176) = {{R:pct(159*2048/(160*2176))}}, exactly what the server's counters gave.

> [!TIP] In production: when prefix caching pays
> It pays when the shared start is long next to the part that changes. Put the parts that never change first, and the parts that do change last, such as the user's question or the date.
>
> With many replicas, each server has its own cache, so a router that sends similar prompts to the same server keeps the hit rate high.

## A KV cache too small

Our server has room for hundreds of requests. With a bigger model or longer prompts, that room goes quickly.

vLLM starts a request when there is room for its prompt. As the answer grows, the request needs new blocks. When it needs one and none is free, the scheduler [preempts](llm-inference-3-vllm.md#when-memory-runs-out-anyway) another request. That request gives its blocks back and returns to the queue. Later it must prefill its prompt and the tokens it has written so far again, except for blocks that are still in the prefix cache. So admission is a bet that the requests will not all grow long at the same time.

This experiment makes the bet lose on purpose. The notebook restarts the server with `--kv-cache-memory-bytes` set to fit only **{{R:n0(S('small_kv','kv_cache_tokens'))}} tokens**. Then it keeps 32 requests in flight, each with 512 prompt tokens and 512 output tokens. Together they would need 32,768 tokens, more than five times what there is. The same job also runs on a normal server.

| Server | KV cache, tokens | Preemptions | Output tok/s | TTFT p50 | TTFT p99 | TPOT p50 | End-to-end p99 |
|---|---|---|---|---|---|---|---|
| normal | {{R:n0(S('default_2','kv_cache_tokens'))}} | {{R:n0(B('preempt_baseline','preemptions'))}} | {{R:n0(B('preempt_baseline','output_throughput'))}} | {{R:ms(B('preempt_baseline','median_ttft_ms'))}} | {{R:ms(B('preempt_baseline','p99_ttft_ms'))}} | {{R:n1(B('preempt_baseline','median_tpot_ms'))}} ms | {{R:ms(B('preempt_baseline','p99_e2el_ms'))}} |
| small KV | {{R:n0(S('small_kv','kv_cache_tokens'))}} | {{R:n0(B('preempt_small_kv','preemptions'))}} | {{R:n0(B('preempt_small_kv','output_throughput'))}} | {{R:ms(B('preempt_small_kv','median_ttft_ms'))}} | {{R:ms(B('preempt_small_kv','p99_ttft_ms'))}} | {{R:n1(B('preempt_small_kv','median_tpot_ms'))}} ms | {{R:ms(B('preempt_small_kv','p99_e2el_ms'))}} |

The small server ran out of room {{R:n0(B('preempt_small_kv','preemptions'))}} times. After each one, the GPU had to repeat work it had already done. Throughput fell to {{R:pct(B('preempt_small_kv','output_throughput')/B('preempt_baseline','output_throughput'))}} of the normal server's.

The bigger effect is on waiting. At their full 1,024 tokens, only about {{R:n0(S('small_kv','kv_cache_tokens')/1024)}} requests fit. A young request is smaller, so the log shows between {{R:min(small_running())}} and {{R:max(small_running())}} running. The others sit in the queue. The median TTFT went from about {{R:s(B('preempt_baseline','median_ttft_ms')/1000)}} to about {{R:s(B('preempt_small_kv','median_ttft_ms')/1000)}}.

Now look at the TPOT column. The small server's streams were *faster*, because only a few requests ran at a time and each step was short. A dashboard with only TPOT would call this server healthier, while its users waited more than half a minute for a first word.

{{SK:s8_preempt|In short: with too little KV memory, a few requests run fast and the rest wait. Orange ones run only at some moments. Look at the wait for the first token, not only at the speed of the stream. The times are medians.}}

> [!WARNING] A rising preemption counter is an alarm
> `vllm:num_preemptions_total` should stay flat. If it rises, the KV cache is too small for the traffic. The fixes, cheapest first:
>
> 1. Give the cache more memory: raise `--gpu-memory-utilization`. If `--kv-cache-memory-bytes` is set, as in this test, raise that instead, because it overrides the share. From version 0.34.0 on, try the automatic size first, unless another program needs part of the GPU.
> 2. Lower `--max-num-seqs`, so fewer requests compete for blocks.
> 3. Limit the answer length. A lower `--max-model-len` helps only if some requests are longer than the new limit.
> 4. Use quantized weights, so more fits. An FP8 KV cache also helps, but not on a T4: with this attention kernel it needs compute capability 8.9.
> 5. Add replicas.

## Break it on purpose

You want to know what a failure looks like before it happens at 3 a.m. The notebook tries four.

### Clean failures: bad requests

| What we sent | Status | What the server said |
|---|---|---|
{{R:fail_rows()}}

These are good failures. The server rejects the bad request at once, says why, and keeps serving everyone else.

A client should read most 4xx codes as "my request is wrong": fix it, do not retry it. But 408 (timeout) and 429 (too many requests) mean "try again later". A 5xx means that the server failed.

The 4,096-token limit also stops one huge prompt from taking the KV cache from everyone. Note that `/health` and `/metrics` stay open without the key, so keep the port itself private.

### The ugly failure: the server is gone

The notebook started a load test with 32 requests in flight in a background thread. After 15 seconds it killed the server with `SIGKILL`, the way an out-of-memory killer or a failed machine would. Of {{R:n0(R['failures']['killed_mid_run'].get('completed', 0) + R['failures']['killed_mid_run'].get('failed', 0))}} requests, {{R:n0(R['failures']['killed_mid_run'].get('completed', 0))}} completed and {{R:n0(R['failures']['killed_mid_run'].get('failed', 0))}} failed, all within {{R:s(B('killed_mid_run','duration'))}}. After that, `/health` gave no answer at all.

The drill did not go as planned, and the log shows why. The load tool spent more than 15 seconds starting up, so the kill came before its first request. This run measured a server that was already gone, not one that died halfway through an answer.

When a server dies in the middle of an answer, the requests in flight are lost, and their KV caches with them. The client sees a stream that stops partway.

So production setups never rely on one server. They run several [replicas](llm-inference-6-serving-in-production.md#routing-across-replicas), each with its own GPU, and a load balancer stops routing to a dead one. Clients retry failed requests with **exponential backoff** and **jitter**. They wait about 1 second, then 2, then 4, with a random part added each time. Then a thousand clients do not all retry at the same moment.

They should also give up after a few tries. A retried stream starts again from the first token and may give a different answer, so the client must throw the first part away.

> [!WARNING] Retries can keep a server down
> A server that comes back after a crash meets every client's retry at once, plus the new traffic. Without backoff, that burst can push it straight past capacity again. A replacement server here needed more than a minute to start, even when warm. [Part 6](llm-inference-6-serving-in-production.md#what-breaks-in-production) simulates this retry storm.

## How long a start takes

The first start took **{{R:s(S('default','ready_s'))}}** from the command to the first healthy answer. That is a **cold start**: the machine has never seen the model, so it must download the weights and build every cache. A **warm start** finds the weights and the compiled kernels on disk. The notebook restarts the server four more times, and those starts took between {{R:s(min(x_['ready_s'] for x_ in R['starts'][1:]))}} and {{R:s(max(x_['ready_s'] for x_ in R['starts'][1:]))}}.

| Phase | What happens | Cold start | First warm start |
|---|---|---|---|
| Load the weights | Download about 3 GB (cold start only), then copy them into GPU memory | {{R:s(S('default','weights_gib_and_load_s')[1])}} | {{R:s(S('no_prefix_cache','weights_gib_and_load_s')[1])}} |
| `torch.compile` | Fuse the model's operations into faster kernels; the result is cached on disk | {{R:s(S('default','torch_compile_s'))}} | {{R:s(S('no_prefix_cache','torch_compile_s'))}} |
| Engine start | Compile, measure memory, make the KV cache, record [CUDA graphs](llm-inference-1-prefill-and-decode.md) | {{R:s(S('default','init_engine_s'))}} | {{R:s(S('no_prefix_cache','init_engine_s'))}} |
| From command to healthy | All of the above, plus starting Python and the HTTP server | **{{R:s(S('default','ready_s'))}}** | **{{R:s(S('no_prefix_cache','ready_s'))}}** |

The download alone took 142 seconds, almost half of the cold start. The compile step fell to under a second, because its result came from the cache.

> [!TIP] In production
> Cold start time decides how fast you can add capacity when traffic jumps. Here the cold start was {{R:about(S('default','ready_s')/S('no_prefix_cache','ready_s'))}} slower than the warm one. Keep the weights on a fast local disk, not in a remote bucket. Keep vLLM's compile cache (`~/.cache/vllm`) between restarts. [Part 6](llm-inference-6-serving-in-production.md) shows what slow starts do to autoscaling.

## What the T4 cannot do

A newer GPU changes the numbers on this page. The batch, the KV cache and the queue work the same way.

| | T4 | L4 (paid) | A100 (paid) |
|---|---|---|---|
| Memory | 16 GB (14.56 GiB visible) | 24 GB | 40 or 80 GB |
| Memory bandwidth | 320 GB/s | 300 GB/s | 1,555 to 2,039 GB/s |
| Compute capability | 7.5 (Turing) | 8.9 (Ada) | 8.0 (Ampere) |
| bfloat16 | no | yes | yes |
| FP8 | weights only, slower path | yes | weights only, slower path |
| Attention kernel in vLLM | Triton | FlashAttention | FlashAttention |

**Compute capability** is NVIDIA's version number for a GPU generation. Many of vLLM's fastest kernels, such as FlashAttention, need 8.0 or newer. So on a T4, vLLM falls back to a kernel written in **Triton**, a language for writing GPU kernels in Python. On this older GPU it is slower at prefill than a native kernel. That is one reason why first tokens take longer here than on an L4.

**FP8** stores a weight in 8 bits instead of 16. In vLLM {{R:R['vllm_version']}}, only a GPU with compute capability 8.9 or newer computes in FP8. From 7.5 on, which includes the T4, vLLM can store the weights in FP8 and compute in 16 bits. Most weights then shrink to half, which leaves more room for the KV cache. The option is `--quantization fp8_per_tensor`; the older name `fp8` still works but is deprecated.

The notebook skips this step on any GPU below 8.0, so on the T4 it did not run. [Part 6](llm-inference-6-serving-in-production.md#quantization-a-cost-lever-with-a-quality-price) measures quantization on a real model.

## Run it yourself

[![Open the notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ishwar6/ishwar-books/blob/main/public/notebooks/vllm-on-colab.ipynb)

1. Open the notebook in Colab and choose **Runtime > Change runtime type > T4 GPU**.
2. Run every cell from the top with **Shift + Enter**. The whole run takes about an hour on a T4. Set `QUICK = True` in the settings cell to cut it to about 25 minutes, with noisier numbers.
3. The last cell downloads `vllm_colab_results.json`, with every number, and `vllm_colab_run.zip`, with every server log and raw benchmark file. Run it after any experiment you care about: if Colab disconnects, everything in memory is gone.

Then change one thing and run it again. Try `Qwen/Qwen2.5-0.5B-Instruct` and `Qwen/Qwen2.5-3B-Instruct`, and see how the KV cache and the useful capacity move. On an L4 or an A100, set `MODEL = "Qwen/Qwen2.5-7B-Instruct"`: the attention backend changes, and the FP8 step runs.

## Take it to production

The same six steps work for any model on any GPU:

1. Start the server and read the startup log.
2. Check the KV cache size against your traffic.
3. Measure capacity with a closed loop.
4. Find the useful capacity with an open loop, and measure goodput against your target.
5. Watch the batch, the queue, the KV cache and the preemption counter.
6. Break it before your users do.

<details>
<summary>The settings that matter, and what we saw</summary>

| Setting | What it controls | What we saw |
|---|---|---|
| `--gpu-memory-utilization` | The share of GPU memory vLLM may take; all of it beyond weights and working memory becomes KV cache | 0.85 gave {{R:R['starts'][0]['kv_cache_memory_gib']}} GiB of KV cache |
| `--max-model-len` | The longest prompt plus answer for one request | Longer requests were rejected with a 400 |
| `--max-num-seqs` | The most requests in one batch | The batch stopped at {{R:n0(max(p['running'] for p in R['overload_timeline']))}} |
| `--max-num-batched-tokens` | The most tokens in one step, prompts and streams together | Not changed; the default here is 2,048 |
| `--no-enable-prefix-caching` | Turns off prefix caching, which is on by default | TTFT p50 {{R:about(B('prefix_off','median_ttft_ms')/B('prefix_on','median_ttft_ms'))}} slower with a shared prompt |
| `--kv-cache-memory-bytes` | A fixed KV cache size, in place of the share above | A small cache gave {{R:n0(B('preempt_small_kv','preemptions'))}} preemptions |

</details>

<details>
<summary>What to watch on /metrics</summary>

| Metric | What it tells you | The warning sign in this run |
|---|---|---|
| `vllm:num_requests_running` | Requests in the batch now | Stuck at the `--max-num-seqs` cap ({{R:n0(max(p['running'] for p in R['overload_timeline']))}}) |
| `vllm:num_requests_waiting` | Requests in the queue | Highest once the batch was full |
| `vllm:kv_cache_usage_perc` | Share of KV blocks in use | Near 100% together with preemptions |
| `vllm:num_preemptions_total` | Requests stopped to free memory | Any steady rise ({{R:n0(B('preempt_small_kv','preemptions'))}} in one small-cache run) |
| `vllm:prefix_cache_hits_total` ÷ `vllm:prefix_cache_queries_total` | Share of prompt tokens reused | Near zero when you expected reuse |
| `vllm:time_to_first_token_seconds` | TTFT, as a histogram | p99 over your SLO |
| `vllm:request_time_per_output_token_seconds` | TPOT, one average per request | p99 over your SLO: the median broke before the median TTFT did |
| `vllm:inter_token_latency_seconds` | Every single gap between tokens | Long gaps are stalls: p99 was {{R:n0(B('rate_0.25','p99_itl_ms'))}} ms even at 25% load |

</details>

### What Colab cannot teach

Colab is meant for experiments. Only the notebook machine can reach the server, and the session ends after some hours. The system around the engine needs a rented GPU machine or a cluster:

| Topic | Why Colab cannot do it | What to try |
|---|---|---|
| Containers | No Docker on Colab | Run the official `vllm/vllm-openai` image on a GPU machine |
| Dashboards and alerts | No long-running services | Scrape `/metrics` with Prometheus, chart it in Grafana, alert on TPOT p99 and TTFT p99 |
| Several GPUs | One GPU per session | `--tensor-parallel-size 2` with a model that does not fit on one GPU ([Part 7](llm-inference-7-beyond-one-gpu.md)) |
| Several replicas | One GPU and one machine: no independent copies, no failover | Two servers behind a router: the vLLM production stack or llm-d on Kubernetes |
| Autoscaling and cold starts | No orchestration | Scale replicas on load, and watch the cold start decide how fast it reacts |
| Real traffic | Random tokens with fixed lengths | Replay real prompts with their real lengths and arrival times |

<details>
<summary>All the results in one table</summary>

| What | Measured value |
|---|---|
{{R:results_rows()}}

</details>

<details>
<summary>Research notes: how far to trust these numbers</summary>

- **One run, one machine.** Each number is one benchmark run on one Colab session. We did not repeat it, so we cannot say how much another session would differ. The p99 values are the least certain, because they depend on a handful of requests.
- **The client shares the machine.** `vllm bench serve` runs on the same 2-CPU machine as the server and takes some CPU time. At high request rates, the client can add a little latency of its own.
- **Random prompts.** Random token IDs have the right lengths but not the right content. Real lengths vary, which makes batching less even than here.
- **Fixed output lengths.** `--ignore-eos` makes every answer the same length. Real answers stop at different points.
- **The capacity estimate.** The open-loop test takes the best closed-loop request rate (at 128 in flight) as capacity. That row already had a TTFT p99 of {{R:ms(B('conc_128','p99_ttft_ms'))}}, so it is the best rate we measured, not a safe place to run.
- **The 3D scene.** The 120% run uses the notebook's own readings, one every half second. For the 75% run there is only the server log, with one line every 10 seconds, so shorter peaks between two lines do not show.
- **Two meanings of goodput.** The DistServe paper uses the word for the highest arrival rate at which a chosen share of requests, say 90%, meets the target. By that rule the 90% load fails, because only {{R:n0(100*on_time(0.9)[0]/on_time(0.9)[1])}}% of its requests did.
- **Percentiles.** TTFT and TPOT are ranked separately. The median TTFT and the median TPOT need not come from the same request.
- **Different servers, slightly different caches.** The first server got {{R:R['starts'][0]['kv_cache_memory_gib']}} GiB of KV cache; the restarted ones got {{R:R['starts'][1]['kv_cache_memory_gib']}} GiB. The prefix caching "off" run and the preemption baseline ran on restarted servers. The difference is about 2% and does not change any comparison.
- **The two scheduler defaults.** The startup log does not print them. 256 requests and 2,048 tokens per step are the defaults in the vLLM source for a server on a GPU with less than 70 GiB. The `running` gauge never went above 256.
- **One memory warning.** During the 120% run, PyTorch logged a failed allocation of 120 MiB with about 82 MiB free on the GPU. All {{R:B('rate_1.2','completed')}} requests still finished. The KV cache is reserved at the start, so its gauge does not show this kind of pressure. We did not measure whether it slowed the run.
- **Versions.** vLLM {{R:R['vllm_version']}}. Defaults change between versions. In this one, prefix caching and chunked prefill are on by default. Flag names were checked against the source of this version.

</details>

## Exercises

1. Your prompts are 1,500 tokens each and your answers 500, and you want 100 requests running at once. With this model's {{R:n0(R['kv_math']['bytes_per_token']/1024)}} KiB per token, how much KV cache memory do you need? Does the T4 have it?
2. Your target is a TTFT p99 under 2 seconds and a median stream of at least 15 tokens per second. Using the [table of 1 to 128 requests in flight](#more-users-the-free-lunch-and-its-bill), which concurrency would you run at, and what throughput would you get?
3. In the overload, the waiting queue stayed small while TPOT broke the target. Which setting would you change to trade slow streams for a longer wait before the first token, and what would you alert on afterwards?
4. A product sends the date and time, then a 3,000-token system prompt, then the user's question. Why might its prefix cache hit rate be low, and how would you fix it?
5. Design a version of the killed-server drill that is sure to kill the server while requests are running. Which metric would you watch before you send the kill?

## Summary

> [!TAKEAWAYS]
> - Writing for more users in the same step is almost free at first: {{R:about(B('conc_8','output_throughput')/B('conc_1','output_throughput'))}} the output at 8 requests in flight. At 128, it is {{R:about(B('conc_128','output_throughput')/B('conc_1','output_throughput'))}}, but each stream is {{R:about(B('conc_128','median_tpot_ms')/B('conc_1','median_tpot_ms'))}} slower.
> - **How much load?** Plan with goodput, not with throughput. The highest load we tested with every request on time was 75%, or {{R:n2(R['bench']['rate_0.75']['request_rate'])}} requests per second.
> - **Too much load** shows first as slow tokens and a growing batch. The queue can still be short.
> - **Too little KV cache** looks different: preemptions ({{R:n0(B('preempt_small_kv','preemptions'))}} here) and a long first wait ({{R:s(B('preempt_small_kv','median_ttft_ms')/1000)}}), with streams that look fast.
> - You can work out the KV cache before you rent a GPU. This model needs {{R:n0(R['kv_math']['bytes_per_token'])}} bytes for each token in flight.
> - Put the shared part of a prompt first. It made the median first wait {{R:about(B('prefix_off','median_ttft_ms')/B('prefix_on','median_ttft_ms'))}} shorter.

**Next.** Run the notebook, then read [Part 6](llm-inference-6-serving-in-production.md) again with your own numbers. The [Inference section](/inference) has the whole series in order.

## References

**Papers**

1. W. Kwon et al. [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180). SOSP 2023.
2. Y. Zhong et al. [*DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*](https://arxiv.org/abs/2401.09670). OSDI 2024.
3. A. Agrawal et al. [*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*](https://arxiv.org/abs/2403.02310). OSDI 2024.
4. J. Ainslie et al. [*GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*](https://arxiv.org/abs/2305.13245). EMNLP 2023.

**Documentation and code**

5. vLLM. [Source code at v{{R:R['vllm_version']}}](https://github.com/vllm-project/vllm/tree/v{{R:R['vllm_version']}}), [`vllm serve`](https://docs.vllm.ai/en/latest/cli/serve/), [`vllm bench serve`](https://docs.vllm.ai/en/latest/cli/bench/serve/), [Metrics](https://docs.vllm.ai/en/latest/usage/metrics/), [Automatic prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/), [Optimization and tuning](https://docs.vllm.ai/en/latest/configuration/optimization/).
6. vLLM issue [#60821](https://github.com/vllm-project/vllm/issues/60821): Triton attention on Turing GPUs (T4) and its prefill speed.
7. Qwen. [Qwen2.5-1.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
8. NVIDIA. [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/), [L4](https://www.nvidia.com/en-us/data-center/l4/) and [A100](https://www.nvidia.com/en-us/data-center/a100/) specifications; [CUDA GPU compute capability](https://developer.nvidia.com/cuda-gpus).
9. Google. [Colab FAQ](https://research.google.com/colaboratory/faq.html).

**Companion files**

10. [The notebook](https://github.com/ishwar6/ishwar-books/blob/main/public/notebooks/vllm-on-colab.ipynb), its [generator](https://github.com/ishwar6/ishwar-books/blob/main/code/vllm-colab/make_notebook.py), the [saved results of the run on this page](https://github.com/ishwar6/ishwar-books/blob/main/code/vllm-colab/results/colab_run.json) and its [server logs and raw benchmark files](https://github.com/ishwar6/ishwar-books/tree/main/code/vllm-colab/results/run).
