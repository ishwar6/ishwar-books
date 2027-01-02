---
title: "Break It, Start It, Ship It: vLLM Before Production"
description: "What a vLLM server does with bad requests and a crash, why a cold start took 295 s, what an old GPU lacks, and which settings and metrics to watch."
date: 2026-11-10
tags: [inference, vllm, serving, colab, llm]
series: "LLM Inference from the Ground Up"
series_part: 38
motif: code
accent: "#8bd17c"
---

Your model server works. Then, at 3 a.m., a client sends a prompt that is far too long, and an hour later the process dies. A new server needs minutes before it can answer, and every client tries again at once. What does each of these look like, and what should you prepare?

This page breaks a real vLLM server on purpose, times how long it takes to start, and lists what to set and what to watch. It builds on two results. One is the [load test](inference-overload-and-goodput.md#past-capacity-every-stream-slows-down): at 3.91 requests per second, all 234 test requests were on time, and at 4.70 only 201 of 282. That was one short run, so it is not a production limit. The other is the [memory budget](inference-kv-cache-budget.md#check-the-kv-cache-by-hand). It is the last page of the series, so it ends with what to do next.

Some short names come back in the tables. The **TTFT** is the wait for the first token, and the **TPOT** is the average gap from each token to the next, for one answer. The **p50** is the median, and about 99% of requests are at or below the **p99**. The **KV cache** is the GPU memory that holds each conversation's keys and values.

Every measured number comes from one full run of a [notebook that you can repeat for free](#run-it-yourself), on 10 November 2026. The facts about other GPUs come from NVIDIA and vLLM. The run served Qwen2.5-1.5B-Instruct with vLLM 0.33.0 on a Colab **Tesla T4**.

## Break it on purpose

The notebook tries four failures: three bad requests, and a server that is gone.

### Clean failures: bad requests

| What we sent | Status | What the server said |
|---|---|---|
| The word `hello` 4,596 times, over the 4,096-token limit | 400 | This model's maximum context length is 4096 tokens. However, your prompt contains at least 4097 input tokens, which exceeds this limit even without any output tokens. Please reduce the length of the input prompt. (parameter=input_tokens, value=4097) |
| The wrong API key | 401 | Unauthorized |
| `max_tokens` of 4,106 | 400 | max_tokens=4106 cannot be greater than max_model_len=4096. Please request fewer output tokens. (parameter=max_tokens, value=4106) |

These are good failures. The server refuses each bad request, says why, and is still there for the next one. We sent them one by one, without other users, so we did not measure their effect on other streams.

A client should read most 4xx codes as "my request is wrong": fix it, do not retry it. But 408 (timeout) and 429 (too many requests) mean "try again later". A 5xx means that the server failed. One of them, 503, means that it cannot take the request now.

The 4,096-token limit also stops one huge prompt from taking the KV cache from everyone. Note that the key protects only some paths, such as `/v1`. `/health` and `/metrics` stay open, and so does `/invocations`, which runs the model. So keep the port itself private, and put a login in front of the whole server.

### The ugly failure: the server is gone

The notebook launched a load test in the background, set to keep up to 32 requests in flight. After 15 seconds it killed the server with `SIGKILL`, the way an out-of-memory killer or a failed machine would. Of 200 requests, 0 completed and 200 failed, all within 0.7 s. After that, `/health` gave no answer at all.

The drill did not go as planned. The server's log shows no request from the load test at all. So the load tool was probably still starting up when the kill came. This run measured a server that was already gone, not one that died halfway through an answer.

When a server dies in the middle of an answer, the requests in flight are lost, and their KV caches with them. The client sees a stream that stops partway.

So production setups never rely on one server. They run several [replicas](inference-routing-and-autoscaling.md#routing-across-replicas), each with its own GPU, and a load balancer stops routing to a dead one. Clients retry failed requests with **exponential backoff** and **jitter**. They wait about 1 second, then 2, then 4, with a random part added each time. Then a thousand clients do not all retry at the same moment. If the answer has a `Retry-After` header, they wait that long.

They should also give up after a few tries, or when a total time limit is reached. A retried stream starts again from the first token and may give a different answer, so the client must throw the first part away.

Retry by itself only what is safe to repeat. The lost answer may already have been charged, or it may have started an action with a tool. Check that before you send the request again.

> [!WARNING] Retries can keep a server down
> A server that comes back after a crash meets every client's retry at once, plus the new traffic. Without backoff, that burst can push it straight past capacity again. A replacement server here needed more than a minute to start, even when warm. A [simulation of this retry storm](inference-what-breaks-in-production.md#retry-storms-a-short-hiccup-that-never-ends) shows how it goes on.
>
> There, 18.7% of users got an answer. To cancel abandoned requests was not enough: 21.1%. Cancelling and also refusing new work at 64 waiting requests gave 99.6%. So also limit the queue. In vLLM 0.33.0, `--max-num-queued-reqs` does it, and it counts running and waiting requests together.

## How long a start takes

The first start took **295 s**, from the command until `/health` answered with a 200. That is a **cold start**: the machine has never seen the model, so it must download the weights and build every cache. A **warm start** finds the weights and the compiled kernels on disk. The notebook restarts the server four more times, and those starts took between 68 s and 108 s.

| Phase | What happens | Cold start | First warm start |
|---|---|---|---|
| Load the weights | Download about 3 GB (cold start only), then copy them into GPU memory | 160 s | 14 s |
| Engine start | Compile, measure memory, make the KV cache, record [CUDA graphs](inference-inside-one-step.md#two-fixes-cuda-graphs-and-kernel-fusion) | 73 s | 22 s |
| `torch.compile`, part of the engine start | Fuse the model's operations into faster kernels; the result is cached on disk | 20 s | 0.3 s |
| From command to healthy | Weights and engine start, plus starting Python and the HTTP server | **295 s** | **79 s** |

The compile time is already inside the engine start, so do not add it again. The download alone took 142 seconds, almost half of the cold start. The compile step fell to under a second, because its result came from the cache.

> [!TIP] In production
> Cold start time decides how fast you can add capacity when traffic jumps. Here the cold start was about 4 times slower than the warm one. Keep the weights on a fast local disk, not in a remote bucket. Keep vLLM's compile cache (`~/.cache/vllm`) between restarts. [Autoscaling and cold starts](inference-routing-and-autoscaling.md#autoscaling-and-cold-starts) shows what slow starts do to a growing service.

## What the T4 cannot do

A newer GPU changes the numbers on these pages. The batch, the KV cache and the queue work the same way.

| | T4 | L4 (paid) | A100 (paid) |
|---|---|---|---|
| Memory | 16 GB (14.56 GiB visible) | 24 GB | 40 or 80 GB |
| Memory bandwidth | 320 GB/s | 300 GB/s | 1,555 to 2,039 GB/s |
| Compute capability | 7.5 (Turing) | 8.9 (Ada) | 8.0 (Ampere) |
| bfloat16 | no | yes | yes |
| FP8 | weights only, slower path | yes | weights only, slower path |
| Attention kernel in vLLM | Triton | FlashAttention | FlashAttention |

**Compute capability** is NVIDIA's version number for a GPU generation. Many of vLLM's fastest kernels, such as FlashAttention, need 8.0 or newer. So on a T4, vLLM falls back to a kernel written in **Triton**, a language for writing GPU kernels in Python. Triton no longer uses the T4's tensor cores, its fast units for matrix arithmetic. In a [separate test on a T4](https://github.com/vllm-project/vllm/issues/60821), a prefill of 8,000 tokens with this model took 10.2 s. With a changed vLLM that used another kernel, it took 1.1 s. We did not run an L4, so we cannot compare its first tokens.

**FP8** stores a weight in 8 bits instead of 16. In vLLM 0.33.0, only a GPU with compute capability 8.9 or newer computes in FP8. From 7.5 on, which includes the T4, vLLM can store the weights in FP8 and compute in 16 bits. Most weights then shrink to half, which leaves more room for the KV cache. The option is `--quantization fp8_per_tensor`; the older name `fp8` still works but is deprecated.

The notebook skips this step on any GPU below 8.0, so on the T4 it did not run. [Quantization](inference-quantization.md#quantization-a-cost-lever-with-a-quality-price) measures its effect on a real model.

## Take it to production

The same six steps work for any model on any GPU:

1. Start the server and read the startup log.
2. Check the [KV cache size](inference-kv-cache-budget.md#is-there-room-for-your-traffic) against your traffic.
3. Measure capacity with a [closed loop](llm-inference-8-vllm-on-colab.md#more-users-the-free-lunch-and-its-bill).
4. Find the useful capacity with an [open loop](inference-overload-and-goodput.md#past-capacity-every-stream-slows-down), and measure the goodput.
5. Watch the batch, the queue, the KV cache and the preemption counter.
6. Break it before your users do.

In a closed loop, a new request starts when an old one ends. In an open loop, requests arrive at their own rate. An **SLO** is a service level objective, here a TTFT of at most 1 second and a TPOT of at most 100 ms. The **goodput** is the number of requests per second that meet it. The loads below are shares of 5.22 requests per second, the best rate of the closed loop.

<details>
<summary>The settings that matter, and what we saw</summary>

| Setting | What it controls | What we saw |
|---|---|---|
| `--gpu-memory-utilization` | The share of GPU memory vLLM plans with at the start; what weights and working memory leave becomes KV cache. Later use can go over it | 0.85 gave 8.38 GiB of KV cache |
| `--max-model-len` | The longest prompt plus answer for one request. If only the sum is too long, this version shortens the answer | A prompt or a `max_tokens` over 4,096 was rejected with a 400 |
| `--max-num-seqs` | The most requests in one batch | The batch stopped at 256 |
| `--max-num-batched-tokens` | The most tokens in one step, prompts and streams together | Not changed; the default here is 2,048 |
| `--no-enable-prefix-caching` | Turns off prefix caching, which is on by default | TTFT p50 about 5 times slower with a shared prompt |
| `--kv-cache-memory-bytes` | A fixed KV cache size, in place of the calculated one. At the start, the share above must still be free | A small cache gave 70 preemptions |

</details>

<details>
<summary>What to watch on /metrics</summary>

| Metric | What it tells you | The warning sign in this run |
|---|---|---|
| `vllm:num_requests_running` | Requests that are running; one step can skip some of them | Close to the `--max-num-seqs` cap: 251 to 256 for 18 seconds |
| `vllm:num_requests_waiting` | Requests in the queue | Highest (25) when the batch was almost full |
| `vllm:kv_cache_usage_perc` | Share of KV blocks in use | Near 100% together with preemptions |
| `vllm:num_preemptions_total` | How often a request was stopped to free memory | Any steady rise (70 in one small-cache run) |
| Rate of `vllm:prefix_cache_hits_total` ÷ rate of `vllm:prefix_cache_queries_total` | Share of prompt tokens reused lately from the GPU cache | Near zero when you expected reuse, and no cache outside the GPU is in use |
| `vllm:time_to_first_token_seconds` | TTFT, as a histogram | p99 over your SLO: it passed 1 second at 90% load |
| `vllm:request_time_per_output_token_seconds` | TPOT, one average per request | p99 over your SLO: it passed 100 ms at 90% load |
| `vllm:inter_token_latency_seconds` | Every gap between two streamed outputs; one output can hold several tokens | Long gaps are stalls |

The times in the last column were measured by the load tool, not read from these histograms. The tool also counts the way back to the client. Its p99 for single gaps was 118 ms even at 25% load.

The two prefix counters only go up, so their plain ratio covers the whole life of the server. To see recent traffic, divide their rates over the same five minutes:

```text
sum(rate(vllm:prefix_cache_hits_total[5m]))
/
sum(rate(vllm:prefix_cache_queries_total[5m]))
```

</details>

### What Colab cannot teach

Colab is meant for experiments. The notebook talks to the server from inside the same machine, Colab controls access from outside, and the session ends after some hours. On your own machine, start vLLM with `--host 127.0.0.1`. If others must reach it, use a private network and a login in front. The system around the engine needs a rented GPU machine or a cluster:

| Topic | Why Colab cannot do it | What to try |
|---|---|---|
| Containers | No Docker on Colab | Run the official `vllm/vllm-openai` image on a GPU machine |
| Dashboards and alerts | No long-running services | Scrape `/metrics` with Prometheus, chart it in Grafana, alert on TPOT p99 and TTFT p99 |
| Several GPUs | One GPU per session | `--tensor-parallel-size 2` with a model that does not fit on one GPU ([tensor parallelism](inference-tensor-parallelism.md#tensor-parallelism-split-every-layer)) |
| Several replicas | One GPU and one machine: no independent copies, no failover | Two servers behind a router: the vLLM production stack or llm-d on Kubernetes |
| Autoscaling and cold starts | No orchestration | Scale replicas on load, and watch the cold start decide how fast it reacts |

Real traffic is also missing here, but Colab can do that. This notebook sends random tokens with fixed lengths. `vllm bench serve` can also send your own prompts (`--dataset-name custom`), or replay recorded arrival times (`timed_trace`).

## Run it yourself

[![Open the notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ishwar6/ishwar-books/blob/main/public/notebooks/vllm-on-colab.ipynb)

1. Open the notebook in Colab and choose **Runtime > Change runtime type > T4 GPU**.
2. Run every cell from the top with **Shift + Enter**. The whole run takes about an hour on a T4. Set `QUICK = True` in the settings cell to send only about 35% of the requests. I estimate 25 minutes for that, with noisier numbers.
3. The last code cell downloads `vllm_colab_results.json`, with a summary, and `vllm_colab_run.zip`, with every server log and raw benchmark file. It **stops the server** first, so run it when you are done. To save earlier and go on, copy the cell and delete the line `stop_server()`. Download the files before Colab ends the session, because they are lost with it.

Then change one thing and run it again. Try `Qwen/Qwen2.5-0.5B-Instruct` and `Qwen/Qwen2.5-3B-Instruct`, and see how the KV cache and the useful capacity move. On an L4 or an A100, set `MODEL = "Qwen/Qwen2.5-7B-Instruct"`: the attention backend changes, and the FP8 step runs.

## Summary

> [!TAKEAWAYS]
> - Bad requests fail cleanly: a 400 or a 401. Fix them and do not retry.
> - When a server dies, its requests are lost. Run several replicas, and let clients retry with backoff, jitter and a limit. Limit the queue too.
> - The first start took 295 s and a warm one 79 s. Keep the weights and the compile cache on a fast local disk.
> - Watch the batch, the queue, the KV cache, the preemptions and both p99 times. GPU use alone does not show an overload.

## Check yourself

<details>
<summary>Which of these should a client retry: 400, 401, 429, 503?</summary>

429 and 503, if the request is safe to repeat. Wait as long as `Retry-After` says. Without that header, use backoff with a random part. Stop after a few tries. 400 and 401 say that the request itself is wrong, and it will fail again.

</details>

<details>
<summary>No request had reached the server after 15 seconds, so the kill came too early. How would you make sure that requests are running when you kill the server?</summary>

Do not wait a fixed time. Read `vllm:num_requests_running` on `/metrics` until it shows the 32 requests, and check that the first tokens have arrived. Then send the kill.

</details>

<details>
<summary>A traffic jump needs a second server now. Why does it matter whether its disk already holds the weights?</summary>

Here the download alone took 142 seconds of a 295-second cold start. A warm start took 79 s. Until the new server is healthy, the old one carries all the traffic.

</details>

**Next:** this is the last page of the series. Run the notebook, then read [What "fast" means](llm-inference-6-serving-in-production.md#what-fast-means) again with your own numbers. The [Inference section](/inference) has all the pages in order, from the first token to this server.

## References

1. vLLM. [Source code at v0.33.0](https://github.com/vllm-project/vllm/tree/v0.33.0), and the documentation of [Metrics](https://docs.vllm.ai/en/latest/usage/metrics/) and [Optimization and tuning](https://docs.vllm.ai/en/latest/configuration/optimization/).
2. vLLM issue [#60821](https://github.com/vllm-project/vllm/issues/60821): Triton attention on Turing GPUs (T4) and its prefill speed.
3. NVIDIA. [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/), [L4](https://www.nvidia.com/en-us/data-center/l4/) and [A100](https://www.nvidia.com/en-us/data-center/a100/) specifications; [CUDA GPU compute capability](https://developer.nvidia.com/cuda-gpus).
4. Google. [Colab FAQ](https://research.google.com/colaboratory/faq.html).
5. Companion files: [the notebook](https://github.com/ishwar6/ishwar-books/blob/main/public/notebooks/vllm-on-colab.ipynb), the [saved results](https://github.com/ishwar6/ishwar-books/blob/main/code/vllm-colab/results/colab_run.json) and the [raw benchmark files](https://github.com/ishwar6/ishwar-books/tree/main/code/vllm-colab/results/run), and the [generator of the notebook](https://github.com/ishwar6/ishwar-books/blob/main/code/vllm-colab/make_notebook.py).
