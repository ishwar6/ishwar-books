---
title: "DeepInfer: How DeepSeek Serves Its Models, and How It Differs from vLLM and SGLang"
description: "A code-level tour of DeepSeek's open production inference engine: what is open, the voting scheduler, 890 bytes of KV cache a token, and expert balancing."
date: 2026-11-10
tags: [deepseek, inference, serving, vllm, sglang, moe, kv-cache, speculative-decoding]
series: "DeepSeek, From the Ground Up"
series_part: 9
motif: blocks
accent: "#3987e5"
---

DeepSeek says that one of its clusters "currently serves 155 trillion tokens per day". That is DeepSeek's own number, with no method given. The engine that does this work is public. It is a repository called DeepInfer, and its first line says it "powers DeepSeek's large-scale production services".

This was not the plan. In April 2025, DeepSeek published a note called "The Path to Open-Sourcing the DeepSeek Inference Engine". The note said the engine was "an early fork of vLLM from over a year ago" and "tightly coupled with our internal infrastructure". So DeepSeek chose to give pieces to vLLM and SGLang instead. Eighteen months later, on 20 October 2026, the first commit of DeepInfer appeared under the same GitHub account.

This page reads that engine. We follow one request through the code, and we put each design choice next to the matching code in vLLM v0.36.0 and SGLang v1.0.1. We did not run DeepInfer: it needs NVIDIA Blackwell-class GPUs or Huawei Ascend 950 chips, and we have neither. Every claim below comes from the source at a fixed commit, from DeepSeek's documents, or from small analysis scripts that we show.

> [!TIP] The whole idea in one minute
> DeepInfer is DeepSeek's production engine, released as an offline Python library for one model, DeepSeek-V4.1-Flash. It runs one process for each GPU group. Every process runs the same kind of step, all prefill or all decode, decided by a vote.
>
> Its global KV cache is very small, 890 bytes for each token. Only 4 of the 40 layers own a part of it, in 4-bit numbers. Each running sequence also has one fixed slot for its last tokens. The experts of each layer are spread over many GPUs, and the busiest experts get copies so that no GPU falls behind. Four service parts are not released: the HTTP front end, the shared KV store, the load balancers and the prefill-to-decode transfer.

{{SK:d9_map|The path of this page. Five stops give the main idea. The stops under the dashed line are on the next page.}}

We carry one request through the page. Its context is 131,072 tokens long, the length that DeepSeek uses in its own benchmark charts. By the end you will know where its tokens wait and how many bytes they take. You will also know which GPUs do the work.

## What was released, and what was not

{{FIG:timeline|DeepSeek first released kernels and descriptions, said in April 2025 that the full engine would not be released, and then released the engine itself in October 2026.}}

An inference engine turns a weights file into a service. It prefills prompts, decodes answers, manages the KV cache, schedules requests and splits the model across GPUs. The [LLM Inference series](llm-inference-1-prefill-and-decode.md) builds each of these ideas from zero, so this page does not repeat them.

Its page on [the KV cache](llm-inference-2-kv-cache.md) covers what a model stores for each token. Its page on [vLLM](llm-inference-3-vllm.md) shows how vLLM pages that store and schedules steps. The page on [SGLang and vLLM](llm-inference-5-sglang-vs-vllm.md) explains SGLang's radix tree. The page on [more than one GPU](llm-inference-7-beyond-one-gpu.md) explains expert parallelism and split prefill and decode.

DeepInfer is published under the Apache-2.0 licence, version 0.1.0, marked "Beta". We read commit `cdd32f0` of 16 December 2026, the newest one on 1 January 2027. The README is short and exact about scope:

```text
DeepInfer/README.md @ cdd32f0, lines 3-7 and 33-42

This open-source release provides offline inference with the core features needed for serving at scale.

Supported models:
- DeepSeek-V4.1-Flash

Supported hardware:
- NVIDIA SM100 GPUs
- Huawei Ascend 950 NPUs with aarch64 hosts

Required for a complete inference service (not included in this release):
- A KV cache system
- VE/Prefill/Decode disaggregation (most required engine functionality is already implemented)
- Load balancing across data-parallel replicas for both prefill and decode
```

The code agrees with every line. The model registry has one entry, `DeepseekV41ForCausalLM`. The config loader raises an error unless the checkpoint's `model_type` is `deepseek_v41`. The KV code rejects the compression ratios that V4 and V4-Pro use. So V3, R1, V3.2 and V4 checkpoints do not load.

> [!DEFINITION] SM100
> NVIDIA's name for the compute capability of its Blackwell data-centre GPUs (B200, GB200 and relatives). Hopper GPUs such as the H100 and H800 are SM90.

The hardware limit is also in the code, not only in the README. When the engine starts, it asks for the GPU's peak speed to compute utilisation statistics:

```python
# deep_cluster/hardware/device.py @ cdd32f0, lines 161-166
def get_bf16_tflops_limit() -> int:
    if accelerator_kind() == "ascend":
        return 432
    if is_sm_major_10():
        return 2500 if platform.machine() in {"aarch64", "arm64"} else 2250
    raise RuntimeError("unknown GPU type")
```

`LLMEngine.__init__` calls this function on every start. So on a Hopper GPU the engine cannot finish its start, and something else may fail even earlier. That is our reading of the code; we could not run it.

There is also no web server. The engine's docstring says it:

```python
# deepinfer/engine/llm_engine.py @ cdd32f0, lines 141-142
    The `LLM` class wraps this class for offline batched inference. This release does not include an
    online-serving wrapper.
```

So the public API is a Python call, `LLM.generate(prompts, sampling_params)`, much like vLLM's offline `LLM` class. Sampling options are few: temperature, top-p, top-k, maximum tokens, top log-probabilities, a seed (`seq_seed`) and structured output. A `logprobs` argument is accepted but ignored; use `top_logprobs`. Structured output takes a regex, a JSON schema or a grammar, compiled with XGrammar. There are no stop strings, no `n` samples for each prompt and no priority field.

{{FIG:repo|DeepInfer has about 60,600 non-blank lines of its own code. The largest part is 24,000 lines of TileLang kernels; the C++ engine core is 5,150 lines.}}

We counted the repository with a small script that reads files as text (`part9_repo_stats.py`). It finds 354 source files and 60,618 non-blank lines, without the six kernel libraries that come in as git submodules. Python is 88.6% of the lines and C++ is 10.7%. The biggest single part is 24,020 lines of TileLang kernels. The hot loop of the engine (scheduler, block manager, output processing) is C++.

> [!DEFINITION] TileLang
> A Python-embedded language for writing GPU kernels in terms of tiles of data. DeepInfer keeps one copy of most kernels for CUDA and one for Ascend, under `tilelang_ops/cuda` and `tilelang_ops/asc`.

The history shows too. Twenty-two files start with the header "Derived from vLLM; modified by DeepSeek.", and the README thanks vLLM, SGLang and TensorRT-LLM. The class names will feel familiar to a vLLM reader: `LLM`, `LLMEngine`, `SamplingParams`, `CacheEngine`, `Worker`. Under those names, most of the logic is new.

## One request through the engine

In production, the engine is one box inside a larger system. DeepSeek drew that system in a long question-and-answer document in the repository (`doc/inference_deployment_qa.md`). We redraw it here and mark the part you can download.

{{FIG:youarehere|The production system. A request enters through DeepSeek Recipe and the Entrypoint, goes through load balancers to prefill and decode services, and uses a KV cache store on 3FS, DeepSeek's file system on SSDs. Only the engine inside the prefill and decode services is open.}}

Our request enters at the top. DeepSeek Recipe (a separate open repository) turns the API's JSON into 131,072 token IDs. The Entrypoint looks up how much of the prompt is already in the KV store. A prefill load balancer hands the request to a prefill engine, which computes the missing KV cache. A decode load balancer then picks a decode engine, which writes the answer.

Now zoom into one prefill or decode service. DeepInfer starts one operating-system process for each data-parallel rank.

> [!DEFINITION] Data-parallel rank
> One copy of the attention layers, with its own requests. If 64 GPUs run "DP64", there are 64 ranks, and each rank answers different users. "Rank" is also the number of the process, from 0 to 63.

Each process owns one GPU. It builds its own `LLM`, its own `LLMEngine`, its own C++ scheduler and its own block manager. If context parallelism is on, a rank uses more GPUs, and its process starts one plain worker process for each extra GPU. Those workers have no scheduler.

{{FIG:steploop|One engine's loop. The C++ scheduler picks a batch, the worker runs the model and the sampler, and C++ code commits the accepted tokens. With CPU overlap on, that commit happens while the next forward pass runs.}}

A prompt of our length needs two settings. The default `max_model_len` is only 4,096 tokens, so we must raise it; the benchmark script uses 1,048,576. Chunked prefill must also be on. Without it, the config check wants a step budget at least as large as `max_model_len`, not only as large as the prompt.

The path of our prompt through one process has six stops:

1. `LLM.generate()` tokenizes the prompt and calls `add_request` for it.
2. `LLMEngine.add_request()` builds a `Sequence` and puts it in the scheduler's waiting queue.
3. `Scheduler.schedule()`, in C++, picks this step's batch and the KV blocks it needs.
4. `Worker.execute_model_step()` runs the forward pass on the GPU. Decode steps run through CUDA graphs.
5. The sampler picks tokens. On decode steps, the DSpark draft head then guesses the next few. A prefill step makes no guesses.
6. `Scheduler.process_outputs()`, again in C++, appends the accepted tokens and checks for the end.

The processes do not share a scheduler. They stay in step through collective operations. Every mixture-of-experts layer exchanges tokens between all GPUs, and the scheduler takes a vote at fixed points. That vote is the most unusual idea in the engine.

## The scheduler never mixes prefill and decode

In vLLM, one step can mix work. A batch may hold the next token for 200 running requests and a 2,000-token slice of a new prompt. The vLLM project calls this chunked prefill, and it is on by default (`enable_chunked_prefill: bool = True`). Its scheduler fills one token budget for each step. SGLang builds separate batches: it runs a prefill batch first if it can, and decode otherwise. A flag mixes them (`--enable-mixed-chunk`).

DeepInfer goes further than SGLang in the same direction: it never mixes them. A step on a normal engine is all prefill or all decode.

{{SK:d9_mix|In short: vLLM can put a slice of a new prompt and the next tokens of running requests into one step. DeepInfer keeps a step pure, so every GPU does the same kind of work at the same time.}}

The expert layers make this useful. Every mixture-of-experts layer needs all GPUs in the group to take part, so one rank with a long prefill makes all the others wait. This does not force pure steps: vLLM runs mixed steps over the same kind of group. DeepInfer chooses that all ranks do the same kind of step together. So the ranks vote.

Here is the vote, from the C++ scheduler:

```cpp
// csrc/engine/scheduler.hpp @ cdd32f0, lines 353-364 (comments shortened)
bool is_any_point = (decode_step != 0) && (decode_step % prefill_any_attempt_interval == 0);
bool is_all_point = (decode_step % prefill_attempt_interval == 0);
if (!is_any_point && !is_all_point) {
    return _schedule_decode(acquire);
}
bool want = (get_gpu_cache_usage() <= GPU_CACHE_PREFILL_WATERMARK) && _has_prefill_waiting();
bool do_prefill;
if (is_any_point) {
    do_prefill = (_dp_allreduce(want ? 0 : 1, c10d::ReduceOp::MIN) == 0); // ANY
} else {
    do_prefill = (_dp_allreduce(want ? 1 : 0, c10d::ReduceOp::MIN) == 1); // ALL
}
```

Read it as a rule for a group of cooks who share one oven. Most of the time everyone cooks (decode). Every 70 decode steps there is an "ALL" point: the group bakes (prefill) only if every cook has something to bake. Every 100 decode steps there is an "ANY" point: the group bakes if anyone has something, so one lonely request also gets its turn. A cook with nothing to bake still stands at the oven, running an empty prefill step.

The trick in the code is small. Each rank $$g$$ has a wish $$v_g$$: 1 for "yes" and 0 for "no". The code uses one group operation for both questions, "take the smallest":

$$
\text{ALL} = \min_g v_g, \qquad \text{ANY} = 1 - \min_g (1 - v_g)
$$

For ALL, one "no" is a 0, and it pulls the smallest down to 0. For ANY, each rank sends the opposite, $$1 - v_g$$. The smallest is then 0 as soon as one rank wants to prefill. With wishes 1, 0 and 1, ALL gives 0. The opposites are 0, 1 and 0, so ANY gives $$1 - 0 = 1$$.

We wrote these formulas from the code above. A single message of one number for each rank is enough for either question.

{{FIG:vote|Ranks run decode steps until a vote point. If the vote says prefill, every rank runs a prefill step; a rank with nothing to prefill runs an empty one so the group stays in step.}}

The numbers 70 and 100 are defaults (`DEEPINFER_PREFILL_ATTEMPT_INTERVAL` and `DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL`). A rank also says "no" when its KV cache is more than 90% full. A prefill step sets the counter of decode steps back to zero, and zero is an ALL point. So the group goes on with prefill only while every rank still has a prompt.

There is a second vote after the first. A rank that said "yes" can still fail to schedule a prompt, for example when no KV block is free. If no rank scheduled a prompt, the group decodes instead.

The trade is clear. Decode steps never slow down because a long prompt shares their batch. But a new prompt may wait up to 100 decode steps for a vote that it can win alone. That is not a promise: with a full cache, no free place or other prompts in front, it waits longer.

In production this matters less than it looks. DeepSeek runs separate prefill-only and decode-only engines, and the code has engine types for them (`PROMPT` and `COMPLETION`). The vote is for the combined `NORMAL` engine, which the open examples use.

### Prefill: first in, first out

Inside a prefill step, the scheduler takes requests from the front of the waiting queue, in arrival order. It stops when the token budget, the sequence limit or free blocks run out. A prompt longer than the remaining budget is cut into chunks, but only if chunked prefill is on. Chunks limit the work of one step, not the memory: the blocks for the whole prompt are taken at the start. Chunked prefill is off in `EngineArgs` and on in the examples. One more detail shows care for the vision model: a chunk boundary never falls inside an image's tokens.

DeepSeek's production prefill scheduler is smarter than this, but it is not in the release. The Q&A describes a time budget for each step and "a fitted quadratic cost model" that predicts how long a chunk will take. We searched the code for it and found nothing. The open engine has only a FLOPs estimator, which it uses for statistics.

### Who waits when memory runs out

A decode step gives every running sequence a slot for its next tokens. When free blocks run out, someone must leave. The code sorts the running list by output length, longest first. Then it serves from the short end and evicts from the long end:

```cpp
// csrc/engine/scheduler.hpp @ cdd32f0, lines 666-678
// LCFS
std::vector<SequencePtr> scheduled;
std::sort(running.begin(), running.end(),
    [](const SequencePtr &a, const SequencePtr &b) { return a->get_output_len() > b->get_output_len(); });
scheduled.reserve(max_seqs);
size_t l = 0, r = running.size();
while (l < r && scheduled.size() < max_seqs) {
    auto &seq = running[r - 1];
    while (!block_manager->can_allocate_single_nolock() && r - l > 1) {
        auto victim_seq = running[l];
        _preempt(victim_seq, ignored_seqs);
        l += 1;
    }
```

By our reading, the victims are the sequences with the longest outputs so far. The Chinese comment above the function says the opposite: it speaks of the sequence with the shortest output. So treat this as our reading of the code, not DeepSeek's statement.

What happens to a victim is clearer: the request ends, with status `FINISHED_PREEMPTED`. The C++ code also has a second path, which puts the victim back at the front of the waiting queue to compute it again. But the Python config refuses to turn that path on, with the message "Preemption recompute is disabled". There is no swap to CPU memory. So a user of this release must leave enough free blocks, or some answers will stop early.

vLLM's default policy is first come, first served, with a priority policy as the other choice (`vllm/v1/core/sched/request_queue.py`). On memory pressure it preempts and recomputes. SGLang offers several queue policies under `python/sglang/srt/managers/schedule_policies/`. One of them is longest-prefix-match, which favours requests that hit its cache.

## The KV cache: 890 bytes for each token

This is where DeepInfer differs most from a general engine, because it only has to serve one model. DeepSeek-V4.1-Flash has 40 layers. Its attention mixes three ideas from [the page on V4 and V4.1](deepseek-6-v4-and-v4-1.md). There is a sliding window over the last 128 tokens and a compressed global KV. A sparse indexer picks which compressed entries to read.

DeepInfer splits GPU cache memory into two pools.

The **block pool** is paged. One block covers 128 tokens of context for all 40 layers at once. The size is fixed: the function `resolved_tokens_per_block` returns 128 and nothing else.

The **state pool** has one fixed slot for each running sequence. It holds the sliding-window rings and small accumulators for compression. Its size does not depend on the context length.

```python
# deepinfer/worker/cache_engine.py @ cdd32f0, lines 144-157
@dataclass
class KVCache:
    ica_cache: torch.Tensor | None = None
    """index attn cache: [num_blocks, block_size // ratio, 1, index_bytes_per_token], uint8."""
    ica_state: torch.Tensor | None = None
    """index attn state: [num_state_seqs, ring_size, 2, index_dim], fp32."""
    ca_cache: torch.Tensor | None = None
    """compressed attn cache: [num_blocks, block_size // ratio, 1, bytes_per_token], uint8.
    V41 stores [data | scale] per token: 288 bytes for per-16 FP4 or 528 for MXFP8."""
    ca_state: torch.Tensor | None = None
    """compressed attn state: [num_state_seqs, ring_size, 2, dim], fp32."""
    swa_cache: torch.Tensor | None = None
    """sliding window attn cache: [num_state_seqs, swa_block_size, 1, 528], uint8.
    Each V41 token stores [512B FP8 data | 16B UE8M0 scale]."""
```

Three tricks make the block small.

First, most layers do not own a global cache. The V4.1 config lists `kv_source_layer_ids` = [2, 8, 14, 20], and DeepInfer maps every later layer to the nearest earlier owner. Layers 0 and 1 have only their sliding window. Second, layers 2 to 19 compress two tokens into one entry. Third, each main entry is 512 numbers in 4-bit floating point, with one shared scale for every 16 numbers. That is 288 bytes.

> [!DEFINITION] FP4 with block scales
> A 4-bit number has only 16 bit patterns. In this format they mean 0, 0.5, 1, 1.5, 2, 3, 4 and 6, each with a plus or a minus sign. To keep accuracy, each small group of numbers (16 or 32) shares one scale stored next to them. With a scale of 2, a stored 1.5 means 3. 512 four-bit values take 256 bytes; 32 one-byte scales add 32 more.

### The size of one token, as an equation

Think of a shelf that several people share. Each owner puts one box on the shelf for every $$r$$ books. To find the shelf space for one book, divide each owner's box by $$r$$ and add the results.

$$
\text{bytes for each token} = \sum_{\ell \in \text{owners}} \frac{b_{\text{main}} + b_{\text{index}}}{r_\ell}
$$

Read it left to right. The sum runs over the owner layers $$\ell$$. For each owner, $$b_{\text{main}}$$ is the size of one main KV entry, and $$b_{\text{index}}$$ is the size of one indexer key. The number $$r_\ell$$ is the compression ratio of the layer: how many tokens share one entry. Dividing by $$r_\ell$$ spreads the entry over the tokens it covers. The formula is ours; it says what the sizing rules in `cache_engine.py` add up to.

Try it on a made-up model first. It has two owner layers. A main entry is 6 bytes and an indexer key is 2 bytes, so one entry costs 8 bytes. The first owner has $$r = 2$$ and costs $$8 / 2 = 4$$ bytes for each token. The second has $$r = 1$$ and costs 8 bytes. The total is $$4 + 8 = 12$$ bytes for each token.

Now the real model. A main entry is 288 bytes. An indexer key is 128 four-bit values plus 4 scales: $$64 + 4 = 68$$ bytes. Layers 2, 8 and 14 have $$r = 2$$, so each costs $$(288 + 68) / 2 = 178$$ bytes for each token. Layer 20 has $$r = 1$$ and costs $$356$$ bytes. The total is $$3 \times 178 + 356 = 890$$ bytes for each token.

That is exactly the "890 bytes per token" global KV figure in DeepSeek's V4.1 technical report, which [the page on V4 and V4.1](deepseek-6-v4-and-v4-1.md) covers. The engine's layout and the paper's number agree to the byte. For the other formulas of the series, built from zero, see [the maths page](deepseek-10-the-maths-from-zero.md).

We did not trust our own arithmetic alone. The script `part9_kv_calc.py` copies the sizing rules from `cache_engine.py` and `hugging_face/config.py` and applies them to the real V4.1-Flash `config.json`. This is the core of its output:

```text
$ python part9_kv_calc.py   (results/part9_kv_calc_stdout.txt)
encoder (prefill) layers: 0..19; decoder (YOCO consumer) layers: 20..39

Layers that own a slice of the paged block (all others reuse an earlier layer's cache):
  layer  2  ratio 2  main  64 entries x 288 B = 18,432 B   indexer  64 x 68 B = 4,352 B
  layer  8  ratio 2  main  64 entries x 288 B = 18,432 B   indexer  64 x 68 B = 4,352 B
  layer 14  ratio 2  main  64 entries x 288 B = 18,432 B   indexer  64 x 68 B = 4,352 B
  layer 20  ratio 1  main 128 entries x 288 B = 36,864 B   indexer 128 x 68 B = 8,704 B

bytes per 128-token block: 113,920 (aligned to 1152: 114,048)
=> 890.0 bytes per token of context (891.0 after alignment)
```

{{SK:d9_zoom|In short: our request of 131,072 tokens fills 1,024 blocks. One block holds 128 tokens in 113,920 bytes. One token costs 890 bytes.}}

In the first line, "YOCO consumer" is the code's name for a layer that reads the cache of an earlier layer.

Our request of 131,072 tokens needs $$131{,}072 / 128 = 1{,}024$$ blocks. The engine rounds each block up to 114,048 bytes, a multiple of 1,152. So the request takes $$1{,}024 \times 114{,}048 = 116{,}785{,}152$$ bytes, which is 111.4 MiB. Without the three tricks the bill would be much higher. If each of the 40 layers kept its own 528-byte FP8 entry for each token, one token would cost $$40 \times 528 = 21{,}120$$ bytes. That is 24 times as much.

{{FIG:kvblock|One 128-token block is 113,920 bytes, split among the four owner layers. Each running sequence also has a fixed slot of about 3.3 MiB, mostly sliding-window rings.}}

### The other half of the bill: one fixed slot

The state slot holds what the block pool does not: the last tokens of every layer, in full detail. Each layer keeps them in a ring.

> [!DEFINITION] Ring (ring buffer)
> A fixed row of places that is written in a circle. When the row is full, the newest entry goes over the oldest one. So a ring always holds the last $$n$$ entries and never grows.

The ring must hold the window, and a little more. Speculative decoding writes guessed tokens into the ring: a small draft head guesses the next few tokens, and the big model checks them. When a guess is wrong, the engine must go back. So the ring keeps some places behind the window.

$$
n = w + b, \qquad b = 3k + 1
$$

Here $$n$$ is the number of places in one ring and $$w$$ is the sliding window. The number $$b$$ is how many tokens the engine can go back. And $$k$$ is the largest number of guesses the model's draft head can make. Choosing fewer guesses does not shrink the ring. The code comment gives the reason for the factor 3: "two target rounds and one draft round".

Our reading: with the CPU work overlapped, three rounds can be in the ring before the first is confirmed. Each holds up to $$k$$ guesses, which makes $$3k$$. The last $$+1$$ is probably the one real token; the code does not say. Without the spare places, a wrong guess would already have written over the oldest token of the window.

Try a model with $$k = 1$$: then $$b = 3 \times 1 + 1 = 4$$ places. For V4.1-Flash, $$w = 128$$ and $$k = 5$$. So $$b = 16$$ and $$n = 128 + 16 = 144$$ places.

{{SK:d9_ring|In short: one ring has 144 places. 128 of them are the sliding window, and 16 are spare places, so the engine can go back when a guess is wrong.}}

Every one of the 40 layers has a ring, and so have the 3 DSpark draft layers. Each ring entry is 528 bytes in FP8.

$$
\text{slot} = L \times n \times 528 + c
$$

$$L$$ is the number of rings and $$c$$ is the compression state, a few small FP32 buffers. With $$L = 43$$ and $$n = 144$$, the rings take $$43 \times 144 \times 528 = 3{,}269{,}376$$ bytes. Three layers compress two tokens into one, and each keeps 17 places of two vectors with 512 numbers of 4 bytes. So $$c = 3 \times 17 \times 2 \times 512 \times 4 = 208{,}896$$ bytes.

The engine rounds the sum up to a multiple of 1,056, so one slot is 3,478,464 bytes, or 3.32 MiB. One option makes it larger: the decoder truncation of the next page, used in DeepSeek's prefill benchmark. Each ring then gets $$128 + 140$$ more places, and the slot is 9.12 MiB.

> [!WARNING]
> The number 144 is our reading of the code at commit `cdd32f0`. DeepSeek's Q&A document still describes the older rule, $$b = k + 1 = 6$$, and a ring of 134 tokens. With that rule the part of the slot that goes to the store is $$20 \times 134 \times 528 = 1{,}415{,}040$$ bytes, the figure the Q&A gives. With 144 places it would be 1,520,640 bytes.
>
> Both sums count only the first 20 layers, which is the case when bounded replay is on (the next page explains it). With replay off, the default, the code marks the rings of all 43 layers for the store. We could not run the engine to see which one a real deployment uses.

{{SCENE:ds_p9_pool|Two pools, drawn to scale. One cube is 64 blocks, which hold 8,192 tokens in 7.0 MiB. A context of 131,072 tokens fills 16 cubes, and 1,048,576 tokens fill 128. The amber slot beside them is 3.32 MiB for any length of context.}}

What does that buy? Take a made-up budget of 100 GiB of free GPU memory for cache. With 256 sequences allowed, the engine has 308 state slots and sets aside memory for two copies of each, 2.00 GiB in total. The second copy is for a buffer that the open code never creates.

The rest holds about 118 million tokens of context, or about 461,000 tokens for each sequence if all 256 slots are full. One full context of 1,048,576 tokens needs only 891.0 MiB of blocks. These are our calculations from the code's rules, not measurements.

### How vLLM and SGLang store the same model

Both vLLM v0.36.0 and SGLang v1.0.1 support V4.1-Flash. The vLLM tree has a whole package for it, `vllm/models/deepseek_v41/`, with code for NVIDIA under `nvidia/` and for AMD under `amd/`. Its KV manager handles mixed attention types through one manager for each type (`vllm/v1/core/single_type_kv_cache_manager.py`), and `SlidingWindowManager` is one of them. SGLang has V4 memory pools (`mem_cache/deepseek_v4_memory_pool.py`), a V4.1 request window (`mem_cache/dsv41_request_window.py`) and a V4.1 config (`configs/deepseek_v41.py`).

The savings of the model itself are open to all three: which layers share a cache is a property of V4.1, not of one engine.

The difference is generality. vLLM and SGLang carry managers for many attention types and choose a layout for each model. For the V4 family, SGLang sets pages of 256 tokens on GPUs and 128 on Ascend. DeepInfer hard-codes one layout, a block of 128 tokens and a state slot.

## Experts on many GPUs, and the busy one copied

DeepInfer has no tensor parallelism at all. In `ParallelConfig`, the "model parallel size" is the context-parallel size and nothing more. Attention is data-parallel: each GPU runs whole attention layers for its own requests. The expert layers are expert-parallel across the group. The page on [more than one GPU](llm-inference-7-beyond-one-gpu.md) explains these kinds of parallelism.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §3.4.1 · page 19
> [![Page 19 of the V3 report: prefill used 4-way tensor parallelism for attention, and redundant copies of high-load experts adjusted about every 10 minutes.](/img/deepseek/papers/p9-v3-redundant.png)](/img/deepseek/papers/p9-v3-redundant.png)
>
> **What it says:** for V3, "the attention part employs 4-way Tensor Parallelism (TP4)", and a strategy of "redundant experts ... duplicates high-load experts and deploys them redundantly", adjusted "every 10 minutes".
>
> **What it means:**
>
> Two ideas from 2024 meet different fates in DeepInfer. Tensor parallelism for attention is gone. V4.1's cache is so small that one GPU can hold the attention state of its own requests. The Q&A adds that TP "has high communication overhead".
>
> Redundant experts stay and grow. The engine copies hot experts to more GPUs and moves them while serving. V3's report gives 10 minutes as an example interval. The Q&A now counts in steps: every 1,000 for prefill and every 10,000 for decode.

The sizes are very different on the two sides of the system. The Q&A says prefill runs on "ordinary 8-GPU machines" with expert parallelism 2 to 8. Decode runs on supernodes of 64 to 128 GPUs, with expert parallelism 64 to 128. It says "TP and CP are not used for now". The smallest efficient unit is 64 GPUs of prefill plus 64 of decode.

The Q&A also says why decode wants very wide expert parallelism. With 64 or more GPUs, each GPU holds few experts, so it reads less weight memory in each step and can run a bigger batch. A chart in the Q&A shows EP64 beating EP8 on speed for each user at every batch size (DeepSeek's own measurement).

When the expert group fits inside one NVLink domain, DeepInfer runs each expert layer through DeepGEMM's fused "Mega MoE" kernel. That kernel works on a buffer shared by all GPUs in the domain. Outside one domain it uses separate DeepEP dispatch and combine calls around DeepGEMM grouped GEMMs. The Q&A says Mega MoE is "significantly faster than unfused MoE" inside a scale-up domain.

```python
# deepinfer/model_executor/models/v4_modules/mlp.py @ cdd32f0, lines 190-194
        self.use_mega_moe = (
            (PLATFORM.is_gpu or self.mma_type == "fp8xfp4")
            and self.mma_type in ("fp8xfp4", "fp8xfp8", "bf16xbf16")
            and PG.is_within_nvl_domain(PG.expert_parallel_group())
        )
```

> [!DEFINITION] NVLink domain (scale-up domain)
> The set of GPUs joined by NVIDIA's fast GPU-to-GPU links, without going through the network. A GB200 NVL72 rack is one such domain of 72 GPUs.

### The balancer, and its one number

Some experts are popular. If GPU 0 holds the most popular expert, GPU 0 sets the speed for everyone, because the layer waits for the slowest GPU. The expert-parallel load balancer (EPLB) fixes this.

> [!DEFINITION] EPLB (expert-parallel load balancer)
> A routine that counts how many tokens each expert received in the last steps. It gives spare slots to copies of the busiest experts, and places all copies so that every GPU gets about the same load.

How do you know that the balance is good? Think of four checkout lanes. The shop is done when the longest lane is done. So compare the longest lane with the average lane.

$$
\text{moe\_lb} = \frac{\max_g L_g}{\frac{1}{G} \sum_{g=1}^{G} L_g}
$$

$$L_g$$ is the number of tokens sent to the experts of GPU $$g$$ in one step. A token counts once for each expert it visits. $$G$$ is the number of GPUs.

The top is the load of the busiest GPU, and the layer waits for it. The bottom is the average load, the best that perfect sharing could give, because the total work is fixed. A value of 1.00 is perfect. If time grows in step with load, 2.00 means the layer takes twice as long as it could. Fixed costs make the real slowdown smaller. The worst case is $$G$$: one GPU does everything.

This is the measure for one layer in one step. For many layers and steps, the engine adds up all the tops, adds up all the bottoms, and then divides.

Take a toy layer with 8 experts on 4 GPUs, two experts on each. In one step the experts get 90, 10, 10, 20, 15, 15, 30 and 10 tokens. The GPU loads are $$90 + 10 = 100$$, then 30, 30 and 40. The average is $$200 / 4 = 50$$. So the measure is $$100 / 50 = 2.00$$. Expert 0 is hot, and GPU 0 pays for it.

The balancer works in two greedy steps. Step one hands out the spare slots one at a time. Each slot goes to the expert whose extra copy lowers the peak load of one copy the most. Step two places copies one by one, heaviest first. Each copy goes on the GPU where it raises the peak load least, summed over the last steps. Here is the heart of step two:

```python
# deepinfer/model_executor/layers/tilelang_ops/eplb_schedule.py @ cdd32f0, lines 120-124 (the Torch reference)
        torch.add(loads, vector.unsqueeze(1), out=candidates)
        torch.maximum(candidates, peaks.unsqueeze(1), out=candidates)
        torch.sum(candidates, dim=-1, out=scores)
        scores.masked_fill_(occupancy == capacity, float("inf"))
        rank = scores.argmin(dim=-1)
```

The fourth line skips GPUs that are full, and the last line takes the lowest score. On a GPU or an NPU the same two steps run as TileLang kernels; this Torch version is the reference that the tests compare with. We rewrote both steps in Python for one layer in `part9_toys.py`, on invented loads for three steps:

```text
$ python part9_toys.py   (results/part9_toys_stdout.txt, EPLB part)
  no replicas, experts in order: per-step GPU loads [[100, 30, 30, 40], [95, 35, 30, 40], [105, 35, 20, 40]], slowest/mean = 2.00
  replicas per expert after step 1: [4, 1, 1, 1, 1, 1, 2, 1]
  placement (logical expert ids per GPU): [[0, 3, 7], [0, 6, 4], [0, 6, 1], [0, 5, 2]]
  per-step GPU loads [[52.5, 52.5, 47.5, 47.5], [50.0, 47.5, 52.5, 50.0], [55.0, 50.0, 45.0, 50.0]], slowest/mean = 1.07
  step 1 exactly: before [100.0, 30.0, 30.0, 40.0], slowest/mean = 2.00; after [52.5, 52.5, 47.5, 47.5], slowest/mean = 1.05
```

With 4 spare slots, the hot expert gets three extra copies, so there is one on every GPU. The other slot, the third one handed out, goes to expert 6. The plan assumes that copies share the work equally: $$90 / 4 = 22.5$$ tokens for each copy of the hot expert. Real tokens are whole, so this is a prediction. In the first step the busiest GPU now has 52.5 tokens, so the measure falls from 2.00 to $$52.5 / 50 = 1.05$$. Over all three steps it is $$(52.5 + 52.5 + 55) / 150 = 1.07$$.

{{SCENE:ds_p9_eplb|One expert layer of the toy on 4 GPUs. With one copy of each expert, GPU 0 holds the hot expert and carries 100 tokens, twice the average of 50. With copies, each GPU holds a quarter of the hot expert, and the busiest GPU carries 52.5 tokens.}}

DeepSeek reports the same measure in production as `moe_lb`. The Q&A gives 1.074 and 1.045 for two prefill layouts and 1.090 for decode at EP64. Decode keeps one spare slot for each GPU. The model has 384 routed experts in a layer, so at EP64 each GPU holds $$384 / 64 + 1 = 7$$ experts, without the shared expert. Decode plans again every 10,000 steps.

In the code, the plan runs again every `DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL` steps. The default is 0, which means never. The offline example sets it to 30 unless you pass `--disable_eplb`.

vLLM's balancer lives in `vllm/distributed/eplb/`. Its policy file says it is "adapted from DeepSeek EPLB", the library DeepSeek released in 2025. It is off by default (`enable_eplb: bool = False`). SGLang has its own under `python/sglang/srt/eplb/`, behind `--enable-eplb`. So the idea is in all three engines. DeepInfer differs in where the work runs: the two greedy steps are GPU kernels, and the weights move inside the NVLink domain.

**That is the main idea.** DeepInfer serves one model, so it can fix everything around that model. Steps are pure, and a vote keeps the GPUs together. A token costs 890 bytes, and each sequence has one fixed slot. Experts are spread wide, and the busy ones get copies.

> [!TAKEAWAYS]
> - DeepInfer is DeepSeek's production engine, released on 20 October 2026 under Apache-2.0, eighteen months after DeepSeek said it would not release its full engine.
> - The release is an offline Python library for one model, DeepSeek-V4.1-Flash, on NVIDIA SM100 or Huawei Ascend 950. There is no web server in it.
> - About 60,600 lines at commit `cdd32f0`: 89% Python (with 24,000 lines of TileLang kernels) and a C++ engine core; 22 files still say "Derived from vLLM".
> - There is one process for each data-parallel rank. Every step is all prefill or all decode, chosen by a vote every 70 or 100 decode steps.
> - A decode step that runs out of memory ends the sequences with the longest outputs, by our reading of the code. It does not compute them again later.
> - The global KV cache is 890 bytes for each token. It has four owner layers, two tokens in one entry in layers 2 to 19, and FP4 entries.
> - Each sequence also has a fixed state slot of about 3.3 MiB. It holds 43 rings of 144 places by our reading of the code, 134 by the Q&A.
> - There is no tensor parallelism. Attention is data-parallel and the experts are spread over 64 to 128 GPUs for decode.
> - The expert balancer copies hot experts and places the copies greedily; DeepSeek reports a slowest-to-mean load of 1.045 to 1.090.

## Next

The next page, [DeepInfer, deeper](deepseek-deepinfer-deeper-and-compared.md), covers the parts around this core. It shows how DSpark checks only the guesses that pay, and where the prefix cache lives. It ends with DeepSeek's own numbers and a table of DeepInfer, vLLM and SGLang side by side.

## References

- DeepSeek-AI. DeepInfer, commit cdd32f0. https://github.com/deepseek-ai/DeepInfer
- DeepSeek-AI. DeepSeek V4.1 Flash Inference Deployment Q&A (in the DeepInfer repository). https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
- DeepSeek-AI (2025). The Path to Open-Sourcing the DeepSeek Inference Engine. https://github.com/deepseek-ai/open-infra-index/blob/main/OpenSourcing_DeepSeek_Inference_Engine/README.md
- DeepSeek-AI (2024). DeepSeek-V3 Technical Report. arXiv:2412.19437. https://arxiv.org/abs/2412.19437
- DeepSeek-AI (2026). DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. arXiv:2609.19969. https://arxiv.org/abs/2609.19969
- DeepSeek-V4.1-Flash-1017 model card. https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
- vLLM v0.36.0. https://github.com/vllm-project/vllm/tree/v0.36.0
- SGLang v1.0.1. https://github.com/sgl-project/sglang/tree/v1.0.1

<!--PAGE
slug: deepseek-deepinfer-deeper-and-compared
title: "DeepInfer, Deeper: DSpark, the Cache Store, and vLLM and SGLang Side by Side"
description: "The parts around DeepInfer's core: DSpark's scheduled checks, CPU overlap, the outside prefix cache, DeepSeek's own numbers, and a fair comparison."
-->

[The page before this one](deepseek-9-deepinfer.md) read the core of DeepInfer, the engine that DeepSeek uses in production and released on 20 October 2026. It showed a scheduler that votes, a KV cache of 890 bytes for each token, and experts that are copied to balance the load. This page goes around that core.

We read DeepInfer at commit `cdd32f0` of 16 December 2026, vLLM at v0.36.0 and SGLang at v1.0.1. We did not run DeepInfer, because it needs NVIDIA SM100 (Blackwell) GPUs or Huawei Ascend 950 chips. DeepInfer serves one model, DeepSeek-V4.1-Flash, and we follow one request with a context of 131,072 tokens.

> [!TIP] The whole idea in one minute
> A draft head guesses 5 tokens, and DSpark checks only as many as pay for themselves at the current load. The CPU work of a step hides behind the GPU work of the next step. The prefix cache is not in the engine: in production it is a separate store on SSDs, and that store is not released.
>
> DeepSeek's charts show about 27,700 output tokens a second for each SM100 GPU, but with an assumed acceptance rate. For an online service today, vLLM and SGLang are the practical choice. DeepInfer is the one to read, and the one to run for large offline jobs on the right hardware.

## DSpark checks only the guesses that pay

Speculative decoding lets a small draft head guess several tokens, and the big model checks them all in one pass. The page on [speculative decoding](llm-inference-4-speculative-decoding.md) explains why the big model's output keeps the same probabilities. DeepSeek's drafter is DSpark, which [the page on V4 and V4.1](deepseek-6-v4-and-v4-1.md) introduced. In DeepInfer the draft head guesses 5 tokens by default (`DEEPINFER_USE_NEXTN_DECODE=5`).

> [!DEFINITION] Acceptance rate
> The chance that the big model's check keeps a guessed token. If the big model gives the token probability $$p$$ and the draft head gave it $$q$$, the check keeps it with chance $$\min(1, p/q)$$. With $$p = 0.3$$ and $$q = 0.6$$ that is 0.5. Averaged over all tokens that the draft head could propose, the chance is $$\sum_x q(x) \min(1, p(x)/q(x)) = \sum_x \min(p(x), q(x))$$, the overlap of the two distributions. A guess counts only if every guess before it was also kept. After a rejection, the big model supplies a replacement, drawn in proportion to $$\max(0, p(x) - q(x))$$. That step keeps its output probabilities exact.

Checking a guess is not free. Under light load, an extra token in the batch costs almost nothing. Under heavy load, it takes a place that another request could use. So the right number of tokens to check depends on both the guess's chances and the current load. DSpark adds a confidence head that predicts each guess's chance, and a scheduler that chooses the lengths.

> [!PAPER] DeepSeek-AI (2026), DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation · §3.2.2 · page 8
> [![Algorithm 1 of the DSpark paper: compute prefix survival probabilities, sort all draft positions by them, and add positions while expected throughput rises.](/img/deepseek/papers/p9-dspark-alg.png)](/img/deepseek/papers/p9-dspark-alg.png)
>
> **What it says:** the scheduler builds "prefix survival probabilities", sorts all candidate draft positions in the batch "descending" by them, and adds them one by one, tracking "Current throughput" as expected accepts times steps per second.
>
> **What it means:**
>
> Picture a cashier choosing which trolleys to scan at a busy till. Each extra item takes a moment, and some items will be returned anyway. The cashier scans the items most likely to be kept first, and stops when the next one costs more time than it is worth.
>
> Because a guess only counts if all earlier guesses survive, its chance can only fall along the block. Sorting by that chance never picks a later guess before an earlier one in the same request. So for a fixed number of checks, the top of the sorted list is the best choice. How many checks to pay for is a second question, and the code below answers it.

### Two equations

The first equation gives the chance that a guess is still alive. A chain holds only if every link holds, so the chances multiply.

$$
a_{r,j} = \prod_{i=1}^{j} c_{r,i}
$$

$$c_{r,i}$$ is the confidence head's chance for guess $$i$$ of request $$r$$, given that the guesses before it were right. $$a_{r,j}$$ is the chance that guesses 1 to $$j$$ are all right (DSpark paper, Algorithm 1, line 2). Take a request whose first two confidences are 0.95 and 0.93. Then $$a_1 = 0.95$$ and $$a_2 = 0.95 \times 0.93 = 0.88$$.

The second equation is the paper's objective. The engine wants the most expected tokens for each second.

$$
\Theta(B) = \tau(B) \cdot \mathrm{SPS}(B), \qquad \tau(B) = R + \sum_{\text{chosen } (r, j)} a_{r,j}
$$

$$B$$ is the number of tokens in the verification pass. $$R$$ is the number of requests, and each request always gets its one real token. $$\tau(B)$$ is the number of tokens the engine expects to accept in this step. It is a plain sum, because each guess adds one token with chance $$a_{r,j}$$ and nothing otherwise. [The page on mHC and DSpark](deepseek-mhc-and-four-bit-weights.md#dspark-and-the-official-v4-releases) derives this step by step. $$\mathrm{SPS}(B)$$ is the measured number of steps for each second for a pass of $$B$$ tokens, real and guessed. Adding a guess raises $$\tau$$ by its chance but can lower $$\mathrm{SPS}$$.

Now a worked example, from our toy in `part9_toys.py`. It has four invented requests and an invented step-time curve. Two requests look like code or JSON, with high confidence. Two look like chat. Each has 5 guesses, so there are 20 guesses and 4 real tokens. These are the survival chances $$a_{r,j}$$ that come from the invented confidences:

| Request | $$a_1$$ | $$a_2$$ | $$a_3$$ | $$a_4$$ | $$a_5$$ |
|---|---:|---:|---:|---:|---:|
| A (code) | 0.95 | 0.88 | 0.80 | 0.70 | 0.59 |
| B (chat) | 0.80 | 0.48 | 0.24 | 0.10 | 0.03 |
| C (chat) | 0.70 | 0.35 | 0.14 | 0.04 | 0.01 |
| D (JSON) | 0.97 | 0.92 | 0.87 | 0.80 | 0.72 |

The pass runs as a CUDA graph.

> [!DEFINITION] CUDA graph
> A recorded sequence of GPU work that can be replayed with almost no CPU cost. It has a fixed size, so a smaller batch is padded up to the next recorded size and takes that size's time. Our toy has graphs of 4, 8, 12, 16, 20 and 24 tokens.

```text
$ python part9_toys.py   (results/part9_toys_stdout.txt, the choice for each graph size)
    graph  4:  4.00 expected / 10.0 ms = 0.400
    graph  8:  7.72 expected / 10.4 ms = 0.743
    graph 12: 10.98 expected / 11.0 ms = 0.998
    graph 16: 13.69 expected / 12.0 ms = 1.141
    graph 20: 14.90 expected / 13.6 ms = 1.096
    graph 24: 15.08 expected / 15.6 ms = 0.967
  best graph size: 16 tokens = 4 real + 12 of 20 draft tokens; 9.69 of those 12 are expected to survive
```

Check one line by hand: $$13.69 / 12.0 = 1.141$$ expected tokens for each millisecond. The best plan checks 16 tokens. Those are the 4 real tokens and the 12 best guesses: all 5 for each of the two confident requests, and 1 for each chat request. Their chances, before rounding, add up to 3.92, 4.27, 0.80 and 0.70, which is 9.69, and the 4 real tokens make 13.69. Checking all 24 tokens gives $$15.08 / 15.6 = 0.967$$, which is 15% lower than the peak.

{{SK:d9_funnel|In short: of 20 guessed tokens in the toy, the engine checks the 12 most likely ones, and it expects 9.69 of them to survive.}}

{{FIG:varlen|In our toy, expected tokens for each millisecond peak when 16 tokens are verified; checking all 24 tokens is 15% lower than the peak. The step-time curve is invented.}}

### The code

Algorithm 1 adds guesses one by one and stops at the first drop in throughput. Our toy shows the problem. At 12 tokens the value is 0.998, at 13 it falls to 0.975, and the best value, 1.141, comes later at 16. The early stop would miss it. So DeepInfer's C++ code scores one candidate for each graph size and keeps the best:

```cpp
// csrc/engine/mtp_varlen.hpp @ cdd32f0, lines 252-264, 271-275 and 330-333 (shortened)
            const int capped_q = std::min(target_q, local_max_q);
            while (local_q < capped_q) {
                cur_expected += acc_queue_for_bsz[local_q - num_seqs].first;
                ++local_q;
            }
            ...
            expected[i] = cur_expected;
            times[i] = baseline_ms + slope_ms * graph_size + sampler_ms;
        ...
                const double throughput = benefits[i] / costs[i];
                if (throughput > best_throughput) {
                    best_throughput = throughput;
                    best = i;
                }
        ...
        seqlens_q.assign(num_seqs, 1);
        for (int i = 0; i < best_bsz - num_seqs; ++i) {
            seqlens_q[acc_queue_for_seqs_q[i].second] += 1;
        }
```

Why did the paper stop early at all? The confidence of a later guess depends on the guess before it. If the engine looks at all of them and then decides how many to check, that choice can bend the output probabilities. Section 5.2 of the paper gives the way out, and the code follows it. The total number of checks comes from the confidences of two steps earlier. Only the sharing of that total between requests uses the newest ones. This relies on the CPU overlap of the next section: a comment in the code warns of a small dependency without it.

Two more details are in the code. The step-time curve is corrected while the engine runs, with a fitted slope and the measured sampler time. And the ranks can agree on one size, so that a rank with a small plan does not wait for a slow neighbour. That agreement is an option, `DEEPINFER_MTP_DP_SYNC_ALGORITHM` set to `simple` or `complex`. By default, each rank keeps its own choice.

### What DeepSeek measured

DeepSeek's own measurement is more modest than our toy. On the Open-PerfectBlend dataset with EP64 benchmark data, the Q&A reports these estimated numbers:

| Requests on each rank | Guesses checked for each request, fixed / variable | Tokens accepted, fixed / variable | Estimated tokens/s for each rank, fixed / variable | Gain |
|---:|---:|---:|---:|---:|
| 16 | 5 / 4.44 | 3.32 / 3.24 | 4,891 / 4,816 | −1.5% |
| 32 | 5 / 3.65 | 3.25 / 3.17 | 8,964 / 9,111 | +1.6% |
| 48 | 5 / 3.94 | 3.30 / 3.26 | 12,032 / 12,467 | +3.6% |
| 60 | 5 / 3.58 | 3.30 / 3.21 | 13,730 / 14,466 | +5.4% |
| 72 | 5 / 3.24 | 3.29 / 3.12 | 14,962 / 15,961 | +6.7% |
| 96 | 5 / 3.24 | 3.30 / 3.15 | 16,817 / 18,660 | +11.0% |

The pattern matches the theory. At light load, the variable plan even loses a little. At heavy load, skipping weak guesses makes each step faster, and that gains more than the lost guesses cost. The feature is off by default; the README tells you to set `DEEPINFER_ENABLE_MTP_VARLEN=1`.

The other two engines now have the same idea. vLLM v0.36.0 has `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py`, which scores each draft slot by "its survival probability". It is behind `enable_adaptive_verification`, off by default and for DSpark only. SGLang v1.0.1 has a planner for it in `python/sglang/srt/speculative/dspark_components/dspark_planner.py`. We read these files but did not compare the three planners line by line.

## Hiding the CPU work

A decode step on a big model can take only a few tens of milliseconds. The CPU work around it (choose the batch, prepare inputs, read back tokens, check stop conditions) is not free. If the GPU waits for the CPU at every step, those milliseconds add up.

{{FIG:zos|Without overlap the GPU idles while the CPU post-processes one step and schedules the next. With overlap the CPU does that work for neighbouring steps while the GPU runs.}}

DeepInfer calls its fix "zero-overhead scheduling". It is on by default for the `NORMAL` and `COMPLETION` engine types, the two that decode. The worker's main function lays the order out in its docstring:

```python
# deepinfer/worker/worker.py @ cdd32f0, lines 97-103
        """The unified entry for model execution: every step (prompt/decode, ZOS on/off,
        placeholder) goes through this Forward-Post_process-Sample round.
          1. Forward current step (main model)
          2. Post-process previous step
          3. Sample current step
          4. Post-process current step: in place for non-ZOS steps;
             ZOS steps defer it to the next step to overlap with forward
```

The catch is that the CPU schedules step N+1 before it knows how many tokens step N accepted. With speculative decoding that number is different for each request. So the CPU makes an optimistic plan, and a small GPU kernel corrects the sequence lengths once the real counts exist.

Since the update of 28 November 2026, prefill steps overlap in the same way. The Q&A of 3 November credited the idea to "existing implementations (SGLang, NanoFlow)"; the current text no longer has that line. vLLM has the same idea as `AsyncScheduler` (`vllm/v1/core/sched/async_scheduler.py`), and SGLang calls it the overlap scheduler.

## The prefix cache lives outside the engine

Many requests start with the same tokens: a system prompt, a shared document, the earlier turns of a chat. Reusing the KV cache for that shared start is called prefix caching.

The vLLM engine hashes each full block of tokens together with the hash of the block before it. It then looks blocks up in a table, and this is on by default (`enable_prefix_caching: bool = True` in `vllm/config/cache.py`). SGLang keeps a radix tree of token sequences (`RadixCache` in `mem_cache/radix_cache.py`). Both do this inside the engine, in GPU memory, with host and disk tiers that you can add.

DeepInfer's engine has no prefix cache of its own. We searched for hash tables and trees and found none. What it has is a `fork_seq` call: given a sequence whose prefix is already computed, it creates a new sequence that shares those blocks. It pins the shared blocks, copies the partly filled last block, and clones the state slot. The benchmark script uses it to build many requests over one shared context.

In production, the prefix cache is a separate service, and the V4.1 report describes its two halves.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression · §3.2.1 · page 19
> [![Page 19 of the V4.1 report: EPD disaggregation, and the persistent KV cache that no longer stores sliding-window KV, which instead goes to a memory pool made from 10% of each machine's DRAM.](/img/deepseek/papers/p9-v41-swa.png)](/img/deepseek/papers/p9-v41-swa.png)
>
> **What it says:** V4.1 uses "Encoder–Prefill–Decode (EPD) disaggregation". Its persistent cache "no longer stores SWA KV"; that part goes to "a distributed memory pool provisioned from 10% of the host DRAM", and global KV stays for at least 72 hours.
>
> **What it means:**
>
> V4.1 keeps two kinds of memory about the past. The global KV is compressed and small, and it is worth keeping for days because users come back to the same long documents. The sliding-window KV covers only the last 128 tokens of each layer, and it is useless once a conversation moves on.
>
> So DeepSeek stores them in different places with different lifetimes. This choice shapes the open engine directly. Inside DeepInfer the two kinds live in two separate GPU pools: the paged blocks and the fixed state slot.

The Q&A gives more detail. The Entrypoint matches prefixes by "a hash-chain prefix match over metadata only". Block KV lives on a dedicated SSD cluster that runs 3FS, DeepSeek's distributed file system, so any prefill machine can hit any prefix. Sliding-window KV stays in the host memory of the machine that made it. The store keeps about 100 PiB, with a time-to-live of 3 days for agent traffic and 7 days for chat.

The reason for this split is load balancing. If the cache sits on the prefill GPU, a request should go to the machine that holds its prefix, but that machine may be busy. With a shared store, any machine can serve any request.

> [!TIP] In production
> Both open engines can also use 3FS for KV storage: vLLM has a connector under `vllm/distributed/kv_transfer/kv_connector/v1/hf3fs/`, and SGLang has a storage backend under `mem_cache/storage/hf3fs/`. If you want DeepSeek's design of "KV on a shared SSD cluster", those are the open paths today. Check V4.1 first: vLLM's connector demands the same cache shape for every layer.

### Rebuilding the window after a hit

One problem is special to V4.1. A prefix hit restores the compressed block KV, but the sliding-window state may be missing. Exact repair is expensive, because each layer looks 128 tokens back into the layer below. Over $$L$$ layers that adds up to $$L \times 128$$ tokens, so 20 layers need $$20 \times 128 = 2{,}560$$ tokens. The answer is "SWA bounded replay": compute only a short tail again, with attention cut off at the start of that piece.

There are two uses. On the encoder side (layers 0 to 19), replay repairs the window after a prefix hit without one. The hit becomes one block shorter, and those 128 tokens run again. On the decoder side (layers 20 to 39), it runs at every prefill: those layers see only the tail of the prompt, because their global KV is made from the encoder's output. The README sets the decoder tail to 140 tokens, a little more than the 128-token window.

The result is an approximate window, at a fixed cost. The Q&A says the decoder-side version alone is "nearly halving total prefill computation". The decoder side is controlled by `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact` and `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140`, and it is off by default. SGLang has matching flags for both sides, `--enable-encoder-swa-bounded-replay` and `--enable-decoder-swa-bounded-replay`. The vLLM V4.1 package has a `decoder_replay_layers.py` file. We did not trace how close they are.

## Split prefill and decode: hooks, but no wires

The engine is ready for split serving, but the wiring is missing. `EngineType` has three values: `NORMAL` (both), `PROMPT` (prefill only) and `COMPLETION` (decode only). The scheduler has a `prompted` queue for sequences that arrive from a prefill engine with their KV already filled.

The transfer itself is a set of empty methods. In `llm_engine.py`, functions such as `init_pd_split`, `send_processed_prompts`, `do_save_kvcache` and `pe_do_save_kvcache` have bodies that are only a docstring, "虚函数" (virtual function). DeepSeek's internal subclass fills them in. You would have to write your own.

vLLM and SGLang both ship working transfer paths. vLLM has KV connectors for NIXL, Mooncake, LMCache, 3FS and others under `vllm/distributed/kv_transfer/kv_connector/v1/`. SGLang has a `disaggregation/` module with `prefill.py`, `decode.py` and back ends for Mooncake, NIXL, Mori and Ascend. For anyone who needs split serving today, this is the clearest gap.

## What changed after the release

DeepInfer did not stand still after 20 October. The README has a news entry dated 28 November 2026, and the commit of 1 December carries the code for it. Four changes matter for this page.

The first is Ascend. The entry lists "systematic optimizations for Ascend 950DT NPUs": "fused attention, Mega Gate, Mega-MHC", batch-invariant inference and deterministic sampling. The README now has benchmark charts for Ascend 950 too.

The second is the runtime. The entry says the engine now captures "target sampling and verification in device graphs", and that prefill post-processing overlaps with model execution. That is the CPU overlap from the section above, now on both kinds of step.

The third is a rule we met on the page before: the spare places of a sliding-window ring went from 6 to 16. The fourth is in the Q&A. Its revenue figure changed from one number to two, one for each kind of chip. The section on DeepSeek's reports below gives them.

The engine also depends on libraries that DeepSeek published in the same months. They are DeepJIT, DeepSelect, deepseek-recipe and the two Ascend kernel libraries. [The page under the late-2026 models](deepseek-late-2026-releases.md#the-ports-to-huawei-ascend) explains the kernels.

## Numbers, kernels and the rest

### Precision

The Q&A lists where 4-bit numbers are used. The main KV cache uses blocks of 16 values with an E4M3 scale. The indexer keys and the routed-expert weights use MXFP4, blocks of 32 with a power-of-two scale. Activations entering the expert layers are FP8, so the expert products run as FP8 × FP4. The sliding-window cache stays in FP8.

### Kernels

DeepInfer pins six kernel libraries as git submodules: FlashMLA, DeepGEMM, DeepEP and DeepSelect for NVIDIA, with DeepEP-Ascend and DeepGEMM-Ascend replacing the middle two on Ascend. TileKernels comes in as a Python package. A search of the imports shows where each is used.

| Library | What DeepInfer uses it for |
|---|---|
| FlashMLA | `flash_mla_sparse_fwd` and `flash_mla_with_kvcache`, the attention kernels |
| DeepGEMM | Mega MoE, FP8 × FP4 grouped GEMMs, the indexer's paged MQA logits, the fused mHC kernel |
| DeepEP | expert dispatch and combine, context parallelism, and buffers for Engram, the model's lookup table, which is split over the ranks |
| DeepSelect | top-k selection for the indexer and the sampler |
| TileKernels | quantization, mHC and Engram kernels |
| TileLang (in-tree) | 24,020 lines: sampler, cache stores, metadata preparation, the expert-balancing plan, DSpark scheduling on GPU |
| XGrammar | structured output |

The engine also sets a cache folder for DeepJIT, the JIT runtime that the vendor kernels share. The Q&A adds that the public FlashMLA lacks "one hand-tuned SASS optimization" of the internal version. That makes the public decoding kernel 5 to 10% slower, while end-to-end speed is within 5%.

### CUDA graphs

Decode steps run through captured CUDA graphs. By default, graph sizes are 1, 2, 4, then every 8 tokens up to the maximum; the benchmark script uses steps of 32.

### Determinism

Two features are rare in serving engines. With `DEEPINFER_BATCH_INVARIANT=1`, a request's result does not depend on which other requests share its batch. With that flag, variable-length verification off and a fixed `seq_seed`, sampling becomes deterministic. SGLang also has batch-invariant operations (`python/sglang/srt/batch_invariant_ops/`), but not for this model. Its V4.1 page says the output is "not bitwise stable across batch composition today".

## What DeepSeek reports

All numbers in this section are DeepSeek's own. We could not reproduce any of them.

The README shows four charts for V4.1-Flash at a context of 131,072 tokens, the length of our request.

But the requests are not independent. On each rank, the script makes one random prompt and copies it for all requests. They share the cache blocks of its first 126,976 tokens. Only the last 4,096 are computed for each request, and the prefill charts count only those. So 256 requests on a rank start with about 1 GiB of blocks, not the 27.8 GiB that separate prompts would need. Each setup runs inside one scale-up domain, a group of chips with fast direct links. The SM100 charts use 4 GPUs for prefill and 64 for decode. The Ascend 950 charts use 8 NPUs for prefill and 64 for decode. We read the points off the charts of commit `cdd32f0`, so the values below are approximate:

| Chart | Setup | Smallest batch | Largest batch |
|---|---|---|---|
| Prefill, SM100 | EP4 DP4, 384 + 32 experts, decoder bounded replay of 140 tokens | 4,096 tokens on each rank: about 69,000 tokens/s for each GPU, about 60 ms for each step | 65,536 tokens on each rank: about 88,000 tokens/s for each GPU, about 745 ms for each step |
| Decode, SM100 | EP64 DP64, 384 + 64 experts, 3 draft tokens, 75% assumed acceptance | 8 requests on each rank: about 2,800 tokens/s for each GPU, about 352 tokens/s for each user | 256 requests on each rank: about 27,700 tokens/s for each GPU, about 108 tokens/s for each user |
| Prefill, Ascend 950 | EP8 DP8, 384 + 32 experts, decoder bounded replay of 140 tokens | 2,048 tokens on each rank: about 25,700 tokens/s for each NPU, about 80 ms for each step | 32,768 tokens on each rank: about 31,800 tokens/s for each NPU, about 1,030 ms for each step |
| Decode, Ascend 950 | EP64 DP64, 384 + 64 experts, 3 draft tokens, 75% assumed acceptance | 8 requests on each rank: about 2,650 tokens/s for each NPU, about 332 tokens/s for each user | 256 requests on each rank: about 9,950 tokens/s for each NPU, about 39 tokens/s for each user |

"EP4 DP4" means the experts are spread over 4 GPUs and there are 4 data-parallel ranks. "384 + 32 experts" means the 384 routed experts of the model plus 32 spare copies for the balancer.

The decode charts need one more equation, because their throughput is computed and not counted. A step emits one real token for each request, plus the guesses that survive.

$$
\tau = 1 + k \cdot a, \qquad \text{tokens/s for each GPU} = \mathrm{SPS} \times R \times \tau
$$

$$k$$ is the number of draft tokens and $$a$$ is the average chance that a drafted token survives, over all $$k$$ positions. It is the mean of the $$a_{r,j}$$ from before, not of the confidences $$c$$. So $$k \cdot a$$ is their sum, and this is the same $$\tau$$ for one request. $$\mathrm{SPS}$$ is the measured number of steps for each second, and $$R$$ is the number of requests on the rank. Each rank here is one GPU; with context parallelism, divide by the GPUs in a rank.

A small case first: with $$k = 2$$ and $$a = 0.5$$, a step gives $$\tau = 1 + 2 \times 0.5 = 2$$ tokens. The charts use $$k = 3$$ and $$a = 0.75$$, so $$\tau = 1 + 3 \times 0.75 = 3.25$$. Check the last SM100 point: about 108 tokens/s for each user means $$108 / 3.25 = 33$$ steps for each second. Then $$33 \times 256 \times 3.25$$ is about 27,500 tokens/s, close to the point we read.

> [!WARNING]
> The acceptance rate of 75% is an input, not a measurement. The examples README says the decode curves use "an assumed 75% per-token draft acceptance ... not a measured acceptance rate". The benchmark script goes further and prints throughput as if every draft token were accepted, which it calls "full-acceptance accounting". The script also forces a balanced load on the experts and uses random Engram lookups. Real traffic with lower acceptance or worse balance would give lower numbers.

The Q&A adds system-level figures. One cluster serves 155 trillion tokens in a day. At the off-peak price, revenue for each accelerator-hour is US$47.5 for SM100 and US$17.6 for the Ascend 950DT setup. The version of 3 November gave one figure, US$38 for each GPU-hour. The Q&A also says load balancing reaches "roughly 80% of a perfectly balanced offline benchmark".

For scale, the February 2025 write-up for V3 and R1 reported 608 billion input tokens and 168 billion output tokens in one day, on H800s. The two are not measured the same way, so do not divide one by the other.

## Side by side

| | DeepInfer (cdd32f0) | vLLM (v0.36.0) | SGLang (v1.0.1) |
|---|---|---|---|
| Models | DeepSeek-V4.1-Flash only | many architectures, DeepSeek V2 to V4.1 among them | many architectures, DeepSeek V2 to V4.1 among them |
| Hardware | NVIDIA SM100, Huawei Ascend 950 | CUDA, ROCm, XPU and CPU in the main tree; TPU through a separate package | NVIDIA and AMD GPUs, Ascend NPUs and others |
| API | offline Python `LLM.generate` | OpenAI-compatible server and offline `LLM` | OpenAI-compatible server, offline `Engine`, more front ends |
| Scheduler | C++; each step all prefill or all decode, chosen by a vote of the ranks; prompts first in, first out | Python; one token budget, mixed prefill and decode, chunked prefill on by default; FCFS or priority | Python; separate prefill and decode batches, mixing as an option; several cache-aware policies |
| Async CPU/GPU overlap | yes ("zero-overhead"), on for engines that decode | yes (`AsyncScheduler`) | yes (overlap scheduler) |
| KV layout | fixed 128-token blocks plus a fixed state slot for each sequence, written for V4.1 | blocks, with one manager for each attention type | pages, with pools for each model family |
| Prefix cache | none in the engine; production uses an external 3FS store | hashed blocks, on by default | radix tree |
| Split prefill/decode | engine roles and empty hooks; transfer not released | KV connectors (NIXL, Mooncake, LMCache, 3FS, ...) | `disaggregation/` (Mooncake, NIXL, Mori, Ascend) |
| Parallelism | DP attention + EP, context parallelism as an option, no TP | TP, PP, DP, EP, context parallelism | TP, PP, DP attention, EP, context parallelism |
| Expert balancing | built in as GPU kernels; plan interval 0 by default | EPLB, off by default | EPLB, behind `--enable-eplb` |
| Speculative decoding | DSpark; confidence-scheduled lengths behind a flag | DSpark, EAGLE, n-gram, others; adaptive verification for DSpark behind a flag | DSpark, EAGLE, n-gram, others; a DSpark planner |
| Licence | Apache-2.0 | Apache-2.0 | Apache-2.0 |
| Maturity | v0.1.0 "Beta", first commit 20 October 2026, used in DeepSeek's production by its README | many releases, wide community | many releases, wide community |

vLLM and SGLang are general engines: they must serve hundreds of models on many kinds of chip. DeepInfer serves one model on two.

## When to choose which

{{SK:d9_balance|In short: DeepInfer gives you the parts that are hard to design. You must add the four parts that make it a service.}}

**Choose vLLM or SGLang** if you want to serve DeepSeek models today as an online service. You get an HTTP API, a prefix cache and split prefill and decode. You also get V3, R1, V3.2, V4 and V4.1 on Hopper, Blackwell and other hardware. [The page on running DeepSeek](deepseek-7-running-deepseek.md) shows how. This is the right answer for almost everyone.

**Read DeepInfer** if you build or tune an engine. It shows what a production team keeps when it serves one model at large scale. There is a C++ hot path, and steps of one kind voted across ranks. The cache is shaped exactly for its attention, the expert balancer runs as GPU kernels, and a cost curve chooses speculative lengths. Each of these is a few hundred lines you can study.

**Run DeepInfer** if you have SM100 GPUs or Ascend 950 NPUs, you serve V4.1-Flash in large offline batches, and you want results that you can repeat. Batch-invariant inference and deterministic sampling are real reasons to choose it for evaluation or data generation. The repository even ships evaluation scripts for AIME 2026, HLE and GPQA Diamond.

**Build on DeepInfer** only if you can write the missing pieces: an online server, a KV store, load balancers and the prefill-to-decode transfer.

## What is not open, or not supported

- No online server and no OpenAI-compatible API. API conversion is in the separate deepseek-recipe repository.
- One model: DeepSeek-V4.1-Flash (default checkpoint `DeepSeek-V4.1-Flash-1017`). No V3, R1, V3.2, V4 or V4-Pro.
- NVIDIA SM100 and Ascend 950 only. No Hopper, no AMD, no consumer GPUs.
- No KV cache store and no prefix cache inside the engine.
- No prefill-to-decode KV transfer; the hooks are empty.
- No data-parallel load balancers; the production prefill scheduler with its cost model is described but not released.
- DeepSeek's internal FlashMLA has an extra hand-tuned optimisation that the public one lacks.

> [!TAKEAWAYS]
> - DSpark picks the number of checks with the best expected throughput at the current load; DeepSeek estimates −1.5% to +11% against checking all 5.
> - vLLM v0.36.0 and SGLang v1.0.1 now have their own confidence-scheduled verification for DSpark.
> - The CPU work of a step overlaps with the GPU work of the next one, for decode and, since 28 November 2026, for prefill.
> - Prefix caching, the 3FS KV store, load balancers and prefill-to-decode transfer exist in production but are not in the repository.
> - DeepSeek's charts show about 27,700 output tokens a second for each SM100 GPU and about 9,950 for each Ascend 950 NPU, both with an assumed acceptance of 75% and one shared prefix.
> - DeepSeek states 155 trillion tokens a day on one cluster, with no method given.
> - For serving DeepSeek models online today, vLLM and SGLang remain the practical choice.

## Next

[The page on the late-2026 models](deepseek-late-2026-releases.md) turns to agents: prefix caches, parallel tool calls, and how to doubt a score. [The maths page](deepseek-10-the-maths-from-zero.md) builds the formulas of the whole series from zero. And [the page on running DeepSeek](deepseek-7-running-deepseek.md) shows what you can run yourself, with llama.cpp, KTransformers, vLLM and SGLang.

<details><summary>Research notes: commits, method and open questions</summary>

Repositories read, without building or running them: DeepInfer `cdd32f0ce5827ccdb817745d961d27c5353ec61e` (16 December 2026), vLLM `v0.36.0` (`770a0d5e`, released 25 December 2026), SGLang `v1.0.1` (`48602b70`, released 22 December 2026). The first version of these two pages read DeepInfer `a679bb8` (3 November 2026), vLLM v0.33.0 and SGLang v0.5.23.

What changed in DeepInfer between the two commits, as far as these pages are concerned: the spare places of a sliding-window ring went from 6 to 16, the two greedy steps of the expert balancer moved from `eplb/policy.py` into TileLang kernels, and the variable-length planner now scores one candidate for each graph size. Prefill steps also got the CPU overlap, and Ascend got batch-invariant inference, deterministic sampling and published charts. The revenue figure in the Q&A changed as well.

The GitHub API gives 16 October 2026 as the repository's creation date; the first commit is dated 20 October 2026. DeepSeek's linked Zhihu article was not readable by our tools, so we rely on the Q&A document in the repository.

Our scripts are `part9_repo_stats.py` (line counts and environment defaults, reading files as text), `part9_kv_calc.py` (the cache sizing rules applied to the V4.1-Flash config) and `part9_toys.py` (the expert-balancing and variable-length greedy steps on invented data). Their outputs are saved in `code/deepseek/results/part9_*`.

Open questions: the Q&A and the code disagree on the ring length (134 or 144 tokens), and we report both. We did not compare the three variable-length planners line by line. The preemption victim choice in DeepInfer's decode scheduler disagrees with its own comment; we report the code. The hardware list of SGLang in the table is from its source folders, not from a support statement.

</details>

## References

- DeepSeek-AI. DeepInfer, commit cdd32f0. https://github.com/deepseek-ai/DeepInfer
- DeepSeek-AI. DeepSeek V4.1 Flash Inference Deployment Q&A (in the DeepInfer repository). https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
- DeepSeek-AI (2025). Day 6: DeepSeek-V3/R1 Inference System Overview. https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md
- DeepSeek-AI (2026). DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation. arXiv:2607.05147. https://arxiv.org/abs/2607.05147
- DeepSeek-AI (2026). DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. arXiv:2609.19969. https://arxiv.org/abs/2609.19969
- DeepSeek-AI. deepseek-recipe. https://github.com/deepseek-ai/deepseek-recipe
- DeepSeek-AI. DeepJIT. https://github.com/deepseek-ai/DeepJIT
- vLLM v0.36.0. https://github.com/vllm-project/vllm/tree/v0.36.0
- SGLang v1.0.1. https://github.com/sgl-project/sglang/tree/v1.0.1
