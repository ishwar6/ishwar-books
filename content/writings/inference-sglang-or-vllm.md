---
title: "SGLang or vLLM: What Differs Today, and How to Test"
description: "Both engines reuse shared prompts by default. A table of the real differences, what the paper's 6.4x means, faster JSON, and a fair test of your own."
date: 2026-10-08
tags: [inference, sglang, vllm, kv-cache, llm]
series: "LLM Inference from the Ground Up"
series_part: 20
motif: graph
accent: "#4fc3d9"
---

Your team wants to serve an assistant whose requests all begin with the same long handbook. One colleague quotes a paper and says that SGLang is up to 6.4 times faster than vLLM. Another says that the two engines now do the same thing. Who is right, and how do you find out for your own traffic?

You need one idea first. Both engines save the model's work on a [shared beginning](llm-inference-5-sglang-vs-vllm.md#save-the-models-working-state-not-the-answer) and reuse it, which is called **prefix caching**. How they [find it in a tree](inference-radixattention.md#how-sglang-finds-the-saved-beginning-radixattention), [find it in blocks](inference-vllm-prefix-blocks.md#how-vllm-finds-the-same-beginning-blocks-with-fingerprints) and [order the queue](inference-request-order.md#when-the-assistant-gets-busy-the-order-of-requests-matters) has a page each.

I have not run the two engines against each other, so there is no comparison of mine here. Defaults and flags come from the source code of both engines, last checked on 31 December 2026.

## So how does SGLang differ from vLLM?

**Both engines avoid repeated prefill for shared beginnings, by default.** The real differences are smaller than "tree or no tree":

| Problem | SGLang | vLLM |
|---|---|---|
| Prefix caching on by default? | Yes (`--disable-radix-cache` turns it off) | Yes (`--no-enable-prefix-caching` turns it off) |
| How saved work is found | Radix tree over token IDs | Hash table of chained block hashes (SHA-256 by default) |
| Smallest piece reused | One page: 1 token to start with, 16 to 128 for some GPU backends | One block for ordinary models: 64 tokens by default, 16 before version 0.34 and still 16 for paged attention on AMD GPUs |
| Generated tokens cached? | Yes | Yes (full blocks) |
| Eviction | Leaf first, whole leaf; `lru` default, also `lfu`, `slru`, `priority`, `tlru`, and `joint_lru` and `state_cost` for hybrid models | LRU; the last block of a request goes first |
| Separation of customers | Extra key and cache salt in the tree's key | `cache_salt` and extra values in the block's hash |
| Queue order | `fcfs` default; `lpm` and others if you ask | `fcfs` default, or `priority`; `--cache-aware-admission-window` sorts the front of a `fcfs` queue by saved prefix, off by default |

<details>
<summary>More differences: routing, overlap, memory outside the GPU, structured output</summary>

| Problem | SGLang | vLLM |
|---|---|---|
| Routing to several servers by saved prefix | `cache_aware` policy of [`sgl-router`](https://github.com/sgl-project/sglang/tree/main/sgl-router), which replaced the Model Gateway in version 1.0 | Built-in balancing looks at load only; by prefix with separate projects such as [Production Stack](https://docs.vllm.ai/projects/production-stack/en/latest/use_cases/kv-cache-aware-routing.html) |
| CPU and GPU overlap | On by default | On by default when compatible |
| Notes outside GPU memory | HiCache, off by default | CPU offloading, LMCache and other connectors |
| Structured output | Grammar backends, `xgrammar` default | Grammar backends, `auto` (for example `xgrammar`, `guidance`) |

</details>

The row on customers is about privacy. A hit answers faster, so a stranger who shares your cache could time the server and learn what it has seen before. A **salt** goes into the first block's hash, and only requests with the same salt can share. The vLLM design page names [this attack](https://docs.vllm.ai/en/latest/design/prefix_caching/) as the reason for the option.

The salt is not automatic. Your application must send one, a long random secret for each group of customers that may share. Without it, requests that reach the same cache can reuse each other's matching prefixes. A salt stops the reuse between groups, but the groups still compete for the same memory.

The useful question is: **which configuration answers our actual requests within the target time, with less hardware?** Test at least four cases:

1. **One shared handbook, many questions.** This shows the value of reuse.
2. **More handbooks than fit in memory, each asked about again and again.** Mix the questions, so that a dropped handbook is needed later. This tests eviction.
3. **A steady stream about one popular handbook, and a few questions about a rare one.** Run it in arrival order and then with the longest prefix first. For SGLang that is `--schedule-policy lpm`. For vLLM 0.36, use `--cache-aware-admission-window 128 --cache-aware-admission-threshold 0`. Look at the wait of the rare questions. This tests starvation.
4. **Long answers.** This shows whether the writing hides everything else.

Use the same model snapshot, hardware, requests and generation settings. First run the same traffic, with the same arrival times, with prefix caching off and then on. To turn it off, add `--disable-radix-cache` for SGLang or `--no-enable-prefix-caching` for vLLM. Keep the queue order fixed while you change the cache. Compare each engine with itself before you compare the two.

Test an empty cache and a warm one. Restart the server before the empty run. Before the warm run, send the same shared beginnings once to each server. Record the time to the first token, the finish time, requests per second, errors, answer quality and the engine's own hit rate. Report the slowest requests, not only the average.

## What the paper measured, and what it does not tell you today

The headline numbers of the SGLang paper are real, but they compare SGLang with systems of late 2023: vLLM, Guidance and LMQL.

> [!PAPER] Zheng et al., SGLang · Figure 5 · page 7
> [![Figure 5 of the SGLang paper: normalized throughput on Llama-7B for SGLang, vLLM, Guidance and LMQL across MMLU, ReAct agents, generative agents, tree of thought, skeleton of thought, LLM judge, HellaSwag, JSON decoding, multi-turn chat short and long, and a DSPy RAG pipeline; SGLang is 1.0 on every task, vLLM ranges from near zero on HellaSwag to close to 1.0 on long multi-turn chat](/img/sglang/paper-fig5.png)](/img/sglang/paper-fig5.png)
>
> **What it says:** up to 6.4x higher throughput (Figure 5) and up to 3.7x lower latency (Figure 6) across these workloads. Throughput is finished *programs* per second in a large batch, and one program can call the model many times. Latency is the time of one program that runs alone. The gains come from KV reuse, parallelism inside one program, and faster constrained decoding. On long multi-turn chat, where decoding dominates, there is almost no speedup. The test ran Llama-7B in FP16 on one NVIDIA A10G (24 GB).
>
> **What it means:**
>
> The 6.4x is the authors' figure for the whole evaluation, not for vLLM alone. It is not the largest gap to vLLM in this chart either: on HellaSwag the vLLM bar is close to zero.
>
> The vLLM in the test was **v0.2.5**. It had no automatic prefix caching. A footnote says that RadixAttention had by then been "partially integrated as an optional experimental feature" into vLLM, so the authors used the earlier version. The gap to vLLM measures "reuse against no reuse" as much as "SGLang against vLLM".
>
> Use the figure to see *which workloads* gain from reuse (few-shot, branching, agents), not as a ranking of current engines.
>
> [Read Section 6](https://arxiv.org/pdf/2312.07104v2#page=7)

The same evaluation measured what the tree costs when nothing is shared: 0.2 seconds of 74.3, less than 0.3%. That is why an engine can leave prefix caching on.

<details>
<summary>The paper's paragraph on the cost of the tree</summary>

> [!PAPER] Zheng et al., SGLang · Section 6.3, "Overhead of RadixAttention" · page 9
> [![Paper paragraph: on a ShareGPT benchmark with no KV cache reuse opportunities, running 100 requests takes 74.3 seconds, while managing the RadixAttention data structures takes only 0.2 seconds, a negligible overhead of less than 0.3 percent, so RadixAttention can be on by default](/img/sglang/paper-overhead.png)](/img/sglang/paper-overhead.png)
>
> **What it says:** 0.2 seconds of tree management out of 74.3 seconds, under 0.3%.
>
> **What it means:**
>
> The index costs little next to the model.
>
> [Read Section 6.3](https://arxiv.org/pdf/2312.07104v2#page=9)

</details>

## A second idea from the paper: decode JSON faster

**The GPU versions that I checked of both engines do not offer this, even with a flag.** It is a published idea with a measured result. vLLM's separate version for AWS Neuron chips [does offer it](https://github.com/vllm-project/vllm-neuron/blob/main/docs/design/vllm/additional-config.md#max_jump_forward_tokens), off by default. In October 2026 SGLang still had a [`try_jump_forward` hook](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/constrained/base_grammar_backend.py#L119), but nothing called it. In version 1.0.1, from December, the hook is gone.

Suppose the assistant must answer in a fixed format, so that another program can read it:

```json
{"employee": "Asha Rao", "leave_type": "annual", "days": 12}
```

Engines enforce such a format with **constrained decoding**. The schema becomes a grammar, or a finite state machine (FSM): a map of which characters may come next. At each step, tokens that would break the format get probability zero.

The SGLang authors saw that much of a JSON answer is not a choice at all. Say the grammar fixes the order of the keys and the spaces. Then after `{` it forces `"employee": "`. To decode that one token at a time spends full model steps on text that the model has no say in.

> [!PAPER] Zheng et al., SGLang · Figure 4 · page 6
> [![Figure 4 of the SGLang paper: (a) a normal FSM for the regex {"summary": " has one state per character; (b) the compressed FSM has a single edge carrying the whole string; (c) decoding with the normal FSM alternates tokens and LLM calls; (d) with the compressed FSM the tokens are added together before one LLM call](/img/sglang/paper-fig4.png)](/img/sglang/paper-fig4.png)
>
> **What it says:** where an FSM state has only one way forward, consecutive edges are merged into one **compressed edge**. The whole forced string can then be added in a single forward pass instead of one pass per token.
>
> **What it means:**
>
> This is **jump-forward decoding**. The model still processes the forced tokens (they enter the KV cache like a short prefill), but in one step. On the paper's JSON benchmark the authors report 1.6x higher throughput from the compressed FSM. They prepared the FSM once and used it for a whole batch. To prepare it again for every request made the throughput 2.4x lower.
>
> [Read Section 4](https://arxiv.org/pdf/2312.07104v2#page=6)

Count the steps. Say the answer has $$n_m$$ tokens that the model chooses and $$n_f$$ forced tokens, and the forced ones form $$r$$ unbroken runs. One token at a time, every token is a step. With jump-forward, a whole run is one group, however long it is:

$$
\begin{gathered}
G_{\text{one at a time}}=n_f+n_m, \\[8pt]
G_{\text{jump}}=n_m+r, \\[8pt]
\text{saved}=n_f-r.
\end{gathered}
$$

A forced run of 5 tokens saves 4 steps, and a run of 1 token saves none. $$G$$ counts groups of tokens, not the exact model calls of an engine. Prefill already gives the first token, and one call can add a run and also score the next choice.

What is forced depends on the grammar. For our answer it is this pattern, with fixed keys, a short list of leave types and a number of days from 10 to 99:

```text
\{"employee": "[A-Za-z ]+", "leave_type": "(annual|sick|parental)", "days": [1-9][0-9]\}
```

So the quote after `annual` and the `}` after `12` are forced. With any number of digits, the model would have to choose that `}`. I used the real Qwen2.5 tokenizer and marked each token as forced or chosen:

<figure class="fig"><svg viewBox="0 0 760 214" role="img" aria-label="The JSON answer is 22 tokens. One token at a time that is 22 steps. With the four forced runs merged it is 11 groups."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-note" x="20.0" y="22.0" text-anchor="start">one token at a time: 22 steps</text><rect class="box-2" x="20.0" y="34.0" width="28.4" height="30.0" rx="5"/><text class="t-tick" x="34.2" y="54.0" text-anchor="middle">{&quot;</text><rect class="box-2" x="52.4" y="34.0" width="77.6" height="30.0" rx="5"/><text class="t-tick" x="91.2" y="54.0" text-anchor="middle">employee</text><rect class="box-2" x="134.0" y="34.0" width="28.4" height="30.0" rx="5"/><text class="t-tick" x="148.2" y="54.0" text-anchor="middle">&quot;:</text><rect class="box-2" x="166.4" y="34.0" width="28.4" height="30.0" rx="5"/><text class="t-tick" x="180.6" y="54.0" text-anchor="middle">·&quot;</text><rect class="box-1" x="198.8" y="34.0" width="24.0" height="30.0" rx="5"/><text class="t-tick" x="210.8" y="54.0" text-anchor="middle">A</text><rect class="box-1" x="226.8" y="34.0" width="36.6" height="30.0" rx="5"/><text class="t-tick" x="245.1" y="54.0" text-anchor="middle">sha</text><rect class="box-1" x="267.4" y="34.0" width="44.8" height="30.0" rx="5"/><text class="t-tick" x="289.8" y="54.0" text-anchor="middle">·Rao</text><rect class="box-1" x="316.2" y="34.0" width="28.4" height="30.0" rx="5"/><text class="t-tick" x="330.4" y="54.0" text-anchor="middle">&quot;,</text><rect class="box-2" x="348.6" y="34.0" width="28.4" height="30.0" rx="5"/><text class="t-tick" x="362.8" y="54.0" text-anchor="middle">·&quot;</text><rect class="box-2" x="381.0" y="34.0" width="53.0" height="30.0" rx="5"/><text class="t-tick" x="407.5" y="54.0" text-anchor="middle">leave</text><rect class="box-2" x="438.0" y="34.0" width="53.0" height="30.0" rx="5"/><text class="t-tick" x="464.5" y="54.0" text-anchor="middle">_type</text><rect class="box-2" x="495.0" y="34.0" width="28.4" height="30.0" rx="5"/><text class="t-tick" x="509.2" y="54.0" text-anchor="middle">&quot;:</text><rect class="box-2" x="527.4" y="34.0" width="28.4" height="30.0" rx="5"/><text class="t-tick" x="541.6" y="54.0" text-anchor="middle">·&quot;</text><rect class="box-1" x="559.8" y="34.0" width="61.2" height="30.0" rx="5"/><text class="t-tick" x="590.4" y="54.0" text-anchor="middle">annual</text><rect class="box-2" x="625.0" y="34.0" width="28.4" height="30.0" rx="5"/><text class="t-tick" x="639.2" y="54.0" text-anchor="middle">&quot;,</text><rect class="box-2" x="657.4" y="34.0" width="28.4" height="30.0" rx="5"/><text class="t-tick" x="671.6" y="54.0" text-anchor="middle">·&quot;</text><rect class="box-2" x="689.8" y="34.0" width="44.8" height="30.0" rx="5"/><text class="t-tick" x="712.2" y="54.0" text-anchor="middle">days</text><rect class="box-2" x="20.0" y="74.0" width="28.4" height="30.0" rx="5"/><text class="t-tick" x="34.2" y="94.0" text-anchor="middle">&quot;:</text><rect class="box-2" x="52.4" y="74.0" width="24.0" height="30.0" rx="5"/><text class="t-tick" x="64.4" y="94.0" text-anchor="middle">·</text><rect class="box-1" x="80.4" y="74.0" width="24.0" height="30.0" rx="5"/><text class="t-tick" x="92.4" y="94.0" text-anchor="middle">1</text><rect class="box-1" x="108.4" y="74.0" width="24.0" height="30.0" rx="5"/><text class="t-tick" x="120.4" y="94.0" text-anchor="middle">2</text><rect class="box-2" x="136.4" y="74.0" width="24.0" height="30.0" rx="5"/><text class="t-tick" x="148.4" y="94.0" text-anchor="middle">}</text><text class="t-note" x="20.0" y="128.0" text-anchor="start">jump-forward: 11 groups (each forced run is one group)</text><rect class="box-2" x="20.0" y="140.0" width="126.8" height="30.0" rx="5"/><text class="t-tick" x="83.4" y="160.0" text-anchor="middle">{&quot;employee&quot;:·&quot;</text><rect class="box-1" x="150.8" y="140.0" width="24.0" height="30.0" rx="5"/><text class="t-tick" x="162.8" y="160.0" text-anchor="middle">A</text><rect class="box-1" x="178.8" y="140.0" width="36.6" height="30.0" rx="5"/><text class="t-tick" x="197.1" y="160.0" text-anchor="middle">sha</text><rect class="box-1" x="219.4" y="140.0" width="44.8" height="30.0" rx="5"/><text class="t-tick" x="241.8" y="160.0" text-anchor="middle">·Rao</text><rect class="box-1" x="268.2" y="140.0" width="28.4" height="30.0" rx="5"/><text class="t-tick" x="282.4" y="160.0" text-anchor="middle">&quot;,</text><rect class="box-2" x="300.6" y="140.0" width="143.2" height="30.0" rx="5"/><text class="t-tick" x="372.2" y="160.0" text-anchor="middle">·&quot;leave_type&quot;:·&quot;</text><rect class="box-1" x="447.8" y="140.0" width="61.2" height="30.0" rx="5"/><text class="t-tick" x="478.4" y="160.0" text-anchor="middle">annual</text><rect class="box-2" x="513.0" y="140.0" width="102.2" height="30.0" rx="5"/><text class="t-tick" x="564.1" y="160.0" text-anchor="middle">&quot;,·&quot;days&quot;:·</text><rect class="box-1" x="619.2" y="140.0" width="24.0" height="30.0" rx="5"/><text class="t-tick" x="631.2" y="160.0" text-anchor="middle">1</text><rect class="box-1" x="647.2" y="140.0" width="24.0" height="30.0" rx="5"/><text class="t-tick" x="659.2" y="160.0" text-anchor="middle">2</text><rect class="box-2" x="675.2" y="140.0" width="24.0" height="30.0" rx="5"/><text class="t-tick" x="687.2" y="160.0" text-anchor="middle">}</text><rect class="box-2" x="20.0" y="190.0" width="14.0" height="12.0" rx="3"/><text class="t-tick" x="40.0" y="201.0" text-anchor="start">forced by the schema</text><rect class="box-1" x="210.0" y="190.0" width="14.0" height="12.0" rx="3"/><text class="t-tick" x="230.0" y="201.0" text-anchor="start">chosen by the model</text><text class="t-tick" x="400.0" y="201.0" text-anchor="start">Qwen2.5 tokenizer; · marks a space</text></svg><figcaption>The same 22-token JSON answer, decoded token by token (top) and with each run of forced tokens merged into one step (bottom): 15 forced tokens in 4 runs, 7 chosen tokens, so 22 steps become 11 groups.</figcaption></figure>

$$
\begin{gathered}
n_f=15,\quad n_m=7,\quad r=4: \\[8pt]
15+7=22\ \text{steps}\ \longrightarrow\ 7+4=11\ \text{groups}.
\end{gathered}
$$

<figure class="scene3d"><div class="scene3d-box" data-scene="jump"></div><figcaption>A stair with one stone for each of the 22 tokens. Orange stones are forced by the format. Compare 22 single steps with 11 leaps: the ball still has to stop on every blue stone.</figcaption></figure>

Look at the token `",` after `Rao`. It holds the closing quote, which the model chooses because the name could go on, and a forced comma. Tokens do not respect the borders of the grammar. A real implementation must handle text that is half forced and half chosen, and SGLang's team tokenizes the jumped text again.

Both engines now get their speed here mainly from fast grammar libraries such as XGrammar. The SGLang v0.4 post reported that SGLang with XGrammar was up to 10x faster at JSON than other open-source solutions. That compares whole systems, not one grammar library with another. Valid JSON can still hold wrong facts, so check those separately. [Sources: SGLang structured outputs](https://docs.sglang.io/docs/advanced_features/structured_outputs), [vLLM structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/).

<details>
<summary>The post that introduced jump-forward decoding, and the output of the count</summary>

> [!PAPER] LMSYS blog, "Fast JSON Decoding for Local LLMs with Compressed Finite State Machine" (February 2024) · Figure 5
> [![Comparison of jump-forward decoding with compressed FSM and normal decoding: for a Harry Potter character JSON, jump-forward decoding prefills whole forced chunks such as the "age" key in orange while the model decodes only Har, ry, Pot, ter, the closing quote with its comma, 1, 1 and G in blue; normal decoding with an FSM needs a decode step for every token including braces, newlines and keys](/img/sglang/blog-jump-forward.png)](/img/sglang/blog-jump-forward.png)
>
> **What it says:** orange chunks are forced text added in one step; blue boxes are real decode steps. Once the model writes `G` for the house, the rest of `Gryffindor` is forced and jumped.
>
> **What it means:**
>
> Forced text is not only punctuation and keys. With an enum, the first few characters can force the rest of the value.
>
> The drawing has two small slips. The age is 11 on the left and 15 on the right. The last orange box has a comma before `}`, which JSON does not allow.
>
> [Read the post](https://www.lmsys.org/blog/2024-02-05-compressed-fsm/)

[![Terminal output of simulate.py, section 9. The JSON answer has 22 tokens: 15 forced in 4 runs, and 7 free. Groups of tokens, which the output calls forward passes: 22 one by one and 11 with jump-forward](/img/sglang/sim_jump-run.png)](/img/sglang/sim_jump-run.png)

The last line says "forward passes", but the script only counts groups of tokens. It runs no model.

</details>

## Try it yourself

The [companion code](https://github.com/ishwar6/ishwar-books/tree/main/code/sglang) has every script, saved output and figure source of these five pages. Use Python 3.12, as I did. From the repository root:

```bash
python3.12 -m venv /tmp/sglang-article-env
/tmp/sglang-article-env/bin/pip install -r code/sglang/requirements.txt
/tmp/sglang-article-env/bin/python code/sglang/walkthrough.py     # three-request trace, attention example
/tmp/sglang-article-env/bin/python code/sglang/experiments.py     # 64-request workload, attention equivalence
/tmp/sglang-article-env/bin/python code/sglang/simulate.py        # arithmetic, eviction, blocks, order, JSON
/tmp/sglang-article-env/bin/python -m unittest discover -s code/sglang -p 'test_*.py'
```

`simulate.py` needs the saved times in `results/measure_prefix.json` and the Qwen2.5 tokenizer. The unit tests check both caches against a brute-force search for the longest prefix. They also check the eviction rules and that a node in use is never removed. `measure_prefix.py` makes the real measurement. It needs PyTorch and Transformers, and runs on Apple GPUs, NVIDIA GPUs or slowly on a CPU.

<details>
<summary>Try a real model server</summary>

On a compatible GPU machine, install each engine in its own environment with its [SGLang installation guide](https://docs.sglang.io/docs/get-started/install) or [vLLM installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/). Use the same downloaded model snapshot for both, and start **one** server at a time on the same GPU:

```bash
# SGLang (radix cache is on by default; add --schedule-policy lpm to test cache-aware order)
python -m sglang.launch_server \
  --model-path /models/qwen2.5-0.5b-instruct-snapshot \
  --served-model-name comparison-model \
  --enable-metrics --enable-cache-report \
  --host 127.0.0.1 --port 30000
```

```bash
# vLLM (prefix caching is on by default in current versions)
vllm serve /models/qwen2.5-0.5b-instruct-snapshot \
  --served-model-name comparison-model \
  --host 127.0.0.1 --port 8000
```

Check the installed version's `--help` for its flags. The official request guides cover [SGLang](https://docs.sglang.io/docs/basic_usage/send_request) and [vLLM](https://docs.vllm.ai/en/latest/serving/online_serving/). Then send two different questions after the same handbook-like prefix:

```bash
python3 code/sglang/probe_server.py \
  --url http://127.0.0.1:30000 --model comparison-model \
  --output /tmp/sglang-probe.json
```

Use port 8000 and a different output file for vLLM. The probe saves the answers, the time to the first nonempty text, the total streaming time, and the token usage when the server gives it.

This checks that requests work. Two requests cannot establish a throughput winner, and a faster second response alone does not prove a cache hit. Read the engine's cache numbers.

With the two extra flags, SGLang reports the reused tokens of each answer in `usage.prompt_tokens_details.cached_tokens`. For vLLM, read `vllm:prompt_tokens_cached_total` and `vllm:prompt_tokens_total` at `/metrics` before and after the test. The growth of the first divided by the growth of the second is the hit rate $$h$$. The counters `vllm:prefix_cache_hits_total` and `vllm:prefix_cache_queries_total` also count tokens. But they cover only the GPU's own cache, and the first pair also counts hits from outside it. So with CPU offloading or shared storage, the two ratios can be far apart.

**I did not run these GPU commands**, because no NVIDIA GPU was available. The [README](https://github.com/ishwar6/ishwar-books/blob/main/code/sglang/README.md) records what was run and the limits of each experiment.

</details>

<details>
<summary>Research notes: what the project also contains, and the exact versions</summary>

- **The language.** The original project also has a small Python language for connected model calls, for example "ask, then fork into three parallel judgements, then merge". It is optional. These pages are about the serving engine, which the paper calls the SGLang Runtime, and which accepts ordinary OpenAI-style requests.
- **API models.** The paper's Section 5 is about black-box API models. It does not apply to a server that you run yourself.
- **Source pins.** SGLang `b2cb24995d4adefb2628d73cbf9cf84dae896bc1` and vLLM `c23ca06b6d944579ad9d220297441236755b4744`, both 8 October 2026; the paper PDF is arXiv 2312.07104v2. Their file hashes are in `results/sources.json`. I checked again on 31 December 2026, with two later versions that are not in that file: SGLang [`80f09ba`](https://github.com/sgl-project/sglang/commit/80f09ba6987c6cee7232c555bb24d1e76aebda4b) and vLLM [`11fe4db`](https://github.com/vllm-project/vllm/commit/11fe4dba2a474999d16fd6f4c34a28e2e89c80b3). Statements about vLLM 0.36 and SGLang 1.0.1 come from those releases.

</details>

## Summary

> [!TAKEAWAYS]
> - Both engines reuse shared beginnings by default. They differ in the smallest piece they reuse, in what they drop, and in the orders they offer for the queue.
> - The paper's 6.4 times comes from a test against several systems of 2023. The vLLM in it, v0.2.5, had no automatic prefix caching. It does not rank today's engines.
> - Jump-forward decoding adds forced JSON text in one step: 22 steps became 11 groups in the example. The GPU versions of both engines that I checked do not do it.
> - Test your own traffic. First compare each engine with its cache off and on, then compare the two, and report the slowest requests.

## Check yourself

<details>
<summary>Why is "SGLang is 6.4 times faster than vLLM" not a good reason to choose SGLang today?</summary>

The 6.4 comes from a test against several systems, not vLLM alone. Its vLLM had no automatic prefix caching, so the gap also measures reuse against no reuse. Current vLLM reuses prefixes by default.

</details>

<details>
<summary>A JSON answer has 30 forced tokens in 6 runs, and 20 that the model chooses. How many groups does jump-forward need?</summary>

One at a time it takes $$30+20=50$$ steps. With jump-forward it takes $$20+6=26$$ groups, so it saves $$30-6=24$$.

</details>

<details>
<summary>Two customers share one server. What can one learn from the other's cache, and what prevents it?</summary>

A hit answers faster, so timing can show that someone sent the same beginning before. A secret salt for each customer keeps their saved work apart.

</details>

**Next:** [Serving in production](llm-inference-6-serving-in-production.md) puts an engine in front of real traffic, with latency targets, queues, capacity and cost.

## References

1. L. Zheng et al. [*SGLang: Efficient Execution of Structured Language Model Programs*](https://arxiv.org/abs/2312.07104). arXiv 2312.07104, version 2.
2. L. Yin, Y. Sheng, L. Zheng. [*Fast JSON Decoding for Local LLMs with Compressed Finite State Machine*](https://www.lmsys.org/blog/2024-02-05-compressed-fsm/). LMSYS blog, February 2024.
3. SGLang team. [*SGLang v0.4: Zero-Overhead Batch Scheduler, Cache-Aware Load Balancer, Faster Structured Outputs*](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/). LMSYS blog, December 2024.
4. vLLM. [Design: Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching/) and [Structured Outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/), documentation.
5. SGLang. [Structured Outputs](https://docs.sglang.io/docs/advanced_features/structured_outputs), documentation.
6. Source code: SGLang, [queue order](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/arg_groups/fields/schedule.py#L82) and [eviction](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/arg_groups/fields/memory.py#L25); vLLM, [cache settings](https://github.com/vllm-project/vllm/blob/c23ca06b6d944579ad9d220297441236755b4744/vllm/config/cache.py#L141).
7. Companion files: [count of the JSON steps](https://github.com/ishwar6/ishwar-books/blob/main/code/sglang/results/simulate.json), [source pins](https://github.com/ishwar6/ishwar-books/blob/main/code/sglang/results/sources.json).
