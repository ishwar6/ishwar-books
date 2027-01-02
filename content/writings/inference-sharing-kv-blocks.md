---
title: "Prefix Caching: Compute a Shared Prompt Once"
description: "Two requests can point at the same KV blocks. Copy-on-write for several answers to one prompt, and block names that let vLLM find a shared start by itself. In a test, reading the prompt became 7.6 times faster."
date: 2026-09-28
tags: [inference, vllm, llm]
series: "LLM Inference from the Ground Up"
series_part: 12
motif: blocks
accent: "#c4a1ff"
---

A thousand users talk to the same assistant. Each request starts with the same 2,000-token instructions, and only the question at the end differs. The keys and values of those 2,000 tokens are the same every time. Does the GPU have to compute and store them a thousand times?

It does not. During **prefill**, the model reads the prompt and stores keys and values for each token, the **KV cache**. During **decode**, it uses them to write the answer. vLLM keeps them in [small blocks](llm-inference-3-vllm.md), each for a fixed number of tokens. Each request has a **block table** that lists where its blocks are. This page shows how two tables can share a block. First the answers to one prompt share it, and then requests that arrive at different times.

The small examples use blocks of $$B = 16$$ tokens, which you get with `--block-size 16`. The general default has been 64 since v0.34.0. With that size, none of these short prompts would fill a block, and nothing could be shared.

## Sharing blocks

Two block tables can point at **the same physical block**. Some requests ask for several answers to one prompt (parallel sampling). In the API that is a setting, such as `n=3`. Typing "give me three versions" only gives one long answer. Beam search, used in translation, keeps several candidate answers and extends the best ones. In both cases, the keys and values of the common start are the same, so they need to be stored only once.

Two students can share one textbook while both only read it. When one wants to write in the margin of page 12, they photocopy page 12 and write on the copy. The rest of the book stays shared. Operating systems use this trick too, and call it **copy-on-write**. To know which blocks are shared, vLLM keeps a **reference count** with each physical block: how many block tables point at it. A block is free only when its count reaches 0.

Here is the design of the original vLLM paper (Kwon et al., 2023), with two samples of one 20-token prompt. The prompt fills block 7 and 4 slots of block 1. Both samples point at both blocks, so each block has a reference count of 2. Then each sample must add its own token 21 to its second block. Sample 1 comes first and writes into a copy, block 3. Sample 2 can then write into block 1 itself.

<figure class="fig"><svg viewBox="0 0 760 282" role="img" aria-label="Copy-on-write in three steps: two samples share blocks 7 and 1; the first to write into block 1 gets a copy, block 3; the second writes in place."><defs><marker id="p3cow-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="p3cow-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">1. after prefill</text><text class="t-tick" x="20.0" y="50.0" text-anchor="start">sample 1 table</text><text class="t-mono" x="170.0" y="50.0" text-anchor="start">[7, 1]</text><text class="t-tick" x="20.0" y="72.0" text-anchor="start">sample 2 table</text><text class="t-mono" x="170.0" y="72.0" text-anchor="start">[7, 1]</text><rect class="box-3" x="20.0" y="92.0" width="220.0" height="34.0" rx="5"/><text class="t-strong" x="32.0" y="114.0" text-anchor="start">#7</text><text class="t-note" x="70.0" y="114.0" text-anchor="start">ref 2</text><rect class="box-3" x="20.0" y="136.0" width="220.0" height="34.0" rx="5"/><text class="t-strong" x="32.0" y="158.0" text-anchor="start">#1</text><text class="t-note" x="70.0" y="158.0" text-anchor="start">ref 2</text><rect class="box" x="20.0" y="180.0" width="220.0" height="34.0" rx="5"/><text class="t-strong" x="32.0" y="202.0" text-anchor="start">#3</text><text class="t-note" x="70.0" y="202.0" text-anchor="start">free</text><text class="t-tick" x="20.0" y="240.0" text-anchor="start">both samples point at the same 2 blocks</text><text class="t-title" x="270.0" y="24.0" text-anchor="start">2. sample 1 writes token 21</text><text class="t-tick" x="270.0" y="50.0" text-anchor="start">sample 1 table</text><text class="t-mono" x="420.0" y="50.0" text-anchor="start">[7, 3]</text><text class="t-tick" x="270.0" y="72.0" text-anchor="start">sample 2 table</text><text class="t-mono" x="420.0" y="72.0" text-anchor="start">[7, 1]</text><rect class="box-3" x="270.0" y="92.0" width="220.0" height="34.0" rx="5"/><text class="t-strong" x="282.0" y="114.0" text-anchor="start">#7</text><text class="t-note" x="320.0" y="114.0" text-anchor="start">ref 2</text><rect class="box-2" x="270.0" y="136.0" width="220.0" height="34.0" rx="5"/><text class="t-strong" x="282.0" y="158.0" text-anchor="start">#1</text><text class="t-note" x="320.0" y="158.0" text-anchor="start">ref 1</text><rect class="box-on" x="270.0" y="180.0" width="220.0" height="34.0" rx="5"/><text class="t-strong" x="282.0" y="202.0" text-anchor="start">#3</text><text class="t-note" x="320.0" y="202.0" text-anchor="start">copy of #1, ref 1</text><text class="t-tick" x="270.0" y="240.0" text-anchor="start">#1 is shared: copy it, then write</text><text class="t-title" x="520.0" y="24.0" text-anchor="start">3. sample 2 writes token 21</text><text class="t-tick" x="520.0" y="50.0" text-anchor="start">sample 1 table</text><text class="t-mono" x="670.0" y="50.0" text-anchor="start">[7, 3]</text><text class="t-tick" x="520.0" y="72.0" text-anchor="start">sample 2 table</text><text class="t-mono" x="670.0" y="72.0" text-anchor="start">[7, 1]</text><rect class="box-3" x="520.0" y="92.0" width="220.0" height="34.0" rx="5"/><text class="t-strong" x="532.0" y="114.0" text-anchor="start">#7</text><text class="t-note" x="570.0" y="114.0" text-anchor="start">ref 2</text><rect class="box-on" x="520.0" y="136.0" width="220.0" height="34.0" rx="5"/><text class="t-strong" x="532.0" y="158.0" text-anchor="start">#1</text><text class="t-note" x="570.0" y="158.0" text-anchor="start">ref 1, written</text><rect class="box-1" x="520.0" y="180.0" width="220.0" height="34.0" rx="5"/><text class="t-strong" x="532.0" y="202.0" text-anchor="start">#3</text><text class="t-note" x="570.0" y="202.0" text-anchor="start">ref 1</text><text class="t-tick" x="520.0" y="240.0" text-anchor="start">#1 is no longer shared: write in place</text><text class="t-tick" x="20.0" y="270.0" text-anchor="start">The prompt (20 tokens) is stored once. Only the block that both samples want to change is copied, and only once.</text></svg><figcaption>Copy-on-write in three steps. 1: both samples share blocks 7 and 1. 2: sample 1 wants to write into block 1, which is shared, so vLLM copies it to block 3 and sample 1 writes there. 3: block 1 now has one user, so sample 2 writes into it directly.</figcaption></figure>

<figure class="scene3d"><div class="scene3d-box" data-scene="cow"></div><figcaption>The same three steps, one button for each. Look at the number of users under each block. A block with two users is copied before anyone writes into it, and a block with one user is not.</figcaption></figure>

Current vLLM gets most of this in another way. It runs each sample as a request of its own, and the samples find the prompt's full blocks by name, as [prefix caching](#prefix-caching-reuse-across-time) does. In this example they share block 7, and each usually computes the last 4 prompt tokens again, into a block of its own.

How much memory does sharing save? With $$k$$ samples, the $$p$$ blocks that they share are stored once instead of $$k$$ times:

$$
\text{blocks saved} = (k - 1) \times p
$$

Take three samples of a prompt with 1,601 tokens: 100 full blocks and one token more. They save (3 − 1) × 100 = 200 blocks. For Llama 3.1 8B with 2 MiB blocks, that is 400 MiB. With exactly 1,600 tokens, current vLLM shares only 99 of the 100 blocks and saves 198. [A later rule](#a-name-for-each-block) explains why: each sample must compute at least the last prompt token itself.

Memory is enough if [all blocks of all requests fit into the pool](inference-paging-capacity.md#how-many-more-requests-fit). With sharing, that check must count each physical block once:

$$
\left| \bigcup_{i=1}^{N} P_i \right| \le K
$$

$$K$$ is the number of blocks in the pool, and $$N$$ is the number of requests. $$P_i$$ is the set of blocks in the table of request $$i$$, $$\bigcup$$ joins all the sets, and the bars count what is in them. In step 2 of the figure, the tables [7, 3] and [7, 1] have four entries, but only three different blocks.

In the paper's test with OPT-13B and the Alpaca data, sharing saved 6.1% to 9.8% of KV memory for parallel sampling. For beam search it saved 37.6% to 55.2%, because the candidates also share long stretches of their answers.

<details>
<summary>The same operation in the paper: Figure 8 and the copy-on-write paragraph</summary>

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §4.4 · page 7
> [![Figure 8 of the paper: samples A1 and A2 share physical blocks 7 and 1; a copy-on-write arrow copies block 1 to block 3, and the reference count goes from 2 to 1](/img/writings/llm-inference/p3-figure8.png)](/img/writings/llm-inference/p3-figure8.png)
> [![The copy-on-write paragraph, with reference count of the corresponding physical block is greater than 1, allocates a new physical block, decreases the reference count to 1 and directly writes highlighted](/img/writings/llm-inference/p3-cow.png)](/img/writings/llm-inference/p3-cow.png)
>
> **What it says:** when sample A1 writes to its last block, vLLM sees that the block's "reference count ... is greater than 1". It "allocates a new physical block (physical block 3)", copies the data, and "decreases the reference count to 1". Then sample A2 "directly writes" into block 1.
>
> **What it means:**
>
> The figure shows the same operation with blocks of 4 tokens and a prompt of 7. The two samples share the prompt "Four score and seven years ago our", then write "fathers" and "mothers". Only the last, partly filled block of the prompt is ever copied. A full block is not written again while a request uses it, so it can stay shared.

</details>

## Prefix caching: reuse across time

Blocks can also be shared **across time**. Many requests to one service start with the same long text: a system prompt with instructions, or one document with a different question each time. Their blocks can stay in memory after the first request has finished.

The paper already had this idea, but the operator had to name the shared prompts in advance. Today vLLM finds them by itself, with **automatic prefix caching**.

<details>
<summary>The paper's version: shared prompts that are stored in advance</summary>

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §4.4 · page 8
> [![The shared prefix paragraph, with store the KV cache of the prefix in advance, how OS handles shared library across processes and only needs to execute on the user's task input highlighted](/img/writings/llm-inference/p3-shared-prefix.png)](/img/writings/llm-inference/p3-shared-prefix.png)
>
> **What it says:** the service can "store the KV cache of the prefix in advance", "as how OS handles shared library across processes". A new request maps its first blocks to those cached blocks, and the prompt phase "only needs to execute on the user's task input".
>
> **What it means:**
>
> On a laptop, many programs use the same library of code. It is loaded into memory once, and every program's page table points at it. A shared prompt prefix is the same: its blocks are computed once, and every request's block table points at them.

</details>

### A name for each block

How does vLLM find a match without being told? It gives every **full** block a name, a short code such as `9266d336`. The name comes from the tokens in the block and from the name of the block before it.

$$
h_{-1} = \text{a start value}
$$

$$
h_i = H\left(h_{i-1},\ T_i,\ E_i\right)
$$

$$h_i$$ is the name of block $$i$$, and the first block has $$i = 0$$. $$T_i$$ is the list of tokens in the block. $$E_i$$ holds extra values, such as the name of a fine-tuned adapter, and it is empty in our example. $$H$$ is a hash function: it turns any input into a short code, and different inputs almost always give different codes. Each name depends on the one before it, so $$h_i$$ stands for the whole text up to the end of block $$i$$.

When a request arrives, vLLM computes the names of its full blocks, in order, and looks each one up. It stops at the first miss.

<figure class="fig"><svg viewBox="0 0 760 308" role="img" aria-label="Three requests and their block names: request 2 shares the first two names with request 1 and reuses them; request 3 differs in its first token and reuses nothing."><defs><marker id="p3prefixhash-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="p3prefixhash-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-tick" x="20.0" y="22.0" text-anchor="start">name of each full block = hash(name of the block before it, the 16 tokens of this block)</text><text class="t-title" x="20.0" y="71.0" text-anchor="start">request 1</text><rect class="box-3" x="110.0" y="44.0" width="140.0" height="44.0" rx="5"/><text class="t-tick" x="180.0" y="62.0" text-anchor="middle">system 1-16</text><text class="t-mono" x="180.0" y="80.0" text-anchor="middle">9266d336</text><rect class="box-3" x="270.0" y="44.0" width="140.0" height="44.0" rx="5"/><text class="t-tick" x="340.0" y="62.0" text-anchor="middle">system 17-32</text><text class="t-mono" x="340.0" y="80.0" text-anchor="middle">e9d16e46</text><line class="edge" x1="250.0" y1="66.0" x2="267.0" y2="66.0" marker-end="url(#p3prefixhash-a)"/><rect class="box-3" x="430.0" y="44.0" width="140.0" height="44.0" rx="5"/><text class="t-tick" x="500.0" y="62.0" text-anchor="middle">question</text><text class="t-mono" x="500.0" y="80.0" text-anchor="middle">df7fc873</text><line class="edge" x1="410.0" y1="66.0" x2="427.0" y2="66.0" marker-end="url(#p3prefixhash-a)"/><text class="t-note" x="580.0" y="62.0" text-anchor="start">new:</text><text class="t-tick" x="580.0" y="80.0" text-anchor="start">prefill all 50 tokens</text><text class="t-title" x="20.0" y="151.0" text-anchor="start">request 2</text><rect class="box-on" x="110.0" y="124.0" width="140.0" height="44.0" rx="5"/><text class="t-tick" x="180.0" y="142.0" text-anchor="middle">system 1-16</text><text class="t-mono" x="180.0" y="160.0" text-anchor="middle">9266d336</text><rect class="box-on" x="270.0" y="124.0" width="140.0" height="44.0" rx="5"/><text class="t-tick" x="340.0" y="142.0" text-anchor="middle">system 17-32</text><text class="t-mono" x="340.0" y="160.0" text-anchor="middle">e9d16e46</text><line class="edge" x1="250.0" y1="146.0" x2="267.0" y2="146.0" marker-end="url(#p3prefixhash-a)"/><rect class="box" x="430.0" y="124.0" width="140.0" height="44.0" rx="5"/><text class="t-tick" x="500.0" y="142.0" text-anchor="middle">question</text><text class="t-mono" x="500.0" y="160.0" text-anchor="middle">3953b78c</text><line class="edge" x1="410.0" y1="146.0" x2="427.0" y2="146.0" marker-end="url(#p3prefixhash-a)"/><text class="t-note" x="580.0" y="142.0" text-anchor="start">hit:</text><text class="t-tick" x="580.0" y="160.0" text-anchor="start">reuse 32 tokens, prefill 17</text><text class="t-title" x="20.0" y="231.0" text-anchor="start">request 3</text><rect class="box" x="110.0" y="204.0" width="140.0" height="44.0" rx="5"/><text class="t-tick" x="180.0" y="222.0" text-anchor="middle">other first token</text><text class="t-mono" x="180.0" y="240.0" text-anchor="middle">5b33b966</text><rect class="box" x="270.0" y="204.0" width="140.0" height="44.0" rx="5"/><text class="t-tick" x="340.0" y="222.0" text-anchor="middle">system 17-32</text><text class="t-mono" x="340.0" y="240.0" text-anchor="middle">255d9ee6</text><line class="edge" x1="250.0" y1="226.0" x2="267.0" y2="226.0" marker-end="url(#p3prefixhash-a)"/><rect class="box" x="430.0" y="204.0" width="140.0" height="44.0" rx="5"/><text class="t-tick" x="500.0" y="222.0" text-anchor="middle">question</text><text class="t-mono" x="500.0" y="240.0" text-anchor="middle">9925b8e7</text><line class="edge" x1="410.0" y1="226.0" x2="427.0" y2="226.0" marker-end="url(#p3prefixhash-a)"/><text class="t-note" x="580.0" y="222.0" text-anchor="start">first token differs:</text><text class="t-tick" x="580.0" y="240.0" text-anchor="start">prefill all 50</text><text class="t-tick" x="20.0" y="296.0" text-anchor="start">Highlighted blocks were found in the cache by their name and reused. A changed token changes the name of every later block.</text></svg><figcaption>Three requests, each with three full blocks. Request 2 has the same first 32 tokens as request 1, so its first two block names match and those blocks are reused. Request 3 differs only in its first token, so every one of its names differs and nothing is reused.</figcaption></figure>

Request 2 has 49 tokens, and its first 32 are found. They fill two blocks, so only 17 tokens are left to compute.

Now suppose a prompt has 48 tokens and **all** of them are found. There is one catch. The cache stores keys and values, but the first word of the answer needs the model's output for the last prompt token. So at least that token must run again. Only whole blocks are reused, so the engine reuses 32 tokens and computes the last 16 again.

The rule: reuse as many matching blocks as possible, but leave at least one token to compute.

$$
n_{\text{prefill}} = n - B \times \min\left(m, \left\lfloor \frac{n-1}{B} \right\rfloor\right)
$$

$$n$$ is the length of the prompt and $$m$$ is the number of blocks that were found. The second term in the $$\min$$ is the number of full blocks before the last token. For the two prompts: 49 − 16 × min(2, 3) = 17, and 48 − 16 × min(3, 2) = 16.

Request 3 shows why the name must include the block before it. Its second block has the same 16 tokens as request 1's second block. But its keys and values can differ. After the first layer, attention has mixed earlier tokens into each position, so a different start can change them. Reusing that block could give wrong answers, and the chained name prevents it.

### What it saves

I [measured the reuse](llm-inference-5-sglang-vs-vllm.md#measured-on-a-real-model) on a small model, Qwen2.5-0.5B. Random tokens stood in for a system prompt of 2,048 tokens and a question of 64. This is the time of the model alone, in PyTorch, up to the scores for the next token. Neither vLLM nor a queue or a network was part of it.

| | Prefill time (median of 9 runs) |
|---|---|
| full prefill of prompt + question | 100.4 ms |
| system prompt reused from cache, prefill only the question | **13.2 ms** |

That is **7.6 times faster**, and the output scores of the two runs are identical. It is the same arithmetic, done once instead of twice. Prefix caching saves only this part of the wait. If most of the time goes into writing a long answer, the total changes little.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="Request 1 computes keys and values for the system prompt and its question: 100.4 milliseconds of prefill. Request 2 reuses the stored ones of the system prompt and computes only its own question: 13.2 milliseconds of prefill."><text class="sk-t sk-b" x="16" y="32" font-size="22" text-anchor="start">request 1 computes everything</text><path class="sk-f2" d="M26 50L332 50Q344 50 344 62L344 110Q344 122 332 122L26 122Q14 122 14 110L14 62Q14 50 26 50Z"/><path class="sk-l2" d="M24.4 49 C88.6 51.8, 148.5 51.6, 330.8 49 M25.6 49.9 C132.2 52.6, 240.4 52.6, 332 49.4 M332 50 C339.1 48.6, 343.7 53.7, 344.5 63.7 M332.7 50.6 C342.4 49.5, 344.5 53.7, 344.7 64.2 M344 63.9 C344.7 78.7, 345.3 91.8, 343.6 112 M343.3 62.1 C342.9 75.4, 344.2 87, 344.4 110.9 M344 110 C342.6 117.7, 339.1 121.9, 330.7 124.2 M345.3 110.6 C342.9 116.7, 337.5 123, 329.7 119.7 M332.1 121.6 C221 124.3, 107.5 123.1, 27.6 122.9 M331.3 122.7 C258.2 121.1, 183.5 121.4, 26.7 121.9 M26 122 C19.6 123.8, 16 117.5, 12.3 108.6 M27.5 120.3 C18.5 124.1, 13 119.1, 16.3 111.2 M13.6 111.7 C16.1 92.3, 15.7 80.1, 14.4 63.3 M13.5 108.9 C13.2 91.5, 13.7 74.7, 14.3 62.6 M14 62 C14.7 55.7, 18.5 48.4, 27.3 48 M14.8 63.6 C15.5 53.3, 18.8 50.8, 27.6 51.7 M26 50 C26 50, 26 50, 26 50 M26 50 C26 50, 26 50, 26 50"/><text class="sk-t sk-b" x="179" y="80" font-size="20" text-anchor="middle">system prompt</text><text class="sk-t sk-cq" x="179" y="105.6" font-size="19.5" text-anchor="middle">2,048 tokens</text><path class="sk-f2" d="M364 50L438 50Q450 50 450 62L450 110Q450 122 438 122L364 122Q352 122 352 110L352 62Q352 50 364 50Z"/><path class="sk-l2" d="M364.9 51.9 C378.2 48.6, 395.3 49.6, 437.6 51.3 M363.8 49 C392 49, 418.5 50.6, 438.4 48.9 M438 50 C447.8 48.1, 450 52.7, 450.9 60.5 M437.8 50.4 C444.8 51.2, 448.8 54.7, 451.1 63.4 M450.3 60.1 C448.7 74, 450 85.4, 448 112 M450.3 62.3 C450.2 73, 449.4 82.2, 449 109.9 M450 110 C450.7 116, 444.6 124.1, 436.8 121.7 M451.1 108.5 C451.3 118.3, 445.7 122.1, 437.9 124 M436.6 122.4 C409.5 121.6, 379.6 123.4, 366.2 123.7 M438.6 123 C418.2 122.6, 396.1 122.1, 364 121.9 M364 122 C358.1 121.9, 354 115.9, 353.5 108.1 M362.3 120.4 C356.9 123.3, 351.9 118.9, 350.6 108.8 M350.6 108.5 C351.9 96.7, 352.7 81.2, 352.8 63.8 M352.2 109.5 C351.9 96.2, 351.2 83.3, 351.9 61.2 M352 62 C353.1 51.8, 357.6 49.1, 362.6 49.9 M353.2 62.9 C353.4 52.1, 355.1 48.4, 364 49.5 M364 50 C364 50, 364 50, 364 50 M364 50 C364 50, 364 50, 364 50"/><text class="sk-t" x="401" y="92.8" font-size="20" text-anchor="middle">question</text><text class="sk-t sk-b" x="522" y="82" font-size="23" text-anchor="middle">100.4 ms</text><text class="sk-t sk-cq" x="522" y="108" font-size="19.5" text-anchor="middle">of prefill</text><path class="sk-l1" d="M178.7 128.7 C180.5 132.7, 178.1 141.3, 179.9 159.5 M179.2 128.4 C178.9 139.8, 179.8 153.3, 179.9 160.9"/><path class="sk-l1" d="M178.4 159.9 C177.1 158.4, 176.4 155.8, 171.5 149.6 M179.2 159.9 C177.3 157.3, 176 155, 172 149.1"/><path class="sk-l1" d="M179.6 159.5 C180.5 158.1, 182.3 155.9, 185.4 149 M179.3 160.4 C180.9 157.7, 182.6 155, 185.6 149"/><text class="sk-t sk-c1" x="196" y="152" font-size="19.5" text-anchor="start">keep its blocks</text><path class="sk-f1" d="M26 166L332 166Q344 166 344 178L344 212Q344 224 332 224L26 224Q14 224 14 212L14 178Q14 166 26 166Z"/><path class="sk-l1 sk-hatch" d="M17.3 168.7 C17.3 168.7, 17.3 168.7, 17.3 168.7 M17.3 168.7 C17.3 168.7, 17.3 168.7, 17.3 168.7 M15 181.3 C18.1 177.5, 22.3 176.4, 30.6 169.7 M17.8 183.6 C21 178.2, 26.3 173.3, 28.1 168.6 M15.6 194.4 C22.9 188.2, 31.9 178.3, 42.8 168.2 M16.5 196.4 C24.7 186.7, 35.3 176.5, 41.6 168.9 M18.1 209.7 C28.8 198.7, 36.8 187.7, 51.9 167.1 M17.5 209.5 C25.1 200.9, 34.9 188.9, 52.3 168 M19.1 223.7 C30.2 209, 40.7 193.6, 63.8 169.1 M18.2 220.9 C30.2 210.9, 40.1 197.5, 63.8 168.7 M29.9 222.6 C47.7 204.1, 66.5 184.6, 76.2 168.7 M31.8 221 C44.1 208.4, 55 194.2, 76.1 169.8 M44.4 222.4 C55.2 209.5, 64.4 196, 86.8 169.1 M42.4 222.2 C54.2 207.3, 66.9 193.3, 89 168.8 M56.7 220.3 C66.1 210, 75 198.8, 98.2 170 M54.9 221.8 C68.5 204.3, 83.7 188.9, 99.9 168.5 M68.3 220.4 C81.5 206.9, 95.2 191.5, 111.6 168.4 M66.3 221.4 C81.7 204.2, 97.5 186.9, 112.2 168.4 M78.7 220.2 C94.9 205.9, 108.5 188.8, 123.1 167.1 M78.5 222.9 C92.2 204.8, 107.7 188.4, 125.3 168.9 M88.7 221.1 C107.5 200.2, 126.4 183.6, 135.4 167.6 M89.7 221.3 C101.6 209.8, 111.8 197.1, 136.4 168.6 M100.9 223.4 C122.2 203.7, 138 179.9, 148.8 169.7 M103.4 220.6 C116.7 204.3, 132.2 187.7, 148.9 169.4 M114 223.4 C129.6 204, 143.7 184, 160.8 168.6 M113.6 221.9 C123.8 211.2, 133.1 201.5, 160.7 168.9 M126.5 222.6 C144.3 205.4, 156.7 185.3, 173.2 168.1 M125.5 222.3 C144.8 200.5, 161.8 179.2, 170.8 168.2 M136.5 223.5 C157.6 202.5, 175.8 181.9, 184.1 168.3 M137.7 221.9 C148.6 210, 157.8 199.3, 184.1 170 M149 222.2 C166.8 202.4, 183 181.4, 195.5 170.5 M150.7 221.7 C165.3 203.5, 181.5 184.3, 196.4 169.6 M163.6 221.3 C172.7 211.3, 186.3 194.1, 208 168.8 M161.2 221 C173.4 208.7, 186.3 195.2, 209 168.1 M172.5 222.3 C183.3 208.7, 195.4 198.1, 221.5 167.9 M175 221.4 C183.6 210, 193.8 199.2, 219.7 169.1 M187.3 221.7 C198 205.3, 214 188.7, 230.2 170 M187 221 C198.2 207.1, 212.3 191.9, 230.6 170 M198.7 219.3 C209.3 204.6, 223.4 193.2, 243.3 167.4 M198.2 221.4 C213.6 202, 229.7 184.3, 242.4 168.6 M207.9 223.3 C228 200.9, 243.1 179.8, 254.5 168.2 M210.6 221.4 C226.5 201.3, 246.2 180.1, 256 169.3 M220.1 220.7 C239 204.6, 253.3 185.2, 267.7 167.3 M221.2 221.4 C238.8 201.2, 255.4 182, 267.3 169.7 M231.9 220.8 C246.3 204.7, 259.7 193.5, 278 168.5 M232.9 221.2 C248.8 202.8, 265.3 185.3, 278.6 168 M243.7 221.4 C258.2 206.7, 271.9 192.8, 290.4 166.7 M246.3 221.2 C254.5 209.5, 264.7 198.9, 292.3 169.5 M258.7 222.4 C266.5 208.2, 277.8 200.8, 301.5 170.3 M258.6 221.7 C274 200.7, 292.3 181, 303.8 170.2 M270.2 221.1 C281.7 205.9, 296.9 188.2, 315.6 167.1 M270.5 220.2 C279.5 211.1, 289 200.3, 314.3 169.3 M283.1 221.5 C293.2 205.9, 307.6 188.7, 327.7 168.5 M280.5 221.6 C292.8 209, 304 195.6, 327.3 168.9 M295 222.2 C307.5 205.4, 321 192.1, 340 170.4 M292.1 221.9 C306.4 207.7, 319.1 193, 339.9 170 M305.6 220.5 C318.2 207.8, 329.8 192.2, 342.4 178.9 M305.5 221.7 C318.6 206.4, 331.1 190.9, 340.9 179.1 M315.3 222.8 C326.5 214, 332.3 203.2, 340.8 195.2 M317.3 221 C324 212.6, 333 203.6, 340.5 193 M329.1 222.3 C330.9 219.1, 336.5 213, 341.4 208.5 M329.1 220.4 C333.7 215.6, 338.1 210.5, 341.4 208.6"/><path class="sk-l1" d="M25.3 166.4 C87.1 163.4, 149 165.3, 333.3 166.9 M25.7 165.6 C110.7 167.6, 195.2 166.5, 332.4 165.8 M332 166 C342.1 166, 345.4 168.1, 342.4 178 M332 165.2 C340.9 165.7, 344.2 170.8, 342.3 175.6 M345.8 179 C344.6 186.2, 345.1 195.4, 342.7 213.9 M344.8 177 C343.4 191, 343.6 204, 345 211.4 M344 212 C345.9 218.7, 340.8 223.8, 331.4 224.3 M344.5 213.2 C341.9 218.3, 340.4 224.5, 332.7 222.6 M331.8 224.3 C238.7 221.6, 143.2 222.9, 27.6 223.9 M331.8 224.7 C255.2 225, 179.7 224.7, 25.7 224.4 M26 224 C18.4 223, 15.8 218.5, 14 211.9 M25.6 222.7 C16 226.4, 13.5 219.9, 14.7 214.2 M11.9 212 C13.2 202.3, 15.6 191.3, 12.3 177.9 M13.4 212.5 C13.7 203.4, 13.7 195.9, 13.9 177.2 M14 178 C12.8 170.6, 15.9 164.2, 24.6 166.6 M13 179.7 C14.7 172.3, 18.8 167.6, 28.2 164.2 M26 166 C26 166, 26 166, 26 166 M26 166 C26 166, 26 166, 26 166"/><text class="sk-t sk-b" x="179" y="201.8" font-size="20" text-anchor="middle">stored blocks</text><path class="sk-l1 sk-thick" d="M176.8 283.4 C181.1 271.3, 177.4 264.3, 177.8 229.4 M178.9 284.8 C178.2 268.3, 179.4 252.2, 180 229.5"/><path class="sk-l1" d="M179.3 229.4 C180 232.8, 181.5 233.7, 185.7 241.9 M179.1 230 C181.4 233.6, 183.1 237, 185.4 240.9"/><path class="sk-l1" d="M178.9 230.6 C178 232.5, 176.7 233.8, 172.8 241.2 M179.2 229.7 C176.7 233.8, 174.5 238, 172.2 240.8"/><text class="sk-t sk-c1" x="196" y="266" font-size="19.5" text-anchor="start">point at them</text><path class="sk-f0" d="M26 290L332 290Q344 290 344 302L344 350Q344 362 332 362L26 362Q14 362 14 350L14 302Q14 290 26 290Z"/><path class="sk-l0 sk-dash" d="M24.9 290.3 C86.1 291.4, 147.2 290.5, 330.8 288.9 M26.8 290.4 C136.7 291.8, 247.7 292, 332.1 290.6 M332 290 C339.7 287.9, 342.1 292.5, 343.9 302.3 M333 288.3 C341.5 291.6, 342.4 293.9, 344.1 301.5 M342.6 300.9 C345.3 313.9, 344.2 321, 345 351.8 M344.4 301.7 C343.8 320.5, 344.7 340.9, 344 349.9 M344 350 C345.1 359.1, 339 361.7, 331.9 361 M343.9 351.6 C346.4 357.7, 339 363.8, 331.4 362.9 M330.5 361.6 C271.9 361.4, 210 360.2, 27.5 363.3 M331.6 362.6 C213.5 363.3, 95.1 363.5, 26.1 362.8 M26 362 C16.2 362, 15.7 358.7, 13.7 347.9 M25.9 361 C17.7 361.3, 12.2 357.1, 15.2 347.8 M12.3 350.3 C14.5 335.3, 12.9 314.9, 13.8 303.9 M14 350.8 C13.9 337.7, 13.6 323.2, 14.4 302.5 M14 302 C14.5 292.5, 20 291.1, 27.3 289.4 M14.7 300.9 C14.1 291.6, 17.1 292, 26.9 289.2 M26 290 C26 290, 26 290, 26 290 M26 290 C26 290, 26 290, 26 290"/><text class="sk-t sk-cq" x="179" y="332.8" font-size="19.5" text-anchor="middle">reuse them</text><path class="sk-f2" d="M364 290L438 290Q450 290 450 302L450 350Q450 362 438 362L364 362Q352 362 352 350L352 302Q352 290 364 290Z"/><path class="sk-l2" d="M365.6 289.3 C379.1 288.2, 393.5 288.1, 437.7 291.2 M363.3 289.7 C393.4 288.9, 421.5 288.6, 438.6 290.6 M438 290 C444 291.8, 448.4 296, 450.3 303.5 M438.2 288.1 C443.9 288.3, 451.7 294.9, 450.6 300.8 M448.9 301.5 C449.3 318.8, 448.9 333.8, 449.3 351.8 M449.2 301.8 C449.8 318.2, 448.7 336.1, 450.8 349 M450 350 C448.7 357.4, 444.5 363.9, 438 362.9 M449.8 349.5 C449.7 359.3, 447.2 362.9, 439.6 362.2 M438.7 362.3 C422.4 362.8, 406.7 364.6, 366.1 359.9 M439 362.9 C422.2 362.5, 405.5 362, 363.2 361 M364 362 C354.7 360.1, 353.7 357, 350.5 351.7 M365 361.1 C356.2 360.5, 351.2 356.9, 349.6 350.5 M353.7 351.5 C350.3 335.3, 349.9 320.4, 352.2 300 M352.7 349.2 C351.3 332.8, 351.9 312.5, 352 301.1 M352 302 C352.9 293, 354.6 291.8, 362.6 291.4 M353.1 300.2 C351.9 295.5, 358.4 289.6, 363.3 291.9 M364 290 C364 290, 364 290, 364 290 M364 290 C364 290, 364 290, 364 290"/><text class="sk-t" x="401" y="332.8" font-size="20" text-anchor="middle">question</text><text class="sk-t sk-c3 sk-b" x="522" y="322" font-size="23" text-anchor="middle">13.2 ms</text><text class="sk-t sk-cq" x="522" y="348" font-size="19.5" text-anchor="middle">of prefill</text><text class="sk-t sk-b" x="16" y="390" font-size="22" text-anchor="start">request 2 computes only its question</text></svg><figcaption>In short: the keys and values of the common start are computed once. Request 2 still uses them in attention, but it computes new ones only for its question. The times are for the model alone.</figcaption></figure>

What happens to cached blocks when memory gets tight? When a request finishes or is stopped, it gives up its blocks, and their reference counts go down. Blocks with a count of 0 go to the free pool. Full ones keep their names and contents there until they are overwritten. If a new request matches them, they come back out of the pool.

When a request needs a block, vLLM normally takes free blocks without saved contents first, then the saved one used least recently. So the cache costs no memory that anyone else needs.

> [!NOTE] In the engine today
> Automatic prefix caching is **on by default**. The hash is SHA-256. It also takes in the name and path of a [LoRA adapter](inference-multi-lora.md#many-fine-tunes-one-base-model-multi-lora-serving), if the request uses one. A service can add a **cache salt**, a value that keeps groups of users apart: only requests with the same salt share blocks. For a model like Llama, matching works in whole blocks. With 64-token blocks, a shared start of 50 tokens is therefore never reused.

> [!TAKEAWAYS]
> - Two block tables can point at one physical block. A reference count says how many do. In the paper's design, a shared block is copied before somebody writes into it. Current vLLM shares full blocks, which it finds by name.
> - The name of a full block is a hash of its tokens and of the name before it. So equal names mean an equal text from the start.
> - vLLM reuses the longest matching run of full blocks, and always computes at least the last prompt token again.
> - On a small model, reusing 2,048 cached tokens cut the prefill from 100.4 ms to 13.2 ms. For one request alone, it does not make the writing faster.

**Check yourself**

<details>
<summary>A prompt has 100 tokens, a block holds 16, and 4 matching blocks are found. How many tokens must be computed?</summary>

At most ⌊99 ÷ 16⌋ = 6 blocks could be reused, and 4 were found. So 100 − 16 × 4 = 36 tokens are left.

</details>

<details>
<summary>You put the current time at the very start of every system prompt. What happens to the prefix cache?</summary>

The first block changes each time, so its name changes, and every later name with it. Nothing is reused. Put text that changes at the end.

</details>

<details>
<summary>Does a full prefix cache take memory away from running requests?</summary>

No. Blocks that no running request uses are in the free pool and only keep their contents. When a request needs a block, vLLM normally gives out empty ones first, then the saved one used least recently.

</details>

<details>
<summary>The small examples of this page, as printed by p3_paging.py</summary>

The script `code/writings/llm-inference/p3_paging.py` works them out. This is the matching part of its output:

```text
== 7. Copy-on-write: two samples of one 20-token prompt (block size 16)
after prefill: tables {'sample 1': [7, 1], 'sample 2': [7, 1]}, ref counts {7: 2, 1: 2}, blocks stored 2 (without sharing: 4)
sample 1 writes token 21: block 1 is shared (ref 2), copy it to block 3, ref of 1 -> 1
sample 2 writes token 21: block 1 has ref 1, write in place
now: tables {'sample 1': [7, 3], 'sample 2': [7, 1]}, ref counts {7: 2, 1: 1, 3: 1}, blocks stored 3

== 8. Prefix caching: each full block is named by a hash of its tokens and of the block before it
request 1: 50 tokens, full-block hashes ['9266d336', 'e9d16e46', 'df7fc873'], reused from cache 0 blocks = 0 tokens, prefill 50 tokens
request 2: 49 tokens, full-block hashes ['9266d336', 'e9d16e46', '3953b78c'], reused from cache 2 blocks = 32 tokens, prefill 17 tokens
request 3: 50 tokens, full-block hashes ['5b33b966', '255d9ee6', '9925b8e7'], reused from cache 0 blocks = 0 tokens, prefill 50 tokens

tables [7, 3] and [7, 1]: 4 entries, 3 blocks
```

</details>

## References

1. W. Kwon et al. [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180). SOSP 2023.
2. vLLM documentation: [Automatic prefix caching design](https://docs.vllm.ai/en/stable/design/prefix_caching/).
3. vLLM source, v0.32.0: [cache configuration](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/config/cache.py) (prefix caching is on by default), and v0.36.0: [the values in a block name](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/kv_cache_utils.py).

**Next:** [Running vLLM](inference-running-vllm.md). It puts all the pieces into one loop, and shows what to do when the memory is full.

