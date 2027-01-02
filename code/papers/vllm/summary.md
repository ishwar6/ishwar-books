---
title: "The Whole Paper on One Page: Serving a Language Model with Paged Memory"
label: Summary
order: -1
description: "The vLLM paper from start to end in one sitting: why memory limits a chat server, how small blocks and a table fix it, one drawing of the whole system, the results in one table, and the limits."
covers: "The whole paper, §1 to §10"
date: 2027-01-02
tags: [vllm, llm-serving, kv-cache, pagedattention, gpu-memory, summary]
---
Forty people ask a chatbot something at the same moment. One GPU must answer. It could compute for all forty, and still it serves seven and lets the rest wait. Its memory is full. Look inside the part that is kept for the requests, and you find that most of it is empty.

This page tells how the vLLM paper found that empty space, and what it did with it.

## The paper in five sentences

1. To write text, a language model keeps growing notes for each request, the **KV cache**, and they decide how many requests fit on a GPU.
2. Older servers booked one long piece of memory for each request, so only 20% to 38% of that memory held real notes.
3. **PagedAttention** cuts these notes into small blocks that can lie anywhere, and a table finds them, as an operating system does with pages.
4. The server **vLLM** is built around it: blocks are taken only when needed, shared between answers, and given back when memory runs out.
5. With the same model and the same speed for each user, it serves 2 to 4 times more requests than the systems before it.

## The problem: notes that grow, and nobody knows how far

A language model writes one **token** at a time, a word or a piece of a word. For each new token, it looks back at all earlier ones. This looking back is called **attention**. The new token brings a **query**, a list of numbers that says what it looks for. Every earlier token has a **key** to compare with, and a **value** to take along.

The keys and values of old tokens never change. So the model computes them once and keeps them. That is the **KV cache**.

How large is it? Each layer of the model keeps one key and one value for each token. Each of them has as many numbers as the model is wide:

$$
\text{bytes per token} = 2 \times \text{width} \times \text{layers} \times 2
$$

The first 2 is for the key and the value. The last 2 is the bytes of one number. OPT-13B, a model with 13 billion parameters, is 5,120 numbers wide and has 40 layers. So one token takes $$2 \times 5{,}120 \times 40 \times 2 = 819{,}200$$ bytes, or 800 KB. An answer can have up to 2,048 tokens together with its question, and that is 1.68 GB for one request.

Now fill a GPU with 40 GB. The model itself takes 26 GB. About 12 GB are left for caches, room for 14,648 tokens. (The paper says 15.7K, because it counts a GB as $$2^{30}$$ bytes.) If each request books the full 2,048, then 7 requests fit.

Seven is a small number for a GPU. A GPU is fast at arithmetic and slow at reading its own memory. For each step it must read all the **weights**, the numbers that the model learned in training. That takes the same time for one request as for many. So a server wants a large **batch**: many requests in each step. Here memory says no.

{{FIG:p1_bound|One request or 64: the weights are read once in both cases. A larger batch shares this cost, so the GPU writes more tokens in the same time.}}

**Read more:** [The KV Cache](background-the-kv-cache-and-paging.md) works attention by hand. [How Large Is the KV Cache?](vllm-how-large-is-the-cache.md) checks the formula on a real model.

## What was wrong: one long piece for each request {§3.1}

Why would a request with 30 tokens book room for 2,048? Ordinary attention code expects all keys of a request side by side. The piece cannot grow later, because another request may stand right behind it. And nobody knows how long the answer will be. So older servers booked the longest case.

Take two requests from the paper's Figure 3. One books 2,048 slots and the other 512, where a **slot** is the room for one token. In the end they hold 11 and 5 tokens. So 2,560 slots are booked, and 16 are ever used.

The paper names three kinds of waste:

- **Reserved** slots wait for a later token of the same request. They will be used, but until then nobody else can have them.
- **Internal fragmentation** is the part of a piece that its request never fills.
- **External fragmentation** is free space between pieces, too small for the next piece.

There is a fourth loss. If one user asks for three answers, each answer stores its own copy of the same question.

The authors measured what was left. In three versions of an older system, Orca, only 20.4%, 26.8% and 38.2% of the cache memory held real tokens. The last version even knew the length of every answer in advance, which no real server can. But it booked the full length from the start, and the part that hands out memory rounded each piece up to a power of two.

**Read more:** [Three Kinds of Waste](vllm-three-kinds-of-waste.md) counts Figure 3 slot by slot.

## Idea 1: blocks and a table {§4.1, §4.2, §4.3}

**The problem.** A request needs room that can grow, and no free space should be useless.

**The idea.** Cut the whole cache memory into **blocks** of one size, for example 16 tokens each. A request gets one block, and a second one only when the first is full. The blocks may lie anywhere. A short list for each request, its **block table**, says which blocks it has, and in which order.

Your computer does the same with programs. It cuts memory into **pages**, and a table says where each page is. Think of blocks as pages, tokens as bytes, and requests as programs.

Finding a token takes one division and one look at the table. With blocks of $$B$$ tokens, token $$t$$, counted from 0, sits here:

$$
\text{slot} = \text{table}\left[\lfloor t / B \rfloor\right] \times B + (t \bmod B)
$$

The first part finds the block, and the last part is the place inside it. Try the paper's own example: blocks of 4, and the table 7, 1, 3. Token 9 is in the third block of the request, at place 1, because $$9 = 2 \times 4 + 1$$. The table says that this block is number 3. So the slot is $$3 \times 4 + 1 = 13$$.

{{SCENE:pp_vl_pool|Two requests, A and B, share nine blocks of four tokens. Each takes a new block only when its last one is full. When A ends, a new request C takes any free blocks, in any place. Nothing has to move.}}

**What it changed.** There are no gaps, because any free block fits any request. And a request can waste only the empty end of its last block: at most $$B - 1$$ slots, which is 15 for blocks of 16. In the paper's test, vLLM kept 96.3% of the cache memory filled with real tokens.

**Read more:** [The Block Table](vllm-the-block-table.md) follows one request through it, step by step.

## Idea 2: attention that follows the table {§4.1}

**The problem.** Attention code can no longer run straight through the keys. They lie in pieces.

**The idea.** Attention is a sum over all earlier tokens. A sum can be grouped in any way, so we can group it by block. First compare the query $$q$$ with each key $$k_t$$, which gives a score $$s_t$$. Then turn the scores into attention weights, which add up to 1 and are not the weights of the model:

$$
a_t = \frac{e^{s_t}}{\sum_{\text{blocks}} \; \sum_{u \,\in\, \text{block}} e^{s_u}}, \qquad s_t = \frac{q \cdot k_t}{\sqrt{d}}
$$

Here $$a_t$$ is the weight of token $$t$$, and $$d$$ is the length of a key. The top uses only the token itself. The bottom is one number for all blocks together: each block adds up its own exponentials, and then these sums are added.

A small case: block 1 holds the scores 0.693 and 0, and block 2 holds one score, 0. The exponentials are 2, 1 and 1. The block sums are 3 and 1, so the bottom is 4. The weights are 0.5, 0.25 and 0.25. One long list gives exactly the same.

The answer is then the sum of all values, each multiplied by its weight. This sum can be grouped by block too.

Turning scores into weights that add up to 1 is called **softmax**. The mistake to avoid is a separate softmax in each block. Block 1 would then give 0.67 and 0.33, and block 2 would give its only token the full weight 1.

{{FIG:p3_softmax|The three moves of attention over blocks, on another small example. Each block computes its own scores and its own sum. Only the sums meet, in one shared bottom. Then each block adds its part of the answer. The page The KV Cache gives its keys and values.}}

**What it changed.** The answer of the model stays the same. In our test on a small model, the results agreed with ordinary attention to $$7.7 \times 10^{-7}$$, which is rounding. The price is the look at the table: the attention step on the GPU takes 20% to 26% longer. The other steps do not change.

**Read more:** [Attention, Block by Block](vllm-attention-block-by-block.md) derives the paper's Equation 4.

## Idea 3: two tables, one block {§4.4}

**The problem.** Three answers to one question need the keys and values of this question, and these are the same for all three.

**The idea.** Let several tables name the same block. Each block gets a counter, the **reference count**: how many tables point at me? A block becomes free for others only when its count is 0.

What if an answer must write into a shared block? Then it first gets its own copy of this one block, and the count of the old block goes down by one. This is **copy-on-write**. Full blocks are never written again, so they stay shared.

{{FIG:p4_cow|Two answers share the blocks of one question. The first answer wants to write into block 1, so it gets a copy, block 3. The count of block 1 falls from 2 to 1, and the second answer writes into it directly.}}

How much does this save? Divide the blocks that were saved by the blocks that would be needed without sharing:

$$
\text{saving} = \frac{\text{blocks without sharing} - \text{blocks with sharing}}{\text{blocks without sharing}}
$$

Say a question has 40 tokens, blocks hold 16, and 4 answers have each written 10 tokens. Each answer then needs 4 blocks, 16 in all. Two blocks of the question are full and can be stored once. So sharing needs $$2 + 4 \times 2 = 10$$ blocks. The saving is $$6 / 16 = 37.5\%$$.

**What it changed.** The same trick carries three ways to use a model:

- **Several answers** share the question. The paper saves 6.1% to 9.8% with short questions, and 16.2% to 30.5% with long ones.
- **Beam search** keeps a few best drafts and continues only these. The drafts also share parts of their text, so it saves 37.6% to 66.3%.
- **A shared prefix** is a long instruction in front of every user's question. It is stored once and computed once.

**Read more:** [Many Answers, One Prompt](part-4-sharing-scheduling-and-many-gpus.md) and [Beam Search and Shared Prefixes](vllm-beam-search-and-shared-prefixes.md).

## Idea 4: a plan for the day when memory is full {§4.5}

**The problem.** vLLM does not book ahead. So all running answers can grow at once, and then no block is free.

**The idea.** First come, first served. The request that arrived last must stop, and it gives back *all* its blocks. Half of them would be of no use to it: attention reads every block at every step.

Later it comes back in one of two ways:

- **Swapping:** copy its blocks to the memory of the CPU, and back again later.
- **Recomputation:** throw the blocks away. The tokens that it wrote are still known. So the question and the written part go through the model again as one long question.

Which one is faster? For swapping, a simple estimate is enough:

$$
t_{\text{swap}} \approx \frac{\text{bytes}}{\text{speed of the connection}} + \text{number of copies} \times t_{\text{start}}
$$

Each block needs its own copy, and each copy has a fixed cost $$t_{\text{start}}$$ before the first byte moves. At 20 GB a second, 100 MB take 5 ms. If one start costs 0.05 ms, 10 copies add 0.5 ms, and 1,000 copies add 50 ms. This is one way, and the blocks must also come back.

So small blocks make swapping slow, and there recomputation wins, because it does not care about the size of a block. In the paper, swapping wins for large blocks.

**What it changed.** A server can promise more memory than it has, and every request still gets its full answer. In the paper, both ways perform about equally for blocks of 16 to 64 tokens.

**Read more:** [When Memory Runs Out](vllm-when-memory-runs-out.md) simulates 356 such stops.

## Idea 5: one table for many GPUs {§4.6, §5}

**The problem.** OPT-175B has 346 GB of weights. No single GPU of the paper holds it.

**The idea.** Cut each layer, not the list of layers. Attention works with several **heads** side by side, small units with their own queries, keys and values. Each GPU takes some of the heads. At the end of attention, their results are added:

$$
o = h_1 W_1 + h_2 W_2
$$

Here $$h_1$$ and $$h_2$$ are the results of the heads on GPU 1 and GPU 2. $$W_1$$ and $$W_2$$ are the matching parts of the last weight matrix. With $$h = (1, 2)$$ and weights 3 and 4, the GPUs compute 3 and 8, and the sum is 11, as on one GPU. The rest of the layer is split and added in the same way.

**What it changed.** Every GPU sees all tokens, but only its own heads. So block number 26 means the same tokens on every GPU, and one table is right for all. The GPUs never need to talk about memory.

**Read more:** [One Model on Many GPUs](vllm-one-model-on-many-gpus.md) checks it on a real layer. [The Kernels and Three Small Calls](vllm-kernels-and-three-calls.md) reads how vLLM makes blocks fast on a GPU.

## How the ideas fit together

One step of the server gives one new token to each running request. Follow it in the drawing.

{{FIG:rks_system|The whole system in one drawing. The scheduler picks the requests, and the manager finds a block for each new token. The GPUs follow the tables and write one token for each request. Then the circle starts again. When no block is free, the newest request leaves its blocks and comes back later.}}

1. The **scheduler** picks who takes part: running requests first, then new ones while they fit. It does this at *every* step, an idea from the system Orca. So nobody waits for the longest answer in the batch.
2. The **KV cache manager** finds a place for each new token. It takes a new block if the last one is full, and copies a block if it is shared.
3. The **GPUs** get the tokens and the tables, run the model, and return one token for each request.
4. Requests that are finished give back their blocks, and waiting requests can take them in the next step.

Every idea feeds the next. Blocks leave no gaps, so more requests fit. More requests make a larger batch. A larger batch shares the cost of reading the weights, and so the server writes more tokens each second.

## The results in one table {§6, §7}

The test sends requests at a growing rate and watches the **normalized latency**. For each request, this is the time from arrival to the last token, divided by the length of the answer. The paper's charts show the mean over all requests. Below some rate, this number stays small. Above it, a queue grows without end. This rate is the capacity of the server.

There are two sets of requests. **ShareGPT** has long chats, and **Alpaca** has short instructions. **Orca (Oracle)** is the version of the older system that knows each answer's length. **Orca (Max)** books 2,048 slots for everybody, and **Orca (Pow2)** up to twice the answer. **FasterTransformer** is an older engine with fast GPU code, but it does not change its batch at every step.

| What was measured | vLLM | Compared with |
|---|---|---|
| Cache memory that holds real tokens | 96.3% | Orca: 20.4% to 38.2% |
| Requests running at once, OPT-13B, ShareGPT | 30.42 | Orca (Oracle): 13.62, Orca (Max): 7.00 |
| Request rate at the same latency, ShareGPT | 1.7 to 2.7 times higher | Orca (Oracle) |
| Request rate at the same latency, ShareGPT | 2.7 to 8 times higher | Orca (Max) |
| Request rate at the same latency, OPT-13B, Alpaca | 1.3 times higher | Orca (Oracle) |
| Shared instruction of 341 tokens, LLaMA-13B | 3.58 times as many requests a second | Orca (Oracle) |
| Chat with a long history | 2 times the request rate | all three versions of Orca |
| Time of the attention step on the GPU | 20% to 26% longer | FasterTransformer |

{{FIG:rks_result|The result in one picture, for OPT-13B on long chats. The dots are requests that run at the same time, in the same memory. The numbers are from the paper's Figure 13, and the dots are rounded.}}

Read the table with care in three places.

- **Who is the rival?** The largest factor of the paper, 22, is against FasterTransformer, which also keeps each batch together until its longest answer ends. Against the best possible Orca, the factor is 1.7 to 2.7 on long chats. On short instructions, it is 1.3 with OPT-13B.
- **Who built the rival?** Orca was not public. The authors wrote their own version and assumed how it gives out memory.
- **When does the gain shrink?** With OPT-175B, much memory and short requests, Orca (Oracle) and Orca (Pow2) also fit enough requests. Then arithmetic is the limit, and saved memory helps little.

Our own small simulation shows the same order of the systems. With real request lengths, it runs 37.54 requests at once with blocks and 14.91 with Orca (Oracle). With step times from our laptop, it gives only 1.3 times the tokens a second, because a larger batch makes each step slower. And in a small engine that we built, blocks finished 64 short requests 3.4 times faster than fixed pieces of 512 slots.

**Read more:** [Latency Against Load](vllm-latency-against-load.md) and [Why It Is Faster](vllm-why-it-is-faster.md).

## Limits, and what the paper does not show {§7, §8}

- **The block size is a compromise.** Small blocks are slow to read, and large ones stay half empty. The paper takes 16 tokens and finds 16 to 128 good for long chats. For short requests, large blocks hurt.
- **Paging is not for everything.** In training, the shapes are usually known in advance. Many other networks are limited by arithmetic. There, the table only costs time.
- **The traffic is made up.** The lengths are real, but the arrival times are random draws. Real users may come in larger waves.
- **The chat test keeps nothing between two messages.** Each new message reads the history again, up to its last 1,024 tokens.
- **One sentence does not fit its figure.** The text says that recomputation never costs more than 20% of swapping. The paper's Figure 19 shows about 40 ms against 33 ms at large blocks. So it fits only if you read it as "at most about 20% more".

We leave out the survey of related systems and the details of the GPU code. They are in the longer pages.

## What to remember

> [!TAKEAWAYS] The paper in seven points
> - **Memory is the limit.** Each running request keeps a key and a value for every token in every layer: 800 KB a token for OPT-13B.
> - **Booking ahead wastes it.** Only 20.4% to 38.2% of the cache memory held real tokens.
> - **Blocks and a table** fix this. Take a block when you need it, put it anywhere, and waste less than one block for each request.
> - **The answers do not change.** Attention is a sum, and the sum is only grouped by block.
> - **Counting and copying late** lets many answers share one question.
> - **When memory is full,** the newest request leaves completely, and comes back by a copy or by computing again.
> - **The gain is a larger batch:** 2 to 4 times more requests from the same GPU, if memory was the limit before.

## Check yourself

<details><summary>Why does a server not simply give each request exactly the memory it needs?</summary>

It does not know how long the answer will be. And an unbroken piece cannot grow when its neighbour is taken.

</details>

<details><summary>A request has 50 tokens and blocks hold 16. How many slots are wasted?</summary>

It needs 4 blocks, which is 64 slots. So 14 slots are empty, all in its last block.

</details>

<details><summary>Why may each block not use its own softmax?</summary>

The weights of all earlier tokens together must add up to 1. That needs one shared sum over all blocks.

</details>

<details><summary>Two answers share a block with a count of 2, and both want to write. How many copies are made?</summary>

One. The first writer gets a copy, and the count falls to 1. The second writer is then alone and writes in place.

</details>

<details><summary>vLLM makes attention slower. Why is the server faster?</summary>

Only one part of a step gets slower. In return, many more requests share each step: for OPT-13B on long chats, 2.2 to 4.3 times as many as with Orca.

</details>

## Where to go next

- **You want attention and paging from zero:** start with [The KV Cache](background-the-kv-cache-and-paging.md) and [Paging](vllm-paging.md).
- **You want to see where the memory goes:** read [Where the Memory Is Wasted](vllm-where-the-memory-is-wasted.md).
- **You want the heart of the paper:** read [PagedAttention](part-3-pagedattention.md) and the three pages after it.
- **You want to judge the results:** read [The Experiments](part-5-the-experiments.md) and [The Ablations and the Limits](vllm-ablations-and-limits.md).
- **You want to build it:** [Build It from Scratch](part-6-build-it-from-scratch.md) makes a small vLLM in 501 lines of Python.

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)
