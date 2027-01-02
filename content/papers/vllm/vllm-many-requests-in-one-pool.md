---
title: "Many Requests in One Pool, and the Size of a Block"
description: "Two requests share nine blocks, one leaves, and a third takes whatever is free. We prove that a request never wastes a full block, check it on 2,000 requests, and weigh small blocks against large ones."
part: 3.4
covers: "§4.3, Figure 7"
date: 2026-10-24
tags: [llm-serving, pagedattention, kv-cache, gpu-memory, block-table]
---
Two texts are being written at once, in one small memory. Their blocks lie mixed: one of A, one of B, one of A again. Then A is done and leaves. Who may take its places, and does anything have to move?

Nothing moves, and that is the point of this page. Each request finds its own **blocks**, pieces of memory for the keys and values of a fixed number of tokens, through its own **block table**. We also ask how large a block should be, because this one number decides both the waste and the speed.

## One step for many requests {§4.3}

> [!NOTE] What vLLM takes from Orca
> Orca (OSDI 2022) introduced iteration-level scheduling for Transformers. After every model step, finished requests leave the batch and new ones join. [Batching](vllm-batching.md) explains it. Orca still booked a contiguous chunk per request. vLLM keeps Orca's step-by-step batching and gives it blocks.

> [!PAPER] · §4.3 · page 6
> [![The paragraph on each decoding iteration, with allocates the physical blocks for the newly required logical blocks and concatenates all the input tokens highlighted](/img/papers/vllm/p3-iteration.png)](/img/papers/vllm/p3-iteration.png)
> [![The continuation in the next column, with as one sequence and uses the PagedAttention kernel to access highlighted](/img/papers/vllm/p3-iteration-2.png)](/img/papers/vllm/p3-iteration-2.png)
>
> **What it says:** in each decoding iteration, vLLM selects the sequences to batch, then "allocates the physical blocks for the newly required logical blocks". It "concatenates all the input tokens" of the iteration, all prompt tokens of new requests and the latest token of running ones, "as one sequence" and feeds it to the model. The model "uses the PagedAttention kernel to access" the earlier KV cache in its blocks.
>
> **What it means:**
>
> This is iteration-level batching, now with blocks. Before the step, the manager makes sure every running request has a slot for its next token. Then all the new tokens go through the model together, in one long row. The work that each token does alone, such as the feed-forward layers, runs on the whole row at once and uses the GPU well.
>
> Only attention is per request. Each token's query must meet its own request's keys and values, which sit in that request's blocks. The PagedAttention kernel gets every request's block table and follows each one.

Take four requests A, B, C and D. In one step, each of them adds one token. The model gets a row of 4 tokens and runs its big matrix products once for all of them. In attention, A's token reads A's blocks through A's table, and D's token reads D's blocks through D's table. The tables keep the requests apart, even though their blocks are mixed in one pool. If E now joins with a prompt of 7 tokens, the row has 4 + 7 = 11 tokens.

## The block size {§4.3}

> [!PAPER] · §4.3 · page 6
> [![The sentences on block size, with more positions in parallel and larger block size also increases memory fragmentation highlighted](/img/papers/vllm/p3-blocksize.png)](/img/papers/vllm/p3-blocksize.png)
>
> **What it says:** more than one token per block lets the kernel process the KV cache across "more positions in parallel", which raises hardware use and lowers latency. But "a larger block size also increases memory fragmentation". §7.2 studies the effect.
>
> **What it means:**
>
> There are two forces, and they pull in opposite ways. A GPU is fast when it can load a large piece of memory in one go and work on many numbers at once. Large blocks give it that. Each block is also one more lookup in the table and one more separate load. So the kernel wants large blocks.
>
> Memory wants small blocks. The last block of a request is, on average, half empty, and a larger block makes that half larger. [The Ablations](vllm-ablations-and-limits.md) reads the paper's measurements. The authors chose 16 tokens.

> [!DEFINITION] Latency and throughput
> **Latency** is the time one request waits for its answer. **Throughput** is how much work the server finishes per second, for example requests or tokens per second. A server can raise throughput by running more requests at once, which is what free memory allows.

We can see both forces on a laptop. For the memory side, we take 2,000 examples from the Alpaca dataset. (A language model wrote them, so they are not real user requests.) We count the slots held at the end of each request. For the speed side, we time our own `paged_attention` for one query over 2,048 keys, with the keys cut into blocks of different sizes. In the output, look at how the time falls as the blocks grow, while the answer stays right:

```text
== 7. Block size against speed: our block-by-block attention, one query, a 2,048-token cache, one layer (CPU)
B =   1: 2048 blocks,   91.29 ms; max difference from SDPA 1.6e-07
B =   4:  512 blocks,   25.11 ms; max difference from SDPA 1.2e-07
B =  16:  128 blocks,    8.33 ms; max difference from SDPA 8.9e-08
B =  64:   32 blocks,    2.85 ms; max difference from SDPA 6.0e-08
B = 256:    8 blocks,    0.99 ms; max difference from SDPA 5.2e-08
contiguous SDPA, one call: 0.10 ms
```

<figure class="fig"><svg viewBox="0 0 720 310" role="img" aria-label="Left: the share of held memory that holds tokens falls from 100.0% at block size 1 to 51.4% at 128, against 3.7% for chunks of 2,048. Right: our block loop takes 91 ms at block size 1 and 1.0 ms at 256."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="40.0" text-anchor="start">memory holding tokens (Alpaca)</text><text class="t-tick" x="112.0" y="67.0" text-anchor="end">B = 1</text><g class="mark"><title>B = 1: 100.0%</title><rect class="s1" x="120.0" y="53.0" width="200.0" height="18.0" rx="3"/></g><text class="t-val" x="326.0" y="67.0" text-anchor="start">100.0%</text><text class="t-tick" x="112.0" y="93.0" text-anchor="end">B = 4</text><g class="mark"><title>B = 4: 98.1%</title><rect class="s1" x="120.0" y="79.0" width="196.2" height="18.0" rx="3"/></g><text class="t-val" x="322.2" y="93.0" text-anchor="start">98.1%</text><text class="t-tick t-strong" x="112.0" y="119.0" text-anchor="end">B = 16</text><g class="mark"><title>B = 16: 91.1%</title><rect class="s1" x="120.0" y="105.0" width="182.3" height="18.0" rx="3"/></g><text class="t-val" x="308.3" y="119.0" text-anchor="start">91.1%</text><text class="t-tick" x="112.0" y="145.0" text-anchor="end">B = 64</text><g class="mark"><title>B = 64: 70.3%</title><rect class="s1" x="120.0" y="131.0" width="140.7" height="18.0" rx="3"/></g><text class="t-val" x="266.7" y="145.0" text-anchor="start">70.3%</text><text class="t-tick" x="112.0" y="171.0" text-anchor="end">B = 128</text><g class="mark"><title>B = 128: 51.4%</title><rect class="s1" x="120.0" y="157.0" width="102.9" height="18.0" rx="3"/></g><text class="t-val" x="228.9" y="171.0" text-anchor="start">51.4%</text><text class="t-tick" x="112.0" y="197.0" text-anchor="end">2,048 chunk</text><g class="mark"><title>2,048 chunk: 3.7%</title><rect class="s1" x="120.0" y="183.0" width="7.5" height="18.0" rx="3"/></g><text class="t-val" x="133.5" y="197.0" text-anchor="start">3.7%</text><text class="t-title" x="380.0" y="40.0" text-anchor="start">time of our block loop (2,048 keys)</text><text class="t-tick" x="442.0" y="67.0" text-anchor="end">B = 1</text><g class="mark"><title>B = 1: 91.3 ms</title><rect class="s2" x="450.0" y="53.0" width="190.0" height="18.0" rx="3"/></g><text class="t-val" x="646.0" y="67.0" text-anchor="start">91.3 ms</text><text class="t-tick" x="442.0" y="93.0" text-anchor="end">B = 4</text><g class="mark"><title>B = 4: 25.1 ms</title><rect class="s2" x="450.0" y="79.0" width="52.3" height="18.0" rx="3"/></g><text class="t-val" x="508.3" y="93.0" text-anchor="start">25.1 ms</text><text class="t-tick t-strong" x="442.0" y="119.0" text-anchor="end">B = 16</text><g class="mark"><title>B = 16: 8.3 ms</title><rect class="s2" x="450.0" y="105.0" width="17.3" height="18.0" rx="3"/></g><text class="t-val" x="473.3" y="119.0" text-anchor="start">8.3 ms</text><text class="t-tick" x="442.0" y="145.0" text-anchor="end">B = 64</text><g class="mark"><title>B = 64: 2.8 ms</title><rect class="s2" x="450.0" y="131.0" width="5.9" height="18.0" rx="3"/></g><text class="t-val" x="461.9" y="145.0" text-anchor="start">2.8 ms</text><text class="t-tick" x="442.0" y="171.0" text-anchor="end">B = 256</text><g class="mark"><title>B = 256: 1.0 ms</title><rect class="s2" x="450.0" y="157.0" width="2.1" height="18.0" rx="3"/></g><text class="t-val" x="458.1" y="171.0" text-anchor="start">1.0 ms</text><text class="t-tick" x="20.0" y="250.0" text-anchor="start">Small blocks waste little memory but cost many separate fetches.</text><text class="t-tick" x="20.0" y="270.0" text-anchor="start">Large blocks fetch fast but leave up to B - 1 empty slots per request.</text><text class="t-tick" x="20.0" y="296.0" text-anchor="start">The 2,048-slot chunks: 152,590 tokens in 4,096,000 slots.</text></svg><figcaption>Both sides of the block size. Left: the share of held memory that holds tokens, for 2,000 Alpaca requests at their full length. Right: the time of our block-by-block attention over 2,048 keys. Small blocks save memory and cost time; large blocks do the reverse.</figcaption></figure>

Every block size gives the right answer, within $$1.6 \times 10^{-7}$$ of SDPA, PyTorch's own attention function. The time falls as the blocks grow, from 91 ms with blocks of one token to 0.99 ms with blocks of 256. One call of the library's contiguous SDPA takes 0.10 ms.

Be careful with what this shows.

Our loop is Python. Most of its cost per block is Python and the start of a small operation, not the GPU effect that the paper describes. The direction is the same, but the size is not. A real PagedAttention kernel runs all blocks inside one GPU program. The paper reports (§7.1) that its attention kernel takes 20% to 26% longer than FasterTransformer's, not ten times longer. The timings were the fastest of 7 runs on a laptop shared with other work, so treat them as a shape.

## Waste is bounded by one block {§4.3}

> [!PAPER] · §4.3 · page 6
> [![The paragraph on dynamic block assignment, with a new physical block is only allocated when all previous blocks are full, within one block and its KV blocks can be freed highlighted](/img/papers/vllm/p3-one-block.png)](/img/papers/vllm/p3-one-block.png)
>
> **What it says:** blocks are filled from left to right, and "a new physical block is only allocated when all previous blocks are full". So vLLM limits the waste of a request "within one block". More requests fit in memory, which raises throughput. When a request finishes, "its KV blocks can be freed" for other requests.
>
> **What it means:**
>
> This is the key promise of the design, and it is easy to prove. Every block of a request except the last one is full, because a new block is only taken when the previous one is full. So the only empty slots are in the last block. That block holds at least one token, so at most $$B - 1$$ slots are empty.
>
> Compare this with the paper's Figure 3. There, one request never uses 2,037 of its 2,048 slots. (The figure prints 2038, and [our count](vllm-three-kinds-of-waste.md) explains the difference.) Here, with $$B = 16$$, it can never waste more than 15, whatever its length.

The rule fits in one formula. A request of $$L$$ tokens in blocks of $$B$$ holds $$\lceil L/B \rceil$$ blocks, so its waste is:

$$
\text{waste}(L) = B \left\lceil \frac{L}{B} \right\rceil - L \;\le\; B - 1
$$

Read it this way. $$B \lceil L/B \rceil$$ is the number of slots held: the number of blocks times the slots per block. Subtract the $$L$$ slots in use, and what is left is the empty end of the last block. For example, $$L = 7$$ and $$B = 4$$ give $$4 \cdot 2 - 7 = 1$$, the one free slot of Figure 6. $$L = 8$$ gives $$4 \cdot 2 - 8 = 0$$, and $$L = 9$$ gives $$4 \cdot 3 - 9 = 3$$, the largest waste possible for $$B = 4$$.

We check it on the Alpaca lengths in two ways. Method 1 builds a block table token by token, as `append_slot` does, and counts the empty slots at the end. Method 2 is the formula:

```python
def waste_by_table(L, B):
    """Method 1: append L tokens one by one through a block table; count the empty slots at the end."""
    table = []
    for _ in range(L):
        if not table or table[-1] == B:
            table.append(0)                                     # a new block, only when the last one is full
        table[-1] += 1
    return len(table) * B - L

def waste_closed(L, B):
    """Method 2: ceil(L / B) blocks of B slots, minus the L slots in use."""
    return B * math.ceil(L / B) - L
```

```text
== 6. Waste per request at the end of generation, 2,000 Alpaca requests (prompt + answer, OPT tokenizer)
lengths: mean 76.3, shortest 8, longest 513 tokens; 152,590 tokens in all
block size max waste bound B-1 mean waste slots held  in use  methods agree
         1         0         0        0.0    152,590  100.0%  True
         2         1         1        0.5    153,576   99.4%  True
         4         3         3        1.5    155,568   98.1%  True
         8         7         7        3.4    159,480   95.7%  True
        16        15        15        7.4    167,424   91.1%  True
        32        31        31       14.8    182,240   83.7%  True
        64        63        63       32.2    216,960   70.3%  True
       128       127       127       72.1    296,704   51.4%  True
contiguous      2040               1971.7  4,096,000    3.7%  (one chunk of 2,048 slots per request)
OPT-13B with 12 GB of KV cache = 14,648 slots: chunks of 2,048 fit 7 requests; blocks of 16 fit 175 requests of these lengths, even at their full length
```

The two methods agree for every block size. The largest waste of any request is exactly $$B - 1$$, the bound, and the mean waste is close to $$(B-1)/2$$ for blocks up to 64. That is the mean if each fill level is equally likely. With blocks of 128 it is higher, 72.1, because many requests are shorter than one block. With blocks of 16, 91.1% of the held memory holds tokens.

The last two rows show the scale of the change. Chunks of 2,048 slots hold 4,096,000 slots for 152,590 tokens, so only 3.7% of them hold anything. Table 1 gives OPT-13B 12 GB of KV cache on a 40 GB A100. There, chunks of 2,048 fit 7 requests at once. Blocks of 16 fit about 175 requests of average length, even when each one has reached its full length.

Two notes keep this honest. First, Alpaca requests are short, 76 tokens on average with the prompt, so the gain is large. Longer requests waste a smaller share in chunks too. Second, this count looks at one moment, the end of each request. Our [count over the whole life](vllm-where-the-memory-is-wasted.md#figure-2-in-miniature) of each request found the same picture: 3.6% with chunks of 2,048 against 90.7% with blocks of 16.

## Two requests in one memory: Figure 7 {§4.3}

> [!PAPER] · Figure 7 and §4.3 · page 6
> [![Figure 7: request A in physical blocks 7, 1 and 3 and request B in physical blocks 5 and 2 of one set of nine physical KV blocks](/img/papers/vllm/p3-figure7.png)](/img/papers/vllm/p3-figure7.png)
> [![The paragraph on Figure 7, with mapped to different physical blocks, do not need to be contiguous in physical GPU, effectively and utilized by both sequences highlighted](/img/papers/vllm/p3-fig7-text.png)](/img/papers/vllm/p3-fig7-text.png)
>
> **What it says:** Figure 7 shows vLLM managing the memory of two sequences. Their logical blocks are "mapped to different physical blocks". The neighbouring logical blocks of both sequences "do not need to be contiguous in physical GPU" memory, and the physical blocks can be "effectively utilized by both sequences".
>
> **What it means:**
>
> Request A holds physical blocks 7, 1 and 3. Request B, "It was the best of times", holds blocks 5 and 2. The two requests are interleaved: going down the memory, the blocks belong to A, B, A, B, A. Neither request cares, because each one reads its blocks through its own table.
>
> This is what kills external fragmentation. When a request ends, its blocks return to the free list. Every block has the same size, so any free block fits the next request that needs one. There is never a gap too small to use.

We built Figure 7 with our code. Both requests run in one pool of 9 physical blocks, one iteration at a time. In iteration 1 both prompts are prefilled. In iterations 2 and 3, request A writes "fathers" and "brought" while request B writes "of" and "times". The free list starts 7, 1, 5, 2, 3, so the numbers match the figure. Then request A ends, and a third request C arrives:

```text
== 5. Figure 7: requests A and B share one pool of 9 physical blocks (block size 4)
iteration 1 (both prefills): A: logical 0 -> physical 7 (4 filled)  logical 1 -> physical 1 (3 filled)
                             B: logical 0 -> physical 5 (4 filled)
iteration 2 (A writes 'fathers', B writes 'of'): A: [7, 1], B: [5, 2]
iteration 3 (A writes 'brought', B writes 'times'): A: [7, 1, 3], B: [5, 2]
physical blocks:
  block 0:    -
  block 1: A     years      ago      our  fathers
  block 2: B        of    times        .        .
  block 3: A   brought        .        .        .
  block 4:    -
  block 5: B        It      was      the     best
  block 6:    -
  block 7: A      Four    score      and    seven
  block 8:    -
each request against the library run alone: A max difference 1.7e-05, B max difference 1.5e-05
free list before A ends: [0, 4, 6, 8]
A ends; its blocks go back. free list now: [0, 4, 6, 8, 7, 1, 3]
a new request C of 9 tokens takes physical blocks [0, 4, 6]
```

<figure class="fig"><svg viewBox="0 0 720 554" role="img" aria-label="Five snapshots of one pool of nine physical blocks. After iteration 1, request A holds blocks 7 and 1 and request B holds block 5. Iteration 2 gives B block 2; iteration 3 gives A block 3. When A ends, blocks 7, 1 and 3 go back to the free list. Request C then takes blocks 0, 4 and 6."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Requests A and B share one pool of 9 physical blocks (block size 4)</text><text class="t-label" x="20.0" y="50.0" text-anchor="start">step</text><text class="t-label" x="196.0" y="50.0" text-anchor="start">block tables (physical blocks)</text><text class="t-label" x="440.0" y="50.0" text-anchor="start">physical blocks 0 to 8</text><text class="t-tick t-strong" x="20.0" y="82.0" text-anchor="start">iteration 1</text><text class="t-tick" x="20.0" y="100.0" text-anchor="start">both prompts</text><rect class="box-1" x="196.0" y="66.0" width="220.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="306.0" y="82.5" text-anchor="middle">A: 7 (4), 1 (3)</text><rect class="box-2" x="196.0" y="94.0" width="220.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="306.0" y="110.5" text-anchor="middle">B: 5 (4)</text><text class="t-tick" x="450.0" y="79.0" text-anchor="end">0</text><rect class="box-ghost" x="456.0" y="66.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="66.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="66.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="66.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="542.0" y="79.0" text-anchor="end">1</text><rect class="box-1" x="548.0" y="66.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="565.0" y="66.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="582.0" y="66.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="599.0" y="66.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="634.0" y="79.0" text-anchor="end">2</text><rect class="box-ghost" x="640.0" y="66.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="66.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="66.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="66.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="450.0" y="105.0" text-anchor="end">3</text><rect class="box-ghost" x="456.0" y="92.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="92.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="92.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="92.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="542.0" y="105.0" text-anchor="end">4</text><rect class="box-ghost" x="548.0" y="92.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="565.0" y="92.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="582.0" y="92.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="599.0" y="92.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="634.0" y="105.0" text-anchor="end">5</text><rect class="box-2" x="640.0" y="92.0" width="15.0" height="18.0" rx="3"/><rect class="box-2" x="657.0" y="92.0" width="15.0" height="18.0" rx="3"/><rect class="box-2" x="674.0" y="92.0" width="15.0" height="18.0" rx="3"/><rect class="box-2" x="691.0" y="92.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="450.0" y="131.0" text-anchor="end">6</text><rect class="box-ghost" x="456.0" y="118.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="118.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="118.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="118.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="542.0" y="131.0" text-anchor="end">7</text><rect class="box-1" x="548.0" y="118.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="565.0" y="118.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="582.0" y="118.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="599.0" y="118.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="634.0" y="131.0" text-anchor="end">8</text><rect class="box-ghost" x="640.0" y="118.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="118.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="118.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="118.0" width="15.0" height="18.0" rx="3"/><line class="grid" x1="20" y1="144" x2="700" y2="144"/><text class="t-tick t-strong" x="20.0" y="178.0" text-anchor="start">iteration 2</text><text class="t-tick" x="20.0" y="196.0" text-anchor="start">A + "fathers",</text><text class="t-tick" x="20.0" y="212.0" text-anchor="start">B + "of"</text><rect class="box-1" x="196.0" y="162.0" width="220.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="306.0" y="178.5" text-anchor="middle">A: 7 (4), 1 (4)</text><rect class="box-2" x="196.0" y="190.0" width="220.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="306.0" y="206.5" text-anchor="middle">B: 5 (4), 2 (1)</text><text class="t-tick" x="450.0" y="175.0" text-anchor="end">0</text><rect class="box-ghost" x="456.0" y="162.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="162.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="162.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="162.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="542.0" y="175.0" text-anchor="end">1</text><rect class="box-1" x="548.0" y="162.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="565.0" y="162.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="582.0" y="162.0" width="15.0" height="18.0" rx="3"/><rect class="box-4" x="599.0" y="162.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="634.0" y="175.0" text-anchor="end">2</text><rect class="box-4" x="640.0" y="162.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="162.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="162.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="162.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="450.0" y="201.0" text-anchor="end">3</text><rect class="box-ghost" x="456.0" y="188.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="188.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="188.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="188.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="542.0" y="201.0" text-anchor="end">4</text><rect class="box-ghost" x="548.0" y="188.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="565.0" y="188.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="582.0" y="188.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="599.0" y="188.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="634.0" y="201.0" text-anchor="end">5</text><rect class="box-2" x="640.0" y="188.0" width="15.0" height="18.0" rx="3"/><rect class="box-2" x="657.0" y="188.0" width="15.0" height="18.0" rx="3"/><rect class="box-2" x="674.0" y="188.0" width="15.0" height="18.0" rx="3"/><rect class="box-2" x="691.0" y="188.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="450.0" y="227.0" text-anchor="end">6</text><rect class="box-ghost" x="456.0" y="214.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="214.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="214.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="214.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="542.0" y="227.0" text-anchor="end">7</text><rect class="box-1" x="548.0" y="214.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="565.0" y="214.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="582.0" y="214.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="599.0" y="214.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="634.0" y="227.0" text-anchor="end">8</text><rect class="box-ghost" x="640.0" y="214.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="214.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="214.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="214.0" width="15.0" height="18.0" rx="3"/><line class="grid" x1="20" y1="240" x2="700" y2="240"/><text class="t-tick t-strong" x="20.0" y="274.0" text-anchor="start">iteration 3</text><text class="t-tick" x="20.0" y="292.0" text-anchor="start">A + "brought",</text><text class="t-tick" x="20.0" y="308.0" text-anchor="start">B + "times"</text><rect class="box-1" x="196.0" y="258.0" width="220.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="306.0" y="274.5" text-anchor="middle">A: 7 (4), 1 (4), 3 (1)</text><rect class="box-2" x="196.0" y="286.0" width="220.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="306.0" y="302.5" text-anchor="middle">B: 5 (4), 2 (2)</text><text class="t-tick" x="450.0" y="271.0" text-anchor="end">0</text><rect class="box-ghost" x="456.0" y="258.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="258.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="258.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="258.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="542.0" y="271.0" text-anchor="end">1</text><rect class="box-1" x="548.0" y="258.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="565.0" y="258.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="582.0" y="258.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="599.0" y="258.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="634.0" y="271.0" text-anchor="end">2</text><rect class="box-2" x="640.0" y="258.0" width="15.0" height="18.0" rx="3"/><rect class="box-4" x="657.0" y="258.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="258.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="258.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="450.0" y="297.0" text-anchor="end">3</text><rect class="box-4" x="456.0" y="284.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="284.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="284.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="284.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="542.0" y="297.0" text-anchor="end">4</text><rect class="box-ghost" x="548.0" y="284.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="565.0" y="284.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="582.0" y="284.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="599.0" y="284.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="634.0" y="297.0" text-anchor="end">5</text><rect class="box-2" x="640.0" y="284.0" width="15.0" height="18.0" rx="3"/><rect class="box-2" x="657.0" y="284.0" width="15.0" height="18.0" rx="3"/><rect class="box-2" x="674.0" y="284.0" width="15.0" height="18.0" rx="3"/><rect class="box-2" x="691.0" y="284.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="450.0" y="323.0" text-anchor="end">6</text><rect class="box-ghost" x="456.0" y="310.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="310.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="310.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="310.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="542.0" y="323.0" text-anchor="end">7</text><rect class="box-1" x="548.0" y="310.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="565.0" y="310.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="582.0" y="310.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="599.0" y="310.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="634.0" y="323.0" text-anchor="end">8</text><rect class="box-ghost" x="640.0" y="310.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="310.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="310.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="310.0" width="15.0" height="18.0" rx="3"/><line class="grid" x1="20" y1="336" x2="700" y2="336"/><text class="t-tick t-strong" x="20.0" y="370.0" text-anchor="start">A ends</text><text class="t-tick" x="20.0" y="388.0" text-anchor="start">free list now</text><text class="t-tick" x="20.0" y="404.0" text-anchor="start">[0, 4, 6, 8, 7, 1, 3]</text><rect class="box-2" x="196.0" y="354.0" width="220.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="306.0" y="370.5" text-anchor="middle">B: 5 (4), 2 (2)</text><text class="t-tick" x="450.0" y="367.0" text-anchor="end">0</text><rect class="box-ghost" x="456.0" y="354.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="354.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="354.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="354.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="542.0" y="367.0" text-anchor="end">1</text><rect class="box-ghost" x="548.0" y="354.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="565.0" y="354.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="582.0" y="354.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="599.0" y="354.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="634.0" y="367.0" text-anchor="end">2</text><rect class="box-2" x="640.0" y="354.0" width="15.0" height="18.0" rx="3"/><rect class="box-2" x="657.0" y="354.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="354.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="354.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="450.0" y="393.0" text-anchor="end">3</text><rect class="box-ghost" x="456.0" y="380.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="380.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="380.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="380.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="542.0" y="393.0" text-anchor="end">4</text><rect class="box-ghost" x="548.0" y="380.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="565.0" y="380.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="582.0" y="380.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="599.0" y="380.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="634.0" y="393.0" text-anchor="end">5</text><rect class="box-2" x="640.0" y="380.0" width="15.0" height="18.0" rx="3"/><rect class="box-2" x="657.0" y="380.0" width="15.0" height="18.0" rx="3"/><rect class="box-2" x="674.0" y="380.0" width="15.0" height="18.0" rx="3"/><rect class="box-2" x="691.0" y="380.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="450.0" y="419.0" text-anchor="end">6</text><rect class="box-ghost" x="456.0" y="406.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="406.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="406.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="406.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="542.0" y="419.0" text-anchor="end">7</text><rect class="box-ghost" x="548.0" y="406.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="565.0" y="406.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="582.0" y="406.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="599.0" y="406.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="634.0" y="419.0" text-anchor="end">8</text><rect class="box-ghost" x="640.0" y="406.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="406.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="406.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="406.0" width="15.0" height="18.0" rx="3"/><line class="grid" x1="20" y1="432" x2="700" y2="432"/><text class="t-tick t-strong" x="20.0" y="466.0" text-anchor="start">C arrives</text><text class="t-tick" x="20.0" y="484.0" text-anchor="start">9 tokens</text><rect class="box-2" x="196.0" y="450.0" width="220.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="306.0" y="466.5" text-anchor="middle">B: 5 (4), 2 (2)</text><rect class="box-3" x="196.0" y="478.0" width="220.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="306.0" y="494.5" text-anchor="middle">C: 0 (4), 4 (4), 6 (1)</text><text class="t-tick t-strong" x="450.0" y="463.0" text-anchor="end">0</text><rect class="box-3" x="456.0" y="450.0" width="15.0" height="18.0" rx="3"/><rect class="box-3" x="473.0" y="450.0" width="15.0" height="18.0" rx="3"/><rect class="box-3" x="490.0" y="450.0" width="15.0" height="18.0" rx="3"/><rect class="box-3" x="507.0" y="450.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="542.0" y="463.0" text-anchor="end">1</text><rect class="box-ghost" x="548.0" y="450.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="565.0" y="450.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="582.0" y="450.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="599.0" y="450.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="634.0" y="463.0" text-anchor="end">2</text><rect class="box-2" x="640.0" y="450.0" width="15.0" height="18.0" rx="3"/><rect class="box-2" x="657.0" y="450.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="450.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="450.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="450.0" y="489.0" text-anchor="end">3</text><rect class="box-ghost" x="456.0" y="476.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="476.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="476.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="476.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="542.0" y="489.0" text-anchor="end">4</text><rect class="box-3" x="548.0" y="476.0" width="15.0" height="18.0" rx="3"/><rect class="box-3" x="565.0" y="476.0" width="15.0" height="18.0" rx="3"/><rect class="box-3" x="582.0" y="476.0" width="15.0" height="18.0" rx="3"/><rect class="box-3" x="599.0" y="476.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="634.0" y="489.0" text-anchor="end">5</text><rect class="box-2" x="640.0" y="476.0" width="15.0" height="18.0" rx="3"/><rect class="box-2" x="657.0" y="476.0" width="15.0" height="18.0" rx="3"/><rect class="box-2" x="674.0" y="476.0" width="15.0" height="18.0" rx="3"/><rect class="box-2" x="691.0" y="476.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="450.0" y="515.0" text-anchor="end">6</text><rect class="box-3" x="456.0" y="502.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="502.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="502.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="502.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="542.0" y="515.0" text-anchor="end">7</text><rect class="box-ghost" x="548.0" y="502.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="565.0" y="502.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="582.0" y="502.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="599.0" y="502.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="634.0" y="515.0" text-anchor="end">8</text><rect class="box-ghost" x="640.0" y="502.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="502.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="502.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="502.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="196.0" y="532.0" width="12.0" height="12.0" rx="3"/><text class="t-tick" x="214.0" y="542.0" text-anchor="start">A</text><rect class="box-2" x="240.0" y="532.0" width="12.0" height="12.0" rx="3"/><text class="t-tick" x="258.0" y="542.0" text-anchor="start">B</text><rect class="box-3" x="284.0" y="532.0" width="12.0" height="12.0" rx="3"/><text class="t-tick" x="302.0" y="542.0" text-anchor="start">C</text><rect class="box-4" x="328.0" y="532.0" width="12.0" height="12.0" rx="3"/><text class="t-tick" x="346.0" y="542.0" text-anchor="start">slot written in this step</text></svg><figcaption>Figure 7 from our run, step by step. Each row shows both block tables, with the filled count of each block in brackets, and the nine physical blocks. The slots written in that step are highlighted. When A ends, its blocks 7, 1 and 3 go back to the free list; C then takes blocks 0, 4 and 6.</figcaption></figure>

Read the picture from the top. In iteration 1, A's prompt fills blocks 7 and 1, and B's four-token prompt fills block 5 exactly. In iteration 2, B's new token "of" finds block 5 full, so B gets block 2. A's "fathers" fits in block 1. In iteration 3 it is the other way round: A's "brought" needs a new block, 3, and B's "times" fits in block 2.

After iteration 3, the pool matches Figure 7 block for block. Each request's logits agree with the library run on that request alone, to within $$1.7 \times 10^{-5}$$. Sharing one pool did not let one request disturb the other.

Then request A ends. Its blocks 7, 1 and 3 go back to the end of the free list. A new request C of 9 tokens needs 3 blocks and gets 0, 4 and 6, the next ones on the list. Blocks 7, 1 and 3 wait for the request after it. No copy, no moving of data to close gaps, no search for a gap of the right size: a free block is a free block.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_vl_pool"></div><figcaption>The pool of Figure 7 in our run. Tokens fall into blocks of four, and a request gets a new block only when its last one is full. Go through the steps, and see how C takes any free blocks, in any place.</figcaption></figure>

## Where we are now

§4.1 to §4.3 build one mechanism from three pieces. This is what we have so far. PagedAttention computes attention block by block, with one softmax over all blocks, and gives the same result as attention over one contiguous tensor. The block table records where each logical block of a request lives, and finds any token with the same split-and-look-up as a page table. The KV cache manager hands out a physical block only when the last one is full, and takes blocks back when a request ends.

Because a block table is only a list of numbers, two requests can point at the same physical block. [Part 4](part-4-sharing-scheduling-and-many-gpus.md) builds on that: shared prompts, beams, copy-on-write, and what happens when the free list runs empty.

## What our small run cannot show

Our engine is Python on a laptop CPU, with OPT-125M in 32-bit numbers. It reproduces the block table, the allocation rule and the attention result. It does not join the requests into one pass: A and B run one after the other.

It does not reproduce the speed either. The paper's PagedAttention is written in CUDA, NVIDIA's language for GPU programs. It reads blocks inside one GPU program; our loop starts a separate small operation for every block. Our timings show the direction of the block size trade-off, not its real size.

We chose the order of the free list so that the block numbers match Figures 6 and 7. The paper does not say how vLLM picks a free block. The random orders of our [generation test](vllm-attention-block-by-block.md#does-paged-attention-give-the-same-answer) show that the choice does not change the result. We also fed the paper's output words to the model ourselves, because the small model would not write them.

> [!TIP] Try it yourself
> Blocks hold 16 tokens. How many slots are empty for a request of 50 tokens, of 64, and of 65?

<details><summary>The answer</summary>

50 tokens need 4 blocks: 64 − 50 = 14 empty slots. 64 tokens fill 4 blocks: 0. 65 tokens need 5 blocks: 80 − 65 = 15, the largest waste possible.

</details>

> [!TAKEAWAYS] Key takeaways
> - **One step serves all requests together.** Only attention is done per request, through its own block table.
> - **A request wastes at most** $$B - 1$$ **slots,** because only its last block can be partly empty.
> - **On 2,000 Alpaca requests,** blocks of 16 kept 91.1% of the held memory in use, against 3.7% for pieces of 2,048.
> - **A free block is a free block.** When a request ends, any other request can take its blocks. There is no external fragmentation.
> - **Small blocks save memory, large blocks are faster to read.** vLLM uses 16 by default.

## Check yourself

<details><summary>Why is the mean waste close to half a block?</summary>

The last block of a request can be filled to any level. On average it is about half full.

</details>

<details><summary>Requests A and B share one pool. Why can A not read B's keys by mistake?</summary>

Attention reads only the blocks in the table of the request itself. B's blocks are not in A's table.

</details>

<details><summary>Why did large blocks run faster in our test?</summary>

Each block costs one look at the table and one small separate operation. Large blocks need fewer of them.

</details>

A table is only a list of numbers, so two lists can name the same block. [Part 4](part-4-sharing-scheduling-and-many-gpus.md) uses this to store one prompt for many answers.

<details>
<summary>Run it yourself</summary>

The script behind these four pages is [`code/papers/vllm/vllm_part3.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vllm/vllm_part3.py). It builds a block allocator, a paged KV cache and PagedAttention from scratch, and runs OPT-125M through them. It walks through Figures 6 and 7 and checks every result against the library. It also counts the waste per request on Alpaca, times the block loop, does the page-table lookup for tokens, and works Eq. 4 by hand. The numbers are saved in `results/part3.json`, and the full output is in `results/part3_stdout.txt`. On an Apple M-series laptop it takes under a minute.

```bash
pip install torch transformers datasets
python vllm_part3.py   # downloads facebook/opt-125m (about 250 MB) and tatsu-lab/alpaca
```

<figure><img src="/img/papers/vllm/part3-run.png" alt="Terminal output of vllm_part3.py: the block table of Figure 6 step by step, Eq. 4 on the query forth, the check against the library, greedy generation with three block sizes, the two requests of Figure 7, the waste per request, the block size timings, the token lookup and Eq. 4 by hand" loading="lazy" /><figcaption>The full output of vllm_part3.py, as it ran for this article.</figcaption></figure>

</details>

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)
