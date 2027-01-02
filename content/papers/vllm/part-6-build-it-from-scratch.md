---
title: "Build It from Scratch: A Cache in Blocks, and Attention That Reads It"
description: "A small vLLM in about 500 lines of Python. We draw the map, cut one tensor into blocks, and write Equation 4 as a loop. Then we move the blocks to other places, and the answer does not change by one digit."
part: 6.1
covers: "§4 and §4.1, rebuilt in Python"
date: 2026-10-24
tags: [llm-serving, kv-cache, pagedattention, from-scratch, python]
---

You have a big sheet of paper and three people who want to write on it. You cut it into small cards, hand them out one by one, and keep a list of who has which. That is the plan. Now build it, and prove that nobody's text gets mixed up.

These five pages build the core of vLLM in about 500 lines of Python and run it on the real weights of a small model. The proof has three steps. Each piece must do what the paper says. The engine must write the same tokens as a well-known library. And it must serve real requests faster than the same code without blocks.

This first page makes the two things that everything rests on. One is the **KV cache**, the stored keys and values of all tokens, cut into blocks. The other is the attention that can read it.

## The map: Figure 4 as seven files {§4}

A serving engine is a program that takes requests from many users and runs one model for all of them. Before we write one, we need a map. The paper gives it in Figure 4.

> [!PAPER] · Figure 4 · page 5
> [![Figure 4 of the paper: a scheduler on the left, a KV cache manager with block tables below it, CPU and GPU block allocators, and workers 0 to N-1 on the right, each with a cache engine and a model shard](/img/papers/vllm/p6-figure4.png)](/img/papers/vllm/p6-figure4.png)
>
> **What it says:** "vLLM system overview."
>
> **What it means:**
>
> Read the figure as an office. The scheduler is the manager who decides, at every step, which requests to work on. The KV cache manager is the clerk who keeps the block tables and knows which memory is free.
>
> On the right are the workers, one per GPU. Each holds a part of the model, its "model shard", and a "cache engine" that owns its piece of KV cache memory. The workers only do the arithmetic.

> [!PAPER] · §4 · page 5
> [![The opening of §4, with centralized scheduler to, KV cache manager effectively manages the KV cache in a and paged fashion highlighted](/img/papers/vllm/p6-method.png)](/img/papers/vllm/p6-method.png)
>
> **What it says:** vLLM "adopts a centralized scheduler to" coordinate the GPU workers. The "KV cache manager effectively manages the KV cache in a paged fashion", through instructions that the scheduler sends to the GPU workers.
>
> **What it means:**
>
> This paragraph is the plan of our package. One boss, the scheduler, decides at every step which requests run. One bookkeeper, the KV cache manager, decides where each request's keys and values live. The GPU only does arithmetic on the memory it is told to use.
>
> A real server spreads the model over many GPUs. We keep the same split of jobs in one Python process.

> [!NOTE] Who decides and who computes
> An operating system makes the same split. Its scheduler decides which program runs next, and its memory manager decides which pages each program gets. The programs only compute. In vLLM, the scheduler and the KV cache manager play the operating system, and the GPU workers play the programs.

Each box of Figure 4 is a file of our package, minivllm. Dashed boxes are in the paper but not in our code:

<figure class="fig"><svg viewBox="0 0 720 430" role="img" aria-label="The vLLM architecture of Figure 4 as a map. Requests enter on the left (sequence.py). The scheduler (scheduler.py) holds the KV cache manager (block_manager.py) with block tables and the GPU block allocator; the CPU block allocator is not built. Worker 0 holds the cache engine (kv_cache.py) and the model (model.py, attention.py); workers 1 to N-1 are not built. engine.py runs the loop."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Figure 4 of the paper, with the file of minivllm that builds each box</text><rect class="box-ghost" x="10.0" y="38.0" width="700.0" height="336.0" rx="12"/><text class="t-label" x="24.0" y="58.0" text-anchor="start">engine.py: the loop that drives every step (LLMEngine)</text><rect class="box-on" x="24.0" y="170.0" width="130.0" height="96.0" rx="10"/><text class="t-note" x="89.0" y="196.0" text-anchor="middle">Requests</text><text class="t-mono" x="89.0" y="218.0" text-anchor="middle">sequence.py</text><text class="t-muted" x="89.0" y="238.0" text-anchor="middle">add_request()</text><text class="t-muted" x="89.0" y="254.0" text-anchor="middle">prompt + settings</text><rect class="box-1" x="184.0" y="72.0" width="290.0" height="290.0" rx="12"/><text class="t-note" x="198.0" y="96.0" text-anchor="start">Scheduler</text><text class="t-mono" x="460.0" y="96.0" text-anchor="end">scheduler.py</text><rect class="box" x="198.0" y="110.0" width="262.0" height="238.0" rx="10"/><text class="t-note" x="212.0" y="132.0" text-anchor="start">KV cache manager</text><text class="t-mono" x="212.0" y="150.0" text-anchor="start">block_manager.py</text><rect class="box-on" x="212.0" y="162.0" width="234.0" height="50.0" rx="8"/><text class="t-tick t-strong" x="224.0" y="183.0" text-anchor="start">Block tables</text><text class="t-muted" x="224.0" y="201.0" text-anchor="start">BlockTable</text><rect class="box-on" x="212.0" y="222.0" width="234.0" height="50.0" rx="8"/><text class="t-tick t-strong" x="224.0" y="243.0" text-anchor="start">GPU block allocator</text><text class="t-muted" x="224.0" y="261.0" text-anchor="start">BlockAllocator</text><rect class="box-ghost" x="212.0" y="282.0" width="234.0" height="50.0" rx="8"/><text class="t-tick t-strong" x="224.0" y="303.0" text-anchor="start">CPU block allocator</text><text class="t-muted" x="224.0" y="321.0" text-anchor="start">not built (no swapping)</text><rect class="box-1" x="508.0" y="72.0" width="190.0" height="190.0" rx="12"/><text class="t-note" x="522.0" y="96.0" text-anchor="start">Worker 0</text><rect class="box-on" x="522.0" y="108.0" width="162.0" height="62.0" rx="8"/><text class="t-tick t-strong" x="534.0" y="130.0" text-anchor="start">Cache engine</text><text class="t-mono" x="534.0" y="150.0" text-anchor="start">kv_cache.py</text><rect class="box-on" x="522.0" y="180.0" width="162.0" height="70.0" rx="8"/><text class="t-tick t-strong" x="534.0" y="202.0" text-anchor="start">Model shard</text><text class="t-mono" x="534.0" y="222.0" text-anchor="start">model.py</text><text class="t-mono" x="534.0" y="240.0" text-anchor="start">attention.py</text><rect class="box-ghost" x="508.0" y="276.0" width="190.0" height="86.0" rx="12"/><text class="t-note" x="522.0" y="300.0" text-anchor="start">Workers 1 to N-1</text><text class="t-muted" x="522.0" y="320.0" text-anchor="start">not built: one process,</text><text class="t-muted" x="522.0" y="338.0" text-anchor="start">one device, no all-reduce</text><line class="edge" x1="156.0" y1="218.0" x2="182.0" y2="218.0" marker-end="url(#ah)"/><line class="edge" x1="476.0" y1="160.0" x2="506.0" y2="160.0" marker-end="url(#ah)"/><line class="edge" x1="506.0" y1="228.0" x2="476.0" y2="228.0" marker-end="url(#ah)"/><text class="t-muted" x="491.0" y="150.0" text-anchor="middle">slots</text><text class="t-muted" x="491.0" y="246.0" text-anchor="middle">logits</text><rect class="box-on" x="20.0" y="392.0" width="22.0" height="16.0" rx="4"/><text class="t-tick" x="50.0" y="405.0" text-anchor="start">built in minivllm</text><rect class="box-ghost" x="190.0" y="392.0" width="22.0" height="16.0" rx="4"/><text class="t-tick" x="220.0" y="405.0" text-anchor="start">in the paper, not built here</text></svg><figcaption>Figure 4 redrawn as a map of our package. Requests enter on the left. The scheduler holds the KV cache manager, with its block tables and its GPU block allocator. Worker 0 holds the cache engine and the model. engine.py is the loop that drives all of them. Dashed boxes are in the paper but not in our code.</figcaption></figure>

We left out two boxes. The CPU block allocator serves [swapping](vllm-when-memory-runs-out.md). Workers 1 to N-1 serve a model [split over many GPUs](vllm-one-model-on-many-gpus.md).

The code lives in [code/papers/vllm/minivllm](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm/minivllm). It uses PyTorch for arithmetic and transformers only for the weights. The first lines of our script count the lines of each file that are not blank:

```text
== 1. The package minivllm
  block_manager.py   151 lines
  kv_cache.py         27 lines
  attention.py        49 lines
  model.py            64 lines
  sequence.py         31 lines
  scheduler.py        71 lines
  engine.py          108 lines
  total              501 lines of Python (no CUDA)
```

| File | Box of Figure 4 | What it holds | Paper |
|---|---|---|---|
| `sequence.py` | Requests | Requests, their samples and the sampling settings | §4.4, §4.5 |
| `scheduler.py` | Scheduler | First come, first served; preemption by recomputation | §4.5 |
| `block_manager.py` | KV cache manager | Free list, reference counts, block tables, copy-on-write | §4.2 to §4.4 |
| `kv_cache.py` | Cache engine | One big tensor cut into blocks; the block copy | §4.2, §5.1 |
| `model.py` | Model shard | OPT written out by hand, reading its keys and values through block tables | §4.3 |
| `attention.py` | Model shard | PagedAttention: Eq. 4, and the fast versions the engine uses | §4.1 |
| `engine.py` | the arrows | The loop: schedule, run the model, sample, fork, free | §4.3, §5.2 |

**Preemption** stops a request and takes its blocks. **Recomputation** builds its cache again later. **Copy-on-write** copies a shared block before someone writes into it. Later pages explain all three.

A map does not show the order in which things act. The second picture does: one step of the engine, as calls from file to file.

<figure class="fig"><svg viewBox="0 0 760 446" role="img" aria-label="A sequence diagram of one step. The engine asks the scheduler for work; the scheduler gets slots and copies from the block manager. The engine copies blocks, then runs the model. In each layer the model writes keys and values to the cache and PagedAttention reads blocks. The logits go back to the engine, which forks and frees through the block manager."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">One step, in time order: which file calls which (read from top to bottom)</text><rect class="box-on" x="12.0" y="38.0" width="116.0" height="28.0" rx="6"/><text class="t-tick t-strong" x="70.0" y="57.0" text-anchor="middle">engine.py</text><line class="edge-dim" x1="70" y1="68" x2="70" y2="416"/><rect class="box-1" x="136.0" y="38.0" width="116.0" height="28.0" rx="6"/><text class="t-tick t-strong" x="194.0" y="57.0" text-anchor="middle">scheduler.py</text><line class="edge-dim" x1="194" y1="68" x2="194" y2="416"/><rect class="box-1" x="260.0" y="38.0" width="116.0" height="28.0" rx="6"/><text class="t-tick t-strong" x="318.0" y="57.0" text-anchor="middle">block_manager.py</text><line class="edge-dim" x1="318" y1="68" x2="318" y2="416"/><rect class="box-1" x="384.0" y="38.0" width="116.0" height="28.0" rx="6"/><text class="t-tick t-strong" x="442.0" y="57.0" text-anchor="middle">model.py</text><line class="edge-dim" x1="442" y1="68" x2="442" y2="416"/><rect class="box-1" x="508.0" y="38.0" width="116.0" height="28.0" rx="6"/><text class="t-tick t-strong" x="566.0" y="57.0" text-anchor="middle">attention.py</text><line class="edge-dim" x1="566" y1="68" x2="566" y2="416"/><rect class="box-1" x="632.0" y="38.0" width="116.0" height="28.0" rx="6"/><text class="t-tick t-strong" x="690.0" y="57.0" text-anchor="middle">kv_cache.py</text><line class="edge-dim" x1="690" y1="68" x2="690" y2="416"/><line class="edge-on" x1="74" y1="94" x2="190" y2="94" marker-end="url(#ah-on)"/><text class="t-tick" x="132.0" y="87.0" text-anchor="middle">1. schedule()</text><line class="edge-on" x1="198" y1="124" x2="314" y2="124" marker-end="url(#ah-on)"/><text class="t-tick" x="256.0" y="117.0" text-anchor="middle">2. allocate / append</text><line class="edge" x1="314" y1="154" x2="198" y2="154" marker-end="url(#ah)" stroke-dasharray="5 4"/><text class="t-tick" x="264.0" y="147.0" text-anchor="middle">3. slots, copies</text><line class="edge" x1="190" y1="184" x2="74" y2="184" marker-end="url(#ah)" stroke-dasharray="5 4"/><text class="t-tick" x="140.0" y="177.0" text-anchor="middle">4. SchedulerOutput</text><line class="edge-on" x1="74" y1="214" x2="686" y2="214" marker-end="url(#ah-on)"/><text class="t-tick" x="380.0" y="207.0" text-anchor="middle">5. copy_blocks(copies): copy-on-write first</text><line class="edge-on" x1="74" y1="244" x2="438" y2="244" marker-end="url(#ah-on)"/><text class="t-tick" x="256.0" y="237.0" text-anchor="middle">6. forward(Batch)</text><line class="edge-on" x1="446" y1="274" x2="686" y2="274" marker-end="url(#ah-on)"/><text class="t-tick" x="566.0" y="267.0" text-anchor="middle">7. write(slots, k, v)</text><line class="edge-on" x1="446" y1="304" x2="562" y2="304" marker-end="url(#ah-on)"/><text class="t-tick" x="504.0" y="297.0" text-anchor="middle">8. paged_attention</text><line class="edge-on" x1="570" y1="334" x2="686" y2="334" marker-end="url(#ah-on)"/><text class="t-tick" x="628.0" y="327.0" text-anchor="middle">9. read blocks</text><line class="edge" x1="438" y1="364" x2="74" y2="364" marker-end="url(#ah)" stroke-dasharray="5 4"/><text class="t-tick" x="264.0" y="357.0" text-anchor="middle">10. logits, one row per sequence</text><line class="edge-on" x1="74" y1="394" x2="314" y2="394" marker-end="url(#ah-on)"/><text class="t-tick" x="194.0" y="387.0" text-anchor="middle">11. fork() and free()</text><rect class="box-ghost" x="392" y="260" width="348" height="94" rx="6"/><text class="t-muted" x="740.0" y="370.0" text-anchor="end">steps 7 to 9 repeat in each of the 12 layers</text></svg><figcaption>One step of the engine as a sequence diagram. Time runs down. The engine asks the scheduler for work, the scheduler asks the block manager for slots, and the engine runs the model, which writes to the cache and reads blocks through PagedAttention. The logits go back to the engine, which samples, forks and frees.</figcaption></figure>

The engine asks the scheduler what to run (1 to 4), makes any block copies (5) and calls the model (6). In each layer, the model stores the new keys and values (7). Then PagedAttention reads all of them, old and new, block by block (8, 9). The engine then gets the **logits**, the scores of every possible next token. It picks the next tokens and tells the block manager about new samples and finished requests (10, 11).

The model is facebook/opt-125m, the smallest OPT, built like the OPT-13B of the paper. It has 12 layers and 12 attention heads of 64 numbers. We run it in FP32 on the CPU, so that our numbers can match the library's closely.

> [!DEFINITION] FP32
> A 32-bit floating-point number, 4 bytes, with about 7 correct decimal digits. Servers usually run models in FP16, 2 bytes.

## The KV cache as blocks {§4.1}

> [!PAPER] · §4.1 · page 5
> [![The opening of §4.1, with non-contiguous memory space, partitions the KV cache of each and fixed number of highlighted](/img/papers/vllm/p6-blocks.png)](/img/papers/vllm/p6-blocks.png)
>
> **What it says:** PagedAttention stores "continuous keys and values in non-contiguous memory space". It "partitions the KV cache of each" sequence into KV blocks, and each block holds the keys and values of a "fixed number of" tokens, the block size $$B$$.
>
> **What it means:**
>
> Think of a long text written on index cards instead of one long scroll. Each card holds four lines. The cards can lie anywhere on the desk, as long as a list says which card comes first, second and third.
>
> In code, we book one large tensor when the server starts and cut it into equal blocks. A block is not a separate allocation; it is a row number in that tensor.

> [!DEFINITION] KV block and block size
> A **KV block** is a fixed-size piece of the KV cache that holds the keys and values of $$B$$ consecutive tokens of one sequence. $$B$$ is the **block size**. The paper's experiments use $$B = 16$$; its Figures 5 to 8 use 4.

> [!DEFINITION] Tensor
> A block of numbers with a fixed number of axes, as PyTorch stores it. A list of numbers is a tensor with one axis, a table has two. Its **shape** lists the length of each axis, for example (12, 2, 9, 4, 12, 64).

> [!INFO] kv_cache.py: the memory itself
> **What it does.** It holds the whole KV cache in one tensor, stores new keys and values, and copies whole blocks. It is the "cache engine" of Figure 4.
>
> **Why it exists.** Asking the GPU for memory while a server runs is slow, and many small requests leave gaps. So the cache is booked once, at start-up, and cut into equal blocks. After that, "allocating" a block only means choosing a number.
>
> **The rule behind it.** All blocks have the same size, so any free block fits any request.

Here is the main part of the cache, from `kv_cache.py`, without the method that copies blocks. Look at the shape in the docstring first; the rest follows from it:

```python
class PagedKVCache:
    """GPU memory for keys and values, booked once at start-up and cut into num_blocks physical blocks.

    Shape: (layers, 2, num_blocks, block_size, heads, head_dim). Index 0 of the second axis holds keys, 1 values.
    Every layer uses the same block numbers, so one block table per sequence serves all layers."""

    def __init__(self, num_layers, num_blocks, block_size, num_heads, head_dim, dtype=torch.float32, device='cpu'):
        self.num_blocks, self.block_size = num_blocks, block_size
        self.data = torch.zeros(num_layers, 2, num_blocks, block_size, num_heads, head_dim, dtype=dtype, device=device)

    def blocks(self, layer):
        """Keys and values of one layer, each (num_blocks, block_size, heads, head_dim)."""
        return self.data[layer, 0], self.data[layer, 1]

    def write(self, layer, slots, k, v):
        """Store the new keys and values (t, heads, head_dim) at their slots (t,) = block * block_size + offset."""
        keys, values = self.blocks(layer)
        keys.view(-1, *keys.shape[2:])[slots] = k             # view the blocks as one long list of slots
        values.view(-1, *values.shape[2:])[slots] = v
```

Read the shape from left to right. There are 12 layers. Each layer has two halves, keys and values. Each half is cut into `num_blocks` blocks. Each block has `block_size` places for tokens, and each place holds 12 heads of 64 numbers.

> [!DEFINITION] Slot
> One token's place in the cache: place $$r$$ of physical block $$b$$. We number the slots one after the other, so slot $$b \cdot B + r$$ is place $$r$$ of block $$b$$. With $$B = 4$$, slot 15 is place 3 of block 3.

Now the method `write`, for a tiny cache of 9 blocks of 4. `view(-1, ...)` lays the 9 blocks end to end as one list of 36 slots, without copying. Then `[slots] = k` puts each new key at its slot. Two new tokens at slots 7 and 15 are stored by one line. They are the last places of blocks 1 and 3.

Every layer uses the same block number, so one block table per sequence serves all 12 layers. (In the paper's design, each layer and head has its own blocks. The authors saw no difference in speed.)

For OPT-125M in FP32, one token takes $$2 \times 12 \times 768 \times 4 = 73{,}728$$ bytes, 72 KB, and a block of 16 tokens takes 1.2 MB. Read the product as: keys and values, 12 layers, 768 numbers per layer (12 heads of 64), 4 bytes per number.

## PagedAttention, Eq. 4 {§4.1}

> [!PAPER] · §4.1 · page 5
> [![Equation 4 of the paper, with Denote the key block, wise computation and row vector of attention highlighted](/img/papers/vllm/p6-eq4.png)](/img/papers/vllm/p6-eq4.png)
>
> **What it says:** with the key block $$K_j$$ and value block $$V_j$$ of block $$j$$, attention "can be transformed into the following block-wise computation" (Eq. 4). $$A_{ij}$$ is the "row vector of attention score on $$j$$-th KV block".
>
> **What it means:**
>
> Ordinary attention compares the query of token $$i$$ with every earlier key. It turns the scores into weights that add up to 1, and mixes the values with those weights. Eq. 4 does exactly the same arithmetic, only grouped by block. It takes one block of keys, gets its scores, and later mixes that block's values.
>
> Nothing about the result changes. The weights still add up to 1 over all earlier tokens, because the bottom of the fraction sums over every block. What changes is that the computation never needs the keys side by side in one piece of memory. It needs only a way to find block 1, block 2 and block 3.

Here is Eq. 4. The $$\mathbf{1}$$ in the bottom is a column of ones; it adds up the $$B$$ exponentials of block $$t$$. (The paper prints it [inside the exponential](vllm-attention-block-by-block.md), which would add the scores too early.)

$$
A_{ij} = \frac{\exp\left(q_i^\top K_j / \sqrt{d}\right)}{\sum_{t=1}^{\lceil i/B \rceil} \exp\left(q_i^\top K_t / \sqrt{d}\right)\mathbf{1}}, \qquad o_i = \sum_{j=1}^{\lceil i/B \rceil} V_j A_{ij}^\top
$$

Read it from left to right. $$q_i$$ is the query of token $$i$$. $$K_j$$ holds the $$B$$ keys of block $$j$$, so $$q_i^\top K_j$$ is a row of $$B$$ scores, one per token of the block. Dividing by $$\sqrt{d}$$ keeps the scores in a good range.

$$\lceil i/B \rceil$$ is the number of blocks that hold tokens 1 to $$i$$ ("ceil" rounds up). The bottom adds the exponentials of all scores in all those blocks. So $$A_{ij}$$ is the row of $$B$$ weights for block $$j$$. In the last block, only the places up to token $$i$$ count. Last, $$V_j A_{ij}^\top$$ mixes the $$B$$ values of block $$j$$ with those weights, and $$o_i$$ adds the blocks together.

A tiny example you can check by hand. Take $$B = 2$$ and three tokens, so block 1 holds tokens 1 and 2 and block 2 holds token 3. Let the scores be 0, 0 and 0.693, whose exponentials are 1, 1 and 2. The bottom is $$(1 + 1) + 2 = 4$$.

So $$A_{i1} = (0.25, 0.25)$$ and $$A_{i2} = (0.5)$$. With values 4, 8 and 2, the output is $$4 \cdot 0.25 + 8 \cdot 0.25 + 2 \cdot 0.5 = 4$$. A softmax over all three tokens at once gives the same weights and the same 4.

> [!PAPER] · §4.1 · page 5
> [![The paragraph on the PagedAttention kernel, with identifies and fetches different KV blocks separately and not contiguous on the physical memory highlighted](/img/papers/vllm/p6-kernel.png)](/img/papers/vllm/p6-kernel.png)
>
> **What it says:** the PagedAttention kernel "identifies and fetches different KV blocks separately". In Figure 5 the three blocks of "Four score and seven years ago our fathers brought forth" are "not contiguous on the physical memory".
>
> **What it means:**
>
> The kernel walks the block table. For each entry it goes to that block, multiplies the query with the block's keys, and keeps the scores. Then it mixes each block's values. The order of the blocks in memory does not matter, only the order in the table.
>
> Our Method 1 is this walk, written as a Python loop. A real kernel runs the blocks in parallel on the GPU, but it computes the same numbers.

> [!DEFINITION] GPU kernel
> A function that runs on the GPU, with many threads working on it at once. Here it is the code that computes PagedAttention.

> [!INFO] attention.py: reading a scattered context
> **What it does.** It computes attention when the keys and values sit in scattered blocks. It has Eq. 4 block by block, a version for a prompt, and a version for many requests.
>
> **Why it exists.** Ordinary attention code expects the keys of one sequence side by side in memory. Paging breaks that, so attention must take a block table and find the keys itself.
>
> **A relative.** FlashAttention also splits the softmax into pieces, to keep each in fast on-chip memory.
>
> vLLM splits it by block because the blocks live in different places.

Method 1 is Eq. 4 word for word, from `attention.py`. It handles one query token. Watch for two loops: the first gets the scores of each block, the second mixes the values of each block.

```python
def paged_attention_eq4(q, k_blocks, v_blocks, block_table, context_len):
    """Eq. 4 for one query token i: q (H, D), the sequence's block table, tokens 1..context_len. Returns (H, D)."""
    B, D = k_blocks.shape[1], q.shape[-1]
    n_blocks = -(-context_len // B)                         # ceil(i / B) blocks hold the context
    scores = []
    for j in range(n_blocks):
        K_j = k_blocks[block_table[j]]                      # fetch block j from wherever it sits: (B, H, D)
        n_j = min(B, context_len - j * B)                   # the last block may be only partly filled
        scores.append(torch.einsum('hd,bhd->hb', q, K_j[:n_j]) / D ** 0.5)   # q_i^T K_j / sqrt(d): (H, n_j)
    # The denominator of Eq. 4 sums exp(...) over all blocks; we subtract the largest score first so that
    # exp() cannot overflow. This changes no result: it cancels between the top and the bottom of the fraction.
    m = torch.cat(scores, -1).max(-1, keepdim=True).values  # (H, 1)
    total = sum(torch.exp(s - m).sum(-1, keepdim=True) for s in scores)
    o = torch.zeros_like(q)
    for j, s in enumerate(scores):
        A_ij = torch.exp(s - m) / total                     # the attention scores on block j: (H, n_j)
        V_j = v_blocks[block_table[j]][:s.shape[-1]]        # (n_j, H, D)
        o += torch.einsum('hb,bhd->hd', A_ij, V_j)          # o_i = sum_j V_j A_ij^T
    return o
```

Walk through it with the test below: 10 tokens, $$B = 4$$, block table [7, 1, 3]. `n_blocks` is $$\lceil 10/4 \rceil = 3$$. For $$j = 0$$ the loop fetches physical block 7 and uses all 4 of its tokens. For $$j = 2$$ it fetches block 3, and `n_j` is $$10 - 8 = 2$$, because the last block holds only 2 tokens.

`einsum('hd,bhd->hb', ...)` means "for each head, the dot product of the query with each key". So each block gives 12 heads by `n_j` scores. The variable `total` is the bottom of Eq. 4, and the second loop is the top, block by block. Subtracting the largest score `m` keeps every exponential at 1 or below; in FP32, $$e^{89}$$ is already too large to store.

The engine uses a faster form: it gathers a sequence's blocks in table order, `blocks[block_table]`, then runs one ordinary attention. Method 2 is the library: we copy the blocks into one contiguous tensor and call PyTorch's `scaled_dot_product_attention`. We put 10 tokens, as in Figure 5, into physical blocks 7, 1 and 3, the numbers of Figure 6. The queries, keys and values are random numbers here, not a real model. In the output, look for the size of the differences, and for the last line:

```text
== 3. PagedAttention (Eq. 4): one query against 10 tokens in 3 scattered blocks of 4 (12 heads of 64)
  Eq. 4 block by block vs torch on a contiguous copy: max difference 4.2e-07
  gathered version (used by the engine) vs torch:     max difference 2.4e-07
  same blocks moved to physical 0, 5, 8 (new block table): max difference 0.0e+00
```

All three agree to within $$4.2 \times 10^{-7}$$, the size of rounding errors in FP32. The last line is the point of paging. We moved the same three blocks to other places in memory and changed only the block table. The output did not change at all, not even by one rounding error.

> [!TIP] Try it yourself
> A cache has blocks of 4. A sequence has the block table [5, 0, 6]. In which slot is token 9, counted from 0? How many tokens of its last block may attention read, if 10 tokens are stored?

<details><summary>The answer</summary>

9 = 2 × 4 + 1, so it is in logical block 2 at place 1. Entry 2 of the table is block 6, so the slot is 6 × 4 + 1 = 25. Ten tokens fill two blocks and 2 places of the third, so attention may read 2.

</details>

> [!TAKEAWAYS] Key takeaways
> - **Seven files, 501 lines.** Each one is a box of the paper's Figure 4.
> - **The whole cache is one tensor,** booked once. A block is only a row number in it.
> - **The same block number** serves all 12 layers, so each sequence needs one table.
> - **Equation 4 as a loop** matches PyTorch to $$4.2 \times 10^{-7}$$.
> - **Moving the blocks** and changing the table changed the output by exactly 0.

## Check yourself

<details><summary>Why do we subtract the largest score before the exponential?</summary>

So that no exponential becomes too large to store. The same factor is above and below the fraction, so it cancels.

</details>

<details><summary>Why does the loop need `n_j` for the last block?</summary>

The last block may be only partly full. Its empty places hold no keys, and attention must not read them.

</details>

<details><summary>Why is the result exactly the same after moving the blocks?</summary>

The loop reads the same numbers in the same order. Only the place in memory is different.

</details>

Who decides which block a token gets? [Block Tables in Code](vllm-block-tables-in-code.md) writes the bookkeeper.

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

