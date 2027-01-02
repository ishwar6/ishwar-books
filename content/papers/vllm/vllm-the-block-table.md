---
title: "The Block Table: How a Request Grows"
description: "A short list says where each block of a request lives and how full it is. We find a token through it like a byte through a page table, and replay the paper's Figure 6 with a real model, step by step."
part: 3.3
covers: "§4.2, the start of §4.3, Figure 6"
date: 2026-10-24
tags: [llm-serving, pagedattention, kv-cache, gpu-memory, block-table]
---
A request has 7 tokens, and it holds two blocks of four places. The next token fits into the last free place. The one after that does not. Where does it go, and how will attention find it there?

The answer is a list with two numbers for each block. This page shows the **KV cache manager**, the part of vLLM that keeps these lists. The KV cache is the store of keys and values that a request needs for all its tokens. We follow the example of the paper, "Four score and seven years ago our", and watch the list change.

## The KV cache manager {§4.2}

> [!PAPER] · §4.2 · page 5
> [![The opening of §4.2, with virtual memory, logical pages to physical pages, non-contiguous physical memory pages, needs not to be fully reserved in advance and fixed-size KV blocks, like pages in virtual memory highlighted](/img/papers/vllm/p3-vm.png)](/img/papers/vllm/p3-vm.png)
>
> **What it says:** the memory manager is analogous to "virtual memory" in operating systems, which maps a program's "logical pages to physical pages". Contiguous logical pages can sit in "non-contiguous physical memory pages", and physical memory "needs not to be fully reserved in advance". vLLM organizes the KV cache as "fixed-size KV blocks, like pages in virtual memory".
>
> **What it means:**
>
> This is the page table of an operating system. The paragraph names the two gifts of paging that vLLM wants. The first is freedom of place: a request sees its cache as one row, but the pieces sit anywhere. The second is freedom of time: memory is given when it is needed, not booked at the start.
>
> [Three Kinds of Waste](vllm-three-kinds-of-waste.md) counts what the lack of each gift costs. Without freedom of place, gaps between chunks were external fragmentation. Without freedom of time, the slots booked for future tokens were reserved memory, and the slots never reached were internal fragmentation.

> [!PAPER] · §4.2 · page 5
> [![The paragraph on logical KV blocks, with logical KV blocks, filled from left to right, unfilled positions are reserved for future generations, block engine and contiguous chunk of GPU DRAM highlighted](/img/papers/vllm/p3-logical.png)](/img/papers/vllm/p3-logical.png)
>
> **What it says:** a request's cache is a series of "logical KV blocks", "filled from left to right" as tokens arrive. The last block's "unfilled positions are reserved for future generations". On each GPU, a "block engine" allocates a "contiguous chunk of GPU DRAM" and divides it into physical blocks (continued on the next page).
>
> **What it means:**
>
> A **logical block** is a block as the request sees it. Counting from 0, block 0 holds its tokens 0 to 3, block 1 its tokens 4 to 7, and so on, always in order. A **physical block** is a real piece of GPU memory, with a number. The two are different things, and keeping them apart is the whole trick.
>
> Note the twist in the last sentence. vLLM does allocate one large contiguous chunk, once, when the server starts. It then cuts that chunk into equal physical blocks and never asks the GPU for memory again. The fragmentation problem came from one chunk for each request. One chunk for the whole server, cut into equal blocks, has no such problem.

> [!DEFINITION] DRAM
> Dynamic random-access memory, the main memory of a computer or a GPU. On a GPU it is the memory that holds the weights and the KV cache: 40 or 80 GB on an A100.

> [!PAPER] · §4.2 · page 6
> [![The end of §4.2, with physical KV blocks, block tables, number of filled positions and without reserving it for all positions in advance highlighted](/img/papers/vllm/p3-block-table.png)](/img/papers/vllm/p3-block-table.png)
>
> **What it says:** the KV block manager keeps "block tables", the mapping between logical and "physical KV blocks" of each request. Each entry records the physical block of a logical block and the "number of filled positions". This lets vLLM grow the cache "without reserving it for all positions in advance".
>
> **What it means:**
>
> A block table is a short list, one row per logical block. Each row has two numbers: where the block is, and how full it is. A request of 1,000 tokens in blocks of 16 needs a table of 63 rows. That table and one list of free blocks are all the bookkeeping we need here.
>
> The "number of filled positions" matters for two reasons. Attention must read only the filled slots of the last block, not the empty ones. And the manager must know when the last block is full, because that is the moment to map a new one.

> [!DEFINITION] Block table
> The list that maps each logical block of a request to a physical block of GPU memory, with the number of filled slots in each. It plays the role of an operating system's page table.

### Finding one token: the page-table lookup again

Now we can put the two lookups side by side. On the left, the operating system finds byte 10,000. On the right, vLLM finds the key of token 9, "forth", for request A of the paper's Figure 6. Its block table sends logical blocks 0, 1 and 2 to physical blocks 7, 1 and 3. We count positions from 0, as the code does.

<figure class="fig"><svg viewBox="0 0 720 380" role="img" aria-label="Left: the address 10,000 splits into page 2 and offset 1,808; the page table sends page 2 to frame 7; the physical address is 30,480. Right: token 9, forth, splits into logical block 2 and offset 1; the block table sends logical block 2 to physical block 3; the token sits in slot 13 of the pool."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="180.0" y="24.0" text-anchor="middle">Operating system: a byte</text><text class="t-title" x="540.0" y="24.0" text-anchor="middle">vLLM: a token</text><rect class="box" x="80.0" y="40.0" width="200.0" height="30.0" rx="6"/><text class="t-tick t-strong" x="180.0" y="59.5" text-anchor="middle">address 10,000</text><line class="edge" x1="140.0" y1="72.0" x2="110.0" y2="94.0" marker-end="url(#ah)"/><line class="edge" x1="220.0" y1="72.0" x2="250.0" y2="94.0" marker-end="url(#ah)"/><rect class="box-on" x="20.0" y="98.0" width="150.0" height="30.0" rx="6"/><text class="t-tick t-strong" x="95.0" y="117.5" text-anchor="middle">page 2</text><rect class="box-2" x="190.0" y="98.0" width="150.0" height="30.0" rx="6"/><text class="t-tick t-strong" x="265.0" y="117.5" text-anchor="middle">offset 1,808</text><text class="t-tick" x="180.0" y="146.0" text-anchor="middle">10,000 = 2 × 4,096 + 1,808</text><text class="t-label" x="170.0" y="172.0" text-anchor="end">page table</text><rect class="box" x="20.0" y="180.0" width="72.0" height="24.0" rx="6"/><text class="t-tick" x="56.0" y="196.5" text-anchor="middle">page 0</text><rect class="box" x="98.0" y="180.0" width="72.0" height="24.0" rx="6"/><text class="t-tick" x="134.0" y="196.5" text-anchor="middle">frame 5</text><rect class="box" x="20.0" y="208.0" width="72.0" height="24.0" rx="6"/><text class="t-tick" x="56.0" y="224.5" text-anchor="middle">page 1</text><rect class="box" x="98.0" y="208.0" width="72.0" height="24.0" rx="6"/><text class="t-tick" x="134.0" y="224.5" text-anchor="middle">frame 2</text><rect class="box-on" x="20.0" y="236.0" width="72.0" height="24.0" rx="6"/><text class="t-tick" x="56.0" y="252.5" text-anchor="middle">page 2</text><rect class="box-on" x="98.0" y="236.0" width="72.0" height="24.0" rx="6"/><text class="t-tick" x="134.0" y="252.5" text-anchor="middle">frame 7</text><rect class="box" x="20.0" y="264.0" width="72.0" height="24.0" rx="6"/><text class="t-tick" x="56.0" y="280.5" text-anchor="middle">page 3</text><rect class="box" x="98.0" y="264.0" width="72.0" height="24.0" rx="6"/><text class="t-tick" x="134.0" y="280.5" text-anchor="middle">frame 0</text><line class="edge" x1="50.0" y1="130.0" x2="50.0" y2="176.0" marker-end="url(#ah)"/><line class="edge" x1="174.0" y1="248.0" x2="206.0" y2="248.0" marker-end="url(#ah)"/><rect class="box-on" x="210.0" y="233.0" width="130.0" height="30.0" rx="6"/><text class="t-tick t-strong" x="275.0" y="252.5" text-anchor="middle">frame 7</text><line class="edge" x1="265.0" y1="130.0" x2="265.0" y2="230.0" marker-end="url(#ah)"/><text class="t-mono" x="180.0" y="318.0" text-anchor="middle">7 × 4,096 + 1,808 = 30,480</text><rect class="box" x="440.0" y="40.0" width="200.0" height="30.0" rx="6"/><text class="t-tick t-strong" x="540.0" y="59.5" text-anchor="middle">token 9, "forth"</text><line class="edge" x1="500.0" y1="72.0" x2="470.0" y2="94.0" marker-end="url(#ah)"/><line class="edge" x1="580.0" y1="72.0" x2="610.0" y2="94.0" marker-end="url(#ah)"/><rect class="box-on" x="380.0" y="98.0" width="150.0" height="30.0" rx="6"/><text class="t-tick t-strong" x="455.0" y="117.5" text-anchor="middle">logical block 2</text><rect class="box-2" x="550.0" y="98.0" width="150.0" height="30.0" rx="6"/><text class="t-tick t-strong" x="625.0" y="117.5" text-anchor="middle">offset 1</text><text class="t-tick" x="540.0" y="146.0" text-anchor="middle">9 = 2 × 4 + 1</text><text class="t-label" x="530.0" y="172.0" text-anchor="end">block table</text><rect class="box" x="380.0" y="180.0" width="72.0" height="24.0" rx="6"/><text class="t-tick" x="416.0" y="196.5" text-anchor="middle">logical 0</text><rect class="box" x="458.0" y="180.0" width="72.0" height="24.0" rx="6"/><text class="t-tick" x="494.0" y="196.5" text-anchor="middle">phys. 7</text><rect class="box" x="380.0" y="208.0" width="72.0" height="24.0" rx="6"/><text class="t-tick" x="416.0" y="224.5" text-anchor="middle">logical 1</text><rect class="box" x="458.0" y="208.0" width="72.0" height="24.0" rx="6"/><text class="t-tick" x="494.0" y="224.5" text-anchor="middle">phys. 1</text><rect class="box-on" x="380.0" y="236.0" width="72.0" height="24.0" rx="6"/><text class="t-tick" x="416.0" y="252.5" text-anchor="middle">logical 2</text><rect class="box-on" x="458.0" y="236.0" width="72.0" height="24.0" rx="6"/><text class="t-tick" x="494.0" y="252.5" text-anchor="middle">phys. 3</text><line class="edge" x1="410.0" y1="130.0" x2="410.0" y2="176.0" marker-end="url(#ah)"/><line class="edge" x1="534.0" y1="248.0" x2="566.0" y2="248.0" marker-end="url(#ah)"/><rect class="box-on" x="570.0" y="233.0" width="130.0" height="30.0" rx="6"/><text class="t-tick t-strong" x="635.0" y="252.5" text-anchor="middle">physical block 3</text><line class="edge" x1="625.0" y1="130.0" x2="625.0" y2="230.0" marker-end="url(#ah)"/><text class="t-mono" x="540.0" y="318.0" text-anchor="middle">3 × 4 + 1 = slot 13 of the pool</text><text class="t-tick" x="360.0" y="352.0" text-anchor="middle">The same three moves: split the number, look the first part up, add the second part back.</text></svg><figcaption>The same lookup twice. Left: address 10,000 splits into page 2 and offset 1,808, the page table sends page 2 to frame 7, and the byte is at 30,480. Right: token 9 splits into logical block 2 and offset 1, the block table sends logical block 2 to physical block 3, and the token is in slot 13 of the pool.</figcaption></figure>

The three moves are the same. Split the position by the block size: 9 = 2 × 4 + 1, so token 9 is in logical block 2 at offset 1. Look up logical block 2 in the block table: physical block 3. Put it back together: 3 × 4 + 1 = 13, the slot number if the pool is seen as one long row.

Our script does the lookup with one small function. We call it once with a page table and once with request A's block table. Then we check the key and value that it finds against the library's contiguous cache, for all 10 tokens in all 12 layers:

```python
def locate(t, table, B):
    """The address split of paging. t: a position (a token, or a byte address). table: physical number of each
    logical block (or page). Returns (logical block, offset, physical block, slot in the pool as one long row)."""
    j, off = t // B, t % B                                      # which block, and where inside it
    phys = table[j]                                             # one look into the table
    return j, off, phys, phys * B + off
```

```text
== 8. Finding a token through the block table, like an address through a page table
the operating system (Background page): page size 4,096 bytes, page table [5, 2, 7, 0]
  address 10,000 -> page 2, offset 1,808 -> frame 7 -> physical address 30,480
vLLM (request A of Figure 6): block size 4, block table [7, 1, 3]
  token 0     'Four' -> logical block 0, offset 0 -> physical block 7 -> slot 28 of the pool
  token 4    'years' -> logical block 1, offset 0 -> physical block 1 -> slot  4 of the pool
  token 7  'fathers' -> logical block 1, offset 3 -> physical block 1 -> slot  7 of the pool
  token 8  'brought' -> logical block 2, offset 0 -> physical block 3 -> slot 12 of the pool
  token 9    'forth' -> logical block 2, offset 1 -> physical block 3 -> slot 13 of the pool
keys and values found this way against the library's contiguous cache, 10 tokens x 12 layers: max difference 8.6e-06
```

One function serves both worlds. The same three lines turn address 10,000 into 30,480 and token 9 into slot 13. The keys found through the table match the library's keys to $$8.6 \times 10^{-6}$$. They are not equal to the last bit. Our engine computed them a step at a time, and the library computed all ten in one pass. So the additions ran in a different order.

Neighbours in the request are not neighbours in memory. Tokens 7 and 8 are next to each other in the sentence, but they sit in slots 7 and 12. That is the price of paging, and the reason the kernel needs the table.

### The manager in code

Here is our KV cache manager, the `PagedKVCache` class of the script. It owns the physical blocks of every layer, a free list, and one block table per request. The first block shows the allocator. The second shows the one important method, `append_slot`, which finds the slot for the next token:

```python
class BlockAllocator:
    """Hands out physical block numbers from a free list, and takes them back."""
    def __init__(self, order):
        self.free = list(order)

    def allocate(self):
        if not self.free:
            raise MemoryError('no free KV block')
        return self.free.pop(0)

    def release(self, block):
        self.free.append(block)
```

```python
    def append_slot(self, req):
        """Reserve the slot for one new token: the next free position of the last logical block,
        or a new physical block when the last one is full. Returns (physical block, offset)."""
        table = self.tables.setdefault(req, [])
        if not table or table[-1][1] == self.B:                 # last block full (or none yet): map a new one
            table.append([self.alloc.allocate(), 0])
        phys, filled = table[-1]
        table[-1][1] += 1                                       # the "# filled" column of the block table
        return phys, filled
```

Six lines of logic carry the whole policy of §4.2. A new physical block is taken from the free list only when the last block is full. The keys and values themselves live in two tensors of shape (layers, physical blocks, $$B$$, heads, head size). The model writes each new token's key and value at the slot that `append_slot` returned.

## Decoding, step by step: Figure 6 {§4.3}

> [!PAPER] · Figure 6 · page 6
> [![Figures 6 and 7 side by side. Figure 6: request A with the prompt Four score and seven years ago our, its logical KV blocks, a block table with physical block numbers 7, 1, 3 and filled counts 4, 3 to 4, 1, and nine physical blocks on GPU DRAM. Figure 7 on the right shows two requests in one set of physical blocks](/img/papers/vllm/p3-figure6.png)](/img/papers/vllm/p3-figure6.png)
>
> **What it says:** Figure 6, "Block table translation in vLLM": request A with the prompt "Four score and seven years ago our" and the outputs "fathers", "brought". On the left, its logical KV blocks. In the middle, the block table: physical block 7 with 4 filled, physical block 1 with "3 → 4" filled, physical block 3 with 1 filled. On the right, nine physical KV blocks "on GPU DRAM". (Figure 7, on the right of the crop, is [on the next page](vllm-many-requests-in-one-pool.md).)
>
> **What it means:**
>
> Follow the arrows. Logical block 0, "Four score and seven", is stored in physical block 7. Logical block 1, "years ago our fathers", is in physical block 1. Logical block 2, "brought", is in physical block 3. Physical blocks 0, 2, 4, 5, 6 and 8 are free for other requests.
>
> The circled numbers 1, 2 and 3 mark the order in which the slots were filled. The text of §4.3 walks through them. We do the same with our code and a real model.

> [!PAPER] · §4.3 · page 6
> [![The first step of the walk-through, with does not require reserving the memory for the maximum possible generated, reserves only the necessary KV blocks, 7 and 1, respectively, conventional self-attention and The remaining slot is reserved highlighted](/img/papers/vllm/p3-step1.png)](/img/papers/vllm/p3-step1.png)
>
> **What it says:** step 1: vLLM "does not require reserving the memory for the maximum possible generated" length. It "reserves only the necessary KV blocks" for the prompt. The prompt has 7 tokens, so logical blocks 0 and 1 map to physical blocks "7 and 1, respectively". The prefill step uses a "conventional self-attention" algorithm. "The remaining slot is reserved" for the generation phase.
>
> **What it means:**
>
> Seven tokens need $$\lceil 7/4 \rceil = 2$$ blocks: four tokens in the first, three in the second. The request now holds 8 slots for 7 tokens. In an older system, the same request held 2,048 slots from the start.
>
> The prefill step reads the whole prompt at once, so it does not need PagedAttention. It computes attention the ordinary way, over keys and values it has just made. On the side, it writes those keys and values into the blocks, where the later steps will find them.

> [!DEFINITION] Prefill
> Another name for the prompt phase. It is the first pass: it reads all prompt tokens at once and fills the KV cache with their keys and values.

> [!PAPER] · §4.3 · page 6
> [![Steps 2 and 3 of the walk-through, with PagedAttention algorithm on physical blocks 7 and 1, #filled record is updated, allocates a new physical block (physical block 3) highlighted](/img/papers/vllm/p3-step23.png)](/img/papers/vllm/p3-step23.png)
>
> **What it says:** step 2: the first decoding step runs the "PagedAttention algorithm on physical blocks 7 and" 1. One slot is still free in the last logical block, so the new token's KV cache goes there, and the block table's "#filled record is updated". Step 3: the last block is full, so vLLM "allocates a new physical block (physical block 3)" and records it in the block table.
>
> **What it means:**
>
> The prefill has already chosen the first output word, "fathers". Its key and value do not exist yet. The next step reads the word, makes them, and stores them.
>
> Step 2 is the cheap case: the new token fits in a block the request already has. The only change in the ledger is one number, 3 becomes 4. Step 3 is the expensive case, and it is still cheap: take one block from the free list and add one row to the table.
>
> This is memory "on demand". At no point does the request hold more than one block it has not filled. The next new block is mapped only at the step that needs it.

We ran this walk-through on OPT-125M. The prompt is the paper's own, exactly 7 tokens in the OPT tokenizer. The model then gets the paper's outputs "fathers", "brought" and "forth", one per step. We feed those words ourselves, because the small model would write something else (its own first choice is "team"). Our free list starts with blocks 7, 1 and 3, so the numbers match the figure. The core of each step is the start of our `forward` function:

```python
    n = len(ids)
    slots = [cache.append_slot(req) for _ in range(n)]          # the KV cache manager reserves the slots first
```

Then, in each layer, the new keys and values go into those slots. A step with many tokens uses ordinary attention; a step with one token uses `paged_attention`:

```python
        for t, (phys, off) in enumerate(slots):                 # write the new keys and values into their blocks
            cache.K[l, phys, off], cache.V[l, phys, off] = k[t], v[t]
        if n > 1:
            o = causal_attention(q, k, v)
        else:
            o = paged_attention(q[0], cache, l, cache.tables[req])[None]
```

In the output, watch the block table grow by one row only at "brought". At the end, the script prints what sits in each of the 9 physical blocks:

```text
== 1. Figure 6: the block table of request A, step by step (block size 4, real OPT-125M)
prompt: 7 tokens ['Four', 'score', 'and', 'seven', 'years', 'ago', 'our']; we then feed the outputs "fathers", "brought", "forth"
prefill  (7 tokens): logical 0 -> physical 7 (4 filled)  logical 1 -> physical 1 (3 filled)
          model's top next token: ' team'
decode 1 ('fathers'): logical 0 -> physical 7 (4 filled)  logical 1 -> physical 1 (4 filled)
decode 2 ('brought'): logical 0 -> physical 7 (4 filled)  logical 1 -> physical 1 (4 filled)  logical 2 -> physical 3 (1 filled)
decode 3 (  'forth'): logical 0 -> physical 7 (4 filled)  logical 1 -> physical 1 (4 filled)  logical 2 -> physical 3 (2 filled)
physical blocks now (9 blocks of 4 slots; "." = free slot, "-" = free block):
  block 0:        -
  block 1:    years      ago      our  fathers
  block 2:        -
  block 3:  brought    forth        .        .
  block 4:        -
  block 5:        -
  block 6:        -
  block 7:     Four    score      and    seven
  block 8:        -
```

<figure class="fig"><svg viewBox="0 0 720 506" role="img" aria-label="Four snapshots of request A. After the prefill of 7 tokens, logical blocks 0 and 1 map to physical blocks 7 and 1, with 4 and 3 slots filled. Fathers fills the last slot of physical block 1. Brought needs logical block 2, which maps to a new physical block 3. Forth goes into the second slot of block 3."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Request A, block size 4: the block table and the 9 physical blocks after each step</text><text class="t-label" x="20.0" y="50.0" text-anchor="start">step</text><text class="t-label" x="196.0" y="50.0" text-anchor="start">block table</text><text class="t-label" x="440.0" y="50.0" text-anchor="start">physical blocks 0 to 8</text><text class="t-tick t-strong" x="20.0" y="82.0" text-anchor="start">prefill</text><text class="t-tick" x="20.0" y="100.0" text-anchor="start">7 tokens</text><text class="t-tick" x="20.0" y="118.0" text-anchor="start">2 blocks</text><rect class="box" x="196.0" y="66.0" width="220.0" height="22.0" rx="6"/><text class="t-tick" x="306.0" y="81.5" text-anchor="middle">logical 0 -&gt; physical 7  (4 filled)</text><rect class="box" x="196.0" y="92.0" width="220.0" height="22.0" rx="6"/><text class="t-tick" x="306.0" y="107.5" text-anchor="middle">logical 1 -&gt; physical 1  (3 filled)</text><text class="t-tick" x="450.0" y="79.0" text-anchor="end">0</text><rect class="box-ghost" x="456.0" y="66.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="66.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="66.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="66.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="542.0" y="79.0" text-anchor="end">1</text><rect class="box-1" x="548.0" y="66.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="565.0" y="66.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="582.0" y="66.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="599.0" y="66.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="634.0" y="79.0" text-anchor="end">2</text><rect class="box-ghost" x="640.0" y="66.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="66.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="66.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="66.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="450.0" y="105.0" text-anchor="end">3</text><rect class="box-ghost" x="456.0" y="92.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="92.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="92.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="92.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="542.0" y="105.0" text-anchor="end">4</text><rect class="box-ghost" x="548.0" y="92.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="565.0" y="92.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="582.0" y="92.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="599.0" y="92.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="634.0" y="105.0" text-anchor="end">5</text><rect class="box-ghost" x="640.0" y="92.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="92.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="92.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="92.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="450.0" y="131.0" text-anchor="end">6</text><rect class="box-ghost" x="456.0" y="118.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="118.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="118.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="118.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="542.0" y="131.0" text-anchor="end">7</text><rect class="box-1" x="548.0" y="118.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="565.0" y="118.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="582.0" y="118.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="599.0" y="118.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="634.0" y="131.0" text-anchor="end">8</text><rect class="box-ghost" x="640.0" y="118.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="118.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="118.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="118.0" width="15.0" height="18.0" rx="3"/><line class="grid" x1="20" y1="156" x2="700" y2="156"/><text class="t-tick t-strong" x="20.0" y="190.0" text-anchor="start">+ "fathers"</text><text class="t-tick" x="20.0" y="208.0" text-anchor="start">8 tokens</text><text class="t-tick" x="20.0" y="226.0" text-anchor="start">2 blocks</text><rect class="box" x="196.0" y="174.0" width="220.0" height="22.0" rx="6"/><text class="t-tick" x="306.0" y="189.5" text-anchor="middle">logical 0 -&gt; physical 7  (4 filled)</text><rect class="box-on" x="196.0" y="200.0" width="220.0" height="22.0" rx="6"/><text class="t-tick" x="306.0" y="215.5" text-anchor="middle">logical 1 -&gt; physical 1  (4 filled)</text><text class="t-tick" x="450.0" y="187.0" text-anchor="end">0</text><rect class="box-ghost" x="456.0" y="174.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="174.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="174.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="174.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="542.0" y="187.0" text-anchor="end">1</text><rect class="box-1" x="548.0" y="174.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="565.0" y="174.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="582.0" y="174.0" width="15.0" height="18.0" rx="3"/><rect class="box-4" x="599.0" y="174.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="634.0" y="187.0" text-anchor="end">2</text><rect class="box-ghost" x="640.0" y="174.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="174.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="174.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="174.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="450.0" y="213.0" text-anchor="end">3</text><rect class="box-ghost" x="456.0" y="200.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="200.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="200.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="200.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="542.0" y="213.0" text-anchor="end">4</text><rect class="box-ghost" x="548.0" y="200.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="565.0" y="200.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="582.0" y="200.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="599.0" y="200.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="634.0" y="213.0" text-anchor="end">5</text><rect class="box-ghost" x="640.0" y="200.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="200.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="200.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="200.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="450.0" y="239.0" text-anchor="end">6</text><rect class="box-ghost" x="456.0" y="226.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="226.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="226.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="226.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="542.0" y="239.0" text-anchor="end">7</text><rect class="box-1" x="548.0" y="226.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="565.0" y="226.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="582.0" y="226.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="599.0" y="226.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="634.0" y="239.0" text-anchor="end">8</text><rect class="box-ghost" x="640.0" y="226.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="226.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="226.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="226.0" width="15.0" height="18.0" rx="3"/><line class="grid" x1="20" y1="264" x2="700" y2="264"/><text class="t-tick t-strong" x="20.0" y="298.0" text-anchor="start">+ "brought"</text><text class="t-tick" x="20.0" y="316.0" text-anchor="start">9 tokens</text><text class="t-tick" x="20.0" y="334.0" text-anchor="start">3 blocks</text><rect class="box" x="196.0" y="282.0" width="220.0" height="22.0" rx="6"/><text class="t-tick" x="306.0" y="297.5" text-anchor="middle">logical 0 -&gt; physical 7  (4 filled)</text><rect class="box" x="196.0" y="308.0" width="220.0" height="22.0" rx="6"/><text class="t-tick" x="306.0" y="323.5" text-anchor="middle">logical 1 -&gt; physical 1  (4 filled)</text><rect class="box-on" x="196.0" y="334.0" width="220.0" height="22.0" rx="6"/><text class="t-tick" x="306.0" y="349.5" text-anchor="middle">logical 2 -&gt; physical 3  (1 filled)</text><text class="t-tick" x="450.0" y="295.0" text-anchor="end">0</text><rect class="box-ghost" x="456.0" y="282.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="282.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="282.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="282.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="542.0" y="295.0" text-anchor="end">1</text><rect class="box-1" x="548.0" y="282.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="565.0" y="282.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="582.0" y="282.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="599.0" y="282.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="634.0" y="295.0" text-anchor="end">2</text><rect class="box-ghost" x="640.0" y="282.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="282.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="282.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="282.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="450.0" y="321.0" text-anchor="end">3</text><rect class="box-4" x="456.0" y="308.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="308.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="308.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="308.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="542.0" y="321.0" text-anchor="end">4</text><rect class="box-ghost" x="548.0" y="308.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="565.0" y="308.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="582.0" y="308.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="599.0" y="308.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="634.0" y="321.0" text-anchor="end">5</text><rect class="box-ghost" x="640.0" y="308.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="308.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="308.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="308.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="450.0" y="347.0" text-anchor="end">6</text><rect class="box-ghost" x="456.0" y="334.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="334.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="334.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="334.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="542.0" y="347.0" text-anchor="end">7</text><rect class="box-1" x="548.0" y="334.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="565.0" y="334.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="582.0" y="334.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="599.0" y="334.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="634.0" y="347.0" text-anchor="end">8</text><rect class="box-ghost" x="640.0" y="334.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="334.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="334.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="334.0" width="15.0" height="18.0" rx="3"/><line class="grid" x1="20" y1="372" x2="700" y2="372"/><text class="t-tick t-strong" x="20.0" y="406.0" text-anchor="start">+ "forth"</text><text class="t-tick" x="20.0" y="424.0" text-anchor="start">10 tokens</text><text class="t-tick" x="20.0" y="442.0" text-anchor="start">3 blocks</text><rect class="box" x="196.0" y="390.0" width="220.0" height="22.0" rx="6"/><text class="t-tick" x="306.0" y="405.5" text-anchor="middle">logical 0 -&gt; physical 7  (4 filled)</text><rect class="box" x="196.0" y="416.0" width="220.0" height="22.0" rx="6"/><text class="t-tick" x="306.0" y="431.5" text-anchor="middle">logical 1 -&gt; physical 1  (4 filled)</text><rect class="box-on" x="196.0" y="442.0" width="220.0" height="22.0" rx="6"/><text class="t-tick" x="306.0" y="457.5" text-anchor="middle">logical 2 -&gt; physical 3  (2 filled)</text><text class="t-tick" x="450.0" y="403.0" text-anchor="end">0</text><rect class="box-ghost" x="456.0" y="390.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="390.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="390.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="390.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="542.0" y="403.0" text-anchor="end">1</text><rect class="box-1" x="548.0" y="390.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="565.0" y="390.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="582.0" y="390.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="599.0" y="390.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="634.0" y="403.0" text-anchor="end">2</text><rect class="box-ghost" x="640.0" y="390.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="390.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="390.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="390.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="450.0" y="429.0" text-anchor="end">3</text><rect class="box-1" x="456.0" y="416.0" width="15.0" height="18.0" rx="3"/><rect class="box-4" x="473.0" y="416.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="416.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="416.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="542.0" y="429.0" text-anchor="end">4</text><rect class="box-ghost" x="548.0" y="416.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="565.0" y="416.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="582.0" y="416.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="599.0" y="416.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="634.0" y="429.0" text-anchor="end">5</text><rect class="box-ghost" x="640.0" y="416.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="416.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="416.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="416.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="450.0" y="455.0" text-anchor="end">6</text><rect class="box-ghost" x="456.0" y="442.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="473.0" y="442.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="490.0" y="442.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="507.0" y="442.0" width="15.0" height="18.0" rx="3"/><text class="t-tick t-strong" x="542.0" y="455.0" text-anchor="end">7</text><rect class="box-1" x="548.0" y="442.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="565.0" y="442.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="582.0" y="442.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="599.0" y="442.0" width="15.0" height="18.0" rx="3"/><text class="t-tick" x="634.0" y="455.0" text-anchor="end">8</text><rect class="box-ghost" x="640.0" y="442.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="657.0" y="442.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="674.0" y="442.0" width="15.0" height="18.0" rx="3"/><rect class="box-ghost" x="691.0" y="442.0" width="15.0" height="18.0" rx="3"/><rect class="box-1" x="440.0" y="484.0" width="12.0" height="12.0" rx="3"/><text class="t-tick" x="458.0" y="494.0" text-anchor="start">filled slot</text><rect class="box-4" x="530.0" y="484.0" width="12.0" height="12.0" rx="3"/><text class="t-tick" x="548.0" y="494.0" text-anchor="start">slot written in this step</text></svg><figcaption>The walk-through of Figure 6, from our run. Each row is one step: the block table in the middle and the nine physical blocks on the right. The table row that changed and the slot written in that step are highlighted. Only "brought" needs a new physical block.</figcaption></figure>

Read the picture one row at a time. After the prefill, the table has two rows and the memory has 7 filled slots, in blocks 7 and 1. "fathers" changes one number in the table, 3 to 4, and fills the last slot of block 1. "brought" finds no free slot, so the table gets a third row and block 3 appears in memory. "forth" again changes only a number.

The block table after "brought" is the paper's table, row for row: 7 with 4 filled, 1 with 4 filled, 3 with 1 filled. We went one step further, to "forth", which fills a second slot of block 3. That is the state of the paper's Figure 5, and the step whose attention we [checked against the library](vllm-attention-block-by-block.md#does-paged-attention-give-the-same-answer). The physical blocks hold the words exactly where Figure 6 draws them.

> [!TIP] Try it yourself
> Blocks hold 4 tokens, and the block table is [7, 1, 3]. In which slot of the pool is token 3, counted from 0? Which token is the first one that needs a fourth block?

<details><summary>The answer</summary>

3 = 0 × 4 + 3, so it is in logical block 0 at offset 3. Logical block 0 is physical block 7, so the slot is 7 × 4 + 3 = 31. Three blocks hold tokens 0 to 11, so token 12 needs a new block.

</details>

> [!TAKEAWAYS] Key takeaways
> - **A logical block** is a block as the request sees it. **A physical block** is a real piece of GPU memory. The block table joins them.
> - **One division and one look** find any token. In our run, the same function turned address 10,000 into 30,480 and token 9 into slot 13.
> - **A new block is taken only when the last one is full.** This rule is about six lines of code.
> - **Our replay gave the table of Figure 6,** row for row: physical blocks 7, 1 and 3.

## Check yourself

<details><summary>Why does each row of the table also store the number of filled slots?</summary>

Attention must read only filled slots. And the manager must know when the last block is full.

</details>

<details><summary>Why is the prompt read with ordinary attention?</summary>

Its keys and values are all made in the same pass, so they are already side by side. They are then written into the blocks for later steps.

</details>

<details><summary>Does vLLM still allocate one big contiguous piece of memory?</summary>

Yes, once, when the server starts. It cuts this piece into equal blocks. Requests only get blocks.

</details>

One request is easy. [Many Requests in One Pool](vllm-many-requests-in-one-pool.md) puts several in the same memory, and asks how large a block should be.

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

