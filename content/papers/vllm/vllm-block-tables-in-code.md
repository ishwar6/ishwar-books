---
title: "Block Tables in Code"
description: "A list of free blocks, a counter for each block, and a table for each request: that is the whole bookkeeper. We write it and replay the paper's Figures 6 and 7 with a real model, token by token."
part: 6.2
covers: "§4.2, §4.3, rebuilt in Python"
date: 2026-10-24
tags: [llm-serving, kv-cache, pagedattention, from-scratch, python]
---
A cloakroom has numbered hooks. When you bring a coat, you get the next free hook, and the number goes on your ticket. When you leave, the hook is free again. Nobody at the desk needs to know how long you will stay.

Our small vLLM needs such a desk. Its hooks are **blocks**: pieces of one big tensor, each with room for the keys and values of a few tokens. This store is the **KV cache**. Its tickets are **block tables**. How much code does it take, and does it do what the paper draws? This page writes it and replays Figures 6 and 7.

## Physical blocks and block tables {§4.2}

> [!PAPER] · §4.2 · page 5
> [![The opening of §4.2, with logical pages to physical pages, non-contiguous physical memory pages and fixed-size KV blocks, like pages in virtual memory highlighted](/img/papers/vllm/p6-vm.png)](/img/papers/vllm/p6-vm.png)
>
> **What it says:** an operating system maps a program's "logical pages to physical pages", and contiguous logical pages can sit in "non-contiguous physical memory pages". vLLM organizes the KV cache as "fixed-size KV blocks, like pages in virtual memory".
>
> **What it means:**
>
> A program believes that its memory is one unbroken range. In fact its pages are scattered, and a page table translates each address. Each sequence gets the same illusion: logical blocks 0, 1, 2 in order, each stored in any physical block. [Paging](vllm-paging.md) explains virtual memory.

> [!PAPER] · §4.2 · pages 5 and 6
> [![The paragraph on logical KV blocks, with filled from left to right, unfilled positions, reserved for future generations and allocates a contiguous chunk of GPU DRAM highlighted](/img/papers/vllm/p6-logical.png)](/img/papers/vllm/p6-logical.png)
> [![The rest of the paragraph, with maintains block tables, the number of filled positions and without reserving it for all positions in highlighted](/img/papers/vllm/p6-table.png)](/img/papers/vllm/p6-table.png)
>
> **What it says:** logical blocks are "filled from left to right", and the "unfilled positions" of the last block are "reserved for future generations". A block engine "allocates a contiguous chunk of GPU DRAM" and cuts it into physical blocks. The manager "maintains block tables", which record the physical block of each logical block and "the number of filled positions". So the cache can grow "without reserving it for all positions in" advance.
>
> **What it means:**
>
> Three objects appear here, and each becomes a class in our code. The contiguous chunk is our `PagedKVCache` tensor. The list of free physical blocks is the `BlockAllocator`. The table per sequence is the `BlockTable`.

> [!DEFINITION] Logical and physical block
> A **logical block** is a block as the sequence sees it. Block 0 holds its first $$B$$ tokens, block 1 the next $$B$$, and so on. A **physical block** is a real block of the cache tensor, named by its number. The block table maps each logical block to a physical block.

> [!INFO] block_manager.py: the bookkeeper
> **What it does.** It keeps the list of free blocks, a count of owners for each block, and one block table per sequence. It never touches the numbers inside the blocks; it only hands out block numbers and slots.
>
> **Why it exists.** The scheduler must know whether the new tokens fit, and the model must know where they go. Both answers come from here, in plain Python.

The allocator and the block table, from `block_manager.py`. The allocator has three operations, take a block, share it and let go of it; the table translates a token's position into a slot:

```python
class BlockAllocator:
    """Hands out physical KV blocks by number and counts how many logical blocks point at each one (§4.4)."""

    def __init__(self, num_blocks):
        self.num_blocks = num_blocks
        self.free_list = list(range(num_blocks))[::-1]   # pop() hands out block 0 first, then 1, 2, ...
        self.ref_count = [0] * num_blocks

    def allocate(self):
        if not self.free_list:
            raise MemoryError('no free KV block')
        block = self.free_list.pop()
        self.ref_count[block] = 1
        return block

    def share(self, block):
        """One more logical block points at this physical block."""
        self.ref_count[block] += 1

    def free(self, block):
        """One logical block lets go; the physical block returns to the free list when nobody points at it."""
        self.ref_count[block] -= 1
        if self.ref_count[block] == 0:
            self.free_list.append(block)

    @property
    def num_free(self):
        return len(self.free_list)

@dataclass
class BlockTable:
    """The block table of one sequence (Figure 6): logical block j lives in physical block blocks[j]."""
    blocks: list = field(default_factory=list)
    num_tokens: int = 0                          # tokens whose keys and values are stored

    def filled(self, j, block_size):
        """The "# filled" column of Figure 6: how many slots of logical block j hold a token."""
        return min(block_size, self.num_tokens - j * block_size)

    def slot(self, pos, block_size):
        """Where token number pos lives: its physical block times the block size, plus its offset."""
        return self.blocks[pos // block_size] * block_size + pos % block_size
```

Follow a cache of 4 blocks. At the start, `free_list` is [3, 2, 1, 0]. The first `allocate` pops 0 from the end and sets its count to 1. If a second sequence shares block 0, `share` raises the count to 2. Each `free` lowers it by 1. 

Only when it reaches 0 does block 0 go back on the list. It goes to the end, so it is the next one to be used.

So the allocator is a stack of free block numbers: to allocate is to pop one, to free is to push it back. Both take the same tiny time, whatever the size of the cache.

The block table is a plain list plus a token count, because every block but the last is full. The method `slot` is the address translation of virtual memory, shown here for two tokens of our run:

<figure class="fig"><svg viewBox="0 0 720 244" role="img" aria-label="Two tokens of request B. "was" at position 2 is in logical block 0, place 2, which the block table maps to physical block 2, so its slot is 10. "the" at position 8 is in logical block 2, place 0, physical block 5, slot 20."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Where does a token live? Request B, block size 4, block table [2, 3, 5]</text><text class="t-label" x="65.0" y="56.0" text-anchor="middle">token</text><text class="t-label" x="170.0" y="56.0" text-anchor="middle">position p</text><text class="t-label" x="290.0" y="56.0" text-anchor="middle">p // 4, p % 4</text><text class="t-label" x="415.0" y="56.0" text-anchor="middle">block table</text><text class="t-label" x="530.0" y="56.0" text-anchor="middle">physical block</text><text class="t-label" x="650.0" y="56.0" text-anchor="middle">slot</text><rect class="box-2" x="20.0" y="70.0" width="90.0" height="40.0" rx="8"/><text class="t-tick" x="65.0" y="95.0" text-anchor="middle">"was"</text><line class="edge" x1="111.0" y1="90.0" x2="118.0" y2="90.0" marker-end="url(#ah)"/><rect class="box-2" x="120.0" y="70.0" width="100.0" height="40.0" rx="8"/><text class="t-tick" x="170.0" y="95.0" text-anchor="middle">2</text><line class="edge" x1="221.0" y1="90.0" x2="228.0" y2="90.0" marker-end="url(#ah)"/><rect class="box-2" x="230.0" y="70.0" width="120.0" height="40.0" rx="8"/><text class="t-tick" x="290.0" y="95.0" text-anchor="middle">logical 0, place 2</text><line class="edge" x1="351.0" y1="90.0" x2="358.0" y2="90.0" marker-end="url(#ah)"/><rect class="box-2" x="360.0" y="70.0" width="110.0" height="40.0" rx="8"/><text class="t-tick" x="415.0" y="95.0" text-anchor="middle">entry 0 = 2</text><line class="edge" x1="471.0" y1="90.0" x2="478.0" y2="90.0" marker-end="url(#ah)"/><rect class="box-2" x="480.0" y="70.0" width="100.0" height="40.0" rx="8"/><text class="t-tick" x="530.0" y="95.0" text-anchor="middle">block 2</text><line class="edge" x1="581.0" y1="90.0" x2="588.0" y2="90.0" marker-end="url(#ah)"/><rect class="box-on" x="590.0" y="70.0" width="120.0" height="40.0" rx="8"/><text class="t-tick" x="650.0" y="95.0" text-anchor="middle">2 x 4 + 2 = 10</text><rect class="box-2" x="20.0" y="136.0" width="90.0" height="40.0" rx="8"/><text class="t-tick" x="65.0" y="161.0" text-anchor="middle">"the"</text><line class="edge" x1="111.0" y1="156.0" x2="118.0" y2="156.0" marker-end="url(#ah)"/><rect class="box-2" x="120.0" y="136.0" width="100.0" height="40.0" rx="8"/><text class="t-tick" x="170.0" y="161.0" text-anchor="middle">8</text><line class="edge" x1="221.0" y1="156.0" x2="228.0" y2="156.0" marker-end="url(#ah)"/><rect class="box-2" x="230.0" y="136.0" width="120.0" height="40.0" rx="8"/><text class="t-tick" x="290.0" y="161.0" text-anchor="middle">logical 2, place 0</text><line class="edge" x1="351.0" y1="156.0" x2="358.0" y2="156.0" marker-end="url(#ah)"/><rect class="box-2" x="360.0" y="136.0" width="110.0" height="40.0" rx="8"/><text class="t-tick" x="415.0" y="161.0" text-anchor="middle">entry 2 = 5</text><line class="edge" x1="471.0" y1="156.0" x2="478.0" y2="156.0" marker-end="url(#ah)"/><rect class="box-2" x="480.0" y="136.0" width="100.0" height="40.0" rx="8"/><text class="t-tick" x="530.0" y="161.0" text-anchor="middle">block 5</text><line class="edge" x1="581.0" y1="156.0" x2="588.0" y2="156.0" marker-end="url(#ah)"/><rect class="box-on" x="590.0" y="136.0" width="120.0" height="40.0" rx="8"/><text class="t-tick" x="650.0" y="161.0" text-anchor="middle">5 x 4 + 0 = 20</text><text class="t-note" x="20.0" y="212.0" text-anchor="start">slot = physical block x block size + place</text><text class="t-tick" x="20.0" y="232.0" text-anchor="start">The slot is the token's address in the cache tensor. Every layer uses the same slot.</text></svg><figcaption>Address translation for two tokens of request B in our run. The position, divided by the block size, gives the logical block and the place in it. The block table turns the logical block into a physical block, and the slot follows. "was" lives at slot 10, "the" at slot 20.</figcaption></figure>

Take "the" at position 8. With $$B = 4$$, $$8 \,/\!/\, 4 = 2$$ and $$8 \bmod 4 = 0$$, so it is place 0 of logical block 2. Entry 2 of the table [2, 3, 5] is 5. So its slot is $$5 \times 4 + 0 = 20$$. Two divisions and one lookup find any token, however long the sequence.

## Decoding one request, step by step {§4.3}

> [!DEFINITION] Prompt phase and generation phase
> In the **prompt phase**, the model reads the whole prompt in one pass and stores the keys and values of all its tokens. In the **generation phase**, also called decoding, it writes one new token per step and stores that token's keys and values. [Reading Is Fast, Writing Is Slow](vllm-reading-is-fast-writing-is-slow.md) explains both.

> [!PAPER] · Figure 6 · page 6
> [![Figures 6 and 7 of the paper. Figure 6: request A with prompt Four score and seven years ago our; logical blocks 0 to 2 map to physical blocks 7, 1 and 3 through a block table with a filled column. Figure 7: requests A and B share the physical blocks](/img/papers/vllm/p6-figure6.png)](/img/papers/vllm/p6-figure6.png)
>
> **What it says:** "Block table translation in vLLM" (Figure 6), and "Storing the KV cache of two requests at the same time" (Figure 7).
>
> **What it means:**
>
> Figure 6 follows one request. The prompt "Four score and seven years ago our" has 7 tokens, so logical blocks 0 and 1 map to physical blocks 7 and 1. The circled numbers are the steps of the text below. Figure 7 adds request B, "It was the best of times", whose blocks sit between those of A.

> [!PAPER] · §4.3 · page 6
> [![Step 1 of §4.3, with does not require reserving the memory for the maximum possible generated, necessary KV blocks and The remaining slot is reserved for the highlighted](/img/papers/vllm/p6-step1.png)](/img/papers/vllm/p6-step1.png)
>
> **What it says:** vLLM "does not require reserving the memory for the maximum possible generated" length. It reserves "only the necessary KV blocks" for the prompt: 7 tokens need 2 blocks, the first 4 tokens in block 0 and the next 3 in block 1. "The remaining slot is reserved for the" generation phase.
>
> **What it means:**
>
> This is the whole difference from the systems of §3. The moment a request arrived, they booked the longest possible length, up to 2,048 slots.
>
> vLLM books 8, because 8 slots hold the 7 tokens it knows about. The one empty slot will be used at the very next step.

> [!PAPER] · §4.3 · page 6
> [![Steps 2 and 3 of §4.3, with one slot remains available in the last logical block, allocates a and new physical block highlighted](/img/papers/vllm/p6-step23.png)](/img/papers/vllm/p6-step23.png)
>
> **What it says:** at the first decoding step, "one slot remains available in the last logical block", so the new key and value go there and the "#filled" record goes from 3 to 4. At the second step the last block is full, so vLLM "allocates a new physical block" (block 3) and records it in the block table.
>
> **What it means:**
>
> A new block is taken only when a token has nowhere else to go. Taking a block is one pop from a list, so the question of how long the answer will be never needs an answer.

> [!NOTE] Demand paging
> Taking memory only when it is first needed is **demand paging**. An operating system loads a page of a program the first time the program touches it. In the same way, vLLM takes a KV block the first time a token needs a place.

Steps 1 to 3 are two methods of our `BlockManager`. It has one allocator, a dictionary `tables` with the block table of each sequence, and a list `copies` of copies to make. The prompt step calls `allocate`. Each decoding step calls `append_slot`. Both return slots, the addresses that `PagedKVCache.write` needs:

```python
    def allocate(self, seq_id, num_tokens):
        """Prompt phase (§4.3, step 1): book only the blocks that the prompt fills. Returns the prompt's slots."""
        t = BlockTable([self.allocator.allocate() for _ in range(cdiv(num_tokens, self.block_size))], num_tokens)
        self.tables[seq_id] = t
        return [t.slot(p, self.block_size) for p in range(num_tokens)]

    def append_slot(self, seq_id):
        """Find the slot of the next token (§4.3, steps 2 and 3; §4.4, copy-on-write). Returns the slot."""
        t, B = self.tables[seq_id], self.block_size
        if t.num_tokens % B == 0:                          # last block full: map a new logical block
            t.blocks.append(self.allocator.allocate())
        else:
            last = t.blocks[-1]
            if self.allocator.ref_count[last] > 1:         # the last block is shared: copy it before writing
                new = self.allocator.allocate()
                self.copies.append((last, new))            # the block engine copies the data later
                self.allocator.free(last)                  # ref count of the old block goes down by one
                t.blocks[-1] = new
        slot = t.slot(t.num_tokens, B)
        t.num_tokens += 1
        return slot
```

`cdiv` is division that rounds up: 7 tokens need $$\lceil 7/4 \rceil = 2$$ blocks. So `allocate` pops 2 blocks, builds the table, and returns 7 slots, one per prompt token.

Now `append_slot`, for request A after its 7-token prompt. `num_tokens` is 7, and $$7 \bmod 4 = 3$$, not 0. So the last block has room: this is step 2 of the paper. The block is not shared, so no copy. The slot is place 3 of the last block, and the count becomes 8.

At the next call, $$8 \bmod 4 = 0$$: the last block is full. The first branch takes a new block, which is step 3 of the paper. The branch for a shared block belongs to §4.4, and [the next page](vllm-many-requests-one-pass.md) uses it.

The prompt step already chooses the first new token. Its key and value are stored one step later, when the model reads it.

Now we replay Figures 6 and 7 with the real model. OPT puts a start token, `</s>`, before every prompt. So "Four score and seven years ago" is 7 tokens, like the paper's prompt. B is "It was the best of times", also 7 tokens. Block size 4, a cache of 9 physical blocks, as in the figures. In the output, watch the "filled" count of each request's last block, and the count of free blocks:

```text
== 2. Block tables (Figures 6 and 7): block size 4, a cache of 9 physical blocks
  after the prompt step:
    A logical 0 -> physical 0, filled 4: </s> | Four | score | and
    A logical 1 -> physical 1, filled 3: seven | years | ago
    B logical 0 -> physical 2, filled 4: </s> | It | was | the
    B logical 1 -> physical 3, filled 3: best | of | times
    free blocks: 5 of 9
  after the decoding step 1:
    A logical 0 -> physical 0, filled 4: </s> | Four | score | and
    A logical 1 -> physical 1, filled 4: seven | years | ago | ,
    B logical 0 -> physical 2, filled 4: </s> | It | was | the
    B logical 1 -> physical 3, filled 4: best | of | times | ,
    free blocks: 5 of 9
  after the decoding step 2:
    A logical 0 -> physical 0, filled 4: </s> | Four | score | and
    A logical 1 -> physical 1, filled 4: seven | years | ago | ,
    A logical 2 -> physical 4, filled 1: the
    B logical 0 -> physical 2, filled 4: </s> | It | was | the
    B logical 1 -> physical 3, filled 4: best | of | times | ,
    B logical 2 -> physical 5, filled 1: the
    free blocks: 3 of 9
```

<figure class="fig"><svg viewBox="0 0 720 400" role="img" aria-label="Two requests with their logical blocks on the left and the nine physical blocks on the right. Each logical block points to a physical block; neighbouring logical blocks sit in physical blocks that are not neighbours."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Our run: two requests, block size 4, 9 physical blocks (after decoding step 2)</text><text class="t-tick" x="586.0" y="48.0" text-anchor="middle">physical KV blocks</text><text class="t-tick" x="462.0" y="73.0" text-anchor="end">block 0</text><rect class="box-1" x="470.0" y="56.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="497.0" y="73.5" text-anchor="middle">&lt;/s&gt;</text><rect class="box-1" x="528.0" y="56.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="555.0" y="73.5" text-anchor="middle">Four</text><rect class="box-1" x="586.0" y="56.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="613.0" y="73.5" text-anchor="middle">score</text><rect class="box-1" x="644.0" y="56.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="671.0" y="73.5" text-anchor="middle">and</text><text class="t-tick" x="462.0" y="105.0" text-anchor="end">block 1</text><rect class="box-1" x="470.0" y="88.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="497.0" y="105.5" text-anchor="middle">seven</text><rect class="box-1" x="528.0" y="88.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="555.0" y="105.5" text-anchor="middle">years</text><rect class="box-1" x="586.0" y="88.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="613.0" y="105.5" text-anchor="middle">ago</text><rect class="box-1" x="644.0" y="88.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="671.0" y="105.5" text-anchor="middle">,</text><text class="t-tick" x="462.0" y="137.0" text-anchor="end">block 2</text><rect class="box-2" x="470.0" y="120.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="497.0" y="137.5" text-anchor="middle">&lt;/s&gt;</text><rect class="box-2" x="528.0" y="120.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="555.0" y="137.5" text-anchor="middle">It</text><rect class="box-2" x="586.0" y="120.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="613.0" y="137.5" text-anchor="middle">was</text><rect class="box-2" x="644.0" y="120.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="671.0" y="137.5" text-anchor="middle">the</text><text class="t-tick" x="462.0" y="169.0" text-anchor="end">block 3</text><rect class="box-2" x="470.0" y="152.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="497.0" y="169.5" text-anchor="middle">best</text><rect class="box-2" x="528.0" y="152.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="555.0" y="169.5" text-anchor="middle">of</text><rect class="box-2" x="586.0" y="152.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="613.0" y="169.5" text-anchor="middle">times</text><rect class="box-2" x="644.0" y="152.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="671.0" y="169.5" text-anchor="middle">,</text><text class="t-tick" x="462.0" y="201.0" text-anchor="end">block 4</text><rect class="box-1" x="470.0" y="184.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="497.0" y="201.5" text-anchor="middle">the</text><rect class="box" x="528.0" y="184.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="555.0" y="201.5" text-anchor="middle"></text><rect class="box" x="586.0" y="184.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="613.0" y="201.5" text-anchor="middle"></text><rect class="box" x="644.0" y="184.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="671.0" y="201.5" text-anchor="middle"></text><text class="t-tick" x="462.0" y="233.0" text-anchor="end">block 5</text><rect class="box-2" x="470.0" y="216.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="497.0" y="233.5" text-anchor="middle">the</text><rect class="box" x="528.0" y="216.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="555.0" y="233.5" text-anchor="middle"></text><rect class="box" x="586.0" y="216.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="613.0" y="233.5" text-anchor="middle"></text><rect class="box" x="644.0" y="216.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="671.0" y="233.5" text-anchor="middle"></text><text class="t-tick" x="462.0" y="265.0" text-anchor="end">block 6</text><rect class="box" x="470.0" y="248.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="497.0" y="265.5" text-anchor="middle"></text><rect class="box" x="528.0" y="248.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="555.0" y="265.5" text-anchor="middle"></text><rect class="box" x="586.0" y="248.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="613.0" y="265.5" text-anchor="middle"></text><rect class="box" x="644.0" y="248.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="671.0" y="265.5" text-anchor="middle"></text><text class="t-tick" x="462.0" y="297.0" text-anchor="end">block 7</text><rect class="box" x="470.0" y="280.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="497.0" y="297.5" text-anchor="middle"></text><rect class="box" x="528.0" y="280.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="555.0" y="297.5" text-anchor="middle"></text><rect class="box" x="586.0" y="280.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="613.0" y="297.5" text-anchor="middle"></text><rect class="box" x="644.0" y="280.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="671.0" y="297.5" text-anchor="middle"></text><text class="t-tick" x="462.0" y="329.0" text-anchor="end">block 8</text><rect class="box" x="470.0" y="312.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="497.0" y="329.5" text-anchor="middle"></text><rect class="box" x="528.0" y="312.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="555.0" y="329.5" text-anchor="middle"></text><rect class="box" x="586.0" y="312.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="613.0" y="329.5" text-anchor="middle"></text><rect class="box" x="644.0" y="312.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="671.0" y="329.5" text-anchor="middle"></text><text class="t-label" x="40.0" y="60.0" text-anchor="start">request A: logical blocks</text><rect class="box-1" x="80.0" y="70.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="107.0" y="87.5" text-anchor="middle">&lt;/s&gt;</text><rect class="box-1" x="138.0" y="70.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="165.0" y="87.5" text-anchor="middle">Four</text><rect class="box-1" x="196.0" y="70.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="223.0" y="87.5" text-anchor="middle">score</text><rect class="box-1" x="254.0" y="70.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="281.0" y="87.5" text-anchor="middle">and</text><text class="t-tick" x="70.0" y="87.0" text-anchor="end">0</text><text class="t-mono" x="318.0" y="87.0" text-anchor="start">-&gt; 0</text><line class="edge" x1="352.0" y1="83.0" x2="410.0" y2="69.0" marker-end="url(#ah)"/><rect class="box-1" x="80.0" y="102.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="107.0" y="119.5" text-anchor="middle">seven</text><rect class="box-1" x="138.0" y="102.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="165.0" y="119.5" text-anchor="middle">years</text><rect class="box-1" x="196.0" y="102.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="223.0" y="119.5" text-anchor="middle">ago</text><rect class="box-1" x="254.0" y="102.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="281.0" y="119.5" text-anchor="middle">,</text><text class="t-tick" x="70.0" y="119.0" text-anchor="end">1</text><text class="t-mono" x="318.0" y="119.0" text-anchor="start">-&gt; 1</text><line class="edge" x1="352.0" y1="115.0" x2="410.0" y2="101.0" marker-end="url(#ah)"/><rect class="box-1" x="80.0" y="134.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="107.0" y="151.5" text-anchor="middle">the</text><rect class="box" x="138.0" y="134.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="165.0" y="151.5" text-anchor="middle"></text><rect class="box" x="196.0" y="134.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="223.0" y="151.5" text-anchor="middle"></text><rect class="box" x="254.0" y="134.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="281.0" y="151.5" text-anchor="middle"></text><text class="t-tick" x="70.0" y="151.0" text-anchor="end">2</text><text class="t-mono" x="318.0" y="151.0" text-anchor="start">-&gt; 4</text><line class="edge" x1="352.0" y1="147.0" x2="410.0" y2="197.0" marker-end="url(#ah)"/><text class="t-label" x="40.0" y="240.0" text-anchor="start">request B: logical blocks</text><rect class="box-2" x="80.0" y="250.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="107.0" y="267.5" text-anchor="middle">&lt;/s&gt;</text><rect class="box-2" x="138.0" y="250.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="165.0" y="267.5" text-anchor="middle">It</text><rect class="box-2" x="196.0" y="250.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="223.0" y="267.5" text-anchor="middle">was</text><rect class="box-2" x="254.0" y="250.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="281.0" y="267.5" text-anchor="middle">the</text><text class="t-tick" x="70.0" y="267.0" text-anchor="end">0</text><text class="t-mono" x="318.0" y="267.0" text-anchor="start">-&gt; 2</text><line class="edge" x1="352.0" y1="263.0" x2="410.0" y2="133.0" marker-end="url(#ah)"/><rect class="box-2" x="80.0" y="282.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="107.0" y="299.5" text-anchor="middle">best</text><rect class="box-2" x="138.0" y="282.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="165.0" y="299.5" text-anchor="middle">of</text><rect class="box-2" x="196.0" y="282.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="223.0" y="299.5" text-anchor="middle">times</text><rect class="box-2" x="254.0" y="282.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="281.0" y="299.5" text-anchor="middle">,</text><text class="t-tick" x="70.0" y="299.0" text-anchor="end">1</text><text class="t-mono" x="318.0" y="299.0" text-anchor="start">-&gt; 3</text><line class="edge" x1="352.0" y1="295.0" x2="410.0" y2="165.0" marker-end="url(#ah)"/><rect class="box-2" x="80.0" y="314.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="107.0" y="331.5" text-anchor="middle">the</text><rect class="box" x="138.0" y="314.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="165.0" y="331.5" text-anchor="middle"></text><rect class="box" x="196.0" y="314.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="223.0" y="331.5" text-anchor="middle"></text><rect class="box" x="254.0" y="314.0" width="54.0" height="26.0" rx="4"/><text class="t-tick" x="281.0" y="331.5" text-anchor="middle"></text><text class="t-tick" x="70.0" y="331.0" text-anchor="end">2</text><text class="t-mono" x="318.0" y="331.0" text-anchor="start">-&gt; 5</text><line class="edge" x1="352.0" y1="327.0" x2="410.0" y2="229.0" marker-end="url(#ah)"/></svg><figcaption>Our run after decoding step 2. Each request has three logical blocks in order. Their physical blocks interleave: request A owns blocks 0, 1 and 4, request B owns 2, 3 and 5. Blocks 6 to 8 are still free.</figcaption></figure>

This is Figure 6, step by step. After the prompt, each request holds 2 blocks, and its second block is filled 3 of 4. In step 1 the model reads ",", the token it chose in the prompt step, and its key and value fill the free slot. Filled goes from 3 to 4, and no block is taken. In step 2 it reads "the", the last block is full, and each request gets a new physical block.

Our allocator takes the last number on its free list. In a fresh cache that is the lowest one, so the numbers differ from the paper's 7, 1 and 3. That changes nothing. Request A's logical block 1 is in physical block 1 and its logical block 2 is in physical block 4, with B's blocks in between. This is Figure 7.

> [!TIP] Try it yourself
> The free list is [5, 4, 3], and `pop()` takes from the end. Blocks hold 4 tokens. A prompt of 6 tokens arrives, then 3 decoding steps run. Which blocks does the request hold, and how full is the last one?

<details><summary>The answer</summary>

6 tokens need 2 blocks: 3 and 4. Tokens 7 and 8 fill block 4. Token 9 finds it full and takes block 5, which then holds 1 token. The table is [3, 4, 5].

</details>

> [!TAKEAWAYS] Key takeaways
> - **The allocator is a stack of numbers.** Taking a block is one pop, and giving it back is one push.
> - **A counter for each block** says how many tables use it. Only at 0 does it go back.
> - **The slot of a token** is `blocks[p // B] * B + p % B`, for any position `p`.
> - **A new block is taken when the last one is full,** or when a shared one must be copied. In our replay, this happened at decoding step 2, as in the paper.

## Check yourself

<details><summary>Why does the table need only one number for the fill level, and not one for each block?</summary>

All blocks but the last are full. The count of stored tokens says how full the last one is.

</details>

<details><summary>Our run used blocks 0, 1 and 4, and the paper's figure 7, 1 and 3. Does it matter?</summary>

No. The table says where each block is. Any free block is as good as any other.

</details>

<details><summary>What does the code do when no block is free?</summary>

`allocate` raises an error. The scheduler must check before it asks, and stop a request if needed.

</details>

One bookkeeper can serve many requests. [Many Requests, One Pass](vllm-many-requests-one-pass.md) runs them through the model together.

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

