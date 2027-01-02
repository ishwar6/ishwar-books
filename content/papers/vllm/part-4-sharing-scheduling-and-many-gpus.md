---
title: "Many Answers, One Prompt: Blocks That Are Shared"
description: "Four answers to one question do not need four copies of the question. Block tables point at the same blocks, a counter keeps them safe, and a block is copied only when somebody writes. We build it and match the library on all 96 tokens."
part: 4.1
covers: "§4.4, parallel sampling, Figure 8"
date: 2026-10-24
tags: [llm-serving, inference, kv-cache, beam-search, tensor-parallelism]
---

A writing app asks a model for a title for your story, and it asks for three separate answers. It sends one prompt, and the model writes three texts. To write each word, it needs the **KV cache** of everything before that word: the stored keys and values. The prompt is the same for all three. Does the server store it three times?

Older systems did. This page shows how vLLM stores it once, and what happens at the moment when the three answers go different ways.

Here is the whole system, redrawn from the paper's Figure 4. Requests come in on the left. The scheduler in the middle decides which requests run, and its KV cache manager keeps the block tables. The workers on the right are the GPUs that run the model. [Part 3](part-3-pagedattention.md) explains the block tables and the GPU block allocator.

These five pages add the three highlighted pieces. They are the reference counts in the block tables (§4.4), the CPU block allocator (§4.5) and the model shards on several GPUs (§4.6).

<figure class="fig"><svg viewBox="0 0 720 330" role="img" aria-label="Requests enter the scheduler. Inside it, the KV cache manager holds the block tables with reference counts, a GPU block allocator and a CPU block allocator. The scheduler sends work to workers 0 to N-1, each with a cache engine and a model shard. The block tables, the CPU block allocator and the model shards are highlighted as the subject of this part."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Where this part sits in vLLM (a redraw of the paper's Figure 4)</text><rect class="box" x="20.0" y="120.0" width="110.0" height="96.0" rx="10"/><text class="t-tick t-strong" x="75.0" y="142.0" text-anchor="middle">Requests</text><rect class="box-ghost" x="34.0" y="152.0" width="82.0" height="16.0" rx="4"/><text class="t-tick" x="75.0" y="164.5" text-anchor="middle">request 1</text><rect class="box-ghost" x="34.0" y="172.0" width="82.0" height="16.0" rx="4"/><text class="t-tick" x="75.0" y="184.5" text-anchor="middle">request 2</text><rect class="box-ghost" x="34.0" y="192.0" width="82.0" height="16.0" rx="4"/><text class="t-tick" x="75.0" y="204.5" text-anchor="middle">request 3</text><line class="edge" x1="132.0" y1="168.0" x2="160.0" y2="168.0" marker-end="url(#ah)"/><rect class="box" x="162.0" y="40.0" width="290.0" height="270.0" rx="12"/><text class="t-tick t-strong" x="307.0" y="62.0" text-anchor="middle">Scheduler</text><text class="t-tick" x="307.0" y="80.0" text-anchor="middle">who runs, who waits, who is preempted (§4.5)</text><rect class="box-ghost" x="178.0" y="94.0" width="258.0" height="202.0" rx="10"/><text class="t-tick t-strong" x="307.0" y="114.0" text-anchor="middle">KV cache manager</text><rect class="box-on" x="192.0" y="126.0" width="230.0" height="40.0" rx="6"/><text class="t-tick" x="307.0" y="150.5" text-anchor="middle">Block tables, ref counts (§4.4)</text><rect class="box-1" x="192.0" y="182.0" width="230.0" height="40.0" rx="6"/><text class="t-tick" x="307.0" y="206.5" text-anchor="middle">GPU block allocator</text><rect class="box-on" x="192.0" y="238.0" width="230.0" height="40.0" rx="6"/><text class="t-tick" x="307.0" y="262.5" text-anchor="middle">CPU block allocator (§4.5)</text><line class="edge" x1="454.0" y1="168.0" x2="486.0" y2="168.0" marker-end="url(#ah)"/><rect class="box" x="488.0" y="40.0" width="214.0" height="116.0" rx="10"/><text class="t-tick t-strong" x="595.0" y="62.0" text-anchor="middle">Worker 0</text><rect class="box-1" x="502.0" y="74.0" width="186.0" height="30.0" rx="6"/><text class="t-tick" x="595.0" y="93.5" text-anchor="middle">Cache engine</text><rect class="box-on" x="502.0" y="112.0" width="186.0" height="30.0" rx="6"/><text class="t-tick" x="595.0" y="131.5" text-anchor="middle">Model shard (§4.6)</text><rect class="box" x="488.0" y="194.0" width="214.0" height="116.0" rx="10"/><text class="t-tick t-strong" x="595.0" y="216.0" text-anchor="middle">Worker N-1</text><rect class="box-1" x="502.0" y="228.0" width="186.0" height="30.0" rx="6"/><text class="t-tick" x="595.0" y="247.5" text-anchor="middle">Cache engine</text><rect class="box-on" x="502.0" y="266.0" width="186.0" height="30.0" rx="6"/><text class="t-tick" x="595.0" y="285.5" text-anchor="middle">Model shard (§4.6)</text><text class="t-tick t-strong" x="595.0" y="178.0" text-anchor="middle">. . .</text><rect class="box-on" x="20.0" y="300.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="38.0" y="310.0" text-anchor="start">explained in this part</text></svg><figcaption>The parts of vLLM, after the paper's Figure 4. The highlighted boxes are new in these pages: the reference counts that let block tables share blocks, the CPU block allocator that holds preempted requests, and the model shards that split one model over several GPUs.</figcaption></figure>

## Blocks and block tables, in brief

Three words carry this whole page. Here they are, in one line each.

> [!DEFINITION] KV block
> A fixed-size piece of the KV cache. It holds the keys and values of $$B$$ tokens, for example 4 or 16. When vLLM starts, it cuts all the cache memory of a GPU into such blocks.

> [!DEFINITION] Logical and physical block
> A **logical block** is a place in one request's own list: its first block, its second block, and so on. A **physical block** is a real block in GPU memory, with a number. Logical block 1 of a request can live in physical block 26.

> [!DEFINITION] Block table
> The list that maps each logical block of a request to its physical block. The table `[370, 26]` means: logical block 0 is physical block 370, and logical block 1 is physical block 26.

Two requests whose tables hold the same number point at the same memory. That one fact makes everything in §4.4 possible.

## Many answers from one prompt {§4.4}

> [!PAPER] · §4.4 · page 6
> [![The opening of §4.4, with greedy decoding and sampling, more complex decoding scenarios and more opportunities for memory sharing highlighted](/img/papers/vllm/p4-intro.png)](/img/papers/vllm/p4-intro.png)
>
> **What it says:** §4.3 covered "greedy decoding and sampling", where one prompt gives one answer. Real services must offer "more complex decoding scenarios", and these give "more opportunities for memory sharing".
>
> **What it means:**
>
> Until now, one request meant one sequence: one prompt, one answer, one block table. Many products break that rule. A code assistant shows three suggestions. A translator searches several candidate translations and keeps the best. A company puts the same long instructions in front of every user's question.
>
> In all these cases, several sequences start with the same tokens. The cache of a token depends only on the token itself, its place and the tokens before it, as [Part 2](part-2-why-memory-is-the-bottleneck.md) shows. So these sequences have identical caches for their common start. The question of this section is how to store that common part once.

> [!DEFINITION] Greedy decoding and sampling
> Two ways to pick the next token. **Greedy decoding** always takes the most likely token. **Sampling** draws the token at random, with the model's probabilities as weights, so the same prompt can give different answers.

## Parallel sampling {§4.4}

Start with a tiny example. A user sends the prompt "The best pizza topping is" and asks for three answers. The model samples three times and might write " mushrooms", " pineapple" and " extra cheese". This is **parallel sampling**: one prompt, several answers drawn at random, all made at the same time.

Each answer is its own sequence: the same prompt tokens, then its own new tokens. All three need the keys and values of the prompt tokens at every step. A system that gives each sequence its own contiguous cache stores the keys and values of the prompt three times. The keys and values are identical in all three copies, because they depend only on the prompt.

Where is this used? A code assistant shows several suggestions and lets the programmer choose. A chat service can show two answers and ask which one the user likes. Some systems draw many answers and keep the best one by some score. In all of these, the prompt is shared and the answers are not.

> [!PAPER] · §4.4 · pages 6 to 7
> [![The paragraph on parallel sampling, with multiple sampled outputs for a single input prompt highlighted](/img/papers/vllm/p4-sampling-1.png)](/img/papers/vllm/p4-sampling-1.png)
> [![Its continuation on page 7, with a request generates multiple sequences and the KV cache of the prompt to be shared highlighted](/img/papers/vllm/p4-sampling-2.png)](/img/papers/vllm/p4-sampling-2.png)
>
> **What it says:** in program assistants, a model makes "multiple sampled outputs for a single input prompt", and the user picks one. From here on, the paper assumes that "a request generates multiple sequences". With paged memory, this lets "the KV cache of the prompt to be shared".
>
> **What it means:**
>
> Note the change of words. A **request** is now what the user sent. A **sequence** is one prompt-plus-answer inside it. One request can hold four sequences, all with the same prompt and four different answers.
>
> The prompt is computed once, in the prompt phase, so its keys and values exist once. The question is whether the system copies them four times or lets four sequences point at one copy.

> [!PAPER] · Figure 8 · page 7
> [![Figure 8 of the paper (left of the crop): samples A1 and A2 each have logical blocks 0 and 1. Both map logical block 0 to physical block 7, holding Four score and seven. A1's logical block 1 points to a new physical block 3, a copy-on-write copy holding years ago our fathers; A2's points to physical block 1, holding years ago our mothers. A label says Ref count 2 to 1](/img/papers/vllm/p4-figure8.png)](/img/papers/vllm/p4-figure8.png)
>
> **What it says:** "Parallel sampling example." Two samples, A1 and A2, share the prompt "Four score and seven years ago our". A1 writes "fathers" and A2 writes "mothers". A red arrow marks "Copy-on-write", and a label says "Ref count: 2 → 1".
>
> **What it means:**
>
> Read the middle column first. It is GPU memory, nine physical blocks of four slots. The prompt sits in physical block 7 ("Four score and seven") and physical block 1 ("years ago our" plus one free slot). On both sides, each sample has its own block table with two logical blocks. Both tables point at blocks 7 and 1.
>
> Then the samples write their first new token. A1 wants to write first, but block 1 is shared. So block 1 is copied to block 3, and A1 writes "fathers" there. After the copy, block 1 has one owner left, so its count drops from 2 to 1. Now A2 may write "mothers" straight into block 1.

> [!NOTE] How an operating system copies a program
> A running program can call `fork()`. The call makes a second program, the child, that starts as an exact copy of the first, the parent. A real copy of all its memory would be slow. So parent and child get page tables that point at the same physical pages, and each page counts how many page tables point at it.
>
> When either program writes to a page, the operating system copies that one page first.
>
> vLLM does this too, with blocks of tokens in the place of pages of bytes. The paper says so itself: "similar to the copy-on-write technique in OS virtual memory (e.g., when forking a process)".

> [!PAPER] · §4.4 · page 7
> [![The paragraph that explains Figure 8, with reserve space for one copy, mapped to the same physical blocks, reference count and are both 2 highlighted](/img/papers/vllm/p4-refcount.png)](/img/papers/vllm/p4-refcount.png)
>
> **What it says:** both outputs share the prompt, so vLLM will "reserve space for one copy" of it. The logical blocks of both sequences are "mapped to the same physical blocks". Each physical block gets a "reference count"; for blocks 7 and 1 the counts "are both 2".
>
> **What it means:**
>
> A reference count is a tally on each physical block: how many block tables point here right now. It answers one question. Is anyone else using this block?
>
> The count makes two things safe. A block goes back to the free list only when its count reaches 0, so nobody loses data that another sequence still reads. And a sequence may write into a block only when the count is 1, so nobody changes data that another sequence still reads.

> [!DEFINITION] Reference count
> A number kept for each shared object: how many users point at it. Each new user adds 1; each user that leaves takes 1 away. At 0 the object can be thrown away. Operating systems use it for shared memory pages and open files.

> [!PAPER] · §4.4 · page 7
> [![The rest of the paragraph, with copy-on-write mechanism at the block granularity, is greater than 1, allocates a new physical block, decreases the reference count to 1 and directly writes highlighted](/img/papers/vllm/p4-cow.png)](/img/papers/vllm/p4-cow.png)
>
> **What it says:** vLLM uses a "copy-on-write mechanism at the block granularity". When A1 wants to write into physical block 1, its count "is greater than 1", so vLLM "allocates a new physical block" (block 3), copies block 1 into it and "decreases the reference count to 1". When A2 then writes to block 1, the count is already 1, so A2 "directly writes" there.
>
> **What it means:**
>
> Think of two students who share one printed worksheet. While they only read it, one copy is enough. The moment one of them wants to write an answer, that student photocopies the page and writes on the copy. The other keeps the original. Only the page with the writing is copied, not the whole workbook.
>
> Here the "page" is one block of four tokens. Copy-on-write costs one block copy for each sample but the last, at the moment the samples split. The blocks that are full stay shared for the whole life of the request, because nobody ever writes into a full block again.

> [!DEFINITION] Copy-on-write
> Share data until someone writes to it; copy only the piece that is written, and only at that moment. [Paging](vllm-paging.md) shows how an operating system does this when a program forks.

The picture shows the whole of Figure 8 as two moments. Follow the reference count on each block. In the first moment, both block tables say "logical 0 is block 7, logical 1 is block 1", so both blocks have a count of 2. In the second moment, A1 has written "fathers". Its table now says "logical 1 is block 3", a fresh copy, and the count of block 1 has fallen to 1.

<figure class="fig"><svg viewBox="0 0 720 330" role="img" aria-label="Left: block tables of A1 and A2 both map to physical blocks 7 and 1, each with reference count 2. Right: after A1 writes, A1 maps to blocks 7 and 3, a new copy; block 1 has reference count 1 and holds mothers, block 3 holds fathers; block 7 is still shared with count 2."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Copy-on-write in the paper's Figure 8, block size 4</text><text class="t-tick t-strong" x="10.0" y="56.0" text-anchor="start">1. after the prompt: both samples share</text><text class="t-tick" x="10.0" y="82.0" text-anchor="start">block tables</text><text class="t-tick" x="170.0" y="82.0" text-anchor="start">physical blocks (GPU memory)</text><rect class="box-1" x="170.0" y="94.0" width="170.0" height="52.0" rx="6"/><text class="t-tick t-strong" x="180.0" y="114.0" text-anchor="start">block 7   ref count 2</text><text class="t-tick" x="180.0" y="134.0" text-anchor="start">Four score and seven</text><rect class="box-1" x="170.0" y="158.0" width="170.0" height="52.0" rx="6"/><text class="t-tick t-strong" x="180.0" y="178.0" text-anchor="start">block 1   ref count 2</text><text class="t-tick" x="180.0" y="198.0" text-anchor="start">years ago our  _</text><text class="t-tick t-strong" x="10.0" y="120.0" text-anchor="start">A1</text><rect class="box" x="40.0" y="100.0" width="80.0" height="28.0" rx="6"/><text class="t-tick" x="80.0" y="118.5" text-anchor="middle">0 → 7</text><line class="edge-dim" x1="120" y1="114" x2="168" y2="120"/><rect class="box" x="40.0" y="134.0" width="80.0" height="28.0" rx="6"/><text class="t-tick" x="80.0" y="152.5" text-anchor="middle">1 → 1</text><line class="edge-dim" x1="120" y1="148" x2="168" y2="184"/><text class="t-tick t-strong" x="10.0" y="210.0" text-anchor="start">A2</text><rect class="box" x="40.0" y="190.0" width="80.0" height="28.0" rx="6"/><text class="t-tick" x="80.0" y="208.5" text-anchor="middle">0 → 7</text><line class="edge-dim" x1="120" y1="204" x2="168" y2="120"/><rect class="box" x="40.0" y="224.0" width="80.0" height="28.0" rx="6"/><text class="t-tick" x="80.0" y="242.5" text-anchor="middle">1 → 1</text><line class="edge-dim" x1="120" y1="238" x2="168" y2="184"/><text class="t-tick t-strong" x="380.0" y="56.0" text-anchor="start">2. A1 writes "fathers" into a copy</text><text class="t-tick" x="380.0" y="82.0" text-anchor="start">block tables</text><text class="t-tick" x="540.0" y="82.0" text-anchor="start">physical blocks (GPU memory)</text><rect class="box-1" x="540.0" y="94.0" width="170.0" height="52.0" rx="6"/><text class="t-tick t-strong" x="550.0" y="114.0" text-anchor="start">block 7   ref count 2</text><text class="t-tick" x="550.0" y="134.0" text-anchor="start">Four score and seven</text><rect class="box-2" x="540.0" y="158.0" width="170.0" height="52.0" rx="6"/><text class="t-tick t-strong" x="550.0" y="178.0" text-anchor="start">block 1   ref count 1</text><text class="t-tick" x="550.0" y="198.0" text-anchor="start">years ago our mothers</text><rect class="box-on" x="540.0" y="222.0" width="170.0" height="52.0" rx="6"/><text class="t-tick t-strong" x="550.0" y="242.0" text-anchor="start">block 3   ref count 1</text><text class="t-tick" x="550.0" y="262.0" text-anchor="start">years ago our fathers</text><text class="t-tick t-strong" x="380.0" y="120.0" text-anchor="start">A1</text><rect class="box" x="410.0" y="100.0" width="80.0" height="28.0" rx="6"/><text class="t-tick" x="450.0" y="118.5" text-anchor="middle">0 → 7</text><line class="edge-dim" x1="490" y1="114" x2="538" y2="120"/><rect class="box" x="410.0" y="134.0" width="80.0" height="28.0" rx="6"/><text class="t-tick" x="450.0" y="152.5" text-anchor="middle">1 → 3</text><line class="edge-dim" x1="490" y1="148" x2="538" y2="248"/><text class="t-tick t-strong" x="380.0" y="210.0" text-anchor="start">A2</text><rect class="box" x="410.0" y="190.0" width="80.0" height="28.0" rx="6"/><text class="t-tick" x="450.0" y="208.5" text-anchor="middle">0 → 7</text><line class="edge-dim" x1="490" y1="204" x2="538" y2="120"/><rect class="box" x="410.0" y="224.0" width="80.0" height="28.0" rx="6"/><text class="t-tick" x="450.0" y="242.5" text-anchor="middle">1 → 1</text><line class="edge-dim" x1="490" y1="238" x2="538" y2="184"/><line class="path" x1="352.0" y1="170.0" x2="366.0" y2="170.0" marker-end="url(#ah-on)"/><text class="t-tick" x="20.0" y="312.0" text-anchor="start">A1 got a copy (block 3) and block 1 fell from 2 to 1; A2 then writes "mothers" into block 1 with no copy.</text></svg><figcaption>Copy-on-write in two moments. Left: A1 and A2 map the same two physical blocks, each with a reference count of 2. Right: A1 wanted to write into the shared block 1, so it got a copy (block 3) and the count of block 1 fell to 1. A2 then writes into block 1 directly. Block 7 is full and stays shared.</figcaption></figure>

Block 7 never changes. It is full, so no sample ever writes into it again, and it stays shared until both samples finish. Only the one block where the two answers start to differ is copied.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_vl_cow"></div><figcaption>Two answers to one prompt. They point to the same two blocks until one of them must write. Then only that block is copied. Press the buttons in order and follow the count on block 1: 2, then 1.</figcaption></figure>

We build this ourselves. Our block manager keeps a pool of physical blocks, a block table and a length per sequence, and a reference count per block. It has three calls, and §5.2 of the paper names the same three. `fork` makes a new sequence that points at its parent's blocks. `append` stores one new token, with copy-on-write inside it. `free` drops a sequence:

```python
    def fork(self, parent, child):
        """fork: a new sequence that maps every block of its parent. Nothing is copied; reference counts go up."""
        self.table[child], self.length[child] = list(self.table[parent]), self.length[parent]
        for b in self.table[child]:
            self.ref[b] += 1

    def append(self, seq, kv):
        """append: store the keys and values of one new token. kv: (layers, 2, heads, head size)."""
        t, pos = self.table[seq], self.length[seq]
        if pos % self.B == 0:                               # the last block is full (or there is none): take a new one
            t.append(self._allocate())
        elif self.ref[t[-1]] > 1:                           # the last block is shared: copy-on-write
            new = self._allocate()
            self.pool[new].copy_(self.pool[t[-1]])          # copy the one block, then write into the copy
            self.ref[t[-1]] -= 1
            t[-1] = new
            self.cow_copies += 1
        self.pool[t[-1], :, :, :, pos % self.B] = kv
        self.length[seq] = pos + 1

    def free(self, seq):
        """free: drop a sequence. A block goes back to the free list when no sequence maps it any more."""
        for b in self.table.pop(seq):
            self.ref[b] -= 1
            if self.ref[b] == 0:
                self.free_blocks.append(b)
        del self.length[seq]
```

The `append` call has three cases. If the last block is full, it takes a fresh block. If the last block is shared, it copies it first. Otherwise it writes in place. The pool is a real tensor that holds the keys and values of OPT-125M, for all 12 layers.

To run the model on this cache, a helper called `extend` reads each sequence's blocks in table order. It hands them to the model as the past keys and values, and stores the new ones with `append`. Parallel sampling is then short. We run the prompt phase once, fork four samples, and drop the prompt's own sequence:

```python
    mgr = BlockManager(512, B)
    mgr.new('prompt')
    logits = extend(mgr, ['prompt'], [prompt])
    seqs = [f's{i}' for i in range(n)]
    for s in seqs:
        mgr.fork('prompt', s)
    mgr.free('prompt')
```

After that, each step draws one token per sample and calls `extend` for all four. We use a block size of 4, as in Figure 8, and the prompt "Four score and seven years ago". We leave out the paper's last word, "our", because OPT adds a start token. So we also have 7 tokens.

 Method 2 is the library: `model.generate` with `num_return_sequences=4` and the same random seed. It keeps one full copy of the cache per sample. If our shared blocks or our copies were wrong, the tokens would differ.

```text
== 1. Parallel sampling (Figure 8): 4 samples share the blocks of one prompt, block size 4
prompt of 7 tokens (with the start token </s>) in 2 blocks: </s> Four score and | seven years ago
after fork: every sample maps blocks [370, 26]; reference counts {370: 4, 26: 4}
after the first new token: block tables [[370, 153], [370, 116], [370, 366], [370, 26]]; copy-on-write copies: 3
  sample 1: ', as the Los Angeles Dodgers amassed a 54-55 record, the question was: Will the Dodgers compete for the National'
  sample 2: ' this song crossed your mind...I just jokingly said (again) it had the power to be the best instrumental your'
  sample 3: ', Dave wanted the quintessential "I am her Unicorns" phase, but he had to think ahead.\nLast'
  sample 4: ", Bellus had a massive eye tear on one of Justin Matthews' passing screens. Being in the 80s, the"
Method 1 (paged, shared prompt) and Method 2 (model.generate, same seed): same 96 tokens: True
max difference of the logits against one plain pass per sample: 2.2e-05
at the end: 29 physical blocks with sharing, 32 without; copy-on-write copies in total: 3
```

<figure class="fig"><svg viewBox="0 0 720 350" role="img" aria-label="Left: four samples whose block tables all point to the same two physical blocks. Right: after the first new token, three samples got their own copy of the second block and the last one writes in place."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Our Figure 8: four samples, block size 4 (OPT-125M run)</text><text class="t-tick" x="20.0" y="50.0" text-anchor="start">prompt blocks: logical 0 = "&lt;/s&gt; Four score and", logical 1 = "seven years ago" (1 free slot)</text><text class="t-tick t-strong" x="30.0" y="84.0" text-anchor="start">after fork</text><text class="t-tick" x="140.0" y="104.0" text-anchor="middle">logical 0</text><text class="t-tick" x="250.0" y="104.0" text-anchor="middle">logical 1</text><text class="t-tick" x="30.0" y="137.0" text-anchor="start">sample 1</text><rect class="box-1" x="90.0" y="116.0" width="100.0" height="32.0" rx="6"/><text class="t-tick" x="140.0" y="136.5" text-anchor="middle">block 370</text><rect class="box-1" x="200.0" y="116.0" width="100.0" height="32.0" rx="6"/><text class="t-tick" x="250.0" y="136.5" text-anchor="middle">block 26</text><text class="t-tick" x="30.0" y="179.0" text-anchor="start">sample 2</text><rect class="box-1" x="90.0" y="158.0" width="100.0" height="32.0" rx="6"/><text class="t-tick" x="140.0" y="178.5" text-anchor="middle">block 370</text><rect class="box-1" x="200.0" y="158.0" width="100.0" height="32.0" rx="6"/><text class="t-tick" x="250.0" y="178.5" text-anchor="middle">block 26</text><text class="t-tick" x="30.0" y="221.0" text-anchor="start">sample 3</text><rect class="box-1" x="90.0" y="200.0" width="100.0" height="32.0" rx="6"/><text class="t-tick" x="140.0" y="220.5" text-anchor="middle">block 370</text><rect class="box-1" x="200.0" y="200.0" width="100.0" height="32.0" rx="6"/><text class="t-tick" x="250.0" y="220.5" text-anchor="middle">block 26</text><text class="t-tick" x="30.0" y="263.0" text-anchor="start">sample 4</text><rect class="box-1" x="90.0" y="242.0" width="100.0" height="32.0" rx="6"/><text class="t-tick" x="140.0" y="262.5" text-anchor="middle">block 370</text><rect class="box-1" x="200.0" y="242.0" width="100.0" height="32.0" rx="6"/><text class="t-tick" x="250.0" y="262.5" text-anchor="middle">block 26</text><text class="t-tick t-strong" x="390.0" y="84.0" text-anchor="start">after the first new token</text><text class="t-tick" x="500.0" y="104.0" text-anchor="middle">logical 0</text><text class="t-tick" x="610.0" y="104.0" text-anchor="middle">logical 1</text><text class="t-tick" x="390.0" y="137.0" text-anchor="start">sample 1</text><rect class="box-1" x="450.0" y="116.0" width="100.0" height="32.0" rx="6"/><text class="t-tick" x="500.0" y="136.5" text-anchor="middle">block 370</text><rect class="box-on" x="560.0" y="116.0" width="100.0" height="32.0" rx="6"/><text class="t-tick" x="610.0" y="136.5" text-anchor="middle">block 153</text><text class="t-tick" x="390.0" y="179.0" text-anchor="start">sample 2</text><rect class="box-1" x="450.0" y="158.0" width="100.0" height="32.0" rx="6"/><text class="t-tick" x="500.0" y="178.5" text-anchor="middle">block 370</text><rect class="box-on" x="560.0" y="158.0" width="100.0" height="32.0" rx="6"/><text class="t-tick" x="610.0" y="178.5" text-anchor="middle">block 116</text><text class="t-tick" x="390.0" y="221.0" text-anchor="start">sample 3</text><rect class="box-1" x="450.0" y="200.0" width="100.0" height="32.0" rx="6"/><text class="t-tick" x="500.0" y="220.5" text-anchor="middle">block 370</text><rect class="box-on" x="560.0" y="200.0" width="100.0" height="32.0" rx="6"/><text class="t-tick" x="610.0" y="220.5" text-anchor="middle">block 366</text><text class="t-tick" x="390.0" y="263.0" text-anchor="start">sample 4</text><rect class="box-1" x="450.0" y="242.0" width="100.0" height="32.0" rx="6"/><text class="t-tick" x="500.0" y="262.5" text-anchor="middle">block 370</text><rect class="box-1" x="560.0" y="242.0" width="100.0" height="32.0" rx="6"/><text class="t-tick" x="610.0" y="262.5" text-anchor="middle">block 26</text><line class="edge" x1="330.0" y1="200.0" x2="380.0" y2="200.0" marker-end="url(#ah)"/><rect class="box-1" x="30.0" y="294.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="48.0" y="304.0" text-anchor="start">shared physical block (reference count above 1 before the write)</text><rect class="box-on" x="30.0" y="314.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="48.0" y="324.0" text-anchor="start">new block made by copy-on-write (3 copies)</text><text class="t-tick" x="30.0" y="344.0" text-anchor="start">reference counts after fork: block 370: 4, block 26: 4</text></svg><figcaption>Our own Figure 8, from the run above. Right after fork, all four block tables point at the same two physical blocks. After the first new token, three samples have their own copy of the second block, and the fourth writes into the original.</figcaption></figure>

This is Figure 8 with four samples instead of two. With the start token, the prompt has 7 tokens: 4 in physical block 370 and 3 in block 26, with one free slot. After fork, both blocks have a reference count of 4.

Then all four samples write their first token. The first three find block 26 shared, so each gets a copy: blocks 153, 116 and 366. The fourth finds a count of 1 and writes into block 26 directly. That is 3 copies in all, exactly the paper's rule. Block 370 was full, so it stays shared to the end.

The check passes. All 96 tokens are the same as the library's, and the logits match one plain pass per sample to $$2.2 \times 10^{-5}$$. (The samples are random text from a small model; only the agreement matters.)

> [!PAPER] · §4.4 · page 7
> [![The summary of parallel sampling, with with the exception of the final logical block and long input prompts highlighted](/img/papers/vllm/p4-sampling-sum.png)](/img/papers/vllm/p4-sampling-sum.png)
>
> **What it says:** vLLM shares most of the prompt's KV cache across the samples, "with the exception of the final logical block", which copy-on-write handles. The saving is largest "especially for long input prompts".
>
> **What it means:**
>
> Only the last, partly filled block of the prompt is ever copied. Every full block of the prompt is stored once, however many samples there are. So the saving grows with the length of the prompt.
>
> Our run shows the other side. The prompt has only 7 tokens, so sharing saves just 3 blocks: 29 instead of 32 at the end. The four answers are 24 tokens each and cannot be shared. With a prompt of 2,000 tokens and the same answers, sharing would need 524 blocks instead of 2,024, and save 74%.

> [!WARNING] What our small run cannot show
> The model is OPT-125M on a laptop. The block tables, counts and copies are exact and do not depend on the hardware. The memory saving depends on our short prompt, which is not the paper's workload.

> [!TIP] Try it yourself
> A prompt has 10 tokens, blocks hold 4, and 3 samples are forked from it. How many blocks does the prompt take? How many copies happen when all three write their first token, and how many blocks are in use then?

<details><summary>The answer</summary>

10 tokens take 3 blocks, and the last one holds 2 tokens. The first two samples find it shared and copy it: 2 copies. The third finds a count of 1 and writes directly. In use: 3 + 2 = 5 blocks. Without sharing it would be 9.

</details>

> [!TAKEAWAYS] Key takeaways
> - **Two tables can name the same block.** So several answers can share the one copy of their prompt.
> - **A reference count** on each block says how many tables point at it. A block is free again only at 0, and it may be changed only at 1.
> - **Copy-on-write** copies one block, at the moment when a sequence must write into a shared one. Full blocks are never copied.
> - **In our run,** 4 samples made 3 copies, and all 96 tokens were the same as the library's. The short prompt saved only 3 blocks of 32.

## Check yourself

<details><summary>Why does the last sample not have to copy the block?</summary>

When all others have their own copy, the count has dropped to 1. Nobody else reads the block any more.

</details>

<details><summary>When does sharing save the most?</summary>

With a long prompt, short answers and many samples. Only the prompt is shared.

</details>

<details><summary>What would go wrong without the reference count?</summary>

The first sample that ends would give its blocks back, although the others still read them.

</details>

Here only the prompt is shared. [Beam Search and Shared Prefixes](vllm-beam-search-and-shared-prefixes.md) shares parts of the answers too, and even prompts of different users.

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

