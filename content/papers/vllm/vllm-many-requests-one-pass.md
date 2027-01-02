---
title: "Many Requests, One Pass, Shared Blocks"
description: "We put the tokens of many requests in one list and run a hand-written OPT over it: 384 of 384 tokens match the library. Then one request becomes two, and a block is copied at the moment when one of them writes."
part: 6.3
covers: "§4.3, §4.4, rebuilt in Python"
date: 2026-10-24
tags: [llm-serving, kv-cache, pagedattention, from-scratch, python]
---
Eight people ask eight questions. Our program puts all their words in one long list and sends the list through the model once. If one thing goes wrong, a piece of somebody's question ends up in somebody else's answer.

How can the words stay apart in one list? And what happens when one question should get several answers, which share one copy of the question? This page writes both and checks each token against a library.

Three terms: the **KV cache** holds the keys and values of all tokens, in **blocks** of a fixed size. A **block table** for each sequence lists its blocks. A **slot** is the place of one token.

## One iteration for many requests {§4.3}

> [!DEFINITION] Batch and iteration
> A **batch** is a group of inputs that a model processes in one pass. An **iteration**, or **step**, is one pass of the model. In a serving engine, each step predicts one new token for every running answer. A request can ask for several answers, and each answer is a **sequence**.

> [!PAPER] · §4.3 · page 6
> [![The paragraph on one decoding iteration, with selects a set of candidate sequences for batching and concatenates all the input tokens highlighted](/img/papers/vllm/p6-iteration.png)](/img/papers/vllm/p6-iteration.png)
> [![Its continuation in the next column, with as one sequence and feeds it into the LLM and PagedAttention kernel to access highlighted](/img/papers/vllm/p6-iteration-2.png)](/img/papers/vllm/p6-iteration-2.png)
>
> **What it says:** in each iteration vLLM "selects a set of candidate sequences for batching" and allocates their new blocks. It then "concatenates all the input tokens" of the iteration, all prompt tokens of new requests and the latest token of running ones, "as one sequence and feeds it into the LLM". The "PagedAttention kernel" reads the old cache and stores the new keys and values.
>
> **What it means:**
>
> Every layer except attention treats each token on its own. So a server can put the tokens of many requests in one long list and run each weight matrix once over it. Only attention must know which tokens belong together, and that is where the block tables enter the model.

> [!NOTE] Selective batching
> Joining the tokens of many requests into one list comes from Orca (Yu et al., OSDI 2022). Its name is **selective batching**. Every operation that treats tokens one by one is batched; only attention is split. Orca also picks the batch again at every step, which is **iteration-level scheduling**.
>
> Think of a bus that stops at every station: passengers get on and off at each stop. So vLLM keeps both ideas and adds paging, so that more passengers fit in the same bus.

> [!INFO] model.py: the arithmetic
> **What it does.** It runs OPT-125M for one step: the joined list of tokens goes in, one row of scores per request comes out. It is the "model shard" of Figure 4, with one shard holding the whole model.
>
> **Why it exists.** By default, the transformers library keeps its own cache, contiguous tensors for the keys and the values of each layer. It does not know our block tables. So we copy the weights out of the library and write the forward pass by hand.
>
> **The model.** OPT is a family of open models (Zhang et al., 2022), from 125 million to 175 billion parameters. All sizes share nearly the same design, so our code for the smallest shows the same steps as OPT-13B.

Here is one iteration of our model, from `model.py`. The `Batch` holds the joined list of tokens, the position of each token in its own sequence, its slot, and the block tables. Before the code, look at what goes in, for the prompt step of two requests. A is "Four score and seven years ago", and B is "It was the best of times":

<figure class="fig"><svg viewBox="0 0 720 222" role="img" aria-label="The 14 tokens of the prompt step in one list. Request A fills positions 0 to 6 and slots 0 to 6; request B fills positions 0 to 6 and slots 8 to 14. Each request is a prefill range with its own block table."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">The prompt step: two prompts joined into one list of 14 tokens</text><text class="t-label" x="82.0" y="54.0" text-anchor="end">token</text><text class="t-label" x="82.0" y="90.0" text-anchor="end">position</text><text class="t-label" x="82.0" y="120.0" text-anchor="end">slot</text><rect class="box-1" x="92.0" y="34.0" width="39.7" height="30.0" rx="4"/><text class="t-tick" x="111.9" y="53.5" text-anchor="middle">&lt;/s&gt;</text><text class="t-tick" x="111.9" y="90.0" text-anchor="middle">0</text><text class="t-mono" x="111.9" y="120.0" text-anchor="middle">0</text><rect class="box-1" x="135.7" y="34.0" width="39.7" height="30.0" rx="4"/><text class="t-tick" x="155.6" y="53.5" text-anchor="middle">Four</text><text class="t-tick" x="155.6" y="90.0" text-anchor="middle">1</text><text class="t-mono" x="155.6" y="120.0" text-anchor="middle">1</text><rect class="box-1" x="179.4" y="34.0" width="39.7" height="30.0" rx="4"/><text class="t-tick" x="199.3" y="53.5" text-anchor="middle">score</text><text class="t-tick" x="199.3" y="90.0" text-anchor="middle">2</text><text class="t-mono" x="199.3" y="120.0" text-anchor="middle">2</text><rect class="box-1" x="223.1" y="34.0" width="39.7" height="30.0" rx="4"/><text class="t-tick" x="243.0" y="53.5" text-anchor="middle">and</text><text class="t-tick" x="243.0" y="90.0" text-anchor="middle">3</text><text class="t-mono" x="243.0" y="120.0" text-anchor="middle">3</text><rect class="box-1" x="266.9" y="34.0" width="39.7" height="30.0" rx="4"/><text class="t-tick" x="286.7" y="53.5" text-anchor="middle">seven</text><text class="t-tick" x="286.7" y="90.0" text-anchor="middle">4</text><text class="t-mono" x="286.7" y="120.0" text-anchor="middle">4</text><rect class="box-1" x="310.6" y="34.0" width="39.7" height="30.0" rx="4"/><text class="t-tick" x="330.4" y="53.5" text-anchor="middle">years</text><text class="t-tick" x="330.4" y="90.0" text-anchor="middle">5</text><text class="t-mono" x="330.4" y="120.0" text-anchor="middle">5</text><rect class="box-1" x="354.3" y="34.0" width="39.7" height="30.0" rx="4"/><text class="t-tick" x="374.1" y="53.5" text-anchor="middle">ago</text><text class="t-tick" x="374.1" y="90.0" text-anchor="middle">6</text><text class="t-mono" x="374.1" y="120.0" text-anchor="middle">6</text><rect class="box-2" x="398.0" y="34.0" width="39.7" height="30.0" rx="4"/><text class="t-tick" x="417.9" y="53.5" text-anchor="middle">&lt;/s&gt;</text><text class="t-tick" x="417.9" y="90.0" text-anchor="middle">0</text><text class="t-mono" x="417.9" y="120.0" text-anchor="middle">8</text><rect class="box-2" x="441.7" y="34.0" width="39.7" height="30.0" rx="4"/><text class="t-tick" x="461.6" y="53.5" text-anchor="middle">It</text><text class="t-tick" x="461.6" y="90.0" text-anchor="middle">1</text><text class="t-mono" x="461.6" y="120.0" text-anchor="middle">9</text><rect class="box-2" x="485.4" y="34.0" width="39.7" height="30.0" rx="4"/><text class="t-tick" x="505.3" y="53.5" text-anchor="middle">was</text><text class="t-tick" x="505.3" y="90.0" text-anchor="middle">2</text><text class="t-mono" x="505.3" y="120.0" text-anchor="middle">10</text><rect class="box-2" x="529.1" y="34.0" width="39.7" height="30.0" rx="4"/><text class="t-tick" x="549.0" y="53.5" text-anchor="middle">the</text><text class="t-tick" x="549.0" y="90.0" text-anchor="middle">3</text><text class="t-mono" x="549.0" y="120.0" text-anchor="middle">11</text><rect class="box-2" x="572.9" y="34.0" width="39.7" height="30.0" rx="4"/><text class="t-tick" x="592.7" y="53.5" text-anchor="middle">best</text><text class="t-tick" x="592.7" y="90.0" text-anchor="middle">4</text><text class="t-mono" x="592.7" y="120.0" text-anchor="middle">12</text><rect class="box-2" x="616.6" y="34.0" width="39.7" height="30.0" rx="4"/><text class="t-tick" x="636.4" y="53.5" text-anchor="middle">of</text><text class="t-tick" x="636.4" y="90.0" text-anchor="middle">5</text><text class="t-mono" x="636.4" y="120.0" text-anchor="middle">13</text><rect class="box-2" x="660.3" y="34.0" width="39.7" height="30.0" rx="4"/><text class="t-tick" x="680.1" y="53.5" text-anchor="middle">times</text><text class="t-tick" x="680.1" y="90.0" text-anchor="middle">6</text><text class="t-mono" x="680.1" y="120.0" text-anchor="middle">14</text><path class="edge" d="M92.0,136 v8 H394.0 v-8"/><text class="t-tick" x="243.0" y="162.0" text-anchor="middle">request A: prefill (0, 7), block table [0, 1]</text><text class="t-muted" x="243.0" y="180.0" text-anchor="middle">its logits come from token 6 only</text><path class="edge" d="M398.0,136 v8 H700.0 v-8"/><text class="t-tick" x="549.0" y="162.0" text-anchor="middle">request B: prefill (7, 14), block table [2, 3]</text><text class="t-muted" x="549.0" y="180.0" text-anchor="middle">its logits come from token 13 only</text><text class="t-note" x="20.0" y="210.0" text-anchor="start">Layer norms, projections and the feed-forward run once over all 14 tokens. Only attention keeps A and B apart.</text></svg><figcaption>The input of our prompt step. The 7 tokens of A and the 7 tokens of B, each with its start token, form one list of 14. Each token carries its position in its own request and its slot in the cache. A prefill range and a block table tell attention which tokens belong together.</figcaption></figure>

A and B both start at position 0, because a position counts inside one request. But their slots differ. A's prompt goes to slots 0 to 6, in blocks 0 and 1. B's prompt goes to slots 8 to 14, in blocks 2 and 3. Slot 7 stays empty until the next step. Now the code:

```python
    @torch.no_grad()
    def forward(self, batch, cache):
        """Run one iteration. Returns the logits (R, vocab) of the last token of each scheduled sequence."""
        T, H, D = batch.input_ids.shape[0], self.h, self.dh
        x = self.embed[batch.input_ids] + self.pos_embed[batch.positions + POS_OFFSET]    # (T, d)
        for l, W in enumerate(self.layers):
            # ---- attention: the only place where the tokens of one sequence meet
            a = F.layer_norm(x, (self.d,), W['self_attn_layer_norm.weight'], W['self_attn_layer_norm.bias'])
            q = F.linear(a, W['self_attn.q_proj.weight'], W['self_attn.q_proj.bias']).view(T, H, D)
            k = F.linear(a, W['self_attn.k_proj.weight'], W['self_attn.k_proj.bias']).view(T, H, D)
            v = F.linear(a, W['self_attn.v_proj.weight'], W['self_attn.v_proj.bias']).view(T, H, D)
            cache.write(l, batch.slots, k, v)                        # store the new keys and values first
            k_blocks, v_blocks = cache.blocks(l)
            o = torch.empty_like(q)
            for start, end, table in batch.prefills:                 # prompt phase: many tokens of one sequence
                o[start:end] = paged_attention(q[start:end], k_blocks, v_blocks, table, batch.positions[start:end])
            if len(batch.decode_idx):                                # generation phase: one token per sequence
                o[batch.decode_idx] = paged_attention_batched(q[batch.decode_idx], k_blocks, v_blocks,
                                                              batch.decode_tables, batch.decode_lens)
            x = x + F.linear(o.reshape(T, self.d), W['self_attn.out_proj.weight'], W['self_attn.out_proj.bias'])
            # ---- feed-forward: each token on its own (position-wise)
            f = F.layer_norm(x, (self.d,), W['final_layer_norm.weight'], W['final_layer_norm.bias'])
            f = F.linear(F.relu(F.linear(f, W['fc1.weight'], W['fc1.bias'])), W['fc2.weight'], W['fc2.bias'])
            x = x + f
        x = F.layer_norm(x[batch.last_idx], (self.d,), *self.final_ln)
        return x @ self.embed.T                                      # (R, vocab): the output layer reuses the embedding
```

Follow the 14 tokens of the picture. The first line turns each token and its position into 768 numbers, so `x` is (14, 768). In each layer, the layer norm and the three projections run over all 14 rows at once. `view(T, H, D)` cuts each row into H = 12 heads of D = 64 numbers. `POS_OFFSET` is 2, because OPT's table of positions starts at row 2.

Then `cache.write` stores the 14 new keys and values at their 14 slots, and only then does attention read them. The loop over `batch.prefills` runs twice. First it takes A's range (0, 7) with table [0, 1], then B's range (7, 14) with table [2, 3]. Each prompt token sees only itself and the earlier tokens of its own request; this rule is the **causal mask**.

In a decoding step, the tokens go through `paged_attention_batched` instead, one per request, all in one call. The rest of the layer again runs over the whole list. At the end, `last_idx` is [6, 13], because only the last token of each request needs scores. So the output has 2 rows.

> [!DEFINITION] Logits
> The scores that a model gives to every token of its vocabulary as the next token, before the softmax turns them into probabilities. OPT has 50,272 logits per position. Greedy decoding takes the token with the largest logit.

Is it right? Method 2 is the library: transformers' own OPT with its own cache, which is one contiguous tensor per request. First we compare the logits at every step for one prompt. Then we serve 8 Alpaca prompts together and compare 48 greedy tokens of each with the library, which runs them one at a time. Alpaca is a public set of short instructions with answers. In the output, look for "identical":

```text
== 4. Our OPT on the paged cache against transformers (FP32, CPU)
  prompt of 9 tokens, then 5 decoding steps: max logit difference per step 2.0e-05, 6.7e-06, 4.8e-06, 4.3e-06, 5.7e-06, 3.8e-06
  greedy tokens: ours ['were', 'the', 'first', 'to', 'have', 'a']; library ['were', 'the', 'first', 'to', 'have', 'a']
  8 Alpaca prompts (8 to 21 tokens) served together, 48 greedy tokens each:
  identical outputs 8 of 8; identical tokens 384 of 384; steps 48
  first prompt: 'Give three tips for staying healthy.'
  our answer:   '\n\n1. Eat healthy.\n\nEat healthy. Eat healthy. Eat healthy. Eat healthy. Eat healthy.' ...
```

The logits differ by at most $$2 \times 10^{-5}$$, on values that are tens in size. That is rounding: we add and multiply in a different order from the library. All 384 tokens are identical, although the 8 prompts had different lengths and filled their blocks at different steps. The answer to "Give three tips for staying healthy." is poor, because OPT-125M is very small, but it is exactly the library's answer.

> [!PAPER] · §4.3 · page 6
> [![The paragraph on lazy allocation, with a new physical block is only allocated when all previous blocks, limits all the memory wastes for a request, within one block and its KV blocks can be freed highlighted](/img/papers/vllm/p6-one-block.png)](/img/papers/vllm/p6-one-block.png)
>
> **What it says:** a new "physical block is only allocated when all previous blocks" are full, so vLLM "limits all the memory wastes for a request within one block". When a request finishes, "its KV blocks can be freed" for other requests.
>
> **What it means:**
>
> The waste of a request is the empty end of its last block, and nothing else: with $$B = 16$$, at most 15 slots. There are no gaps between chunks either, because all blocks have the same size. Our engine frees a sequence's blocks in the step of its last token, so a waiting request can use them at once.

## Parallel sampling and copy-on-write {§4.4}

> [!DEFINITION] Greedy decoding and sampling
> **Greedy decoding** always takes the token with the largest logit, so the same prompt always gives the same answer. **Sampling** draws the next token at random from the probabilities. The **temperature** divides the logits first: below 1 the draw prefers likely tokens more, above 1 less. **Parallel sampling** draws several answers from one prompt.

> [!PAPER] · §4.4 · page 7
> [![The paragraph on parallel sampling, with reserve space for one copy of the, reference count for and each physical block highlighted](/img/papers/vllm/p6-refcount.png)](/img/papers/vllm/p6-refcount.png)
>
> **What it says:** when two samples share one prompt, vLLM reserves "space for one copy of the" prompt's state. The logical blocks of both samples map to the same physical blocks. Because one physical block can now belong to several logical blocks, vLLM keeps a "reference count for each physical block"; here both counts are 2.
>
> **What it means:**
>
> The keys and values of a prompt are the same for every sample. So two samples can point at the same blocks, as two people can read one book from a library shelf. The reference count records how many block tables point at a block, and a block is free only when it reaches 0.

> [!DEFINITION] Reference count
> A number kept for each shared object that says how many owners point at it. An owner who lets go lowers it by 1. At 0, nobody uses the object and its memory can be reused.

> [!PAPER] · §4.4 · page 7
> [![The copy-on-write paragraph, with copy-on-write mechanism at the block granularity, reference count of the corresponding, decreases the reference count to 1 and directly writes highlighted](/img/papers/vllm/p6-cow.png)](/img/papers/vllm/p6-cow.png)
>
> **What it says:** vLLM uses a "copy-on-write mechanism at the block granularity". When sample A1 must write to its last logical block, vLLM sees that the "reference count of the corresponding" physical block is above 1. It allocates a new block, copies the data, and "decreases the reference count to 1". Then sample A2 "directly writes" to the old block.
>
> **What it means:**
>
> Two samples share the last prompt block, and it still has free slots. Each sample wants to write its own new token there; if both did, each would spoil the other's cache. So the first writer makes a private copy. The old block then has one owner, and the second writer needs no copy. Only one block is copied, not the whole prompt.

> [!DEFINITION] Copy-on-write
> A rule for shared memory: share it while everyone only reads, and make a private copy at the moment someone wants to change it. Operating systems use it when a process forks; vLLM uses it for KV blocks.

> [!INFO] sequence.py: requests and their samples
> **What it does.** It defines a request, called a **sequence group**, its sequences, one per sample, and the sampling settings.
>
> **Why it exists.** The block manager works per sequence, but the scheduler must start and stop the samples of one request together. So the code needs both levels.
>
> **Its name.** vLLM's own code has a `SequenceGroup` class for the same purpose. To run related tasks together is called **gang scheduling**.

The data classes, from `sequence.py`. A `Sequence` is one answer; `num_cached` counts how many of its tokens have keys and values in the cache:

```python
@dataclass
class SamplingParams:
    n: int = 1                       # number of samples from one prompt (parallel sampling)
    max_tokens: int = 16             # stop after this many new tokens
    temperature: float = 0.0         # 0 means greedy: always take the most likely token
    ignore_eos: bool = False         # True: keep writing past </s> (to replay known output lengths)
    seed: int = 0

class Sequence:
    """One prompt plus the tokens written so far, and how many of them have keys and values in the cache."""

    def __init__(self, seq_id, token_ids, prompt_len, group):
        self.seq_id = seq_id
        self.token_ids = list(token_ids)
        self.prompt_len = prompt_len
        self.group = group
        self.num_cached = 0          # tokens whose keys and values are stored in the KV cache
        self.status = WAITING
        self.logprobs = []           # log-probability of each written token, for the checks

    @property
    def output_ids(self):
        return self.token_ids[self.prompt_len:]

class SequenceGroup:
    """One request. Its sequences are scheduled and preempted together (gang scheduling, §4.5)."""

    def __init__(self, request_id, params, arrival):
        self.request_id, self.params, self.arrival = request_id, params, arrival
        self.seqs = []
        self.first_step = self.finish_step = None

    def unfinished(self):
        return [s for s in self.seqs if s.status != FINISHED]
```

A sequence keeps its prompt and its answer in one list, `token_ids`; `prompt_len` says where the answer starts. A request with `n = 4` starts as one sequence and becomes four after its prompt step. `arrival` is its place in the queue.

> [!PAPER] · Figure 8 · page 7
> [![Figure 8 of the paper: samples A1 and A2 share physical blocks 7 and 1; A1 gets a copy in physical block 3 and writes fathers, A2 writes mothers in physical block 1, whose reference count goes from 2 to 1](/img/papers/vllm/p6-figure8.png)](/img/papers/vllm/p6-figure8.png)
>
> **What it says:** "Parallel sampling example."
>
> **What it means:**
>
> Both samples point at physical blocks 7 and 1. Sample A1 writes "fathers": block 1 is shared, so its content is copied to block 3 and A1 writes there. Sample A2 writes "mothers" into block 1, which it now owns alone. The shared block 7 is never copied, because neither sample writes into it again.

In our code, copy-on-write is the middle branch of [`append_slot`](vllm-block-tables-in-code.md). It needs only two more pieces. `fork` makes a new sequence that shares every block of its parent, and `copy_blocks` in the cache does the copies that `append_slot` asked for:

```python
    def fork(self, parent_id, child_id):
        """A new sequence that shares every block of its parent (parallel sampling, §4.4)."""
        p = self.tables[parent_id]
        for b in p.blocks:
            self.allocator.share(b)
        self.tables[child_id] = BlockTable(list(p.blocks), p.num_tokens)
```

```python
    def copy_blocks(self, pairs):
        """Copy-on-write (§4.4): copy whole blocks src -> dst, in every layer, keys and values."""
        if pairs:
            src = torch.tensor([s for s, _ in pairs])
            dst = torch.tensor([d for _, d in pairs])
            self.data[:, :, dst] = self.data[:, :, src]       # one batched copy, as in the fused kernel of §5.1
```

Take a parent with table [0, 1]. `fork` raises the counts of blocks 0 and 1 from 1 to 2. The child gets its own list, [0, 1], a copy of the numbers only. No key or value moves.

`copy_blocks` takes pairs such as (1, 2): "copy block 1 into block 2". The `:` on the first two axes means "in every layer, keys and values". All the pairs of a step are done in one indexed copy.

The engine runs the prompt once, with one sequence. Right after that step it forks the other samples, and each one samples its own first token from the same logits:

```python
            if g.first_step is None:                           # first step of a request with n samples:
                g.first_step = self.step_no                    # fork n - 1 children that share every block
                for _ in range(g.params.n - 1):
                    child = self._new_seq(seq.token_ids, seq.prompt_len, g)
                    child.num_cached, child.status = seq.num_cached, RUNNING
                    self.bm.fork(seq.seq_id, child.seq_id)
                    g.seqs.append(child)
                    self._sample(logits[row], child)
            self._sample(logits[row], seq)
```

For $$n = 2$$, the loop runs once. It makes a child with the same tokens and forks the block table. Then child and parent each draw a token from the same logits, each with its own random generator.

We replay Figure 8 with the real model: a 7-token prompt, block size 4, two samples drawn at random (temperature 1). In the output, follow the block lists and the reference counts from step 0 to step 2:

```text
== 5. Parallel sampling and copy-on-write (Figure 8): 2 samples, block size 4
  step 0: A1 blocks [0, 1], A2 blocks [0, 1]; ref counts {0: 2, 1: 2}; copies []
  step 1: A1 blocks [0, 2], A2 blocks [0, 1]; ref counts {0: 2, 1: 1, 2: 1}; copies [(1, 2)]
  step 2: A1 blocks [0, 2, 3], A2 blocks [0, 1, 4]; ref counts {0: 2, 1: 1, 2: 1, 3: 1, 4: 1}; copies []
  sample A1: ': Tahitians reach WC 180\nTony Kanaan'
  sample A2: " right now your dad hadn't lived in Bortles easily"
  log-probability of all 24 sampled tokens, ours vs the library on the full text: max difference 6.2e-06
```

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="Left: after the prompt step, both samples point at the same two physical blocks with a reference count of 2. Right: after the first decoding step, sample A1 got a copy of the shared last block and wrote its token there; sample A2 wrote into the original block, whose count is now 1."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Parallel sampling in our run: two samples, one prompt (block size 4)</text><text class="t-label" x="20.0" y="60.0" text-anchor="start">after the prompt step</text><text class="t-tick" x="20.0" y="96.0" text-anchor="start">sample A1</text><rect class="box-on" x="20.0" y="102.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="41.0" y="119.5" text-anchor="middle">&lt;/s&gt;</text><rect class="box-on" x="66.0" y="102.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="87.0" y="119.5" text-anchor="middle">Four</text><rect class="box-on" x="112.0" y="102.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="133.0" y="119.5" text-anchor="middle">score</text><rect class="box-on" x="158.0" y="102.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="179.0" y="119.5" text-anchor="middle">and</text><text class="t-mono" x="210.0" y="119.0" text-anchor="start">block 0, ref 2</text><rect class="box-on" x="20.0" y="132.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="41.0" y="149.5" text-anchor="middle">seven</text><rect class="box-on" x="66.0" y="132.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="87.0" y="149.5" text-anchor="middle">years</text><rect class="box-on" x="112.0" y="132.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="133.0" y="149.5" text-anchor="middle">ago</text><rect class="box" x="158.0" y="132.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="179.0" y="149.5" text-anchor="middle"></text><text class="t-mono" x="210.0" y="149.0" text-anchor="start">block 1, ref 2</text><text class="t-tick" x="20.0" y="192.0" text-anchor="start">sample A2</text><rect class="box-on" x="20.0" y="198.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="41.0" y="215.5" text-anchor="middle">&lt;/s&gt;</text><rect class="box-on" x="66.0" y="198.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="87.0" y="215.5" text-anchor="middle">Four</text><rect class="box-on" x="112.0" y="198.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="133.0" y="215.5" text-anchor="middle">score</text><rect class="box-on" x="158.0" y="198.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="179.0" y="215.5" text-anchor="middle">and</text><text class="t-mono" x="210.0" y="215.0" text-anchor="start">block 0, ref 2</text><rect class="box-on" x="20.0" y="228.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="41.0" y="245.5" text-anchor="middle">seven</text><rect class="box-on" x="66.0" y="228.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="87.0" y="245.5" text-anchor="middle">years</text><rect class="box-on" x="112.0" y="228.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="133.0" y="245.5" text-anchor="middle">ago</text><rect class="box" x="158.0" y="228.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="179.0" y="245.5" text-anchor="middle"></text><text class="t-mono" x="210.0" y="245.0" text-anchor="start">block 1, ref 2</text><text class="t-note" x="20.0" y="290.0" text-anchor="start">no copy yet: both samples point at the same 2 blocks</text><text class="t-label" x="380.0" y="60.0" text-anchor="start">after decoding step 1</text><text class="t-tick" x="380.0" y="96.0" text-anchor="start">sample A1</text><rect class="box-on" x="380.0" y="102.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="401.0" y="119.5" text-anchor="middle">&lt;/s&gt;</text><rect class="box-on" x="426.0" y="102.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="447.0" y="119.5" text-anchor="middle">Four</text><rect class="box-on" x="472.0" y="102.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="493.0" y="119.5" text-anchor="middle">score</text><rect class="box-on" x="518.0" y="102.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="539.0" y="119.5" text-anchor="middle">and</text><text class="t-mono" x="570.0" y="119.0" text-anchor="start">block 0, ref 2</text><rect class="box-1" x="380.0" y="132.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="401.0" y="149.5" text-anchor="middle">seven</text><rect class="box-1" x="426.0" y="132.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="447.0" y="149.5" text-anchor="middle">years</text><rect class="box-1" x="472.0" y="132.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="493.0" y="149.5" text-anchor="middle">ago</text><rect class="box-1" x="518.0" y="132.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="539.0" y="149.5" text-anchor="middle">:</text><text class="t-mono" x="570.0" y="149.0" text-anchor="start">block 2, ref 1</text><text class="t-tick" x="380.0" y="192.0" text-anchor="start">sample A2</text><rect class="box-on" x="380.0" y="198.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="401.0" y="215.5" text-anchor="middle">&lt;/s&gt;</text><rect class="box-on" x="426.0" y="198.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="447.0" y="215.5" text-anchor="middle">Four</text><rect class="box-on" x="472.0" y="198.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="493.0" y="215.5" text-anchor="middle">score</text><rect class="box-on" x="518.0" y="198.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="539.0" y="215.5" text-anchor="middle">and</text><text class="t-mono" x="570.0" y="215.0" text-anchor="start">block 0, ref 2</text><rect class="box-1" x="380.0" y="228.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="401.0" y="245.5" text-anchor="middle">seven</text><rect class="box-1" x="426.0" y="228.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="447.0" y="245.5" text-anchor="middle">years</text><rect class="box-1" x="472.0" y="228.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="493.0" y="245.5" text-anchor="middle">ago</text><rect class="box-1" x="518.0" y="228.0" width="42.0" height="26.0" rx="4"/><text class="t-tick" x="539.0" y="245.5" text-anchor="middle">right</text><text class="t-mono" x="570.0" y="245.0" text-anchor="start">block 1, ref 1</text><text class="t-note" x="380.0" y="290.0" text-anchor="start">copy-on-write: block 1 copied to block 2</text></svg><figcaption>Our run of Figure 8. Left: after the prompt step both samples point at blocks 0 and 1, each with a reference count of 2. Right: after the first decoding step, A1 has a copy of block 1 in block 2, and A2 still writes into block 1.</figcaption></figure>

It is the pattern of Figure 8. (OPT adds a start token, so we leave out the last word of the paper's prompt, "our". The block numbers and the sampled words differ too.) After the prompt, both samples point at blocks 0 and 1, and both counts are 2. In step 1, A1 writes first. Block 1 is shared, so it is copied to block 2, A1 moves to block 2, and the count of block 1 drops to 1. A2 then writes into block 1 with no copy.

Block 0 stays shared to the end. In step 2 both last blocks are full, so each sample takes a fresh block of its own.

The last line checks that sharing did not damage anything. For each sample we ran the library's model once on the prompt plus all 12 written tokens. We compared its log-probability for every sampled token with the one our engine had when it sampled it. They agree to $$6.2 \times 10^{-6}$$, so each sample read its own correct cache, shared blocks and copied block included.

How much memory does sharing save? We gave 16 Alpaca prompts 4 samples each, with output lengths up to 64. At every step we counted the blocks held, and the blocks the same sequences would hold with no sharing:

```text
== 8. Parallel sampling, 4 samples per prompt: blocks held with sharing against without (16 Alpaca prompts)
  63 steps; mean blocks held 107.0, without sharing 118.9; mean saving 11.2%; copy-on-write copies 42
```

Sharing saved 11.2% of the blocks on average. The paper measured 6.1% to 9.8% for parallel sampling on Alpaca with OPT-13B ([Figure 15](vllm-sharing-measured.md)). It used the same formula: blocks saved over blocks without sharing. Alpaca prompts are short, so only a small part of each sequence is shared; long prompts save much more.

The run made 42 block copies. A prompt whose last block has room makes 3. The first three samples to write each make a copy; the fourth finds a count of 1 and writes in place.

> [!PAPER] · §4.4 · page 8
> [![The paragraph on mixed decoding methods, with common mapping layer and only see a list of physical block IDs highlighted](/img/papers/vllm/p6-mixed.png)](/img/papers/vllm/p6-mixed.png)
>
> **What it says:** vLLM hides all sharing behind "a common mapping layer" from logical to physical blocks. The model and its kernel "only see a list of physical block IDs" for each sequence.
>
> **What it means:**
>
> Our `forward` has no idea that two samples share a prompt, or that a block was copied. It receives slots and block tables, and does arithmetic. So one batch can mix greedy requests, sampled requests and recomputed requests, and all the complexity stays in the block manager.

> [!TIP] Try it yourself
> Requests with 3, 5 and 2 prompt tokens go into one list. What are the positions of the 10 tokens, and which rows does `last_idx` pick?

<details><summary>The answer</summary>

The positions are 0 1 2, 0 1 2 3 4, 0 1: each request counts for itself. The last tokens are in rows 2, 7 and 9.

</details>

> [!TAKEAWAYS] Key takeaways
> - **One list for all requests.** Every layer treats each token on its own, except attention, which follows the block tables.
> - **The check:** 8 prompts served together gave 384 of 384 tokens identical to the library.
> - **A fork copies only a list of numbers** and raises the counters. No key or value moves.
> - **One copy, at the first write.** In our replay of Figure 8, block 1 was copied to block 2, and the second sample wrote in place.
> - **Sharing saved 11.2%** of the blocks for 4 samples on short prompts.

## Check yourself

<details><summary>What keeps request A from reading the keys of request B?</summary>

Attention for A reads only the blocks in A's table. B's blocks are not in it.

</details>

<details><summary>Why does the code write the new keys before attention reads?</summary>

A token also looks at itself, so its own key and value must already be in the cache.

</details>

<details><summary>How do we know that the copied block is right?</summary>

We ran the library on the full text of each sample. Its log-probabilities agree with ours to $$6.2 \times 10^{-6}$$.

</details>

Blocks are taken one at a time, so one day there are none left. [The Scheduler and the Engine](vllm-scheduler-and-engine.md) decides who waits.

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

