---
title: "The Engine at Work: 64 Requests, Two Ways"
description: "The same model, the same memory and the same requests, once with a big piece of memory for each request and once with blocks. Blocks finish the work 3.4 times faster. We see why, and what our small engine leaves out."
part: 6.5
covers: "§5, §3.1, rebuilt in Python"
date: 2026-10-24
tags: [llm-serving, kv-cache, pagedattention, from-scratch, python]
---
Two kitchens have the same oven. One gives every guest a whole shelf of it, however small the dish. The other lets dishes stand side by side. Both cook the same 64 orders. Which one closes first, and by how much?

Our oven is the **KV cache**: memory for the keys and values of every token of every running request. Our small engine can run with **blocks**, which a request takes one by one, or with one fixed piece for each request. The model, the requests and the memory stay the same. First we compare our code with the real vLLM.

## Fork, append, free, and the kernels {§5}

> [!PAPER] · §5 · page 9
> [![The opening of §5, with 8.5K lines of Python and 2K lines of, scheduler and the block manager in Python and custom CUDA kernels for key operations highlighted](/img/papers/vllm/p6-impl.png)](/img/papers/vllm/p6-impl.png)
>
> **What it says:** the vLLM engine has "8.5K lines of Python and 2K lines of" C++ and CUDA. The authors wrote the "scheduler and the block manager in Python" and "custom CUDA kernels for key operations" such as PagedAttention.
>
> **What it means:**
>
> The split is the same as ours. Decisions about memory happen once per step, so Python is fast enough. Arithmetic on the cache happens billions of times, so it needs GPU code. Our 501 lines are all Python, because PyTorch's indexing does our block reads and writes.

> [!PAPER] · §5.2 · page 9
> [![Section 5.2, with fork, append, and free, creates a new sequence from an existing one, appends a new token to the sequence and deletes the sequence highlighted](/img/papers/vllm/p6-fork.png)](/img/papers/vllm/p6-fork.png)
>
> **What it says:** vLLM supports decoding algorithms with three methods: "fork, append, and free". Fork "creates a new sequence from an existing one", append "appends a new token to the sequence", and free "deletes the sequence".
>
> **What it means:**
>
> These three verbs are a small language. Parallel sampling is one fork per extra sample, then appends, then frees. Beam search forks the good beams and frees the bad ones at every step. Our `BlockManager` has exactly these three, as `fork`, `append_slot` and `free`, plus `allocate` for the first prompt.

> [!PAPER] · §5.1 · page 9
> [![Section 5.1, with Fused reshape and block write, Fusing block read and attention, Fused block copy and batches the copy operations for different blocks into a single highlighted](/img/papers/vllm/p6-kernels.png)](/img/papers/vllm/p6-kernels.png)
>
> **What it says:** three kernels make paging fast: "Fused reshape and block write", "Fusing block read and attention", and "Fused block copy", which "batches the copy operations for different blocks into a single" kernel launch.
>
> **What it means:**
>
> Each kernel has a twin in our code. In each layer, `cache.write` stores all new keys with one indexed write, and all new values with another. `paged_attention_batched` reads the blocks and computes attention for all running sequences in one call. `copy_blocks` does all copies of a step at once.
>
> The difference is "fused". Our versions gather the blocks into a new tensor, then compute. A fused CUDA kernel reads each block straight into the arithmetic, in one GPU function, which saves memory traffic.

## Serving real requests

A server is judged by **throughput**, the work it finishes per second, and **latency**, how long one user waits. [The paper's tests](part-5-the-experiments.md) measure both. Our test is simpler: all requests arrive at time 0, and we time the whole queue. That measures throughput only.

Now the whole engine against the baseline of §3.1. We take 64 Alpaca instructions as prompts. Each request writes as many tokens as the dataset's own answer has, capped at 128. It ignores the end token, so both runs do exactly the same work. The paper builds its workloads from dataset lengths in the same way.

Both runs use the same code and the same KV cache of 128 blocks of 16, which is 2,048 slots. Only the block manager differs. The paged run uses `BlockManager`. The contiguous run uses `ContiguousManager`. It books one chunk of 512 slots for each request when it starts, like the systems of §3.1 with a maximum length of 512. (The real OPT maximum is 2,048; we are kind to the baseline.)

`ContiguousManager` answers the same questions as `BlockManager`, so the engine can use either. Its `allocate` shows the difference:

```python
    def allocate(self, seq_id, num_tokens):
        start = self._find_chunks(1)[0]
        self.used[start:start + self.chunk] = [True] * self.chunk
        t = BlockTable(list(range(start, start + self.chunk)), num_tokens)
        self.tables[seq_id] = t
        return [t.slot(p, self.block_size) for p in range(num_tokens)]
```

`self.chunk` is $$512 / 16 = 32$$ blocks. `_find_chunks` looks for 32 free blocks in a row and returns where the run starts. The request gets all 32 at once, whatever it will need, and its table is simply 32 consecutive numbers. A request that writes 20 tokens still holds 512 slots until it finishes.

The picture shows what this means for the cache, after the first step of each run:

<figure class="fig"><svg viewBox="0 0 720 250" role="img" aria-label="After the first step, the contiguous run has 4 requests and 81 slots holding a token, with the rest booked but empty. The paged run has 63 requests and 1,324 slots holding a token, 452 booked but empty and 272 free."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">The same cache of 2,048 slots after the first step of the serving run</text><text class="t-note" x="208.0" y="68.0" text-anchor="end">one chunk each</text><text class="t-muted" x="208.0" y="86.0" text-anchor="end">before vLLM (512 slots booked)</text><rect class="s1" x="220.0" y="50" width="19.0" height="28" rx="2"/><rect class="waste" x="239.0" y="50" width="461.0" height="28" rx="2"/><text class="t-tick" x="220.0" y="100.0" text-anchor="start">4 requests running; 81 slots hold a token; 1,967 booked but empty; 0 free</text><text class="t-note" x="208.0" y="158.0" text-anchor="end">paged</text><text class="t-muted" x="208.0" y="176.0" text-anchor="end">with vLLM (blocks of 16)</text><rect class="s1" x="220.0" y="140" width="310.3" height="28" rx="2"/><rect class="waste" x="530.3" y="140" width="105.9" height="28" rx="2"/><rect class="box" x="636.2" y="140" width="63.8" height="28" rx="2"/><text class="t-tick" x="220.0" y="190.0" text-anchor="start">63 requests running; 1,324 slots hold a token; 452 booked but empty; 272 free</text><rect class="s1" x="220" y="226" width="12" height="12" rx="2"/><text class="t-tick" x="238.0" y="236.0" text-anchor="start">holds a token</text><rect class="waste" x="350" y="226" width="12" height="12" rx="2"/><text class="t-tick" x="368.0" y="236.0" text-anchor="start">booked, empty</text><rect class="box" x="490" y="226" width="12" height="12" rx="2"/><text class="t-tick" x="508.0" y="236.0" text-anchor="start">free</text></svg><figcaption>The same 2,048-slot cache after the first step. With one 512-slot chunk per request, 4 requests fill the whole cache, and almost all of it is booked but empty. With blocks of 16, 63 requests still run after this step, most booked slots hold a token, and some blocks are still free.</figcaption></figure>

With chunks, 4 requests fill all 2,048 slots, but only 81 slots hold a token. With blocks, 63 requests run at once, 1,324 slots hold a token, and 272 slots are still free.

> [!DEFINITION] Throughput
> The amount of work a server finishes per second. Here it is generated tokens per second, or finished requests per second.

The table below has one row per run. Look first at "mean batch", then at "steps", then at "tokens/s":

```text
== 7. Serving 64 Alpaca requests: KV cache of 128 blocks x 16 = 2048 token slots
  prompts: mean 21.2 tokens; outputs: the length of the dataset answer, at most 128, mean 30.0; 1917 tokens to write
               seconds  tokens/s  requests/s  steps  mean batch  max batch  slots holding a token  preemptions
  contiguous      25.2        76        2.54    494         3.8          4                  10.2%            0
  paged            7.4       259        8.64    128        14.5         63                  87.3%            0
  runs (seconds): contiguous 25.9, 25.2; paged 7.4, 7.4
  paged / contiguous: throughput x3.4, mean batch x3.9
  the KV cache is 151 MB in both runs (72 KB per token in FP32); booking 512 slots each, the paged mean batch would need 546 MB
```

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="Sequences in the batch at each step. Paged: mean 14.5, done after 128 steps. Contiguous: mean 3.8, done after 494 steps."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Sequences in the batch at each step (64 Alpaca requests, same 2,048-slot cache)</text><line class="grid" x1="60" y1="254.0" x2="700" y2="254.0"/><text class="t-tick" x="52.0" y="258.0" text-anchor="end">0</text><line class="grid" x1="60" y1="211.2" x2="700" y2="211.2"/><text class="t-tick" x="52.0" y="215.2" text-anchor="end">14</text><line class="grid" x1="60" y1="168.4" x2="700" y2="168.4"/><text class="t-tick" x="52.0" y="172.4" text-anchor="end">28</text><line class="grid" x1="60" y1="125.6" x2="700" y2="125.6"/><text class="t-tick" x="52.0" y="129.6" text-anchor="end">42</text><line class="grid" x1="60" y1="82.8" x2="700" y2="82.8"/><text class="t-tick" x="52.0" y="86.8" text-anchor="end">56</text><line class="grid" x1="60" y1="40.0" x2="700" y2="40.0"/><text class="t-tick" x="52.0" y="44.0" text-anchor="end">70</text><text class="t-tick" x="60.0" y="272.0" text-anchor="middle">0</text><text class="t-tick" x="189.6" y="272.0" text-anchor="middle">100</text><text class="t-tick" x="319.1" y="272.0" text-anchor="middle">200</text><text class="t-tick" x="448.7" y="272.0" text-anchor="middle">300</text><text class="t-tick" x="578.2" y="272.0" text-anchor="middle">400</text><text class="t-tick" x="380.0" y="292.0" text-anchor="middle">step</text><polyline class="l1" points="60.0,61.4 61.3,61.4 61.3,64.5 62.6,64.5 62.6,67.5 63.9,67.5 63.9,70.6 65.2,70.6 65.2,76.7 66.5,76.7 66.5,88.9 67.8,88.9 67.8,101.1 69.1,101.1 69.1,110.3 70.4,110.3 70.4,119.5 71.7,119.5 71.7,128.7 73.0,128.7 73.0,131.7 74.3,131.7 74.3,137.8 75.5,137.8 75.5,143.9 76.8,143.9 76.8,150.1 78.1,150.1 78.1,156.2 79.4,156.2 79.4,156.2 80.7,156.2 80.7,159.2 82.0,159.2 82.0,162.3 83.3,162.3 83.3,162.3 84.6,162.3 84.6,177.6 85.9,177.6 85.9,177.6 87.2,177.6 87.2,183.7 88.5,183.7 88.5,189.8 89.8,189.8 89.8,189.8 91.1,189.8 91.1,189.8 92.4,189.8 92.4,192.9 93.7,192.9 93.7,192.9 95.0,192.9 95.0,192.9 96.3,192.9 96.3,195.9 97.6,195.9 97.6,199.0 98.9,199.0 98.9,199.0 100.2,199.0 100.2,202.0 101.5,202.0 101.5,202.0 102.8,202.0 102.8,205.1 104.0,205.1 104.0,205.1 105.3,205.1 105.3,205.1 106.6,205.1 106.6,205.1 107.9,205.1 107.9,205.1 109.2,205.1 109.2,208.1 110.5,208.1 110.5,211.2 111.8,211.2 111.8,211.2 113.1,211.2 113.1,211.2 114.4,211.2 114.4,211.2 115.7,211.2 115.7,211.2 117.0,211.2 117.0,211.2 118.3,211.2 118.3,211.2 119.6,211.2 119.6,211.2 120.9,211.2 120.9,211.2 122.2,211.2 122.2,211.2 123.5,211.2 123.5,214.3 124.8,214.3 124.8,214.3 126.1,214.3 126.1,214.3 127.4,214.3 127.4,214.3 128.7,214.3 128.7,214.3 130.0,214.3 130.0,214.3 131.3,214.3 131.3,217.3 132.6,217.3 132.6,220.4 133.8,220.4 133.8,220.4 135.1,220.4 135.1,220.4 136.4,220.4 136.4,220.4 137.7,220.4 137.7,220.4 139.0,220.4 139.0,220.4 140.3,220.4 140.3,220.4 141.6,220.4 141.6,220.4 142.9,220.4 142.9,223.4 144.2,223.4 144.2,226.5 145.5,226.5 145.5,226.5 146.8,226.5 146.8,226.5 148.1,226.5 148.1,226.5 149.4,226.5 149.4,226.5 150.7,226.5 150.7,226.5 152.0,226.5 152.0,226.5 153.3,226.5 153.3,229.5 154.6,229.5 154.6,229.5 155.9,229.5 155.9,229.5 157.2,229.5 157.2,229.5 158.5,229.5 158.5,232.6 159.8,232.6 159.8,232.6 161.1,232.6 161.1,232.6 162.3,232.6 162.3,232.6 163.6,232.6 163.6,232.6 164.9,232.6 164.9,232.6 166.2,232.6 166.2,232.6 167.5,232.6 167.5,235.7 168.8,235.7 168.8,235.7 170.1,235.7 170.1,235.7 171.4,235.7 171.4,235.7 172.7,235.7 172.7,238.7 174.0,238.7 174.0,238.7 175.3,238.7 175.3,238.7 176.6,238.7 176.6,238.7 177.9,238.7 177.9,238.7 179.2,238.7 179.2,238.7 180.5,238.7 180.5,238.7 181.8,238.7 181.8,238.7 183.1,238.7 183.1,241.8 184.4,241.8 184.4,241.8 185.7,241.8 185.7,241.8 187.0,241.8 187.0,241.8 188.3,241.8 188.3,241.8 189.6,241.8 189.6,241.8 190.9,241.8 190.9,244.8 192.1,244.8 192.1,244.8 193.4,244.8 193.4,244.8 194.7,244.8 194.7,244.8 196.0,244.8 196.0,244.8 197.3,244.8 197.3,244.8 198.6,244.8 198.6,244.8 199.9,244.8 199.9,244.8 201.2,244.8 201.2,244.8 202.5,244.8 202.5,244.8 203.8,244.8 203.8,244.8 205.1,244.8 205.1,244.8 206.4,244.8 206.4,244.8 207.7,244.8 207.7,244.8 209.0,244.8 209.0,244.8 210.3,244.8 210.3,244.8 211.6,244.8 211.6,244.8 212.9,244.8 212.9,244.8 214.2,244.8 214.2,247.9 215.5,247.9 215.5,247.9 216.8,247.9 216.8,247.9 218.1,247.9 218.1,247.9 219.4,247.9 219.4,247.9 220.6,247.9 220.6,247.9 221.9,247.9 221.9,247.9 223.2,247.9 223.2,247.9 224.5,247.9 224.5,254.0 225.8,254.0"/><polyline class="l2" points="60.0,241.8 61.3,241.8 61.3,241.8 62.6,241.8 62.6,241.8 63.9,241.8 63.9,241.8 65.2,241.8 65.2,241.8 66.5,241.8 66.5,241.8 67.8,241.8 67.8,244.8 69.1,244.8 69.1,241.8 70.4,241.8 70.4,241.8 71.7,241.8 71.7,241.8 73.0,241.8 73.0,241.8 74.3,241.8 74.3,241.8 75.5,241.8 75.5,241.8 76.8,241.8 76.8,241.8 78.1,241.8 78.1,241.8 79.4,241.8 79.4,241.8 80.7,241.8 80.7,241.8 82.0,241.8 82.0,241.8 83.3,241.8 83.3,241.8 84.6,241.8 84.6,241.8 85.9,241.8 85.9,241.8 87.2,241.8 87.2,241.8 88.5,241.8 88.5,241.8 89.8,241.8 89.8,241.8 91.1,241.8 91.1,241.8 92.4,241.8 92.4,241.8 93.7,241.8 93.7,241.8 95.0,241.8 95.0,241.8 96.3,241.8 96.3,244.8 97.6,244.8 97.6,241.8 98.9,241.8 98.9,241.8 100.2,241.8 100.2,244.8 101.5,244.8 101.5,241.8 102.8,241.8 102.8,241.8 104.0,241.8 104.0,241.8 105.3,241.8 105.3,241.8 106.6,241.8 106.6,241.8 107.9,241.8 107.9,241.8 109.2,241.8 109.2,241.8 110.5,241.8 110.5,241.8 111.8,241.8 111.8,241.8 113.1,241.8 113.1,244.8 114.4,244.8 114.4,241.8 115.7,241.8 115.7,241.8 117.0,241.8 117.0,241.8 118.3,241.8 118.3,241.8 119.6,241.8 119.6,241.8 120.9,241.8 120.9,241.8 122.2,241.8 122.2,241.8 123.5,241.8 123.5,241.8 124.8,241.8 124.8,241.8 126.1,241.8 126.1,241.8 127.4,241.8 127.4,241.8 128.7,241.8 128.7,241.8 130.0,241.8 130.0,241.8 131.3,241.8 131.3,244.8 132.6,244.8 132.6,241.8 133.8,241.8 133.8,241.8 135.1,241.8 135.1,241.8 136.4,241.8 136.4,241.8 137.7,241.8 137.7,244.8 139.0,244.8 139.0,244.8 140.3,244.8 140.3,241.8 141.6,241.8 141.6,241.8 142.9,241.8 142.9,241.8 144.2,241.8 144.2,241.8 145.5,241.8 145.5,241.8 146.8,241.8 146.8,241.8 148.1,241.8 148.1,241.8 149.4,241.8 149.4,241.8 150.7,241.8 150.7,241.8 152.0,241.8 152.0,241.8 153.3,241.8 153.3,244.8 154.6,244.8 154.6,241.8 155.9,241.8 155.9,244.8 157.2,244.8 157.2,241.8 158.5,241.8 158.5,241.8 159.8,241.8 159.8,241.8 161.1,241.8 161.1,241.8 162.3,241.8 162.3,244.8 163.6,244.8 163.6,241.8 164.9,241.8 164.9,244.8 166.2,244.8 166.2,241.8 167.5,241.8 167.5,241.8 168.8,241.8 168.8,241.8 170.1,241.8 170.1,241.8 171.4,241.8 171.4,241.8 172.7,241.8 172.7,250.9 174.0,250.9 174.0,241.8 175.3,241.8 175.3,241.8 176.6,241.8 176.6,241.8 177.9,241.8 177.9,241.8 179.2,241.8 179.2,244.8 180.5,244.8 180.5,244.8 181.8,244.8 181.8,241.8 183.1,241.8 183.1,241.8 184.4,241.8 184.4,241.8 185.7,241.8 185.7,241.8 187.0,241.8 187.0,241.8 188.3,241.8 188.3,241.8 189.6,241.8 189.6,241.8 190.9,241.8 190.9,247.9 192.1,247.9 192.1,241.8 193.4,241.8 193.4,241.8 194.7,241.8 194.7,241.8 196.0,241.8 196.0,241.8 197.3,241.8 197.3,241.8 198.6,241.8 198.6,247.9 199.9,247.9 199.9,241.8 201.2,241.8 201.2,241.8 202.5,241.8 202.5,241.8 203.8,241.8 203.8,244.8 205.1,244.8 205.1,241.8 206.4,241.8 206.4,241.8 207.7,241.8 207.7,241.8 209.0,241.8 209.0,241.8 210.3,241.8 210.3,241.8 211.6,241.8 211.6,241.8 212.9,241.8 212.9,241.8 214.2,241.8 214.2,241.8 215.5,241.8 215.5,241.8 216.8,241.8 216.8,247.9 218.1,247.9 218.1,241.8 219.4,241.8 219.4,241.8 220.6,241.8 220.6,241.8 221.9,241.8 221.9,241.8 223.2,241.8 223.2,241.8 224.5,241.8 224.5,241.8 225.8,241.8 225.8,241.8 227.1,241.8 227.1,241.8 228.4,241.8 228.4,241.8 229.7,241.8 229.7,244.8 231.0,244.8 231.0,241.8 232.3,241.8 232.3,241.8 233.6,241.8 233.6,244.8 234.9,244.8 234.9,241.8 236.2,241.8 236.2,244.8 237.5,244.8 237.5,241.8 238.8,241.8 238.8,241.8 240.1,241.8 240.1,244.8 241.4,244.8 241.4,241.8 242.7,241.8 242.7,241.8 244.0,241.8 244.0,241.8 245.3,241.8 245.3,241.8 246.6,241.8 246.6,241.8 247.9,241.8 247.9,241.8 249.1,241.8 249.1,241.8 250.4,241.8 250.4,241.8 251.7,241.8 251.7,244.8 253.0,244.8 253.0,241.8 254.3,241.8 254.3,241.8 255.6,241.8 255.6,244.8 256.9,244.8 256.9,241.8 258.2,241.8 258.2,241.8 259.5,241.8 259.5,241.8 260.8,241.8 260.8,241.8 262.1,241.8 262.1,241.8 263.4,241.8 263.4,241.8 264.7,241.8 264.7,241.8 266.0,241.8 266.0,244.8 267.3,244.8 267.3,244.8 268.6,244.8 268.6,247.9 269.9,247.9 269.9,241.8 271.2,241.8 271.2,241.8 272.5,241.8 272.5,241.8 273.8,241.8 273.8,241.8 275.1,241.8 275.1,244.8 276.4,244.8 276.4,241.8 277.7,241.8 277.7,241.8 278.9,241.8 278.9,241.8 280.2,241.8 280.2,241.8 281.5,241.8 281.5,244.8 282.8,244.8 282.8,241.8 284.1,241.8 284.1,241.8 285.4,241.8 285.4,241.8 286.7,241.8 286.7,241.8 288.0,241.8 288.0,241.8 289.3,241.8 289.3,241.8 290.6,241.8 290.6,241.8 291.9,241.8 291.9,241.8 293.2,241.8 293.2,241.8 294.5,241.8 294.5,247.9 295.8,247.9 295.8,241.8 297.1,241.8 297.1,241.8 298.4,241.8 298.4,244.8 299.7,244.8 299.7,241.8 301.0,241.8 301.0,241.8 302.3,241.8 302.3,241.8 303.6,241.8 303.6,241.8 304.9,241.8 304.9,241.8 306.2,241.8 306.2,241.8 307.4,241.8 307.4,250.9 308.7,250.9 308.7,241.8 310.0,241.8 310.0,241.8 311.3,241.8 311.3,241.8 312.6,241.8 312.6,241.8 313.9,241.8 313.9,241.8 315.2,241.8 315.2,241.8 316.5,241.8 316.5,244.8 317.8,244.8 317.8,241.8 319.1,241.8 319.1,241.8 320.4,241.8 320.4,241.8 321.7,241.8 321.7,241.8 323.0,241.8 323.0,244.8 324.3,244.8 324.3,241.8 325.6,241.8 325.6,241.8 326.9,241.8 326.9,241.8 328.2,241.8 328.2,241.8 329.5,241.8 329.5,241.8 330.8,241.8 330.8,241.8 332.1,241.8 332.1,241.8 333.4,241.8 333.4,244.8 334.7,244.8 334.7,241.8 336.0,241.8 336.0,241.8 337.2,241.8 337.2,241.8 338.5,241.8 338.5,241.8 339.8,241.8 339.8,241.8 341.1,241.8 341.1,241.8 342.4,241.8 342.4,241.8 343.7,241.8 343.7,241.8 345.0,241.8 345.0,244.8 346.3,244.8 346.3,241.8 347.6,241.8 347.6,241.8 348.9,241.8 348.9,241.8 350.2,241.8 350.2,241.8 351.5,241.8 351.5,241.8 352.8,241.8 352.8,241.8 354.1,241.8 354.1,241.8 355.4,241.8 355.4,244.8 356.7,244.8 356.7,244.8 358.0,244.8 358.0,241.8 359.3,241.8 359.3,241.8 360.6,241.8 360.6,241.8 361.9,241.8 361.9,241.8 363.2,241.8 363.2,241.8 364.5,241.8 364.5,241.8 365.7,241.8 365.7,241.8 367.0,241.8 367.0,241.8 368.3,241.8 368.3,241.8 369.6,241.8 369.6,241.8 370.9,241.8 370.9,241.8 372.2,241.8 372.2,241.8 373.5,241.8 373.5,244.8 374.8,244.8 374.8,241.8 376.1,241.8 376.1,241.8 377.4,241.8 377.4,241.8 378.7,241.8 378.7,244.8 380.0,244.8 380.0,241.8 381.3,241.8 381.3,241.8 382.6,241.8 382.6,241.8 383.9,241.8 383.9,241.8 385.2,241.8 385.2,244.8 386.5,244.8 386.5,241.8 387.8,241.8 387.8,241.8 389.1,241.8 389.1,241.8 390.4,241.8 390.4,241.8 391.7,241.8 391.7,241.8 393.0,241.8 393.0,241.8 394.3,241.8 394.3,241.8 395.5,241.8 395.5,241.8 396.8,241.8 396.8,241.8 398.1,241.8 398.1,241.8 399.4,241.8 399.4,241.8 400.7,241.8 400.7,241.8 402.0,241.8 402.0,241.8 403.3,241.8 403.3,241.8 404.6,241.8 404.6,241.8 405.9,241.8 405.9,241.8 407.2,241.8 407.2,241.8 408.5,241.8 408.5,241.8 409.8,241.8 409.8,241.8 411.1,241.8 411.1,241.8 412.4,241.8 412.4,241.8 413.7,241.8 413.7,241.8 415.0,241.8 415.0,241.8 416.3,241.8 416.3,241.8 417.6,241.8 417.6,241.8 418.9,241.8 418.9,241.8 420.2,241.8 420.2,241.8 421.5,241.8 421.5,241.8 422.8,241.8 422.8,241.8 424.0,241.8 424.0,241.8 425.3,241.8 425.3,241.8 426.6,241.8 426.6,241.8 427.9,241.8 427.9,241.8 429.2,241.8 429.2,241.8 430.5,241.8 430.5,241.8 431.8,241.8 431.8,241.8 433.1,241.8 433.1,241.8 434.4,241.8 434.4,241.8 435.7,241.8 435.7,241.8 437.0,241.8 437.0,241.8 438.3,241.8 438.3,241.8 439.6,241.8 439.6,241.8 440.9,241.8 440.9,241.8 442.2,241.8 442.2,241.8 443.5,241.8 443.5,241.8 444.8,241.8 444.8,241.8 446.1,241.8 446.1,241.8 447.4,241.8 447.4,241.8 448.7,241.8 448.7,241.8 450.0,241.8 450.0,241.8 451.3,241.8 451.3,241.8 452.6,241.8 452.6,241.8 453.8,241.8 453.8,241.8 455.1,241.8 455.1,241.8 456.4,241.8 456.4,241.8 457.7,241.8 457.7,241.8 459.0,241.8 459.0,241.8 460.3,241.8 460.3,241.8 461.6,241.8 461.6,241.8 462.9,241.8 462.9,241.8 464.2,241.8 464.2,241.8 465.5,241.8 465.5,241.8 466.8,241.8 466.8,241.8 468.1,241.8 468.1,241.8 469.4,241.8 469.4,241.8 470.7,241.8 470.7,244.8 472.0,244.8 472.0,244.8 473.3,244.8 473.3,241.8 474.6,241.8 474.6,241.8 475.9,241.8 475.9,244.8 477.2,244.8 477.2,241.8 478.5,241.8 478.5,241.8 479.8,241.8 479.8,241.8 481.1,241.8 481.1,244.8 482.3,244.8 482.3,241.8 483.6,241.8 483.6,244.8 484.9,244.8 484.9,241.8 486.2,241.8 486.2,241.8 487.5,241.8 487.5,241.8 488.8,241.8 488.8,241.8 490.1,241.8 490.1,241.8 491.4,241.8 491.4,241.8 492.7,241.8 492.7,241.8 494.0,241.8 494.0,241.8 495.3,241.8 495.3,241.8 496.6,241.8 496.6,241.8 497.9,241.8 497.9,241.8 499.2,241.8 499.2,241.8 500.5,241.8 500.5,241.8 501.8,241.8 501.8,241.8 503.1,241.8 503.1,241.8 504.4,241.8 504.4,241.8 505.7,241.8 505.7,241.8 507.0,241.8 507.0,241.8 508.3,241.8 508.3,241.8 509.6,241.8 509.6,241.8 510.9,241.8 510.9,244.8 512.1,244.8 512.1,241.8 513.4,241.8 513.4,241.8 514.7,241.8 514.7,241.8 516.0,241.8 516.0,241.8 517.3,241.8 517.3,241.8 518.6,241.8 518.6,241.8 519.9,241.8 519.9,241.8 521.2,241.8 521.2,244.8 522.5,244.8 522.5,241.8 523.8,241.8 523.8,241.8 525.1,241.8 525.1,241.8 526.4,241.8 526.4,241.8 527.7,241.8 527.7,241.8 529.0,241.8 529.0,241.8 530.3,241.8 530.3,241.8 531.6,241.8 531.6,241.8 532.9,241.8 532.9,241.8 534.2,241.8 534.2,241.8 535.5,241.8 535.5,241.8 536.8,241.8 536.8,241.8 538.1,241.8 538.1,241.8 539.4,241.8 539.4,241.8 540.6,241.8 540.6,241.8 541.9,241.8 541.9,241.8 543.2,241.8 543.2,241.8 544.5,241.8 544.5,241.8 545.8,241.8 545.8,241.8 547.1,241.8 547.1,241.8 548.4,241.8 548.4,241.8 549.7,241.8 549.7,241.8 551.0,241.8 551.0,241.8 552.3,241.8 552.3,241.8 553.6,241.8 553.6,241.8 554.9,241.8 554.9,241.8 556.2,241.8 556.2,241.8 557.5,241.8 557.5,244.8 558.8,244.8 558.8,241.8 560.1,241.8 560.1,241.8 561.4,241.8 561.4,241.8 562.7,241.8 562.7,241.8 564.0,241.8 564.0,241.8 565.3,241.8 565.3,241.8 566.6,241.8 566.6,244.8 567.9,244.8 567.9,241.8 569.1,241.8 569.1,241.8 570.4,241.8 570.4,241.8 571.7,241.8 571.7,241.8 573.0,241.8 573.0,241.8 574.3,241.8 574.3,241.8 575.6,241.8 575.6,241.8 576.9,241.8 576.9,241.8 578.2,241.8 578.2,241.8 579.5,241.8 579.5,241.8 580.8,241.8 580.8,241.8 582.1,241.8 582.1,241.8 583.4,241.8 583.4,241.8 584.7,241.8 584.7,241.8 586.0,241.8 586.0,241.8 587.3,241.8 587.3,241.8 588.6,241.8 588.6,241.8 589.9,241.8 589.9,244.8 591.2,244.8 591.2,241.8 592.5,241.8 592.5,241.8 593.8,241.8 593.8,241.8 595.1,241.8 595.1,241.8 596.4,241.8 596.4,241.8 597.7,241.8 597.7,241.8 598.9,241.8 598.9,241.8 600.2,241.8 600.2,241.8 601.5,241.8 601.5,241.8 602.8,241.8 602.8,241.8 604.1,241.8 604.1,241.8 605.4,241.8 605.4,241.8 606.7,241.8 606.7,241.8 608.0,241.8 608.0,241.8 609.3,241.8 609.3,241.8 610.6,241.8 610.6,241.8 611.9,241.8 611.9,241.8 613.2,241.8 613.2,241.8 614.5,241.8 614.5,241.8 615.8,241.8 615.8,241.8 617.1,241.8 617.1,241.8 618.4,241.8 618.4,241.8 619.7,241.8 619.7,241.8 621.0,241.8 621.0,241.8 622.3,241.8 622.3,241.8 623.6,241.8 623.6,241.8 624.9,241.8 624.9,241.8 626.2,241.8 626.2,241.8 627.4,241.8 627.4,241.8 628.7,241.8 628.7,241.8 630.0,241.8 630.0,241.8 631.3,241.8 631.3,241.8 632.6,241.8 632.6,241.8 633.9,241.8 633.9,241.8 635.2,241.8 635.2,241.8 636.5,241.8 636.5,241.8 637.8,241.8 637.8,241.8 639.1,241.8 639.1,241.8 640.4,241.8 640.4,241.8 641.7,241.8 641.7,241.8 643.0,241.8 643.0,241.8 644.3,241.8 644.3,241.8 645.6,241.8 645.6,241.8 646.9,241.8 646.9,241.8 648.2,241.8 648.2,241.8 649.5,241.8 649.5,241.8 650.8,241.8 650.8,241.8 652.1,241.8 652.1,241.8 653.4,241.8 653.4,241.8 654.7,241.8 654.7,241.8 656.0,241.8 656.0,241.8 657.2,241.8 657.2,241.8 658.5,241.8 658.5,241.8 659.8,241.8 659.8,241.8 661.1,241.8 661.1,241.8 662.4,241.8 662.4,241.8 663.7,241.8 663.7,241.8 665.0,241.8 665.0,241.8 666.3,241.8 666.3,247.9 667.6,247.9 667.6,247.9 668.9,247.9 668.9,247.9 670.2,247.9 670.2,247.9 671.5,247.9 671.5,247.9 672.8,247.9 672.8,247.9 674.1,247.9 674.1,247.9 675.4,247.9 675.4,247.9 676.7,247.9 676.7,247.9 678.0,247.9 678.0,247.9 679.3,247.9 679.3,247.9 680.6,247.9 680.6,247.9 681.9,247.9 681.9,247.9 683.2,247.9 683.2,247.9 684.5,247.9 684.5,247.9 685.7,247.9 685.7,247.9 687.0,247.9 687.0,250.9 688.3,250.9 688.3,250.9 689.6,250.9 689.6,250.9 690.9,250.9 690.9,250.9 692.2,250.9 692.2,250.9 693.5,250.9 693.5,250.9 694.8,250.9 694.8,250.9 696.1,250.9 696.1,250.9 697.4,250.9 697.4,250.9 698.7,250.9 698.7,254.0 700.0,254.0"/><rect class="s1" x="390" y="50" width="12" height="12" rx="2"/><text class="t-note" x="408.0" y="60.0" text-anchor="start">paged: mean 14.5, done after 128 steps</text><rect class="s2" x="390" y="72" width="12" height="12" rx="2"/><text class="t-note" x="408.0" y="82.0" text-anchor="start">contiguous: mean 3.8, done after 494 steps</text></svg><figcaption>The number of sequences in the batch at each step of our serving run. The contiguous run never holds more than 4, because 4 chunks of 512 fill the cache. The paged run starts all 64 requests in its first step, where one of them ends, and it finishes in far fewer steps.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 720 170" role="img" aria-label="Paged: 87.3 percent of booked slots hold a token. Contiguous: 10.2 percent."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Of the KV slots booked at each step, the share that holds a token (mean over steps)</text><text class="t-tick" x="122.0" y="71.0" text-anchor="end">paged</text><g class="mark"><title>paged: 87.3%</title><rect class="s1" x="130.0" y="53.0" width="419.1" height="26.0" rx="3"/></g><text class="t-val" x="555.1" y="71.0" text-anchor="start">87.3%</text><text class="t-tick" x="122.0" y="105.0" text-anchor="end">contiguous</text><g class="mark"><title>contiguous: 10.2%</title><rect class="s1" x="130.0" y="87.0" width="48.8" height="26.0" rx="3"/></g><text class="t-val" x="184.8" y="105.0" text-anchor="start">10.2%</text><text class="t-tick" x="20.0" y="150.0" text-anchor="start">Same 2,048-slot cache in both runs. The contiguous run books 512 slots per request.</text></svg><figcaption>Of the KV slots that each run had booked, the share that held a token, over all steps together.</figcaption></figure>

The paged engine finished the same 1,917 tokens 3.4 times faster: 259 tokens per second against 76. 

The reason is in the batch column. With 512 slots booked per request, the 2,048-slot cache holds only 4 requests. So the contiguous run worked through the queue 4 at a time, in 494 steps. The paged run gave each request only the blocks it filled. All 64 requests started in the first step, and one of them was finished at once. The run took 128 steps, the length of the longest answer.

Two effects work together here. More requests share each step. And our attention on fixed pieces also reads the empty slots before the mask hides them, so blocks save arithmetic too.

Each paged step did more work, but it did not take 3.9 times longer. A weight matrix takes [almost the same time](vllm-reading-is-fast-writing-is-slow.md) for 1 token as for 64. More requests per step from the same memory means more throughput.

The memory column says where the gain comes from. In the contiguous run, only 10.2% of the booked slots held a token, on average over the steps. The rest was reserved or never used, the waste of the paper's [Figure 3](vllm-three-kinds-of-waste.md).

In the paged run, 87.3% held a token. The rest is the empty end of last blocks, at most 15 slots per sequence. The paper reports 20.4% to 38.2% of real token states for its baselines and 96.3% for vLLM ([Figure 2](vllm-where-the-memory-is-wasted.md)). Our requests are much shorter than ShareGPT conversations, so one partial block per request weighs more.

Seen the other way around, take the paged run's mean batch of 14.5 requests. With 512 slots booked each, the contiguous engine would need 546 MB of KV cache for it, instead of 151 MB.

The table counts the requests that are left after each step. With those that end in the step, the means are 15.0 and 3.9. The timings are noisy, because the laptop was busy with other work. The step counts and the memory shares do not depend on the timing at all.

## What this code does not show

Our engine runs one small model in FP32 on a laptop CPU; the paper serves OPT-13B to OPT-175B in FP16 on A100 GPUs. The checks against the library are measured, not estimated. The timings are the fastest of two runs on a busy laptop, so treat the ratios as shapes, not server numbers.

We left out swapping, beam search, shared prefixes, many GPUs, the HTTP front end and the CUDA kernels. Our requests all arrive at time 0, while the paper sends them at a random rate and measures latency per token.

> [!TIP] Try it yourself
> A cache has 2,048 slots. How many requests fit if each books 256 slots? How many fit with blocks of 16, if each request holds about 40 tokens?

<details><summary>The answer</summary>

With pieces of 256: 2,048 / 256 = 8 requests. With blocks: 40 tokens need 3 blocks, or 48 slots, and 2,048 / 48 = 42.7, so 42 requests.

</details>

> [!TAKEAWAYS] Key takeaways
> - **Same work, same memory, 3.4 times faster:** 259 tokens per second with blocks, 76 with one piece for each request.
> - **The batch is the reason:** 14.5 requests at once on average, against 3.8.
> - **The memory shows it:** 87.3% of the booked slots held a token with blocks, and 10.2% without.
> - **fork, append and free** are enough to express sampling and beam search.
> - **Our engine leaves out** swapping, beam search, shared prefixes, many GPUs and fused GPU code. The idea is the same.

## Check yourself

<details><summary>Why does the version with fixed pieces never run more than 4 requests?</summary>

Each books 512 slots, and the cache has 2,048.

</details>

<details><summary>The batch is 3.9 times larger. Why is the work only 3.4 times faster?</summary>

A step with more requests takes longer. The run with blocks needs $$494 / 128 = 3.9$$ times fewer steps, but each takes 58 ms instead of 51 ms. So the gain is 3.4.

</details>

<details><summary>Which of these results do not depend on the speed of the laptop?</summary>

The number of steps, the batch sizes and the share of filled slots. They are counts.

</details>

That is the whole paper, read and rebuilt. [The Whole Paper on One Page](vllm-the-whole-paper-on-one-page.md) tells the story once more, from start to end.

<details>
<summary>Run it yourself</summary>

The package is [`code/papers/vllm/minivllm`](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm/minivllm), and the script that runs every check on this page is [`code/papers/vllm/vllm_part6.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vllm/vllm_part6.py). The numbers are saved in `results/part6.json`, and the full output is in `results/part6_stdout.txt`. On an Apple M-series laptop the script takes about five minutes, most of it in the contiguous serving run.

```bash
pip install torch transformers datasets
cd code/papers/vllm
python vllm_part6.py   # downloads facebook/opt-125m (about 250 MB) and tatsu-lab/alpaca
```

To use the engine on your own prompts:

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from minivllm import LLMEngine, SamplingParams

tok = AutoTokenizer.from_pretrained('facebook/opt-125m')
hf = AutoModelForCausalLM.from_pretrained('facebook/opt-125m', dtype=torch.float32)
engine = LLMEngine(hf, num_blocks=128, block_size=16)
for p in ['The capital of France is', 'Write a poem about the sea.']:
    engine.add_request(tok(p).input_ids, SamplingParams(n=2, max_tokens=30, temperature=0.8))
engine.run()
for g in engine.groups:
    for s in g.seqs:
        print(tok.decode(s.output_ids))
```

<figure><img src="/img/papers/vllm/part6-run.png" alt="Terminal output of vllm_part6.py: the package size, the block tables of Figures 6 and 7, the Eq. 4 check, the comparison with the library, copy-on-write, preemption, the serving run and the sharing count" loading="lazy" /><figcaption>The output of vllm_part6.py, as it ran for this article.</figcaption></figure>

</details>

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)
