---
title: "Three Kinds of Waste: Figure 3, Slot by Slot"
description: "Earlier servers booked one long piece of memory for each request. We count every slot of the paper's Figure 3, name the three kinds of waste, and see why tidying up the memory does not help."
part: 2.5
covers: "§3.1, Figure 3"
date: 2026-10-20
tags: [llm-serving, inference, kv-cache, attention, gpu-memory]
---
Two small requests are in memory. Together they will write 16 tokens in all, prompts included. The server has set aside room for 2,560. It has no space left for a third request.

This is Figure 3 of the paper, and it is worth counting slot by slot. A **slot** is the room for one token in the **KV cache**, the stored keys and values of a request. Where do the other 2,544 slots go? And why not simply push everything together?

## How earlier systems stored the cache {§3.1}

> [!PAPER] · §3.1 · page 4
> [![The opening of §3.1, with contiguous memory, contiguous tensor, statically allocate a chunk of memory and maximum possible sequence highlighted](/img/papers/vllm/p2-existing.png)](/img/papers/vllm/p2-existing.png)
>
> **What it says:** deep learning frameworks require tensors to be stored in "contiguous memory", so earlier serving systems stored the KV cache of each request as one "contiguous tensor". Because output lengths are unpredictable, they "statically allocate a chunk of memory" based on the request's "maximum possible sequence" length.
>
> **What it means:**
>
> A tensor in PyTorch is one block of memory with a shape on top. To read element 500 of the cache, the code computes "start address plus 500 times the size of one token" and jumps there. That only works if all tokens sit next to each other. So a cache that grows must have room to grow into, right behind it.
>
> Nobody knows how far the cache will grow, so the earlier systems took the safe choice. They booked room for the longest length that the request may reach, for example 2,048 tokens, the moment it arrived. It is like a restaurant that seats every guest at a table for twelve, because any guest might bring eleven friends.

> [!DEFINITION] Tensor and contiguous memory
> A **tensor** is an array of numbers with any number of dimensions. An example is the keys of one layer, with shape (batch, heads, tokens, head size). **Contiguous** means that its numbers fill one unbroken run of addresses in memory, with no gaps.

> [!NOTE] Allocators and fragmentation
> In an operating system, programs ask for memory of different sizes, at different times, and give it back in a different order. The part of the system that hands out memory is the **allocator**. Once programs of mixed sizes come and go, free memory breaks into gaps between the chunks still in use.
>
> A **buddy allocator** rounds every request up to a power of two, which makes free pieces easy to find and to merge. The price is the space lost by rounding up. Think of parking cars of mixed lengths along a kerb: when some leave, the gaps rarely fit the next car.

<figure class="fig"><svg viewBox="0 0 720 334" role="img" aria-label="Row 1: programs A to D fill 14 of 16 units. Row 2: B and D leave, which leaves gaps of 3 and 4 units. Row 3: E needs 5 units in a row and does not fit, although 7 units are free. Row 4: a buddy allocator rounds a request of 5 up to 8, so 3 units sit unused inside the chunk."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">A 16-unit memory under a simple allocator</text><text class="t-tick t-strong" x="20.0" y="67.0" text-anchor="start">1. A to D get room</text><rect class="box-1" x="150.0" y="48.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="165.5" y="66.5" text-anchor="middle">A</text><rect class="box-1" x="184.0" y="48.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="199.5" y="66.5" text-anchor="middle">A</text><rect class="box-1" x="218.0" y="48.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="233.5" y="66.5" text-anchor="middle">A</text><rect class="box-1" x="252.0" y="48.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="267.5" y="66.5" text-anchor="middle">A</text><rect class="box-2" x="286.0" y="48.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="301.5" y="66.5" text-anchor="middle">B</text><rect class="box-2" x="320.0" y="48.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="335.5" y="66.5" text-anchor="middle">B</text><rect class="box-2" x="354.0" y="48.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="369.5" y="66.5" text-anchor="middle">B</text><rect class="box-3" x="388.0" y="48.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="403.5" y="66.5" text-anchor="middle">C</text><rect class="box-3" x="422.0" y="48.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="437.5" y="66.5" text-anchor="middle">C</text><rect class="box-3" x="456.0" y="48.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="471.5" y="66.5" text-anchor="middle">C</text><rect class="box-3" x="490.0" y="48.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="505.5" y="66.5" text-anchor="middle">C</text><rect class="box-3" x="524.0" y="48.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="539.5" y="66.5" text-anchor="middle">C</text><rect class="box-4" x="558.0" y="48.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="573.5" y="66.5" text-anchor="middle">D</text><rect class="box-4" x="592.0" y="48.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="607.5" y="66.5" text-anchor="middle">D</text><rect class="box-ghost" x="626.0" y="48.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="641.5" y="66.5" text-anchor="middle"></text><rect class="box-ghost" x="660.0" y="48.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="675.5" y="66.5" text-anchor="middle"></text><text class="t-tick t-strong" x="20.0" y="123.0" text-anchor="start">2. B and D leave</text><rect class="box-1" x="150.0" y="104.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="165.5" y="122.5" text-anchor="middle">A</text><rect class="box-1" x="184.0" y="104.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="199.5" y="122.5" text-anchor="middle">A</text><rect class="box-1" x="218.0" y="104.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="233.5" y="122.5" text-anchor="middle">A</text><rect class="box-1" x="252.0" y="104.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="267.5" y="122.5" text-anchor="middle">A</text><rect class="box-ghost" x="286.0" y="104.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="301.5" y="122.5" text-anchor="middle"></text><rect class="box-ghost" x="320.0" y="104.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="335.5" y="122.5" text-anchor="middle"></text><rect class="box-ghost" x="354.0" y="104.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="369.5" y="122.5" text-anchor="middle"></text><rect class="box-3" x="388.0" y="104.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="403.5" y="122.5" text-anchor="middle">C</text><rect class="box-3" x="422.0" y="104.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="437.5" y="122.5" text-anchor="middle">C</text><rect class="box-3" x="456.0" y="104.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="471.5" y="122.5" text-anchor="middle">C</text><rect class="box-3" x="490.0" y="104.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="505.5" y="122.5" text-anchor="middle">C</text><rect class="box-3" x="524.0" y="104.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="539.5" y="122.5" text-anchor="middle">C</text><rect class="box-ghost" x="558.0" y="104.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="573.5" y="122.5" text-anchor="middle"></text><rect class="box-ghost" x="592.0" y="104.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="607.5" y="122.5" text-anchor="middle"></text><rect class="box-ghost" x="626.0" y="104.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="641.5" y="122.5" text-anchor="middle"></text><rect class="box-ghost" x="660.0" y="104.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="675.5" y="122.5" text-anchor="middle"></text><text class="t-tick" x="337.0" y="150.0" text-anchor="middle">3 free</text><text class="t-tick" x="609.0" y="150.0" text-anchor="middle">4 free</text><text class="t-tick t-strong" x="20.0" y="191.0" text-anchor="start">3. E asks for 5</text><rect class="box-on" x="150.0" y="172.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="165.5" y="190.5" text-anchor="middle">E</text><rect class="box-on" x="184.0" y="172.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="199.5" y="190.5" text-anchor="middle">E</text><rect class="box-on" x="218.0" y="172.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="233.5" y="190.5" text-anchor="middle">E</text><rect class="box-on" x="252.0" y="172.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="267.5" y="190.5" text-anchor="middle">E</text><rect class="box-on" x="286.0" y="172.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="301.5" y="190.5" text-anchor="middle">E</text><text class="t-bad" x="330.0" y="191.0" text-anchor="start">no gap holds 5 in a row</text><text class="t-tick" x="150.0" y="220.0" text-anchor="start">7 units are free, but E does not fit: external fragmentation</text><text class="t-tick t-strong" x="20.0" y="261.0" text-anchor="start">4. buddy: 5 -&gt; 8</text><rect class="box-on" x="150.0" y="242.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="165.5" y="260.5" text-anchor="middle">E</text><rect class="box-on" x="184.0" y="242.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="199.5" y="260.5" text-anchor="middle">E</text><rect class="box-on" x="218.0" y="242.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="233.5" y="260.5" text-anchor="middle">E</text><rect class="box-on" x="252.0" y="242.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="267.5" y="260.5" text-anchor="middle">E</text><rect class="box-on" x="286.0" y="242.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="301.5" y="260.5" text-anchor="middle">E</text><rect class="waste" x="320.0" y="242.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="335.5" y="260.5" text-anchor="middle"></text><rect class="waste" x="354.0" y="242.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="369.5" y="260.5" text-anchor="middle"></text><rect class="waste" x="388.0" y="242.0" width="31.0" height="28.0" rx="4"/><text class="t-tick" x="403.5" y="260.5" text-anchor="middle"></text><text class="t-bad" x="432.0" y="261.0" text-anchor="start">3 units never used</text><text class="t-tick" x="150.0" y="290.0" text-anchor="start">the chunk is rounded up to a power of two: internal fragmentation</text><text class="t-tick" x="20.0" y="318.0" text-anchor="start">Each unit is one slot of memory. Gaps appear when programs of different sizes come and go.</text></svg><figcaption>Fragmentation on a memory of 16 units. After B and D leave, 7 units are free, but no gap holds the 5 units that E needs in a row: external fragmentation. A buddy allocator rounds E's 5 units up to 8, and 3 units sit unused inside the chunk: internal fragmentation.</figcaption></figure>

[Paging](vllm-paging.md) runs both kinds of allocator on small numbers. The KV cache of earlier serving systems got both, and one more.

## Figure 3: three kinds of waste {§Figure 3}

> [!PAPER] · Figure 3 · page 4
> [![Figure 3 of the paper: the memory of two requests. Request A has a 7-token prompt, 2 generated tokens, 2 reserved slots and 2038 slots never used. Request B has a 3-token prompt, 1 generated token, 1 reserved slot and 507 slots never used. A gap between them is external fragmentation](/img/papers/vllm/p2-figure3.png)](/img/papers/vllm/p2-figure3.png)
>
> **What it says:** "Three types of memory wastes", reserved, internal fragmentation and external fragmentation, keep other requests from fitting. Each slot holds the KV cache of one token, and "same tokens can have different KV cache" at different positions.
>
> **What it means:**
>
> The figure is a strip of GPU memory, one box per token slot. Request A has a chunk of 2,048 slots. Its prompt "Four score and seven years ago our" fills 7. It has written "fathers" and is writing "brought" in the current step. It will still write "forth" and `<eos>`: those 2 slots are **reserved**, booked for tokens that will come. The rest of the chunk, about 2,038 slots, will never hold anything: that is **internal fragmentation**.
>
> Request B has a chunk of 512 slots. Its prompt "You only live" fills 3, "once" is being written now, `<eos>` is reserved, and 507 slots will stay empty. Between the two chunks sits a gap, too small for another request. That gap is **external fragmentation**.
>
> The last sentence of the caption is about the tokens themselves. The two `<eos>` tokens look the same, but their caches differ, because they follow different words.

> [!DEFINITION] Internal and external fragmentation
> **Internal fragmentation** is space inside a booked chunk that the owner never uses. **External fragmentation** is free space between chunks that is too small or too broken up to give to anyone. [Paging](vllm-paging.md) works an example of each.

We count the slots of the figure with a small function. For each chunk it splits the slots into those that hold a token now, those reserved for later tokens, and those never used:

```python
def slots(max_len, prompt, generated, final):
    """Split one pre-allocated chunk into: slots that hold a token now, slots that a later token of this request
    will fill (reserved) and slots that no token will ever fill (internal fragmentation)."""
    now = prompt + generated
    return {'token states': now, 'reserved': final - now, 'never used': max_len - final}

A = dict(max_len=2048, prompt=7, generated=2, final=7 + 4)   # Four score ... our | fathers brought | forth <eos>
B = dict(max_len=512, prompt=3, generated=1, final=3 + 2)    # You only live | once | <eos>
```

```text
== 8. Figure 3: the slots of two pre-allocated requests at the current step
request A: chunk of 2048: token states 9, reserved 2, never used 2,037; useful share 0.44%
request B: chunk of 512: token states 4, reserved 1, never used 507; useful share 0.78%
both chunks: 2,560 slots; token states 13, reserved 3, never used 2,544; even at the end only 16 slots (0.62%) ever hold a token
```

Request B matches the figure exactly: 3 + 1 + 1 + 507 = 512. For request A, the figure's tokens give 2,037 slots never used, one fewer than its label of 2,038. It is a small slip in the drawing and changes nothing. The big number is the share: even when both requests finish, only 16 of 2,560 booked slots, 0.62%, ever hold a token. (The figure counts both end tokens. A server that stops at the end token does not even store those, which leaves 14.)

<figure class="fig"><svg viewBox="0 0 720 230" role="img" aria-label="Two bars drawn to scale. Request A books 2,048 slots and request B books 512. The slots that hold or will hold a token are a thin sliver at the left; the rest is never used."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Figure 3 to scale: the two chunks, one slot = one token</text><text class="t-tick t-strong" x="20.0" y="52.0" text-anchor="start">request A: chunk of 2,048 slots</text><rect class="s1" x="20.0" y="60.0" width="3.0" height="28.0" rx="2"/><rect class="s2" x="23.0" y="60.0" width="1.5" height="28.0" rx="2"/><rect class="waste" x="23.7" y="60.0" width="676.3" height="28.0" rx="2"/><text class="t-tick" x="20.0" y="106.0" text-anchor="start">9 hold a token, 2 reserved, 2,037 never used</text><text class="t-tick t-strong" x="20.0" y="132.0" text-anchor="start">request B: chunk of 512 slots</text><rect class="s1" x="20.0" y="140.0" width="1.5" height="28.0" rx="2"/><rect class="s2" x="21.3" y="140.0" width="1.5" height="28.0" rx="2"/><rect class="waste" x="21.7" y="140.0" width="168.3" height="28.0" rx="2"/><text class="t-tick" x="20.0" y="186.0" text-anchor="start">4 hold a token, 1 reserved, 507 never used</text><text class="t-tick" x="20.0" y="222.0" text-anchor="start">The coloured sliver at the left of each bar is all the memory these requests ever need.</text></svg><figcaption>Figure 3 drawn to scale. The thin coloured sliver at the left of each bar is all the memory that request ever uses. The rest of each chunk is booked and never filled.</figcaption></figure>

The paper's toy example is extreme on purpose, with very short requests. Real requests are longer. In our [count on 2,000 Alpaca requests](vllm-where-the-memory-is-wasted.md#figure-2-in-miniature) that each book 2,048 slots, only 3.6% of the booked memory held tokens. That is an average over all steps. The pattern is the same: almost all the booked memory sits empty.

> [!PAPER] · §3.1 · page 4
> [![The paragraph that names the three sources of waste, with three primary sources of memory wastes, reserved slots for future tokens, internal fragmentation due to and external fragmentation from the memory allocator highlighted](/img/papers/vllm/p2-wastes.png)](/img/papers/vllm/p2-wastes.png)
> [![The rest of the paragraph, with pure memory waste, eventually used, could otherwise be used to and as low as 20.4% highlighted](/img/papers/vllm/p2-wastes-2.png)](/img/papers/vllm/p2-wastes-2.png)
>
> **What it says:** the "three primary sources of memory wastes" are "reserved slots for future tokens", "internal fragmentation due to" booking for the maximum length, and "external fragmentation from the memory allocator", such as the buddy allocator. Internal and external fragmentation are "pure memory waste". Reserved memory is "eventually used", but while it waits it takes space that "could otherwise be used to" serve other requests. The effective memory can be "as low as 20.4%".
>
> **What it means:**
>
> The three wastes differ in a useful way. External fragmentation is waste from the start: the gap between chunks is known before any token is written. Internal fragmentation is only known at the end, when the request stops and the empty slots stay empty. Reserved slots are not wasted forever, but they are wasted for now. A slot booked for token 1,000 sits empty for 999 steps while another request could have used it.
>
> The buddy allocator rounds every chunk up to a power of two. That adds more internal waste and leaves gaps of awkward sizes, which is external fragmentation.
>
> The figure of 20.4% is from the paper's [Figure 2](vllm-where-the-memory-is-wasted.md), measured on Orca with the maximum booking. Only about one fifth of the memory set aside for the KV cache held real keys and values.

> [!PAPER] · §3.1 · page 5
> [![The paragraph on compaction, with compaction, impractical, massive KV cache, prevents memory and sharing highlighted](/img/papers/vllm/p2-compaction.png)](/img/papers/vllm/p2-compaction.png)
>
> **What it says:** "compaction" has been proposed against fragmentation, but it is "impractical" in a fast serving system because of the "massive KV cache". And even with compaction, one chunk per request still "prevents memory sharing".
>
> **What it means:**
>
> Compaction means sliding all the chunks together to close the gaps. It is like pushing the books on a shelf to one end to make one big free space. It cures external fragmentation, but it costs a copy of everything that moves. It does nothing for internal fragmentation or for reserved slots, and it does nothing for sharing.
>
> How much does the copy cost? We time a copy of 1 GiB of GPU memory on our laptop:

> [!DEFINITION] Compaction
> Moving the blocks of memory that are in use so that they sit next to each other. The free gaps then merge into one large free area. All data that moves must be copied.

```text
== 9. Compaction means copying the KV cache: how fast does this laptop copy GPU memory?
copy 1 GiB: 8.1 ms = 132.7 GB copied per second
moving 12 GB of KV cache at that speed: 90 ms, during which no request writes a token
```

A 13B model on a 40 GB card leaves about 12 GB for the KV cache. At 132.7 GB per second, moving all of it takes 90 ms. Our laptop needs about 0.2 ms to multiply one large matrix by a token, so 90 ms is the time of hundreds of such products. A server GPU copies faster, but it also writes tokens faster, so the ratio stays bad. And the gaps come back as soon as the next requests finish. This is the paper's reason to avoid gaps in the first place, rather than clean them up.

## Where we are now

§2 and §3 build one chain of reasons. Writing text is one token at a time, so a single request leaves the GPU idle. Batching many requests fixes that, and iteration-level batching makes batching flexible. Then the KV cache limits the batch size. The cache is large, it could be shared but is not, and it grows to a length nobody knows. Earlier systems answered with one big chunk per request, and most of that memory sat empty.

<figure class="fig"><svg viewBox="0 0 720 320" role="img" aria-label="Top: before vLLM, requests A, B and C each book a chunk of 12 slots; most slots are reserved or never used, and two small gaps stay free but useless. Bottom: with vLLM, each request takes blocks of 4 slots only when it needs them, so 24 slots stay free for new requests."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Three requests in 40 slots of KV cache memory</text><rect class="s1" x="20.0" y="40.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="38.0" y="50.0" text-anchor="start">holds a token</text><rect class="s2" x="147.0" y="40.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="165.0" y="50.0" text-anchor="start">reserved for a later token</text><rect class="waste" x="365.0" y="40.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="383.0" y="50.0" text-anchor="start">never used or unusable</text><rect class="box-ghost" x="555.0" y="40.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="573.0" y="50.0" text-anchor="start">free</text><text class="t-tick t-strong" x="20.0" y="88.0" text-anchor="start">before vLLM: one chunk of 12 slots per request, booked at the start</text><rect class="s1" x="40.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="55.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="70.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="85.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="104.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="s2" x="119.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="s2" x="134.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="149.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="168.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="183.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="198.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="213.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="232.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="247.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="262.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="277.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="296.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="s2" x="311.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="s2" x="326.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="s2" x="341.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="s2" x="360.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="375.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="390.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="405.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="424.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="439.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="454.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="469.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="488.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="503.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="518.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="533.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="s2" x="552.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="567.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="582.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="597.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="616.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="631.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="646.0" y="98.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="661.0" y="98.0" width="13.0" height="30.0" rx="3"/><text class="t-on" x="42.0" y="146.0" text-anchor="start">A</text><text class="t-on" x="264.0" y="146.0" text-anchor="start">B</text><text class="t-on" x="490.0" y="146.0" text-anchor="start">C</text><text class="t-tick" x="232.0" y="146.0" text-anchor="start">gap</text><text class="t-tick" x="454.0" y="146.0" text-anchor="start">gap</text><text class="t-tick t-strong" x="20.0" y="202.0" text-anchor="start">with vLLM: blocks of 4 slots, taken one at a time, anywhere</text><rect class="s1" x="40.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="55.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="70.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="85.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="104.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="119.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="134.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="149.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="168.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="183.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="198.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="213.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="232.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="247.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="262.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="waste" x="277.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="296.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="311.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="326.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="341.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="360.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="375.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="390.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="s1" x="405.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="424.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="439.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="454.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="469.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="488.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="503.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="518.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="533.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="552.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="567.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="582.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="597.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="616.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="631.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="646.0" y="212.0" width="13.0" height="30.0" rx="3"/><rect class="box-ghost" x="661.0" y="212.0" width="13.0" height="30.0" rx="3"/><text class="t-on" x="42.0" y="260.0" text-anchor="start">A</text><text class="t-on" x="106.0" y="260.0" text-anchor="start">B</text><text class="t-on" x="234.0" y="260.0" text-anchor="start">A</text><text class="t-on" x="362.0" y="260.0" text-anchor="start">C</text><text class="t-tick" x="20.0" y="170.0" text-anchor="start">tokens 12, reserved 7, never used 17, gaps 4: a request of 12 more slots does not fit</text><text class="t-tick" x="20.0" y="284.0" text-anchor="start">tokens 12, empty slots in last blocks 4, free 24 (6 blocks): new requests can join</text><text class="t-tick" x="20.0" y="308.0" text-anchor="start">Part 3 explains how vLLM finds the scattered blocks of one request again.</text></svg><figcaption>Before and with vLLM, on a toy memory of 40 slots. Top: each request books one chunk of 12 slots at the start, so most slots are reserved or never used, and small gaps stay useless. Bottom: each request takes blocks of 4 slots only when it needs them, so 24 slots stay free for new requests.</figcaption></figure>

Both rows hold the same 12 tokens. Before vLLM, they lock up all 40 slots, and a fourth request cannot start. With blocks of 4, the only waste is the empty end of each last block, and six blocks stay free.

[Part 3](part-3-pagedattention.md) gives the paper's answer. PagedAttention computes Eq. 3 over keys and values stored in small blocks that can sit anywhere in memory. A block table per request, like an operating system's page table, keeps track of where they are.

## What our small run cannot show

The slot counts are exact. The copy speed comes from a laptop that was doing other work, so treat it as a shape, not as a server number. The next pages measure blocks on real requests.

> [!TIP] Try it yourself
> A request books 1,024 slots. Its prompt has 30 tokens, it has written 50, and it will write 20 more. How many slots hold a token, how many are reserved, and how many will never be used?

<details><summary>The answer</summary>

80 slots hold a token now. 20 are reserved. The request ends with 100 tokens, so 924 slots are never used. Only 7.8% of the piece is in use now.

</details>

> [!TAKEAWAYS] Key takeaways
> - **Older systems stored the cache of a request as one contiguous tensor,** booked for the longest possible answer.
> - **Three wastes:** reserved slots, internal fragmentation and external fragmentation. The last two are never used. The reserved ones are only blocked for now.
> - **In Figure 3,** 2,560 slots are booked, and only 16 of them (0.62%) will ever hold a token.
> - **Compaction does not help:** moving 12 GB would take 90 ms at our laptop's speed, the gaps come back, and nothing can be shared.

## Check yourself

<details><summary>When is each of the three wastes known?</summary>

External fragmentation: before the request starts. Internal fragmentation: only when it ends. Reserved slots: they are filled one by one while it runs.

</details>

<details><summary>Which of the three does compaction remove?</summary>

Only external fragmentation, the gaps between pieces. Slots inside a piece stay as they are.

</details>

<details><summary>Our count for request A gives 2,037 unused slots, and the label in the figure says 2,038. Which fits the drawing?</summary>

The drawing has 7 prompt tokens, "fathers", "brought", "forth" and the end token. That makes 11, and 2,048 − 11 = 2,037.

</details>

The cure is to stop booking one piece per request. [Part 3](part-3-pagedattention.md) cuts the cache into blocks, and then makes attention work with them.

<details>
<summary>Run it yourself</summary>

The script behind these five pages is [`code/papers/vllm/vllm_part2.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vllm/vllm_part2.py). It scores a sentence with Eq. 1 two ways and compares the keys of the same word in different places. It times one large matrix against a growing number of tokens. It then simulates two kinds of batching on Alpaca answers and reads the configs of four OPT models. It also inspects the cache of parallel sampling and beam search.

Last, it counts the slots of Figure 3 and times a memory copy. The numbers are saved in `results/part2.json`, and the full output is in `results/part2_stdout.txt`. On an Apple M-series laptop it takes about two minutes.

```bash
pip install torch transformers datasets
python vllm_part2.py   # downloads facebook/opt-125m (about 250 MB), four OPT configs, and tatsu-lab/alpaca
```

<figure><img src="/img/papers/vllm/part2-run.png" alt="Terminal output of vllm_part2.py: the chain rule, the keys of the word the, the matrix timings, the batching simulation, the cache sizes, the sharing run, the answer lengths, the Figure 3 count and the memory copy" loading="lazy" /><figcaption>The full output of vllm_part2.py, as it ran for this article.</figcaption></figure>

</details>

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)
