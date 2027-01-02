---
title: "Why It Is Faster: More Requests at Once"
description: "With the same memory, vLLM runs 30 requests at once where the best possible Orca runs 14. We count both with a simulator and with a formula, and see why more requests do not always mean as much more speed."
part: 5.4
covers: "§6.2, Figure 13"
date: 2026-10-24
tags: [llm-serving, inference, benchmarks, throughput, kv-cache]
---
Two buses have the same engine and the same road. One carries 14 people, the other 30. The second one is no faster, and still it moves twice as many people in an hour.

This is the whole secret of vLLM's result. Its model and its GPU are the same as in the systems it beats. The bus is the **batch**, all requests that run together. The seats are memory for the **KV cache**, the stored keys and values of each request. This page reads the paper's numbers, counts the seats in two ways, and shows when more seats stop helping.

The three versions of **Orca** book one piece of memory for each request. Max books the longest sequence, 2,048 slots, where one slot is the room for one token. Pow2 books up to twice the answer, and Oracle exactly the answer. Then the **buddy allocator** rounds each piece up to a power of two.

## How much faster, and why {§6.2}

> [!PAPER] · §6.2 · page 11
> [![The ShareGPT results paragraph, with 1.7x to 2.7x higher request rates compared to Orca (Oracle), 2.7x to 8x, 2.2x more requests, 4.3x more requests and up to 22x higher request rates highlighted](/img/papers/vllm/p5-sharegpt.png)](/img/papers/vllm/p5-sharegpt.png)
>
> **What it says:** on ShareGPT, vLLM sustains "1.7×–2.7×" higher request rates than Orca (Oracle) and "2.7×–8×" higher than Orca (Max), at similar latency. The reason is the batch: for OPT-13B, vLLM runs "2.2× more requests" at once than Orca (Oracle) and "4.3× more requests" than Orca (Max). Against FasterTransformer it reaches "up to 22× higher request rates".
>
> **What it means:**
>
> Each range is the smallest and the largest gain over the three models. Our simulated 13B server takes 1.4 times the request rate of Orca (Oracle) and 2.0 times that of Orca (Max) on ShareGPT. These gains are smaller. The end of this page shows why.
>
> The second half of the paragraph names the cause. More requests fit in memory at once, so each step of the model does more useful work. The cost of reading the weights is shared by more requests. Nothing about the model or its GPU code got faster. FasterTransformer loses by the most because it adds request-level batching to Orca (Max)'s memory waste.

> [!PAPER] · Figure 13 · page 10
> [![Figure 13 of the paper: bar charts of the average number of batched requests. ShareGPT: Orca Max 7.00, Pow2 9.81, Oracle 13.62, vLLM 30.42. Alpaca: 7.00, 43.24, 72.75, 132.44](/img/papers/vllm/p5-figure13.png)](/img/papers/vllm/p5-figure13.png)
>
> **What it says:** "Average number of batched requests" when serving OPT-13B on ShareGPT at 2 requests per second and Alpaca at 30. ShareGPT: 7.00, 9.81, 13.62 and 30.42 for Orca (Max), Orca (Pow2), Orca (Oracle) and vLLM. Alpaca: 7.00, 43.24, 72.75 and 132.44.
>
> **What it means:**
>
> This figure is the mechanism behind Figure 12. Look at Orca (Max): exactly 7.00 on both datasets. That is not a measurement of the data at all. It is 15.7K slots divided by 2,048 slots per request, rounded down. Orca (Max) books the same chunk for a short question and a long chat, so the data cannot change it.
>
> The other bars depend on the data. On ShareGPT, vLLM runs 30 requests at once against 14 for the best possible Orca.

Our simulator rebuilds the bars under a heavier load. The paper sends 2 requests a second (30 for Alpaca). We let all 1,000 arrive at time 0. We count the running requests at each iteration while others wait, so memory is the limit.

We also check the count with a second method. When memory is full, the slots held by the running requests add up to the budget. A request stays in the batch for $$o$$ steps, so a running request is a long request more often than a short one. That gives a closed form:

$$
\text{batch} \approx S \cdot \frac{\sum_i o_i}{\sum_i \sum_{g=1}^{o_i} m_i(g)}
$$

Read it from left to right. $$S$$ is the budget, 15,728 slots. The top sum adds up the answer lengths, so it counts request-steps. The bottom sum adds up $$m_i(g)$$, the slots that request $$i$$ holds after writing $$g$$ tokens, over its whole life.

The fraction is one over the slots of an average running request. For Orca, $$m_i(g)$$ is its buddy chunk at every step; for vLLM, the blocks it holds so far.

A tiny example. Two requests, with answers of 1 and 3 tokens. Each holds 4 slots at every step, and such pairs keep coming. The sums are $$1 + 3 = 4$$ request-steps and $$4 \cdot 1 + 4 \cdot 3 = 16$$ slot-steps, so a running request holds 4 slots on average. With $$S = 40$$, the batch is $$40 \cdot 4 / 16 = 10$$.

```python
def closed_form_batch(system, reqs, block=16, slots=S):
    """Method 2: when memory is full, the slots held by the running requests add up to the budget. A request is
    running for o steps, so a random running request is picked in proportion to o. Fragmentation is ignored."""
    held = 0
    for p, o in reqs:
        if system == 'vLLM':
            held += sum(block * -(-(p + g) // block) for g in range(1, o + 1))   # blocks grow as it writes
        else:
            held += o * (1 << (reserve(system, p, o) - 1).bit_length())         # one chunk for its whole life
    return slots * sum(o for _, o in reqs) / held
```

```text
== 5. Figure 13 rebuilt: requests running at once while the queue is never empty (all arrive at time 0)
ShareGPT: system             simulated closed form tokens/step  tokens/s preemptions
          Orca (Max)              7.00        7.68         6.9       495           0
          Orca (Pow2)             9.30       10.55         9.1       583           0
          Orca (Oracle)          14.91       17.08        14.5       731           0
          vLLM                   37.54       38.02        34.8       952        1443
          vLLM against Orca (Oracle): 2.4x the tokens per step, 1.3x the tokens per second (bigger batches make each step slower)
          vLLM runs 2.5x the requests of Orca (Oracle) and 5.4x those of Orca (Max)
Alpaca: system             simulated closed form tokens/step  tokens/s preemptions
          Orca (Max)              7.00        7.68         6.9       678           0
          Orca (Pow2)            43.98       46.55        36.6     2,211           0
          Orca (Oracle)          75.91       82.34        57.3     2,723           0
          vLLM                  204.01      183.95       103.9     3,296         274
          vLLM against Orca (Oracle): 1.8x the tokens per step, 1.2x the tokens per second (bigger batches make each step slower)
          vLLM runs 2.7x the requests of Orca (Oracle) and 29.1x those of Orca (Max)
paper, Figure 13 (OPT-13B, A100): ShareGPT 7.00, 9.81, 13.62, 30.42; Alpaca 7.00, 43.24, 72.75, 132.44
note: we cap a batch at 256 requests, as vLLM did by default
```

<figure class="fig"><svg viewBox="0 0 720 340" role="img" aria-label="Grouped bars. For each Orca version and vLLM, our simulated batch size stands next to the paper's. They follow the same order, and vLLM runs the most requests at once on both datasets."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Requests in the batch when the queue is never empty</text><line class="l1" x1="440" y1="46" x2="458" y2="46"/><rect class="s1" x="445.5" y="42.5" width="7" height="7" rx="1"/><text class="t-tick" x="464.0" y="50.0" text-anchor="start">our simulation</text><line class="l3" x1="594.8" y1="46" x2="612.8" y2="46"/><rect class="s3" x="600.3" y="42.5" width="7" height="7" rx="1"/><text class="t-tick" x="618.8" y="50.0" text-anchor="start">paper (A100)</text><text class="t-tick t-strong" x="50.0" y="80.0" text-anchor="start">ShareGPT</text><g class="mark"><title>Orca (Max): 7.00</title><rect class="s1" x="58.0" y="238.5" width="26.2" height="31.5" rx="2"/></g><text class="t-tick" x="71.1" y="234.5" text-anchor="middle">7.0</text><g class="mark"><title>Orca (Max): 7.00</title><rect class="s3" x="88.2" y="238.5" width="26.2" height="31.5" rx="2"/></g><text class="t-tick" x="101.4" y="234.5" text-anchor="middle">7.0</text><text class="t-tick" x="86.2" y="286.0" text-anchor="middle">(Max)</text><g class="mark"><title>Orca (Pow2): 9.30</title><rect class="s1" x="130.5" y="228.2" width="26.2" height="41.8" rx="2"/></g><text class="t-tick" x="143.6" y="224.2" text-anchor="middle">9.3</text><g class="mark"><title>Orca (Pow2): 9.81</title><rect class="s3" x="160.8" y="225.9" width="26.2" height="44.1" rx="2"/></g><text class="t-tick" x="173.9" y="221.9" text-anchor="middle">9.8</text><text class="t-tick" x="158.8" y="286.0" text-anchor="middle">(Pow2)</text><g class="mark"><title>Orca (Oracle): 14.91</title><rect class="s1" x="203.0" y="202.9" width="26.2" height="67.1" rx="2"/></g><text class="t-tick" x="216.1" y="198.9" text-anchor="middle">15</text><g class="mark"><title>Orca (Oracle): 13.62</title><rect class="s3" x="233.2" y="208.7" width="26.2" height="61.3" rx="2"/></g><text class="t-tick" x="246.4" y="204.7" text-anchor="middle">14</text><text class="t-tick" x="231.2" y="286.0" text-anchor="middle">(Oracle)</text><g class="mark"><title>vLLM: 37.54</title><rect class="s1" x="275.5" y="101.1" width="26.2" height="168.9" rx="2"/></g><text class="t-tick" x="288.6" y="97.1" text-anchor="middle">38</text><g class="mark"><title>vLLM: 30.42</title><rect class="s3" x="305.8" y="133.1" width="26.2" height="136.9" rx="2"/></g><text class="t-tick" x="318.9" y="129.1" text-anchor="middle">30</text><text class="t-tick" x="303.8" y="286.0" text-anchor="middle">vLLM</text><line class="axis" x1="50" y1="270" x2="340" y2="270"/><text class="t-tick t-strong" x="400.0" y="80.0" text-anchor="start">Alpaca</text><g class="mark"><title>Orca (Max): 7.00</title><rect class="s1" x="408.0" y="264.3" width="26.2" height="5.7" rx="2"/></g><text class="t-tick" x="421.1" y="260.3" text-anchor="middle">7.0</text><g class="mark"><title>Orca (Max): 7.00</title><rect class="s3" x="438.2" y="264.3" width="26.2" height="5.7" rx="2"/></g><text class="t-tick" x="451.4" y="260.3" text-anchor="middle">7.0</text><text class="t-tick" x="436.2" y="286.0" text-anchor="middle">(Max)</text><g class="mark"><title>Orca (Pow2): 43.98</title><rect class="s1" x="480.5" y="234.0" width="26.2" height="36.0" rx="2"/></g><text class="t-tick" x="493.6" y="230.0" text-anchor="middle">44</text><g class="mark"><title>Orca (Pow2): 43.24</title><rect class="s3" x="510.8" y="234.6" width="26.2" height="35.4" rx="2"/></g><text class="t-tick" x="523.9" y="230.6" text-anchor="middle">43</text><text class="t-tick" x="508.8" y="286.0" text-anchor="middle">(Pow2)</text><g class="mark"><title>Orca (Oracle): 75.91</title><rect class="s1" x="553.0" y="207.9" width="26.2" height="62.1" rx="2"/></g><text class="t-tick" x="566.1" y="203.9" text-anchor="middle">76</text><g class="mark"><title>Orca (Oracle): 72.75</title><rect class="s3" x="583.2" y="210.5" width="26.2" height="59.5" rx="2"/></g><text class="t-tick" x="596.4" y="206.5" text-anchor="middle">73</text><text class="t-tick" x="581.2" y="286.0" text-anchor="middle">(Oracle)</text><g class="mark"><title>vLLM: 204.01</title><rect class="s1" x="625.5" y="103.1" width="26.2" height="166.9" rx="2"/></g><text class="t-tick" x="638.6" y="99.1" text-anchor="middle">204</text><g class="mark"><title>vLLM: 132.44</title><rect class="s3" x="655.8" y="161.6" width="26.2" height="108.4" rx="2"/></g><text class="t-tick" x="668.9" y="157.6" text-anchor="middle">132</text><text class="t-tick" x="653.8" y="286.0" text-anchor="middle">vLLM</text><line class="axis" x1="400" y1="270" x2="690" y2="270"/><text class="t-tick" x="20.0" y="330.0" text-anchor="start">Orca labels: (Max), (Pow2), (Oracle). Our batch is capped at 256 requests.</text></svg><figcaption>Requests in the batch, our simulation next to the paper's Figure 13. The Orca bars are close to the paper's on both datasets. Our vLLM bars are higher than the paper's, most of all on Alpaca.</figcaption></figure>

Orca (Max) gives exactly 7.00, as in the paper. The closed form says 7.68, because it allows a part of a request. The budget of 15,728 is not a power of two, so it is split into pieces of 8,192, 4,096 and fewer slots. Only seven chunks of 2,048 fit in them. The other 1,392 slots are free, but too few for an eighth request.

For Orca (Pow2) and Orca (Oracle), the simulation sits 5% to 13% below the closed form: chunks of mixed sizes leave holes. For vLLM on ShareGPT, the two methods agree within 1.3%, because equal blocks leave no holes. On Alpaca, the two differ more, because they average over different steps. The simulation counts only the 248 steps with a queue, when many short requests run. Over all 581 steps its average is 103.92, and then it lies under the closed form, as it should.

Our Orca bars are close to the paper's: 9.30 against 9.81, 14.91 against 13.62, 43.98 against 43.24, 75.91 against 72.75. Memory counts depend only on lengths and budget, so a laptop can get them right. Our vLLM bars are higher, 37.54 against 30.42 and 204 against 132, because a real server has limits that we leave out.

The picture below puts the ShareGPT bars into memory. Each bar is the same 15,728 slots. It is cut into one piece per running request, and the blue part of each piece is what an average running request really holds.

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="Three bars for the same memory. Orca Max cuts it into 7 chunks of 2,048 slots, each mostly empty, with a leftover piece too small to use. Orca Oracle fits about 15 requests. vLLM fits about 37, with almost nothing empty."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">The same 15,728 slots of KV cache, ShareGPT, the queue never empty (our simulation)</text><text class="t-note" x="140.0" y="80.0" text-anchor="end">Orca (Max)</text><rect class="waste" x="150.0" y="60.0" width="70.6" height="30.0" rx="1"/><rect class="s1" x="150.0" y="60.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="221.6" y="60.0" width="70.6" height="30.0" rx="1"/><rect class="s1" x="221.6" y="60.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="293.2" y="60.0" width="70.6" height="30.0" rx="1"/><rect class="s1" x="293.2" y="60.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="364.9" y="60.0" width="70.6" height="30.0" rx="1"/><rect class="s1" x="364.9" y="60.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="436.5" y="60.0" width="70.6" height="30.0" rx="1"/><rect class="s1" x="436.5" y="60.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="508.1" y="60.0" width="70.6" height="30.0" rx="1"/><rect class="s1" x="508.1" y="60.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="579.7" y="60.0" width="70.6" height="30.0" rx="1"/><rect class="s1" x="579.7" y="60.0" width="13.7" height="30.0" rx="1"/><rect class="box-ghost" x="651.3" y="60.0" width="48.7" height="30.0" rx="1"/><text class="t-tick" x="700.0" y="108.0" text-anchor="end">1,392 slots left, too small for a chunk</text><text class="t-tick t-strong" x="150.0" y="108.0" text-anchor="start">7 requests at once</text><text class="t-note" x="140.0" y="146.0" text-anchor="end">Orca (Oracle)</text><rect class="waste" x="150.0" y="126.0" width="35.9" height="30.0" rx="1"/><rect class="s1" x="150.0" y="126.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="186.9" y="126.0" width="35.9" height="30.0" rx="1"/><rect class="s1" x="186.9" y="126.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="223.8" y="126.0" width="35.9" height="30.0" rx="1"/><rect class="s1" x="223.8" y="126.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="260.7" y="126.0" width="35.9" height="30.0" rx="1"/><rect class="s1" x="260.7" y="126.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="297.6" y="126.0" width="35.9" height="30.0" rx="1"/><rect class="s1" x="297.6" y="126.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="334.5" y="126.0" width="35.9" height="30.0" rx="1"/><rect class="s1" x="334.5" y="126.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="371.3" y="126.0" width="35.9" height="30.0" rx="1"/><rect class="s1" x="371.3" y="126.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="408.2" y="126.0" width="35.9" height="30.0" rx="1"/><rect class="s1" x="408.2" y="126.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="445.1" y="126.0" width="35.9" height="30.0" rx="1"/><rect class="s1" x="445.1" y="126.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="482.0" y="126.0" width="35.9" height="30.0" rx="1"/><rect class="s1" x="482.0" y="126.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="518.9" y="126.0" width="35.9" height="30.0" rx="1"/><rect class="s1" x="518.9" y="126.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="555.8" y="126.0" width="35.9" height="30.0" rx="1"/><rect class="s1" x="555.8" y="126.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="592.7" y="126.0" width="35.9" height="30.0" rx="1"/><rect class="s1" x="592.7" y="126.0" width="13.7" height="30.0" rx="1"/><rect class="waste" x="629.6" y="126.0" width="35.9" height="30.0" rx="1"/><rect class="s1" x="629.6" y="126.0" width="13.7" height="30.0" rx="1"/><text class="t-tick t-strong" x="150.0" y="174.0" text-anchor="start">14.91 requests at once</text><text class="t-note" x="140.0" y="212.0" text-anchor="end">vLLM</text><rect class="box-1" x="150.0" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="150.0" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="164.7" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="164.7" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="179.3" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="179.3" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="194.0" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="194.0" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="208.6" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="208.6" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="223.3" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="223.3" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="237.9" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="237.9" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="252.6" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="252.6" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="267.2" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="267.2" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="281.9" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="281.9" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="296.5" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="296.5" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="311.2" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="311.2" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="325.8" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="325.8" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="340.5" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="340.5" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="355.1" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="355.1" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="369.8" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="369.8" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="384.4" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="384.4" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="399.1" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="399.1" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="413.7" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="413.7" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="428.4" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="428.4" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="443.0" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="443.0" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="457.7" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="457.7" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="472.3" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="472.3" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="487.0" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="487.0" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="501.6" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="501.6" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="516.3" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="516.3" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="530.9" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="530.9" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="545.6" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="545.6" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="560.2" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="560.2" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="574.9" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="574.9" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="589.5" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="589.5" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="604.2" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="604.2" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="618.8" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="618.8" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="633.5" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="633.5" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="648.1" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="648.1" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="662.8" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="662.8" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="box-1" x="677.4" y="192.0" width="13.7" height="30.0" rx="1"/><rect class="s1" x="677.4" y="192.0" width="13.7" height="30.0" rx="1"/><text class="t-tick t-strong" x="150.0" y="240.0" text-anchor="start">37.54 requests at once</text><rect class="s1" x="20.0" y="274.0" width="14.0" height="12.0" rx="2"/><text class="t-tick" x="40.0" y="285.0" text-anchor="start">average running request in vLLM (419 slots = 15,728 / 37.54)</text><rect class="waste" x="440.0" y="274.0" width="14.0" height="12.0" rx="2"/><text class="t-tick" x="460.0" y="285.0" text-anchor="start">booked but empty, or holes</text></svg><figcaption>Before vLLM and with vLLM, on the same memory. Orca (Max) cuts it into 7 chunks of 2,048 slots, mostly empty, and 1,392 slots are left over, too small for an eighth chunk. Orca (Oracle) fits about 15 requests, with empty room and holes in each. vLLM fills the memory with about 37 requests.</figcaption></figure>

The blue part is the same size in all three bars: 419 slots, or 15,728 divided by vLLM's 37.54 requests. About 404 of them hold tokens, and the rest are half-filled last blocks and free blocks. The same size is fair, because a running request holds nearly the same number of tokens whatever system serves it. Only the empty part around it changes. Remove the empty part, and the same memory holds 5.4 times as many requests as Orca (Max).

Now the reason our speed gains are smaller. On ShareGPT, vLLM writes 2.4 times as many tokens per step as Orca (Oracle), but only 1.3 times as many per second. On our laptop, a step with 38 requests and their caches takes much longer than a step with 15. On an A100, each step must read 26 GB of weights, a fixed cost that a bigger batch shares. The next box shows what happens when that stops being true.

> [!PAPER] · §6.2 · page 11
> [![The Alpaca results paragraph, with less pronounced, large GPU memory space, short sequences and compute-bound rather than memory-bound highlighted](/img/papers/vllm/p5-alpaca.png)](/img/papers/vllm/p5-alpaca.png)
>
> **What it says:** Alpaca shows the same trend, with one exception. In Fig. 12 (f), vLLM's advantage over Orca (Oracle) and Orca (Pow2) is "less pronounced". The 175B server has "large GPU memory space" for the cache, while Alpaca has "short sequences". So the Orca versions also batch many requests, and the system becomes "compute-bound rather than memory-bound".
>
> **What it means:**
>
> This is the paper being honest about its limits. vLLM's gain comes from fitting more requests into memory. The 175B server has 60.1K slots, and Alpaca requests use only about 80 tokens each. Hundreds of them fit even with waste, so there is little left to gain.
>
> Then the limit moves to arithmetic. Each step must do the work of every request in the batch, and saving memory cannot speed that up. Our laptop shows the same effect at a smaller scale. Our step time grew with our batches, and the speed gain shrank below the memory gain.

> [!DEFINITION] Compute-bound and memory-bound
> A system is **compute-bound** when its arithmetic sets the speed, and **memory-bound** when memory sets it. In this paper, "memory-bound" means the amount of KV cache memory limits how many requests run at once. Freeing memory helps only a memory-bound system.

> [!TIP] Try it yourself
> A memory has 100 slots. Every request has an answer of 4 tokens and holds 5 slots for its whole life. How many run at once? What if a request holds 2, 3, 4 and 5 slots in its four steps?

<details><summary>The answer</summary>

With 5 slots each: 100 × 4 / (4 × 5) = 20 requests. With growing slots, the sum is 2 + 3 + 4 + 5 = 14 slot-steps, so 100 × 4 / 14 = 28.6 requests.

</details>

> [!TAKEAWAYS] Key takeaways
> - **The gain comes from the batch.** For OPT-13B on ShareGPT, vLLM runs 30.42 requests at once, and Orca (Oracle) runs 13.62.
> - **Orca (Max) runs exactly 7.00** on both datasets, because it books 2,048 slots for everybody. Our simulator gives the same 7.00.
> - **A closed form** checks the count: the budget, divided by the slots that an average running request holds.
> - **More requests are not always as much more speed.** On our laptop, 2.4 times the tokens per step became only 1.3 times the tokens per second.
> - **When arithmetic is the limit,** saving memory no longer helps. The paper sees this with the 175B model and short requests.

## Check yourself

<details><summary>Why is the average running request longer than the average request?</summary>

Long answers stay in the batch for more steps. At any moment, you are more likely to meet one of them.

</details>

<details><summary>Why does our simulation give more requests for vLLM than the paper?</summary>

The load differs. We send all requests at once and count only while a queue waits. The paper sends them at a fixed rate, so its batch is not always full. Our simulator also leaves out some limits of a real server.

</details>

<details><summary>Why is the gain small for OPT-175B on Alpaca?</summary>

That server has much memory for the cache, and the requests are short. Even the wasteful systems fit enough requests.

</details>

So far each request had one answer. [Sharing, Measured](vllm-sharing-measured.md) tests what happens when requests share memory.

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

