---
title: "What DeepSeek Sparse Attention Saves, and How Its Indexer Was Trained"
description: "The bill for one token before and after DSA, by hand and with real sizes. DeepSeek's measured costs, the larger cache, and the two training stages."
date: 2026-11-10
tags: [deepseek, sparse-attention, long-context, attention, inference]
series: "DeepSeek, From the Ground Up"
series_part: 14
motif: grid
accent: "#5fb3a1"
---

[The page before](deepseek-5-sparse-attention-and-v3-2.md) showed the mechanism of DeepSeek Sparse Attention (DSA). A small **lightning indexer** scores every earlier token, and the 128 attention heads read only the best $$k = 2{,}048$$. This page counts what that saves: first with our own arithmetic, then with DeepSeek's measured costs. It ends with the training that taught the indexer what to pick.

Three numbers from that page are used here. They are multiply-adds for one (query, key) pair in one layer of DeepSeek-V3.2. The main attention costs $$c_{\text{MQA}} = 139{,}264$$ in the form used for decode. It costs $$c_{\text{MHA}} = 40{,}960$$ in the form used for dense prefill. The indexer costs $$c_{\text{idx}} = 8{,}192$$.

## How much does this save?

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §2.3 · page 5
> [![Section 2.3, Inference Costs: DSA reduces the core attention complexity from O(L squared) to O(Lk); the phrases still has a complexity, estimated from benchmarking the actual service deployed on H800 GPUs at a rental price of 2 USD per GPU, masked MHA mode to and simulate DSA are highlighted](/img/deepseek/papers/p5-v32-costs.png)](/img/deepseek/papers/p5-v32-costs.png)
>
> **What it says:** "DSA reduces the core attention complexity of the main model from $$O(L^2)$$ to $$O(Lk)$$". The lightning indexer "still has a complexity of $$O(L^2)$$", but needs much less computation than MLA. For short prefills, DeepSeek implements "a masked MHA mode to simulate DSA".
>
> **What it means:**
>
> The expensive part, the 128-head attention, now does a fixed 2,048 comparisons per query, so its total grows only in proportion to $$L$$. The cheap part, the indexer, still compares every pair, so it still grows with $$L^2$$. DSA does not remove the quadratic term. It moves it to a component that is much cheaper per pair: 17 times cheaper than the decode form of MLA, and 5 times cheaper than the prefill form.
>
> The last sentence hides a real engineering decision, explained just below. For short prompts, DeepSeek does not run DSA as written. It runs the old dense MHA mode with a mask that gives the same result, because that is faster.

The bill for one new token now has two lines. The first is a small fee for **every** earlier token: the indexer. The second is the full fee, but for only $$k$$ of them: the main attention.

### One new token

$$
C_{\text{full}}(t) = c_{\text{main}} \times t
\qquad
C_{\text{DSA}}(t) = c_{\text{idx}} \times t \;+\; c_{\text{main}} \times \min(t, k)
$$

- $$t$$ is the number of tokens that the query can see: the earlier ones and itself.
- $$c_{\text{main}}$$ is the cost to read one token with the 128 heads: 139,264 multiply-adds (MQA mode).
- $$c_{\text{idx}}$$ is the cost to score one token: 8,192 multiply-adds.
- $$k$$ is the number of tokens kept, and $$\min(t, k)$$ says that a short context has fewer than $$k$$ tokens to keep.
- Both costs are for one layer.

**A tiny example by hand.** Take 48 earlier tokens and keep the best 6.

$$
C_{\text{full}} = 139{,}264 \times 48 = 6{,}684{,}672
$$

$$
C_{\text{DSA}} = 8{,}192 \times 48 + 139{,}264 \times 6 = 393{,}216 + 835{,}584 = 1{,}228{,}800
$$

The ratio is $$6{,}684{,}672 / 1{,}228{,}800 = 5.4$$. DSA does 5.4 times less work, and two thirds of what is left is the 6 full reads.

**The real numbers.** Now $$t = 131{,}072$$ and $$k = 2{,}048$$:

$$
C_{\text{full}} = 139{,}264 \times 131{,}072 = 18{,}253{,}611{,}008
$$

$$
C_{\text{DSA}} = 8{,}192 \times 131{,}072 + 139{,}264 \times 2{,}048 = 1{,}073{,}741{,}824 + 285{,}212{,}672 = 1{,}358{,}954{,}496
$$

The ratio is 13.4. Multiply both by 2 FLOPs per multiply-add and by the 61 layers. That gives 2,226.9 and 165.8 billion FLOPs for one new token. The rest of the model costs about 74 billion.

Two things follow from the formula. First, the indexer is now the larger part. At 128K it does 1,073,741,824 of the 1,358,954,496 multiply-adds, which is 79%. The two parts are equal where $$8{,}192 \times t = 139{,}264 \times 2{,}048$$, at $$t = 34{,}816$$ tokens. Beyond that, most of DSA's arithmetic is scoring.

Second, there is a ceiling. When $$t$$ gets very large, the fixed second term stops counting, and the ratio comes close to $$c_{\text{main}} / c_{\text{idx}} = 139{,}264 / 8{,}192 = 17$$. So by this count, DSA can never make decode attention more than 17 times cheaper. DSA does not remove the growth with $$t$$. It moves it to a part that is 17 times cheaper per pair.

The indexer also runs in FP8, and the main attention in BF16. If an 8-bit operation costs half of a 16-bit one, the indexer is about 34 times cheaper per pair than this decode attention. That factor of two is our assumption, not a number from the paper.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_p5_cost"></div><figcaption>The attention work of DeepSeek-V3 against the context length, from 0 to 128K tokens, with all heights to scale. For one new token at 128K, full attention costs 2,226.9 billion FLOPs. DSA costs 131.0 for the indexer plus 34.8 for the selected tokens, 165.8 in all. The rest of the model costs 74. For a whole prompt of 128K, full attention costs 42,925.3 trillion FLOPs and DSA 13,110.2.</figcaption></figure>

### A whole prompt

In prefill every token of the prompt is a query. So we add the cost of all positions. A prompt of $$L$$ tokens has $$P(L) = L(L+1)/2$$ (query, key) pairs: 10 for 4 tokens and 8,590,000,128 for 131,072. The indexer scores every one of them. For the main attention, each query reads at most $$k$$ tokens, and the pair count becomes:

$$
P_k(L) = \frac{k\,(k+1)}{2} + (L - k) \times k \qquad \text{for } L \ge k
$$

The first term is the first $$k$$ queries, which still read everything before them. The second term is the other $$L - k$$ queries, which read $$k$$ tokens each.

**By hand.** Take $$L = 4$$ and $$k = 2$$. Token 1 reads 1 token, token 2 reads 2, and tokens 3 and 4 read 2 each: 1 + 2 + 2 + 2 = 7. The formula gives $$2 \times 3 / 2 + (4 - 2) \times 2 = 3 + 4 = 7$$. Full attention needed 10.

**The real numbers.** With $$L = 131{,}072$$ and $$k = 2{,}048$$:

$$
P_k = \frac{2{,}048 \times 2{,}049}{2} + 129{,}024 \times 2{,}048 = 2{,}098{,}176 + 264{,}241{,}152 = 266{,}339{,}328
$$

That is 266 million pairs for the main attention, against 8.6 billion: 32 times fewer. The paper writes this as a drop from $$O(L^2)$$ to $$O(Lk)$$. The total attention work of a prompt, over 61 layers and in FLOPs, is then:

$$
F_{\text{full}}(L) = 2 \times 61 \times c_{\text{MHA}} \times P(L)
\qquad
F_{\text{DSA}}(L) = 2 \times 61 \times \big(c_{\text{idx}} \times P(L) + c_{\text{MQA}} \times P_k(L)\big)
$$

Note the two different costs per pair. Dense prefill runs in the cheap MHA mode, $$c_{\text{MHA}} = 40{,}960$$. DSA's selected attention runs in MQA mode, $$c_{\text{MQA}} = 139{,}264$$. For the tiny prompt of 4 tokens and one layer, without the factor $$2 \times 61$$, that is $$40{,}960 \times 10 = 409{,}600$$ against $$8{,}192 \times 10 + 139{,}264 \times 7 = 1{,}056{,}768$$. On a tiny prompt DSA loses. The calculator shows where that turns around:

```text
PREFILL: a whole prompt of L tokens, whole model, attention core only (TFLOP)
       L  dense MHA  dense MQA   DSA idx  DSA main   DSA tot  MHA/DSA  weights
   8,192      167.7      570.2      33.5     249.4     283.0     0.6x    606.2
  16,384      670.7    2,280.5     134.1     534.5     668.6     1.0x  1,212.4
  32,768    2,682.9    9,121.8     536.6   1,104.6   1,641.2     1.6x  2,424.8
  65,536   10,731.4   36,486.8   2,146.3   2,244.8   4,391.1     2.4x  4,849.7
 131,072   42,925.3  145,945.9   8,585.1   4,525.2  13,110.2     3.3x  9,699.3

Per-query break-even, dense MHA-mode vs DSA: t = 8,704 tokens (7,737 if the FP8 indexer counts half)
Per-query switch inside V3.2, masked MHA mode vs sparse: t = 6,963 tokens
Whole-prompt break-even, dense MHA-mode vs DSA: L = 16,315 tokens
```

Look at the 8K row. DSA costs **more** than dense prefill: 283 against 168 trillion FLOPs. Each selected pair costs 3.4 times more in MQA mode than a pair in MHA mode. And the indexer is only $$40{,}960 / 8{,}192 = 5$$ times cheaper per pair than this prefill form, not 17. At short lengths, the saving from skipping tokens is smaller than that penalty. At 128K, DSA's prefill is 3.3 times cheaper than dense MHA mode, by our count.

### Where DSA starts to pay

V3.2 has two ways to get the same answer for a query that sees $$t$$ tokens. The **sparse** way scores every token and reads 2,048 of them in MQA mode. The **masked** way also scores every token, to know the selection. Then it runs the old MHA pass over all tokens, with the others masked out. Set the two costs equal:

$$
(40{,}960 + 8{,}192) \times t = 8{,}192 \times t + 139{,}264 \times 2{,}048
\quad\Longrightarrow\quad
t = \frac{285{,}212{,}672}{40{,}960} = 6{,}963
$$

The indexer term $$8{,}192 \times t$$ is on both sides and drops out. A check with toy costs: let a cheap read cost 5, a full read 17, a score 1, and keep $$k = 2$$. Then $$(5 + 1) \times t = t + 17 \times 2$$ gives $$t = 34 / 5 = 6.8$$.

Below about 6,963 tokens the masked way is cheaper, and above it the sparse way is. This is the "masked MHA mode" of the paper. The paper gives no length for the switch. In DeepSeek's measured curves, shown below, the prefill line of V3.2 bends at about 6,700 tokens.

A second question is about the older model. V3.1-Terminus pays no indexer at all. From which position is a token cheaper on V3.2?

$$
40{,}960 \times t = 8{,}192 \times t + 139{,}264 \times 2{,}048
\quad\Longrightarrow\quad
t = \frac{285{,}212{,}672}{32{,}768} = 8{,}704
$$

The left side is plain dense MHA mode. The right side is the indexer plus 2,048 full reads. With the toy costs, $$5t = t + 34$$ gives $$t = 8.5$$. If an FP8 operation counts half, the indexer term becomes $$4{,}096 \times t$$, and the break-even moves to 7,737.

Both lengths are for one token at position $$t$$. A whole prompt wins later, because its early tokens have already cost more. The two totals $$F_{\text{full}}$$ and $$F_{\text{DSA}}$$ are equal at $$L = 16{,}315$$ tokens. The 16K row of the table shows it: 670.7 against 668.6.

<figure class="fig sketch"><svg viewBox="0 0 600 300" role="img" aria-label="A number line of the position of a token in a prompt. Up to 2,048, which is k, there is nothing to select. By our count the masked full pass is cheaper up to 6,963 tokens and the sparse pass after it. From 8,704 tokens a token costs less than on V3.1-Terminus."><text class="sk-t sk-b" x="14" y="30" font-size="21" text-anchor="start">one token of a prompt: which way is cheaper?</text><text class="sk-t sk-c1 sk-b" x="180.865" y="108" font-size="20" text-anchor="middle">masked full pass</text><text class="sk-t sk-c3 sk-b" x="455.865" y="108" font-size="20" text-anchor="middle">sparse pass</text><path class="sk-l1 sk-thick" d="M28.4 141 C91.8 143.8, 150.8 143.6, 330.5 141 M29.6 141.9 C134.7 144.6, 241.4 144.6, 331.7 141.4"/><path class="sk-l3 sk-thick" d="M332.5 143.5 C380.9 139.7, 432.4 140.5, 579.7 143 M331.6 141.2 C424.3 140.3, 515.6 141.6, 580.3 141.1"/><path class="sk-l3" d="M579.9 142.3 C578.2 142.7, 575.2 144.8, 569.2 148.5 M580.1 142.1 C575.6 144.4, 571.6 147.3, 569.2 149"/><path class="sk-l3" d="M579.4 141.9 C577.3 141.2, 575.7 139.5, 568.1 136 M580.2 141.9 C577.4 140.2, 575.2 138.9, 568.5 135.5"/><path class="sk-l0 sk-thick" d="M31.6 126.5 C30.9 134.5, 32.3 140.3, 29.2 156.3 M31 129 C30.7 135.6, 30.9 141.9, 29.6 156.3"/><path class="sk-l0 sk-thick" d="M119.1 129.7 C116.4 133.6, 117.6 140.6, 119.3 154.6 M117.9 128.2 C119.1 136, 118.9 142.3, 118.8 156"/><path class="sk-l0 sk-thick" d="M330.8 128.6 C331.3 132.6, 332.2 140.9, 333.6 157.2 M331.3 127.4 C331.1 136.4, 330.4 142.6, 332.2 155.8"/><path class="sk-l0 sk-thick" d="M405 127.4 C408.6 131.7, 404.9 141.2, 406 155.4 M407.1 128.8 C406.2 136.8, 407.3 145.2, 408.1 155.5"/><text class="sk-t" x="30" y="186" font-size="20" text-anchor="middle">0</text><text class="sk-t sk-b" x="118.74666666666667" y="186" font-size="20" text-anchor="middle">2,048</text><text class="sk-t sk-b" x="321.73" y="186" font-size="20" text-anchor="middle">6,963</text><text class="sk-t sk-b" x="421.17333333333335" y="186" font-size="20" text-anchor="middle">8,704</text><text class="sk-t sk-cq" x="118.74666666666667" y="212" font-size="19.5" text-anchor="middle">this is k</text><text class="sk-t sk-cq" x="317.73" y="212" font-size="19.5" text-anchor="middle">switch</text><path class="sk-l0" d="M422.1 194.3 C425.2 206.7, 430.9 211.8, 447.3 242.1 M421.5 196 C430.5 210.2, 437.4 223.6, 446.4 239.2"/><path class="sk-l0" d="M447.1 240.6 C445.2 239, 443 236.9, 436.2 233.9 M447.4 239.7 C443.3 237.9, 439.5 236.1, 435.6 233.4"/><path class="sk-l0" d="M446.6 240.2 C446.6 237.3, 446.6 234.2, 446.7 226.5 M447.6 240.2 C447 235.2, 447 230.6, 447.3 227.3"/><text class="sk-t sk-cq" x="447.17333333333335" y="264" font-size="19.5" text-anchor="middle">cheaper than V3.1 from here</text></svg><figcaption>In short: by our count, V3.2 changes from the masked pass to the sparse pass near 6,963 tokens. From 8,704 tokens on, a token costs less than on V3.1-Terminus. Up to 2,048 tokens there is nothing to select.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 680 330" role="img" aria-label="Attention compute for a whole prompt versus prompt length: dense MHA mode, DSA, and the weights"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="280.0" x2="480" y2="280.0"/><text class="t-tick" x="56.0" y="284.0" text-anchor="end">0.0</text><line class="grid" x1="64" y1="224.4" x2="480" y2="224.4"/><text class="t-tick" x="56.0" y="228.4" text-anchor="end">10.0</text><line class="grid" x1="64" y1="168.9" x2="480" y2="168.9"/><text class="t-tick" x="56.0" y="172.9" text-anchor="end">20.0</text><line class="grid" x1="64" y1="113.3" x2="480" y2="113.3"/><text class="t-tick" x="56.0" y="117.3" text-anchor="end">30.0</text><line class="grid" x1="64" y1="57.8" x2="480" y2="57.8"/><text class="t-tick" x="56.0" y="61.8" text-anchor="end">40.0</text><text class="t-tick" x="64.0" y="300.0" text-anchor="middle">8,192</text><text class="t-tick" x="168.0" y="300.0" text-anchor="middle">16,384</text><text class="t-tick" x="272.0" y="300.0" text-anchor="middle">32,768</text><text class="t-tick" x="376.0" y="300.0" text-anchor="middle">65,536</text><text class="t-tick" x="480.0" y="300.0" text-anchor="middle">131,072</text><line class="axis" x1="64" y1="280" x2="480" y2="280"/><polyline class="l1" points="64.0,279.1 168.0,276.3 272.0,265.1 376.0,220.4 480.0,41.5"/><g class="mark"><title>Dense (MHA mode), 8,192: 0.2</title><circle class="s1 ring" cx="64.0" cy="279.1" r="5"/></g><g class="mark"><title>Dense (MHA mode), 16,384: 0.7</title><circle class="s1 ring" cx="168.0" cy="276.3" r="5"/></g><g class="mark"><title>Dense (MHA mode), 32,768: 2.7</title><circle class="s1 ring" cx="272.0" cy="265.1" r="5"/></g><g class="mark"><title>Dense (MHA mode), 65,536: 10.7</title><circle class="s1 ring" cx="376.0" cy="220.4" r="5"/></g><g class="mark"><title>Dense (MHA mode), 131,072: 42.9</title><circle class="s1 ring" cx="480.0" cy="41.5" r="5"/></g><polyline class="l2" points="64.0,278.4 168.0,276.3 272.0,270.9 376.0,255.6 480.0,207.2"/><g class="mark"><title>DSA, 8,192: 0.3</title><circle class="s2 ring" cx="64.0" cy="278.4" r="5"/></g><g class="mark"><title>DSA, 16,384: 0.7</title><circle class="s2 ring" cx="168.0" cy="276.3" r="5"/></g><g class="mark"><title>DSA, 32,768: 1.6</title><circle class="s2 ring" cx="272.0" cy="270.9" r="5"/></g><g class="mark"><title>DSA, 65,536: 4.4</title><circle class="s2 ring" cx="376.0" cy="255.6" r="5"/></g><g class="mark"><title>DSA, 131,072: 13.1</title><circle class="s2 ring" cx="480.0" cy="207.2" r="5"/></g><polyline class="l3" points="64.0,276.6 168.0,273.3 272.0,266.5 376.0,253.1 480.0,226.1"/><g class="mark"><title>Weights (37B active), 8,192: 0.6</title><circle class="s3 ring" cx="64.0" cy="276.6" r="5"/></g><g class="mark"><title>Weights (37B active), 16,384: 1.2</title><circle class="s3 ring" cx="168.0" cy="273.3" r="5"/></g><g class="mark"><title>Weights (37B active), 32,768: 2.4</title><circle class="s3 ring" cx="272.0" cy="266.5" r="5"/></g><g class="mark"><title>Weights (37B active), 65,536: 4.8</title><circle class="s3 ring" cx="376.0" cy="253.1" r="5"/></g><g class="mark"><title>Weights (37B active), 131,072: 9.7</title><circle class="s3 ring" cx="480.0" cy="226.1" r="5"/></g><line class="grid" x1="486.0" y1="41.5" x2="496.0" y2="41.5"/><rect class="s1" x="500.0" y="36.5" width="10" height="10" rx="2"/><text class="t-note" x="516.0" y="45.5" text-anchor="start">Dense (MHA mode): 42.9</text><line class="grid" x1="486.0" y1="207.2" x2="496.0" y2="207.2"/><rect class="s2" x="500.0" y="202.2" width="10" height="10" rx="2"/><text class="t-note" x="516.0" y="211.2" text-anchor="start">DSA: 13.1</text><line class="grid" x1="486.0" y1="226.1" x2="496.0" y2="226.1"/><rect class="s3" x="500.0" y="221.1" width="10" height="10" rx="2"/><text class="t-note" x="516.0" y="230.1" text-anchor="start">Weights (37B active): 9.7</text><text class="t-tick" x="272.0" y="320.0" text-anchor="middle">prompt length (tokens, log scale)</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">PFLOP per prompt</text></svg><figcaption>Attention compute for a whole prompt of DeepSeek-V3 (our calculator). Dense MHA-mode prefill grows with the square of the length. DSA starts more expensive and wins from 16,315 tokens on. At 128K it is 3.3 times cheaper.</figcaption></figure>

> [!WARNING] The reference code is not the fast path
> In the public V3.2-Exp `model.py`, the attention still computes **all** scores and then adds minus infinity to the unselected ones (`index_mask`). That gives the right answer for checking, but no speed. On 17 November 2025 DeepSeek also fixed a mistake in this demo code: the indexer applied RoPE in the wrong layout.
>
> The speed comes from separate kernels. FlashMLA's sparse attention kernels reach up to 640 TFLOPS in prefill and 410 TFLOPS in decode, by DeepSeek's report. DeepGEMM has the kernels for the indexer scores, and there are TileLang versions too. On 10 September 2026 DeepSeek released DeepSelect, a library of top-k kernels for DSA. Its README reports 2 to 20 times the speed of `torch.topk`.

## What it costs: the measured curves

The calculator counts operations. DeepSeek measured money.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · Figure 3 · page 6
> [![Figure 3 of the DeepSeek-V3.2 paper: cost per million tokens against token position from 0K to 128K; in prefilling, V3.1-Terminus rises in a straight line to about 0.67 dollars and V3.2 to about 0.19; in decoding, V3.1-Terminus rises to about 2.15 dollars and V3.2 stays near 0.25](/img/deepseek/papers/p5-v32-figure3.png)](/img/deepseek/papers/p5-v32-figure3.png)
>
> **What it says:** the inference costs of V3.1-Terminus and V3.2 on H800 clusters, per million tokens, by the token's position in the sequence. The text says the costs are "estimated from benchmarking the actual service deployed on H800 GPUs, at a rental price of 2 USD per GPU hour".
>
> **What it means:**
>
> The x-axis is the position of a token, not the length of a request. The y-axis is what it costs to process a million tokens that sit at that position. For V3.1-Terminus, both lines climb straight up. A token at position 128K costs about 12 times more to prefill than one at the start.
>
> It costs about 30 times more to decode. That is the linear growth per token from the first section.
>
> For V3.2, both lines are almost flat after a short start. A token at 128K costs only two to three times more than one near the start. That flatness is DSA: the main attention reads 2,048 entries no matter where the token sits.

The figure has no table of numbers, but it is a vector drawing. The PDF stores each line as exact coordinates. So we do not read the plot by eye. We read the coordinates with `part5_fig3_read.py`. It finds the grid lines for the scale, finds the blue and orange paths, and converts their corner points.

```text
prefill  V3.1-Terminus  corner points (token position, $ per 1M tokens): [(0, 0.0529), (131072, 0.6657)]
prefill  V3.2           corner points (token position, $ per 1M tokens): [(0, 0.0611), (6746, 0.0999), (131072, 0.1871)]
prefill  at 128K: Terminus $0.666, V3.2 $0.187, ratio 3.6x; curves cross near 10,688 tokens
prefill  at 32K:  Terminus $0.206, V3.2 $0.118; at 64K: Terminus $0.359, V3.2 $0.141
decode   V3.1-Terminus  corner points (token position, $ per 1M tokens): [(2, 0.0706), (131070, 2.1543)]
decode   V3.2           corner points (token position, $ per 1M tokens): [(2, 0.0953), (2107, 0.1458), (104046, 0.2275), (131070, 0.2492)]
decode   at 128K: Terminus $2.154, V3.2 $0.249, ratio 8.6x; curves cross near 4,928 tokens
decode   at 32K:  Terminus $0.592, V3.2 $0.170; at 64K: Terminus $1.112, V3.2 $0.197
```

The corner points tell a story. Each curve has only two to four corner points, so it is one to three straight segments. They look like cost estimates fitted with lines, not raw measurements with noise. Three facts stand out.

1. **At 128K, V3.2 is 3.6 times cheaper in prefill and 8.6 times cheaper in decode.** Decode gains more. Our count gives one reason: dense decode pays 139,264 multiply-adds per pair and dense prefill only 40,960, so decode had more to lose.
2. **The decode curve of V3.2 bends at about 2,100 tokens.** That is $$k = 2{,}048$$. Below it, every token is selected anyway, and the cost rises like dense. Above it, the main attention stops growing.
3. **The prefill curve of V3.2 bends at about 6,700 tokens, and the two prefill curves cross near 10,700.** Below the bend, DeepSeek runs the masked MHA mode. Our count put that switch at 6,963 tokens, close to the bend. It put the crossing with Terminus at 7,737 to 8,704 tokens, below the measured 10,700. The real crossing depends on kernels, which our count ignores.

The decode line of V3.2 has a fourth stored point near 104,000 tokens. It lies on the straight line between its neighbours, so it is not a real bend.

For a token at position 128K, our count gives 13.4 times for decode. For prefill it gives $$40{,}960 \times 131{,}072 / 1{,}358{,}954{,}496 = 3.95$$ times. (The 3.3 above was for a whole prompt, not for its last token.) The measured 8.6 and 3.6 are for the whole model, with the experts and all overheads. So the two pairs of numbers do not have to agree.

<figure class="fig"><svg viewBox="0 0 680 320" role="img" aria-label="How many times cheaper V3.2 is than V3.1-Terminus per token, by token position, read from the vector data of the paper Figure 3"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="270.0" x2="530" y2="270.0"/><text class="t-tick" x="56.0" y="274.0" text-anchor="end">0.0x</text><line class="grid" x1="64" y1="222.0" x2="530" y2="222.0"/><text class="t-tick" x="56.0" y="226.0" text-anchor="end">2.0x</text><line class="grid" x1="64" y1="174.0" x2="530" y2="174.0"/><text class="t-tick" x="56.0" y="178.0" text-anchor="end">4.0x</text><line class="grid" x1="64" y1="126.0" x2="530" y2="126.0"/><text class="t-tick" x="56.0" y="130.0" text-anchor="end">6.0x</text><line class="grid" x1="64" y1="78.0" x2="530" y2="78.0"/><text class="t-tick" x="56.0" y="82.0" text-anchor="end">8.0x</text><line class="grid" x1="64" y1="30.0" x2="530" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">10.0x</text><text class="t-tick" x="64.0" y="290.0" text-anchor="middle">8,192</text><text class="t-tick" x="157.2" y="290.0" text-anchor="middle">32,768</text><text class="t-tick" x="281.5" y="290.0" text-anchor="middle">65,536</text><text class="t-tick" x="405.7" y="290.0" text-anchor="middle">98,304</text><text class="t-tick" x="530.0" y="290.0" text-anchor="middle">131,072</text><line class="axis" x1="64" y1="270" x2="530" y2="270"/><polyline class="l1" points="64.0,238.0 95.1,219.5 157.2,186.7 281.5,134.2 405.7,94.1 530.0,62.5"/><g class="mark"><title>Decode, 8,192: 1.3x</title><circle class="s1 ring" cx="64.0" cy="238.0" r="5"/></g><g class="mark"><title>Decode, 16,384: 2.1x</title><circle class="s1 ring" cx="95.1" cy="219.5" r="5"/></g><g class="mark"><title>Decode, 32,768: 3.5x</title><circle class="s1 ring" cx="157.2" cy="186.7" r="5"/></g><g class="mark"><title>Decode, 65,536: 5.7x</title><circle class="s1 ring" cx="281.5" cy="134.2" r="5"/></g><g class="mark"><title>Decode, 98,304: 7.3x</title><circle class="s1 ring" cx="405.7" cy="94.1" r="5"/></g><g class="mark"><title>Decode, 131,072: 8.6x</title><circle class="s1 ring" cx="530.0" cy="62.5" r="5"/></g><polyline class="l2" points="64.0,248.3 95.1,240.9 157.2,228.1 281.5,208.9 405.7,195.1 530.0,184.6"/><g class="mark"><title>Prefill, 8,192: 0.9x</title><circle class="s2 ring" cx="64.0" cy="248.3" r="5"/></g><g class="mark"><title>Prefill, 16,384: 1.2x</title><circle class="s2 ring" cx="95.1" cy="240.9" r="5"/></g><g class="mark"><title>Prefill, 32,768: 1.7x</title><circle class="s2 ring" cx="157.2" cy="228.1" r="5"/></g><g class="mark"><title>Prefill, 65,536: 2.5x</title><circle class="s2 ring" cx="281.5" cy="208.9" r="5"/></g><g class="mark"><title>Prefill, 98,304: 3.1x</title><circle class="s2 ring" cx="405.7" cy="195.1" r="5"/></g><g class="mark"><title>Prefill, 131,072: 3.6x</title><circle class="s2 ring" cx="530.0" cy="184.6" r="5"/></g><line class="grid" x1="536.0" y1="62.5" x2="546.0" y2="62.5"/><rect class="s1" x="550.0" y="57.5" width="10" height="10" rx="2"/><text class="t-note" x="566.0" y="66.5" text-anchor="start">Decode: 8.6x</text><line class="grid" x1="536.0" y1="184.6" x2="546.0" y2="184.6"/><rect class="s2" x="550.0" y="179.6" width="10" height="10" rx="2"/><text class="t-note" x="566.0" y="188.6" text-anchor="start">Prefill: 3.6x</text><text class="t-tick" x="297.0" y="310.0" text-anchor="middle">token position</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">Terminus cost / V3.2 cost</text></svg><figcaption>How many times cheaper a token is on V3.2 than on V3.1-Terminus, by its position, read from the vector data of the paper's Figure 3. Prefill crosses 1x near 10,700 tokens; decode gains much more at long positions.</figcaption></figure>

### What happened to the price

DeepSeek's release note for V3.2-Exp says it plainly: "DeepSeek API prices drop 50%+, effective immediately". DeepSeek also kept V3.1-Terminus on a temporary endpoint until 15 October 2025, so users could compare the two. The archived pricing pages give the exact prices in USD per million tokens:

| | V3.1 (from 5 Sep 2025) | V3.2-Exp (from 29 Sep 2025) | Cut |
|---|---|---|---|
| Input, cache hit | $0.07 | $0.028 | 60% |
| Input, cache miss | $0.56 | $0.28 | 50% |
| Output | $1.68 | $0.42 | 75% |

<figure class="fig"><svg viewBox="0 0 680 216" role="img" aria-label="DeepSeek API prices per million tokens before and after the V3.2-Exp launch on 29 September 2025"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-note" x="190.0" y="29.0" text-anchor="end">Input, cache hit: V3.1</text><g class="mark"><title>Input, cache hit: V3.1: $0.07</title><rect class="box-1" x="200" y="14" width="15.2" height="20" rx="4"/></g><text class="t-val" x="223.2" y="29.0" text-anchor="start">$0.07</text><text class="t-note" x="190.0" y="57.0" text-anchor="end">V3.2-Exp</text><g class="mark"><title>V3.2-Exp: $0.028</title><rect class="box-2" x="200" y="42" width="6.1" height="20" rx="4"/></g><text class="t-val" x="214.1" y="57.0" text-anchor="start">$0.028</text><text class="t-note" x="190.0" y="85.0" text-anchor="end">Input, cache miss: V3.1</text><g class="mark"><title>Input, cache miss: V3.1: $0.56</title><rect class="box-1" x="200" y="70" width="121.3" height="20" rx="4"/></g><text class="t-val" x="329.3" y="85.0" text-anchor="start">$0.56</text><text class="t-note" x="190.0" y="113.0" text-anchor="end">V3.2-Exp</text><g class="mark"><title>V3.2-Exp: $0.28</title><rect class="box-2" x="200" y="98" width="60.7" height="20" rx="4"/></g><text class="t-val" x="268.7" y="113.0" text-anchor="start">$0.28</text><text class="t-note" x="190.0" y="141.0" text-anchor="end">Output: V3.1</text><g class="mark"><title>Output: V3.1: $1.68</title><rect class="box-1" x="200" y="126" width="364.0" height="20" rx="4"/></g><text class="t-val" x="572.0" y="141.0" text-anchor="start">$1.68</text><text class="t-note" x="190.0" y="169.0" text-anchor="end">V3.2-Exp</text><g class="mark"><title>V3.2-Exp: $0.42</title><rect class="box-2" x="200" y="154" width="91.0" height="20" rx="4"/></g><text class="t-val" x="299.0" y="169.0" text-anchor="start">$0.42</text><text class="t-muted" x="16.0" y="204.0" text-anchor="start">USD per 1M tokens, from the archived pricing pages (Sept 2025 vs Oct 2025).</text></svg><figcaption>DeepSeek API prices per million tokens for V3.1 and for V3.2-Exp, from the archived pricing pages before and after the launch on 29 September 2025.</figcaption></figure>

The output price fell the most, and decode is where Figure 3 shows the biggest saving. That fits, but keep the two things apart. A price is a business decision; Figure 3 is DeepSeek's own cost estimate at an assumed rental price.

The price is flat across positions, while the cost saving depends on context length. Short chats save little; long agent sessions and long reasoning chains save a lot.

### DSA saves compute and reads, not storage

It is easy to read "sparse attention" as "smaller cache". For DSA, that is wrong. Every token's MLA latent must stay in memory, because any of them might be selected by a later query. And the indexer adds its own key per token per layer. In the FP8 layout that DeepSeek's kernels use for V3.2, one MLA row is 656 bytes per layer.

```text
KV cache per token (61 layers):
  V3, BF16 latent:            61 x 576 x 2 B = 70,272 B
  V3, FlashMLA FP8 row:       61 x 656 B     = 40,016 B
  V3.2, FP8 row + indexer:    61 x (656 + 132) B = 48,068 B (+20.1%)
  at 128K tokens: V3 FP8 5.24 GB, V3.2 6.30 GB per sequence
```

The middle line is a what-if: V3's latent in the same FP8 layout, with no indexer. DeepSeek's dense FlashMLA kernel did not read FP8. It read 16-bit caches, and the FP8 cache came with the sparse kernels of V3.2.

So there are two fair comparisons. At the same number format, the indexer makes the cache 20% larger: 48,068 bytes against 40,016. Against the 16-bit cache of the dense kernel, 70,272 bytes, the cache of V3.2 is 32% smaller. That saving comes from FP8, not from sparsity.

The indexer key is 128 FP8 bytes plus one 4-byte scale per layer: 132 bytes. Added to the 656-byte FP8 row of MLA, V3.2 stores 48,068 bytes per token. This number is not only ours. The DeepSeek-V4.1-Flash paper's Figure 1 shows a bar for "DeepSeek-V3.2" at exactly 48,068 bytes per token. Our sum from the code matches it to the byte.

<figure class="fig"><svg viewBox="0 0 680 168" role="img" aria-label="KV cache bytes per token: V3 in BF16, V3 in the FP8 layout, V3.2 with the indexer keys"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-note" x="200.0" y="32.0" text-anchor="end">V3, BF16 latent</text><g class="mark"><title>V3, BF16 latent: 70,272 B</title><rect class="box-3" x="210" y="14" width="356.0" height="26" rx="4"/></g><text class="t-val" x="574.0" y="32.0" text-anchor="start">70,272 B</text><text class="t-note" x="200.0" y="72.0" text-anchor="end">V3 latent in FP8</text><g class="mark"><title>V3 latent in FP8: 40,016 B</title><rect class="box-1" x="210" y="54" width="202.7" height="26" rx="4"/></g><text class="t-val" x="420.7" y="72.0" text-anchor="start">40,016 B</text><text class="t-note" x="200.0" y="112.0" text-anchor="end">V3.2, FP8 + indexer key</text><g class="mark"><title>V3.2, FP8 + indexer key: 48,068 B</title><rect class="box-2" x="210" y="94" width="243.5" height="26" rx="4"/></g><text class="t-val" x="461.5" y="112.0" text-anchor="start">48,068 B</text><text class="t-muted" x="16.0" y="156.0" text-anchor="start">61 layers. Indexer key: 128 FP8 bytes + 4-byte scale per layer = +20%.</text></svg><figcaption>Bytes of cache per token. V3's BF16 latent, the same latent in DeepSeek's FP8 serving layout, and V3.2, which adds a 132-byte indexer key per layer. At the same format, DSA makes the cache 20% larger, not smaller.</figcaption></figure>

So what does DSA save? The reads. For one new token and one layer, the same two-line bill holds in bytes:

$$
B_{\text{full}}(t) = 656 \times t
\qquad
B_{\text{DSA}}(t) = 132 \times t + 656 \times \min(t, k)
$$

$$B$$ is the number of bytes read, 656 is one MLA row, and 132 is one indexer key. With the 48 tokens and $$k = 6$$ of the tiny example, full attention reads $$656 \times 48 = 31{,}488$$ bytes. DSA reads $$132 \times 48 + 656 \times 6 = 6{,}336 + 3{,}936 = 10{,}272$$ bytes, 3.1 times less.

At 128K and over 61 layers, our calculator gives 1,055 MB of indexer keys and only 82 MB of selected latents. That is 1,137 MB in all, against 5,245 MB for dense attention in the same FP8 format. Reads fall 4.6 times. Against the 16-bit dense cache, 9,211 MB, they fall 8.1 times.

<figure class="fig sketch"><svg viewBox="0 0 600 350" role="img" aria-label="Before and after, both in the FP8 format. Without the indexer the model stores 40,016 bytes for each token and reads 5,245 MB for one new token at 128K. With DSA it stores 48,068 bytes, 20% more, and reads 1,137 MB, 4.6 times less."><text class="sk-t sk-b" x="250" y="30" font-size="21" text-anchor="middle">no indexer</text><text class="sk-t sk-b" x="470" y="30" font-size="21" text-anchor="middle">with DSA</text><text class="sk-t" x="14" y="84" font-size="20" text-anchor="start">stored for</text><text class="sk-t" x="14" y="110" font-size="20" text-anchor="start">each token</text><path class="sk-f0" d="M184 56L316 56Q328 56 328 68L328 112Q328 124 316 124L184 124Q172 124 172 112L172 68Q172 56 184 56Z"/><path class="sk-l0" d="M181.8 54.6 C212.3 57.2, 236.9 56.9, 314.3 54.6 M183.4 55.8 C229.1 57.4, 276.9 57.4, 315.9 55.2 M316 56 C323.1 54.6, 327.7 59.7, 328.5 69.7 M316.7 56.6 C326.4 55.5, 328.5 59.7, 328.7 70.2 M328 69.9 C328.7 83.4, 329.3 95.4, 327.6 114 M327.3 68.1 C326.9 80.3, 328.2 90.9, 328.4 112.9 M328 112 C326.6 119.7, 323.1 123.9, 314.7 126.2 M329.3 112.6 C326.9 118.7, 321.5 125, 313.7 121.7 M316.2 123.5 C268.8 125.8, 218.1 124.1, 186.2 125.3 M315 125 C284.5 123.4, 251.7 123.8, 185 123.8 M184 124 C177.6 125.8, 174 119.5, 170.3 110.6 M185.5 122.3 C176.5 126.1, 171 121.1, 174.3 113.2 M171.6 113.7 C174.1 95.7, 173.7 84.7, 172.4 69.3 M171.5 110.9 C171.3 95, 171.8 79.7, 172.3 68.6 M172 68 C172.7 61.7, 176.5 54.4, 185.3 54 M172.8 69.6 C173.5 59.3, 176.8 56.8, 185.6 57.7 M184 56 C184 56, 184 56, 184 56 M184 56 C184 56, 184 56, 184 56"/><text class="sk-t sk-b" x="250" y="84" font-size="20" text-anchor="middle">40,016</text><text class="sk-t sk-cq" x="250" y="109.6" font-size="19.5" text-anchor="middle">bytes</text><path class="sk-l0" d="M334.9 91.9 C343.8 88.8, 356.5 89.7, 385.6 91.3 M333.8 89 C353.8 89.1, 372.2 90.7, 386.4 88.9"/><path class="sk-l0" d="M385.9 90.3 C384.2 90.7, 381.2 92.8, 375.2 96.5 M386.1 90.1 C381.6 92.4, 377.6 95.3, 375.2 97"/><path class="sk-l0" d="M385.4 89.9 C383.3 89.2, 381.7 87.5, 374.1 84 M386.2 89.9 C383.4 88.2, 381.2 86.9, 374.5 83.5"/><path class="sk-fbad" d="M404 56L536 56Q548 56 548 68L548 112Q548 124 536 124L404 124Q392 124 392 112L392 68Q392 56 404 56Z"/><path class="sk-lbad" d="M405.6 54.5 C430.9 56.5, 458.8 56.7, 535.2 56.3 M405 57 C435.9 55.7, 467.1 55.4, 535.6 56.3 M536 56 C545.1 57, 548.8 60.1, 550 70 M537.7 55.7 C542 57.3, 546.6 58.7, 550.5 67.1 M549.2 67.8 C548.2 79.1, 547.3 89.6, 549.9 113.9 M549 68.8 C548.4 80.4, 548.2 92.9, 547.3 111.2 M548 112 C545.9 122, 545.7 123.8, 535.2 124.9 M548.7 113 C546.3 120.1, 545.1 126.4, 537.4 124 M534.4 122.6 C499.6 127.4, 468.8 126.6, 406.2 122.8 M536.9 125 C484.9 125.1, 435.2 124.1, 403.3 124.3 M404 124 C395.4 122.5, 393.9 121.7, 390 112.9 M405.7 122.6 C398.2 122.9, 389.7 120.3, 389.8 113.8 M391.9 114 C391 95.1, 391 79.2, 394 66.9 M392.2 111.2 C391.6 103.5, 391.7 93.3, 392.8 67.7 M392 68 C390 59.5, 396.2 57.2, 403.5 57.2 M390.1 66.8 C392.9 59.6, 395.1 57.3, 404.3 53.7 M404 56 C404 56, 404 56, 404 56 M404 56 C404 56, 404 56, 404 56"/><text class="sk-t sk-b" x="470" y="84" font-size="20" text-anchor="middle">48,068</text><text class="sk-t sk-cq" x="470" y="109.6" font-size="19.5" text-anchor="middle">bytes</text><text class="sk-t sk-cbad sk-b" x="470" y="150" font-size="20" text-anchor="middle">20% more</text><text class="sk-t" x="14" y="204" font-size="20" text-anchor="start">read for one</text><text class="sk-t" x="14" y="230" font-size="20" text-anchor="start">new token</text><text class="sk-t" x="14" y="256" font-size="20" text-anchor="start">at 128K</text><path class="sk-f0" d="M184 190L316 190Q328 190 328 202L328 246Q328 258 316 258L184 258Q172 258 172 246L172 202Q172 190 184 190Z"/><path class="sk-l0" d="M184.3 191.7 C208.4 190.9, 236 192.4, 316.5 188.6 M183.1 190.2 C218.1 190.5, 251.7 189.6, 316 190 M316 190 C323.4 190.5, 329.1 193.1, 326 200.8 M316.8 189.4 C323.5 188, 330 193.8, 325.9 200.3 M329.5 202.4 C326.2 217.5, 326 235.4, 328.3 247.9 M327.8 203 C328.5 212.2, 328.5 222.5, 328.2 246.4 M328 246 C327.9 254.4, 325.2 260, 315.3 256.4 M328.6 244.9 C328.6 255.7, 322.3 259.4, 314.5 257.3 M317.2 257.5 C280.1 259, 243.3 257.3, 186.2 257.3 M316.3 258.9 C286.9 257.8, 258.4 258.2, 184.6 258.4 M184 258 C175.9 258.9, 173.9 254.1, 173.2 246.4 M182.5 256.6 C173.6 256.1, 170.6 254.1, 171.2 245.5 M170.9 244.8 C173.3 229, 170.1 214, 169.9 201.4 M172.9 245.9 C171 233, 172.2 217.5, 172.4 202.5 M172 202 C170.4 194.1, 177.3 191.9, 185.3 188.7 M170.6 200 C172.8 192.4, 178.5 188.9, 182.7 190.4 M184 190 C184 190, 184 190, 184 190 M184 190 C184 190, 184 190, 184 190"/><text class="sk-t sk-b" x="250" y="218" font-size="20" text-anchor="middle">5,245</text><text class="sk-t sk-cq" x="250" y="243.6" font-size="19.5" text-anchor="middle">MB</text><path class="sk-l0" d="M333.1 224.6 C344.2 222.6, 355.6 225.2, 387.9 225.2 M333.5 223.4 C348.1 224.9, 361.9 223.4, 386.5 223.8"/><path class="sk-l0" d="M385.2 223.8 C384.3 224.7, 380.8 227.4, 374.4 230.5 M386 224.3 C382.3 226.1, 379.4 228.1, 375.2 230.5"/><path class="sk-l0" d="M386.3 223.4 C383.5 223.1, 381.4 220.5, 374.9 218 M386.1 224 C382.6 222, 378.6 219.6, 374.6 217"/><path class="sk-f3" d="M404 190L536 190Q548 190 548 202L548 246Q548 258 536 258L404 258Q392 258 392 246L392 202Q392 190 404 190Z"/><path class="sk-l3 sk-hatch" d="M394.7 193.4 C394.7 193.4, 394.7 193.4, 394.7 193.4 M394.7 193.4 C394.7 193.4, 394.7 193.4, 394.7 193.4 M394.5 206.7 C399 202.8, 402.6 200.8, 406 193.1 M395.2 206.7 C397 204.5, 400.1 200.3, 407.6 193.3 M395.4 219.9 C402 215.9, 404.8 208, 419.4 192.6 M394.8 220.7 C402.9 210.1, 413.1 200, 418.2 193.1 M395.1 236.5 C407.1 219.1, 421 204.2, 430.4 192.6 M395.4 235.1 C407 222.2, 418.1 207.4, 431.3 192.6 M396.1 249.7 C406.8 237.3, 415.1 221.9, 440.9 190.9 M395.2 247.1 C405.9 235.9, 418.8 222.4, 442.7 192.1 M399.9 257.4 C415.2 239.5, 433.4 219.9, 456.2 194.7 M401.2 255.6 C415.7 238.4, 430.2 221.8, 454.3 192.3 M412.3 257.1 C421.9 244.8, 436.9 229, 465.7 191.7 M412.9 255 C429.4 237, 444 218.4, 465.4 192.4 M424.7 253 C436.4 240.8, 447.2 225.7, 479.3 192 M424.1 255.3 C440.3 237.9, 455.5 219.2, 478.2 193.2 M436 253.1 C449 242.5, 458.5 228.9, 491.7 194.2 M436 254.1 C452.9 236, 469.1 217.6, 489.9 192.4 M449 257.1 C464.7 237.3, 479.1 220.3, 501.5 192.6 M448.5 255.1 C467 234.6, 486.1 211.2, 502.6 193.9 M458.4 253.8 C474.1 235.7, 492.7 216.7, 513.8 191.8 M460.8 256 C474.3 241.1, 487.6 225.4, 514.1 192.8 M472.2 254 C487.9 237.2, 505.3 215.8, 526.3 194.7 M473 254.4 C483.9 239.5, 496.7 226.4, 527.5 192.5 M482.7 257.1 C505.9 232.1, 523.5 208.1, 539.9 191.5 M484 255.4 C498.3 237.5, 514.4 220.5, 538 193.8 M495.3 253.1 C509.9 241.7, 522.7 225.6, 543.4 197.6 M496.6 254.5 C509.4 241.4, 523.1 224.9, 544.3 198.9 M509.9 254.8 C520.6 237.3, 538.4 220.8, 545.2 213 M508.9 256 C519 241.4, 531 228.5, 545.4 212 M519 255.3 C525.8 246.9, 530.6 241.2, 547.4 223.6 M518.7 256.5 C528.8 245.7, 536.2 234.8, 545.3 225 M531.4 257.1 C533.2 253.4, 539.9 246.5, 544.7 241.7 M530.8 256.4 C533.6 251.2, 537 249.6, 545.7 239.6 M543.9 255.3 C544 254.5, 544.3 254.6, 545.5 252.7 M543.5 255.2 C544.5 254.6, 545.1 253.8, 545.6 253.1"/><path class="sk-l3" d="M402.4 190.4 C428.8 190.7, 455.1 189.4, 534.4 188.5 M405.1 190.5 C451.3 191, 499.2 191.3, 536.1 190.9 M536 190 C543.7 187.9, 546.1 192.5, 547.9 202.3 M537 188.3 C545.5 191.6, 546.4 193.9, 548.1 201.5 M546.6 200.9 C549.3 213.1, 548.2 219.4, 549 247.8 M548.4 201.7 C547.8 218.9, 548.7 237.7, 548 245.9 M548 246 C549.1 255.1, 543 257.7, 535.9 257 M547.9 247.6 C550.4 253.7, 543 259.8, 535.4 258.9 M533.9 257.4 C511.3 258.2, 484.2 256.5, 406.1 259.8 M535.4 258.9 C485.2 258.2, 434.5 258.5, 404.2 259.1 M404 258 C394.2 258, 393.7 254.7, 391.7 243.9 M403.9 257 C395.7 257.3, 390.2 253.1, 393.2 243.8 M390.3 246.3 C392.5 232.7, 390.9 213.7, 391.8 203.9 M392 246.8 C391.9 234.8, 391.5 221.3, 392.4 202.5 M392 202 C392.5 192.5, 398 191.1, 405.3 189.4 M392.7 200.9 C392.1 191.6, 395.1 192, 404.9 189.2 M404 190 C404 190, 404 190, 404 190 M404 190 C404 190, 404 190, 404 190"/><text class="sk-t sk-b" x="470" y="218" font-size="20" text-anchor="middle">1,137</text><text class="sk-t sk-cq" x="470" y="243.6" font-size="19.5" text-anchor="middle">MB</text><text class="sk-t sk-c3 sk-b" x="470" y="284" font-size="20" text-anchor="middle">4.6 times less</text><text class="sk-t sk-b" x="300" y="332" font-size="21" text-anchor="middle">Same FP8 format: less reading, more storage.</text></svg><figcaption>In short: at the same FP8 format, DSA stores 20% more for each token, 48,068 bytes against 40,016. But a new token at 128K reads 1,137 MB, not 5,245 MB.</figcaption></figure>

But 93% of what DSA still reads is the indexer's key cache, and that part still grows with the context. Decode with DSA is still linear in $$L$$; the slope is about 5 times smaller, because $$656 / 132 = 5.0$$.

> [!WARNING] More context does not fit in the same memory
> Sparse attention by itself does not let a GPU hold more conversations, or longer ones. The capacity limit of [LLM Inference, Part 2](llm-inference-2-kv-cache.md) is unchanged or slightly worse. What gets better is how fast each step runs once the caches are there. The indexer keys take extra room. What makes V3.2's cache smaller than the old 16-bit one is the FP8 format.

That remaining linear term, the full-length indexer pass, is exactly what DeepSeek attacked next. V4's compressed sparse attention shrinks the cache itself, and V4.1 goes further. [The page on V4 and V4.1](deepseek-6-v4-and-v4-1.md) follows that path.

## Teaching the indexer: two stages of continued training

A new indexer starts with random weights. It must learn which tokens the model's own attention cares about. DeepSeek teaches it by imitation, in two stages, starting from the V3.1-Terminus checkpoint with its 128K context.

<figure class="fig"><svg viewBox="0 0 700 222" role="img" aria-label="The training path of DSA: V3.1-Terminus, a dense warm-up of the indexer, sparse training of the whole model, then post-training"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">From V3.1-Terminus to V3.2: continued training with sparse attention</text><rect class="box" x="20.0" y="50.0" width="130.0" height="104.0" rx="10"/><text class="t-note" x="85.0" y="74.0" text-anchor="middle">V3.1-Terminus</text><text class="t-tick" x="85.0" y="98.0" text-anchor="middle">dense MLA</text><text class="t-tick" x="85.0" y="116.0" text-anchor="middle">128K context</text><rect class="box-2" x="190.0" y="50.0" width="160.0" height="104.0" rx="10"/><text class="t-note" x="270.0" y="74.0" text-anchor="middle">1. Dense warm-up</text><text class="t-tick" x="270.0" y="98.0" text-anchor="middle">train ONLY the indexer</text><text class="t-tick" x="270.0" y="116.0" text-anchor="middle">KL to the main attention</text><text class="t-tick" x="270.0" y="134.0" text-anchor="middle">1,000 steps, 2.1B tokens</text><rect class="box-1" x="370.0" y="50.0" width="160.0" height="104.0" rx="10"/><text class="t-note" x="450.0" y="74.0" text-anchor="middle">2. Sparse training</text><text class="t-tick" x="450.0" y="98.0" text-anchor="middle">train everything, top-2,048</text><text class="t-tick" x="450.0" y="116.0" text-anchor="middle">indexer: KL on chosen set</text><text class="t-tick" x="450.0" y="134.0" text-anchor="middle">15,000 steps, 943.7B tokens</text><rect class="box-3" x="550.0" y="50.0" width="130.0" height="104.0" rx="10"/><text class="t-note" x="615.0" y="74.0" text-anchor="middle">3. Post-training</text><text class="t-tick" x="615.0" y="98.0" text-anchor="middle">distillation + RL</text><text class="t-tick" x="615.0" y="116.0" text-anchor="middle">with DSA on</text><line class="edge" x1="152.0" y1="102.0" x2="188.0" y2="102.0" marker-end="url(#ah)"/><line class="edge" x1="352.0" y1="102.0" x2="368.0" y2="102.0" marker-end="url(#ah)"/><line class="edge" x1="532.0" y1="102.0" x2="548.0" y2="102.0" marker-end="url(#ah)"/><text class="t-muted" x="20.0" y="186.0" text-anchor="start">Tokens per stage, to scale:</text><rect class="s2" x="200" y="174" width="2.0" height="16" rx="2"/><rect class="s1" x="203.0" y="174" width="459.0" height="16" rx="2"/><text class="t-tick" x="200.0" y="210.0" text-anchor="start">warm-up 0.2%</text><text class="t-tick" x="660.0" y="210.0" text-anchor="end">sparse stage 99.8%</text></svg><figcaption>The path from V3.1-Terminus to V3.2. A short dense warm-up trains only the indexer. A long sparse stage trains everything with top-2,048 selection switched on. Post-training then runs with DSA as well. The bar shows the tokens of the two stages to scale.</figcaption></figure>

### Stage 1: dense warm-up

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §2.1.1 · page 4
> [![The dense warm-up stage: freeze all model parameters except for the lightning indexer, sum the main attention over heads, L1-normalise it, train the indexer with a KL loss (Equation 3), 1000 steps of 16 sequences of 128K tokens; freeze all model parameters except for the lightning and resulting in a total of 2.1B tokens are highlighted](/img/deepseek/papers/p5-v32-warmup.png)](/img/deepseek/papers/p5-v32-warmup.png)
>
> **What it says:** keep dense attention and "freeze all model parameters except for the lightning indexer". Sum the main attention scores over all heads and L1-normalise them into a target $$p_{t,:}$$. Train the indexer with the loss $$\mathcal{L}^I = \sum_t D_{\mathrm{KL}}(p_{t,:} \,\|\, \mathrm{Softmax}(I_{t,:}))$$. It runs for 1,000 steps of 16 sequences of 128K tokens, "resulting in a total of 2.1B tokens".
>
> **What it means:**
>
> The model is the teacher and the indexer is the student. For each query, the teacher shows where its 128 heads put their attention, added up into one distribution over earlier tokens. The student must predict that distribution from its own cheap scores. Nothing else in the model moves, so the teacher stays the same while the student learns.
>
> The check of the arithmetic: 1,000 steps times 16 sequences times 131,072 tokens is 2.1 billion tokens. That is tiny for a model of this size: V3's original pre-training used 14.8 trillion tokens. It works because the student is small and the target is clear.

The loss needs a way to say how far one distribution is from another.

> [!DEFINITION] KL divergence
> A number that says how badly a distribution $$q$$ stands in for a distribution $$p$$. It is 0 when the two are equal and grows as they move apart: $$D_{\mathrm{KL}}(p \,\|\, q) = \sum_s p_s \ln (p_s / q_s)$$.

The loss of the indexer, in full:

$$
\mathcal{L}^I = \sum_t D_{\mathrm{KL}}\big(p_{t,:} \,\big\|\, \mathrm{Softmax}(I_{t,:})\big)
\qquad
D_{\mathrm{KL}}(p \,\|\, q) = \sum_s p_s \ln \frac{p_s}{q_s}
$$

- $$\mathcal{L}^I$$ is the loss of the indexer, added up over all query tokens $$t$$.
- $$p_{t,:}$$ is the target: the main attention weights of token $$t$$, summed over the 128 heads and divided by their total, so they add up to 1.
- $$I_{t,:}$$ is the list of index scores of token $$t$$, and the softmax turns it into a distribution.
- $$p_s$$ and $$q_s$$ are the shares that the two distributions give to earlier token $$s$$, and $$\ln$$ is the natural logarithm.

**A tiny example.** Say the target over three tokens is $$p = (0.7, 0.2, 0.1)$$ and the indexer's softmax gives $$q = (0.5, 0.3, 0.2)$$. Then:

$$
D_{\mathrm{KL}}(p \,\|\, q) = 0.7 \ln\tfrac{0.7}{0.5} + 0.2 \ln\tfrac{0.2}{0.3} + 0.1 \ln\tfrac{0.1}{0.2} = 0.2355 - 0.0811 - 0.0693 = 0.0851
$$

The first term dominates: the token the teacher cares about most is under-scored. For this loss, the gradient on the score of token $$s$$ is $$q_s - p_s$$. For the first token that is $$0.5 - 0.7 = -0.2$$. Training moves against the gradient, so that score goes up. Note the direction of the KL. With $$p$$ first, missing a token the teacher needs costs a lot, while giving a little score to an unneeded token costs little. For a selector that keeps 2,048 tokens, that is the right bias.

Why does the indexer need its own loss at all? Because top-k is a hard cut. Change a score a little, and the same 2,048 tokens are picked. The output does not change, so no gradient comes back through the selection. The KL loss gives the indexer a direct signal instead.

**The real numbers.** The warm-up runs 1,000 steps of 16 sequences of 131,072 tokens: $$1{,}000 \times 16 \times 131{,}072$$ is 2.1 billion tokens. The learning rate is $$10^{-3}$$.

### Stage 2: sparse training

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §2.1.1 · page 4
> [![The sparse training stage, Equation 4 with the KL taken only over the selected set S_t; we detach the indexer input from the computational graph, select 2048 key-value tokens for each query token, and resulting in a total of 943.7B tokens are highlighted](/img/deepseek/papers/p5-v32-sparse-train.png)](/img/deepseek/papers/p5-v32-sparse-train.png)
>
> **What it says:** switch on token selection and train all parameters. The indexer loss now uses only the selected set $$S_t$$. "We detach the indexer input from the computational graph": the indexer learns only from its KL loss, and the main model only from the language-modelling loss. The run uses a learning rate of $$7.3 \times 10^{-6}$$, "2048 key-value tokens for each query token", and 15,000 steps of 480 sequences of 128K tokens, "a total of 943.7B tokens".
>
> **What it means:**
>
> Now the main model must learn to live with seeing only 2,048 tokens per query. This is NSA's lesson about native training, applied as a long continued run instead of from scratch. 943.7 billion tokens is a serious amount: about 6% of V3's original 14.8 trillion pre-training tokens.
>
> The "detach" matters. Without it, the main model could bend its hidden states to make the indexer's job easier. Or the indexer's loss could pull on the main model's weights. Keeping the two signals apart makes each one do one job. The very low learning rate tells the same story: $$7.3 \times 10^{-6}$$ is the rate V3 used at the very end of its pre-training. The model should adjust gently, not relearn.

The indexer's loss changes in one way. It now compares the two distributions only on the selected set $$S_t$$, the 2,048 tokens that the indexer picked for token $$t$$:

$$
\mathcal{L}^I = \sum_t D_{\mathrm{KL}}\big(p_{t,S_t} \,\big\|\, \mathrm{Softmax}(I_{t,S_t})\big)
$$

**By hand.** Take the example above and let the selection keep the first two tokens. We read $$p_{t,S_t}$$ as the target on those tokens, scaled to add up to 1; the paper does not spell this out. Then $$p = (0.7, 0.2) / 0.9 = (0.778, 0.222)$$ and $$q = (0.5, 0.3) / 0.8 = (0.625, 0.375)$$. The loss is $$0.778 \ln\tfrac{0.778}{0.625} + 0.222 \ln\tfrac{0.222}{0.375} = 0.170 - 0.116 = 0.054$$.

In this stage a token outside $$S_t$$ gets no signal from that query. That is one reason for the dense warm-up: the indexer must already pick well before the cut is switched on.

**The real numbers.** 15,000 steps times 480 sequences is 7.2 million sequences. Times 131,072 tokens, that is 943.7 billion tokens. The warm-up is 0.2% of the total, as the bar in the figure shows. The data in both stages is "totally aligned" with V3.1-Terminus's 128K long-context extension data. So the only new thing the model sees is the sparsity.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §2.2 · page 5
> [![Section 2.2, Parity Evaluation, with we do not observe substantial performance degradation highlighted](/img/deepseek/papers/p5-v32-parity.png)](/img/deepseek/papers/p5-v32-parity.png)
>
> **What it says:** V3.2-Exp was compared with V3.1-Terminus on a suite of benchmarks in September 2025, and "we do not observe substantial performance degradation compared with DeepSeek-V3.1-Terminus, on both short- and long-context tasks."
>
> **What it means:**
>
> This is the bar DeepSeek set: same quality, lower cost. It is a claim of no large loss, not of better quality, and not of zero loss on every benchmark. The same section adds outside checks. On the AA-LCR long-context benchmark, V3.2-Exp scored four points higher in reasoning mode.

**That is the main idea.** A cheap scorer looks at every earlier token, and the expensive attention reads only the best 2,048. The work and the reads fall, and the storage does not. The scorer learns by imitation, and then the whole model learns to live with it.

> [!TAKEAWAYS]
> - One new token costs $$c_{\text{idx}} \times t + c_{\text{main}} \times \min(t, k)$$ per layer. At 128K that is 13.4 times less arithmetic than full attention, and the ceiling is 17.
> - Above 34,816 tokens, most of DSA's arithmetic is the indexer. At 128K it is 79%.
> - The main attention drops from $$O(L^2)$$ to $$O(Lk)$$: 266 million pairs, not 8.6 billion, for a 128K prompt. The indexer stays $$O(L^2)$$.
> - By our count, a token at position 8,704 or later costs less than with dense attention, and a whole prompt wins from 16,315 tokens. Short prompts run a masked dense mode.
> - DeepSeek's measured cost at position 128K fell 3.6x in prefill and 8.6x in decode. The measured prefill curves cross near 10,700 tokens.
> - API prices fell 50% for input and 75% for output on 29 September 2025.
> - At the same FP8 format, DSA makes the KV cache 20% larger (48,068 bytes per token). It saves compute and reads, not storage.
> - The fast path is in separate kernels: FlashMLA, DeepGEMM and, since September 2026, DeepSelect.
> - Training starts from V3.1-Terminus. A dense warm-up trains the indexer alone with a KL loss (2.1B tokens). Sparse training then trains the whole model (943.7B tokens).

**Next:** [NSA, the parent of DSA](deepseek-nsa-the-parent-of-sparse-attention.md#native-sparse-attention-the-parent-of-dsa). The research design that came first, our own small test of an indexer, and the December 2025 models.

## References

1. DeepSeek-AI. [*DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*](https://arxiv.org/abs/2512.02556). 2025.
2. DeepSeek-AI. [*DeepSeek-V3.2-Exp technical report (PDF)*](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf). 2025.
3. DeepSeek-AI. [*DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*](https://arxiv.org/abs/2609.19969), Figure 1(b). 2026.
4. Hugging Face: [DeepSeek-V3.2-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp), with the note of 17 November 2025 on the demo code.
5. Kernels: [FlashMLA](https://github.com/deepseek-ai/FlashMLA), [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [TileLang DSA examples](https://github.com/tile-ai/tilelang/tree/main/examples/deepseek_v32), [DeepSelect](https://github.com/deepseek-ai/DeepSelect).
6. DeepSeek API: [V3.2-Exp release, 29 Sep 2025](https://api-docs.deepseek.com/news/news250929). Pricing captures: [6 Sep 2025](https://web.archive.org/web/20250906202357/https://api-docs.deepseek.com/quick_start/pricing), [4 Oct 2025](https://web.archive.org/web/20251004112357/https://api-docs.deepseek.com/quick_start/pricing).
7. Our code, in `code/deepseek/`: `part5_cost.py` (the calculator), `part5_fig3_read.py` (Figure 3 from the PDF's vectors).

