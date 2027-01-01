---
title: "Top-k Selection: How DSA Picks 2,048 Tokens, and What That Saves"
description: "How DSA turns scores into a short list, what a skipped token costs, and the bill for one token and one prompt, by hand and with real sizes."
date: 2026-11-10
tags: [deepseek, sparse-attention, long-context, attention, inference]
series: "DeepSeek, From the Ground Up"
series_part: 17
motif: grid
accent: "#5fb3a1"
---

[The page before](deepseek-5-sparse-attention-and-v3-2.md) showed why long contexts cost so much, and the first half of DeepSeek Sparse Attention (DSA). A small **lightning indexer** gives every earlier token a score. This page adds the second half: the 128 attention heads read only the best $$k = 2{,}048$$ tokens. Then it counts what that saves, with our own arithmetic.

Three numbers from that page are used here. They are multiply-adds for one (query, key) pair in one layer of DeepSeek-V3.2. The main attention costs $$c_{\text{MQA}} = 139{,}264$$ in the form used for decode. It costs $$c_{\text{MHA}} = 40{,}960$$ in the form used for dense prefill. The indexer costs $$c_{\text{idx}} = 8{,}192$$.

## Part 2: top-k selection, shared by all heads

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §2.1 · page 3
> [![The fine-grained token selection paragraph, with retrieves only the key-value entries and corresponding to the top-k index scores highlighted](/img/deepseek/papers/p5-v32-topk.png)](/img/deepseek/papers/p5-v32-topk.png)
>
> **What it says:** the "fine-grained token selection mechanism retrieves only the key-value entries $$\{c_s\}$$ corresponding to the top-k index scores." The attention output is then computed between the query token and these selected entries only.
>
> **What it means:**
>
> "Fine-grained" is the contrast with NSA, the earlier research design. NSA picked blocks of 64 neighbours. DSA picks single tokens, anywhere in the past. If the 2,048 most useful tokens are scattered across 100,000, DSA can take exactly those 2,048 and nothing else.
>
> The entries $$c_s$$ are MLA's cached latents, the 576-number records. DSA does not change what is stored for the main attention. It only changes which stored entries get read.

> [!DEFINITION] Top-k selection
> Keep the $$k$$ items with the largest scores and drop the rest. In V3.2, $$k = 2{,}048$$ earlier tokens for each query token (`index_topk` in the configuration file).

With the selection in place, the attention of query token $$t$$ becomes:

$$
u_t = \mathrm{Attn}\big(h_t,\ \{\, c_s \mid I_{t,s} \in \text{Top-}k(I_{t,:}) \,\}\big)
$$

Here $$u_t$$ is the attention output for token $$t$$ and $$h_t$$ is its hidden state. $$I_{t,:}$$ is the list of the scores of all earlier tokens, and $$\text{Top-}k$$ picks its $$k$$ largest. The braces hold the cached entries $$c_s$$ of exactly those tokens. $$\mathrm{Attn}$$ is the normal MLA attention, run over that short list only. This is Equation 2 of the paper, and it is a definition: it says what is read. The code picks positions, not values, so two equal scores at the border still give exactly $$k$$ tokens.

**By hand.** In [the example of the page before](deepseek-5-sparse-attention-and-v3-2.md#part-1-the-lightning-indexer), three earlier tokens A, B and C get the scores $$I = (6, 2, 3)$$. With $$k = 2$$, the two largest are 6 and 3, so the set is $$\{c_A, c_C\}$$. The softmax of the main attention now runs over two entries, not three.

The index scores have now done their job. They only choose; they are not the attention weights. The main attention computes its own scores for the chosen tokens and takes a softmax over them alone. For one head this is the standard attention of [Vaswani et al. (2017)](https://arxiv.org/abs/1706.03762), with a shorter sum:

$$
a_s = \frac{e^{z_s}}{\sum_{r \in S_t} e^{z_r}}
\qquad
u = \sum_{s \in S_t} a_s\, v_s
$$

$$S_t$$ is the set of chosen tokens, and $$r$$ runs over it. $$z_s$$ is the main attention's own score for token $$s$$, $$a_s$$ is its weight, and $$v_s$$ is its value.

In MLA the score has two parts, one for content and one for position:

$$
z_s = \frac{\big(W^{UK\top} q^{C}\big) \cdot c_s \;+\; q^{R} \cdot k^{R}_s}{\sqrt{192}}
$$

$$q^{C}$$ is the head's content query of 128 numbers, and $$W^{UK\top}$$ moves it into the space of the latent $$c_s$$. $$q^{R}$$ and $$k^{R}_s$$ are the 64-number query and key with RoPE. The bottom is the square root of $$128 + 64$$, the length of a full key. This is Equation 18 of the [DeepSeek-V2 paper](https://arxiv.org/abs/2405.04434) with the matrix moved to the query. If the two dot products are 14 and 10, the score is $$24 / 13.86 = 1.73$$.

**By hand.** Say the head scores A with $$z_A = \ln 3$$ and C with $$z_C = 0$$, and the two values are the numbers 2 and 10. Then $$a_A = 3 / (3 + 1) = 0.75$$ and $$a_C = 0.25$$. The output is $$0.75 \times 2 + 0.25 \times 10 = 4$$. Token B is not in the sum at all.

**What does it cost to skip B?** We can work it out exactly for one head; this derivation is ours. Let $$\bar a_s$$ be the weights of full attention, and let $$m$$ be the share of that weight on the chosen tokens. The tops $$e^{z_s}$$ of the fractions stay the same, and only the sum below them shrinks. So every chosen weight grows by the same factor:

$$
a_s = \frac{\bar a_s}{m}
\qquad
m = \sum_{r \in S_t} \bar a_r
$$

The full output is a mix of two parts: $$u_{\text{full}} = m\,u + (1 - m)\,u_{\text{rest}}$$. Here $$u$$ is the sparse output, and $$u_{\text{rest}}$$ is what the skipped tokens would give on their own. Take $$u$$ away from both sides:

$$
u_{\text{full}} - u = (1 - m)\,\big(u_{\text{rest}} - u\big)
$$

By hand, let B have the score $$z_B = 0$$ and the value 5. The full weights of A, B and C are $$3/5$$, $$1/5$$ and $$1/5$$, so $$m = 0.8$$. The full output is $$1.2 + 1 + 2 = 4.2$$. The sparse output was 4, and the formula gives the gap: $$0.2 \times (5 - 4) = 0.2$$.

If no value is longer than $$V$$, the bracket is at most $$2V$$ long. So the error is never more than $$2V(1 - m)$$. The limit depends on the weight that was skipped, not on how many tokens were skipped. That is why the indexer is trained to find attention weight.

**One set for 128 heads has a price.** Each head has its own $$m$$. Let head 1 put all its weight on A and head 2 all its weight on B, with $$k = 1$$. Whatever the indexer picks, one head loses everything, and a perfect indexer cannot change that.

A [study from December 2026](https://arxiv.org/abs/2612.40731) (Das and Datta) measured this on Qwen3 models with DSA indexers. On a hard copying task, sharing one set and imperfect imitation each cost 20 to 30 points. The usual check, perplexity, hardly moved. These are not measurements of V3.2.

**The real numbers.** At position 131,072 the set holds 2,048 of 131,072 entries, which is 1.56% of them. For a query at position $$t \le 2{,}048$$ the set holds every earlier token, so short contexts get dense attention.

<figure class="fig sketch"><svg viewBox="0 0 600 430" role="img" aria-label="A funnel. At the top, 131,072 earlier tokens. The indexer gives each one a quick score. At the narrow end, the best 2,048 remain, 1.56% of the tokens, from any place in the text. The 128 heads read only these."><path class="sk-f1" d="M42 12L558 12Q570 12 570 24L570 52Q570 64 558 64L42 64Q30 64 30 52L30 24Q30 12 42 12Z"/><path class="sk-l1" d="M41.1 11.4 C146 13.6, 248.5 13.5, 557.3 11.4 M41.8 11.9 C221.9 14.5, 402.9 14.5, 558 11.7 M558 12 C565.1 10.6, 569.7 15.7, 570.5 25.7 M558.7 12.6 C568.4 11.5, 570.5 15.7, 570.7 26.2 M570 25.9 C570.6 34.5, 571.2 41.5, 569.6 54 M569.3 24.1 C569.1 32, 570.4 38.3, 570.4 52.9 M570 52 C568.6 59.7, 565.1 63.9, 556.7 66.2 M571.3 52.6 C568.9 58.7, 563.5 65, 555.7 61.7 M558.1 63.8 C370 66, 180.6 65.3, 42.9 64.5 M557.6 64.4 C433.2 63.2, 307.9 63.3, 42.4 63.9 M42 64 C35.6 65.8, 32 59.5, 28.3 50.6 M43.5 62.3 C34.5 66.1, 29 61.1, 32.3 53.2 M29.6 53.7 C32.1 41, 31.7 35.3, 30.4 25.3 M29.5 50.9 C29.4 40.9, 29.9 31.5, 30.3 24.6 M30 24 C30.7 17.7, 34.5 10.4, 43.3 10 M30.8 25.6 C31.5 15.3, 34.8 12.8, 43.6 13.7 M42 12 C42 12, 42 12, 42 12 M42 12 C42 12, 42 12, 42 12"/><text class="sk-t sk-b" x="300" y="44.8" font-size="20" text-anchor="middle">131,072 earlier tokens</text><path class="sk-f2" d="M30 78L570 78L372 236L228 236Z"/><path class="sk-l2" d="M30.4 78.8 C137.8 75.9, 246.7 76.3, 569.8 78.5 M29.9 77.6 C230.5 76.5, 430.3 77.1, 570.2 77.6 M568.5 78 C500.4 133.3, 434.5 188, 373 235.1 M569.4 78.5 C501.3 133.5, 430.9 187.6, 372.2 235.8 M370.3 236.3 C323.2 238.2, 278.9 237.9, 228.8 234.6 M371.4 235.8 C342.5 234.9, 311.6 236.9, 228.6 235.3 M228.2 235.8 C168.4 192.1, 108.4 143.5, 28.9 78.3 M228.7 236.9 C167.4 186, 106.1 137, 30.5 78.8"/><text class="sk-t sk-b" x="300" y="124" font-size="21" text-anchor="middle">the indexer gives each one</text><text class="sk-t sk-b" x="300" y="152" font-size="21" text-anchor="middle">a quick score</text><path class="sk-l0 sk-thick" d="M299.7 240.7 C301.4 243.9, 299.1 251.7, 300.9 267.5 M300.2 240.4 C299.9 250.2, 300.8 262.2, 300.9 268.9"/><path class="sk-l0" d="M299.4 267.9 C298.1 266.4, 297.4 263.8, 292.5 257.6 M300.2 267.9 C298.3 265.3, 297 263, 293 257.1"/><path class="sk-l0" d="M300.6 267.5 C301.5 266.1, 303.3 263.9, 306.4 257 M300.3 268.4 C301.9 265.7, 303.6 263, 306.6 257"/><path class="sk-f3" d="M208 272L392 272Q404 272 404 284L404 316Q404 328 392 328L208 328Q196 328 196 316L196 284Q196 272 208 272Z"/><path class="sk-l3 sk-hatch" d="M199 275 C199 275, 199 275, 199 275 M199 275 C199 275, 199 275, 199 275 M197.4 286.9 C200.5 283.1, 204.7 281.9, 212.9 275.2 M200.2 289.1 C203.4 283.7, 208.7 278.8, 210.5 274.1 M197.4 300.7 C204.8 294.3, 214 284.1, 225.2 273.8 M198.3 302.7 C206.7 292.8, 217.5 282.2, 224 274.4 M199.9 316 C210.5 305, 218.5 294, 233.6 273.4 M199.3 315.8 C206.9 307.2, 216.7 295.3, 234 274.3 M203.5 326.9 C213.9 313.1, 223.7 298.5, 245.6 275.4 M202.5 324.2 C213.9 314.9, 223.2 302.1, 245.6 275 M214.3 325.9 C231.1 308.5, 248.9 290, 257.9 275 M216.1 324.3 C227.7 312.5, 238 299.1, 257.8 276.1 M228.8 325.6 C238.9 313.5, 247.4 300.8, 268.5 275.4 M226.8 325.5 C237.9 311.4, 249.8 298.2, 270.7 275.1 M240.5 324.4 C249.5 314.4, 258.1 303.5, 280.6 275.6 M238.6 325.9 C251.7 308.8, 266.5 293.9, 282.3 274 M252 324.5 C264.8 311.4, 278.2 296.5, 294 273.9 M250 325.5 C265 308.8, 280.4 291.9, 294.6 273.9 M263 323.5 C278.4 310.1, 291.2 293.9, 304.8 273.4 M262.9 326.2 C275.8 309.1, 290.4 293.6, 307 275.2 M273 324.3 C290.9 304.7, 308.8 289.1, 317.1 273.9 M274.1 324.6 C285.4 313.7, 294.9 301.8, 318.1 274.9 M285.3 326.7 C305.6 308.2, 320.3 285.5, 330.5 276 M287.8 323.9 C300.2 308.5, 314.8 293, 330.6 275.7 M297.7 327.5 C312.9 308.6, 326.5 289.1, 343.2 274.1 M297.3 326 C307.2 315.6, 316.3 306.2, 343.1 274.5 M310.2 326.7 C327.6 309.9, 339.5 290.4, 355.6 273.7 M309.2 326.3 C328 305.2, 344.4 284.4, 353.2 273.7 M320.8 326.8 C341.2 306.6, 358.6 286.9, 366.5 273.9 M322.1 325.2 C332.6 313.8, 341.3 303.6, 366.5 275.6 M333.4 325.5 C350.1 306.8, 365.4 287, 377.2 276.8 M335.1 325 C348.8 307.8, 364.1 289.6, 378.1 275.9 M347.9 324.6 C356.4 315.3, 369.4 298.8, 389.7 275.1 M345.5 324.3 C357.1 312.8, 369.3 300.1, 390.8 274.4 M356.9 325.6 C367.1 312.6, 378.7 302.7, 403.2 274.2 M359.4 324.7 C367.4 313.9, 377.1 303.8, 401.4 275.4 M371 325.7 C377.4 314.4, 389 302.9, 400.1 289.9 M370.7 325.1 C378 315.5, 388.3 304.6, 400.6 289.9 M382.4 323.3 C386.1 316.9, 393.1 313.7, 401.4 300.8 M381.9 325.4 C388.1 316.7, 395.1 309.5, 400.5 302 M393 326 C397.3 321.4, 398.7 317.7, 400.6 316.4 M394.5 324.9 C396.2 322.1, 400 318.6, 401.4 317"/><path class="sk-l3" d="M207.1 272.6 C244.6 269.5, 282.4 272.1, 393.9 273.2 M207.5 271.4 C258.8 273.6, 309.2 272, 392.5 271.8 M392 272 C402.1 272, 405.4 274.1, 402.4 284 M392 271.2 C400.9 271.7, 404.2 276.8, 402.3 281.6 M405.8 285 C404.6 291.6, 405.1 300.2, 402.7 317.9 M404.8 283 C403.4 296.2, 403.6 308.5, 405 315.4 M404 316 C405.9 322.7, 400.8 327.8, 391.4 328.3 M404.5 317.2 C401.9 322.3, 400.4 328.5, 392.7 326.6 M391.7 328.4 C336.2 326, 277.6 327.8, 210.1 327.8 M391.7 328.9 C345.6 329, 300.9 328.5, 207.6 328.6 M208 328 C200.4 327, 197.8 322.5, 196 315.9 M207.6 326.7 C198 330.4, 195.5 323.9, 196.7 318.2 M193.9 316 C195.3 306.9, 197.6 296.5, 194.3 283.9 M195.4 316.5 C195.7 307.9, 195.7 300.8, 195.9 283.2 M196 284 C194.8 276.6, 197.9 270.2, 206.6 272.6 M195 285.7 C196.7 278.3, 200.8 273.6, 210.2 270.2 M208 272 C208 272, 208 272, 208 272 M208 272 C208 272, 208 272, 208 272"/><text class="sk-t sk-b" x="300" y="306.8" font-size="20" text-anchor="middle">the best 2,048</text><text class="sk-t sk-cq" x="96" y="292" font-size="19.5" text-anchor="middle">from any place</text><text class="sk-t sk-cq" x="96" y="318" font-size="19.5" text-anchor="middle">in the text</text><text class="sk-t sk-cq" x="504" y="292" font-size="19.5" text-anchor="middle">1.56% of</text><text class="sk-t sk-cq" x="504" y="318" font-size="19.5" text-anchor="middle">the tokens</text><path class="sk-l0 sk-thick" d="M297.8 331.4 C301.4 335.7, 297.7 345.2, 298.8 359.4 M299.9 332.8 C299 340.8, 300.2 349.2, 301 359.5"/><path class="sk-l0" d="M300.3 359.4 C298.4 358.3, 297.2 354.7, 293.3 349.6 M300.1 360 C298 356.5, 295.4 352.8, 293 348.6"/><path class="sk-l0" d="M299.9 360.6 C301.7 358, 303.1 354.9, 307.2 349 M300.2 359.7 C302.4 356.2, 304.8 352.7, 306.6 348.5"/><path class="sk-f4" d="M132 364L468 364Q480 364 480 376L480 406Q480 418 468 418L132 418Q120 418 120 406L120 376Q120 364 132 364Z"/><path class="sk-l4" d="M130.9 364.3 C198.2 365.5, 265.3 364.6, 466.9 363 M132.7 364.4 C253.6 365.8, 375.5 366.1, 468.1 364.6 M468 364 C475.7 361.9, 478.1 366.5, 479.9 376.3 M469 362.3 C477.5 365.6, 478.4 367.9, 480.1 375.5 M478.6 374.9 C481.2 384.2, 480.1 387.6, 481 407.8 M480.4 375.7 C479.8 387.4, 480.7 400.7, 480 405.9 M480 406 C481.1 415.1, 475 417.7, 467.9 417 M479.9 407.6 C482.4 413.7, 475 419.8, 467.4 418.9 M466.6 417.6 C401.8 417.3, 333.9 416.2, 133.4 419.2 M467.6 418.6 C337.8 419.4, 207.7 419.6, 132.1 418.7 M132 418 C122.2 418, 121.7 414.7, 119.7 403.9 M131.9 417 C123.7 417.3, 118.2 413.1, 121.2 403.8 M118.3 406.3 C120.6 397.6, 119 383.5, 119.8 377.9 M120 406.8 C119.8 398.6, 119.4 388.9, 120.4 376.5 M120 376 C120.5 366.5, 126 365.1, 133.3 363.4 M120.7 374.9 C120.1 365.6, 123.1 366, 132.9 363.2 M132 364 C132 364, 132 364, 132 364 M132 364 C132 364, 132 364, 132 364"/><text class="sk-t sk-b" x="300" y="397.8" font-size="20" text-anchor="middle">128 heads read only these</text></svg><figcaption>In short: the indexer looks at all 131,072 earlier tokens, and the 128 heads read only the best 2,048 of them. That is 1.56%.</figcaption></figure>

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_p5_pick"></div><figcaption>One new token and a row of 48 earlier tokens, in one layer. With DSA, the indexer passes over the row and gives every token a height, its score. Then the best 6 rise, and only they are read by the 128 heads. That costs 1,228,800 multiply-adds. With full attention all 48 are read, for 6,684,672. The heights are invented; the costs per token are the real ones.</figcaption></figure>

The numbers of the scene come from two costs per token in one layer. To score a token costs 8,192 multiply-adds, and to read it costs 139,264. So DSA costs $$48 \times 8{,}192 + 6 \times 139{,}264 = 1{,}228{,}800$$, and full attention costs $$48 \times 139{,}264 = 6{,}684{,}672$$. That is 5.4 times less. The next section works this bill out in full.

Why can DSA pick single tokens that lie far apart? GPUs prefer to read memory in long continuous runs. The answer is the MQA mode.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §2.1 · page 3
> [![The paragraph Instantiate DSA Under MLA, with each key-value entry must be shared across multiple queries for computational efficiency and where each latent vector (the key-value entry of MLA) will be shared across highlighted](/img/deepseek/papers/p5-v32-mqa-mode.png)](/img/deepseek/papers/p5-v32-mqa-mode.png)
>
> **What it says:** "At the kernel level, each key-value entry must be shared across multiple queries for computational efficiency", citing the NSA paper. So DSA is built on "the MQA mode of MLA", "where each latent vector (the key-value entry of MLA) will be shared across all query heads of the query token."
>
> **What it means:**
>
> The NSA paper found a rule: heads that share a cache must also share one selection. DSA pushes that rule to the end. In MQA mode, one selected entry is one 656-byte row that all 128 heads use. Fetching it once feeds 128 dot products. That is enough work per fetch to keep the GPU busy, even though the rows are scattered.
>
> In MHA mode, each head would need its own rebuilt key and value for each selected token. So DSA's kernels run the core attention in MQA mode, in long prefill as well as in decode. That is a change from V3.1-Terminus, which used MHA mode in prefill.

<figure class="fig"><svg viewBox="0 0 680 384" role="img" aria-label="The lightning indexer pipeline: small FP8 queries and one key per token give a score per earlier token, the top 2,048 go to MLA"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">One query token through DSA (one layer of DeepSeek-V3.2)</text><rect class="box" x="20.0" y="50.0" width="150.0" height="44.0" rx="10"/><text class="t-note" x="95.0" y="77.0" text-anchor="middle">query token h_t</text><rect class="box" x="20.0" y="190.0" width="150.0" height="44.0" rx="10"/><text class="t-note" x="95.0" y="210.0" text-anchor="middle">every earlier</text><text class="t-note" x="95.0" y="226.0" text-anchor="middle">token h_s</text><line class="edge" x1="172.0" y1="72.0" x2="218.0" y2="72.0" marker-end="url(#ah)"/><line class="edge" x1="172.0" y1="212.0" x2="218.0" y2="212.0" marker-end="url(#ah)"/><rect class="box-2" x="220.0" y="46.0" width="190.0" height="54.0" rx="10"/><text class="t-tick" x="315.0" y="68.0" text-anchor="middle">64 queries q^I (128 dims)</text><text class="t-tick" x="315.0" y="86.0" text-anchor="middle">+ 64 weights w</text><rect class="box-2" x="220.0" y="186.0" width="190.0" height="54.0" rx="10"/><text class="t-tick" x="315.0" y="208.0" text-anchor="middle">ONE key k^I (128 dims)</text><text class="t-tick" x="315.0" y="226.0" text-anchor="middle">FP8, kept in a cache</text><line class="edge" x1="412.0" y1="72.0" x2="452.0" y2="128.0" marker-end="url(#ah)"/><line class="edge" x1="412.0" y1="212.0" x2="452.0" y2="150.0" marker-end="url(#ah)"/><rect class="box-on" x="454.0" y="110.0" width="210.0" height="60.0" rx="10"/><text class="t-tick" x="559.0" y="134.0" text-anchor="middle">I = sum_j w_j ReLU(q_j . k)</text><text class="t-tick" x="559.0" y="154.0" text-anchor="middle">one score per earlier token</text><line class="edge" x1="559.0" y1="172.0" x2="559.0" y2="268.0" marker-end="url(#ah)"/><rect class="box-3" x="454.0" y="270.0" width="210.0" height="44.0" rx="10"/><text class="t-note" x="559.0" y="297.0" text-anchor="middle">keep the top 2,048</text><line class="edge" x1="452.0" y1="292.0" x2="412.0" y2="292.0" marker-end="url(#ah)"/><rect class="box-1" x="170.0" y="268.0" width="240.0" height="76.0" rx="10"/><text class="t-note" x="290.0" y="290.0" text-anchor="middle">MLA core attention, MQA mode</text><text class="t-tick" x="290.0" y="310.0" text-anchor="middle">128 heads read the same</text><text class="t-tick" x="290.0" y="327.0" text-anchor="middle">2,048 latents (656 bytes each)</text><line class="edge" x1="168.0" y1="306.0" x2="120.0" y2="306.0" marker-end="url(#ah)"/><text class="t-note" x="20.0" y="311.0" text-anchor="start">output</text><text class="t-muted" x="20.0" y="372.0" text-anchor="start">Top: cheap, but touches every earlier token. Bottom left: expensive, but touches only 2,048.</text></svg><figcaption>One query token through DSA in one layer of DeepSeek-V3.2. The indexer path is cheap but touches every earlier token. The core attention is expensive but touches only the 2,048 selected latents.</figcaption></figure>

<details><summary>Research notes: the paper's own drawing of DSA</summary>

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · Figure 2 · page 4
> [![Figure 2 of the DeepSeek-V3.2 paper: MLA's query path, latent and RoPE key feed a multi-query core attention; in green, the indexer queries, key and weights feed the lightning indexer, whose scores go to a top-k selector in front of the core attention; the caption phrase green part illustrates how DSA selects the top-k key-value entries according to the indexer is highlighted](/img/deepseek/papers/p5-v32-figure2.png)](/img/deepseek/papers/p5-v32-figure2.png)
>
> **What it says:** the attention architecture of V3.2, where DSA is placed under MLA. "The green part illustrates how DSA selects the top-k key-value entries according to the indexer."
>
> **What it means:**
>
> The indexer query comes from $$c^Q_t$$, MLA's query latent. The indexer key and the weights come from the input hidden state $$h_t$$. The indexer's scores go to the top-k selector. The selector stands between the cached entries $$[c^{KV}_t; k^R_t]$$ and the core attention, like a gatekeeper.
>
> Everything in black is MLA in MQA mode, exactly as in V3.1-Terminus. That is why DeepSeek could start from V3.1-Terminus's weights.

</details>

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

The paper gives only the growth, $$O(L^2)$$ and $$O(Lk)$$. This exact bill is our own count: price per token times number of tokens, once for each of the two parts.

**A tiny example by hand.** Take 48 tokens, the query itself included, and keep the best 6.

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

Second, there is a ceiling. Divide the two costs, for $$t \ge k$$, and then divide the top and the bottom by $$c_{\text{main}} \times t$$:

$$
\frac{C_{\text{full}}(t)}{C_{\text{DSA}}(t)} = \frac{c_{\text{main}}\, t}{c_{\text{idx}}\, t + c_{\text{main}}\, k} = \frac{1}{\dfrac{c_{\text{idx}}}{c_{\text{main}}} + \dfrac{k}{t}}
$$

The bottom has two shares: the price of a score against a read, $$1/17$$, and the share of tokens that are kept. At 128K the kept share is $$1/64$$, and $$1 / (1/17 + 1/64) = 13.4$$. When $$t$$ gets very large, $$k/t$$ goes to 0 and the ratio comes close to 17. So by this count, DSA can never make decode attention more than 17 times cheaper. A smaller $$k$$ would not help much at 128K; a cheaper indexer would.

The indexer also multiplies FP8 numbers, and the main attention BF16 numbers. If an 8-bit multiply-add costs half of a 16-bit one, the indexer's dot products are about 34 times cheaper per pair than this decode attention. That factor of two is our assumption, not a number from the paper.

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

That is 266 million pairs for the main attention, against 8.6 billion: 32 times fewer. When $$L$$ is much larger than $$k$$, the count is close to $$L \times k$$, here 268 million. That is what the paper means by a drop from $$O(L^2)$$ to $$O(Lk)$$. The total attention work of a prompt, over 61 layers and in FLOPs, is then:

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

Below about 6,963 tokens the masked way is cheaper, and above it the sparse way is. This is the "masked MHA mode" of the paper. The paper gives no length for the switch. In DeepSeek's measured curves, on the next page, the prefill line of V3.2 bends at about 6,700 tokens.

A second question is about the older model. V3.1-Terminus pays no indexer at all. From which position is a token cheaper on V3.2?

$$
40{,}960 \times t = 8{,}192 \times t + 139{,}264 \times 2{,}048
\quad\Longrightarrow\quad
t = \frac{285{,}212{,}672}{32{,}768} = 8{,}704
$$

The left side is plain dense MHA mode. The right side is the indexer plus 2,048 full reads. With the toy costs, $$5t = t + 34$$ gives $$t = 8.5$$. If an FP8 operation counts half, the indexer term becomes $$4{,}096 \times t$$, and the break-even moves to 7,737.

Both lengths are for one token at position $$t$$. A whole prompt wins later, because its early tokens have already cost more. The two totals $$F_{\text{full}}$$ and $$F_{\text{DSA}}$$ are equal at $$L = 16{,}315$$ tokens. The 16K row of the table shows it: 670.7 against 668.6.

To find that length, set the two totals equal. The factor $$2 \times 61$$ drops out, and the indexer term moves to the left:

$$
(40{,}960 - 8{,}192) \times \frac{L\,(L+1)}{2} = 139{,}264 \times \Big(k\,L - \frac{k\,(k-1)}{2}\Big)
$$

The bracket on the right is $$P_k(L)$$ again, with its $$k$$ terms put together: $$k(k+1)/2 - k^2 = -k(k-1)/2$$. Divide both sides by 16,384 and put in $$k = 2{,}048$$. That gives $$L^2 + L = 17{,}408\,L - 17{,}817{,}088$$, a quadratic equation. Its larger root is 16,314.9, so 16,315 is the first whole length that wins. (The other root, 1,092, is below $$k$$, where this form of $$P_k$$ does not hold.) The toy costs give $$4\,L(L+1)/2 = 17\,(2L - 1)$$ and $$L = 15.45$$. A check: 15 tokens cost 600 against 613, and 16 tokens cost 680 against 663.

This count charges the sparse pass at every position. If V3.2 could choose the cheaper pass for each query, the masked one up to 6,963, a prompt would win from 12,597 tokens. The paper does not say how the switch is made.

<figure class="fig sketch"><svg viewBox="0 0 600 300" role="img" aria-label="A number line of the position of a token in a prompt. Up to 2,048, which is k, there is nothing to select. By our count the masked full pass is cheaper up to 6,963 tokens and the sparse pass after it. From 8,704 tokens a token costs less than on V3.1-Terminus."><text class="sk-t sk-b" x="14" y="30" font-size="21" text-anchor="start">one token of a prompt: which way is cheaper?</text><text class="sk-t sk-c1 sk-b" x="180.865" y="108" font-size="20" text-anchor="middle">masked full pass</text><text class="sk-t sk-c3 sk-b" x="455.865" y="108" font-size="20" text-anchor="middle">sparse pass</text><path class="sk-l1 sk-thick" d="M28.4 141 C91.8 143.8, 150.8 143.6, 330.5 141 M29.6 141.9 C134.7 144.6, 241.4 144.6, 331.7 141.4"/><path class="sk-l3 sk-thick" d="M332.5 143.5 C380.9 139.7, 432.4 140.5, 579.7 143 M331.6 141.2 C424.3 140.3, 515.6 141.6, 580.3 141.1"/><path class="sk-l3" d="M579.9 142.3 C578.2 142.7, 575.2 144.8, 569.2 148.5 M580.1 142.1 C575.6 144.4, 571.6 147.3, 569.2 149"/><path class="sk-l3" d="M579.4 141.9 C577.3 141.2, 575.7 139.5, 568.1 136 M580.2 141.9 C577.4 140.2, 575.2 138.9, 568.5 135.5"/><path class="sk-l0 sk-thick" d="M31.6 126.5 C30.9 134.5, 32.3 140.3, 29.2 156.3 M31 129 C30.7 135.6, 30.9 141.9, 29.6 156.3"/><path class="sk-l0 sk-thick" d="M119.1 129.7 C116.4 133.6, 117.6 140.6, 119.3 154.6 M117.9 128.2 C119.1 136, 118.9 142.3, 118.8 156"/><path class="sk-l0 sk-thick" d="M330.8 128.6 C331.3 132.6, 332.2 140.9, 333.6 157.2 M331.3 127.4 C331.1 136.4, 330.4 142.6, 332.2 155.8"/><path class="sk-l0 sk-thick" d="M405 127.4 C408.6 131.7, 404.9 141.2, 406 155.4 M407.1 128.8 C406.2 136.8, 407.3 145.2, 408.1 155.5"/><text class="sk-t" x="30" y="186" font-size="20" text-anchor="middle">0</text><text class="sk-t sk-b" x="118.74666666666667" y="186" font-size="20" text-anchor="middle">2,048</text><text class="sk-t sk-b" x="321.73" y="186" font-size="20" text-anchor="middle">6,963</text><text class="sk-t sk-b" x="421.17333333333335" y="186" font-size="20" text-anchor="middle">8,704</text><text class="sk-t sk-cq" x="118.74666666666667" y="212" font-size="19.5" text-anchor="middle">this is k</text><text class="sk-t sk-cq" x="317.73" y="212" font-size="19.5" text-anchor="middle">switch</text><path class="sk-l0" d="M422.1 194.3 C425.2 206.7, 430.9 211.8, 447.3 242.1 M421.5 196 C430.5 210.2, 437.4 223.6, 446.4 239.2"/><path class="sk-l0" d="M447.1 240.6 C445.2 239, 443 236.9, 436.2 233.9 M447.4 239.7 C443.3 237.9, 439.5 236.1, 435.6 233.4"/><path class="sk-l0" d="M446.6 240.2 C446.6 237.3, 446.6 234.2, 446.7 226.5 M447.6 240.2 C447 235.2, 447 230.6, 447.3 227.3"/><text class="sk-t sk-cq" x="447.17333333333335" y="264" font-size="19.5" text-anchor="middle">cheaper than V3.1 from here</text></svg><figcaption>In short: by our count, V3.2 changes from the masked pass to the sparse pass near 6,963 tokens. From 8,704 tokens on, a token costs less than on V3.1-Terminus. Up to 2,048 tokens there is nothing to select.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 680 330" role="img" aria-label="Attention compute for a whole prompt versus prompt length: dense MHA mode, DSA, and the weights"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="280.0" x2="480" y2="280.0"/><text class="t-tick" x="56.0" y="284.0" text-anchor="end">0.0</text><line class="grid" x1="64" y1="224.4" x2="480" y2="224.4"/><text class="t-tick" x="56.0" y="228.4" text-anchor="end">10.0</text><line class="grid" x1="64" y1="168.9" x2="480" y2="168.9"/><text class="t-tick" x="56.0" y="172.9" text-anchor="end">20.0</text><line class="grid" x1="64" y1="113.3" x2="480" y2="113.3"/><text class="t-tick" x="56.0" y="117.3" text-anchor="end">30.0</text><line class="grid" x1="64" y1="57.8" x2="480" y2="57.8"/><text class="t-tick" x="56.0" y="61.8" text-anchor="end">40.0</text><text class="t-tick" x="64.0" y="300.0" text-anchor="middle">8,192</text><text class="t-tick" x="168.0" y="300.0" text-anchor="middle">16,384</text><text class="t-tick" x="272.0" y="300.0" text-anchor="middle">32,768</text><text class="t-tick" x="376.0" y="300.0" text-anchor="middle">65,536</text><text class="t-tick" x="480.0" y="300.0" text-anchor="middle">131,072</text><line class="axis" x1="64" y1="280" x2="480" y2="280"/><polyline class="l1" points="64.0,279.1 168.0,276.3 272.0,265.1 376.0,220.4 480.0,41.5"/><g class="mark"><title>Dense (MHA mode), 8,192: 0.2</title><circle class="s1 ring" cx="64.0" cy="279.1" r="5"/></g><g class="mark"><title>Dense (MHA mode), 16,384: 0.7</title><circle class="s1 ring" cx="168.0" cy="276.3" r="5"/></g><g class="mark"><title>Dense (MHA mode), 32,768: 2.7</title><circle class="s1 ring" cx="272.0" cy="265.1" r="5"/></g><g class="mark"><title>Dense (MHA mode), 65,536: 10.7</title><circle class="s1 ring" cx="376.0" cy="220.4" r="5"/></g><g class="mark"><title>Dense (MHA mode), 131,072: 42.9</title><circle class="s1 ring" cx="480.0" cy="41.5" r="5"/></g><polyline class="l2" points="64.0,278.4 168.0,276.3 272.0,270.9 376.0,255.6 480.0,207.2"/><g class="mark"><title>DSA, 8,192: 0.3</title><circle class="s2 ring" cx="64.0" cy="278.4" r="5"/></g><g class="mark"><title>DSA, 16,384: 0.7</title><circle class="s2 ring" cx="168.0" cy="276.3" r="5"/></g><g class="mark"><title>DSA, 32,768: 1.6</title><circle class="s2 ring" cx="272.0" cy="270.9" r="5"/></g><g class="mark"><title>DSA, 65,536: 4.4</title><circle class="s2 ring" cx="376.0" cy="255.6" r="5"/></g><g class="mark"><title>DSA, 131,072: 13.1</title><circle class="s2 ring" cx="480.0" cy="207.2" r="5"/></g><polyline class="l3" points="64.0,276.6 168.0,273.3 272.0,266.5 376.0,253.1 480.0,226.1"/><g class="mark"><title>Weights (37B active), 8,192: 0.6</title><circle class="s3 ring" cx="64.0" cy="276.6" r="5"/></g><g class="mark"><title>Weights (37B active), 16,384: 1.2</title><circle class="s3 ring" cx="168.0" cy="273.3" r="5"/></g><g class="mark"><title>Weights (37B active), 32,768: 2.4</title><circle class="s3 ring" cx="272.0" cy="266.5" r="5"/></g><g class="mark"><title>Weights (37B active), 65,536: 4.8</title><circle class="s3 ring" cx="376.0" cy="253.1" r="5"/></g><g class="mark"><title>Weights (37B active), 131,072: 9.7</title><circle class="s3 ring" cx="480.0" cy="226.1" r="5"/></g><line class="grid" x1="486.0" y1="41.5" x2="496.0" y2="41.5"/><rect class="s1" x="500.0" y="36.5" width="10" height="10" rx="2"/><text class="t-note" x="516.0" y="45.5" text-anchor="start">Dense (MHA mode): 42.9</text><line class="grid" x1="486.0" y1="207.2" x2="496.0" y2="207.2"/><rect class="s2" x="500.0" y="202.2" width="10" height="10" rx="2"/><text class="t-note" x="516.0" y="211.2" text-anchor="start">DSA: 13.1</text><line class="grid" x1="486.0" y1="226.1" x2="496.0" y2="226.1"/><rect class="s3" x="500.0" y="221.1" width="10" height="10" rx="2"/><text class="t-note" x="516.0" y="230.1" text-anchor="start">Weights (37B active): 9.7</text><text class="t-tick" x="272.0" y="320.0" text-anchor="middle">prompt length (tokens, log scale)</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">PFLOP per prompt</text></svg><figcaption>Attention compute for a whole prompt of DeepSeek-V3 (our calculator). Dense MHA-mode prefill grows with the square of the length. DSA starts more expensive and wins from 16,315 tokens on. At 128K it is 3.3 times cheaper.</figcaption></figure>

> [!WARNING] The reference code is not the fast path
> In the public V3.2-Exp `model.py`, the attention still computes **all** scores and then adds minus infinity to the unselected ones (`index_mask`). That gives the right answer for checking, but no speed. On 17 November 2025 DeepSeek also fixed a mistake in this demo code: the indexer applied RoPE in the wrong layout.
>
> The speed comes from separate kernels. FlashMLA's sparse attention kernels reach up to 640 TFLOPS in prefill and 410 TFLOPS in decode, by DeepSeek's report. DeepGEMM has the kernels for the indexer scores, and there are TileLang versions too. On 10 September 2026 DeepSeek released DeepSelect, a library of top-k kernels for DSA. Its README reports 2 to 20 times the speed of `torch.topk`.

> [!TAKEAWAYS]
> - Each query keeps the top 2,048 tokens, which is 1.56% of a 128K context. Up to 2,048 tokens, attention is dense.
> - The error of skipping is at most $$2V(1 - m)$$, where $$m$$ is the share of attention weight that was kept.
> - All 128 heads share one selection, because DSA runs on MLA's MQA mode. That makes single scattered tokens fast enough, but a head with special needs can lose its token.
> - One new token costs $$c_{\text{idx}} \times t + c_{\text{main}} \times \min(t, k)$$ per layer. At 128K that is 13.4 times less arithmetic than full attention, and the ceiling is 17.
> - Above 34,816 tokens, most of DSA's arithmetic is the indexer. At 128K it is 79%.
> - The main attention drops from $$O(L^2)$$ to $$O(Lk)$$: 266 million pairs, not 8.6 billion, for a 128K prompt. The indexer stays $$O(L^2)$$.
> - By our count, a token after position 8,704 costs less than with dense attention, and a whole prompt wins from 16,315 tokens. Short prompts run a masked dense mode.

**Next:** [the measured cost and the training](deepseek-sparse-attention-measured-and-trained.md#what-it-costs-the-measured-curves). DeepSeek's own cost curves, the price cut, the larger cache, and how the indexer learned what to pick.

## References

1. DeepSeek-AI. [*DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*](https://arxiv.org/abs/2512.02556). 2025.
2. DeepSeek-AI. [*DeepSeek-V2*](https://arxiv.org/abs/2405.04434). 2024. The attention score of MLA.
3. A. Vaswani et al. [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). 2017.
4. J. Yuan et al. [*Native Sparse Attention*](https://arxiv.org/abs/2502.11089). ACL 2025.
5. R. Das and S. Datta. [*Does Sparse Attention Fail the Heads That Copy?*](https://arxiv.org/abs/2612.40731). 2026.
6. Hugging Face: [DeepSeek-V3.2-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp), with the inference code and the note of 17 November 2025.
7. Kernels: [FlashMLA](https://github.com/deepseek-ai/FlashMLA), [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [TileLang DSA examples](https://github.com/tile-ai/tilelang/tree/main/examples/deepseek_v32), [DeepSelect](https://github.com/deepseek-ai/DeepSelect).
8. Our code, in `code/deepseek/`: `part5_cost.py` (the calculator).

