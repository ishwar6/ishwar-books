---
title: "DeepInfer, Deeper: DSpark, the Cache Store, and vLLM and SGLang Side by Side"
description: "The parts around DeepInfer's core: DSpark's scheduled checks, CPU overlap, the outside prefix cache, DeepSeek's own numbers, and a fair comparison."
date: 2026-11-10
tags: [deepseek, inference, serving, vllm, sglang, moe, kv-cache, speculative-decoding]
series: "DeepSeek, From the Ground Up"
series_part: 31
motif: blocks
accent: "#3987e5"
---

[The page before this one](deepseek-9-deepinfer.md) read the core of DeepInfer, the engine that DeepSeek uses in production and released on 20 October 2026. It showed a scheduler that votes, a KV cache of 890 bytes for each token, and experts that are copied to balance the load. This page goes around that core.

We read DeepInfer at commit `cdd32f0` of 16 December 2026, vLLM at v0.36.0 and SGLang at v1.0.1. We did not run DeepInfer, because it needs NVIDIA SM100 (Blackwell) GPUs or Huawei Ascend 950 chips. DeepInfer serves one model, DeepSeek-V4.1-Flash, and we follow one request with a context of 131,072 tokens.

> [!TIP] The whole idea in one minute
> A draft head guesses 5 tokens, and DSpark checks only as many as pay for themselves at the current load. The CPU work of a step hides behind the GPU work of the next step. The prefix cache is not in the engine: in production it is a separate store on SSDs, and that store is not released.
>
> DeepSeek's charts show about 27,700 output tokens a second for each SM100 GPU, but with an assumed acceptance rate. For an online service today, vLLM and SGLang are the practical choice. DeepInfer is the one to read, and the one to run for large offline jobs on the right hardware.

## DSpark checks only the guesses that pay

Speculative decoding lets a small draft head guess several tokens, and the big model checks them all in one pass. The page on [speculative decoding](llm-inference-4-speculative-decoding.md) explains why the big model's output keeps the same probabilities. DeepSeek's drafter is DSpark, which [the page on V4 and V4.1](deepseek-6-v4-and-v4-1.md) introduced. In DeepInfer the draft head guesses 5 tokens by default (`DEEPINFER_USE_NEXTN_DECODE=5`).

> [!DEFINITION] Acceptance rate
> The chance that the big model's check keeps a guessed token. If the big model gives the token probability $$p$$ and the draft head gave it $$q$$, the check keeps it with chance $$\min(1, p/q)$$. With $$p = 0.3$$ and $$q = 0.6$$ that is 0.5. Averaged over all tokens that the draft head could propose, the chance is $$\sum_x q(x) \min(1, p(x)/q(x)) = \sum_x \min(p(x), q(x))$$, the overlap of the two distributions. A guess counts only if every guess before it was also kept. After a rejection, the big model supplies a replacement, drawn in proportion to $$\max(0, p(x) - q(x))$$. That step keeps its output probabilities exact.

Checking a guess is not free. Under light load, an extra token in the batch costs almost nothing. Under heavy load, it takes a place that another request could use. So the right number of tokens to check depends on both the guess's chances and the current load. DSpark adds a confidence head that predicts each guess's chance, and a scheduler that chooses the lengths.

> [!PAPER] DeepSeek-AI (2026), DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation · §3.2.2 · page 8
> [![Algorithm 1 of the DSpark paper: compute prefix survival probabilities, sort all draft positions by them, and add positions while expected throughput rises.](/img/deepseek/papers/p9-dspark-alg.png)](/img/deepseek/papers/p9-dspark-alg.png)
>
> **What it says:** the scheduler builds "prefix survival probabilities", sorts all candidate draft positions in the batch "descending" by them, and adds them one by one, tracking "Current throughput" as expected accepts times steps per second.
>
> **What it means:**
>
> Picture a cashier choosing which trolleys to scan at a busy till. Each extra item takes a moment, and some items will be returned anyway. The cashier scans the items most likely to be kept first, and stops when the next one costs more time than it is worth.
>
> Because a guess only counts if all earlier guesses survive, its chance can only fall along the block. Sorting by that chance never picks a later guess before an earlier one in the same request. So for a fixed number of checks, the top of the sorted list is the best choice. How many checks to pay for is a second question, and the code below answers it.

### Two equations

The first equation gives the chance that a guess is still alive. A chain holds only if every link holds, so the chances multiply.

$$
a_{r,j} = \prod_{i=1}^{j} c_{r,i}
$$

$$c_{r,i}$$ is the confidence head's chance for guess $$i$$ of request $$r$$, given that the guesses before it were right. $$a_{r,j}$$ is the chance that guesses 1 to $$j$$ are all right (DSpark paper, Algorithm 1, line 2). Take a request whose first two confidences are 0.95 and 0.93. Then $$a_1 = 0.95$$ and $$a_2 = 0.95 \times 0.93 = 0.88$$.

The second equation is the paper's objective. The engine wants the most expected tokens for each second.

$$
\Theta(B) = \tau(B) \cdot \mathrm{SPS}(B), \qquad \tau(B) = R + \sum_{\text{chosen } (r, j)} a_{r,j}
$$

$$B$$ is the number of tokens in the verification pass. $$R$$ is the number of requests, and each request always gets its one real token. $$\tau(B)$$ is the number of tokens the engine expects to accept in this step. It is a plain sum, because each guess adds one token with chance $$a_{r,j}$$ and nothing otherwise. [The page on mHC and DSpark](deepseek-mhc-and-four-bit-weights.md#dspark-and-the-official-v4-releases) derives this step by step. $$\mathrm{SPS}(B)$$ is the measured number of steps for each second for a pass of $$B$$ tokens, real and guessed. Adding a guess raises $$\tau$$ by its chance but can lower $$\mathrm{SPS}$$.

Now a worked example, from our toy in `part9_toys.py`. It has four invented requests and an invented step-time curve. Two requests look like code or JSON, with high confidence. Two look like chat. Each has 5 guesses, so there are 20 guesses and 4 real tokens. These are the survival chances $$a_{r,j}$$ that come from the invented confidences:

| Request | $$a_1$$ | $$a_2$$ | $$a_3$$ | $$a_4$$ | $$a_5$$ |
|---|---:|---:|---:|---:|---:|
| A (code) | 0.95 | 0.88 | 0.80 | 0.70 | 0.59 |
| B (chat) | 0.80 | 0.48 | 0.24 | 0.10 | 0.03 |
| C (chat) | 0.70 | 0.35 | 0.14 | 0.04 | 0.01 |
| D (JSON) | 0.97 | 0.92 | 0.87 | 0.80 | 0.72 |

The pass runs as a CUDA graph.

> [!DEFINITION] CUDA graph
> A recorded sequence of GPU work that can be replayed with almost no CPU cost. It has a fixed size, so a smaller batch is padded up to the next recorded size and takes that size's time. Our toy has graphs of 4, 8, 12, 16, 20 and 24 tokens.

```text
$ python part9_toys.py   (results/part9_toys_stdout.txt, the choice for each graph size)
    graph  4:  4.00 expected / 10.0 ms = 0.400
    graph  8:  7.72 expected / 10.4 ms = 0.743
    graph 12: 10.98 expected / 11.0 ms = 0.998
    graph 16: 13.69 expected / 12.0 ms = 1.141
    graph 20: 14.90 expected / 13.6 ms = 1.096
    graph 24: 15.08 expected / 15.6 ms = 0.967
  best graph size: 16 tokens = 4 real + 12 of 20 draft tokens; 9.69 of those 12 are expected to survive
```

Check one line by hand: $$13.69 / 12.0 = 1.141$$ expected tokens for each millisecond. The best plan checks 16 tokens. Those are the 4 real tokens and the 12 best guesses: all 5 for each of the two confident requests, and 1 for each chat request. Their chances, before rounding, add up to 3.92, 4.27, 0.80 and 0.70, which is 9.69, and the 4 real tokens make 13.69. Checking all 24 tokens gives $$15.08 / 15.6 = 0.967$$, which is 15% lower than the peak.

<figure class="fig sketch"><svg viewBox="0 0 600 440" role="img" aria-label="A funnel. At the top, 20 guessed tokens from 4 requests. In the middle, the 12 most likely guesses are checked. At the bottom, 9.69 of them are expected to survive."><text class="sk-t sk-b" x="300" y="30" font-size="22" text-anchor="middle">4 requests, 5 guesses each</text><path class="sk-f2" d="M40 50L560 50L470 150L130 150Z"/><path class="sk-l2" d="M39.1 49.4 C144.8 51.7, 248.1 51.5, 559.3 49.4 M39.8 49.9 C221.3 52.6, 403.7 52.6, 560 49.7 M558.6 49.7 C531.6 82.4, 503.5 114.6, 471.9 152.1 M560.1 50.4 C534.8 77.7, 511 105.8, 470.9 150.5 M469.5 148.9 C364.1 151.8, 259.6 151.9, 130.6 150.9 M469.6 150.7 C390.9 152.3, 312.3 152.4, 130.4 150.2 M128.9 147.8 C113.4 130.1, 94.6 109.3, 40.2 49.5 M129.5 151.1 C99 113.9, 67.4 79.6, 39 51"/><text class="sk-t sk-b" x="300" y="110" font-size="22" text-anchor="middle">20 guessed tokens</text><path class="sk-f1" d="M130 162L470 162L400 262L200 262Z"/><path class="sk-l1" d="M130.6 163.3 C197.6 159.6, 267.1 160.3, 469.7 162.8 M129.9 161.4 C256.5 160.3, 381.9 161.3, 470.3 161.3 M468.1 162 C444 196.6, 421.8 231.7, 401.2 260.9 M469.3 162.7 C446.1 197.1, 419.8 230.8, 400.3 261.8 M398.4 262.3 C333.2 264.6, 270.4 264.3, 200.7 260.8 M399.5 261.9 C358.8 260.9, 316.5 262.7, 200.5 261.3 M200.3 261.7 C178.4 235, 155.8 203, 128.6 162.4 M200.8 263.1 C179.3 230.4, 157.6 199.4, 130.6 163"/><text class="sk-t sk-b" x="300" y="208" font-size="22" text-anchor="middle">12 are checked</text><text class="sk-t sk-cq" x="300" y="236" font-size="19.5" text-anchor="middle">the most likely first</text><path class="sk-f3" d="M212 276L388 276Q400 276 400 288L400 334Q400 346 388 346L212 346Q200 346 200 334L200 288Q200 276 212 276Z"/><path class="sk-l3 sk-hatch" d="M203.3 278.7 C203.3 278.7, 203.3 278.7, 203.3 278.7 M203.3 278.7 C203.3 278.7, 203.3 278.7, 203.3 278.7 M202 293.2 C208.6 288.8, 210.1 284.3, 214.6 281.1 M202.8 293.7 C207.4 287.1, 212 282.6, 215.4 280 M204.7 306.6 C207.3 302.2, 215.2 295.8, 228.8 280.1 M202.4 307.2 C208.6 299.4, 216 291.7, 227.1 278.1 M203.4 320.3 C213.3 309.6, 221 300.5, 237.5 278.2 M203.7 318.7 C210.5 310.5, 219.7 300.6, 238.1 278 M201.4 334.9 C221.7 312.2, 240.6 291.4, 251.7 277.4 M203.2 333.1 C216.8 320.5, 228.8 303.3, 249.8 278.5 M206 346.5 C219.1 330.8, 229 318, 264 279.3 M204.4 344.5 C224.8 323.4, 246.1 300.7, 263.1 278.8 M218.8 345.2 C235.9 326.1, 252.9 309, 272.8 280.6 M216.5 345.3 C230.8 328.4, 245.5 310.7, 275.8 279.6 M231 344.7 C240.5 329.5, 251.9 314.5, 286.4 278.2 M228.3 345 C243.1 328.8, 255.7 314.5, 286.8 279.5 M241.6 345.9 C262.1 319.8, 281.4 294.1, 297.2 279.1 M242 345.8 C261 323.8, 279.8 299.3, 298 280 M254 344 C277.6 319.6, 297.8 297.3, 308.8 278.2 M254.1 344.1 C272.9 323, 292.3 299.9, 310.8 278.7 M262.8 346.5 C287.6 321.2, 309.8 292.7, 323.3 277.4 M263.8 344.7 C283.7 323.4, 302.6 301.6, 321.5 279 M276.1 343.8 C297.4 323.2, 316.7 299.1, 336.3 276.8 M277.1 345.8 C289.3 330.1, 303.8 312.1, 334.5 279.5 M290 343.8 C308.7 320.5, 328 299.8, 343.8 280.4 M288.3 345.7 C306.9 325.8, 322.5 304.5, 345.1 278.8 M302.3 343.1 C318.6 326.2, 334.9 304.4, 357.2 278.9 M301.4 345.3 C314.1 329.7, 329.7 313.4, 358.4 278.2 M312.2 344.3 C335.1 319.2, 357.8 294.5, 371.7 281.3 M312.3 345 C325.8 331.4, 338 316.8, 369.2 279.5 M326.8 343.3 C347.2 319.9, 367.2 294, 382.1 279.5 M324 345.4 C336.7 330.8, 349 317.9, 382.5 279.7 M334.6 346.7 C358.1 325.8, 374.7 301.6, 393.4 277.1 M337 346.1 C355.9 321.6, 376.5 299.4, 395 279.1 M349.9 343 C362.2 327.1, 376.8 312.7, 403.7 283.2 M349.2 344.2 C365.1 325.1, 382.6 308, 402.1 284.3 M360.6 345.8 C369.1 332, 382.5 321.6, 401.9 295.6 M359.6 345 C369.4 335.5, 377 325.4, 401.4 295.8 M373.3 342.8 C380.3 334.5, 391.6 324.2, 401.2 309 M371.5 345.2 C380.4 334.8, 388.2 325.8, 402.4 310.7 M385.9 344.1 C388.3 338.8, 394.7 329, 401.9 326.4 M384.4 344.6 C387.7 339.7, 393.3 334.4, 401.7 323.7"/><path class="sk-l3" d="M210.4 275.6 C245.9 280.1, 282.9 279, 385.9 278.1 M212.6 275.6 C248.9 276.6, 287 277, 387.1 276.6 M388 276 C394.4 277.5, 400.6 281.1, 401.7 288.8 M386.1 275.9 C397.7 275.6, 400.4 277.7, 402 287.9 M400.9 287.2 C397.8 299.6, 400.5 316.6, 399.1 336 M400 288.6 C399.2 303.2, 401 318.7, 400.7 334.2 M400 334 C400.3 341.2, 398.1 348, 387 345 M400.9 332.7 C400.9 340.5, 395 344.2, 387.2 346.7 M387.9 348.1 C345.1 343.9, 305.6 344, 214.2 344.3 M387.3 347 C328.2 346.1, 266.4 346, 212.3 346.2 M212 346 C202.8 346.4, 201.9 341, 199.2 335.5 M212.6 344.5 C205.8 345.7, 201.8 342.5, 201.5 333.2 M200.9 334.8 C201.2 325.6, 200 312.7, 201.6 286.4 M199.4 334.8 C201.1 320.5, 200.3 306.3, 199 289 M200 288 C202 279, 203.2 276.5, 214.2 275.3 M202.1 287.5 C201.1 280.8, 204.8 274.7, 213.9 275.9 M212 276 C212 276, 212 276, 212 276 M212 276 C212 276, 212 276, 212 276"/><text class="sk-t sk-b" x="300" y="305" font-size="20" text-anchor="middle">9.69 survive</text><text class="sk-t sk-cq" x="300" y="330.6" font-size="19.5" text-anchor="middle">expected</text><text class="sk-t sk-cbad sk-b" x="590" y="252" font-size="20" text-anchor="end">8 skipped</text><path class="sk-lbad" d="M441.6 206.5 C456.8 213.4, 474.3 218.4, 519.2 232.3 M441 209 C459.5 213.9, 478.5 219.2, 519.6 232.3"/><path class="sk-lbad" d="M520.1 232.6 C516.7 232.6, 514.7 233.7, 507.6 234.7 M519.7 232.1 C516.9 233.1, 513.6 233.6, 507.4 235.2"/><path class="sk-lbad" d="M519.7 232.2 C518.2 229.8, 516.8 228.8, 511.9 222.8 M519.8 231.8 C517.5 229.5, 514.9 226.3, 511.4 222.3"/><text class="sk-t" x="300" y="386" font-size="20" text-anchor="middle">plus 4 real tokens, one for each request:</text><text class="sk-t sk-b" x="300" y="416" font-size="21" text-anchor="middle">16 tokens in the pass</text></svg><figcaption>In short: of 20 guessed tokens in the toy, the engine checks the 12 most likely ones, and it expects 9.69 of them to survive.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 760 290" role="img" aria-label="Line chart from the toy: expected accepted tokens per millisecond rises, peaks at 16 verified tokens, and falls when the step time jumps."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Toy: expected tokens per millisecond as more draft tokens are verified</text><line class="grid" x1="70" y1="195.1" x2="670" y2="195.1"/><text class="t-tick" x="62.0" y="199.1" text-anchor="end">0.4</text><line class="grid" x1="70" y1="157.3" x2="670" y2="157.3"/><text class="t-tick" x="62.0" y="161.3" text-anchor="end">0.6</text><line class="grid" x1="70" y1="119.6" x2="670" y2="119.6"/><text class="t-tick" x="62.0" y="123.6" text-anchor="end">0.8</text><line class="grid" x1="70" y1="81.8" x2="670" y2="81.8"/><text class="t-tick" x="62.0" y="85.8" text-anchor="end">1.0</text><line class="grid" x1="70" y1="44.0" x2="670" y2="44.0"/><text class="t-tick" x="62.0" y="48.0" text-anchor="end">1.2</text><text class="t-tick" x="70.0" y="232.0" text-anchor="middle">4</text><text class="t-tick" x="190.0" y="232.0" text-anchor="middle">8</text><text class="t-tick" x="310.0" y="232.0" text-anchor="middle">12</text><text class="t-tick" x="430.0" y="232.0" text-anchor="middle">16</text><text class="t-tick" x="550.0" y="232.0" text-anchor="middle">20</text><text class="t-tick" x="670.0" y="232.0" text-anchor="middle">24</text><polyline class="l1" points="70.0,195.1 100.0,180.4 130.0,163.1 160.0,146.4 190.0,130.4 220.0,123.1 250.0,109.4 280.0,95.7 310.0,82.1 340.0,86.5 370.0,75.5 400.0,64.5 430.0,55.1 460.0,73.8 490.0,68.9 520.0,65.6 550.0,63.7 580.0,89.0 610.0,88.5 640.0,88.2 670.0,88.1"/><circle class="box-on" cx="430.0" cy="55.1" r="6"/><text class="t-title" x="430.0" y="43.1" text-anchor="middle">best: 16 tokens, 1.14</text><circle class="box-2" cx="670.0" cy="88.1" r="6"/><text class="t-note" x="662.0" y="108.1" text-anchor="end">verify all 5: 0.97</text><text class="t-muted" x="370.0" y="252.0" text-anchor="middle">tokens in the verification pass (4 requests x 1 real token + chosen draft tokens)</text><text class="t-muted" x="370.0" y="270.0" text-anchor="middle">Invented step-time curve and confidences; the steps in the curve are the CUDA-graph sizes.</text></svg><figcaption>In our toy, expected tokens for each millisecond peak when 16 tokens are verified; checking all 24 tokens is 15% lower than the peak. The step-time curve is invented.</figcaption></figure>

### The code

Algorithm 1 adds guesses one by one and stops at the first drop in throughput. Our toy shows the problem. At 12 tokens the value is 0.998, at 13 it falls to 0.975, and the best value, 1.141, comes later at 16. The early stop would miss it. So DeepInfer's C++ code scores one candidate for each graph size and keeps the best:

```cpp
// csrc/engine/mtp_varlen.hpp @ cdd32f0, lines 252-264, 271-275 and 330-333 (shortened)
            const int capped_q = std::min(target_q, local_max_q);
            while (local_q < capped_q) {
                cur_expected += acc_queue_for_bsz[local_q - num_seqs].first;
                ++local_q;
            }
            ...
            expected[i] = cur_expected;
            times[i] = baseline_ms + slope_ms * graph_size + sampler_ms;
        ...
                const double throughput = benefits[i] / costs[i];
                if (throughput > best_throughput) {
                    best_throughput = throughput;
                    best = i;
                }
        ...
        seqlens_q.assign(num_seqs, 1);
        for (int i = 0; i < best_bsz - num_seqs; ++i) {
            seqlens_q[acc_queue_for_seqs_q[i].second] += 1;
        }
```

Why did the paper stop early at all? The confidence of a later guess depends on the guess before it. If the engine looks at all of them and then decides how many to check, that choice can bend the output probabilities. Section 5.2 of the paper gives the way out, and the code follows it. The total number of checks comes from the confidences of two steps earlier. Only the sharing of that total between requests uses the newest ones. This relies on the CPU overlap of the next section: a comment in the code warns of a small dependency without it.

Two more details are in the code. The step-time curve is corrected while the engine runs, with a fitted slope and the measured sampler time. And the ranks can agree on one size, so that a rank with a small plan does not wait for a slow neighbour. That agreement is an option, `DEEPINFER_MTP_DP_SYNC_ALGORITHM` set to `simple` or `complex`. By default, each rank keeps its own choice.

### What DeepSeek measured

DeepSeek's own measurement is more modest than our toy. On the Open-PerfectBlend dataset with EP64 benchmark data, the Q&A reports these estimated numbers:

| Requests on each rank | Guesses checked for each request, fixed / variable | Tokens accepted, fixed / variable | Estimated tokens/s for each rank, fixed / variable | Gain |
|---:|---:|---:|---:|---:|
| 16 | 5 / 4.44 | 3.32 / 3.24 | 4,891 / 4,816 | −1.5% |
| 32 | 5 / 3.65 | 3.25 / 3.17 | 8,964 / 9,111 | +1.6% |
| 48 | 5 / 3.94 | 3.30 / 3.26 | 12,032 / 12,467 | +3.6% |
| 60 | 5 / 3.58 | 3.30 / 3.21 | 13,730 / 14,466 | +5.4% |
| 72 | 5 / 3.24 | 3.29 / 3.12 | 14,962 / 15,961 | +6.7% |
| 96 | 5 / 3.24 | 3.30 / 3.15 | 16,817 / 18,660 | +11.0% |

The pattern matches the theory. At light load, the variable plan even loses a little. At heavy load, skipping weak guesses makes each step faster, and that gains more than the lost guesses cost. The feature is off by default; the README tells you to set `DEEPINFER_ENABLE_MTP_VARLEN=1`.

The other two engines now have the same idea. vLLM v0.36.0 has `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py`, which scores each draft slot by "its survival probability". It is behind `enable_adaptive_verification`, off by default and for DSpark only. SGLang v1.0.1 has a planner for it in `python/sglang/srt/speculative/dspark_components/dspark_planner.py`. We read these files but did not compare the three planners line by line.

## Hiding the CPU work

A decode step on a big model can take only a few tens of milliseconds. The CPU work around it (choose the batch, prepare inputs, read back tokens, check stop conditions) is not free. If the GPU waits for the CPU at every step, those milliseconds add up.

<figure class="fig"><svg viewBox="0 0 760 292" role="img" aria-label="Two timelines: without overlap the GPU waits while the CPU schedules and post-processes; with overlap the CPU work for neighbouring steps runs while the GPU computes."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Asynchronous ("zero-overhead") scheduling hides the CPU work</text><text class="t-title" x="20.0" y="52.0" text-anchor="start">Without overlap</text><text class="t-tick" x="110.0" y="82.0" text-anchor="end">CPU</text><rect class="box-2" x="120.0" y="62.0" width="57.0" height="30.0" rx="4"/><text class="t-tick" x="148.5" y="82.0" text-anchor="middle">sched N</text><rect class="box-2" x="320.0" y="62.0" width="57.0" height="30.0" rx="4"/><text class="t-tick" x="348.5" y="82.0" text-anchor="middle">post N</text><rect class="box-2" x="380.0" y="62.0" width="57.0" height="30.0" rx="4"/><text class="t-tick" x="408.5" y="82.0" text-anchor="middle">sched N+1</text><rect class="box-2" x="580.0" y="62.0" width="57.0" height="30.0" rx="4"/><text class="t-tick" x="608.5" y="82.0" text-anchor="middle">post N+1</text><text class="t-tick" x="110.0" y="118.0" text-anchor="end">GPU</text><rect class="box-1" x="180.0" y="98.0" width="137.0" height="30.0" rx="4"/><text class="t-tick" x="248.5" y="118.0" text-anchor="middle">forward + sample N</text><rect class="box-1" x="440.0" y="98.0" width="137.0" height="30.0" rx="4"/><text class="t-tick" x="508.5" y="118.0" text-anchor="middle">forward + sample N+1</text><text class="t-muted" x="380.0" y="146.0" text-anchor="middle">GPU idle here</text><text class="t-title" x="20.0" y="178.0" text-anchor="start">With overlap (the default of an engine that decodes)</text><text class="t-tick" x="110.0" y="208.0" text-anchor="end">CPU</text><rect class="box-2" x="120.0" y="188.0" width="57.0" height="30.0" rx="4"/><text class="t-tick" x="148.5" y="208.0" text-anchor="middle">sched N</text><rect class="box-2" x="184.0" y="188.0" width="57.0" height="30.0" rx="4"/><text class="t-tick" x="212.5" y="208.0" text-anchor="middle">post N-1</text><rect class="box-2" x="244.0" y="188.0" width="63.0" height="30.0" rx="4"/><text class="t-tick" x="275.5" y="208.0" text-anchor="middle">sched N+1</text><rect class="box-2" x="324.0" y="188.0" width="57.0" height="30.0" rx="4"/><text class="t-tick" x="352.5" y="208.0" text-anchor="middle">post N</text><rect class="box-2" x="384.0" y="188.0" width="63.0" height="30.0" rx="4"/><text class="t-tick" x="415.5" y="208.0" text-anchor="middle">sched N+2</text><text class="t-tick" x="110.0" y="244.0" text-anchor="end">GPU</text><rect class="box-1" x="180.0" y="224.0" width="137.0" height="30.0" rx="4"/><text class="t-tick" x="248.5" y="244.0" text-anchor="middle">forward + sample N</text><rect class="box-1" x="320.0" y="224.0" width="137.0" height="30.0" rx="4"/><text class="t-tick" x="388.5" y="244.0" text-anchor="middle">forward + sample N+1</text><rect class="box-1" x="460.0" y="224.0" width="137.0" height="30.0" rx="4"/><text class="t-tick" x="528.5" y="244.0" text-anchor="middle">N+2</text><text class="t-muted" x="20.0" y="280.0" text-anchor="start">While the GPU runs step N, the CPU finishes step N-1 and then prepares step N+1.</text></svg><figcaption>Without overlap the GPU idles while the CPU post-processes one step and schedules the next. With overlap the CPU does that work for neighbouring steps while the GPU runs.</figcaption></figure>

DeepInfer calls its fix "zero-overhead scheduling". It is on by default for the `NORMAL` and `COMPLETION` engine types, the two that decode. The worker's main function lays the order out in its docstring:

```python
# deepinfer/worker/worker.py @ cdd32f0, lines 97-103
        """The unified entry for model execution: every step (prompt/decode, ZOS on/off,
        placeholder) goes through this Forward-Post_process-Sample round.
          1. Forward current step (main model)
          2. Post-process previous step
          3. Sample current step
          4. Post-process current step: in place for non-ZOS steps;
             ZOS steps defer it to the next step to overlap with forward
```

The catch is that the CPU schedules step N+1 before it knows how many tokens step N accepted. With speculative decoding that number is different for each request. So the CPU makes an optimistic plan, and a small GPU kernel corrects the sequence lengths once the real counts exist.

Since the update of 28 November 2026, prefill steps overlap in the same way. The Q&A of 3 November credited the idea to "existing implementations (SGLang, NanoFlow)"; the current text no longer has that line. vLLM has the same idea as `AsyncScheduler` (`vllm/v1/core/sched/async_scheduler.py`), and SGLang calls it the overlap scheduler.

## The prefix cache lives outside the engine

Many requests start with the same tokens: a system prompt, a shared document, the earlier turns of a chat. Reusing the KV cache for that shared start is called prefix caching.

The vLLM engine hashes each full block of tokens together with the hash of the block before it. It then looks blocks up in a table, and this is on by default (`enable_prefix_caching: bool = True` in `vllm/config/cache.py`). SGLang keeps a radix tree of token sequences (`RadixCache` in `mem_cache/radix_cache.py`). Both do this inside the engine, in GPU memory, with host and disk tiers that you can add.

DeepInfer's engine has no prefix cache of its own. We searched for hash tables and trees and found none. What it has is a `fork_seq` call: given a sequence whose prefix is already computed, it creates a new sequence that shares those blocks. It pins the shared blocks, copies the partly filled last block, and clones the state slot. The benchmark script uses it to build many requests over one shared context.

In production, the prefix cache is a separate service, and the V4.1 report describes its two halves.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression · §3.2.1 · page 19
> [![Page 19 of the V4.1 report: EPD disaggregation, and the persistent KV cache that no longer stores sliding-window KV, which instead goes to a memory pool made from 10% of each machine's DRAM.](/img/deepseek/papers/p9-v41-swa.png)](/img/deepseek/papers/p9-v41-swa.png)
>
> **What it says:** V4.1 uses "Encoder–Prefill–Decode (EPD) disaggregation". Its persistent cache "no longer stores SWA KV"; that part goes to "a distributed memory pool provisioned from 10% of the host DRAM", and global KV stays for at least 72 hours.
>
> **What it means:**
>
> V4.1 keeps two kinds of memory about the past. The global KV is compressed and small, and it is worth keeping for days because users come back to the same long documents. The sliding-window KV covers only the last 128 tokens of each layer, and it is useless once a conversation moves on.
>
> So DeepSeek stores them in different places with different lifetimes. This choice shapes the open engine directly. Inside DeepInfer the two kinds live in two separate GPU pools: the paged blocks and the fixed state slot.

The Q&A gives more detail. The Entrypoint matches prefixes by "a hash-chain prefix match over metadata only". Block KV lives on a dedicated SSD cluster that runs 3FS, DeepSeek's distributed file system, so any prefill machine can hit any prefix. Sliding-window KV stays in the host memory of the machine that made it. The store keeps about 100 PiB, with a time-to-live of 3 days for agent traffic and 7 days for chat.

The reason for this split is load balancing. If the cache sits on the prefill GPU, a request should go to the machine that holds its prefix, but that machine may be busy. With a shared store, any machine can serve any request.

> [!TIP] In production
> Both open engines can also use 3FS for KV storage: vLLM has a connector under `vllm/distributed/kv_transfer/kv_connector/v1/hf3fs/`, and SGLang has a storage backend under `mem_cache/storage/hf3fs/`. If you want DeepSeek's design of "KV on a shared SSD cluster", those are the open paths today. Check V4.1 first: vLLM's connector demands the same cache shape for every layer.

### Rebuilding the window after a hit

One problem is special to V4.1. A prefix hit restores the compressed block KV, but the sliding-window state may be missing. Exact repair is expensive, because each layer looks 128 tokens back into the layer below. Over $$L$$ layers that adds up to $$L \times 128$$ tokens, so 20 layers need $$20 \times 128 = 2{,}560$$ tokens. The answer is "SWA bounded replay": compute only a short tail again, with attention cut off at the start of that piece.

There are two uses. On the encoder side (layers 0 to 19), replay repairs the window after a prefix hit without one. The hit becomes one block shorter, and those 128 tokens run again. On the decoder side (layers 20 to 39), it runs at every prefill: those layers see only the tail of the prompt, because their global KV is made from the encoder's output. The README sets the decoder tail to 140 tokens, a little more than the 128-token window.

The result is an approximate window, at a fixed cost. The Q&A says the decoder-side version alone is "nearly halving total prefill computation". The decoder side is controlled by `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact` and `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140`, and it is off by default. SGLang has matching flags for both sides, `--enable-encoder-swa-bounded-replay` and `--enable-decoder-swa-bounded-replay`. The vLLM V4.1 package has a `decoder_replay_layers.py` file. We did not trace how close they are.

## Split prefill and decode: hooks, but no wires

The engine is ready for split serving, but the wiring is missing. `EngineType` has three values: `NORMAL` (both), `PROMPT` (prefill only) and `COMPLETION` (decode only). The scheduler has a `prompted` queue for sequences that arrive from a prefill engine with their KV already filled.

The transfer itself is a set of empty methods. In `llm_engine.py`, functions such as `init_pd_split`, `send_processed_prompts`, `do_save_kvcache` and `pe_do_save_kvcache` have bodies that are only a docstring, "虚函数" (virtual function). DeepSeek's internal subclass fills them in. You would have to write your own.

vLLM and SGLang both ship working transfer paths. vLLM has KV connectors for NIXL, Mooncake, LMCache, 3FS and others under `vllm/distributed/kv_transfer/kv_connector/v1/`. SGLang has a `disaggregation/` module with `prefill.py`, `decode.py` and back ends for Mooncake, NIXL, Mori and Ascend. For anyone who needs split serving today, this is the clearest gap.

## What changed after the release

DeepInfer did not stand still after 20 October. The README has a news entry dated 28 November 2026, and the commit of 1 December carries the code for it. Four changes matter for this page.

The first is Ascend. The entry lists "systematic optimizations for Ascend 950DT NPUs": "fused attention, Mega Gate, Mega-MHC", batch-invariant inference and deterministic sampling. The README now has benchmark charts for Ascend 950 too.

The second is the runtime. The entry says the engine now captures "target sampling and verification in device graphs", and that prefill post-processing overlaps with model execution. That is the CPU overlap from the section above, now on both kinds of step.

The third is a rule we met on the page before: the spare places of a sliding-window ring went from 6 to 16. The fourth is in the Q&A. Its revenue figure changed from one number to two, one for each kind of chip. The section on DeepSeek's reports below gives them.

The engine also depends on libraries that DeepSeek published in the same months. They are DeepJIT, DeepSelect, deepseek-recipe and the two Ascend kernel libraries. [The page under the late-2026 models](deepseek-late-2026-kernels-chips-and-sandboxes.md#the-ports-to-huawei-ascend) explains the kernels.

## Numbers, kernels and the rest

### Precision

The Q&A lists where 4-bit numbers are used. The main KV cache uses blocks of 16 values with an E4M3 scale. The indexer keys and the routed-expert weights use MXFP4, blocks of 32 with a power-of-two scale. Activations entering the expert layers are FP8, so the expert products run as FP8 × FP4. The sliding-window cache stays in FP8.

### Kernels

DeepInfer pins six kernel libraries as git submodules: FlashMLA, DeepGEMM, DeepEP and DeepSelect for NVIDIA, with DeepEP-Ascend and DeepGEMM-Ascend replacing the middle two on Ascend. TileKernels comes in as a Python package. A search of the imports shows where each is used.

| Library | What DeepInfer uses it for |
|---|---|
| FlashMLA | `flash_mla_sparse_fwd` and `flash_mla_with_kvcache`, the attention kernels |
| DeepGEMM | Mega MoE, FP8 × FP4 grouped GEMMs, the indexer's paged MQA logits, the fused mHC kernel |
| DeepEP | expert dispatch and combine, context parallelism, and buffers for Engram, the model's lookup table, which is split over the ranks |
| DeepSelect | top-k selection for the indexer and the sampler |
| TileKernels | quantization, mHC and Engram kernels |
| TileLang (in-tree) | 24,020 lines: sampler, cache stores, metadata preparation, the expert-balancing plan, DSpark scheduling on GPU |
| XGrammar | structured output |

The engine also sets a cache folder for DeepJIT, the JIT runtime that the vendor kernels share. The Q&A adds that the public FlashMLA lacks "one hand-tuned SASS optimization" of the internal version. That makes the public decoding kernel 5 to 10% slower, while end-to-end speed is within 5%.

### CUDA graphs

Decode steps run through captured CUDA graphs. By default, graph sizes are 1, 2, 4, then every 8 tokens up to the maximum; the benchmark script uses steps of 32.

### Determinism

Two features are rare in serving engines. With `DEEPINFER_BATCH_INVARIANT=1`, a request's result does not depend on which other requests share its batch. With that flag, variable-length verification off and a fixed `seq_seed`, sampling becomes deterministic. SGLang also has batch-invariant operations (`python/sglang/srt/batch_invariant_ops/`), but not for this model. Its V4.1 page says the output is "not bitwise stable across batch composition today".

## What DeepSeek reports

All numbers in this section are DeepSeek's own. We could not reproduce any of them.

The README shows four charts for V4.1-Flash at a context of 131,072 tokens, the length of our request.

But the requests are not independent. On each rank, the script makes one random prompt and copies it for all requests. They share the cache blocks of its first 126,976 tokens. Only the last 4,096 are computed for each request, and the prefill charts count only those. So 256 requests on a rank start with about 1 GiB of blocks, not the 27.8 GiB that separate prompts would need. Each setup runs inside one scale-up domain, a group of chips with fast direct links. The SM100 charts use 4 GPUs for prefill and 64 for decode. The Ascend 950 charts use 8 NPUs for prefill and 64 for decode. We read the points off the charts of commit `cdd32f0`, so the values below are approximate:

| Chart | Setup | Smallest batch | Largest batch |
|---|---|---|---|
| Prefill, SM100 | EP4 DP4, 384 + 32 experts, decoder bounded replay of 140 tokens | 4,096 tokens on each rank: about 69,000 tokens/s for each GPU, about 60 ms for each step | 65,536 tokens on each rank: about 88,000 tokens/s for each GPU, about 745 ms for each step |
| Decode, SM100 | EP64 DP64, 384 + 64 experts, 3 draft tokens, 75% assumed acceptance | 8 requests on each rank: about 2,800 tokens/s for each GPU, about 352 tokens/s for each user | 256 requests on each rank: about 27,700 tokens/s for each GPU, about 108 tokens/s for each user |
| Prefill, Ascend 950 | EP8 DP8, 384 + 32 experts, decoder bounded replay of 140 tokens | 2,048 tokens on each rank: about 25,700 tokens/s for each NPU, about 80 ms for each step | 32,768 tokens on each rank: about 31,800 tokens/s for each NPU, about 1,030 ms for each step |
| Decode, Ascend 950 | EP64 DP64, 384 + 64 experts, 3 draft tokens, 75% assumed acceptance | 8 requests on each rank: about 2,650 tokens/s for each NPU, about 332 tokens/s for each user | 256 requests on each rank: about 9,950 tokens/s for each NPU, about 39 tokens/s for each user |

"EP4 DP4" means the experts are spread over 4 GPUs and there are 4 data-parallel ranks. "384 + 32 experts" means the 384 routed experts of the model plus 32 spare copies for the balancer.

The decode charts need one more equation, because their throughput is computed and not counted. A step emits one real token for each request, plus the guesses that survive.

$$
\tau = 1 + k \cdot a, \qquad \text{tokens/s for each GPU} = \mathrm{SPS} \times R \times \tau
$$

$$k$$ is the number of draft tokens and $$a$$ is the average chance that a drafted token survives, over all $$k$$ positions. It is the mean of the $$a_{r,j}$$ from before, not of the confidences $$c$$. So $$k \cdot a$$ is their sum, and this is the same $$\tau$$ for one request. $$\mathrm{SPS}$$ is the measured number of steps for each second, and $$R$$ is the number of requests on the rank. Each rank here is one GPU; with context parallelism, divide by the GPUs in a rank.

A small case first: with $$k = 2$$ and $$a = 0.5$$, a step gives $$\tau = 1 + 2 \times 0.5 = 2$$ tokens. The charts use $$k = 3$$ and $$a = 0.75$$, so $$\tau = 1 + 3 \times 0.75 = 3.25$$. Check the last SM100 point: about 108 tokens/s for each user means $$108 / 3.25 = 33$$ steps for each second. Then $$33 \times 256 \times 3.25$$ is about 27,500 tokens/s, close to the point we read.

> [!WARNING]
> The acceptance rate of 75% is an input, not a measurement. The examples README says the decode curves use "an assumed 75% per-token draft acceptance ... not a measured acceptance rate". The benchmark script goes further and prints throughput as if every draft token were accepted, which it calls "full-acceptance accounting". The script also forces a balanced load on the experts and uses random Engram lookups. Real traffic with lower acceptance or worse balance would give lower numbers.

The Q&A adds system-level figures. One cluster serves 155 trillion tokens in a day. At the off-peak price, revenue for each accelerator-hour is US$47.5 for SM100 and US$17.6 for the Ascend 950DT setup. The version of 3 November gave one figure, US$38 for each GPU-hour. The Q&A also says load balancing reaches "roughly 80% of a perfectly balanced offline benchmark".

For scale, the February 2025 write-up for V3 and R1 reported 608 billion input tokens and 168 billion output tokens in one day, on H800s. The two are not measured the same way, so do not divide one by the other.

## Side by side

| | DeepInfer (cdd32f0) | vLLM (v0.36.0) | SGLang (v1.0.1) |
|---|---|---|---|
| Models | DeepSeek-V4.1-Flash only | many architectures, DeepSeek V2 to V4.1 among them | many architectures, DeepSeek V2 to V4.1 among them |
| Hardware | NVIDIA SM100, Huawei Ascend 950 | CUDA, ROCm, XPU and CPU in the main tree; TPU through a separate package | NVIDIA and AMD GPUs, Ascend NPUs and others |
| API | offline Python `LLM.generate` | OpenAI-compatible server and offline `LLM` | OpenAI-compatible server, offline `Engine`, more front ends |
| Scheduler | C++; each step all prefill or all decode, chosen by a vote of the ranks; prompts first in, first out | Python; one token budget, mixed prefill and decode, chunked prefill on by default; FCFS or priority | Python; separate prefill and decode batches, mixing as an option; several cache-aware policies |
| Async CPU/GPU overlap | yes ("zero-overhead"), on for engines that decode | yes (`AsyncScheduler`) | yes (overlap scheduler) |
| KV layout | fixed 128-token blocks plus a fixed state slot for each sequence, written for V4.1 | blocks, with one manager for each attention type | pages, with pools for each model family |
| Prefix cache | none in the engine; production uses an external 3FS store | hashed blocks, on by default | radix tree |
| Split prefill/decode | engine roles and empty hooks; transfer not released | KV connectors (NIXL, Mooncake, LMCache, 3FS, ...) | `disaggregation/` (Mooncake, NIXL, Mori, Ascend) |
| Parallelism | DP attention + EP, context parallelism as an option, no TP | TP, PP, DP, EP, context parallelism | TP, PP, DP attention, EP, context parallelism |
| Expert balancing | built in as GPU kernels; plan interval 0 by default | EPLB, off by default | EPLB, behind `--enable-eplb` |
| Speculative decoding | DSpark; confidence-scheduled lengths behind a flag | DSpark, EAGLE, n-gram, others; adaptive verification for DSpark behind a flag | DSpark, EAGLE, n-gram, others; a DSpark planner |
| Licence | Apache-2.0 | Apache-2.0 | Apache-2.0 |
| Maturity | v0.1.0 "Beta", first commit 20 October 2026, used in DeepSeek's production by its README | many releases, wide community | many releases, wide community |

vLLM and SGLang are general engines: they must serve hundreds of models on many kinds of chip. DeepInfer serves one model on two.

## When to choose which

<figure class="fig sketch"><svg viewBox="0 0 600 450" role="img" aria-label="A balance with two pans. Left, what DeepInfer gives: a C++ scheduler, the 890-byte cache, expert balancing and DSpark. Right, what you must add: a server, a KV store, load balancers and the transfer from prefill to decode."><path class="sk-l0 sk-thick" d="M298.5 59.1 C301.9 128.1, 300.6 195.9, 298.9 399.1 M299.6 59.9 C300.5 178.6, 301.6 297.4, 300 399.5"/><path class="sk-l0 sk-thick" d="M70.4 96.9 C161.7 89.9, 254.8 86.3, 529.8 76.6 M69.9 95.5 C240.9 87, 411.1 80.4, 530.2 75.5"/><path class="sk-f0" d="M240 400L360 400L300 368Z"/><path class="sk-l0" d="M239.7 400.7 C265.2 398.6, 286.9 400.8, 360.9 399.5 M240.2 400.4 C287 399.4, 335 400.4, 360.9 400.9 M362 400.3 C340.7 387.6, 317.3 378.5, 300.6 368.2 M360.7 400.9 C346.9 393.9, 333.1 387, 299.6 367.1 M301.6 365.9 C281.1 377.7, 260.2 392.1, 240.6 400.4 M299.5 368.8 C276.1 379.9, 253 391.7, 240.5 400.4"/><text class="sk-t sk-c3 sk-b" x="150" y="40" font-size="22" text-anchor="middle">DeepInfer gives</text><text class="sk-t sk-cbad sk-b" x="450" y="40" font-size="22" text-anchor="middle">you must add</text><path class="sk-l0" d="M148.4 91.6 C148.9 99, 150.7 103.2, 147.9 120.1 M150.6 91.6 C149.6 96.6, 150.1 102.5, 149.1 118.6"/><path class="sk-l0" d="M451.6 78.5 C450.8 86.1, 452.3 91.5, 449.2 106.3 M451 81 C450.7 87.2, 450.9 93, 449.6 106.3"/><path class="sk-f3" d="M42 120L258 120Q270 120 270 132L270 156Q270 168 258 168L42 168Q30 168 30 156L30 132Q30 120 42 120Z"/><path class="sk-l3" d="M42.3 121.5 C83.4 121.4, 127.7 122.6, 258.5 118.8 M41.2 120.2 C97.6 120.3, 152.7 119.5, 258 120 M258 120 C265.4 120.5, 271.1 123.1, 268 130.8 M258.8 119.4 C265.5 118, 272 123.8, 267.9 130.3 M271.5 132.4 C268.3 140.3, 268.1 151.1, 270.3 157.9 M269.8 133 C270.5 137.6, 270.5 143.2, 270.2 156.4 M270 156 C269.9 164.4, 267.2 170, 257.3 166.4 M270.6 154.9 C270.6 165.7, 264.3 169.4, 256.5 167.3 M259.1 167.5 C198.1 168.9, 137.5 167.5, 43.9 167.4 M258.3 168.8 C210.9 168, 164.3 168.4, 42.5 168.4 M42 168 C33.9 168.9, 31.9 164.1, 31.2 156.4 M40.5 166.6 C31.6 166.1, 28.6 164.1, 29.2 155.5 M28.9 154.8 C31.4 145.8, 28.1 137.6, 27.9 131.4 M30.9 155.9 C29.3 149.4, 30.4 140.3, 30.4 132.5 M30 132 C28.4 124.1, 35.3 121.9, 43.3 118.7 M28.6 130 C30.8 122.4, 36.5 118.9, 40.7 120.4 M42 120 C42 120, 42 120, 42 120 M42 120 C42 120, 42 120, 42 120"/><text class="sk-t" x="150" y="150.8" font-size="20" text-anchor="middle">C++ scheduler</text><path class="sk-f3" d="M42 176L258 176Q270 176 270 188L270 212Q270 224 258 224L42 224Q30 224 30 212L30 188Q30 176 42 176Z"/><path class="sk-l3" d="M41.2 176.5 C85.1 173.6, 129.1 175.9, 259.6 177.1 M41.6 175.5 C101.7 177.5, 161.1 176.2, 258.4 175.8 M258 176 C268.1 176, 271.4 178.1, 268.4 188 M258 175.2 C266.9 175.7, 270.2 180.8, 268.3 185.6 M271.8 189 C270.7 193.3, 271.2 199.7, 268.7 213.9 M270.8 187 C269.3 197.2, 269.5 206.3, 271 211.4 M270 212 C271.9 218.7, 266.8 223.8, 257.4 224.3 M270.5 213.2 C267.9 218.3, 266.4 224.5, 258.7 222.6 M257.7 224.3 C192.3 221.9, 124.1 223.5, 43.9 223.8 M257.7 224.8 C203.6 225, 150.8 224.5, 41.7 224.5 M42 224 C34.4 223, 31.8 218.5, 30 211.9 M41.6 222.7 C32 226.4, 29.5 219.9, 30.7 214.2 M27.9 212 C29.3 205.3, 31.7 197.3, 28.3 187.9 M29.4 212.5 C29.8 205.7, 29.8 200.5, 29.9 187.2 M30 188 C28.8 180.6, 31.9 174.2, 40.6 176.6 M29 189.7 C30.7 182.3, 34.8 177.6, 44.2 174.2 M42 176 C42 176, 42 176, 42 176 M42 176 C42 176, 42 176, 42 176"/><text class="sk-t" x="150" y="206.8" font-size="20" text-anchor="middle">890-byte cache</text><path class="sk-f3" d="M42 232L258 232Q270 232 270 244L270 268Q270 280 258 280L42 280Q30 280 30 268L30 244Q30 232 42 232Z"/><path class="sk-l3" d="M40.1 231.5 C86.7 230.8, 126.7 234.1, 256.9 231.5 M41.9 232.7 C105.8 234.8, 171.3 234.8, 258.8 231.6 M258 232 C266.4 231.5, 271.7 237.5, 268.8 245.2 M257.1 231 C268.3 233.5, 268.5 237.8, 268.8 245.9 M272.1 245.6 C268.6 250.7, 269.8 252.6, 271.4 269.9 M269.6 243.1 C269.7 251.9, 270 259.8, 269.6 268.7 M270 268 C269.5 277.5, 266.3 282, 257.5 282.2 M270.3 267.1 C270.3 275.9, 263.5 279.6, 255.9 277.9 M256.4 281.1 C186.6 279.9, 114.6 280.7, 43.9 280.3 M257.2 280.8 C196.4 281.9, 135.4 280.7, 42.7 280.6 M42 280 C35 281.5, 31.8 277.2, 28.9 267.4 M42.8 278.8 C32.5 281.6, 30.5 275.7, 32.1 267.8 M31.3 269.2 C32.3 260.4, 31.5 257, 28.7 244.4 M30.1 266.9 C30.3 259.4, 29.1 251.1, 29.5 244.1 M30 244 C29.2 237.2, 32.9 231, 42.4 230.1 M29.4 245 C30.5 237.1, 33.1 231.2, 42.6 232.9 M42 232 C42 232, 42 232, 42 232 M42 232 C42 232, 42 232, 42 232"/><text class="sk-t" x="150" y="262.8" font-size="20" text-anchor="middle">expert copies</text><path class="sk-f3" d="M42 288L258 288Q270 288 270 300L270 324Q270 336 258 336L42 336Q30 336 30 324L30 300Q30 288 42 288Z"/><path class="sk-l3" d="M42.8 286.5 C84.4 291.8, 128 288.5, 258.1 289.8 M42.3 288 C111.7 287, 179.7 286.5, 257.3 287.3 M258 288 C264.7 287, 271.9 292.5, 269.2 298 M256.3 286.7 C264.7 286.1, 271.8 289.8, 269.2 301.1 M268 302.2 C270.9 308.5, 268.4 315.2, 269.8 325.8 M270.6 299.3 C270.6 306.7, 271.2 313.2, 270.5 323.7 M270 324 C271.5 331.9, 265.9 335.7, 257.7 335.7 M270.2 325.4 C267.6 333.5, 265.7 334.6, 258.1 338.2 M258.8 337.8 C180.8 332.9, 105 333, 43.9 336.7 M258.6 336.8 C189.1 336.9, 120 336.8, 41.9 336.7 M42 336 C35.5 335.5, 31.8 331.6, 32.1 322.9 M44 334.9 C32.9 336.8, 31.4 331.5, 28.4 326.5 M30.3 322 C30.3 319.9, 30.7 312.3, 29.1 300.9 M30.8 323.5 C30.9 317.9, 30.6 311.3, 29.1 300.9 M30 300 C29.6 293.7, 33.9 287.7, 44.1 288 M29.8 300.3 C30.4 292, 36.5 289.8, 41 286.7 M42 288 C42 288, 42 288, 42 288 M42 288 C42 288, 42 288, 42 288"/><text class="sk-t" x="150" y="318.8" font-size="20" text-anchor="middle">DSpark checks</text><path class="sk-fbad" d="M342 108L558 108Q570 108 570 120L570 144Q570 156 558 156L342 156Q330 156 330 144L330 120Q330 108 342 108Z"/><path class="sk-lbad" d="M341.7 109.4 C386.1 108, 429.4 105.8, 559.3 108.3 M342.6 107.3 C415.8 108.2, 490 109.1, 557.7 107.1 M558 108 C567.4 106.4, 567.8 111.5, 569.6 119.1 M559.9 106.5 C566.1 107.9, 570.1 110.9, 569.7 120.3 M568.3 118.3 C568.8 125.6, 571.5 132.2, 568.2 145.8 M569.4 119.5 C568.8 125.5, 569.5 130.7, 569.1 144.9 M570 144 C569.1 150.3, 565.4 157.9, 557.8 157.5 M570.1 143.3 C570 150.1, 567.9 153.7, 560.3 157.5 M557.5 154.8 C475 158.7, 395.5 158, 343.9 157.1 M558 156.8 C481.8 157.8, 404.6 157, 341.1 156.8 M342 156 C336.1 158, 331.8 149.9, 330.9 142.4 M340.7 154.9 C333.3 156.1, 332.3 151.3, 329.8 144.2 M329.3 143.2 C328.3 134.2, 329.8 126.4, 329.4 121.4 M329.3 144.2 C329.2 135.7, 330 125.9, 330.9 119.6 M330 120 C330 109.9, 334.9 108.4, 341.5 109.9 M330.3 119.6 C330.2 110.8, 334.8 107.4, 344.5 109.4 M342 108 C342 108, 342 108, 342 108 M342 108 C342 108, 342 108, 342 108"/><text class="sk-t" x="450" y="138.8" font-size="20" text-anchor="middle">a server</text><path class="sk-fbad" d="M342 164L558 164Q570 164 570 176L570 200Q570 212 558 212L342 212Q330 212 330 200L330 176Q330 164 342 164Z"/><path class="sk-lbad" d="M340.6 164.4 C383.8 165.2, 427 164, 556.6 162.7 M342.9 164.5 C419.9 165.5, 498.3 165.8, 558.1 164.8 M558 164 C565.7 161.9, 568.1 166.5, 569.9 176.3 M559 162.3 C567.5 165.6, 568.4 167.9, 570.1 175.5 M568.6 174.9 C571.2 183, 570.1 185.2, 571 201.8 M570.4 175.7 C569.8 185, 570.7 195.9, 570 199.9 M570 200 C571.1 209.1, 565 211.7, 557.9 211 M569.9 201.6 C572.4 207.7, 565 213.8, 557.4 212.9 M556.1 211.5 C516.2 211.7, 472.3 210.3, 343.9 213.6 M557.5 212.8 C474.5 212.8, 391.1 213.1, 342.2 213 M342 212 C332.2 212, 331.7 208.7, 329.7 197.9 M341.9 211 C333.7 211.3, 328.2 207.1, 331.2 197.8 M328.3 200.3 C330.6 193.7, 329 181.6, 329.8 177.9 M330 200.8 C329.7 194.2, 329.3 186.1, 330.4 176.5 M330 176 C330.5 166.5, 336 165.1, 343.3 163.4 M330.7 174.9 C330.1 165.6, 333.1 166, 342.9 163.2 M342 164 C342 164, 342 164, 342 164 M342 164 C342 164, 342 164, 342 164"/><text class="sk-t" x="450" y="194.8" font-size="20" text-anchor="middle">a KV store</text><path class="sk-fbad" d="M342 220L558 220Q570 220 570 232L570 256Q570 268 558 268L342 268Q330 268 330 256L330 232Q330 220 342 220Z"/><path class="sk-lbad" d="M343.4 219.4 C385.5 217.4, 428.4 217.3, 557.7 221 M341.4 219.8 C425.9 217.7, 508.6 217.5, 558.5 220.5 M558 220 C564 221.8, 568.4 226, 570.3 233.5 M558.2 218.1 C563.9 218.3, 571.7 224.9, 570.6 230.8 M568.9 231.5 C569.1 240.8, 568.7 247.7, 569.3 257.8 M569.2 231.8 C570.1 239.8, 569 249.4, 570.8 255 M570 256 C568.7 263.4, 564.5 269.9, 558 268.9 M569.8 255.5 C569.7 265.3, 567.2 268.9, 559.6 268.2 M558.6 268.3 C510.4 269.7, 462.8 271.3, 343.9 266.1 M558.9 268.8 C510.4 269.8, 462.1 269.3, 341.3 267.1 M342 268 C332.7 266.1, 331.7 263, 328.5 257.7 M343 267.1 C334.2 266.5, 329.2 262.9, 327.6 256.5 M331.7 257.5 C328.6 248.8, 328.2 241.3, 330.2 230 M330.7 255.2 C329.6 247.9, 330.2 236.7, 330 231.1 M330 232 C330.9 223, 332.6 221.8, 340.6 221.4 M331.1 230.2 C329.9 225.5, 336.4 219.6, 341.3 221.9 M342 220 C342 220, 342 220, 342 220 M342 220 C342 220, 342 220, 342 220"/><text class="sk-t" x="450" y="250.8" font-size="20" text-anchor="middle">load balancers</text><path class="sk-fbad" d="M342 276L558 276Q570 276 570 288L570 312Q570 324 558 324L342 324Q330 324 330 312L330 288Q330 276 342 276Z"/><path class="sk-lbad" d="M342.3 274.4 C387.1 274.5, 429.7 275.5, 558.9 275.5 M341.7 275.1 C386.8 275, 430.5 276.1, 558.9 276.3 M558 276 C566.7 277.3, 568.6 281, 570.7 286.3 M557.3 273.8 C565.3 276, 570 282, 571 286 M569.2 288.1 C571.4 293.8, 571.8 300.7, 572.1 313.8 M570.2 288 C568.9 294.6, 570.2 302.9, 569.4 312.2 M570 312 C570.7 317.8, 564.1 323.7, 558.2 322.4 M569.6 313.7 C572.1 317.9, 564.3 323.9, 556.7 323.5 M557.3 325 C504.6 322.7, 449.4 323.5, 343.9 322.6 M558.4 324.7 C503.1 326.7, 446.7 325.5, 342.4 323.3 M342 324 C333.3 324.6, 331.7 321.8, 331.7 313.2 M344.2 323.1 C334.6 321.7, 330.1 318.7, 329 310.1 M330.7 310.3 C331.6 303.9, 332.4 301, 330.6 286.5 M329.3 311.9 C330.1 304.2, 329.6 299.1, 329.6 288 M330 288 C331.3 279.6, 333.6 274.1, 342.4 274.9 M331.6 289.9 C329.8 280.3, 334.7 278.3, 339.7 275.7 M342 276 C342 276, 342 276, 342 276 M342 276 C342 276, 342 276, 342 276"/><text class="sk-t" x="450" y="306.8" font-size="20" text-anchor="middle">P to D transfer</text><text class="sk-t sk-cq" x="300" y="436" font-size="19.5" text-anchor="middle">hard to design on the left, a service on the right</text></svg><figcaption>In short: DeepInfer gives you the parts that are hard to design. You must add the four parts that make it a service.</figcaption></figure>

**Choose vLLM or SGLang** if you want to serve DeepSeek models today as an online service. You get an HTTP API, a prefix cache and split prefill and decode. You also get V3, R1, V3.2, V4 and V4.1 on Hopper, Blackwell and other hardware. [The page on running DeepSeek](deepseek-7-running-deepseek.md) shows how. This is the right answer for almost everyone.

**Read DeepInfer** if you build or tune an engine. It shows what a production team keeps when it serves one model at large scale. There is a C++ hot path, and steps of one kind voted across ranks. The cache is shaped exactly for its attention, the expert balancer runs as GPU kernels, and a cost curve chooses speculative lengths. Each of these is a few hundred lines you can study.

**Run DeepInfer** if you have SM100 GPUs or Ascend 950 NPUs, you serve V4.1-Flash in large offline batches, and you want results that you can repeat. Batch-invariant inference and deterministic sampling are real reasons to choose it for evaluation or data generation. The repository even ships evaluation scripts for AIME 2026, HLE and GPQA Diamond.

**Build on DeepInfer** only if you can write the missing pieces: an online server, a KV store, load balancers and the prefill-to-decode transfer.

## What is not open, or not supported

- No online server and no OpenAI-compatible API. API conversion is in the separate deepseek-recipe repository.
- One model: DeepSeek-V4.1-Flash (default checkpoint `DeepSeek-V4.1-Flash-1017`). No V3, R1, V3.2, V4 or V4-Pro.
- NVIDIA SM100 and Ascend 950 only. No Hopper, no AMD, no consumer GPUs.
- No KV cache store and no prefix cache inside the engine.
- No prefill-to-decode KV transfer; the hooks are empty.
- No data-parallel load balancers; the production prefill scheduler with its cost model is described but not released.
- DeepSeek's internal FlashMLA has an extra hand-tuned optimisation that the public one lacks.

> [!TAKEAWAYS]
> - DSpark picks the number of checks with the best expected throughput at the current load; DeepSeek estimates −1.5% to +11% against checking all 5.
> - vLLM v0.36.0 and SGLang v1.0.1 now have their own confidence-scheduled verification for DSpark.
> - The CPU work of a step overlaps with the GPU work of the next one, for decode and, since 28 November 2026, for prefill.
> - Prefix caching, the 3FS KV store, load balancers and prefill-to-decode transfer exist in production but are not in the repository.
> - DeepSeek's charts show about 27,700 output tokens a second for each SM100 GPU and about 9,950 for each Ascend 950 NPU, both with an assumed acceptance of 75% and one shared prefix.
> - DeepSeek states 155 trillion tokens a day on one cluster, with no method given.
> - For serving DeepSeek models online today, vLLM and SGLang remain the practical choice.

## Next

[The page on the late-2026 models](deepseek-late-2026-releases.md) turns to agents: prefix caches, parallel tool calls, and how to doubt a score. [The maths page](deepseek-10-the-maths-from-zero.md) builds the formulas of the whole series from zero. And [the page on running DeepSeek](deepseek-7-running-deepseek.md) shows what you can run yourself, with llama.cpp, KTransformers, vLLM and SGLang.

<details><summary>Research notes: commits, method and open questions</summary>

Repositories read, without building or running them: DeepInfer `cdd32f0ce5827ccdb817745d961d27c5353ec61e` (16 December 2026), vLLM `v0.36.0` (`770a0d5e`, released 25 December 2026), SGLang `v1.0.1` (`48602b70`, released 22 December 2026). The first version of these two pages read DeepInfer `a679bb8` (3 November 2026), vLLM v0.33.0 and SGLang v0.5.23.

What changed in DeepInfer between the two commits, as far as these pages are concerned: the spare places of a sliding-window ring went from 6 to 16, the two greedy steps of the expert balancer moved from `eplb/policy.py` into TileLang kernels, and the variable-length planner now scores one candidate for each graph size. Prefill steps also got the CPU overlap, and Ascend got batch-invariant inference, deterministic sampling and published charts. The revenue figure in the Q&A changed as well.

The GitHub API gives 16 October 2026 as the repository's creation date; the first commit is dated 20 October 2026. DeepSeek's linked Zhihu article was not readable by our tools, so we rely on the Q&A document in the repository.

Our scripts are `part9_repo_stats.py` (line counts and environment defaults, reading files as text), `part9_kv_calc.py` (the cache sizing rules applied to the V4.1-Flash config) and `part9_toys.py` (the expert-balancing and variable-length greedy steps on invented data). Their outputs are saved in `code/deepseek/results/part9_*`.

Open questions: the Q&A and the code disagree on the ring length (134 or 144 tokens), and we report both. We did not compare the three variable-length planners line by line. The preemption victim choice in DeepInfer's decode scheduler disagrees with its own comment; we report the code. The hardware list of SGLang in the table is from its source folders, not from a support statement.

</details>

## References

- DeepSeek-AI. DeepInfer, commit cdd32f0. https://github.com/deepseek-ai/DeepInfer
- DeepSeek-AI. DeepSeek V4.1 Flash Inference Deployment Q&A (in the DeepInfer repository). https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
- DeepSeek-AI (2025). Day 6: DeepSeek-V3/R1 Inference System Overview. https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md
- DeepSeek-AI (2026). DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation. arXiv:2607.05147. https://arxiv.org/abs/2607.05147
- DeepSeek-AI (2026). DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. arXiv:2609.19969. https://arxiv.org/abs/2609.19969
- DeepSeek-AI. deepseek-recipe. https://github.com/deepseek-ai/deepseek-recipe
- DeepSeek-AI. DeepJIT. https://github.com/deepseek-ai/DeepJIT
- vLLM v0.36.0. https://github.com/vllm-project/vllm/tree/v0.36.0
- SGLang v1.0.1. https://github.com/sgl-project/sglang/tree/v1.0.1
