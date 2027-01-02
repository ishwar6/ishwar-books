---
title: "Reading Is Fast, Writing Is Slow"
description: "A prompt of 500 tokens takes one pass, an answer of 500 tokens takes 500. We follow one request through both phases, derive why a single token leaves the GPU idle, and measure it: 64 tokens cost 1.2 times as much as one."
part: 2.2
covers: "§2.2, the two phases"
date: 2026-10-20
tags: [llm-serving, inference, kv-cache, attention, gpu-memory]
---
Give a model a page of text, and it has read all of it in a moment. Then it answers, word by word, and you can watch it write. The page was longer than the answer. Why does the answer take so much more time?

The arithmetic for one token is the same in both cases. So the difference must lie somewhere else. This page finds it in the way a GPU reads its memory. It uses one term from the start: the **KV cache**, the stored keys and values of all earlier tokens, which attention reads at every step.

## Two phases: reading and writing {§2.2}

> [!PAPER] · §2.2 · page 3
> [![The paragraph on the prompt phase, with The prompt phase and parallelized using matrix-matrix multiplication operations highlighted](/img/papers/vllm/p2-prompt-phase.png)](/img/papers/vllm/p2-prompt-phase.png)
>
> **What it says:** "The prompt phase" takes the whole prompt and computes the probability of the first new token. It also makes the keys and values of all prompt tokens. Because all prompt tokens are known, the work "can be parallelized using matrix-matrix multiplication operations", which uses the GPU well.
>
> **What it means:**
>
> The prompt is known, so the model processes all its tokens in one pass. Each weight matrix multiplies a whole block of token vectors at once. A GPU is built for exactly that kind of work.
>
> The prompt phase also fills the KV cache with the keys and values of the $$n$$ prompt tokens. From then on, the cache is the request's memory of its own past.

> [!PAPER] · §2.2 · page 3
> [![The paragraph on the autoregressive generation phase, with only the new key and value vector, maximum length, end-of-sequence token, matrix-vector multiplication and becomes memory-bound highlighted](/img/papers/vllm/p2-gen-phase.png)](/img/papers/vllm/p2-gen-phase.png)
>
> **What it says:** the generation phase writes the remaining tokens one at a time. At each step, "only the new key and value vector" are computed; the earlier ones come from the cache. It stops at a "maximum length" or at an "end-of-sequence (<eos>) token". The steps cannot run in parallel and use "matrix-vector multiplication", so this phase "becomes memory-bound".
>
> **What it means:**
>
> Now the model writes. At each step it feeds in one token, the one it just wrote, and gets out the next one. It computes one new key and one new value per layer and adds them to the cache. The request ends when the model writes a special stop token, or when it reaches a length limit.
>
> One token at a time means each weight matrix multiplies a single vector, not a block of vectors. The GPU must still read the whole matrix from memory, but it does very little arithmetic with it. The paper says this phase is "responsible for most portion of the latency". A prompt of 500 tokens takes one pass. It also gives the first token of the answer. An answer of 500 tokens then takes 499 more.

> [!DEFINITION] End-of-sequence token
> A special token that means "the text ends here". OPT writes it as `</s>`, the paper as `<eos>`. When the model picks it, the request is done. Nobody knows in advance when that will happen.

> [!DEFINITION] Matrix-vector and matrix-matrix multiplication
> Multiplying a matrix by one vector gives one vector. Multiplying it by a matrix of many vectors side by side gives many vectors in one operation. The second does the work of many of the first, but it reads the big matrix only once.

> [!DEFINITION] Latency
> The time a user waits for an answer, from sending the request to getting the last token.

Follow one request through both phases. Its prompt is the 7 tokens "Four score and seven years ago our". The first pass of the model reads all 7 tokens together. It stores their 7 keys and values in the KV cache, and it writes "fathers".

Now the generation phase starts. The second pass feeds in only "fathers". It computes one new key and value, reads the 7 stored ones, and writes "brought". The third pass does the same for "brought" and writes "forth". The fourth writes `<eos>`, and the request ends.

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="Four rows, one per pass of the model. The prompt phase computes the keys and values of all 7 prompt tokens at once and writes fathers. Each of the next three passes computes one new slot, reads the earlier slots, and writes brought, forth and then the end token."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">One request, from prompt to &lt;eos&gt;: the KV cache grows by one slot per step</text><rect class="box-on" x="20.0" y="40.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="38.0" y="50.0" text-anchor="start">computed in this pass</text><rect class="box-1" x="190.0" y="40.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="208.0" y="50.0" text-anchor="start">read from the KV cache</text><text class="t-tick t-strong" x="616.0" y="50.0" text-anchor="start">writes</text><text class="t-tick t-strong" x="20.0" y="83.0" text-anchor="start">prompt phase</text><text class="t-tick" x="20.0" y="98.0" text-anchor="start">1 pass, 7 tokens</text><rect class="box-on" x="128.0" y="70.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="150.5" y="89.5" text-anchor="middle">Four</text><rect class="box-on" x="176.0" y="70.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="198.5" y="89.5" text-anchor="middle">score</text><rect class="box-on" x="224.0" y="70.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="246.5" y="89.5" text-anchor="middle">and</text><rect class="box-on" x="272.0" y="70.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="294.5" y="89.5" text-anchor="middle">seven</text><rect class="box-on" x="320.0" y="70.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="342.5" y="89.5" text-anchor="middle">years</text><rect class="box-on" x="368.0" y="70.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="390.5" y="89.5" text-anchor="middle">ago</text><rect class="box-on" x="416.0" y="70.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="438.5" y="89.5" text-anchor="middle">our</text><rect class="box-ghost" x="464.0" y="70.0" width="45.0" height="30.0" rx="6"/><rect class="box-ghost" x="512.0" y="70.0" width="45.0" height="30.0" rx="6"/><rect class="box-ghost" x="560.0" y="70.0" width="45.0" height="30.0" rx="6"/><text class="t-mono" x="616.0" y="90.0" text-anchor="start">fathers</text><text class="t-tick t-strong" x="20.0" y="133.0" text-anchor="start">generation 1</text><text class="t-tick" x="20.0" y="148.0" text-anchor="start">1 pass, 1 token</text><rect class="box-1" x="128.0" y="120.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="150.5" y="139.5" text-anchor="middle">Four</text><rect class="box-1" x="176.0" y="120.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="198.5" y="139.5" text-anchor="middle">score</text><rect class="box-1" x="224.0" y="120.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="246.5" y="139.5" text-anchor="middle">and</text><rect class="box-1" x="272.0" y="120.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="294.5" y="139.5" text-anchor="middle">seven</text><rect class="box-1" x="320.0" y="120.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="342.5" y="139.5" text-anchor="middle">years</text><rect class="box-1" x="368.0" y="120.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="390.5" y="139.5" text-anchor="middle">ago</text><rect class="box-1" x="416.0" y="120.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="438.5" y="139.5" text-anchor="middle">our</text><rect class="box-on" x="464.0" y="120.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="486.5" y="139.5" text-anchor="middle">fathers</text><rect class="box-ghost" x="512.0" y="120.0" width="45.0" height="30.0" rx="6"/><rect class="box-ghost" x="560.0" y="120.0" width="45.0" height="30.0" rx="6"/><text class="t-mono" x="616.0" y="140.0" text-anchor="start">brought</text><text class="t-tick t-strong" x="20.0" y="183.0" text-anchor="start">generation 2</text><text class="t-tick" x="20.0" y="198.0" text-anchor="start">1 pass, 1 token</text><rect class="box-1" x="128.0" y="170.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="150.5" y="189.5" text-anchor="middle">Four</text><rect class="box-1" x="176.0" y="170.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="198.5" y="189.5" text-anchor="middle">score</text><rect class="box-1" x="224.0" y="170.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="246.5" y="189.5" text-anchor="middle">and</text><rect class="box-1" x="272.0" y="170.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="294.5" y="189.5" text-anchor="middle">seven</text><rect class="box-1" x="320.0" y="170.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="342.5" y="189.5" text-anchor="middle">years</text><rect class="box-1" x="368.0" y="170.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="390.5" y="189.5" text-anchor="middle">ago</text><rect class="box-1" x="416.0" y="170.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="438.5" y="189.5" text-anchor="middle">our</text><rect class="box-1" x="464.0" y="170.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="486.5" y="189.5" text-anchor="middle">fathers</text><rect class="box-on" x="512.0" y="170.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="534.5" y="189.5" text-anchor="middle">brought</text><rect class="box-ghost" x="560.0" y="170.0" width="45.0" height="30.0" rx="6"/><text class="t-mono" x="616.0" y="190.0" text-anchor="start">forth</text><text class="t-tick t-strong" x="20.0" y="233.0" text-anchor="start">generation 3</text><text class="t-tick" x="20.0" y="248.0" text-anchor="start">1 pass, 1 token</text><rect class="box-1" x="128.0" y="220.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="150.5" y="239.5" text-anchor="middle">Four</text><rect class="box-1" x="176.0" y="220.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="198.5" y="239.5" text-anchor="middle">score</text><rect class="box-1" x="224.0" y="220.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="246.5" y="239.5" text-anchor="middle">and</text><rect class="box-1" x="272.0" y="220.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="294.5" y="239.5" text-anchor="middle">seven</text><rect class="box-1" x="320.0" y="220.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="342.5" y="239.5" text-anchor="middle">years</text><rect class="box-1" x="368.0" y="220.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="390.5" y="239.5" text-anchor="middle">ago</text><rect class="box-1" x="416.0" y="220.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="438.5" y="239.5" text-anchor="middle">our</text><rect class="box-1" x="464.0" y="220.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="486.5" y="239.5" text-anchor="middle">fathers</text><rect class="box-1" x="512.0" y="220.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="534.5" y="239.5" text-anchor="middle">brought</text><rect class="box-on" x="560.0" y="220.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="582.5" y="239.5" text-anchor="middle">forth</text><text class="t-mono" x="616.0" y="240.0" text-anchor="start">&lt;eos&gt;, stop</text><text class="t-tick" x="20.0" y="280.0" text-anchor="start">The prompt phase computes 7 slots at once. Each generation step computes 1 new slot and re-reads all the earlier ones.</text></svg><figcaption>The life of one request. The prompt phase computes the keys and values of all 7 prompt tokens in one pass. Each generation pass computes one new slot, reads every earlier slot from the KV cache, and writes one token.</figcaption></figure>

The prompt phase is one wide pass. The generation phase is a stack of thin passes, one per output token, each reading the whole cache. A real answer has hundreds of them, so they set the latency.

> [!NOTE] Two limits: reading and arithmetic
> A program that does little arithmetic for each byte it reads is limited by the speed of memory. A program that does a lot is limited by the speed of arithmetic. This simple way to reason is called the **roofline model**.
>
> Think of a cook whose recipe book sits in the basement. With one dish per trip downstairs, most of the time goes on the stairs. With eight dishes from the same page per trip, the stairs cost the same, and eight times the work is done.

> [!DEFINITION] Memory bandwidth
> The number of bytes per second that memory can deliver to the processor. Arithmetic speed is counted in FLOPs per second, memory speed in bytes per second.

<figure class="fig"><svg viewBox="0 0 720 250" role="img" aria-label="Left: the weight matrix W times one token vector gives one output vector. Right: the same matrix times eight token vectors side by side gives eight outputs. Both read W once from memory; the right does eight times the work."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">The weight matrix is read once per pass, however many tokens use it</text><text class="t-tick t-strong" x="20.0" y="54.0" text-anchor="start">generation, 1 request</text><rect class="box-2" x="20.0" y="66.0" width="120.0" height="120.0" rx="4"/><text class="t-big" x="80.0" y="130.0" text-anchor="middle">W</text><text class="t-tick" x="80.0" y="204.0" text-anchor="middle">d by d weights</text><text class="t-title" x="156.0" y="130.0" text-anchor="middle">x</text><rect class="box-1" x="170.0" y="66.0" width="7.0" height="120.0" rx="2"/><text class="t-title" x="190.0" y="130.0" text-anchor="start">=</text><rect class="box-on" x="206.0" y="66.0" width="7.0" height="120.0" rx="2"/><text class="t-tick" x="20.0" y="230.0" text-anchor="start">reads W once, does 1 token of work</text><text class="t-tick t-strong" x="360.0" y="54.0" text-anchor="start">a batch of 8 requests</text><rect class="box-2" x="360.0" y="66.0" width="120.0" height="120.0" rx="4"/><text class="t-big" x="420.0" y="130.0" text-anchor="middle">W</text><text class="t-tick" x="420.0" y="204.0" text-anchor="middle">d by d weights</text><text class="t-title" x="496.0" y="130.0" text-anchor="middle">x</text><rect class="box-1" x="510.0" y="66.0" width="7.0" height="120.0" rx="2"/><rect class="box-1" x="520.0" y="66.0" width="7.0" height="120.0" rx="2"/><rect class="box-1" x="530.0" y="66.0" width="7.0" height="120.0" rx="2"/><rect class="box-1" x="540.0" y="66.0" width="7.0" height="120.0" rx="2"/><rect class="box-1" x="550.0" y="66.0" width="7.0" height="120.0" rx="2"/><rect class="box-1" x="560.0" y="66.0" width="7.0" height="120.0" rx="2"/><rect class="box-1" x="570.0" y="66.0" width="7.0" height="120.0" rx="2"/><rect class="box-1" x="580.0" y="66.0" width="7.0" height="120.0" rx="2"/><text class="t-title" x="600.0" y="130.0" text-anchor="start">=</text><rect class="box-on" x="616.0" y="66.0" width="7.0" height="120.0" rx="2"/><rect class="box-on" x="626.0" y="66.0" width="7.0" height="120.0" rx="2"/><rect class="box-on" x="636.0" y="66.0" width="7.0" height="120.0" rx="2"/><rect class="box-on" x="646.0" y="66.0" width="7.0" height="120.0" rx="2"/><rect class="box-on" x="656.0" y="66.0" width="7.0" height="120.0" rx="2"/><rect class="box-on" x="666.0" y="66.0" width="7.0" height="120.0" rx="2"/><rect class="box-on" x="676.0" y="66.0" width="7.0" height="120.0" rx="2"/><rect class="box-on" x="686.0" y="66.0" width="7.0" height="120.0" rx="2"/><text class="t-tick" x="360.0" y="230.0" text-anchor="start">reads W once, does 8 tokens of work</text></svg><figcaption>Matrix-vector against matrix-matrix work. In both cases the GPU reads the big weight matrix W once from memory. With one token, that read buys one output. With a batch of 8 tokens, the same read buys 8 outputs.</figcaption></figure>

### How much arithmetic for each byte?

In the generation phase, the weight matrix is the recipe book and each token is a dish. Why is one vector at a time so wasteful? A GPU can do arithmetic much faster than it can read memory. What counts is how much arithmetic you do for each byte you read. This ratio is called the **arithmetic intensity**:

$$
\text{intensity} = \frac{\text{FLOPs}}{\text{bytes moved}} = \frac{2 d^2 n}{2\,(d^2 + 2 d n)} \approx n \quad \text{when } n \ll d
$$

Read it from left to right. One weight matrix is $$d \times d$$; for OPT-13B, $$d = 5{,}120$$. We multiply it by $$n$$ token vectors. Each weight does one multiplication and one addition per token, so the work is $$2 d^2 n$$ FLOPs. The bytes moved are the matrix ($$d^2$$ numbers) plus the input and output vectors ($$2 d n$$ numbers). Each number takes 2 bytes in FP16.

While $$n$$ is much smaller than $$d$$, the matrix dominates the bytes, so we can drop $$2dn$$, and the ratio is about $$2d^2n / (2d^2) = n$$.

> [!DEFINITION] FLOP
> One floating-point operation, such as one multiplication or one addition of two decimal numbers. FLOPS (with a capital S) means FLOPs per second, the speed of a processor. A TFLOP is a trillion FLOPs.

A tiny example. Take $$d = 4$$ and $$n = 1$$. The work is $$2 \cdot 16 \cdot 1 = 32$$ FLOPs, the bytes are $$2\,(16 + 8) = 48$$, and the intensity is 0.67. With $$n = 2$$, it is $$64 / 64 = 1$$. Twice the tokens give twice the work for only a few more bytes.

### The same thing, measured

Now on real hardware. We multiply one 5,120 by 5,120 matrix by 1 to 512 token vectors, on the GPU of an Apple laptop. The matrix has the size of one layer of OPT-13B. Each time is the fastest of 7 runs of 20 products:

```python
for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
    X = torch.randn(D, n, dtype=torch.float16, device=GPU)
    t = fastest(lambda: [W @ X for _ in range(20)]) / 20
    flops = 2 * D * D * n                                    # one multiply and one add per weight per token
    nbytes = 2 * (D * D + 2 * D * n)                         # read W and X, write the result, 2 bytes each
```

```text
== 3. One 5120 x 5120 FP16 weight matrix (OPT-13B size) times n token vectors, on the laptop GPU
n tokens  time ms  TFLOP/s  FLOPs per byte
       1    0.196     0.27             1.0
       2    0.216     0.49             2.0
       4    0.211     0.99             4.0
       8    0.218     1.92             8.0
      16    0.210     4.00            15.9
      32    0.226     7.42            31.6
      64    0.233    14.43            62.4
     128    0.272    24.70           121.9
     256    0.595    22.55           232.7
     512    1.782    15.06           426.7
from 1 to 64 tokens: time x1.2 for 64x the work; from 1 to 512: time x9.1 for 512x the work
```

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="Time of one 5120 by 5120 matrix times n token vectors on a laptop GPU: 0.20 ms, 0.22 ms, 0.21 ms, 0.22 ms, 0.21 ms, 0.23 ms, 0.23 ms, 0.27 ms, 0.60 ms, 1.78 ms for n = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="250.0" x2="550" y2="250.0"/><text class="t-tick" x="56.0" y="254.0" text-anchor="end">0.0</text><line class="grid" x1="64" y1="195.0" x2="550" y2="195.0"/><text class="t-tick" x="56.0" y="199.0" text-anchor="end">0.5</text><line class="grid" x1="64" y1="140.0" x2="550" y2="140.0"/><text class="t-tick" x="56.0" y="144.0" text-anchor="end">1.0</text><line class="grid" x1="64" y1="85.0" x2="550" y2="85.0"/><text class="t-tick" x="56.0" y="89.0" text-anchor="end">1.5</text><line class="grid" x1="64" y1="30.0" x2="550" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">2.0</text><text class="t-tick" x="64.0" y="270.0" text-anchor="middle">1</text><text class="t-tick" x="118.0" y="270.0" text-anchor="middle">2</text><text class="t-tick" x="172.0" y="270.0" text-anchor="middle">4</text><text class="t-tick" x="226.0" y="270.0" text-anchor="middle">8</text><text class="t-tick" x="280.0" y="270.0" text-anchor="middle">16</text><text class="t-tick" x="334.0" y="270.0" text-anchor="middle">32</text><text class="t-tick" x="388.0" y="270.0" text-anchor="middle">64</text><text class="t-tick" x="442.0" y="270.0" text-anchor="middle">128</text><text class="t-tick" x="496.0" y="270.0" text-anchor="middle">256</text><text class="t-tick" x="550.0" y="270.0" text-anchor="middle">512</text><line class="axis" x1="64" y1="250" x2="550" y2="250"/><polyline class="l1" points="64.0,228.4 118.0,226.3 172.0,226.8 226.0,226.0 280.0,226.9 334.0,225.1 388.0,224.4 442.0,220.1 496.0,184.5 550.0,54.0"/><g class="mark"><title>time, 1: 0.2</title><circle class="s1 ring" cx="64.0" cy="228.4" r="5"/></g><g class="mark"><title>time, 2: 0.2</title><circle class="s1 ring" cx="118.0" cy="226.3" r="5"/></g><g class="mark"><title>time, 4: 0.2</title><circle class="s1 ring" cx="172.0" cy="226.8" r="5"/></g><g class="mark"><title>time, 8: 0.2</title><circle class="s1 ring" cx="226.0" cy="226.0" r="5"/></g><g class="mark"><title>time, 16: 0.2</title><circle class="s1 ring" cx="280.0" cy="226.9" r="5"/></g><g class="mark"><title>time, 32: 0.2</title><circle class="s1 ring" cx="334.0" cy="225.1" r="5"/></g><g class="mark"><title>time, 64: 0.2</title><circle class="s1 ring" cx="388.0" cy="224.4" r="5"/></g><g class="mark"><title>time, 128: 0.3</title><circle class="s1 ring" cx="442.0" cy="220.1" r="5"/></g><g class="mark"><title>time, 256: 0.6</title><circle class="s1 ring" cx="496.0" cy="184.5" r="5"/></g><g class="mark"><title>time, 512: 1.8</title><circle class="s1 ring" cx="550.0" cy="54.0" r="5"/></g><line class="grid" x1="556.0" y1="54.0" x2="566.0" y2="54.0"/><rect class="s1" x="570.0" y="49.0" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="58.0" text-anchor="start">time: 1.8</text><text class="t-tick" x="307.0" y="290.0" text-anchor="middle">tokens multiplied together, n (log scale)</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">milliseconds</text></svg><figcaption>Our run on a laptop GPU. Multiplying one 5,120 by 5,120 matrix by 1 token or by 64 tokens takes almost the same time, because the time goes into reading the matrix. Only past about 128 tokens does the arithmetic start to cost time.</figcaption></figure>

This table shows on a laptop what §2 says in words. One token takes 0.196 ms. Sixty-four tokens take 0.233 ms, only 1.2 times longer for 64 times the work. In that range the GPU waits for the matrix to arrive from memory, and the arithmetic is almost free. Above 128 tokens the time starts to grow, because now the arithmetic is the limit. (At 512 the speed drops again; a laptop GPU is not tuned for every size, and timings on a shared laptop are noisy.)

In roofline words, the time stops being flat between 64 and 256 tokens, where the intensity is between 62.4 and 232.7 FLOPs per byte. In that range, this GPU's arithmetic catches up with its memory.

So the generation phase, with $$n = 1$$, runs this GPU at 0.27 TFLOP/s, while it can reach 24.7. It uses about 1% of the speed it has. The obvious fix is to give the matrix more tokens per pass. If one request can give only one token per step, then many requests must share each step. They share the read of the weights, but each request still reads its own KV cache.

> [!WARNING] What this run does not show
> The times are the fastest of 7 runs on a laptop that was doing other work. Treat them as a shape, not as server numbers.

> [!TIP] Try it yourself
> Work out the arithmetic intensity for $$d = 100$$ and $$n = 1$$, then for $$n = 10$$. Is it close to $$n$$?

<details><summary>The answer</summary>

For $$n = 1$$: FLOPs are $$2 \cdot 10{,}000 = 20{,}000$$ and bytes are $$2\,(10{,}000 + 200) = 20{,}400$$, so the intensity is 0.98. For $$n = 10$$: $$200{,}000 / (2 \cdot 12{,}000) = 8.3$$. It stays near $$n$$ while $$n$$ is much smaller than $$d$$.

</details>

> [!TAKEAWAYS] Key takeaways
> - **The prompt phase** reads all prompt tokens in one pass and fills the cache. **The generation phase** writes one token per pass.
> - **In both phases the GPU must read every weight once per pass.** With one token, it then does very little arithmetic with them.
> - **The intensity** is the arithmetic for each byte read. For a weight matrix it is about $$n$$, the number of tokens in the pass.
> - **On our laptop,** one 5,120 by 5,120 matrix took 0.196 ms for 1 token and 0.233 ms for 64 tokens. One token used about 1% of the speed the GPU can reach.

## Check yourself

<details><summary>Why do 64 tokens take almost the same time as one?</summary>

The time goes into reading the matrix from memory. It is read once in both cases, and the extra arithmetic is fast.

</details>

<details><summary>Why does this stop above about 128 tokens?</summary>

Then the arithmetic itself takes longer than the reading. The GPU is limited by its arithmetic.

</details>

<details><summary>Can one request fill a pass with many tokens while it writes?</summary>

Not with plain decoding. Each new token depends on the one before it, so one request brings one token per pass.

</details>

One request cannot fill the pass. Many requests can, if somebody lets them in and out at the right time. That is the job of [Batching: Let Requests Come and Go](vllm-batching.md).

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

