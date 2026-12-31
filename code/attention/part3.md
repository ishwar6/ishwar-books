---
title: "Attention, Part 3: Sliding-Window and Sparse Attention"
description: "How today's models read 128,000 tokens without looking at all of them: sliding windows, attention sinks, local and global layers, and DeepSeek Sparse Attention. Every equation worked by hand, plus a lightning indexer trained on a real model."
date: 2026-10-04
tags: [attention, sparse-attention, long-context, llm]
series: "Attention, From the Ground Up"
series_part: 3
motif: graph
accent: "#f0a35e"
---

I asked a small language model to guess the next word of *Pride and Prejudice*, again and again, and scored how unsure it was. The score is called **perplexity**, and lower is better. A score of 17 means: as unsure as someone who must choose between 17 equally likely words.

| The model may look at | Perplexity |
|---|---|
| Everything before | **17.4** |
| Only the last 1,024 tokens | **509** |
| The first 4 tokens, and the last 1,020 | **17.8** |

(A token is a word or a part of a word.) The last two rows look at the same number of tokens. Only four places differ. Why do those four matter so much?

The answer matters for every model that reads long texts. Looking at everything is expensive, and most of that looking is waste. This page shows which words a model can skip, and how today's models skip them.

{{SK:a3_map|The path of this page. The five stops are the main idea. The three boxes at the bottom go deeper.}}

> [!TIP] The whole idea in one minute
> In normal attention, every word looks at every earlier word. Twice the text means four times the work. There are three ways out.
>
> A **sliding window** looks only at the last words. **Mixed layers** use a window in most layers and look at everything in a few. **Sparse attention** lets the model pick the words that matter. And the first words of the text often need special care.

[Part 2](attention-2-mqa-gqa-mla.md) made each token **store less**. This part makes each token **look at less**.

## The problem: everyone looks at everyone

From Part 1: each token makes a **query**, a question. Every token also has a **key**, which the question is compared with, and a **value**, which it hands over. One *comparison* is one query against one key.

How many comparisons does a text need? The first token sees only itself. The second sees two tokens, and token number 8 sees eight. So a model that *reads* a text of 8 tokens makes 1 + 2 + … + 8 = **36** comparisons. When it then *writes* one more token, it needs only the new row: **9**.

Reading a whole text of $$T$$ tokens takes this many, in one head of one layer:

$$
1 + 2 + 3 + \dots + T = \frac{T\,(T+1)}{2}
$$

For 8 tokens that is 8 × 9 ÷ 2 = 36 again. For 16 tokens it is 16 × 17 ÷ 2 = 136, almost four times as many. This is **quadratic** growth: the cost follows the square of the length.

Now let each token look at no more than the last $$W$$ tokens. The first $$W$$ tokens fill a small triangle, and every later token adds exactly $$W$$ comparisons. For a text of at least $$W$$ tokens that makes:

$$
\frac{W\,(W+1)}{2} + (T - W)\,W
$$

With $$W = 3$$, a text of 8 tokens needs 6 + 5 × 3 = 21, and a text of 16 tokens needs 6 + 13 × 3 = 45. That is about twice as many for twice the text.

{{SK:a3_window|In short: full attention fills a triangle. A window fills a band. Each row is a word, and each cell is one word that it looks at.}}

| Text length | Full attention | Window of 1,024 | Full ÷ window |
|---|---|---|---|
| 1,024 tokens | 524,800 | 524,800 | 1.0 |
| 8,192 tokens | 33,558,528 | 7,864,832 | 4.3 |
| 131,072 tokens (128K) | 8,590,000,128 | 133,693,952 | 64.3 |

At 128K tokens, full attention makes **8.6 billion** comparisons, in every head of every layer.

Now count the arithmetic. Let $$d$$ be the count of numbers in one key, and let the values be equally long. One comparison multiplies and adds $$d$$ pairs of numbers, which is about $$2d$$ operations. Mixing the values costs about the same again. So the work of one head is:

$$
\begin{aligned}
\text{work}_{\text{full}} &\approx 4d \cdot \frac{T(T+1)}{2} \approx 2\,d\,T^2 \\
\text{work}_{\text{window}} &\approx 4d \cdot T\,W
\end{aligned}
$$

(The second line is for a text much longer than the window. The matrices that make the queries, keys and values are not counted.)

A small case first: 8 tokens, a window of 3 and $$d = 4$$. Full attention takes 4 × 4 × 36 = 576 operations. The window takes 4 × 4 × 21 = 336.

With $$d = 128$$ and 128K tokens, that is 4.4 trillion operations for full attention and 69 billion for the window.

There is a second cost while the model writes. The cache of keys and values grows by one token at each step, and every step reads all of it.

{{SCENE:attn_grid|Six layers of a model, one plate each. A row is a word, and a cell is an earlier word that it reads. Watch the text grow downwards, and change the pattern. Full attention becomes a solid block. A window leaves a thin band. The mixed model is thin too, except for its last plate.}}

> [!NOTE] Why there is hope
> Most attention goes to two places: the **last** words and the **first** ones. In [Part 1](attention-1-self-attention.md#what-real-attention-heads-learn), one head put 84% of its attention on the word just before, and many heads rested on the first word. In the test later on this page, the last 64 tokens catch 42% of all attention on average. The last 60 plus the first 4 catch **72%**. Most of the 8.6 billion comparisons give a share close to zero.

## Sliding-window attention (SWA)

The simplest way out: **each token looks only at the last $$W$$ tokens**, itself included.

Part 1 used a mask $$M$$ that hides the future. The window uses the same formula with a stricter mask:

$$
\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d}} + M\right) V
$$

$$
M_{ij} = \begin{cases} 0 & \text{if } 0 \le i - j < W \\ -\infty & \text{otherwise} \end{cases}
$$

$$Q$$, $$K$$ and $$V$$ hold the queries, keys and values, and $$d$$ is their length. $$i$$ is the token that looks, and $$j$$ is the token that it looks at, so $$i - j$$ is how far back that is. A 0 changes nothing. A $$-\infty$$ becomes a share of exactly 0 after softmax.

By hand, with $$W = 3$$ and token 7: token 5 is 2 back, and 2 < 3, so it is visible. Token 4 is 3 back, so it is hidden. Token 8 is −1 back, which is the future, so it is hidden too.

(This page counts the token itself as one of the $$W$$, like the Hugging Face library. The text of the Mistral paper says "between $$i - W$$ and $$i$$", which is one more.)

## Attention sinks strike again: a real experiment

Some models are trained with a window from the start. What happens if you force a window on a model that was trained with full attention? That is the broken model from the start of this page.

The score was **perplexity**. This is how it is computed:

$$
\text{perplexity} = \exp\!\left(-\frac{1}{N} \sum_{t=1}^{N} \ln p_t\right)
$$

$$N$$ is the number of tokens that are scored, and $$p_t$$ is the probability that the model gave to the token that really came. Lower is better. By hand, with two tokens that got $$\tfrac{1}{2}$$ and $$\tfrac{1}{8}$$: the logarithms are −0.693 and −2.079, and their average is −1.386. So the perplexity is $$e^{1.386}$$ = 4. On average, the model did as well as someone who chooses between 4 equal options.

I tested **Qwen2.5-0.5B** on four pieces of *Pride and Prejudice*, each 2,048 tokens long. Only the second half counts, tokens 1,024 to 2,047, because there even the widest window cuts something off (from the second guess on). In each row, both rules look at the same number of tokens.

| Tokens it may look at | Only the last ones | The first 4 + the last ones | Full attention |
|---|---|---|---|
| 64 | 132.7 | 22.45 | 17.39 |
| 256 | 67.9 | 18.83 | 17.39 |
| 1,024 | **508.9** | **17.80** | 17.39 |

{{SK:a3_sinks|In short: a window alone breaks a normal model. The same number of words, with the first four among them, almost repairs it.}}

Four tokens are 0.4% of the window of 1,024. How can they do that?

The shares of softmax must add up to 1. So a head with nothing to look for still has to put its attention somewhere. Many heads learn to put it on the first token, which every later token can see. In [Part 1](attention-1-self-attention.md#what-real-attention-heads-learn), 68% of the heads did that. This is the **attention sink**.

Now follow one such head with made-up numbers. The first token gets 90% of the attention, and all the others share the remaining 10%. Then a window cuts the first token off. The others must now share 100%, so each of them becomes **ten times larger**.

The head meant to say "nothing to report". Now it sends a loud mix of words that it did not want. This happens in many heads and many layers at once.

Keep the first tokens, and the head has its place to rest again.

I did not expect the last row. The window of 1,024 sees 16 times more text than the window of 64, and it is the worst of all. So more text does not repair the model, and 4 first tokens do. *Why* the widest window is the worst, this test does not show. The first token leaves the three windows at different moments, and I averaged over one fixed part of the text.

Is it their meaning after all? The authors of the next paper tested that on Llama-2-13B. They replaced the first 4 tokens by 4 line breaks. The perplexity was 5.60, against 5.40 with the real tokens and 5,158 without any. An empty place to rest is almost as good.

> [!PAPER] Xiao et al. (2023), StreamingLLM · Section 1 · page 2, Figure 1
> [![Figure 1 of the StreamingLLM paper comparing dense attention, window attention, sliding window with re-computation and StreamingLLM, with their complexity and perplexity](/img/attention/papers/streaming-figure1.png)](/img/attention/papers/streaming-figure1.png)
>
> **What it says:** (a) Dense attention: $$O(T^2)$$ and PPL 5,641 (broken, because the text is longer than training). (b) Window attention: cheap, but PPL 5,158: it "breaks when initial tokens are evicted". (c) Recomputing a window for each token works (PPL 5.43) but is very slow. (d) StreamingLLM, window plus the first few tokens (yellow, the attention sink): cheap **and** PPL 5.40.
>
> **What it means:**
>
> Four ways to run Llama-2-13B on a text of 65,000 tokens, with the cost and the perplexity (PPL). Compare (b) with (d). The only difference is a handful of first tokens, and the perplexity goes from 5,158 to 5.40.

StreamingLLM also gives the tokens in its cache new position numbers when old ones leave. I kept the old numbers and changed only what is visible. The lesson is the same: **do not force a plain window on a model that was not trained with one**.

A model can also be built with its own place to rest. In gpt-oss, every head has one extra learned score inside softmax. Its share is thrown away, so no first word is needed for that job ([source](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py)).

<details>
<summary>Three more passages from the StreamingLLM paper</summary>

> [!PAPER] StreamingLLM · Section 3.1 · page 4, Figure 3
> [![Figure 3 of the StreamingLLM paper: log perplexity over 20K tokens for Llama-2-7B, Pythia-12B, Falcon-7B and MPT-7B under dense attention, window attention, sliding window with recomputation and StreamingLLM](/img/attention/papers/streaming-figure3.png)](/img/attention/papers/streaming-figure3.png)
>
> **What it says:** Dense attention (blue) fails once the text passes the training length. Window attention (orange) jumps up as soon as the first tokens leave the cache. StreamingLLM (red) stays flat, matching the slow recomputation baseline (green).
>
> **What it means:**
>
> Llama, Pythia, Falcon and MPT all break in the same way. My test adds a fifth family, Qwen.

> [!PAPER] StreamingLLM · Section 4.4, Ablation · page 9
> [![The StreamingLLM ablation paragraph stating that one or two initial tokens are not enough, while a threshold of four initial tokens appears enough](/img/attention/papers/streaming-four.png)](/img/attention/papers/streaming-four.png)
>
> **What it says:** "merely one or two initial tokens" are not sufficient, while "a threshold of four initial tokens appears enough, with subsequent additions contributing marginal effects."
>
> **What it means:**
>
> This is why my test kept exactly 4 first tokens. The number depends on the model. In the paper's Table 2, one token is already enough for Falcon-7B, but Llama-2-7B goes from 11.88 with one to 9.59 with four.

> [!PAPER] StreamingLLM · Section 4.5, Efficiency · page 9, Figure 10
> [![Figure 10 of the StreamingLLM paper: per-token latency and memory of sliding window with recomputation against StreamingLLM for Llama-2-7B and Llama-2-13B](/img/attention/papers/streaming-figure10.png)](/img/attention/papers/streaming-figure10.png)
>
> **What it says:** With a 4,096-token cache on Llama-2-13B, recomputation takes 2,355 ms per token; StreamingLLM takes 106 ms, "a remarkable speedup of up to 22.2× per token", with about the same memory.
>
> **What it means:**
>
> The grey bars compute the whole window again for every token. That works, but it is slow. The red bars keep the first tokens and the window in the cache.
>
> Chat assistants that run for hours need exactly this: a memory and a speed that do not get worse with time.

</details>

## What a window reaches, and what it stores

### "But then the model forgets everything older than W?"

Not completely. A model has many layers. Layer 2 reads the *results* of layer 1, and each of those results already holds something from its own window. Information moves back like a rumour, from one person to the next.

{{SK:a3_reach|In short: every layer adds W − 1 more words of reach. With a window of 3, three layers reach 7 words of the text.}}

After $$L$$ layers, the last token can depend on this many tokens, if the text is that long:

$$
\text{reach} = L \times (W - 1) + 1
$$

In the sketch that is 3 × 2 + 1 = 7. Mistral 7B has 32 layers and a window of 4,096, so its reach is 32 × 4,095 + 1 = 131,041 tokens.

> [!PAPER] Jiang et al. (2023), Mistral 7B · Section 2 · page 2, Figure 1
> [![Figure 1 of the Mistral 7B paper: vanilla attention, sliding window attention and the effective context length growing across layers](/img/attention/papers/mistral-figure1.png)](/img/attention/papers/mistral-figure1.png)
>
> **What it says:** "each token can attend to at most W tokens from the previous layer", yet "tokens outside the sliding window still influence next word prediction", because "after k attention layers, information can move forward by up to k × W tokens".
>
> **What it means:**
>
> The left grid is normal attention, and the middle grid is a window of 3. The right picture shows the same idea as the sketch above.
>
> The paper counts $$k \times W$$ where this page has $$k \times (W - 1)$$, because this page counts the token itself inside the window.

> [!WARNING] "Can reach" is not "remembers well"
> Information that travels through many layers is mixed with everything else on the way. A model with only windows can be *influenced* by a word 100,000 tokens back. It cannot *look it up*. That is why many models keep a few layers that see everything.

### The rolling buffer cache: memory that never grows

With a window, no token needs a key that is $$W$$ or more steps old. So the KV cache can have a fixed number of places, used in a circle. Token $$i$$, counted from 0, goes to this place:

$$
\text{slot} = i \bmod W
$$

"mod" is the remainder of a division. With $$W = 4$$, token 9 goes to slot 1, because 9 = 2 × 4 + 1. There it replaces token 5, which is now 4 steps old and not needed any more.

{{SCENE:attn_ring|The ring cache as a table with eight places. Each new word takes the place of the word that is eight steps older. Change to the normal cache, where nobody leaves, and the rows get longer and longer.}}

> [!PAPER] Mistral 7B · Section 2 · page 3, Figure 2
> [![Figure 2 of the Mistral 7B paper: a rolling buffer cache of 4 slots for three sentences over three time steps](/img/attention/papers/mistral-rolling.png)](/img/attention/papers/mistral-rolling.png)
>
> **What it says:** "Keys and values for position $$i$$ are stored in position $$i \bmod W$$ of the cache. When the position $$i$$ is larger than $$W$$, past values in the cache are overwritten." Look at the first row: at step $$i+2$$, "of" overwrites "This" in slot 0.
>
> **What it means:**
>
> Three texts are written at once, over three steps, each with 4 places. Orange marks the place that was just written.
>
> In the end the words stand in the wrong order: "of is an example". That does no harm, for two reasons. The sum over the words is the same in any order. And each key was turned by its position ([RoPE, Part 2](attention-2-mqa-gqa-mla.md#why-position-needs-its-own-key)) before it was stored, so it carries its place with it.

The size of the cache is the formula of Part 2, but the number of stored tokens stops at $$W$$:

$$
\text{KV cache} = 2 L\, H_{kv}\, d_h\, b \times \min(n, W)
$$

$$n$$ is the number of tokens so far. $$L$$ counts the layers and $$H_{kv}$$ the key/value heads. $$d_h$$ is the length of a key, and $$b$$ is the bytes per number.

Mistral 7B has 32 layers, 8 key/value heads and keys of 128. In 16-bit numbers that gives 131,072 bytes per token. At 32,768 tokens, all of them would take 4 GiB. A window of 4,096 takes **0.5 GiB**, 8 times less.

The time for one step also stops growing. I timed one attention step with 16 heads of size 128 in 16-bit numbers, on an Apple M5 Pro GPU:

{{FIG:p3_decode|Time for one step of attention while a model writes. Full attention gets slower with the length, because it reads the whole cache. With a window of 1,024 tokens the time stays flat.}}

| Tokens so far | Full attention | Window of 1,024 |
|---|---|---|
| 1,024 | 0.057 ms | 0.041 ms |
| 4,096 | 0.137 ms | 0.033 ms |
| 16,384 | 0.521 ms | 0.030 ms |
| 65,536 | 2.019 ms | 0.034 ms |
| 131,072 | 3.893 ms | 0.031 ms |

At 128K tokens the step with a window is about **125 times faster**. This is the attention alone, on keys and values that are already in place. The rest of the model takes the same time in both. At 1,024 tokens both columns do the same work, so the gap there (0.057 against 0.041) shows how rough these timings are.

<details>
<summary>Three more passages: the reach of Mistral and Longformer, and the 8 times smaller cache</summary>

> [!PAPER] Mistral 7B · Section 2, Architectural details · page 2
> [![The Mistral 7B paragraph on sliding window attention, with the theoretical attention span of about 131K tokens highlighted, next to the model architecture table](/img/attention/papers/mistral-span.png)](/img/attention/papers/mistral-span.png)
>
> **What it says:** "At the last layer, using a window size of W = 4096, we have a theoretical attention span of approximately 131K tokens." In practice, at 16K tokens, their kernels gave "a 2x speed improvement over a vanilla attention baseline".
>
> **What it means:**
>
> 32 layers × 4,096 = 131,072: the reach with real numbers, counted in the way of the paper. The table beside it shows 8 key/value heads for 32 query heads, so the model also uses GQA from Part 2.

> [!PAPER] Beltagy, Peters, Cohan (2020), Longformer · Section 3.1 · page 4
> [![The Longformer sentence stating that in a transformer with l layers the receptive field size at the top layer is l times w](/img/attention/papers/longformer-receptive.png)](/img/attention/papers/longformer-receptive.png)
>
> **What it says:** "In a transformer with $$\ell$$ layers, the receptive field size at the top layer is $$\ell \times w$$ (assuming $$w$$ is fixed for all layers)."
>
> **What it means:**
>
> The same idea, three years before Mistral 7B. Longformer reads in both directions, so its window has half of its $$w$$ words on each side.

> [!PAPER] Mistral 7B · Section 2, Rolling Buffer Cache · page 2
> [![The Mistral 7B rolling buffer cache paragraph, highlighting that on a 32k-token sequence it reduces cache memory usage by 8x without impacting model quality](/img/attention/papers/mistral-8x.png)](/img/attention/papers/mistral-8x.png)
>
> **What it says:** "On a sequence length of 32k tokens, this reduces the cache memory usage by 8x, without impacting the model quality."
>
> **What it means:**
>
> 32,768 ÷ 4,096 = 8. The calculation above, from the published settings of the model, gives the same.

</details>

The first tokens of the experiment above need a few places too. With $$S$$ first tokens and $$W$$ recent ones, the cache holds this much after $$n$$ tokens:

$$
\text{cache} = \min(n, S + W) \times \text{bytes per token}
$$

After 100 tokens it holds 100. After $$S + W$$ tokens it is full, and it never grows again. In my last row, $$S + W$$ = 4 + 1,020 = 1,024 tokens.

Qwen2.5-0.5B stores 24 layers × 2 heads × 64 numbers × 2 (key and value) × 2 bytes = 12,288 bytes per token. That makes at most 12 MiB, for a text of any length. (This is a calculation. My test only hides tokens with a mask, and it does not build the small cache.)

### The window, checked in code

The window is one more condition in the mask. A mask alone does not save any work: this code still computes the whole grid and then hides most of it. It is good for checking the results. Fast code skips whole blocks of hidden cells, and only the blocks at the edge of the window do a little extra work.

```python
def window_mask(T, W, device=None):
    """True where query i may look at key j: j <= i (causal) and i - j < W (inside the window)."""
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    return (j <= i) & (i - j < W)
```

I checked it with 24 random tokens and a window of 6:

```text
1. SWA vs PyTorch SDPA with the same mask:  max |diff| = 4.4e-16
   window wider than the text vs causal:   max |diff| = 0.0e+00
   change all 18 tokens outside the window of the last token:
      last output with sliding window moves by 0.0e+00
      last output with full attention moves by 0.65
```

The last lines are the real test. I replaced all 18 tokens outside the window with new random ones. With the window, the last output did not move at all.

**The reach.** I stacked 1 to 6 layers with a window of 4 and asked PyTorch for the **gradient** of the last output. The gradient is exactly zero for every input that has no effect. The layers reached 4, 7, 10, 13, 16 and 19 tokens, which is $$L \times 3 + 1$$ each time.

**The ring.** Here is the loop that writes one token at a time into $$W$$ places:

```python
k_cache = torch.zeros(H, W, d, dtype=torch.float64)                     # the whole cache: W slots, never more
v_cache = torch.zeros(H, W, d, dtype=torch.float64)
step_out = []
for i in range(T):
    xi = x[i:i + 1]
    qi = rope((xi @ Wq).view(1, H, d).transpose(0, 1), pos[i:i + 1])
    ki = rope((xi @ Wk).view(1, H, d).transpose(0, 1), pos[i:i + 1])
    vi = (xi @ Wv).view(1, H, d).transpose(0, 1)
    slot = i % W                                                        # position i goes to slot i mod W
    k_cache[:, slot], v_cache[:, slot] = ki[:, 0], vi[:, 0]
    n = min(i + 1, W)                                                   # how many slots are filled
    step_out.append(attend(qi, k_cache[:, :n], v_cache[:, :n], torch.ones(1, n, dtype=torch.bool)))
```

With 8 places and 50 tokens, it gives the same outputs as the whole text at once with a window mask. The largest difference was $$1.1 \times 10^{-15}$$, which is rounding.

## Mixing local and global layers

A model with only windows cannot look up an old word. A model that looks at everything pays for it in every layer. So many models **mix** the two:

- A **local** layer uses a window. It is cheap and has a short memory.
- A **global** layer uses full attention. It is expensive, but it can look at any earlier token.

{{SK:a3_mix|In short: most layers read only the last words, and a few can still look up anything. This is the pattern of Gemma 3.}}

| Model | Pattern | Window |
|---|---|---|
| Mistral 7B, first version | every layer local | 4,096 |
| Gemma 2 | 1 local, 1 global | 4,096 |
| Gemma 3 | 5 local, 1 global | 1,024 (512 in the 270M and 1B models) |
| gpt-oss | 1 local, 1 global | 128 |

Mistral 7B itself moved away from windows. [Version 0.2 of the model](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2) has full attention over 32K tokens again.

> [!PAPER] Gemma Team (2025), Gemma 3 Technical Report · Section 1 · page 1
> [![The Gemma 3 introduction, highlighting that a challenge with long context is the memory explosion of the KV cache during inference](/img/attention/papers/gemma3-memory.png)](/img/attention/papers/gemma3-memory.png)
>
> **What it says:** "A challenge with long context is the memory explosion of the KV cache during inference. To reduce this issue, we interleave multiple local layers between each global layer", with a pattern of 5 local layers for every global layer and "a smaller span of only 1024 tokens" for the local ones.
>
> **What it means:**
>
> The reason is **memory**, not only speed. The sums below show it: with only global layers, the cache at 128K tokens would be larger than the weights.

{{FIG:p3_gemma|The real pattern of Gemma 3 27B: five local layers (blue, window 1,024), then one global layer (orange), repeated. That gives 52 local and 10 global layers.}}

### The memory math

A global layer stores all $$n$$ tokens. A local layer stores at most $$W$$:

$$
\begin{aligned}
\text{KV cache} &= 2\, H_{kv}\, d_h\, b \\
&\quad \times \Big( L_{\text{global}}\, n + L_{\text{local}} \min(n, W) \Big)
\end{aligned}
$$

$$L_{\text{global}}$$ and $$L_{\text{local}}$$ count the global and the local layers. Try a toy with 1 global and 5 local layers, a window of 4 and a text of 16 tokens. The bracket is 1 × 16 + 5 × 4 = 36 stored tokens, against 6 × 16 = 96 with only global layers.

Now Gemma 3 27B, with $$H_{kv} = 16$$, $$d_h = 128$$ and 2 bytes per number, at 128K (131,072) tokens:

- One layer stores 2 × 16 × 128 × 2 = 8,192 bytes, or **8 KiB**, per token.
- A **global** layer keeps all 131,072 tokens: 1 GiB. The 10 global layers need 10 GiB.
- A **local** layer keeps 1,024 tokens: 8 MiB. The 52 local layers need 416 MiB.

Together that is **10.4 GiB**. With 62 global layers it would be **62 GiB**.

{{SCENE:attn_shelf|One tower for each layer of Gemma 3 27B. The height is the number of tokens that the layer stores, so the filled space is the memory. Watch the ten global layers at the back grow while the other 52 stay flat. Then make all layers global.}}

| Tokens | All layers global | 5 local, 1 global | Smaller by |
|---|---|---|---|
| 1,024 | 0.48 GiB | 0.48 GiB | 1.0 |
| 4,096 | 1.94 GiB | 0.72 GiB | 2.7 |
| 16,384 | 7.75 GiB | 1.66 GiB | 4.7 |
| 131,072 | 62.00 GiB | 10.41 GiB | 6.0 |

Eight separate chats of that length need eight times as much, about 83 GiB, and the weights come on top.

The arithmetic shrinks in the same way. With $$C_{\text{full}}$$ and $$C_{\text{window}}$$ for the comparisons of the first section, all layers together need, for each head:

$$
L_{\text{global}}\, C_{\text{full}} + L_{\text{local}}\, C_{\text{window}}
$$

For Gemma 3 27B at 128K tokens that is 10 × 8.59 billion + 52 × 0.134 billion = 92.9 billion, against 532.6 billion. That is 5.7 times less.

Both gains have a limit. They can never pass 62 ÷ 10 = 6.2, because the global layers still grow with the text. At 128K tokens they already hold 96% of the cache. For gpt-oss-20b, half of the layers are global. At 128K tokens its cache falls from 6 GiB to 3 GiB.

Do the local layers cost quality? The Gemma team tested it.

> [!PAPER] Gemma 3 · Section 5, Ablations · page 6, Figure 3
> [![Figure 3 of the Gemma 3 report: change in perplexity as the local to global ratio goes from 1:1 to 7:1 for 2B and 9B models, staying almost flat](/img/attention/papers/gemma3-figure3.png)](/img/attention/papers/gemma3-figure3.png)
>
> **What it says:** "The impact is minimal, even with 7-to-1 local to global." All the lines stay within about ±0.03 perplexity.
>
> **What it means:**
>
> The plot shows the change in perplexity against the 1 to 1 pattern of Gemma 2. Most layers do not need to see far back, as long as a few still can.

### Why the two kinds of layers count positions differently

Mixed layers bring one more change. RoPE cuts a key into pairs of numbers and turns each pair a little more at every step of the text ([Part 2](attention-2-mqa-gqa-mla.md#why-position-needs-its-own-key)). For a key with $$d$$ numbers, pair $$i$$ turns by this angle per step:

$$
\theta_i = \text{base}^{-2(i-1)/d}, \qquad i = 1, \dots, d/2
$$

After $$m$$ steps the pair has turned by $$m\,\theta_i$$. So two words that are $$m$$ steps apart differ by exactly that angle. A small example: with $$d = 4$$ and a base of 10,000, the second pair turns by 0.01 radians per step. Two words 100 steps apart differ by 1 radian, about 57°.

The last pair turns slowest. After this many tokens it has made one full circle and starts again:

$$
\text{period} = \frac{2\pi}{\theta_{d/2}} = 2\pi \cdot \text{base}^{(d-2)/d}
$$

With $$d = 128$$ and the usual base of 10,000, that is 6.28 × 8,660 = about **54,000 tokens**. A text of 128K tokens is longer, so even the slowest pair goes around more than twice. With a base of 1,000,000, the period is about **5 million tokens**. The larger Gemma 3 models also divide the angles of the global layers by 8, which makes it about 40 million.

(This is one pair only. The faster pairs repeat much earlier, and all pairs together do not repeat at the same time. So the period is a guide, and not a hard limit.)

> [!PAPER] Gemma 3 · Section 2, Long context · page 2
> [![The Gemma 3 paragraph on long context, highlighting the increase of the RoPE base frequency from 10k to 1M on global layers while local layers keep 10k](/img/attention/papers/gemma3-rope.png)](/img/attention/papers/gemma3-rope.png)
>
> **What it says:** "We increase RoPE base frequency from 10k to 1M on global self-attention layers, and keep the frequency of the local layers at 10k."
>
> **What it means:**
>
> Global layers compare words that are up to 128K tokens apart, so they need slow turns. Local layers never compare words that are more than 1,024 tokens apart, so they keep the usual setting.

<details>
<summary>Three more passages: Longformer, Gemma 2 and the memory of Gemma 3</summary>

> [!PAPER] Longformer · Section 3.1, Attention Pattern · page 3, Figure 2
> [![Figure 2 of the Longformer paper: full n squared attention, sliding window attention, dilated sliding window and global plus sliding window patterns](/img/attention/papers/longformer-figure2.png)](/img/attention/papers/longformer-figure2.png)
>
> **What it says:** (a) full attention; (b) a sliding window; (c) a **dilated** window that skips every other token to reach further at the same cost; (d) a window plus a few **global** tokens (the full rows and columns) that see and are seen by everything.
>
> **What it means:**
>
> A dark cell means "may look". Pattern (c) looks at every second word, so it reaches twice as far at the same cost and skips some near words.
>
> Pattern (d) is the ancestor of today's mixed layers. Longformer mixed the two kinds inside one layer. Gemma and gpt-oss mix them from layer to layer. Its global tokens also remind us of the first words in the experiment above.

> [!PAPER] Gemma Team (2024), Gemma 2 · Section 2 · page 2
> [![The Gemma 2 paragraph stating that local sliding window and global attention alternate in every other layer, with a 4096-token window and an 8192-token global span](/img/attention/papers/gemma2-alternate.png)](/img/attention/papers/gemma2-alternate.png)
>
> **What it says:** Local and global attention alternate "in every other layer. The sliding window size of local attention layers is set to 4096 tokens, while the span of the global attention layers is set to 8192 tokens."
>
> **What it means:**
>
> The longest text is 8,192 tokens, and the window covers half of it. So the cache of Gemma 2 shrinks only to three quarters. Gemma 3 pushed the same idea much further.

> [!PAPER] Gemma 3 · Section 5 · page 7, Figure 6
> [![Figure 6 of the Gemma 3 report: KV cache memory versus context length for a 2B model, global only against the 5:1 pattern with a 1024 window](/img/attention/papers/gemma3-figure6.png)](/img/attention/papers/gemma3-figure6.png)
>
> **What it says:** Global-only grows to about 7,000 MB at 128K tokens; the 5:1 design with 1,024-token windows stays near 1,100 MB.
>
> **What it means:**
>
> The authors measured the same shape as the calculation above, here for a 2B model. The red line still grows, because of the global layers.

</details>

## Sparse attention: let the model choose

A window is a **fixed** rule. But sometimes the important word is far away. It can be a name from chapter 1, or the question at the start of a long chat. Can the model pick the words itself?

Early sparse transformers ([Child et al., 2019](https://arxiv.org/abs/1904.10509)) still used fixed patterns, such as the last few tokens plus tokens at regular steps. To pick freely, you need to know which words score highest. But the scores are the very work that you want to avoid.

**DeepSeek Sparse Attention (DSA)**, from DeepSeek-V3.2 in 2025, solves this with two readers. A small, cheap scout gives every earlier word a rough score. The large attention then reads only the winners.

{{SK:a3_scout|In short: a small scout scores all words quickly. The expensive attention reads only the best ones.}}

### Piece 1: the lightning indexer

The scout is called the **lightning indexer**. For the current token $$t$$ and an earlier token $$s$$ it computes one number:

$$
I_{t,s} = \sum_{j=1}^{H^I} w^I_{t,j} \cdot \operatorname{ReLU}\!\left(q^I_{t,j} \cdot k^I_s\right)
$$

- $$H^I$$ is the number of heads of the indexer.
- $$q^I_{t,j}$$ is the small query of token $$t$$ for indexer head $$j$$.
- $$k^I_s$$ is the small key of token $$s$$. All indexer heads share it.
- $$w^I_{t,j}$$ is a learned multiplier. A positive one raises the score when head $$j$$ matches, and a negative one lowers it.
- $$\operatorname{ReLU}(x) = \max(0, x)$$ keeps positive numbers and turns negative ones into 0.

By hand, with two heads and the weights 1 and 0.5:

| Word | Head 1: q · k | Head 2: q · k | After ReLU | Index score |
|---|---|---|---|---|
| A | 2 | −3 | 2 and 0 | 1 × 2 + 0.5 × 0 = **2** |
| B | −1 | 1 | 0 and 1 | 1 × 0 + 0.5 × 1 = **0.5** |
| C | 3 | 2 | 3 and 2 | 1 × 3 + 0.5 × 2 = **4** |

If the second weight were −0.5, C would get 3 − 0.5 × 2 = 2.

There is no softmax and no value. The indexer does not have to *read* the words. It only has to **rank** them.

> [!PAPER] DeepSeek-V3.2 · Section 2.1 · page 3, Equation (1)
> [![Equation 1 of the DeepSeek-V3.2 paper: the lightning indexer score as a weighted sum over indexer heads of ReLU of query-key dot products](/img/attention/papers/dsv32-indexer.png)](/img/attention/papers/dsv32-indexer.png)
>
> **What it says:** Exactly the equation above, with each symbol explained: $$H^I$$ indexer heads, $$q^I_{t,j}$$ and $$w^I_{t,j}$$ from the query token, $$k^I_s$$ from the earlier token. "Given that the lightning indexer has a small number of heads and can be implemented in FP8, its computational efficiency is remarkable."
>
> **What it means:**
>
> FP8 means numbers of 8 bits, half the size of the usual 16. They are less exact, but good enough for a ranking.

### Piece 2: top-k token selection

Keep the $$k$$ tokens with the highest scores, and run the real attention on those only:

$$
S_t = \operatorname{Top\text{-}k}\big(I_{t,:}\big)
$$

$$
u_t = \operatorname{Attn}\big(h_t, \{\, c_s : s \in S_t \,\}\big)
$$

$$I_{t,:}$$ means the scores that token $$t$$ gives to itself and to all earlier tokens. Later tokens are hidden first, as always.

$$S_t$$ is the set of chosen tokens. $$h_t$$ is the vector of the current token. $$c_s$$ is what the cache holds for token $$s$$, and $$u_t$$ is the result. In the example with $$k = 2$$, the set is {A, C}, and B is never read. DeepSeek-V3.2 uses $$k = 2{,}048$$.

The index scores only choose. After that, the large attention computes its own scores $$z_s$$ and shares them out among the chosen tokens:

$$
u_t = \sum_{s \in S_t} \frac{e^{z_s}}{\sum_{r \in S_t} e^{z_r}}\; v_s
$$

This is the softmax of Part 1, with fewer words in it, for one head with the values $$v_s$$. By hand: say that full attention would give A, B and C the shares 0.2, 0.5 and 0.3. Without B, the shares of A and C must add up to 1 again. They become 0.2 ÷ 0.5 = 0.4 and 0.3 ÷ 0.5 = 0.6.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · Section 2.1 · page 4, Figure 2
> [![Figure 2 of the DeepSeek-V3.2 paper: the MLA attention architecture with the lightning indexer and top-k selector added in green](/img/attention/papers/dsv32-figure2.png)](/img/attention/papers/dsv32-figure2.png)
>
> **What it says:** The lightning indexer (green box) reads the input $$h_t$$ through its own small queries $$q^I_{t,j}$$, keys $$k^I_t$$ and weights $$w^I_{t,j}$$, scores all earlier tokens (the little bar chart), and the "Top-k Selector" passes only the best entries $$[c_t^{KV}; k_t^R]$$ to the main "Multi-Query Attention (Core Attention)".
>
> **What it means:**
>
> The black parts are MLA from Part 2: the note $$c_t^{KV}$$ and the position key $$k_t^R$$. The green parts are new. So DSA does not replace MLA. It stands in front of it like a filter.
>
> "Multi-Query" here means that all heads read the same stored note. So one choice of tokens serves all 128 heads.

One thing does not get smaller. DSA must **keep** every token in memory, because any of them may be chosen later. The scout even adds a little: a key of 128 small numbers for every token in every layer, about 1 GiB at 128K tokens. A window saves memory and reading. DSA saves reading and arithmetic.

### Which one to use?

| | Each token looks at | KV cache | Can it look up an old word? | Used by |
|---|---|---|---|---|
| **Full attention** | all earlier tokens | grows | yes | most models, in at least some layers |
| **Sliding window** | the last W | fixed | no, only indirectly | the first Mistral 7B |
| **First words + window** | the first few and the last W | fixed | only the first few | StreamingLLM |
| **Local and global layers** | the last W, or all | grows slowly | yes, in global layers | Gemma 2 and 3, gpt-oss |
| **DSA** | k tokens that it picks | grows | yes, if the scout picks it | DeepSeek-V3.2 |

To *run* a model, use the pattern it was trained with. To *design* one, ask what must be found again. If memory must stay fixed, take windows, and test what happens to old facts. If old facts must be found, compare mixed layers with learned selection on that task.

**That is the main idea.** Look at the near words, keep the first ones, and find a cheap way to the few far words that matter. The next sections show the price of DSA, how it learns, and what happened when I built one.

## What the scout costs, and what it saves

The large attention now reads at most $$k$$ tokens for each query. For a text of $$T$$ tokens, its work grows with $$T \times k$$ and not with $$T^2$$. The indexer still scores every pair, so its work still grows with $$T^2$$. Is that a good trade?

The published settings of DeepSeek-V3.2 answer it. The indexer has 64 heads with keys of 128 numbers. The large attention has 128 heads, and each compares with a stored entry of 512 + 64 = 576 numbers. Count the multiplications for the scores only, with both models reading the stored notes directly:

$$
\begin{aligned}
\text{dense} &\approx P \times 128 \times 576 \\
\text{DSA} &\approx \underbrace{P \times 64 \times 128}_{\text{indexer}} + \underbrace{T\,k \times 128 \times 576}_{\text{large attention}}
\end{aligned}
$$

$$P = T(T+1)/2$$ is the number of pairs from the first section. At $$T$$ = 131,072 tokens and $$k$$ = 2,048:

| | Pairs | Multiplications per pair | Total |
|---|---|---|---|
| Dense attention | 8.59 billion | 73,728 | $$6.3 \times 10^{14}$$ |
| DSA: indexer | 8.59 billion | 8,192, in 8 bits | $$7.0 \times 10^{13}$$ |
| DSA: large attention | at most 0.27 billion | 73,728 | $$2.0 \times 10^{13}$$ |
| **DSA in total** | | | $$9.0 \times 10^{13}$$ |

That is about **7 times less**. The indexer touches every pair, but each touch is 9 times cheaper. The large attention touches 32 times fewer pairs.

That was the sum over a whole text. For **one new token**, with $$n$$ tokens to look at, count one row:

$$
\begin{aligned}
C_{\text{dense}} &= 73{,}728\, n \\
C_{\text{DSA}} &= 8{,}192\, n + 73{,}728\, \min(n, k)
\end{aligned}
$$

At $$n$$ = 131,072 that is 9.66 billion against 1.22 billion, about **8 times less**. With $$n$$ = 1,000 the scout is only extra work, because nothing is left out: 73.7 million against 81.9 million.

The gain is smaller while a model reads a prompt. There the older dense model first rebuilds its keys ([Part 2](attention-2-mqa-gqa-mla.md#never-rebuild-the-keys)), and one comparison takes only 128 + 64 = 192 multiplications. That makes $$2.1 \times 10^{14}$$ in total, and DSA needs about 2.3 times less.

This counts arithmetic only. Real speed also depends on memory and on the GPU code. DeepSeek measured the real cost:

> [!PAPER] DeepSeek-V3.2 · Section 2.3 · page 6, Figure 3
> [![Figure 3 of the DeepSeek-V3.2 paper: cost per million tokens against token position for prefilling and decoding, DeepSeek-V3.1-Terminus rising steeply and DeepSeek-V3.2 staying low](/img/attention/papers/dsv32-figure3.png)](/img/attention/papers/dsv32-figure3.png)
>
> **What it says:** With dense attention, cost grows steadily with position: a token at position 128K costs about \$2.1 per million to decode. With DSA it stays near \$0.25. For short texts (the far left) DSA is slightly more expensive, because the indexer is extra work.
>
> **What it means:**
>
> The blue lines are the older model with dense attention (V3.1-Terminus), and the orange lines are V3.2 with DSA. The prices are for rented H800 GPUs, and I read them from the plot.
>
> For a short text, DSA costs a little more, because the indexer is extra work. The gain comes with the length: long documents, long chats and long chains of reasoning.

<details>
<summary>The cost argument in the words of the paper</summary>

> [!PAPER] DeepSeek-V3.2 · Section 2.3, Inference Costs · page 5
> [![The DeepSeek-V3.2 inference cost paragraph: DSA reduces core attention complexity from O(L squared) to O(Lk), while the lightning indexer still has O(L squared) complexity but much less computation](/img/attention/papers/dsv32-complexity.png)](/img/attention/papers/dsv32-complexity.png)
>
> **What it says:** "DSA reduces the core attention complexity of the main model from $$O(L^2)$$ to $$O(Lk)$$". The indexer "still has a complexity of $$O(L^2)$$", but "requires much less computation compared with MLA".
>
> **What it means:**
>
> The paper writes $$L$$ for the length of the text. $$O(L^2)$$ means "grows with the square of the length". $$O(Lk)$$ means "grows with the length times a fixed number". The table above puts numbers on "much less".

</details>

## How the indexer learns: two training stages

A new indexer is random. It learns by copying the attention of the model itself.

**Stage 1, the warm-up.** Keep full attention, freeze the model, and train only the indexer. Its target is where the model really looks. Add up the shares of all heads, and divide by the total so that they sum to 1:

$$
p_{t,s} = \frac{\sum_{h} A^{(h)}_{t,s}}{\sum_{s'} \sum_{h} A^{(h)}_{t,s'}}
$$

$$A^{(h)}_{t,s}$$ is the share that head $$h$$ gives from token $$t$$ to token $$s$$. With two heads that give the shares (0.8, 0.2) and (0.4, 0.6), the sums are (1.2, 0.8). The total is 2, so the target is (0.6, 0.4).

The indexer's scores go through softmax, and the loss measures how far they are from the target:

$$
\mathcal{L}^I = \sum_t D_{\mathrm{KL}}\Big(p_{t,:} \,\Big\|\, \operatorname{softmax}(I_{t,:})\Big)
$$

$$D_{\mathrm{KL}}$$ is the **KL divergence**. It measures how badly a guess $$q$$ fits a target $$p$$, where both are lists of shares:

$$
D_{\mathrm{KL}}(p \,\|\, q) = \sum_s p_s \ln \frac{p_s}{q_s}
$$

It is 0 when the two lists are the same. The order matters: the target comes first. By hand, for the target (0.5, 0.5) and the guess (0.25, 0.75): 0.5 × ln 2 + 0.5 × ln 0.667 = 0.347 − 0.203 = **0.144**. Training pushes this number down.

DeepSeek ran this stage for only 1,000 steps on 2.1 billion tokens, with a learning rate of $$10^{-3}$$.

**Stage 2, sparse training.** Switch on the selection, and train the **whole** model to work with it. This took 15,000 steps and 943.7 billion tokens. The indexer still learns only from its KL loss, and the rest of the model only from its normal loss. But now only the chosen tokens count:

$$
\mathcal{L}^I = \sum_t D_{\mathrm{KL}}\Big(p_{t,S_t} \,\Big\|\, \operatorname{softmax}(I_{t,S_t})\Big)
$$

$$S_t$$ is the set of chosen tokens. The model now attends only to those, so its shares $$p_{t,S_t}$$ add up to 1 over the set. The indexer's softmax also runs over the set alone.

By hand, with {A, C} from above: the shares are (0.4, 0.6). The index scores 2 and 4 become (0.12, 0.88) after softmax. The loss is 0.4 × ln(0.4 ÷ 0.119) + 0.6 × ln(0.6 ÷ 0.881) = 0.484 − 0.230 = **0.254**. B plays no part.

DeepSeek reports no substantial loss of quality. It compared DeepSeek-V3.2-Exp, the first model with DSA, with the dense model it started from, DeepSeek-V3.1-Terminus.

## I trained a lightning indexer on a real model

I built a small DSA for **Qwen2.5-0.5B** and ran stage 1 as described. The model is frozen, and each of its 24 layers gets its own indexer.

- An indexer has 4 heads of size 32, one shared key per token, ReLU and the weights $$w$$.
- RoPE turns its queries and keys, so it knows positions.
- It has **148,736 weights**, about 8% of the attention layer that it serves (1,836,160).
- It trained for 400 steps on six pieces of *The Adventures of Sherlock Holmes*. The test text is another book, *Pride and Prejudice*.

In the code, `HI` is the number of indexer heads (4) and `DI` is the count of numbers in each small key (32). The last lines are the equation of the indexer: match, keep the positive part, weigh the heads, add up.

```python
class LightningIndexer(torch.nn.Module):
    """I[t, s] = sum_j w[t, j] * ReLU(q[t, j] . k[s])   (DeepSeek-V3.2, eq. 1). One shared key per token."""
    def __init__(self, d_model):
        super().__init__()
        self.norm = torch.nn.LayerNorm(d_model)            # Qwen's hidden states have a few huge values; tame them
        self.q = torch.nn.Linear(d_model, HI * DI, bias=False)
        self.k = torch.nn.Linear(d_model, DI, bias=False)
        self.w = torch.nn.Linear(d_model, HI, bias=False)

    def forward(self, h):                                  # h: (T, d_model)
        n, h = h.shape[0], self.norm(h)
        q = rope(self.q(h).view(n, HI, DI).transpose(0, 1))   # (HI, T, DI)
        k = rope(self.k(h))                                # (T, DI)
        match = F.relu(q @ k.T)                            # (HI, T, T): one grid per head
        weight = self.w(h).T                               # (HI, T)
        return torch.einsum('jt,jts->ts', weight, match)   # (T, T): one score per pair
```

This gives a score to every pair, also to future words. So the future is hidden before training and before the selection:

```python
scores = indexer(h).masked_fill(~CAUSAL, float('-inf'))
chosen = scores.topk(k, dim=-1).indices
```

(An early word has fewer than `k` words before it. For those rows, the hidden places that `topk` returns are thrown away again.)

> [!WARNING] A real problem: "dead" indexers
> In my first run, the loss of the last two layers stood still at exactly 6.627. That is the loss of a flat guess: the average of $$\ln t$$ over positions 1 to 2,048. When all ReLU outputs are zero, every token gets the same score, and no training signal comes back. That fits what I saw.
>
> (My code prints $$-\sum_s p_s \ln q_s$$. That is the KL divergence plus a number that depends only on the target. Training is the same.)
>
> My explanation is a few enormous values in the vectors of Qwen, which throw the first updates too far. I added a LayerNorm on the input and a limit on the size of the gradient. With both, all 24 layers trained.

### Result 1: does it pick the tokens the model really attends to?

I measured what part of the model's real attention lands on the chosen tokens. For one token $$t$$ that is

$$
\text{caught}_t = \sum_{s \in S_t} p_{t,s}
$$

Here $$p_{t,s}$$ is the target from above: the shares of full attention, averaged over the heads. If A, B and C have the shares 0.5, 0.3 and 0.2, then choosing A and C catches 0.7. The table shows the average over all layers and over positions 1,024 to 2,047.

| Tokens chosen | The last ones | First 4 + last | Trained indexer |
|---|---|---|---|
| 64 | 42.3% | 72.1% | **77.6%** |
| 256 | 52.0% | 82.0% | **88.7%** |

Did the training do that? I tested an untrained indexer in the first layer. With 64 tokens it caught 4.2% there. After training, the indexer of the same layer caught 63.1%.

The trained one beats the strong rule "first 4 plus window" with both budgets. Nobody told it about the first words or the recent words. It found them alone, plus some far words.

{{FIG:p3_cov|Layer by layer, the part of the real attention that 64 tokens catch. The trained indexer (blue) is above "4 sinks + window" (orange) in every layer.}}

{{FIG:p3_pick|One real query, the last token of a test piece, in layer 13. The two choices share 58 of 64 tokens (blue). The lower part enlarges the end of the text, where most of them stand. Orange: only the model looks there. Green: only the indexer picked it.}}

### Result 2: does the model still work with sparse attention?

Now **every layer** of Qwen reads only the tokens that its indexer picks. Perplexity again, lower is better:

{{FIG:p3_ppl|Perplexity when each token may look at only 64 or 256 earlier tokens, chosen in three ways, against full attention. The trained indexer comes closest.}}

| Tokens it may look at | The last ones | The first 4 + the last ones | Trained indexer | Full attention |
|---|---|---|---|---|
| 64 | 132.7 | 22.45 | **18.93** | 17.39 |
| 256 | 67.9 | 18.83 | **17.62** | 17.39 |

With 256 tokens the model reaches 17.62, against 17.39 for full attention, **and the model itself was never retrained**. Full attention reads 1,024 to 2,047 tokens for these guesses.

> [!NOTE] What this does and does not show
> - It shows **quality**: a small indexer can find the right words, even in a model that was not trained for it.
> - It does **not** show speed. My code still computes the full grid of scores and then hides most of it. A real gain needs GPU code that fetches only the chosen tokens.
> - It does **not** show that single facts are found again. Perplexity is an average over the whole text. A model can score well and still miss one name from an early chapter.
> - It is only stage 1. DeepSeek's stage 2 also trains the model.
> - It is one small model, one test book and texts of 2,048 tokens. Read the numbers as an example, not as a benchmark.

## Summary

- Full attention makes $$T(T+1)/2$$ comparisons in each head: **8.6 billion** at 128K tokens.
- A **sliding window** hides every token that is $$W$$ or more steps back. Layers on top of each other still reach $$L(W-1)+1$$ tokens.
- A **ring** stores token $$i$$ in place $$i \bmod W$$. The memory stops growing. In a separate timing at 128K tokens, attention over the last 1,024 took 0.031 ms, and over all of them 3.893 ms.
- A model that was not trained with a window can **break** without its first tokens. For Qwen2.5-0.5B, perplexity 17.4 became 509. With 4 first tokens it was 17.8.
- **Local and global layers** together keep direct access to old words. The cache of Gemma 3 27B at 128K tokens is 10.4 GiB instead of 62.
- **DeepSeek Sparse Attention** ranks all words with a small indexer and reads only the best 2,048. At 128K tokens, the scores need about 8 times less arithmetic for one new token, and 7 times less over the whole text.
- My indexer for Qwen2.5-0.5B caught 77.6% of the attention with 64 tokens. With 256 tokens the perplexity was 17.62, against 17.39.

<details>
<summary>Run it yourself, and the output of both scripts</summary>

- [`code/attention/part3_sparse.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part3_sparse.py): the window, the reach, the ring, the memory and the timing. It runs in seconds.
- [`code/attention/part3_qwen.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part3_qwen.py): Qwen2.5-0.5B with windows and first tokens, and the 24 indexers. It downloads the model (about 1 GB) and two public-domain books. It takes about 2 minutes on an Apple M5 Pro.

```bash
pip install torch transformers
python part3_sparse.py     # writes results/part3.json
python part3_qwen.py       # writes results/part3_qwen.json
```

<figure class="fig"><img src="/img/attention/part3-sparse-run.png" alt="Terminal output of part3_sparse.py: sliding-window checks, receptive field, rolling cache, KV memory and decode timing" loading="lazy" /><figcaption>Output of part3_sparse.py on an Apple M5 Pro.</figcaption></figure>

<figure class="fig"><img src="/img/attention/part3-qwen-run.png" alt="Terminal output of part3_qwen.py: window and sink perplexities, indexer warm-up losses per layer, attention captured and sparse perplexities" loading="lazy" /><figcaption>Output of part3_qwen.py. The tests took 106 seconds, after the model was loaded.</figcaption></figure>

</details>

**Next:** all of these still keep a list of old words and look things up in it. [Part 4](attention-4-linear-hybrid.md) replaces the list with a **memory of fixed size**.

## References

1. A. Q. Jiang et al. [*Mistral 7B*](https://arxiv.org/abs/2310.06825). 2023.
2. I. Beltagy, M. E. Peters, A. Cohan. [*Longformer: The Long-Document Transformer*](https://arxiv.org/abs/2004.05150). 2020.
3. R. Child, S. Gray, A. Radford, I. Sutskever. [*Generating Long Sequences with Sparse Transformers*](https://arxiv.org/abs/1904.10509). 2019.
4. G. Xiao, Y. Tian, B. Chen, S. Han, M. Lewis. [*Efficient Streaming Language Models with Attention Sinks*](https://arxiv.org/abs/2309.17453). ICLR 2024.
5. Gemma Team. [*Gemma 2: Improving Open Language Models at a Practical Size*](https://arxiv.org/abs/2408.00118). 2024.
6. Gemma Team. [*Gemma 3 Technical Report*](https://arxiv.org/abs/2503.19786). 2025.
7. DeepSeek-AI. [*DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*](https://arxiv.org/abs/2512.02556). 2025.
8. Model configurations: [Mistral-7B-v0.1](https://huggingface.co/mistralai/Mistral-7B-v0.1), [Gemma 3 27B](https://huggingface.co/google/gemma-3-27b-it), [Gemma 2 9B](https://huggingface.co/google/gemma-2-9b), [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b), [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B).
9. Texts: [*Pride and Prejudice*](https://www.gutenberg.org/ebooks/1342) and [*The Adventures of Sherlock Holmes*](https://www.gutenberg.org/ebooks/1661), Project Gutenberg.
