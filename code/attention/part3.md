---
title: "Sliding-Window Attention and the First Token"
description: "A model that may look only at the last words is cheap. Cut off its first token, and it can break."
date: 2026-10-04
tags: [attention, sparse-attention, long-context, llm]
series: "Attention, From the Ground Up"
series_part: 3
motif: graph
accent: "#f0a35e"
---

I asked a small language model to guess the next word of *Pride and Prejudice*, again and again, and scored its guesses. The score is called **perplexity**, and lower is better. A score of 17 is as good as a blind guess between 17 equally likely words.

| The model may look at | Perplexity |
|---|---|
| Everything before | **17.4** |
| Only the last 1,024 tokens | **509** |
| The first 4 tokens, and the last 1,020 | **17.8** |

(A token is a word or a part of a word.) The last two rows look at the same number of tokens. Only four places differ. Why do those four matter so much?

The answer matters for every model that reads long texts. Looking at everything is expensive, and most of that looking is waste. [Grouped-query attention](attention-gqa.md) and its relatives made each token **store less**. From here on, each token **looks at less**.

> [!TIP] The whole idea in one minute
> In normal attention, every word looks at every earlier word. Twice the text means four times the work. There are three ways out.
>
> A **sliding window** looks only at the last words. **Mixed layers** use a window in most layers and look at everything in a few. **Learned sparse attention** lets the model pick the words that matter.
>
> The first words need special care. Many heads put their attention on the first token when they have nothing to say. Take that token away, and a model that was not trained for it breaks.

{{SK:a3_map|In short: the full cost in line 1, and four ways to skip words.}}

This page tells lines 1 to 3. Line 4 is [local and global layers](attention-local-and-global-layers.md), and line 5 is [DeepSeek Sparse Attention](attention-sparse-attention-dsa.md).

## The problem: everyone looks at everyone

In [self-attention](attention-1-self-attention.md), the query of each token is compared with the keys of the tokens before it. One *comparison* is one query against one key.

How many comparisons does a text need? The first token sees only itself. The second sees two tokens, and token number 8 sees eight. So a model that *reads* a text of 8 tokens makes 1 + 2 + … + 8 = **36** comparisons. When the text grows by one more token, it needs only the new row: **9**.

Reading a whole text of $$T$$ tokens takes this many, in one head of one layer:

<!--EQ: The cost of looking at everything | How many pairs of tokens one head compares when it reads a text of T tokens.-->
$$
1 + 2 + 3 + \dots + T = \frac{T\,(T+1)}{2}
$$

For 8 tokens that is 8 × 9 ÷ 2 = 36 again. For 16 tokens it is 16 × 17 ÷ 2 = 136, almost four times as many. This is **quadratic** growth: the cost follows the square of the length.

Now let each token look at no more than the last $$W$$ tokens. The first $$W$$ tokens fill a small triangle, and every later token adds exactly $$W$$ comparisons. For a text of at least $$W$$ tokens that makes:

<!--EQ: The cost of a window | How many pairs are left when each token looks at no more than the last W tokens, in a text of at least W tokens.-->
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

(The second line is for a text much longer than the window. The matrices that make the queries, keys and values are not counted. [The cost of attention](attention-the-cost-and-flashattention.md) counts them too.)

A small case first: 8 tokens, a window of 3 and $$d = 4$$. Full attention takes 4 × 4 × 36 = 576 operations. The window takes 4 × 4 × 21 = 336.

With $$d = 128$$ and 128K tokens, that is 4.4 trillion operations for full attention and 69 billion for the window.

There is a second cost while the model writes. The cache of keys and values grows by one token at each step, and every step reads all of it.

{{SCENE:attn_grid|Six layers of a model, one plate each. A row is a word, and a cell is an earlier word that it reads. Watch the text grow downwards, and change the pattern. Full attention becomes a solid block. A window leaves a thin band. The mixed model is thin too, except for its last plate.}}

Most of these comparisons are almost for nothing. [A test on a real model](attention-sparse-attention-dsa.md#sparse-attention-let-the-model-choose) shows that the first 4 and the last 60 tokens catch 72% of all attention.

## Sliding-window attention (SWA)

The simplest way out: **each token looks only at the last $$W$$ tokens**, itself included.

[A mask](attention-all-words-at-once.md) $$M$$ already hides the future. The window uses the same formula with a stricter mask:

$$
\begin{aligned}
&\text{Attention}(Q, K, V) = \\
&\quad \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d}} + M\right) V
\end{aligned}
$$

<!--EQ: The mask of a sliding window | It hides the future and every token that is W or more steps back.-->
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

I tested **Qwen2.5-0.5B** on four pieces of *Pride and Prejudice*, each 2,048 tokens long. Only the second half counts, tokens 1,024 to 2,047, because there even the widest window cuts something off (from the second guess on). In each row, both rules look at the same number of tokens. The second rule keeps the first $$S = 4$$ tokens visible and shortens the window by 4:

<!--EQ: The mask with first tokens | A window that also keeps the first S tokens of the text visible.-->
$$
M_{ij} = \begin{cases} 0 & \text{if } 0 \le i - j < W \\ 0 & \text{if } j \le S \text{ and } j \le i \\ -\infty & \text{otherwise} \end{cases}
$$

With $$S = 2$$ and $$W = 3$$, token 7 sees the tokens 1, 2, 5, 6 and 7.

| Tokens it may look at | Only the last ones | The first 4 + the last ones | Full attention |
|---|---|---|---|
| 64 | 132.7 | 22.45 | 17.39 |
| 256 | 67.9 | 18.83 | 17.39 |
| 1,024 | **508.9** | **17.80** | 17.39 |

{{SK:a3_sinks|In short: a window alone breaks a normal model. The same number of words, with the first four among them, almost repairs it.}}

Four tokens are 0.4% of the window of 1,024. I also tried only **one** first token, with the same total. The scores were 22.39, 18.86 and 17.81, so one is enough for this model. How can one token do that?

### Why the first token matters

The shares of softmax must add up to 1. So a head with nothing to look for still has to put its attention somewhere. Many heads learn to put it on the first token, which every later token can see. In [the heads of a real model](attention-what-real-heads-learn.md), 68% of the heads gave it more than half of their attention in one short sentence. This is the **attention sink**.

Now follow one such head with made-up numbers. The first token gets 90% of the attention, and all the others share the remaining 10%. Then a window cuts the first token off. The others must now share 100%, so each of them becomes **ten times larger**.

{{SK:a3_push|In short: softmax always hands out 100%. Without its place to rest, a quiet head becomes loud.}}

The head meant to say "nothing to report". Now it sends a loud mix of words that it did not want. This happens in many heads and many layers at once.

{{SCENE:attn_cutoff|One quiet head while the text grows. The blue bar is the share of the first word, and the column on the right adds up the shares of all the others. Watch the seventh word: the window moves, the blue bar is gone, and every other word shoots up. Then keep the first word.}}

Is it the meaning of those four words? The authors of the next paper tested that on Llama-2-13B. They replaced the first 4 tokens by 4 line breaks. The perplexity was 5.60, against 5.40 with the real tokens and 5,158 without any. An empty place to rest is almost as good.

> [!PAPER] Xiao et al. (2023), StreamingLLM · Section 1 · page 2, Figure 1
> [![Figure 1 of the StreamingLLM paper comparing dense attention, window attention, sliding window with re-computation and StreamingLLM, with their complexity and perplexity](/img/attention/papers/streaming-figure1.png)](/img/attention/papers/streaming-figure1.png)
>
> **What it says:** (a) Dense attention: $$O(T^2)$$ and PPL 5,641 (broken, because the text is longer than training). (b) Window attention: cheap, but PPL 5,158: it "breaks when initial tokens are evicted". (c) Recomputing a window for each token works (PPL 5.43) but is very slow. (d) StreamingLLM, window plus the first few tokens (yellow, the attention sink): cheap **and** PPL 5.40.
>
> **What it means:**
>
> Four ways to run Llama-2-13B on a text of 65,000 tokens, with the cost and the perplexity (PPL). Compare (b) with (d). The only difference is a handful of first tokens, and the perplexity goes from 5,158 to 5.40.

StreamingLLM also gives the tokens in its cache new position numbers when old ones leave. (So it stores the keys before RoPE turns them.) I kept the old numbers and changed only what is visible. The lesson is the same: **do not force a plain window on a model that was not trained with one**.

### When exactly does it break?

One row of my table is strange. The window of 1,024 sees 16 times more text than the window of 64, and yet it is the worst of all. So I measured again, on texts of 4,096 tokens, and counted the steps after the first token has left the window.

{{FIG:p3_exit|Perplexity before and after the first token has left the window, on a scale where each line is ten times more. The small upright marks show full attention on the same words. Four pieces of the book. The first group after the exit has only 256 guesses, so read it as a rough size.}}

1. **The shock.** For about one window length after the exit, the perplexity jumps to hundreds or thousands.
2. **The long rest.** Later it falls, but not to normal. On the same words, tokens 3,072 to 4,095, the three windows score 147, 73 and 52. Full attention scores 18. So now the widest window is the best one.

This explains the strange row. With a window of 1,024, tokens 1,024 to 2,047 are the shock.

Why does it get better at all? Perhaps another token takes the place of the first one. I found none. With a window of 128, no later token gets more than 3.3% of the attention of the queries that see it. The first token gets 41%. Another idea, not proven here, fits the timing: after one more window length, no visible token has read the first token directly.

## Why a model builds a sink

### Measure it

Gu et al. (2024) gave the sink a number. For one head, it is the average attention that token $$k$$ gets from itself and from all later tokens:

<!--EQ: How much of a sink a token is | The average attention that token k gets from itself and from every later token.-->
$$
\alpha_k = \frac{1}{T - k + 1} \sum_{i=k}^{T} A_{i,k}
$$

$$A_{i,k}$$ is the share that token $$i$$ gives to token $$k$$, and $$T$$ is the length of the text. By hand, with 4 tokens: if token 1 gets the shares 1, 0.8, 0.7 and 0.9, its average is 3.4 ÷ 4 = 0.85. A head counts as a sink head when $$\alpha_1$$ is above 0.3.

I used their rule on Qwen2.5-0.5B, with 64 pieces of 64 tokens. On average, **66% of its 336 heads** are sink heads. On average over all heads, a later token gives 44% of its attention to the first one. With equal shares it would be 6%.

### One token with an enormous number

How does a model mark the first token? Sun et al. (2024) found the mark in the vectors between the layers. They call it a **massive activation**.

> [!PAPER] Sun et al. (2024), Massive Activations in Large Language Models · page 1, Figure 1
> [![Figure 1 of the massive activations paper: in LLaMA2-7B a few numbers of the first token and of a full stop or line break are thousands, and all others are close to zero](/img/attention/papers/p3-sun-figure1.png)](/img/attention/papers/p3-sun-figure1.png)
>
> **What it says:** In LLaMA2-7B, "activations with massive magnitudes appear in two fixed feature dimensions", and on two kinds of tokens: the first one, and the first full stop or line break.
>
> **What it means:**
>
> A vector of LLaMA2-7B has 4,096 numbers. Without the sign, a typical one is about 0.2. Two of them, always at the same places, reach about 2,600 and 1,500.

My small model does the same:

{{FIG:p3_massive|The largest number in the vector of a token, without its sign, at the input of each of the 24 layers of Qwen2.5-0.5B. For the first token it is the mean over 64 pieces of text, and for the others the median. The first token explodes between layers 3 and 5 and shrinks again at layer 23.}}

The largest number of the first token is 3.4 at the input of layer 3, and **1,680** two layers later. It stays near 1,700 up to layer 22, always at the same two places, 62 and 490. At layer 13, the median of all numbers is 0.2.

Each layer first scales the vector to a standard size. When one number is 1,700, almost nothing else survives that step. So the key of the first token should be nearly the same for any text. It is: between two pieces of text, the cosine of the first keys is 0.996 on average (layers 5 to 22). For token 33 it is 0.75. So its meaning hardly matters.

### A place to rest, with little inside

A place to rest should not change the result much. In layers 5 to 24, the value of the first token is only 0.31 times as long as the value of other tokens. So it gets much and gives little.

{{SK:a3_empty|In short: the first token gets much and gives little. The lower bar is its part of the summed length of all vectors (share times value) that are handed over. Means over all heads and layers of Qwen2.5-0.5B.}}

Sun et al. write the result of a head in two parts. $$\mathcal{C}$$ is the set of sink tokens, $$p_i$$ are the shares and $$v_i$$ the values:

$$
\text{output} = \underbrace{\sum_{i \in \mathcal{C}} p_i\, v_i}_{\text{nearly constant}} + \underbrace{\sum_{i \notin \mathcal{C}} p_i\, v_i}_{\text{the message}}
$$

The first part works like a constant.

## Give the model its own place to rest

If a head needs a place to rest, why not build one? Gu et al. gave each head one extra key $$k_*$$ that belongs to no word, with a value of zero. Then the result for token $$i$$ is:

<!--EQ: Softmax with a place to rest | One extra score takes the attention that a head does not need, and hands over nothing.-->
$$
o_i = \sum_{j \le i} \frac{e^{z_{ij}}}{e^{z_{i*}} + \sum_{r \le i} e^{z_{ir}}}\; v_j
$$

$$z_{ij}$$ is the score of token $$i$$ for token $$j$$, and $$z_{i*}$$ is its score for the extra key. By hand: two words with the score 1 and a place to rest with the score 3. The parts are $$e^1$$ = 2.72, twice, and $$e^3$$ = 20.09, together 25.5. Each word gets 0.107 and not 0.5. The other 79% goes nowhere.

They trained small models with and without it, and the sink moved. Without it, 18.2% of the heads had a sink on the first token. With it, 73.3% had their sink on the extra key and 0.0% on the first token. The loss was about the same (3.72 and 3.73).

> [!PAPER] Gu et al. (2024), When Attention Sink Emerges in Language Models · Abstract · page 1
> [![The abstract of the attention sink paper, highlighting that the sink acts like key biases that store extra attention and do not contribute to the value computation](/img/attention/papers/p3-gu-abstract.png)](/img/attention/papers/p3-gu-abstract.png)
>
> **What it says:** "attention sink acts more like key biases, storing extra attention scores, which could be non-informative and not contribute to the value computation". Without the normalisation of softmax, sinks "do not emerge in LMs up to 1B parameters".
>
> **What it means:**
>
> The sink is not a bug of one model. The rule that the shares must add up to 1 helps to create it. A sigmoid gives each word its own number between 0 and 1, without that rule. With it, the heads with a sink fall from 18.2% to 0.4%.

Real models use this. In gpt-oss, every head has one extra learned score inside softmax. Its share is thrown away, so no first word is needed for that job ([source](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py)). Another way is a gate after the attention, which can turn a whole head down. [Gated attention](attention-hybrid-models.md) shows it, with a measurement.

<details>
<summary>Another passage: why four first tokens</summary>

> [!PAPER] StreamingLLM · Section 4.4, Ablation · page 9
> [![The StreamingLLM ablation paragraph stating that one or two initial tokens are not enough, while a threshold of four initial tokens appears enough](/img/attention/papers/streaming-four.png)](/img/attention/papers/streaming-four.png)
>
> **What it says:** "merely one or two initial tokens" are not sufficient, while "a threshold of four initial tokens appears enough, with subsequent additions contributing marginal effects."
>
> **What it means:**
>
> This is why my test kept exactly 4 first tokens. The number depends on the model. In the paper's Table 2, one token is already enough for Falcon-7B, but Llama-2-7B goes from 11.88 with one to 9.59 with four.

</details>

## Summary

- Full attention makes $$T(T+1)/2$$ comparisons in each head: **8.6 billion** at 128K tokens. A window of 1,024 makes 134 million.
- A **sliding window** hides every token that is $$W$$ or more steps back.
- A model that was not trained with a window can **break** without its first tokens. For Qwen2.5-0.5B, perplexity 17.4 became 509. With 4 first tokens it was 17.8.
- The damage is worst just after the first token has left. Later it falls, but it does not go away.
- The first token is a **sink**: a place for attention that a head does not need. It gets much and gives little. An extra score in softmax, or a gate, can do the same job.

<details>
<summary>Run it yourself</summary>

- [`code/attention/part3_qwen.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part3_qwen.py): the table with windows and first tokens. Its full output is on [the page of the trained indexer](attention-train-a-lightning-indexer.md).
- [`code/attention/part3_sinks.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part3_sinks.py): the sink heads, the enormous numbers and the steps after the exit. It takes about 80 seconds on an Apple M5 Pro.
- [`code/attention/part3_first.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part3_first.py): one, two or four first tokens, the three windows on the same words, and the keys of the first token. It takes about 42 seconds.

Run `part3_qwen.py` first, because it downloads the books.

</details>

**Next:** a window of 4,096 tokens, and yet a word 100,000 tokens back can still have an effect. [What a window reaches, and what it stores](attention-what-a-window-reaches.md) shows how.

## References

1. G. Xiao, Y. Tian, B. Chen, S. Han, M. Lewis. [*Efficient Streaming Language Models with Attention Sinks*](https://arxiv.org/abs/2309.17453). ICLR 2024.
2. X. Gu et al. [*When Attention Sink Emerges in Language Models: An Empirical View*](https://arxiv.org/abs/2410.10781). ICLR 2025.
3. M. Sun, X. Chen, J. Z. Kolter, Z. Liu. [*Massive Activations in Large Language Models*](https://arxiv.org/abs/2402.17762). COLM 2024.
4. A. Q. Jiang et al. [*Mistral 7B*](https://arxiv.org/abs/2310.06825). 2023.
5. OpenAI. [*gpt-oss-120b and gpt-oss-20b Model Card*](https://arxiv.org/abs/2508.10925). 2025.
6. Model: [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B). Text: [*Pride and Prejudice*](https://www.gutenberg.org/ebooks/1342), Project Gutenberg.

<!--PAGE
slug: attention-what-a-window-reaches
title: "What a Window Reaches, and What It Stores"
description: "How layers see further than one window, how gaps and shifts help, and a ring of memory that never grows."
-->

Mistral 7B looked at no more than the last 4,096 tokens in each layer. Yet its last layer could depend on a text of about **131,000** tokens. And at 32,768 tokens its cache took 0.5 GiB and not 4.

Both come from the same rule, the [sliding window](attention-3-sliding-window-sparse.md): each token looks only at the last $$W$$ tokens.

> [!TIP] The whole idea in one minute
> Each layer looks back one window. But layer 2 reads the results of layer 1, and those already contain something from one window further back. So the **reach** grows with every layer. Larger steps, or windows that shift, make it grow faster.
>
> The **memory** does not grow. Nobody needs a key that is older than the window, so a new token takes the place of the oldest one.

## What a window reaches

### "But then the model forgets everything older than W?"

Not completely. A model has many layers. Layer 2 reads the *results* of layer 1, and each of those results already holds something from its own window. So information passes from word to word like a rumour.

{{SK:a3_reach|In short: every layer adds W − 1 more words of reach. With a window of 3, three layers reach 7 words of the text.}}

After $$L$$ layers, the last token can depend on this many tokens, if the text is that long:

<!--EQ: The reach of stacked windows | How many tokens can have an effect on the last token after L layers.-->
$$
\text{reach} = L \times (W - 1) + 1
$$

In the sketch that is 3 × 2 + 1 = 7. Mistral 7B has 32 layers and a window of 4,096, so its reach is 32 × 4,095 + 1 = 131,041 tokens. This is only a limit: such a path exists. It does not say that the model makes good use of it.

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
> Information that travels through many layers is mixed with everything else on the way. A model with only windows can be *influenced* by a word 100,000 tokens back. But it can no longer look at the word itself. That is why many models keep [a few layers that see everything](attention-local-and-global-layers.md). A test on that page shows how fast old facts get lost without them.

## Reach further for the same price

### Leave gaps: the dilated window

A token that looks at 3 words does not have to take the last 3. It can take every second word, or every fourth. This is a **dilated** window. The step between two looks is $$s$$. If layer $$l$$ uses the step $$s_l$$, the reach is:

<!--EQ: The reach of a window with gaps | Each layer adds W − 1 times the step between two looks.-->
$$
\text{reach} = 1 + (W - 1) \sum_{l=1}^{L} s_l
$$

With a step of 1 in every layer, this is the formula above. Take three layers, $$W = 3$$ and the steps 1, 2 and 4. The reach is 1 + 2 × (1 + 2 + 4) = **15** words, against 7. The number of looks is the same.

{{SK:a3_dilated|In short: with larger steps in the higher layers, three layers reach 15 words and not 7, and no word is left out.}}

Large steps can leave holes. With a step of 2 in all three layers, the last word reaches 12 steps back, but it depends on only 7 words. (I followed the connections in code.) It never sees the words in the gaps. There is a simple test. Sort the steps from small to large. No word is lost if the first step is 1, and each next step is at most the reach of the steps before it. Here 2 ≤ 3 and 4 ≤ 7, so 1, 2 and 4 pass.

The price of the gaps is memory. The looks stay the same, but a layer with the step $$s$$ must keep the last $$1 + (W-1)\,s$$ keys, because a later word may still need them.

> [!PAPER] Beltagy, Peters, Cohan (2020), Longformer · Section 3.1, Dilated Sliding Window · page 4
> [![The Longformer paragraph on the dilated sliding window, highlighting the gaps of size dilation d](/img/attention/papers/p3-longformer-dilated.png)](/img/attention/papers/p3-longformer-dilated.png)
>
> **What it says:** "This is analogous to dilated CNNs", where "the window has gaps of size dilation $$d$$". The receptive field is then $$\ell \times d \times w$$.
>
> **What it means:**
>
> The paper uses it on some heads only, so that other heads still read the near words. The gain was small. A language model for characters needed 1.20 and not 1.21 bits per character with dilation on two heads. Lower is better.

### Move the borders: the shifted windows of Swin

A picture is cut into small squares, called *patches*, and each patch is a token. The Swin Transformer (Liu et al., 2021) cuts the picture into windows of $$M \times M$$ patches. Each patch looks only at its own window. That is cheap, but a border is then a wall: two neighbours in different windows never meet.

So every second layer moves all borders by half a window. Patches that were separated now share a window, and the information crosses the old border.

{{SCENE:attn_swin|Five plates of a picture with 16 × 16 patches. The top plate is the result of layer 4. Follow one patch down to the picture, one layer at a time. With shifted windows it depends on 16, 64, 144 and then all 256 patches. Change to fixed windows, and it never leaves its first 16.}}

In this toy, each layer reads windows of 4 × 4 patches. A new layer adds half a window on each side. So for a patch in the middle, until the edge of the picture is reached, the side of the square after $$L$$ layers is:

$$
\text{side} = M \times L
$$

That gives 4, 8, 12 and 16 patches, which is 16, 64, 144 and 256 patches in total. I checked it by following the connections in code.

> [!PAPER] Liu et al. (2021), Swin Transformer · page 2, Figure 2
> [![Figure 2 of the Swin Transformer paper: a regular window partition in layer l and a shifted partition in layer l plus 1](/img/attention/papers/p3-swin-figure2.png)](/img/attention/papers/p3-swin-figure2.png)
>
> **What it says:** In the next layer "the window partitioning is shifted, resulting in new windows". Attention in the new windows "crosses the boundaries of the previous windows", "providing connections among them".
>
> **What it means:**
>
> A window of this kind reads in both directions, because a picture has no order from past to future. Swin also joins 2 × 2 patches into one between its stages, so the reach of the later stages is larger still.

How much does it save? The paper counts the multiplications for a picture of $$h \times w$$ patches, where each patch is a vector of $$C$$ numbers:

<!--EQ: The cost of windows in a picture | With windows, the cost grows with the size of the picture and not with its square.-->
$$
\begin{aligned}
\Omega_{\text{all}} &= 4\,hw\,C^2 + 2\,(hw)^2\, C \\
\Omega_{\text{window}} &= 4\,hw\,C^2 + 2\,M^2\,hw\, C
\end{aligned}
$$

The first part makes the queries, keys, values and the result. The second part compares and mixes. Try a tiny picture of 4 × 4 patches with $$M = 2$$ and $$C = 1$$. The first line gives 64 + 512 = 576, and the second gives 64 + 128 = 192.

The smallest Swin starts with 56 × 56 patches, $$M = 7$$ and $$C = 96$$. That is 2.0 billion multiplications for a layer that looks at everything, and 145 million with windows: **13.8 times less**.

## What a window stores

### The rolling buffer cache: memory that never grows

With a window without gaps, no token needs a key that is $$W$$ or more steps old. So the KV cache can have a fixed number of places, used in a circle. Token $$i$$, counted from 0, goes to this place:

<!--EQ: The place in the ring | Where the cache of a window stores token i.-->
$$
\text{slot} = i \bmod W
$$

"mod" is the remainder of a division. With $$W = 4$$, token 9 goes to slot 1, because 9 = 2 × 4 + 1. There it replaces token 5, which is now 4 steps old and not needed any more.

{{SK:a3_ring|In short: the new word takes the place of the oldest one. The remainder of a division says where that is.}}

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
> In the end the words stand in the wrong order: "of is an example". That does no harm, for two reasons. The sum over the words is the same in any order. And each key was turned by its position ([RoPE](attention-rope.md)) before it was stored, so it carries its place with it.

The size of the cache is [the formula of the KV cache](attention-2-mqa-gqa-mla.md), but the number of stored tokens stops at $$W$$:

<!--EQ: The cache of a window | The memory stops growing when the text is longer than the window.-->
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
> 32 layers × 4,096 = 131,072: the reach with real numbers, counted in the way of the paper. The table beside it shows 8 key/value heads for 32 query heads, so the model also uses [grouped-query attention](attention-gqa.md).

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

The first tokens of [the experiment with the broken model](attention-3-sliding-window-sparse.md#attention-sinks-strike-again-a-real-experiment) need a few places too. With $$S$$ first tokens and $$W$$ recent ones, the cache holds this much after $$n$$ tokens:

$$
\begin{aligned}
\text{cache} = {} & \min(n, S + W) \\
& \times \text{bytes per token}
\end{aligned}
$$

After 100 tokens it holds 100. After $$S + W$$ tokens it is full, and it never grows again. In the last row of that experiment, $$S + W$$ = 4 + 1,020 = 1,024 tokens.

Qwen2.5-0.5B stores 24 layers × 2 heads × 64 numbers × 2 (key and value) × 2 bytes = 12,288 bytes per token. That makes at most 12 MiB, for a text of any length. (This is a calculation. My test only hides tokens with a mask, and it does not build the small cache.)

> [!PAPER] Xiao et al. (2023), StreamingLLM · Section 4.5, Efficiency · page 9, Figure 10
> [![Figure 10 of the StreamingLLM paper: per-token latency and memory of sliding window with recomputation against StreamingLLM for Llama-2-7B and Llama-2-13B](/img/attention/papers/streaming-figure10.png)](/img/attention/papers/streaming-figure10.png)
>
> **What it says:** With a 4,096-token cache on Llama-2-13B, recomputation takes 2,355 ms per token; StreamingLLM takes 106 ms, "a remarkable speedup of up to 22.2× per token", with about the same memory.
>
> **What it means:**
>
> The grey bars compute the whole window again for every token. That works, but it is slow. The red bars keep the first tokens and the window in the cache.
>
> Chat assistants that run for hours need exactly this: a memory and a speed that do not get worse with time.

## The window, checked in code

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

## Summary

- Layers on top of each other reach $$L(W-1)+1$$ tokens. Mistral 7B reaches about 131,000 with a window of 4,096.
- Growing steps, or windows that shift, reach further for the same number of looks.
- To reach a word is not to remember it. What arrives has been mixed in every layer.
- A **ring** stores token $$i$$ in place $$i \bmod W$$. The memory stops growing.
- In a timing at 128K tokens, attention over the last 1,024 took 0.031 ms, and over all of them 3.893 ms.

<details>
<summary>Run it yourself, and the output of the script</summary>

- [`code/attention/part3_sparse.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part3_sparse.py): the window, the reach, the ring, the memory and the timing. It runs in seconds.
- [`code/attention/part3_family.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part3_family.py): its first part follows the connections of dilated and shifted windows, and counts the cost of Swin.

```bash
pip install torch transformers
python part3_sparse.py     # writes results/part3.json
python part3_qwen.py       # downloads the model and the books
python part3_family.py     # writes results/part3_family.json
```

<figure class="fig"><img src="/img/attention/part3-sparse-run.png" alt="Terminal output of part3_sparse.py: sliding-window checks, receptive field, rolling cache, KV memory and decode timing" loading="lazy" /><figcaption>Output of part3_sparse.py on an Apple M5 Pro.</figcaption></figure>

</details>

**Next:** a window alone cannot look up an old word. [Mixing local and global layers](attention-local-and-global-layers.md) adds a few layers that can.

## References

1. A. Q. Jiang et al. [*Mistral 7B*](https://arxiv.org/abs/2310.06825). 2023.
2. I. Beltagy, M. E. Peters, A. Cohan. [*Longformer: The Long-Document Transformer*](https://arxiv.org/abs/2004.05150). 2020.
3. Z. Liu et al. [*Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*](https://arxiv.org/abs/2103.14030). ICCV 2021.
4. G. Xiao, Y. Tian, B. Chen, S. Han, M. Lewis. [*Efficient Streaming Language Models with Attention Sinks*](https://arxiv.org/abs/2309.17453). ICLR 2024.
5. Model configuration: [Mistral-7B-v0.1](https://huggingface.co/mistralai/Mistral-7B-v0.1).

<!--PAGE
slug: attention-local-and-global-layers
title: "Mixing Local and Global Layers"
description: "Most layers look near and a few look at everything: Gemma, gpt-oss and others, with the memory worked out."
-->

At 128K tokens, the cache of Gemma 3 27B would take 62 GiB if every layer kept every token. The real design needs **10.4 GiB**. It does not store smaller numbers. Most of its layers forget old tokens, and a few do not.

This page builds on [what a window reaches](attention-what-a-window-reaches.md): a window saves memory, but it cannot look directly at an old word.

> [!TIP] The whole idea in one minute
> Give most layers a **window** and let a few layers see **everything**. The window layers do the near work, and their memory is fixed. The global layers can still fetch a name from the first page.
>
> The model must be trained with this pattern. Cut windows into a finished model, and it can stop finding old facts.

## Mixing local and global layers

A model with only windows cannot look directly at an old word. A model that looks at everything pays for it in every layer. So many models **mix** the two:

- A **local** layer uses a window. It is cheap and has a short memory.
- A **global** layer uses full attention. It is expensive, but it can look at any earlier token.

{{SK:a3_mix|In short: most layers read only the last words, and a few can still look up anything. This is the pattern of Gemma 3.}}

| Model | Local and global layers | Window |
|---|---|---|
| Mistral 7B, first version | every layer local | 4,096 |
| Gemma 2 | 1 local, 1 global | 4,096 |
| Gemma 3 | 5 local, 1 global | 1,024 (512 in the 270M and 1B models) |
| gpt-oss | 1 local, 1 global | 128 |
| Olmo 3 7B and 32B | 3 local, 1 global | 4,096 |
| MiMo-V2-Flash | 39 local, 9 global, of 48 | 128 |
| Step-3.5-Flash | 3 local, 1 global | 512 |
| Trinity Large | 3 local, 1 global | 4,096 |
| K-EXAONE 236B | 3 local, 1 global | 128 |
| Gemma 4 31B | 5 local, 1 global | 1,024 (512 in E2B and E4B) |

The numbers come from the config files and reports in the references. Two things stand out. The pattern is now common, and no one agrees on the window: it goes from 128 to 4,096.

The idea is older than these models. GPT-3 already used "alternating dense and locally banded sparse attention patterns" in 2020. The gpt-oss report says that it follows GPT-3 in this.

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

A global layer stores all $$n$$ tokens. A local layer stores at most $$W$$. Each token costs a key and a value with $$d_h$$ numbers of $$b$$ bytes, in each of the $$H_{kv}$$ key/value heads:

<!--EQ: The cache of local and global layers | Global layers keep every token, and local layers keep at most one window.-->
$$
\begin{aligned}
\text{KV cache} = {} & 2\, H_{kv}\, d_h\, b \\
& \times \big( L_{\text{global}}\, n \\
& \quad + L_{\text{local}} \min(n, W) \big)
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

The arithmetic shrinks in the same way. Let $$C_{\text{full}}$$ and $$C_{\text{window}}$$ be [the comparisons of full attention and of a window](attention-3-sliding-window-sparse.md#the-problem-everyone-looks-at-everyone). All layers together need, for each head:

<!--EQ: The comparisons of mixed layers | The work of a model in which some layers see everything and others see a window.-->
$$
L_{\text{global}}\, C_{\text{full}} + L_{\text{local}}\, C_{\text{window}}
$$

In the toy above, that is 136 + 5 × 58 = 426 comparisons, against 6 × 136 = 816. For Gemma 3 27B at 128K tokens it is 10 × 8.59 billion + 52 × 0.134 billion = 92.9 billion, against 532.6 billion. That is 5.7 times less.

Both gains have a limit. If every layer stores the same for a token, they can never pass 62 ÷ 10 = 6.2, because the global layers still grow with the text. At 128K tokens they already hold 96% of the cache. For gpt-oss-20b, half of the layers are global. At 128K tokens its cache falls from 6 GiB to 3 GiB.

Do the local layers cost quality? The Gemma team tested it.

> [!PAPER] Gemma 3 · Section 5, Ablations · page 6, Figure 3
> [![Figure 3 of the Gemma 3 report: change in perplexity as the local to global ratio goes from 1:1 to 7:1 for 2B and 9B models, staying almost flat](/img/attention/papers/gemma3-figure3.png)](/img/attention/papers/gemma3-figure3.png)
>
> **What it says:** "The impact is minimal, even with 7-to-1 local to global." All the lines stay within about ±0.03 perplexity.
>
> **What it means:**
>
> The plot shows the change in perplexity against the 1 to 1 pattern of Gemma 2. Most layers do not need to see far back, as long as a few still can.

### Gemma 4: make the global layers smaller too

With 5 local layers for each global one, nearly all of the memory is in the global layers. So Gemma 4 (2026) shrinks what they store.

> [!PAPER] Gemma Team (2026), Gemma 4 Technical Report · page 2
> [![The Gemma 4 report on long-context efficiency, highlighting that the global layers re-use keys as values](/img/attention/papers/p3-gemma4.png)](/img/attention/papers/p3-gemma4.png)
>
> **What it says:** The pattern is 4 to 1 for the E2B model "and 5-to-1 for the rest". The models save memory "by re-using keys as values in the global attention layers", except in E2B and E4B.
>
> **What it means:**
>
> A normal layer stores two lists for each token, the key and the value. Here one list does both jobs.

[RoPE](attention-rope.md) turns the keys to mark their positions, and it leaves the values alone. In the global layers it turns only a quarter of the numbers of a key. So a cache can hold the shared list once, and the turned quarter a second time. With $$p = 0.25$$ for this quarter, a layer stores for each token:

<!--EQ: The cache of a layer with shared keys and values | One list serves as key and value, and only its turned part is stored again.-->
$$
\begin{aligned}
\text{shared:} &\quad H_{kv}\, d_h\, b \times (1 + p) \\
\text{normal:} &\quad H_{kv}\, d_h\, b \times 2
\end{aligned}
$$

By hand with a list of 8 numbers: 8 + 2 = 10 numbers, and not 16. That saves 1 − 1.25 ÷ 2 = 37.5%. The report gives this number, 37.5%, without the sum. The sum is my reading of it.

{{SK:a3_onevec|In short: a local layer stores more for each token, but only for the last 1,024. A global layer stores everything, so its tokens are made small.}}

Gemma 4 31B has 60 layers, 10 of them global. A global layer has 4 key/value heads of 512 numbers, and a local layer has 16 heads of 256. At 2 bytes per number and 262,144 tokens, the longest text of the model:

- One global layer stores 4 × 512 × 2 × 1.25 = 5,120 bytes per token. The 10 global layers need **12.5 GiB**.
- One local layer stores 2 × 16 × 256 × 2 = 16,384 bytes per token, for 1,024 tokens. The 50 local layers need **0.8 GiB**.

Together that is 13.3 GiB, with a cache that is built for this trick. (The Hugging Face library stores two full lists, and then it is 20.8 GiB.) With 60 global layers that are built like the local ones, it would be 240 GiB.

## Do not force the pattern on a finished model

Can you take a model with full attention and give some of its layers a window afterwards? The team of GLM-5 tried it in 2026, on a model with 9 billion weights. It put a window of 4,096 tokens into half of the layers and trained nothing. The test, RULER, hides facts in a long text. The model must find them, and sometimes follow or count them.

{{SK:a3_forced|In short: with windows in every second layer and no new training, a model stops finding facts in a long text.}}

> [!PAPER] GLM-5 Team (2026), GLM-5 · Table 4 · page 7
> [![Table 4 of the GLM-5 report: RULER scores from 4K to 128K tokens for full attention, interleaved windows and a searched pattern of windows](/img/attention/papers/p3-glm5-table4.png)](/img/attention/papers/p3-glm5-table4.png)
>
> **What it says:** "without any additional training", windows in every second layer bring the score at 128K tokens from 75.28 to 6.51. A pattern that was found by a search keeps 53.95.
>
> **What it means:**
>
> Look at the column of 8K tokens. The text is only twice as long as the window, and the simple pattern has already lost almost half of its score (54.02 against 93.67).
>
> The search chose *which* layers may keep full attention. So the layers are not equal: some of them do the looking up.

Training repairs only a part. After 190 billion more tokens, the simple pattern was still 30 points below full attention at 128K, and the searched pattern about 6 points. The models in the table above learned with their windows during their own training.

A window that is added later also brings back the problem of [the first token](attention-3-sliding-window-sparse.md). Four families of models show it:

> [!PAPER] Xiao et al. (2023), StreamingLLM · Section 3.1 · page 4, Figure 3
> [![Figure 3 of the StreamingLLM paper: log perplexity over 20K tokens for Llama-2-7B, Pythia-12B, Falcon-7B and MPT-7B under dense attention, window attention, sliding window with recomputation and StreamingLLM](/img/attention/papers/streaming-figure3.png)](/img/attention/papers/streaming-figure3.png)
>
> **What it says:** Dense attention (blue) fails once the text passes the training length. Window attention (orange) jumps up as soon as the first tokens leave the cache. StreamingLLM (red) stays flat, matching the slow recomputation baseline (green).
>
> **What it means:**
>
> Llama, Pythia, Falcon and MPT all break in the same way. My own test adds a fifth family, Qwen.

A model that is trained with windows can learn [its own place to rest](attention-3-sliding-window-sparse.md#give-the-model-its-own-place-to-rest) in softmax. MiMo-V2-Flash uses it for its windows of 128 tokens:

> [!PAPER] Xiaomi (2026), MiMo-V2-Flash Technical Report · page 4
> [![The MiMo-V2-Flash report, highlighting the sliding window of 128 tokens, the ratio of local to global layers and the learnable attention sink bias](/img/attention/papers/p3-mimo.png)](/img/attention/papers/p3-mimo.png)
>
> **What it says:** "The sliding window size is 128-token and the hybrid local:global ratio is 5:1". It keeps its strength with a "learnable attention sink bias".
>
> **What it means:**
>
> Every sixth layer is global, and the first layer too. So the 48 layers are 39 window layers and 9 global ones. Only the window layers have the extra score.

## Why the two kinds of layers count positions differently

Mixed layers bring one more change. [RoPE](attention-rope.md) cuts a key into pairs of numbers and turns each pair a little more at every step of the text. For a key with $$d$$ numbers, pair $$i$$ turns by this angle per step:

$$
\theta_i = \text{base}^{-2(i-1)/d}, \qquad i = 1, \dots, d/2
$$

After $$m$$ steps the pair has turned by $$m\,\theta_i$$. So between two words that are $$m$$ steps apart, RoPE adds exactly that angle. A small example: with $$d = 4$$ and a base of 10,000, the second pair turns by 0.01 radians per step. For two words 100 steps apart it adds 1 radian, about 57°.

The last pair turns slowest. After this many tokens it has made one full circle and starts again:

<!--EQ: The period of the slowest pair | After how many tokens the slowest turning pair of RoPE starts again.-->
$$
\text{period} = \frac{2\pi}{\theta_{d/2}} = 2\pi \cdot \text{base}^{(d-2)/d}
$$

With $$d = 128$$ and the usual base of 10,000, that is 6.28 × 8,660 = about **54,000 tokens**. A text of 128K tokens is longer, so even the slowest pair goes around more than twice. With a base of 1,000,000, the period is about **5 million tokens**. The larger Gemma 3 models also divide the angles of the global layers by 8, which makes it about 40 million.

{{SK:a3_clock|In short: with the usual base, a text of 128K tokens turns the slowest pair more than twice. With a base of 1,000,000 it makes only a small step.}}

(This is one pair only. The faster pairs repeat much earlier, and all pairs together do not repeat at the same time. So the period is a guide, and not a hard limit.)

> [!PAPER] Gemma 3 · Section 2, Long context · page 2
> [![The Gemma 3 paragraph on long context, highlighting the increase of the RoPE base frequency from 10k to 1M on global layers while local layers keep 10k](/img/attention/papers/gemma3-rope.png)](/img/attention/papers/gemma3-rope.png)
>
> **What it says:** "We increase RoPE base frequency from 10k to 1M on global self-attention layers, and keep the frequency of the local layers at 10k."
>
> **What it means:**
>
> Global layers compare words that are up to 128K tokens apart, so they need slow turns. Local layers never compare words that are more than 1,024 tokens apart, so they keep the usual setting.

> [!PAPER] Gemma 4 · page 2
> [![The Gemma 4 report: p-RoPE with p = 0.25 on global layers, the smaller global cache, and the two base frequencies](/img/attention/papers/p3-gemma4-rope.png)](/img/attention/papers/p3-gemma4-rope.png)
>
> **What it says:** The RoPE frequencies "are set to 1M and 10k on global and local attention layers, respectively".
>
> **What it means:**
>
> Gemma 4 keeps the two bases of Gemma 3, but it uses them in another way. In the global layers, [the library code](https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py) turns only the fastest quarter of the pairs. The slowest of those goes around in about 188 tokens. The other three quarters do not turn at all.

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
> Pattern (d) is the ancestor of today's mixed layers. Longformer mixed the two kinds inside one layer. Gemma and gpt-oss mix them from layer to layer. Its global tokens also remind us of [the first words that a model needs](attention-3-sliding-window-sparse.md). [The sparse family](attention-the-sparse-family.md) tells more about Longformer.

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
> This is the same shape as in the calculation above, here for a 2B model. The red line still grows, because of the global layers.

</details>

## Summary

- **Local and global layers** together keep direct access to old words. The cache of Gemma 3 27B at 128K tokens is 10.4 GiB instead of 62.
- The gain has a limit: all layers divided by the global layers, if they all store the same for a token. For Gemma 3 27B that is 6.2.
- Gemma 4 also makes each token of a global layer 37.5% smaller, because one list serves as key and value.
- The pattern must be there during training. A 9B model fell from 75 to 6.5 when half of its layers got a window afterwards.
- Global layers compare words that are far apart. So Gemma 3 turns their keys more slowly, and Gemma 4 leaves most of the numbers unturned.

The sums for Gemma 4 come from [`code/attention/part3_costs.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part3_costs.py), and the sums for Gemma 3 from [`part3_sparse.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part3_sparse.py).

**Next:** a window is a fixed rule. In [DeepSeek Sparse Attention](attention-sparse-attention-dsa.md) the model chooses the words itself.

## References

1. Gemma Team. [*Gemma 2: Improving Open Language Models at a Practical Size*](https://arxiv.org/abs/2408.00118). 2024.
2. Gemma Team. [*Gemma 3 Technical Report*](https://arxiv.org/abs/2503.19786). 2025.
3. Gemma Team. [*Gemma 4 Technical Report*](https://arxiv.org/abs/2607.02770). 2026.
4. I. Beltagy, M. E. Peters, A. Cohan. [*Longformer: The Long-Document Transformer*](https://arxiv.org/abs/2004.05150). 2020.
5. T. Brown et al. [*Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165) (GPT-3). 2020.
6. OpenAI. [*gpt-oss-120b and gpt-oss-20b Model Card*](https://arxiv.org/abs/2508.10925). 2025.
7. GLM-5 Team. [*GLM-5: from Vibe Coding to Agentic Engineering*](https://arxiv.org/abs/2602.15763). 2026.
8. Xiaomi LLM-Core Team. [*MiMo-V2-Flash Technical Report*](https://arxiv.org/abs/2601.02780). 2026.
9. G. Xiao, Y. Tian, B. Chen, S. Han, M. Lewis. [*Efficient Streaming Language Models with Attention Sinks*](https://arxiv.org/abs/2309.17453). ICLR 2024.
10. Model configurations: [Mistral-7B-v0.1](https://huggingface.co/mistralai/Mistral-7B-v0.1), [Gemma 2 9B](https://huggingface.co/google/gemma-2-9b), [Gemma 3 27B](https://huggingface.co/google/gemma-3-27b-it), [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it), [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b), [Olmo 3 7B](https://huggingface.co/allenai/Olmo-3-7B-Think), [MiMo-V2-Flash](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash), [Step-3.5-Flash](https://huggingface.co/stepfun-ai/Step-3.5-Flash), [Trinity Large](https://huggingface.co/arcee-ai/Trinity-Large-Preview), [K-EXAONE 236B](https://huggingface.co/LGAI-EXAONE/K-EXAONE-236B-A23B).

<!--PAGE
slug: attention-sparse-attention-dsa
title: "DeepSeek Sparse Attention: Let the Model Choose"
description: "A small scout scores every old token and the real attention reads only the best 2,048."
-->

In a text of 131,072 tokens, the last token would read all of them. DeepSeek-V3.2 lets it read only **2,048**, about 1.6%. The other 129,024 stay in memory. How does the model know which ones to read, before it has read them?

[Local and global layers](attention-local-and-global-layers.md) solve the same problem with a fixed pattern. Here the choice is new for every word.

> [!TIP] The whole idea in one minute
> A small, cheap **scout** gives every old word a rough score. The large attention then reads only the best 2,048.
>
> The scout learns its job by copying where the model really looks. After that, the whole model trains together with the scout, until it works well with the chosen words alone.

## Sparse attention: let the model choose

A window is a **fixed** rule. But sometimes the important word is far away. It can be a name from chapter 1, or the question at the start of a long chat. Can the model pick the words itself?

> [!NOTE] Why there is hope
> Most attention goes to two places: the **last** words and the **first** ones. In [the heads of a real model](attention-what-real-heads-learn.md), one head put 84% of its attention on the word just before. Many heads rested on the first word. In [a later test on that model](attention-train-a-lightning-indexer.md), the last 64 tokens catch 42% of all attention on average. The last 60 plus the first 4 catch **72%**. So most comparisons of a long text give a share close to zero.

Early sparse transformers ([Child et al., 2019](https://arxiv.org/abs/1904.10509)) still used fixed patterns, such as the last few tokens plus tokens at regular steps. [The sparse family](attention-the-sparse-family.md) tells their story. To pick freely, you need to know which words score highest. But the scores are the very work that you want to avoid.

**DeepSeek Sparse Attention (DSA)**, from DeepSeek-V3.2 in 2025, solves this with two readers. A small, cheap scout gives every earlier word a rough score. The large attention then reads only the winners.

{{SK:a3_scout|In short: a small scout scores all words quickly. The expensive attention reads only the best ones.}}

### Piece 1: the lightning indexer

The scout is called the **lightning indexer**. For the current token $$t$$ and an earlier token $$s$$ it computes one number:

<!--EQ: The score of the lightning indexer | A cheap score that says how much token t may want to read token s.-->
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

<!--EQ: Attention over the chosen tokens | The normal softmax and mix, over the chosen set only.-->
$$
u_t = \sum_{s \in S_t} \frac{e^{z_s}}{\sum_{r \in S_t} e^{z_r}}\; v_s
$$

This is the softmax of [self-attention](attention-1-self-attention.md), with fewer words in it, for one head with the values $$v_s$$. By hand: say that full attention would give A, B and C the shares 0.2, 0.5 and 0.3. Without B, the shares of A and C must add up to 1 again. They become 0.2 ÷ 0.5 = 0.4 and 0.3 ÷ 0.5 = 0.6.

The result can still change a lot. With the values 1, 10 and 3, full attention gives 0.2 × 1 + 0.5 × 10 + 0.3 × 3 = 6.1. Without B it is 0.4 × 1 + 0.6 × 3 = 2.2. So a scout that misses an important word does harm, and its training matters.

{{SCENE:attn_scout|The example of this page, with five more words. The scout gives each word a score, and a negative match counts as 0. The best words stay, and the scores have done their job. Then the large attention makes its own shares. Change to the best 3: B has a low score, and yet it gets the largest share.}}

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · Section 2.1 · page 4, Figure 2
> [![Figure 2 of the DeepSeek-V3.2 paper: the MLA attention architecture with the lightning indexer and top-k selector added in green](/img/attention/papers/dsv32-figure2.png)](/img/attention/papers/dsv32-figure2.png)
>
> **What it says:** The lightning indexer (green box) reads the input $$h_t$$ through its own small queries $$q^I_{t,j}$$, keys $$k^I_t$$ and weights $$w^I_{t,j}$$, scores all earlier tokens (the little bar chart), and the "Top-k Selector" passes only the best entries $$[c_t^{KV}; k_t^R]$$ to the main "Multi-Query Attention (Core Attention)".
>
> **What it means:**
>
> The black parts are [multi-head latent attention](attention-mla.md): the note $$c_t^{KV}$$ and [the position key](attention-mla-position-key.md) $$k_t^R$$. The green parts are new. So DSA does not replace MLA. It stands in front of it like a filter.
>
> "Multi-Query" here means that all heads read the same stored note. So one choice of tokens serves all 128 heads.

One thing does not get smaller. DSA must **keep** every token in memory, because any of them may be chosen later. The scout even adds a little: a key of 128 small numbers for every token in every layer, about 1 GiB at 128K tokens. A window saves memory and reading. DSA saves reading and arithmetic.

### Which one to use?

| | Each token looks at | KV cache | Can it look up an old word? | Used by |
|---|---|---|---|---|
| **Full attention** | all earlier tokens | grows | yes | most models, in at least some layers |
| **Sliding window** | the last W | fixed | no, only indirectly | the first Mistral 7B |
| **First words + window** | the first few and the last W | fixed | only the first few | StreamingLLM |
| **Local and global layers** | the last W, or all | grows slowly | yes, in global layers | Gemma 2, 3 and 4, gpt-oss |
| **DSA** | k tokens that it picks | grows | yes, if the scout picks it | DeepSeek-V3.2, GLM-5 |

To *run* a model, use the pattern it was trained with. To *design* one, ask what must be found again. If memory must stay fixed, take windows, and test what happens to old facts. If old facts must be found, compare mixed layers with learned selection on that task.

**That is the main idea.** Look at the near words, keep the first ones, and find a cheap way to the few far words that matter. The next sections show the price of DSA and how it learns.

## What the scout costs, and what it saves

The large attention now reads at most $$k$$ tokens for each query. For a text of $$T$$ tokens, its work grows with $$T \times k$$ and not with $$T^2$$. The indexer still scores every pair, so its work still grows with $$T^2$$. Is that a good trade?

The published settings of DeepSeek-V3.2 answer it. The indexer has 64 heads with keys of 128 numbers. The large attention has 128 heads, and each compares with a stored entry of 512 + 64 = 576 numbers. Count the multiplications for the scores only, with both models reading the stored notes directly. (The 64 weights of the indexer add less than 1%, and I leave them out.)

$$
\begin{aligned}
\text{dense} &\approx P \times 128 \times 576 \\
\text{DSA} &\approx \underbrace{P \times 64 \times 128}_{\text{indexer}} + \underbrace{T\,k \times 128 \times 576}_{\text{large attention}}
\end{aligned}
$$

$$P = T(T+1)/2$$ is [the number of pairs](attention-3-sliding-window-sparse.md#the-problem-everyone-looks-at-everyone). At $$T$$ = 131,072 tokens and $$k$$ = 2,048:

| | Pairs | Multiplications per pair | Total |
|---|---|---|---|
| Dense attention | 8.59 billion | 73,728 | $$6.3 \times 10^{14}$$ |
| DSA: indexer | 8.59 billion | 8,192, in 8 bits | $$7.0 \times 10^{13}$$ |
| DSA: large attention | at most 0.27 billion | 73,728 | $$2.0 \times 10^{13}$$ |
| **DSA in total** | | | $$9.0 \times 10^{13}$$ |

That is about **7 times less**. The indexer touches every pair, but each touch is 9 times cheaper. The large attention touches 32 times fewer pairs.

{{SK:a3_touch|In short: the scout is so cheap that it may touch every pair.}}

That was the sum over a whole text. For **one new token**, with $$n$$ tokens to look at, count one row:

<!--EQ: The cost of one new token with DSA | A cheap score for all n tokens, and a full read of at most k of them.-->
$$
\begin{aligned}
C_{\text{dense}} &= 73{,}728\, n \\
C_{\text{DSA}} &= 8{,}192\, n + 73{,}728\, \min(n, k)
\end{aligned}
$$

At $$n$$ = 131,072 that is 9.66 billion against 1.22 billion, about **8 times less**. With $$n$$ = 1,000 the scout is only extra work, because nothing is left out: 73.7 million against 81.9 million.

The gain is smaller while a model reads a prompt. There the older dense model first rebuilds its keys ([never rebuild the keys](attention-mla.md)), and one comparison takes only 128 + 64 = 192 multiplications. That makes $$2.1 \times 10^{14}$$ in total, and DSA needs about 2.3 times less.

This counts arithmetic only. The code must fetch the chosen entries first and compare only those. If it computes all scores and hides most of them, nothing is saved. Real speed also depends on memory and on the GPU code. DeepSeek measured the real cost:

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

### When the scout becomes the slow part

The scout still touches every token, so at some length it is the larger bill. The team of Meituan's LongCat-2.0 measured DSA. At 4K tokens, the indexer took 26% of the time that the scout and the large attention need together for one new token. At 128K it took 61%, and at 1 million tokens **90%**. The large attention itself stayed at about 0.1 ms.

One way out is to run the scout less often. Neighbour layers often choose almost the same words, so one layer can lend its list to the next ones:

> [!PAPER] Bai et al. (2026), IndexCache · Abstract · page 1
> [![The IndexCache abstract, highlighting that the top-k selections are highly similar across consecutive layers](/img/attention/papers/p3-indexcache.png)](/img/attention/papers/p3-indexcache.png)
>
> **What it says:** "the resulting top-k selections are highly similar across consecutive layers". A few "Full" layers run their indexer, and the "Shared" layers reuse the nearest list.
>
> **What it means:**
>
> On a model with 30 billion weights, the authors removed 75% of the indexer work. Reading a prompt became up to 1.82 times faster, and writing up to 1.48 times.
>
> Which layers lend matters. With a fixed pattern of one in four, the mean score on long texts fell from 50.2 to 43.0. With a pattern found by a search it was 49.9. Training the scout for all the layers that it serves also helps.

{{SK:a3_lend|In short: one layer runs the scout, and its neighbours borrow the list.}}

If one layer in $$m$$ runs the scout, the mean cost of a layer for one new token is:

$$
C_{\text{shared}} = \frac{8{,}192\, n}{m} + 73{,}728\, \min(n, k)
$$

With the sizes of DeepSeek-V3.2, $$m = 4$$ and $$n$$ = 131,072, that is 0.27 + 0.15 = 0.42 billion, against 1.22 billion. (This is only a calculation: V3.2 itself runs an indexer in every layer.) GLM-5.2 is built this way. Its config file gives an indexer to 21 of its 78 layers.

## How the indexer learns: two training stages

A new indexer is random. It learns by copying the attention of the model itself.

**Stage 1, the warm-up.** Keep full attention, freeze the model, and train only the indexer. Its target is where the model really looks. Add up the shares of all heads, and divide by the total so that they sum to 1:

<!--EQ: The target of the indexer | Where the real model looks, summed over its heads and scaled to add up to 1.-->
$$
p_{t,s} = \frac{\sum_{h} A^{(h)}_{t,s}}{\sum_{s'} \sum_{h} A^{(h)}_{t,s'}}
$$

$$A^{(h)}_{t,s}$$ is the share that head $$h$$ gives from token $$t$$ to token $$s$$. With two heads that give the shares (0.8, 0.2) and (0.4, 0.6), the sums are (1.2, 0.8). The total is 2, so the target is (0.6, 0.4).

The indexer's scores go through softmax, and the loss measures how far they are from the target:

<!--EQ: The loss of the indexer | How far the shares of the scout are from the shares of the real attention.-->
$$
\mathcal{L}^I = \sum_t D_{\mathrm{KL}}\Big(p_{t,:} \,\Big\|\, \operatorname{softmax}(I_{t,:})\Big)
$$

$$D_{\mathrm{KL}}$$ is the **KL divergence**. It measures how badly a guess $$q$$ fits a target $$p$$, where both are lists of shares:

$$
D_{\mathrm{KL}}(p \,\|\, q) = \sum_s p_s \ln \frac{p_s}{q_s}
$$

It is 0 when the two lists are the same. The order matters: the target comes first. By hand, for the target (0.5, 0.5) and the guess (0.25, 0.75): 0.5 × ln 2 + 0.5 × ln 0.667 = 0.347 − 0.203 = **0.144**. Training pushes this number down.

DeepSeek ran this stage for only 1,000 steps on 2.1 billion tokens, with a learning rate of $$10^{-3}$$.

{{SK:a3_stages|In short: first the scout copies the model. Then both learn to work together.}}

**Stage 2, sparse training.** Switch on the selection, and train the **whole** model to work with it. This took 15,000 steps and 943.7 billion tokens. The indexer still learns only from its KL loss, and the rest of the model only from its normal loss. (The input of the indexer is *detached*: its loss sends no signal back into the model.) But now only the chosen tokens count:

$$
\mathcal{L}^I = \sum_t D_{\mathrm{KL}}\Big(p_{t,S_t} \,\Big\|\, \operatorname{softmax}(I_{t,S_t})\Big)
$$

$$S_t$$ is the set of chosen tokens. The model now attends only to those, so its shares $$p_{t,S_t}$$ add up to 1 over the set. The indexer's softmax also runs over the set alone.

By hand, with {A, C} from above: the shares are (0.4, 0.6). The index scores 2 and 4 become (0.12, 0.88) after softmax. The loss is 0.4 × ln(0.4 ÷ 0.119) + 0.6 × ln(0.6 ÷ 0.881) = 0.484 − 0.230 = **0.254**. B plays no part.

DeepSeek reports no substantial loss of quality. It compared DeepSeek-V3.2-Exp, the first model with DSA, with the dense model it started from, DeepSeek-V3.1-Terminus. A second team reports the same. GLM's test with a 30B model scored 78.86 with DSA and 79.21 without it, on long texts of 128K tokens. After the warm-up alone it was 71.35, so stage 2 does matter.

Three longer pages take this apart: [how DSA works in DeepSeek-V3.2](deepseek-5-sparse-attention-and-v3-2.md), [what it saves](deepseek-what-sparse-attention-saves.md), and [what was measured, and how it was trained](deepseek-sparse-attention-measured-and-trained.md).

## Summary

- **DeepSeek Sparse Attention** ranks all words with a small indexer and reads only the best 2,048.
- At 128K tokens, the scores need about 8 times less arithmetic for one new token while writing. For reading a whole prompt it is about 2.3 times less.
- It saves reading and arithmetic, not memory. Every token stays in the cache.
- The indexer first learns to copy the attention of the frozen model. Then the whole model trains with the selection switched on.
- For very long texts, the indexer itself becomes the slow part. Newer models let neighbour layers share one list.

**Next:** does a scout really find the right words? [I trained a lightning indexer on a real model](attention-train-a-lightning-indexer.md) and measured it.

## References

1. DeepSeek-AI. [*DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*](https://arxiv.org/abs/2512.02556). 2025.
2. R. Child, S. Gray, A. Radford, I. Sutskever. [*Generating Long Sequences with Sparse Transformers*](https://arxiv.org/abs/1904.10509). 2019.
3. Y. Bai et al. [*IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse*](https://arxiv.org/abs/2603.12201). 2026.
4. Meituan LongCat Team. [*LongCat Sparse Attention*](https://arxiv.org/abs/2608.01662). 2026.
5. GLM-5 Team. [*GLM-5: from Vibe Coding to Agentic Engineering*](https://arxiv.org/abs/2602.15763). 2026.
6. Model configurations: [DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2), [GLM-5.2](https://huggingface.co/zai-org/GLM-5.2).

<!--PAGE
slug: attention-train-a-lightning-indexer
title: "I Trained a Lightning Indexer on a Real Model"
description: "Does a small scout pick the tokens that attention really uses? A full experiment on a laptop, with the code."
-->

Each layer of a small language model could read only 256 earlier words. It still guessed almost as well as with the whole text before it: perplexity 17.62 against 17.39. I never retrained the model. I only gave it a tiny scout that chooses the 256 words.

This is a test of [DeepSeek Sparse Attention](attention-sparse-attention-dsa.md) on a laptop. That page explains the scout, which is called the *lightning indexer*, and its two training stages.

> [!TIP] The whole idea in one minute
> The real model is frozen, and it shows where it looks. One small indexer for each layer learns to guess those places. Then comes the exam, on a book that it has never seen.
>
> Two questions count. Do the chosen words catch the real attention? And does the model still guess well when it may read only those?

## The setup

I built a small DSA for **Qwen2.5-0.5B** and ran stage 1 as described there. The model is frozen, and each of its 24 layers gets its own indexer.

- An indexer has 4 heads of size 32, one shared key per token, ReLU and the weights $$w$$.
- RoPE turns its queries and keys, so it knows positions.
- It has **148,736 weights**, about 8% of the attention layer that it serves (1,836,160).
- It trained for 400 steps on six pieces of *The Adventures of Sherlock Holmes*. The test text is another book, *Pride and Prejudice*.

{{SK:a3_setup|In short: the large model stays as it is. Small indexers learn from it on one book and are tested on another.}}

Where do the 148,736 weights come from? A vector of Qwen has 896 numbers. The matrices for the queries, the key and the weights $$w$$ turn it into 4 × 32, 32 and 4 numbers, and the LayerNorm has 2 weights for each of the 896:

$$
\begin{aligned}
896 \times (128 + 32 + 4) &= 146{,}944 \\
2 \times 896 &= 1{,}792 \\
\text{together} &= 148{,}736
\end{aligned}
$$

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

### How it learns

The loss is the one of [stage 1](attention-sparse-attention-dsa.md#how-the-indexer-learns-two-training-stages). The target $$p_{t,s}$$ is the average share over the $$H$$ = 14 heads of the real layer. The guess $$q_{t,s}$$ is the softmax of the scores, over the words up to $$t$$:

<!--EQ: The loss that trains a scout | The scout is pushed to give large shares where the real attention gives large shares.-->
$$
\begin{aligned}
p_{t,s} &= \frac{1}{H} \sum_{h=1}^{H} A^{(h)}_{t,s} \\
q_{t,s} &= \frac{e^{I_{t,s}}}{\sum_{u \le t} e^{I_{t,u}}} \\
\mathcal{L}_t &= -\sum_{s \le t} p_{t,s} \ln q_{t,s}
\end{aligned}
$$

This is the KL divergence plus a number that depends only on the target, so the training is the same. By hand, take the target (0.8, 0.2) and the scores (0.693, 0). Softmax gives the guess (0.667, 0.333). The loss is 0.8 × 0.405 + 0.2 × 1.099 = **0.544**.

How does this loss change a score? Its gradient is as short as it can be, the guess minus the target:

$$
\frac{\partial \mathcal{L}_t}{\partial I_{t,s}} = q_{t,s} - p_{t,s}
$$

Training moves each score against its gradient. In the example, the first score has the gradient 0.667 − 0.8 = −0.133, so it goes up. The second has 0.333 − 0.2 = +0.133, so it goes down.

{{SCENE:attn_lesson|The lower bars are the matches of a scout. A match above 0 is the score, and a match below 0 gives the score 0. Each arrow is the push from the loss. The upper bars are its shares, inside the outlines of the real attention. Watch the solid bars fill the outlines while the arrows shrink. Then look at a dead scout. The next section tells how two of mine died.}}

Nothing is left out yet: every visible word takes part in the loss. Only after the training does the scout choose. Future words are hidden in both steps:

```python
scores = indexer(h).masked_fill(~CAUSAL, float('-inf'))
chosen = scores.topk(k, dim=-1).indices        # only after the training
```

(An early word has fewer than `k` words before it. For those rows, the hidden places that `topk` returns are thrown away again.)

## A real problem: "dead" indexers

> [!WARNING] Two layers did not learn at all
> In my first run, the loss of the last two layers stood still at exactly 6.627. That is the loss of a flat guess: the average of $$\ln t$$ over positions 1 to 2,048. When all ReLU outputs are zero, every token gets the same score, and no training signal comes back. That fits what I saw.
>
> My explanation is a few enormous values in the vectors of Qwen, which throw the first updates too far. I added a LayerNorm on the input and a limit on the size of the gradient. With both, all 24 layers trained.

Here is the sum behind 6.627. A dead indexer gives the same score to all $$t$$ tokens that token $$t$$ may see. So softmax gives each of them $$1/t$$. The shares $$p_s$$ of the target add up to 1, and the loss of this row is:

<!--EQ: The loss of a flat guess | The loss when a scout gives every visible token the same score.-->
$$
-\sum_{s=1}^{t} p_s \ln \frac{1}{t} = \ln t
$$

For token 4 that is $$\ln 4$$ = 1.386, for any target. The average of $$\ln t$$ over $$t$$ = 1 to 2,048 is 6.627. So a loss that stands still at this number fits a flat guess. To be sure, check also that ReLU gives only zeros.

{{SK:a3_dead|In short: when every match is negative, ReLU gives only zeros. Then nothing can teach the indexer, because a small change of its weights changes nothing.}}

## Result 1: does it pick the tokens the model really attends to?

I measured what part of the model's real attention lands on the chosen tokens. For one token $$t$$ that is

<!--EQ: The caught attention | The part of the real attention that lands on the chosen tokens.-->
$$
\text{caught}_t = \sum_{s \in S_t} p_{t,s}
$$

Here $$p_{t,s}$$ is the target of the training: the shares of full attention, averaged over the heads. If A, B and C have the shares 0.5, 0.3 and 0.2, then choosing A and C catches 0.7.

{{SK:a3_caught|In short: add up the shares of the chosen words. That is the caught attention.}}

The table shows the average over all layers and over positions 1,024 to 2,047. The model itself still runs with full attention here. Only the choice is scored.

| Tokens chosen | The last ones | First 4 + last | Trained indexer |
|---|---|---|---|
| 64 | 42.3% | 72.1% | **77.6%** |
| 256 | 52.0% | 82.0% | **88.7%** |

Did the training do that? I tested an untrained indexer in the first layer. With 64 tokens it caught 4.2% there. After training, the indexer of the same layer caught 63.1%.

The trained one beats the strong rule "first 4 plus window" with both budgets. Nobody told it about the first words or the recent words. It found them alone, plus some far words.

How good could any scout be? All heads of a layer must share one list. I took the real shares and chose the best possible list of 256 tokens for each query. It catches **91.3%**. So the trained indexer, with 88.7%, is close to the limit. [A later section](attention-train-a-lightning-indexer.md#one-model-eight-rules) compares it with more rules, on the same text.

{{FIG:p3_cov|Layer by layer, the part of the real attention that 64 tokens catch. The trained indexer (blue) is above "4 sinks + window" (orange) in every layer.}}

{{FIG:p3_pick|One real query, the last token of a test piece, in layer 13. The two choices share 58 of 64 tokens (blue). The lower part enlarges the end of the text, where most of them stand. Orange: only in the 64 largest shares of the real attention. Green: only in the 64 picks of the indexer.}}

## Result 2: does the model still work with sparse attention?

Caught attention is not the whole story. Say two words have the shares 0.99 and 0.01 and the values 0 and 100. The output is 0.99 × 0 + 0.01 × 100 = 1. Keep only the first word: 99% is caught, and the output is 0. So the model itself must take the exam.

Now **every layer** of Qwen reads only the tokens that its indexer picks. The score is the [perplexity](attention-3-sliding-window-sparse.md#attention-sinks-strike-again-a-real-experiment) of 4,096 guesses, the second halves of four pieces of the book. Lower is better:

{{FIG:p3_ppl|Perplexity when each token may look at only 64 or 256 earlier tokens, chosen in three ways, against full attention. The trained indexer comes closest.}}

| Tokens it may look at | The last ones | The first 4 + the last ones | Trained indexer | Full attention |
|---|---|---|---|---|
| 64 | 132.7 | 22.45 | **18.93** | 17.39 |
| 256 | 67.9 | 18.83 | **17.62** | 17.39 |

With 256 tokens the model reaches 17.62, against 17.39 for full attention, **and the model itself was never retrained**. Full attention reads 1,024 to 2,047 tokens for these guesses.

But 256 words in each layer are more than a text of 256 words. Each layer has its own list, and the vector of a chosen word already holds news from other words.

## One model, eight rules

A scout is not the only way to choose. So I let eight rules pick at most 256 tokens for each query, and measured the caught attention in the same way. As in MoBA, each head picks its own blocks. The scout makes one list for all heads of a layer:

{{FIG:p3_caught|The share of the real attention that lands on at most 256 chosen tokens. Orange bars are limits: they choose with the real shares in hand, which no working model can do. The block rules read 224.5 tokens on average, because the own block is not always full. The rule with every 16th word reads 216.5.}}

- **Every 16th word** further back, as in some [fixed patterns of 2019](attention-the-sparse-family.md), is no better than a plain window (50% against 52%).
- **The first 4 words** bring a fixed rule to 82%. With random words in place of some near ones it is 79%.
- **Blocks** of 64 words, picked by the mean of their keys, catch 60%. This is the rule of [MoBA](attention-the-sparse-family.md#2025-the-model-chooses-blocks). With the best blocks it would be 83%, so the mean costs a lot here. With one list for all heads, the two numbers are 57% and 81%.
- **The trained scout** catches 89%, close to the limit of 91%.

Be careful with this picture. Nobody trained Qwen for any of these rules. A model that learns with blocks or with strides can place its information where the rule finds it. So the figure shows what a rule catches in a *finished* model. It does not say which design is best.

## What this does and does not show

> [!NOTE] Read the numbers as an example
> - It shows **quality**: a small indexer can find the right words, even in a model that was not trained for it.
> - It does **not** show speed. My code still computes the full grid of scores and then hides most of it. A real gain needs GPU code that fetches only the chosen tokens.
> - It does **not** show that single facts are found again. Perplexity is an average over the whole text. A model can score well and still miss one name from an early chapter.
> - It is only stage 1. DeepSeek's stage 2 also trains the model.
> - It is one small model, one test book and texts of 2,048 tokens. It is not a benchmark.

The DeepSeek section has a second test of this kind. There, [an indexer is trained from scratch](deepseek-nsa-the-parent-of-sparse-attention.md#our-experiment-a-lightning-indexer-from-scratch) in another setup.

## Summary

- My indexer for Qwen2.5-0.5B has 8% of the weights of the attention layer that it serves.
- It caught 77.6% of the attention with 64 tokens and 88.7% with 256. The best possible list of 256 catches 91.3%.
- With 256 tokens the perplexity was 17.62, against 17.39 for full attention. The model itself was not retrained.
- A loss that stands still at the average of $$\ln t$$ is a warning: the indexer may be dead.
- The test shows quality on one small model. It does not show speed, and it does not show that single facts are found.

<details>
<summary>Run it yourself, and the output of the script</summary>

- [`code/attention/part3_qwen.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part3_qwen.py): Qwen2.5-0.5B with windows and first tokens, and the 24 indexers. It downloads the model (about 1 GB) and two public-domain books. It takes about 2 minutes on an Apple M5 Pro.
- [`code/attention/part3_family.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part3_family.py): the best possible list, and the other rules.

```bash
pip install torch transformers
python part3_qwen.py       # writes results/part3_qwen.json
python part3_family.py     # writes results/part3_family.json
```

<figure class="fig"><img src="/img/attention/part3-qwen-run.png" alt="Terminal output of part3_qwen.py: window and sink perplexities, indexer warm-up losses per layer, attention captured and sparse perplexities" loading="lazy" /><figcaption>Output of part3_qwen.py. The tests took 106 seconds, after the model was loaded.</figcaption></figure>

</details>

**Next:** DSA is one of many ways to skip words. [The sparse attention family](attention-the-sparse-family.md) puts them side by side, from 2019 to 2026.

## References

1. DeepSeek-AI. [*DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*](https://arxiv.org/abs/2512.02556). 2025.
2. Model: [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B).
3. Texts: [*Pride and Prejudice*](https://www.gutenberg.org/ebooks/1342) and [*The Adventures of Sherlock Holmes*](https://www.gutenberg.org/ebooks/1661), Project Gutenberg.

<!--PAGE
slug: attention-the-sparse-family
title: "The Sparse Attention Family, 2019 to 2026"
description: "Fixed patterns, hashing, blocks and learned choices: Sparse Transformer, Longformer, BigBird, Reformer, NSA, MoBA and DSA side by side."
-->

Take a text of 131,072 words. A new word can read only **724** of them, and still every word is within two steps. This was known in 2019. Yet for years, nearly every large model went on reading all of them. In 2025 the idea came back, in designs that are made for the chip.

The family builds on [what a window reaches](attention-what-a-window-reaches.md) and [DeepSeek Sparse Attention](attention-sparse-attention-dsa.md).

> [!TIP] The whole idea in one minute
> Every design answers one question: **who decides which words are read?**
>
> The first designs used a fixed rule, a few random links, or a hash. They saved arithmetic, but often no time, and a normal model with fast code beat them. In the new designs the model learns to choose, and they fit the hardware: whole blocks, short notes, or a very cheap scout.

{{SCENE:attn_kin|One plate of 16 words, and six designs. Each line is a word, and each place on it is an earlier word. A tall block is read in full, a flat tile gets only a quick score, and an empty place is never touched. Go through the designs from left to right, and watch who picks the words.}}

## 2019: a fixed rule

The **Sparse Transformer** (Child et al., 2019) splits the work between two kinds of looks. With a stride $$l$$, one kind reads the last $$l$$ words. The other kind reads every $$l$$-th word, all the way back:

$$
\begin{aligned}
A^{(1)}_i &= \{\, j : 0 \le i - j < l \,\} \\
A^{(2)}_i &= \{\, j \le i : (i - j) \bmod l = 0 \,\}
\end{aligned}
$$

$$A_i$$ is the set of words that word $$i$$ may read. (In the paper, the first set goes back one word more.)

Two steps then reach every word. Divide the distance by $$l$$: the remainder is the short step. By hand with $$l = 4$$, from word 14 to word 3: the distance is 11 = 3 + 2 × 4. Word 14 reads word 11, and in the layer before, word 11 had read word 3.

{{SK:a3_child|In short: one short step and one long step reach any earlier word. So two layers are enough to connect all of them.}}

What is the best stride? Among $$n$$ words, a word reads at most $$l$$ near ones and $$n/l$$ far ones. A larger $$l$$ makes the first number grow and the second shrink. The sum is smallest where its slope is zero:

<!--EQ: The best stride of a sparse pattern | Why a word needs to read only about 2 times the square root of n others to stay linked to all n.-->
$$
\begin{aligned}
\frac{d}{dl}\left( l + \frac{n}{l} \right) &= 1 - \frac{n}{l^2} = 0 \\
l = \sqrt{n} \;&\Rightarrow\; \text{reads} = 2\sqrt{n}
\end{aligned}
$$

For 16 words that is $$l = 4$$ and at most 8 reads. For 131,072 words it is $$l$$ = 362 and **724** reads, 181 times fewer. All $$n$$ words together read at most $$2n\sqrt{n}$$ times. That grows much more slowly than $$n^2$$.

> [!PAPER] Child et al. (2019), Generating Long Sequences with Sparse Transformers · page 3, Figure 3
> [![Figure 3 of the Sparse Transformer paper: the connection grids of a full Transformer, a strided and a fixed sparse pattern](/img/attention/papers/p3-child-figure3.png)](/img/attention/papers/p3-child-figure3.png)
>
> **What it says:** In (b) and (c), "full connectivity between elements is preserved when the two heads are computed sequentially".
>
> **What it means:**
>
> Dark blue is the word that looks, and the lighter cells are what it reads. Pattern (b) is the strided one above, and it was good for pictures. Pattern (c) uses fixed columns as collecting points, and the authors used it for text.

## 2020: global words and random links

**Longformer** adds a few **global** words to a window. A global word reads all others, and all others read it. In a question-answering task, the words of the question are global. So any two words are linked in two steps, through a global one. The cost grows only with $$n$$.

**BigBird** uses three things: a window, some global words and some **random links**. Why would random links help? Put 1,024 words on a ring, and link each one only to its 6 nearest. A message then needs 86 steps on average between two words. Now give each word two random links as well:

| Links of each word | Mean steps, 1,024 words | Mean steps, 4,096 words |
|---|---|---|
| 6 near | 85.8 | 341.8 |
| 8 near | 64.4 | 256.4 |
| 6 near + 2 random | **4.1** | **5.0** |
| 6 near + 1 global word | 2.0 | 2.0 |

With near links only, a text four times as long needs four times the steps. With random links it needs only one more.

{{SK:a3_shortcut|In short: a few random links make a large ring small. The drawing shows only 16 of the 1,024 words, and only some of their links.}}

> [!PAPER] Zaheer et al. (2020), Big Bird · page 4, Table 1
> [![Table 1 of the BigBird paper: scores of BERT, random links, a window, and both together](/img/attention/papers/p3-bigbird-table1.png)](/img/attention/papers/p3-bigbird-table1.png)
>
> **What it says:** Random blocks and a local window "were insufficient in capturing all the context". R + W reaches 85.1 on SQuAD, against 88.5 for the full model.
>
> **What it means:**
>
> Each part alone loses more: 83.0 with random links, 76.4 with a window. So global words are needed too.

The paper also proves that such a network can imitate any continuous function from sequences to sequences, if one word is linked to all others. And it shows the price. To find the farthest vector for each word, full attention needs one layer. A pattern this sparse needs about $$n$$ layers, if a well-known conjecture holds.

## 2020: put similar words together

Among keys of the same length, a query prefers those that point in its direction. **Reformer** sorts the words into buckets first, with a **hash** that puts similar vectors into the same bucket. Each word then reads only its own bucket.

The hash multiplies the vector $$x$$ by a random matrix $$R$$ and looks for the largest result, with both signs:

<!--EQ: A hash for similar vectors | It gives a vector the number of a bucket, and vectors with similar directions often get the same number.-->
$$
h(x) = \operatorname{arg\,max}\big( [\, xR \,;\, -xR \,] \big)
$$

$$[\,a\,;\,b\,]$$ writes two lists one after the other. With $$b$$ buckets, $$R$$ has $$b/2$$ columns. By hand, with 4 buckets:

$$
R = \begin{pmatrix} 1 & -1 \\ 2 & 1 \end{pmatrix}
$$

| Vector | $$xR$$ | Both signs | Bucket of the largest |
|---|---|---|---|
| x = (3, 1) | (5, −2) | (**5**, −2, −5, 2) | 1 |
| y = (2, 1) | (4, −1) | (**4**, −1, −4, 1) | 1 |
| z = (−2, 1) | (0, 3) | (0, **3**, 0, −3) | 2 |

The vectors x and y are 8° apart and meet in bucket 1. The vector z is 135° away from x.

{{SK:a3_hash|In short: the dashed lines are the borders of the buckets. Vectors with nearly the same direction usually fall on the same side.}}

Similar vectors *usually* meet, not always. With 16 buckets, two vectors that are 30° apart share a bucket in 55% of my random trials. Four rounds with new matrices raise that to 96% for at least one meeting. But vectors that are 90° apart then meet in 23% of the cases too, and not in 6%.

> [!PAPER] Kitaev, Kaiser, Levskaya (2020), Reformer · page 4, Figure 2
> [![Figure 2 of the Reformer paper: words are hashed into buckets, sorted by bucket, cut into chunks, and attend inside their chunk and the one before](/img/attention/papers/p3-reformer-figure2.png)](/img/attention/papers/p3-reformer-figure2.png)
>
> **What it says:** A "simplified depiction of LSH Attention showing the hash-bucketing, sorting, and chunking steps". LSH means *locality-sensitive hashing*.
>
> **What it means:**
>
> Buckets have different sizes, and a GPU wants equal ones. So Reformer sorts the words by bucket and cuts the row into equal chunks. Each word reads its own chunk and the one before. Queries and keys are the same vectors here, and the keys are scaled to one length.

The **Routing Transformer** learns its groups. It keeps $$k$$ centre vectors, which move during training (k-means clustering). Each centre takes the $$n/k$$ words that are nearest to it, so all groups have one size. A word reads only its group. With $$n$$ words, comparing with the centres costs $$nk$$ and reading the groups costs $$n^2/k$$. This is the sum from above again, and $$k = \sqrt{n}$$ is best.

## Why these patterns lost for years

Two things went wrong.

**They were often not faster.** A GPU likes to read long, unbroken pieces of memory. A pattern with holes makes it jump. (Not always: Child et al. needed 0.55 units of time for a step, against 1.31 for full attention.) But in 2022, [FlashAttention](attention-the-cost-and-flashattention.md) made *exact* attention several times faster, without leaving anything out.

> [!PAPER] Dao et al. (2022), FlashAttention · Abstract · page 1
> [![The FlashAttention abstract, highlighting that approximate attention methods often do not achieve wall-clock speedup](/img/attention/papers/p3-flash-abstract.png)](/img/attention/papers/p3-flash-abstract.png)
>
> **What it says:** Approximate methods "have attempted to address this problem by trading off model quality to reduce the compute complexity, but often do not achieve wall-clock speedup".
>
> **What it means:**
>
> Time also goes into moving numbers between memory and chip, and not only into multiplications.

**They were not better than a simple window.** Xiong et al. trained several designs in the same way and compared them on long texts:

> [!PAPER] Xiong et al. (2021), Simple Local Attentions Remain Competitive for Long-Context Tasks · Abstract · page 1
> [![The abstract of the local attention study, highlighting that other efficient attentions fail to outperform the simple local-window attention](/img/attention/papers/p3-xiong-abstract.png)](/img/attention/papers/p3-xiong-abstract.png)
>
> **What it says:** "other efficient attentions fail to outperform the simple local-window attention after standard pretraining".
>
> **What it means:**
>
> Local blocks with a few global words were enough here. Without the global words, one question test fell from 73.2 to 61.0. Later models give that job to [a few global layers](attention-local-and-global-layers.md).

{{SK:a3_back|In short: the first wave saved arithmetic, but often no time. The second wave chooses by meaning and fits the chip.}}

## 2025: the model chooses blocks

Then texts became much longer. Two papers of February 2025 gave the same answer: choose by content, but choose whole **blocks**, which a GPU can read in one go.

**NSA** (Native Sparse Attention, DeepSeek) has three branches for each query, and a learned gate weighs them. The model trains with this from the start, hence "native". In a text of 65,536 tokens, a query reads 5,632 entries. [The parent of sparse attention](deepseek-nsa-the-parent-of-sparse-attention.md) works through each branch.

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · page 3, Figure 2
> [![Figure 2 of the NSA paper: compression, selection and sliding branches, joined by a gate, with the attention mask of each](/img/attention/papers/p3-nsa-figure2.png)](/img/attention/papers/p3-nsa-figure2.png)
>
> **What it says:** The input goes "through three parallel attention branches": compressed attention for coarse patterns, selected attention for important blocks, sliding attention for local context.
>
> **What it means:**
>
> The first branch reads short summaries of everything. The second reads a few full blocks, those with the best summaries. The third is a window. Green cells are read, and white ones are skipped.

**MoBA** (Mixture of Block Attention, Moonshot AI) chooses blocks in the way that a mixture of experts chooses experts. Cut the keys into blocks. Score block $$I_i$$ by the mean of its keys, and keep the best $$k$$:

<!--EQ: The score of a block in MoBA | The query is compared with the mean key of a block, and only the best blocks are read.-->
$$
\begin{aligned}
s_i &= q \cdot \operatorname{mean}\big(K[I_i]\big) \\
g_i &= \begin{cases} 1 & s_i \text{ in the best } k \\ 0 & \text{otherwise} \end{cases}
\end{aligned}
$$

Then normal attention runs over the chosen blocks, $$I$$:

$$
\begin{aligned}
&\operatorname{MoBA}(q, K, V) = \\
&\quad \operatorname{softmax}\big(q\, K[I]^\top\big)\, V[I]
\end{aligned}
$$

(Like the paper, I leave out the division by $$\sqrt{d}$$.) Future blocks are never scored. The block of the query itself always counts as one of the $$k$$, and it is read only up to the query.

Take a toy with the query (1, 2) and blocks of two words. Block 1 has the keys (1, 0) and (1, 2), with the mean (1, 1). Its score is 1 × 1 + 2 × 1 = **3**. Block 2 has (2, 0) and (0, 0), with the mean (1, 0) and the score **1**. So block 1 is read first.

Now the weak point. Block 3 has (0, 3) and (0, −3). Its mean is (0, 0) and its score is **0**. But its first word alone would score 6, more than any other.

{{SK:a3_moba|In short: a mean is a cheap label for a block, and it can hide the one word that you need.}}

In [a test on a finished model](attention-train-a-lightning-indexer.md#one-model-eight-rules), blocks picked by their mean caught 60% of the attention, and the best blocks would have caught 83%. But that model never trained with blocks.

> [!PAPER] Lu et al. (2025), MoBA · page 3, Equations 5 and 6
> [![Equations 5 and 6 of the MoBA paper: the gate keeps the top-k blocks, and the score is the inner product of the query with the mean of the keys of a block](/img/attention/papers/p3-moba-gate.png)](/img/attention/papers/p3-moba-gate.png)
>
> **What it says:** "the score $$s_i$$ is computed by the inner product between $$q$$ and the mean pooling of" the keys of a block.
>
> **What it means:**
>
> There are no new weights to learn, so a finished model can switch to MoBA. The paper says that it already serves the long requests of Kimi.

**InfLLM-V2** (in MiniCPM4.1-8B) also adds no weights. It uses full attention for short texts and sparse attention for long ones. A query reads 96 blocks of 64 tokens: the first block, the 32 last ones and the 63 best of the rest. The authors needed only 5 billion more tokens to adapt a dense model, and they report four times the speed for the attention itself. The whole 8B model wrote up to 2.3 times faster, at 128K tokens.

## 2025 and 2026: a scout, and notes instead of words

**DSA** chooses single tokens, with a small scout that scores all of them. [Its own page](attention-sparse-attention-dsa.md) has all the equations.

**MSA** (MiniMax Sparse Attention, in MiniMax-M3) stands between DSA and MoBA. A small index branch scores every token. The score of a block of 128 tokens is the score of its **best** token, and not the mean. With the vectors of the toy above, block 3 would win. A query reads 16 blocks, which is 2,048 tokens. Each group of query heads picks its own blocks.

> [!PAPER] Lai et al. (2026), MiniMax Sparse Attention · page 1, Figure 1
> [![Figure 1 of the MSA paper: an index branch scores the text and picks blocks for each query group, and the main branch attends only to those](/img/attention/papers/p3-msa-figure1.png)](/img/attention/papers/p3-msa-figure1.png)
>
> **What it says:** The index branch selects $$k$$ blocks "for each query and GQA group", and "the local block is always included regardless of its score".
>
> **What it means:**
>
> The two grids on the right belong to two groups of heads. With a text of 1 million tokens, the paper counts 28.4 times less arithmetic for attention. It measures 14.2 times more speed for reading a prompt and 7.6 times for writing.

**Compressed attention**, in DeepSeek-V4, makes the list itself shorter. One kind of layer (CSA) writes one **note** for every 4 tokens, and a scout picks the best 512 or 1,024 notes. (A note also mixes in the 4 tokens before.) The other kind (HCA) merges 128 tokens into one note and reads all of them. Every layer also reads the last 128 tokens. For 1,048,576 tokens, that leaves 262,144 notes or 8,192. [DeepSeek-V4 and V4.1](deepseek-6-v4-and-v4-1.md) shows the details.

So this design saves memory too.

## All of them side by side

*Reads* is the most that one new token reads in full, in a text of 131,072 tokens. *Scores* counts the quick scores that only help to choose. Longformer and BigBird read in both directions. Their numbers are for a normal word.

| Design | Who chooses | Reads | Scores | Trained | Used by |
|---|---|---|---|---|---|
| Full attention | nobody | 131,072 | 0 | from the start | most models |
| Sparse Transformer | a rule | 724 | 0 | from the start | the paper |
| Longformer | a rule, and a person names the global words | 512 + global | 0 | added later | the paper |
| BigBird | a rule and a draw | 512 | 0 | pre-trained with it | the paper |
| Reformer | a hash, for each word | its chunk + 1 | 1 hash | from the start | the paper |
| Routing Transformer | learned centres, for each word | 362 | 362 centres | from the start | the paper |
| NSA | the model, blocks for each query | 9,728 | 8,192 summaries | from the start | a test model |
| MoBA | the model, blocks for each query | 49,152 | 32 blocks | added later | Kimi |
| InfLLM-V2 | the model, blocks for each query | 6,144 | 10,240 summaries | added later | MiniCPM4.1-8B |
| DSA | a scout, tokens for each query | 2,048 | 131,072 tokens | added later | DeepSeek-V3.2, GLM-5 |
| MSA | a scout, blocks for each group of heads | 2,048 | 131,072 tokens | both ways tested | MiniMax-M3 |
| V4, CSA layers | a scout, notes for each query | 640 | 32,768 notes | in pre-training | DeepSeek-V4-Flash |
| V4, HCA layers | nobody | 1,152 | 0 | in pre-training | DeepSeek-V4-Flash |

The settings are: a stride and 362 groups for the designs with $$\sqrt{n}$$, a window of 512 for Longformer, blocks of 64 for BigBird, and 12 blocks of 4,096 for MoBA.

The NSA summaries do two jobs: they are read, and their scores choose the blocks. A quick score is much cheaper than a full read. MoBA's settings were made for 1 million tokens, where 49,152 is only 5%.

## What the family still does not solve

- **Learning to choose.** A word that is not chosen gives no signal. So the scout of DSA first learns with full attention.
- **The scout's bill.** A scout that scores every token still grows with the text. At 1 million tokens [it can take 90% of the attention time](attention-sparse-attention-dsa.md#when-the-scout-becomes-the-slow-part).
- **Memory.** Most designs keep all keys and values, because any token may be chosen later. Only windows, notes and [smaller caches](attention-smaller-caches.md) shrink that.

## Summary

- With a stride of $$\sqrt{n}$$, a word reads only $$2\sqrt{n}$$ others, and two steps connect all of them.
- Two random links for each word cut the mean way through 1,024 words from 86 steps to 4.
- The first designs lost: they often saved no time, and a simple window did as well.
- The designs of 2025 and 2026 let the model choose, and they fit the chip: blocks (NSA, MoBA, InfLLM-V2, MSA), notes (DeepSeek-V4) or a cheap scout (DSA).

<details>
<summary>Run it yourself</summary>

- [`code/attention/part3_family.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part3_family.py): the steps on the ring and the hash trials. It takes about 31 seconds on an Apple M5 Pro. Run `part3_qwen.py` first, because it downloads the book.
- [`code/attention/part3_costs.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part3_costs.py): the numbers of the table and the examples by hand.

</details>

**Next:** all of these still keep a list of old words, or notes, and look things up in it. [Linear attention](attention-4-linear-hybrid.md) replaces the list with a **memory of fixed size**.

## References

1. R. Child, S. Gray, A. Radford, I. Sutskever. [*Generating Long Sequences with Sparse Transformers*](https://arxiv.org/abs/1904.10509). 2019.
2. I. Beltagy, M. E. Peters, A. Cohan. [*Longformer: The Long-Document Transformer*](https://arxiv.org/abs/2004.05150). 2020.
3. M. Zaheer et al. [*Big Bird: Transformers for Longer Sequences*](https://arxiv.org/abs/2007.14062). NeurIPS 2020.
4. N. Kitaev, Ł. Kaiser, A. Levskaya. [*Reformer: The Efficient Transformer*](https://arxiv.org/abs/2001.04451). ICLR 2020.
5. A. Roy, M. Saffar, A. Vaswani, D. Grangier. [*Efficient Content-Based Sparse Attention with Routing Transformers*](https://arxiv.org/abs/2003.05997). 2020.
6. T. Dao et al. [*FlashAttention*](https://arxiv.org/abs/2205.14135). NeurIPS 2022.
7. W. Xiong et al. [*Simple Local Attentions Remain Competitive for Long-Context Tasks*](https://arxiv.org/abs/2112.07210). 2021.
8. J. Yuan et al. [*Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention*](https://arxiv.org/abs/2502.11089). 2025.
9. E. Lu et al. [*MoBA: Mixture of Block Attention for Long-Context LLMs*](https://arxiv.org/abs/2502.13189). 2025.
10. W. Zhao et al. [*InfLLM-V2: Dense-Sparse Switchable Attention for Seamless Short-to-Long Adaptation*](https://arxiv.org/abs/2509.24663). 2025.
11. DeepSeek-AI. [*DeepSeek-V3.2*](https://arxiv.org/abs/2512.02556). 2025.
12. GLM-5 Team. [*GLM-5: from Vibe Coding to Agentic Engineering*](https://arxiv.org/abs/2602.15763). 2026.
13. X. Lai et al. [*MiniMax Sparse Attention*](https://arxiv.org/abs/2606.13392). 2026.
14. DeepSeek-AI. [*DeepSeek-V4*](https://arxiv.org/abs/2606.19348). 2026.
