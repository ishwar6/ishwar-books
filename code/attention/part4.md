---
title: "Linear Attention: a Memory That Never Grows"
description: "Move two brackets and the growing list of keys and values becomes one small table. Every step by hand, with the proof."
date: 2026-10-04
tags: [attention, linear-attention, gated-deltanet, llm]
series: "Attention, From the Ground Up"
series_part: 4
motif: waves
accent: "#9b8cff"
---

Qwen3-Next can read 262,144 tokens. How much memory does it need to remember what it has read?

In 12 of its 48 layers, it keeps a **list** that grows with every token, as in [grouped-query attention](attention-gqa.md). At full length, those 12 lists take 6 GiB.

The other 36 layers do something else. Each keeps a small **table of numbers** for every head. The numbers change while the model reads, but the table never grows. These tables take **36 MiB** in all, with 2 bytes per number. Lists in the same layers would take **18 GiB**, 512 times more. (Buffers of short convolutions add 2.25 MiB.)

A small table must lose something. It can mix up facts. This page shows how the table works. The pages after it show what it loses and how today's models repair it.

{{SK:a4_map|The seven pages of this section. This one builds the memory. The next three repair it and mix it with attention. Then come its relatives, a test, and the map of 2026.}}

> [!TIP] The whole idea in one minute
> Normal attention keeps a **list**: one key and one value for every token. **Linear attention** removes softmax. Then all pairs can be added into **one small matrix** that never grows.
>
> The matrix is a set of weights that the model writes while it reads. Two older ideas avoid the full grid in other ways: Linformer keeps fewer keys, and Performer replaces softmax with random features. Only the small matrix lets a model write one token at a time with a fixed cost.

[Smaller caches](attention-smaller-caches.md) stored less for each token, and [the sparse family](attention-the-sparse-family.md) looked at fewer tokens. Both kept the list. This page removes it.

## Linear attention: remove softmax, get a fixed-size memory

Look at the formula of attention once more, without the mask and the division:

$$
\text{output} = \operatorname{softmax}\!\left(QK^\top\right) V
$$

$$Q$$, $$K$$ and $$V$$ hold the queries, keys and values of all $$T$$ tokens, one per row. Softmax stands **between** $$QK^\top$$ and $$V$$. So every query needs its own score with every key, and the work grows with the square of the length. (Good GPU code does it in small blocks and never stores the whole grid, as [FlashAttention](attention-the-cost-and-flashattention.md) showed. The work stays the same.)

Without softmax, there are only multiplications, and there the brackets can move:

<!--EQ: Moving the brackets | Without softmax, keys times values can be computed first, and the grid of all pairs is never built.-->
$$
(QK^\top)\,V = Q\,(K^\top V)
$$

It works as with normal numbers: (2 × 3) × 4 = 2 × (3 × 4). The result is the same, but the work is not. (This is true for the version *without* softmax. Ordinary attention gives other numbers, as you will see below.)

$$K^\top V$$ is a small matrix of $$d_k \times d_v$$ numbers, where $$d_k$$ is the length of a key and $$d_v$$ the length of a value. It has that size for any length of the text.

{{SK:a4_brackets|In short: multiply the keys with the values first. The large grid of all pairs is never built.}}

### Scores that are always positive

Softmax did two more jobs. It gave every token a **positive** weight, and it **divided by the total**, so that the shares add up to 1. We keep both jobs, but in a form that lets the brackets move. Linear attention sends every query and key through a simple function $$\phi$$, whose result is always positive:

$$
\phi(x) = \operatorname{elu}(x) + 1 = \begin{cases} x + 1 & \text{if } x > 0 \\ e^{x} & \text{if } x \le 0 \end{cases}
$$

So 2 becomes 3, and −2 becomes 0.14. The output for token $$t$$ is now:

<!--EQ: Linear attention | The output of one token with positive scores phi(q) times phi(k) in place of softmax.-->
$$
o_t = \frac{\sum_{i \le t} \big(\phi(q_t) \cdot \phi(k_i)\big)\, v_i}{\sum_{i \le t} \phi(q_t) \cdot \phi(k_i)}
$$

$$q_t$$ is the query of the current token. $$k_i$$ and $$v_i$$ are the key and value of token $$i$$. The product $$\phi(q_t) \cdot \phi(k_i)$$ is the score. The lower line divides by the sum of all scores, so the shares add up to 1.

This is a new scoring rule, so the answers change. Take a query of 1, keys 0 and 1, and values 3 and 6.

- **Softmax:** the scores are $$e^0 = 1$$ and $$e^1 = 2.72$$. The output is (1 × 3 + 2.72 × 6) ÷ 3.72 = **5.19**.
- **Linear:** $$\phi$$ gives 2 for the query, and 1 and 2 for the keys. The scores are 2 and 4. The output is (2 × 3 + 4 × 6) ÷ 6 = **5**.

A model must be trained with the new rule. Swapped into a finished model, it loses much of the quality, and only more training brings some of it back.

### Move the brackets

Token $$t$$ may look only at tokens 1 to $$t$$. So the sums stop at $$t$$, and no future token gets in. In every term of such a sum, $$\phi(q_t)$$ is the same, so it can leave the sum. Leave out $$\phi$$ for a moment and it reads:

$$
\sum_{i \le t} (q_t \cdot k_i)\, v_i = \Big(\sum_{i \le t} v_i\, k_i^\top\Big)\, q_t
$$

The bracket on the right does not depend on the question. It is a summary of the past, and the next token only adds one more term. With $$\phi$$ and the division, the whole output is:

$$
o_t = \frac{S_t^\top \phi(q_t)}{\phi(q_t) \cdot z_t}
$$

$$
S_t = \sum_{i \le t} \phi(k_i)\, v_i^\top, \qquad z_t = \sum_{i \le t} \phi(k_i)
$$

$$S_t$$ is **the memory**, a matrix with one row for each number of the key. $$z_t$$ is a vector that holds the total for the division. The product $$\phi(k_i)\, v_i^\top$$ is an **outer product**: every number of the key times every number of the value. It turns one pair into a whole matrix. The key says *where* to write, and the value says *what*.

By hand, with two tokens and values of one number. After $$\phi$$, the keys are (2, 1) and (1, 2), and the values are 3 and 6. The query is (1, 1).

- **With the list:** the scores are 2 + 1 = 3 and 1 + 2 = 3. The output is (3 × 3 + 3 × 6) ÷ (3 + 3) = **4.5**.
- **With the memory:** $$S$$ = 3 × (2, 1) + 6 × (1, 2) = (12, 15), and $$z$$ = (3, 3). The output is (12 + 15) ÷ (3 + 3) = **4.5**.

The answer is the same, and the second way has already forgotten the two tokens.

### One update per token

The sums only get one new term with each token. So the memory can be updated in place:

<!--EQ: The linear attention memory | Each token adds one outer product to a matrix of fixed size, and one key to the total for the division. Later equations store the transpose of this matrix, value times key, which holds the same numbers.-->
$$
\begin{aligned}
S_t &= S_{t-1} + \phi(k_t)\, v_t^\top \\
z_t &= z_{t-1} + \phi(k_t)
\end{aligned}
$$

Every step costs the same, and no list grows. A network that reads step by step and carries a state of fixed size is a **recurrent network**, an RNN. In [where attention came from](attention-where-it-came-from.md), attention replaced those. Here they come back in a new form.

{{SCENE:attn_fold|Every word makes a square of numbers, key times value, and adds it to the memory on the right. The list on the left gets a new row each time. Change to 24 words: the list becomes long, and the memory only becomes fuller.}}

> [!PAPER] Katharopoulos et al. (2020), Transformers are RNNs · Section 3.2 · page 3
> [![Equations 5 and 6 of the Transformers are RNNs paper: linear attention, and the regrouping that computes phi of K transposed times V once and reuses it for every query](/img/attention/papers/kath-linearized.png)](/img/attention/papers/kath-linearized.png)
>
> **What it says:** Equation (6) is the bracket move: $$(\phi(Q)\phi(K)^T)V = \phi(Q)(\phi(K)^T V)$$. Softmax attention costs $$O(N^2)$$, but the linear version is $$O(N)$$ because the sums over keys can be computed "once and reuse[d] for every query".
>
> **What it means:**
>
> $$N$$ is the number of tokens. For long texts, $$O(N^2)$$ means that twice the text costs about four times as much, and $$O(N)$$ about twice as much.
>
> Equation (6) is the move of the brackets. Everything else on this page starts from it.

The paper also counts the multiplications. With $$N$$ tokens, keys of length $$D$$ and values of length $$M$$:

<!--EQ: The cost of the two forms | Softmax attention grows with the square of the length, linear attention with the length times the size of the memory.-->
$$
\begin{aligned}
\text{softmax attention:} &\quad O\big(N^2 \max(D, M)\big) \\
\text{linear attention:} &\quad O\big(N\,D\,M\big)
\end{aligned}
$$

$$N^2$$ counts all pairs of tokens. $$D\,M$$ is the size of the memory that each token updates. Now count the multiplications for 1,000 tokens and $$D = M = 16$$. Scores and mix of softmax attention take 2 × 1,000² × 16 = 32 million, or half that if code skips the future. Writing and reading the memory takes 2 × 1,000 × 16 × 16 = 512,000.

### Proof: the two forms give the same answer

```python
def linear_attention_parallel(q, k, v):
    """Like causal attention, but exp(q.k) is replaced by phi(q).phi(k), and there is no softmax."""
    Q, K = phi(q), phi(k)
    scores = (Q @ K.T).tril()                                  # (T, T), future set to 0
    return (scores @ v) / scores.sum(-1, keepdim=True)


def linear_attention_recurrent(q, k, v):
    """The same thing as an RNN: a fixed-size state S (d_k x d_v) and a normaliser z (d_k)."""
    S = q.new_zeros(k.shape[-1], v.shape[-1])                  # 64-bit numbers in the check; real code sums in 32-bit
    z = q.new_zeros(k.shape[-1])
    out = []
    for t in range(q.shape[0]):
        S = S + torch.outer(phi(k[t]), v[t])                   # write: add this token's key-value pair
        z = z + phi(k[t])
        out.append((phi(q[t]) @ S) / (phi(q[t]) @ z))          # read: one small matrix-vector product
    return torch.stack(out)
```

For 200 random tokens, the two outputs differ by about $$4.4 \times 10^{-16}$$, which is rounding. Between tokens, the second form keeps 16 × 16 + 16 = **272 numbers**, for 200 tokens or for 200,000.

The first form is only for the check, because it builds the whole grid. While a model writes, it uses the second form, one update per token. In training the whole text is known, so fast code works on blocks of tokens at once and still avoids the grid.

<details>
<summary>Four more passages from the 2020 paper: the mask, the RNN, and two measurements</summary>

> [!PAPER] Transformers are RNNs · Section 3.3, Causal Masking · page 4
> [![Equations 8 and 9 of the Transformers are RNNs paper: masked attention summing only over earlier positions j up to i, and its linearized version](/img/attention/papers/kath-masked.png)](/img/attention/papers/kath-masked.png)
>
> **What it says:** Equation (8) is ordinary masked attention with a general similarity; Equation (9) is the linearized version, where the sums run from $$j = 1$$ to $$i$$.
>
> **What it means:**
>
> A model that writes may use only its own token and earlier ones. Each new token adds one term to the sums, so they can be kept as running totals.

> [!PAPER] Transformers are RNNs · Section 3.4, Transformers are RNNs · page 5
> [![Equations 16 to 20 of the Transformers are RNNs paper: the attention memory s and normalizer memory z updated at every step, and the output y computed from them](/img/attention/papers/kath-rnn.png)](/img/attention/papers/kath-rnn.png)
>
> **What it says:** "The resulting RNN has two hidden states, namely the attention memory $$s$$ and the normalizer memory $$z$$." Each step adds $$\phi(x_i W_K)(x_i W_V)^T$$ to $$s$$ (Equation 18) and $$\phi(x_i W_K)$$ to $$z$$ (Equation 19), then reads the output (Equation 20).
>
> **What it means:**
>
> These are the $$S_t$$ and $$z_t$$ from above in the notation of the paper. $$x_i W_K$$ is the key, $$x_i W_V$$ the value and $$x_i W_Q$$ the query. $$f_l$$ is the rest of the layer.

> [!PAPER] Transformers are RNNs · Section 4.1 · page 6, Figure 1
> [![Figure 1 of the Transformers are RNNs paper: time and GPU memory for a forward and backward pass against sequence length, for softmax, linear and Reformer attention](/img/attention/papers/kath-figure1.png)](/img/attention/papers/kath-figure1.png)
>
> **What it says:** Softmax attention (red, dashed) rises steeply and stops at $$2^{12}$$ = 4,096 tokens, the longest text that still fitted on the GPU. Linear attention (black) rises along a straight line of slope 1: double the length, double the cost.
>
> **What it means:**
>
> Both axes are logarithmic. There, a line with slope 2 means "with the square of the length", and slope 1 means "with the length".

> [!PAPER] Transformers are RNNs · Section 4.2.1 · page 7, Table 1
> [![Table 1 of the Transformers are RNNs paper: bits per dimension and images per second for softmax, LSH and linear attention on MNIST image generation, with linear attention 317 times faster](/img/attention/papers/kath-table1.png)](/img/attention/papers/kath-table1.png)
>
> **What it says:** Linear attention reaches almost the same quality as softmax (0.644 against 0.621 bits per dimension, lower is better) but generates 142.8 images per second against 0.45: **317 times faster**.
>
> **What it means:**
>
> The model draws handwritten digits one pixel at a time, and each pixel is a token. Writing one piece at a time is where a fixed memory gains most.
>
> But the softmax model in this table computes everything again for each pixel. With a KV cache it makes 7.56 images per second (Table 4 in the appendix). Then linear attention is about **19 times** faster, and not 317.

</details>

## A memory you write into: fast weights

The matrix $$S$$ acts like the weights of a tiny network. A key goes in, and $$S$$ gives back a value. But these weights are not learned in training. The model writes them while it reads, one outer product per token.

Schlag, Irie and Schmidhuber (2021) showed that this is an old idea. In the early 1990s, a "slow" network learned to program the "fast weights" of a second network. Linear attention is exactly such a **fast weight programmer**.

> [!PAPER] Schlag, Irie, Schmidhuber (2021), Linear Transformers Are Secretly Fast Weight Programmers · Abstract · page 1
> [![The abstract of the fast weight programmers paper, with its first sentence highlighted: the formal equivalence of linearised self-attention and fast weight controllers from the early 90s](/img/attention/papers/p4-schlag-abstract.png)](/img/attention/papers/p4-schlag-abstract.png)
>
> **What it says:** "We show the formal equivalence of linearised self-attention mechanisms and fast weight controllers from the early '90s". The fast weights are written by "additive outer products of self-invented activation patterns (today called keys and values)".
>
> **What it means:**
>
> The slow network is the trained transformer. It makes a key and a value for every token. The fast weights are $$S$$. This view explains the next problem too: a matrix of fixed size can hold only so much. [The delta rule](attention-the-delta-rule.md) is how the same paper writes into it better.

## Two other ways around the grid: Linformer and Performer

In 2020, two other papers attacked the same square cost. Both are still cited, and both show why the small matrix won for models that write.

### Linformer: keep fewer keys

Wang et al. (2020) noticed that the grid of shares in trained models is close to a matrix of low rank. So they mix the $$n$$ keys and values into only $$k$$ rows before attention:

<!--EQ: Linformer | Two learned matrices mix the n keys and values into k rows, so each query compares with k rows and not n.-->
$$
\text{head} = \operatorname{softmax}\!\left(\frac{Q\,(E K)^\top}{\sqrt{d_k}}\right) (F V)
$$

$$E$$ and $$F$$ are learned matrices of $$k \times n$$ numbers. $$EK$$ and $$FV$$ have $$k$$ rows, each a mix of all $$n$$ tokens. So the grid has $$n \times k$$ scores, and the work is $$O(nk)$$. With $$n = 512$$ and $$k = 128$$, that is 65,536 scores in place of 262,144, four times fewer.

> [!PAPER] Wang et al. (2020), Linformer · Section 5.1 · page 6
> [![The Linformer paragraph on the effect of the projected dimension, with the sentence that k of 128 for n of 512 and k of 256 for n of 1024 is already nearly on par with the Transformer highlighted](/img/attention/papers/p4-linformer-k.png)](/img/attention/papers/p4-linformer-k.png)
>
> **What it says:** "even at $$k = 128$$ for $$n = 512$$ and $$k = 256$$ for $$n = 1024$$", Linformer's performance "is already nearly on par with the original Transformer". Their Theorem 2 says that a $$k$$ of the order $$d \log d/\epsilon^2$$ is enough, with high probability, for a relative error $$\epsilon$$, whatever the length.
>
> **What it means:**
>
> Each of the $$k$$ rows mixes *all* tokens, also the later ones. That is fine for a model that reads a whole text at once, as in the tests of the paper. A model that writes token by token must not see the future. A causal version is possible, but $$E$$ still has a fixed width $$n$$, so the length has a hard limit. That is my reading of the design, and it is why the models of this section do not use it.

### Performer: softmax from random directions

Choromanski et al. (2020) kept the exponential of softmax, at least on average. Their Lemma 1 writes $$e^{q \cdot k}$$ as an average over random directions $$\omega$$:

<!--EQ: Performer random features | exp(q dot k) equals an average over random directions, so positive features phi(q) dot phi(k) estimate softmax scores.-->
$$
e^{\,q \cdot k} = \mathbb{E}_{\omega \sim \mathcal{N}(0, I)}\Big[\, e^{\,\omega \cdot q - \lVert q \rVert^2/2}\; e^{\,\omega \cdot k - \lVert k \rVert^2/2} \Big]
$$

$$\mathbb{E}$$ is the average, and $$\omega$$ is a random vector whose numbers come from a bell curve with mean 0 and spread 1. Take $$m$$ such directions and put each factor into a vector:

$$
\phi(x) = \frac{e^{-\lVert x \rVert^2/2}}{\sqrt{m}} \big(e^{\,\omega_1 \cdot x}, \dots, e^{\,\omega_m \cdot x}\big)
$$

Then $$\phi(q) \cdot \phi(k)$$ is an estimate of $$e^{q \cdot k}$$, and it is always positive. Each score is right on average; the division by their sum adds a small bias. For attention, $$q$$ and $$k$$ are first divided by $$d^{1/4}$$, so the exponent is $$q \cdot k/\sqrt{d}$$. Now the brackets can move, as above. The cost is $$O(N m d)$$, with $$m$$ in place of the length and $$d$$ the size of a key.

By hand, with one number: $$q = k = 1$$, so the true score is $$e^1 = 2.72$$. The direction $$\omega = 0$$ gives $$e^{-0.5} \times e^{-0.5} = 0.37$$. The direction $$\omega = 2$$ gives $$e^{1.5} \times e^{1.5} = 20.1$$. One direction alone is far off. Only the average over all directions is exactly 2.72.

So the question is how many directions are needed. I tested it with queries and keys of length 1 in 16 dimensions, 400 random pairs for each $$m$$:

{{FIG:p4_performer|Root-mean-square relative error of the Performer estimate of exp(q · k), for m random directions. It falls from 0.49 with 16 directions to 0.05 with 4,096.}}

| Directions $$m$$ | 16 | 64 | 256 | 1,024 | 4,096 |
|---|---|---|---|---|---|
| Relative error (root mean square) | 0.49 | 0.32 | 0.16 | 0.08 | 0.05 |

With 256 directions a score is still about 16% off. The paper lowers the error with directions at right angles to each other, in blocks of 16 when there are more. I did not use that here.

> [!PAPER] Choromanski et al. (2020), Rethinking Attention with Performers · Section 2.3 · page 4
> [![Lemma 1 of the Performer paper: the softmax kernel written as an expectation over Gaussian omega of two exponential factors, with a positive random feature map](/img/attention/papers/p4-performer-lemma1.png)](/img/attention/papers/p4-performer-lemma1.png)
>
> **What it says:** "Lemma 1 (Positive Random Features (PRFs) for Softmax)": the softmax kernel is the expectation over $$\omega \sim \mathcal{N}(0, I_d)$$ of the two exponential factors, and so it "admits a positive random feature map unbiased approximation".
>
> **What it means:**
>
> Older random features used sine and cosine. Those can be negative, and a sum of many small scores then can come out near 0 or below. Positive features avoid that, which is why the paper calls the method FAVOR+.

{{SK:a4_routes|In short: Linformer keeps fewer keys, Performer estimates softmax with random directions, and linear attention uses one simple positive function.}}

Performer can write one token at a time, because it is linear attention with a clever $$\phi$$. But it pays with noise in every score. The models of 2025 and 2026 chose the plain route: a simple $$\phi$$, or none, and better rules for *writing* into the memory.

## Summary

- **Linear attention** replaces softmax with $$\phi(q) \cdot \phi(k)$$. Then the brackets can move, and the past fits into one matrix, $$S_t = S_{t-1} + \phi(k_t)\, v_t^\top$$, and one vector for the division, $$z_t = z_{t-1} + \phi(k_t)$$.
- The cost falls from $$O(N^2 \max(D, M))$$ to $$O(N D M)$$: 32 million against 512,000 multiplications for 1,000 tokens.
- The matrix is a set of **fast weights**, written while the model reads.
- **Linformer** mixes the keys into $$k$$ rows, which works for whole texts but not for writing. **Performer** estimates softmax with $$m$$ random directions; in my test the error was 0.49 with 16 and 0.05 with 4,096.

<details>
<summary>Run it yourself</summary>

- [`code/attention/part4_linear.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part4_linear.py): both forms of linear attention and their check. It runs in about a minute.
- [`code/attention/part4_ssm.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part4_ssm.py): the Performer test, with the checks of [state-space models](attention-state-space-models.md). It runs in a few seconds.

</details>

**Next:** a small matrix mixes up facts, and adding cannot replace one. [The delta rule and forget gates](attention-the-delta-rule.md) measures the damage and shows two repairs.

## References

1. A. Katharopoulos, A. Vyas, N. Pappas, F. Fleuret. [*Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*](https://arxiv.org/abs/2006.16236). ICML 2020.
2. I. Schlag, K. Irie, J. Schmidhuber. [*Linear Transformers Are Secretly Fast Weight Programmers*](https://arxiv.org/abs/2102.11174). ICML 2021.
3. S. Wang, B. Z. Li, M. Khabsa, H. Fang, H. Ma. [*Linformer: Self-Attention with Linear Complexity*](https://arxiv.org/abs/2006.04768). 2020.
4. K. Choromanski et al. [*Rethinking Attention with Performers*](https://arxiv.org/abs/2009.14794). ICLR 2021.
5. Model configuration: [Qwen3-Next-80B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct).

<!--PAGE
slug: attention-the-delta-rule
title: "The Delta Rule and Forget Gates"
description: "A small memory mixes up facts and cannot replace one. Two repairs: write only the correction, and let old notes fade."
-->

Write *x = 1*, then *y = 7*, then *x = 5* into the memory of linear attention, and ask for *x*. In its simplest form, with no $$\phi$$ and no division, it answers **6**. It cannot replace a fact, only add to it. And when two keys point in similar directions, asking for one fact brings back a part of the other.

This page builds on [linear attention](attention-4-linear-hybrid.md), where every token adds one outer product to a matrix of fixed size.

> [!TIP] The whole idea in one minute
> Facts in one matrix blur. With $$n$$ random facts and keys of $$d$$ numbers, the error of a read is about $$\sqrt{(n-1)/d}$$. And adding can never replace an old fact.
>
> Two repairs help. The **delta rule** looks at what the memory says now and writes only the difference. A **forget gate** multiplies the whole memory by a number below 1, so old facts fade. Both are one line of code.

## The catch: a fixed-size memory gets confused

A list keeps every fact apart. A matrix adds them all together, and then they blur.

What happens when two facts share one memory? To see it clearly, use a simpler version for a while. The keys stay as they are (no $$\phi$$), and there is no division. Also turn the memory on its side, as the papers below do: now each **column** belongs to one number of the key.

Writing a fact adds $$v\,k^\top$$ to the memory. Reading multiplies the memory by a key:

$$
S = \sum_j v_j\, k_j^\top
$$

<!--EQ: Reading a mixed memory | Asking the memory with one key returns the wanted fact plus a part of every fact whose key overlaps.-->
$$
S\,k_i = \underbrace{v_i\,(k_i \cdot k_i)}_{\text{the fact you want}} + \underbrace{\sum_{j \ne i} v_j\,(k_j \cdot k_i)}_{\text{a bit of every other fact}}
$$

$$k_j \cdot k_i$$ says how much two keys point in the same direction. If it is 0, nothing leaks. By hand: fact A has the key (1, 0) and the value 10. Fact B has the key (0.6, 0.8) and the value 5. Asking for A gives 10 × 1 + 5 × 0.6 = **13**, and not 10.

{{SK:a4_confused|In short: when two keys overlap, asking for one fact brings back a part of the other.}}

Keys of $$d$$ numbers have only $$d$$ directions at right angles. After about $$d$$ facts, some overlap cannot be avoided. Schlag et al. make the same point: a memory with keys of $$d$$ numbers holds at most $$d$$ facts without any overlap.

How bad does it get? Take $$n$$ keys of length 1 that point in random directions, and random values of about the same size. Two things decide the error:

- The product of two such keys is 0 on average, and its square is $$1/d$$ on average.
- Each of the $$n - 1$$ other facts leaks in with such a factor, in a random direction. So their *squares* add up.

Call the unwanted part $$\epsilon$$. Then on average

$$
\frac{\lVert \epsilon \rVert^2}{\lVert v_i \rVert^2} \approx \frac{n - 1}{d}
$$

<!--EQ: The capacity of a fixed memory | The typical error of a read grows with the square root of the number of facts divided by the key length.-->
$$
\text{relative error} \approx \sqrt{\frac{n - 1}{d}}
$$

With $$d = 64$$ and 16 facts, that is √(15 ÷ 64) = 0.48. With 64 facts it is 0.99: the error is as large as the fact.

I tested it with random facts in a memory of 64 × 64 numbers. For each fact, I divided the length of the error by the length of the true value, and took the average. The measured errors are 0.49 and 1.00. (The formula is for the root of the mean square. With 64 numbers per key, the error hardly varies from fact to fact, so the two are close.)

{{FIG:p4_capacity|Reading back n random facts from a memory of 64 × 64 numbers. 0 is perfect, and 1 means that the error is as large as the fact. The delta rule from the next section has a lower error at every size tested here, but neither is perfect.}}

| Facts stored | 4 | 16 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| Plain adding | 0.21 | 0.49 | 1.00 | 1.41 | 2.01 |
| Delta rule | 0.10 | 0.33 | 0.73 | 0.99 | 1.20 |

**A memory of fixed size has a fixed capacity.** The same problem shows in real language:

> [!PAPER] Arora et al. (2023), Zoology · Section 3 · page 2, Figure 1
> [![Figure 1 of the Zoology paper: perplexity of attention, Hyena and RWKV on tokens that repeat an earlier bigram versus first occurrences, and diagrams of how attention and gated convolutions aggregate information](/img/attention/papers/zoology-figure1.png)](/img/attention/papers/zoology-figure1.png)
>
> **What it says:** On ordinary tokens (middle plot), attention (blue) and two attention-free models (Hyena, RWKV) are about equally good. On recall hits (left plot), the attention-free models are clearly worse, especially for word pairs that were rare in training. In the abstract's words, "82% of the gap is explained by each model's ability to recall information that is previously mentioned in-context".
>
> **What it means:**
>
> A "recall hit" is a place where the text repeats a pair of tokens from earlier, and the pair is rare in the training text. In the paper that is 6.4% of all tokens. If the text said "Tim Rice" once and now says "Tim", the model should think of "Rice". Attention looks it up in its list. Hyena and RWKV are models without attention, and they must have stored it well.
>
> This is a main reason why the [hybrid models](attention-hybrid-models.md) keep a few attention layers.

There is a second problem. Adding can never **replace** a fact. I wrote x = 1, then y = 7, then x = 5, with keys at right angles, and asked for x. The answer was 1 + 5 = **6**. (Divide by the two matching writes, and you get their average, 3. That is wrong too.)

## The delta rule: write by correcting

The repair is old. Widrow and Hoff used it in 1960, and Schlag et al. brought it to transformers in 2021. Before you write, look at what the memory says now. Then write only the difference.

{{SK:a4_delta|In short: adding puts the new value on top of the old one. Correcting writes only the gap between them.}}

<!--EQ: The delta rule | Before writing, read what the memory says for the key, and write only a part of the gap to the new value.-->
$$
S_t = S_{t-1} + \beta_t \big(v_t - S_{t-1} k_t\big)\, k_t^\top
$$

- $$S_{t-1} k_t$$ is what the memory holds for the key $$k_t$$ now. The key has length 1.
- $$v_t - S_{t-1} k_t$$ is the gap between the new value and the old one, the **delta**.
- $$\beta_t$$ is the writing strength, from 0 to 1.

By hand: the memory says 1, and the new value is 5. With $$\beta = 1$$ the result is 1 + 1 × (5 − 1) = **5**. With $$\beta = 0.5$$ it is 1 + 0.5 × 4 = **3**, half of the way.

Why does the key need length 1? Read the new memory with the same key:

$$
S_t k_t = S_{t-1} k_t + \beta_t \big(v_t - S_{t-1} k_t\big)\, \lVert k_t \rVert^2
$$

With length 1 and $$\beta_t = 1$$, the two old parts cancel, and exactly $$v_t$$ is left. With a key of length 2, the correction would be 4 times too large.

Multiply the update out, and you get the form that most papers print:

$$
S_t = S_{t-1}\big(I - \beta_t\, k_t k_t^\top\big) + \beta_t\, v_t k_t^\top
$$

$$I$$ is the matrix that changes nothing. So $$I - \beta_t k_t k_t^\top$$ removes a part of what was stored in the direction of $$k_t$$, and $$\beta_t v_t k_t^\top$$ writes the new value there. Everything at a right angle to $$k_t$$ stays as it was.

Keys that overlap still disturb each other. Take the facts from before: write A = 10 with the key (1, 0), and then B = 5 with the key (0.6, 0.8). The memory already says 10 × 0.6 = 6 for B, so the gap is −1. The correction makes B exactly 5. But it also moves A, to 10 − 1 × 0.6 = 9.4. That is better than 13, and not perfect.

{{SCENE:attn_tilt|Every point of the floor is a key, and the dots above it are the answers of the memory. Writing a fact tilts the whole sheet, so a second key nearby gets a new answer too. Compare adding with correcting.}}

In code it is one line:

```python
def write_delta(S, k, v, beta=1.0):
    return S - beta * torch.outer(S @ k - v, k)                # S (I - beta k k^T) + beta v k^T
```

In my test, x came back as **5**, and y was still 7.

### Facts that change, many times

One overwrite is easy. What if facts change again and again? I stored 32 random keys in a memory of 64 numbers per value channel. Each key was written 4 times, with a new random value each time, in a random order. Then I read every key and compared with its newest value, over 50 random trials:

{{FIG:p4_overwrite|Error of the newest value read back after 32 keys were each written four times. Adding mixes all four values; correcting keeps mostly the newest.}}

| Rule | Adding | Delta rule | Delta rule with a gate of 0.98 (fade first, then correct) |
|---|---|---|---|
| Error of the newest value | 2.33 | 0.61 | 0.57 |

Adding returns the newest value plus the three old ones, and also a part of the other keys, so its error is more than twice the value. The delta rule replaces most of the old value. It is still not exact, because the 32 keys overlap in 64 numbers, as in the capacity test. A weak forget gate helps a little more.

## Forget gates: clearing out old memories

The delta rule changes what is stored under one key. But when a text moves to a new topic, a lot should go at once. For that there is a **forget gate**: one number $$\alpha_t$$ between 0 and 1 that multiplies the whole memory at every step.

<!--EQ: A forget gate | The whole memory is multiplied by a number between 0 and 1 before each write, so old facts fade.-->
$$
S_t = \alpha_t\, S_{t-1} + v_t k_t^\top, \qquad o_t = S_t\, q_t
$$

The first part writes, and the second part reads with the query $$q_t$$. This is how the Gated DeltaNet paper writes **Mamba-2** (2024), which [state-space models](attention-state-space-models.md) derives in full. With $$\alpha_t = 1$$ everything stays. With $$\alpha_t = 0$$ all old facts are gone, and only the new one is left.

If the gate has the same value for $$n$$ steps, a fact keeps this part of its strength:

$$
\text{what is left} = \alpha^{n}
$$

With $$\alpha = 0.9$$, a fact has 0.9¹⁰ = 0.35 left after 10 tokens, and almost nothing after 50. With $$\alpha = 0.999$$ it still has 0.61 after 500 tokens.

{{SK:a4_forget|In short: the gate multiplies the whole memory at every token. With 0.9, a fact keeps 0.35 of its strength after 10 tokens.}}

{{FIG:p4_fade|How much of a stored fact is left after more tokens, for three values of the gate. A small change of the gate makes a large difference.}}

The gate is computed **from the token itself**. So a model can keep it near 1 inside a paragraph and drop it when the topic changes.

## Every rule as "learning while reading"

There is one view that joins all these memories. After each token, ask how wrong the memory is for the key that just came:

$$
\mathcal{L}_t(S) = \tfrac{1}{2}\,\big\lVert S\,k_t - v_t \big\rVert^2
$$

$$S k_t$$ is what the memory says, and $$v_t$$ is what it should say. The double bars mean the length of a vector, so this is half of the squared error. Its slope with respect to $$S$$ is $$(S k_t - v_t)\,k_t^\top$$: entry $$(a, b)$$ is the error in output $$a$$ times number $$b$$ of the key, an outer product. Now take one step downhill with the step size $$\beta_t$$:

<!--EQ: The delta rule as a gradient step | One step of gradient descent on the squared error of the memory for the new key gives the delta rule.-->
$$
S_t = S_{t-1} - \beta_t\, (S_{t-1} k_t - v_t)\,k_t^\top
$$

That is the delta rule, with the values on the left again. In the example with the old value 1 and the new value 5, the slope is 1 − 5 = −4. A step of size 1 goes from 1 to 1 + 4 = 5. **Gradient descent** in this form also trains whole networks. So the memory is *learning while it reads*, one step per token.

Only the memory $$S$$ learns in this way. The trained weights that make the keys, the values and the gates stay fixed. A new chat starts with an empty memory.

The same idea can be written as a small search. The new memory should stay close to the old one and also fit the new fact. For plain adding:

$$
\begin{aligned}
S_t = \arg\min_S \; & \lVert S - S_{t-1} \rVert_F^2 \\
& - 2\,\langle S\,k_t,\; v_t \rangle
\end{aligned}
$$

$$\arg\min_S$$ means "the $$S$$ that makes this smallest". $$\lVert \cdot \rVert_F^2$$ is the sum of all squared entries, so the first term measures how much the memory changed. $$\langle a, b \rangle$$ is the dot product, and it rewards an answer that points towards $$v_t$$.

At the smallest point the slope is zero: $$2(S - S_{t-1}) - 2\,v_t k_t^\top = 0$$. So $$S = S_{t-1} + v_t k_t^\top$$, which is plain adding.

For the delta rule, only the target changes. Instead of a step towards the new value $$v_t$$, reward a step towards the scaled gap $$u_t$$:

$$
u_t = \beta_t\, (v_t - S_{t-1} k_t)
$$

$$
\begin{aligned}
S_t = \arg\min_S \; & \lVert S - S_{t-1} \rVert_F^2 \\
& - 2\,\langle S\,k_t,\; u_t \rangle
\end{aligned}
$$

The same step gives $$S = S_{t-1} + u_t\, k_t^\top$$, which is the delta rule. By hand, with the old 1, the new 5, $$k = 1$$ and $$\beta = 1$$: $$u = 4$$, the objective is $$(S - 1)^2 - 8S$$, and it is smallest at $$S = 5$$. The only difference between the two designs is which change the memory is asked to make.

<details>
<summary>The whole family in one table, from the Gated DeltaNet paper</summary>

> [!PAPER] Gated Delta Networks · Section 3.1 · page 5, Table 1
> [![Table 1 of the Gated DeltaNet paper: the online learning objective and the resulting online update for linear attention, Mamba2, Longhorn, DeltaNet and Gated DeltaNet](/img/attention/papers/gdn-table1.png)](/img/attention/papers/gdn-table1.png)
>
> **What it says:** Linear attention (LA) and Mamba2 just add $$v_t k_t^\top$$ (Mamba2 first multiplies the old memory by $$\alpha_t$$). DeltaNet and Gated DeltaNet subtract the part of the old memory along $$k_t$$ first, the $$(I - \beta_t k_t k_t^\top)$$ factor. Gated DeltaNet is the only row with both $$\alpha_t$$ and $$\beta_t$$.
>
> **What it means:**
>
> Read down the column "Online Update", and you have this view in five lines. One sign is off in the printed Longhorn row: its objective *adds* $$\beta_t \lVert S_t k_t - v_t \rVert^2$$, as in the Longhorn paper. [State-space models](attention-state-space-models.md) extends it to RWKV-7, TTT and Titans.

<figure class="fig paper"><img src="/img/attention/paper-eq-delta-gradient.png" width="411" alt="Equation from the Kimi Linear paper: S t equals S t minus 1 minus beta t times the gradient of L t, which equals I minus beta t k t k t transposed, times S t minus 1, plus beta t k t v t transposed" loading="lazy" /><figcaption>The delta rule as one step of gradient descent, as printed in the Kimi Linear paper (Section 2). Its memory is the other way round, keys by values.</figcaption></figure>

</details>

## Summary

- A fixed memory **gets confused**. With $$n$$ random facts and keys of length $$d$$, the error is about $$\sqrt{(n-1)/d}$$: 0.48 for 16 facts in 64 numbers, measured 0.49.
- Adding cannot replace a fact: x = 1, then x = 5, reads 6.
- The **delta rule** writes only the gap between old and new: $$S_t = S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^\top$$. Overlapping keys still disturb each other (A moved from 10 to 9.4).
- With 32 keys written four times each, the error of the newest value fell from 2.33 with adding to 0.61 with the delta rule.
- A **forget gate** multiplies the memory by $$\alpha_t$$, so a fact keeps $$\alpha^n$$ after $$n$$ tokens if the gate stays the same.
- The delta rule is one step of **gradient descent** on $$\tfrac{1}{2}\lVert S k_t - v_t \rVert^2$$: the memory learns while it reads.

<details>
<summary>Run it yourself</summary>

- [`code/attention/part4_linear.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part4_linear.py): the capacity test, the overwrite of x and the fading gate.
- [`code/attention/part4_parallel.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part4_parallel.py): the test with facts that change four times (its fourth part).

</details>

**Next:** the gate and the delta rule each fix one problem. [Gated DeltaNet and KDA](attention-gated-deltanet-and-kda.md) joins them in one layer, as Qwen3-Next and Kimi Linear do.

## References

1. I. Schlag, K. Irie, J. Schmidhuber. [*Linear Transformers Are Secretly Fast Weight Programmers*](https://arxiv.org/abs/2102.11174). ICML 2021.
2. B. Widrow, M. E. Hoff. *Adaptive Switching Circuits*. IRE WESCON Convention Record, 1960.
3. S. Arora et al. [*Zoology: Measuring and Improving Recall in Efficient Language Models*](https://arxiv.org/abs/2312.04927). 2023.
4. S. Yang, J. Kautz, A. Hatamizadeh. [*Gated Delta Networks: Improving Mamba2 with Delta Rule*](https://arxiv.org/abs/2412.06464). ICLR 2025.
5. T. Dao, A. Gu. [*Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*](https://arxiv.org/abs/2405.21060) (Mamba-2). ICML 2024.
6. Kimi Team. [*Kimi Linear: An Expressive, Efficient Attention Architecture*](https://arxiv.org/abs/2510.26692). 2025.
7. B. Liu et al. [*Longhorn: State Space Models are Amortized Online Learners*](https://arxiv.org/abs/2407.14207). 2024.

<!--PAGE
slug: attention-gated-deltanet-and-kda
title: "Gated DeltaNet and Kimi Delta Attention"
description: "The layer inside Qwen3-Next and Kimi Linear: correct and forget in one step, trained on a whole text at once, checked against the official code."
-->

In 36 of the 48 layers of Qwen3-Next, one rule does all the work. It forgets a little, looks at what the memory says, and corrects it. My 14-line version of that rule matches the model's own code to $$3.0 \times 10^{-8}$$.

This page joins the two repairs of [the delta rule and forget gates](attention-the-delta-rule.md).

> [!TIP] The whole idea in one minute
> **Gated DeltaNet** multiplies the memory by a gate $$\alpha_t$$, then writes a part $$\beta_t$$ of the gap to the new value. Both numbers come from the token.
>
> It trains fast because the whole text can be solved at once: each corrected value depends only on the ones before it, which is one triangle of equations. **KDA**, in Kimi Linear, gives every channel of the key its own gate.

## Gated DeltaNet: correct AND forget

A gate is good at forgetting *everything a little*. The delta rule is good at changing *what one key says*. **Gated DeltaNet** (Yang, Kautz and Hatamizadeh, ICLR 2025) uses both:

<!--EQ: The gated delta rule | Fade the memory by alpha, then correct the value for the key by a part beta of the gap, then read with the query.-->
$$
\begin{aligned}
S_t &= \alpha_t\, S_{t-1}\big(I - \beta_t\, k_t k_t^\top\big) + \beta_t\, v_t k_t^\top \\
o_t &= S_t\, q_t
\end{aligned}
$$

All symbols are the same as in [the delta rule](attention-the-delta-rule.md#the-delta-rule-write-by-correcting). With $$\alpha_t = 1$$ it is the delta rule. With $$\beta_t = 0$$ it only forgets.

By hand, with a key of length 1: the memory holds 4 at that key. The new value there is 10, and both gates are 0.5. First forget: 4 becomes 2. The gap to the new value is 10 − 2 = 8. Write half of it: 2 + 4 = **6**. The formula says the same: 0.5 × 4 × (1 − 0.5) + 0.5 × 10 = 1 + 5 = 6.

{{SK:a4_gdn|In short: one step of Gated DeltaNet has four moves. The numbers are the example from the text.}}

{{SCENE:attn_rules|A list keeps every line of a small story. A memory has only three pillars, one for each name. The thin white bars mark the right answers. Try the three rules: adding piles up, correcting replaces, and forgetting clears the old topic.}}

> [!PAPER] Gated Delta Networks · Section 3.1 · page 4, Equation (10)
> [![Equation 10 of the Gated DeltaNet paper, the gated delta rule, with the sentence saying alpha controls state decay](/img/attention/papers/gdn-rule.png)](/img/attention/papers/gdn-rule.png)
>
> **What it says:** $$S_t = S_{t-1}\big(\alpha_t(I - \beta_t k_t k_t^\top)\big) + \beta_t v_t k_t^\top$$, where "the data-dependent gating term $$\alpha_t \in (0, 1)$$ controls state decay".
>
> **What it means:**
>
> This is the equation from above, with the gate inside the brackets. It runs in 36 of the 48 layers of Qwen3-Next.

### Where α and β come from

Small learned layers compute both from the token. In the code of Qwen3-Next:

<!--EQ: The two gates of Gated DeltaNet | The writing strength is a sigmoid, and the forget gate is exp of a negative number, so both lie between 0 and 1.-->
$$
\begin{aligned}
\beta_t &= \sigma(b_t) \\
\alpha_t &= \exp\!\big(-e^{A}\, \operatorname{softplus}(a_t + c)\big)
\end{aligned}
$$

- $$a_t$$ and $$b_t$$ are computed from the token by a learned matrix. $$A$$ and $$c$$ are learned numbers, one for each head.
- $$\sigma(x) = 1/(1 + e^{-x})$$, the **sigmoid**, turns any number into one between 0 and 1.
- $$\operatorname{softplus}(x) = \ln(1 + e^x)$$ is always positive. So the number in the brackets is always negative, and $$\alpha_t$$ lies between 0 and 1.

For example, with $$e^A = 1$$: if $$a_t + c$$ is −4, softplus gives 0.018 and the gate is $$e^{-0.018}$$ = 0.98. If it is 3, softplus gives 3.05 and the gate is 0.05. The memory is then almost cleared.

A real layer adds a few parts around this core. Queries and keys are scaled to length 1. A short convolution mixes each token with the 3 before it. The output passes through a norm and one more gate.

### Proof: my version matches Qwen3-Next's own code

```python
def gated_delta_rule(q, k, v, alpha, beta):
    """S_t = alpha_t * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T ;  o_t = S_t q_t.
    q, k: (H, T, d_k) L2-normalised; v: (H, T, d_v); alpha, beta: (H, T) in (0, 1)."""
    H, T, dk = k.shape
    S = q.new_zeros(H, v.shape[-1], dk)
    out = []
    for t in range(T):
        kt, vt = k[:, t], v[:, t]
        S = alpha[:, t, None, None] * S                      # 1. forget a little (gate)
        gap = vt - (S * kt[:, None, :]).sum(-1)              # 2. how wrong is the memory for this key?
        write = beta[:, t, None] * gap
        S = S + write[:, :, None] * kt[:, None, :]           # 3. correct (delta)
        out.append((S * q[:, t, None, :]).sum(-1))           # 4. read
    return torch.stack(out, 1)
```

The `transformers` library has two versions of this rule for Qwen3-Next. One goes step by step, and one works on blocks of 64 tokens. On random inputs with 4 heads and 256 tokens, my outputs differ from them by about $$3.0 \times 10^{-8}$$ and $$2.3 \times 10^{-7}$$. That is the rounding of 32-bit numbers. So the equation above really is what runs inside that model.

There is one small difference. Qwen3-Next divides the query by $$\sqrt{d_k}$$ before it reads, and in my test I did the same. That only changes the size of the output.

<details>
<summary>Three more passages from the Gated DeltaNet paper</summary>

> [!PAPER] Yang, Kautz, Hatamizadeh (2025), Gated Delta Networks · Section 1 · page 2
> [![The Gated DeltaNet introduction proposing the gated delta rule, which can clear memory by setting alpha to zero or switch to the pure delta rule by setting alpha to one](/img/attention/papers/gdn-intro.png)](/img/attention/papers/gdn-intro.png)
>
> **What it says:** The gated delta rule "can promptly clear memory by setting $$\alpha_t \to 0$$, while selectively updating specific content without affecting other information by setting $$\alpha_t \to 1$$ (effectively switching to the pure delta rule)". The abstract sums it up: "gating enables rapid memory erasure while the delta rule facilitates targeted updates."
>
> **What it means:**
>
> One rule with two behaviours, chosen token by token. In the experiments of the paper it beat both of its parents, Mamba-2 and DeltaNet.

> [!PAPER] Gated Delta Networks · Section 3.4 · page 7, Figure 1
> [![Figure 1 of the Gated DeltaNet paper: hybrid layer stacks H1 and H2 with sliding window attention and Mamba2, and the block design with linear projections, short convolutions, L2 norm, the gated delta rule, a norm and an output gate](/img/attention/papers/gdn-figure1.png)](/img/attention/papers/gdn-figure1.png)
>
> **What it says:** Queries and keys go through a linear projection, a short convolution ("Conv"), SiLU and L2 normalisation; values through a projection, convolution and SiLU; $$\alpha$$ and $$\beta$$ through their own small projections. The memory update is the "Gated Delta Rule" box, followed by a norm and an output gate ($$\otimes$$).
>
> **What it means:**
>
> On the right is the block that Qwen3-Next uses. On the left, the authors already mix it with attention layers. So hybrids were part of the plan from the start.

<figure class="fig paper"><img src="/img/attention/paper-eq-mamba2.png" width="254" alt="Equation from the Gated DeltaNet paper: S t equals alpha t times S t minus 1 plus v t k t transposed, and o t equals S t q t" loading="lazy" /><figcaption>Mamba-2 as linear attention with a forget gate, as printed in the Gated DeltaNet paper (Section 2).</figcaption></figure>

</details>

## Training on a whole text at once

The loop above goes token by token. That is right for writing, but slow for training, where the whole text is known. Plain linear attention has no such problem: its memory is a sum, so every token can be done at once. The delta rule reads the memory before it writes. Does that force a loop?

Yang et al. (2024) showed that it does not. Call $$u_t$$ the part that token $$t$$ really writes. Without the gate, the memory is a plain sum of these parts:

<!--EQ: The delta rule as a sum | The memory after t tokens is a sum of corrected values times keys, and each corrected value depends only on earlier ones.-->
$$
\begin{aligned}
S_t &= \sum_{i \le t} u_i\, k_i^\top \\
u_t &= \beta_t \Big(v_t - \sum_{i < t} (k_i \cdot k_t)\, u_i\Big)
\end{aligned}
$$

$$u_t$$ is the scaled gap of the delta rule: the new value minus what the memory says for $$k_t$$. That reading, $$S_{t-1} k_t$$, is the sum of the earlier $$u_i$$, each times $$k_i \cdot k_t$$. So $$u_1$$ needs nothing, $$u_2$$ needs $$u_1$$, and $$u_3$$ needs $$u_1$$ and $$u_2$$. It is a **triangle** of equations. A GPU solves it with a few large matrix operations, not one small step per token.

By hand, with three tokens and $$\beta = 1$$: A = 10 with the key (1, 0), then B = 5 with the key (0.6, 0.8), then A again, now 7.

- $$u_1 = 10$$.
- $$u_2 = 5 - 0.6 \times 10 = -1$$, because $$k_A \cdot k_B = 0.6$$.
- $$u_3 = 7 - 1 \times 10 - 0.6 \times (-1) = -2.4$$.

The memory is $$10 \cdot (1, 0) - 1 \cdot (0.6, 0.8) - 2.4 \cdot (1, 0) = (7, -0.8)$$. Asking for A gives **7**, the newest value. Asking for B gives 0.6 × 7 − 0.8 × 0.8 = **3.56**, not 5: the second write of A moved B, because their keys overlap.

{{SK:a4_parallel|In short: each corrected value needs only the ones above it. The three rows are one triangle, solved at once.}}

With the gate, each earlier $$u_i$$ is also faded by all the gates between $$i$$ and $$t$$: $$u_t = \beta_t \big(v_t - \sum_{i<t} \alpha_{i+1} \cdots \alpha_t\, (k_i \cdot k_t)\, u_i\big)$$. With every gate at 0.5, the example gives $$u = (10, 2, 3.9)$$. The triangle stays a triangle. The outputs then are plain linear attention with the values $$u_i$$: $$o_t = \sum_{i \le t} \alpha_{i+1} \cdots \alpha_t\, (k_i \cdot q_t)\, u_i$$.

Without the gate, and with an empty memory at the start, the paper prints the same memory as a product of matrices:

$$
S_t = \sum_{i \le t} \beta_i\, v_i k_i^\top \prod_{j = i+1}^{t} \big(I - \beta_j k_j k_j^\top\big)
$$

Each factor $$I - \beta k k^\top$$ is a **generalized Householder** matrix: it shrinks one direction and leaves the others. A product of such matrices can be stored in a short form, $$I - \sum_i w_i k_i^\top$$, where $$w_t = \beta_t \big(k_t - \sum_{i<t} (k_i \cdot k_t)\, w_i\big)$$ is the same kind of triangle, on the keys. Here $$w = (1, 0), (0, 0.8), (0, -0.48)$$. For the three keys above it gives the matrix with rows (0, 0) and (0, 0.36), exactly the product of the three factors. So no memory has to be stored for each token during training.

> [!PAPER] Yang et al. (2024), Parallelizing Linear Transformers with the Delta Rule over Sequence Length · Section 1 · page 2
> [![The introduction of the parallel DeltaNet paper, with the phrases parallelizes the forward and backward passes across sequence length, and RNN whose recurrence is given by a generalized Householder transformation, highlighted](/img/attention/papers/p4-deltanet-householder.png)](/img/attention/papers/p4-deltanet-householder.png)
>
> **What it says:** The algorithm "parallelizes the forward/backward passes across sequence length". They "reparameterize the DeltaNet as a matrix-valued RNN whose recurrence is given by a generalized Householder transformation", and the compact WY representation avoids storing the state at every step.
>
> **What it means:**
>
> "WY representation" is the short form $$I - \sum_i w_i k_i^\top$$ from above. Real kernels cut the text into chunks of 64 tokens. They solve the triangle inside each chunk and pass the memory from chunk to chunk, as the 64-token version in `transformers` does.

I checked both claims with [`part4_parallel.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part4_parallel.py). It prints $$u = (10, -1, -2.4)$$ and $$S = (7, -0.8)$$ for the example. On 4 heads and 256 random tokens, the loop and one triangular solve differ by about $$7.5 \times 10^{-15}$$ in 64-bit numbers.

Then I timed a forward and backward pass, as in training: batch 32, 4 heads, keys and values of 64, 32-bit numbers on the Apple M5 Pro GPU. Each number is the best of three runs, on a machine that other jobs shared:

{{FIG:p4_parallel|Forward and backward pass of the gated delta rule. The loop over tokens against one triangular solve for the whole text.}}

| Tokens | 64 | 128 | 256 | 512 |
|---|---|---|---|---|
| Loop over tokens | 101 ms | 197 ms | 546 ms | 1,689 ms |
| One triangular solve | 26 ms | 44 ms | 93 ms | 293 ms |
| Faster by | 4× | 5× | 6× | 6× |

The solve builds a grid of $$T \times T$$ numbers, so for long texts it needs chunks, as above. An earlier run gave 1,076 and 211 ms at 512 tokens: the times move with the load of the machine, the ratio much less.

## Kimi Delta Attention: a forget rate for every channel

In Gated DeltaNet, the gate is **one number per head**. The whole memory of a head fades at the same speed. Kimi Delta Attention (**KDA**, Moonshot AI, 2025) gives every channel of the key its own speed:

<!--EQ: Kimi Delta Attention | The same correction as Gated DeltaNet, but the forget gate is a vector, one speed for every channel of the key.-->
$$
\begin{aligned}
\tilde{S}_t &= S_{t-1}\, \operatorname{Diag}(\alpha_t) \\
S_t &= \tilde{S}_t + \beta_t\, \big(v_t - \tilde{S}_t\, k_t\big)\, k_t^\top \\
o_t &= S_t\, q_t
\end{aligned}
$$

First forget, then correct, then read. $$\tilde{S}_t$$ is the memory after forgetting. The new thing is that $$\alpha_t$$ is now a vector, with one number for each number of the key. It comes from the token through two small learned matrices, one down to a few numbers and one back up. $$\operatorname{Diag}(\alpha_t)$$ is a matrix with these numbers on the diagonal and zeros elsewhere. It scales every **column** of the memory on its own:

$$
\big(S_{t-1}\, \operatorname{Diag}(\alpha_t)\big)_{ij} = (S_{t-1})_{ij} \cdot \alpha_{t,j}
$$

Here $$j$$ is the key channel and $$i$$ the value channel. By hand, with one value channel: two columns hold 10 and 10, and the gates are 0.9 and 0.1. After forgetting they hold 9 and 1. With one gate of 0.5 for the head, both would hold 5.

{{SK:a4_kda|In short: one gate per head fades both columns to 5. One gate per channel keeps 9 in one and 1 in the other.}}

Then comes the correction, as before. Say that the key is (1, 0), the new value is 5 and $$\beta$$ is 0.5. The first column says 9, so the gap is −4, and it becomes 9 − 2 = 7. The second column stays 1. A query (1, 0) now reads 7.

(The paper prints the same rule with the memory turned the other way, one *row* for each key channel. You can see it below.)

So one part of a head can hold **long-lived** facts while another part is a scratch pad.

> [!QUOTE] Kimi Linear paper
> "While GDN, similar to Mamba2, employs a coarse head-wise forget gate, KDA introduces a channel-wise variant in which each feature dimension maintains an independent forgetting rate"
>
> Source: [Kimi Team, 2025](https://arxiv.org/abs/2510.26692)

Kimi K3 (2026) keeps KDA in 69 of its 93 layers and adds a floor to the gate. Its config sets `gate_lower_bound` to −5: the log of each channel's gate stays above −5. So the fade alone keeps at least $$e^{-5}$$, about 0.7%, of a channel at each step. The correction after it can remove more. [What models use now](attention-what-models-use-now.md) lists the other layers.

<details>
<summary>The printed equation and the whole model in one figure</summary>

<figure class="fig paper"><img src="/img/attention/paper-eq-kda.png" width="692" alt="Equation 1 from the Kimi Linear paper: S t equals I minus beta t k t k t transposed, times Diag of alpha t, times S t minus 1, plus beta t k t v t transposed; o t equals S t transposed q t" loading="lazy" /><figcaption>Equation (1) of the Kimi Linear paper.</figcaption></figure>

> [!PAPER] Kimi Linear · Section 4 · page 6, Figure 3
> [![Figure 3 of the Kimi Linear paper: the model stack with N KDA layers and one MLA layer, each followed by a mixture-of-experts layer, and the inside of a KDA block](/img/attention/papers/kimi-figure3.png)](/img/attention/papers/kimi-figure3.png)
>
> **What it says:** The KDA block looks very much like Gated DeltaNet's: projections, short convolutions, L2 norm, the "Kimi Delta Attention" memory, a norm and a sigmoid output gate. The differences are inside the memory update (the per-channel $$\alpha$$) and in small details of the projections.
>
> **What it means:**
>
> Compare it with the block of Gated DeltaNet. The paper says it openly: KDA extends Gated DeltaNet. The new part is inside the memory: the gate for each channel.

</details>

## Summary

- **Gated DeltaNet** fades and corrects in one step: $$S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$$. With 4 in the memory, a new value of 10 and both gates at 0.5, it gives 6.
- $$\beta_t = \sigma(b_t)$$ and $$\alpha_t = \exp(-e^A \operatorname{softplus}(a_t + c))$$ come from the token.
- My loop matches the code of Qwen3-Next to $$3.0 \times 10^{-8}$$ and $$2.3 \times 10^{-7}$$.
- For training, the corrected values $$u_t$$ form a **triangle** of equations. One triangular solve was 4 to 6 times faster than the loop on this Mac.
- **KDA** gives every key channel its own gate, so 10 and 10 can fade to 9 and 1.

<details>
<summary>Run it yourself</summary>

- [`code/attention/part4_linear.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part4_linear.py): the gated delta rule and the check against the code of Qwen3-Next.
- [`code/attention/part4_parallel.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part4_parallel.py): the three-token example, the check of one triangular solve against the loop, and the timing. It runs in about half a minute.

</details>

**Next:** even with both repairs, a small matrix loses exact details. [Hybrid models](attention-hybrid-models.md) keep a few layers of normal attention, and count what that costs.

## References

1. S. Yang, J. Kautz, A. Hatamizadeh. [*Gated Delta Networks: Improving Mamba2 with Delta Rule*](https://arxiv.org/abs/2412.06464). ICLR 2025.
2. S. Yang, B. Wang, Y. Zhang, Y. Shen, Y. Kim. [*Parallelizing Linear Transformers with the Delta Rule over Sequence Length*](https://arxiv.org/abs/2406.06484). NeurIPS 2024.
3. Kimi Team. [*Kimi Linear: An Expressive, Efficient Attention Architecture*](https://arxiv.org/abs/2510.26692). 2025.
4. Kimi Team. [*Kimi K3: Open Frontier Intelligence*](https://arxiv.org/abs/2607.24653). 2026. Config: [Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3).
5. Qwen3-Next code: Hugging Face `transformers`, `models/qwen3_next/modeling_qwen3_next.py`. Config: [Qwen3-Next-80B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct).

<!--PAGE
slug: attention-hybrid-models
title: "Hybrid Models: a Few Full Layers Keep Recall Sharp"
description: "Three cheap layers, then one full one: how much memory and time it saves, from Jamba to Kimi Linear, and why MiniMax went back to full attention."
-->

At 256K tokens and 16-bit numbers, the cache of Llama 2 7B would take 128 GB (it was trained for 4,096). Jamba, a model of 52 billion weights, needs **4 GB**, because only one layer in eight keeps a list. The other seven carry a memory that never grows.

This page mixes the memories of [Gated DeltaNet and KDA](attention-gated-deltanet-and-kda.md) with the attention of [grouped-query attention](attention-gqa.md) and [MLA](attention-mla.md).

> [!TIP] The whole idea in one minute
> A small matrix cannot hold every detail of a long text, and a list can. So the hybrids keep mostly layers with a fixed memory, and about one layer in four or eight of normal attention.
>
> The memory per token then falls by about 75%, and at 262,144 tokens the core of a step is 3.7 times faster. But the saving is not free. MiniMax built two large linear hybrids, then went back to full attention in M2, because hard reasoning over many steps suffered in their tests, and they could not trust their tests to show it.

## Hybrid models: a few attention layers keep recall sharp

Even with both repairs, a small matrix cannot hold every detail of a long text. A list can. So the models of today use **both**: mostly layers with a fixed memory, and a few layers of normal attention.

{{SK:a4_hybrid|In short: three layers with a fixed memory, then one layer with a list. The memories take almost no space, and the few lists keep every token apart.}}

| Model | Layers with a fixed memory | Layers with attention |
|---|---|---|
| **Qwen3-Next-80B** | 36 × Gated DeltaNet | 12 × gated attention |
| **Kimi Linear 48B** | 20 × Kimi Delta Attention | 7 × MLA ([MLA](attention-mla.md)) |
| **Nemotron-H-8B** | 24 × Mamba-2 | 4 × attention, and 24 layers without either |
| **Jamba** | 28 × Mamba | 4 × attention (one in eight) |
| **MiniMax-01** | 70 × lightning attention | 10 × softmax attention (one in eight) |

{{FIG:p4_hybrids|The layer patterns from the published settings. Count the orange attention layers. Qwen3-Next has one in every four, Kimi Linear about the same, and Nemotron-H only four in 52.}}

> [!PAPER] Kimi Linear · Section 4 · page 6
> [![The Kimi Linear paragraphs on the hybrid architecture, with the 3 to 1 KDA to MLA ratio and the use of no position encoding in the MLA layers highlighted](/img/attention/papers/kimi-nope.png)](/img/attention/papers/kimi-nope.png)
>
> **What it says:** "Long-context retrieval remains the primary bottleneck for pure linear attention", so they add a few full attention (MLA) layers; "a uniform 3:1 ratio, i.e., repeating 3 KDA layers to 1 full MLA layer, provided the best quality–throughput trade-off". And: "we apply NoPE to all full attention (MLA) layers", leaving all position information to the KDA layers.
>
> **What it means:**
>
> The first sentence is the problem of the full memory, as a design rule.
>
> NoPE means "no position encoding". The attention layers of Kimi Linear do not use RoPE at all. The memory layers read the tokens in order, so they already know what came first. [Position before RoPE](attention-position-before-rope.md) has the background.

### How much memory does the hybrid save?

<!--EQ: The memory of a hybrid | The attention layers grow with the number of tokens; the memory layers add a fixed amount.-->
$$
\begin{aligned}
\text{memory} = {} & \underbrace{L_{\text{attn}} \times 2 \times H_{kv} \times d_h}_{\text{attention}} \\
& \times \underbrace{n \times b_{\text{list}}}_{\text{grows}} \\
& + \underbrace{L_{\text{mem}} \times H \times d_k \times d_v}_{\text{memory layers}} \\
& \times \underbrace{b_{\text{mem}}}_{\text{fixed}}
\end{aligned}
$$

$$L_{\text{attn}}$$ and $$L_{\text{mem}}$$ count the two kinds of layers. $$n$$ is the number of tokens. $$b_{\text{list}}$$ and $$b_{\text{mem}}$$ are the bytes per number in the list and in the memory. An attention layer has $$H_{kv}$$ key/value heads of size $$d_h$$. A memory layer has $$H$$ heads, each with a matrix of $$d_v \times d_k$$ numbers.

For Qwen3-Next at 262,144 tokens, with 2 bytes per number:

- **Attention:** 12 layers × 2 × 2 heads × 256 × 262,144 × 2 bytes = **6 GiB**. With 48 such layers it would be 24 GiB.
- **Memory:** 36 layers × 32 heads × 128 × 128 × 2 bytes = **36 MiB**. (There are 16 key heads; each serves two of the 32 value heads, and each value head has its own memory.)

This counts the memories only, in 16-bit numbers. The `transformers` library keeps them in 32 bits, which makes 72 MiB. A small buffer for the short convolutions comes on top. None of that grows with the text.

<!--EQ: The break-even length | The number of tokens at which one attention layer stores as much as one memory layer.-->
$$
n^{*} = \frac{H \times d_k \times d_v \times b_{\text{mem}}}{2 \times H_{kv} \times d_h \times b_{\text{list}}}
$$

When does the table become the smaller one? One attention layer adds 2 × 2 × 256 × 2 = 2,048 bytes per token. One memory layer takes 1 MiB in 16-bit numbers. So they are equal at $$n^{*}$$ = 1,048,576 ÷ 2,048 = **512 tokens**, and after that the list is larger. With a 32-bit memory it is 1,024 tokens.

{{SCENE:attn_mixed|One block of Qwen3-Next, built from bricks of 1 MiB. The three memory layers are one brick each and stay so. The list of the attention layer is smaller at first, equal at 512 tokens, and 512 bricks at the end. The second mode gives all four layers a list.}}

Drawn as two lines, the list climbs and the memory stays flat:

{{SK:a4_breakeven|In short: the list of one attention layer grows by 2,048 bytes per token, and one memory layer stays at 1 MiB. They meet at 512 tokens.}}

For the whole model, the gap at the end is about 18 GiB:

{{FIG:p4_memory|Memory for one chat in Qwen3-Next-80B. Orange: if all 48 layers were attention. Blue: the real hybrid, with 2 bytes per number.}}

Kimi Linear uses MLA in its attention layers. With compressed notes, each of them stores (512 + 64) × 2 = 1,152 bytes per token. (That formula is from [MLA](attention-mla.md), and the serving program must support it. The model's own Python code stores full keys and values, 20,480 bytes.)

With 7 such layers that is 8,064 bytes, and with 27 it would be 31,104. So each new token costs **74%** less. The memories add a fixed 20 MiB, which matters only for short texts. The paper says "up to 75%".

<details>
<summary>Nemotron-H, with only four attention layers</summary>

> [!PAPER] NVIDIA (2025), Nemotron-H · Section 2 · page 3, Figure 2
> [![Figure 2 of the Nemotron-H paper: the layer layout of the 8B and 56B models, mostly Mamba-2 and feed-forward layers with a few attention layers spread evenly](/img/attention/papers/nemo-figure2.png)](/img/attention/papers/nemo-figure2.png)
>
> **What it says:** "Roughly 8% of the total layers in the model are self-attention layers; these layers are evenly dispersed throughout the model. The rest of the model is made up of alternating Mamba-2 and FFN layers." The abstract adds that the Mamba layers "perform constant computation and require constant memory per generated token".
>
> **What it means:**
>
> Only 4 of the 52 layers in the 8B model are attention. "x4" and "x10" mean that the middle group is repeated.

</details>

**That is the main idea.** Pack the past into a small matrix, write by correcting, forget on purpose, and keep a few lists for exact lookups. The next sections measure the speed, look at the first large hybrids, and end with a limit.

## What it brings: speed

A memory layer does one update of the same size for every token. An attention layer reads its whole list. I timed the core of one step on an Apple M5 Pro GPU, with the real shapes of Qwen3-Next. For attention that is scores, softmax and mix. For Gated DeltaNet it is forget, correct and read. The matrices, gates and convolutions around the core are left out. Attention ran in 16-bit numbers with PyTorch's attention function, the memory in 32-bit numbers with plain tensor operations:

{{FIG:p4_decode|Time for the core of one step. Attention grows with the length. The step of Gated DeltaNet stays at 0.18 ms.}}

| Tokens so far | Attention | Gated DeltaNet |
|---|---|---|
| 4,096 | **0.097 ms** | 0.180 ms |
| 16,384 | 0.284 ms | **0.181 ms** |
| 65,536 | 1.238 ms | **0.180 ms** |
| 262,144 | 5.831 ms | **0.180 ms** |

For a short chat, attention is **faster**. A memory of 32 × 128 × 128 numbers is not tiny, and my code runs in several small steps. Somewhere between 4,096 and 16,384 tokens the memory starts to win. At 262,144 tokens its core is 32 times faster.

A whole model gains less. Count only these cores, for 48 layers at that length. With attention everywhere they take 48 × 5.831 = 280 ms. In the hybrid they take 12 × 5.831 + 36 × 0.180 = 76 ms, so it is 3.7 times faster. The 12 attention layers now take most of the time. The parts around the cores are not counted, and they differ between the two kinds of layer.

The makers of the models report the same shape:

> [!PAPER] Kimi Linear · Abstract and Section 5 · page 1, Figure 1
> [![Figure 1 of the Kimi Linear paper: performance against decoding acceleration for Kimi Linear, GDN-H and MLA, and time per output token against decoding length up to 1 million tokens](/img/attention/papers/kimi-figure1.png)](/img/attention/papers/kimi-figure1.png)
>
> **What it says:** (a) On long-context tests (RULER at 128K) Kimi Linear scores highest (84.3) while decoding about 4 times faster than MLA. (b) Time per output token: at 1 million tokens, Kimi Linear takes 1.84 ms against 11.48 ms for MLA, "6.3× faster". That number is a theoretical one with larger batches. For one request (Figure 7b) the paper measures 2.3×.
>
> **What it means:**
>
> All three models were trained in the same way on 1.4 trillion tokens. GDN-H is a hybrid with Gated DeltaNet, and MLA is full attention.
>
> The 6.3 is the best case. In the discussion (Section 6) the paper calls it a theoretical speedup, which counts on larger batches that the saved memory makes possible.
>
> That it is faster was expected. The surprise is the quality: the abstract says that it "outperforms full attention under fair comparisons".

<details>
<summary>Two more measurements: Kimi Linear in words, and Nemotron-H</summary>

> [!PAPER] Kimi Linear · Section 5 · page 13
> [![The Kimi Linear efficiency paragraph: comparable to MLA at short lengths, 2.3 and 2.9 times faster at 512k and 1M for prefilling, and 6 times faster decoding at 1M context](/img/attention/papers/kimi-6x.png)](/img/attention/papers/kimi-6x.png)
>
> **What it says:** At short lengths (4K to 16K) Kimi Linear is about as fast as MLA. It pulls ahead from 128K: 2.3× faster at 512K and 2.9× at 1M tokens for processing the prompt, and "for decoding at 1M context length, Kimi Linear is 6× faster than full attention".
>
> **What it means:**
>
> The same pattern as in my small test: no gain for short texts, and a growing gain for long ones.

> [!PAPER] Nemotron-H · Section 1 · page 2, Figure 1
> [![Figure 1 of the Nemotron-H paper: MMLU-Pro accuracy against output tokens per second per GPU for Nemotron-H 56B and 47B, Qwen-2.5-72B and Llama-3.1 models, with a 65,536-token input](/img/attention/papers/nemo-figure1.png)](/img/attention/papers/nemo-figure1.png)
>
> **What it says:** Nemotron-H-56B matches or beats the transformer models of similar size in accuracy while generating about **2.4 times** as many tokens per second as Qwen-2.5-72B and Llama-3.1-70B. The smaller 47B version is faster still.
>
> **What it means:**
>
> At that speed, the same number of tokens takes about 42% of the GPU time. How many GPUs a service needs also depends on how long a user may wait, and on how many texts run together.

</details>

## The first large hybrids: Jamba and MiniMax-01

**Jamba** (AI21, 2024) was the first hybrid of this kind at scale. Its 32 layers form 4 blocks of 8, and each block has one attention layer and seven Mamba layers. ([State-space models](attention-state-space-models.md) explains Mamba.) The attention layers use no position method at all.

> [!PAPER] Lieber et al. (2024), Jamba · Section 2 · page 4, Table 1
> [![Table 1 of the Jamba paper: available and active parameters and KV cache at 256K context in 16 bit, 128GB for Llama-2, 32GB for Mistral and Mixtral, and 4GB for Jamba](/img/attention/papers/p4-jamba-cache.png)](/img/attention/papers/p4-jamba-cache.png)
>
> **What it says:** At 256K tokens in 16-bit numbers, the cache takes 128 GB for Llama-2 (6.7B), 32 GB for Mistral (7.2B) and Mixtral (46.7B), and 4 GB for Jamba (52B total, 12B active).
>
> **What it means:**
>
> Llama-2 7B keeps 32 layers × 32 heads. Mistral keeps 32 layers × 8 key/value heads, a quarter of that. Jamba keeps 4 attention layers × 8 heads, an eighth of Mistral. The memory of the Mamba layers is small and does not grow. The table assumes that every model keeps all 256K tokens: Llama 2 was trained for 4,096, and Mistral 7B can also keep only a window of 4,096.

The paper also tests what the attention layers are for. On 1.3B models, the ratios 1:3 and 1:7 showed "virtually no performance difference". But a model of Mamba layers alone failed in a strange way. On IMDB, where the answer is "Positive" or "Negative", it scored 48.8 against 84.1 for attention and 90.9 for the hybrid. It often did not answer in the format of the examples at all. The authors show attention heads of the hybrid that look at the labels of the examples, as "anecdotal evidence" for [induction heads](attention-what-real-heads-learn.md).

**MiniMax-01** (January 2025) went further: 456 billion weights, 45.9 billion active, and 80 layers. One block with softmax attention follows every seven blocks with **lightning attention**, a fast kernel for linear attention with a fixed fade per head. Its memory update is $$kv_t = \lambda\, kv_{t-1} + k_t v_t^\top$$, the rule of [linear attention](attention-4-linear-hybrid.md#one-update-per-token) with a fixed $$\lambda$$ for each head, as in RetNet.

> [!PAPER] MiniMax (2025), MiniMax-01 · Section 2.2 · page 10
> [![The MiniMax-01 paragraph saying lightning attention falls short in retrieval tasks, rendering it unsuitable for LLMs, while the hybrid matches or surpasses softmax attention](/img/attention/papers/p4-minimax01-retrieval.png)](/img/attention/papers/p4-minimax01-retrieval.png)
>
> **What it says:** Pure linear attention "exhibits similar language modeling capabilities to Transformer models but falls short in retrieval tasks, rendering it unsuitable for LLMs". The hybrid "not only matches but surpasses the retrieval and extrapolation capabilities of softmax attention".
>
> **What it means:**
>
> The retrieval test here is a needle in a haystack: one fact hidden in a long text. It is the capacity problem of [the delta rule page](attention-the-delta-rule.md#the-catch-a-fixed-size-memory-gets-confused), seen in their test models of 410 million to 7 billion weights.

MiniMax-M1 (June 2025) kept this design for a reasoning model with 1 million tokens of context. At a generation length of 100K tokens, its paper says, M1 "consumes 25% of the FLOPs" of DeepSeek R1.

## An honest limit: why MiniMax went back to full attention

Then MiniMax-M2 (October 2025) used full attention in all 62 layers. The team explained why in a post on Hugging Face. Its first answer: "efficient attention still has some way to go before it can definitively beat full attention."

{{SK:a4_minimax|In short: MiniMax went from seven linear layers and one softmax layer, to full attention everywhere, to sparse attention.}}

The reasons, in their words:

- **Quality at scale.** Small hybrids looked as good as full attention. "The price paid became obvious at a larger scale: the model had clear deficits in complex, multi-hop reasoning tasks."
- **Tests.** In their words, "the real bottleneck is the limitations of evaluation". The usual benchmarks did not show the weakness early enough.
- **Serving.** In theory the hybrid wins after "a few thousand tokens". In practice, "Linear attention is currently far more sensitive to numerical precision than full attention". Caching of shared prefixes and speculative decoding also need new work.
- **Windows.** They also tried a hybrid with sliding windows, made from a trained model. "Performance degraded noticeably as context length grew".

The post ends the question with "We are always working on it". The next MiniMax models did not go back to linear layers. M3 (2026) uses **MiniMax Sparse Attention**, which picks 16 blocks of 128 tokens for each query and group of heads, in 57 of its 60 layers, as in [the sparse family](attention-the-sparse-family.md).

So a hybrid is a trade. Qwen, Moonshot and others ship linear hybrids with good results, and MiniMax shipped two of them. But a lab can also decide that the saved memory is not worth a risk in hard reasoning. [What models use now](attention-what-models-use-now.md) shows who chose what in 2026.

## Summary

- **Hybrids** keep a few attention layers for exact recall: 12 of 48 in Qwen3-Next, 7 of 27 in Kimi Linear, 4 of 52 in Nemotron-H-8B, one in eight in Jamba and MiniMax-01.
- In Qwen3-Next at 262,144 tokens, the 12 lists take 6 GiB and the 36 memories 36 MiB. In 16-bit numbers, one memory layer equals one attention layer at **512 tokens**.
- Kimi Linear stores 8,064 bytes per token against 31,104 with MLA everywhere, counting the compressed MLA cache: 74% less.
- The core of one step of Gated DeltaNet took 0.18 ms at any length, against 5.8 ms for attention at 262,144 tokens. For 48 layers the hybrid is 3.7 times faster in these cores.
- Jamba's cache at 256K tokens is 4 GB against 128 GB for Llama-2 7B. Pure Mamba failed on formats; the hybrid did not.
- MiniMax went from a linear hybrid (01, M1) back to **full attention** (M2), because of weak multi-hop reasoning, tests that missed it, and serving problems.

<details>
<summary>Run it yourself</summary>

- [`code/attention/part4_linear.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part4_linear.py): the memory of Qwen3-Next and the timing of one step. It runs in about a minute.

</details>

**Next:** Jamba and Nemotron-H use Mamba, not Gated DeltaNet. [State-space models](attention-state-space-models.md) shows where Mamba comes from, and why it is a close relative of linear attention.

## References

1. Kimi Team. [*Kimi Linear: An Expressive, Efficient Attention Architecture*](https://arxiv.org/abs/2510.26692). 2025.
2. NVIDIA. [*Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models*](https://arxiv.org/abs/2504.03624). 2025.
3. O. Lieber et al. [*Jamba: A Hybrid Transformer-Mamba Language Model*](https://arxiv.org/abs/2403.19887). 2024.
4. MiniMax. [*MiniMax-01: Scaling Foundation Models with Lightning Attention*](https://arxiv.org/abs/2501.08313). 2025.
5. MiniMax. [*MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention*](https://arxiv.org/abs/2506.13585). 2025.
6. MiniMax. [*Why did M2 end up as a full attention model?*](https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model) Hugging Face blog, October 2025.
7. Model configurations: [Qwen3-Next-80B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct), [Kimi-Linear-48B-A3B-Instruct](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct), [Nemotron-H-8B-Base-8K](https://huggingface.co/nvidia/Nemotron-H-8B-Base-8K), [MiniMax-M2](https://huggingface.co/MiniMaxAI/MiniMax-M2), [MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3).

<!--PAGE
slug: attention-state-space-models
title: "State-Space Models: Mamba, RWKV and Learning While Reading"
description: "The other road to a fixed-size memory: S4, Mamba, Mamba-2 and 3, RetNet, RWKV-7, TTT and Titans, each write rule in the same symbols."
-->

In 2023, a small Mamba learned a made-up copy task on texts of 256 tokens: after *A B … A*, say *B*. It then solved it on texts of a million tokens, **4,000 times longer** than any it had seen. It has no attention and no list. It carries one state that it fades and writes at every token.

This page links that road to [the delta rule and forget gates](attention-the-delta-rule.md).

> [!TIP] The whole idea in one minute
> A state-space model starts from a rule in continuous time, $$x' = Ax + Bu$$, and turns it into a rule per token: fade the state, then add the input. **S4** fixes the step, so the whole layer is one convolution. **Mamba** lets each token choose its step, so it can keep or reset the state.
>
> **Mamba-2** turned out to be linear attention with a forget gate. And every rule of this section, from RetNet to Titans, is one step of learning while reading.

## From a rule in time to a rule per token

State-space models come from control theory. A hidden state $$x(t)$$ changes all the time, driven by an input $$u(t)$$, and an output $$y(t)$$ reads it:

<!--EQ: A state-space model | A hidden state changes with its own decay A and the input through B; the output reads it through C.-->
$$
\begin{aligned}
x'(t) &= A\,x(t) + B\,u(t) \\
y(t) &= C\,x(t)
\end{aligned}
$$

$$x'$$ is how fast the state changes. $$A$$ says how the state fades or turns on its own. $$B$$ says how the input enters, and $$C$$ how the output reads the state. A text comes in tokens, not in continuous time. So we take steps of a size $$\Delta$$ and ask: what is the state after one step?

If $$u$$ stays the same during the step, the exact answer is:

<!--EQ: Discretization with a held input | After a step of size Delta, the old state is multiplied by exp(Delta A) and the input by the matching factor.-->
$$
\begin{aligned}
x_t &= \bar{A}\, x_{t-1} + \bar{B}\, u_t \\
\bar{A} &= e^{\Delta A} \\
\bar{B} &= (\Delta A)^{-1}\big(e^{\Delta A} - I\big)\,\Delta B
\end{aligned}
$$

This is the **zero-order hold** of the Mamba paper, for an invertible $$A$$. By hand, with one number: $$A = -0.5$$, $$B = 1$$ and $$\Delta = 1$$. Then $$\bar{A} = e^{-0.5} = 0.61$$, and $$\bar{B} = (e^{-0.5} - 1) / (-0.5) = 0.79$$. The inputs 4, 0, 0, 2 give the states 3.15, 1.91, 1.16 and 2.28. With no input, the state fades by 0.61 at each step.

{{SK:a4_discrete|In short: the rule in time becomes a rule per token. With a step of 1, the state is multiplied by 0.61 and the input by 0.79.}}

There are other ways to make the step. I computed three of them for this example ([`part4_ssm.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part4_ssm.py)):

| Rule for the step | $$\bar{A}$$ | $$\bar{B}$$ | States for the inputs 4, 0, 0, 2 |
|---|---|---|---|
| Held input (Mamba paper) | 0.607 | 0.787 | 3.15, 1.91, 1.16, 2.28 |
| Bilinear (S4) | 0.600 | 0.800 | 3.20, 1.92, 1.15, 2.29 |
| $$\bar{B} = \Delta B$$ (the code of Mamba-1 and 2) | 0.607 | 1.000 | 4.00, 2.43, 1.47, 2.89 |

With a step of 0.1 the first two agree to three digits, and the third is 2.5% higher. With a step of 1 they differ more, and a model learns its weights for the rule it uses. The Mamba-3 paper points out that the code of Mamba-1 and Mamba-2 uses the last row, which it calls **exponential-Euler**.

## S4: a fixed step makes a convolution

S4 (Gu, Goel and Ré, 2021) uses the bilinear rule, $$\bar{A} = (I - \tfrac{\Delta}{2}A)^{-1}(I + \tfrac{\Delta}{2}A)$$ and $$\bar{B} = (I - \tfrac{\Delta}{2}A)^{-1}\Delta B$$. The step and the matrices are the same for every token. Then, from an empty state, the rule can be unrolled:

<!--EQ: The S4 convolution | With fixed matrices, the output is the input convolved with one kernel K, which can be computed with an FFT.-->
$$
\begin{aligned}
y_t &= C\bar{B}\,u_t + C\bar{A}\bar{B}\,u_{t-1} \\
&\quad + C\bar{A}^2\bar{B}\,u_{t-2} + \cdots \\
K &= \big(C\bar{B},\; C\bar{A}\bar{B},\; C\bar{A}^2\bar{B}, \dots\big)
\end{aligned}
$$

So $$y = K * u$$, a **convolution**: one filter $$K$$ slides over the text. In training the whole text is known, and a convolution can be done with the fast Fourier transform (FFT). In writing, the same layer runs as the step rule, with a state of fixed size.

{{SK:a4_conv|In short: with the same step for every token, the output is a fixed filter over the inputs. The filter is C times powers of A times B.}}

I checked it on a diagonal state of 16 numbers (held-input step) and 512 tokens: the step rule and one FFT convolution differ by about $$2.0 \times 10^{-15}$$.

> [!PAPER] Gu, Goel, Ré (2021), Efficiently Modeling Long Sequences with Structured State Spaces · Section 2.4 · page 4
> [![The S4 paper unrolling the recurrence for x0, x1, x2 and y0, y1, y2, the highlighted sentence that this can be vectorized into a convolution with an explicit kernel, and equations 4 and 5 defining the kernel K](/img/attention/papers/p4-s4-kernel.png)](/img/attention/papers/p4-s4-kernel.png)
>
> **What it says:** Unrolling the recurrence gives $$y_k = \bar{C}\bar{A}^k\bar{B}u_0 + \cdots + \bar{C}\bar{B}u_k$$. "This can be vectorized into a convolution (4) with an explicit formula for the convolution kernel (5)."
>
> **What it means:**
>
> The bars mean the matrices after the step. The hard part of S4 is to compute $$K$$ fast for a large state. Its special matrix $$A$$ (from the HiPPO theory) helps a lot: on sequential MNIST, the paper reports that it lifted an earlier model from 60% to 98%.

The price of a fixed step: the core of S4 cannot change how fast it forgets in response to the token.

## Mamba: the step comes from the token

Mamba (Gu and Dao, 2023) makes $$\Delta$$, $$B$$ and $$C$$ functions of the token. Each token sets its own step, for example $$\Delta_t = \operatorname{softplus}(z_t) = \ln(1 + e^{z_t})$$, with $$z_t$$ a learned number from the token. This is called a **selective** state-space model.

Theorem 1 of the paper shows what that means with one number. Take $$A = -1$$, $$B = 1$$ and $$\Delta_t = \operatorname{softplus}(z_t)$$. Then the held-input rule becomes a gated average:

<!--EQ: Mamba with one number | A token with a large step replaces the state with its input; a small step keeps the state.-->
$$
h_t = (1 - g_t)\, h_{t-1} + g_t\, x_t, \qquad g_t = \sigma(z_t)
$$

$$h_t$$ is the state and $$x_t$$ the input of token $$t$$. $$\sigma$$ is the sigmoid. A large step gives $$g_t$$ near 1: the state is replaced by the new token. A small step gives $$g_t$$ near 0: the state stays, and the token is ignored. I checked the theorem on 64 random steps: both forms differ by about $$2.2 \times 10^{-16}$$.

By hand, with the inputs 4, 0, 0, 2, 9. With a fixed $$g = 0.4$$, the state is 1.6, 0.96, 0.58, 1.15, 4.29: every value fades within a few tokens. With $$g = 0.9$$ at the 4 and the 9, and 0.05 elsewhere, it is 3.6, 3.42, 3.25, 3.19, 8.42. The 4 stays until the 9 replaces it.

{{SK:a4_select|In short: a large step forgets the old state and takes the token. A small step keeps the state and ignores the token.}}

{{SCENE:attn_state|Eight tokens pass one by one. Each one first makes the state pillar shorter, then adds a part of its own value. Compare a fixed step with a step that each token chooses.}}

> [!PAPER] Gu, Dao (2023), Mamba · Section 3.5.2 · page 9
> [![The Mamba paragraph on the interpretation of Delta, with a large Delta resets the state and a small Delta persists the state and ignores the current input highlighted](/img/attention/papers/p4-mamba-delta.png)](/img/attention/papers/p4-mamba-delta.png)
>
> **What it says:** "$$\Delta$$ controls the balance between how much to focus or ignore the current input". Mechanically, "a large $$\Delta$$ resets the state $$h$$ and focuses on the current input $$x$$, while a small $$\Delta$$ persists the state and ignores the current input."
>
> **What it means:**
>
> This is the forget gate of [the delta rule page](attention-the-delta-rule.md#forget-gates-clearing-out-old-memories), reached from the other side. The price: the step now changes from token to token, so the convolution of S4 is gone. Mamba uses a parallel scan on the GPU instead.

The copy test at the top of this page is from the same paper: "4000× longer than it saw during training".

## Mamba-2: a state-space model is linear attention with a decay

Mamba-2 (Dao and Gu, 2024) made $$A$$ one number per head times the identity, so $$\bar{A}$$ becomes $$a_t = e^{\Delta_t A}$$. Write the state as a matrix and rename: call $$C_t$$ the query $$q_t$$, $$B_t$$ the key $$k_t$$, and the input times $$\Delta_t$$ the value $$v_t$$:

<!--EQ: Mamba-2 as attention with decay | The state update is linear attention with a forget gate, and its outputs are a masked grid of scores times a decay.-->
$$
\begin{aligned}
S_t &= a_t\, S_{t-1} + v_t k_t^\top \\
y_t &= S_t\, q_t = \sum_{i \le t} \big(a_{i+1} \cdots a_t\big)\, (q_t \cdot k_i)\, v_i
\end{aligned}
$$

The second form is attention without softmax, where each score is multiplied by the fading between token $$i$$ and token $$t$$. As one matrix, $$y = (L \circ QK^\top)\, V$$, where $$L_{ti} = a_{i+1} \cdots a_t$$ below the diagonal, 1 on it and 0 above it. $$\circ$$ multiplies number by number. The paper calls this **state space duality** (SSD).

By hand, with two tokens and one number each: $$q = k = 1$$, the values 4 and 10, and $$a_2 = 0.5$$. The step rule gives $$S_1 = 4$$ and $$S_2 = 0.5 \times 4 + 10 = 12$$. The matrix form, with $$L$$ = [[1, 0], [0.5, 1]], gives $$y_2 = L_{21} \times 4 + L_{22} \times 10 = 0.5 \times 4 + 1 \times 10 = 12$$.

I checked it on 200 random tokens, with keys of 16 and values of 8: both forms differ by about $$6.4 \times 10^{-14}$$. So Mamba-2 is the forget-gate rule from the delta-rule page, as the Gated DeltaNet paper writes it. The paper's algorithm uses this form inside chunks of tokens and passes the state between chunks. That lets a GPU use its fast matrix units: the layer is 2 to 8 times faster than the scan of Mamba.

**RetNet** (Sun et al., 2023) is the same rule with one fixed number per head: $$S_t = \gamma S_{t-1} + v_t k_t^\top$$. With $$\gamma = 0.9$$ my check gives the same outputs as its masked grid, to $$1.1 \times 10^{-14}$$.

## Mamba-3: a better step, and a state that turns

Mamba-3 (Lahoti et al., March 2026) changes three things. First, the step: it mixes the inputs at both ends of the step, not only the last one. This **exponential-trapezoidal** rule is

$$
h_t = \alpha_t\, h_{t-1} + \beta_t\, B_{t-1} x_{t-1} + \gamma_t\, B_t x_t
$$

with $$\alpha_t = e^{\Delta_t A_t}$$, $$\beta_t = (1 - \lambda_t)\Delta_t e^{\Delta_t A_t}$$ and $$\gamma_t = \lambda_t \Delta_t$$. $$\lambda_t$$ is a learned share between 0 and 1. With $$\lambda_t = 1$$, it is the exponential-Euler rule of Mamba-2.

Second, the state may be **complex**: each pair of numbers can turn, as in [RoPE](attention-rope.md). A fading gate between 0 and 1 cannot flip a sign, so it cannot track parity in this way. A turn can. Take the parity of a string of bits: the state turns by half a circle at every 1. After an even number of 1s it points forward again. In my test on 200 random bits, such a state, set by hand, gave the right parity after **200 of 200** bits.

Third, **MIMO** (multiple input, multiple output): each token writes several key-value pairs at once, $$V_t K_t^\top$$. Each byte of state read then does more work, which uses the GPU better during writing.

> [!PAPER] Lahoti et al. (2026), Mamba-3 · Section 1 · page 2
> [![The Mamba-3 list of contributions, with the 1.5B result highlighted: plus 2.2 over Transformers, plus 1.9 over Mamba-2 and plus 1.8 over GDN for the MIMO version, and state-tracking tasks that Mamba-2 cannot solve](/img/attention/papers/p4-mamba3-results.png)](/img/attention/papers/p4-mamba3-results.png)
>
> **What it says:** "At 1.5B scale, Mamba-3 (MIMO) improves downstream language modeling accuracy by +2.2 over Transformers, +1.9 points over Mamba-2, and +1.8 over GDN". The complex state lets it solve "synthetic state-tracking tasks that Mamba-2 cannot".
>
> **What it means:**
>
> GDN is Gated DeltaNet. The gains are average points on a set of short tests, at one size. The second sentence is the parity idea: a gate can only fade, but a turn can count.

## RWKV-7: a delta rule with a vector gate

RWKV began in 2021 as an RNN that could be trained like a transformer; its first paper came in 2023. Version 7, "Goose" (Peng et al., 2025), uses a generalized delta rule. In the symbols of this section:

$$
\begin{aligned}
S_t = {} & S_{t-1}\big(\operatorname{Diag}(w_t) - \hat{\kappa}_t\, (a_t \odot \hat{\kappa}_t)^\top\big) \\
& + v_t\, \tilde{k}_t^\top
\end{aligned}
$$

$$w_t$$ is a gate for each channel, as in KDA. $$\hat{\kappa}_t$$ is a key of length 1 that says *what to remove*, and $$a_t$$ how much, channel by channel. $$\tilde{k}_t$$ is a separate key that says *where to write*. So removing and writing can use different keys. The paper also lets the matrix in the brackets have eigenvalues below 0, so a state can flip its sign. Like the turn of Mamba-3, that helps to track states.

> [!PAPER] Peng et al. (2025), RWKV-7 "Goose" · page 3, Table 1
> [![Table 1 of the RWKV-7 paper: the state evolution of RWKV-4, RetNet, RWKV-5, Mamba, RWKV-6 and GLA, HGRN-2, Mamba-2, TTT, Longhorn, Gated DeltaNet, Titans, a generalized delta rule and RWKV-7, with columns for large state, flexible decay, dynamic dependence and generalized eigenvalue](/img/attention/papers/p4-rwkv7-table1.png)](/img/attention/papers/p4-rwkv7-table1.png)
>
> **What it says:** Each row gives the "State Evolution" of one recent RNN. The columns mark a large matrix state (LS), a decay as wide as the model (FD), a decay that depends on the input (DD), and eigenvalues outside $$[0, 1]$$ (GE). RWKV-7 has all four.
>
> **What it means:**
>
> The same family as on this page, written with row vectors: their $$v_t^\top k_t$$ is our $$v_t k_t^\top$$.

## Test-time training: a larger memory that learns

The delta rule is one step of gradient descent, as [the delta rule page](attention-the-delta-rule.md#every-rule-as-learning-while-reading) shows. Sun et al. (2024) took that view literally. In their **TTT layers**, the memory is a model $$f$$ with weights $$W$$, and each token makes one step of gradient descent on it:

$$
\begin{aligned}
W_t &= W_{t-1} - \eta\, \nabla \ell(W_{t-1};\, x_t) \\
\ell &= \lVert f(k_t; W) - v_t \rVert^2
\end{aligned}
$$

$$\eta$$ is the step size and $$\nabla \ell$$ the slope of the loss. With $$f(k) = Wk$$ and $$\eta = 1/2$$ this is the delta rule. If every slope is taken at the start, $$W = 0$$, it is plain linear attention. That is their Theorem 1. In **TTT-MLP**, $$f$$ is a small two-layer network, a larger memory than a matrix. For training speed, they take the slopes in mini-batches of tokens.

> [!PAPER] Sun et al. (2024), Learning to (Learn at Test Time) · Section 2.6 · page 10
> [![Theorem 1 of the TTT paper: with f of x equal to W x, batch gradient descent with eta one half and W zero equal to zero, the TTT layer produces the same output sequence as linear attention](/img/attention/papers/p4-ttt-theorem1.png)](/img/attention/papers/p4-ttt-theorem1.png)
>
> **What it says:** "Consider the TTT layer with $$f(x) = Wx$$ as the inner-loop model, batch gradient descent with $$\eta = 1/2$$ as the update rule, and $$W_0 = 0$$. Then [it] produces the same output sequence $$z_1, \dots, z_T$$ as linear attention."
>
> **What it means:**
>
> "Batch" means that every slope is taken at $$W_0$$, not at the memory of the moment. My check on 200 tokens agrees: slopes at the start give plain adding, and fresh slopes give the delta rule. Both differences are exactly 0.

**Titans** (Behrouz, Zhong and Mirrokni, 2024) add two things from training: **momentum** and **weight decay**. The memory $$M$$ is a small network, and its loss is $$\lVert M(k_t) - v_t \rVert^2$$:

<!--EQ: The Titans memory | Surprise with momentum updates the memory, and a forget rate lets old content decay.-->
$$
\begin{aligned}
M_t &= (1 - \alpha_t)\, M_{t-1} + S_t \\
S_t &= \eta_t\, S_{t-1} - \theta_t\, \nabla \ell(M_{t-1};\, x_t)
\end{aligned}
$$

$$\nabla \ell$$ is the "momentary surprise": how wrong the memory is for the new token. $$S_t$$ carries the "past surprise" with the share $$\eta_t$$, so a surprising event stays in the update for a few more tokens. $$\alpha_t$$ is a forget gate, and $$\theta_t$$ the step size.

> [!PAPER] Behrouz, Zhong, Mirrokni (2024), Titans · Section 3.1 · page 5
> [![The Titans paragraph that splits the surprise into past surprise and momentary surprise, with equations 9 and 10: M t equals M t minus 1 plus S t, and S t equals eta t S t minus 1 minus theta t times the gradient of the loss](/img/attention/papers/p4-titans-surprise.png)](/img/attention/papers/p4-titans-surprise.png)
>
> **What it says:** They "break the surprise metric into (1) past surprise, which measures the surprise amount of a very recent past; and (2) momentary surprise, which measures the surprise of incoming data". Equation (10) is $$S_t = \eta_t S_{t-1} - \theta_t \nabla\ell(M_{t-1}; x_t)$$.
>
> **What it means:**
>
> Gradient descent with momentum, run on the memory while the model reads. A later equation adds the forget term $$(1 - \alpha_t)$$.

## Every write rule in one table

All rules in one notation: the memory $$S$$ ($$W$$ or $$M$$ for TTT and Titans), the key $$k_t$$ and the value $$v_t$$. The last column writes 4 and then 10 under the same key of length 1, with every gate and every strength set to 0.5. A careful reader would say 10.

| Model | Write rule | 4, then 10 |
|---|---|---|
| Linear attention | $$S_t = S_{t-1} + v_t k_t^\top$$ | 14 |
| RetNet | $$S_t = \gamma\, S_{t-1} + v_t k_t^\top$$, $$\gamma$$ fixed per head | 12 |
| Mamba-2 | $$S_t = a_t\, S_{t-1} + v_t k_t^\top$$, $$a_t$$ from the token | 12 |
| DeltaNet | $$S_t = S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$$ | 6 |
| Gated DeltaNet | $$S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$$ | 5.5 |
| KDA | $$S_t = S_{t-1} \operatorname{Diag}(\alpha_t)(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$$ | 5.5 |
| RWKV-7 | $$S_t = S_{t-1}(\operatorname{Diag}(w_t) - \hat{\kappa}_t (a_t \odot \hat{\kappa}_t)^\top) + v_t \tilde{k}_t^\top$$ | 10 |
| TTT, simple linear form | $$W_t = W_{t-1} - \eta\, \nabla \lVert W k_t - v_t \rVert^2$$ | 6 |
| Titans | $$M_t = (1-\alpha_t) M_{t-1} + S_t$$, $$S_t = \eta_t S_{t-1} - \theta_t \nabla \ell$$ | 6 |

For TTT, $$\eta = 0.25$$, and Titans uses half the squared error, so both strengths are 0.5. RWKV-7 gives exactly 10 because its fade and its removal, both 0.5, clear the old value (the real model keeps its fade above 0.55). The delta rules give less than 10 because the write strength is 0.5; the gate fades only the old value. Such toy numbers show the *shape* of a rule, not its quality. Mamba-3 is left out: its rule needs the token before.

## Summary

- $$x' = Ax + Bu$$ becomes $$x_t = \bar{A} x_{t-1} + \bar{B} u_t$$; with $$A = -0.5$$ and a step of 1, $$\bar{A} = 0.61$$.
- **S4**: a fixed step, so one convolution. **Mamba**: each token chooses its step, to reset or to keep.
- **Mamba-2** is linear attention with a forget gate, $$y = (L \circ QK^\top) V$$; **RetNet** fixes the gate. **Mamba-3** adds a better step, a turning state and MIMO.
- **RWKV-7**, **TTT** and **Titans** are delta rules with a vector gate, a larger memory, or momentum.

<details>
<summary>Run it yourself</summary>

- [`code/attention/part4_ssm.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part4_ssm.py): every check of this page. It runs in seconds and writes `results/part4_ssm.json`.

</details>

**Next:** enough theory. [Three small models](attention-three-small-models.md) trains softmax, gated and linear attention on the same data, and measures what each can predict and recall.

## References

1. A. Gu, K. Goel, C. Ré. [*Efficiently Modeling Long Sequences with Structured State Spaces*](https://arxiv.org/abs/2111.00396) (S4). ICLR 2022.
2. A. Gu, T. Dao. [*Mamba: Linear-Time Sequence Modeling with Selective State Spaces*](https://arxiv.org/abs/2312.00752). 2023.
3. T. Dao, A. Gu. [*Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*](https://arxiv.org/abs/2405.21060) (Mamba-2). ICML 2024.
4. A. Lahoti et al. [*Mamba-3: Improved Sequence Modeling using State Space Principles*](https://arxiv.org/abs/2603.15569). 2026.
5. Y. Sun et al. [*Retentive Network: A Successor to Transformer for Large Language Models*](https://arxiv.org/abs/2307.08621). 2023.
6. B. Peng et al. [*RWKV-7 "Goose" with Expressive Dynamic State Evolution*](https://arxiv.org/abs/2503.14456). 2025.
7. Y. Sun et al. [*Learning to (Learn at Test Time): RNNs with Expressive Hidden States*](https://arxiv.org/abs/2407.04620). 2024.
8. A. Behrouz, P. Zhong, V. Mirrokni. [*Titans: Learning to Memorize at Test Time*](https://arxiv.org/abs/2501.00663). 2024.
9. S. Yang, J. Kautz, A. Hatamizadeh. [*Gated Delta Networks: Improving Mamba2 with Delta Rule*](https://arxiv.org/abs/2412.06464). ICLR 2025.

<!--PAGE
slug: attention-three-small-models
title: "Experiment: Three Small Models, One Difference"
description: "The same small model trained with softmax, gated and linear attention. What each predicts, what it recalls, and where it looks."
-->

Three models of 3.3 to 3.5 million weights read the same six books. One used softmax attention, one added a small gate, and one used linear attention. On a book none of them saw, linear attention needed **14% more bits** per byte. New models of the same kinds then had to recall 256 facts: linear attention answered 78% of the questions right, softmax over 99.9%.

This page tests the ideas of [linear attention](attention-4-linear-hybrid.md) and [the delta rule](attention-the-delta-rule.md) on this Mac. It also adds the gate that Qwen3-Next puts on its attention layers.

> [!TIP] The whole idea in one minute
> **Gated attention** multiplies the output of each head by a gate between 0 and 1, computed from the token. A head with nothing to say can close itself, so it needs no attention sink.
>
> Then the test: three small models that differ only in the layer that mixes tokens. Softmax and gated attention predict text about equally well. Linear attention is worse at prediction and falls to 78% when it must recall 256 facts. One failed run shows why one run is not enough.

## Gated attention: a small fix for softmax attention

The few attention layers in a hybrid can be improved too. [Sliding windows](attention-3-sliding-window-sparse.md#attention-sinks-strike-again-a-real-experiment) showed the **attention sink**. The shares of softmax must add up to 1. So a head with nothing to say must still put its attention somewhere, and in many trained models that is the first token.

A paper from the Qwen team (2025) gives such a head a better way out. It can turn its own output down, number by number:

<!--EQ: Gated attention | A sigmoid gate computed from the token multiplies each number of a head's output, so a head can close itself.-->
$$
Y' = Y \odot \sigma(X W_\theta)
$$

$$Y$$ is the normal output of a head, and $$X$$ holds the vectors that enter the layer. $$W_\theta$$ is a new learned matrix. $$\sigma$$ is the sigmoid, so each gate lies between 0 and 1. $$\odot$$ means "multiply number by number". By hand: an output of (4, −2) with gates of 0.95 and 0.05 becomes (3.8, −0.1).

{{SK:a4_gate|In short: a gate between 0 and 1 multiplies the output of each head. A head with nothing to say closes all of them.}}

Equal shares would not keep a head quiet either: they still mix the values into an output. So the head needs a word that gives little, or a gate.

{{SCENE:attn_gate|One head that has nothing to say. Without a gate, it parks 83% of its attention on the first word to become quiet. With the gates shut, the shares stay equal and the output shrinks. The third mode is the example from the text: (4, −2) becomes (3.8, −0.1).}}

> [!PAPER] Gated Attention for LLMs · Section 4 · page 3, Figure 2
> [![Figure 2 of the gated attention paper: share of attention on the first token per layer, about 47% on average without the gate and about 5% with it, plus attention maps of layers 21 and 23](/img/attention/papers/ga-figure2.png)](/img/attention/papers/ga-figure2.png)
>
> **What it says:** Without the gate, "an average of 46.7% of attention scores across layers" go to the first token, and layer 21 puts 83% there (the bright left column). With the gate this drops to 4.8% on average, and layer 21 to 4%.
>
> **What it means:**
>
> The bright column on the left of a map is the attention sink. With the gate it is almost gone. A model without a sink leans much less on its first token. The paper links this to better results on long texts, but does not prove the cause.

Qwen3-Next does exactly this. Its query matrix makes both the query and the gate, and the gate is applied right after attention:

```python
query_states, gate = torch.chunk(
    self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
)
...
gate = gate.reshape(*input_shape, -1)
...
attn_output = attn_output.reshape(*input_shape, -1).contiguous()
attn_output = attn_output * torch.sigmoid(gate)

attn_output = self.o_proj(attn_output)
```

<details>
<summary>Where should the gate go? Five places, tested</summary>

> [!PAPER] Qiu et al. (2025), Gated Attention for LLMs · Section 1 · page 2, Figure 1
> [![Figure 1 of the gated attention paper: the five positions where a gate was tested, the change in perplexity and MMLU for each, and the training loss with and without the gate](/img/attention/papers/ga-figure1.png)](/img/attention/papers/ga-figure1.png)
>
> **What it says:** Middle: on 15B mixture-of-experts models, the gate after attention ($$G_1$$) lowered average perplexity by 0.265 and raised MMLU by 2.03 points, the best of the five. Right: on a 1.7B dense model trained on 3.5 trillion tokens, the gated model's training loss (blue) is lower and has far fewer **loss spikes** than the baseline (grey).
>
> **What it means:**
>
> $$G_1$$ sits after the attention output, $$G_2$$ on the values, $$G_3$$ on the keys, $$G_4$$ on the queries and $$G_5$$ after the output matrix. A loss spike is a sudden jump of the training error, and it can ruin a long run.
>
> The authors tested 30 variants, on models with up to 15 billion weights and up to 3.5 trillion tokens.

</details>

## Experiment: three small models, one difference

I trained three small models to test two changes to ordinary attention. One replaces softmax with the positive scores of [linear attention](attention-4-linear-hybrid.md#scores-that-are-always-positive). The other adds the output gate. Everything else is the same, with two exceptions given below the table:

{{SK:a4_onediff|In short: the three models share every part but one, the layer that mixes the tokens.}}

| Model | Its 4 layers |
|---|---|
| Softmax attention | normal attention with RoPE |
| Gated attention | the same, plus the output gate |
| Linear attention | linear attention with $$\phi = \operatorname{elu} + 1$$ |

Each has 4 layers, width 256 and 4 heads. The data, the order of the data, the optimizer and the number of steps are the same. The match is not perfect: the linear model has no RoPE, and the gate adds 8% more weights.

The linear model runs here in its first form, with the full grid of scores. So this test compares how well the models *learn* and *remember*. It says nothing about speed or memory.

> [!NOTE] Gated DeltaNet and a hybrid: a later, partial test
> The script can also train a Gated DeltaNet model and a hybrid (three Gated DeltaNet layers, then one gated attention layer). With the plain loop of the reference code, those runs had not finished after an hour on an Apple M5 Pro.
>
> Later I put in the triangular solve of [Gated DeltaNet and KDA](attention-gated-deltanet-and-kda.md#training-on-a-whole-text-at-once), which matches the Qwen3-Next reference code to $$3.1 \times 10^{-7}$$ ([`part4_gdn_train.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part4_gdn_train.py)). One step then took 0.22 s against 0.10 s for softmax. On the books, Gated DeltaNet reached 2.008 bits per byte and the hybrid **1.972**, the best of all five (one run each).
>
> On recall, both stayed near chance (1 in 256) for all 3,000 steps: under 3% right, with two random starts each. After the first 100 steps, their training loss stayed between 5.50 and 5.58, near $$\ln 256 = 5.55$$. Softmax and linear attention learned the same task in the same number of steps. I do not know why; the learning rate or the length of training may not suit these layers. So this test gives **no recall result** for them.

### Result 1: predicting text

Here the models have 3.3 to 3.5 million weights. Each model read six public-domain books byte by byte and learned to predict the next byte, for 1,500 steps of 32 × 256 bytes. The test is a book it never saw, *The Adventures of Tom Sawyer*: 40 batches of random windows from it, 327,680 scored bytes. The score is **bits per byte**:

<!--EQ: Bits per byte | The average number of bits a model needs for each byte of a text it did not see; lower is better.-->
$$
\text{bits per byte} = -\frac{1}{N} \sum_{t=1}^{N} \log_2 p_t
$$

$$N$$ is the number of bytes, and $$p_t$$ is the probability that the model gave to the byte that really came. Lower is better. For two bytes with $$\tfrac{1}{2}$$ and $$\tfrac{1}{8}$$, it is (1 + 3) ÷ 2 = 2 bits. A model that knows nothing needs 8.

{{FIG:p4_lm|Bits per byte on a book that no model saw in training. Lower is better.}}

| Model | Bits per byte |
|---|---|
| Softmax attention | 1.994 |
| Gated attention | 1.989 |
| Linear attention | 2.267 |
| Gated DeltaNet (later run) | 2.008 |
| Hybrid, 3 Gated DeltaNet + 1 gated (later run) | **1.972** |

Linear attention needs about 14% more bits. Gated attention is a little better than softmax, as the paper reports. But the gap is tiny, and with one run for each model I do not call it a win. The same holds for the hybrid, which was best.

### Result 2: recall

Can a model remember a fact and give it back when asked? Show it two facts, *x = 5* and *y = 7*. Then ask for *y*, and then for *x*. The right answers are 7 and 5.

{{SK:a4_recall|In short: first the facts, then the questions in a new order. The model must answer 7 and 5.}}

In the real test there are $$n$$ facts, and then all $$n$$ questions in a new order. Each fact is one token that holds the key and its value. A question holds only the key. No key comes twice, so there is always one right answer.

I trained new models of the same three kinds (3.8 to 4.1 million weights). They trained for 3,000 steps on random sets of 32 to 256 facts. There are 1,024 possible keys and 256 possible values. It is a simpler version of a test in the [Zoology paper](https://arxiv.org/abs/2312.04927).

{{FIG:p4_recall|Share of right answers as the number of facts grows. Softmax attention stays at almost 100%. Linear attention falls to 78%. Gated attention failed in the first run (the low line) and reached almost 100% in a second run with another random start.}}

| Facts to remember | 32 | 64 | 128 | 256 |
|---|---|---|---|---|
| Softmax attention | over 99.99% | over 99.99% | 99.99% | 99.97% |
| Linear attention | 99.8% | 99.3% | 95.6% | **78.1%** |
| Gated attention, first run | 15.9% | 14.7% | 12.2% | 7.9% |
| Gated attention, second start | over 99.99% | over 99.99% | over 99.99% | 99.99% |

**Linear attention gets worse with more facts.** With few facts it is almost perfect. With many it makes mistakes, as you expect from a memory of 4 heads with 64 × 64 numbers per layer.

> [!WARNING] One run is not enough: the low score of gated attention
> Gated attention is softmax attention plus a gate, so 16% looked wrong. I ran two more tests:
>
> - **Another random start and other random facts, 3,000 steps:** softmax and gated attention both get at least 99.98% at every size.
> - **The same start, 6,000 steps:** a new run, with its learning-rate schedule stretched to 6,000 steps. Gated attention gets at least 99.99% at every size.
>
> So the design *can* learn the task. Why the first run failed, these tests do not show. One run is therefore **not enough** to rank softmax against gated attention.
>
> The same caution holds for linear attention, which I trained only once. Its slow decline fits the capacity test of [the delta rule page](attention-the-delta-rule.md#the-catch-a-fixed-size-memory-gets-confused), but it is no proof.

### Result 3: attention sinks

Does the gate remove the sink here too? I measured the attention on the first token in both models. In one batch of test text, for the queries 65 to 256, it was below 0.3% in every layer, with and without the gate, as an average over the heads. Even attention spread evenly would give 0.7% there. **On average, these small models show no sink**, so there was nothing to remove. I did not look at single heads or at other places. This test can neither confirm nor refute the result of the paper.

## Summary

- **Gated attention** multiplies each head's output by $$\sigma(X W_\theta)$$. In the paper, the share of attention on the first token fell from 46.7% to 4.8%.
- In my small models, softmax and gated attention reached 1.994 and 1.989 bits per byte, and linear attention 2.267: about 14% more.
- Linear attention's recall fell to 78.1% with 256 facts. Softmax attention stayed above 99.9%.
- The first run of gated attention failed (7.9% to 15.9%), and two more runs reached over 99.98%. One run is not enough.
- These small models showed no attention sink on average.
- A later Gated DeltaNet model reached 2.008 bits per byte and a hybrid 1.972, but both failed to learn the recall task at all.

<details>
<summary>Run it yourself, and the output of both scripts</summary>

- [`code/attention/part4_linear.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part4_linear.py): both forms of linear attention, the memory tests, the gates, the check against the code of Qwen3-Next, memory and timing. It runs in about a minute.
- [`code/attention/part4_train.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part4_train.py): the small models. `SEED=1` changes the random start, and `RECALL_ONLY=1` skips the books, as in the extra tests. It can also train `gdn` and `hybrid`, but very slowly. Give each extra run its own `OUT` file, or it replaces the first result.
- [`code/attention/part4_gdn_train.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part4_gdn_train.py): the same script with the triangular solve of `part4_fastgdn.py`, for `gdn` and `hybrid`. `part4_gdn_time.py` checks the solve and times one step. The runs are in `results/part4_runs/fast_*.json`.

```bash
pip install torch transformers
python part4_linear.py     # writes results/part4.json
python part4_train.py softmax gated linear   # writes results/part4_train.json

# the two extra recall tests
OUT=results/seed1.json SEED=1 RECALL_ONLY=1 python part4_train.py softmax gated
OUT=results/gated6000.json STEPS_AR=6000 RECALL_ONLY=1 python part4_train.py gated
```

<figure class="fig"><img src="/img/attention/part4-linear-run.png" alt="Terminal output of part4_linear.py: linear attention equivalence, overwrite test, capacity test, forget gate fading, comparison with Qwen3-Next reference code, memory and decode timing" loading="lazy" /><figcaption>Output of part4_linear.py on an Apple M5 Pro.</figcaption></figure>

<figure class="fig"><img src="/img/attention/part4-train-run.png" alt="Terminal output of part4_train.py for the three small models: parameters, bits per byte, recall accuracy and first-token attention" loading="lazy" /><figcaption>Output of part4_train.py: the three models and the two extra recall tests.</figcaption></figure>

</details>

**Next:** small models are one thing. [What models use now](attention-what-models-use-now.md) reads the config files of 30 open models of 2024 to 2026 and counts their memory per token.

## References

1. Z. Qiu et al. [*Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free*](https://arxiv.org/abs/2505.06708). 2025.
2. A. Katharopoulos, A. Vyas, N. Pappas, F. Fleuret. [*Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*](https://arxiv.org/abs/2006.16236). ICML 2020.
3. S. Arora et al. [*Zoology: Measuring and Improving Recall in Efficient Language Models*](https://arxiv.org/abs/2312.04927). 2023.
4. Qwen3-Next code: Hugging Face `transformers`, `models/qwen3_next/modeling_qwen3_next.py`.
5. Texts: Project Gutenberg books [1342](https://www.gutenberg.org/ebooks/1342), [1661](https://www.gutenberg.org/ebooks/1661), [11](https://www.gutenberg.org/ebooks/11), [84](https://www.gutenberg.org/ebooks/84), [2701](https://www.gutenberg.org/ebooks/2701), [98](https://www.gutenberg.org/ebooks/98) for training and [74](https://www.gutenberg.org/ebooks/74) for testing.

<!--PAGE
slug: attention-what-models-use-now
title: "Which Attention Do Models Use Now? The Map for 2026"
description: "30 open models of 2024 to 2026: kind of attention, heads, windows, position and memory per token, read from their config files."
-->

Llama 3.3 70B stores **327,680 bytes** for every token of context. DeepSeek-V4.1-Flash stores **890** in its packed format, about 368 times less. Between them lie all the ideas of this section: fewer key and value heads, compressed notes, windows, sparse reading, and memories that never grow.

This page builds on [smaller caches](attention-smaller-caches.md) and [hybrid models](attention-hybrid-models.md). It reads the config files of the open models and puts them on one map.

> [!TIP] The whole idea in one minute
> In 2024 most open models kept every token in every layer. By the end of 2026 the largest ones mix three layers with a fixed memory and one layer of attention, often sparse. Their memory per token fell from over 300,000 bytes to a few tens of thousands.
>
> Not every lab went that way. MiniMax left linear hybrids, IBM went back to plain attention in Granite 4.1 and 4.2, and many mid-size models still use plain grouped-query attention. Every number below comes from an official config file or report.

## How to read the table

The bytes per token use the formulas of [grouped-query attention](attention-gqa.md) and [MLA](attention-mla.md), with 2 bytes per number:

<!--EQ: Bytes per token of a model | Only layers that keep every token count; each stores keys and values per head, or one latent with a position key.-->
$$
\begin{aligned}
\text{GQA layer} &= H_{kv} \times (d_k + d_v) \times 2 \\
\text{MLA layer} &= (d_c + d_r) \times 2
\end{aligned}
$$

$$H_{kv}$$ is the number of key/value heads, and $$d_k$$ and $$d_v$$ the sizes of a key and a value. Most models use one size $$d_h$$ for both; MiMo uses 192 and 128. $$d_c$$ is the size of the compressed latent of MLA, and $$d_r$$ of its position key. Only layers that keep every token count. Window layers, linear layers and Mamba layers keep a **fixed** memory instead, listed apart:

- a window layer keeps $$W$$ tokens: $$W \times H_{kv} \times (d_k + d_v) \times 2$$ bytes;
- a linear layer keeps $$H$$ matrices of $$d_k \times d_v$$ numbers, one per value head: $$H \times d_k \times d_v \times 2$$ bytes;
- a Mamba layer keeps a few numbers for each of its channels, 16 in Jamba.

By hand, for Qwen3-Next: 12 attention layers × 2 × 2 heads × 256 × 2 bytes = **24,576 bytes** per token. The 36 memories take 36 × 32 × 128 × 128 × 2 bytes = 36 MiB.

Three things are left out: the index keys of sparse attention, the small buffers of short convolutions, and any other number format that a server may use. Some configs ask for 32-bit memories (Qwen3.5, Nemotron 3), which doubles their fixed memory. The two DeepSeek-V4 rows are the lab's own packed numbers, without their window caches, worked out on [the DeepSeek V4 page](deepseek-6-v4-and-v4-1.md), because their layers store compressed entries. The script [`part4_models.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part4_models.py) checks the main fields against the config files and writes `results/part4_models.json`.

## The map: 30 open models

Heads are query heads / key-value heads (or the MLA latent). The context is the `max_position_embeddings` of the config, unless the note says otherwise.

| Model | Layers | Heads | Position | Context | Bytes per token | Fixed memory |
|---|---|---|---|---|---|---|
| [GLM-4.5](https://huggingface.co/zai-org/GLM-4.5/blob/main/config.json) | 92 full GQA | 96 / 8 | partial RoPE (half) | 131,072 | 376,832 | – |
| [Mistral Medium 3.5 128B](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B/blob/main/config.json) | 88 full GQA | 96 / 8 | RoPE, YaRN | 262,144 | 360,448 | – |
| [Llama 3.3 70B](https://github.com/meta-llama/llama-models/blob/main/models/sku_list.py) | 80 full GQA | 64 / 8 | RoPE, llama3 scaling | 131,072 | 327,680 | – |
| [Granite 4.2 30B](https://huggingface.co/ibm-granite/granite-4.2-30b/blob/main/config.json) | 64 full GQA | 32 / 8 | RoPE | 131,072 | 262,144 | – |
| [MiniMax-M2](https://huggingface.co/MiniMaxAI/MiniMax-M2/blob/main/config.json) | 62 full GQA | 48 / 8 | RoPE | 196,608 | 253,952 | – |
| [Qwen3-235B-A22B](https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/main/config.json) | 94 full GQA | 64 / 4 | RoPE | 40,960 | 192,512 | – |
| [Kimi K2](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/main/config.json) | 61 MLA | 64 / latent 512+64 | RoPE, YaRN | 131,072 | 70,272 | – |
| [Gemma 3 27B](https://github.com/google-deepmind/gemma/blob/main/gemma/gm/nn/_gemma.py) | 52 window (1,024) + 10 global | 32 / 16 | RoPE | 131,072 | 81,920 | 416 MiB |
| [Olmo 3.1 32B](https://huggingface.co/allenai/Olmo-3.1-32B-Instruct/blob/main/config.json) | 48 window (4,096) + 16 full | 40 / 8 | RoPE, YaRN | 65,536 | 65,536 | 768 MiB |
| [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it/blob/main/config.json) | 50 window (1,024) + 10 global | 32 / 16 local, 4 global | RoPE local, p-RoPE global | 262,144 | 51,200 | 800 MiB |
| [MiMo-V2.5-Pro](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro/blob/main/config.json) | 60 window (128) + 10 full | 128 / 8 | RoPE | 1,048,576 | 51,200 | 37.5 MiB |
| [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json) | 18 window (128) + 18 full | 64 / 8 | RoPE, YaRN | 131,072 | 36,864 | 4.5 MiB |
| [MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/config.json) | 60 GQA, 57 sparse | 64 / 4 | RoPE | 1,048,576 | 122,880 | – |
| [GLM-5](https://huggingface.co/zai-org/GLM-5/blob/main/config.json) | 78 MLA, sparse top 2,048 | 64 / latent 512+64 | RoPE | 202,752 | 89,856 | – |
| [Mistral Large 4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/config.json) | 72 MLA, sparse top 2,048 | 64 / latent 512+64 | RoPE, none in every 4th | 1,048,576 | 71,424 | – |
| [DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json) | 61 MLA, sparse top 2,048 | 128 / latent 512+64 | RoPE, YaRN | 163,840 | 70,272 | – |
| [DeepSeek-V4-Flash](https://arxiv.org/abs/2606.19348) | 43, compressed + sparse | 64 / 1 shared | RoPE, YaRN | 1,048,576 | 3,514 (packed) | – |
| [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json) | 40, cache in 4 of them | 64 / 1 shared | RoPE, YaRN | 1,048,576 | 890 (packed) | – |
| [Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/config.json) | 69 Gated DeltaNet + 23 gated attention | 64 / 4 | partial RoPE (quarter) | 262,144 | 94,208 | 276 MiB |
| [MiniMax-M1](https://huggingface.co/MiniMaxAI/MiniMax-M1-80k/blob/main/config.json) | 70 lightning + 10 softmax | 64 / 8 | RoPE | 1,000,000 | 40,960 | 140 MiB |
| [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json) | 45 Gated DeltaNet + 15 gated attention | 32 / 2 | partial RoPE (quarter) | 262,144 | 30,720 | 90 MiB |
| [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json) | 69 KDA + 24 gated MLA | 96 / latent 512+64 | none in MLA | 1,048,576 | 27,648 | 207 MiB |
| [Qwen3-Next-80B-A3B](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json) | 36 Gated DeltaNet + 12 gated attention | 16 / 2 | partial RoPE (quarter) | 262,144 | 24,576 | 36 MiB |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) | 30 Gated DeltaNet + 10 sparse | 16 / 2 | partial RoPE (quarter) | 1,048,576 | 20,480 | 30 MiB |
| [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json) | 34 KDA + 11 sparse MLA | 64 / latent 512 | none in MLA | 1,048,576 | 11,264 | 68 MiB |
| [Kimi Linear 48B](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/main/config.json) | 20 KDA + 7 MLA | 32 / latent 512+64 | none in MLA | 1,048,576 | 8,064 | 20 MiB |
| [Granite 4.0-H Small](https://huggingface.co/ibm-granite/granite-4.0-h-small/blob/main/config.json) | 36 Mamba-2 + 4 attention | 32 / 8 | none | 131,072 | 16,384 | 72 MiB |
| [Jamba2 Mini](https://huggingface.co/ai21labs/AI21-Jamba2-Mini/blob/main/config.json) | 28 Mamba + 4 attention | 32 / 8 | none | 262,144 | 16,384 | 7 MiB |
| [Nemotron 3 Ultra 550B-A55B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/blob/main/config.json) | 48 Mamba-2 + 12 attention | 64 / 2 | none | 262,144 | 12,288 | 192 MiB |
| [Nemotron 3 Nano 30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/main/config.json) | 23 Mamba-2 + 6 attention | 32 / 2 | none | 262,144 | 6,144 | 23 MiB |

Notes on single rows. Qwen3-235B reaches 131,072 tokens with YaRN, per its model card. Gemma 3 and Llama 3.3 take the context from their reports. MiniMax-M1's config says 10,240,000, but its paper says 1 million. Kimi K2-Thinking to K2.7 keep the layers of K2 with 262,144 tokens. In Kimi K3.1-Pro the 24 MLA layers become sparse, with the top 2,048 tokens. The Mamba hybrids use no position method in attention: the Jamba paper says so, the config of Granite says `nope`, and the `transformers` code of Nemotron-H builds no rotary embedding.

{{FIG:p4_models|Memory that each new token adds, on a log scale. Orange: every layer keeps every token. Violet: windows, sparse or compressed layers. Blue: linear hybrids. Green: Mamba hybrids. Fixed memories are not in the bars.}}

## What changed from 2024 to 2026

{{SK:a4_trend|In short: from every layer keeping every token, to windows and MLA, to linear layers mixed with sparse or compressed attention.}}

Read down the table and five groups appear.

1. **Plain grouped-query attention** is still common below the very largest models: Mistral Medium 3.5, Granite 4.2, GLM-4.5. Models of this group have the largest caches, 192,512 to 376,832 bytes per token.
2. **Windows with a few global layers** are the choice of Google, OpenAI, Ai2 and Xiaomi. The ratio ranges from 1:1 (gpt-oss) to 6:1 (MiMo), and the window from 128 to 4,096 tokens. [Local and global layers](attention-local-and-global-layers.md) explains the design.
3. **MLA with sparse reading** spread from DeepSeek-V3.2 to GLM-5 and Mistral Large 4. [DeepSeek Sparse Attention](attention-sparse-attention-dsa.md) explains the indexer.
4. **Linear hybrids** became the rule for Qwen and Moonshot. Qwen kept three Gated DeltaNet layers to one attention layer from Qwen3-Next to Qwen3.8 and Qwen4. Kimi kept three KDA layers to one MLA layer from Kimi Linear to K3.
5. **Linear layers plus sparse attention** is the newest group: Qwen4 (its own Qwen Sparse Attention, with a budget of 2,048 tokens), GLM-5.3-Flash and Kimi K3.1-Pro.

{{SCENE:attn_skyline|Thirty models, one tower each. The height is the memory that one more token takes, in true proportion. Light one design after the other: full attention stands at the back, and every model with another design is lower.}}

Position changed with the layers. Kimi Linear, Kimi K3, GLM-5.3-Flash and the Mamba hybrids use **no position method** in their attention layers: the linear or Mamba layers read in order, so they carry the order. Qwen keeps RoPE on a quarter of each head. Gemma 4 uses p-RoPE on its global layers, and Mistral Large 4 leaves RoPE out of every fourth layer. [Longer than trained](attention-longer-than-trained.md) explains why that helps long texts.

Two groups also moved back. **MiniMax** left its linear hybrid for full attention in M2, then went to sparse attention in M3, for reasons given on [the hybrid page](attention-hybrid-models.md#an-honest-limit-why-minimax-went-back-to-full-attention). **IBM**'s Granite 4.0-H mixed Mamba-2 with attention; Granite 4.1 and 4.2 use plain attention again. Their model cards do not say why.

### Not in the table

- **Llama 4.** Meta's model card gives 10 million tokens of context for Scout and 1 million for Maverick. Its config files need a login. Meta's public [torchtune code](https://github.com/meta-pytorch/torchtune/blob/main/torchtune/models/llama4/_model_builders.py) gives 48 layers, 8 key/value heads, no RoPE in every fourth layer and chunks of 8,192 tokens. If the 12 layers without RoPE see every token, that is 49,152 bytes per token plus 1,152 MiB for the chunks. I could not check this against the config, so it is not in the table.
- **MiniMax-M4.** Its report (December 2026) describes sparse attention (MSA2) in all 68 layers, with one shared key/value head of 256 numbers. The model page was not open to me, so its config is not confirmed.
- **GLM-5.4.** Its model card calls it a "Loop Transformer" that runs some of its layers twice. How much it stores per token is not stated, so it stays out.

## New ideas, with their sources

**Keys that are also values.** Gemma 4 reuses the keys as values in its global layers. The report says that this, with p-RoPE, is "effectively reducing the global KV cache by 37.5%". My reading of the numbers: the value is the key before RoPE turns a quarter of it. Then a layer stores 1 vector plus the turned quarter, 1.25 in place of 2, and 1 − 1.25/2 = 0.375. The table uses that: 10 layers × 4 heads × 512 × 1.25 × 2 bytes = 51,200. A cache that stores both vectors in full would need 81,920.

**One cache for several layers.** In Mistral Large 4, the config maps 9 layers without RoPE (39, 43, …, 71) to the cache of layer 35, so 63 of 72 layers store. In 16-bit numbers that is 54 × 576 × 2 + 9 × 512 × 2 = 71,424 bytes. DeepSeek-V4.1-Flash stores in only 4 of its 40 layers, as [one cache for many layers](deepseek-one-cache-for-many-layers.md) shows. Gemma 4 E2B and E4B share the cache with ratios 20/35 and 18/42, per its report.

**Attention over layers.** A normal residual adds every earlier layer's output with weight 1. **Attention Residuals** (Kimi Team, March 2026) let each layer choose, with softmax over the outputs of all earlier layers:

<!--EQ: Attention Residuals | Each layer's input is a softmax mix of earlier layers' outputs, scored by one learned query per layer.-->
$$
\begin{aligned}
h_l &= \sum_{i=0}^{l-1} \alpha_{i \to l}\, v_i \\
\alpha_{i \to l} &= \frac{\exp\big(w_l^\top \operatorname{RMSNorm}(v_i)\big)}{\sum_{j=0}^{l-1} \exp\big(w_l^\top \operatorname{RMSNorm}(v_j)\big)}
\end{aligned}
$$

$$v_0$$ is the embedding, and $$v_i$$ the output of layer $$i$$. $$w_l$$ is one learned vector per layer, the **pseudo-query**. RMSNorm keeps a loud layer from taking all the weight. By hand: three earlier outputs with scores 0, 0.7 and 1.95 get the weights 0.1, 0.2 and 0.7, as $$e^0 : e^{0.7} : e^{1.95}$$ is about 1 : 2 : 7.

{{SK:a4_attnres|In short: a normal residual adds all earlier layers with weight 1. Attention Residuals give each layer its own softmax mix of them.}}

> [!PAPER] Kimi Team (2026), Attention Residuals · Section 1 · page 2
> [![The Attention Residuals introduction, with the sentence proposing AttnRes, which replaces the fixed accumulation h l equals the sum of v i with a softmax-weighted sum, computed from a single learned pseudo-query w l per layer, highlighted](/img/attention/papers/p4-attnres-idea.png)](/img/attention/papers/p4-attnres-idea.png)
>
> **What it says:** AttnRes "replaces the fixed accumulation $$h_l = \sum_i v_i$$ with $$h_l = \sum_i \alpha_{i \to l} \cdot v_i$$", where the weights come "from a single learned pseudo-query $$w_l \in \mathbb{R}^d$$ per layer". Block AttnRes matches "the loss of a baseline trained with 1.25× more compute".
>
> **What it means:**
>
> It is the move of the whole series, made over depth: from adding everything to choosing with softmax. The block version groups layers to save memory. Kimi K3 uses it: its config sets `attn_res_block_size` to 12.

**A floor under the gate.** Kimi K3 bounds the log of each KDA gate below by −5, as [Gated DeltaNet and KDA](attention-gated-deltanet-and-kda.md#kimi-delta-attention-a-forget-rate-for-every-channel) shows. So the fade alone cannot wipe a channel out in one step.

> [!PAPER] Kimi Team (2026), Kimi K3 · Section 2.1 · page 4
> [![The Kimi K3 paragraph on its hybrid, with each block contains 3 KDA layers followed by 1 Gated MLA layer, giving a 3 to 1 mixing ratio highlighted](/img/attention/papers/p4-k3-hybrid.png)](/img/attention/papers/p4-k3-hybrid.png)
>
> **What it says:** "Each block contains 3 KDA layers followed by 1 Gated MLA layer, giving a 3:1 mixing ratio." An extra Gated MLA layer at the end makes sure "that the final layer always performs global attention".
>
> **What it means:**
>
> That gives 23 blocks of 4 layers plus one, 93 layers: 69 KDA and 24 MLA, as in the config and the table above.

## How to choose

{{SK:a4_choose|In short: four questions. Short texts: GQA or MLA. Long texts with little memory: windows. A million tokens for many users: linear or sparse. Exact details far back: keep full layers.}}

A few honest rules, from the numbers of this section:

- **For short texts, keep plain attention.** GQA or MLA is simple, well supported, and fast. At 4,096 tokens, my attention step was faster than the Gated DeltaNet step (0.097 against 0.180 ms); at 16,384 it was slower.
- **For long texts on little memory, use windows with a few global layers.** The saving is large and the design is well tested, from Gemma to gpt-oss.
- **For a million tokens and many users, mix.** Three linear layers to one attention layer cut Kimi Linear's memory per token by 74%, and made the core of a step at 262,144 tokens 3.7 times faster in my count for Qwen3-Next. Sparse attention cuts the tokens read per step, not the cache, in DeepSeek-V3.2 and MiniMax-M3.
- **Keep some full layers when exact lookups matter.** Linear attention alone failed at recall, in Zoology, in MiniMax-01 and in my small test (78% at 256 facts).
- **Test at the size you ship.** MiniMax's small hybrids looked fine; the large one had "clear deficits in complex, multi-hop reasoning tasks".

## The whole series in one table

| Idea | Page | What it cuts | Used by |
|---|---|---|---|
| Multi-head attention | [Self-attention](attention-1-self-attention.md) | nothing, it is the baseline | GPT-2, Llama 2 7B |
| MQA and GQA | [Grouped-query attention](attention-gqa.md) | the cache: fewer key/value heads | Llama 3, Qwen3, GLM-4.5 |
| MLA | [MLA](attention-mla.md) | the cache: one compressed note | DeepSeek-V3, Kimi K2, GLM-5 |
| Sliding window | [Sliding windows](attention-3-sliding-window-sparse.md) | the tokens looked at, and the cache | Gemma 3 and 4, gpt-oss, Olmo 3 |
| DeepSeek Sparse Attention | [DSA](attention-sparse-attention-dsa.md) | the tokens looked at | DeepSeek-V3.2, GLM-5, Mistral Large 4 |
| Compressed and shared caches | [The sparse family](attention-the-sparse-family.md) | the entries per token and per layer | DeepSeek-V4 and V4.1 |
| Linear attention | [Linear attention](attention-4-linear-hybrid.md) | the list itself | MiniMax-01 and M1 |
| Gated DeltaNet, KDA | [Gated DeltaNet and KDA](attention-gated-deltanet-and-kda.md) | the list itself, with better writing | Qwen3-Next to Qwen4, Kimi Linear, Kimi K3 |
| Mamba-2 | [State-space models](attention-state-space-models.md) | the list itself | Nemotron-H, Nemotron 3, Granite 4.0-H |
| Gated attention | [Three small models](attention-three-small-models.md) | attention sinks | Qwen3-Next, Kimi K3 |

**When does which one help?** Long documents, long chains of reasoning and many users on one GPU gain most from a fixed memory. Finding one exact detail among many, far back in a text, still works best with attention.

## Summary of the whole section

- **Attention** compares every query with every key and mixes the values by softmax. For a whole text its cost grows with the square of the length; each new token reads a cache that grows with the length.
- **Position** enters through RoPE, which turns queries and keys, and some models now leave it out in a few layers.
- **Smaller caches** come from fewer key/value heads (GQA), one compressed note (MLA), or one entry for many tokens and layers (DeepSeek-V4).
- **Fewer tokens** come from windows, with a few global layers and an attention sink, or from sparse reading with a small indexer.
- **No list at all** comes from linear attention: one matrix of fixed size, $$S_t = S_{t-1} + v_t k_t^\top$$, plus a running sum for the division.
- A fixed memory blurs: with random keys, the error is about $$\sqrt{(n-1)/d}$$. The **delta rule** corrects, and a **forget gate** fades. Gated DeltaNet and KDA do both, and Mamba-2 turned out to be adding with a gate, without the correction.
- **Hybrids** keep one attention layer in four or eight. In 2026 that is the design of the largest open models of Qwen and Moonshot, while MiniMax and IBM went back.
- Memory per token fell from 327,680 bytes (Llama 3.3 70B) to 24,576 (Qwen3-Next) and 890 (DeepSeek-V4.1-Flash).

In 2014, attention began as "let the decoder look back at every word". Some of the newest models look back in only a few layers, and carry the rest in memories that never grow.

<details>
<summary>Run it yourself</summary>

- [`code/attention/part4_models.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part4_models.py): the 30 rows with their sources, the formulas and the check against the config files. Give it a folder with the downloaded `config.json` files, named like `Qwen_Qwen3-Next-80B-A3B-Instruct.json`, to run the check.

</details>

**Next:** the section has used many equations along the way. [Scores and softmax](attention-maths-scores-and-softmax.md) starts the maths from the beginning, one step at a time.

## References

1. Model configurations and code, as linked in the table: Hugging Face model pages of Qwen, Moonshot AI, Z.ai, MiniMax, Mistral AI, DeepSeek, Google, OpenAI, Ai2, Xiaomi, IBM, AI21 and NVIDIA; Meta's [`llama-models`](https://github.com/meta-llama/llama-models) and Google DeepMind's [`gemma`](https://github.com/google-deepmind/gemma) repositories.
2. Gemma Team. [*Gemma 4 Technical Report*](https://arxiv.org/abs/2607.02770). 2026.
3. Kimi Team. [*Attention Residuals*](https://arxiv.org/abs/2603.15031). 2026.
4. Kimi Team. [*Kimi K3: Open Frontier Intelligence*](https://arxiv.org/abs/2607.24653). 2026.
5. MiniMax. [*MiniMax-M4: Scaling Model Intelligence Under Compute Constraints*](https://arxiv.org/abs/2612.11484). 2026.
6. MiniMax. [*Why did M2 end up as a full attention model?*](https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model) Hugging Face blog, 2025.
7. DeepSeek-AI. [*DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*](https://arxiv.org/abs/2606.19348). 2026.
8. Meta. [Llama 4 model card](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md). 2025.
9. Model card of [GLM-5.4](https://huggingface.co/zai-org/GLM-5.4).
