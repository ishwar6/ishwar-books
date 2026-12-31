---
title: "Attention, Part 4: Linear Attention, Gated DeltaNet and Hybrid Models"
description: "Replace the list of keys and values that grows for ever with a memory of fixed size. Linear attention, the delta rule, forget gates, Gated DeltaNet, Kimi Delta Attention and the hybrid models, with every equation worked by hand and small models trained side by side."
date: 2026-10-04
tags: [attention, linear-attention, gated-deltanet, llm]
series: "Attention, From the Ground Up"
series_part: 4
motif: waves
accent: "#9b8cff"
---

Qwen3-Next can read 262,144 tokens. How much memory does it need to remember what it has read?

In 12 of its 48 layers, it keeps a **list** that grows with every token, as in the earlier parts. At full length, those 12 lists take 6 GiB.

The other 36 layers do something else. Each keeps a small **table of numbers** for every head. The numbers change while the model reads, but the table never grows. All of them together take **36 MiB**. Lists in the same layers would take **18 GiB**, 512 times more. (All of this is with 2 bytes per number.)

A small table must lose something. It can mix up facts. This page shows how it works, what it loses, and how today's models repair it.

{{SK:a4_map|The path of this page. The five stops are the main idea. The three boxes at the bottom go deeper.}}

> [!TIP] The whole idea in one minute
> Normal attention keeps a **list**: one key and one value for every token. **Linear attention** removes softmax. Then all pairs can be added into **one small matrix** that never grows.
>
> But facts in one matrix blur, and adding cannot replace an old fact. Two repairs help. The **delta rule** writes only the difference between the old and the new. A **forget gate** lets old facts fade. And because exact lookups stay hard, real models keep a few layers of normal attention.

[Part 2](attention-2-mqa-gqa-mla.md) stored less for each token, and [Part 3](attention-3-sliding-window-sparse.md) looked at fewer tokens. Both kept the list. This part removes it.

## Linear attention: remove softmax, get a fixed-size memory

Look at the formula of attention once more, without the mask and the division:

$$
\text{output} = \operatorname{softmax}\!\left(QK^\top\right) V
$$

$$Q$$, $$K$$ and $$V$$ hold the queries, keys and values of all $$T$$ tokens, one per row. Softmax stands **between** $$QK^\top$$ and $$V$$. So every query needs its own score with every key, and the work grows with the square of the length. (Good GPU code does it in small blocks and never stores the whole grid. The work stays the same.)

Without softmax, there are only multiplications, and there the brackets can move:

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

$$
o_t = \frac{\sum_{i \le t} \big(\phi(q_t) \cdot \phi(k_i)\big)\, v_i}{\sum_{i \le t} \phi(q_t) \cdot \phi(k_i)}
$$

$$q_t$$ is the query of the current token. $$k_i$$ and $$v_i$$ are the key and value of token $$i$$. The product $$\phi(q_t) \cdot \phi(k_i)$$ is the score. The lower line divides by the sum of all scores, so the shares add up to 1.

This is a new scoring rule, so the answers change. Take a query of 1, keys 0 and 1, and values 3 and 6.

- **Softmax:** the scores are $$e^0 = 1$$ and $$e^1 = 2.72$$. The output is (1 × 3 + 2.72 × 6) ÷ 3.72 = **5.19**.
- **Linear:** $$\phi$$ gives 2 for the query, and 1 and 2 for the keys. The scores are 2 and 4. The output is (2 × 3 + 4 × 6) ÷ 6 = **5**.

A model must be trained with the new rule. You cannot swap it into a finished one.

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

$$
\begin{aligned}
S_t &= S_{t-1} + \phi(k_t)\, v_t^\top \\
z_t &= z_{t-1} + \phi(k_t)
\end{aligned}
$$

Every step costs the same, and no list grows. A network that reads step by step and carries a state of fixed size is a **recurrent network**, an RNN. In [Part 1](attention-1-self-attention.md), attention replaced those. Here they come back in a new form.

{{SCENE:attn_fold|Every word makes a square of numbers, key times value, and adds it to the memory on the right. The list on the left gets a new row each time. Change to 24 words: the list becomes long, and the memory only becomes fuller.}}

> [!PAPER] Katharopoulos et al. (2020), Transformers are RNNs · Section 3.2 · page 3
> [![Equations 5 and 6 of the Transformers are RNNs paper: linear attention, and the regrouping that computes phi of K transposed times V once and reuses it for every query](/img/attention/papers/kath-linearized.png)](/img/attention/papers/kath-linearized.png)
>
> **What it says:** Equation (6) is the bracket move: $$(\phi(Q)\phi(K)^T)V = \phi(Q)(\phi(K)^T V)$$. Softmax attention costs $$O(N^2)$$, but the linear version is $$O(N)$$ because the sums over keys can be computed "once and reuse[d] for every query".
>
> **What it means:**
>
> $$N$$ is the number of tokens. $$O(N^2)$$ means that twice the text costs four times as much, and $$O(N)$$ means twice as much.
>
> Equation (6) is the move of the brackets. Everything else on this page starts from it.

The paper also counts the multiplications. With $$N$$ tokens, keys of length $$D$$ and values of length $$M$$:

$$
\begin{aligned}
\text{softmax attention:} &\quad O\big(N^2 \max(D, M)\big) \\
\text{linear attention:} &\quad O\big(N\,D\,M\big)
\end{aligned}
$$

$$N^2$$ counts all pairs of tokens. $$D\,M$$ is the size of the memory that each token updates. Now count the multiplications for 1,000 tokens and $$D = M = 16$$. Scores and mix of softmax attention take 2 × 1,000² × 16 = 32 million. Writing and reading the memory takes 2 × 1,000 × 16 × 16 = 512,000.

### Proof: the two forms give the same answer

```python
def linear_attention_parallel(q, k, v):
    """Like causal attention, but exp(q.k) is replaced by phi(q).phi(k), and there is no softmax."""
    Q, K = phi(q), phi(k)
    scores = (Q @ K.T).tril()                                  # (T, T), future set to 0
    return (scores @ v) / scores.sum(-1, keepdim=True)


def linear_attention_recurrent(q, k, v):
    """The same thing as an RNN: a fixed-size state S (d_k x d_v) and a normaliser z (d_k)."""
    S = torch.zeros(k.shape[-1], v.shape[-1], dtype=q.dtype)
    z = torch.zeros(k.shape[-1], dtype=q.dtype)
    out = []
    for t in range(q.shape[0]):
        S = S + torch.outer(phi(k[t]), v[t])                   # write: add this token's key-value pair
        z = z + phi(k[t])
        out.append((phi(q[t]) @ S) / (phi(q[t]) @ z))          # read: one small matrix-vector product
    return torch.stack(out)
```

For 200 random tokens, the two outputs differ by at most $$4.4 \times 10^{-16}$$, which is rounding. The second form keeps 16 × 16 + 16 = **272 numbers**, for 200 tokens or for 200,000.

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
> A model that writes may use only earlier tokens. Each new token adds one term to the sums, so they can be kept as running totals.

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

## The catch: a fixed-size memory gets confused

A list keeps every fact apart. A matrix adds them all together, and then they blur.

What happens when two facts share one memory? To see it clearly, use a simpler version for a while. The keys stay as they are (no $$\phi$$), and there is no division. Also turn the memory on its side, as the papers below do: now each **column** belongs to one number of the key.

Writing a fact adds $$v\,k^\top$$ to the memory. Reading multiplies the memory by a key:

$$
S = \sum_j v_j\, k_j^\top
$$

$$
S\,k_i = \underbrace{v_i\,(k_i \cdot k_i)}_{\text{the fact you want}} + \underbrace{\sum_{j \ne i} v_j\,(k_j \cdot k_i)}_{\text{a bit of every other fact}}
$$

$$k_j \cdot k_i$$ says how much two keys point in the same direction. If it is 0, nothing leaks. By hand: fact A has the key (1, 0) and the value 10. Fact B has the key (0.6, 0.8) and the value 5. Asking for A gives 10 × 1 + 5 × 0.6 = **13**, and not 10.

{{SK:a4_confused|In short: when two keys overlap, asking for one fact brings back a part of the other.}}

Keys of $$d$$ numbers have only $$d$$ directions at right angles. After about $$d$$ facts, some overlap cannot be avoided.

How bad does it get? Take $$n$$ keys of length 1 that point in random directions, and random values of about the same size. Two things decide the error:

- The product of two such keys is 0 on average, and its square is $$1/d$$ on average.
- Each of the $$n - 1$$ other facts leaks in with such a factor, in a random direction. So their *squares* add up.

Call the unwanted part $$\epsilon$$. Then on average

$$
\frac{\lVert \epsilon \rVert^2}{\lVert v_i \rVert^2} \approx \frac{n - 1}{d}
$$

$$
\text{relative error} \approx \sqrt{\frac{n - 1}{d}}
$$

With $$d = 64$$ and 16 facts, that is √(15 ÷ 64) = 0.48. With 64 facts it is 0.99: the error is as large as the fact.

I tested it with random facts in a memory of 64 × 64 numbers. For each fact, I divided the length of the error by the length of the true value, and took the average. The measured errors are 0.49 and 1.00.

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
> This is a main reason why the models later on this page keep a few attention layers.

There is a second problem. Adding can never **replace** a fact. I wrote x = 1, then y = 7, then x = 5, with keys at right angles, and asked for x. The answer was 1 + 5 = **6**. (Divide by the two matching writes, and you get their average, 3. That is wrong too.)

## The delta rule: write by correcting

The repair is old. Widrow and Hoff used it in 1960, and Schlag et al. brought it to transformers in 2021. Before you write, look at what the memory says now. Then write only the difference.

{{SK:a4_delta|In short: adding puts the new value on top of the old one. Correcting writes only the gap between them.}}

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

## Forget gates: clearing out old memories

The delta rule changes what is stored under one key. But when a text moves to a new topic, a lot should go at once. For that there is a **forget gate**: one number $$\alpha_t$$ between 0 and 1 that multiplies the whole memory at every step.

$$
S_t = \alpha_t\, S_{t-1} + v_t k_t^\top, \qquad o_t = S_t\, q_t
$$

The first part writes, and the second part reads with the query $$q_t$$. This is how the Gated DeltaNet paper writes **Mamba-2** (2024), another well-known design. With $$\alpha_t = 1$$ everything stays. With $$\alpha_t = 0$$ all old facts are gone, and only the new one is left.

If the gate has the same value for $$n$$ steps, a fact keeps this part of its strength:

$$
\text{what is left} = \alpha^{n}
$$

With $$\alpha = 0.9$$, a fact has 0.9¹⁰ = 0.35 left after 10 tokens, and almost nothing after 50. With $$\alpha = 0.999$$ it still has 0.61 after 500 tokens.

{{FIG:p4_fade|How much of a stored fact is left after more tokens, for three values of the gate. A small change of the gate makes a large difference.}}

The gate is computed **from the token itself**. So a model can keep it near 1 inside a paragraph and drop it when the topic changes.

## Gated DeltaNet: correct AND forget

A gate is good at forgetting *everything a little*. The delta rule is good at changing *what one key says*. **Gated DeltaNet** (Yang, Kautz and Hatamizadeh, ICLR 2025) uses both:

$$
\begin{aligned}
S_t &= \alpha_t\, S_{t-1}\big(I - \beta_t\, k_t k_t^\top\big) + \beta_t\, v_t k_t^\top \\
o_t &= S_t\, q_t
\end{aligned}
$$

All symbols are the same as above. With $$\alpha_t = 1$$ it is the delta rule. With $$\beta_t = 0$$ it only forgets.

By hand: the memory holds 4 at some key. The new value there is 10, and both gates are 0.5. First forget: 4 becomes 2. The gap to the new value is 10 − 2 = 8. Write half of it: 2 + 4 = **6**. The formula says the same: 0.5 × 4 × (1 − 0.5) + 0.5 × 10 = 1 + 5 = 6.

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
    S = torch.zeros(H, v.shape[-1], dk, dtype=q.dtype)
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

The `transformers` library has two versions of this rule for Qwen3-Next. One goes step by step, and one works on blocks of 64 tokens. On random inputs with 4 heads and 256 tokens, my outputs differ from them by at most $$3.0 \times 10^{-8}$$ and $$2.3 \times 10^{-7}$$. That is the rounding of 32-bit numbers. So the equation above really is what runs inside that model.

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

> [!PAPER] Gated Delta Networks · Section 3.3 · page 7, Figure 1
> [![Figure 1 of the Gated DeltaNet paper: hybrid layer stacks H1 and H2 with sliding window attention and Mamba2, and the block design with linear projections, short convolutions, L2 norm, the gated delta rule, a norm and an output gate](/img/attention/papers/gdn-figure1.png)](/img/attention/papers/gdn-figure1.png)
>
> **What it says:** Queries and keys go through a linear projection, a short convolution ("Conv"), SiLU and L2 normalisation; values through a projection, convolution and SiLU; $$\alpha$$ and $$\beta$$ through their own small projections. The memory update is the "Gated Delta Rule" box, followed by a norm and an output gate ($$\otimes$$).
>
> **What it means:**
>
> On the right is the block that Qwen3-Next uses. On the left, the authors already mix it with attention layers. So hybrids were part of the plan from the start.

<figure class="fig paper"><img src="/img/attention/paper-eq-mamba2.png" width="254" alt="Equation from the Gated DeltaNet paper: S t equals alpha t times S t minus 1 plus v t k t transposed, and o t equals S t q t" loading="lazy" /><figcaption>Mamba-2 as linear attention with a forget gate, as printed in the Gated DeltaNet paper (Section 2).</figcaption></figure>

</details>

## Hybrid models: a few attention layers keep recall sharp

Even with both repairs, a small matrix cannot hold every detail of a long text. A list can. So the models of today use **both**: mostly layers with a fixed memory, and a few layers of normal attention.

{{SK:a4_hybrid|In short: three layers with a fixed memory, then one layer with a list. The memories take almost no space, and the few lists keep the exact details.}}

| Model | Layers with a fixed memory | Layers with attention |
|---|---|---|
| **Qwen3-Next-80B** | 36 × Gated DeltaNet | 12 × gated attention |
| **Kimi Linear 48B** | 20 × Kimi Delta Attention | 7 × MLA ([Part 2](attention-2-mqa-gqa-mla.md)) |
| **Nemotron-H-8B** | 24 × Mamba-2 | 4 × attention, and 24 layers without either |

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
> NoPE means "no position encoding". The attention layers of Kimi Linear do not use RoPE at all. The memory layers read the tokens in order, so they already know what came first.

### How much memory does the hybrid save?

$$
\begin{aligned}
\text{memory} = {} & \underbrace{L_{\text{attn}} \times 2 \times H_{kv} \times d_h \times n \times b_{\text{list}}}_{\text{attention layers: grows}} \\
& + \underbrace{L_{\text{mem}} \times H \times d_k \times d_v \times b_{\text{mem}}}_{\text{memory layers: fixed}}
\end{aligned}
$$

$$L_{\text{attn}}$$ and $$L_{\text{mem}}$$ count the two kinds of layers. $$n$$ is the number of tokens. $$b_{\text{list}}$$ and $$b_{\text{mem}}$$ are the bytes per number in the list and in the memory. An attention layer has $$H_{kv}$$ key/value heads of size $$d_h$$. A memory layer has $$H$$ heads, each with a matrix of $$d_v \times d_k$$ numbers.

For Qwen3-Next at 262,144 tokens, with 2 bytes per number:

- **Attention:** 12 layers × 2 × 2 heads × 256 × 262,144 × 2 bytes = **6 GiB**. With 48 such layers it would be 24 GiB.
- **Memory:** 36 layers × 32 heads × 128 × 128 × 2 bytes = **36 MiB**.

This counts the memories only, in 16-bit numbers. The `transformers` library keeps them in 32 bits, which makes 72 MiB. A small buffer for the short convolutions comes on top. None of that grows with the text.

When does the table become the smaller one? One attention layer adds 2 × 2 × 256 × 2 = 2,048 bytes per token. One memory layer takes 1 MiB in 16-bit numbers. So they are equal at **512 tokens**, and after that the list is larger. With a 32-bit memory it is 1,024 tokens.

{{FIG:p4_memory|Memory for one chat in Qwen3-Next-80B. Orange: if all 48 layers were attention. Blue: the real hybrid, with 2 bytes per number.}}

Kimi Linear uses MLA in its attention layers. With compressed notes, each of them stores (512 + 64) × 2 = 1,152 bytes per token. (That formula is from Part 2, and the serving program must support it. The model's own Python code stores full keys and values, 20,480 bytes.)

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

**That is the main idea.** Pack the past into a small matrix, write by correcting, forget on purpose, and keep a few lists for exact lookups. The next sections look closer at the parts, and test them.

## What it brings: speed

A memory layer does one update of the same size for every token. An attention layer reads its whole list. I timed the core of one step on an Apple M5 Pro GPU, with the real shapes of Qwen3-Next. For attention that is scores, softmax and mix. For Gated DeltaNet it is forget, correct and read. The matrices, gates and convolutions around the core are left out:

{{FIG:p4_decode|Time for the core of one step. Attention grows with the length. The step of Gated DeltaNet stays at 0.18 ms.}}

| Tokens so far | Attention | Gated DeltaNet |
|---|---|---|
| 4,096 | **0.097 ms** | 0.180 ms |
| 16,384 | 0.284 ms | **0.181 ms** |
| 65,536 | 1.238 ms | **0.180 ms** |
| 262,144 | 5.831 ms | **0.180 ms** |

For a short chat, attention is **faster**. A memory of 32 × 128 × 128 numbers is not tiny, and my code runs in several small steps. Somewhere between 4,096 and 16,384 tokens the memory starts to win. At 262,144 tokens its core is 32 times faster.

A whole model gains less. Count only these cores, for 48 layers at that length. With attention everywhere they take 48 × 5.831 = 280 ms. In the hybrid they take 12 × 5.831 + 36 × 0.180 = 76 ms, so it is 3.7 times faster. The 12 attention layers now take most of the time. The rest of the model takes the same time in both.

The makers of the models report the same shape:

> [!PAPER] Kimi Linear · Abstract and Section 5 · page 1, Figure 1
> [![Figure 1 of the Kimi Linear paper: performance against decoding acceleration for Kimi Linear, GDN-H and MLA, and time per output token against decoding length up to 1 million tokens](/img/attention/papers/kimi-figure1.png)](/img/attention/papers/kimi-figure1.png)
>
> **What it says:** (a) On long-context tests (RULER at 128K) Kimi Linear scores highest (84.3) while decoding about 4 times faster than MLA. (b) Time per output token: at 1 million tokens, Kimi Linear takes 1.84 ms against 11.48 ms for MLA, "6.3× faster".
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

## Kimi Delta Attention: a forget rate for every channel

In Gated DeltaNet, the gate is **one number per head**. The whole memory of a head fades at the same speed. Kimi Delta Attention (**KDA**, Moonshot AI, 2025) gives every channel of the key its own speed:

$$
\begin{aligned}
\tilde{S}_t &= S_{t-1}\, \operatorname{Diag}(\alpha_t) \\
S_t &= \tilde{S}_t + \beta_t\, \big(v_t - \tilde{S}_t\, k_t\big)\, k_t^\top \\
o_t &= S_t\, q_t
\end{aligned}
$$

First forget, then correct, then read. $$\tilde{S}_t$$ is the memory after forgetting. The new thing is that $$\alpha_t$$ is now a vector, with one number for each number of the key. $$\operatorname{Diag}(\alpha_t)$$ is a matrix with these numbers on the diagonal and zeros elsewhere. It scales every **column** of the memory on its own:

$$
\big(S_{t-1}\, \operatorname{Diag}(\alpha_t)\big)_{ij} = (S_{t-1})_{ij} \cdot \alpha_{t,j}
$$

Here $$j$$ is the key channel and $$i$$ the value channel. By hand, with one value channel: two columns hold 10 and 10, and the gates are 0.9 and 0.1. After forgetting they hold 9 and 1. With one gate of 0.5 for the head, both would hold 5.

Then comes the correction, as before. Say that the key is (1, 0), the new value is 5 and $$\beta$$ is 0.5. The first column says 9, so the gap is −4, and it becomes 9 − 2 = 7. The second column stays 1. A query (1, 0) now reads 7.

(The paper prints the same rule with the memory turned the other way, one *row* for each key channel. You can see it below.)

So one part of a head can hold **long-lived** facts while another part is a scratch pad.

> [!QUOTE] Kimi Linear paper
> "While GDN, similar to Mamba2, employs a coarse head-wise forget gate, KDA introduces a channel-wise variant in which each feature dimension maintains an independent forgetting rate"
>
> Source: [Kimi Team, 2025](https://arxiv.org/abs/2510.26692)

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

## Gated attention: a small fix for softmax attention

The few attention layers in a hybrid can be improved too. [Part 3](attention-3-sliding-window-sparse.md#attention-sinks-strike-again-a-real-experiment) showed the **attention sink**. The shares of softmax must add up to 1. So a head with nothing to say must still put its attention somewhere, and in many trained models that is the first token.

A paper from the Qwen team (2025) gives such a head a better way out. It can turn its own output down, number by number:

$$
Y' = Y \odot \sigma(X W_\theta)
$$

$$Y$$ is the normal output of a head, and $$X$$ holds the vectors that enter the layer. $$W_\theta$$ is a new learned matrix. $$\sigma$$ is the sigmoid from above, so each gate lies between 0 and 1. $$\odot$$ means "multiply number by number". By hand: an output of (4, −2) with gates of 0.95 and 0.05 becomes (3.8, −0.1).

{{SK:a4_gate|In short: a gate between 0 and 1 multiplies the output of each head. A head with nothing to say closes all of them.}}

> [!PAPER] Gated Attention for LLMs · Section 4 · page 3, Figure 2
> [![Figure 2 of the gated attention paper: share of attention on the first token per layer, about 47% on average without the gate and about 5% with it, plus attention maps of layers 21 and 23](/img/attention/papers/ga-figure2.png)](/img/attention/papers/ga-figure2.png)
>
> **What it says:** Without the gate, "an average of 46.7% of attention scores across layers" go to the first token, and layer 21 puts 83% there (the bright left column). With the gate this drops to 4.8% on average, and layer 21 to 4%.
>
> **What it means:**
>
> The bright column on the left of a map is the attention sink. With the gate it is almost gone. A model without a sink leans much less on its first token, which helps with long texts and windows.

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

## Every rule as "learning while reading"

There is one view that joins all these memories. After each token, ask how wrong the memory is for the key that just came:

$$
\mathcal{L}_t(S) = \tfrac{1}{2}\,\big\lVert S\,k_t - v_t \big\rVert^2
$$

$$S k_t$$ is what the memory says, and $$v_t$$ is what it should say. The double bars mean the length of a vector, so this is half of the squared error. Its slope with respect to $$S$$ is $$(S k_t - v_t)\,k_t^\top$$. Now take one step downhill with the step size $$\beta_t$$:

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

For the delta rule, only the target changes. Instead of the new value $$v_t$$, ask the memory to fit the scaled gap $$u_t$$:

$$
u_t = \beta_t\, (v_t - S_{t-1} k_t)
$$

$$
\begin{aligned}
S_t = \arg\min_S \; & \lVert S - S_{t-1} \rVert_F^2 \\
& - 2\,\langle S\,k_t,\; u_t \rangle
\end{aligned}
$$

The same step gives $$S = S_{t-1} + u_t\, k_t^\top$$, which is the delta rule. The only difference between the two designs is what the memory is asked to fit.

<details>
<summary>The whole family in one table</summary>

> [!PAPER] Gated Delta Networks · Section 2 · page 5, Table 1
> [![Table 1 of the Gated DeltaNet paper: the online learning objective and the resulting online update for linear attention, Mamba2, Longhorn, DeltaNet and Gated DeltaNet](/img/attention/papers/gdn-table1.png)](/img/attention/papers/gdn-table1.png)
>
> **What it says:** Linear attention (LA) and Mamba2 just add $$v_t k_t^\top$$ (Mamba2 first multiplies the old memory by $$\alpha_t$$). DeltaNet and Gated DeltaNet subtract the part of the old memory along $$k_t$$ first, the $$(I - \beta_t k_t k_t^\top)$$ factor. Gated DeltaNet is the only row with both $$\alpha_t$$ and $$\beta_t$$.
>
> **What it means:**
>
> Read down the column "Online Update", and you have this page in five lines.

<figure class="fig paper"><img src="/img/attention/paper-eq-delta-gradient.png" width="411" alt="Equation from the Kimi Linear paper: S t equals S t minus 1 minus beta t times the gradient of L t, which equals I minus beta t k t k t transposed, times S t minus 1, plus beta t k t v t transposed" loading="lazy" /><figcaption>The delta rule as one step of gradient descent, as printed in the Kimi Linear paper (Section 2).</figcaption></figure>

</details>

## Experiment: three small models, one difference

I trained three small models to test two changes to ordinary attention. One replaces softmax with the positive scores of the first section. The other adds the output gate. Everything else is the same:

| Model | Its 4 layers |
|---|---|
| Softmax attention | normal attention with RoPE |
| Gated attention | the same, plus the output gate |
| Linear attention | linear attention with $$\phi = \operatorname{elu} + 1$$ |

Each has 4 layers, width 256 and 4 heads. The data, the order of the data, the optimizer and the number of steps are the same. The match is not perfect: the linear model has no RoPE, and the gate adds 8% more weights.

The linear model runs here in its first form, with the full grid of scores. So this test compares how well the models *learn* and *remember*. It says nothing about speed or memory.

> [!NOTE] Not in this test: Gated DeltaNet and hybrids
> The script can also train a Gated DeltaNet model and a hybrid. The reference code for them is plain PyTorch with a loop, because the fast kernels that I had were not made for a Mac. After an hour on an Apple M5 Pro those runs were not finished, so they are not in the results.

### Result 1: predicting text

Here the models have 3.3 to 3.5 million weights. Each model read six public-domain books byte by byte and learned to predict the next byte, for 1,500 steps of 32 × 256 bytes. The test is a book it never saw, *The Adventures of Tom Sawyer*. The score is **bits per byte**:

$$
\text{bits per byte} = -\frac{1}{N} \sum_{t=1}^{N} \log_2 p_t
$$

$$N$$ is the number of bytes, and $$p_t$$ is the probability that the model gave to the byte that really came. Lower is better. For two bytes with $$\tfrac{1}{2}$$ and $$\tfrac{1}{8}$$, it is (1 + 3) ÷ 2 = 2 bits. A model that knows nothing needs 8.

{{FIG:p4_lm|Bits per byte on a book that no model saw in training. Lower is better.}}

| Model | Bits per byte |
|---|---|
| Softmax attention | 1.994 |
| Gated attention | **1.989** |
| Linear attention | 2.267 |

Linear attention needs about 14% more bits. Gated attention is a little better than softmax, as the paper reports. But the gap is tiny, and with one run for each model I do not call it a win.

### Result 2: recall

Can a model remember a fact and give it back when asked? Show it two facts, *x = 5* and *y = 7*. Then ask for *y*, and then for *x*. The right answers are 7 and 5.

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
> - **The same start, 6,000 steps:** gated attention gets at least 99.99% at every size.
>
> So the design *can* learn the task. Why the first run failed, these tests do not show. One run is therefore **not enough** to rank softmax against gated attention.
>
> The same caution holds for linear attention, which I trained only once. Its slow decline fits the capacity test above, but it is no proof.

### Result 3: attention sinks

Does the gate remove the sink here too? I measured the attention on the first token in both models. In one batch of test text it was below 0.3% in every layer, with and without the gate, as an average over the heads. **On average, these small models show no sink**, so there was nothing to remove. I did not look at single heads or at other places. This test can neither confirm nor refute the result of the paper.

## The whole series in one table

| Idea | Part | What it cuts | Used by |
|---|---|---|---|
| Multi-head attention | [1](attention-1-self-attention.md) | nothing, it is the baseline | GPT-2, Llama 2 7B |
| MQA and GQA | [2](attention-2-mqa-gqa-mla.md) | the cache: fewer key/value heads | Llama 3, Qwen2.5, Gemma 3 |
| MLA | 2 | the cache: one compressed note | DeepSeek-V3, Kimi K2 |
| Sliding window | [3](attention-3-sliding-window-sparse.md) | the tokens looked at, and the cache | Gemma 2 and 3, gpt-oss |
| DeepSeek Sparse Attention | 3 | the tokens looked at | DeepSeek-V3.2 |
| Mamba-2 | 4 | the list itself | Nemotron-H |
| Gated DeltaNet, KDA | 4 | the list itself, with better writing | Qwen3-Next, Kimi Linear |
| Gated attention | 4 | attention sinks | Qwen3-Next |

**When does which one help?** Long documents, long chains of reasoning and many users on one GPU gain most from a fixed memory. Finding one exact detail among many, far back in a text, still works best with attention.

## Summary

- **Linear attention** replaces softmax with $$\phi(q) \cdot \phi(k)$$. Then the brackets can move, and the past fits into one matrix, $$S_t = S_{t-1} + \phi(k_t)\, v_t^\top$$, and one vector for the division, $$z_t = z_{t-1} + \phi(k_t)$$.
- A fixed memory **gets confused**. With $$n$$ random facts and keys of length $$d$$, the error is about $$\sqrt{(n-1)/d}$$.
- The **delta rule** writes only the gap between old and new. It is one step of gradient descent for every token.
- A **forget gate** multiplies the memory by $$\alpha_t$$, so old facts fade.
- **Gated DeltaNet** does both, and **KDA** gives every channel its own gate. The core of one step took 0.18 ms at any length, against 5.8 ms for attention at 262,144 tokens.
- **Hybrids** keep a few attention layers for exact recall: 12 of 48 in Qwen3-Next, 7 of 27 in Kimi Linear, 4 of 52 in Nemotron-H-8B.
- In my small models, linear attention needed 14% more bits per byte, and its recall fell to 78% with 256 facts. Softmax attention stayed above 99.9%.

That is the end of the series. In 2014, attention began as "let the decoder look back at every word". Some of the newest models look back in only a few layers, and carry the rest in memories that never grow.

<details>
<summary>Run it yourself, and the output of both scripts</summary>

- [`code/attention/part4_linear.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part4_linear.py): both forms of linear attention, the memory tests, the gates, the check against the code of Qwen3-Next, memory and timing. It runs in about a minute.
- [`code/attention/part4_train.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part4_train.py): the small models. `SEED=1` changes the random start, and `RECALL_ONLY=1` skips the books, as in the extra tests. It can also train `gdn` and `hybrid`, but very slowly. Give each extra run its own `OUT` file, or it replaces the first result.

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

## References

1. A. Katharopoulos, A. Vyas, N. Pappas, F. Fleuret. [*Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*](https://arxiv.org/abs/2006.16236). ICML 2020.
2. I. Schlag, K. Irie, J. Schmidhuber. [*Linear Transformers Are Secretly Fast Weight Programmers*](https://arxiv.org/abs/2102.11174). ICML 2021.
3. S. Yang, B. Wang, Y. Zhang, Y. Shen, Y. Kim. [*Parallelizing Linear Transformers with the Delta Rule over Sequence Length*](https://arxiv.org/abs/2406.06484). NeurIPS 2024.
4. T. Dao, A. Gu. [*Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*](https://arxiv.org/abs/2405.21060) (Mamba-2). ICML 2024.
5. S. Yang, J. Kautz, A. Hatamizadeh. [*Gated Delta Networks: Improving Mamba2 with Delta Rule*](https://arxiv.org/abs/2412.06464). ICLR 2025.
6. Z. Qiu et al. [*Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free*](https://arxiv.org/abs/2505.06708). 2025.
7. Kimi Team. [*Kimi Linear: An Expressive, Efficient Attention Architecture*](https://arxiv.org/abs/2510.26692). 2025.
8. NVIDIA. [*Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models*](https://arxiv.org/abs/2504.03624). 2025.
9. S. Arora et al. [*Zoology: Measuring and Improving Recall in Efficient Language Models*](https://arxiv.org/abs/2312.04927). 2023.
10. Model configurations: [Qwen3-Next-80B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct), [Kimi-Linear-48B-A3B-Instruct](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct), [Nemotron-H-8B-Base-8K](https://huggingface.co/nvidia/Nemotron-H-8B-Base-8K). Qwen3-Next code: Hugging Face `transformers`, `models/qwen3_next/modeling_qwen3_next.py`.
11. Texts: Project Gutenberg books [1342](https://www.gutenberg.org/ebooks/1342), [1661](https://www.gutenberg.org/ebooks/1661), [11](https://www.gutenberg.org/ebooks/11), [84](https://www.gutenberg.org/ebooks/84), [2701](https://www.gutenberg.org/ebooks/2701), [98](https://www.gutenberg.org/ebooks/98) for training and [74](https://www.gutenberg.org/ebooks/74) for testing.
