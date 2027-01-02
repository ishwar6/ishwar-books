---
title: "The KV Cache: What a Model Keeps While It Writes"
label: "Background 1"
order: 1
description: "A language model writes one token at a time, and each time it looks back at all the text so far. We work attention by hand, see why old keys and values never change, and count what it costs to keep them."
covers: "Vaswani et al. (2017) §3.1 and §3.2; attention, the causal mask and the KV cache"
date: 2026-10-19
tags: [vllm, kv-cache, attention, background]
---

A chatbot has written 299 tokens of an answer and now needs token 300. To choose it, the model looks back at the question and at all 299 tokens. Does it compute all 299 again, each time? It does not. It keeps notes on each of them, the **KV cache**, and the new token only looks into these notes.

The vLLM paper is about where to store these notes. This page shows what they are, why they can be kept, and how large they get. [The second background page](vllm-paging.md) shows how a computer hands out memory.

## A model writes one token at a time

A language model does one thing. You give it a piece of text, and it gives back a probability for every possible next token. A **token** is a piece of text: a word, part of a word, or a sign. The model picks one token, adds it to the text, and asks itself again. An answer of 300 tokens takes 300 rounds.

The probability of a whole text is built from these one-step guesses. For a text of tokens $$x_1, x_2, \dots, x_n$$:

$$
P(x_1, \dots, x_n) = P(x_1) \cdot P(x_2 \mid x_1) \cdot P(x_3 \mid x_1, x_2) \cdots P(x_n \mid x_1, \dots, x_{n-1})
$$

Read it left to right. The chance of the whole text is the chance of the first token, times the chance of the second given the first, and so on. The bar $$\mid$$ means "given". Each factor is one round of the model. Suppose the model gives "Four" a chance of 0.01, then "score" after "Four" a chance of 0.5, then "and" after "Four score" a chance of 0.9. The three tokens together get 0.01 × 0.5 × 0.9 = 0.0045.

The point for this paper is in the shape of the formula. Every factor looks back at **all** earlier tokens. The model must know about the whole text so far, every round. The question is what it keeps in memory so that it does not read the whole text again each time.

> [!DEFINITION] Autoregressive
> A model that writes one output at a time and feeds each output back as input for the next one. Language models such as GPT and OPT are autoregressive.

## Attention: a query, keys and values

The part of the model that looks back at earlier tokens is **attention**. The Transformer paper of 2017 describes it in two sentences.

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · §3.2 · pages 3 to 4
> [![The definition of attention, with mapping a query and a set of key-value pairs to an output and weighted sum highlighted](/img/papers/vllm/pb-attn-def.png)](/img/papers/vllm/pb-attn-def.png)
> [![The continuation on the next page, with of the values, compatibility function of the query with the corresponding key highlighted](/img/papers/vllm/pb-attn-def-2.png)](/img/papers/vllm/pb-attn-def-2.png)
>
> **What it says:** attention is "mapping a query and a set of key-value pairs to an output". The output is a "weighted sum of the values", where each weight comes from a "compatibility function of the query with the corresponding key".
>
> **What it means:**
>
> Think of a library. You walk in with a question: that is the **query**. Every book has a label on its spine: that is its **key**. Every book has content: that is its **value**. You compare your question with every label. The books whose labels match best get most of your attention, and you take your answer mostly from them.
>
> In the model, every token makes all three. Each token has a key, which says "this is what I am about", and a value, which says "this is what I contribute". The newest token makes a query, which says "this is what I am looking for". The query is compared with every key. Good matches get large weights. The output is a blend of the values, mixed by those weights.

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · §3.2.1 · page 4
> [![Scaled dot-product attention, with dot products of the query with all keys, divide each by the square root of d_k, and apply a softmax function to obtain the weights on the values highlighted, and equation 1](/img/papers/vllm/pb-attn-eq.png)](/img/papers/vllm/pb-attn-eq.png)
>
> **What it says:** compute "the dot products of the query with all keys, divide each by $$\sqrt{d_k}$$, and apply a softmax function to obtain the weights on the values". In matrix form, equation (1).
>
> **What it means:**
>
> The match between a query and a key is a **dot product**: multiply the two vectors number by number and add the results. Vectors that point the same way give a large number. Dividing by $$\sqrt{d_k}$$, the square root of how many numbers a key has, keeps these numbers in a sensible range for long vectors. The **softmax** then turns the scores into weights that are positive and add up to 1.
>
> The equation packs many queries into a matrix $$Q$$, so a whole text is computed in one go during training. When a model writes, it has one new token, so $$Q$$ is a single row. That single row asks the question. The keys and values of the earlier tokens are already there.

Take one new token with query $$q$$. All tokens so far, the new one included, have keys $$k_j$$ and values $$v_j$$. We write $$d$$ for $$d_k$$. The equation then reads:

$$
o = \sum_{j} a_j v_j, \qquad a_j = \frac{\exp(q \cdot k_j / \sqrt{d})}{\sum_t \exp(q \cdot k_t / \sqrt{d})}
$$

Read it right to left. Take the dot product of the query with key $$j$$, divide by $$\sqrt{d}$$, and raise $$e$$ to that power. Divide by the same thing summed over all tokens $$t$$: that is the softmax, and it gives the weight $$a_j$$. The output $$o$$ is the sum of the values, each times its weight.

Now a tiny example that you can do on paper. The vectors have length $$d = 2$$, so we divide by $$\sqrt{2} \approx 1.414$$. The query is $$q = [1, 0]$$. There are three tokens so far. The third is the new one, because a token also looks at itself:

| token | key | value | $$q \cdot k / \sqrt{2}$$ |
|---|---|---|---|
| 1 | [1, 0] | [1, 0] | 1 / 1.414 = 0.707 |
| 2 | [0, 1] | [0, 1] | 0 / 1.414 = 0 |
| 3 | [1, 1] | [1, 1] | 1 / 1.414 = 0.707 |

The softmax: $$e^{0.707} \approx 2.03$$ and $$e^{0} = 1$$. The sum is 2.03 + 1 + 2.03 = 5.06. So the weights are 2.03 / 5.06 = 0.401, then 0.198, then 0.401. The output is 0.401 × [1, 0] + 0.198 × [0, 1] + 0.401 × [1, 1] = [0.802, 0.599]. Tokens 1 and 3 match the query, so the output leans towards their values.

We check this with code, two ways. Method 1 follows the equation step by step. Method 2 is PyTorch's built-in attention:

```python
def attention_by_hand(q, K, V):
    """softmax(q K^T / sqrt(d)) V, one step at a time."""
    d = q.shape[-1]
    scores = K @ q / math.sqrt(d)                         # how well the query matches each key
    weights = torch.exp(scores) / torch.exp(scores).sum() # softmax: positive, sums to 1
    return scores, weights, weights @ V                   # weighted average of the values
```

```text
== 1. Attention for one query over three tokens (d = 2)
scores  q.k/sqrt(2): [0.707, 0.0, 0.707]
weights softmax    : [0.401, 0.198, 0.401] sum 1.000
output, Method 1   : [0.802, 0.599]
output, Method 2   : [0.802, 0.599] agree: True
```

<figure class="fig"><svg viewBox="0 0 720 250" role="img" aria-label="A query vector [1, 0] compared with three keys. Keys 1 and 3 match it equally well and get weight 0.401 each; key 2 gets 0.198. The output is the weighted average of the three values, [0.802, 0.599]."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">One query looks at three tokens</text><rect class="box-on" x="30.0" y="110.0" width="120.0" height="34.0" rx="6"/><text class="t-mono" x="90.0" y="131.5" text-anchor="middle">q = [1, 0]</text><rect class="box-1" x="250.0" y="50.0" width="130.0" height="34.0" rx="6"/><text class="t-mono" x="315.0" y="71.5" text-anchor="middle">k1 = [1, 0]</text><rect class="box-2" x="400.0" y="50.0" width="130.0" height="34.0" rx="6"/><text class="t-mono" x="465.0" y="71.5" text-anchor="middle">v1 = [1, 0]</text><line class="edge" x1="152.0" y1="127.0" x2="246.0" y2="67.0" marker-end="url(#ah)"/><text class="t-tick t-strong" x="560.0" y="72.0" text-anchor="start">weight 0.401</text><rect class="box-1" x="250.0" y="110.0" width="130.0" height="34.0" rx="6"/><text class="t-mono" x="315.0" y="131.5" text-anchor="middle">k2 = [0, 1]</text><rect class="box-2" x="400.0" y="110.0" width="130.0" height="34.0" rx="6"/><text class="t-mono" x="465.0" y="131.5" text-anchor="middle">v2 = [0, 1]</text><line class="edge" x1="152.0" y1="127.0" x2="246.0" y2="127.0" marker-end="url(#ah)"/><text class="t-tick t-strong" x="560.0" y="132.0" text-anchor="start">weight 0.198</text><rect class="box-1" x="250.0" y="170.0" width="130.0" height="34.0" rx="6"/><text class="t-mono" x="315.0" y="191.5" text-anchor="middle">k3 = [1, 1]</text><rect class="box-2" x="400.0" y="170.0" width="130.0" height="34.0" rx="6"/><text class="t-mono" x="465.0" y="191.5" text-anchor="middle">v3 = [1, 1]</text><line class="edge" x1="152.0" y1="127.0" x2="246.0" y2="187.0" marker-end="url(#ah)"/><text class="t-tick t-strong" x="560.0" y="192.0" text-anchor="start">weight 0.401</text><text class="t-mono" x="250.0" y="236.0" text-anchor="start">output = 0.401 v1 + 0.198 v2 + 0.401 v3 = [0.802, 0.599]</text></svg><figcaption>Our tiny example. The query matches keys 1 and 3 equally, so they get the same weight, 0.401. The output is the weighted average of the values.</figcaption></figure>

> [!DEFINITION] Query, key and value
> Three vectors that each attention layer computes for every token, by multiplying the token's vector with three learned weight matrices. The **query** asks, the **key** is matched against queries, and the **value** is the content that gets blended into the output.

> [!DEFINITION] Softmax
> A function that turns a list of numbers into weights: raise $$e$$ to each number, then divide each by the total. The weights are positive and add up to 1, and a larger number always gets a larger weight.

## Why keys and values can be kept

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · §3.2.3 · page 5
> [![The decoder self-attention bullet, with up to and including that position, preserve the auto-regressive property and masking out (setting to minus infinity) highlighted](/img/papers/vllm/pb-mask.png)](/img/papers/vllm/pb-mask.png)
>
> **What it says:** in the decoder, each position may attend to positions "up to and including that position". To "preserve the auto-regressive property", the model implements this by "masking out (setting to −∞)" the scores of later positions.
>
> **What it means:**
>
> A model that writes text must not peek at the future. When it computes token 5, tokens 6 and 7 do not exist yet. So during training, every token is blocked from reading the tokens after it. The scores for later tokens are set to minus infinity, and the softmax turns them into weights of exactly zero. This is the **causal mask**.
>
> The mask has a consequence that the Transformer paper does not spell out, and the vLLM paper depends on it. Token 3 never reads token 4. So when token 4 arrives, nothing about token 3 changes: not its key, not its value. Once the key and the value of a token are computed, they stay the same for the rest of the text. They can be stored and reused. That store is the **KV cache**.

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="A six by six grid. Each row is a token; it may read the columns up to and including itself. The upper right triangle is empty. The last row, the newest token, reads all earlier tokens."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">The causal mask: each token reads only itself and the tokens before it</text><text class="t-tick" x="160.0" y="52.0" text-anchor="middle">Four</text><text class="t-tick" x="200.0" y="52.0" text-anchor="middle">score</text><text class="t-tick" x="240.0" y="52.0" text-anchor="middle">and</text><text class="t-tick" x="280.0" y="52.0" text-anchor="middle">seven</text><text class="t-tick" x="320.0" y="52.0" text-anchor="middle">years</text><text class="t-tick" x="360.0" y="52.0" text-anchor="middle">ago</text><text class="t-tick" x="130.0" y="84.0" text-anchor="end">Four</text><rect class="box-1" x="142.0" y="62.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="182.0" y="62.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="222.0" y="62.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="262.0" y="62.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="302.0" y="62.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="342.0" y="62.0" width="36.0" height="36.0" rx="4"/><text class="t-tick" x="130.0" y="124.0" text-anchor="end">score</text><rect class="box-1" x="142.0" y="102.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="182.0" y="102.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="222.0" y="102.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="262.0" y="102.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="302.0" y="102.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="342.0" y="102.0" width="36.0" height="36.0" rx="4"/><text class="t-tick" x="130.0" y="164.0" text-anchor="end">and</text><rect class="box-1" x="142.0" y="142.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="182.0" y="142.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="222.0" y="142.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="262.0" y="142.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="302.0" y="142.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="342.0" y="142.0" width="36.0" height="36.0" rx="4"/><text class="t-tick" x="130.0" y="204.0" text-anchor="end">seven</text><rect class="box-1" x="142.0" y="182.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="182.0" y="182.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="222.0" y="182.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="262.0" y="182.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="302.0" y="182.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="342.0" y="182.0" width="36.0" height="36.0" rx="4"/><text class="t-tick" x="130.0" y="244.0" text-anchor="end">years</text><rect class="box-1" x="142.0" y="222.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="182.0" y="222.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="222.0" y="222.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="262.0" y="222.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="302.0" y="222.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="342.0" y="222.0" width="36.0" height="36.0" rx="4"/><text class="t-tick" x="130.0" y="284.0" text-anchor="end">ago</text><rect class="box-2" x="142.0" y="262.0" width="36.0" height="36.0" rx="4"/><rect class="box-2" x="182.0" y="262.0" width="36.0" height="36.0" rx="4"/><rect class="box-2" x="222.0" y="262.0" width="36.0" height="36.0" rx="4"/><rect class="box-2" x="262.0" y="262.0" width="36.0" height="36.0" rx="4"/><rect class="box-2" x="302.0" y="262.0" width="36.0" height="36.0" rx="4"/><rect class="box-2" x="342.0" y="262.0" width="36.0" height="36.0" rx="4"/><text class="t-tick" x="410.0" y="80.0" text-anchor="start">Row = the token that reads.</text><text class="t-tick" x="410.0" y="100.0" text-anchor="start">Column = the token it may read.</text><text class="t-tick" x="410.0" y="140.0" text-anchor="start">The last row (orange) is the newest</text><text class="t-tick" x="410.0" y="160.0" text-anchor="start">token. It adds one row and reads</text><text class="t-tick" x="410.0" y="180.0" text-anchor="start">all earlier columns.</text><text class="t-tick" x="410.0" y="220.0" text-anchor="start">No earlier row ever reads a later</text><text class="t-tick" x="410.0" y="240.0" text-anchor="start">token, so earlier keys and values</text><text class="t-tick t-strong" x="410.0" y="260.0" text-anchor="start">never change: they can be cached.</text></svg><figcaption>The causal mask. Each row reads only the columns up to itself. A new token adds a row at the bottom and never changes the rows above it.</figcaption></figure>

We test this claim on a real model, OPT-125M, the smallest model of the OPT family that the vLLM paper serves. We run it on the first 8 tokens of a sentence. Then we run it on the same 8 tokens followed by 9 more. If the claim is right, the keys and values of the first 8 tokens are the same in both runs, in all 12 layers:

```text
== 2. Do the keys of earlier tokens change when more tokens follow? (OPT-125M, FP32, CPU)
8 tokens alone, then the same 8 tokens followed by 9 more
largest change of a key or value of the first 8 tokens, over all 12 layers: 7.39e-06
largest key value, for scale: 6.5
```

The largest change is 0.0000074, against values as large as 6.5. That is rounding noise from adding numbers in a different order, not a real change. Later tokens do not touch earlier keys and values.

### The new token needs only its own query

So each step of writing needs three things: the query of the new token, and the keys and values of all tokens so far. Only the new token's own query, key and value are new work. We check this inside OPT-125M. We run the model on all tokens but the last, which fills the cache. Then we feed the last token alone and record what the first attention layer receives and returns.

Method 1 rebuilds that layer by hand. It computes the query of the new token, reads every key and value from the cache, and applies the attention equation. Method 2 is the library's own output for the same layer:

```python
def layer0_from_cache(h, cache):
    """Method 1: query of the new token only; keys and values of all tokens read from the cache."""
    H, D = attn.num_heads, attn.head_dim
    qn = (attn.q_proj(h) * attn.scaling).view(1, 1, H, D).transpose(1, 2)   # (1, 12, 1, 64); OPT scales q
    Kc, Vc = cache.layers[0].keys, cache.layers[0].values                   # (1, 12, n, 64), new token included
    w = torch.softmax(qn @ Kc.transpose(-1, -2), dim=-1)                    # (1, 12, 1, n): one weight per token
    o = (w @ Vc).transpose(1, 2).reshape(1, 1, H * D)                       # weighted values, heads joined
    return attn.out_proj(o), w
```

```text
== 3. Layer 0 for the newest token, rebuilt from the cache by hand
input to layer 0: (1, 1, 768) (one token); cached keys: (1, 12, 17, 64)
attention weights of head 0 over the 17 tokens: 0.04 0.05 0.01 0.03 0.02 0.01 0.04 0.02 0.02 0.01 0.01 0.02 0.02 0.03 0.07 0.58 0.03
Method 1 (by hand from the cache) vs Method 2 (the library): max difference 5.96e-08
```

The input to the layer is one token, a vector of 768 numbers. The cache holds keys for all 17 tokens, split into 12 **heads** of 64 numbers each. The two methods agree to 0.00000006. This is the whole job of attention while a model writes: one query against a growing cache. In head 0, most of the weight (0.58) goes to one earlier token.

> [!DEFINITION] Attention head
> A model runs several attention computations side by side, each on its own slice of the vector. Each one is a **head**. OPT-125M has 12 heads of 64 numbers, which together make the 768 numbers of each token. Each head has its own queries, keys and values, so the cache stores keys and values for every head of every layer.

### How large the cache gets

Each token stores one key and one value, each as long as the model's hidden size, in every layer. With 2 bytes per number (FP16), the cache of one token is:

$$
\text{bytes per token} = 2 \times d_{\text{model}} \times L \times 2
$$

The first 2 counts the key and the value. $$d_{\text{model}}$$ is the hidden size, $$L$$ the number of layers, and the last 2 is bytes per number. For OPT-125M: 2 × 768 × 12 × 2 = 36,864 bytes, about 36 KB per token. For OPT-13B, the paper's main model: 2 × 5,120 × 40 × 2 = 819,200 bytes, which is 800 KB per token. A request of 2,048 tokens, question and answer together, then needs 1.68 GB. [How Large Is the KV Cache?](vllm-how-large-is-the-cache.md) checks this formula against the real tensors.

So the cache is large, it grows by one token per step, and nobody knows its final size until the answer ends. That is a memory problem.

> [!TIP] Try it yourself
> Take the same three tokens, but the query $$q = [0, 1]$$. What are the three weights, and what is the output?

<details><summary>The answer</summary>

The scores are 0, 0.707 and 0.707, so the exponentials are 1, 2.03 and 2.03, with the sum 5.06. The weights are 0.198, 0.401 and 0.401. The output is 0.198 × [1, 0] + 0.401 × [0, 1] + 0.401 × [1, 1] = [0.599, 0.802]. Now tokens 2 and 3 match.

</details>

> [!TAKEAWAYS] Key takeaways
> - **A model writes one token at a time,** and each step looks back at every earlier token through attention.
> - **Attention** compares the query of the new token with every key, turns the scores into weights with a softmax, and blends the values. In our tiny example the output is [0.802, 0.599].
> - **The causal mask** stops a token from reading later tokens, so old keys and values never change. In OPT-125M they moved by at most 0.0000074, which is rounding.
> - **The KV cache** keeps them. Each step then computes one new query, one new key and one new value in each layer.
> - **The cost** is 2 × hidden size × layers × 2 bytes per token: about 36 KB for OPT-125M and 800 KB for OPT-13B.

## Check yourself

<details><summary>Why can the key of token 3 be kept when token 4 arrives?</summary>

Token 3 never reads token 4. Everything that went into its key was already there, so the key stays the same.

</details>

<details><summary>What does the newest token compute itself, and what does it read?</summary>

It computes its own query, key and value. It reads the keys and values of all earlier tokens from the cache.

</details>

<details><summary>Why does a model with more layers need a larger cache per token?</summary>

Every layer has its own keys and values for each token. Twice the layers means twice the numbers to keep.

</details>

Where should these growing notes live in memory? [Paging: How a Computer Hands Out Memory](vllm-paging.md) shows the answer of operating systems.

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

