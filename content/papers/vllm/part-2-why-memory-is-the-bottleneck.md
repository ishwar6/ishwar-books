---
title: "Why Memory Is the Bottleneck: What a Model Must Remember"
description: "To write one more word, a model needs the keys and values of every word before it. We read the first half of §2, work Equations 1 to 3 with small numbers, and test on a real model that a stored key belongs to one place in one text."
part: 2.1
covers: "§2.1, the start of §2.2, Equations 1 to 3"
date: 2026-10-20
tags: [llm-serving, inference, kv-cache, attention, gpu-memory]
---

Say a sentence aloud and stop before the last word: "Four score and seven years ..." Most people can finish it, because they remember what came before. Take away the first words, and the guess falls apart.

A language model is in the same position at every step. What exactly must it remember to write the next word, and could two requests share that memory? This page follows §2 of the paper, from a probability to the numbers that fill the GPU.

## How a language model scores a sentence {§2.1}

A language model does one job. It reads some text and says how likely each possible next word is. Everything else, from chat to code completion, is built on that one job. The paper starts there, because the way the model does this job decides how much memory it needs later.

> [!PAPER] · §2.1 · page 3
> [![The opening of §2.1 with Equation 1, with product of conditional probabilities and autoregressive decomposition highlighted](/img/papers/vllm/p2-eq1.png)](/img/papers/vllm/p2-eq1.png)
>
> **What it says:** language modeling is "to model the probability of a list of tokens". Because language has a natural order, the probability of the whole list is written as the "product of conditional probabilities", also called the "autoregressive decomposition" (Eq. 1).
>
> **What it means:**
>
> Think of a guessing game. A friend reads a sentence to you one word at a time, and before each word you bet on what comes next. "Four ..." could go anywhere. "Four score and seven years ..." almost surely continues with "ago". Each bet uses all the words you heard so far, never the words still to come.
>
> Eq. 1 turns that game into arithmetic. The chance of the whole sentence is the chance of the first word, times the chance of the second word given the first. Then you multiply by the chance of the third word given the first two, and so on. This rule is exact; it is not an approximation. Any probability of a sequence can be written this way.
>
> The rule has a cost that the rest of the paper pays. To write new text, the model must pick one word, add it, and only then score the next word. The order of the factors becomes the order of the work.

> [!DEFINITION] Token
> The unit of text that a model reads and writes. A token is often a whole word, sometimes a piece of a word or a punctuation mark. The OPT models in this paper use about 50,000 different tokens.

> [!DEFINITION] Conditional probability
> The chance of one event when you already know another. $$P(B \mid A)$$ reads "the probability of B given A". The chance that a card is a heart is 1 in 4. Given that it is red, the chance is 1 in 2.

Here is Eq. 1 as the paper writes it:

$$
P(x) = P(x_1) \cdot P(x_2 \mid x_1) \cdots P(x_n \mid x_1, \ldots, x_{n-1})
$$

Read it from left to right. The symbol $$x$$ is the whole list of tokens, and $$x_1$$ to $$x_n$$ are the tokens in order. The left side, $$P(x)$$, is the probability of the whole list. Each factor $$P(x_i \mid x_1, \ldots, x_{i-1})$$ is the probability of token $$i$$, given all the tokens before it. The dots mean "continue the same pattern up to token $$n$$".

A tiny example with numbers you can check by hand. Suppose a model gives "The" a probability of 0.1 as a first word. It gives "cat" 0.02 after "The", and "sat" 0.3 after "The cat". The sentence "The cat sat" then has probability $$0.1 \times 0.02 \times 0.3 = 0.0006$$. Three tokens, three factors.

Now the real thing. We give OPT-125M, the smallest model of the family that the paper serves, the sentence "Four score and seven years ago our fathers". We compute the factors in two ways. Method 1 runs the model once for each token and reads one probability each time. Method 2 runs the model once on the whole sentence and reads every probability from that one pass:

```python
@torch.no_grad()
def chain_rule_one_by_one(ids):
    """Method 1: for each position i, run the model on x_1..x_{i-1} and read P(x_i | x_1..x_{i-1})."""
    probs = []
    for i in range(1, ids.shape[1]):
        logits = model(ids[:, :i]).logits[0, -1]           # the model sees only the tokens before position i
        probs.append(torch.softmax(logits, -1)[ids[0, i]].item())
    return probs

@torch.no_grad()
def chain_rule_one_pass(ids):
    """Method 2: one pass over the whole sentence. Thanks to the causal mask, row i of the output already
    holds P(x_{i+1} | x_1..x_i), so every conditional comes out at once (this is the prompt phase)."""
    logits = model(ids).logits[0, :-1]                      # (n - 1, vocabulary)
    return torch.softmax(logits, -1).gather(1, ids[0, 1:, None])[:, 0].tolist()
```

```text
== 1. Eq. 1: the probability of a sentence is a product of next-token probabilities
token      P(token | earlier)
'Four'               1.23e-05
' score'             5.54e-05
' and'               2.99e-02
' seven'             1.69e-02
' years'             1.21e-03
' ago'               7.47e-02
' our'               1.68e-03
' fathers'           5.16e-04
product, Method 1 (8 passes): 2.710e-23
product, Method 2 (1 pass):     2.710e-23
library loss 6.4953 -> exp(-loss x 8) = 2.710e-23; max difference of the conditionals 2.5e-07
```

<figure class="fig"><svg viewBox="0 0 720 210" role="img" aria-label="Eight tokens of the sentence Four score and seven years ago our fathers, each with the probability that OPT-125M gives it after the tokens before it. Their product is the probability of the sentence."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Eq. 1 on a real sentence (OPT-125M): one factor per token</text><rect class="box-1" x="20.0" y="50.0" width="80.0" height="32.0" rx="6"/><text class="t-tick" x="60.0" y="70.5" text-anchor="middle">Four</text><text class="t-mono" x="60.0" y="104.0" text-anchor="middle">1.2e-05</text><rect class="box-1" x="106.0" y="50.0" width="80.0" height="32.0" rx="6"/><text class="t-tick" x="146.0" y="70.5" text-anchor="middle">score</text><text class="t-mono" x="146.0" y="104.0" text-anchor="middle">5.5e-05</text><rect class="box-1" x="192.0" y="50.0" width="80.0" height="32.0" rx="6"/><text class="t-tick" x="232.0" y="70.5" text-anchor="middle">and</text><text class="t-mono" x="232.0" y="104.0" text-anchor="middle">3.0e-02</text><rect class="box-1" x="278.0" y="50.0" width="80.0" height="32.0" rx="6"/><text class="t-tick" x="318.0" y="70.5" text-anchor="middle">seven</text><text class="t-mono" x="318.0" y="104.0" text-anchor="middle">1.7e-02</text><rect class="box-1" x="364.0" y="50.0" width="80.0" height="32.0" rx="6"/><text class="t-tick" x="404.0" y="70.5" text-anchor="middle">years</text><text class="t-mono" x="404.0" y="104.0" text-anchor="middle">1.2e-03</text><rect class="box-1" x="450.0" y="50.0" width="80.0" height="32.0" rx="6"/><text class="t-tick" x="490.0" y="70.5" text-anchor="middle">ago</text><text class="t-mono" x="490.0" y="104.0" text-anchor="middle">7.5e-02</text><rect class="box-1" x="536.0" y="50.0" width="80.0" height="32.0" rx="6"/><text class="t-tick" x="576.0" y="70.5" text-anchor="middle">our</text><text class="t-mono" x="576.0" y="104.0" text-anchor="middle">1.7e-03</text><rect class="box-1" x="622.0" y="50.0" width="80.0" height="32.0" rx="6"/><text class="t-tick" x="662.0" y="70.5" text-anchor="middle">fathers</text><text class="t-mono" x="662.0" y="104.0" text-anchor="middle">5.2e-04</text><text class="t-tick" x="20.0" y="134.0" text-anchor="start">probability of each token, given all the tokens to its left</text><text class="t-mono t-strong" x="20.0" y="168.0" text-anchor="start">P(sentence) = product of the 8 numbers = 2.71e-23</text><text class="t-tick" x="20.0" y="192.0" text-anchor="start">One pass over the sentence gives all 8 numbers at once; writing new text gives one per pass.</text></svg><figcaption>Eq. 1 on our sentence. Each token gets one factor: its probability given the tokens to its left. The product of the eight factors is the probability of the whole sentence.</figcaption></figure>

Both methods give the same eight factors, to within $$2.5 \times 10^{-7}$$, and the same product. The library's own training loss gives that product too. The small model is not sure of "ago" (0.0747). That does not matter here.

What matters is the difference in work. Method 2 got all eight factors from one pass, because every token of the sentence was already known. A rule called the **causal mask** hides later tokens from each token, so the one pass cannot cheat. That is how the model reads a prompt. When the model writes, the next token is not known yet, so it must work like Method 1: one pass per token. This difference between reading and writing is the root of the memory problem.

## Queries, keys and values {§2.1}

> [!PAPER] · §2.1 · page 3
> [![The paragraph on self-attention with Equation 2, with self-attention layers and query, key, and value vectors highlighted](/img/papers/vllm/p2-qkv.png)](/img/papers/vllm/p2-qkv.png)
>
> **What it says:** the most important part of a Transformer language model is its "self-attention layers". Each layer first turns the vector of each position into "query, key, and value vectors" with three weight matrices (Eq. 2).
>
> **What it means:**
>
> Inside the model, each token is a list of numbers, a vector. For OPT-13B the list has 5,120 numbers. Eq. 2 says that each attention layer makes three new vectors from it, by multiplying with three learned matrices. The **query** says what this token looks for. The **key** says what this token offers to others. The **value** is what it hands over when another token picks it.
>
> A library catalogue is a fair picture. Your question is the query. The label on the spine of each book is its key. The text inside is its value. You compare your question with every label, then read mostly from the books that match.

> [!DEFINITION] Vector and hidden state
> A vector is an ordered list of numbers. A **hidden state** is the vector that the model keeps for one token between its layers. In the paper, $$x_i \in \mathbb{R}^{d}$$ means "the hidden state of token $$i$$ is a list of $$d$$ real numbers".

The equation is three matrix products, one per vector:

$$
q_i = W_q x_i, \qquad k_i = W_k x_i, \qquad v_i = W_v x_i
$$

Read it this way. The input $$x_i$$ is the hidden state of token $$i$$. The three matrices $$W_q$$, $$W_k$$ and $$W_v$$ are weights that the model learned in training. They are the same for every token and every request. The outputs $$q_i$$, $$k_i$$ and $$v_i$$ are the query, key and value of token $$i$$.

A tiny example. Take $$d = 2$$, the hidden state $$x_i = (1, 2)$$, and the key matrix with rows $$(1, 0)$$ and $$(1, 1)$$. Then $$k_i = (1 \cdot 1 + 0 \cdot 2,\ 1 \cdot 1 + 1 \cdot 2) = (1, 3)$$. In OPT-13B each matrix is 5,120 by 5,120, and every layer of the 40 does this for every token.

> [!PAPER] · §2.1 · page 3
> [![The paragraph on attention scores with Equation 3, with the key vectors before it and weighted average over the value vectors highlighted](/img/papers/vllm/p2-eq3.png)](/img/papers/vllm/p2-eq3.png)
>
> **What it says:** the layer multiplies the query at one position with "the key vectors before it" to get attention scores, and computes the output as the "weighted average over the value vectors" (Eq. 3).
>
> **What it means:**
>
> Token $$i$$ compares its query with the key of every token up to itself. A good match gives a large score. The scores are turned into weights that are positive and add up to 1. The output is the values mixed with those weights. So each token gathers information mostly from the earlier tokens that matter to it.
>
> Look at the words "before it". Token $$i$$ reads the keys and values of tokens 1 to $$i$$, and of no later token. This is why the keys and values can be kept. Once token 5 has its key and value, no later token will ever change them. They only get read again, at every later step. That stored set is the **KV cache**.

$$
a_{ij} = \frac{\exp\left(q_i^\top k_j / \sqrt{d}\right)}{\sum_{t=1}^{i} \exp\left(q_i^\top k_t / \sqrt{d}\right)}, \qquad o_i = \sum_{j=1}^{i} a_{ij} v_j
$$

Read the left half first. The term $$q_i^\top k_j$$ is the dot product of the query of token $$i$$ with the key of token $$j$$. You multiply the matching numbers and add them up.

Dividing by $$\sqrt{d}$$ keeps the numbers in a good range when vectors are long. The exponential makes every score positive. Dividing by the sum over $$t = 1$$ to $$i$$ makes the weights $$a_{ij}$$ add up to 1. This step is called a **softmax**. The right half, $$o_i$$, adds up the values $$v_j$$, each one multiplied by its weight.

[The KV Cache](background-the-kv-cache-and-paging.md) works one example by hand. A query $$(1, 0)$$ meets three keys, $$(1, 0)$$, $$(0, 1)$$ and $$(1, 1)$$. The scores are 0.707, 0 and 0.707, the weights 0.401, 0.198 and 0.401, and the output is $$(0.802, 0.599)$$. The values are the same as the keys here, so the output is $$0.401 \cdot (1, 0) + 0.198 \cdot (0, 1) + 0.401 \cdot (1, 1)$$. The two keys that match the query equally get equal weight.

The sums in Eq. 3 run up to $$i$$, and that is what fills memory. To write token 1,000, the model needs the keys and values of all 999 tokens before it, in every layer. They must sit in GPU memory, ready to read, for the whole life of the request.

> [!PAPER] · §2.1 · page 3
> [![The paragraph that says all other components are applied position-wise, with applied independently and position-wise highlighted](/img/papers/vllm/p2-positionwise.png)](/img/papers/vllm/p2-positionwise.png)
>
> **What it says:** apart from attention, every other part of the model, such as the embedding, the feed-forward layer and layer normalization, is "applied independently position-wise", in the form $$y_i = f(x_i)$$.
>
> **What it means:**
>
> Most of the model treats each token on its own. A feed-forward layer takes the vector of token 5 and gives back a new vector for token 5, without looking at token 4. Attention is the only place where tokens meet. (The text says "Eq. 4" here; it means the attention of Eq. 3.)
>
> This fact is good news for a server. Work that each token does on its own can be done for tokens of different requests side by side, in one big matrix product. Only attention needs each request's own keys and values. So the serving problem comes down to one question: where do the keys and values of each request live?

## Prompts, outputs and sequences {§2.2}

> [!PAPER] · §2.2 · page 3
> [![The opening of §2.2, with input prompt, output tokens and lists as sequence highlighted](/img/papers/vllm/p2-service.png)](/img/papers/vllm/p2-service.png)
>
> **What it says:** a request gives the service "input prompt" tokens $$(x_1, \ldots, x_n)$$, and the service writes "output tokens" $$(x_{n+1}, \ldots, x_{n+T})$$. The prompt and the output together are called a "sequence".
>
> **What it means:**
>
> This is the vocabulary for the rest of the paper. The **prompt** is what the user sends: a question, a document, a chat so far. The **output** is what the model writes back. $$n$$ is the length of the prompt and $$T$$ the length of the output. The **sequence** is both together, and its KV cache grows from $$n$$ tokens to $$n + T - 1$$ tokens. The last token is never fed back, so it needs no slot.
>
> The server knows $$n$$ as soon as the request arrives. It does not know $$T$$. That one unknown number causes most of the trouble later.

> [!PAPER] · §2.2 · page 3
> [![The paragraph about the KV cache, with one by one, cached for generating future tokens, KV cache of one token depends on all its previous tokens, and will be different highlighted](/img/papers/vllm/p2-kvcache.png)](/img/papers/vllm/p2-kvcache.png)
>
> **What it says:** the model can only generate new tokens "one by one". The keys and values of existing tokens are "cached for generating future tokens", the KV cache. "The KV cache of one token depends on all its previous tokens", so the cache of the same token at different positions "will be different".
>
> **What it means:**
>
> The first two sentences repeat what Eq. 1 and Eq. 3 told us. The last two are new and easy to miss. A key is not a fixed property of a word. The key of "the" depends on where "the" stands and on the words before it.
>
> This rules out a tempting shortcut. You cannot keep one key per word of the vocabulary and reuse it everywhere. The cache belongs to one sequence. Two requests can share cache only if they share the same tokens from the very start, such as the same prompt. [Part 4](part-4-sharing-scheduling-and-many-gpus.md) builds on exactly that.

We test the claim on OPT-125M. First, the word "the" twice in one sentence. Then the word "the" at the same position after two different openings:

```text
== 2. The same token gets a different KV cache at a different position or after different words
'the cat sat on the mat': "the" at token positions 1 and 5
  layer  0: keys of the two "the" are equal: False; cosine similarity 0.638
  layer 11: keys of the two "the" are equal: False; cosine similarity 0.843
'I saw the' against 'We ate the': "the" is token 3 in both
  layer  0: max difference of the keys of "the" 0.00e+00; cosine similarity 1.000
  layer  1: max difference of the keys of "the" 4.74e-01; cosine similarity 0.997
  layer 11: max difference of the keys of "the" 2.68e+00; cosine similarity 0.922
layer 0 sees only the token and its position; from layer 1 on, the key carries the earlier words
```

The two copies of "the" in one sentence have clearly different keys, even in the first layer. The reason is that OPT adds a position vector to every token. At the same position after different words, the first layer gives identical keys: layer 0 sees only the token and its position. From layer 1 on, attention has mixed in the earlier words, and the keys drift apart. By the last layer the similarity is down to 0.922. So the paper is exact: the cache of a token depends on its position and on every token before it.

> [!DEFINITION] Cosine similarity
> A measure of how much two vectors point the same way, from −1 (opposite) to 1 (same direction). It is the dot product divided by the lengths of the two vectors. A value of 1.000 with a difference of 0 means the vectors are identical.

> [!TIP] Try it yourself
> A model gives "You" the probability 0.05, "only" after it 0.02, "live" after that 0.1 and "once" after that 0.9. What is the probability of the whole text?

<details><summary>The answer</summary>

0.05 × 0.02 × 0.1 × 0.9 = 0.00009. Four tokens, four factors, and each factor looks back at all tokens before it.

</details>

> [!TAKEAWAYS] Key takeaways
> - **Eq. 1** writes the probability of a text as a product of next-token probabilities. Writing must follow the order of the factors: one token, then the next.
> - **Attention (Eq. 2 and 3)** is the only place where tokens meet. Token $$i$$ needs the keys and values of all tokens up to $$i$$, in every layer.
> - **Reading needs one pass, writing needs many.** Eight separate passes and one single pass gave the same factors, to within $$2.5 \times 10^{-7}$$.
> - **A stored key belongs to one place in one text.** At the same place, a word has the same key in layer 0 after any opening. From layer 1 on, the keys differ.

## Check yourself

<details><summary>Why can a server not keep one key per word of the vocabulary?</summary>

The key of a word depends on its position, and from layer 1 on also on all words before it. The same word in another text has another key.

</details>

<details><summary>When can two requests share part of their cache?</summary>

When they begin with exactly the same tokens. Then the keys and values of this common start are the same.

</details>

<details><summary>Which number does the server not know when a request arrives?</summary>

$$T$$, the length of the answer. It knows only $$n$$, the length of the prompt.

</details>

The model can read many tokens in one pass, but it writes one per pass. [Reading Is Fast, Writing Is Slow](vllm-reading-is-fast-writing-is-slow.md) measures what this does to a GPU.

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

