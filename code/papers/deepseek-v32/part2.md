---
title: "The Lightning Indexer: A Cheap Way to Find the Right Words"
description: "Equation 1 of the paper, built from two questions and three words. Then we time it at its real size, and train a small one on a real model."
part: 2
covers: "§2.1, Equation 1"
date: 2027-01-01
tags: [deepseek, sparse-attention, lightning-indexer, llm]
---

You walk into a library with a question. There are 131,072 books. You cannot read them all, but you can run your eye along the spines. One second for each spine is enough to say "maybe" or "no". Then you take down the few that said "maybe" and read those with care.

[Part 1](part-1-the-big-idea.md) ended with a puzzle. A model needs only a few earlier words, but how does it know which ones, without reading them all? This page gives DeepSeek's answer.

## One change to the model {§2.1}

> [!PAPER] · §2.1 · page 3
> [![Sparse attention is the only change of architecture](/img/papers/deepseek-v32/p2-only-change.png)](/img/papers/deepseek-v32/p2-only-change.png)
>
> **What it says:** "the only architectural modification" is the introduction of DeepSeek Sparse Attention "through continued training".
>
> **What it means:**
>
> They did not build a new model. They took a finished one, DeepSeek-V3.1-Terminus, added one small piece, and trained it a bit more. Like fitting a new gearbox to a good car: if the car now uses less fuel, you know why.

> [!PAPER] · §2.1 · page 3
> [![DSA has two components](/img/papers/deepseek-v32/p2-two-parts.png)](/img/papers/deepseek-v32/p2-two-parts.png)
>
> **What it says:** DSA has "two components: a lightning indexer and a fine-grained token selection mechanism".
>
> **What it means:**
>
> The indexer looks at the spines and gives each book a mark. The selector takes the books with the best marks. This page is about the marks. Part 3 is about the taking.

## Start with two questions

Go back to our story from Part 1. Mira hid the silver key inside the blue teapot. Later she looks "inside the blue ...", and the model must find the next word.

Imagine that the model sends out two judges. Each judge has one simple question for every earlier word:

- **Judge 1** asks: can it hold things?
- **Judge 2** asks: does it describe the key?

Judge 1 matters more here, so the model trusts it with weight 2. Judge 2 gets weight 1.

Now three words walk past. "teapot" pleases judge 1 a lot: 3 points. "silver" pleases judge 2: 2 points. "and" pleases nobody.

{{FIG:rk2_votes|Each judge gives points for its own question. The model multiplies the points by its trust in that judge, and adds them up.}}

The scores are 6, 2 and 0. If the model may open only one book, it opens "teapot". That is the whole idea of the lightning indexer.

> [!NOTE]
> We invented these questions so that you can follow them. A real judge's question is a list of 128 numbers that the model learned by itself. Nobody can read it like a sentence.

## The same thing in symbols {§2.1, Equation 1}

> [!PAPER] · §2.1, Equation 1 · page 3
> [![Equation 1: the index score is a weighted sum over heads of the ReLU of a dot product](/img/papers/deepseek-v32/p2-equation1.png)](/img/papers/deepseek-v32/p2-equation1.png)
>
> **What it says:** The indexer "computes the index score" between the query token and a preceding token, "determining which tokens to be selected by the query token".
>
> **What it means:**
>
> The "query token" is the word that asks. The "preceding token" is an earlier word that is judged. You already know this equation. It is our two judges, written for any number of judges.

$$
I_{t,s} = \sum_{j=1}^{H^I} w^I_{t,j} \cdot \mathrm{ReLU}\big(q^I_{t,j} \cdot k^I_s\big)
$$

Read it from the inside out:

| Symbol | In our story | In V3.2 |
|---|---|---|
| $$k^I_s$$ | what the earlier word says about itself | 128 numbers, the **key** |
| $$q^I_{t,j}$$ | the question of judge $$j$$ | 128 numbers, the **query** |
| $$q \cdot k$$ | how well the word fits the question | one number |
| $$\mathrm{ReLU}$$ | no negative points: below 0 becomes 0 | the same |
| $$w^I_{t,j}$$ | our trust in judge $$j$$ | one number |
| $$H^I$$ | the number of judges, 2 | 64, called **heads** |
| $$I_{t,s}$$ | the final score of the word | one number |

The small $$I$$ at the top only says "this belongs to the indexer". It is not a power.

> [!DEFINITION] Dot product
> Multiply the numbers in matching places, then add. $$(1, 0) \cdot (3, -1) = 1 \times 3 + 0 \times (-1) = 3$$. It is large when two lists of numbers point the same way.

Now do "teapot" by hand. Its key is $$(3, -1)$$. Judge 1 asks with $$(1, 0)$$, judge 2 with $$(0, 1)$$:

1. Judge 1: $$1 \times 3 + 0 \times (-1) = 3$$. ReLU keeps 3.
2. Judge 2: $$0 \times 3 + 1 \times (-1) = -1$$. ReLU makes it 0.
3. Add with trust: $$2 \times 3 + 1 \times 0 = 6$$.

Here is the same in Python, first the slow way that you can read:

```python
def index_score(q, w, k, relu=True):
    """Equation 1 for one earlier word: add up w_j * ReLU(q_j . k) over the heads."""
    total = 0
    for q_j, w_j in zip(q, w):
        dot = sum(a * b for a, b in zip(q_j, k))      # how well this word fits this head's question
        total += w_j * (max(dot, 0) if relu else dot)
    return total
```

And the fast way, for all earlier words at once:

```python
fast = torch.einsum('j,js->s', w, torch.relu(q @ k.T))        # all words at once
```

[![Terminal: the scores 6, 2 and 0 by both methods, and 5, -2, -3 without the ReLU](/img/papers/deepseek-v32/v32_part2_hand-run.png)](/img/papers/deepseek-v32/v32_part2_hand-run.png)

Both ways agree: 6, 2, 0.

### Why throw the minus signs away?

Look at the last lines of that picture. Without ReLU, "silver" falls from 2 to -2. Judge 1 said "it cannot hold things", and that "no" drowned the "yes" of judge 2.

With ReLU, a judge can say "yes" or stay silent. So a word needs to please only **one** judge to be noticed. That is what you want when you look for many different things at once.

There is a second reason, and the last line shows it. Without ReLU, two judges do the same as one judge who asks $$(2, 1)$$. The algebra says why: every judge looks at the same key, so the questions can be added up before the comparison.

$$
\sum_j w_j\,(q_j \cdot k) = \Big(\sum_j w_j\, q_j\Big) \cdot k
$$

You would pay for 64 judges and get one. This argument is ours. The paper itself gives a shorter reason:

> [!PAPER] · §2.1 · page 3
> [![ReLU is chosen for throughput, and the indexer can run in FP8](/img/papers/deepseek-v32/p2-relu-fp8.png)](/img/papers/deepseek-v32/p2-relu-fp8.png)
>
> **What it says:** "We choose ReLU as the activation function for throughput consideration." The indexer has "a small number of heads and can be implemented in FP8".
>
> **What it means:**
>
> "Throughput" is how much work a chip finishes in a second. ReLU is about the cheapest step there is: compare with zero, done. FP8 means numbers of 8 bits, half the size of the usual 16. Smaller numbers move faster.
>
> A spine needs no fine print. A rough score is fine, as long as the right books come out near the top.

## Where the numbers come from

Each word makes its own question, its trust and its key, from the numbers that it already carries through the model.

{{FIG:flow|The token that asks makes 64 questions and 64 weights. Each earlier token makes only one key. The result is one score for each earlier token.}}

Notice the right-hand side of the deal. An earlier word makes **one** key, and all 64 judges look at that same key. So the model stores just 128 small numbers for each earlier word and never computes them again.

> [!TIP] From DeepSeek's own code
> The published code adds a few practical steps that the equation leaves out. It tells each question and key where its word stands in the text. It also shuffles the numbers with a fixed rotation before it rounds them to 8 bits.

## What does a score cost?

DeepSeek's settings file gives the sizes, so we can count multiplications:

- **A score:** 64 judges times 128 numbers is $$64 \times 128 = 8{,}192$$.
- **A full read:** the main attention has 128 heads, and each works through 576 numbers to compare and 512 to copy. That is $$128 \times (576 + 512) = 139{,}264$$.

{{FIG:rk2_price|For one earlier token, a full read costs as much as 17 scores.}}

So we look at every spine, and that is still cheap. Then we read 2,048 books in full.

We can test this on a laptop. We used the real sizes of V3.2, with random numbers in place of the real weights. This is the work for one new word in one layer:

```python
def score(qi, w, ki):
    """Equation 1 for one token. qi: (64, 128), w: (64,), ki: (tokens, 128) -> (tokens,)"""
    return w @ torch.relu(qi @ ki.T)
```

[![Terminal: time to read everything against time to score, pick and read 2,048 tokens](/img/papers/deepseek-v32/v32_part2_speed-run.png)](/img/papers/deepseek-v32/v32_part2_speed-run.png)

{{FIG:speed|At 131,072 tokens, reading everything takes 10.80 ms. Scoring everything and then reading 2,048 tokens takes 2.03 ms.}}

With a long text, the new way is 5.3 times faster here. With a short text it is only 1.8 times faster, because there is less to skip. A laptop is not DeepSeek's server, and this is one layer of one step. But you can see where the gain comes from.

> [!PAPER] · §2.3 · page 5
> [![The indexer still looks at every pair, but each look is cheap](/img/papers/deepseek-v32/p2-still-square.png)](/img/papers/deepseek-v32/p2-still-square.png)
>
> **What it says:** "Although the lightning indexer still has a complexity of" $$O(L^2)$$, "it requires much less computation".
>
> **What it means:**
>
> The authors are honest here. The indexer still looks at every spine, for every word. So the staircase from Part 1 has not gone away. Each step of it just became 17 times smaller.

## Does it find the right words?

Fast is useless if the marks are wrong. So we trained a small indexer on a real model, Qwen2.5-0.5B. It has 8 judges, each with 32 numbers. We trained it for 300 steps, which takes a few seconds. Part 4 explains how.

Then we gave it Wikipedia texts that it had never seen. For each word it may pick 64 earlier words. We ask: how much of the model's real attention lands on those 64?

[![Terminal: share of attention on the picked tokens in three layers](/img/papers/deepseek-v32/v32_part2_real-run.png)](/img/papers/deepseek-v32/v32_part2_real-run.png)

{{FIG:picks|The indexer comes within one point of the best possible choice. Random picks hold very little.}}

Three things to take from this:

1. **It works.** In layer 12, the best possible 64 words hold 85.6% of the attention. The indexer's 64 hold 84.9%.
2. **8 bits are enough.** After rounding to 8-bit numbers, it still picks about 98% of the same words.
3. **Be fair to the simple rule.** "The last words, plus the first one" already gets 80.1%. Most attention is close by. The indexer earns its keep on the rest: the teapot, far back in the text.

> [!WARNING] What this test does not show
> The ReLU helped here by less than one point. Our indexer is tiny and so is the model, so this does not tell you how much ReLU matters in V3.2. We also measured attention, not the quality of the answers.

> [!TAKEAWAYS]
> - The lightning indexer gives every earlier token one score, before any real reading.
> - The score is a sum of votes: each head compares its question with the token's key, and a weight says how much that head counts.
> - ReLU turns a "no" into silence, so a token needs to please only one head.
> - Without ReLU, 64 heads would do the work of one.
> - In V3.2 a score costs 8,192 multiplications and a full read costs 139,264, which is 17 times more.
> - In our test, a small indexer's picks held 84.9% of the attention, against 85.6% for the best possible picks.

Now we have a score for every earlier word. Part 3 picks the best 2,048 and shows how the main attention reads only those.

## The page on one map

{{MAP:part-2-the-lightning-indexer}}

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [DeepSeek's code](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/tree/main/inference) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)
