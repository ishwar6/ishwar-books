---
title: "The Lightning Indexer: A Cheap Way to Find the Right Words"
description: "Equation 1 of the paper, built from two questions and three words. Then we time it at its real size, and train a small one on a real model."
part: 2
covers: "§2.1, Equation 1"
date: 2027-01-01
tags: [deepseek, sparse-attention, lightning-indexer, llm]
---

You walk into a library with a question. There are 131,072 books. You cannot read them all, but you can run your eye along the spines. One second for each spine is enough to say "maybe" or "no". Then you take down the few that said "maybe" and read those with care.

[Part 1](part-1-the-big-idea.md) ended with a puzzle. Our small model could skip most earlier words and lose little. But how can a model know which ones to keep, before the expensive reading? This page gives DeepSeek's answer.

## One change to the model {§2.1}

> [!PAPER] · §2.1 · page 3
> [![Sparse attention is the only change of architecture](/img/papers/deepseek-v32/p2-only-change.png)](/img/papers/deepseek-v32/p2-only-change.png)
>
> **What it says:** "the only architectural modification" is the introduction of DeepSeek Sparse Attention "through continued training".
>
> **What it means:**
>
> They did not build a new design. They took the base model of DeepSeek-V3.1-Terminus, added one piece, and went on training. That extra training is not small: the paper counts over 940 billion tokens.

> [!PAPER] · §2.1 · page 3
> [![DSA has two components](/img/papers/deepseek-v32/p2-two-parts.png)](/img/papers/deepseek-v32/p2-two-parts.png)
>
> **What it says:** DSA has "two components: a lightning indexer and a fine-grained token selection mechanism".
>
> **What it means:**
>
> The indexer looks at the spines and gives each book a mark. The selector takes the books with the best marks. This page is about the marks.

## Start with two questions

Go back to our story from Part 1. Mira hid the silver key inside the blue teapot. Then she fed the cat and watered the plants. Later she looks "inside the blue ...".

The model has just read this second "blue", and it must find the next word. So "blue" is the word that asks. Which earlier words could help? In this example we treat each word as one token.

Imagine two judges. The paper calls them **heads**. Each has one simple question for every earlier word:

- **Judge 1** asks: can it hold things?
- **Judge 2** asks: does it describe the key?

Judge 1 matters more here, so the model trusts it with weight 2. Judge 2 gets weight 1.

Let us score three earlier words. Judge 1 gives "teapot" 3 points. Judge 2 gives "silver" 2 points. Neither gives "and" any points.

{{FIG:rk2_votes|Each judge gives points for its own question. The model multiplies the points by its trust in that judge, and adds them up.}}

The scores are 6, 2 and 0. If the model may open only one book, it opens "teapot". That is the whole idea of the lightning indexer.

> [!NOTE]
> We invented these questions so that you can follow them. A real judge's question is a list of 128 numbers. The model makes it fresh for each token, with a recipe that it learned in training. Nobody can read it like a sentence.

## Who makes which numbers

Here is the whole machine in one picture, at the size of V3.2. Find the two judges in it: now there are 64.

{{FIG:flow|The current token makes 64 questions and 64 weights. Each earlier token makes only one key. Compare, drop the negatives, multiply by the weights, add.}}

Look at the earlier token. It makes **one** key, and all 64 judges look at that same key. So in each layer, the scorer needs only 128 small numbers for each earlier token. They stay in the cache, so nobody computes them twice. (In DeepSeek's code they take 128 + 4 = 132 bytes: 8 bits for each, plus one 32-bit scale that brings back about their old size.)

## The same thing in symbols {§2.1, Equation 1}

> [!PAPER] · §2.1, Equation 1 · page 3
> [![Equation 1: the index score is a weighted sum over heads of the ReLU of a dot product](/img/papers/deepseek-v32/p2-equation1.png)](/img/papers/deepseek-v32/p2-equation1.png)
>
> **What it says:** The indexer "computes the index score" between the query token and a preceding token, "determining which tokens to be selected by the query token".
>
> **What it means:**
>
> The "query token" is the one that asks. The "preceding token" is the one that is judged. This is our two judges again, written for any number of judges. Let us match each part to the story.

$$
I_{t,s} = \sum_{j=1}^{H^I} w^I_{t,j} \cdot \mathrm{ReLU}\big(q^I_{t,j} \cdot k^I_s\big)
$$

Read it from the inside out:

| Symbol | In our story | In V3.2 |
|---|---|---|
| $$t$$ | the place of "blue", which asks | the current token |
| $$s$$ | the place of the word that is judged | any place from 1 to $$t$$ |
| $$j$$ | which judge | 1 to 64 |
| $$k^I_s$$ | what the earlier word says about itself | 128 numbers, the **key** |
| $$q^I_{t,j}$$ | the question of judge $$j$$ | 128 numbers, the **query** |
| $$q \cdot k$$ | how well the word fits the question | one number |
| $$\mathrm{ReLU}$$ | no negative points: below 0 becomes 0 | the same |
| $$w^I_{t,j}$$ | our trust in judge $$j$$ | one number, and it can be negative |
| $$\sum$$ | add up over the judges | the same |
| $$H^I$$ | the number of judges, 2 | 64, called **heads** |
| $$I_{t,s}$$ | the final score of the word | one number |

The small $$I$$ at the top only says "this belongs to the indexer". It is not a power. When we go from "teapot" to "silver", the questions and the weights stay the same. Only the key $$k^I_s$$ changes.

> [!DEFINITION] Dot product
> Multiply the numbers in matching places, then add. $$(1, 0) \cdot (3, -1) = 1 \times 3 + 0 \times (-1) = 3$$. It is large when two lists of numbers point the same way and the numbers in them are big.

Now do "teapot" by hand. Its key is $$(3, -1)$$. Judge 1 asks with $$(1, 0)$$, judge 2 with $$(0, 1)$$, and the trust is 2 and 1:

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

Call it for "teapot":

```python
q = [(1, 0), (0, 1)]
w = [2, 1]
print(index_score(q, w, (3, -1)))      # teapot: 6
```

### Why throw the minus signs away?

Now "silver". Its key is $$(-2, 2)$$: judge 1 finds a bad match, -2, and judge 2 finds a good one, 2.

| "silver" | With ReLU | Without ReLU |
|---|---|---|
| judge 1 | 0 | -2 |
| judge 2 | 2 | 2 |
| with trust 2 and 1 | $$2 \times 0 + 1 \times 2$$ | $$2 \times (-2) + 1 \times 2$$ |
| **score** | **2** | **-2** |

Judge 2 found a useful clue. Without ReLU, the bad match of judge 1 drowns it. With ReLU, a bad match counts as silence.

You can see both rules as a landscape, with our three words on it:

{{SCENE:ds_v32_judges|The score of Equation 1 as a height, over the match with judge 1 and the match with judge 2. With ReLU it is a folded roof that never goes below zero: teapot 6, silver 2, "and" 0. Switch ReLU off and the folds vanish. Then silver falls to -2. Turn the picture to see that the slope is now one flat sheet.}}

> [!TIP] Try it yourself
> What does "teapot" score without ReLU? Work it out, then run `index_score(q, w, (3, -1), relu=False)`.

<details><summary>The answer</summary>

It falls from 6 to 5. Judge 2 has a match of -1, and now it takes one point away.

</details>

> [!WARNING] A common mistake
> Apply ReLU to each judge's match **before** you multiply by the trust, not to the final sum. And do not read every vote as a "yes". The trust can be negative, so a good match with a distrusted judge lowers the score.

<details><summary>One step further: without ReLU, many judges do the work of one</summary>

Every judge looks at the same key. So without ReLU, the questions can be added up before the comparison:

$$
\sum_j w_j\,(q_j \cdot k) = \Big(\sum_j w_j\, q_j\Big) \cdot k
$$

Our two judges become one who asks $$2 \times (1, 0) + 1 \times (0, 1) = (2, 1)$$. Try it on "silver": $$2 \times (-2) + 1 \times 2 = -2$$, the same as in the table. You would pay for 64 judges and get one. This argument is ours, not the paper's.

Here it is in PyTorch, for all three words at once. The third word, "and", has the key $$(-1, -1)$$. The rows of `q @ k.T` are the judges, and the columns are the words:

```python
import torch

q = torch.tensor([[1., 0.], [0., 1.]])                 # two questions
w = torch.tensor([2., 1.])                             # two weights
k = torch.tensor([[3., -1.], [-2., 2.], [-1., -1.]])   # teapot, silver, and

print(w @ torch.relu(q @ k.T))    # with ReLU: 6, 2, 0
print(w @ (q @ k.T))              # without:   5, -2, -3
print((w @ q) @ k.T)              # one judge: 5, -2, -3
```

[![Terminal: the scores 6, 2 and 0 by both methods, and 5, -2, -3 without the ReLU](/img/papers/deepseek-v32/v32_part2_hand-run.png)](/img/papers/deepseek-v32/v32_part2_hand-run.png)

</details>

The paper gives a shorter reason for ReLU:

> [!PAPER] · §2.1 · page 3
> [![ReLU is chosen for throughput, and the indexer can run in FP8](/img/papers/deepseek-v32/p2-relu-fp8.png)](/img/papers/deepseek-v32/p2-relu-fp8.png)
>
> **What it says:** "We choose ReLU as the activation function for throughput consideration." The indexer has "a small number of heads and can be implemented in FP8".
>
> **What it means:**
>
> "Throughput" is how much work a chip finishes in a second. ReLU is about the cheapest step there is: compare with zero, done. FP8 means numbers of 8 bits, half the size of the usual 16. Smaller numbers need less memory traffic, and the right chip can work on them faster.
>
> A spine needs no fine print. A rough score is fine, as long as the right books come out near the top.

> [!TIP] From DeepSeek's own code
> The published code adds a few practical steps that the equation leaves out. It tells each question and key where its word stands in the text. It also mixes the numbers with a fixed rotation (a Hadamard transform), which keeps the dot products the same. Then it rounds them to 8 bits.

## What does a score cost?

DeepSeek's settings file gives the sizes, so we can count the multiplications in the big steps:

- **A score:** 64 judges times 128 numbers is $$64 \times 128 = 8{,}192$$. The 64 weights add 64 more, which we leave out.
- **A full read, while the model writes:** the main attention has 128 heads. Each compares 512 compressed numbers and 64 numbers for the place, 576 in all. Then it multiplies the 512 numbers by the share and adds them to its result. That is $$128 \times (576 + 512) = 139{,}264$$.

{{FIG:rk2_price|One full read costs as much arithmetic as 17 scores.}}

But scoring is not all the work. The model must also take the best tokens and read them. So let us time the three steps together, on a laptop: score, pick, read.

We used the real sizes of V3.2, filled with random 32-bit numbers, for one new token in one layer. We leave out the work of making the questions and keys, and of turning the result back into the model's own numbers:

```python
def score(qi, w, ki):
    """Equation 1 for one token. qi: (64, 128), w: (64,), ki: (tokens, 128) -> (tokens,)"""
    return w @ torch.relu(qi @ ki.T)
```

[![Terminal: time to read everything against time to score, pick and read 2,048 tokens](/img/papers/deepseek-v32/v32_part2_speed-run.png)](/img/papers/deepseek-v32/v32_part2_speed-run.png)

{{FIG:speed|At 131,072 tokens, reading everything takes 10.80 ms. Scoring everything and then reading 2,048 tokens takes 2.03 ms.}}

With a long text, the new way is 5.3 times faster here, not 17. The 17 counts multiplications, and a clock also sees the memory: scoring alone was only 6.9 times faster than reading everything. Picking and reading the 2,048 tokens brings that down to 5.3. With a shorter text it is only 1.8 times faster, because there is less to skip. A laptop is not DeepSeek's server, and this is one layer of one step. But you can see where the gain comes from.

> [!PAPER] · §2.3 · page 5
> [![The indexer still looks at every pair, but each look is cheap](/img/papers/deepseek-v32/p2-still-square.png)](/img/papers/deepseek-v32/p2-still-square.png)
>
> **What it says:** "Although the lightning indexer still has a complexity of" $$O(L^2)$$, "it requires much less computation".
>
> **What it means:**
>
> $$L$$ is the length of the text. Each new token makes the indexer look at all the tokens so far. A longer text has more tokens, and on average each has more to look at, so the total grows like $$L \times L$$.
>
> The staircase from Part 1 is still there. By our count for writing, a look by the indexer needs about 17 times fewer multiplications than a full read. The tokens that are picked pay for both.

## Does it find the right words?

Fast is useless if the marks are wrong. So we took a real model, Qwen2.5-0.5B, and did not change it. For each of three layers we trained two small indexers, one with ReLU and one without. Each had 300 steps to learn where that layer looks. Each indexer has 8 judges, with 32 numbers each.

How do we mark it? Attention gives every token a share, and the shares add up to 100%. A layer of Qwen has 14 heads, so we use their average. So:

1. Let the model read everything, and write down the shares.
2. Let the indexer choose 64 tokens, and add up their shares.
3. Compare with the best possible choice: the 64 largest shares.

For example, take shares of 50%, 30% and 20%, and a budget of two. The best choice holds 80%. A choice of the first and the third holds 70%.

We used Wikipedia texts that the indexer had never seen, and only tokens that had more than 512 tokens to choose from.

[![Terminal: share of attention on the picked tokens in three layers](/img/papers/deepseek-v32/v32_part2_real-run.png)](/img/papers/deepseek-v32/v32_part2_real-run.png)

{{FIG:picks|How much attention do the 64 chosen tokens hold? In this layer, the indexer comes within one point of the best possible choice.}}

Three things to take from this:

1. **The indexer is close to the best possible choice.** In layer 12, the best 64 tokens hold 85.6% of the attention, and the indexer's 64 hold 84.9%. The gap is largest in layer 18: 1.4 points.
2. **A simple rule is already good.** In layer 12, the first token plus the 63 latest holds 80.1%. The indexer adds about 5 points to that.
3. **Rounding changes little.** This is a different number, so do not compare it with the others. We rounded the questions and keys to 8 bits. On average, about 98% of the picks stayed the same. We did not measure what the other 2% cost.

> [!WARNING] What this test does not show
> The ReLU helped here by less than one point. Our indexer is tiny and so is the model, so this does not tell you how much ReLU matters in V3.2. We also measured attention, not the quality of the answers.

> [!TAKEAWAYS]
> - The lightning indexer gives each token so far one score. Only the tokens with the best scores count in the main reading.
> - Each head compares its question with the token's key. ReLU turns bad matches into 0. Then the weights add up the rest.
> - Comparing for a score costs 8,192 multiplications. While the model writes, a full read costs 139,264: about 17 times more.
> - In layer 12 of our small model, the indexer's picks held 84.9% of the attention. The best possible picks held 85.6%.

## Check yourself

<details><summary>Why can all 64 heads share one key?</summary>

The key says what the token is. The heads differ in their questions, not in what they look at. One key for each token also keeps the cache small.

</details>

<details><summary>What happens to a bad match before the votes are added?</summary>

ReLU turns it into 0, so it cannot drown a good match of another head.

</details>

<details><summary>Scoring is 17 times cheaper. Why was our test only 5.3 times faster?</summary>

The 17 counts multiplications, not time. On our laptop, scoring alone was 6.9 times faster. The model also has to pick the best 2,048 tokens and read them in full.

</details>

<details><summary>What does 84.9% not tell you?</summary>

It does not say that the answers stay good. It measures attention on a small model, in one layer.

</details>

Now each token has a score. Next, the model keeps the 2,048 tokens with the highest scores, or all if there are fewer. The current token is a candidate too. Only the kept tokens count in the main reading. For a short prompt, the model can read everything and hide the rest, as [Part 5](part-5-quality-and-cost.md) shows.

Two other pages cover this: [how the model picks the tokens](/writings/deepseek-what-sparse-attention-saves#part-2-top-k-selection-shared-by-all-heads) and [how the indexer learns](/writings/deepseek-sparse-attention-measured-and-trained#teaching-the-indexer-two-stages-of-continued-training). This series goes on with [Part 5](part-5-quality-and-cost.md): did the model get worse, and how much cheaper is it?

## The page on one map

{{MAP:part-2-the-lightning-indexer}}

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [DeepSeek's code](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/tree/main/inference) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)
