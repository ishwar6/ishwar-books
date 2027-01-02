---
title: "Balanced Steps for Big Tables"
description: "A table with 196 billion weights needs a training rule that stores little and treats rare rows fairly. We follow Algorithm 1 by hand and train a small model with three rules."
part: 9
covers: "§2.5, Equation 7, Algorithm 1"
date: 2027-01-02
tags: [deepseek, optimization, muon, sinkhorn, embeddings, llm]
---

The new phone book has 768 million rows. Every evening, Mira corrects it. Some names were asked for a thousand times today, most of them never. A thousand people report an error in one row, and one person reports an error in another. Should the first correction be a thousand times as large?

And there is a second problem. For every number in the book, her old method keeps two more numbers in a notebook. The notebooks are now thicker than the book.

V4.1 uses a new rule for its large tables. It needs one notebook, and it gives every row that changes a step of the same size.

## Why not the usual rule? {§2.5}

Training changes each weight a little, again and again. The signal for a change is the **gradient**: for each weight, it says how the error changes if the weight grows a little. A step goes the other way, so that the error falls. The **optimizer** is the rule that turns gradients into steps.

The most used rule is **Adam**. For every weight it stores two numbers: the average of the last gradients, called **momentum**, and the average of their squares. It divides the first by the root of the second. So a weight with small gradients can take steps as large as one with large gradients.

> [!PAPER] · §2.5 · page 15
> [![Adam for the Engram tables would need much memory](/img/papers/deepseek-v41/p9-memory.png)](/img/papers/deepseek-v41/p9-memory.png)
>
> **What it says:** Adam for the new tables "substantially increases the optimizer-state memory footprint". So the authors train the Engram tables, the token list and the output list with "a momentum-based update followed by Sinkhorn balancing". It "requires only a momentum buffer while empirically outperforming Adam".
>
> **What it means:**
>
> The **optimizer state** is the notebook. For 196 billion weights, Adam needs $$2 \times 196 = 392$$ billion extra numbers. The new rule keeps only the average of the gradients: 196 billion. Half of the notebook is gone.

{{FIG:rk9_memory|What is stored for each weight during training.}}

But the second notebook had a job. Without it, frequent rows get large steps and rare rows tiny ones. The new rule must repair this in another way.

## Make rows even, then columns {§2.5}

A table has a shape that we can use. Each **row** belongs to one token, or to the few phrases that share it. Each **column** is one feature, one place in the list of numbers. The idea is to scale whole rows and whole columns until all are equally strong.

> [!PAPER] · §2.5, Equation 7 · page 15
> [![Equation 7: scaling rows and columns](/img/papers/deepseek-v41/p9-eq7.png)](/img/papers/deepseek-v41/p9-eq7.png)
>
> **What it says:** "Sinkhorn balancing finds diagonal scaling matrices" for rows and for columns, so that the mean square of each row and of each column is about 1. Rows that are nearly zero are left out, as we will see below.
>
> **What it means:**
>
> A **diagonal matrix** in front of a table multiplies each row by its own number. Behind a table, it multiplies each column by its own number. So nothing is mixed. Only volumes are turned up and down.

$$
\Delta = \sqrt{n}\; D_r\, \hat G\, D_c, \qquad \frac1n \sum_{j} \Delta_{ij}^2 \approx 1, \qquad \frac1m \sum_{i} \Delta_{ij}^2 \approx 1
$$

| Sign | Meaning |
|---|---|
| $$\hat G$$ | the averaged update, a table with $$m$$ rows and $$n$$ columns |
| $$D_r, D_c$$ | one volume for each row, one for each column |
| $$\Delta$$ | the balanced step |

There is no direct formula for the volumes. You find them by taking turns: fix the rows, then the columns, then the rows again. Each turn disturbs the last one a little, and less each time. The method is named after Richard Sinkhorn. [The V4 series](/papers/deepseek-v4/part-3-safer-shortcuts) uses it in another place.

{{FIG:rk9_turns|A larger square is a larger number. One strong row at the start, three equal ones at the end.}}

> [!PAPER] · §2.5, Algorithm 1 · page 16
> [![Algorithm 1: momentum update with Sinkhorn balancing](/img/papers/deepseek-v41/p9-algorithm.png)](/img/papers/deepseek-v41/p9-algorithm.png)
>
> **What it says:** the rule takes the weight, the gradient and the momentum, and "an odd number of normalization steps". Line 5 is there to "Mask near-zero rows", line 18 to "Match the update magnitude of Adam".
>
> **What it means:**
>
> Read it in four pieces:
>
> - **Lines 1 and 2:** mix the new gradient into the old average. Then mix it in once more, so that the newest signal counts a little extra. This is called **Nesterov momentum**.
> - **Lines 3 to 5:** take the length of each row of the update. If it is at most a thousandth of the average length, the row is set to zero and stays still.
> - **Lines 6 to 16:** in turn, divide each row by its length, then each column by its length. A tiny number is added to each length, so nothing is divided by zero.
> - **Lines 17 to 19:** multiply by $$\sqrt n$$, by 0.18 and by the **learning rate**, the general size of steps. Subtract the result from the weights.

**By hand.** Three tokens, two features. The first token is frequent, so its numbers are large:

[![Terminal: the algorithm on a table of three rows, and Muon on two heads](/img/papers/deepseek-v41/v41_part9_sinkhorn-run.png)](/img/papers/deepseek-v41/v41_part9_sinkhorn-run.png)

Take the first row, $$(6, 8)$$. Its length is $$\sqrt{36 + 64} = 10$$, so it becomes $$(0.6, 0.8)$$. The third row, $$(0.02, 0.06)$$, is more than 100 times weaker. It becomes $$(0.32, 0.95)$$. After one turn, both are equally strong.

Then come the columns, and the rows once more. At the end, all numbers are multiplied by $$\sqrt 2$$. Now measure the **RMS**, the root of the mean square: each row has the size 1.00, and the columns have 0.98 and 1.02. After 21 turns, the columns are 1.000 too. The number of turns is odd, so the last turn is always a row turn. That is why the rows are exact and the columns only nearly.

**Why times the root of $$n$$?** A row of $$n$$ numbers with length 1 has the mean square $$1/n$$. To make it 1, each number must be multiplied by $$\sqrt n$$. Here it is $$\sqrt 2$$.

> [!PAPER] · §2.5 · page 15
> [![Rows are tokens, columns are features](/img/papers/deepseek-v41/p9-equal.png)](/img/papers/deepseek-v41/p9-equal.png)
>
> **What it says:** the procedure "approximately equalizes the row-wise and column-wise RMS of the update matrix". A row is "one token index or n-gram identity", and a column "encodes one hidden feature".
>
> **What it means:**
>
> RMS is the typical size of the numbers in a row or column. Even rows mean that a rare token can take full steps when it finally appears. Even columns mean that the change is spread over all features.
>
> The mask matters for a phone book. Most of its rows are not asked for in a given step, and their old momentum fades. Without the mask, a tiny leftover of old momentum would be blown up to a full step.

{{SCENE:pp_v41_table|A table with one strong row. Take the turns one by one and watch the sizes at the edges become even. Here each turn brings the RMS to 1, so the numbers are larger than in the output above, with the same pattern.}}

## Does it learn as well as Adam?

The paper says that the new rule is better, and gives no table. So we tried it, in small. Our model sees four tokens of Wikipedia and predicts the next one. It has one table for reading tokens and one for scoring the next token, with 20,000 rows each. They hold almost all of its weights. It has no Engram.

We trained the tables with three rules, and each rule with four learning rates. The **test loss** says how surprised the model is by the true next token of a new text. Smaller is better.

[![Terminal: three rules for the tables of a small model](/img/papers/deepseek-v41/v41_part9_train-run.png)](/img/papers/deepseek-v41/v41_part9_train-run.png)

In our small test, the new rule does **not** win. Its best loss is 5.348. Adam reaches 5.182 with twice the storage, and even momentum alone reaches 5.222.

So we cannot confirm the claim at our size. We can only guess why. Most words in a text are frequent ones, and our model is trained for only 3,000 steps. A rule that gives rare rows the same step as frequent ones may need far more text before this pays.

One thing does agree with the paper. Of the four learning rates, 0.003 was the best for Adam and for the new rule. That fits the purpose of line 18, which should make the steps about as large as those of Adam. But we did not measure the size of the steps.

{{FIG:rules|For each rule, the best of its four step sizes. In this small test, the new rule is last.}}

> [!WARNING] What this test does not show
> Our tables have 5 million weights and V4.1 has 196 billion in Engram alone. We used 3 turns, and the paper uses 11. We ran each setting once, for a short time. The three rules also differ in more than the balancing. So the test shows that the rule learns, with half of Adam's extra numbers for the tables. It says nothing about the result at the size of V4.1.

## A Muon for each head {§2.5}

For the ordinary matrices, V4.1 keeps **Muon**, the rule of V4. In short: it makes the step equally strong in every direction. [The V4 series](/papers/deepseek-v4/part-7-the-muon-optimizer) has a whole page on it. One thing is new.

> [!PAPER] · §2.5 · page 15
> [![Head-wise Muon](/img/papers/deepseek-v41/p9-heads.png)](/img/papers/deepseek-v41/p9-heads.png)
>
> **What it says:** usual Muon "uses one preconditioner for all heads", and head-wise Muon "provides different preconditioners for different heads". This can "better handle the heterogeneity across attention heads", and it "outperforms vanilla Muon".
>
> **What it means:**
>
> A layer asks 64 questions at once, one for each **head**. Their weights lie side by side in one large matrix. A **preconditioner** is the correction that Muon calculates from the matrix. If one head has much larger gradients than the others, the common correction is made for this loud head. The quiet ones get too small a step.
>
> So the matrix of the questions is cut into 64 pieces, and each piece gets its own correction.

The last lines of our first output show it, with the exact form of the correction that Muon only comes close to. Head 2 has an update that is 20 times smaller. With one Muon for both heads, its step is still 3.9 times smaller. With one Muon for each, both steps are equal.

{{FIG:heads|Numbers from our example with two heads of 32 by 32 weights.}}

## Who gets which rule? {§2.5}

> [!PAPER] · §2.5 · page 15
> [![Which weights get which rule](/img/papers/deepseek-v41/p9-who.png)](/img/papers/deepseek-v41/p9-who.png)
>
> **What it says:** "AdamW" stays for the norms and other small things. "Muon" is for the matrices, with "head-wise Muon for Query and Key weights". The balanced update "also uses Nesterov momentum but does not apply weight decay".
>
> **What it means:**
>
> Three kinds of weights, three rules:
>
> - **Tables** (Engram, the token list, the output list): momentum and Sinkhorn. Here, rows and columns have a meaning.
> - **Matrices in the layers:** Muon. Here directions matter, not single rows.
> - **Norms, biases and scales:** AdamW. There is no matrix to balance.

How long the model was trained, and with which settings, is not a topic of this series.

> [!TIP] Try it yourself
> Take the table with the rows $$(3, 4)$$ and $$(0, 2)$$. Do the first turn (rows) and the second turn (columns).

<details><summary>The answer</summary>

Rows: $$(0.6, 0.8)$$ and $$(0, 1)$$. Columns: the first has the length 0.6, the second $$\sqrt{0.64 + 1} = 1.281$$. So the table becomes $$(1, 0.625)$$ and $$(0, 0.781)$$.

</details>

> [!TAKEAWAYS]
> - Adam keeps two extra numbers for each weight. For the new tables, that would be 392 billion.
> - The new rule keeps one. It replaces the second by scaling rows and columns until they are nearly even.
> - Rare rows then learn with full steps, and rows with almost no update stay still.
> - In our small test, the new rule learned with half the storage, but Adam and plain momentum did better.
> - For questions and keys, Muon now works on each attention head alone, so that loud heads do not drown quiet ones.

## Check yourself

<details><summary>Why is this rule a good fit for a phone book, but not for every matrix?</summary>

In a phone book, each row is a thing of its own, a token or a phrase. Scaling it makes sense. In a layer matrix, a single row has no such meaning, and the important directions may lie across many rows.

</details>

<details><summary>What would happen, without the mask, to a row that was not used for a long time?</summary>

It still has a tiny rest of old momentum. Dividing by its tiny length would turn this rest into a full step, in an old and meaningless direction.

</details>

<details><summary>Why is the number of turns odd?</summary>

The turns start with rows. With an odd number, they also end with rows. So every row that is not masked gets a step of the same size.

</details>

The model is designed and can be trained. Now somebody must run it on real machines, without waiting for data. [Part 10](part-10-the-engine-room.md) goes down to the engine room.

## The page on one map

{{MAP:part-9-balanced-steps-for-big-tables}}

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)
