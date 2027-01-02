---
title: "Look It Up, and Guess Ahead"
description: "Two helpers stand beside the main model. One is a phone book with 768 million rows. The other writes five guesses, and the large model checks as many as are worth it."
part: 8
covers: "§2.4.2, §2.4.3, §3.1.3"
date: 2027-01-02
tags: [deepseek, engram, speculative-decoding, memory, llm]
---

Ask an archivist for a phone number, and you do not want them to think. You want them to open the phone book.

Ask for the end of a well-known sentence, and a young helper can say it while the expert is still breathing in. The expert only has to nod.

V4.1 has both. The phone book is called **Engram**. The helper is called **DSpark**. Both have papers of their own, and the site has pages on them. Here we look at how V4.1 uses them, and we do the counting.

## The phone book {§2.4.2}

After "Alexander the" comes "Great". A model can learn this phrase by sending its words through many layers of calculation. But what belongs to a fixed phrase can also be looked up. So for the last few words that it has **read**, the model opens a table and takes out a row of learned numbers. The row does not name the next word. It helps to predict it.

> [!PAPER] · §2.4.2 · page 13
> [![Engram separates memory from calculation](/img/papers/deepseek-v41/p8-engram.png)](/img/papers/deepseek-v41/p8-engram.png)
>
> **What it says:** Engram is there "to decouple memorization from computation". The authors keep the design of their earlier paper, with "multi-head hashing" and a gate. They "omit the short causal convolution", and train the tables in a new way.
>
> **What it means:**
>
> For each token of text, the model takes the last 2, 3 and 4 tokens as phrases. Picture tokens take no part: in the published code, no phrase reaches across a picture. Each phrase gives row numbers in large tables. The rows hold trained numbers. A small step turns them into an addition to the state of the token.
>
> A **gate** decides how much. If the phrase means nothing here, the gate stays almost closed. What was left out is a small extra step that mixed neighbouring results. The new training is the subject of [Part 9](part-9-balanced-steps-for-big-tables.md).

{{FIG:rk8_lookup|A phrase of three tokens on its way. The row numbers here are invented.}}

[Our page on V4.1](/writings/deepseek-one-cache-for-many-layers) shows the calculation of a row number step by step. In short: multiply each token number by a fixed large number, mix the results, divide by the size of the table, and take the rest. This is called **hashing**. Before that, V4.1 gives some nearly equal tokens the same number.

> [!PAPER] · §2.4.2 · page 13
> [![Two modules, three phrase lengths, eight heads, 16 million rows](/img/papers/deepseek-v41/p8-tables.png)](/img/papers/deepseek-v41/p8-tables.png)
>
> **What it says:** there are "196B Engram parameters evenly across two modules", for phrases of 2, 3 and 4 tokens, "with 8 hash heads". Each head has "a table of approximately 16M entries, with table sizes chosen to be distinct primes". They sit "at layers 1 and 14".
>
> **What it means:**
>
> A **head** here is one table with its own way to calculate the row. So every phrase has 8 rows, one in each table. A **prime** is a number that only 1 and itself divide. With different primes, two phrases that meet in one table will hardly ever meet in the next one too.

Let us count the weights. For each length, the eight rows together give 2,048 numbers, so one row has 256. With two modules, three lengths, eight tables and 16 million rows, we get:

$$
2 \times 3 \times 8 \times 16{,}000{,}000 \times 256 \approx 196.6 \text{ billion}
$$

And how much is used for one token? Only its own rows:

$$
2 \times 3 \times 8 = 48 \text{ rows}, \qquad 48 \times 256 = 12{,}288 \text{ numbers}
$$

So the tables add 196.6 billion weights to a 552-billion model, and each token touches less than one ten-millionth of them. Fetching and mixing these rows is a little work. But a longer phone book does not make it more: the number of rows for a token stays 48.

## What if two phrases share a row?

There are far more phrases than rows. In one table, different phrases must meet. Is that bad?

We took 3 million bytes of Wikipedia, about as many letters, and cut them into DeepSeek's tokens. That gives 470,587 different phrases of three tokens. With a simple hash of our own, we put them into tables with about 100,000 rows:

[![Terminal: size of the tables, and phrases that share all their rows](/img/papers/deepseek-v41/v41_part8_table-run.png)](/img/papers/deepseek-v41/v41_part8_table-run.png)

With one table, 99.1% of the phrases share their row with another one. That is a broken phone book. With two tables, only 0.003% share **both** rows. With three, we found none. So the combination of rows is almost unique, even if each single row is crowded.

Look at another number in the output: 87% of these phrases occur only once. So most phrases are rare. Their rows can still be busy, because other phrases share them. Part 9 deals with rows that are really rare.

## The row is known early {§3.1.3}

> [!PAPER] · §3.1.3 · page 18
> [![Tables are split by row, and looked up in advance](/img/papers/deepseek-v41/p8-rows.png)](/img/papers/deepseek-v41/p8-rows.png)
>
> **What it says:** the tables are "partitioned by row". The row numbers "depend solely on the input token sequence". So the lookup is started "before each pipeline stage begins processing". The corrections are "returned to their owning ranks" later.
>
> **What it means:**
>
> The tables take about 197 GB, with 8 bits for each number. In training, the rows are shared out, so that each GPU keeps only some of them. A lookup may have to travel. But here is the good part: to know the row, you need only the text. You need no layer, no state, nothing that must first be calculated.
>
> So the trip starts early, while the GPU is busy with other things. When the layer needs the row, it should already be there.

In service, the same trick lets the tables lie in the main memory of the machine, outside the GPU. The layers are counted from 0. While layer 0 works, the rows for layer 1 are already on their way.

## The helper who guesses {§2.4.3}

Now the second helper. A large model writes one token for each walk through all layers. If few users are there, most of that time goes into fetching weights. So a small model guesses the next five tokens, and the large one checks them together in one walk. Most of the fetched weights serve all places, so this usually takes only a little longer than making one token. Only the experts can differ from place to place.

This is **speculative decoding**. [This page](/writings/llm-inference-4-speculative-decoding) explains it, and why the answers do not get worse.

> [!PAPER] · §2.4.3 · page 14
> [![Three blocks, five guesses, a Markov head and a confidence head](/img/papers/deepseek-v41/p8-draft.png)](/img/papers/deepseek-v41/p8-draft.png)
>
> **What it says:** the guesser makes "five draft positions in parallel, while a lightweight Markov head models dependencies among the draft tokens". A "confidence head predicts per-position conditional acceptance probabilities". A scheduler uses them "to dynamically select the verification length for each request".
>
> **What it means:**
>
> - **In parallel:** one short walk through three small layers gives first scores for all five places.
> - **Markov head:** guesses made at the same time do not know each other. So a tiny extra step goes from left to right and lets each guess look at the one before it.
> - **Confidence head:** for each guess, it says how likely the large model will accept it, if all guesses before it were accepted.

The last "if" matters. One wrong guess ends the chain:

{{FIG:rk8_chain|The large model keeps the first two, replaces the third, and drops the rest.}}

So the chance that guess $$k$$ is used is a product. Let $$c_j$$ be the confidence of guess $$j$$:

$$
s_k = c_1 \times c_2 \times \dots \times c_k
$$

And the number of tokens that one step gives is, on average,

$$
E = 1 + s_1 + s_2 + \dots + s_m
$$

if $$m$$ guesses are checked. The 1 is there because the large model always makes one token itself. It is the correction after a wrong guess, or one more token if all guesses pass.

**An example.** A chat answer has the confidences 0.85, 0.80, 0.75. Then $$s = 0.85,\ 0.68,\ 0.51$$, and $$E = 1 + 0.85 + 0.68 + 0.51 = 3.04$$ tokens for one step.

{{FIG:alive|Chances that we made up for three kinds of text. For chat, the third point is the 0.51 from the example.}}

## How many guesses are worth a check? {§2.4.3}

If checking were free, we would always check all five. On a quiet server it almost is. On a busy one, each checked token takes a place that another user could have.

The DSpark paper has a simple rule. Take all guesses of all users. Start with the one that is most likely to survive. Keep adding guesses as long as the whole server makes more tokens per second. We built a small version, with invented confidences and an invented server:

[![Terminal: survival chances and the plan under three loads](/img/papers/deepseek-v41/v41_part8_draft-run.png)](/img/papers/deepseek-v41/v41_part8_draft-run.png)

{{FIG:load|Our example server. The dashed line is the speed without guesses.}}

On the quiet server, everybody gets all five checks. With 300 requests, code gets 5, chat 2 and the poem none. Why none? There, a check costs 0.03 milliseconds in our settings, and in this time the server makes $$22.31 \times 0.03 \approx 0.67$$ tokens. The first guess for the poem brings only 0.60.

 With 1,500, only code gets any, and only 3. There, checking everything would even be **slower** than making no guesses at all.

{{SCENE:pp_v41_draft|Three texts with five guesses each. Turn the load of the server up, and see which guesses are still checked.}}

> [!PAPER] · §2.4.3 · page 14
> [![The guesser is trained while the main model is frozen](/img/papers/deepseek-v41/p8-frozen.png)](/img/papers/deepseek-v41/p8-frozen.png)
>
> **What it says:** DSpark comes after the main training. The authors "train only DSpark while keeping the backbone frozen". Later it learns along with the main model, but "without propagating gradients from the DSpark objective into the backbone". It speeds up service and "rollout generation for RL and OPD", the writing of practice answers in later training.
>
> **What it means:**
>
> A **gradient** is the signal that tells weights how to change. The guesser's signal stops at its own door. So the main model never becomes worse just to be easier to guess.
>
> Its training goes on in the later stages, because the main model changes there. A guesser that copies an old version would be accepted less often.

> [!WARNING] What these tests do not show
> The collision count is a fact about hashing and our text. It does not show that Engram makes answers better. The server and its confidences are invented. They show why the best number of checks depends on the load, not how fast V4.1 is. The paper gives no separate score for either helper.

> [!TIP] Try it yourself
> Five guesses have the confidence 0.9 each. How many tokens does one step give, on average, if you check all five? And how many if you check only two?

<details><summary>The answer</summary>

The survival chances are 0.9, 0.81, 0.729, 0.6561 and 0.59049. All five: $$1 + 3.686 \approx 4.69$$. Two: $$1 + 0.9 + 0.81 = 2.71$$.

</details>

> [!TAKEAWAYS]
> - Engram is a phone book for phrases of 2, 3 and 4 tokens, with 196 billion weights. Each token reads only 48 rows.
> - Single rows are shared by many phrases. Several tables together tell them apart.
> - The row depends only on the text, so it can be fetched in advance.
> - DSpark guesses five tokens in one short walk. A guess counts only if all before it are right, so the chances multiply.
> - The busier the server, the fewer guesses are worth a check.

## Check yourself

<details><summary>Why does a table of twice the size not make a token more expensive?</summary>

The token still reads 48 rows. Only the storage grows, and the calculation of a row number costs the same.

</details>

<details><summary>Why is a confident fifth guess worth little after a weak second one?</summary>

It counts only if guesses 1 to 4 are all accepted. If the second has a chance of 0.3, the fifth survives with at most 0.3, however confident it is.

</details>

<details><summary>Why may the guesser not train the main model?</summary>

The main model would then be pushed to be predictable for the small one. That is a different goal from giving good answers.

</details>

196 billion new weights must also be trained. The usual optimizer needs two extra numbers for each weight. [Part 9](part-9-balanced-steps-for-big-tables.md) finds a way with one.

## The page on one map

{{MAP:part-8-look-up-and-guess-ahead}}

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the Engram paper](https://arxiv.org/abs/2601.07372) · [the DSpark paper](https://arxiv.org/abs/2607.05147) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)
