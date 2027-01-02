---
title: "The Whole Paper on One Page: A Long Memory in Little Room"
label: Summary
order: -1
description: "DeepSeek-V4.1-Flash from start to end in one lesson: why agents drown in memory, four ways to make it small, how the model practises, and how to read its results."
covers: "The whole paper, in short"
date: 2027-01-02
tags: [deepseek, kv-cache, long-context, mixture-of-experts, agents, llm]
---

## The paper in five sentences

1. An **agent**, a model that opens files and runs programs, reads far more than it writes. The memory of all this has become a bottleneck.
2. DeepSeek-V4.1-Flash keeps 890 bytes for each token of a long text, about a quarter of what V4-Flash needs, and stores about an eighth on disk.
3. Four ideas make this cheaper: read with half of the model, share one memory between layers, make short-lived parts again, and use 4-bit numbers.
4. Then it practises on a very large number of tasks that other models helped to build, and it learns to think briefly or for long.
5. After this practice, it beats V4-Flash in every test with a score for both. Before it, it knew fewer facts than the much larger V4-Pro.

This page explains each of these sentences.

## The problem: old text comes back at every step

An assistant looks for an error in a program. It has already read 100,000 **tokens**. A token is a word or a part of one. Now it opens one more file, with 1,000 tokens, and answers with 10.

Must it read the 100,000 old tokens again? If nothing was saved, yes: 101,000 tokens for an answer of 10. So the model saves its work. For each token it stores **keys**, by which the token is found later, and **values**, which are then used. A later token asks with a **query**, compares it with the keys, and mixes the values that fit. This is **attention**.

The store is the **KV cache**, the memory of the text. Now mainly the 1,000 new tokens must be read.

But the memory needs room. V4-Flash keeps 3,514 bytes for each token. For our 100,000 tokens, that is

$$
100{,}000 \times 3{,}514 \approx 351 \text{ million bytes}
$$

While the model works, this lies in the fast memory of the GPU, which is small and shared by many users. Between two steps it waits on disk, and then it must be carried back.

So each step has three costs: the work of reading, the room for the memory, and the time to move it. We will use these 100,000 old and 1,000 new tokens again.

**A picture for the model.** Think of a house with 40 floors. Each floor is a **layer**, one step of calculation. A token climbs from floor to floor. On many floors stands a cabinet: the list of keys and values that this layer has made. In V4-Flash, 41 of 43 layers fill a cabinet, all about the same text.

## Idea 1: read with half of the model {§2.2}

**The problem.** The answer comes from the top floor. So the last token must climb all the way. But all the others climb only to fill the cabinets upstairs. Each layer makes its entries from its own **state** of the token, the list of numbers that describes it on this floor. This state exists only after all floors below.

**The idea.** Fill the upper cabinets from the middle of the house. The paper calls the lower half **encoder** and the upper half **decoder**. Every token passes the lower half. Its state at the end of that half is used to make the entries for the upper half:

$$
C_l = H_{L/2}\, W_l
$$

Here $$L$$ is the number of layers, and $$H_{L/2}$$ holds the states after the lower half. $$W_l$$ is a trained table of weights, and $$C_l$$ are the entries for the upper layer $$l$$. If a token has the state $$(2, 1)$$ and the weights are $$\begin{pmatrix}1 & 0\\ 1 & 3\end{pmatrix}$$, its entry is $$(2 + 1,\ 0 + 3) = (3, 3)$$. One small product, and no climb.

{{FIG:rk3_who|An upper layer still asks its own question. What it looks up was made at the end of the lower half.}}

**What it changed.** Count one token on one floor as one unit of work. Our 1,000 new tokens cost $$1{,}000 \times 40 = 40{,}000$$ units in a usual model of 40 layers. Here they cost about half, because only the newest 128 tokens must still go to the top. We come to them in Idea 3. If all notes on the old text are still there, that is

$$
1{,}000 \times 20 + 128 \times 20 = 22{,}560 \text{ units, or } 56\%
$$

For longer pieces of text, this comes close to 50%. Writing does not get cheaper: a new token needs all 40 floors. [Part 3](part-3-read-with-half-the-model.md) has the derivation and a test.

## Idea 2: one cabinet for many floors {§2.3}

**The problem.** The upper half could now have 20 cabinets, all made from the same state. And the lower half has its own. Do they all need to exist?

**The idea.** No. In V4.1, only 4 of the 40 layers keep a list of the whole text. Nearly all others look into the nearest list below them. The plan has three kinds of layers:

- **Full:** the layer writes a list, and chooses up to 512 entries in it that seem useful now.
- **Reindex:** it borrows the list, but chooses again.
- **Reuse:** it borrows the list and the choice.

Four layers are Full, four are Reindex and 30 are Reuse. The first two layers have no far look at all.

Borrowing a list saves room, and borrowing a choice saves work. Still, each layer asks its own question about the chosen entries.

The bytes for each token are a sum over the lists:

$$
b = \sum_{\text{lists}} \frac{e}{m}
$$

Here $$e$$ is the size of one entry in bytes, and $$m$$ is how many tokens share one entry. In V4.1, $$e = 356$$. Three lists in the lower half have $$m = 2$$. The one list in the upper half has $$m = 1$$. So

$$
b = 356 \times \left(\tfrac12 + \tfrac12 + \tfrac12 + 1\right) = 890
$$

{{SCENE:pp_v41_house|The 40 floors with their four cabinets. Send a token that is read, and then a token that is written. The first one leaves the house halfway up.}}

**What it changed.** Suppose each of the 38 layers with a far look kept its own list. The 18 lower ones would leave half an entry for each token, the 20 upper ones a whole entry. That would be $$356 \times (9 + 20) = 10{,}324$$ bytes. Sharing brings this to 890.

The paper shows no test of what sharing costs in quality. In our small model, which had to repeat letters from far back, 2 shared lists worked as well as 7 separate ones. [Part 4](part-4-one-memory-for-many-layers.md) opens every cabinet.

## Idea 3: make the newest notes again {§3.2}

**The problem.** Nearly every layer looks at the text in two ways. The lists above are the far look. For the close look, every layer also keeps full notes on the newest 128 tokens. This is its **window**. The paper writes SWA for it, sliding-window attention.

One window is small. But V4 saved all windows on disk twice in each step, after the question and after the answer. With many short steps, they filled nearly half of the stored memory, although the next step makes them old.

**The idea.** Do not keep them on disk. Keep those of the lower half for a few minutes in the main memory of the machine. If one is missing later, compute it again.

Doing this exactly is expensive. A window depends on the window of the layer below, which reaches further back, and so on down the house. For 40 layers, one would read $$40 \times 128 = 5{,}120$$ old tokens again. V4.1 reads only the last 128, and accepts that the first of them have a shorter close look. (The far look still sees all.) So the result is close, but not equal. The paper calls this **bounded replay**.

The windows of the upper half are never kept. They are made this way each time a prompt is read. That is the $$128 \times 20$$ in Idea 1.

**What it changed.** Let $$s$$ be the share of the windows in the old store. They disappear, and the rest shrinks to a quarter:

$$
\frac{\text{new}}{\text{old}} \approx (1 - s) \times \frac14 = \frac12 \times \frac14 = \frac18 \quad \text{for } s = \tfrac12
$$

{{FIG:rk1_disk|In V4.1, the windows are not kept on disk. What is left shrinks to a quarter.}}

The authors report a "negligible" effect on the answers and give no table. In our small model, which guesses the next letter, the average error hardly moved. Yet the chance of a single letter still changed by as much as 0.17. [Part 5](part-5-only-the-last-128.md) shows how we measured it.

## Idea 4: write with four bits {§2.4.4}

**The problem.** An entry has 512 numbers. In V4, most of them had 8 bits. Half of the bits would be half of the room. But 4 bits allow only 15 different values: 0, 0.5, 1, 1.5, 2, 3, 4 and 6, each with plus or minus. How can they hold both 12 and 0.3?

**The idea.** Let 16 neighbours share a **scale**. Divide by it, round, and store:

$$
k \approx \frac{\max_i |x_i|}{6}, \qquad q_i = \text{nearest}\left(\frac{x_i}{k}\right), \qquad \hat x_i = k\, q_i
$$

Here $$x_i$$ are the 16 numbers, $$k$$ is their scale, $$q_i$$ is what is stored, and $$\hat x_i$$ is what is read back. "Nearest" means the nearest of the 15 values. The sign $$\approx$$ is there because $$k$$ itself is rounded to 8 bits, and it never becomes 0. The rule comes from the published code.

An example with three of the 16 numbers: 12, 3 and 0.3. The scale is $$12 / 6 = 2$$. Divided, they are 6, 1.5 and 0.15, and stored as 6, 1.5 and 0. We read back 12, 3 and 0. The large ones survive, and the small one is lost. With only 16 numbers in a group, one large number does little damage.

{{FIG:rk6_bits|Above: one number of 4 bits. Below: 16 of them with their shared scale of 8 bits.}}

**What it changed.** The numbers need $$512 \times 4 / 8 = 256$$ bytes and the 32 scales one byte each: 288 bytes. V4 needed 584. A small key for finding the entry adds $$128 \times 4 / 8 + 4 = 68$$, so $$e = 288 + 68 = 356$$.

The model already meets this rounding in training, so that it learns to live with it. The windows keep 8 bits, because they proved sensitive. [Part 6](part-6-four-bits-for-the-memory.md) squeezes the memory of a real model and compares formats.

**The four ideas together.** Our 100,000 tokens now need 89 million bytes in place of 351 million. And writing stays cheap when the text grows. The paper counts the calculations for one new token, where a calculation with fewer bits counts less. From 4K to 1M tokens of text, this work rises by only about a quarter.

## Around the memory: a faster and larger machine {§2.1, §2.4, §2.5, §3.1}

**Many specialists.** V4.1-Flash has 552 billion weights in its main part. Nearly all are **experts**, small networks inside the layers. Each token uses 6 of 384 in a layer, and one more that always works. So only 16 billion weights work on a token that is written, and 8 billion on one that is read.

Pictures enter the same house: a small network turns each square of 42 × 42 points into one token. The busiest experts are made less attractive, so that the work stays fair, separately for text and for pictures. [Part 2](part-2-the-whole-machine.md) counts everything.

**One walk in place of four.** Between two blocks of work, each token travels on $$n = 4$$ parallel streams of $$d = 5{,}120$$ numbers. Before each block, a small recipe $$A$$ mixes them into one input.

The recipe depends on all numbers of the token, so it is ready only when all were read. Then they must be read again for the mix. V4 used $$A_l$$, made from the streams of this moment. V4.1 uses $$A_{l-1}$$, the recipe of the block before, which is already there:

$$
X_{l+1} = B_l X_l + C_l\, F_l(A_{l-1} X_l)
$$

$$X_l$$ are the streams, $$F_l$$ is the block, and $$B_l$$ and $$C_l$$ say how the old streams and the result are mixed. (This $$C_l$$ is not that of Idea 1.) One walk now reads four streams and the result of the block. It writes four streams and the next input. That is $$(2n + 2)\,d = 10\,d$$ numbers, half of the $$(4n + 4)\,d = 20\,d$$ of V4. [Part 7](part-7-read-the-stream-once.md) derives both.

{{FIG:rk7_wait|Above: in V4, the mix waits for the end of the walk. Below: an older recipe is already there.}}

**A phone book.** Some knowledge need not be calculated, only looked up. **Engram** is a set of tables with 196 billion more weights. The last 2, 3 and 4 tokens point to rows in them.

Each token reads $$2 \times 3 \times 8 = 48$$ rows: two places in the model, three phrase lengths, eight tables. A larger book does not mean more rows to read. The row depends only on the text, so it can be fetched early.

**A helper who guesses.** **DSpark** is a small network that guesses five tokens at once. The large model checks several guesses in one pass, which is faster than making them one by one. A wrong guess ends the chain, so a second guess counts only if the first was right. One token always comes from the large model itself. With the chances $$c_1, c_2, \dots$$ that a guess is right when all before it were, one pass gives on average

$$
E = 1 + c_1 + c_1 c_2 + \dots
$$

tokens. With 0.9 and 0.8, two checked guesses give $$1 + 0.9 + 0.72 = 2.62$$. On a busy server, fewer guesses are worth a check. [Part 8](part-8-look-up-and-guess-ahead.md) has both helpers.

**Fair steps for rare rows.** In training, a usual rule (Adam) stores two extra numbers for each weight. For the phone book, that is 392 billion. The new rule stores one, and then makes all rows and columns of the update about equally strong. Only rows near zero are left alone. It takes turns: each row, each column, and so on.

In the first turn, a frequent row $$(6, 8)$$ has length 10 and becomes $$(0.6, 0.8)$$. A rare row $$(0.02, 0.06)$$ becomes $$(0.32, 0.95)$$. Now both can learn. The paper says that this beats Adam. In our small test it did not. [Part 9](part-9-balanced-steps-for-big-tables.md) shows the test.

**Less waiting.** During training, data is sent and loaded while the chips calculate. In service, pictures, reading and writing have separate groups of machines. And many small programs are fused into few: most layers need only 15 to read and 11 to write. [Part 10](part-10-the-engine-room.md) draws the schedules.

## Practice: from reading to doing {§5.1, §5.2}

After its first training, the model can continue a text. It has not yet learned to work. The authors say that they use no new method here. The model copies good examples, then learns by trial and reward. Then one model learns from over 40 specialists. What is new is the amount and the quality of practice.

**A task has three parts:** a problem, a small computer with the files, and a judge. If one is broken, the model learns the wrong thing. Say that a program calculates a mean and divides by the wrong number. If the judge tests only the mean of 0, 0 and 0, then doing nothing passes.

So several agents build, try, inspect and repair each task. Training runs "millions of concurrent sandbox instances", the small computers. [Part 11](part-11-worlds-to-practise-in.md) follows one task through the factory.

**A dial for thinking.** Many questions do not need long thought. So a number $$b$$ from 1 to 100 stands in the instruction, and in training it sets a fee for each token of thinking:

$$
\text{fee} = \min\left(C_{max},\ k(b)\, \frac{\ell}{L}\right), \qquad k(b) = k_0\, e^{-(b - b_{min})/\tau}
$$

$$\ell$$ is the length of the thinking, $$L$$ here a reference length, and $$k_0$$ the price at the lowest trained effort $$b_{min}$$. $$\tau$$ says how fast the price falls, and $$C_{max}$$ is the highest fee. The paper does not print its settings, so take ours: $$k_0 = 0.3$$, $$b_{min} = 25$$, $$\tau = 30$$. Thinking of the reference length costs 0.3 at effort 25, and $$0.3 \times e^{-75/30} \approx 0.025$$ at effort 100.

So in training, a further token pays only if it helps more than it costs. Answers are compared only with others at the same effort, so short ones are not judged by the rules for long ones. [Part 12](part-12-a-dial-for-thinking.md) derives why this price makes an even dial.

**No waiting for the slowest.** The model writes many answers, learns from them, and writes again. Most answers are short, and a few are very long. If all wait for the longest, the machines stand still.

{{FIG:rk13_tail|Eight answers to one question. One is long, and 78% of the time of all eight places is unused.}}

V4.1 counts finished answers from any question. As soon as there are enough for a new group, it sends out the next question. In our simulation, this kept 99% of the places busy. Waiting for complete groups gave 30%.

The price: parts of an answer may come from an older version of the model. So the share of old answers is limited, and tokens that are too old are left out of the learning. [Part 13](part-13-training-without-waiting.md) has the simulation.

## How it all fits together

Follow our step once more, now through the whole system. A file of 1,000 tokens arrives.

{{FIG:rks_whole|The whole system. Below: what a step does with new text. Above: how the written answer comes out. The saved list on disk is used again in the next step.}}

1. **Load.** The saved lists of the 100,000 old tokens come from disk. The windows come from main memory, or from a short replay.
2. **Read.** The new tokens climb 20 floors, with a look into the phone book on the way. They add their entries to the four lists. Only the last 128 go on to the top.
3. **Write.** Each new token passes all 40 floors. The upper floors look far back through their one shared list, and close by through their own windows. The helper guesses ahead.
4. **Save.** The lists go back to disk, with 4 bits for each number. The windows do not.

See how the ideas need each other. Half reading works because the upper list can be made from below. Short steps profit from it only because the replay is short. And saving few bits is enough because few lists are left.

## The results that matter {§4.3, §5.3}

{{FIG:chart|V4-Flash and V4.1-Flash after practice, both at their largest effort. The memory is counted for each token of the text, the scores are in percent.}}

| Test | V4-Flash | V4-Pro | V4.1-Flash | Best of the other makers |
|---|---|---|---|---|
| **Before practice** | | | | |
| SimpleQA Verified, facts | 30.1 | 55.2 | 42.3 | |
| BigCodeBench, code | 56.8 | 59.2 | 60.6 | |
| **After practice** | | | | |
| GPQA Diamond, science questions | 89.9 | 92.4 | 90.9 | 94.1 |
| DeepSWE, tasks in real software | 54.4 | 62.7 | 74.2 | 74.0 |
| Terminal-Bench 2.1, work in a terminal | 82.7 | 87.9 | 90.6 | 89.1 |
| Terminal-Bench 4.0, harder work | 7.0 | 12.4 | 31.2 | 51.8 |

All values are percent, from Tables 1 and 3 of the paper. V4-Pro is the much larger sister of V4-Flash: 1,600 billion weights, 49 billion at work on a token. An empty cell means that the table has no score there.

How should you read this?

- **Work is stronger than knowledge.** V4.1-Flash beats the larger V4-Pro at work with tools and loses on facts. Facts need weights, which may be the reason.
- **Small leads say nothing.** 74.2 against 74.0 is no victory. If each score came from 800 separate tries, which is our assumption, the usual error of the difference would be about 2.2 points.
- **The program around the model counts.** With eight different ones, the same model got between 65.5 and 74.2 on DeepSWE.
- **Hard tests show the distance.** In Terminal-Bench 4.0, the best closed model is more than 20 points ahead.
- **More thinking helps, at a price.** From effort 25 to 100, the average of eight reasoning tests rises from 67.1 to 76.3. The paper says that this takes roughly 2.5 times as many tokens.

[Part 14](part-14-results.md) reads the tables of results. The paper also lets several copies of the model work as a team. In one test, each try had 8 hours. With a team, 30.04% of the tries were nearly perfect, and with a single agent 20.39%. The best settings were chosen for this, and the tokens used are not shown. [Part 15](part-15-teams-and-limits.md) explains what decides the time of a team.

## Limits, and what the paper does not show

- **Two risks in the design.** The authors name them: a wrong choice of entries, which several layers then share, and windows that are only nearly right. They saw no systematic harm, but no test covers every case.
- **Few tests of single ideas.** For half reading, the replay, the older recipe and the balanced steps, the paper says that they cost little or help. It prints no table for these claims.
- **Everything comes from the makers.** Some tests use internal texts, which nobody outside can repeat.
- **Short texts gain less.** By our reading of the paper's Figure 2, V4-Flash needs less work for each written token up to about 64K tokens.

This series does not cover three topics: how the attention picks its entries, how that picking is trained, and the recipe of the first training. Close to them are our pages on [sparse attention in V3.2](/writings/deepseek-5-sparse-attention-and-v3-2), [V4 and V4.1](/writings/deepseek-6-v4-and-v4-1), and [one cache for many layers](/writings/deepseek-one-cache-for-many-layers).

> [!TAKEAWAYS]
> - For everything that is stored, ask three questions. Will somebody need it? Does somebody else have it? Can it be made again?
> - Reading is mostly filling a memory. If the upper half takes its memory from the middle, most tokens can stop there.
> - Savings in different directions multiply: fewer lists, and fewer bits for each number.
> - What is useful only for minutes should not lie on disk for days.
> - A value that is one step old can remove a wait, if the model is trained with it.
> - Good practice needs a good judge. Otherwise the model learns the wrong thing.
> - Before you trust a score, ask who measured it, with which program around the model, and how often.

## Check yourself

<details><summary>Why can most tokens stop after 20 layers when they are only read?</summary>

Nothing above needs them to climb. The far memory of the upper half is made from their state at layer 20. Only the last 128 go on, for the upper windows and for the first word of the answer.

</details>

<details><summary>A model keeps 6 lists. Each entry has 200 bytes and covers 2 tokens. How many bytes does a token leave? What if pairs of layers share a list?</summary>

$$6 \times 200 / 2 = 600$$ bytes. With sharing there are 3 lists, so 300.

</details>

<details><summary>Why is the memory on disk an eighth and not a quarter?</summary>

The far memory shrinks to a quarter. But about half of the old store was windows, and these are no longer kept on disk. So a quarter of a half is left.

</details>

<details><summary>Why may the number 0.3 be lost when it stands beside 12, but not beside 0.6?</summary>

All 16 numbers share one scale, set by the largest. Beside 12 the scale is 2, and 0.3 becomes 0.15, which rounds to 0. If 0.6 is the largest, the scale is about 0.1, and 0.3 is stored as 3.

</details>

## Where to go next

| Your question | Read |
|---|---|
| How did this problem come up? | [Background](background-the-road-to-v4-1.md) and [Part 1](part-1-the-big-idea.md) |
| What is inside the model? | [Part 2](part-2-the-whole-machine.md) |
| How does the memory get so small? | [Parts 3](part-3-read-with-half-the-model.md), [4](part-4-one-memory-for-many-layers.md), [5](part-5-only-the-last-128.md) and [6](part-6-four-bits-for-the-memory.md) |
| How is it fast, and how does it train? | [Parts 7](part-7-read-the-stream-once.md), [8](part-8-look-up-and-guess-ahead.md), [9](part-9-balanced-steps-for-big-tables.md) and [10](part-10-the-engine-room.md) |
| How does it learn to act? | [Parts 11](part-11-worlds-to-practise-in.md), [12](part-12-a-dial-for-thinking.md) and [13](part-13-training-without-waiting.md) |
| Can I trust the results? | [Parts 14](part-14-results.md) and [15](part-15-teams-and-limits.md) |

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)
