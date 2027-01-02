---
title: "The Whole Paper on One Page: Short Cards for a Long Memory"
label: Summary
order: -1
description: "All of DeepSeek-V4 in one sitting: how a model keeps a million tokens in a small memory, how it learns and runs, and what its scores do and do not prove."
covers: "The whole paper, in short"
date: 2027-01-02
tags: [deepseek, long-context, kv-cache, mixture-of-experts, llm]
---

Mira's diary has a million pages. To write today's page, Mira must know the old ones. But the desk is small, and the pages do not fit on it.

So Mira makes short cards. One kind of card covers four pages, another covers a whole season. Only the newest pages stay on the desk in full.

DeepSeek-V4 remembers a long text in this way. This page tells the paper from the full desk to the last limit. It stands on its own, with one gap that it names.

## The paper in five sentences

1. A language model keeps notes about everything it has read, and for very long texts these notes fill the memory.
2. V4 presses the notes into short cards, and keeps only the newest 128 pieces of text in full.
3. At a million pieces, the paper estimates, these notes need only 10% of the memory that the older DeepSeek-V3.2 would need.
4. Around this idea the paper changes the paths between the layers, the learning rule, the programs on the chips and the last stage of training.
5. At its highest effort, V4-Pro mostly leads the open models and trails the best closed ones, but it finds less beyond 128 thousand pieces.

A model is **open** if anyone can download its weights, the numbers that it learned. It is **closed** if its maker keeps them private.

## The problem: the desk fills up

A model reads text in small pieces called **tokens**. A token can be a word, a part of a word, or a sign such as a comma. To choose the next token, the model looks back at the earlier ones. This looking back is called **attention**.

For this, each layer of the model keeps notes about each token. A **key** says what the token is about, and a **value** holds the information to pass on. A new token compares its own question with the keys, and takes more from the values that fit. All these notes together are the **KV cache**. In the usual design, every token leaves the same number of bytes:

$$
\text{memory} = b \times N
$$

Here $$N$$ is the number of tokens, and $$b$$ is the number of bytes that one token leaves behind. If one token leaves 32 bytes, 10 tokens leave $$32 \times 10 = 320$$.

Now take real sizes. V3.2, the older model, reads only a few earlier tokens in full at each step. But it must keep notes about all of them, because any token may be needed later. By our count, one token leaves 48,068 bytes.

A million tokens often means $$1{,}024 \times 1{,}024 = 1{,}048{,}576$$. V3.2 was not made for such a length, but we can stretch its design on paper. The notes would then need about 50 GB, for one conversation.

V3.2 made **reading** cheap. V4 must make **keeping** cheap.

## The machine before the changes

V4 comes in two sizes, Pro and Flash. We follow Pro. It is a tower of 61 **layers**, and a token climbs all of them. Each layer has two rooms.

- In the first room, attention, the token collects news from earlier tokens.
- In the second room wait 384 small networks called **experts**, and one more that everybody visits. Each token uses only 6 of them and the shared one.

This second room is a **mixture of experts**. It explains two numbers in the paper: V4-Pro has 1.6 trillion weights, but only 49 billion work on one token. That is about 3%. The other weights must still be stored, because the next token may need them.

In most layers, a score chooses the experts. In the first three, a fixed table looks only at the number of the token.

**Read more:** [the whole machine](part-2-the-whole-machine.md).

## Idea 1: one card for four tokens

**The problem.** Notes about every token are too many. But a plain average of four tokens would mix them into a grey soup.

**The idea.** Let the model learn what to write on a card. Each token offers some content, and it also says how loudly it wants to be heard. This is **Compressed Sparse Attention**, or CSA. For one number on the card, Equations 11 and 12 say:

$$
\text{card} = \sum_j S_j \, C_j, \qquad S_j = \frac{e^{Z_j + B_j}}{\sum_k e^{Z_k + B_k}}
$$

- $$C_j$$ is what token $$j$$ offers.
- $$Z_j$$ is its loudness, and $$B_j$$ is a learned plus or minus for its place in the block.
- $$S_j$$ is its share. The power of $$e$$ makes each number positive, and the sum $$\sum$$ below makes all shares add up to 1.

**By hand.** Take the first card. Its four tokens offer 4, 8, 2 and 6, so a plain average would be 5. Their loudness terms $$e^{Z+B}$$ are 1, 4, 1 and 2, with the sum 8. So the card gets $$\frac{1}{8} \times 4 + \frac{4}{8} \times 8 + \frac{1}{8} \times 2 + \frac{2}{8} \times 6 = 6.25$$. The loud second token pulls the card toward its own 8.

A real card holds 512 such numbers, and each number has its own shares. So one line of the card may come mostly from token 1, and another from token 3. Each later card also borrows from the four tokens before its block.

In each such layer, a million tokens still give 262,144 cards. Reading all of them with care would be slow. So each card also has a short **heading**. A quick scorer compares all headings, and the model then reads only the best cards, at most 1,024 in Pro.

**What it changed.** Such a layer has a quarter of the entries, and a short reading list. Detail is lost, though. In our own tiny test with 4 facts on a card, learned shares gave 52.2% right answers and a plain average 28.5%. Without cards, all answers were right. That is not a test of V4, but pressing has a price.

**Read more:** [compressed sparse attention](part-4-compressed-sparse-attention.md).

## Idea 2: one card for 128 tokens, and the newest in full

**The problem.** Even with four times fewer notes, the memory is large. Some questions need one exact page. Others need only a feeling for the whole year.

**The idea.** About every second layer presses much harder, 128 tokens into one card. This is **Heavily Compressed Attention**, or HCA. A million tokens give only 8,192 such cards in a layer. That is few enough to read them all, so no scorer is needed.

{{FIG:rk1_cards|Two kinds of layer, each with its own cards. One makes a card every 4 tokens, the other every 128. Both also keep the newest tokens in full.}}

One gap is left. A card exists only when its block is complete. So in an HCA layer, up to 127 new tokens have no card yet. They are also the nearest ones. So every layer keeps up to 128 of the newest tokens in full. This is the **window**.

{{SCENE:pp_v4_grow|One layer stores an entry for every token, or cards and the newest 128 tokens. One box is one entry. Pick a length and compare how the three coils grow.}}

**The bill.** Of the 512 numbers on a card, 448 take 1 byte and 64 take 2. With 8 bytes for scales, that makes 584 bytes. A heading takes 68.

V4-Pro has 30 CSA layers and 31 HCA layers. Divide each card by the tokens that it serves. Then one token leaves, on average:

$$
b = 30 \times \frac{584 + 68}{4} + 31 \times \frac{584}{128} = 4{,}890 + 141.4 \approx 5{,}031 \text{ bytes}
$$

The 31 HCA layers add less than 3% of this.

**What it changed.** With the window added, the packed notes of a million tokens need 5.28 GB by our count, and the stretched V3.2 needs 50.40. That fits the 10% in the paper. The smaller model, Flash, needs 7%.

The arithmetic for one more token falls too. The paper estimates 27% of V3.2 for Pro, and 10% for Flash. Finished cards never change, so V4 can also keep them on disk. If a new request begins with the same text, much of the reading is already done.

**Read more:** [heavily compressed attention](part-5-heavily-compressed-attention.md) and [the memory bill](part-6-the-memory-bill.md).

## Idea 3: shortcuts that cannot explode

**The problem.** At each layer a token takes two paths. The layer works on it, and a shortcut carries it past unchanged. Then the two results are added. A newer design carries several copies of the token, which can hold different things and mix on the way. V4 uses 4 copies.

But mixing can grow. V4-Pro has two mixing steps in each of its 61 layers, so 122 in all. If each step made everything just 5% larger, the end would be $$1.05^{122} \approx 385$$ times larger.

**The idea.** Allow only mixing that shares things out. This is **mHC**, Manifold-Constrained Hyper-Connections. Equation 1 describes one step:

$$
X_{\text{new}} = B X + C \, F(A X)
$$

- $$X$$ holds the copies, and $$F$$ is the layer.
- $$A$$ blends the copies into one input for the layer.
- $$B$$ mixes the copies with each other.
- $$C$$ says how strongly each copy takes in the answer.

The rule is about $$B$$, which is a small table. No entry is negative, each column adds up to 1, and each row adds up to 1.

{{FIG:rk3_jugs|Columns that add up to 1: each old jug is shared out completely. Rows that add up to 1: each new jug is an average.}}

**By hand.** Two jugs hold 10 and 2 cups. Each keeps 80% and gives 20% to the other. Now they hold $$0.8 \times 10 + 0.2 \times 2 = 8.4$$ and $$0.2 \times 10 + 0.8 \times 2 = 3.6$$. Together that is still 12, and no jug is fuller than the fullest old one. After 122 such steps, this is still true.

Now the layer. Let $$A$$ average the old copies, so the input is 6, and let the layer answer 3. If $$C$$ gives all of it to the first copy and half to the second, they end at 11.4 and 5.1.

The model learns free numbers first. Then V4 makes them positive and scales the columns and the rows in turn, 20 times. That comes close to the rule, but not always exactly.

**What it changed.** Mixing alone can no longer blow up the signal. A layer can still add a large answer, so this is not full protection. The paper shows no test of V4 with and without mHC.

**Read more:** [safer shortcuts](part-3-safer-shortcuts.md).

## Idea 4: let every direction be heard

**The problem.** After each training step, a model knows how its weights should change. These changes form large tables. Such a table stretches some directions a lot and others hardly at all. A few are very strong, and most are almost silent. So the model learns mostly from the loud ones.

**The idea.** Be the conductor of a choir, and bring all voices to about the same strength. This learning rule is called **Muon**. V4 uses it for most of its weights, and an older rule, AdamW, for the rest.

{{FIG:rk7_choir|The raw change comes from this step and earlier ones. It has a few strong directions. Muon makes most of them about equally strong, and keeps what they are.}}

Muon first scales the table, so that no strength is above 1. Then it uses ten rounds of plain multiplication. Equation 28 looks heavy, but for the strength $$s$$ of one direction it says only:

$$
s_{\text{new}} = a\,s + b\,s^3 + c\,s^5
$$

The numbers $$a$$, $$b$$ and $$c$$ are fixed. Eight fast rounds use 3.4445, -4.7750 and 2.0315. Two calm rounds use 2, -1.5 and 0.5.

**By hand.** A quiet direction starts at 0.1. One fast round lifts it to 0.34, and the next to 0.99. But the fast rounds never rest: at 1 they give $$3.4445 - 4.7750 + 2.0315 = 0.701$$. The calm ones give $$2 - 1.5 + 0.5 = 1$$, so there a strength of 1 stays.

**What it changed.** The paper names "faster convergence and improved training stability". It means that the error falls in fewer steps. It shows no curve for this.

In our own race on a tiny model, we measured the surprise at the next piece of text. It ended at 1.549 with Muon and AdamW together, and at 1.722 with AdamW alone. Lower is better.

**Read more:** [the Muon optimizer](part-7-the-muon-optimizer.md).

This page does not cover how V4 was pre-trained, which is Sections 4.1, 4.2.2, 4.2.3 and 4.3 with Table 1. [The front page of the series](index.md) says the same.

## Idea 5: chips that hardly wait, sums that repeat

**The problem.** The experts sit on many chips, so tokens must travel to them and back. In a bad kitchen the cook waits for all orders, and then the waiters wait for all plates.

**The idea.** Cut the experts into small groups, called **waves**. While one wave is computed, the next one arrives and the last one leaves. If travel and computing overlap completely, only the longer one counts:

$$
\text{speedup} = \frac{T_{\text{comp}} + T_{\text{comm}}}{\max(T_{\text{comp}},\, T_{\text{comm}})}
$$

$$T_{\text{comp}}$$ is the time for computing, and $$T_{\text{comm}}$$ the time for travel.

**By hand.** Computing takes 2 seconds and travel 1. One after the other, that is 3. With full overlap it is 2, so the speedup is $$3/2 = 1.5$$. It can never be more than 2.

{{FIG:rk8_kitchen|Above: three long waits. Below: four tables, one after the other, and the cook has no gaps.}}

**What it changed.** The paper compares its program for the experts with programs that keep the steps separate. It is 1.50 to 1.73 times as fast in general use. When quick answers matter most, it is up to 1.96 times, a value measured with Flash. That is the expert step, not the whole model.

There is a second care. Computers round after each step, so the order of a sum can change the last digits. Then the same question can get another answer, just because other requests share the chip. DeepSeek keeps the order fixed.

**Read more:** [the engine room](part-8-the-engine-room.md).

## Idea 6: many teachers, one student

**The problem.** After reading huge amounts of text, a model must learn to work. DeepSeek trains separate specialists for mathematics, code, tools and more. Each learns from worked examples, and then from rewards for good answers. These specialists are whole models, not the small experts inside a layer. But nobody wants to choose between more than ten models.

**The idea.** One student writes its own homework. Each page goes to the teacher of that subject, who corrects it. This is **on-policy distillation**. "On-policy" means that the student writes the text, so the corrections meet its real mistakes.

{{FIG:rk11_school|The student writes, and the right teacher corrects.}}

How far is the student from a teacher? At each place, both have a list of chances for the next word. The gap between the lists is the **KL divergence**, and Equation 29 adds up these gaps over all teachers, each with its own weight. For one place:

$$
D_{\text{KL}} = \sum_v \pi_\theta(v) \, \log \frac{\pi_\theta(v)}{\pi_E(v)}
$$

Here $$\pi_\theta(v)$$ is the student's chance for the word $$v$$, and $$\pi_E(v)$$ is the teacher's.

**By hand.** For "cat", "dog" and "bird" the student says 0.5, 0.3 and 0.2. The teacher says 0.7, 0.2 and 0.1. With natural logarithms, the three parts are -0.1682, 0.1216 and 0.1386, and the gap is 0.092.

The part for "cat" is negative, because the student likes it less than the teacher. The whole gap never is. If both lists were equal, it would be 0.

A cheap method looks only at the one word that was written. For "bird" it gets $$\log(0.2/0.1) = 0.69$$, far from 0.092. It is right on average, but a single try jumps a lot. So V4 compares the whole list, more than 100,000 tokens at each place.

**Two repairs for rough conditions.** The weights of most experts are stored with only 4 bits each, which allows 16 different codes. So the model already practises with these rough numbers.

Also, machines stop without warning. Suppose half of all answers are short. A short one survives in 90% of cases and a long one in 50%. If every lost answer is replaced by a fresh one, $$0.45 / 0.70 \approx 64\%$$ of the finished answers are short. The model would learn to be brief by accident. So V4 writes each token into a log at once, and later goes on from there.

**What it changed.** More than ten specialists become one model. The paper says that older ways of joining them often lose quality, but it shows no comparison.

**Read more:** [one student, many teachers](part-11-one-student-many-teachers.md) and [small numbers and pulled plugs](part-12-small-numbers-and-interruptions.md).

## How the finished model behaves

**It has three modes of thinking.** In the version of this paper, they are no thinking, High and Max. In HMMT, a mathematics contest, Pro scores 31.7 without thinking, 94.0 with High and 95.2 with Max. Pro at Max is called V4-Pro-Max.

**It keeps its thoughts when it works with tools.** A model with tools, such as a search engine, works in many steps. This is an **agent**. If the program names its tools and sends the earlier thoughts back each time, V4 keeps them all. In a plain chat they are dropped.

**By hand.** Say a round has 500 tokens of talk and 2,000 of thought. After 100 rounds, the kept text is 250,000 tokens long, and without the thoughts only 50,000. So the large memory has a use.

**It answers side questions from the same memory.** Should we search the web? What is a good title for this chat? A special token names the task, and the chat need not be read again.

**Read more:** [habits](part-10-specialists-and-habits.md).

## How it all fits together

{{FIG:rks_v4|From top to bottom: a long text becomes two kinds of card and a window. A token climbs 61 layers and uses them. Below that is how the model learns and runs, then the last stage of training, and the finished model.}}

Follow the diary through the drawing. The cards make it fit, and the shortcuts let many layers work on it. Muon and the waves help to train and run the model. The long memory lets an agent keep its thoughts.

## The results, read with care

Does the model really find things in a long text? In the test MRCR, the same request stands eight times in a long talk, each time with another answer. The model must repeat one of these answers, for example the third. It must also put a given code in front, or it gets 0. The score says how well the text matches, and a 1 is perfect.

{{FIG:mrcr|Figure 9 of the paper as a chart. Up to 128 thousand tokens the line of Pro stays high. At the longest texts it has fallen to 0.59.}}

The paper's main table gives 83.5 for the same test, and does not say how it joins the lengths.

So a million tokens fit in, but fitting in is not the same as finding. Here are the other results that matter:

| What was measured | To compare with | V4-Pro | Read it like this |
|---|---|---|---|
| KV cache at a million tokens | V3.2: 100% | 10% | an estimate; V3.2 supports only 128K tokens |
| Arithmetic for one more token | V3.2: 100% | 27% | counted in 8-bit steps, not time; short texts save much less |
| SimpleQA Verified, plain facts | Gemini 3.1 Pro 75.6, GLM-5.1 38.1 | 57.9 | large gaps in both directions |
| GPQA Diamond, hard science | K2.6 90.5 | 90.1 | 198 questions; the gap is less than one |
| Codeforces, programming contests | GPT-5.4 3168 | 3206 | a rating; ten tries for each problem, not a live contest |
| SWE Verified, repairs to real code | Opus 4.6 80.8 | 80.6 | 500 tasks; the gap is worth about one |
| DeepSeek's own code tasks | Opus 4.5 70% | 67% | 30 tasks; the gap is worth about one |
| Practical writing in Chinese | Gemini 3.1 Pro | wins 62.65%, loses 34.10% | 3,170 comparisons, run by DeepSeek; the rest are ties |

The test scores are those of V4-Pro-Max. For the writing test, the paper names no mode.

Count before you read single rows. The main table has 22 tests. V4-Pro-Max is best in 3 of them, and closed models lead in 17. In 19 tests at least one other open model has a score, and V4-Pro-Max beats them in 15.

Then ask how many questions a test has. Take one run on 198 questions. By our rough formula, luck alone can then move a score of 90 by about 4 points. From the table alone, a gap of 0.4 does not show who is better.

From the reasoning tests, the authors guess that V4 trails the best models by "approximately 3 to 6 months". They show no calculation for this.

**Read more:** [the results](part-13-results.md) and [real work and limits](part-14-real-work-and-limits.md).

## Limits

The authors say these things themselves:

- **It is complex.** They kept many parts to be safe, and want a simpler design next time.
- **Not all is understood.** Two tricks that keep training steady work, but the reasons are "insufficiently understood".
- **This version reads only text.** Pictures are future work in this paper.

And some things the paper does not show:

- It changes many things at once. No table removes one idea at a time, so you cannot tell how much each one adds.
- The great savings are estimates against a stretched V3.2. They are not two measured runs.
- Its tests of writing, search and office work are its own. For office work it does not say how many judgments there were.
- The scores belong to a preview version, not to the final models.

We leave out how V4 marks positions, how a token may ignore all cards, and the language for GPU programs. The closed rooms for tools, the formal proofs and most smaller tests are also missing.

## What to remember

> [!TAKEAWAYS]
> - Cheap reading is not enough for a long text. The notes must be small too.
> - V4 uses cards for 4 tokens, cards for 128 tokens, and the newest 128 tokens in full.
> - A card is a weighted average with learned weights, and it still loses detail.
> - Mixing that only shares things out cannot explode, however many layers you stack.
> - Muon brings most directions to about the same strength.
> - One student writes its own text, and the right teacher corrects the whole list of chances.
> - A million tokens fit in, but beyond 128 thousand the model finds things less well.

## Check yourself

<details><summary>V3.2 reads only a few earlier tokens in full. Why was its memory still a problem?</summary>

Any earlier token may be needed at a later step. So it must keep notes about all of them, and these notes grow with the text.

</details>

<details><summary>Four tokens offer 4, 8, 2 and 6. Their loudness terms are 1, 1, 1 and 5. What is on the card?</summary>

The sum is 8, so the shares are 1/8, 1/8, 1/8 and 5/8. The card gets $$(4 + 8 + 2 + 30) / 8 = 5.5$$. The loud last token pulls it toward 6.

</details>

<details><summary>Why does V4 need the newest 128 tokens in full?</summary>

A card exists only when its block is complete. Without the window, a token could not see up to 127 of the nearest tokens in an HCA layer.

</details>

<details><summary>A mixing table has the rows (0.5, 0.5) and (0.9, 0.1). Is it allowed?</summary>

No. The rows add up to 1, but the columns add up to 1.4 and 0.6.

</details>

<details><summary>K2.6 has 90.5 on GPQA and V4-Pro-Max has 90.1. Which one is better?</summary>

You cannot tell from this. The test has 198 questions, and the gap is less than one question.

</details>

## Where to go next

| Your question | Go to |
|---|---|
| How did DeepSeek get here, and what came after? | [The road to V4](background-the-road-to-v4.md) |
| How fast does a memory fill up in a real model? | [Part 1](part-1-the-big-idea.md) |
| What exactly is on a card? | [Part 4](part-4-compressed-sparse-attention.md), then [Part 5](part-5-heavily-compressed-attention.md) |
| Where do the 584 bytes come from? | [Part 6](part-6-the-memory-bill.md) |
| How does Muon work, step by step? | [Part 7](part-7-the-muon-optimizer.md) |
| Why does the same question get two answers? | [Part 8](part-8-the-engine-room.md) |
| When is a gap between two scores real? | [Part 13](part-13-results.md) |

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [the open weights](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)
