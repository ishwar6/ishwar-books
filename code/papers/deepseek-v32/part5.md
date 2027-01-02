---
title: "Just as Good, and Cheaper? How to Check Both"
description: "How do you show that a cheaper model is not worse? We learn Elo from zero, check the paper's sources, and turn a GPU's hourly rent into the cost of a million tokens."
part: 5
covers: "§2.2, §2.3, Figure 3"
date: 2027-01-01
tags: [deepseek, sparse-attention, evaluation, elo, inference-cost, llm]
---

DeepSeek replaced full attention with sparse attention. Then it made two claims. The answers stay about as good, and the cost falls a lot. This page checks them, one at a time.

Full attention reads every earlier token in detail. Sparse attention gives each one a quick score, then reads only the best ones in detail.

Three names will come up. **V3.1-Terminus** is the old model, with full attention. **V3.2-Exp** is the first one with sparse attention, and the quality tests use it. **V3.2** is the later, final model with the same attention, and the cost figure uses that name.

## Test 1: the exams {§2.2}

> [!PAPER] · §2.2 · page 5
> [![Standard benchmarks: no substantial performance degradation](/img/papers/deepseek-v32/p5-benchmarks.png)](/img/papers/deepseek-v32/p5-benchmarks.png)
>
> **What it says:** "we do not observe substantial performance degradation compared with DeepSeek-V3.1-Terminus, on both short- and long-context tasks".
>
> **What it means:**
>
> Both models sat the same exams, and the marks were close. The paper prints no table here. But DeepSeek published one in September 2025, on the [model card of V3.2-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp).
>
> "We do not observe" is careful. It does not say "there is none".

Here are all the percentages of that card, as changes:

{{FIG:parity|Six scores went up, six went down, and one did not move. The card also gives a Codeforces rating, which rose from 2046 to 2121.}}

Read one bar first: on HMMT 2025, a maths contest, the new model scored 2.5 points lower. Over all 13 tests, the mean change is only $$-0.1$$ points.

Among the seven thinking tests, five went down and one went up, with a mean of $$-1.0$$. Among the six tool tests, five went up, with a mean of $$+0.9$$. Each change is small, so this may be chance.

## Test 2: let people choose {§2.2}

Exams do not tell you what people like. So the paper uses a public blind test, Chatbot Arena. You type a question, two hidden models answer, and you vote for one.

Thousands of votes must become one number for each model. That number is an **Elo score**.

### Elo from zero

The idea fits in one sentence: **the difference between two ratings tells you what score to expect when the two meet.**

{{FIG:rk5_ladder|Only the gap counts. Ratings of 1400 and 1600 mean the same as 2400 and 2600: 76 wins in 100, if there are no draws.}}

The scale that the arena uses is built so that 400 points mean odds of 10 to 1. Each further 400 points multiply the odds by 10 again. Forget draws for a moment. Then for any gap, the odds are:

$$
\text{odds}(A \text{ beats } B) = 10^{(R_A - R_B)/400}
$$

Odds of $$o$$ to 1 mean $$o$$ wins for each loss, so the chance to win is $$o/(o+1)$$. Put the odds in, and divide the top and the bottom by $$o$$:

$$
E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}}
$$

| Symbol | Meaning |
|---|---|
| $$R_A, R_B$$ | the two ratings |
| $$E_A$$ | the expected score of A, between 0 and 1. Without draws, it is the chance to win. A draw counts as half a win |

**By hand.** A has 1600 and B has 1400. The power is $$(1400 - 1600)/400 = -0.5$$, and $$10^{-0.5} = 0.316$$. So $$E_A = 1/1.316 = 0.76$$.

After a game, the ratings move towards what happened:

$$
R_A' = R_A + K\,(S_A - E_A)
$$

$$S_A$$ is the real result: 1 for a win, 0.5 for a draw, 0 for a loss. $$K$$ says how far one game may move you, for example 32.

If A wins, it gains $$32 \times (1 - 0.76) = 7.7$$ points. If A loses, it drops $$32 \times 0.76 = 24.3$$ points. A surprise teaches more, so it moves more. In Python:

```python
def expected(a, b):
    """The expected score of a against b: the chance to win, if there are no draws."""
    return 1 / (1 + 10 ** ((b - a) / 400))
```

> [!NOTE]
> The arena does not update game by game. It looks for the ratings that fit all votes at once, with the same formula for $$E_A$$. This is called a [Bradley-Terry fit](https://arxiv.org/abs/2403.04132).

### What the votes said

> [!PAPER] · §2.2 · page 5
> [![Human preference: the Elo scores are closely matched](/img/papers/deepseek-v32/p5-human.png)](/img/papers/deepseek-v32/p5-human.png)
>
> **What it says:** The Elo scores of 10 November 2025 "are closely matched". This suggests performance "on par with the previous iteration".
>
> **What it means:**
>
> The paper gives no numbers here. But the arena publishes its old tables, so we looked. The last one before that date is from 9 November. We use the overall text table without style control. The arena's [default](https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset) was the one with it, and the paper does not say which one it used.

{{FIG:arena|The dot is the rating. The bar is its 95% interval: a method that catches the true value in about 95 of 100 repeats. Few votes make a long bar.}}

[![Terminal: false gaps between two equal models, and the real arena ratings with their margins](/img/papers/deepseek-v32/v32_part5_elo-run.png)](/img/papers/deepseek-v32/v32_part5_elo-run.png)

With thinking on, the new model leads by 4.3 points. What does that mean in votes? Guess first, then run:

```python
print(round(100 * expected(1421.6, 1417.3), 1))      # 50.6
```

So the ratings predict, on average, 50.6 points from 100 votes, if a tie counts as half a point.

But is the lead real? Look at the middle of the picture. We let two **exactly equal** models play 3,500 votes without ties, 1,000 times. We turned each result back into the size of a gap with $$|400 \log_{10}(\text{wins}/\text{losses})|$$. In about half of these arenas it was 4 points or more, by luck alone.

### What "on par" can and cannot mean

Each rating has its own bar of doubt. If we treat the two ratings as independent, the margin of that 4.3 is 11.9 points. (The next section shows how to add two margins.) The arena fits them together, so the true margin may differ.

{{FIG:range|This bar is about the difference, not about one model. Zero means "equal", and zero is inside.}}

So our range goes from 7.6 points worse to 16.2 points better. As an expected score, that is 48.9 to 52.3 points from 100 votes.

- **It can mean:** this test sees no clear difference, and its range reaches only a few points in 100 to each side.
- **It cannot mean:** the two models are equal. It also cannot promise that your own task did not get worse.

To show "not worse", first choose how much worse you would accept. Then look at the **bad end** of the range. Say that you accept a loss of 10 rating points. By our estimate the bad end is $$-7.6$$, which would pass. If you accept only 5, it would not. To be sure, you need the margin of the difference from the arena's own joint fit.

## Test 3: long texts {§2.2}

Sparse attention skips most of a long text. If it breaks something, it should break here. Can the model still join a fact from the start of 100,000 tokens with one from the end?

> [!PAPER] · §2.2 · page 5
> [![Long context: four points higher on AA-LCR, better on Fiction.liveBench](/img/papers/deepseek-v32/p5-long.png)](/img/papers/deepseek-v32/p5-long.png)
>
> **What it says:** On AA-LCR, V3.2-Exp "scores four points higher". On Fiction.liveBench it "consistently outperforms" the old model. So it "does not regress on long context tasks".
>
> **What it means:**
>
> Other people ran these two tests, which is worth more than your own exam. AA-LCR has 100 questions, each about a pile of documents of about 100,000 tokens. Fiction.liveBench asks about long stories.

We followed both links:

| Claim | What we found |
|---|---|
| AA-LCR, four points | **Confirmed.** An [archived page](https://web.archive.org/web/20251017022036/https://artificialanalysis.ai/evaluations/artificial-analysis-long-context-reasoning) of 17 October 2025 holds 65% for V3.1-Terminus and 69% for V3.2-Exp, both with reasoning |
| Fiction.liveBench | **Not confirmed.** Its change log adds V3.1 in August and V3.2-Exp in September. We found no entry for V3.1-Terminus |

Now the size of those four points. A score is a share $$p$$ of $$n$$ questions, and its margin of luck is:

$$
m = 1.96\,\sqrt{\frac{p\,(1-p)}{n}}
$$

$$p(1-p)$$ is how unsteady one question is. It is 0 if you always pass and largest at 50%. Dividing by $$n$$ says that more questions calm the result. The 1.96 is the usual choice for a margin that holds in about 95 cases of 100.

For 69% of 100 questions: $$m = 1.96 \times \sqrt{0.69 \times 0.31 / 100} = 0.091$$, or 9.1 points. For 65% it is 9.3 points. For the gap, two kinds of luck add up as squares: $$\sqrt{9.1^2 + 9.3^2} = 13.0$$.

So the gap is $$4 \pm 13$$ points, and the bad end is a loss of 9. This test alone cannot rule out a real loss, and it does not prove "better".

Our 13 is rough: it assumes independent answers and one try for each question. But the site [averages three tries](https://huggingface.co/datasets/microsoft/benchpress-score-matrix), both models saw the same questions, and these share only 30 [sets of documents](https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR). A better estimate needs every single answer.

**The verdict on quality:** three kinds of tests, and none shows a clear loss. That is not proof of equality.

## Now the bill {§2.3}

A model has two jobs, and they cost differently.

{{FIG:rk5_phases|Prefill reads your prompt in one pass. Decoding writes the answer, one token at a time.}}

Both jobs look back at earlier tokens. We measure that work in glances, with the counts of [Part 2](part-2-the-lightning-indexer.md). Giving a token a score costs 1 glance. Reading it in full during decoding costs 17.

> [!PAPER] · §2.3 · page 5
> [![The core attention falls from L squared to L times k](/img/papers/deepseek-v32/p5-work.png)](/img/papers/deepseek-v32/p5-work.png)
>
> **What it says:** DSA "reduces the core attention complexity of the main model from" $$O(L^2)$$ "to" $$O(Lk)$$.
>
> **What it means:**
>
> $$L$$ is the length of the whole text. $$O(\cdot)$$ tells how work grows, and ignores fixed factors. Take texts much longer than $$k = 2{,}048$$. Twice the length then means about four times the work with $$O(L^2)$$, and about twice the work with $$O(Lk)$$. Below 2,048 tokens, both read everything.
>
> This is only the detailed reading. The scoring still looks at every pair, as the paper also says.

Now take one new token. It has $$t$$ tokens to read, itself included. Its work in glances is:

$$
W_{\text{full}}(t) = 17\,t \qquad\qquad W_{\text{sparse}}(t) = t + 17 \cdot \min(t, k)
$$

$$k$$ is how many tokens may be read in full. The sparse side first scores all $$t$$, then reads at most $$k$$.

**By hand, a small text.** Take $$t = 10$$ and $$k = 3$$. Full: $$17 \times 10 = 170$$. Sparse: $$10 + 17 \times 3 = 61$$.

**The real size.** Take $$t = 131{,}072$$ and $$k = 2{,}048$$:

- Full: $$17 \times 131{,}072 = 2{,}228{,}224$$ glances.
- Sparse: $$131{,}072 + 34{,}816 = 165{,}888$$ glances, 13.4 times fewer.

Sparse wins only when $$17t > t + 34{,}816$$, so after $$t = 2{,}176$$. Before that, the scoring costs more than the skipping saves. This count is ours, and it covers attention only.

{{SCENE:ds_v32_cross|The work of one new token, as two sheets. Left to right is its place in the text, and front to back is how many tokens may be read in full. The sparse sheet first lies just above the full one. It bends where the limit k is full, and it passes below the full sheet only a little later. Move the two balls along k = 2,048 and read the glances.}}

## Reading Figure 3 {§2.3, Figure 3}

> [!PAPER] · Figure 3 · page 6
> [![Figure 3: cost per million tokens by token position, prefilling and decoding](/img/papers/deepseek-v32/p5-figure3.png)](/img/papers/deepseek-v32/p5-figure3.png)
>
> **What it says:** "Inference costs of DeepSeek-V3.1-Terminus and DeepSeek-V3.2 on H800 clusters."
>
> **What it means:**
>
> Go along the bottom: this is the place of a token in the text. Go up: this is what a million tokens at that place would cost. Blue keeps climbing, because each new token looks back at more. Orange climbs, then almost lies down.

The PDF stores the lines as points, so we read them from the file and round them. At the right end:

| At the last of 131,072 tokens | V3.1-Terminus | V3.2 | Cheaper by |
|---|---|---|---|
| Prefill | $0.666 | $0.187 | 3.6 times |
| Decoding | $2.154 | $0.249 | 8.6 times |

Our count said 13.4 for decoding, and the real gain is 8.6. We counted multiplications in attention only. A real service also runs the other layers and moves a lot of data.

### The last token is not the whole text

"3.6 times cheaper" is true for a token at the very end. But a prompt also has a beginning. The mean cost of a whole text is the mean height of the line:

{{FIG:whole|A full prompt of 131,072 tokens becomes 2.6 times cheaper, not 3.6 times. Short texts become a little dearer. Decoding is counted from the first token here. After a long prompt, every new token starts far to the right.}}

For a straight line, that is halfway between its ends. Prefill on V3.1-Terminus starts at $0.0529 and ends at $0.6658, so the mean is $$(0.0529 + 0.6658)/2 = 0.359$$.

The line of V3.2 has a bend, at place 6,747. So we take the mean of each piece and weigh it by its length:

$$
\frac{6{,}747\,(0.0611 + 0.0999) + 124{,}325\,(0.0999 + 0.1871)}{2 \times 131{,}072} = 0.140
$$

And $$0.359 / 0.140 = 2.6$$.

### Why do the orange lines bend?

Zoom in at the far left:

{{FIG:curves|The colours are those of Figure 3. The orange dot is the bend, the yellow one is the crossing. Left of the crossing, the old model is the cheaper one.}}

At the bend, the cost of V3.2 starts to grow more slowly. Only at the crossing does it become cheaper than the old model.

**Decoding bends at about 2,100.** Up to $$k = 2{,}048$$ tokens, V3.2 reads everything and scores everything. After that, the reading stops growing. Only the cheap scoring and picking grow.

**Prefill bends at about 6,750.** This one needs another cause, and the next lines of the paper suggest it.

> [!PAPER] · §2.3 · page 5
> [![A masked MHA mode is used for short prompts](/img/papers/deepseek-v32/p5-masked.png)](/img/papers/deepseek-v32/p5-masked.png)
>
> **What it says:** For short prompts, "we specially implement a masked MHA mode to simulate DSA", with "higher efficiency under short-context conditions".
>
> **What it means:**
>
> For a short prompt, reading everything together can be faster than fetching chosen tokens one by one. So V3.2 reads **everything**, then covers the tokens that were not chosen.
>
> That cover is the mask. Each head has its own attention score for every token, apart from the score of the indexer. The mask sets the attention scores of the hidden tokens to minus infinity. Softmax then turns the scores into shares, so hidden tokens get none. The answer is the same.
>
> MHA means multi-head attention. "MHA mode" is the quick way to read when many tokens ask at once. Each of the 128 heads unpacks the keys once, and all questions use them. A head then compares 192 numbers and collects 128. So a read costs $$128 \times 320 = 40{,}960$$ multiplications. A glance costs 8,192, so that is 5 glances, not 17.

When does it pay to change? Masked costs $$t + 5t$$, the scores plus all reads. Once $$t$$ reaches $$k$$, sparse costs $$t + 34{,}816$$. They meet at $$5t = 34{,}816$$, so just after $$t = 6{,}963$$.

The figure bends nearby, at about 6,750. So we think that the bend is the change of mode. The paper does not say where it switches.

For a whole prompt of $$n$$ tokens, add up all its tokens. The scoring is the same in both ways, so we leave it out. If it skips all later tokens, masked reading costs $$5n(n+1)/2$$. If $$n$$ is at least $$k$$, sparse reading costs $$17\,(kn - k(k-1)/2)$$, because the first $$k$$ tokens have fewer to read.

These meet at about 12,800 tokens. A prompt shorter than $$k$$ has nothing to skip, so there the masked way costs less.

You can see such a crossing on a laptop, with the same picks for both:

[![Terminal: masked against sparse reading for 256 to 8,192 tokens](/img/papers/deepseek-v32/v32_part5_masked-run.png)](/img/papers/deepseek-v32/v32_part5_masked-run.png)

Up to 2,048 tokens, the masked way is 1.8 to 2.8 times as fast. At 4,096 the two are almost level. At 8,192 the sparse way wins, 35 ms against 72. The last column is the largest difference between two output numbers, about $$10^{-6}$$.

> [!WARNING] What this test does not show
> We used random numbers, 8 small heads and $$k = 64$$. The picks come for free and may lie later in the text, and both ways use ordinary attention. So our crossing is not DeepSeek's. It only shows that a crossing can happen.

## From rent to cost, by hand {§2.3}

> [!PAPER] · §2.3 · page 5
> [![Costs estimated from the real service on H800 GPUs at 2 USD an hour](/img/papers/deepseek-v32/p5-rent.png)](/img/papers/deepseek-v32/p5-rent.png)
>
> **What it says:** The costs are "estimated from benchmarking the actual service deployed on H800 GPUs, at a rental price of 2 USD per GPU hour".
>
> **What it means:**
>
> They measured how fast the service runs on NVIDIA H800 GPUs, then assumed a rent.

$$
c = \frac{h}{3{,}600 \cdot r} \times 10^6
$$

$$c$$ is the cost in dollars per million tokens, and $$h$$ is the rent in dollars per hour. $$r$$ is the number of tokens that one GPU handles per second. There are 3,600 seconds in an hour. So $$3{,}600\,r$$ is the output of one hour.

{{FIG:rk5_bill|The rent of an hour, divided by the tokens of that hour.}}

Turn it around, and the figure tells you the speed: $$r = h \times 10^6 / (3{,}600\,c)$$.

- V3.1-Terminus: $$2{,}000{,}000 / (3{,}600 \times 2.154) = 258$$ tokens per second.
- V3.2: $$2{,}000{,}000 / (3{,}600 \times 0.249) = 2{,}231$$ tokens per second. Without rounding it is 2,230.

This is one GPU's share while it serves many people at once. It is not the speed that you see in a chat.

<details><summary>Our run: speeds, whole texts and steepness</summary>

[![Terminal: speeds, mean costs of whole texts, and steepness of the lines](/img/papers/deepseek-v32/v32_part5_cost-run.png)](/img/papers/deepseek-v32/v32_part5_cost-run.png)

</details>

**Try it yourself.** Your GPU costs 3 dollars an hour and writes 1,000 tokens a second. What does a million tokens cost? Run it:

```python
rent, speed = 3, 1000
print(rent / (3600 * speed) * 1e6)      # 0.8333333333333334
```

## What the customers paid

On 29 September 2025 DeepSeek [announced](https://api-docs.deepseek.com/news/news250929) that "API prices drop 50%+". These are the archived price lists, in dollars per million tokens:

| | [Before](https://web.archive.org/web/20250906202357/https://api-docs.deepseek.com/quick_start/pricing) | [After](https://web.archive.org/web/20251004112357/https://api-docs.deepseek.com/quick_start/pricing) | Cut |
|---|---|---|---|
| Input, already in the cache | $0.07 | $0.028 | 60% |
| Input, new | $0.56 | $0.28 | 50% |
| Output | $1.68 | $0.42 | 75% |

Do not mix this table with Figure 3. A **cost** is what DeepSeek pays, here by its own estimate. A **price** is what you pay, and it is a business decision. The price is also flat: a token at place 100 costs you the same as one at place 100,000.

The price cut came with V3.2-Exp, and the figure shows the final V3.2.

> [!TAKEAWAYS]
> - Of the 13 percentages on DeepSeek's card, six rose, six fell and one stayed. Its Codeforces rating rose too.
> - Elo turns a rating gap into an expected score. Without draws, 400 points are odds of 10 to 1.
> - With thinking, V3.2-Exp led by 4.3 points in the arena table that we used. Our rough margin is 11.9, so it is too close to tell.
> - We confirmed the four points on AA-LCR, 65% to 69%. We could not confirm the Fiction.liveBench claim.
> - At the last of 131,072 tokens, V3.2 is 3.6 times cheaper in prefill and 8.6 times cheaper in decoding. On short texts it is not cheaper.
> - Decoding bends where $$k$$ is full. Prefill probably bends where V3.2 changes from masked to sparse reading.

## Check yourself

1. Two models have a gap of 400 points. How often does the weaker one win, if there are no draws?
2. Why is V3.2 not cheaper for a text of 1,000 tokens?
3. A GPU for 2 dollars an hour handles 500 tokens a second. What does a million tokens cost?
4. A test with 100 questions shows 65% and 69%. Is the second model better?
5. Can a cost line bend before the model becomes the cheaper one?

<details><summary>Answers</summary>

1. About 9 times in 100. The odds are 10 to 1, and $$1/11 = 0.09$$.
2. It may read 2,048 tokens, so it skips nothing. It still pays for the scores.
3. $$2 / (3{,}600 \times 500) \times 10^6 = 1.11$$ dollars.
4. You cannot tell from this. With one try each and independent answers, the margin would be about 13. A better estimate needs every single answer.
5. Yes. After the bend it grows more slowly, but it can still be higher. In decoding, the bend is at about 2,100 and the crossing at about 4,870.

</details>

Next comes the practice. Part 6 shows how DeepSeek kept its training stable.

## The page on one map

{{MAP:part-5-quality-and-cost}}

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [the model card of V3.2-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)
