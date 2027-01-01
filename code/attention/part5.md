---
title: "Position Before RoPE: Waves, Learned Vectors and ALiBi"
description: "How a model learns which word came first: sine waves, learned vectors, relative distances and a fixed penalty for each step."
date: 2027-01-01
tags: [attention, position, llm]
series: "Attention, From the Ground Up"
series_part: 99
motif: waves
accent: "#e58fb1"
---

<figure class="wide-scroll"><a class="pp-zoom" href="/img/attention/part5-position-flow.png" title="Click to enlarge"><img src="/img/attention/part5-position-flow.png" width="1579" height="947" alt="Position before RoPE: how attention gets a sense of order. Two sentences, the dog bites the man and the man bites the dog, hold the same words in a different order. With no position and no mask, the outputs permute with the inputs, so position must be put in, as a place or as a distance. Absolute methods say where the word is: waves add a sine and cosine pattern to the word vector, and a learned table adds one vector per place but has an end, in GPT-2 after place 1023. Relative methods say how far apart two words are: Shaw adds a distance vector to the key and T5 adds a bucket bias to the score, both learned, and ALiBi subtracts a fixed slope times the steps back. Signed Ishwar Jangid." /></a><figcaption>Without help, attention cannot see the order of words. On the left, two ways to mark each word's place. On the right, two ways to use the distance between words.</figcaption></figure>

> The dog bites the man.
>
> The man bites the dog.

The same five words, and a very different day for the man. After one layer of attention, the full stop gets the same answer in both sentences. Attention compares words with words, and nothing in that comparison says who came first.

So nearly every model gets help from outside. How much does it matter? I took the position vectors away from GPT-2 and gave every word the same one. On Wikipedia text its perplexity went from **41.5 to 1,755**. (Lower is better. [Perplexity](attention-3-sliding-window-sparse.md#attention-sinks-strike-again-a-real-experiment) tells how unsure a model is about the next word.)

This page builds on [All words at once](attention-all-words-at-once.md#what-attention-cannot-see-the-order).

> [!TIP] The whole idea in one minute
> A sum does not change when you reorder its terms, and attention is a sum. So the position must enter somewhere else. Besides RoPE, the one that most models use now, there are four answers. Two of them add a **wave pattern** or a **learned vector** to each word. The other two add a learned number for each **distance** to the score, or take away a fixed **penalty** for each step back.
>
> The first two say *where a word stands*. The last two say *how far apart two words are*, and that is the better question.

{{SK:a5_four|In short: the four ideas of this page. The first two change the word vector once, before the first layer. The other two change the score, in every layer.}}

## A sum does not know the order

Here is the output of attention for one word again. $$q$$ is its query, and $$k_j$$ and $$v_j$$ are the key and the value of word $$j$$:

$$
z = \sum_{j} \operatorname{softmax}_j\!\left(\frac{q \cdot k_j}{\sqrt{d}}\right) v_j
$$

Shuffle the words. Every word keeps its own key and value, so only the order of the terms changes.

Take the numbers of our [worked example](attention-1-self-attention.md#mix-add-up-the-values). "Cat" has the share 0.61 and the value [10, 0]. "Mat" has the share 0.22 and the value [0, 10]. The other words have the value [0, 0]. The sum is [6.1, 2.2], with "cat" first or with "mat" first.

{{SK:a5_bag|In short: for the full stop at the end, both sentences are the same bag of words. In one layer without position information, it gets exactly the same answer from both.}}

## Waves: an address made of sines

Think of the counter that shows the distance in a car. The last digit changes at every kilometre, the one before it ten times slower, and so on. The first transformer (2017) does this with smooth waves. Each pair of numbers in the position vector is one wave, and every next pair is slower:

<!--EQ: Sine and cosine positions | Gives every place in the text its own pattern of numbers, which is added to the word vector.-->
$$
\begin{gathered}
p_{t,\,2i} = \sin(\omega_i t) \qquad p_{t,\,2i+1} = \cos(\omega_i t) \\[4pt]
\omega_i = 10000^{-2i/d}
\end{gathered}
$$

$$t$$ is the place of the word, and it starts at 0. $$d$$ is the length of the vector, and $$i = 0, 1, \dots, d/2 - 1$$ counts the pairs. $$\omega_i$$ is the speed of pair $$i$$: how many radians it moves at each place. Number $$2i$$ of the vector is the sine, and number $$2i+1$$ is the cosine.

Take a vector of only four numbers, $$d = 4$$. The first pair has the speed $$10000^0 = 1$$. The second has $$10000^{-2/4} = 0.01$$. Now fill the table with a pocket calculator, set to radians:

| Place $$t$$ | $$\sin t$$ | $$\cos t$$ | $$\sin 0.01t$$ | $$\cos 0.01t$$ |
|---|---|---|---|---|
| 0 | 0 | 1 | 0 | 1 |
| 1 | 0.8415 | 0.5403 | 0.0100 | 1.0000 |
| 2 | 0.9093 | −0.4161 | 0.0200 | 0.9998 |
| 3 | 0.1411 | −0.9900 | 0.0300 | 0.9996 |

The first pair jumps around, so it separates neighbours. The second pair creeps, so it tells the beginning of a text from its end. One full turn takes $$2\pi / \omega_i$$ places. That is 6.3 places for the fastest pair. In a long vector, the slowest pairs come close to $$10000 \cdot 2\pi = 62{,}832$$ places.

{{SK:a5_wave|In short: cut all waves at one place and read the heights. For place 3 the four numbers are 0.14, −0.99, 0.03 and 1.00.}}

This vector is added to the word vector, once, before the first layer: $$x_t = \text{word}_t + p_t$$.

### A step along the text is a turn

Why a sine *and* a cosine? Because the two together make a circle. Each pair is a point on that circle, and moving along the text turns the point.

<!--EQ: A shift is a rotation | Shows that moving k places turns each pair of the position vector by a fixed angle, whatever the place.-->
$$
\begin{pmatrix} \sin \omega (t+k) \\ \cos \omega (t+k) \end{pmatrix}
=
\begin{pmatrix} \cos \omega k & \sin \omega k \\ -\sin \omega k & \cos \omega k \end{pmatrix}
\begin{pmatrix} \sin \omega t \\ \cos \omega t \end{pmatrix}
$$

$$k$$ is the number of places that we move. Look at the matrix: it holds $$k$$, but it does not hold $$t$$. So "three words later" is the same operation everywhere in the text. The rule behind it is the school formula $$\sin(a+b) = \sin a \cos b + \cos a \sin b$$, and its partner for the cosine.

Check it with the table, from place 1 to place 3 with the fast pair. So $$\omega = 1$$ and $$k = 2$$, and the matrix needs $$\cos 2 = -0.4161$$ and $$\sin 2 = 0.9093$$:

$$
\begin{aligned}
& 0.8415 \times (-0.4161) + 0.5403 \times 0.9093 \\[2pt]
\approx{} & -0.3501 + 0.4913 \approx 0.141
\end{aligned}
$$

That is $$\sin 3$$, the number in the last row. With 512 numbers and 4,993 places, the largest error was $$9 \times 10^{-13}$$, which is only rounding.

{{SCENE:attn_waves|Two views of the same waves. “Waves” cuts them at one place and reads the numbers. “Spirals” adds the cosine as depth: each wave becomes a spiral, and two places that are 3 apart always differ by the same turn.}}

One more fact follows, and the next page is built on it. The dot product of two position vectors depends only on their distance:

$$
p_t \cdot p_{t+k} = \sum_{i} \cos(\omega_i k)
$$

With $$d = 512$$ and $$k = 5$$ the result is 189.6 at place 0, and again at place 100.

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · Section 3.5 · page 6
> [![Section 3.5 of Attention Is All You Need, Positional Encoding, with the sentence about injecting position information highlighted, and the sine and cosine equations](/img/attention/papers/p5-vaswani-waves.png)](/img/attention/papers/p5-vaswani-waves.png)
>
> **What it says:** The model has no recurrence and no convolution, so "we must inject some information about the relative or absolute position of the tokens". The authors chose waves because "for any fixed offset $$k$$" the vector of place $$pos + k$$ is a linear function of the vector of place $$pos$$.
>
> **What it means:**
>
> The linear function is the small matrix above. Learned vectors gave "nearly identical results". The authors kept the waves because waves go on forever, so the model might read longer texts than in training. We test this hope below.

The weak point is the addition. The model multiplies the sum of word and position by $$W_q$$ and $$W_k$$. One score is then four scores in one:

$$
\begin{aligned}
& (e_m + p_m)\,W_q W_k^\top (e_n + p_n)^\top \\[2pt]
={} & \underbrace{e_m A\, e_n^\top}_{\text{word, word}} + \underbrace{e_m A\, p_n^\top}_{\text{word, place}} \\[2pt]
& + \underbrace{p_m A\, e_n^\top}_{\text{place, word}} + \underbrace{p_m A\, p_n^\top}_{\text{place, place}}
\end{aligned}
$$

Here $$A = W_q W_k^\top$$, $$e_m$$ and $$e_n$$ are the two word vectors, and $$p_m$$ and $$p_n$$ are their position vectors. With $$A$$ in the middle, the last term no longer depends on the distance alone. Take one pair with speed 1, and let $$A$$ keep only the sine. Places 0 and 1 give 0, and places 1 and 2 give sin 1 × sin 2 = 0.77.

## Learned vectors: a table that ends

Make a table with one row for each place, start with random numbers, and train it like all other weights:

$$
x_t = \text{word}_t + P[t]
$$

$$P[t]$$ is row $$t$$ of the table. If the word is [0.8, −1.2] and its row is [0.1, 0.5], the model sees [0.9, −0.7]. BERT has 512 rows. GPT-2 has 1,024 rows of 768 numbers, which is 786,432 numbers only for positions.

After the training, rows of neighbouring places are similar:

{{FIG:p5_learned|How similar two learned position vectors are, by the distance between their places (mean cosine over the whole table). GPT-2 learned a smooth path. BERT learned a path that forgets within a few dozen places.}}

The table has two problems. First, it ends. I gave GPT-2 a text of 1,025 tokens, and the program stopped with `IndexError: index out of range in self`. Place 1,024 has no row.

Second, the model ties itself to the absolute places. I took 16 pieces of 512 tokens from WikiText-103 and only changed the numbers of the places:

| The places of the 512 words | Perplexity of GPT-2 |
|---|---|
| 0, 1, 2, … | 41.5 |
| 1, 2, 3, … (all moved by 1) | 257 |
| 0, 2, 3, … (moved by 1, but the first word keeps place 0) | 41.5 |
| 100, 101, … (all moved by 100) | 1,197 |
| 0, 101, 102, … (moved by 100, the first word keeps place 0) | 51.9 |

The words and their order never change, and still one step to the side breaks the model. Row 3 shows why: GPT-2 always saw a word at place 0 in training, and it depends on it.

{{SK:a5_drawers|In short: a learned table has no entry for place 1,024 and later. And its entries belong to fixed places, so the same text one place later looks strange to the model.}}

## Distances instead of places

In "the dog bites", it does not matter if "dog" is word 2 or word 902. It matters that it stands **one word before** "bites". So Shaw, Uszkoreit and Vaswani (2018) dropped the position vectors and changed the score. Each distance gets its own learned vector, which is added to the key:

<!--EQ: Score with relative positions | Lets a head prefer certain distances, with one learned vector for each distance.-->
$$
\begin{gathered}
s_{ij} = \frac{q_i \cdot \left(k_j + a_{\,\operatorname{clip}(j-i)}\right)}{\sqrt{d}} \\[4pt]
\operatorname{clip}(r) = \max(-K, \min(K, r))
\end{gathered}
$$

$$q_i$$ is the query of word $$i$$, and $$k_j$$ is the key of word $$j$$. The distance $$j - i$$ is negative for earlier words. $$a_r$$ is the learned vector for distance $$r$$. All distances beyond $$K$$ share one vector, so $$2K + 1$$ vectors are enough for any length. With $$K = 16$$ that is 33.

By hand: the query is [1, 2], and two earlier words have the same key [2, 1]. Without positions both score 1 × 2 + 2 × 1 = 4. Say that the vector for "1 back" is [0.5, 0] and the vector for "3 back" is [−1, 0]. Then the near word scores 4.5 and the far one scores 3, before the division. The same word counts more because it is near. (The paper adds a second set of vectors to the values.)

> [!PAPER] Shaw et al. (2018), Self-Attention with Relative Position Representations · Section 3.2 · page 3
> [![Section 3.2 of the paper on relative positions, with the sentences about clipping the distance highlighted, and the equations with clip(j − i, k)](/img/attention/papers/p5-shaw-clip.png)](/img/attention/papers/p5-shaw-clip.png)
>
> **What it says:** "Precise relative position information is not useful beyond a certain distance." Clipping "also enables the model to generalize to sequence lengths not seen during training".
>
> **What it means:**
>
> "207 back" and "208 back" need not be told apart. In their test on translation, a limit of $$K = 2$$ was already about as good as 256.
>
> With distances instead of waves, the large model improved from 27.9 to 29.2 BLEU for English to German. (BLEU compares a translation with human ones. Higher is better.)

### T5: one number for each bucket

Google's T5 (2019) made this cheaper. A head only has to know how much it *likes* a distance, and that is one number. (T5 also leaves out the division by $$\sqrt d$$.)

$$
s_{ij} = q_i \cdot k_j + b_{\,\operatorname{bucket}(i-j)}
$$

$$b$$ is a learned number, and each head has its own set. The buckets are narrow near the word and wide far away. With 32 buckets, a decoder puts the distance $$n = i - j$$ into this one:

$$
\begin{aligned}
n < 16: \quad & \operatorname{bucket}(n) = n \\[4pt]
n \ge 16: \quad & \operatorname{bucket}(n) = \min(31,\, 16 + b_n) \\[4pt]
& b_n = \left\lfloor 16 \cdot \frac{\ln(n/16)}{\ln(128/16)} \right\rfloor
\end{aligned}
$$

The brackets $$\lfloor\;\rfloor$$ mean: round down. For a word 40 places back, $$\ln(2.5) / \ln(8) = 0.4406$$, and 16 × 0.4406 = 7.05. So it lands in bucket 16 + 7 = **23**, together with all distances from 40 to 45. (The encoder looks both ways, so each direction gets 16 buckets.)

{{SK:a5_buckets|In short: near words get exact distances, far words get rough ones. So the list of learned numbers stays short, and a longer text needs no new number.}}

## ALiBi: a fixed penalty for each step

**ALiBi**, "attention with linear biases" (Press, Smith and Lewis, 2021, a few months after RoPE), learns nothing at all. It takes the same small amount from the score for every step back:

<!--EQ: ALiBi | Lowers a score by a fixed amount for each step back, so near words win when the match is equal.-->
$$
s_{ij} = \frac{q_i \cdot k_j}{\sqrt{d}} - m_h\,(i - j), \qquad m_h = 2^{-8h/H}
$$

$$i - j$$ is how many places back word $$j$$ stands. $$m_h$$ is the **slope** of head $$h$$, and $$H$$ is the number of heads. With 8 heads the slopes are 1/2, 1/4, 1/8 and so on, down to 1/256. 

Inside softmax, a term in an exponent becomes a factor:

$$
e^{\,s - m(i-j)} = e^{s} \cdot e^{-m(i-j)}
$$

So each step back multiplies $$e^s$$ by the same number below 1. Softmax then shares out the result. With the slope 1/2 the number is 0.61, and after 10 steps the factor is $$e^{-5} = 0.007$$. With the slope 1/256, it is still 0.02 after 1,000 steps.

Now work one case. Four words have the scores 2, 1, 1, 1, and the best match stands furthest away, 3 places back. Without a penalty it gets the share 0.48, and the others get 0.17 each. With the slope 1/2 the new scores are:

$$
\begin{gathered}
2 - \tfrac{3}{2} = 0.5 \qquad 1 - \tfrac{2}{2} = 0 \\[4pt]
1 - \tfrac{1}{2} = 0.5 \qquad 1 - 0 = 1
\end{gathered}
$$

Softmax turns them into 0.24, 0.14, 0.24 and **0.39**. The word itself wins now, and the best match has lost half of its share.

{{SK:a5_alibi|In short: the same four scores in two heads. The steep head turns to the word itself, and the flat head still finds the best match 3 places back.}}

> [!PAPER] Press et al. (2021), Train Short, Test Long · Section 3 · page 5, Figure 3
> [![Figure 3 of the ALiBi paper: a triangle of query and key products plus a triangle of fixed numbers 0, −1, −2, −3, −4, multiplied by the slope m](/img/attention/papers/p5-alibi-figure3.png)](/img/attention/papers/p5-alibi-figure3.png)
>
> **What it says:** ALiBi "adds a constant bias (right) to each attention score". The bias is 0 on the diagonal and falls by 1 for each step to the left. The slope $$m$$ is fixed for each head and not learned.
>
> **What it means:**
>
> The right triangle is the whole method. It is added to the mask, so it costs almost nothing. Their model saw 512 tokens at a time in training and had a perplexity of 19.73 there. With 3,072 tokens it did not break but improved, to 18.40.

ALiBi has a limit. A penalty that grows with the distance says: *far is unimportant*. That is wrong for "what was the password on page 1?". Gelberg et al. (2025) hid such facts in texts of twice the trained length. Their model with ALiBi found 5.2%, 0.0% and 1.1% of them, in three versions of the test.

## No position at all

In 2022, Haviv and others trained models with 1.3 billion weights and **no** position information. The perplexity was 13.10, against 13.05 with learned vectors, 12.93 with waves and 12.51 with ALiBi.

How can that be, when a sum has no order? The **mask** gives it away. Word 1 sees one word, word 2 sees two, and word 10 sees ten. Say that each text begins with a special start token. Let a head give equal shares to all tokens it sees, and let only the start token have the value 1, all others 0. Then the answer at the $$t$$-th token is:

$$
\sum_{j=1}^{t} \frac{1}{t}\, v_j = \frac{1}{t}
$$

At the 4th token that is 0.25, and at the 10th it is 0.1. The model has a clock, made only from counting. A model that sees all words in both directions has no such clock. In the paper, such models did not learn.

> [!PAPER] Haviv et al. (2022), Transformer Language Models without Positional Encodings · Section 4 · page 3
> [![A passage of Haviv et al. that says that language models without position information approach the performance of the other models, with gaps of 0.55 and 0.05 perplexity](/img/attention/papers/p5-haviv-table.png)](/img/attention/papers/p5-haviv-table.png)
>
> **What it says:** "NoPos LMs approach the performance of the other models", with a gap of 0.55 on WikiText-103 and 0.05 on the Pile, compared with learned vectors.
>
> **What it means:**
>
> The gap is real but small. It is larger for small models: with 125 million weights, ALiBi had 19.94 and no positions had 22.15.

A year later, Kazemnejad and others trained small models on tasks such as addition, and tested them on longer problems. The models without positions were the best of five. Their score was 0.69, against 0.55 for T5's buckets, 0.50 for ALiBi, 0.33 for RoPE and 0.22 for waves. (The score is the mean of 1 divided by the rank, over 10 tasks.)

Large language models without positions learn more slowly, as [the page on long texts](attention-longer-than-trained.md#a-new-idea-drop-the-positions) tells.

## Five small models, one difference

I trained five small transformers on Wikipedia text, byte by byte. (In English, a byte is nearly always one letter or sign.) All have 4 layers and 4 heads, and all saw pieces of **256 bytes**. Only the position method differs. Then each one read pieces of 2,048 bytes, 8 times longer.

{{FIG:p5_tiny|Perplexity for each byte, by its place in a piece of 2,048 bytes. Training pieces had 256 bytes (left of the line). Mean of 48 pieces from the test set of WikiText-103. One training run for each method.}}

The hope of 2017 fails here. The waves go on after place 256, but the model does not understand them. Its perplexity jumps from 4.9 to 22.5 in the very next block.

ALiBi does not notice the difference: 4.2 at the start and 4.1 at the end. RoPE starts at the same 4.1 and bends slowly up to 10.1. [Its repair](attention-longer-than-trained.md) has its own page. The model without positions gets lost too, from 6.4 to 18.3. The model with learned vectors had 4.7 and cannot go on.

These models are tiny, and each was trained once, so trust the shape of the curves and not the decimals.

## Summary

| Method | Where it enters | What is learned | Beyond the trained length |
|---|---|---|---|
| Waves (2017) | added to the word | nothing | defined, but the model breaks |
| Learned vectors (BERT, GPT-2) | added to the word | one vector for each place | no vector exists |
| Distance vectors (Shaw, 2018) | added to the key, in each layer | one vector for each distance | defined, far words share one vector |
| Buckets (T5, 2019) | added to the score | one number for each bucket and head | defined, far words share one bucket |
| ALiBi (2021) | taken from the score, in each layer | nothing | stable in my test, far words fade |
| None | the mask gives a hint | nothing | good in small tasks, bad in my test |

Distance is the better question, but each method above pays for it, with extra weights or with a fixed preference for near words. The turn from this page is the key to a method that needs neither.

<details>
<summary>Run it yourself</summary>

The tables and the tests on GPT-2 come from [`code/attention/part5_position.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part5_position.py), and the five small models from [`part5_tiny.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part5_tiny.py).

```bash
pip install torch transformers datasets
python part5_position.py            # the table, the shift, GPT-2, ALiBi and the buckets of T5
python part5_tiny.py train alibi    # one small model: rope, alibi, sine, learned or none
```

</details>

**Next:** [RoPE](attention-rope.md) turns the query and the key instead of adding something to the word.

## References

1. A. Vaswani et al. [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). 2017.
2. J. Devlin et al. [*BERT: Pre-training of Deep Bidirectional Transformers*](https://arxiv.org/abs/1810.04805). 2018.
3. A. Radford et al. [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2). 2019.
4. P. Shaw, J. Uszkoreit and A. Vaswani. [*Self-Attention with Relative Position Representations*](https://arxiv.org/abs/1803.02155). 2018.
5. C. Raffel et al. [*Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*](https://arxiv.org/abs/1910.10683) (T5). 2019.
6. O. Press, N. A. Smith and M. Lewis. [*Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation*](https://arxiv.org/abs/2108.12409). 2021.
7. A. Haviv et al. [*Transformer Language Models without Positional Encodings Still Learn Positional Information*](https://arxiv.org/abs/2203.16634). 2022.
8. A. Kazemnejad et al. [*The Impact of Positional Encoding on Length Generalization in Transformers*](https://arxiv.org/abs/2305.19466). 2023.
9. Y. Gelberg et al. [*Extending the Context of Pretrained LLMs by Dropping Their Positional Embeddings*](https://arxiv.org/abs/2512.12167). 2025.

<!--PAGE
slug: attention-rope
title: "RoPE: Turn the Query and the Key"
description: "Rotary position embedding from one angle to the proof: why only the distance remains, worked by hand, and the version for pictures."
-->

Take a real model, Qwen2.5-0.5B, and texts of 512 tokens. Now tell the model that each text starts at place **30,000** and not at place 0. Almost nothing happens. Its perplexity was 18.22, and to two decimals it is 18.22 again. GPT-2 broke when the same test moved the text by one single place.

The method behind this is **RoPE**, rotary position embedding. Jianlin Su and his colleagues published it in 2021, and most open models use it today. It adds nothing to the word and nothing to the score. It **turns** the query and the key.

This page builds on [Position before RoPE](attention-position-before-rope.md#a-step-along-the-text-is-a-turn), which showed that a step along the text is a turn.

> [!TIP] The whole idea in one minute
> Cut the query and the key into pairs of numbers. Each pair is an arrow on a flat sheet. Turn the arrow by an angle that grows with the place of the word: 30° at place 1, 60° at place 2, and so on. A dot product of two arrows depends on their lengths and on the angle between them. Turn both arrows by the same amount, and that angle stays. So of the two places, the score keeps only the **distance**. Each pair turns at its own speed, so one pair reads near distances and another reads far ones.

{{SK:a5_turn|In short: one pair of numbers is an arrow. Each place turns it a little more. The length never changes. Only the direction does, and with it the angle to every other arrow.}}

## Turn one pair of numbers

Start with the smallest case, a vector of two numbers. To turn $$(x_1, x_2)$$ by the angle $$m\theta$$, multiply it by a rotation matrix:

<!--EQ: The turn of one pair | Writes the place of a word into a pair of numbers, by turning the pair.-->
$$
\begin{pmatrix} x_1' \\ x_2' \end{pmatrix} =
\underbrace{\begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix}}_{R_m}
\begin{pmatrix} x_1 \\ x_2 \end{pmatrix}
$$

$$m$$ is the place of the word. $$\theta$$ is the angle for one place. $$R_m$$ is the name of the whole matrix for place $$m$$.

Let one place be 30°. The key is $$k = (1, 3)$$ and stands at place 1. The query is $$q = (2, 1)$$ and stands at place 3.

**The key turns by 30°.** With cos 30° = 0.866 and sin 30° = 0.5:

$$
\begin{aligned}
k_1' &= 1 \times 0.866 - 3 \times 0.5 = -0.634 \\[2pt]
k_2' &= 1 \times 0.5 + 3 \times 0.866 = 3.098
\end{aligned}
$$

**The query turns by 90°.** With cos 90° = 0 and sin 90° = 1:

$$
\begin{aligned}
q_1' &= 2 \times 0 - 1 \times 1 = -1 \\[2pt]
q_2' &= 2 \times 1 + 1 \times 0 = 2
\end{aligned}
$$

**The score** is their dot product: (−1) × (−0.634) + 2 × 3.098 = **6.83**. Without any turn it was 2 × 1 + 1 × 3 = 5. (Attention then divides by $$\sqrt d$$ as always.)

Now move both words by 6 places, so the key stands at 7 and the query at 9. The key turns by 210° and becomes (0.634, −3.098). The query turns by 270° and becomes (1, −2). The score is 0.634 + 6.196 = **6.83** again.

{{SK:a5_apart|In short: the arrows point to other sides, but the angle between them is the same. So “two places apart” gives the same score anywhere in the text.}}

Swap the order, with the key at 3 and the query at 1, and the score is −1.83. So RoPE also knows who comes first. (A model that writes text looks only back, but BERT and many models for pictures look both ways.)

The scene shows all three cases. ([The page about the position key of MLA](attention-mla-position-key.md#why-position-needs-its-own-key) has a smaller one, with arrows of length 1.)

{{SCENE:attn_turn|The text is a spiral stair: each place is one step higher and 30° further round. Key and query climb to their places, and then you look down from above. The height is gone, and the score sees only the angle between the arrows: 15° at places 1 and 3, 15° at 7 and 9, and 105° when the two swap.}}

## Why only the distance remains

The proof needs two facts about turns.

1. **Turning back is the transpose.** $$R_m^\top = R_{-m}$$, because $$\cos(-a) = \cos a$$ and $$\sin(-a) = -\sin a$$. This only swaps the two sine terms, and that is what a transpose does.
2. **Two turns add up.** $$R_a R_b = R_{a+b}$$. Turn by 20° and then by 30°, and you have turned by 50°.

Now write the score as a matrix product, and use both facts:

<!--EQ: The RoPE score | Shows that the score of two turned vectors depends only on the distance between their places.-->
$$
(R_m q) \cdot (R_n k) = q^\top R_m^\top R_n\, k = q^\top R_{n-m}\, k
$$

$$m$$ is the place of the query and $$n$$ is the place of the key. For a given $$q$$ and $$k$$, the two places have gone, and only $$n - m$$ is left. That is the whole proof.

For one pair, you can also write the result without matrices. With the distance $$g = m - n$$:

$$
\begin{aligned}
(R_m q) \cdot (R_n k) ={} & \underbrace{(q_1 k_1 + q_2 k_2)}_{\text{5 in the example}} \cos g\theta \\[2pt]
& - \underbrace{(q_2 k_1 - q_1 k_2)}_{1 - 6 \,=\, -5}\, \sin g\theta
\end{aligned}
$$

With $$g = 2$$ the angle is 60°: 5 × 0.5 + 5 × 0.866 = 2.5 + 4.33 = 6.83. The first bracket is the normal dot product. The second one is the part that knows the direction.

> [!PAPER] Su et al. (2021), RoFormer · Section 3.2.2 · page 5
> [![Equations 14 to 16 of the RoFormer paper: rotary position embedding applied to query and key, the block diagonal rotation matrix, and the product that depends on the relative position](/img/attention/papers/p5-roformer-relative.png)](/img/attention/papers/p5-roformer-relative.png)
>
> **What it says:** The dot product of the turned query and key becomes $$x_m^\top W_q^\top R_{n-m} W_k x_n$$, where $$R_{n-m}$$ holds only the relative place.
>
> **What it means:**
>
> Compare this with the waves of 2017, which gave four terms for each score. Here there is one term. The absolute place is used in the computation, and the result holds only the distance. So it needs no table of distances and no extra weights.

## Many pairs, many speeds

One clock hand is not enough. With 30° for each place, place 12 looks exactly like place 0. So RoPE uses all pairs of the vector, and each pair has its own speed:

<!--EQ: The speeds of the pairs | Gives every pair its own speed, so that some pairs read short distances and others read long ones.-->
$$
\theta_i = b^{-2(i-1)/d}, \qquad i = 1, \dots, d/2, \qquad \lambda_i = \frac{2\pi}{\theta_i}
$$

$$d$$ counts the numbers that turn in one head, usually the whole query. $$b$$ is the **base**, 10,000 in the paper. $$\lambda_i$$ is the wavelength: how many places one full turn takes. These are the speeds of the waves of 2017 again.

{{SCENE:attn_speeds|A vector of 8 numbers is 4 pairs, and so 4 spirals along the same text. The dial below each one compares the word (orange) with place 0 (blue). “Near”: only the fast pair turns enough to show one step clearly. “Far”: after 44 places the fast pair is back within 1° of its start, and pairs 2 and 3 still show the difference.}}

Take $$d = 4$$, so there are two pairs with the speeds 1 and 0.01 radians. The vector (1, 0, 1, 0) at place 3 becomes:

$$
\begin{aligned}
& (\cos 3,\; \sin 3,\; \cos 0.03,\; \sin 0.03) \\[2pt]
={} & (-0.990,\; 0.141,\; 0.9996,\; 0.030)
\end{aligned}
$$

The first pair has turned almost half a circle. The second has hardly moved. For a head of 64 numbers and the base 10,000, the 32 wavelengths go from 6.3 places to 47,117.

{{SK:a5_hands|In short: a row of clock hands. The fast ones show exactly which of the near words it is. The slow ones show roughly how far away a word is.}}

### Newer models use a larger base

A larger base makes the slow pairs slower. The first pair always needs 6.3 places for a turn. These values come from the config files of the models, read on 1 January 2027. They are the speeds before any [stretch for long texts](attention-longer-than-trained.md), which gpt-oss and Llama 3.1 also use. The last column counts the pairs of one head that do not finish a turn in 32,768 places:

| Model | Turning numbers | Base | Longest wave | Unfinished |
|---|---|---|---|---|
| RoFormer paper | 64 | 10,000 | 47,117 | 2 of 32 |
| gpt-oss-20b | 64 | 150,000 | 649,409 | 9 of 32 |
| Llama 3.1 8B | 128 | 500,000 | 2,559,196 | 22 of 64 |
| Qwen2.5-0.5B | 64 | 1,000,000 | 4,080,185 | 12 of 32 |
| Qwen3-VL-8B | 128 | 5,000,000 | 24,687,577 | 28 of 64 |
| Qwen3-Next | 64 (of 256) | 10,000,000 | 37,969,062 | 15 of 32 |

{{FIG:p5_waves|How many places each pair needs for one full turn, from the first pair to the last, for four bases and heads with 64 turning numbers. The dashed line is a text of 32,768 places. A pair above it never finishes a turn.}}

Why go so far? A pair that turns many times in a text cannot tell "40 back" from "40 back plus one full turn". A pair that never finishes its turn has no such doubles. Longer texts need more of these slow pairs. But there is a price, because a pair that hardly turns carries almost no position. Qwen3-Next goes one step further and turns only a quarter of each head (`partial_rotary_factor: 0.25`). The other 192 numbers stay as they are.

## The fast form

For a whole vector, the turns stand in one large matrix. It has small 2 × 2 blocks on its diagonal and zeros everywhere else. Write $$c_i = \cos m\theta_i$$ and $$s_i = \sin m\theta_i$$ for short. For $$d = 4$$:

$$
R_m =
\begin{pmatrix}
c_1 & -s_1 & 0 & 0 \\
s_1 & c_1 & 0 & 0 \\
0 & 0 & c_2 & -s_2 \\
0 & 0 & s_2 & c_2
\end{pmatrix}
$$

Nobody builds this matrix in practice. With 64 numbers it has 4,096 entries, and 3,968 of them are zero. Multiply number by number instead (⊙):

<!--EQ: The fast form of RoPE | Turns all pairs with two multiplications for each number. Here c is cos mθ and s is sin mθ of each pair.-->
$$
R_m x =
\begin{pmatrix} x_1 \\ x_2 \\ x_3 \\ x_4 \end{pmatrix} \odot
\begin{pmatrix} c_1 \\ c_1 \\ c_2 \\ c_2 \end{pmatrix}
+
\begin{pmatrix} -x_2 \\ x_1 \\ -x_4 \\ x_3 \end{pmatrix} \odot
\begin{pmatrix} s_1 \\ s_1 \\ s_2 \\ s_2 \end{pmatrix}
$$

Check it with our key (1, 3) and 30°. The first part is (1, 3) ⊙ (0.866, 0.866) = (0.866, 2.598). The second is (−3, 1) ⊙ (0.5, 0.5) = (−1.5, 0.5). The sum is (−0.634, 3.098), the same as above.

{{SK:a5_fast|In short: keep only the cosines and the sines. For 64 numbers this takes 128 products and not 4,096, and the result is the same.}}

In code it is four lines:

```python
def rope(x, pos, theta):
    """Turn every pair of x [..., places, d] by pos * theta."""
    a = pos[:, None] * theta                       # one angle for each place and pair
    c, s = a.cos(), a.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]            # the first and the second number of each pair
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)
```

The large matrix and this function differ by $$2.2 \times 10^{-16}$$ on 64 random numbers at place 1,234. That is rounding.

> [!WARNING] Two layouts, one method
> The paper pairs number 1 with 2, 3 with 4, and so on. Many libraries pair number $$i$$ with number $$i + d/2$$ instead. Both are RoPE. But weights trained with one layout give nonsense with the other, unless you reorder the numbers first: (a, b, c, d) becomes (a, c, b, d). In my test the two then agree exactly. Qwen2.5 uses the second layout.

## Check it against a real model

Does a real model do just this? I read the queries and keys of Qwen2.5-0.5B from its own layers, turned them with my function, and computed the attention weights for one sentence.

| Test on Qwen2.5-0.5B | Largest difference in an attention weight |
|---|---|
| My RoPE against the model, all 336 heads | 0.000012 |
| The same without the turn | 0.95 |

So these few lines, and the mask, are all that the model gets about positions. The next test moves the places, on 8 pieces of 512 tokens from WikiText-103:

| The places | Perplexity |
|---|---|
| 0 to 511 | 18.22 |
| 400 to 911 | 18.22 |
| 30,000 to 30,511 | 18.22 |
| every token at place 0 | 271.83 |

The place itself does not matter, and the distances matter a lot.

### Which pairs does a head use?

Some heads look at the word just before. On a piece of WikiText-103, head 7 of layer 8 puts 0.89 of its attention there. Its score for the word before is 16.6 higher than the mean score of the words 2 to 20 places back. I split this lead over the 32 pairs, and the 8 fastest pairs give **16.0** of it.

{{FIG:p5_pairs|Left: how much each pair adds to the lead of the word before, in the head of layer 8 that looks at it most. The fast pairs do the work. Right: where the numbers of queries and keys are large, as a mean over all 336 heads. The slow pairs hold most of the size.}}

On the whole it is the other way round. The product of the sizes of query and key is the most that a pair *can* add to a score. The 8 slowest pairs hold 64% of it, and the 8 fastest hold 7%. The slow pairs hardly turn, so they have room for meaning.

> [!PAPER] Barbero et al. (2024), Round and Round We Go! · Section 1 · page 2
> [![The list of contributions of Barbero et al. about how Gemma 7B uses the rotary frequencies, with highlighted sentences](/img/attention/papers/p5-barbero-findings.png)](/img/attention/papers/p5-barbero-findings.png)
>
> **What it says:** The authors looked inside Gemma 7B. It uses the fast pairs to build sharp "positional" heads, and it prefers the slow pairs for the rest. The authors think that those carry the meaning.
>
> **What it means:**
>
> My small test on another model shows the same split. The RoFormer paper gave a different reason for the many speeds: the score should fade with the distance. Barbero and the others show that this fading is not what makes RoPE work. A head does not need far words to fade. It needs some pairs that are exact and some that leave the meaning alone.

## Why the values are not turned

RoPE turns queries and keys, and it leaves the values alone. The score decides **who** is heard, and there the distance helps. The value is **what** is said, and "cat" means the same at place 5 and at place 500.

There is also a reason in the algebra. In the score, a turn meets another turn, and the absolute place cancels. A value meets no second turn. With turned values, the output would be:

$$
z = \sum_j a_j\, R_j\, v_j
$$

$$a_j$$ is the share of word $$j$$, and $$R_j$$ now holds its absolute place. Nothing cancels it. I tried both on a toy head with random weights, and moved the whole text by 100 places. Without turned values, the answer changed by $$6 \times 10^{-16}$$. With them, it changed by up to 0.77.

There is an exception. DeepSeek-V4 stores one shared entry as key and value, so its values come out turned. It repairs this by [turning the answer back](deepseek-6-v4-and-v4-1.md#the-window-and-why-it-is-needed), and then only the distance is left again.

{{SK:a5_values|In short: the turn helps to decide who is heard. What is said stays as it is.}}

## Pictures and video: three places at once

A picture has rows and columns. Give its patches one running number, and the patch just below another one is suddenly 30 places away. So Qwen2-VL (2024) gives each patch **three** numbers: time, row and column. The pairs of each head are cut into three groups, and each group turns by its own number:

<!--EQ: M-RoPE | Turns three groups of pairs by time, row and column, so a score can depend on the distance in each direction.-->
$$
\begin{gathered}
R_{(t,h,w)} =
\begin{pmatrix}
R_t^{(1)} & & \\ & R_h^{(2)} & \\ & & R_w^{(3)}
\end{pmatrix} \\[6pt]
\text{score} = \sum_{g} q^{(g)} \cdot R^{(g)}_{\Delta_g}\, k^{(g)}
\end{gathered}
$$

$$t$$, $$h$$ and $$w$$ are the frame, the row and the column. $$q^{(g)}$$ is the part of the query in group $$g$$, and $$\Delta_g$$ is the distance in that direction. The 64 pairs of a head are split into 16, 24 and 24.

By hand, a text with one picture of 2 × 3 patches. "Look" stands at (0, 0, 0). (The patches are counted after the merging of 2 × 2 neighbours.) They all have the time 1, the rows 1 and 2, and the columns 1, 2 and 3. So the last patch is (1, 2, 3). The next word takes the largest number plus one: (4, 4, 4). Its three numbers are equal, and then this is exactly the normal RoPE. Text needs no special case.

{{SK:a5_grid|In short: a patch knows its row and its column. Six patches move the counter by only three. They still fill six entries of the KV cache.}}

> [!PAPER] Wang et al. (2024), Qwen2-VL · Section 2.1 · page 5, Figure 3
> [![Figure 3 of the Qwen2-VL report: three video frames with a position of time, row and column in each patch, followed by words whose three numbers are equal](/img/attention/papers/p5-qwen2vl-figure3.png)](/img/attention/papers/p5-qwen2vl-figure3.png)
>
> **What it says:** M-RoPE splits the rotation into a temporal, a height and a width part, and so it models the places "of text, images, and video".
>
> **What it means:**
>
> Follow the numbers in the figure. The video ends with the largest number 3, and the text starts at (4, 4, 4). In their tests with a language model of 1.5B, this raised a video benchmark (NextQA) from 43.9 to 46.0. An image benchmark (RealWorldQA) fell from 54.5 to 53.7.

Qwen3-VL (2025) mixes the groups. In the first version, time had only the fast pairs and the columns only the slow ones. Now the three directions take turns along the pairs, so each gets fast and slow ones.

## What RoPE does not solve

- **It is not free of the trained length.** The formula works for any place, but the slow pairs then reach angles that the model never saw. [The next page](attention-longer-than-trained.md) shows what happens and how to repair it.
- **It clashes with compressed keys.** DeepSeek's MLA stores one short note for each word, and a turn in the middle blocks its shortcut. That is why [MLA needs a second key](attention-mla-position-key.md).

It costs little: no weights, and two products and one sum for each number of a query or key. The turned keys go into the KV cache, so each key is turned only once.

## Summary

- RoPE cuts a query and a key into pairs and turns each pair by place × speed.
- Of the places, the score then holds only the distance, because $$R_m^\top R_n = R_{n-m}$$. Two words that are two places apart gave 6.83 at places 1 and 3, and again at 7 and 9.
- Each pair has its own speed. Fast pairs build heads for near words, and slow pairs leave room for meaning.
- The base grew from 10,000 to 10,000,000, so that more pairs stay clear in long texts.
- The fast form needs no matrix, and it reproduces all 336 heads of a real model.
- The values are not turned, because there the absolute place would not cancel.
- **M-RoPE** gives each patch of a picture a time, a row and a column. For text it is the normal RoPE.

The full proof, with all its steps, is on [the maths page about position](attention-maths-position.md).

<details>
<summary>Run it yourself</summary>

Everything on this page comes from [`code/attention/part5_rope.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part5_rope.py). It runs on a CPU.

```bash
pip install torch transformers datasets
python part5_rope.py
```

</details>

**Next:** [Longer than it was trained for](attention-longer-than-trained.md) asks what happens when the text is longer than every text in the training.

## References

1. J. Su et al. [*RoFormer: Enhanced Transformer with Rotary Position Embedding*](https://arxiv.org/abs/2104.09864). 2021.
2. F. Barbero et al. [*Round and Round We Go! What makes Rotary Positional Encodings useful?*](https://arxiv.org/abs/2410.06205). 2024.
3. A. Yang et al. [*Qwen2.5 Technical Report*](https://arxiv.org/abs/2412.15115). 2024.
4. P. Wang et al. [*Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution*](https://arxiv.org/abs/2409.12191). 2024.
5. S. Bai et al. [*Qwen3-VL Technical Report*](https://arxiv.org/abs/2511.21631). 2025.
6. Llama Team. [*The Llama 3 Herd of Models*](https://arxiv.org/abs/2407.21783). 2024.
7. Config files on Hugging Face, read on 1 January 2027: [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/config.json), [Qwen3-Next-80B-A3B](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json), [Qwen3-VL-8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/main/config.json), [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json).

<!--PAGE
slug: attention-longer-than-trained
title: "Longer Than It Was Trained For: Interpolation, NTK and YaRN"
description: "How a model trained on 8,000 tokens learns to read 128,000, and what breaks without help."
-->

Llama 3.1 was first trained on texts of up to 8,192 tokens, and it now reads 131,072. DeepSeek-V3 went from 4,096 to 131,072. Nobody trained these models from the start on books of that length, because that would cost far too much. Instead, the makers changed **the speed of the clock hands** in RoPE, and then trained a little more.

Without that change, a model can fail badly. Chen and others gave LLaMA 7B texts longer than its 2,048 tokens, and its perplexity went above 1,000. (Lower is better. [The equation](attention-3-sliding-window-sparse.md#attention-sinks-strike-again-a-real-experiment) is on another page.)

This page builds on [RoPE](attention-rope.md#many-pairs-many-speeds): each pair of numbers in a query and a key turns at its own speed.

> [!TIP] The whole idea in one minute
> A longer text turns the slow pairs to angles that the model never saw in training. The repair is to turn them more slowly, so that a long text fits into the old angles. **Position interpolation** slows all pairs by the same factor, and the order of near words gets blurred. **NTK-aware scaling** slows the slowest pair by the full factor, the fastest not at all, and the others step by step. **YaRN** decides by counting turns, and it also makes the scores a bit sharper. Many large open models use one of these. None of them makes a model *use* a long text well.

## What breaks

Take the small example that we use on this page: 8 numbers, so 4 pairs, with the base 10,000. The model was trained on 256 places. Count how many turns each pair makes in that range:

$$
\text{turns}_i = \frac{L\,\theta_i}{2\pi}, \qquad L = 256
$$

$$\theta_i$$ is the speed of pair $$i$$, in radians for each place. $$L$$ is the trained length.

| Pair | Speed | Turns in 256 places |
|---|---|---|
| 1 | 1 | 40.74 |
| 2 | 0.1 | 4.07 |
| 3 | 0.01 | 0.41 |
| 4 | 0.001 | 0.04 |

Pairs 1 and 2 went all the way round, many times. They have met angles all around the circle. Between two words, pair 3 only met angles from 0° to 146°, and pair 4 from 0° to 15°. Now give the model 1,024 places. Pair 3 goes on to 586°, more than a full turn. The model never learned what those angles mean.

Near words are still fine, because a score sees only the angle *between* query and key. The trouble starts with pairs of words that stand further apart than in any training text.

{{SK:a5_beyond|In short: a fast pair has no new angles to meet. A slow pair meets angles that it never saw, and its part of the score can be large and wrong.}}

How bad is it in practice? LLaMA 7B has the base 10,000, and it failed with a perplexity above 1,000. I gave Qwen2.5-0.5B one text of 65,536 tokens, twice its trained length. Its base is 1,000,000:

{{FIG:p5_far|Perplexity of Qwen2.5-0.5B along one text of 65,536 tokens from WikiText-103. The curve goes up and down with the text itself, so compare the three lines at the same place.}}

Unchanged, it did **not** break. The likely reason is the large base, because its slowest pairs hardly move even in twice the length. YaRN helped a bit in the last quarter, with 14.9 against 16.1 and 10.0 against 10.9. The line near 40 is the next method.

## Position interpolation: squeeze the places

In 2023, Chen and others proposed the simplest repair. A tape of 1,024 places must fit into 256, so divide every place by 4:

<!--EQ: Position interpolation | Squeezes a long text into the places that the model knows, by slowing every pair by the same factor.-->
$$
\begin{gathered}
m \;\to\; \frac{m}{s} \quad \text{or, the same thing,} \quad \theta_i' = \frac{\theta_i}{s} \\[4pt]
s = \frac{L'}{L}
\end{gathered}
$$

$$m$$ is a place and $$s$$ is the stretch. $$L'$$ is the new length and $$L$$ the trained one. By hand: with $$s = 1024/256 = 4$$, word 1,000 stands at place 250. That is inside the known range, so no slow pair goes beyond the angles it knows.

{{SK:a5_squeeze|In short: all words move closer together. Nothing falls outside, but two neighbours are now only a quarter of a step apart.}}

> [!PAPER] Chen et al. (2023), Extending Context Window of Large Language Models via Position Interpolation · Section 1 · page 2, Figure 1
> [![Figure 1 of the position interpolation paper: normal positions, extrapolation beyond the trained range, and interpolation that places twice as many dots inside the trained range](/img/attention/papers/p5-pi-figure1.png)](/img/attention/papers/p5-pi-figure1.png)
>
> **What it says:** The upper row shows a model at twice its length without any change: half of the dots lie in a region it never saw. The lower row downscales the places, so all dots lie in the known range.
>
> **What it means:**
>
> Some more training is still needed, because steps of a quarter are new too. In a search test, LLaMA 7B found a hidden number across 32,768 tokens after only 200 steps. The same model without the squeeze reached just 2,560 after 10,000 steps.

The cost is at the fast pairs. Pair 1 turned by 57° between two neighbours, and now it turns by only 14°. The heads that look at "the word just before" need exactly this difference, as [the test on Qwen](attention-rope.md#which-pairs-does-a-head-use) showed. This probably explains the figure above. With $$s = 2$$ and no more training, interpolation made the perplexity of Qwen 2.9 to 4.5 times higher, block by block.

## NTK-aware scaling: slow the slow ones more

Shortly after, a user of the forum Reddit, bloc97, found a better way: change the **base**, and not the places. (The name comes from a theory about how networks learn fast patterns, the neural tangent kernel.)

<!--EQ: NTK-aware scaling | Slows the slowest pair by the full factor and leaves the fastest pair alone, with one change of the base.-->
$$
b' = b \cdot s^{\,d/(d-2)}
$$

$$b$$ is the old base, $$s$$ is the stretch, and $$d$$ counts the numbers that turn in each head. The odd exponent makes the last pair exactly $$s$$ times slower. Put $$b'$$ into the speeds, and pair $$i$$ becomes slower by:

$$
\frac{\theta_i}{\theta_i'} = s^{\,2(i-1)/(d-2)}
$$

That is 1 for the first pair and $$s$$ for the last one. In the example, $$b' = 10000 \times 4^{8/6} = 63{,}496$$, and the four pairs become slower by 1, 1.59, 2.52 and 4.

Here is the weak point. Pair 3 needed the full factor 4, because it had seen less than half a turn. It gets only 2.52, so it still runs into new angles: 0.41 × 4 ÷ 2.52 = 0.65 turns.

The **dynamic** form does not fix $$s$$ before. In the version of the YaRN paper, it uses the length $$\ell$$ of the text so far, $$s = \max(1, \ell / L)$$. A short text is read exactly as in training, and the pairs slow down only when the text grows. Then the old keys must turn again at each change, so it is easiest to store the keys from before the turn.

## YaRN: count the turns, then decide

YaRN (Peng et al., 2023) asks: **how many turns did this pair make in the training?**

- More than 32 turns: a fast pair. It has met every kind of angle. Leave it alone.
- Less than 1 turn: a slow pair. Every longer text brings new angles. Slow it by the full factor.
- In between: mix the two speeds.

<!--EQ: YaRN, the speeds | Keeps the fast pairs, slows the slow pairs, and mixes in between, by the number of turns in the training.-->
$$
\begin{gathered}
\gamma_i = \operatorname{clip}\!\left(\frac{\text{turns}_i - \alpha}{\beta - \alpha},\, 0,\, 1\right) \\[4pt]
\theta_i' = (1 - \gamma_i)\,\frac{\theta_i}{s} + \gamma_i\,\theta_i
\end{gathered}
$$

$$\gamma_i$$ is the share of the old speed that pair $$i$$ keeps. Clip means: not below 0 and not above 1. $$\alpha = 1$$ and $$\beta = 32$$ are the limits that worked well for LLaMA models. Other models can use others.

Work it out for pair 2, which made 4.07 turns. Its share is $$\gamma = (4.07 - 1)/(32 - 1) = 0.099$$. Its new speed is 0.901 × 0.1/4 + 0.099 × 0.1 = 0.0225 + 0.0099 = **0.0324**, so it is 3.08 times slower. Now compare all methods, for a text 4 times longer:

| Pair | Turns in training | Interpolation | NTK-aware | YaRN |
|---|---|---|---|---|
| 1 | 40.74 | 4× slower | 1× | **1×** |
| 2 | 4.07 | 4× | 1.59× | **3.08×** |
| 3 | 0.41 | 4× | 2.52× | **4×** |
| 4 | 0.04 | 4× | 4× | **4×** |

{{SCENE:attn_stretch|Four pairs of a model trained on 256 places read 1,024. “None”: the slow hands leave the angles they know. “All equal” is position interpolation: nothing leaves, but the fast hand takes small steps. “By parts” is the rule of YaRN: the slow hands slow down, and the fast hand keeps its step.}}

{{SK:a5_ramp|In short: fast pairs keep their speed, slow pairs take the full factor, and a ramp joins the two.}}

On a real model the same rule looks like this:

{{FIG:p5_slower|How much each pair is slowed for a text 40 times longer, with the settings of DeepSeek-V3 (32 pairs, base 10,000, trained on 4,096 tokens). YaRN leaves 11 pairs untouched, slows 9 fully, and mixes the 12 in between.}}

> [!PAPER] Peng et al. (2023), YaRN · Section 3.2 · page 5
> [![The ramp function gamma of the YaRN paper with the limits alpha and beta, and the recommended values 1 and 32 highlighted](/img/attention/papers/p5-yarn-rule.png)](/img/attention/papers/p5-yarn-rule.png)
>
> **What it says:** The ramp $$\gamma$$ is 0 below $$\alpha$$, 1 above $$\beta$$, and straight in between. The limits "should be tuned on a case-by-case basis", and α = 1 and β = 32 are good values "for the Llama family of models".
>
> **What it means:**
>
> The paper measures the ramp in turns. The published code, and most libraries after it, draw it straight over the *number of the pair* instead. Our pair 2 would then be only 1.6 times slower, and not 3.08 times. With the settings of DeepSeek-V3, the two versions differ by up to 77% in the middle pairs. The figure above shows the version of the code. Use the version that the model was trained with.

### The temperature on the scores

YaRN changes one more thing. In a longer text, more words compete for the same 100% of attention, and the shares can become flat. So YaRN multiplies all scores by a number a bit above 1, which makes the winners stronger:

<!--EQ: YaRN, the temperature | Makes the softmax a little sharper in longer texts, where more words compete.-->
$$
a_j = \operatorname{softmax}_j\!\left( t_s^{\,2}\;\frac{q \cdot k_j}{\sqrt{d_k}} \right), \qquad t_s = 0.1 \ln s + 1
$$

$$a_j$$ is the share of word $$j$$, and $$d_k$$ counts all numbers of the key, not only the turning ones.
The code multiplies the query and the key by $$t_s$$, so the score gets $$t_s$$ twice. For $$s = 4$$, $$t_s = 1.139$$ and $$t_s^2 = 1.296$$. Two scores of 2 and 1 had the shares 0.73 and 0.27. They become 2.59 and 1.30, with the shares **0.79** and 0.21. The 0.1 comes from a fit to measurements, not from a proof.

## Which one works?

The YaRN paper compared them on LLaMA 7B, trained on 2,048 tokens and stretched 8 times, with no more training:

| Method | Perplexity at 2,048 tokens | At 16,384 tokens |
|---|---|---|
| Unchanged model | 4.05 | – |
| Interpolation | above 10 | above 10 |
| NTK-aware | 4.64 | above 10 |
| YaRN without the temperature | 4.98 | 5.79 |
| YaRN | 4.37 | **3.33** |

After 400 more training steps, for 16 times the length, YaRN is best again. At 32,768 tokens it has 2.77, against 3.57 for interpolation and 8.49 for NTK-aware scaling.

I tried the same on the small model of [the first position page](attention-position-before-rope.md#five-small-models-one-difference). It learned RoPE on 256 bytes and now reads 2,048:

{{FIG:p5_stretch|Perplexity for each byte of a small RoPE model, trained on 256 bytes and stretched 8 times without more training. Mean of 48 pieces of 2,048 bytes from WikiText-103.}}

Interpolation broke it at every place, near 30. This model reads letter by letter, so it probably lives from the order of neighbours. NTK-aware scaling was best from place 256 to 1,280, and then YaRN was. YaRN stayed flat near 6, but it made the first 256 bytes worse, from 4.1 to 6.1.

Then I trained for only 100 more steps on long pieces. YaRN went to 4.1 at the end of the text. The model with *unchanged* speeds did just as well, and interpolation was still at 8.3. So in a case as small as this one, a little training did more than the formula.

**LongRoPE** (Ding et al., 2024) drops the formula. A search tries many factors, one for each pair, and keeps those with the lowest perplexity. It also leaves the first places of a text unsqueezed. The authors reached 2 million tokens. Microsoft's Phi-3-mini-128k has such a list of 48 factors in its config file.

## What real models use

These settings are in the config files of the models (read on 1 January 2027):

| Model | Base | Method | Reference length $$L$$ | Longest text |
|---|---|---|---|---|
| Llama 3.1 8B | 500,000 | own ramp, factor 8, limits 1 and 4 turns | 8,192 | 131,072 |
| DeepSeek-V3 | 10,000 | YaRN, factor 40 | 4,096 | 131,072 |
| DeepSeek-V4-Flash | 160,000 | YaRN, factor 16 | 65,536 | 1,048,576 |
| Kimi K2 | 50,000 | YaRN, factor 32, both limits 1 | 4,096 | 131,072 |
| gpt-oss-20b | 150,000 | YaRN, factor 32 | 4,096 | 131,072 |
| Qwen2.5-7B-Instruct | 1,000,000 | optional YaRN, factor 4 | 32,768 | 131,072 |
| Gemma 3, 4B and larger | 1,000,000 | interpolation, factor 8, in global layers | 32,768 | 131,072 |
| Qwen3-Next | 10,000,000 | none, a large base | – | 262,144 |

Llama's rule is YaRN's ramp with other limits: a pair with more than 4 turns stays as it is. Of its 64 pairs, 29 are untouched, 6 are mixed and 29 are slowed 8 times. It has no temperature. Kimi sets both limits to 1, so there is no ramp: 20 pairs keep their speed and 12 get the full factor.

The factor need not be the ratio of the lengths. Llama 3.1 reads 16 times more with a factor of 8. And one model can use two bases: the layers of DeepSeek-V4-Flash and Gemma 3 that see only a window of near words keep 10,000, without any stretch.

So there are two schools. One keeps a small base and stretches it. The other raises the base and trains on long texts. Qwen2.5 began with 4,096 tokens and the base 10,000. At the end of the pre-training, both went up, to 32,768 and 1,000,000. Both end with the same thing, many slow pairs. And YaRN is not free on short texts, as the page of Qwen2.5 warns. On pieces of 2,048 tokens, YaRN with the factor 4 raised the perplexity of Qwen2.5-0.5B from 12.7 to 13.2. Interpolation raised it to 135.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · Section 4.3 · page 23
> [![Section 4.3 of the DeepSeek-V3 report on long context extension with YaRN, in two phases of 1,000 steps](/img/attention/papers/p5-deepseek-long.png)](/img/attention/papers/p5-deepseek-long.png)
>
> **What it says:** After the pre-training, "two additional training phases, each comprising 1000 steps", took the model from 4K to 32K and then to 128K. YaRN is applied only to the small position key.
>
> **What it means:**
>
> [MLA keeps a separate key for the position](attention-mla-position-key.md), and YaRN changes only the speeds of that key and its query.

## What no position method solves

A model can read 128,000 tokens without errors in its positions, and still miss the one line you need. Liu and others tested this in 2023. They gave a model a question and 20 documents, and only one held the answer. Then they moved that document.

{{SK:a5_u|In short: GPT-3.5-Turbo found the answer best when it came first, and well when it came last. In the middle it did worse than with no documents at all.}}

> [!PAPER] Liu et al. (2023), Lost in the Middle · Section 1 · page 1, Figure 1
> [![Figure 1 of Lost in the Middle: a U-shaped curve of accuracy against the position of the document with the answer](/img/attention/papers/p5-lost-figure1.png)](/img/attention/papers/p5-lost-figure1.png)
>
> **What it says:** "Changing the location of relevant information [...] results in a U-shaped performance curve": better at the beginning or the end, worse in the middle.
>
> **What it means:**
>
> With 20 documents the accuracy was 75.8% for the first place, 53.8% for the tenth and 63.2% for the last. Without any document it was 56.1%. A version of the model with four times the limit gave nearly the same: 75.7%, 54.1% and 63.1%. So more room did not help.

You can see it on a laptop. I gave Qwen2.5-1.5B-Instruct 140 lines with random keys and values, about 2,600 tokens, and asked for one value. Each place had 40 tries:

{{FIG:p5_middle|Share of correct answers by the line that held the answer. The same 40 lists were used for each place, and only the line with the answer moved.}}

It was right in 92.5% of the tries for line 1, in 67.5% for line 94 and in 85% for the last line. This model can read 32,768 tokens, so the length was never the problem.

So two questions are different. "Can it read that far?" is mostly about angles. "Does it use what it read?" is another question, and a long context window in a product sheet answers only the first.

## A new idea: drop the positions

In December 2025, Gelberg and others used RoPE only as a tool for training. Their models learn faster with RoPE than without positions. So they train with RoPE, then **remove it**, and train a short time more at the old length. They call this DroPE. No pair is left that could meet a new angle. The mask still gives [a hint about the order](attention-position-before-rope.md#no-position-at-all).

> [!PAPER] Gelberg et al. (2025), Extending the Context of Pretrained LLMs by Dropping Their Positional Embeddings · page 10, Table 2
> [![Table 2 of the DroPE paper with the long-context scores of SmolLM under different methods](/img/attention/papers/p5-drope-table.png)](/img/attention/papers/p5-drope-table.png)
>
> **What it says:** On SmolLM with 360 million weights, the mean score on long tasks is 2.98 for the unchanged model, 19.94 with YaRN and 30.52 with DroPE.
>
> **What it means:**
>
> The extra training was 5% to 20% of the original one, and the other methods had none. For Llama 2 7B it was 20 billion tokens, about 1% (the paper says 0.5%). There the mean of three tasks was 26.1, against 21.9 for the best RoPE scaling. This is one paper, so wait for more tests. But large models already go in this direction: Llama 4 and SmolLM3 leave RoPE out of every fourth layer, and [Kimi Linear](attention-hybrid-models.md) uses no positions in its full attention layers.

Three papers of 2026 stay with RoPE. **CoPE** (February) fades out the slowest pairs softly, and reports gains up to 256,000 tokens. **MrRoPE** (January) reports more than 85% recall at 128,000 tokens in a search test, without more training. **Jet-Long** (July) keeps the exact RoPE in a window of near words and rescales only the far ones. It reports 2 to 5 points more than its best rival on a long-text test with Qwen3. I read only the abstracts of these three, and I tested none.

## Summary

- Beyond the trained length, the **slow** pairs meet new angles. The fast pairs went all around already.
- **Interpolation** slows all pairs by $$s$$. It is safe for far words and blurs near ones.
- **NTK-aware** scaling changes the base. It keeps the fastest pair, but the middle pairs still meet new angles.
- **YaRN** counts turns: many turns keep, less than one slow fully, mix in between. It also multiplies the scores by $$(0.1 \ln s + 1)^2$$.
- DeepSeek, Kimi and gpt-oss use YaRN, Llama 3.1 has its own ramp, and Qwen takes a large base with optional YaRN.
- A model that *reads* a long text does not always *use* it. The middle is the weak place.

<details>
<summary>Run it yourself</summary>

The speeds and the tests with Qwen come from [`code/attention/part5_long.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part5_long.py), and the small model from [`part5_tiny.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part5_tiny.py). My speeds agree with the `transformers` library for Llama 3.1, DeepSeek-V3 and gpt-oss, up to rounding.

```bash
pip install torch transformers datasets
python part5_long.py tables       # the speeds of every method, for the example and for real models
python part5_long.py far yarn     # Qwen2.5-0.5B on 65,536 tokens: none, pi or yarn
python part5_long.py middle       # the answer in the first, the middle and the last line
python part5_tiny.py train rope && python part5_tiny.py stretch
```

</details>

**Next:** position is solved well enough to read long texts. Now the memory becomes the problem, because every word leaves a key and a value behind. [Sharing keys and values](attention-2-mqa-gqa-mla.md) makes that store smaller.

## References

1. S. Chen et al. [*Extending Context Window of Large Language Models via Position Interpolation*](https://arxiv.org/abs/2306.15595). 2023.
2. B. Peng et al. [*YaRN: Efficient Context Window Extension of Large Language Models*](https://arxiv.org/abs/2309.00071). 2023. It also describes NTK-aware and dynamic NTK scaling.
3. Y. Ding et al. [*LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens*](https://arxiv.org/abs/2402.13753). 2024.
4. Llama Team. [*The Llama 3 Herd of Models*](https://arxiv.org/abs/2407.21783). 2024. The scaling rule is in [Meta's code](https://github.com/meta-llama/llama-models/blob/main/models/llama3/model.py).
5. DeepSeek-AI. [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437). 2024.
6. N. F. Liu et al. [*Lost in the Middle: How Language Models Use Long Contexts*](https://arxiv.org/abs/2307.03172). 2023.
7. Y. Gelberg et al. [*Extending the Context of Pretrained LLMs by Dropping Their Positional Embeddings*](https://arxiv.org/abs/2512.12167). 2025.
8. New in 2026: [*CoPE*](https://arxiv.org/abs/2602.05258), [*MrRoPE*](https://arxiv.org/abs/2601.22181), [*Jet-Long*](https://arxiv.org/abs/2607.07740).
9. Config files on Hugging Face: [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json), [Kimi K2](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/main/config.json), [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json), [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), [Phi-3-mini-128k](https://huggingface.co/microsoft/Phi-3-mini-128k-instruct/blob/main/config.json).
