---
title: "Training: Data, Schedule, Adam and Regularization"
description: "How the Transformer was trained: the data, the batches, eight GPUs for twelve hours, Adam with a warm-up learning rate, dropout and label smoothing. We write each rule in Python, check it against PyTorch, and train a tiny Transformer step by step."
part: 5
covers: "§5, Eq. 3"
date: 2026-10-18
tags: [transformer, attention, training, adam, learning-rate, label-smoothing, dropout]
---

A good network can still fail if you train it badly. Section 5 of the paper is one page long, and each line of it is a choice that made the Transformer train fast and well.

## The training regime {§5}

Parts 2 to 4 described the machine. This part describes how the machine learned. The section has four short pieces: the data, the hardware, the optimizer and the regularization. We read them in order.

> [!DEFINITION] Training step
> One update of the weights. The model reads one batch of examples, measures its error with a loss, computes the gradient of that loss, and changes every weight a little. A training run is many thousands of steps.

## The data {§5.1}

> [!PAPER] · §5.1
> [![Section 5.1 of the paper: training on WMT 2014 English-German with about 4.5 million sentence pairs, byte-pair encoding with a shared vocabulary of about 37000 tokens, and WMT 2014 English-French with 36M sentences and a 32000 word-piece vocabulary](/img/papers/transformer/p5-data.png)](/img/papers/transformer/p5-data.png)
>
> **What it says:** "We trained on the standard WMT 2014 English-German dataset consisting of about 4.5 million sentence pairs. Sentences were encoded using byte-pair encoding, which has a shared source-target vocabulary of about 37000 tokens." For English-French they used "36M sentences" and "a 32000 word-piece vocabulary".
>
> **What it means:**
>
> A sentence pair is one English sentence and its German translation, written by a human. WMT is a yearly translation competition, and its 2014 data is a fixed test bench. Every team trains and tests on the same sentences, so the scores in Part 6 compare like with like.
>
> The model does not read words. It reads tokens, and byte-pair encoding decides what a token is. Frequent words stay whole. Rare words break into frequent pieces, so the model never meets a word that it cannot write. The box below shows how.
>
> The key word is "shared". English and German use one vocabulary of about 37,000 tokens. Many pieces are the same in both languages: names, numbers, "Hotel", "Computer". With one shared list, the encoder input and the decoder output can use the same embedding table. Part 2 showed that the paper ties these weights; this sentence is what makes that possible.

> [!DEFINITION] Byte-pair encoding (BPE)
> A way to build a vocabulary from data. Start with single characters. Find the pair of symbols that occurs most often, for example "t" + "h", and join it into one new symbol "th". Repeat until the vocabulary has the size you want. A frequent word ends as one token; a rare word stays as a few pieces. Word-piece, used for French, is a close cousin of the same idea.

The released model that we use in this series, Helsinki-NLP/opus-mt-en-de, has the paper's base shapes but a different vocabulary. It splits text with SentencePiece into 58,101 tokens. Our test sentence becomes these German pieces: `▁Matt` + `e` for "Matte" (mat), and whole tokens for "Katze", "saß" and "müde". The `▁` sign marks the start of a word.

## Batches of similar length {§5.1}

> [!PAPER] · §5.1
> [![The end of Section 5.1: sentence pairs were batched together by approximate sequence length, and each batch had approximately 25000 source tokens and 25000 target tokens](/img/papers/transformer/p5-batching.png)](/img/papers/transformer/p5-batching.png)
>
> **What it says:** "Sentence pairs were batched together by approximate sequence length. Each training batch contained a set of sentence pairs containing approximately 25000 source tokens and 25000 target tokens."
>
> **What it means:**
>
> A GPU works on a rectangle of numbers. A batch is a stack of sentences, one per row, and every row must have the same length. Short rows are filled with a padding token that carries no meaning. The GPU still computes on the padding, so each padding token is wasted work.
>
> Think of packing books on shelves of equal height. If you mix tall atlases with small paperbacks, much of each shelf is air. If you put the atlases together and the paperbacks together, the shelves are almost full. Sorting sentences "by approximate sequence length" does the same thing.
>
> Note the unit of the batch size. It counts tokens, not sentences. A batch of short sentences holds many of them, and a batch of long sentences holds few. Each step then sees about the same amount of text, so each step costs about the same time.

We tested this with the Marian tokenizer on the text of the paper itself. Its first ten pages give 213 sentences, with 6,722 tokens. A sentence has 31.6 tokens on average, from 8 to 102. We packed them into batches of at most 600 slots (rows × longest row), once in random order and once sorted by length.

```text
random order     :  23 batches of <= 600 slots, real tokens 6722, slots 12456, padding 46.0%
sorted by length :  13 batches of <= 600 slots, real tokens 6722, slots 7280, padding 7.7%
```

In random order, almost half of the GPU's work is padding. Sorted by length, the waste falls to 7.7%, and the same text needs 13 batches instead of 23. At our mean length, a batch of 25,000 tokens would hold about 792 sentences. This is our own corpus and our own batch size. On WMT data the exact numbers will differ, but the gap will stay large.

### Batching and padding masks in code

Padding has a second problem, and it is worse than wasted work. Attention mixes every token with every other token. If the padding tokens take part, the output of a real word changes when you add padding next to it. So each batch carries a **padding mask** that tells the attention which positions to ignore.

> [!DEFINITION] Padding mask
> A table of 1s and 0s with the same shape as the batch. 1 marks a real token, 0 marks padding. Inside attention, the score of every padding key is set to minus infinity before the softmax, so its weight becomes exactly 0. The loss also skips the padding positions.

**Method 1: from scratch.** The first function sorts the sentences by length and fills each batch until it would pass a budget of slots. The second function turns rows of different lengths into one rectangle and builds the mask at the same time.

```python
def make_batches(token_lists, max_tokens):
    """Sort by length, then fill each batch until rows x longest row would pass max_tokens."""
    order = sorted(range(len(token_lists)), key=lambda i: len(token_lists[i]))
    batches, cur = [], []
    for i in order:
        longest = max(len(token_lists[j]) for j in cur + [i])
        if cur and longest * (len(cur) + 1) > max_tokens:
            batches.append(cur)
            cur = []
        cur.append(i)
    batches.append(cur)
    return batches


def pad_and_mask(rows, pad_id):
    """Rows of different lengths -> one rectangle of ids and a mask (1 = real token, 0 = padding)."""
    n = max(len(r) for r in rows)
    ids = torch.full((len(rows), n), pad_id)                   # (batch, n), all padding
    mask = torch.zeros((len(rows), n), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r)                         # real tokens on the left
        mask[i, :len(r)] = 1
    return ids, mask
```

We gave it eight sentences from the abstract and the introduction of the paper, with a budget of 48 slots per batch:

```text
lengths in tokens: [7, 19, 9, 17, 8, 12, 22, 16]
batch of sentences [0, 4, 2, 5]: shape (4, 12), real tokens 36, padding 12
batch of sentences [7, 3]: shape (2, 17), real tokens 33, padding 1
batch of sentences [1, 6]: shape (2, 22), real tokens 41, padding 3
one batch of all 8 in the given order would hold 66 padding tokens; the sorted batches hold 16
```

The four short sentences travel together, and so do the two longest ones. The batch size in sentences changes from 4 to 2, but the size in slots stays near the budget. That is the paper's "25000 source tokens" rule at a small scale.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tf_shelf"></div><figcaption>The eight sentences of the example, one row for each. Amber places are padding that the GPU works on for nothing. Press "Sorted" and watch the rows regroup into three batches: 66 padding tokens become 16.</figcaption></figure>

**Method 2: with the library.** The tokenizer can pad a list of sentences and build the mask itself. We padded the last batch both ways and compared the tensors:

```text
last batch: our ids == tokenizer ids: True, our mask == tokenizer mask: True
```

Now the reason for the mask. We ran the Marian encoder on sentence 1 alone, and then inside its padded batch, with and without the mask. The first 19 output vectors should not depend on the 3 padding tokens after them.

```python
with torch.no_grad():
    enc = model.get_encoder()
    alone = enc(input_ids=torch.tensor([ids_list[short]])).last_hidden_state[0]
    with_mask = enc(input_ids=ids, attention_mask=mask).last_hidden_state[k, :n_real]
    no_mask = enc(input_ids=ids).last_hidden_state[k, :n_real]
```

```text
sentence 1 (19 tokens, padded to 22): encoder output alone vs in the batch
  with the padding mask   : max abs difference 1.4e-06
  without the padding mask: max abs difference 0.44
```

With the mask, the sentence gets the same vectors as when it is alone; 0.0000014 is rounding. Without the mask, the vectors change by up to 0.44, because the real words attend to the padding. A model trained like that would translate the same sentence differently in different batches.

## Eight GPUs, twelve hours {§5.2}

> [!PAPER] · §5.2
> [![Section 5.2 of the paper: one machine with 8 NVIDIA P100 GPUs, about 0.4 seconds per step for the base model, 100,000 steps or 12 hours, and 300,000 steps or 3.5 days for the big model at 1.0 seconds per step](/img/papers/transformer/p5-hardware.png)](/img/papers/transformer/p5-hardware.png)
>
> **What it says:** "We trained our models on one machine with 8 NVIDIA P100 GPUs." The base model took "about 0.4 seconds" per step, for "100,000 steps or 12 hours". The big model took 1.0 seconds per step, for "300,000 steps (3.5 days)".
>
> **What it means:**
>
> This is the headline of the paper in numbers. In 2017, the best translation systems trained for many days or weeks on many GPUs. The base Transformer beat most of them after half a day on one machine. Part 4 explained why. Attention has no chain of steps through time, so the GPU works on all the tokens of a batch at once.
>
> Check the arithmetic. 100,000 steps × 0.4 seconds = 40,000 seconds, which is 11.1 hours. The paper rounds this to 12 hours; the extra time is likely spent on saving checkpoints and other work. For the big model, 300,000 × 1.0 seconds = 300,000 seconds = 3.47 days, the paper's 3.5 days.
>
> Each step reads about 25,000 source tokens, split over 8 GPUs, so each GPU gets about 3,125. Over 100,000 steps, the base model reads 2.5 billion source tokens. The big model reads 7.5 billion. The data set has 4.5 million sentence pairs, so the model reads the same sentences many times; each full pass is called an epoch.

The "big" model is the bottom line of Table 3, which Part 6 covers. It has d_model = 1024 instead of 512, 16 heads instead of 8, and a feed-forward size of 4096. Each step is 2.5 times slower, and it trains 3 times longer.

## The optimizer: Adam {§5.3}

> [!PAPER] · §5.3
> [![The first sentence of Section 5.3: the Adam optimizer with beta1 = 0.9, beta2 = 0.98 and epsilon = 10 to the minus 9](/img/papers/transformer/p5-adam.png)](/img/papers/transformer/p5-adam.png)
>
> **What it says:** "We used the Adam optimizer with β1 = 0.9, β2 = 0.98 and ϵ = 10⁻⁹."
>
> **What it means:**
>
> The gradient tells each weight which way is downhill. Plain gradient descent takes a step of the same scale for every weight: learning rate × gradient. That is a problem when some weights get huge gradients and others get tiny ones. One learning rate is too large for the first group and too small for the second.
>
> Adam gives each weight its own step size. It keeps two running averages for each weight: the mean of its recent gradients, and the mean of their squares. It divides the first by the square root of the second. A weight with steady large gradients and a weight with steady small gradients then both move by about one learning rate per step.
>
> The paper changes one default. Most code uses β2 = 0.999; the paper uses 0.98. We show below why that matters.

> [!DEFINITION] Learning rate
> The number that scales each weight update. Too small, and training is slow. Too large, and the updates overshoot and the loss jumps up or becomes "NaN" (not a number). Most training runs change the learning rate over time; that plan is the learning-rate schedule.

Here are the Adam rules for one weight θ with gradient g at step t:

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2
$$

$$
\hat m_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^t}, \qquad \theta_t = \theta_{t-1} - \text{lr}\cdot\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
$$

Read it left to right. The first line keeps two running means: $$m_t$$ for the gradient and $$v_t$$ for its square. The numbers $$\beta_1$$ and $$\beta_2$$ say how much of the old average to keep at each step. Both averages start at 0, so they are too small at first; dividing by $$1-\beta^t$$ corrects this ("bias correction"). The update divides the mean by the root of the mean square. $$\epsilon$$ only guards against a division by zero.

<figure class="fig sketch"><svg viewBox="0 0 600 370" role="img" aria-label="Adam keeps two running means of the gradient: its direction and its size. The step is the first divided by the root of the second."><path class="sk-f0" d="M26 122L130 122Q142 122 142 134L142 194Q142 206 130 206L26 206Q14 206 14 194L14 134Q14 122 26 122Z"/><path class="sk-l0" d="M23.8 120.6 C48.7 123, 67.7 122.7, 128.3 120.6 M25.4 121.8 C61.3 123, 99.4 123, 129.9 121.2 M130 122 C137.1 120.6, 141.7 125.7, 142.5 135.7 M130.7 122.6 C140.4 121.5, 142.5 125.7, 142.7 136.2 M142 135.9 C142.7 154.4, 143.3 171.2, 141.6 196 M141.3 134.1 C140.8 150.6, 142.1 165.5, 142.4 194.9 M142 194 C140.6 201.7, 137.1 205.9, 128.7 208.2 M143.3 194.6 C140.9 200.7, 135.5 207, 127.7 203.7 M130.2 205.5 C93.1 207.5, 52.5 205.8, 28.2 207.3 M129 207 C105.2 205.6, 79.2 206, 27 205.8 M26 206 C19.6 207.8, 16 201.5, 12.3 192.6 M27.5 204.3 C18.5 208.1, 13 203.1, 16.3 195.2 M13.6 195.7 C16.1 172.3, 15.7 156.1, 14.4 135.3 M13.5 192.9 C13.1 171, 13.6 149.9, 14.3 134.6 M14 134 C14.7 127.7, 18.5 120.4, 27.3 120 M14.8 135.6 C15.5 125.3, 18.8 122.8, 27.6 123.7 M26 122 C26 122, 26 122, 26 122 M26 122 C26 122, 26 122, 26 122"/><text class="sk-t sk-b" x="78" y="158" font-size="20" text-anchor="middle">gradient</text><text class="sk-t sk-cq" x="78" y="183.6" font-size="19.5" text-anchor="middle">now</text><path class="sk-f1" d="M208 32L398 32Q410 32 410 44L410 128Q410 140 398 140L208 140Q196 140 196 128L196 44Q196 32 208 32Z"/><path class="sk-l1" d="M208.9 33.9 C245.4 29.7, 285.7 30.6, 397.6 33.3 M207.8 31 C279 30.3, 348.6 31.9, 398.4 30.9 M398 32 C407.8 30.1, 410 34.7, 410.9 42.5 M397.8 32.4 C404.8 33.2, 408.8 36.7, 411.1 45.4 M410.3 42.1 C409 64.6, 410.3 84.6, 408 130 M410.3 44.3 C410.2 63, 409.5 80.1, 409 127.9 M410 128 C410.7 134, 404.6 142.1, 396.8 139.7 M411.1 126.5 C411.3 136.3, 405.7 140.1, 397.9 142 M396.6 140.4 C324.4 139.1, 249.5 140.9, 210.2 141.7 M398.6 141 C346.1 140.2, 291.9 139.8, 208 139.9 M208 140 C202.1 139.9, 198 133.9, 197.5 126.1 M206.3 138.4 C200.9 141.3, 195.9 136.9, 194.6 126.8 M194.6 126.5 C195.7 104.2, 196.5 78, 196.8 45.8 M196.2 127.5 C195.7 104.1, 195 81.1, 195.9 43.2 M196 44 C197.1 33.8, 201.6 31.1, 206.6 31.9 M197.2 44.9 C197.4 34.1, 199.1 30.4, 208 31.5 M208 32 C208 32, 208 32, 208 32 M208 32 C208 32, 208 32, 208 32"/><text class="sk-t sk-b" x="303" y="67.2" font-size="20" text-anchor="middle">mean m</text><text class="sk-t sk-cq" x="303" y="92.8" font-size="19.5" text-anchor="middle">which way</text><text class="sk-t sk-cq" x="303" y="118.4" font-size="19.5" text-anchor="middle">was it lately?</text><path class="sk-f2" d="M208 190L398 190Q410 190 410 202L410 286Q410 298 398 298L208 298Q196 298 196 286L196 202Q196 190 208 190Z"/><path class="sk-l2" d="M207.7 190.7 C247.2 188.8, 282.9 190.9, 398.9 189.5 M208.2 190.4 C282.5 189.5, 357.9 190.5, 398.9 190.9 M398 190 C406.1 192, 410.3 196.1, 411.3 201.7 M397 190.1 C406.2 187.9, 412.1 195.7, 411.6 202.7 M410.6 200.7 C411.4 232.2, 409.1 264.7, 410.8 288 M409 202.5 C409.7 233.7, 409.1 265.7, 409.9 284.9 M410 286 C408.3 294.8, 404.2 297.8, 396.9 299.6 M411 286.8 C408.6 295.9, 407.9 297.2, 400.1 299.3 M399.5 299.3 C357.1 299, 317.2 299.9, 210.2 295.8 M398 299 C339.7 297.1, 280.4 297.9, 207.1 298.1 M208 298 C198.3 296, 198 294.6, 196.4 288 M207.4 296.4 C201.4 298.5, 196.8 294.7, 196.1 287.5 M197.9 285.7 C193.3 263.6, 195.3 244.3, 197.2 199.9 M196.9 286.2 C196.5 253.2, 196.8 220.5, 195.5 202.1 M196 202 C197.5 192.4, 198.2 189.8, 208.4 191.8 M197.7 202.2 C197.2 196, 202.5 191.1, 206.4 192.2 M208 190 C208 190, 208 190, 208 190 M208 190 C208 190, 208 190, 208 190"/><text class="sk-t sk-b" x="303" y="225.2" font-size="20" text-anchor="middle">mean v</text><text class="sk-t sk-cq" x="303" y="250.8" font-size="19.5" text-anchor="middle">how large</text><text class="sk-t sk-cq" x="303" y="276.4" font-size="19.5" text-anchor="middle">was it lately?</text><path class="sk-l1" d="M144.4 149.6 C153 142.4, 163.6 131.3, 187.9 102.1 M146.6 149.6 C154.3 138.8, 164.2 128.4, 189.1 100.6"/><path class="sk-l1" d="M190.6 99.5 C189.8 102.9, 189.9 105.5, 187.4 112.9 M190.3 100.4 C189.7 103.4, 189.2 106.3, 187.5 112.9"/><path class="sk-l1" d="M190.1 100.6 C186.8 100.7, 184.7 102, 177.8 103.4 M189.7 100.1 C186.9 101.3, 183.7 102, 177.6 103.9"/><path class="sk-l2" d="M145.1 178.6 C154.1 187.5, 163.8 200.9, 191.9 233.2 M145.5 177.4 C157.2 193.9, 168.8 207.3, 190.5 231.8"/><path class="sk-l2" d="M189.2 231.8 C188.2 230.4, 184.4 230.9, 177.3 227.4 M190 232.3 C186 230.8, 182.8 229.4, 178.1 227.4"/><path class="sk-l2" d="M190.3 231.4 C189.4 230, 189.1 226.1, 188.2 219.9 M190.1 232 C189.6 228, 188.5 223.6, 187.9 218.9"/><path class="sk-f3" d="M474 110L574 110Q586 110 586 122L586 206Q586 218 574 218L474 218Q462 218 462 206L462 122Q462 110 474 110Z"/><path class="sk-l3 sk-hatch" d="M465.1 112.8 C465.1 112.8, 465.1 112.8, 465.1 112.8 M465.1 112.8 C465.1 112.8, 465.1 112.8, 465.1 112.8 M464.3 126.9 C469.1 122.8, 472.8 120.7, 476.4 112.5 M465 126.9 C466.9 124.6, 470.2 120.1, 478.1 112.7 M465.2 140.1 C471.8 136.1, 474.6 128.3, 489.2 112.8 M464.6 140.9 C472.7 130.3, 482.9 120.2, 488 113.3 M465.6 156 C477.3 138.8, 491 124.2, 500.2 112.8 M465.9 154.6 C477.3 141.9, 488.1 127.4, 501.1 112.8 M465.9 170 C476.6 157.5, 484.9 142.1, 510.7 111.1 M465 167.4 C475.8 156.2, 488.6 142.6, 512.5 112.3 M464.4 183.6 C481.3 164.1, 500.9 142.8, 526 115 M465.8 181.9 C481.6 162.9, 497.6 144.7, 524.1 112.5 M465 196.9 C478.4 180.7, 497 160.9, 536.2 111.2 M465.7 194.9 C487.5 170.8, 507.2 146.4, 535.8 111.8 M465 207.2 C483.8 186.8, 501.3 164, 549.8 111.4 M464.4 209.5 C489.5 182.3, 513.4 153.6, 548.6 112.7 M471.1 213.4 C490.7 194.2, 507.4 172.4, 561.5 114.4 M471 214.3 C498.8 184.2, 525.3 153.7, 559.7 112.6 M484.7 216.5 C509.8 186, 533.6 158.1, 571.3 112.8 M484.2 214.6 C514.9 180.3, 546.3 142.7, 572.4 114.1 M494.1 213.3 C519.5 183.6, 548.1 153, 583 112.8 M496.5 215.4 C518.4 191.2, 539.9 166, 583.2 113.8 M507.9 213.5 C530.2 188.6, 554.5 159.3, 583.6 129.3 M508.6 213.8 C524.5 193, 542.5 173.9, 584.9 127 M517.7 217.3 C545 187.6, 566.6 158.9, 585.5 139.6 M519 215.7 C536.3 194.4, 555.2 174.1, 583.5 141.9 M530.3 213.3 C545.7 200.9, 559.4 183.9, 581.8 154.1 M531.6 214.7 C545.3 200.6, 559.9 183.2, 582.6 155.3 M544.9 215.1 C556.9 196.1, 575.9 178.1, 583.5 169.5 M544 216.2 C555 200.5, 567.9 186.5, 583.8 168.5 M554.7 214.8 C561.9 205.8, 567.1 199.6, 585.1 180.8 M554.4 216 C565.1 204.5, 573.2 192.8, 583 182.2 M567.1 216.6 C569.5 212.1, 577 204.4, 583 198.1 M566.5 215.8 C569.8 210, 573.9 207.8, 584 196.1 M579.9 214.8 C580.2 213.1, 580.9 213.2, 583.8 208.8 M579.1 214.5 C581.3 213.2, 582.9 211.2, 583.9 209.7"/><path class="sk-l3" d="M472.4 110.4 C492.4 110.5, 512.3 109.2, 572.4 108.5 M475.1 110.5 C509.7 110.7, 546 111, 574.1 110.9 M574 110 C581.7 107.9, 584.1 112.5, 585.9 122.3 M575 108.3 C583.5 111.6, 584.4 113.9, 586.1 121.5 M584.6 120.9 C587.5 141.3, 586.4 155.9, 587 207.8 M586.4 121.7 C585.9 154.7, 586.8 189.3, 586 205.9 M586 206 C587.1 215.1, 581 217.7, 573.9 217 M585.9 207.6 C588.4 213.7, 581 219.8, 573.4 218.9 M571.9 217.4 C555.8 218.4, 535.1 216.7, 476.1 219.8 M573.4 218.9 C535.6 217.9, 497.3 218.2, 474.2 219.1 M474 218 C464.2 218, 463.7 214.7, 461.7 203.9 M473.9 217 C465.7 217.3, 460.2 213.1, 463.2 203.8 M460.3 206.3 C462.3 178.7, 460.7 145.7, 461.8 123.9 M462 206.8 C462.3 184, 461.9 159.7, 462.4 122.5 M462 122 C462.5 112.5, 468 111.1, 475.3 109.4 M462.7 120.9 C462.1 111.6, 465.1 112, 474.9 109.2 M474 110 C474 110, 474 110, 474 110 M474 110 C474 110, 474 110, 474 110"/><text class="sk-t sk-b" x="524" y="158" font-size="20" text-anchor="middle">step</text><text class="sk-t" x="524" y="183.6" font-size="20" text-anchor="middle">m ÷ √v</text><path class="sk-l1" d="M415.6 91.3 C423.1 100.5, 431.6 110.4, 457.7 143.2 M413.3 91.7 C432.5 110.4, 449 129.3, 458.6 142.6"/><path class="sk-l1" d="M458.1 141.3 C456.3 140.5, 453.6 140.1, 446 137.9 M457.9 141.6 C455.6 141, 452.8 140.6, 446 138.2"/><path class="sk-l1" d="M457.7 142.5 C457.3 139.9, 456.6 136.6, 454.9 129.9 M458 142.1 C457.3 138.8, 457.2 136.1, 455.4 129.2"/><path class="sk-l2" d="M411.8 242.3 C423.8 231.5, 431.5 219.9, 457.3 188.3 M414.4 241.5 C424.6 228.1, 436.2 214.8, 457.8 187.8"/><path class="sk-l2" d="M458.3 187.7 C457.3 190.4, 458 193.1, 456.4 200.3 M458.3 188.3 C457.8 191.8, 457.4 195.1, 456.2 200.7"/><path class="sk-l2" d="M457.9 187.3 C455.8 188.5, 452.8 189.9, 446.4 192.8 M457.6 188 C454.5 189.6, 450.9 190.4, 446 192.1"/><text class="sk-t" x="300" y="350" font-size="20" text-anchor="middle">A weight with large gradients does not get a huge step.</text></svg><figcaption>In short: Adam remembers the direction of the gradient and its size, and divides one by the other.</figcaption></figure>

A worked step. Take lr = 0.001, start from $$m = v = 0$$, and let the first gradient be $$g = 0.5$$. Then $$m_1 = 0.1 \times 0.5 = 0.05$$ and $$v_1 = 0.02 \times 0.25 = 0.005$$. Bias correction gives $$\hat m = 0.05 / 0.1 = 0.5$$ and $$\hat v = 0.005 / 0.02 = 0.25$$. The step is $$0.001 \times 0.5 / \sqrt{0.25} = 0.001$$. Our script prints the same:

```text
gradient g = 0.5: m = 0.0500  v = 0.005000  m_hat = 0.5000  v_hat = 0.2500  step = 0.001000  new w = 0.999000
same first step with g = 50.0: step = 0.001000 (Adam steps do not grow with the gradient)
```

A gradient 100 times larger gives the same step. That is the point of Adam: the step size is set by the learning rate, not by the scale of the gradient.

Now β2. A running average with factor β remembers about $$1/(1-\beta)$$ steps. With 0.999, that is about 1,000 steps; with 0.98, about 50. We fed one weight a gradient of 1.0 for 200 steps, then a sudden jump to 10.0. We measured each step in units of the learning rate.

<figure class="fig"><svg viewBox="0 0 780 300" role="img" aria-label="The size of one Adam step, in units of the learning rate, when the gradient jumps from 1 to 10 at step 200. With beta2 = 0.98 the step grows to about 1.56 and is back near 1 by step 300. With beta2 = 0.999 it grows to about 2.76 and is still 1.34 at step 400."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="250.0" x2="540" y2="250.0"/><text class="t-tick" x="56.0" y="254.0" text-anchor="end">0</text><line class="grid" x1="64" y1="176.7" x2="540" y2="176.7"/><text class="t-tick" x="56.0" y="180.7" text-anchor="end">1</text><line class="grid" x1="64" y1="103.3" x2="540" y2="103.3"/><text class="t-tick" x="56.0" y="107.3" text-anchor="end">2</text><line class="grid" x1="64" y1="30.0" x2="540" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">3</text><text class="t-tick" x="64.0" y="270.0" text-anchor="middle">200</text><text class="t-tick" x="183.0" y="270.0" text-anchor="middle">250</text><text class="t-tick" x="302.0" y="270.0" text-anchor="middle">300</text><text class="t-tick" x="421.0" y="270.0" text-anchor="middle">350</text><text class="t-tick" x="540.0" y="270.0" text-anchor="middle">400</text><line class="axis" x1="64" y1="250" x2="540" y2="250"/><polyline class="l2" points="64.0,176.7 66.4,169.8 68.8,161.0 75.9,144.8 87.8,135.7 183.0,159.0 302.0,171.4 540.0,176.0"/><g class="mark"><title>β2 = 0.98 (paper), 200: 1.00</title><circle class="s2 ring" cx="64.0" cy="176.7" r="5"/></g><g class="mark"><title>β2 = 0.98 (paper), 201: 1.09</title><circle class="s2 ring" cx="66.4" cy="169.8" r="5"/></g><g class="mark"><title>β2 = 0.98 (paper), 202: 1.21</title><circle class="s2 ring" cx="68.8" cy="161.0" r="5"/></g><g class="mark"><title>β2 = 0.98 (paper), 205: 1.44</title><circle class="s2 ring" cx="75.9" cy="144.8" r="5"/></g><g class="mark"><title>β2 = 0.98 (paper), 210: 1.56</title><circle class="s2 ring" cx="87.8" cy="135.7" r="5"/></g><g class="mark"><title>β2 = 0.98 (paper), 250: 1.24</title><circle class="s2 ring" cx="183.0" cy="159.0" r="5"/></g><g class="mark"><title>β2 = 0.98 (paper), 300: 1.07</title><circle class="s2 ring" cx="302.0" cy="171.4" r="5"/></g><g class="mark"><title>β2 = 0.98 (paper), 400: 1.01</title><circle class="s2 ring" cx="540.0" cy="176.0" r="5"/></g><polyline class="l3" points="64.0,176.7 66.4,137.9 68.8,112.3 75.9,70.5 87.8,47.9 183.0,97.2 302.0,130.0 540.0,151.5"/><g class="mark"><title>β2 = 0.999 (common default), 200: 1.00</title><circle class="s3 ring" cx="64.0" cy="176.7" r="5"/></g><g class="mark"><title>β2 = 0.999 (common default), 201: 1.53</title><circle class="s3 ring" cx="66.4" cy="137.9" r="5"/></g><g class="mark"><title>β2 = 0.999 (common default), 202: 1.88</title><circle class="s3 ring" cx="68.8" cy="112.3" r="5"/></g><g class="mark"><title>β2 = 0.999 (common default), 205: 2.45</title><circle class="s3 ring" cx="75.9" cy="70.5" r="5"/></g><g class="mark"><title>β2 = 0.999 (common default), 210: 2.76</title><circle class="s3 ring" cx="87.8" cy="47.9" r="5"/></g><g class="mark"><title>β2 = 0.999 (common default), 250: 2.08</title><circle class="s3 ring" cx="183.0" cy="97.2" r="5"/></g><g class="mark"><title>β2 = 0.999 (common default), 300: 1.64</title><circle class="s3 ring" cx="302.0" cy="130.0" r="5"/></g><g class="mark"><title>β2 = 0.999 (common default), 400: 1.34</title><circle class="s3 ring" cx="540.0" cy="151.5" r="5"/></g><line class="grid" x1="546.0" y1="151.5" x2="556.0" y2="151.5"/><rect class="s3" x="560.0" y="146.5" width="10" height="10" rx="2"/><text class="t-note" x="576.0" y="155.5" text-anchor="start">β2 = 0.999 (common default): 1.34</text><line class="grid" x1="546.0" y1="176.0" x2="556.0" y2="176.0"/><rect class="s2" x="560.0" y="171.0" width="10" height="10" rx="2"/><text class="t-note" x="576.0" y="180.0" text-anchor="start">β2 = 0.98 (paper): 1.01</text><text class="t-tick" x="302.0" y="290.0" text-anchor="middle">training step</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">step size ÷ learning rate</text></svg><figcaption>After the gradient jumps from 1 to 10 at step 200, the Adam step grows for a while. With the paper's β2 = 0.98, it peaks at about 1.56 learning rates and is back to 1.07 by step 300. With β2 = 0.999, it peaks at about 2.76 and is still 1.34 at step 400.</figcaption></figure>

With 0.999, the mean of squares still remembers the small old gradients. So it is too small, and the step grows to almost three learning rates. With 0.98, the memory is short and the step stays near its normal size. In a Transformer, gradient sizes change fast early in training, so a short memory keeps the steps under control. The paper does not give this reason in words; this test shows the effect.

### Adam in code

**Method 1: from scratch.** Here is Adam as a small class. It keeps one $$m$$ and one $$v$$ for every weight, with the same shape as the weight. Each line of `step` is one line of the equations above.

```python
class AdamByHand:
    """Adam, Section 5.3 of the paper, written out. One m and one v for every weight."""
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-9):
        self.params = list(params)
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = [torch.zeros_like(p) for p in self.params]   # running mean of the gradient
        self.v = [torch.zeros_like(p) for p in self.params]   # running mean of the squared gradient
        self.t = 0                                             # step counter

    @torch.no_grad()
    def step(self):
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            m.mul_(self.beta1).add_((1 - self.beta1) * g)          # m = b1 m + (1 - b1) g
            v.mul_(self.beta2).add_((1 - self.beta2) * g * g)      # v = b2 v + (1 - b2) g^2
            m_hat = m / (1 - self.beta1 ** self.t)                 # bias correction: m and v start at 0
            v_hat = v / (1 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (v_hat.sqrt() + self.eps)       # the step
```

The `@torch.no_grad()` line tells PyTorch that the update itself is not part of the model. The trailing underscore in `mul_` and `add_` means "change this tensor in place", so `m` and `v` keep their memory from step to step.

**Method 2: with the library.** PyTorch's Adam takes the paper's numbers as arguments: `torch.optim.Adam(params, lr=1e-3, betas=(0.9, 0.98), eps=1e-9)`. We made two copies of one 4 × 3 weight matrix. Our class trained the first copy and PyTorch trained the second, on the same loss, for five steps.

```python
A = nn.Parameter(W0.clone())             # copy 1, trained by our Adam
B = nn.Parameter(W0.clone())             # copy 2, trained by PyTorch's Adam
ours = AdamByHand([A], lr=1e-3)
lib = torch.optim.Adam([B], lr=1e-3, betas=(0.9, 0.98), eps=1e-9)
for t in range(1, 6):
    for P, o in ((A, ours), (B, lib)):
        P.grad = None
        loss = ((X @ P - Y) ** 2).mean()  # the same loss for both copies
        loss.backward()
        o.step()
```

```text
step 1: loss 3.714999   max |A - B| = 0.0e+00   mean |change of a weight| = 0.001000
step 2: loss 3.708678   max |A - B| = 0.0e+00   mean |change of a weight| = 0.002000
step 3: loss 3.702367   max |A - B| = 0.0e+00   mean |change of a weight| = 0.003000
step 4: loss 3.696066   max |A - B| = 0.0e+00   mean |change of a weight| = 0.004000
step 5: loss 3.689773   max |A - B| = 0.0e+00   mean |change of a weight| = 0.004999
```

The two copies are identical to the last bit after every step. Look at the last column too. After step $$t$$, the mean change of a weight is $$t \times 0.001$$: one learning rate per step. The twelve weights have gradients of very different sizes, and Adam still gives them steps of the same size. That is the property of the worked example, now on a real matrix.

## The warm-up schedule {§5.3, Eq. 3}

> [!PAPER] · §5.3 · Eq. 3
> [![Equation 3 of the paper, lrate = d_model to the minus 0.5 times the minimum of step_num to the minus 0.5 and step_num times warmup_steps to the minus 1.5, followed by the sentence that it increases the learning rate linearly for the first warmup_steps steps and then decreases it with the inverse square root of the step number, with warmup_steps = 4000](/img/papers/transformer/p5-eq3.png)](/img/papers/transformer/p5-eq3.png)
>
> **What it says:** "This corresponds to increasing the learning rate linearly for the first warmup_steps training steps, and decreasing it thereafter proportionally to the inverse square root of the step number. We used warmup_steps = 4000."
>
> **What it means:**
>
> Think of a new driver on an icy road. At the start they go slowly, because they do not yet know how the car responds. Once they have a feel for it, they speed up. Near the end of the trip they slow down again to park exactly. The schedule does the same: a slow start, a peak, then a long, gentle slow-down.
>
> Why a slow start? At step 1, the weights are random, and so are Adam's running averages. Its estimate of the gradient size comes from only a few steps, so it can be badly wrong. A large learning rate then makes large, wrong updates, and training can break before it begins. 4,000 small steps give Adam time to learn the scale of the gradients.
>
> Why the slow-down? Late in training, the model is near a good solution. Large steps would make it jump around that point. Smaller steps let it settle in. The square root makes the fall gentle: at four times the step number, the rate is half as large.

Here is Eq. 3 in standard notation, with $$s$$ for the step number and $$w$$ for the number of warm-up steps:

$$
\text{lr}(s) = d_{\text{model}}^{-0.5}\cdot\min\!\left(s^{-0.5},\; s\cdot w^{-1.5}\right)
$$

Read it from the right. The second term in the brackets, $$s \cdot w^{-1.5}$$, grows in a straight line with $$s$$. The first term, $$s^{-0.5}$$, falls with the step number. The min picks the smaller one, so the rate first rises with the line and then follows the falling curve. The two terms are equal at the peak, $$s = w$$, where both are $$w^{-0.5}$$. The factor $$d_{\text{model}}^{-0.5}$$ in front sets the overall height: a wider model gets a lower rate.

A worked example for the base model, $$d_{\text{model}} = 512$$ and $$w = 4000$$. The front factor is $$512^{-0.5} = 0.04419$$. At the peak, $$4000^{-0.5} = 0.01581$$, so the rate is $$0.04419 \times 0.01581 = 0.000699$$. At step 1,000, the line gives $$1000 \times 4000^{-1.5} = 0.00395$$, so the rate is $$0.000175$$, a quarter of the peak. At step 16,000, four times the peak step, the rate is $$0.04419 \times 16000^{-0.5} = 0.000349$$, half the peak.

```text
step   1,000: d=512 -> 0.0001747   d=1024 -> 0.0001235
step   4,000: d=512 -> 0.0006988   d=1024 -> 0.0004941
step  16,000: d=512 -> 0.0003494   d=1024 -> 0.0002471
step 100,000: d=512 -> 0.0001398   d=1024 -> 0.0000988
step 300,000: d=512 -> 0.0000807   d=1024 -> 0.0000571
```

<figure class="fig"><svg viewBox="0 0 780 320" role="img" aria-label="The learning rate of Eq. 3 over the first 20,000 steps. It rises in a straight line to 7.0 in units of 0.0001 at step 4,000 for d_model 512, and to 4.9 for d_model 1024, then falls with one over the square root of the step."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="270.0" x2="580" y2="270.0"/><text class="t-tick" x="56.0" y="274.0" text-anchor="end">0</text><line class="grid" x1="64" y1="210.0" x2="580" y2="210.0"/><text class="t-tick" x="56.0" y="214.0" text-anchor="end">2</text><line class="grid" x1="64" y1="150.0" x2="580" y2="150.0"/><text class="t-tick" x="56.0" y="154.0" text-anchor="end">4</text><line class="grid" x1="64" y1="90.0" x2="580" y2="90.0"/><text class="t-tick" x="56.0" y="94.0" text-anchor="end">6</text><line class="grid" x1="64" y1="30.0" x2="580" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">8</text><text class="t-tick" x="64.0" y="290.0" text-anchor="middle">0</text><text class="t-tick" x="167.2" y="290.0" text-anchor="middle">4,000</text><text class="t-tick" x="270.4" y="290.0" text-anchor="middle">8,000</text><text class="t-tick" x="373.6" y="290.0" text-anchor="middle">12,000</text><text class="t-tick" x="476.8" y="290.0" text-anchor="middle">16,000</text><text class="t-tick" x="580.0" y="290.0" text-anchor="middle">20,000</text><line class="axis" x1="64" y1="270" x2="580" y2="270"/><polyline class="l2" points="64.0,270.0 76.9,243.8 89.8,217.6 102.7,191.4 115.6,165.2 128.5,139.0 141.4,112.8 154.3,86.6 167.2,60.4 180.1,72.4 193.0,82.5 205.9,91.2 218.8,98.8 231.7,105.6 244.6,111.5 257.5,116.9 270.4,121.8 283.3,126.2 296.2,130.2 309.1,134.0 322.0,137.4 334.9,140.6 347.8,143.6 360.7,146.4 373.6,149.0 386.5,151.4 399.4,153.7 412.3,155.9 425.2,157.9 438.1,159.9 451.0,161.7 463.9,163.5 476.8,165.2 489.7,166.8 502.6,168.3 515.5,169.8 528.4,171.2 541.3,172.5 554.2,173.8 567.1,175.1 580.0,176.2"/><g class="mark"><title>d_model 512 (base), 0: 0</title><circle class="s2 ring" cx="64.0" cy="270.0" r="5"/></g><g class="mark"><title>d_model 512 (base), 500: 0.9</title><circle class="s2 ring" cx="76.9" cy="243.8" r="5"/></g><g class="mark"><title>d_model 512 (base), 1,000: 1.7</title><circle class="s2 ring" cx="89.8" cy="217.6" r="5"/></g><g class="mark"><title>d_model 512 (base), 1,500: 2.6</title><circle class="s2 ring" cx="102.7" cy="191.4" r="5"/></g><g class="mark"><title>d_model 512 (base), 2,000: 3.5</title><circle class="s2 ring" cx="115.6" cy="165.2" r="5"/></g><g class="mark"><title>d_model 512 (base), 2,500: 4.4</title><circle class="s2 ring" cx="128.5" cy="139.0" r="5"/></g><g class="mark"><title>d_model 512 (base), 3,000: 5.2</title><circle class="s2 ring" cx="141.4" cy="112.8" r="5"/></g><g class="mark"><title>d_model 512 (base), 3,500: 6.1</title><circle class="s2 ring" cx="154.3" cy="86.6" r="5"/></g><g class="mark"><title>d_model 512 (base), 4,000: 7.0</title><circle class="s2 ring" cx="167.2" cy="60.4" r="5"/></g><g class="mark"><title>d_model 512 (base), 4,500: 6.6</title><circle class="s2 ring" cx="180.1" cy="72.4" r="5"/></g><g class="mark"><title>d_model 512 (base), 5,000: 6.2</title><circle class="s2 ring" cx="193.0" cy="82.5" r="5"/></g><g class="mark"><title>d_model 512 (base), 5,500: 6.0</title><circle class="s2 ring" cx="205.9" cy="91.2" r="5"/></g><g class="mark"><title>d_model 512 (base), 6,000: 5.7</title><circle class="s2 ring" cx="218.8" cy="98.8" r="5"/></g><g class="mark"><title>d_model 512 (base), 6,500: 5.5</title><circle class="s2 ring" cx="231.7" cy="105.6" r="5"/></g><g class="mark"><title>d_model 512 (base), 7,000: 5.3</title><circle class="s2 ring" cx="244.6" cy="111.5" r="5"/></g><g class="mark"><title>d_model 512 (base), 7,500: 5.1</title><circle class="s2 ring" cx="257.5" cy="116.9" r="5"/></g><g class="mark"><title>d_model 512 (base), 8,000: 4.9</title><circle class="s2 ring" cx="270.4" cy="121.8" r="5"/></g><g class="mark"><title>d_model 512 (base), 8,500: 4.8</title><circle class="s2 ring" cx="283.3" cy="126.2" r="5"/></g><g class="mark"><title>d_model 512 (base), 9,000: 4.7</title><circle class="s2 ring" cx="296.2" cy="130.2" r="5"/></g><g class="mark"><title>d_model 512 (base), 9,500: 4.5</title><circle class="s2 ring" cx="309.1" cy="134.0" r="5"/></g><g class="mark"><title>d_model 512 (base), 10,000: 4.4</title><circle class="s2 ring" cx="322.0" cy="137.4" r="5"/></g><g class="mark"><title>d_model 512 (base), 10,500: 4.3</title><circle class="s2 ring" cx="334.9" cy="140.6" r="5"/></g><g class="mark"><title>d_model 512 (base), 11,000: 4.2</title><circle class="s2 ring" cx="347.8" cy="143.6" r="5"/></g><g class="mark"><title>d_model 512 (base), 11,500: 4.1</title><circle class="s2 ring" cx="360.7" cy="146.4" r="5"/></g><g class="mark"><title>d_model 512 (base), 12,000: 4.0</title><circle class="s2 ring" cx="373.6" cy="149.0" r="5"/></g><g class="mark"><title>d_model 512 (base), 12,500: 4.0</title><circle class="s2 ring" cx="386.5" cy="151.4" r="5"/></g><g class="mark"><title>d_model 512 (base), 13,000: 3.9</title><circle class="s2 ring" cx="399.4" cy="153.7" r="5"/></g><g class="mark"><title>d_model 512 (base), 13,500: 3.8</title><circle class="s2 ring" cx="412.3" cy="155.9" r="5"/></g><g class="mark"><title>d_model 512 (base), 14,000: 3.7</title><circle class="s2 ring" cx="425.2" cy="157.9" r="5"/></g><g class="mark"><title>d_model 512 (base), 14,500: 3.7</title><circle class="s2 ring" cx="438.1" cy="159.9" r="5"/></g><g class="mark"><title>d_model 512 (base), 15,000: 3.6</title><circle class="s2 ring" cx="451.0" cy="161.7" r="5"/></g><g class="mark"><title>d_model 512 (base), 15,500: 3.5</title><circle class="s2 ring" cx="463.9" cy="163.5" r="5"/></g><g class="mark"><title>d_model 512 (base), 16,000: 3.5</title><circle class="s2 ring" cx="476.8" cy="165.2" r="5"/></g><g class="mark"><title>d_model 512 (base), 16,500: 3.4</title><circle class="s2 ring" cx="489.7" cy="166.8" r="5"/></g><g class="mark"><title>d_model 512 (base), 17,000: 3.4</title><circle class="s2 ring" cx="502.6" cy="168.3" r="5"/></g><g class="mark"><title>d_model 512 (base), 17,500: 3.3</title><circle class="s2 ring" cx="515.5" cy="169.8" r="5"/></g><g class="mark"><title>d_model 512 (base), 18,000: 3.3</title><circle class="s2 ring" cx="528.4" cy="171.2" r="5"/></g><g class="mark"><title>d_model 512 (base), 18,500: 3.2</title><circle class="s2 ring" cx="541.3" cy="172.5" r="5"/></g><g class="mark"><title>d_model 512 (base), 19,000: 3.2</title><circle class="s2 ring" cx="554.2" cy="173.8" r="5"/></g><g class="mark"><title>d_model 512 (base), 19,500: 3.2</title><circle class="s2 ring" cx="567.1" cy="175.1" r="5"/></g><g class="mark"><title>d_model 512 (base), 20,000: 3.1</title><circle class="s2 ring" cx="580.0" cy="176.2" r="5"/></g><polyline class="l3" points="64.0,270.0 76.9,251.5 89.8,232.9 102.7,214.4 115.6,195.9 128.5,177.4 141.4,158.8 154.3,140.3 167.2,121.8 180.1,130.2 193.0,137.4 205.9,143.6 218.8,149.0 231.7,153.7 244.6,157.9 257.5,161.7 270.4,165.2 283.3,168.3 296.2,171.2 309.1,173.8 322.0,176.2 334.9,178.5 347.8,180.6 360.7,182.6 373.6,184.4 386.5,186.1 399.4,187.8 412.3,189.3 425.2,190.8 438.1,192.1 451.0,193.5 463.9,194.7 476.8,195.9 489.7,197.0 502.6,198.1 515.5,199.1 528.4,200.1 541.3,201.1 554.2,202.0 567.1,202.9 580.0,203.7"/><g class="mark"><title>d_model 1024 (big), 0: 0</title><circle class="s3 ring" cx="64.0" cy="270.0" r="5"/></g><g class="mark"><title>d_model 1024 (big), 500: 0.6</title><circle class="s3 ring" cx="76.9" cy="251.5" r="5"/></g><g class="mark"><title>d_model 1024 (big), 1,000: 1.2</title><circle class="s3 ring" cx="89.8" cy="232.9" r="5"/></g><g class="mark"><title>d_model 1024 (big), 1,500: 1.9</title><circle class="s3 ring" cx="102.7" cy="214.4" r="5"/></g><g class="mark"><title>d_model 1024 (big), 2,000: 2.5</title><circle class="s3 ring" cx="115.6" cy="195.9" r="5"/></g><g class="mark"><title>d_model 1024 (big), 2,500: 3.1</title><circle class="s3 ring" cx="128.5" cy="177.4" r="5"/></g><g class="mark"><title>d_model 1024 (big), 3,000: 3.7</title><circle class="s3 ring" cx="141.4" cy="158.8" r="5"/></g><g class="mark"><title>d_model 1024 (big), 3,500: 4.3</title><circle class="s3 ring" cx="154.3" cy="140.3" r="5"/></g><g class="mark"><title>d_model 1024 (big), 4,000: 4.9</title><circle class="s3 ring" cx="167.2" cy="121.8" r="5"/></g><g class="mark"><title>d_model 1024 (big), 4,500: 4.7</title><circle class="s3 ring" cx="180.1" cy="130.2" r="5"/></g><g class="mark"><title>d_model 1024 (big), 5,000: 4.4</title><circle class="s3 ring" cx="193.0" cy="137.4" r="5"/></g><g class="mark"><title>d_model 1024 (big), 5,500: 4.2</title><circle class="s3 ring" cx="205.9" cy="143.6" r="5"/></g><g class="mark"><title>d_model 1024 (big), 6,000: 4.0</title><circle class="s3 ring" cx="218.8" cy="149.0" r="5"/></g><g class="mark"><title>d_model 1024 (big), 6,500: 3.9</title><circle class="s3 ring" cx="231.7" cy="153.7" r="5"/></g><g class="mark"><title>d_model 1024 (big), 7,000: 3.7</title><circle class="s3 ring" cx="244.6" cy="157.9" r="5"/></g><g class="mark"><title>d_model 1024 (big), 7,500: 3.6</title><circle class="s3 ring" cx="257.5" cy="161.7" r="5"/></g><g class="mark"><title>d_model 1024 (big), 8,000: 3.5</title><circle class="s3 ring" cx="270.4" cy="165.2" r="5"/></g><g class="mark"><title>d_model 1024 (big), 8,500: 3.4</title><circle class="s3 ring" cx="283.3" cy="168.3" r="5"/></g><g class="mark"><title>d_model 1024 (big), 9,000: 3.3</title><circle class="s3 ring" cx="296.2" cy="171.2" r="5"/></g><g class="mark"><title>d_model 1024 (big), 9,500: 3.2</title><circle class="s3 ring" cx="309.1" cy="173.8" r="5"/></g><g class="mark"><title>d_model 1024 (big), 10,000: 3.1</title><circle class="s3 ring" cx="322.0" cy="176.2" r="5"/></g><g class="mark"><title>d_model 1024 (big), 10,500: 3.0</title><circle class="s3 ring" cx="334.9" cy="178.5" r="5"/></g><g class="mark"><title>d_model 1024 (big), 11,000: 3.0</title><circle class="s3 ring" cx="347.8" cy="180.6" r="5"/></g><g class="mark"><title>d_model 1024 (big), 11,500: 2.9</title><circle class="s3 ring" cx="360.7" cy="182.6" r="5"/></g><g class="mark"><title>d_model 1024 (big), 12,000: 2.9</title><circle class="s3 ring" cx="373.6" cy="184.4" r="5"/></g><g class="mark"><title>d_model 1024 (big), 12,500: 2.8</title><circle class="s3 ring" cx="386.5" cy="186.1" r="5"/></g><g class="mark"><title>d_model 1024 (big), 13,000: 2.7</title><circle class="s3 ring" cx="399.4" cy="187.8" r="5"/></g><g class="mark"><title>d_model 1024 (big), 13,500: 2.7</title><circle class="s3 ring" cx="412.3" cy="189.3" r="5"/></g><g class="mark"><title>d_model 1024 (big), 14,000: 2.6</title><circle class="s3 ring" cx="425.2" cy="190.8" r="5"/></g><g class="mark"><title>d_model 1024 (big), 14,500: 2.6</title><circle class="s3 ring" cx="438.1" cy="192.1" r="5"/></g><g class="mark"><title>d_model 1024 (big), 15,000: 2.6</title><circle class="s3 ring" cx="451.0" cy="193.5" r="5"/></g><g class="mark"><title>d_model 1024 (big), 15,500: 2.5</title><circle class="s3 ring" cx="463.9" cy="194.7" r="5"/></g><g class="mark"><title>d_model 1024 (big), 16,000: 2.5</title><circle class="s3 ring" cx="476.8" cy="195.9" r="5"/></g><g class="mark"><title>d_model 1024 (big), 16,500: 2.4</title><circle class="s3 ring" cx="489.7" cy="197.0" r="5"/></g><g class="mark"><title>d_model 1024 (big), 17,000: 2.4</title><circle class="s3 ring" cx="502.6" cy="198.1" r="5"/></g><g class="mark"><title>d_model 1024 (big), 17,500: 2.4</title><circle class="s3 ring" cx="515.5" cy="199.1" r="5"/></g><g class="mark"><title>d_model 1024 (big), 18,000: 2.3</title><circle class="s3 ring" cx="528.4" cy="200.1" r="5"/></g><g class="mark"><title>d_model 1024 (big), 18,500: 2.3</title><circle class="s3 ring" cx="541.3" cy="201.1" r="5"/></g><g class="mark"><title>d_model 1024 (big), 19,000: 2.3</title><circle class="s3 ring" cx="554.2" cy="202.0" r="5"/></g><g class="mark"><title>d_model 1024 (big), 19,500: 2.2</title><circle class="s3 ring" cx="567.1" cy="202.9" r="5"/></g><g class="mark"><title>d_model 1024 (big), 20,000: 2.2</title><circle class="s3 ring" cx="580.0" cy="203.7" r="5"/></g><line class="grid" x1="586.0" y1="176.2" x2="596.0" y2="176.2"/><rect class="s2" x="600.0" y="171.2" width="10" height="10" rx="2"/><text class="t-note" x="616.0" y="180.2" text-anchor="start">d_model 512 (base): 3.1</text><line class="grid" x1="586.0" y1="203.7" x2="596.0" y2="203.7"/><rect class="s3" x="600.0" y="198.7" width="10" height="10" rx="2"/><text class="t-note" x="616.0" y="207.7" text-anchor="start">d_model 1024 (big): 2.2</text><text class="t-tick" x="322.0" y="310.0" text-anchor="middle">training step</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">learning rate (× 0.0001)</text></svg><figcaption>The learning rate of Eq. 3 over the first 20,000 steps. Both curves rise in a straight line until step 4,000, then fall with one over the square root of the step. The base model (d_model = 512) peaks at 0.000699; the big model (d_model = 1024) peaks at 0.000494.</figcaption></figure>

At the last step of the base run, step 100,000, the rate is 0.000140, one fifth of the peak. The big model never uses a higher rate than 0.000494, because its front factor is $$1024^{-0.5} = 0.03125$$. The paper does not say why it ties the rate to $$d_{\text{model}}$$. A fair reading: wider layers sum more numbers in each product. So the same change to each weight moves the output more, and a smaller rate balances that.

Warm-up became a standard part of Transformer training after this paper. Later work showed one main reason. In the paper's design, layer normalization comes after the residual sum ("post-norm", Part 2). Such networks can fail without warm-up. Moving the normalization before each sub-layer ("pre-norm") makes training less sensitive to it.

### The schedule in code

**Method 1: from scratch.** Eq. 3 is one line of Python. We split it into its two terms, so each name matches a part of the formula.

```python
def lrate(step_num, d_model=512, warmup_steps=4000):
    """Eq. 3 of the paper. step_num starts at 1."""
    rise = step_num * warmup_steps ** -1.5      # straight line up during warm-up
    fall = step_num ** -0.5                     # 1 / sqrt(step) after warm-up
    return d_model ** -0.5 * min(rise, fall)    # the smaller of the two, scaled by the width
```

**Method 2: with the library.** PyTorch has a scheduler for any formula: `LambdaLR`. It multiplies the optimizer's learning rate by a function of the step. Two details make it match the paper. First, we give the optimizer `lr=1.0`, so the product is the value of our function. Second, `LambdaLR` counts from 0 and the paper counts from 1, so we shift by one.

```python
# Method 2: PyTorch. LambdaLR multiplies the optimizer's lr by f(k), where k counts calls of
# scheduler.step() and starts at 0. So we set lr = 1.0 and shift k by one: f(k) = lrate(k + 1).
w = nn.Parameter(torch.zeros(1))
opt = torch.optim.Adam([w], lr=1.0, betas=(0.9, 0.98), eps=1e-9)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda k: lrate(k + 1))

worst = 0.0
for step_num in range(1, 20001):
    lib = opt.param_groups[0]['lr']             # the lr that this step uses
    ours = lrate(step_num)
    worst = max(worst, abs(lib - ours))
    if step_num in (1, 1000, 4000, 16000):
        log(f'step {step_num:>6,}: by hand {ours:.7f}   LambdaLR {lib:.7f}')
    opt.step()                                  # (no gradient here; only the schedule matters)
    sched.step()
```

```text
step      1: by hand 0.0000002   LambdaLR 0.0000002
step  1,000: by hand 0.0001747   LambdaLR 0.0001747
step  4,000: by hand 0.0006988   LambdaLR 0.0006988
step 16,000: by hand 0.0003494   LambdaLR 0.0003494
max abs difference over 20,000 steps: 0.0e+00
```

The two agree at every one of the 20,000 steps. A common bug is to forget the shift. Then `LambdaLR` asks for step 0, and $$0^{-0.5}$$ is a division by zero. The order of the two calls matters too: `opt.step()` uses the current rate, and `sched.step()` then moves to the next one.

## Regularization {§5.4}

A large model can learn its training sentences by heart and then translate new sentences badly. This is overfitting. The paper uses "three types of regularization" against it. The page break splits the list: the two named types on page 8 are residual dropout and label smoothing.

> [!DEFINITION] Regularization
> Any method that stops a model from fitting its training data too exactly, so that it does better on new data. It often adds noise or a penalty during training. It is turned off when the model is used.

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="Two guards against learning by heart. Residual dropout sets 10 percent of the numbers to zero. Label smoothing gives the correct word 90 percent and spreads the other 10 percent."><text class="sk-t sk-b" x="300" y="30" font-size="22" text-anchor="middle">two guards against learning by heart</text><path class="sk-f1" d="M26 52L280 52Q292 52 292 64L292 352Q292 364 280 364L26 364Q14 364 14 352L14 64Q14 52 26 52Z"/><path class="sk-l1" d="M24.2 50.9 C78.4 53.7, 127.7 53.5, 278.6 50.9 M25.5 51.9 C113.9 54.4, 204.1 54.4, 279.9 51.3 M280 52 C287.1 50.6, 291.7 55.7, 292.5 65.7 M280.7 52.6 C290.4 51.5, 292.5 55.7, 292.7 66.2 M292 65.4 C293.5 154.2, 293.9 241.8, 291.7 353.5 M291.4 64.1 C289.4 141.7, 290.3 218.1, 292.3 352.7 M292 352 C290.6 359.7, 287.1 363.9, 278.7 366.2 M293.3 352.6 C290.9 358.7, 285.5 365, 277.7 361.7 M280.1 363.6 C188.1 366.3, 93.3 364.9, 27.8 365 M279.2 364.8 C218.8 363.2, 156.6 363.5, 26.8 363.8 M26 364 C19.6 365.8, 16 359.5, 12.3 350.6 M27.5 362.3 C18.5 366.1, 13 361.1, 16.3 353.2 M13.7 353.3 C15.4 255, 15.1 162.1, 14.3 65 M13.6 351.2 C11.9 244.9, 12.3 139.1, 14.2 64.4 M14 64 C14.7 57.7, 18.5 50.4, 27.3 50 M14.8 65.6 C15.5 55.3, 18.8 52.8, 27.6 53.7 M26 52 C26 52, 26 52, 26 52 M26 52 C26 52, 26 52, 26 52"/><path class="sk-f4" d="M320 52L574 52Q586 52 586 64L586 352Q586 364 574 364L320 364Q308 364 308 352L308 64Q308 52 320 52Z"/><path class="sk-l4" d="M320.8 53.5 C370.3 49.7, 423 50.5, 573.7 53 M319.8 51.2 C414.6 50.3, 508.1 51.6, 574.3 51.1 M574 52 C583.8 50.1, 586 54.7, 586.9 62.5 M573.8 52.4 C580.8 53.2, 584.8 56.7, 587.1 65.4 M586.2 62.5 C586.4 133, 587.4 201.6, 584.5 353.5 M586.2 64.2 C586.5 128, 585.9 190.6, 585.3 351.9 M586 352 C586.7 358, 580.6 366.1, 572.8 363.7 M587.1 350.5 C587.3 360.3, 581.7 364.1, 573.9 366 M572.9 364.3 C475.5 363.1, 375.9 364.6, 321.8 365.4 M574.5 364.8 C504.2 364.1, 432.6 363.7, 320 363.9 M320 364 C314.1 363.9, 310 357.9, 309.5 350.1 M318.3 362.4 C312.9 365.3, 307.9 360.9, 306.6 350.8 M306.9 350.9 C306.8 268, 307.4 182.2, 308.6 65.4 M308.2 351.6 C307.2 271.1, 306.6 190.8, 307.9 63.4 M308 64 C309.1 53.8, 313.6 51.1, 318.6 51.9 M309.2 64.9 C309.4 54.1, 311.1 50.4, 320 51.5 M320 52 C320 52, 320 52, 320 52 M320 52 C320 52, 320 52, 320 52"/><text class="sk-t sk-c1 sk-b" x="153" y="88" font-size="21" text-anchor="middle">residual dropout</text><text class="sk-t sk-c4 sk-b" x="447" y="88" font-size="21" text-anchor="middle">label smoothing</text><path class="sk-f1" d="M45 122L73 122Q78 122 78 127L78 155Q78 160 73 160L45 160Q40 160 40 155L40 127Q40 122 45 122Z"/><path class="sk-l1 sk-hatch" d="M43.1 124.9 C43.1 124.9, 43.1 124.9, 43.1 124.9 M43.1 124.9 C43.1 124.9, 43.1 124.9, 43.1 124.9 M42.5 138.6 C49 134.3, 50.6 129.7, 55.1 126.5 M43.3 139.1 C47.9 132.6, 52.5 128, 55.9 125.5 M44.6 152.7 C47.3 148.2, 55.3 141.6, 69.3 125.6 M42.2 153.4 C48.6 145.3, 56.2 137.4, 67.6 123.6 M47.8 161.2 C56.2 152.4, 62.4 145, 76 125.9 M48.2 159.6 C53.6 153.1, 61.4 144.7, 76.6 125.7 M58.3 161.5 C66.2 152.9, 73.1 145.9, 78.4 138.7 M60.1 159.7 C65.4 156.2, 69.1 148.6, 76.5 139.7 M71.6 161.8 C73.1 159.8, 73.2 159.1, 77.6 154.6 M70.8 160.9 C72.9 159.1, 75.7 156.7, 77.2 154.4"/><path class="sk-l1" d="M43.4 121.6 C49.3 124.2, 56.6 123.1, 70.9 124.1 M45.6 121.6 C50.3 121.3, 56.8 121.6, 72.1 122.6 M73 122 C74.8 123.5, 78.6 124.8, 79.7 127.8 M71.1 121.9 C78 121.6, 78.4 121.4, 80 126.9 M78.9 126.2 C76 133.3, 78.8 144.9, 77.1 157 M78 127.6 C77.2 136.3, 79.1 145.9, 78.7 155.2 M78 155 C78.3 157.5, 78.4 162, 72 159 M78.9 153.7 C78.9 156.8, 75.3 158.2, 72.2 160.7 M72.9 162.1 C65 158.1, 60.4 158.2, 47.2 158.3 M72.3 161 C64.4 160.1, 53.9 160.1, 45.3 160.2 M45 160 C40.5 160.4, 41.9 157.3, 39.2 156.5 M45.6 158.5 C43.5 159.7, 41.8 158.8, 41.5 154.2 M40.9 155.8 C41.1 150.5, 39.9 141.5, 41.6 125.4 M39.4 155.8 C41.1 146.9, 40.2 138.1, 39 128 M40 127 C42 122.6, 40.9 122.5, 47.2 121.3 M42.1 126.5 C41.1 124.5, 42.5 120.7, 46.9 121.9 M45 122 C45 122, 45 122, 45 122 M45 122 C45 122, 45 122, 45 122"/><path class="sk-f1" d="M91 122L119 122Q124 122 124 127L124 155Q124 160 119 160L91 160Q86 160 86 155L86 127Q86 122 91 122Z"/><path class="sk-l1 sk-hatch" d="M89 125 C89 125, 89 125, 89 125 M89 125 C89 125, 89 125, 89 125 M89 137.5 C93 136.3, 95.1 128.7, 99.6 124.4 M89.8 137.9 C92.8 135.1, 96.4 129.9, 101.5 124 M86.9 151.5 C95.7 142.7, 103.1 136.7, 112.3 125.9 M88.2 153.7 C94.6 144.1, 101.9 136.3, 113.8 124.9 M98.9 158.6 C103.7 151.5, 108.6 144.9, 120.8 128.3 M96.5 156.5 C107.4 145.9, 115.6 135.2, 122.8 128.8 M110.1 155.7 C111.6 150, 118.1 146.9, 119.7 142.3 M108.6 156.1 C113.1 152.6, 117.6 145.8, 121.9 143 M121 156.8 C121.2 156.6, 121.5 156.2, 121.6 156.1 M121 156.9 C121.2 156.5, 121.4 156.3, 121.6 156"/><path class="sk-l1" d="M91.3 123.7 C94.6 122.2, 101.4 123.6, 119.5 120.6 M90.1 122.2 C98.5 122.8, 105.4 121.9, 119 122 M119 122 C121.8 122.5, 125.1 122.8, 122 125.8 M119.8 121.4 C121.8 120, 126 123.4, 121.9 125.3 M125.5 127.4 C122.3 136.7, 122.1 148.9, 124.3 156.9 M123.8 128 C124.5 133.5, 124.5 140.1, 124.2 155.4 M124 155 C123.9 158.7, 123.5 162, 118.3 158.4 M124.6 153.9 C124.6 160, 120.6 161.4, 117.5 159.3 M120.2 159.5 C112.5 160.9, 105.2 159.2, 93.2 159.3 M119.3 160.9 C112.3 159.6, 106.1 159.9, 91.6 160.4 M91 160 C87.6 160.9, 87.9 158.4, 87.2 155.4 M89.5 158.6 C85.3 158.1, 84.6 158.4, 85.2 154.5 M84.9 153.8 C87.3 143.4, 84.1 133.9, 83.9 126.4 M86.9 154.9 C85.2 147.1, 86.4 136.8, 86.4 127.5 M86 127 C84.4 123.7, 88.9 123.9, 92.3 120.7 M84.6 125 C86.8 122.1, 90.1 120.9, 89.7 122.4 M91 122 C91 122, 91 122, 91 122 M91 122 C91 122, 91 122, 91 122"/><path class="sk-f1" d="M137 122L165 122Q170 122 170 127L170 155Q170 160 165 160L137 160Q132 160 132 155L132 127Q132 122 137 122Z"/><path class="sk-l1 sk-hatch" d="M134.8 125.2 C134.8 125.2, 134.8 125.2, 134.8 125.2 M134.8 125.2 C134.8 125.2, 134.8 125.2, 134.8 125.2 M135.6 140.4 C137.4 134.3, 139.9 131.7, 148.1 126.3 M134.4 138.6 C137.5 135.3, 140 131.4, 147.2 124.5 M134.3 153.8 C145.3 141.8, 151.8 136.5, 159.6 126.3 M134.8 151.1 C141 144.5, 148 137, 157.8 124.1 M142.4 155.4 C149.7 147.3, 159.4 138.7, 166.9 129.2 M143.7 157.1 C150.9 148.6, 157.8 139.9, 168 128.2 M154.2 157.9 C160.4 152.1, 164.4 146, 167.8 142.8 M153.8 156.2 C159.1 153.9, 161.4 148.7, 167.7 141.1 M166.9 156.9 C167.1 156.8, 167.2 156.5, 167.4 156.1 M166.8 157 C167 156.7, 167.3 156.4, 167.5 156.2"/><path class="sk-l1" d="M134.8 121.4 C144.3 120.2, 146.2 124, 163.8 121.4 M136.9 122.8 C144.4 122.8, 154 122.8, 166 121.5 M165 122 C168.8 121.5, 171.7 125.2, 168.8 128.2 M164.1 121 C170.6 123.5, 168.5 125.5, 168.8 128.9 M172.1 128.6 C168.6 134.6, 169.8 137.4, 171.4 156.9 M169.6 126.1 C169.6 136.3, 170 145.5, 169.6 155.7 M170 155 C169.5 159.9, 168.6 162, 164.5 162.2 M170.3 154.1 C170.3 158.2, 165.9 159.6, 162.9 157.9 M163.1 161.2 C155.6 159.2, 145.6 160.2, 139.1 160.3 M164.1 160.9 C156.8 161.2, 149.4 159.8, 137.9 160.7 M137 160 C134.6 161.5, 133.8 159.5, 130.9 154.4 M137.8 158.8 C132.1 161.6, 132.5 158, 134.1 154.8 M133.3 156.2 C134.4 146.3, 133.6 141.9, 130.7 127.4 M132.1 153.9 C132.3 145.1, 131.1 135.4, 131.5 127.1 M132 127 C131.2 124.9, 132.6 121, 137.4 120.1 M131.4 128 C132.5 124.8, 132.7 121.2, 137.6 122.9 M137 122 C137 122, 137 122, 137 122 M137 122 C137 122, 137 122, 137 122"/><path class="sk-f1" d="M183 122L211 122Q216 122 216 127L216 155Q216 160 211 160L183 160Q178 160 178 155L178 127Q178 122 183 122Z"/><path class="sk-l1 sk-hatch" d="M180.7 125.3 C180.7 125.3, 180.7 125.3, 180.7 125.3 M180.7 125.3 C180.7 125.3, 180.7 125.3, 180.7 125.3 M182.2 139.2 C184.1 133.6, 189.4 129.2, 192.7 124.2 M180.9 139.3 C184.8 132.7, 190.7 129.5, 192.8 125 M181 152.5 C189.3 140.8, 199.4 131.6, 206.9 126.6 M180.8 151.4 C186.9 145.4, 193.8 138, 204.1 125.5 M190.2 156.6 C195.1 148.8, 204.6 139.7, 213 130.1 M188.7 157.8 C194.4 149.7, 202.3 143.1, 213.3 127.6 M202.7 155.8 C205.1 150.2, 210.7 145.6, 215.4 144 M201.2 156.4 C204.9 152.4, 211.8 146.1, 212.9 142.1 M212.8 157.1 C212.8 156.9, 213.2 156.6, 213.5 156.3 M212.7 157.1 C213 156.8, 213.2 156.5, 213.4 156.3"/><path class="sk-l1" d="M182.7 123.6 C189.6 122.6, 195.3 120.1, 212.4 122.3 M183.7 121.2 C192.6 122.1, 202.6 123, 210.7 120.9 M211 122 C215.8 120.4, 213.8 123.2, 215.6 126.1 M212.9 120.5 C214.4 121.9, 216.1 122.5, 215.7 127.3 M214.3 125.3 C214.8 133.7, 217.5 141.4, 214.2 156.8 M215.4 126.5 C214.8 133.4, 215.5 139.6, 215.1 155.9 M216 155 C215.1 156.6, 213.7 161.9, 210.8 161.5 M216.1 154.3 C216 156.4, 216.2 157.7, 213.3 161.5 M210.4 158.6 C198.7 162, 190.4 161.2, 185.1 161.3 M211.1 160.9 C201.3 160.6, 190.5 159.7, 181.9 161 M183 160 C181.7 162, 179.8 156.3, 178.9 153.4 M181.7 158.9 C179 160.1, 180.3 157.6, 177.8 155.2 M177.3 154.2 C176.3 143.7, 177.8 134.3, 177.4 128.4 M177.3 155.2 C177.2 145.2, 178 134, 178.9 126.6 M178 127 C178 121.6, 180.6 122.4, 182.5 123.9 M178.3 126.6 C178.2 122.4, 180.4 121.4, 185.5 123.4 M183 122 C183 122, 183 122, 183 122 M183 122 C183 122, 183 122, 183 122"/><path class="sk-f1" d="M229 122L257 122Q262 122 262 127L262 155Q262 160 257 160L229 160Q224 160 224 155L224 127Q224 122 229 122Z"/><path class="sk-l1 sk-hatch" d="M227.3 124.7 C227.3 124.7, 227.3 124.7, 227.3 124.7 M227.3 124.7 C227.3 124.7, 227.3 124.7, 227.3 124.7 M228.7 138.1 C228 135.7, 233.8 132.2, 237.2 126 M227.4 138.1 C229.5 135.2, 234.3 131.3, 238.4 125.5 M227.8 151.2 C233 145.2, 237.7 137.6, 249.9 127 M226.8 151.8 C232.2 145.7, 238.8 138.5, 250.3 124.6 M234.3 157.1 C240.2 149.8, 245 144.6, 259.1 126.6 M234.3 157.6 C243.4 146.2, 254.7 134, 258.6 129.2 M246.8 158 C249.3 153, 256.5 150, 258.5 140.9 M246.4 156.6 C250.4 154, 254.8 147.4, 260.3 143.1 M258.8 157.1 C258.9 157, 259.2 156.5, 260 155.8 M258.5 157.3 C259 156.7, 259.6 156.1, 260 155.6"/><path class="sk-l1" d="M230.6 121.3 C234.9 120.6, 240.1 120.5, 256.7 123.2 M228.3 121.7 C240.8 121.3, 251.1 121, 257.6 122.6 M257 122 C258.4 123.8, 260.4 125.6, 262.3 128.5 M257.2 120.1 C258.2 120.3, 263.7 124.6, 262.6 125.8 M260.9 126.5 C261.1 137.1, 260.8 145.4, 261.3 156.8 M261.2 126.8 C262.1 136.2, 261 147.2, 262.8 154 M262 155 C260.7 157.8, 258.9 161.9, 257 160.9 M261.8 154.5 C261.7 159.6, 261.5 160.9, 258.6 160.2 M257.7 160.3 C251.8 160.4, 246.4 162.3, 231.1 157.9 M258 160.9 C251.4 160.1, 245 159.5, 228.2 159 M229 160 C224.4 158.1, 225.7 157.4, 222.5 156.7 M230 159.1 C225.8 158.5, 223.2 157.2, 221.6 155.5 M225.7 156.5 C222.5 146.6, 222.1 137.8, 224.2 125 M224.7 154.2 C223.6 145.4, 224.2 132.7, 224 126.1 M224 127 C224.9 122.7, 224.2 123.8, 227.6 123.4 M225.1 125.2 C223.9 125.1, 228.1 121.6, 228.3 123.9 M229 122 C229 122, 229 122, 229 122 M229 122 C229 122, 229 122, 229 122"/><path class="sk-f1" d="M45 172L73 172Q78 172 78 177L78 205Q78 210 73 210L45 210Q40 210 40 205L40 177Q40 172 45 172Z"/><path class="sk-l1 sk-hatch" d="M42.9 175.1 C42.9 175.1, 42.9 175.1, 42.9 175.1 M42.9 175.1 C42.9 175.1, 42.9 175.1, 42.9 175.1 M41.8 190.5 C49.1 184.5, 49.8 179.3, 56.2 173.4 M42.4 188.4 C46.9 185, 48.7 182.3, 54.4 175.5 M44.3 204.6 C47.6 194.9, 56.2 187.6, 67.6 176.8 M42.5 202.4 C48 194.6, 54.7 187.2, 66.9 175.5 M48.7 212.3 C59 196.7, 70.5 182.9, 77 175.6 M48 210.1 C58.2 199.3, 67.8 189.4, 77.7 176.6 M58 209.2 C66.8 207.3, 68.2 199.9, 77.8 190.2 M58.8 210.1 C64.3 207.8, 67.2 202.2, 77.2 189.9 M72.4 211.3 C73.4 208.7, 74.3 207.3, 76.7 205.2 M71.7 210.8 C73.7 208.7, 75.6 206.2, 77.1 204.9"/><path class="sk-l1" d="M44.1 173.4 C50.2 173.7, 54.9 171.7, 70.9 174 M45 172.3 C51.1 171.3, 58.5 172, 72.3 172.1 M73 172 C75.4 172.8, 76.9 173.6, 79.1 176.5 M71.5 174 C77.1 173.7, 76.2 171.6, 79.5 179.3 M77.6 177.7 C76.6 186.2, 77.7 199.4, 78.5 206.7 M77 177.2 C77.9 183.4, 79.4 191.4, 78.3 204.2 M78 205 C76.3 208.9, 78.4 211.9, 73.3 210.3 M77.5 204.6 C77.4 207.8, 76.8 209, 73.9 208.8 M75 212.1 C64.9 208.8, 56.8 208.9, 47.1 208.9 M72.8 210.8 C65.9 209.5, 56 209.4, 44.5 209.3 M45 210 C41.5 208.6, 41.7 208.5, 40.6 205.7 M43.9 209.2 C42.7 212, 41 206.8, 40.4 205.8 M39.7 204.5 C39.6 199.5, 41.5 191.4, 41 176 M40 205.5 C40.7 193.4, 38.9 183.5, 39.1 177.9 M40 177 C41.7 173.8, 42.3 170.8, 47.1 172.8 M42 178.1 C39.7 172.8, 40.7 171.9, 46.2 174.4 M45 172 C45 172, 45 172, 45 172 M45 172 C45 172, 45 172, 45 172"/><path class="sk-f1" d="M91 172L119 172Q124 172 124 177L124 205Q124 210 119 210L91 210Q86 210 86 205L86 177Q86 172 91 172Z"/><path class="sk-l1 sk-hatch" d="M88.8 175.2 C88.8 175.2, 88.8 175.2, 88.8 175.2 M88.8 175.2 C88.8 175.2, 88.8 175.2, 88.8 175.2 M88.3 189.4 C93.1 186.5, 94.2 182.2, 100.7 175.3 M89 189.1 C94.2 184.7, 97.4 178.7, 100.1 176.1 M87.3 202.6 C96.5 193.3, 104.2 182.4, 115 172.8 M89.1 201.9 C94.5 195, 100.7 187.9, 113.1 174.7 M95.4 205.4 C105.9 196.5, 115.5 188.6, 121.8 178 M96.3 207 C103.4 199.9, 110.2 191.7, 121.7 177.5 M109.8 207.7 C113 203, 114.7 198.7, 124.1 193 M109.5 206.4 C112.4 203.6, 116.7 197.9, 121.1 192.4 M120.9 207 C121 206.7, 121.2 206.4, 121.4 206.2 M120.7 207 C121 206.7, 121.3 206.5, 121.5 206.3"/><path class="sk-l1" d="M91.9 171.1 C95.5 171.7, 104.1 172.1, 119.6 170.5 M91.8 172.9 C99.3 172.8, 107.1 172.2, 119.3 171.5 M119 172 C122.4 171.8, 123.5 171.7, 125.9 178.9 M120.2 173.5 C120.9 172.1, 123.8 173.7, 126.4 177.7 M124.2 178.9 C122.9 184, 125.4 192.3, 125.6 206.7 M125 177.5 C125.2 186.1, 124.9 196.7, 123.8 204.5 M124 205 C121.9 210.1, 123.5 211.8, 119.5 209.6 M123.2 204.8 C123 206, 122.1 212.2, 119.2 212.4 M117.9 209.4 C107.9 211.5, 101.6 209.9, 93.1 209.9 M119.8 210.8 C108.2 210.4, 99.3 210.7, 90.8 209.5 M91 210 C88.6 209.1, 87.6 209.6, 84.2 204.7 M92.3 209.4 C89.6 210.4, 83.9 206.4, 84.2 206.2 M88.1 206.9 C85.8 196.8, 85.8 183.8, 87.7 177 M85.2 204.5 C85.5 199.1, 85.8 193.4, 86.5 177.4 M86 177 C84.1 174.9, 85.9 172.2, 92.2 172.2 M84.4 176.7 C85.4 175.5, 88.4 172.1, 89 169.9 M91 172 C91 172, 91 172, 91 172 M91 172 C91 172, 91 172, 91 172"/><path class="sk-fbad" d="M137 172L165 172Q170 172 170 177L170 205Q170 210 165 210L137 210Q132 210 132 205L132 177Q132 172 137 172Z"/><path class="sk-lbad sk-dash" d="M136.7 170 C143.3 170.4, 147.2 172, 166.9 173.1 M136 172.1 C145.3 172.8, 153.3 171.6, 165.7 171.2 M165 172 C166.7 171.3, 169.7 175.1, 167.9 175.6 M165.3 173.3 C168.3 173.8, 168.1 174.7, 167.8 177 M170.5 175 C171.2 186.4, 170.1 199.9, 170 206.7 M169.8 177.7 C169.3 184.7, 169.1 193.8, 170.6 205.7 M170 205 C170 208.5, 169 209.6, 165.7 211.5 M169.1 207.1 C171.4 207.6, 170.3 211.3, 167.4 211.8 M166.8 210.3 C156.9 210.4, 147 207.9, 139.1 210.3 M165.2 210.8 C153.5 209, 142.9 210.6, 138 209.7 M137 210 C135.1 211.6, 133.6 208, 133.4 204.2 M135 209.4 C136 209.6, 130.8 206.2, 131.6 203.8 M133.1 203.6 C130.5 196, 131.7 187.8, 134.1 177.5 M131.9 205.2 C132.1 196.4, 131.2 187.1, 132.1 176.1 M132 177 C130.5 175.5, 132.9 172.9, 135.6 174.1 M130.9 176 C131.2 174.3, 132.7 169.7, 138.5 172.6 M137 172 C137 172, 137 172, 137 172 M137 172 C137 172, 137 172, 137 172"/><path class="sk-lbad sk-thick" d="M140.4 183.2 C143.5 187.7, 149.6 189.8, 158.8 199.4 M141.4 181.3 C147 188.4, 152.1 194.3, 159 199"/><path class="sk-lbad sk-thick" d="M161.6 182.1 C156.2 186.6, 154.8 189.8, 142.2 202 M159.8 182.7 C155.1 188.6, 148.2 194.3, 141.4 200.9"/><path class="sk-f1" d="M183 172L211 172Q216 172 216 177L216 205Q216 210 211 210L183 210Q178 210 178 205L178 177Q178 172 183 172Z"/><path class="sk-l1 sk-hatch" d="M181.2 174.8 C181.2 174.8, 181.2 174.8, 181.2 174.8 M181.2 174.8 C181.2 174.8, 181.2 174.8, 181.2 174.8 M179.8 190.4 C185.1 184.9, 187.8 182.3, 193.1 175.9 M180.4 189.9 C184.4 185.8, 187.1 180.8, 192.2 175.3 M181.2 203.7 C189 194.6, 192.4 190.5, 203.8 175.8 M181.1 201.6 C188.4 193.4, 197.7 183.9, 203.6 174.8 M190.6 205.4 C194.6 196.8, 203.8 191.4, 214.1 178 M189.8 207.7 C193.8 200.4, 199.7 194.7, 213 179.3 M202.1 206.1 C205 200.7, 207.5 198.9, 215.5 191.7 M200.3 206.1 C205.6 202.3, 209.6 195.2, 214.3 191.6 M212.6 207.1 C212.9 206.9, 213.3 206.5, 213.8 205.6 M212.5 207.2 C212.9 206.7, 213.3 206.3, 213.8 205.8"/><path class="sk-l1" d="M182.1 169.8 C187.9 171.5, 195.2 173.6, 209.4 170.5 M183.5 171.1 C193.4 172.1, 204.4 172.8, 211.4 172.4 M211 172 C214.7 173.6, 216.8 175.5, 215.4 176 M212.3 172.4 C215 170.7, 217.3 173.8, 215.6 179 M217.7 177.4 C217.8 187.7, 215.1 192.3, 213.9 206.6 M215.3 176.2 C215.7 186.9, 216.3 195.5, 215.6 204 M216 205 C215.2 206.4, 213.2 209.5, 212.2 210.3 M214.6 203.1 C216.8 209, 214.8 207.5, 212.1 209 M211 209.4 C202.6 211.5, 197.4 209.9, 185.1 207.9 M210.9 210.7 C202.1 210.1, 192.4 210.4, 182.4 210.2 M183 210 C178.9 208.3, 179.5 210.2, 179.1 206.5 M181.2 209.7 C178.7 211.5, 175.5 210.4, 178.2 204.5 M179.4 204 C177.1 196.2, 178.7 183.8, 177.2 175.1 M178.6 205.5 C177.3 194.5, 178.3 184.4, 178.6 177.4 M178 177 C178.2 173.3, 178.6 171.4, 184.2 172.9 M178.6 177.6 C176.6 174.6, 182.1 170.2, 183.2 173.6 M183 172 C183 172, 183 172, 183 172 M183 172 C183 172, 183 172, 183 172"/><path class="sk-f1" d="M229 172L257 172Q262 172 262 177L262 205Q262 210 257 210L229 210Q224 210 224 205L224 177Q224 172 229 172Z"/><path class="sk-l1 sk-hatch" d="M227.1 174.9 C227.1 174.9, 227.1 174.9, 227.1 174.9 M227.1 174.9 C227.1 174.9, 227.1 174.9, 227.1 174.9 M226.4 189.3 C231.8 184, 233.3 179.4, 238.3 172.9 M226.9 188.6 C229.5 186.1, 231.3 182.2, 238.4 175.1 M227.9 202.4 C233 193.6, 240.1 185.6, 251.1 176.1 M227.1 201.9 C234.3 194.4, 243.4 184.9, 249.8 176.1 M230.7 210.4 C238 199.9, 248.5 192.3, 262.2 176.6 M231.5 209.9 C243 199.7, 252.3 186, 260.2 176.4 M243 212.1 C247.6 205.7, 253.1 199.7, 260.1 191.4 M244.4 210 C249 206.2, 254.1 199.4, 260.8 191.1 M255.5 211.6 C257.1 209.8, 259 208.9, 260.4 204.3 M255.4 211.5 C257.3 209, 258.8 206.6, 260.9 204.2"/><path class="sk-l1" d="M229.9 171.9 C233.2 174, 239.9 174.1, 258.1 171.3 M228.1 171.6 C236 171.4, 241.8 170.8, 256.1 171.8 M257 172 C261.7 172.6, 263.4 173.5, 262.2 178.3 M256.6 171.9 C258.8 174.1, 259.8 175.9, 262.5 177.4 M259.9 178.5 C264 186.7, 262.8 196.3, 261.1 206.5 M261.1 176.5 C261.6 184, 262.5 189.7, 261 204.3 M262 205 C260.8 207.6, 258.3 209.5, 258.4 209.6 M260.3 203.3 C262.5 207.2, 260.1 210.7, 257.4 207.6 M258.3 211.1 C250.1 209.9, 242.2 210.9, 231.1 208.9 M257.9 210.7 C252.2 209.5, 244.7 210.2, 228.6 210.4 M229 210 C226 208.8, 225.4 206.9, 222.7 205.5 M229.6 209.8 C225.5 209.9, 223.4 210, 222 204.8 M223.4 206.4 C224.1 194.7, 223.7 187.3, 224 176.1 M223.8 204.6 C224.4 194.7, 225.2 183, 223.7 176.9 M224 177 C225 174.4, 226.7 172.8, 229.3 172.4 M225.4 176.1 C222.4 172.2, 224.7 170.4, 231.1 174.1 M229 172 C229 172, 229 172, 229 172 M229 172 C229 172, 229 172, 229 172"/><text class="sk-t" x="153" y="270" font-size="20" text-anchor="middle">10% of the numbers</text><text class="sk-t" x="153" y="296" font-size="20" text-anchor="middle">become 0 in training,</text><text class="sk-t" x="153" y="322" font-size="20" text-anchor="middle">at random</text><path class="sk-l0" d="M331.7 235 C378.4 239.2, 425.2 236.6, 560.3 237.7 M331.6 236.9 C387.5 235.6, 442.3 236.4, 561.6 235.6"/><path class="sk-f4" d="M348 116L384 116Q388 116 388 120L388 230Q388 234 384 234L348 234Q344 234 344 230L344 120Q344 116 348 116Z"/><path class="sk-l4 sk-hatch" d="M347.1 118.9 C347.1 118.9, 347.1 118.9, 347.1 118.9 M347.1 118.9 C347.1 118.9, 347.1 118.9, 347.1 118.9 M345.4 131.3 C349.5 128.2, 356.4 120.2, 360.4 119.6 M345.9 132.5 C348.8 130.9, 351.3 126.6, 359 119.6 M344.8 148.6 C355.3 134.3, 363.6 127.1, 371.1 118.2 M347.3 147.3 C351.7 141.2, 357.1 134.6, 370.3 118.7 M346.9 159.1 C356.5 150.9, 364.2 139.8, 383.8 118.1 M346.7 159.9 C361.1 143.9, 373.2 130.1, 381.7 118.9 M347.7 172.3 C360.1 160.5, 372.7 142, 387.2 131.9 M346.3 173.7 C356 164.8, 365.8 153.9, 385.5 130 M345.7 188.1 C360.3 172.8, 376.2 155.6, 386.1 143 M346.9 188.5 C355.7 177.8, 363.7 166.2, 385.9 144.5 M346.1 202.4 C356.2 190, 363.5 183.7, 384.9 156.8 M346.2 200.9 C362 183.8, 375.7 168, 384.8 156.8 M346.4 213.6 C356.6 202.5, 367.9 191.7, 384.5 169.9 M346 215.3 C356.4 202.2, 367.7 189.4, 385.1 170.1 M346.4 230.9 C357.8 219.2, 363.1 209.6, 383.9 186.8 M347.5 228.5 C355.2 218.4, 363.8 210.6, 385.9 185.3 M355.1 232.8 C366.5 222.7, 375.4 212.6, 385.6 197.4 M357.4 230.6 C363.4 224, 371.9 213.9, 385.9 198.4 M367.4 229.7 C373.6 227.8, 379.2 223, 384.2 212 M367.6 230.7 C375 223.2, 382.5 217.2, 384.9 212.3 M380.5 231.9 C382.2 229.4, 384.1 228.2, 385.4 225.9 M380.2 231.3 C381.6 230.2, 382.9 228.4, 385.4 225.9"/><path class="sk-l4" d="M349.6 116.9 C354.9 115.4, 362.5 114.7, 384.7 114.4 M348.3 115.4 C357.2 114.6, 368.1 116.5, 384.5 115 M384 116 C387.3 115.1, 385.8 118.6, 389.3 120.5 M385.5 115.2 C384.4 118.2, 385.7 117.6, 389.9 118.1 M386.8 118.9 C386.9 158.8, 387.8 197.6, 386.6 231.4 M387.9 120.1 C386.5 151.7, 388 181.8, 387.4 230.7 M388 230 C388.4 231.4, 387.7 235.7, 385.8 234.9 M385.9 230.7 C390.5 231.3, 387.9 231.9, 386 234.6 M385 233.3 C369.9 235.5, 357.3 233.9, 350.1 234.4 M383 234.7 C372.3 233.8, 361.6 234.1, 347 234.8 M348 234 C347.2 235.8, 345.3 230.7, 343.6 228.9 M347.6 234.1 C346.5 231.6, 346.2 233.7, 346.2 227.8 M344.8 230.5 C341.3 189.9, 344.5 147.1, 345.1 120.6 M343.7 229.2 C342.9 194.3, 344.5 159.1, 344.6 120.3 M344 120 C341.9 115.3, 345 114.5, 349.2 117.7 M342.3 121.4 C341.9 117.4, 344.3 117.3, 350.4 116.3 M348 116 C348 116, 348 116, 348 116 M348 116 C348 116, 348 116, 348 116"/><path class="sk-f4" d="M404 224L428 224Q430 224 430 226L430 232Q430 234 428 234L404 234Q402 234 402 232L402 226Q402 224 404 224Z"/><path class="sk-l4" d="M404.3 223.8 C410.4 222, 415.3 222.6, 430 225 M404.7 224.8 C411.9 224.9, 419.6 224, 428.9 224.9 M428 224 C428.3 222.6, 428.1 225, 431.7 227.7 M428.7 223 C428.5 222.9, 431 225.9, 432.3 228.4 M429.7 225.8 C430.6 227.3, 429.7 229.5, 430.4 232.4 M430.3 226.1 C430 227.5, 429.8 228.5, 430.1 231.9 M430 232 C428 234.9, 429.9 233.4, 429.9 232.4 M432.2 230.6 C429.8 233.6, 427.7 236, 427.1 233.9 M427.5 234.2 C416.8 235, 409.4 232.5, 406.1 234.9 M428.6 234.7 C419.3 234.6, 410.8 234, 404.2 234.9 M404 234 C400.7 233.8, 403.3 234.1, 400.4 230.4 M404.8 234.1 C404.3 235.8, 400 234.2, 400.5 232.5 M401.9 232.5 C402.4 229.8, 402.4 228.4, 402.4 226.3 M402.1 232 C401.9 230.6, 402 229.1, 402.1 225.7 M402 226 C400.3 223.2, 403.4 223.3, 402.5 223.2 M400.8 226.7 C399.8 223.6, 405 222.9, 404.8 222.1 M404 224 C404 224, 404 224, 404 224 M404 224 C404 224, 404 224, 404 224"/><path class="sk-f4" d="M444 224L468 224Q470 224 470 226L470 232Q470 234 468 234L444 234Q442 234 442 232L442 226Q442 224 444 224Z"/><path class="sk-l4" d="M443.1 222.6 C447.8 225.7, 452.5 223.1, 466.9 223.3 M445 224 C451.8 224.8, 459.6 223.3, 467.2 224.7 M468 224 C471 222.1, 468.4 224, 472.1 224.5 M467.8 222.8 C469.9 224.6, 469.2 227, 467.7 227.6 M469.8 226 C469.9 227.8, 470.6 228.8, 469.9 232.4 M469.9 226.1 C470.1 228.4, 470 230.9, 470.3 232.3 M470 232 C470 233.3, 469.5 235.6, 470 234.2 M472 232.9 C472.2 235.2, 469.9 235.1, 469.3 233.2 M465.9 235.1 C464.7 233.8, 458.6 234.9, 446.1 235.4 M468 234.7 C458.7 233.2, 450.8 233.9, 443.2 235.1 M444 234 C441.3 231.9, 443.3 232.5, 443.6 229.9 M446 234.2 C444.7 235.1, 441 234, 442 230.1 M441.6 231.5 C441.8 230.8, 442.2 228.1, 442.6 226.5 M441.7 232.2 C442.1 230, 441.8 227.7, 441.9 225.9 M442 226 C440.7 223.8, 444.4 224, 444.3 225.1 M441.2 226 C439.6 222.4, 443.3 225.6, 443.2 224.8 M444 224 C444 224, 444 224, 444 224 M444 224 C444 224, 444 224, 444 224"/><path class="sk-f4" d="M484 224L508 224Q510 224 510 226L510 232Q510 234 508 234L484 234Q482 234 482 232L482 226Q482 224 484 224Z"/><path class="sk-l4" d="M481.8 225.9 C489.7 225.1, 494 223.7, 508.2 225.9 M483.2 223.2 C491.7 224.8, 499.6 224.9, 507.7 224.4 M508 224 C509.3 226, 508.6 223, 508.1 225.6 M507 222.5 C511.3 226.4, 507.5 222.9, 508.2 226.8 M509.9 226.2 C510.6 228.2, 510.2 230.4, 509.4 232.4 M510.2 226.2 C509.7 228.1, 510.3 230.3, 509.9 232 M510 232 C512 231.6, 509 233.4, 510.2 236.1 M511.9 230.8 C509.5 231.8, 507 234.2, 506.4 232.5 M508.8 236 C503.3 232.7, 498.2 232.9, 486.1 235.9 M507.4 234.6 C502.9 234, 498.2 233.8, 484.5 233 M484 234 C481.8 234.3, 483.2 235.3, 482.4 233.8 M482.7 234.3 C485.1 234.3, 481.9 233.8, 483.4 232.8 M481.3 231.9 C482.5 230.5, 481.9 229.1, 481.3 226.6 M481.9 231.7 C482.2 230.7, 482.3 228.7, 481.8 226.2 M482 226 C481.1 224.3, 481 224.7, 486.1 222.6 M481.6 225.3 C479.5 226.2, 481.6 223.2, 481.7 222.6 M484 224 C484 224, 484 224, 484 224 M484 224 C484 224, 484 224, 484 224"/><path class="sk-f4" d="M524 224L548 224Q550 224 550 226L550 232Q550 234 548 234L524 234Q522 234 522 232L522 226Q522 224 524 224Z"/><path class="sk-l4" d="M524.9 224.8 C527.1 223.8, 535.6 223.6, 549.6 224.1 M523.6 224.6 C533.8 224.2, 541.8 223.6, 548.1 224.1 M548 224 C547.6 225.5, 548.9 226.4, 548.5 226.8 M546.1 222.3 C547.7 223, 550.8 224, 548.6 226.1 M550 226.4 C550 227.4, 549.8 229.7, 550.3 232.4 M549.8 226.2 C549.8 227.8, 549.8 229.6, 550.2 231.7 M550 232 C549.6 234.4, 548.6 235.6, 545.9 233.6 M551.8 233.1 C551.9 233.4, 549.2 233.2, 548.6 231.8 M547.2 232.4 C541.9 232.2, 537.8 235.9, 526.1 232 M549 234.6 C542.3 234.8, 536 233.7, 523.5 233.1 M524 234 C522.3 232.4, 523.2 233.6, 521.3 233.3 M523.9 234.3 C520.5 233.5, 522.9 233.6, 519.7 230.5 M522.4 232.3 C521.9 230.2, 521.7 228.8, 521.5 225.5 M522.1 231.9 C522.2 230.1, 521.9 227.4, 521.7 225.8 M522 226 C521.5 224.9, 522 225.4, 523.4 224.5 M522.1 224.5 C524.4 225.1, 525 225.8, 525.1 225.3 M524 224 C524 224, 524 224, 524 224 M524 224 C524 224, 524 224, 524 224"/><text class="sk-t sk-b" x="396" y="140" font-size="20" text-anchor="start">90%</text><text class="sk-t" x="484" y="212" font-size="18" text-anchor="middle">10% for the rest</text><text class="sk-t" x="447" y="282" font-size="20" text-anchor="middle">the target is never</text><text class="sk-t" x="447" y="308" font-size="20" text-anchor="middle">100% sure</text></svg><figcaption>In short: dropout hides a part of the numbers, and label smoothing softens the answer. Both stop the model from being too sure.</figcaption></figure>

### Residual dropout

> [!PAPER] · §5.4
> [![The Residual Dropout paragraph of Section 5.4: dropout on the output of each sub-layer, before it is added to the sub-layer input and normalized, and on the sums of the embeddings and the positional encodings, with a rate of P_drop = 0.1 for the base model](/img/papers/transformer/p5-dropout.png)](/img/papers/transformer/p5-dropout.png)
>
> **What it says:** "We apply dropout to the output of each sub-layer, before it is added to the sub-layer input and normalized. In addition, we apply dropout to the sums of the embeddings and the positional encodings in both the encoder and decoder stacks. For the base model, we use a rate of Pdrop = 0.1."
>
> **What it means:**
>
> Picture a team where any member may be absent on a given day. No one can rely on one colleague to do a job, so the team learns to spread each skill over several people. Dropout does this to the numbers of a network. At each step, it sets a random 10% of them to zero, and the network must still give the right answer.
>
> The place matters. Recall the shape of each sub-layer from Part 2: output = LayerNorm(x + Sublayer(x)). Dropout acts on Sublayer(x) only, before the sum. The residual path x always passes through whole. So the noise hits what each layer adds, but never cuts the main road through the stack.
>
> The second place is the input: the token embedding plus the position code. Here dropout hides parts of each input vector, so the model cannot depend on a few exact numbers of one word.

> [!DEFINITION] Dropout
> During training, each number of a vector is set to 0 with probability p, and the numbers that stay are divided by 1 − p. The division keeps the mean of the vector unchanged. At inference, dropout does nothing.

We ran a PyTorch dropout layer with p = 0.1 on ten ones, and then on one million:

```text
training : [1.111, 1.111, 1.111, 1.111, 0.0, 1.111, 1.111, 1.111, 1.111, 1.111]
inference: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
on 1,000,000 ones: zeros 99,828, mean 1.0002
```

One of the ten ones became 0, and the other nine became 1/0.9 = 1.111. On a million values, 99,828 were dropped, about 10%, and the mean stayed at 1.0002. So the next layer sees the same average signal in training and at inference.

**Method 1: from scratch.** Dropout is three operations. Draw a random mask of 1s and 0s, multiply, and scale up what is left.

```python
def dropout_by_hand(x, p=0.1, training=True):
    if not training:
        return x                                   # at inference dropout does nothing
    keep = torch.empty_like(x).bernoulli_(1 - p)   # 1 with probability 1 - p, else 0
    return x * keep * (1 / (1 - p))                # zero the dropped values, scale up the kept ones
```

`bernoulli_(1 - p)` is a coin toss for each number: it gives 1 with probability 0.9 and 0 with probability 0.1. The `training` flag is the switch that `model.train()` and `model.eval()` flip in a real network.

**Method 2: with the library.** `nn.Dropout(0.1)` draws its mask from the same random-number generator in the same way. So if we set the same seed before each call, the two masks should be the same, number for number. We tested it on 64 tokens of $$d_{\text{model}} = 512$$ random numbers:

```text
same seed: max abs difference 0.0e+00; zeros 3301 of 32768 (10.07%)
mean of x -0.0131, mean after dropout -0.0129; inference: True
```

Our function and the library dropped the same 3,301 numbers and gave identical outputs. In inference mode both return the input unchanged ("True"). The mean moved only from −0.0131 to −0.0129, because the scale of 1/0.9 makes up for the dropped values.

Count the dropout places in the base model. Each of the 6 encoder layers has 2 sub-layers, so 12. Each of the 6 decoder layers has 3, so 18. Add the 2 embedding sums, and the total is 32. The released Marian model uses the same rate: its configuration has `dropout 0.1`, with no extra dropout inside attention or the feed-forward layer.

### Label smoothing

> [!PAPER] · §5.4
> [![The Label Smoothing paragraph of Section 5.4: label smoothing of value epsilon_ls = 0.1, which hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score](/img/papers/transformer/p5-smoothing.png)](/img/papers/transformer/p5-smoothing.png)
>
> **What it says:** "During training, we employed label smoothing of value ϵls = 0.1. This hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score."
>
> **What it means:**
>
> At each position, the decoder gives a probability to every token of the vocabulary. The normal target says: the correct token gets 100%, all others get 0%. To reach that target, the model pushes its scores toward infinity and becomes more and more certain. A model that is always certain is often wrong with full confidence, and small differences between good choices are lost.
>
> Label smoothing changes the target. The correct token gets 90%, and the other 10% is spread over the whole vocabulary. Now the best answer is no longer "100% sure". The model is rewarded for a high but not total confidence, and it keeps some probability for other tokens.
>
> The trade in the last sentence is honest. Perplexity measures how surprised the model is by the correct text, so a less certain model scores worse on it. But the model picks the correct word more often, and its translations score higher. The paper prefers the better translations.

> [!DEFINITION] Perplexity
> The exponential of the mean cross-entropy loss per token. A perplexity of 4 means the model is as unsure as if it chose fairly between 4 tokens at each position. Lower is better, and 1 means the model is always certain and right. BLEU, the translation score, is defined in Part 6.

The smoothed target for token $$k$$, when the correct token is $$y$$ and the vocabulary has $$V$$ tokens, is:

$$
q_k = (1-\epsilon)\cdot[k = y] + \frac{\epsilon}{V}, \qquad \mathcal{L} = -\sum_{k=1}^{V} q_k \log p_k
$$

Read it left to right. $$[k = y]$$ is 1 for the correct token and 0 for the others. So the correct token gets $$1 - \epsilon$$ plus its share of the spread, and every token gets $$\epsilon / V$$. The loss is the cross-entropy between this target $$q$$ and the model's prediction $$p$$. With $$\epsilon = 0$$ it is the normal loss, $$-\log p_y$$.

This is the form of the method's original paper. Some code spreads $$\epsilon$$ over the $$V - 1$$ wrong tokens only; for a large $$V$$ this changes almost nothing.

A tiny example with $$V = 5$$ words, where word 0 is correct. The target becomes $$0.9 + 0.1/5 = 0.92$$ for word 0, and $$0.1/5 = 0.02$$ for each other word.

<figure class="fig"><svg viewBox="0 0 780 180" role="img" aria-label="Two target distributions over a vocabulary of five words. Without smoothing, the correct word gets 1.00 and the others 0. With label smoothing of 0.1, the correct word gets 0.92 and each other word gets 0.02."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="34.0" text-anchor="start">Target without smoothing</text><text class="t-tick t-strong" x="92.0" y="60.0" text-anchor="end">word 0 ✓</text><g class="mark"><title>word 0 ✓: 1.00</title><rect class="s1" x="100.0" y="47.0" width="220.0" height="16.0" rx="3"/></g><text class="t-val" x="326.0" y="60.0" text-anchor="start">1.00</text><text class="t-tick" x="92.0" y="84.0" text-anchor="end">word 1</text><g class="mark"><title>word 1: 0.00</title><rect class="s1" x="100.0" y="71.0" width="2.0" height="16.0" rx="3"/></g><text class="t-val" x="108.0" y="84.0" text-anchor="start">0.00</text><text class="t-tick" x="92.0" y="108.0" text-anchor="end">word 2</text><g class="mark"><title>word 2: 0.00</title><rect class="s1" x="100.0" y="95.0" width="2.0" height="16.0" rx="3"/></g><text class="t-val" x="108.0" y="108.0" text-anchor="start">0.00</text><text class="t-tick" x="92.0" y="132.0" text-anchor="end">word 3</text><g class="mark"><title>word 3: 0.00</title><rect class="s1" x="100.0" y="119.0" width="2.0" height="16.0" rx="3"/></g><text class="t-val" x="108.0" y="132.0" text-anchor="start">0.00</text><text class="t-tick" x="92.0" y="156.0" text-anchor="end">word 4</text><g class="mark"><title>word 4: 0.00</title><rect class="s1" x="100.0" y="143.0" width="2.0" height="16.0" rx="3"/></g><text class="t-val" x="108.0" y="156.0" text-anchor="start">0.00</text><text class="t-title" x="410.0" y="34.0" text-anchor="start">Target with ε = 0.1</text><text class="t-tick t-strong" x="482.0" y="60.0" text-anchor="end">word 0 ✓</text><g class="mark"><title>word 0 ✓: 0.92</title><rect class="s2" x="490.0" y="47.0" width="202.4" height="16.0" rx="3"/></g><text class="t-val" x="698.4" y="60.0" text-anchor="start">0.92</text><text class="t-tick" x="482.0" y="84.0" text-anchor="end">word 1</text><g class="mark"><title>word 1: 0.02</title><rect class="s2" x="490.0" y="71.0" width="4.4" height="16.0" rx="3"/></g><text class="t-val" x="500.4" y="84.0" text-anchor="start">0.02</text><text class="t-tick" x="482.0" y="108.0" text-anchor="end">word 2</text><g class="mark"><title>word 2: 0.02</title><rect class="s2" x="490.0" y="95.0" width="4.4" height="16.0" rx="3"/></g><text class="t-val" x="500.4" y="108.0" text-anchor="start">0.02</text><text class="t-tick" x="482.0" y="132.0" text-anchor="end">word 3</text><g class="mark"><title>word 3: 0.02</title><rect class="s2" x="490.0" y="119.0" width="4.4" height="16.0" rx="3"/></g><text class="t-val" x="500.4" y="132.0" text-anchor="start">0.02</text><text class="t-tick" x="482.0" y="156.0" text-anchor="end">word 4</text><g class="mark"><title>word 4: 0.02</title><rect class="s2" x="490.0" y="143.0" width="4.4" height="16.0" rx="3"/></g><text class="t-val" x="500.4" y="156.0" text-anchor="start">0.02</text></svg><figcaption>Two targets for the same position in a vocabulary of five words. Without smoothing, the correct word gets 1.00 and every other word gets 0. With label smoothing of 0.1, the correct word gets 0.92 and each other word gets 0.02.</figcaption></figure>

Now compare three predictions. One is almost certain (0.999 on word 0), one equals the target, and one is unsure (0.6).

```text
confident 0.999 : plain loss 0.0010  smoothed loss 0.6644
model = target  : plain loss 0.0834  smoothed loss 0.3897
unsure 0.60     : plain loss 0.5108  smoothed loss 0.6542
```

The normal loss loves the confident prediction: 0.0010. The smoothed loss punishes it: 0.6644, worse than the unsure one. The lowest smoothed loss, 0.3897, is at the target itself. That is the whole effect in three lines: the model is pulled toward 92%, not toward 100%.

We ran the same test on the released Marian model. It translated "The cat sat on the mat because it was tired." as "Die Katze saß auf der Matte, weil sie müde war." We then measured its probability for each token of that translation.

```text
       token  p(token)   plain  smoothed
        ▁Die     0.768   0.263     1.578
      ▁Katze     0.944   0.058     1.524
       ▁müde     0.834   0.182     1.568
mean plain loss 0.184 (perplexity 1.20),  mean smoothed loss 1.545
lowest possible smoothed loss with 58,101 tokens (prediction = target): 1.422; each other token gets 1.72e-06
```

The model gives its chosen tokens 0.834 on average, never close to 1. The smoothed loss looks large, 1.545, but even a perfect prediction cannot go below 1.422 here. The reason is the spread: each of the 58,100 other tokens should get 0.1/58,101 = 0.0000017, and that costs about 1.33 alone. We did not check how Marian was trained. So this test shows the size of the two losses, not the effect of smoothing on this model. The perplexity of 1.20 is on the model's own output, which is an easy test; the paper's perplexities in Part 6 are on human translations.

### Label smoothing in code

The paper's sentence, "label smoothing of value ϵls = 0.1", does not say where the 0.1 goes. There are two common answers, and they give different targets. PyTorch gives $$\epsilon / V$$ to every token, the correct one too, as in the formula above. Other code, the paper's own tensor2tensor library among them, gives $$1 - \epsilon$$ to the correct token and $$\epsilon / (V - 1)$$ to each wrong one. We write both.

> [!DEFINITION] Logits
> The raw scores that the last layer gives to each token, before the softmax. They can be any real number. The softmax turns them into probabilities that sum to 1. Loss functions in PyTorch take logits, not probabilities, because they compute the logarithm more exactly that way.

**Method 1: from scratch.** The first function builds the target $$q$$. The second takes the log-softmax of the logits and computes the cross-entropy with $$q$$. It can also skip padding positions, as a real training loop must.

```python
def smoothed_targets(y, V, eps=0.1, spread_over='all'):
    """The target distribution q for each position. y: (n,) correct token ids."""
    n = y.shape[0]
    if spread_over == 'all':                 # eps / V to every token, the correct one too (PyTorch, Szegedy et al.)
        q = torch.full((n, V), eps / V)
        q[torch.arange(n), y] += 1 - eps
    else:                                    # eps / (V - 1) to the wrong tokens only
        q = torch.full((n, V), eps / (V - 1))
        q[torch.arange(n), y] = 1 - eps
    return q


def smoothed_loss_by_hand(logits, y, eps=0.1, spread_over='all', ignore_index=None):
    log_p = torch.log_softmax(logits, dim=-1)              # (n, V) log probabilities
    q = smoothed_targets(y.clamp(min=0), logits.shape[-1], eps, spread_over)
    per_position = -(q * log_p).sum(-1)                   # cross-entropy between q and p
    if ignore_index is not None:                          # padding positions do not count
        keep = y != ignore_index
        return per_position[keep].mean()
    return per_position.mean()
```

**Method 2: with the library.** `nn.CrossEntropyLoss(label_smoothing=0.1)` does all of this in one call, and `ignore_index` names the padding token. We compared the two on our five-word example, on a batch with padding, and on the real Marian logits from above:

```text
5 words, logits [4.0, 0.5, 0.0, -0.5, 0.2], correct word 0, p = [0.9242, 0.0279, 0.0169, 0.0103, 0.0207]
target, eps over all 5 words     : [0.92, 0.02, 0.02, 0.02, 0.02]
target, eps over the 4 wrong ones: [0.9, 0.025, 0.025, 0.025, 0.025]
loss by hand 0.394805   CrossEntropyLoss 0.394805   difference 0.0e+00
loss with eps over the wrong words only: 0.473805
24 positions (6 of them padding), V = 1,000: by hand 11.374208   library 11.374207   difference 1.9e-06
Marian, 14 target tokens, V = 58,101: by hand 1.545421   library 1.545421   eps over the wrong tokens only 1.545445
```

Our loss equals the library's in all three cases; the 0.0000019 on the padded batch is rounding. On the Marian sentence, both give 1.545, the number of the table above.

With five words, the two readings of the paper differ clearly. One target is 0.92 for the correct word and the other is 0.90, and the losses are 0.395 and 0.474. With 58,101 tokens, the difference almost vanishes: 1.545421 against 1.545445. The share of each wrong token changes from $$0.1/58{,}101$$ to $$0.1/58{,}100$$, which is no real change. So for a translation vocabulary, you can use PyTorch's version and still follow the paper. For a small vocabulary, choose on purpose and say which one you use.

## One training step, written out {§5}

Section 5 lists its rules one by one. A training program uses them all at once, in a fixed order, many thousands of times. Here is that order on a tiny Transformer that we trained on the CPU. Its task: read a list of 3 to 8 digits and write it backwards. Lists of different lengths need padding, so every rule of this page takes part.

<figure class="fig sketch"><svg viewBox="0 0 600 470" role="img" aria-label="One training step in seven moves: forward, loss, clear the gradients, backward, clip, Adam, schedule. Then the next batch."><path class="sk-f1" d="M26 60L182 60Q194 60 194 72L194 134Q194 146 182 146L26 146Q14 146 14 134L14 72Q14 60 26 60Z"/><path class="sk-l1" d="M23.8 58.6 C59.1 61.4, 88.5 61.1, 180.3 58.6 M25.4 59.8 C79.5 61.7, 135.7 61.7, 181.9 59.2 M182 60 C189.1 58.6, 193.7 63.7, 194.5 73.7 M182.7 60.6 C192.4 59.5, 194.5 63.7, 194.7 74.2 M194 73.9 C194.8 93, 195.4 110.5, 193.6 136 M193.3 72.1 C192.8 89.1, 194 104.5, 194.4 134.9 M194 134 C192.6 141.7, 189.1 145.9, 180.7 148.2 M195.3 134.6 C192.9 140.7, 187.5 147, 179.7 143.7 M182.2 145.5 C126.1 148, 66.5 146.3, 28.2 147.3 M181 147 C144.6 145.3, 106 145.7, 27 145.8 M26 146 C19.6 147.8, 16 141.5, 12.3 132.6 M27.5 144.3 C18.5 148.1, 13 143.1, 16.3 135.2 M13.6 135.7 C16.1 111.7, 15.7 94.7, 14.4 73.3 M13.5 132.9 C13.1 110.3, 13.6 88.4, 14.3 72.6 M14 72 C14.7 65.7, 18.5 58.4, 27.3 58 M14.8 73.6 C15.5 63.3, 18.8 60.8, 27.6 61.7 M26 60 C26 60, 26 60, 26 60 M26 60 C26 60, 26 60, 26 60"/><text class="sk-t sk-b" x="104" y="97" font-size="20" text-anchor="middle">1 forward</text><text class="sk-t sk-cq" x="104" y="122.6" font-size="19.5" text-anchor="middle">predict</text><path class="sk-f2" d="M222 60L378 60Q390 60 390 72L390 134Q390 146 378 146L222 146Q210 146 210 134L210 72Q210 60 222 60Z"/><path class="sk-l2" d="M222.9 61.9 C252.6 58, 286.1 58.9, 377.6 61.3 M221.8 59 C280.4 58.5, 337.4 60.1, 378.4 58.9 M378 60 C387.8 58.1, 390 62.7, 390.9 70.5 M377.8 60.4 C384.8 61.2, 388.8 64.7, 391.1 73.4 M390.3 70.1 C388.8 87.3, 390.1 102.1, 388 136 M390.3 72.3 C390.2 86.1, 389.4 98.4, 389 133.9 M390 134 C390.7 140, 384.6 148.1, 376.8 145.7 M391.1 132.5 C391.3 142.3, 385.7 146.1, 377.9 148 M376.6 146.4 C317.6 145.3, 255.9 147.1, 224.2 147.7 M378.6 147 C335.5 146.3, 290.7 145.8, 222 145.9 M222 146 C216.1 145.9, 212 139.9, 211.5 132.1 M220.3 144.4 C214.9 147.3, 209.9 142.9, 208.6 132.8 M208.6 132.5 C209.8 116.6, 210.6 96.9, 210.8 73.8 M210.2 133.5 C209.8 116.2, 209.1 99.4, 209.9 71.2 M210 72 C211.1 61.8, 215.6 59.1, 220.6 59.9 M211.2 72.9 C211.4 62.1, 213.1 58.4, 222 59.5 M222 60 C222 60, 222 60, 222 60 M222 60 C222 60, 222 60, 222 60"/><text class="sk-t sk-b" x="300" y="97" font-size="20" text-anchor="middle">2 loss</text><text class="sk-t sk-cq" x="300" y="122.6" font-size="19.5" text-anchor="middle">how wrong?</text><path class="sk-f0" d="M418 60L574 60Q586 60 586 72L586 134Q586 146 574 146L418 146Q406 146 406 134L406 72Q406 60 418 60Z"/><path class="sk-l0" d="M417.7 60.7 C450.4 58.7, 479.3 60.8, 574.9 59.5 M418.2 60.4 C479.1 59.5, 541.2 60.5, 574.9 60.9 M574 60 C582.1 62, 586.3 66.1, 587.3 71.7 M573 60.1 C582.2 57.9, 588.1 65.7, 587.6 72.7 M586.6 70.7 C587.2 94.1, 584.8 118.5, 586.8 136 M585 72.5 C586 95.5, 585.4 119.3, 585.9 132.9 M586 134 C584.3 142.8, 580.2 145.8, 572.9 147.6 M587 134.8 C584.6 143.9, 583.9 145.2, 576.1 147.3 M575.5 147.3 C540.3 146.6, 507.7 147.6, 420.2 143.8 M574 147 C526.3 145.1, 477.6 145.9, 417.1 146.1 M418 146 C408.3 144, 408 142.6, 406.4 136 M417.4 144.4 C411.4 146.5, 406.8 142.7, 406.1 135.5 M407.9 133.7 C403.6 117.2, 405.6 103.5, 407.2 69.9 M406.9 134.2 C406.5 109.8, 406.8 85.7, 405.5 72.1 M406 72 C407.5 62.4, 408.2 59.8, 418.4 61.8 M407.7 72.2 C407.2 66, 412.5 61.1, 416.4 62.2 M418 60 C418 60, 418 60, 418 60 M418 60 C418 60, 418 60, 418 60"/><text class="sk-t sk-b" x="496" y="97" font-size="20" text-anchor="middle">3 clear</text><text class="sk-t sk-cq" x="496" y="122.6" font-size="19.5" text-anchor="middle">old gradients</text><path class="sk-f2" d="M418 190L574 190Q586 190 586 202L586 264Q586 276 574 276L418 276Q406 276 406 264L406 202Q406 190 418 190Z"/><path class="sk-l2" d="M416.4 189.6 C447.9 193.8, 480.9 192.8, 571.9 192.1 M418.6 189.6 C450.6 190.5, 484.5 190.8, 573.1 190.6 M574 190 C580.4 191.5, 586.6 195.1, 587.7 202.8 M572.1 189.9 C583.7 189.6, 586.4 191.7, 588 201.9 M586.9 201.2 C583.6 218.4, 586.3 240.2, 585.1 266 M586 202.6 C585.2 222.4, 587 243.1, 586.7 264.2 M586 264 C586.3 271.2, 584.1 278, 573 275 M586.9 262.7 C586.9 270.5, 581 274.2, 573.2 276.7 M573.9 278.1 C535.8 273.9, 501 274, 420.2 274.3 M573.3 277 C521.1 276.1, 466.3 276.1, 418.3 276.2 M418 276 C408.8 276.4, 407.9 271, 405.2 265.5 M418.6 274.5 C411.8 275.7, 407.8 272.5, 407.5 263.2 M406.9 264.8 C407.4 252.1, 406.1 235.7, 407.6 200.4 M405.4 264.8 C407.2 245.7, 406.4 226.7, 405 203 M406 202 C408 193, 409.2 190.5, 420.2 189.3 M408.1 201.5 C407.1 194.8, 410.8 188.7, 419.9 189.9 M418 190 C418 190, 418 190, 418 190 M418 190 C418 190, 418 190, 418 190"/><text class="sk-t sk-b" x="496" y="227" font-size="20" text-anchor="middle">4 backward</text><text class="sk-t sk-cq" x="496" y="252.6" font-size="19.5" text-anchor="middle">who is to blame?</text><path class="sk-f0" d="M418 320L574 320Q586 320 586 332L586 394Q586 406 574 406L418 406Q406 406 406 394L406 332Q406 320 418 320Z"/><path class="sk-l0" d="M419.6 318.5 C449.7 320.4, 482.4 320.6, 573.2 320.3 M419 321 C455.6 319.5, 492.3 319.2, 573.6 320.3 M574 320 C583.1 321, 586.8 324.1, 588 334 M575.7 319.7 C580 321.3, 584.6 322.7, 588.5 331.1 M587.2 331.8 C586 347.1, 585.1 361.8, 587.9 395.9 M587 332.8 C586.6 349.4, 586.4 367, 585.3 393.2 M586 394 C583.9 404, 583.7 405.8, 573.2 406.9 M586.7 395 C584.3 402.1, 583.1 408.4, 575.4 406 M572.4 404.6 C531.4 409.7, 494.4 408.9, 420.2 404.8 M574.9 407 C513.7 407.1, 455 406.2, 417.3 406.3 M418 406 C409.4 404.5, 407.9 403.7, 404 394.9 M419.7 404.6 C412.2 404.9, 403.7 402.3, 403.8 395.8 M405.9 396 C405.1 370.3, 405.1 347.5, 408 330.9 M406.2 393.2 C405.7 381.7, 405.9 367.8, 406.8 331.7 M406 332 C404 323.5, 410.2 321.2, 417.5 321.2 M404.1 330.8 C406.9 323.6, 409.1 321.3, 418.3 317.7 M418 320 C418 320, 418 320, 418 320 M418 320 C418 320, 418 320, 418 320"/><text class="sk-t sk-b" x="496" y="357" font-size="20" text-anchor="middle">5 clip</text><text class="sk-t sk-cq" x="496" y="382.6" font-size="19.5" text-anchor="middle">no huge jump</text><path class="sk-f3" d="M222 320L378 320Q390 320 390 332L390 394Q390 406 378 406L222 406Q210 406 210 394L210 332Q210 320 222 320Z"/><path class="sk-l3 sk-hatch" d="M213 323 C213 323, 213 323, 213 323 M213 323 C213 323, 213 323, 213 323 M211.4 334.8 C214.5 331, 218.8 329.9, 227 323.2 M214.2 337.1 C217.5 331.7, 222.7 326.8, 224.5 322.1 M211.4 348.7 C218.8 342.3, 228 332.1, 239.2 321.8 M212.3 350.7 C220.7 340.7, 231.5 330.2, 238 322.4 M213.9 363.9 C224.5 353, 232.6 342, 247.6 321.4 M213.3 363.7 C220.9 355.2, 230.7 343.2, 248 322.2 M213.6 379.4 C225 364.3, 235.8 348.6, 259.6 323.4 M212.6 376.7 C225 366.4, 235.2 352.5, 259.6 322.9 M211.9 392.7 C234.8 368.8, 258.5 343.6, 271.9 322.9 M213.7 391.1 C229.7 374.4, 244.1 356.2, 271.8 324.1 M215.9 404.6 C232.5 384.5, 247.8 363.9, 282.6 323.4 M213.9 404.4 C232.1 381.9, 251.3 360.4, 284.8 323 M228.2 402.5 C243.2 386.1, 257.5 368.7, 294.7 323.5 M226.4 404 C247.8 377.2, 270.9 352.6, 296.3 322 M239.8 402.6 C260.4 380.7, 281.8 356.5, 308 321.9 M237.8 403.6 C261.6 377.3, 285.5 350.6, 308.6 321.9 M250.8 401.7 C274.5 379.3, 295.4 353.8, 318.8 321.4 M250.7 404.3 C271.8 377.8, 294.8 352.7, 321.1 323.2 M260.8 402.5 C288.3 371.2, 316 344.4, 331.1 321.9 M261.8 402.7 C279.1 385.1, 294.8 366.1, 332.1 322.9 M273.1 404.8 C303.4 374.9, 328.3 340.6, 344.6 324 M275.6 402 C296.5 377, 319.8 351.5, 344.7 323.7 M285.5 405.6 C309.3 376.5, 331.8 346.7, 357.2 322.1 M285.1 404.1 C300.7 387.9, 315 372.4, 357.1 322.4 M298 404.8 C324.7 377.9, 345.6 348, 369.6 321.6 M297 404.5 C326.4 371, 353.3 338.3, 367.2 321.7 M308.6 405 C339.2 373.5, 366.7 342.3, 379.9 322.6 M309.8 403.4 C325.9 385.3, 340.3 368.6, 379.8 324.3 M321.2 403.7 C346.2 375.4, 369.9 345.9, 387.3 329.3 M322.9 403.2 C344.2 377.1, 367.4 349.9, 388.2 328.4 M335.7 402.8 C346.7 390.8, 362.1 371.5, 387.3 341.9 M333.3 402.5 C347.5 388, 362.3 372.3, 388.4 341.2 M344.7 403.8 C354.5 391.2, 365.6 381.8, 389 354.6 M347.2 402.8 C354.8 392.6, 364 382.9, 387.2 355.8 M358.8 403.9 C364.8 393.1, 375.9 382, 386.6 369.6 M358.5 403.2 C365.4 394.1, 375.4 383.6, 387 369.6 M370.2 401.5 C373.4 395.7, 379.8 393.2, 387.2 381.3 M369.7 403.6 C375.2 395.7, 381.5 389.3, 386.3 382.5 M381 404 C384.4 400.3, 385.6 397.2, 387.2 396.1 M382.2 403.1 C383.6 400.8, 386.7 397.9, 387.8 396.6"/><path class="sk-l3" d="M221.1 320.6 C253 317.7, 285.2 320.4, 379.9 321.2 M221.5 319.4 C265 321.4, 307.6 319.9, 378.5 319.8 M378 320 C388.1 320, 391.4 322.1, 388.4 332 M378 319.2 C386.9 319.7, 390.2 324.8, 388.3 329.6 M391.8 333 C390.5 348.2, 391 365.5, 388.7 395.9 M390.8 331 C389.6 355.8, 389.8 379.5, 391 393.4 M390 394 C391.9 400.7, 386.8 405.8, 377.4 406.3 M390.5 395.2 C387.9 400.3, 386.4 406.5, 378.7 404.6 M377.7 406.4 C330.8 404.3, 280.7 406.1, 224.1 405.8 M377.7 406.9 C338.6 406.9, 300.9 406.4, 221.6 406.6 M222 406 C214.4 405, 211.8 400.5, 210 393.9 M221.6 404.7 C212 408.4, 209.5 401.9, 210.7 396.2 M207.9 394 C209 375.8, 211.4 356.3, 208.3 331.9 M209.4 394.5 C209.5 379, 209.4 365, 209.9 331.2 M210 332 C208.8 324.6, 211.9 318.2, 220.6 320.6 M209 333.7 C210.7 326.3, 214.8 321.6, 224.2 318.2 M222 320 C222 320, 222 320, 222 320 M222 320 C222 320, 222 320, 222 320"/><text class="sk-t sk-b" x="300" y="357" font-size="20" text-anchor="middle">6 Adam</text><text class="sk-t sk-cq" x="300" y="382.6" font-size="19.5" text-anchor="middle">move the weights</text><path class="sk-f4" d="M26 320L182 320Q194 320 194 332L194 394Q194 406 182 406L26 406Q14 406 14 394L14 332Q14 320 26 320Z"/><path class="sk-l4" d="M23.8 319.4 C58.9 318.4, 86.4 322.3, 180.8 319.4 M25.9 320.8 C71.7 322.4, 119.5 322.4, 183 319.5 M182 320 C190.4 319.5, 195.7 325.5, 192.8 333.2 M181.1 319 C192.3 321.5, 192.5 325.8, 192.8 333.9 M196.1 333.6 C192.5 347, 193.7 357.1, 195.4 395.9 M193.6 331.1 C193.4 352.7, 193.8 373.4, 193.6 394.7 M194 394 C193.5 403.5, 190.3 408, 181.5 408.2 M194.3 393.1 C194.3 401.9, 187.5 405.6, 179.9 403.9 M180.1 407.2 C130.3 405.7, 78.1 406.6, 28.1 406.3 M181.1 406.9 C137.4 407.9, 93.6 406.5, 26.9 406.7 M26 406 C19 407.5, 15.8 403.2, 12.9 393.4 M26.8 404.8 C16.5 407.6, 14.5 401.7, 16.1 393.8 M15.3 395.2 C16.8 376.4, 16 362.9, 12.7 332.4 M14.1 392.9 C14.2 372.5, 13 351.3, 13.5 332.1 M14 332 C13.2 325.2, 16.9 319, 26.4 318.1 M13.4 333 C14.5 325.1, 17.1 319.2, 26.6 320.9 M26 320 C26 320, 26 320, 26 320 M26 320 C26 320, 26 320, 26 320"/><text class="sk-t sk-b" x="104" y="357" font-size="20" text-anchor="middle">7 schedule</text><text class="sk-t sk-cq" x="104" y="382.6" font-size="19.5" text-anchor="middle">next step size</text><path class="sk-l0" d="M197.5 102.2 C198.6 103.9, 200.8 102.1, 207.1 104 M197.1 103 C200.5 103.1, 203 102.8, 206.6 102.6"/><path class="sk-l0" d="M206.9 103.6 C205.1 104.6, 202.9 105, 196.4 109.8 M207.2 102.7 C203.2 105.3, 199.5 107.9, 195.7 109.3"/><path class="sk-l0" d="M206.4 103.2 C204.2 101.5, 202 99.7, 195.3 95.8 M207.4 103.2 C202.7 100.4, 198.7 98.1, 195.9 96.6"/><path class="sk-l0" d="M393.8 102.6 C395.1 102.3, 397 102.3, 402.8 103.6 M392.6 102.9 C397.3 102.7, 401 102.6, 403.3 103.3"/><path class="sk-l0" d="M403.1 102.3 C401.5 103.6, 399.1 105.3, 392.2 109.5 M402.9 102.6 C400.8 104.2, 398.3 106, 392.2 109.8"/><path class="sk-l0" d="M402.7 103.5 C400.6 102.1, 398.1 100, 391.1 97 M403 103.1 C400.4 101.2, 398.2 99.9, 391.6 96.3"/><path class="sk-l0" d="M493.8 150.3 C497.7 157.7, 496.5 164, 495.3 186.3 M496.4 149.5 C494.8 157.9, 495.4 166.9, 495.8 185.8"/><path class="sk-l0" d="M496.3 185.7 C494.2 183.6, 493.9 181.5, 489.5 174.3 M496.3 186.3 C494.5 183.4, 492.7 180.2, 489.4 174.7"/><path class="sk-l0" d="M495.9 185.3 C497.5 183.3, 498.3 181.6, 503.4 175.3 M495.6 186 C497.9 183, 499.8 179.4, 503 174.6"/><path class="sk-l0" d="M494.4 281.2 C493.7 289.3, 496.2 294.9, 494.8 315.4 M495.4 279.3 C495.3 291.8, 494.8 303.4, 495 315"/><path class="sk-l0" d="M496.6 316 C494.7 314.1, 494.2 311.8, 489.4 305.6 M495.9 316.2 C494.1 312.5, 491.6 308.6, 489.1 305.2"/><path class="sk-l0" d="M496.1 315.6 C498 313.9, 498.5 311.9, 503.2 304.9 M496.1 316 C498.6 312.1, 500.5 307.8, 502.7 305.1"/><path class="sk-l0" d="M402.5 361.9 C400.7 362.6, 399.5 363.6, 392.2 362.2 M403.3 362.5 C399.2 362.9, 395.7 363.3, 393.2 363.2"/><path class="sk-l0" d="M392.2 363.4 C395.6 361, 396.8 360.9, 404.1 356.7 M393.3 363.2 C397.1 360.3, 401.6 357.7, 404.4 356.3"/><path class="sk-l0" d="M393.3 363 C394.7 365, 397.4 366.4, 404.5 369.5 M392.7 362.9 C395.7 364.3, 398.1 365.5, 403.8 369.6"/><path class="sk-l0" d="M206.8 362.4 C205.2 363.4, 203.7 361.8, 196 364 M206.7 363.5 C204.7 362.7, 202 363.2, 196.8 362.8"/><path class="sk-l0" d="M196.4 363.7 C198.5 361.7, 200.9 359.7, 207.9 356.4 M197 363.1 C199.7 361, 203.1 359.4, 208.1 356"/><path class="sk-l0" d="M197.6 363.3 C199.2 364.1, 201.5 365.2, 208.4 369.1 M197.1 362.8 C199.8 364.5, 203.2 367, 208.3 369.3"/><path class="sk-l1 sk-thick" d="M104.3 313.8 C104.3 280.2, 104.4 248.7, 106 155 M104.7 314.8 C103.6 266.2, 104 216.6, 104.9 154.9"/><path class="sk-l1" d="M103.7 153.5 C105.1 156.8, 106.3 158.1, 110.3 164.9 M104.4 154 C106.1 157.9, 108.3 161, 110.4 165.4"/><path class="sk-l1" d="M103.2 154.7 C103.1 156.5, 101.5 158.2, 97.4 165.8 M103.7 153.7 C101.4 158, 99 161.9, 97.2 165.3"/><text class="sk-t sk-c1 sk-b" x="124" y="226" font-size="20" text-anchor="start">the next batch</text><text class="sk-t sk-cq" x="124" y="252" font-size="18" text-anchor="start">and again</text><text class="sk-t sk-b" x="300" y="32" font-size="22" text-anchor="middle">one training step</text><text class="sk-t" x="300" y="448" font-size="20" text-anchor="middle">Our tiny Transformer learned with this loop.</text></svg><figcaption>In short: the seven moves of one training step, in the order of the code below.</figcaption></figure>

The model is PyTorch's own `nn.Transformer`, which has the paper's post-norm layers, with our embeddings and sine-wave positions around it. ([Part 7](part-7-build-it-from-scratch.md) builds the whole network from scratch; here the subject is the training loop.)

```python
class TinyTransformer(nn.Module):
    """Embeddings + sinusoidal positions + nn.Transformer (post-norm, as in the paper) + an output layer."""
    def __init__(self, small_init=True):
        super().__init__()
        self.emb = nn.Embedding(V, D_MODEL, padding_idx=PAD_ID)
        if small_init:                        # small start, so x sqrt(d_model) gives about 1
            nn.init.normal_(self.emb.weight, std=D_MODEL ** -0.5)
        pos = torch.arange(32)[:, None]
        i = torch.arange(0, D_MODEL, 2)
        pe = torch.zeros(32, D_MODEL)
        pe[:, 0::2] = torch.sin(pos / 10000 ** (i / D_MODEL))
        pe[:, 1::2] = torch.cos(pos / 10000 ** (i / D_MODEL))
        self.register_buffer('pe', pe)
        self.drop = nn.Dropout(0.1)
        self.core = nn.Transformer(D_MODEL, HEADS, LAYERS, LAYERS, D_FF, dropout=0.1, batch_first=True)
        self.out = nn.Linear(D_MODEL, V)

    def embed(self, ids):                     # token embedding * sqrt(d_model) + position, then dropout
        return self.drop(self.emb(ids) * D_MODEL ** 0.5 + self.pe[:ids.shape[1]])

    def forward(self, src, tgt_in):
        m = tgt_in.shape[1]
        causal = torch.triu(torch.ones(m, m, dtype=torch.bool), diagonal=1)   # True = may not look (future)
        h = self.core(self.embed(src), self.embed(tgt_in), tgt_mask=causal, tgt_is_causal=True,
                      src_key_padding_mask=src == PAD_ID, tgt_key_padding_mask=tgt_in == PAD_ID,
                      memory_key_padding_mask=src == PAD_ID)
        return self.out(h)                    # (batch, m, V) scores for the next token
```

Three masks go into `self.core`. The causal mask stops the decoder from looking at future tokens (Part 3). The two padding masks stop all attention from looking at padding. Dropout acts on the embedding sums here, and `nn.Transformer` applies it to each sub-layer output, as §5.4 asks.

The `small_init` switch in `__init__` taught us a lesson; the result is at the end of this section.

> [!DEFINITION] Gradient clipping
> A guard against one very large update. Compute the length (norm) of all gradients together, as one long vector. If it is larger than a limit, scale all gradients down by the same factor, so the length equals the limit. The direction of the update stays the same.

The paper does not mention gradient clipping. We add it because most training programs today use it, and it shows where such a guard goes. First we checked our own version against PyTorch's `clip_grad_norm_`:

```python
def clip_by_hand(params, max_norm):
    """What clip_grad_norm_ does: one norm over all gradients, then one scale factor for all."""
    grads = [p.grad for p in params if p.grad is not None]
    total = torch.sqrt(sum((g ** 2).sum() for g in grads))
    scale = min(1.0, max_norm / (total.item() + 1e-6))
    return total, [g * scale for g in grads]
```

```text
tiny model: d_model 64, 4 heads, d_ff 128, 2+2 layers, 169,357 weights
gradient norm by hand 1.6337, clip_grad_norm_ 1.6337; clipped gradients max abs difference 0.0e+00
```

Now the step itself. Each numbered comment is one stage, and the order matters.

```python
def train_step(model, batch, opt, sched, loss_fn, max_norm=1.0):
    src, tgt_in, tgt_out = batch
    model.train()                                              # dropout on
    logits = model(src, tgt_in)                                # 1. forward pass      (batch, m, V)
    loss = loss_fn(logits.reshape(-1, V), tgt_out.reshape(-1)) # 2. loss, smoothed, padding ignored
    opt.zero_grad()                                            # 3. forget the old gradients
    loss.backward()                                            # 4. backward pass: new gradients
    norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm)  # 5. clip the gradient norm
    opt.step()                                                 # 6. Adam changes every weight
    sched.step()                                               # 7. next learning rate of Eq. 3
    return loss.item(), norm.item()
```

Read it as a story. The model makes its guesses (1), and the loss grades them against the smoothed targets (2). PyTorch adds new gradients to old ones, so we clear the old ones first (3). The backward pass computes the new gradients (4), and clipping limits their total length (5). Adam moves every weight (6), and the schedule sets the rate for the next step (7). If you swap 5 and 6, the clip comes too late; if you forget 3, each step uses the sum of all past gradients.

The batch gives the decoder the target shifted right by one. The decoder reads the start token and the first $$k$$ digits, and it must predict digit $$k + 1$$. This is "teacher forcing" from Part 1: during training, the decoder always sees the correct past, not its own guesses.

```python
def make_batch(n_rows, gen):
    """Random digit lists of length 3 to 8; the target is the list reversed. Padded, with BOS and EOS."""
    lens = torch.randint(3, 9, (n_rows,), generator=gen)
    rows = [torch.randint(3, 13, (int(L),), generator=gen) for L in lens]
    src, _ = pad_and_mask([r.tolist() + [EOS] for r in rows], PAD_ID)
    tgt, _ = pad_and_mask([[BOS] + r.flip(0).tolist() + [EOS] for r in rows], PAD_ID)
    return src, tgt[:, :-1], tgt[:, 1:]      # decoder input is the target shifted right by one
```

Everything else comes from the earlier sections: the paper's Adam, Eq. 3 through `LambdaLR` with 200 warm-up steps, and label smoothing that ignores padding.

```python
opt = torch.optim.Adam(model_t.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: lrate(k + 1, D_MODEL, WARMUP))
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1, ignore_index=PAD_ID)
```

We ran 1,000 steps of 64 lists each:

```text
step    1: lr 0.00004   loss 2.640   gradient norm before clipping 1.44
step   50: lr 0.00221   loss 1.778   gradient norm before clipping 0.89
step  100: lr 0.00442   loss 1.232   gradient norm before clipping 1.46
step  200: lr 0.00884   loss 0.937   gradient norm before clipping 1.44
step  400: lr 0.00625   loss 0.726   gradient norm before clipping 1.52
step  600: lr 0.00510   loss 0.708   gradient norm before clipping 1.91
step 1000: lr 0.00395   loss 0.598   gradient norm before clipping 2.24
lowest possible smoothed loss with V = 13: 0.537
1000 steps in 26 s on the CPU
example: [5, 4, 9, 5, 6, 1] -> [1, 6, 5, 9, 4, 5]
exact reversals on 500 new lists: 491 / 500
```

The learning rate climbs to its peak at step 200 and then falls, as Eq. 3 says. The loss falls from 2.640 toward 0.598. It can never reach 0, because of label smoothing: with 13 tokens, the floor is 0.537. On 500 new lists that the model never saw, it wrote 491 exactly backwards. Our tiny model has $$d_{\text{model}} = 64$$, so its peak rate, 0.00884, is much higher than the base model's 0.000699. The factor $$d_{\text{model}}^{-0.5}$$ of Eq. 3 does that on its own.

Now the lesson of `small_init`. The paper multiplies each embedding by $$\sqrt{d_{\text{model}}}$$, here 8, before it adds the position code. PyTorch starts an embedding with a spread of 1. After the factor 8, the token vectors are about 8 times larger than the position codes. We trained the same model again on the same batches, but with that default start:

```text
same run, embeddings started with spread 1 (PyTorch default): loss 1.160, exact reversals 144 / 500
```

Only 144 of 500 lists came out right, against 491. The model hardly saw the positions, and reversal is a task about positions. With a starting spread of $$d_{\text{model}}^{-0.5}$$, the product is about 1, the same size as the sines and cosines. The paper names the factor $$\sqrt{d_{\text{model}}}$$ in §3.4 but not the starting spread. The two only work as a pair.

## What these choices bought {§5}

None of these rules is new on its own. Adam, dropout, label smoothing and length-sorted batches all existed before 2017. The new parts are the warm-up schedule tied to $$d_{\text{model}}$$, and a recipe that worked for a network with no recurrence. Part 6 shows the result. The base model beat most earlier systems after 12 hours, and Table 3 tests other values of dropout and label smoothing.

What our tests cannot show: we did not train a full-size Transformer here. Our tiny model learns a toy task in 26 seconds; WMT needs the paper's 12 hours on 8 GPUs. The batching test uses the paper's own text, not WMT data. The Adam test uses one weight with a made-up gradient. The Marian model has the base shapes, but its data, vocabulary and training settings are not the paper's.

The code of the sections "in code" is in [`tx_part5_code.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/transformer/tx_part5_code.py), and its full output is in `results/part5_code_stdout.txt`. It runs on a laptop CPU in under a minute.

<figure><img src="/img/papers/transformer/part5-run.png" alt="Terminal output of tx_part5.py: the batching test, the schedule arithmetic, Adam worked by hand, the learning rate of Eq. 3 at chosen steps, the dropout test, and label smoothing on five words and on the Marian model" loading="lazy" /><figcaption>The output of tx_part5.py, as it ran for this article.</figcaption></figure>

> [!TAKEAWAYS] Key takeaways
> - The base model trained on 4.5 million English-German sentence pairs, with one shared BPE vocabulary of about 37,000 tokens.
> - Batches hold about 25,000 tokens, not a fixed number of sentences. Sorting by length cut padding from 46.0% to 7.7% in our test.
> - 8 P100 GPUs, 100,000 steps of 0.4 seconds: 11.1 hours of steps, about 12 hours in total. The big model: 300,000 steps, 3.5 days.
> - Adam gives each weight its own step size. With β2 = 0.98, its memory is about 50 steps, so steps stay near one learning rate when gradients jump.
> - The rate of Eq. 3 rises for 4,000 steps and peaks at 0.000699 for d_model = 512. Then it falls with one over the square root of the step.
> - Warm-up protects the first steps, when Adam's averages are still unreliable.
> - Dropout of 0.1 acts at 32 places in the base model: on each sub-layer output before the residual sum, and on the input embeddings.
> - Label smoothing with ε = 0.1 sets the target to 0.92 instead of 1.00 in a five-word example. It hurts perplexity but improves accuracy and BLEU.
> - Each rule fits in a few lines of Python, and our versions of Eq. 3, Adam, dropout, label smoothing and clipping match PyTorch exactly.
> - A training step has a fixed order: forward, loss, clear the gradients, backward, clip, Adam, schedule. With it, a tiny Transformer reversed 491 of 500 new digit lists.

## The paper and the code

[Paper (arXiv 1706.03762)](https://arxiv.org/abs/1706.03762) · [Official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [Our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)
