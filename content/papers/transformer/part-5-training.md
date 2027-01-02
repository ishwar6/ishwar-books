---
title: "Training: The Data and the Hardware"
description: "What the Transformer learned from, how its sentences were cut into pieces and packed into batches, and why twelve hours on one machine were enough."
part: 5.1
covers: "§5, §5.1, §5.2"
date: 2026-10-18
tags: [transformer, attention, training, adam, learning-rate, label-smoothing, dropout]
---

You pack sentences into boxes, and every box must be as long as its longest sentence. Mix short and long ones, and you ship a lot of air.

The team that trained the first Transformers had to pack 4.5 million pairs of sentences this way, again and again. Section 5 of the paper is short, and nearly every line in it is a decision like this one. This page asks what the model learned from, how the text was cut and packed, and why twelve hours on one machine were enough. A **Transformer**, for this page, is a network that reads an English sentence and learns to write the German one.

## The training regime {§5}

Section 5 has four short pieces. This page reads the first two, the data and the hardware. The others are [the optimizer](tr-adam-and-warm-up.md) and [the regularization](tr-dropout-and-label-smoothing.md).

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
> A sentence pair is one English sentence and its German translation, written by a human. WMT is a yearly translation competition, and its 2014 data is a fixed test bench. Every team is tested on the same sentences, so [the scores](part-6-results-and-impact.md) can be compared. The training data can still differ from team to team.
>
> The model does not read words. It reads tokens, and byte-pair encoding decides what a token is. Frequent words stay whole. Rare words break into frequent pieces, so the model can also write a rare word. The next yellow box shows how.
>
> The key word is "shared". English and German use one vocabulary of about 37,000 tokens. Many pieces are the same in both languages: names, numbers, "Hotel", "Computer". With one shared list, the encoder input and the decoder output can use the same embedding table. [The paper ties these weights](tr-feed-forward-and-embeddings.md#embeddings-and-the-shared-matrix), and this sentence is what makes that possible.

> [!DEFINITION] Byte-pair encoding (BPE)
> A way to build a vocabulary from data. Start with single characters. Find the pair of symbols that occurs most often, for example "t" + "h", and join it into one new symbol "th". Repeat until the vocabulary has the size you want. A frequent word ends as one token; a rare word stays as a few pieces. Word-piece, used for French, is a close cousin of the same idea.

The released model that we use on these pages, Helsinki-NLP/opus-mt-en-de, has the paper's base shapes but a different vocabulary. It splits text with SentencePiece into 58,101 tokens. Our test sentence becomes these German pieces: `▁Matt` + `e` for "Matte" (mat), and whole tokens for "Katze", "saß" and "müde". The `▁` sign marks the start of a word.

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
> Note the unit of the batch size. It counts tokens, not sentences. A batch of short sentences holds many of them, and a batch of long sentences holds few. Each step then sees about the same amount of text, so the cost of a step is easier to predict. It is not exactly equal: attention compares every pair in a sentence, so long sentences still cost more per token.

We tested this with the Marian tokenizer on the text of the paper itself. We cut its first ten pages at the ends of sentences and kept the pieces of 5 to 60 words. That gives 213 sentences, with 6,722 tokens. A sentence has 31.6 tokens on average, from 8 to 102. We packed them into batches of at most 600 slots (rows × longest row), once in random order and once sorted by length.

```text
random order     :  23 batches of <= 600 slots, real tokens 6722, slots 12456, padding 46.0%
sorted by length :  13 batches of <= 600 slots, real tokens 6722, slots 7280, padding 7.7%
```

In random order, almost half of the places in the batches are padding. Sorted by length, the waste falls to 7.7%, and the same text needs 13 batches instead of 23. At our mean length, a batch of 25,000 tokens would hold about 792 sentences. This is our own corpus and our own batch size. On WMT data the exact numbers will differ, but the gap will stay large.

### Batching and padding masks in code

Padding has a second problem, and it is worse than wasted work. Attention mixes every token with every other token. If the padding tokens take part, the output of a real word changes when you add padding next to it. So each batch carries a **padding mask** that tells the attention which positions to ignore.

> [!DEFINITION] Padding mask
> A table of 1s and 0s with the same shape as the batch. Here 1 marks a real token and 0 marks padding; some libraries use the opposite sign. Inside attention, the score of every padding key is set to minus infinity before the softmax, so its weight becomes exactly 0. The loss also skips the padding positions.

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

The four short sentences travel together, and so do the two longest ones. The batch size in sentences changes from 4 to 2, but the size in slots stays near the budget. The 66 is for one batch of all eight, which needs 176 places and breaks the budget. With the same budget of 48, the given order makes four batches with 30 padding tokens. So sorting alone saves 14 of them. That is the paper's "25000 source tokens" rule at a small scale.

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
> This is the headline of the paper in numbers. In 2017, the best translation systems trained for many days on many GPUs. After half a day on one machine, the base Transformer beat every earlier English-German score in Table 2, with 27.3. On English-French, its 38.1 stayed below all of them. [One reason is the missing chain](tr-waiting-steps-and-paths.md). Attention has no chain of steps through time, so the GPU works on all the tokens of a batch at once.
>
> Check the arithmetic. 100,000 steps × 0.4 seconds = 40,000 seconds, which is 11.1 hours. The paper says 12 hours, which is 0.432 seconds per step; "about 0.4" is a rounded number. For the big model, 300,000 × 1.0 seconds = 300,000 seconds = 3.47 days, the paper's 3.5 days.
>
> Each step reads about 25,000 source tokens, split over 8 GPUs, so each GPU gets about 3,125. Over 100,000 steps, the base model reads 2.5 billion source tokens. The big model reads 7.5 billion. The data set has 4.5 million sentence pairs, so the model reads the same sentences many times; each full pass is called an epoch.

The "big" model is the bottom line of Table 3, which [a later page](tr-what-matters-in-the-design.md) covers. It has d_model = 1024 instead of 512, 16 heads instead of 8, and a feed-forward size of 4096. Each step takes 2.5 times as long, and there are 3 times as many steps. So the training takes 7 times as long: 84 hours in place of 12.

> [!TIP] Try it yourself
> Pack sentences of 5, 6, 20 and 21 tokens into two batches of two. How many padding tokens do you need if you sort them? And if you pair 5 with 20 and 6 with 21?
>
> <details><summary>Show the answer</summary>
>
> Sorted: $$1 + 1 = 2$$. Mixed: $$15 + 15 = 30$$.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **The data:** about 4.5 million pairs of English and German sentences, cut into pieces from one shared list of about 37,000.
> - **A batch is counted in tokens,** about 25,000 on each side, not in sentences.
> - **Sort by length before you pack.** In our test, the wasted places fell from 46.0% to 7.7%.
> - **A padding mask keeps the empty places out.** Without it, the vectors of the real words changed by up to 0.44.
> - **The base model took 100,000 steps of 0.4 seconds,** about 12 hours on 8 GPUs.

## Check yourself

<details><summary>Why does the paper count a batch in tokens?</summary>

Each step then has about the same amount of work and uses about the same memory, for short and for long sentences.

</details>

<details><summary>How many times does the base model see the data? Take about 30 tokens for a sentence; that number is ours.</summary>

It reads 2.5 billion source tokens. The data has about $$4.5 \text{ million} \times 30 = 135$$ million. That is about 18 to 19 passes.

</details>

<details><summary>Why must the padding score be minus infinity before the softmax?</summary>

Then its weight is exactly 0, and the weights of the real words still add up to 1.

</details>

**Next:** the model sees its errors, and [Adam decides how far each weight moves](tr-adam-and-warm-up.md).

## The paper and the code

`tx_part5.py` tests the packing. `tx_part5_code.py` holds the two functions and the mask test.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) (NeurIPS 2017), §5.1 and §5.2 · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

