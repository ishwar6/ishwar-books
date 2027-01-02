---
title: "Results: How Well and at What Price?"
description: "The BLEU score by hand and in code, the table that made the Transformer famous, and how the authors estimated the cost of training."
part: 6
covers: "§6.1, Table 2"
date: 2026-10-18
tags: [transformer, attention, machine-translation, bleu, nlp]
---

A new translator claims to be the best in town, and cheaper too. You would want to see two things: graded translations, and the bill.

The paper shows both in one table. This page asks how well the **Transformer** translates and what its training cost. First you need the grade itself, a number called BLEU, because it is easy to misread. We work it out by hand for one sentence, write it in code, and then read the table with care.

## Translation results {§6.1}

The paper measures translation quality with one number, BLEU. Both result tables for translation use it, so we start there.

> [!DEFINITION] BLEU
> A score from 0 to 100 that compares a machine translation with a human translation of the same sentence. It counts how many short word sequences (of 1, 2, 3 and 4 words) of the machine output also appear in the human one. A higher score means more overlap. It is not a direct measure of good language: a correct translation with other words gets a low score.

Think of BLEU as a teacher who grades a translation with a highlighter. The human translation lies beside the student's text. The teacher marks every single word that also appears in the human text. Then come the pairs of words, the groups of three and the groups of four. Long matches are hard to get by luck, so they show that the word order is right too.

$$
\text{BLEU} = \text{BP} \cdot \exp\!\left( \sum_{n=1}^{4} \tfrac{1}{4} \log p_n \right), \qquad \text{BP} = \min\!\left(1,\; e^{\,1 - r/c}\right)
$$

Read it from left to right:

- $$p_n$$ is the **precision** for groups of $$n$$ words: the fraction of the output's $$n$$-word groups that also appear in the human translation. Each group counts at most as often as it stands there.
- The sum of $$\tfrac{1}{4} \log p_n$$ is the mean of the four logarithms. With $$\exp$$ around it, we get the **geometric mean** of the four precisions: their product, to the power $$1/4$$. If any one of them is very low, the score falls.
- $$\text{BP}$$ is the **brevity penalty**. $$c$$ is the length of the output and $$r$$ the length of the human translation. An output that is too short loses points, because a short output can reach high precision by saying almost nothing.
- The result is multiplied by 100 for the tables.

A tiny example. The human text is "the cat sat on the mat" and the machine writes "the cat sat on a mat". Count the matches:

| group size $$n$$ | groups in the output | groups that match | $$p_n$$ |
|---|---|---|---|
| 1 | 6 | 5 (all but "a") | 5/6 = 0.833 |
| 2 | 5 | 3 ("the cat", "cat sat", "sat on") | 3/5 = 0.600 |
| 3 | 4 | 2 ("the cat sat", "cat sat on") | 2/4 = 0.500 |
| 4 | 3 | 1 ("the cat sat on") | 1/3 = 0.333 |

Both texts have 6 words, so $$\text{BP} = 1$$. The geometric mean is $$(5/6 \times 3/5 \times 2/4 \times 1/3)^{1/4} = 0.0833^{1/4} = 0.537$$. The score is 53.7. One wrong word took away almost half of the points, because it also broke two pairs, two groups of three and two groups of four. Real scores are computed over a whole test set of about 3,000 sentences, not one sentence.

### BLEU in code

**Method 1: from scratch.** BLEU needs four small functions. The first counts word groups. The second compares one output with its reference. The third turns the counts into a score, and the fourth does it for a whole test set. The excerpts on this page use names from the top of [`tx_part6_code.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/transformer/tx_part6_code.py), which holds the imports.

```python
def ngrams(words, n):
    """Count every group of n words that follow each other."""
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


def bleu_stats(hyp, ref, max_n=4):
    """For one sentence: matches and totals for n = 1..4, and the two lengths."""
    hyp, ref = hyp.split(), ref.split()
    matches, totals = [], []
    for n in range(1, max_n + 1):
        h, r = ngrams(hyp, n), ngrams(ref, n)
        # clipping: a group counts at most as often as it occurs in the reference
        matches.append(sum(min(count, r[g]) for g, count in h.items()))
        totals.append(max(len(hyp) - n + 1, 0))
    return matches, totals, len(hyp), len(ref)


def bleu_from_stats(matches, totals, c, r):
    if min(matches) == 0:
        return 0.0                                   # log(0): one empty precision makes the score 0
    log_mean = sum(math.log(m / t) for m, t in zip(matches, totals)) / len(matches)   # geometric mean, in logs
    bp = 1.0 if c > r else math.exp(1 - r / c)       # brevity penalty: only short outputs lose points
    return 100 * bp * math.exp(log_mean)


def corpus_bleu(hyps, refs):
    """Corpus BLEU adds up the counts of all sentences first, then computes one score."""
    M, T, C, Rl = [0] * 4, [0] * 4, 0, 0
    for h, r in zip(hyps, refs):
        m, t, c, rl = bleu_stats(h, r)
        M = [a + b for a, b in zip(M, m)]
        T = [a + b for a, b in zip(T, t)]
        C, Rl = C + c, Rl + rl
    return bleu_from_stats(M, T, C, Rl)
```

Read `ngrams` first. For "the cat sat" and $$n = 2$$ it slides a window of two words along the sentence and counts ("the", "cat") and ("cat", "sat"). A `Counter` is a dictionary that counts, so a group that occurs twice gets the value 2.

`bleu_stats` holds the one idea of BLEU that the formula hides: **clipping**. Without it, the output "the the the the the the" would have six matching words, because "the" is in the reference. With clipping, "the" counts at most as often as the reference has it, which is twice. The line `min(count, r[g])` does this. `totals` is the number of groups in the output. A sentence of 6 words has 6 single words, 5 pairs, 4 triples and 3 groups of four.

`bleu_from_stats` follows the formula. It takes the mean of the four log precisions, which is the log of their geometric mean. The brevity penalty is 1 when the output is longer than the reference, and $$e^{1 - r/c}$$ when it is shorter. If any precision is 0, its log is minus infinity and the score is 0.

**Method 2: with the library.** The standard tool is sacreBLEU. It fixes the tokenization and the details, so that teams can compare scores. It is not in our Python environment, so we installed it into a separate folder only for this check. We ran both on four outputs against "the cat sat on the mat":

```text
sacrebleu: 2.6.0
"the cat sat on a mat": p1..p4 = 5/6 3/5 2/4 1/3, c = 6, r = 6, BLEU ours 53.73, sacrebleu 53.73
"the cat sat on the mat": p1..p4 = 6/6 5/5 4/4 3/3, c = 6, r = 6, BLEU ours 100.00, sacrebleu 100.00
"the cat sat on": p1..p4 = 4/4 3/3 2/2 1/1, c = 4, r = 6, BLEU ours 60.65, sacrebleu 60.65
"the the the the the the": p1..p4 = 2/6 0/5 0/4 0/3, c = 6, r = 6, BLEU ours 0.00, sacrebleu 0.00
sacrebleu with its default smoothing on the last one: 9.65
unclipped: "the" counted 6 times; clipped: min(6, 2) = 2
two sentences: sentence BLEU 53.73 and 41.11 (mean 47.42); corpus BLEU ours 46.27, sacrebleu 46.27
```

Our 53.73 is the 53.7 that we computed by hand, and sacreBLEU agrees on every line. The third output shows the brevity penalty at work. "the cat sat on" has perfect precisions, but it has 4 words where the reference has 6. So $$\text{BP} = e^{1 - 6/4} = 0.607$$, and the score is 60.65, not 100. The fourth output gets only 2 matches out of 6 words after clipping, and no matching pairs, so its score is 0.

Two details matter for real use. First, sacreBLEU's `sentence_bleu` smooths empty precisions by default, so the hopeless fourth output gets 9.65 instead of 0. We turned that smoothing off for the comparison. Second, corpus BLEU is not the mean of the sentence scores. It adds up the matches and totals of all sentences, then computes one score.

Our second sentence was "a dog ran in the big park today", against "the dog ran in the park today". Its counts are 6/8, 4/7, 2/6 and 1/5. Added to the counts of the cat, that gives 11/14, 7/12, 4/10 and 2/8. The score is 46.27, and not the mean of the two sentence scores, 47.42. The scores in the paper's tables are corpus scores of this kind.

> [!PAPER] · Table 2
> [![Table 2 of the paper: BLEU scores on English-to-German and English-to-French newstest2014 and the training cost in FLOPs of ByteNet, Deep-Att + PosUnk, GNMT + RL, ConvS2S, MoE, three ensembles, and the two Transformer models. The Transformer base and big rows are highlighted](/img/papers/transformer/p6-table2.png)](/img/papers/transformer/p6-table2.png)
>
> **What it says:** "The Transformer achieves better BLEU scores than previous state-of-the-art models on the English-to-German and English-to-French newstest2014 tests at a fraction of the training cost."
>
> **What it means:**
>
> The table has two halves. On the left is quality: BLEU on two test sets. On the right is the price: the number of computer operations that training needed. A good model is high on the left and low on the right. The older rows show no simple rule: ConvS2S was better than GNMT and also cheaper, but the best scores came from groups of models.
>
> Read the bottom two rows. The big Transformer gets 28.4 on English-to-German. The best older entry is an **ensemble** of ConvS2S models at 26.36, and it needed $$7.7 \cdot 10^{19}$$ operations. The big Transformer needed $$2.3 \cdot 10^{19}$$, about 3.3 times less, and it is one model, not several.
>
> The base model is the surprise. At 27.3 BLEU it already beats every older entry on English-to-German, ensembles included. Its cost is $$3.3 \cdot 10^{18}$$, the lowest number in the cost column. It is about 23 times cheaper than the ConvS2S ensemble that it beats.

{{FIG:sk6_score|In short: a better score at a lower cost. The big model needed less than a third of the operations of the best older ensemble.}}

> [!DEFINITION] Ensemble
> Several models trained apart, whose predictions are averaged at test time. An ensemble of 8 models is usually better than one model, but it costs 8 times as much to train and to run. In Table 2, the rows with "Ensemble" are such groups.

> [!PAPER] · §6.1
> [![The first paragraph of Section 6.1, with by more than 2.0, BLEU score of 28.4, 3.5 days on 8 P100 GPUs and Even our base model highlighted](/img/papers/transformer/p6-results-ende.png)](/img/papers/transformer/p6-results-ende.png)
>
> **What it says:** the big model "outperforms the best previously reported models (including ensembles) by more than 2.0 BLEU", with "a new state-of-the-art BLEU score of 28.4". "Training took 3.5 days on 8 P100 GPUs."
>
> **What it means:**
>
> A gain of 2 BLEU points was large. Table 2 shows it: on English-to-German, the steps between the older rows are 0.06 to 0.87 points. The gain here comes with a new kind of network, not with more of the old kind.
>
> The second number matters as much: 3.5 days on one machine with 8 graphics cards. An academic lab could repeat this. The older record holders had used far larger budgets. The last sentence makes the same point for the small model: the base model alone beats them all.

> [!PAPER] · §6.1
> [![The English-to-French paragraph of Section 6.1, with BLEU score of 41.0 and less than 1/4 the training cost highlighted](/img/papers/transformer/p6-results-enfr.png)](/img/papers/transformer/p6-results-enfr.png)
>
> **What it says:** on English-to-French, the big model gets "a BLEU score of 41.0", better than all earlier single models, "at less than 1/4 the training cost of the previous state-of-the-art model".
>
> **What it means:**
>
> English-to-French has more training data: [36 million sentence pairs against 4.5 million for German](part-5-training.md#the-data). All scores are higher here, and the race is closer. (More data may be one reason. Two language pairs also differ in other ways.) Here the big Transformer beats every single model, but the ConvS2S ensemble (41.29) stays close.
>
> Look at the numbers with care. The text says 41.0 and Table 2 says 41.8 for the same model. This version of the paper prints both numbers. We cannot tell from the paper which one is the final result, so we quote both. The cost claim holds with either: MoE, the best single model before, needed $$1.2 \cdot 10^{20}$$ operations, and $$(2.3 \cdot 10^{19}) / (1.2 \cdot 10^{20}) = 0.19$$, less than a quarter.
>
> The last sentence changes one setting: dropout 0.1 in place of 0.3 for French. The paper gives no reason. A fair guess: with more data, the model needs less protection against memorising it.

### How the training cost was counted

> [!PAPER] · §6.1
> [![The paragraph that explains how the training cost was estimated, with multiplying the training time, the number of GPUs used highlighted, and footnote 5 with the TFLOPS of K80, K40, M40 and P100 GPUs](/img/papers/transformer/p6-flops.png)](/img/papers/transformer/p6-flops.png)
>
> **What it says:** the number of operations is estimated "by multiplying the training time, the number of GPUs used, and an estimate of the sustained single-precision floating-point capacity of each GPU". Footnote 5 gives 9.5 TFLOPS for the P100.
>
> **What it means:**
>
> This is the bill of a taxi: minutes times the price per minute. The authors do not count the operations of the network. They count the time that the cards were busy and multiply by the speed of a card. For older models in the table, they use the same rule with the speed of the card that each model used.
>
> So the cost column is an estimate with the same method for every row, not an exact count. It assumes that every card works at its full speed all the time, which is never quite true. One design may use a card better than another, so the error is not the same for each row. Read the column as a rough comparison: a factor of 3 means something, 10% does not.

> [!DEFINITION] FLOP and TFLOPS
> A FLOP is one floating-point operation: one addition or one multiplication of two decimal numbers. TFLOPS means $$10^{12}$$ such operations each second, the speed of a processor.

$$
\text{FLOPs} = t \times n_{\text{GPU}} \times s
$$

Here $$t$$ is the training time in seconds, $$n_{\text{GPU}}$$ the number of cards, and $$s$$ the speed of one card in operations per second. [Section 5.2 of the paper](part-5-training.md#eight-gpus-twelve-hours) gives the times. They are 12 hours for the base model and 3.5 days for the big model, both on 8 P100 cards. Our script does the multiplication:

```text
base :  12.0 h x 3600 s x 8 GPUs x 9.5e12 FLOP/s = 3.28e+18 FLOPs
big  :  84.0 h x 3600 s x 8 GPUs x 9.5e12 FLOP/s = 2.30e+19 FLOPs
```

Both numbers match Table 2: $$3.3 \cdot 10^{18}$$ and $$2.3 \cdot 10^{19}$$. The big model costs 7 times as much as the base model: 3 times the steps, and each step more than twice as slow.

> [!TIP] Try it yourself
> The human text is "the dog runs fast" and the machine writes "the dog runs". Compute the four precisions and the brevity penalty. What is the score?
>
> <details><summary>Show the answer</summary>
>
> The precisions for 1, 2 and 3 words are all 1. There is no group of 4 words in the output, so the fourth precision is not defined. Our function returns 0 in this case. This is one reason why BLEU is made for a whole test set. The brevity penalty alone is $$e^{1 - 4/3} = 0.717$$.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **BLEU counts shared groups of words.** It is the geometric mean of four precisions, times a penalty for short outputs. One wrong word cut our example from 100 to 53.7.
> - **Better and cheaper at once.** The big model got 28.4 from English to German. The best older ensemble got 26.36, at more than three times the cost.
> - **The base model (27.3) also beat them all,** with $$3.3 \cdot 10^{18}$$ operations.
> - **The cost is time × cards × speed.** It is an estimate, made in the same way for every row.
> - **From English to French, the paper prints both 41.0 and 41.8.** We cannot tell which one is final.

## Check yourself

<details><summary>Why does BLEU clip the counts?</summary>

Without it, an output that repeats "the" six times would match six times. With it, "the" counts only as often as in the human text.

</details>

<details><summary>Is the BLEU of a test set the mean of the sentence scores?</summary>

No. The matches of all sentences are added first, and then one score is computed.

</details>

<details><summary>The big model costs 7 times as much as the base model. Where does the 7 come from?</summary>

84 hours against 12, on the same 8 cards.

</details>

**Next:** a trained model does not write a sentence by itself, so [how do we choose the words](tr-beam-search-and-averaging.md)?

## The paper and the code

`tx_part6.py` computes the cost. `tx_part6_code.py` holds BLEU and the comparison with sacreBLEU.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) (NeurIPS 2017), §6.1 and Table 2 · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

<!--PAGE
slug: tr-beam-search-and-averaging
title: "From Scores to Sentences: Averaging and Beam Search"
description: "The best next word is not always the start of the best sentence. Checkpoint averaging, greedy decoding and beam search, in code and equal to the library."
covers: "§6.1 (checkpoint averaging, beam search, length penalty)"
-->

You walk through a city and always take the street that looks best at the corner. You may end at a wall. A friend keeps four routes in mind and drops a route only when four others look better.

A trained **Transformer** gives a probability for each possible next word, and nothing more. Somebody must turn these numbers into a sentence. This page shows the two habits of the paper. It averages the last saved copies of the network. And it writes with a **beam**, the four routes of your friend.

## Averaged checkpoints and beam search

> [!PAPER] · §6.1
> [![The paragraph on checkpoint averaging and decoding, with averaging the last 5 checkpoints, beam size of 4, length penalty alpha = 0.6 and input length + 50 highlighted](/img/papers/transformer/p6-averaging.png)](/img/papers/transformer/p6-averaging.png)
>
> **What it says:** "For the base models, we used a single model obtained by averaging the last 5 checkpoints, which were written at 10-minute intervals." The translations use "beam search with a beam size of 4 and length penalty α = 0.6", and the output may be at most "input length + 50" tokens long.
>
> **What it means:**
>
> A **checkpoint** is a copy of all the weights, saved during training. Near the end of training, the weights still move a little from step to step. They are like the needle of a scale that shakes around the true weight. Average five readings of the needle and you get closer to the true value. Here the "readings" are five copies of the network, saved 10 minutes apart, and the average is taken weight by weight.
>
> A tiny example: one weight has the values 0.50, 0.54, 0.46, 0.52 and 0.48 in the five checkpoints. The averaged model uses 0.50. This costs nothing at test time: the result is still one network of the same size. The big models average the last 20 checkpoints.
>
> The second half of the paragraph is about how the trained model writes a sentence. The next definition explains beam search, and the length penalty comes after it.

> [!DEFINITION] Beam search
> A way to pick the output sentence one token at a time. **Greedy** decoding keeps only the single best word at each step. Beam search with a beam size of 4 keeps the 4 best partial sentences at each step. It extends each of them and again keeps the best 4. At the end it returns the best complete sentence.

{{FIG:sk6_beam|In short: greedy decoding keeps one sentence, and beam search keeps the best few. The example comes from our own run on this page.}}

Beam search compares sentences by their log probability: the sum of the logs of the probability of each word. Logs are easier to handle than products of many small numbers, and the order stays the same.

Why keep more than one? Say the first word can be A with probability 0.6 or B with 0.4. After A, the best next word has 0.5, and after B it has 0.9. Greedy takes A and gets $$0.6 \times 0.5 = 0.30$$. A beam of two also keeps B and finds $$0.4 \times 0.9 = 0.36$$.

There is one trap. Each new word adds a negative number (or zero), so the score of a sentence falls as it grows. Without a fix, beam search tends to prefer short translations. The length penalty from the GNMT paper divides the score by a factor that grows with the length $$|Y|$$:

$$
\text{score}(Y) = \frac{\log P(Y \mid X)}{\text{lp}(Y)}, \qquad \text{lp}(Y) = \frac{(5 + |Y|)^{\alpha}}{(5 + 1)^{\alpha}}
$$

Here $$X$$ is the source sentence, $$Y$$ a candidate translation, and $$\alpha$$ sets the strength of the penalty. With $$\alpha = 0$$ there is no correction. A tiny example with $$\alpha = 0.6$$: a short candidate of 4 tokens has $$\log P = -2.0$$, and a long one of 8 tokens has $$\log P = -2.4$$. The factors are $$(9/6)^{0.6} = 1.275$$ and $$(13/6)^{0.6} = 1.590$$. The scores become $$-2.0 / 1.275 = -1.568$$ and $$-2.4 / 1.590 = -1.509$$. The long candidate now wins, although its raw log probability was lower.

We ran a released translator with 4 beams and $$\alpha = 0.6$$. (The library's length formula is a little different. The code section shows both.)

Helsinki-NLP/opus-mt-en-de is a Marian model with the paper's base shapes: 6 + 6 layers, $$d_{\text{model}} = 512$$, 8 heads, $$d_{ff} = 2048$$ and sinusoidal positions. It was trained on other data with another vocabulary, so it is not the paper's model.

```text
layers 6+6, d_model 512, heads 8, d_ff 2048, vocabulary 58101, parameters 74.4 M
source (15 tokens): The law will never be perfect, but its application should be just.
greedy          : Das Gesetz wird nie perfekt sein, aber seine Anwendung sollte gerecht sein.
beam 4, alpha .6: Das Gesetz wird nie perfekt sein, aber seine Anwendung sollte gerecht sein.
output limit = input length + 50 = 65 tokens; used 15
```

For this sentence, greedy decoding and beam search give the same correct German. That is common for short, clear sentences. Beam search helps on hard sentences, where the best first word is not the best start for the whole sentence. We do not measure BLEU on the model here: we have no WMT test set, so any score from us would be a guess.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tf_beam"></div><figcaption>A sentence grows from left to right, and a higher dot has a better total score. Greedy search follows the best next word only. Beam search keeps four sentences open, and here the winner does not start with the best first word. The scores in this picture are made up.</figcaption></figure>

### Checkpoint averaging in code

Checkpoint averaging is the shortest algorithm on this page. A checkpoint is a dictionary from weight names to tensors, so the average is one dictionary of means.

**Method 1: from scratch.**

```python
def average_by_hand(state_dicts):
    """Weight by weight: the mean of the same tensor over all checkpoints."""
    return {k: sum(sd[k] for sd in state_dicts) / len(state_dicts) for k in state_dicts[0]}
```

To see it work, we need weights that still move at the end of training. We trained a tiny network (8 inputs, 32 hidden units, 1 output) on a noisy curve, with plain gradient descent and a large step. We saved a checkpoint every 100 steps, our stand-in for the paper's "10-minute intervals", and averaged the last 5.

**Method 2: with the library.** PyTorch has `torch.optim.swa_utils.AveragedModel`, which keeps a running mean of the weights it is given. "SWA" means stochastic weight averaging, a later method built on the same idea.

```python
last5 = checkpoints[-5:]
avg = average_by_hand(last5)
swa = AveragedModel(net)                  # Method 2: the library keeps a running mean
for sd in last5:
    net.load_state_dict(sd)
    swa.update_parameters(net)
```

```text
one weight in the last 5 checkpoints: -0.4073, -0.3782, -0.4102, -0.4517, -0.4189  -> mean -0.4133
validation loss of the last 5 checkpoints: 0.8701, 0.9201, 0.9074, 0.8006, 0.8326
validation loss of their average: 0.7449
average by hand vs AveragedModel: max abs difference 1.2e-07
```

The first line is the needle of the scale. One weight jumps between −0.45 and −0.38, and the average sits in the middle. The validation loss is measured on new data that the network never trained on. Every single checkpoint scores between 0.80 and 0.92, and their average scores 0.7449, better than all five. The noise of the last steps pushes each checkpoint a little off in a random direction, and the average cancels much of it. The library's running mean agrees with ours to 0.00000012, which is rounding.

One condition hides in this trick. The five checkpoints must be close to each other, in the same valley of the loss. Averaging two networks trained from different random starts usually gives a poor network, because their hidden units can be in a different order. The paper averages checkpoints that are only 10 minutes apart, from one run, so they are probably close.

### Greedy decoding in code

`model.generate` hides the decoding loop. Here we write it ourselves around the released Marian model. The excerpts on this page use names from the top of [`tx_part6_code.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/transformer/tx_part6_code.py), which holds the imports and loads the model. `START` begins a translation, `EOS` ends it, and `PAD` fills empty places. We use the model only for one thing: given the source and the tokens so far, give the log probability of every possible next token.

```python
@torch.no_grad()
def encode(text):
    x = tok([text], return_tensors='pt')
    memory = model.get_encoder()(**x).last_hidden_state     # (1, n, 512), computed once
    return x, memory


@torch.no_grad()
def next_log_probs(x, memory, prefixes):
    """log P(next token | source, prefix) for each prefix. prefixes: (beams, t) -> (beams, V)."""
    b = prefixes.shape[0]
    out = model(encoder_outputs=BaseModelOutput(last_hidden_state=memory.expand(b, -1, -1)),
                attention_mask=x['attention_mask'].expand(b, -1), decoder_input_ids=prefixes)
    logits = out.logits[:, -1]                    # scores for the token after the prefix
    logits[:, PAD] = -float('inf')                # the padding token is never a word
    return torch.log_softmax(logits, dim=-1)
```

The encoder runs once per sentence; its output is the "memory" that every decoder step reads. The decoder runs again at each step on the whole prefix. A faster program would keep the keys and values of earlier steps in a cache, but the result is the same. Marian's settings forbid the padding token as an output, so we set its score to minus infinity, as the library does.

**Method 1: from scratch.** Greedy decoding takes the best token, appends it, and repeats until the end token or the paper's limit of input length + 50.

```python
def greedy_decode(text, extra=50):
    x, memory = encode(text)
    ys = [START]
    for _ in range(x['input_ids'].shape[1] + extra):           # the paper's limit: input length + 50
        lp = next_log_probs(x, memory, torch.tensor([ys]))[0]
        best = int(lp.argmax())                                # the single best next token
        ys.append(best)
        if best == EOS:
            break
    return ys
```

**Method 2: with the library.** `model.generate(**x, num_beams=1, do_sample=False, max_new_tokens=n + 50)` is greedy decoding. We compared the token ids, not only the text, on two sentences:

```text
The law will never be perfect, but its application should be just.
  ours   : Das Gesetz wird nie perfekt sein, aber seine Anwendung sollte gerecht sein.
  library: same token ids: True
We trained the model on eight GPUs for twelve hours, and it still beat the ensembles.
  ours   : Wir trainierten das Modell zwölf Stunden lang an acht GPUs, und es schlug die Ensembles noch.
  library: same token ids: True
```

Our loop and the library choose the same tokens. Look at the end of the second translation: "schlug die Ensembles noch". A German reader expects "immer noch" (still) here; "noch" alone is less clear. Greedy decoding made one locally good choice and could not go back. Beam search can.

### Beam search in code

**Method 1: from scratch.** Beam search keeps $$k$$ open sentences, here 4. At each step it extends every open sentence by every token, adds the log probabilities, and keeps the best. A sentence that ends with the end token moves to a list of finished sentences. There, its score is divided by the length penalty.

```python
def lp_hf(n, alpha):
    return n ** alpha                             # the library: length to the power alpha


def lp_gnmt(n, alpha):
    return ((5 + n) / 6) ** alpha                 # the paper (from GNMT): ((5 + |Y|) / 6) ^ alpha


def beam_search(text, k=4, alpha=0.6, lp=lp_hf, extra=50):
    x, memory = encode(text)
    max_new = x['input_ids'].shape[1] + extra
    running = [([START], 0.0)]                    # (tokens, sum of log probabilities)
    finished = []                                 # (tokens, score after the length penalty)
    for t in range(1, max_new + 1):
        lp_next = next_log_probs(x, memory, torch.tensor([ys for ys, _ in running]))   # (beams, V)
        total = torch.tensor([s for _, s in running])[:, None] + lp_next               # score of every extension
        top_scores, top_idx = total.flatten().topk(2 * k)     # keep 2k, in case some of them end here
        V = lp_next.shape[1]
        new_running = []
        for rank, (score, idx) in enumerate(zip(top_scores.tolist(), top_idx.tolist())):
            beam, token = divmod(idx, V)
            ys = running[beam][0] + [token]
            if token == EOS:
                if rank < k:                      # only a top-k candidate may finish
                    finished.append((ys, score / lp(t, alpha)))
            elif len(new_running) < k:
                new_running.append((ys, score))
        finished = sorted(finished, key=lambda f: -f[1])[:k]
        running = new_running
        # stop when k sentences are finished and the best open one cannot beat the worst finished one
        if len(finished) == k and running[0][1] / lp(t, alpha) <= finished[-1][1]:
            break
    return finished[0]
```

Walk through one step. `total` is a table with one row per open sentence and one column per token: 4 × 58,101 scores. `flatten().topk(2 * k)` takes the best 8 of all of them at once, so two candidates may come from the same sentence. `divmod(idx, V)` turns a position in the flat list back into (sentence, token). We take 8 and not 4 because some of the best may be end tokens. Those leave the beam, and we still want 4 open sentences for the next step.

The stop rule needs care. A finished sentence can still lose to an open one that ends later with a better score. So the search stops only when 4 sentences are finished, and the best open sentence cannot beat the worst finished one. The open sentence is scored as if it ended now.

That is a shortcut, not a guarantee: a longer sentence is divided by a larger number, so its score could still rise. This is the library's default rule, and we copied it to get the same output. Our short version also expects that at least one sentence ends before the limit.

There are two length penalties in the code. The paper uses GNMT's $$((5 + n)/6)^{\alpha}$$, our formula with the length $$|Y| = n$$. Hugging Face's `length_penalty=0.6` uses $$n^{\alpha}$$ instead, where $$n$$ counts the new tokens including the end token. Both grow with the length, so both work against short outputs, but they give different numbers.

**Method 2: with the library.** `model.generate(**x, num_beams=4, length_penalty=0.6, max_new_tokens=n + 50)`. We compared the tokens and the final score, then ran our search again with the paper's penalty:

```text
The law will never be perfect, but its application should be just.
  ours   : Das Gesetz wird nie perfekt sein, aber seine Anwendung sollte gerecht sein.  (score -0.7540)
  library: same token ids: True, score -0.7540
  with the paper's penalty ((5 + n) / 6)^0.6: Das Gesetz wird nie perfekt sein, aber seine Anwendung sollte gerecht sein.  (score -1.8590)
We trained the model on eight GPUs for twelve hours, and it still beat the ensembles.
  ours   : Wir trainierten das Modell zwölf Stunden lang an acht GPUs, und es schlug die Ensembles immer noch.  (score -1.6315)
  library: same token ids: True, score -1.6315
  with the paper's penalty ((5 + n) / 6)^0.6: Wir trainierten das Modell zwölf Stunden lang an acht GPUs, und es schlug die Ensembles immer noch.  (score -4.2675)
length 4, log P -2.0: GNMT factor 1.275 -> -1.568;  library factor 2.297 -> -0.871
length 8, log P -2.4: GNMT factor 1.590 -> -1.509;  library factor 3.482 -> -0.689
```

Our beam search gives the library's tokens and the library's score to four decimals. On the second sentence, it finds "immer noch", the better German that greedy decoding missed. The paper's penalty picks the same translations here, with other score values. The last two lines redo the worked example with both penalties. Both prefer the longer candidate, and the library's factor grows faster.

> [!TIP] Try it yourself
> Two finished sentences: A has 3 tokens and $$\log P = -1.5$$, and B has 7 tokens and $$\log P = -1.9$$. Which one wins with the paper's penalty and $$\alpha = 0.6$$?
>
> <details><summary>Show the answer</summary>
>
> A: $$(8/6)^{0.6} = 1.188$$, so the score is $$-1.262$$. B: $$(12/6)^{0.6} = 1.516$$, so the score is $$-1.254$$. B wins by a little.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Average the last checkpoints.** In our small test, the mean of five was better than each of the five.
> - **Greedy decoding never goes back.** It wrote "noch" where a German reader expects "immer noch".
> - **Beam search keeps the 4 best partial sentences.** It found the better sentence, and our code gives the tokens of the library.
> - **A length penalty helps long sentences,** because each word makes the log probability lower.

## Check yourself

<details><summary>Why does the average of five networks work at all?</summary>

The five copies come from the same run, a few steps apart. They are close to each other, so much of the noise cancels and the knowledge stays.

</details>

<details><summary>Why does our code keep the best 8 extensions and not 4?</summary>

Some of them may end with the end token and leave the beam. We still want 4 open sentences.

</details>

<details><summary>With a beam of 1, what is beam search?</summary>

Greedy decoding.

</details>

**Next:** which of the many settings mattered? The authors [changed them one by one](tr-what-matters-in-the-design.md).

## The paper and the code

`tx_part6_code.py` holds all four functions.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §6.1 · [GNMT, for the length penalty](https://arxiv.org/abs/1609.08144) · [the released model](https://huggingface.co/Helsinki-NLP/opus-mt-en-de) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

<!--PAGE
slug: tr-what-matters-in-the-design
title: "What Matters in the Design: One Change at a Time"
description: "One head or thirty-two, two layers or eight, with dropout or without. Table 3 of the paper, and a count of every weight from the shapes alone."
covers: "§6.2, Table 3"
-->

A cook wants to know which ingredient makes the soup good. There is only one honest way: leave one out, cook again, taste.

The authors did this with the **Transformer**. They changed one part of the base model at a time, trained it again and wrote down the score. Some parts need two or three settings that change together. This page reads that table. It also shows that you can compute the last column, the number of weights, with a pencil.

You need a few letters to read it. $$N$$ is the number of layers in each half. $$d_{\text{model}}$$ is the length of a word vector, and $$d_{ff}$$ is the wide middle of the feed-forward network. $$h$$ is the number of **attention heads**, the parallel attention steps in a layer. Each head has queries and keys of $$d_k$$ numbers and values of $$d_v$$ numbers.

**Dropout** sets some numbers to 0 in training, and **label smoothing** makes the target a little unsure ([both here](tr-dropout-and-label-smoothing.md)). **BLEU** is [the score for a translation](part-6-results-and-impact.md), and higher is better.

## Model variations {§6.2}

Section 6.2 is an **ablation study**: change one part of the base model, train it again, and see what the change costs.

> [!DEFINITION] Ablation study
> An experiment that changes or removes one part of a system and keeps everything else the same. If the result gets worse, that part was useful. The name comes from surgery, where "ablation" means removing tissue.

> [!PAPER] · Table 3
> [![Table 3 of the paper: variations of the base model in rows A to E and the big model, with columns N, d_model, d_ff, h, d_k, d_v, P_drop, epsilon_ls, train steps, perplexity, BLEU and parameters in millions. The phrase unlisted values are identical to those of the base model is highlighted](/img/papers/transformer/p6-table3.png)](/img/papers/transformer/p6-table3.png)
>
> **What it says:** "Unlisted values are identical to those of the base model. All metrics are on the English-to-German translation development set, newstest2013." The perplexities are "per-wordpiece".
>
> **What it means:**
>
> Read the table like a list of recipes that differ from a base recipe. The first row is the base model with all its settings. Each later row writes only the settings that changed; an empty cell means "same as base". So row (C) with "2" under $$N$$ is the base model with 2 layers in place of 6.
>
> The scores come from a different test set than [the main results in Table 2](part-6-results-and-impact.md): newstest2013, the **development set**. Researchers use it to pick settings, and they keep the 2014 set for the final result. This is why the base model has 25.8 here and 27.3 in Table 2. Also, there is no checkpoint averaging in this table.
>
> The two quality columns are perplexity (lower is better) and BLEU (higher is better). The last column is the size of each model in millions of weights.

> [!DEFINITION] Perplexity (PPL)
> A measure of how unsure a language model is about the next token. It is $$e$$ to the power of the average loss. A perplexity of 4.92 means that the model is as unsure as if it had to choose among about 4.92 equally likely tokens. Lower is better.

The base model has a perplexity of 4.92, so its average loss is $$\ln 4.92 = 1.59$$ per token. The big model has 4.33, a loss of $$\ln 4.33 = 1.47$$. The perplexity is per **wordpiece**, [the sub-word units of the paper](part-5-training.md#the-data), so it cannot be compared with numbers per whole word.

## More heads, or bigger heads? {§6.2}

> [!PAPER] · §6.2
> [![The rows (A) paragraph of Section 6.2, with single-head and quality also drops off with too many heads highlighted](/img/papers/transformer/p6-rows-a.png)](/img/papers/transformer/p6-rows-a.png)
>
> **What it says:** rows (A) change the number of heads and the size of each head, "keeping the amount of computation constant". "While single-head attention is 0.9 BLEU worse than the best setting, quality also drops off with too many heads."
>
> **What it means:**
>
> Think of a budget of 512 numbers for each token. You can give it to 1 head of 512, 8 heads of 64, or 32 heads of 16. The product $$h \times d_k$$ stays 512, so the work and the weights stay the same. Our count shows it: all rows (A) have 63.1 million weights, and the paper leaves the column empty for them.
>
> The result is a sweet spot. One head gets 24.9 BLEU, eight and sixteen heads get 25.8, and thirty-two heads drop back to 25.4. One head can look at only one mix of places at a time, and [several heads can look at several](tr-multi-head-attention.md). But with 32 heads, each head has only 16 numbers for its queries and keys. That may be too few to compare tokens well. The table alone cannot prove the reason.

> [!PAPER] · §6.2
> [![The paragraph about rows B to E of Table 3, with reducing the attention key size d_k hurts model quality, bigger models are better, dropout is very helpful and nearly identical highlighted](/img/papers/transformer/p6-rows-bcde.png)](/img/papers/transformer/p6-rows-bcde.png)
>
> **What it says:** "reducing the attention key size $$d_k$$ hurts model quality". In rows (C) and (D), "bigger models are better, and dropout is very helpful in avoiding over-fitting". Learned positional embeddings give "nearly identical results to the base model".
>
> **What it means:**
>
> Rows (B) confirm the lesson of rows (A) from another side. With keys of 16 numbers, BLEU falls to 25.1. The authors read this as a hint that the dot product is a weak judge of "how well do these two tokens match", and that a better match function may help. Later work mostly kept the dot product and made the models bigger.
>
> Rows (C) show a pattern that later work built on: more weights, better scores. Two layers give 23.7 BLEU; $$d_{\text{model}} = 1024$$ gives 26.0; a wider feed-forward network gives 26.2. Rows (D) show the cost of removing regularisation: with no dropout, BLEU falls from 25.8 to 24.6.
>
> Row (E) is the most surprising. [The sinusoids](tr-word-order-from-sines.md) can be replaced by position vectors that the model learns, and nothing changes: 25.7 against 25.8. The authors kept the sinusoids because they may work for sentences longer than any seen in training. BERT and GPT later chose the learned version.

The most useful rows in one table, all from Table 3 of the paper:

| row | what changed | perplexity | BLEU |
|---|---|---:|---:|
| base | nothing | 4.92 | 25.8 |
| (A) | 1 head | 5.29 | 24.9 |
| (A) | 4 heads | 5.00 | 25.5 |
| (A) | 16 heads | 4.91 | 25.8 |
| (A) | 32 heads | 5.01 | 25.4 |
| (B) | keys of 16 numbers | 5.16 | 25.1 |
| (B) | keys of 32 numbers | 5.01 | 25.4 |
| (C) | 2 layers | 6.11 | 23.7 |
| (C) | 4 layers | 5.19 | 25.3 |
| (C) | 8 layers | 4.88 | 25.5 |
| (D) | no dropout | 5.77 | 24.6 |
| (D) | dropout 0.2 | 4.95 | 25.5 |
| (D) | no label smoothing | 4.67 | 25.3 |
| (D) | label smoothing 0.2 | 5.47 | 25.7 |
| (E) | learned positions | 4.92 | 25.7 |
| big | wider, 300,000 steps | 4.33 | 26.4 |

Three things are easy to miss. Eight layers did not beat six in BLEU, although their perplexity is lower. So "bigger is better" is a trend, not a rule for every row.

Label smoothing shows the trade that §5.4 describes. Without it, the perplexity is better (4.67), but BLEU is worse (25.3).

And most gaps are small. The paper gives one score for each row and no spread between runs. So do not read much into a difference of 0.1 or 0.2.

{{FIG:sk6_rows|In short: what one change does to the BLEU score of the base model on the development set. The bars start at 23.}}

## Counting the parameters by hand

The last column of Table 3 follows from the shapes alone. Each encoder layer has one attention block (four matrices: $$W^Q$$, $$W^K$$, $$W^V$$ and $$W^O$$), one feed-forward network (two matrices) and two layer norms. Each decoder layer has two attention blocks. The embedding matrix is [shared by the encoder input, the decoder input and the output layer](tr-feed-forward-and-embeddings.md#embeddings-and-the-shared-matrix). We count each matrix with its bias, and use the paper's shared vocabulary of about 37,000 tokens:

$$
\underbrace{4 \cdot 512^2}_{\text{attention}} + \underbrace{2 \cdot 512 \cdot 2048}_{\text{feed-forward}} = 1{,}048{,}576 + 2{,}097{,}152 = 3{,}145{,}728
$$

That is the main part of one encoder layer.

Now go on to the total. With the biases and the two norms, the layer has 3,152,384 weights. A decoder layer has one more attention block and one more norm: 4,204,032. Six of each make 44,138,496. The shared table adds $$37{,}000 \times 512 = 18{,}944{,}000$$. Together that is 63,082,496, or 63.1 million.

Our script adds up all the pieces for each row:

```text
row                             ours (M) paper (M)
base                                63.1        65
(A) h=1, dk=dv=512                  63.1      same
(A) h=16, dk=dv=32                  63.1      same
(B) dk=16                           56.0        58
(C) N=2                             33.7        36
(C) N=8                             77.8        80
(C) d_model=256, dk=dv=32           26.8        28
(C) d_model=1024, dk=dv=128        163.9       168
(C) d_ff=4096                       88.3        90
big                                214.2       213
base split: encoder 18.9 M, decoder 25.2 M, shared embedding 18.9 M
```

Our counts are 1 to 4 million below the paper's numbers, except for the big model, where we are 1.2 million over it. The paper does not give the exact vocabulary size or how it counted, so a small gap is expected. The pattern matches well: from row to row, our count and the paper's move by similar amounts.

The split is worth a look. The shared embedding alone is 18.9 million weights, as much as the whole encoder stack. The released Marian model has 74.4 million weights mostly for this reason. Its vocabulary of 58,101 tokens adds $$21{,}101 \times 512 = 10{,}803{,}712$$, or 10.8 million, weights to the embedding.

### The count in code

**Method 1: from scratch.** The count is a function of the shapes in Table 3's columns. Each line of it names one matrix or bias of the network. Note $$d_k$$ and $$d_v$$. The query and key projections make $$h$$ heads of $$d_k$$ numbers each. $$W^O$$ takes the $$h \times d_v$$ joined head outputs back to $$d_{\text{model}}$$.

```python
def count_params(N=6, d_model=512, d_ff=2048, h=8, d_k=None, d_v=None, vocab=37000):
    d_k = d_k or d_model // h
    d_v = d_v or d_model // h
    attention = (d_model * h * d_k + h * d_k        # W_Q and its bias: d_model -> h heads of d_k
                 + d_model * h * d_k + h * d_k      # W_K
                 + d_model * h * d_v + h * d_v      # W_V
                 + h * d_v * d_model + d_model)     # W_O: the joined heads -> d_model
    ffn = d_model * d_ff + d_ff + d_ff * d_model + d_model   # two linear layers with biases
    norm = 2 * d_model                                        # LayerNorm: a gain and a bias
    encoder_layer = attention + ffn + 2 * norm                # self-attention, FFN, 2 norms
    decoder_layer = 2 * attention + ffn + 3 * norm            # + attention over the encoder, 3 norms
    embedding = vocab * d_model                               # one matrix, shared 3 ways (Part 2)
    return N * encoder_layer + N * decoder_layer + embedding
```

**Method 2: with the library.** PyTorch has ready-made layers with the paper's structure: `nn.TransformerEncoderLayer` and `nn.TransformerDecoderLayer`. We build $$N$$ of each with the shapes of a row and let PyTorch count. The `meta` device creates the shapes without real numbers, so even the big model takes no memory.

```python
def count_with_torch(N=6, d_model=512, d_ff=2048, h=8, vocab=37000):
    """The same shapes built from PyTorch layers on the 'meta' device: no memory, only shapes."""
    with torch.device('meta'):
        enc = nn.ModuleList([nn.TransformerEncoderLayer(d_model, h, d_ff) for _ in range(N)])
        dec = nn.ModuleList([nn.TransformerDecoderLayer(d_model, h, d_ff) for _ in range(N)])
        emb = nn.Embedding(vocab, d_model)
    return sum(p.numel() for m in (enc, dec, emb) for p in m.parameters())
```

```text
row                  shapes (M) PyTorch (M) paper (M)
base                      63.08       63.08 =        65
(A) h=1, d_k=512          63.08       63.08 =         -
(A) h=4, d_k=128          63.08       63.08 =         -
(A) h=16, d_k=32          63.08       63.08 =         -
(A) h=32, d_k=16          63.08       63.08 =         -
(B) d_k=16                55.99    (cannot)        58
(B) d_k=32                58.35    (cannot)        60
(C) N=2                   33.66       33.66 =        36
(C) N=4                   48.37       48.37 =        50
(C) N=8                   77.80       77.80 =        80
(C) d_model=256           26.83       26.83 =        28
(C) d_model=1024         163.89      163.89 =       168
(C) d_ff=1024             50.49       50.49 =        53
(C) d_ff=4096             88.27       88.27 =        90
big                      214.25      214.25 =       213
Marian: count_params(vocab=58,101) = 73,886,208;  sum of the model's own tensors = 74,410,496;  difference 524,288
  the difference is the two stored tables of sinusoidal positions, 2 x 512 x 512 = 524,288
```

Our function and PyTorch agree to the last weight on every row they can both build ("="). PyTorch's attention cannot build rows (B). It always splits $$d_{\text{model}}$$ into $$h$$ equal heads, so $$d_k = d_{\text{model}}/h = 64$$; a key size of 16 or 32 with 8 heads needs our own code. This table also has the rows that the first one left out. Each follows the same pattern: our count is 1 to 4 million below the paper's, except for the big model.

The last two lines test the function on a real network. With Marian's vocabulary, it gives 73,886,208 weights. Marian itself holds 524,288 more, exactly $$2 \times 512 \times 512$$. Marian stores its sine-wave positions as two tables of 512 positions × 512 numbers, one for the encoder and one for the decoder. The paper computes those values with a formula, so our function does not count them. Everything else matches to the last weight.

> [!TIP] Try it yourself
> Count the weights of one encoder layer with $$d_{\text{model}} = 256$$ and $$d_{ff} = 1024$$, without biases and layer norms.
>
> <details><summary>Show the answer</summary>
>
> Attention: $$4 \times 256^2 = 262{,}144$$. Feed-forward: $$2 \times 256 \times 1024 = 524{,}288$$. Together: 786,432. That is a quarter of the base layer.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Eight or sixteen heads did best.** One head lost 0.9 BLEU, and thirty-two heads lost 0.4, for the same number of weights.
> - **Small keys hurt, and more layers helped up to six.** Two layers gave only 23.7.
> - **Dropout matters:** without it, 24.6 in place of 25.8. Learned positions changed almost nothing.
> - **The number of weights follows from the shapes.** We count 63.1 million for the base model, and the paper says 65.

## Check yourself

<details><summary>Why do all the rows (A) have the same number of weights?</summary>

The product of heads and numbers per head stays 512, so the matrices keep their size.

</details>

<details><summary>Why does the base model have 25.8 here and 27.3 in Table 2?</summary>

It is another test set, newstest2013, and this table uses no checkpoint averaging.

</details>

<details><summary>What does an ablation not tell you?</summary>

How changes work together, and why a score moves. It shows only that it moved.

</details>

**Next:** does the design work for something that is not a translation? [Grammar trees](tr-parsing-and-what-came-next.md).

## The paper and the code

`tx_part6.py` and `tx_part6_code.py` count the weights in two ways.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §6.2 and Table 3 · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

<!--PAGE
slug: tr-parsing-and-what-came-next
title: "A Second Task, the Conclusion and What Came Next"
description: "The same network writes grammar trees as if they were a foreign language. Then the paper ends with a plan, and we look at what became of it."
covers: "§6.3, Table 4, §7"
-->

A key that opens one door may be a lucky fit. If it opens a second door, in another house, you start to think that it is a good key.

The first door was translation. For the second one, the authors chose grammar. The model reads a sentence and must write its tree: which words belong together, and what each group is. This page reads that test, then the conclusion of the paper, and then what other people built from it. The model is a **Transformer**, with an encoder that reads and a decoder that writes.

## A second task: parsing {§6.3}

Translation is the task the Transformer was designed for. To show that the design is general, the authors try a task with a very different output.

> [!DEFINITION] Constituency parsing
> Splitting a sentence into nested phrases and naming each phrase. For "The cat sat", the parse is a tree: a sentence (S) made of a noun phrase (NP) "The cat" and a verb phrase (VP) "sat". It can be written as a bracketed string: (S (NP The cat) (VP sat)).

> [!PAPER] · §6.3
> [![The first two paragraphs of Section 6.3, with strong structural, significantly longer than the input, 4-layer transformer with d_model = 1024, about 40K training sentences and approximately 17M sentences highlighted](/img/papers/transformer/p6-parsing.png)](/img/papers/transformer/p6-parsing.png)
>
> **What it says:** in parsing, "the output is subject to strong structural constraints and is significantly longer than the input". The authors train "a 4-layer transformer with $$d_{model} = 1024$$" on "about 40K training sentences", and also in a setting with about 17 million sentences.
>
> **What it means:**
>
> The trick is to treat the tree as a sentence in a foreign language. The input is "The cat sat"; the output is "(S (NP The cat) (VP sat))". The same encoder and decoder that translate English to German now translate English to brackets.
>
> This is harder than it looks, for two reasons. First, the output must be well formed: every opened bracket must close, in the right order. One missing bracket breaks the whole tree. Second, the output is much longer than the input. Our three words became 12 symbols if you count each bracket, label and word. The decoder must keep track of deep nesting over long distances.
>
> The data is also small. 40,000 sentences is about 1% of the German translation data. Earlier RNN translation models had stayed behind the best parsers in this small-data setting.

> [!DEFINITION] F1 score
> One number that combines two: **precision** (what fraction of the predicted phrases are correct) and **recall** (what fraction of the true phrases were found). F1 is their harmonic mean, $$F_1 = 2PR / (P + R)$$. It is high only when both are high.

A tiny example. The true tree of a sentence has 10 phrases. A parser predicts 8 phrases, and 7 of them are correct. Then $$P = 7/8 = 0.875$$ and $$R = 7/10 = 0.700$$. The F1 score is $$2 \times 0.875 \times 0.700 / (0.875 + 0.700) = 1.225 / 1.575 = 0.778$$, or 77.8 in the units of Table 4.

> [!PAPER] · Table 4
> [![Table 4 of the paper: F1 scores on Section 23 of the Wall Street Journal for twelve parsers, with the two Transformer rows highlighted: 91.3 when trained on WSJ only and 92.7 in the semi-supervised setting](/img/papers/transformer/p6-table4.png)](/img/papers/transformer/p6-table4.png)
>
> **What it says:** "The Transformer generalizes well to English constituency parsing." It gets 91.3 F1 with the WSJ data only, and 92.7 in the semi-supervised setting.
>
> **What it means:**
>
> WSJ is the Wall Street Journal, a newspaper. People drew the trees for about 40,000 of its sentences. A predicted phrase counts as correct if it has the right words and the right name. "cat" alone is not correct when the tree says "The cat".
>
> The table has three groups, by training data. In the first group, with only the 40,000 WSJ sentences, the Transformer gets 91.3. Only one parser there scores higher: Dyer et al. with 91.7, a model built for parsing. The RNN translation model of Vinyals and Kaiser gets 88.3 on the same data, 3 points lower.
>
> In the second group, the training also used millions of sentences whose trees came from other parsers. This is called **semi-supervised**. Here the Transformer gets 92.7, the best of its group. Two parsers in the last rows score higher. One learned several tasks at once (Luong et al., 93.0). The other is a model that generates sentence and tree together (Dyer et al., 93.3).
>
> Here the text and the table do not agree. The text of §6.3 names only one better model, the Recurrent Neural Network Grammar. That is the parser of Dyer and colleagues. But Table 4 also lists the 93.0 of Luong et al.

> [!PAPER] · §6.3
> [![The result paragraphs of Section 6.3, with despite the lack of task-specific tuning and even when training only on the WSJ training set of 40K sentences highlighted](/img/papers/transformer/p6-parsing-result.png)](/img/papers/transformer/p6-parsing-result.png)
>
> **What it says:** "despite the lack of task-specific tuning our model performs surprisingly well". Unlike RNN sequence-to-sequence models, "the Transformer outperforms the BerkeleyParser even when training only on the WSJ training set of 40K sentences."
>
> **What it means:**
>
> The key phrase is "lack of task-specific tuning". The authors tried only a few settings: dropout, learning rate and beam size. They write that all other parameters stayed as in the English-to-German base model.
>
> Some numbers do differ. The parser has 4 layers and vectors of 1,024 numbers, in place of 6 and 512. The vocabulary has 16,000 tokens in the small setting and 32,000 in the large one. The output may be 300 tokens longer than the input, because trees are long. The beam has 21 sentences, and the length penalty is $$\alpha = 0.3$$. A network designed for translation, moved almost unchanged to a new task, came close to the best special-purpose parsers.
>
> This is an early sign of an idea that became important in the next years: one architecture for many tasks. The authors do not say it in these words. But a model that translates and parses with the same parts is a general tool, not a translation trick.

## The conclusion {§7}

> [!PAPER] · §7
> [![Section 7 of the paper, with the first sequence transduction model based entirely on attention, trained significantly faster, other than text, images, audio and video, and Making generation less sequential highlighted](/img/papers/transformer/p6-conclusion.png)](/img/papers/transformer/p6-conclusion.png)
>
> **What it says:** the Transformer is "the first sequence transduction model based entirely on attention". It "can be trained significantly faster" than recurrent or convolutional models. The authors plan to apply it to "modalities other than text", such as "images, audio and video", to study local, restricted attention for large inputs, and to make "generation less sequential".
>
> **What it means:**
>
> The first paragraph repeats the claim of the title: no recurrence, only attention. The second gives the evidence in two words: faster and better. [The missing chain of waiting steps](tr-waiting-steps-and-paths.md) explains why it is faster. Every position of a sentence is computed at the same time, so the graphics cards stay busy.
>
> The third paragraph is a plan, and later work took up most of it. "Images" became the Vision Transformer. "Local, restricted attention" became the windowed attention of later image models. "Audio" became speech models that are Transformers. "Less sequential generation" is the one item that stayed hard: most decoders still [write one token at a time](tr-teacher-forcing-and-writing.md).

## The series in one page

Here is the whole story in a few lines. [The older models](background-the-road-to-the-transformer.md) read a sentence one word at a time, and attention was only a helper. [Part 1](part-1-the-big-idea.md) gave the idea: drop the recurrence and keep only attention.

Part 2 built [the stacks](part-2-the-architecture.md), [the feed-forward networks and embeddings](tr-feed-forward-and-embeddings.md) and [the positions](tr-word-order-from-sines.md). Part 3 opened [the attention equation](part-3-attention.md) and [its heads](tr-multi-head-attention.md). Part 4 counted [the work](part-4-why-self-attention.md), [the waiting and the path](tr-waiting-steps-and-paths.md).

[Part 5](part-5-training.md) trained the model in 12 hours. [Part 6](part-6-results-and-impact.md) measured the scores and the cost.

{{FIG:sk6_family|In short: three families of models that grew from this paper.}}

### What came after

The effect went far beyond translation. Some later models kept only one half, and some changed the input:

- **Encoder only.** BERT (2018) kept only the encoder stack and trained it to fill in hidden words. It became the standard model for understanding text. The [BERT series](/papers/bert/) explains it.
- **Decoder only.** GPT (2018) kept only the decoder stack with its causal mask, without the attention to an encoder, and trained it to predict the next token. Most of today's large language models have this form. They still use the same kinds of blocks: attention, feed-forward network, residual connections and layer norm.
- **Other inputs.** The Vision Transformer (2020) cut images into patches, treated each patch as a word and read them with an encoder. Images were on the list of §7. The [ViT series](/papers/vit/) explains it. The [SAM series](/papers/sam/) shows a large image model built on it, with the "local, restricted attention" of §7 in the form of windows.
- **Bigger.** Rows (C) of Table 3 said "bigger models are better". Later work turned that remark into a rule: scale the weights, the data and the compute together, and the loss falls in a predictable way.

The base model of this paper has 65 million weights. Its block design is still at the core of today's large language models, which are many times bigger.

> [!TIP] Try it yourself
> A parser predicts 12 phrases, and 9 of them are right. The true tree has 15. Compute precision, recall and F1.
>
> <details><summary>Show the answer</summary>
>
> $$P = 9/12 = 0.75$$ and $$R = 9/15 = 0.60$$. $$F_1 = 2 \times 0.75 \times 0.60 / 1.35 = 0.667$$, or 66.7.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **A tree can be written as a line of brackets.** So the same encoder and decoder can learn it.
> - **With only 40,000 sentences** the model got 91.3 F1, and 92.7 with about 17 million extra ones.
> - **It was not the best of all.** Table 4 lists 93.3 and 93.0 for two other parsers.
> - **What came next:** models with only the encoder, models with only the decoder, and the same blocks for other inputs, such as images.

## Check yourself

<details><summary>Why is parsing hard for a model that writes one token after the other?</summary>

Every bracket must close in the right order, and the output is much longer than the input.

</details>

<details><summary>What does "semi-supervised" mean here?</summary>

The training also used about 17 million sentences whose trees came from other parsers, not from people.

</details>

<details><summary>Which plan of the conclusion is still hard?</summary>

Writing less sequentially. Most decoders still write one token at a time.

</details>

**Next:** the appendix of the paper shows pictures of [what single heads look at](tr-inside-the-heads.md).

## The paper and the code

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §6.3, Table 4 and §7 · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

<!--PAGE
slug: tr-inside-the-heads
title: "Inside the Heads: What Do They Look At?"
description: "One head links 'making' to 'more difficult' across five words. The three pictures of the appendix, and the same test on a released model, where one of them does not repeat."
covers: "Appendix, Figures 3, 4 and 5"
-->

Watch the eyes of someone who reads, and you learn what the reader looks for. At the word "its", the eyes jump back a few words. Whose?

A **head** is one of the eight small attention steps inside a layer of the Transformer. For every word it writes down how much it looks at every other word, and these numbers add up to 1. So we can watch its eyes. The appendix of the paper shows three such pictures. We look at them, and then we watch the heads of a released model on the same sentences.

## Inside the heads: the appendix {§Appendix}

The appendix has no text, only three figures. All come from layer 5 of the 6 encoder layers, and each shows several heads or compares two. They answer a question that the numbers cannot: what do the heads actually look at?

> [!PAPER] · Figure 3
> [![Figure 3 of the paper: the sentence It is in this spirit that a majority of American governments have passed new laws since 2009 making the registration or voting process more difficult, written twice. Coloured lines go from the word making to more and difficult. The caption says that many heads attend to a distant dependency of the verb making, completing the phrase making more difficult](/img/papers/transformer/p6-figure3.png)](/img/papers/transformer/p6-figure3.png)
>
> **What it says:** "Many of the attention heads attend to a distant dependency of the verb 'making', completing the phrase 'making...more difficult'." Only the attention of the word "making" is shown, and each colour is one head.
>
> **What it means:**
>
> Read the figure as two copies of the same sentence, one over the other. A line goes from a word in the top copy to a word in the bottom copy when the first looks at the second. The thicker the line, the larger the attention weight. All the thick lines from "making" end on "more" and "difficult".
>
> The point is the grammar. "Making ... more difficult" is one phrase, cut apart by five words. To translate "making", the model must know what is being made, and how. An RNN would have to carry "making" through seven steps to meet "difficult". Here, one head connects the two words in one step, at any distance.

We gave the same sentence to the released Marian model and printed where "making" looks in each head of encoder layer 5:

```text
27 tokens; query token "▁making" at position 17
  head 1: ▁making 0.60, ▁difficult 0.19, ▁passed 0.07   | weight on tokens 5 or more away: 0.34
  head 2: ▁laws 0.18, </s> 0.13, ▁passed 0.12   | weight on tokens 5 or more away: 0.45
  head 3: ▁difficult 0.71, ▁more 0.29, ▁process 0.00   | weight on tokens 5 or more away: 1.00
  head 4: ▁making 0.19, </s> 0.14, ▁passed 0.08   | weight on tokens 5 or more away: 0.47
  head 5: ▁more 0.29, . 0.18, </s> 0.13   | weight on tokens 5 or more away: 0.77
  head 6: ▁difficult 0.69, ▁more 0.12, </s> 0.04   | weight on tokens 5 or more away: 0.91
  head 7: ▁making 0.99, ▁difficult 0.01, ▁the 0.00   | weight on tokens 5 or more away: 0.01
  head 8: </s> 0.36, . 0.22, ▁making 0.07   | weight on tokens 5 or more away: 0.77
```

{{FIG:p6_making|Attention from the word "making" in the 8 heads of encoder layer 5 of the released Marian model. Darker cells mean more weight. Head 3 puts 0.71 on "difficult" and 0.29 on "more"; head 6 puts 0.69 on "difficult". Head 7 puts 0.99 on "making" itself.}}

The result is close to Figure 3. Head 3 puts all its weight on "difficult" (0.71) and "more" (0.29), six and seven tokens away. Head 6 does almost the same. This is a different model, trained by other people on other data, and it found the same link. Other heads do other things. Head 7 looks only at the word itself, and heads 2 and 8 spread their weight or rest on the end token.

### The heatmaps in code

Where do these numbers come from? The library returns them if you ask with `output_attentions=True`. But they are only [the softmax of the attention equation](part-3-attention.md), and we can compute them ourselves from the model's own weights.

**Method 1: from scratch.** We take the vectors that enter encoder layer 5 and apply the layer's query and key matrices. Then we split them into 8 heads and compute $$\text{softmax}(QK^\top / \sqrt{d_k})$$ for each head.

```python
@torch.no_grad()
def attention_weights_by_hand(layer, hidden, h=8):
    """softmax(Q K^T / sqrt(d_k)) for every head of one self-attention layer. hidden: (1, n, d_model)."""
    n, d_model = hidden.shape[1], hidden.shape[2]
    d_k = d_model // h
    Q = layer.self_attn.q_proj(hidden)                       # (1, n, d_model)
    K = layer.self_attn.k_proj(hidden)
    Q = Q.view(1, n, h, d_k).transpose(1, 2)                 # (1, h, n, d_k): split into heads
    K = K.view(1, n, h, d_k).transpose(1, 2)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)        # (1, h, n, n): every query against every key
    return torch.softmax(scores, dim=-1)                     # each row sums to 1


L = 4                                                        # layer 5 of 6, counted from 0
ours = attention_weights_by_hand(model.get_encoder().layers[L], enc.hidden_states[L])   # input of layer 5
lib = enc.attentions[L]
```

`enc.hidden_states` is the list of vectors between the layers. Entry 0 is the embedding, and entry 4 is the output of layer 4, the input of layer 5. The values $$V$$ are not needed. The weights depend only on queries and keys; the values come in after, when the weights mix them.

**Method 2: with the library.** `enc.attentions[4]` holds the same weights, from the same forward pass.

```text
27 tokens; shape (1, 8, 27, 27); by hand vs output_attentions: max abs difference 0.0e+00
```

The two agree exactly: 8 heads, each a table of 27 queries × 27 keys. The heatmap of "making" is one row of each table, row 18, for each of the 8 heads.

The last step is the picture. A heatmap maps each weight to a shade: 0 is blank, 1 is full ink. Our figure scripts draw SVG squares with an opacity equal to the weight. In a terminal, the same idea fits in a few lines, with ten characters from light to dark:

```python
SHADES = ' .:-=+*#%@'                                       # 10 levels of ink, light to dark


def text_heatmap(rows, labels):
    """One line per head; one character per token; darker = more weight."""
    lines = []
    for name, row in zip(labels, rows):
        lines.append(f'{name:>7s} |' + ''.join(SHADES[min(9, int(w * 10))] for w in row.tolist()) + '|')
    return lines
```

```text
 head 1 |                 +      .  |
 head 2 |            . . .         .|
 head 3 |                       :#  |
 head 4 |                 .        .|
 head 5 |                       : ..|
 head 6 |                       .*  |
 head 7 |                 @         |
 head 8 |                         :-|
columns: 27 tokens; "making" is column 18, "more" is 24, "difficult" is 25
```

Read it like the figure. Head 7's "@" sits in column 18: "making" looks at itself with weight 0.99. Heads 3 and 6 have their dark marks in columns 24 and 25, "more" and "difficult". Head 8 puts its marks at the right edge, on the full stop and the end token. The heatmap of "making" is the same table, drawn with more shades and the words as labels.

> [!PAPER] · Figure 4
> [![Figure 4 of the paper: the sentence The Law will never be perfect, but its application should be just, this is what we are missing, in my opinion. Top: all the attention lines of head 5. Bottom: the attention of the word its alone in heads 5 and 6, with sharp lines to Law and application](/img/papers/transformer/p6-figure4.png)](/img/papers/transformer/p6-figure4.png)
>
> **What it says:** two heads are "apparently involved in anaphora resolution". For the word "its", "the attentions are very sharp".
>
> **What it means:**
>
> In the sentence "The Law will never be perfect, but its application should be just", the word "its" points back to "Law". Finding the word that a pronoun refers to is called **anaphora resolution**. A translator needs it: in German, "its" becomes "seine" because "Gesetz" (law) is a neuter noun.
>
> In the bottom picture, nearly all the attention of "its" goes to two words: "Law" and "application". One tells what "its" refers to; the other tells what it owns. The word "apparently" in the caption is honest. A picture of one sentence suggests what a head does. It does not prove it.

```text
26 tokens; query token "▁its" at position 8
  head 1: ▁its 0.82, ▁The 0.14, ▁Law 0.02   | weight on tokens 5 or more away: 0.17
  head 2: ▁but 0.32, , 0.27, </s> 0.12   | weight on tokens 5 or more away: 0.22
  head 3: ▁application 0.88, </s> 0.04, ▁just 0.03   | weight on tokens 5 or more away: 0.05
  head 4: </s> 0.27, ▁its 0.14, ▁be 0.09   | weight on tokens 5 or more away: 0.60
  head 5: ▁be 0.46, ▁- 0.23, ▁should 0.11   | weight on tokens 5 or more away: 0.32
  head 6: ▁its 0.29, </s> 0.27, ▁application 0.27   | weight on tokens 5 or more away: 0.34
  head 7: ▁its 0.55, ▁be 0.17, ▁is 0.10   | weight on tokens 5 or more away: 0.21
  head 8: </s> 0.34, ▁but 0.14, , 0.07   | weight on tokens 5 or more away: 0.50
```

{{FIG:p6_its|Attention from the word "its" in the 8 heads of encoder layer 5 of the released Marian model. Head 3 puts 0.88 on "application". No head of this layer puts much weight on "Law": the largest is 0.036, in head 4.}}

Here our model does not repeat the paper. Head 3 puts 0.88 on "application", the word that "its" owns, as one head of the paper does. But no head in this layer puts much weight on "Law": the largest value is 0.036, in head 4. Marian still translates "its" as "seine", the correct form, in a shorter version of this sentence.

We do not know how. The link may be in another layer or in the decoder. We looked at one layer of one model, so the comparison shows what is possible, not a rule.

> [!PAPER] · Figure 5
> [![Figure 5 of the paper: the same Law sentence twice, with the full attention of two different heads of layer 5, one drawn in green and one in red. The patterns of the two heads differ](/img/papers/transformer/p6-figure5.png)](/img/papers/transformer/p6-figure5.png)
>
> **What it says:** "Many of the attention heads exhibit behaviour that seems related to the structure of the sentence." "The heads clearly learned to perform different tasks."
>
> **What it means:**
>
> Compare the two pictures. In the red head, most words send one strong line to a word close by, often the next word or the one before. It works like a reader who checks the neighbours of each word. In the green head, many lines cross the sentence and gather on a few words, such as "missing" and "application". That head collects information from far away.
>
> No one told the heads to split the work in this way. The training only asked for good translations. The division of labour came from the training itself. Our Marian heads show the same variety. One head looks almost only at the word itself, one jumps six or seven words ahead, and one rests on the end token.

> [!DEFINITION] Anaphora
> A word that points back to an earlier word for its meaning, like "its", "she" or "this". The earlier word is the **antecedent**. In "The Law ... its application", "its" is the anaphor and "Law" is the antecedent.

<figure><img src="/img/papers/transformer/part6-run.png" alt="Terminal output of tx_part6.py: the training cost in FLOPs, the parameter counts of the Table 3 rows, the Marian translation with greedy and beam search, and the attention of the words making and its in encoder layer 5" loading="lazy" /><figcaption>The output of tx_part6.py, as it ran for this article.</figcaption></figure>

> [!TIP] Try it yourself
> Head 6 gives "making" the weights 0.69 on "difficult", 0.12 on "more" and 0.04 on the end token. How much is left for all the other 24 tokens?
>
> <details><summary>Show the answer</summary>
>
> $$1 - 0.69 - 0.12 - 0.04 = 0.15$$.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Heads can link distant words in one step.** In the paper and in our model, heads connect "making" with "more difficult".
> - **Different heads do different things.** One looks almost only at the word itself, one at a word six or seven places away.
> - **Not everything repeats.** In our model, no head of layer 5 links "its" clearly with "Law".
> - **An attention map is a clue,** not a proof of how the model decides.

## Check yourself

<details><summary>Why do we not need the values <i>V</i> for these pictures?</summary>

The weights come from queries and keys only. The values are mixed afterwards.

</details>

<details><summary>Our model writes the correct "seine", but no head in layer 5 finds "Law". Is that a contradiction?</summary>

No. Another layer or the decoder may make the link. Or the model chose the right form for another reason. We looked at one layer.

</details>

<details><summary>Who decided which head does what?</summary>

Nobody. It came out of the training.

</details>

**Next:** you have seen every part, so now [build the whole model](part-7-build-it-from-scratch.md).

## The paper and the code

`tx_part6.py` prints the weights. `tx_part6_code.py` computes them by hand.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), Appendix · [the released model](https://huggingface.co/Helsinki-NLP/opus-mt-en-de) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)
