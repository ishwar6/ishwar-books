---
title: "Results: How Well and at What Price?"
description: "The BLEU score by hand and in code, the table that made the Transformer famous, and how the authors estimated the cost of training."
part: 6.1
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

<figure class="fig sketch"><svg viewBox="0 0 600 390" role="img" aria-label="English to German. The best older ensemble scored 26.36 BLEU, the base Transformer 27.3 and the big Transformer 28.4, at a lower training cost."><text class="sk-t sk-c3 sk-b" x="192" y="30" font-size="20" text-anchor="middle">score (BLEU)</text><text class="sk-t sk-c2 sk-b" x="446" y="30" font-size="20" text-anchor="middle">training cost</text><path class="sk-f0" d="M26 46L296 46Q308 46 308 58L308 126Q308 138 296 138L26 138Q14 138 14 126L14 58Q14 46 26 46Z"/><path class="sk-l0" d="M24.3 44.9 C81.5 47.7, 134.1 47.5, 294.7 44.9 M25.5 45.9 C119.6 48.5, 215.2 48.5, 295.9 45.4 M296 46 C303.1 44.6, 307.7 49.7, 308.5 59.7 M296.7 46.6 C306.4 45.5, 308.5 49.7, 308.7 60.2 M308 59.9 C308.8 80.8, 309.4 100.2, 307.6 128 M307.3 58.1 C306.7 76.7, 308 93.8, 308.4 126.9 M308 126 C306.6 133.7, 303.1 137.9, 294.7 140.2 M309.3 126.6 C306.9 132.7, 301.5 139, 293.7 135.7 M296.1 137.6 C198.2 140.3, 97.6 138.9, 27.7 139 M295.2 138.8 C230.9 137.1, 164.9 137.4, 26.8 137.8 M26 138 C19.6 139.8, 16 133.5, 12.3 124.6 M27.5 136.3 C18.5 140.1, 13 135.1, 16.3 127.2 M13.6 127.7 C16.1 101.7, 15.7 82.8, 14.4 59.3 M13.5 124.9 C13.1 100.1, 13.6 75.9, 14.3 58.6 M14 58 C14.7 51.7, 18.5 44.4, 27.3 44 M14.8 59.6 C15.5 49.3, 18.8 46.8, 27.6 47.7 M26 46 C26 46, 26 46, 26 46 M26 46 C26 46, 26 46, 26 46"/><text class="sk-t sk-b" x="30" y="86" font-size="20" text-anchor="start">best before</text><text class="sk-t sk-cq" x="30" y="114" font-size="19.5" text-anchor="start">ConvS2S ensemble</text><text class="sk-t sk-b" x="292" y="102" font-size="25" text-anchor="end">26.36</text><path class="sk-f2" d="M334 70L475.85 70Q483.85 70 483.85 78L483.85 106Q483.85 114 475.85 114L334 114Q326 114 326 106L326 78Q326 70 334 70Z"/><path class="sk-l2 sk-hatch" d="M329.2 72.8 C329.2 72.8, 329.2 72.8, 329.2 72.8 M329.2 72.8 C329.2 72.8, 329.2 72.8, 329.2 72.8 M329.6 88 C331.2 84.4, 336.4 79.9, 341.9 73.6 M328.4 86.4 C332.9 82.3, 336.1 77.2, 341.1 73.2 M330.2 101.4 C333.5 94.6, 339.5 88, 351.8 71.9 M328.2 100.1 C337.2 89.2, 348.1 78.8, 352.8 72.7 M331.8 114.5 C344.5 98.6, 357.9 83.7, 363.3 74.1 M330.3 113.3 C344 99.1, 354.9 84.2, 365.4 73.5 M342 114.3 C354.7 102.1, 364.1 86.1, 376.8 71 M343.2 111.3 C350.6 105, 357.7 96.2, 377.1 73.2 M353.2 112.1 C363.8 102.7, 373.5 94.4, 390.5 75 M355.6 112.8 C363.7 103.3, 370.6 94.3, 387.8 73.2 M365.4 111.9 C376.9 102, 387 88.6, 401.6 70.9 M367.4 111.4 C375.2 102.7, 383.1 91.6, 399.7 71.7 M377 112.7 C383.8 103.2, 390.6 96.3, 412.2 70.9 M378.4 113.3 C390.4 98.4, 402.2 85.3, 412.2 73.2 M388.7 112.7 C396.9 106.1, 405.3 95.5, 426 74.9 M389.2 111.5 C401.7 97.9, 413.7 85.3, 424.5 72.4 M401.6 112 C415.3 99.5, 426.6 84.1, 434.7 74.1 M401.8 112.7 C410.6 101.8, 419.9 90.3, 435.8 74.1 M412.2 112.5 C420.3 101.1, 429.9 93.4, 446.9 71.4 M414 113.1 C423 104.3, 429.4 95.4, 448.6 72.4 M427.4 112.6 C435.8 104.2, 444.7 93.3, 461.3 72.8 M427.2 111.1 C432.9 103.4, 441.4 94.6, 460.3 72.2 M438 114.8 C447.5 100.6, 458.2 88.8, 472.3 72.9 M438.1 113.4 C449.8 99.7, 462.2 86.1, 471.9 73.5 M450.3 112.7 C459.1 105.5, 464.5 93.9, 482.6 73.4 M449.3 112.9 C460.8 99.9, 471 87.7, 481.3 74.5 M461.4 111.3 C469.9 101.5, 479.7 92, 483.6 90 M462.6 113.5 C468.2 104.4, 477 95.9, 483.2 87.8 M472.7 113 C476 107.5, 478.4 104.7, 484.2 101.9 M473.8 113.1 C477.6 108.2, 480.4 104.1, 482.3 101.3"/><path class="sk-l2" d="M333.7 70.7 C363.6 68.6, 389.6 70.8, 476.8 69.5 M334.2 70.4 C389.6 69.5, 446.1 70.4, 476.7 70.9 M475.9 70 C481.3 72, 484.1 74.7, 485.1 77.7 M474.8 70.1 C481.4 67.9, 486 74.4, 485.4 78.7 M484.4 76.7 C484.7 87.6, 482.3 99.5, 484.6 108 M482.9 78.5 C484.2 88.8, 483.7 99.8, 483.7 104.9 M483.9 106 C482.1 112.2, 479.3 113.8, 474.8 115.6 M484.8 106.8 C482.4 113.2, 483 113.2, 477.9 115.3 M477.3 115.3 C445.2 114.5, 415.5 115.4, 336.2 111.8 M475.8 115 C432.5 113.1, 388.3 114, 333.1 114.1 M334 114 C326.9 112, 328 112, 326.4 108 M333.4 112.4 C330 114.5, 326.8 112, 326.1 107.5 M327.9 105.7 C324 97.9, 326 92.9, 327.2 75.9 M326.9 106.2 C326.5 95, 326.8 84.2, 325.5 78.1 M326 78 C327.5 71.1, 326.9 69.8, 334.4 71.8 M327.7 78.2 C327.2 74.7, 331.1 71.1, 332.4 72.2 M334 70 C334 70, 334 70, 334 70 M334 70 C334 70, 334 70, 334 70"/><text class="sk-t sk-b" x="493.85" y="100" font-size="20" text-anchor="start">77</text><path class="sk-f3" d="M26 154L296 154Q308 154 308 166L308 234Q308 246 296 246L26 246Q14 246 14 234L14 166Q14 154 26 154Z"/><path class="sk-l3" d="M24.8 153.7 C79 158.1, 134.4 157.3, 294.3 155.7 M26.4 153.7 C83.1 155.2, 141.2 155.4, 295.3 154.5 M296 154 C302.4 155.5, 308.6 159.1, 309.7 166.8 M294.1 153.9 C305.7 153.6, 308.4 155.7, 310 165.9 M308.9 165.2 C305.5 184.2, 308.3 207.7, 307.1 236 M308 166.6 C307.2 188.4, 309 211, 308.7 234.2 M308 234 C308.3 241.2, 306.1 248, 295 245 M308.9 232.7 C308.9 240.5, 303 244.2, 295.2 246.7 M295.9 247.7 C231.3 244.3, 169.1 244.3, 27.7 244.7 M295.5 246.8 C203.4 246.1, 109.3 246, 26.2 246.1 M26 246 C16.8 246.4, 15.9 241, 13.2 235.5 M26.6 244.5 C19.8 245.7, 15.8 242.5, 15.5 233.2 M14.9 234.8 C15.4 220.8, 14.2 203.1, 15.6 164.4 M13.4 234.8 C15.3 213.9, 14.4 193.1, 13 167 M14 166 C16 157, 17.2 154.5, 28.2 153.3 M16.1 165.5 C15.1 158.8, 18.8 152.7, 27.9 153.9 M26 154 C26 154, 26 154, 26 154 M26 154 C26 154, 26 154, 26 154"/><text class="sk-t sk-b" x="30" y="194" font-size="20" text-anchor="start">base Transformer</text><text class="sk-t sk-cq" x="30" y="222" font-size="19.5" text-anchor="start">12 hours</text><text class="sk-t sk-b" x="292" y="210" font-size="25" text-anchor="end">27.3</text><path class="sk-f2" d="M329.075 178L329.69 178Q332.765 178 332.765 181.075L332.765 218.925Q332.765 222 329.69 222L329.075 222Q326 222 326 218.925L326 181.075Q326 178 329.075 178Z"/><path class="sk-l2" d="M329.1 178 C329.2 178, 329.4 178, 329.7 178 M329.1 178 C329.2 178, 329.4 178, 329.7 178 M329.7 178 C332.9 179, 333.6 179.1, 334.8 183.1 M331.4 177.7 C329.8 179.3, 331.4 177.8, 335.2 180.2 M334 180.9 C333 190.7, 332.1 199.9, 334.7 220.9 M333.8 181.9 C333.1 191.7, 332.9 202.6, 332.1 218.1 M332.8 218.9 C330.6 223, 333.4 221.8, 328.9 222.9 M333.5 219.9 C331 221.1, 332.9 224.4, 331.1 222 M329.6 222 C329.5 222.1, 329.4 222, 329.1 222 M329.7 222 C329.4 222, 329.2 222, 329.1 222 M329.1 222 C326.4 220.5, 327.9 222.7, 324 219.9 M330.8 220.6 C329.2 220.9, 323.7 221.3, 323.8 220.8 M325.9 221 C325 204.4, 325 190.8, 328 180 M326.2 218.1 C325.5 211.7, 325.6 202.8, 326.8 180.7 M326 181.1 C324 178.5, 327.3 179.2, 328.6 179.2 M324.1 179.8 C326.9 178.7, 326.1 179.3, 329.3 175.7 M329.1 178 C329.1 178, 329.1 178, 329.1 178 M329.1 178 C329.1 178, 329.1 178, 329.1 178"/><text class="sk-t sk-b" x="342.765" y="208" font-size="20" text-anchor="start">3.3</text><path class="sk-f3" d="M26 262L296 262Q308 262 308 274L308 342Q308 354 296 354L26 354Q14 354 14 342L14 274Q14 262 26 262Z"/><path class="sk-l3 sk-hatch" d="M16.9 265.1 C16.9 265.1, 16.9 265.1, 16.9 265.1 M16.9 265.1 C16.9 265.1, 16.9 265.1, 16.9 265.1 M15.3 277 C18.4 273.2, 22.6 272, 30.9 265.4 M18.1 279.2 C21.3 273.8, 26.6 268.9, 28.4 264.3 M15.3 290.8 C22.7 284.4, 31.9 274.2, 43.1 263.9 M16.2 292.8 C24.6 282.9, 35.4 272.3, 41.9 264.5 M17.8 306.1 C28.6 294.9, 36.8 283.7, 52.2 262.8 M17.2 305.9 C24.9 297.2, 34.9 285, 52.6 263.6 M17.5 321.6 C28.8 306.5, 39.7 290.7, 63.5 265.5 M16.5 318.8 C28.8 308.5, 39 294.7, 63.5 265.1 M15.8 334.8 C38.7 310.9, 62.4 285.7, 75.8 265.1 M17.6 333.3 C33.6 316.5, 48 298.3, 75.7 266.3 M18.5 348.2 C35.4 327.7, 51 306.8, 86.4 265.5 M16.5 348 C35 325.1, 54.5 303.2, 88.6 265.2 M26.9 350.7 C43 333, 58.4 314.2, 98.5 265.7 M25 352.2 C48.1 323.4, 72.9 296.9, 100.2 264.1 M38.4 350.8 C60.6 327.1, 83.5 301.1, 111.9 264 M36.4 351.8 C62 323.6, 87.6 294.9, 112.5 264 M49.4 349.8 C75 325.4, 97.7 297.9, 123.4 262.8 M49.3 352.5 C72.3 323.9, 97.2 296.6, 125.6 264.6 M59.5 350.7 C88.8 317.1, 118.5 288, 135 264 M60.5 350.9 C78.9 331.9, 95.9 311.5, 136 265 M71.7 353 C104.1 320.8, 131 284.1, 148.4 266.2 M74.2 350.2 C96.8 323.3, 121.9 295.8, 148.6 265.9 M84.8 353.1 C110.1 322.1, 134.2 290.5, 161.1 264.2 M84.4 351.5 C100.9 334.4, 116.2 317.8, 161 264.6 M96.6 353 C125.2 324, 147.9 292.1, 173.5 263.8 M95.7 352.6 C127.2 316.7, 156.1 281.6, 171.1 263.8 M107.3 353.2 C140.2 319.1, 170 285.2, 184.4 264 M108.5 351.5 C125.8 332, 141.6 313.7, 184.4 265.7 M119.8 351.8 C148.5 319.4, 175.9 285.6, 195.8 266.1 M121.5 351.3 C146.2 321.4, 172.8 290.2, 196.7 265.2 M134.3 351 C150.8 333.1, 171.4 307.7, 207.6 265.2 M132 350.6 C152.1 329.8, 172.5 307.6, 208.7 264.5 M143.3 352 C160.3 331.4, 178.4 313.9, 221.1 264.3 M145.8 351 C160.5 332.5, 176.7 314.8, 219.3 265.5 M158 351.3 C177.9 324.1, 203.5 296.5, 230.5 265.7 M157.8 350.7 C177.4 327.4, 199.6 302.8, 230.9 265.7 M168.9 349.7 C187.5 325.2, 210 304.2, 243.5 263 M168.3 351.7 C194.5 319.7, 221.3 289.7, 242.7 264.2 M178.7 352.9 C210 317.7, 236.3 283.7, 254.8 263.8 M181.4 351 C208.7 317.5, 240 283, 256.3 264.9 M190.8 350.3 C219.9 323.1, 244.2 292.1, 267.3 263.7 M192 351.1 C220.7 318.5, 247.9 287.1, 266.9 266.1 M202.7 350.4 C225.5 324.9, 247.1 304.2, 277.6 265 M203.7 350.8 C229.2 321.2, 255.3 292.6, 278.2 264.4 M214.5 351 C237.5 326.5, 259.5 303, 290.1 263.1 M217.1 350.9 C230.9 332.2, 246.9 314.8, 291.9 265.9 M228.8 352.8 C243.1 331.2, 261 316.2, 301.8 265.9 M228.7 352 C255.6 317.2, 285.8 283.9, 304 265.9 M240.3 351.5 C258 329.2, 279.2 304.4, 306 274.1 M240.6 350.5 C253.7 336.6, 267.3 321.1, 304.7 276.2 M253.8 351.1 C266.2 332.8, 282.9 312.9, 306.3 289.1 M251.2 351.2 C265.4 336.3, 278.7 320.7, 305.9 289.5 M265.7 351.8 C276.9 336.6, 289 324.9, 306.1 305.3 M262.9 351.5 C276 338.8, 287.4 325.6, 306.1 304.9 M276.4 350.1 C286.8 340, 296.3 326.8, 306.6 316 M276.2 351.3 C287 338.7, 297.2 325.9, 305.2 316.2 M286.1 352.4 C295.2 345.8, 299 337.5, 305 332.3 M288.1 350.6 C292.7 344.7, 299.6 338.1, 304.8 330.1 M299.3 352.2 C300.2 350.6, 303 347.5, 305.5 345.3 M299.3 351.2 C301.6 348.8, 303.8 346.3, 305.5 345.3"/><path class="sk-l3" d="M25.3 262.5 C79.9 259.5, 134.7 261.5, 297.5 262.9 M25.6 261.5 C100.7 263.6, 175.1 262.4, 296.4 261.8 M296 262 C306.1 262, 309.4 264.1, 306.4 274 M296 261.2 C304.9 261.7, 308.2 266.8, 306.3 271.6 M309.8 275 C308.4 292, 308.9 310.9, 306.7 343.9 M308.8 273 C307.7 300.1, 307.9 326.1, 309 341.4 M308 342 C309.9 348.7, 304.8 353.8, 295.4 354.3 M308.5 343.2 C305.9 348.3, 304.4 354.5, 296.7 352.6 M295.7 354.3 C213.7 351.7, 129.2 353.1, 27.7 353.9 M295.8 354.7 C228.2 355, 161.8 354.6, 25.7 354.4 M26 354 C18.4 353, 15.8 348.5, 14 341.9 M25.6 352.7 C16 356.4, 13.5 349.9, 14.7 344.2 M11.9 342 C12.9 322, 15.3 300.7, 12.3 273.9 M13.4 342.5 C13.4 325.6, 13.4 310.3, 13.9 273.2 M14 274 C12.8 266.6, 15.9 260.2, 24.6 262.6 M13 275.7 C14.7 268.3, 18.8 263.6, 28.2 260.2 M26 262 C26 262, 26 262, 26 262 M26 262 C26 262, 26 262, 26 262"/><text class="sk-t sk-b" x="30" y="302" font-size="20" text-anchor="start">big Transformer</text><text class="sk-t sk-cq" x="30" y="330" font-size="19.5" text-anchor="start">3.5 days</text><text class="sk-t sk-b" x="292" y="318" font-size="25" text-anchor="end">28.4</text><path class="sk-f2" d="M334 286L365.15 286Q373.15 286 373.15 294L373.15 322Q373.15 330 365.15 330L334 330Q326 330 326 322L326 294Q326 286 334 286Z"/><path class="sk-l2 sk-hatch" d="M329.2 288.8 C329.2 288.8, 329.2 288.8, 329.2 288.8 M329.2 288.8 C329.2 288.8, 329.2 288.8, 329.2 288.8 M327.6 304.2 C334.7 296.4, 338 293.4, 341.8 286.7 M328.4 302.2 C332.2 298.1, 336.7 294.3, 340.3 288.3 M328.4 317.5 C338 307.8, 346.3 298.4, 351.8 288.6 M328.5 316.7 C336.7 307.6, 347.1 297.5, 351.7 290.2 M330.2 327.8 C337.3 318.5, 348.4 308.3, 364 288 M331.2 327 C344.9 312.8, 356.7 298.9, 363.6 289.5 M342.4 326.4 C349 318.8, 355.8 311.1, 371.5 297.2 M344.7 325.9 C354 317.6, 363.3 306.4, 371.3 296.4 M354.5 326.7 C362.1 323, 365.4 318, 369.1 310.2 M355 328.3 C359.2 322.2, 364 318.3, 370.3 309.6 M366.9 327.6 C367.9 326.7, 368.3 325.4, 370.8 323.3 M367.6 327.3 C368.2 326.2, 369.1 325.4, 370.5 323.4"/><path class="sk-l2" d="M334.9 284.3 C339.4 288, 346 284.2, 365.3 288.1 M334.3 286 C344.6 286, 353.2 285.4, 364.4 285.2 M365.1 286 C369.2 285, 375.1 289.2, 372.3 292 M363.4 284.7 C369.2 284.1, 375 286.5, 372.4 295.1 M371.2 296.2 C374.1 303.9, 371.6 312, 373 323.8 M373.8 293.3 C373.8 301.9, 374.4 309.5, 373.6 321.7 M373.1 322 C374.7 327.2, 370.3 329.7, 364.8 329.7 M373.3 323.4 C370.8 328.8, 370.2 328.6, 365.2 332.2 M366.1 332.1 C353.2 328, 342.9 328.1, 336.1 330.8 M365.8 330.9 C355.2 329.8, 345.1 329.7, 333.9 330.8 M334 330 C330.2 329.5, 327.8 326.9, 328.1 320.9 M336 328.9 C327.6 330.8, 327.4 326.8, 324.4 324.5 M326.3 320 C326.3 317, 326.7 308.5, 325.1 294.9 M326.8 321.5 C326.9 314.9, 326.7 307.3, 325.1 294.9 M326 294 C325.6 290.4, 328.6 285.7, 336.1 286 M325.8 294.3 C326.4 288.6, 331.1 287.8, 333 284.7 M334 286 C334 286, 334 286, 334 286 M334 286 C334 286, 334 286, 334 286"/><text class="sk-t sk-b" x="383.15" y="316" font-size="20" text-anchor="start">23</text><text class="sk-t sk-cq" x="584" y="380" font-size="19.5" text-anchor="end">cost in 10¹⁸ operations</text></svg><figcaption>In short: a better score at a lower cost. The big model needed less than a third of the operations of the best older ensemble.</figcaption></figure>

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

