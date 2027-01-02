---
title: "What BERT Cannot Do: Seven Limits, Measured"
description: "A wall at 512 tokens, a mask that real text never has, lessons from only 15% of the words, blanks that do not know each other, and more. Each limit with the paper's own words or a measurement."
part: 6.3
covers: "§3, §3.1, Appendices A.1 and A.2"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

You give BERT a contract of five pages. The program stops with an error. You cut the text, and now it runs, but it has never seen the last pages. Then you hide a city name of two words, and BERT offers you "new town".

These are not accidents. They follow from how the model is built and trained. This page goes through seven limits. Where the paper names a limit, you see its own words. Where we can measure one, we use the public `bert-base-uncased` model.

## Limit 1: at most 512 tokens

> [!PAPER] · §A.2
> [![Appendix A.2: longer sequences are disproportionately expensive because attention is quadratic to the sequence length. BERT is pre-trained with sequence length 128 for 90 percent of the steps, then 512 for the last 10 percent to learn the positional embeddings](/img/papers/bert/p6-length.png)](/img/papers/bert/p6-length.png)
>
> **What it says:** "attention is quadratic to the sequence length", so long inputs are expensive. BERT trains on 128-token sequences for 90% of the steps and on 512-token sequences for the last 10%, "to learn the positional embeddings".
>
> **What it means:**
>
> The position table is like a ruler with marks only up to 511. BERT learned one position vector for each mark, and none beyond it. So 512 tokens is a hard wall, not a soft limit.
>
> Why not train on long sequences all the time? Because attention is "quadratic". The authors saved compute with short sequences for 90% of the steps and long ones only at the end.

> [!DEFINITION] Quadratic
> Growing with the square. Attention compares every token with every token. So 2 times more tokens means 2 × 2 = 4 times more comparisons, and 4 times more tokens means 16 times more.

BERT adds a [**position embedding**](bert-three-vectors-in-one-out.md) to every token. It comes from a table with one row per position. The code reads the size of that table and then tries a long input:

```python
bert = AutoModel.from_pretrained("bert-base-uncased")
print(bert.embeddings.position_embeddings.weight.shape)     # rows = positions it knows

long_text = " ".join(["BERT reads the whole input at once, so every token can look at every other token."] * 40)
print(len(tok(long_text).input_ids))                                   # all tokens
print(len(tok(long_text, truncation=True, max_length=512).input_ids))  # what is kept
bert(**tok(long_text, return_tensors="pt"))                            # try all of them
```

```text
1. The 512-token limit
   position embedding table: 512 rows x 768 numbers
   a long text has 722 tokens; with truncation it keeps 512; the rest is thrown away
   feeding all 722 tokens: RuntimeError: The size of tensor a (722) must match the size of tensor b (512) at non-singleton dimension 1
```

The table has exactly 512 rows. A 722-token text either crashes the model or loses its last 210 tokens. A few long paragraphs are already too much, so long documents have to be cut into pieces. This is the limit ModernBERT's 8192-token context attacks.

> [!DEFINITION] Truncation
> Cutting an input to a maximum length and throwing away the rest.

The usual workaround, used by the released SQuAD code, is to read a long text in **overlapping windows**. With window size $$w$$ content tokens (510, leaving room for `[CLS]` and `[SEP]`) and step $$s$$ between window starts, a text of $$N$$ tokens needs

$$
k = 1 + \left\lceil \frac{N - w}{s} \right\rceil \text{ windows}
$$

where $$\lceil \cdot \rceil$$ rounds up. We let two neighbouring windows share 128 tokens, so the step is $$s = 510 - 128 = 382$$. For $$N = 720$$ and $$w = 510$$: $$k = 1 + \lceil 210 / 382 \rceil = 2$$. Windows also keep the attention cost linear in $$N$$. Each window costs $$512^2$$ per head and layer, so all together cost $$k \times 512^2$$. One long input would cost $$(N + 2)^2$$, if the model could take it:

```text
N =    720: windows =   2; one long input (N+2)^2 =     521,284; windows k*512^2 =     524,288; ratio 0.99
N =   2000: windows =   5; one long input (N+2)^2 =   4,008,004; windows k*512^2 =   1,310,720; ratio 3.06
N =  10000: windows =  26; one long input (N+2)^2 = 100,040,004; windows k*512^2 =   6,815,744; ratio 14.68
```

<figure class="fig"><svg viewBox="0 0 760 440" role="img" aria-label="A 720-token text is cut into two 512-token windows that overlap by 128 tokens. Below, the number of attention entries for one long input grows with the square of the length, while windows grow in a straight line."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">A 720-token text, read as 2 overlapping windows of 512</text><rect class="box" x="40.0" y="46.0" width="680.0" height="26.0" rx="5"/><text class="t-tick" x="380.0" y="64.0" text-anchor="middle">the whole text: 720 tokens (BERT has position vectors for only 512)</text><rect class="box-1" x="40.0" y="92.0" width="481.7" height="26.0" rx="5"/><text class="t-tick" x="48.0" y="110.0" text-anchor="start">window 1: tokens 0-509 (510 + [CLS] + [SEP])</text><rect class="box-2" x="400.8" y="132.0" width="319.2" height="26.0" rx="5"/><text class="t-tick" x="408.8" y="150.0" text-anchor="start">window 2: tokens 382-719 (338 + [CLS] + [SEP])</text><rect class="box-on" x="400.8" y="160.0" width="120.9" height="14.0" rx="3"/><text class="t-on" x="461.2" y="192.0" text-anchor="middle">overlap o = 128 tokens, seen by both windows</text><text class="t-muted" x="40.0" y="192.0" text-anchor="start">step s = 382</text><text class="t-title" x="20.0" y="236.0" text-anchor="start">Attention entries per head per layer: one long input vs windows of 512</text><text class="t-note" x="130.0" y="270.0" text-anchor="end">N = 720</text><text class="t-muted" x="130.0" y="288.0" text-anchor="end">2 windows</text><g class="mark"><title>one long input: 521,284</title><rect class="s2" x="140" y="256" width="3.0" height="18" rx="3"/></g><text class="t-tick" x="149.0" y="270.0" text-anchor="start">521,284 (one long input)</text><g class="mark"><title>windows: 524,288</title><rect class="s1" x="140" y="278" width="3.0" height="18" rx="3"/></g><text class="t-tick" x="149.0" y="292.0" text-anchor="start">524,288 (windows)</text><text class="t-note" x="130.0" y="328.0" text-anchor="end">N = 2,000</text><text class="t-muted" x="130.0" y="346.0" text-anchor="end">5 windows</text><g class="mark"><title>one long input: 4,008,004</title><rect class="s2" x="140" y="314" width="17.6" height="18" rx="3"/></g><text class="t-tick" x="163.6" y="328.0" text-anchor="start">4,008,004 (one long input)</text><g class="mark"><title>windows: 1,310,720</title><rect class="s1" x="140" y="336" width="5.8" height="18" rx="3"/></g><text class="t-tick" x="151.8" y="350.0" text-anchor="start">1,310,720 (windows)</text><text class="t-note" x="130.0" y="386.0" text-anchor="end">N = 10,000</text><text class="t-muted" x="130.0" y="404.0" text-anchor="end">26 windows</text><g class="mark"><title>one long input: 100,040,004</title><rect class="s2" x="140" y="372" width="440.0" height="18" rx="3"/></g><text class="t-tick" x="586.0" y="386.0" text-anchor="start">100,040,004 (one long input)</text><g class="mark"><title>windows: 6,815,744</title><rect class="s1" x="140" y="394" width="30.0" height="18" rx="3"/></g><text class="t-tick" x="176.0" y="408.0" text-anchor="start">6,815,744 (windows)</text></svg><figcaption>Reading a 720-token text as two overlapping windows of 512. Window 1 covers tokens 0 to 509, window 2 tokens 382 to 719; the 128 tokens in between are seen by both. Below: attention entries per head and layer, one long input against windows, for 720, 2,000 and 10,000 tokens.</figcaption></figure>

The price: a token in window 1 never sees a token in window 2. Facts that are far apart in a long document cannot be combined. That is the real cost of the 512 wall, and why later models raised it.

## Limit 2: `[MASK]` never appears after pre-training

> [!PAPER] · §3.1
> [![Section 3.1: a downside is that we are creating a mismatch between pre-training and fine-tuning, since the MASK token does not appear during fine-tuning](/img/papers/bert/p6-mismatch.png)](/img/papers/bert/p6-mismatch.png)
>
> **What it says:** "a downside is that we are creating a mismatch between pre-training and fine-tuning, since the [MASK] token does not appear during fine-tuning."
>
> **What it means:**
>
> The authors saw this limit themselves. Think of a pilot who trained in a simulator with a warning light that the real plane does not have. Any habit tied to that light is useless in real flight.
>
> Their fix, the [80/10/10 rule](bert-the-80-10-10-rule.md), softens the problem but does not remove it.

During pre-training, BERT sees `[MASK]` in about 12% of positions (80% of the 15% chosen). In real use it never sees `[MASK]` at all. [Table 8](bert-longer-training-other-masks.md) of the paper measured how much this matters. XLNet named this the "pretrain-finetune discrepancy".

## Limit 3: only 15% of tokens teach the model

> [!PAPER] · §A.1
> [![Appendix A.1: compared to standard language model training, the masked LM only makes predictions on 15 percent of tokens in each batch, which suggests that more pre-training steps may be required for the model to converge](/img/papers/bert/p6-fifteen.png)](/img/papers/bert/p6-fifteen.png)
>
> **What it says:** the masked LM "only make[s] predictions on 15% of tokens in each batch", so "more pre-training steps may be required".
>
> **What it means:**
>
> In a left-to-right model, every token is a prediction target. In BERT, only the 15% chosen tokens are, so 85% of the tokens give no training signal of their own.
>
> Think of a quiz with 100 questions where only 15 are marked. You still learn, but you need more quizzes to learn the same amount. That is the "more pre-training steps" of the sentence.

<figure class="fig"><svg viewBox="0 0 760 252" role="img" aria-label="Where the training signal comes from. In BERT only the masked positions are scored. In ELECTRA every position is scored as real or replaced."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">BERT (masked LM): only the hidden tokens give a training signal</text><text class="t-title" x="20.0" y="134.0" text-anchor="start">ELECTRA (replaced token detection): every token gives a signal</text><rect class="box" x="20.0" y="40.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="41.0" y="59.5" text-anchor="middle">the</text><rect class="box" x="67.0" y="40.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="88.0" y="59.5" text-anchor="middle">cat</text><rect class="box-mask" x="114.0" y="40.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="135.0" y="59.5" text-anchor="middle">[M]</text><rect class="box" x="161.0" y="40.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="182.0" y="59.5" text-anchor="middle">on</text><rect class="box" x="208.0" y="40.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="229.0" y="59.5" text-anchor="middle">the</text><rect class="box" x="255.0" y="40.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="276.0" y="59.5" text-anchor="middle">mat</text><rect class="box" x="302.0" y="40.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="323.0" y="59.5" text-anchor="middle">and</text><rect class="box" x="349.0" y="40.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="370.0" y="59.5" text-anchor="middle">looked</text><rect class="box" x="396.0" y="40.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="417.0" y="59.5" text-anchor="middle">out</text><rect class="box-mask" x="443.0" y="40.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="464.0" y="59.5" text-anchor="middle">[M]</text><rect class="box" x="490.0" y="40.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="511.0" y="59.5" text-anchor="middle">the</text><rect class="box" x="537.0" y="40.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="558.0" y="59.5" text-anchor="middle">window</text><rect class="box" x="584.0" y="40.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="605.0" y="59.5" text-anchor="middle">at</text><rect class="box" x="631.0" y="40.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="652.0" y="59.5" text-anchor="middle">the</text><rect class="box" x="678.0" y="40.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="699.0" y="59.5" text-anchor="middle">birds</text><line class="edge" x1="135.0" y1="72.0" x2="135.0" y2="90.0" marker-end="url(#ah)"/><text class="t-on" x="135.0" y="106.0" text-anchor="middle">loss</text><line class="edge" x1="464.0" y1="72.0" x2="464.0" y2="90.0" marker-end="url(#ah)"/><text class="t-on" x="464.0" y="106.0" text-anchor="middle">loss</text><rect class="box" x="20.0" y="150.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="41.0" y="169.5" text-anchor="middle">the</text><rect class="box" x="67.0" y="150.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="88.0" y="169.5" text-anchor="middle">cat</text><rect class="box" x="114.0" y="150.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="135.0" y="169.5" text-anchor="middle">sat</text><rect class="box" x="161.0" y="150.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="182.0" y="169.5" text-anchor="middle">on</text><rect class="box" x="208.0" y="150.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="229.0" y="169.5" text-anchor="middle">the</text><rect class="box-2" x="255.0" y="150.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="276.0" y="169.5" text-anchor="middle">rug</text><rect class="box" x="302.0" y="150.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="323.0" y="169.5" text-anchor="middle">and</text><rect class="box" x="349.0" y="150.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="370.0" y="169.5" text-anchor="middle">looked</text><rect class="box" x="396.0" y="150.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="417.0" y="169.5" text-anchor="middle">out</text><rect class="box" x="443.0" y="150.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="464.0" y="169.5" text-anchor="middle">of</text><rect class="box" x="490.0" y="150.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="511.0" y="169.5" text-anchor="middle">the</text><rect class="box" x="537.0" y="150.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="558.0" y="169.5" text-anchor="middle">window</text><rect class="box" x="584.0" y="150.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="605.0" y="169.5" text-anchor="middle">at</text><rect class="box" x="631.0" y="150.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="652.0" y="169.5" text-anchor="middle">the</text><rect class="box" x="678.0" y="150.0" width="42.0" height="30.0" rx="6"/><text class="t-muted" x="699.0" y="169.5" text-anchor="middle">birds</text><line class="edge" x1="41.0" y1="182.0" x2="41.0" y2="198.0" marker-end="url(#ah)"/><text class="t-s3" x="41.0" y="214.0" text-anchor="middle">real</text><line class="edge" x1="88.0" y1="182.0" x2="88.0" y2="198.0" marker-end="url(#ah)"/><text class="t-s3" x="88.0" y="214.0" text-anchor="middle">real</text><line class="edge" x1="135.0" y1="182.0" x2="135.0" y2="198.0" marker-end="url(#ah)"/><text class="t-s3" x="135.0" y="214.0" text-anchor="middle">real</text><line class="edge" x1="182.0" y1="182.0" x2="182.0" y2="198.0" marker-end="url(#ah)"/><text class="t-s3" x="182.0" y="214.0" text-anchor="middle">real</text><line class="edge" x1="229.0" y1="182.0" x2="229.0" y2="198.0" marker-end="url(#ah)"/><text class="t-s3" x="229.0" y="214.0" text-anchor="middle">real</text><line class="edge" x1="276.0" y1="182.0" x2="276.0" y2="198.0" marker-end="url(#ah)"/><text class="t-bad" x="276.0" y="214.0" text-anchor="middle">fake</text><line class="edge" x1="323.0" y1="182.0" x2="323.0" y2="198.0" marker-end="url(#ah)"/><text class="t-s3" x="323.0" y="214.0" text-anchor="middle">real</text><line class="edge" x1="370.0" y1="182.0" x2="370.0" y2="198.0" marker-end="url(#ah)"/><text class="t-s3" x="370.0" y="214.0" text-anchor="middle">real</text><line class="edge" x1="417.0" y1="182.0" x2="417.0" y2="198.0" marker-end="url(#ah)"/><text class="t-s3" x="417.0" y="214.0" text-anchor="middle">real</text><line class="edge" x1="464.0" y1="182.0" x2="464.0" y2="198.0" marker-end="url(#ah)"/><text class="t-s3" x="464.0" y="214.0" text-anchor="middle">real</text><line class="edge" x1="511.0" y1="182.0" x2="511.0" y2="198.0" marker-end="url(#ah)"/><text class="t-s3" x="511.0" y="214.0" text-anchor="middle">real</text><line class="edge" x1="558.0" y1="182.0" x2="558.0" y2="198.0" marker-end="url(#ah)"/><text class="t-s3" x="558.0" y="214.0" text-anchor="middle">real</text><line class="edge" x1="605.0" y1="182.0" x2="605.0" y2="198.0" marker-end="url(#ah)"/><text class="t-s3" x="605.0" y="214.0" text-anchor="middle">real</text><line class="edge" x1="652.0" y1="182.0" x2="652.0" y2="198.0" marker-end="url(#ah)"/><text class="t-s3" x="652.0" y="214.0" text-anchor="middle">real</text><line class="edge" x1="699.0" y1="182.0" x2="699.0" y2="198.0" marker-end="url(#ah)"/><text class="t-s3" x="699.0" y="214.0" text-anchor="middle">real</text><text class="t-muted" x="20.0" y="240.0" text-anchor="start">The paper masks 15% of tokens (about 2 of these 15). ELECTRA asks "real or replaced?" at every position.</text></svg><figcaption>Where the learning signal comes from. In BERT's masked LM only the masked positions get a loss. In ELECTRA every position is checked as real or replaced (shown here as "fake"), so every token teaches the model something.</figcaption></figure>

[Appendix C.1](bert-longer-training-other-masks.md) tests this. The masked model starts a little behind, but it is soon ahead. ELECTRA turned this observation into a new pre-training task.

> [!DEFINITION] Loss
> A number that measures how wrong the model's predictions are. Training changes the weights to make the loss smaller. A position "gets a loss" if its prediction is scored and used for learning.

## Limit 4: two blanks are filled separately

When BERT fills several `[MASK]`s at once, it predicts each one **on its own**. It does not know what it put in the other blank. We masked both words of a two-word city name:

```text
3. Two [MASK]s at once: each one is predicted on its own
   i flew from [MASK] [MASK] to london last week.
     mask 1: new 0.042, the 0.037, chicago 0.037, la 0.028, portland 0.019
     mask 2: town 0.068, york 0.044, beach 0.025, city 0.021, ##town 0.017
   i flew from new [MASK] to london last week.  -> york 0.979, orleans 0.012, jersey 0.003
   i flew from los [MASK] to london last week.  -> angeles 1.000, vegas 0.000, ' 0.000
   i flew from hong [MASK] to london last week. -> kong 0.999, ##kong 0.001, china 0.000
```

Taking the top guess for each blank separately gives "new town". But once the first word is filled in, the second becomes almost certain: "york" (0.979) after "new", "angeles" after "los", "kong" after "hong". The two blanks depend on each other, and BERT's masked LM cannot use that when both are hidden. This is what XLNet meant by "neglects dependency between the masked positions".

In equations, the masked LM scores the two blanks $$a$$ and $$b$$ as if they were independent, while the true probability follows the [chain rule](bert-why-one-direction-is-not-enough.md):

$$
\underbrace{p(a)\, p(b)}_{\text{what BERT's two guesses give}} \qquad \text{versus} \qquad \underbrace{p(a)\, p(b \mid a)}_{\text{the chain rule}}
$$

```text
"new town":  p(a) = 0.0424, p(b) = 0.0678, p(b | a) = 0.0000
   independent p(a) p(b) = 0.002876;  chain rule p(a) p(b | a) = 0.000000
"new york":  p(a) = 0.0424, p(b) = 0.0440, p(b | a) = 0.9794
   independent p(a) p(b) = 0.001868;  chain rule p(a) p(b | a) = 0.041548
best pair by the independent score (over 29 candidate pairs): "new town" 0.002876
best pair by the chain rule:                                  "new york" 0.041548
```

<figure class="fig"><svg viewBox="0 0 760 378" role="img" aria-label="Two blanks in four steps. With both blanks hidden, BERT guesses each one on its own, and multiplying the two guesses favours new town. Filling the first blank with new makes york almost certain, and the chain rule picks new york."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box" x="10.0" y="10.0" width="362.0" height="170.0" rx="12"/><circle class="node on" cx="28.0" cy="28.0" r="11"/><text class="t-note" x="28.0" y="32.5" text-anchor="middle">1</text><text class="t-title" x="46.0" y="33.0" text-anchor="start">both blanks hidden</text><rect class="box" x="388.0" y="10.0" width="362.0" height="170.0" rx="12"/><circle class="node on" cx="406.0" cy="28.0" r="11"/><text class="t-note" x="406.0" y="32.5" text-anchor="middle">2</text><text class="t-title" x="424.0" y="33.0" text-anchor="start">multiply the two guesses</text><rect class="box" x="10.0" y="196.0" width="362.0" height="170.0" rx="12"/><circle class="node on" cx="28.0" cy="214.0" r="11"/><text class="t-note" x="28.0" y="218.5" text-anchor="middle">3</text><text class="t-title" x="46.0" y="219.0" text-anchor="start">fill in the first blank</text><rect class="box" x="388.0" y="196.0" width="362.0" height="170.0" rx="12"/><circle class="node on" cx="406.0" cy="214.0" r="11"/><text class="t-note" x="406.0" y="218.5" text-anchor="middle">4</text><text class="t-title" x="424.0" y="219.0" text-anchor="start">the chain rule</text><rect class="box" x="26.0" y="54.0" width="70.0" height="26.0" rx="6"/><text class="t-muted" x="61.0" y="71.5" text-anchor="middle">from</text><rect class="box-mask" x="102.0" y="54.0" width="70.0" height="26.0" rx="6"/><text class="t-muted" x="137.0" y="71.5" text-anchor="middle">[MASK]</text><rect class="box-mask" x="178.0" y="54.0" width="70.0" height="26.0" rx="6"/><text class="t-muted" x="213.0" y="71.5" text-anchor="middle">[MASK]</text><rect class="box" x="254.0" y="54.0" width="60.0" height="26.0" rx="6"/><text class="t-muted" x="284.0" y="71.5" text-anchor="middle">to</text><text class="t-tick" x="137.0" y="102.0" text-anchor="middle">blank 1</text><text class="t-tick" x="213.0" y="102.0" text-anchor="middle">blank 2</text><text class="t-tick" x="137.0" y="122.0" text-anchor="middle">new 0.042</text><text class="t-tick" x="137.0" y="138.0" text-anchor="middle">the 0.037</text><text class="t-tick" x="137.0" y="154.0" text-anchor="middle">chicago 0.037</text><text class="t-tick" x="213.0" y="122.0" text-anchor="middle">town 0.068</text><text class="t-tick" x="213.0" y="138.0" text-anchor="middle">york 0.044</text><text class="t-tick" x="213.0" y="154.0" text-anchor="middle">beach 0.025</text><text class="t-tick" x="406.0" y="70.0" text-anchor="start">independent score p(a) · p(b):</text><text class="t-mono" x="406.0" y="98.0" text-anchor="start">new town  0.0424 × 0.0678 = 0.0029</text><text class="t-mono" x="406.0" y="122.0" text-anchor="start">new york  0.0424 × 0.0440 = 0.0019</text><text class="t-bad" x="406.0" y="154.0" text-anchor="start">the winner is "new town", a place nobody flew from</text><rect class="box" x="26.0" y="240.0" width="70.0" height="26.0" rx="6"/><text class="t-muted" x="61.0" y="257.5" text-anchor="middle">from</text><rect class="box-on" x="102.0" y="240.0" width="70.0" height="26.0" rx="6"/><text class="t-tick" x="137.0" y="257.5" text-anchor="middle">new</text><rect class="box-mask" x="178.0" y="240.0" width="70.0" height="26.0" rx="6"/><text class="t-muted" x="213.0" y="257.5" text-anchor="middle">[MASK]</text><rect class="box" x="254.0" y="240.0" width="60.0" height="26.0" rx="6"/><text class="t-muted" x="284.0" y="257.5" text-anchor="middle">to</text><text class="t-tick t-strong" x="213.0" y="294.0" text-anchor="middle">york 0.979</text><text class="t-tick" x="213.0" y="310.0" text-anchor="middle">orleans 0.012</text><text class="t-tick" x="213.0" y="326.0" text-anchor="middle">jersey 0.003</text><text class="t-muted" x="28.0" y="346.0" text-anchor="start">knowing blank 1 makes blank 2 almost certain</text><text class="t-tick" x="406.0" y="256.0" text-anchor="start">chain rule p(a) · p(b | a):</text><text class="t-mono" x="406.0" y="284.0" text-anchor="start">new york  0.0424 × 0.9794 = 0.0415</text><text class="t-mono" x="406.0" y="308.0" text-anchor="start">new town  0.0424 × 0.000012 ≈ 0</text><text class="t-s3" x="406.0" y="340.0" text-anchor="start">"new york" wins by far</text></svg><figcaption>The two-blank problem in four panels. Both blanks hidden: BERT guesses "new" for blank 1 and "town" for blank 2. Multiplying the two guesses picks "new town". Filling blank 1 first makes blank 2 "york" with 0.979. The chain rule picks "new york" by far.</figcaption></figure>

> [!NOTE] Why "1.000" and "0.000"?
> The probabilities are rounded to three decimals. "1.000" means more than 0.9995, not exactly 1; "0.000" means less than 0.0005.

## Limit 5: no ready-made sentence vector

The vector at `[CLS]` is not a summary of the sentence. Footnote 6 of the paper says so, and [six pairs of sentences](bert-todays-encoders.md#does-bert-have-a-sentence-vector) show it. Without fine-tuning, an unrelated pair scores 0.873 and a related one 0.851.

## Limit 6: it does not write text

BERT is an encoder, and footnote 4 of the paper says what that means for writing text.

> [!PAPER] · §3, footnote 4
> [![Footnote 4 of the BERT paper: the bidirectional Transformer is often referred to as a Transformer encoder while the left-context-only version is referred to as a Transformer decoder since it can be used for text generation](/img/papers/bert/p6-footnote4.png)](/img/papers/bert/p6-footnote4.png)
>
> **What it says:** the bidirectional version "is often referred to as a 'Transformer encoder'", while the left-context-only version is a "'Transformer decoder' since it can be used for text generation".
>
> **What it means:**
>
> The paper itself draws the line. An encoder reads the whole input at once and gives back one vector per token. A decoder sees only the words to its left, so it can write text one word at a time.
>
> BERT is on the encoder side of that line by design. It has no natural way to write a long answer word by word. Chatbots are built on decoders, in the line of GPT, not on BERT.

## Limit 7: pre-training is expensive

> [!PAPER] · §A.2
> [![Appendix A.2: training of BERT-base was performed on 4 Cloud TPUs in Pod configuration, 16 TPU chips total; BERT-large on 16 Cloud TPUs, 64 TPU chips total; each pre-training took 4 days to complete](/img/papers/bert/p6-compute.png)](/img/papers/bert/p6-compute.png)
>
> **What it says:** BERT-base was trained on "4 Cloud TPUs in Pod configuration (16 TPU chips total)", BERT-large on "16 Cloud TPUs (64 TPU chips total)", and "each pre-training took 4 days to complete".
>
> **What it means:**
>
> 16 chips for 4 days is 64 chip-days for BERT-base; 64 chips for 4 days is 256 chip-days for BERT-large. In 2018, few people outside large labs had that much compute.
>
> That is why the public release of the weights mattered so much. Most people could never pre-train BERT, but anyone could download it and fine-tune it.

> [!DEFINITION] TPU
> Tensor Processing Unit: a chip designed by Google for neural network maths, similar in role to a GPU.

The good news is the paper's own: fine-tuning is cheap. Section 3.2 says every result in the paper "can be replicated in at most 1 hour on a single Cloud TPU, or a few hours on a GPU, starting from the exact same pre-trained model".

> [!PAPER] · §3.2
> [![From Section 3.2: compared to pre-training, fine-tuning is relatively inexpensive; all of the results in the paper can be replicated in at most 1 hour on a single Cloud TPU, or a few hours on a GPU, starting from the exact same pre-trained model](/img/papers/bert/p6-finetune-cost.png)](/img/papers/bert/p6-finetune-cost.png)
>
> **What it says:** "All of the results in the paper can be replicated in at most 1 hour on a single Cloud TPU, or a few hours on a GPU, starting from the exact same pre-trained model."
>
> **What it means:**
>
> Think of a bridge. One company pays to build it, and then everyone crosses it for a small toll. Pre-training is the bridge; fine-tuning is the toll.
>
> The expensive step is done once, by someone else. Everyone downstream pays only the cheap step: at most an hour on one Cloud TPU.

How big was the pre-training budget, in tokens? From the numbers in Appendix A.2:

```text
tokens per batch = 256 x 512 = 131,072  (the paper rounds to 128,000)
tokens seen      = 1,000,000 steps x 131,072 = 131,072,000,000  (an upper bound: 90% of steps use length 128)
with 90% of steps at length 128 and 10% at 512: 1,000,000 x 256 x (0.9 x 128 + 0.1 x 512) = 42,598,400,000
predicted tokens (15%) of that: 6,389,760,000
chip-days: BERT-base 16 chips x 4 days = 64; BERT-large 64 chips x 4 days = 256
```

One subtlety: the paper's "approximately 40 epochs over the 3.3 billion word corpus" matches the upper bound (131 billion tokens ÷ 3.3 billion words ≈ 40). If the batch stayed at 256 sequences during the length-128 phase, the model saw about 42.6 billion tokens, roughly 13 passes. The paper does not say whether the batch size changed between the two phases. So the text does not give the exact number of epochs.

> [!TIP] Try it yourself
> A text has 1,274 tokens. Windows hold 510 of them, and a new window starts every 382 tokens. How many windows do you need?

<details><summary>The answer</summary>

$$k = 1 + \lceil (1{,}274 - 510) / 382 \rceil = 1 + \lceil 2 \rceil = 3$$. The third window ends exactly at the last token.

</details>

> [!TAKEAWAYS] Key takeaways
> - **512 tokens** is a hard wall: the position table has 512 rows, and a text of 722 tokens gives an error.
> - Overlapping windows get around the wall, but facts that are far apart never meet.
> - `[MASK]` is in about 12% of the places in pre-training, and never in real use.
> - Two blanks are filled **independently**: "new town" beats "new york", although "york" has 0.979 once "new" is known.
> - BERT does not write text on its own, and its pre-training took 256 chip-days for the large model. Fine-tuning is cheap.

## Check yourself

<details><summary>Why can BERT not simply read token 600?</summary>

It has a learned position vector for each of the places 0 to 511, and none for 600.

</details>

<details><summary>What does the chain rule use that BERT's two guesses do not?</summary>

The word in the first blank. It multiplies with $$p(b \mid a)$$ instead of $$p(b)$$.

</details>

<details><summary>Which number of training passes can one not recover from the paper, and why?</summary>

The exact number of epochs. The paper does not say whether the batch size changed between the short and the long sequences.

</details>

That was the last new topic. Next: [the series in review](bert-the-series-in-review.md).

<details>
<summary>Run it yourself</summary>

```bash
pip install torch transformers
python bert_part6.py      # the limits and the sentence vectors, about a minute on a CPU
python bert_part6_math.py # distillation, two blanks, windows, token counts
```

<figure><img src="/img/papers/bert/part6-run.png" alt="Terminal output of bert_part6.py: the 512-token limit, cosine similarities for six sentence pairs with three kinds of vectors, two masks predicted separately and then one at a time, and named entities found by a fine-tuned BERT-base model" loading="lazy" /><figcaption>The real output of bert_part6.py.</figcaption></figure>

</details>

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [XLNet](https://arxiv.org/abs/1906.08237) · [ELECTRA](https://arxiv.org/abs/2003.10555) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

