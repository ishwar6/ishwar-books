---
title: "Today's Encoders: Repaired Masks and Sentence Vectors"
description: "XLNet, ELECTRA and DeBERTa repair the masked language model. Sentence-BERT gives each text one vector, which we test on six pairs. ModernBERT reads 8,192 tokens. And where such models work today."
part: 6.2
covers: "later work, and §3.1, footnote 6"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

A help page has 10,000 questions. You want to find the two that ask the same thing. If BERT must read every pair together, it has to run about 50 million times. Is there a way to run it only 10,000 times?

There is, and it is one of several repairs that others made to BERT after 2018. This page reads three of them. Some models have a better lesson than `[MASK]`. Some give one vector for each text. And one is a modern BERT. At the end we see where such models work today.

## Fix the masked language model: XLNet, ELECTRA and DeBERTa

The masked LM has weak spots, and later papers named them directly. [BERT's limits](bert-what-it-cannot-do.md) goes through them.

**XLNet** (Yang et al., June 2019) says that "relying on corrupting the input with masks, BERT neglects dependency between the masked positions and suffers from a pretrain-finetune discrepancy". XLNet keeps bidirectional context but predicts words in many different random orders instead of using `[MASK]`.

> [!PAPER] Yang et al. (2019), XLNet · Abstract
> [![The XLNet abstract: relying on corrupting the input with masks, BERT neglects dependency between the masked positions and suffers from a pretrain-finetune discrepancy; XLNet is a generalized autoregressive pretraining method that maximizes the expected likelihood over all permutations of the factorization order](/img/papers/bert/p6-xlnet.png)](/img/papers/bert/p6-xlnet.png)
>
> **What it says:** BERT "neglects dependency between the masked positions and suffers from a pretrain-finetune discrepancy". XLNet instead maximises the likelihood "over all permutations of the factorization order".
>
> **What it means:**
>
> XLNet, from CMU and Google, names two of BERT's weaknesses in one sentence. "Neglects dependency between the masked positions" means that BERT fills two blanks without knowing what it put in the other. "Pretrain-finetune discrepancy" means that `[MASK]` appears in training but never in real use.
>
> We measure the separate blanks [on the real model](bert-what-it-cannot-do.md#limit-4-two-blanks-are-filled-separately). The BERT paper itself admits that `[MASK]` is missing in real use. XLNet's own fix is to predict the words in many random orders, so it never needs `[MASK]`.

**ELECTRA** (Clark et al., March 2020) points at a different cost: BERT only learns from the masked tokens. ELECTRA replaces some tokens with "plausible alternatives sampled from a small generator network", then trains the main model to say, for every token, whether it was replaced. This is "more efficient than MLM because the task is defined over all input tokens rather than just the small subset that was masked out". Its abstract gives an example: "we train a model on one GPU for 4 days that outperforms GPT (trained using 30x more compute) on the GLUE natural language understanding benchmark".

> [!PAPER] Clark et al. (2020), ELECTRA · Abstract
> [![The ELECTRA abstract: replaced token detection; instead of masking, corrupt the input by replacing some tokens with plausible alternatives from a small generator network, then train a discriminator that predicts whether each token was replaced; more efficient than MLM because the task is defined over all input tokens rather than just the small subset that was masked out](/img/papers/bert/p6-electra.png)](/img/papers/bert/p6-electra.png)
>
> **What it says:** "replaced token detection": a small generator fills some positions with plausible words, and the main model judges every token, original or replaced. This is efficient "because the task is defined over all input tokens rather than just the small subset that was masked out".
>
> **What it means:**
>
> Think of two kinds of reading test. In BERT's test, a few words of a page are blacked out, and the model must guess them. In ELECTRA's test, a few words were quietly swapped, and the main model must check every word.
>
> So every position gives a training signal, not only the 15% that were masked. ELECTRA comes from Stanford and Google.

<figure class="fig"><svg viewBox="0 0 760 360" role="img" aria-label="ELECTRA in three steps: mask a few tokens, let a small generator fill them with plausible words, then train the main model to label every token as original or replaced."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">ELECTRA: replaced token detection, in three steps</text><rect class="box" x="10.0" y="36.0" width="740.0" height="76.0" rx="12"/><circle class="node on" cx="28.0" cy="54.0" r="11"/><text class="t-note" x="28.0" y="58.5" text-anchor="middle">1</text><text class="t-title" x="46.0" y="59.0" text-anchor="start">mask a few tokens (like BERT)</text><rect class="box" x="250.0" y="64.0" width="70.0" height="30.0" rx="6"/><text class="t-muted" x="285.0" y="83.5" text-anchor="middle">the</text><rect class="box-mask" x="328.0" y="64.0" width="70.0" height="30.0" rx="6"/><text class="t-muted" x="363.0" y="83.5" text-anchor="middle">[MASK]</text><rect class="box" x="406.0" y="64.0" width="70.0" height="30.0" rx="6"/><text class="t-muted" x="441.0" y="83.5" text-anchor="middle">cooked</text><rect class="box" x="484.0" y="64.0" width="70.0" height="30.0" rx="6"/><text class="t-muted" x="519.0" y="83.5" text-anchor="middle">the</text><rect class="box-mask" x="562.0" y="64.0" width="70.0" height="30.0" rx="6"/><text class="t-muted" x="597.0" y="83.5" text-anchor="middle">[MASK]</text><rect class="box" x="10.0" y="122.0" width="740.0" height="76.0" rx="12"/><circle class="node on" cx="28.0" cy="140.0" r="11"/><text class="t-note" x="28.0" y="144.5" text-anchor="middle">2</text><text class="t-title" x="46.0" y="145.0" text-anchor="start">a small generator (a small masked LM) fills them</text><rect class="box" x="250.0" y="150.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="285.0" y="169.5" text-anchor="middle">the</text><rect class="box-3" x="328.0" y="150.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="363.0" y="169.5" text-anchor="middle">chef</text><rect class="box" x="406.0" y="150.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="441.0" y="169.5" text-anchor="middle">cooked</text><rect class="box" x="484.0" y="150.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="519.0" y="169.5" text-anchor="middle">the</text><rect class="box-2" x="562.0" y="150.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="597.0" y="169.5" text-anchor="middle">soup</text><text class="t-muted" x="363.0" y="196.0" text-anchor="middle">guessed right</text><text class="t-muted" x="597.0" y="196.0" text-anchor="middle">plausible but wrong</text><rect class="box" x="10.0" y="208.0" width="740.0" height="100.0" rx="12"/><circle class="node on" cx="28.0" cy="226.0" r="11"/><text class="t-note" x="28.0" y="230.5" text-anchor="middle">3</text><text class="t-title" x="46.0" y="231.0" text-anchor="start">the main model labels EVERY token: original or replaced?</text><rect class="box" x="250.0" y="236.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="285.0" y="255.5" text-anchor="middle">the</text><rect class="box" x="328.0" y="236.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="363.0" y="255.5" text-anchor="middle">chef</text><rect class="box" x="406.0" y="236.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="441.0" y="255.5" text-anchor="middle">cooked</text><rect class="box" x="484.0" y="236.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="519.0" y="255.5" text-anchor="middle">the</text><rect class="box" x="562.0" y="236.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="597.0" y="255.5" text-anchor="middle">soup</text><line class="edge" x1="285.0" y1="268.0" x2="285.0" y2="280.0" marker-end="url(#ah)"/><text class="t-s3" x="285.0" y="296.0" text-anchor="middle">original</text><line class="edge" x1="363.0" y1="268.0" x2="363.0" y2="280.0" marker-end="url(#ah)"/><text class="t-s3" x="363.0" y="296.0" text-anchor="middle">original</text><line class="edge" x1="441.0" y1="268.0" x2="441.0" y2="280.0" marker-end="url(#ah)"/><text class="t-s3" x="441.0" y="296.0" text-anchor="middle">original</text><line class="edge" x1="519.0" y1="268.0" x2="519.0" y2="280.0" marker-end="url(#ah)"/><text class="t-s3" x="519.0" y="296.0" text-anchor="middle">original</text><line class="edge" x1="597.0" y1="268.0" x2="597.0" y2="280.0" marker-end="url(#ah)"/><text class="t-bad" x="597.0" y="296.0" text-anchor="middle">replaced</text><text class="t-muted" x="20.0" y="330.0" text-anchor="start">BERT learns from 2 of these 5 positions; ELECTRA's main model gets a loss at all 5.</text><text class="t-muted" x="20.0" y="348.0" text-anchor="start">"chef" counts as original, because the generator happened to produce the real word.</text></svg><figcaption>ELECTRA in three steps. Mask a few tokens; a small generator fills them ("chef" guessed right, "soup" plausible but wrong); the main model labels every token as original or replaced. BERT learns from 2 of these 5 positions, ELECTRA's main model from all 5.</figcaption></figure>

**DeBERTa** (He et al., June 2020) changes attention itself: "each word is represented using two vectors that encode its content and position", instead of one vector that adds them together [as BERT does](bert-three-vectors-in-one-out.md).

## Use it differently: Sentence-BERT, and a modern BERT

**Sentence-BERT** (Reimers and Gurevych, August 2019) fixed a problem that the BERT paper names in footnote 6. Without fine-tuning, BERT's `[CLS]` vector is not a good sentence vector. Sentence-BERT says that averaging BERT's outputs or using the `[CLS]` output "yields rather bad sentence embeddings, often worse than averaging GloVe embeddings". (GloVe is an older method with one fixed vector for each word.) It fine-tunes BERT so that sentences with similar meanings get similar vectors. We test this ourselves next.

> [!PAPER] Reimers and Gurevych (2019), Sentence-BERT · Abstract
> [![The Sentence-BERT abstract: finding the most similar pair in 10,000 sentences requires about 50 million inference computations, about 65 hours, with BERT; SBERT uses siamese and triplet networks to derive semantically meaningful sentence embeddings that can be compared using cosine-similarity, reducing this to about 5 seconds](/img/papers/bert/p6-sbert.png)](/img/papers/bert/p6-sbert.png)
>
> **What it says:** with BERT reading every pair together, finding the most similar pair among 10,000 sentences "requires about 50 million inference computations (~65 hours)". SBERT produces "semantically meaningful sentence embeddings that can be compared using cosine-similarity", which cuts this "to about 5 seconds".
>
> **What it means:**
>
> Where does 50 million come from? It is the number of pairs: $$10{,}000 \times 9{,}999 / 2 \approx 5 \times 10^7$$. If BERT must read each pair together, that is 50 million BERT runs.
>
> Sentence-BERT gives each sentence its own vector instead. That turns the job into 10,000 BERT runs plus cheap cosine comparisons. This is what made BERT useful for search and similarity.

<figure class="fig"><svg viewBox="0 0 760 270" role="img" aria-label="Two ways to compare a query with a passage. A cross-encoder reads both in one input and outputs one score. A bi-encoder turns each into its own vector with the same BERT, then compares the vectors with cosine similarity."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="190.0" y="22.0" text-anchor="middle">Cross-encoder (BERT as in the paper)</text><text class="t-title" x="570.0" y="22.0" text-anchor="middle">Bi-encoder (Sentence-BERT)</text><rect class="box-1" x="40.0" y="200.0" width="140.0" height="30.0" rx="6"/><text class="t-tick" x="110.0" y="219.5" text-anchor="middle">query</text><rect class="box-2" x="200.0" y="200.0" width="140.0" height="30.0" rx="6"/><text class="t-tick" x="270.0" y="219.5" text-anchor="middle">passage</text><line class="edge" x1="190.0" y1="198.0" x2="190.0" y2="172.0" marker-end="url(#ah)"/><rect class="box-on" x="40.0" y="110.0" width="300.0" height="60.0" rx="10"/><text class="t-note" x="190.0" y="136.0" text-anchor="middle">one BERT reads both together</text><text class="t-muted" x="190.0" y="154.0" text-anchor="middle">every query token attends to every passage token</text><line class="edge" x1="190.0" y1="108.0" x2="190.0" y2="84.0" marker-end="url(#ah)"/><rect class="box-3" x="130.0" y="52.0" width="120.0" height="30.0" rx="8"/><text class="t-tick" x="190.0" y="72.0" text-anchor="middle">one score</text><text class="t-muted" x="190.0" y="252.0" text-anchor="middle">accurate; must run once per (query, passage) pair</text><rect class="box-1" x="430.0" y="200.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="495.0" y="219.5" text-anchor="middle">query</text><line class="edge" x1="495.0" y1="198.0" x2="495.0" y2="172.0" marker-end="url(#ah)"/><rect class="box-on" x="430.0" y="116.0" width="130.0" height="54.0" rx="10"/><text class="t-note" x="495.0" y="140.0" text-anchor="middle">BERT</text><text class="t-muted" x="495.0" y="158.0" text-anchor="middle">(same weights)</text><line class="edge" x1="495.0" y1="114.0" x2="495.0" y2="98.0" marker-end="url(#ah)"/><rect class="box-ghost" x="447.0" y="81.0" width="88.0" height="18.0" rx="4"/><g class="mark"><rect class="s1" x="450.0" y="84.0" width="12" height="12" rx="2" style="fill-opacity:0.52"/></g><g class="mark"><rect class="s1" x="464.0" y="84.0" width="12" height="12" rx="2" style="fill-opacity:0.95"/></g><g class="mark"><rect class="s1" x="478.0" y="84.0" width="12" height="12" rx="2" style="fill-opacity:0.44"/></g><g class="mark"><rect class="s1" x="492.0" y="84.0" width="12" height="12" rx="2" style="fill-opacity:0.78"/></g><g class="mark"><rect class="s1" x="506.0" y="84.0" width="12" height="12" rx="2" style="fill-opacity:0.61"/></g><g class="mark"><rect class="s1" x="520.0" y="84.0" width="12" height="12" rx="2" style="fill-opacity:0.86"/></g><rect class="box-2" x="600.0" y="200.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="665.0" y="219.5" text-anchor="middle">passage</text><line class="edge" x1="665.0" y1="198.0" x2="665.0" y2="172.0" marker-end="url(#ah)"/><rect class="box-on" x="600.0" y="116.0" width="130.0" height="54.0" rx="10"/><text class="t-note" x="665.0" y="140.0" text-anchor="middle">BERT</text><text class="t-muted" x="665.0" y="158.0" text-anchor="middle">(same weights)</text><line class="edge" x1="665.0" y1="114.0" x2="665.0" y2="98.0" marker-end="url(#ah)"/><rect class="box-ghost" x="617.0" y="81.0" width="88.0" height="18.0" rx="4"/><g class="mark"><rect class="s2" x="620.0" y="84.0" width="12" height="12" rx="2" style="fill-opacity:0.52"/></g><g class="mark"><rect class="s2" x="634.0" y="84.0" width="12" height="12" rx="2" style="fill-opacity:0.95"/></g><g class="mark"><rect class="s2" x="648.0" y="84.0" width="12" height="12" rx="2" style="fill-opacity:0.44"/></g><g class="mark"><rect class="s2" x="662.0" y="84.0" width="12" height="12" rx="2" style="fill-opacity:0.78"/></g><g class="mark"><rect class="s2" x="676.0" y="84.0" width="12" height="12" rx="2" style="fill-opacity:0.61"/></g><g class="mark"><rect class="s2" x="690.0" y="84.0" width="12" height="12" rx="2" style="fill-opacity:0.86"/></g><line class="edge-on" x1="544.0" y1="90.0" x2="616.0" y2="90.0"/><text class="t-on" x="580.0" y="74.0" text-anchor="middle">cosine</text><text class="t-muted" x="570.0" y="252.0" text-anchor="middle">fast; passage vectors are computed once, ahead of time</text><line class="edge-dim" x1="380.0" y1="40.0" x2="380.0" y2="262.0"/></svg><figcaption>Two ways to compare texts. Cross-encoder (BERT as in the paper): read the query and the passage together, one score per pair; accurate, but one BERT run for every pair. Bi-encoder (Sentence-BERT): one vector per text, compared by cosine; passage vectors can be computed once, ahead of time.</figcaption></figure>

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_bt_pairs"></div><figcaption>Twelve texts, compared in two ways. If BERT reads every pair, each line is one run. If each text gets its own vector, 12 runs are enough. Watch the circle fill up, then switch.</figcaption></figure>

## Does BERT have a sentence vector? {§3.1}

> [!PAPER] · §3.1, footnote 6
> [![Footnote 6: the vector C is not a meaningful sentence representation without fine-tuning, since it was trained with NSP](/img/papers/bert/p6-footnote6.png)](/img/papers/bert/p6-footnote6.png)
>
> **What it says:** "The vector C is not a meaningful sentence representation without fine-tuning, since it was trained with NSP."
>
> **What it means:**
>
> The `[CLS]` vector was trained for one job: to say whether sentence B follows sentence A. Nobody trained it to put similar sentences close together. So, without fine-tuning, it is not a summary of meaning.
>
> Many people still take BERT's `[CLS]` vector as "the meaning of the sentence". The paper warns against exactly that, and our measurement shows why.

> [!DEFINITION] Cosine similarity
> A score for how much two vectors point the same way: 1 means the same direction, and 0 means a right angle. A negative score means that they point away from each other. It is the standard way to compare sentence vectors.

The formula, $$\cos(a, b) = a \cdot b \,/\, (\lVert a \rVert \lVert b \rVert)$$, on one real pair of `[CLS]` vectors:

```text
a = C("A man is playing a guitar."), b = C("A person is making music."), each with 768 numbers
a . b = 199.086;  |a| = 15.498;  |b| = 15.086
cos = a . b / (|a| |b|) = 199.086 / (15.498 x 15.086) = 0.851   (torch: 0.851)
toy check in 2-D: a = (3, 4), b = (4, 3): a . b = 24, |a| = |b| = 5, cos = 24 / 25 = 0.96
```

<figure class="fig"><svg viewBox="0 0 760 262" role="img" aria-label="Cosine similarity measures the angle between two vectors. In two dimensions, (3, 4) and (4, 3) have cosine 0.96. For two real 768-number [CLS] vectors of BERT, the dot product 199.086 divided by the two lengths gives 0.851."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Cosine similarity: the angle between two vectors</text><line class="edge-dim" x1="70.0" y1="220.0" x2="286.0" y2="220.0"/><line class="edge-dim" x1="70.0" y1="220.0" x2="70.0" y2="22.0"/><line class="edge-1" x1="70.0" y1="220.0" x2="178.0" y2="76.0" marker-end="url(#ah)"/><line class="edge-2" x1="70.0" y1="220.0" x2="214.0" y2="112.0" marker-end="url(#ah)"/><text class="t-s1" x="174.0" y="66.0" text-anchor="middle">a = (3, 4)</text><text class="t-s2" x="226.0" y="112.0" text-anchor="start">b = (4, 3)</text><path class="edge-on" d="M95.9,185.4 A43.2,43.2 0 0 1 104.6,194.1"/><text class="t-on" x="126.0" y="174.0" text-anchor="start">θ</text><text class="t-tick" x="70.0" y="246.0" text-anchor="start">toy, in 2-D: a · b = 3·4 + 4·3 = 24, |a| = |b| = 5, cos θ = 24 / 25 = 0.96</text><text class="t-note" x="380.0" y="60.0" text-anchor="start">Real, in 768-D: [CLS] vectors of bert-base-uncased</text><text class="t-tick" x="380.0" y="84.0" text-anchor="start">a = C("A man is playing a guitar.")</text><text class="t-tick" x="380.0" y="102.0" text-anchor="start">b = C("A person is making music.")</text><rect class="box-ghost" x="377.0" y="113.0" width="116.0" height="18.0" rx="4"/><g class="mark"><rect class="s1" x="380.0" y="116.0" width="12" height="12" rx="2" style="fill-opacity:0.33"/></g><g class="mark"><rect class="s1" x="394.0" y="116.0" width="12" height="12" rx="2" style="fill-opacity:0.91"/></g><g class="mark"><rect class="s1" x="408.0" y="116.0" width="12" height="12" rx="2" style="fill-opacity:0.85"/></g><g class="mark"><rect class="s1" x="422.0" y="116.0" width="12" height="12" rx="2" style="fill-opacity:0.49"/></g><g class="mark"><rect class="s1" x="436.0" y="116.0" width="12" height="12" rx="2" style="fill-opacity:0.49"/></g><g class="mark"><rect class="s1" x="450.0" y="116.0" width="12" height="12" rx="2" style="fill-opacity:0.95"/></g><g class="mark"><rect class="s1" x="464.0" y="116.0" width="12" height="12" rx="2" style="fill-opacity:0.33"/></g><g class="mark"><rect class="s1" x="478.0" y="116.0" width="12" height="12" rx="2" style="fill-opacity:0.80"/></g><text class="t-muted" x="500.0" y="126.0" text-anchor="start">... 768 numbers</text><rect class="box-ghost" x="377.0" y="133.0" width="116.0" height="18.0" rx="4"/><g class="mark"><rect class="s2" x="380.0" y="136.0" width="12" height="12" rx="2" style="fill-opacity:0.35"/></g><g class="mark"><rect class="s2" x="394.0" y="136.0" width="12" height="12" rx="2" style="fill-opacity:0.51"/></g><g class="mark"><rect class="s2" x="408.0" y="136.0" width="12" height="12" rx="2" style="fill-opacity:0.58"/></g><g class="mark"><rect class="s2" x="422.0" y="136.0" width="12" height="12" rx="2" style="fill-opacity:0.28"/></g><g class="mark"><rect class="s2" x="436.0" y="136.0" width="12" height="12" rx="2" style="fill-opacity:0.76"/></g><g class="mark"><rect class="s2" x="450.0" y="136.0" width="12" height="12" rx="2" style="fill-opacity:0.95"/></g><g class="mark"><rect class="s2" x="464.0" y="136.0" width="12" height="12" rx="2" style="fill-opacity:0.57"/></g><g class="mark"><rect class="s2" x="478.0" y="136.0" width="12" height="12" rx="2" style="fill-opacity:0.37"/></g><text class="t-muted" x="500.0" y="146.0" text-anchor="start">... 768 numbers</text><text class="t-mono" x="380.0" y="180.0" text-anchor="start">a · b = 199.086</text><text class="t-mono" x="380.0" y="200.0" text-anchor="start">|a| = 15.498,  |b| = 15.086</text><text class="t-mono" x="380.0" y="226.0" text-anchor="start">cos = 199.086 / (15.498 × 15.086) = 0.851</text></svg><figcaption>Cosine similarity is the angle between two vectors. Toy, in 2-D: (3, 4) and (4, 3) have cos 0.96. Real, in 768-D: the raw [CLS] vectors of "A man is playing a guitar." and "A person is making music." have cos 0.851.</figcaption></figure>

> [!DEFINITION] Sentence embedding
> One vector for a whole sentence, built so that sentences with similar meanings get vectors that point in similar directions. Search engines and chat-with-your-documents systems compare such vectors to find related text.

We compared six sentence pairs, three related and three unrelated, with three kinds of vector:

- **raw BERT [CLS]**: the vector C of `bert-base-uncased`, as the footnote warns against;
- **raw BERT, mean of tokens**: the average of all of BERT's output vectors;
- **all-MiniLM-L6-v2**: a public model from the Sentence-BERT authors' library. It has BERT's architecture, but it is small: 6 layers, 384 numbers per token and 22.7M parameters. By its model card, it was fine-tuned on over 1 billion sentence pairs to make similar sentences close.

```text
   pair (R = related, U = unrelated)                                   raw [CLS]  raw mean  MiniLM
   R A man is playing a guitar.   | A person is making music.              0.851     0.746   0.590
   R How do I reset my password?  | I forgot my login details.             0.929     0.672   0.541
   R The weather is lovely today. | It is sunny and warm outside.          0.951     0.857   0.705
   U A man is playing a guitar.   | The stock market fell sharply.         0.776     0.584  -0.064
   U How do I reset my password?  | Penguins live in Antarctica.           0.795     0.517  -0.035
   U The weather is lovely today. | He parked the truck in the garage.     0.873     0.598   0.013
   average related / unrelated:  raw [CLS] 0.910 / 0.815,  raw mean 0.758 / 0.566,  MiniLM 0.612 / -0.029
```

<figure class="fig"><svg viewBox="0 0 760 274" role="img" aria-label="Cosine similarities for three related and three unrelated sentence pairs. With raw BERT the two groups overlap. The model fine-tuned for similarity separates them cleanly."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Cosine similarity of six sentence pairs</text><line class="grid" x1="220.0" y1="50" x2="220.0" y2="218"/><text class="t-tick" x="220.0" y="236.0" text-anchor="middle">-0.2</text><line class="grid" x1="303.3" y1="50" x2="303.3" y2="218"/><text class="t-tick" x="303.3" y="236.0" text-anchor="middle">0.0</text><line class="grid" x1="386.7" y1="50" x2="386.7" y2="218"/><text class="t-tick" x="386.7" y="236.0" text-anchor="middle">0.2</text><line class="grid" x1="470.0" y1="50" x2="470.0" y2="218"/><text class="t-tick" x="470.0" y="236.0" text-anchor="middle">0.4</text><line class="grid" x1="553.3" y1="50" x2="553.3" y2="218"/><text class="t-tick" x="553.3" y="236.0" text-anchor="middle">0.6</text><line class="grid" x1="636.7" y1="50" x2="636.7" y2="218"/><text class="t-tick" x="636.7" y="236.0" text-anchor="middle">0.8</text><line class="grid" x1="720.0" y1="50" x2="720.0" y2="218"/><text class="t-tick" x="720.0" y="236.0" text-anchor="middle">1.0</text><text class="t-tick" x="206.0" y="82.0" text-anchor="end">raw BERT [CLS]</text><g class="mark"><title>A man is playing a guitar. | A person is making music.: 0.851</title><circle class="s3 ring" cx="657.9" cy="71" r="6"/></g><g class="mark"><title>How do I reset my password? | I forgot my login details.: 0.929</title><circle class="s3 ring" cx="690.4" cy="71" r="6"/></g><g class="mark"><title>The weather is lovely today. | It is sunny and warm outside.: 0.951</title><circle class="s3 ring" cx="699.6" cy="71" r="6"/></g><g class="mark"><title>A man is playing a guitar. | The stock market fell sharply.: 0.776</title><circle class="s2 ring" cx="626.7" cy="85" r="6"/></g><g class="mark"><title>How do I reset my password? | Penguins live in Antarctica.: 0.795</title><circle class="s2 ring" cx="634.6" cy="85" r="6"/></g><g class="mark"><title>The weather is lovely today. | He parked the truck in the garage.: 0.873</title><circle class="s2 ring" cx="667.1" cy="85" r="6"/></g><text class="t-tick" x="206.0" y="138.0" text-anchor="end">raw BERT, mean of tokens</text><g class="mark"><title>A man is playing a guitar. | A person is making music.: 0.746</title><circle class="s3 ring" cx="614.2" cy="127" r="6"/></g><g class="mark"><title>How do I reset my password? | I forgot my login details.: 0.672</title><circle class="s3 ring" cx="583.3" cy="127" r="6"/></g><g class="mark"><title>The weather is lovely today. | It is sunny and warm outside.: 0.857</title><circle class="s3 ring" cx="660.4" cy="127" r="6"/></g><g class="mark"><title>A man is playing a guitar. | The stock market fell sharply.: 0.584</title><circle class="s2 ring" cx="546.7" cy="141" r="6"/></g><g class="mark"><title>How do I reset my password? | Penguins live in Antarctica.: 0.517</title><circle class="s2 ring" cx="518.8" cy="141" r="6"/></g><g class="mark"><title>The weather is lovely today. | He parked the truck in the garage.: 0.598</title><circle class="s2 ring" cx="552.5" cy="141" r="6"/></g><text class="t-tick" x="206.0" y="194.0" text-anchor="end">all-MiniLM-L6-v2 (fine-tuned)</text><g class="mark"><title>A man is playing a guitar. | A person is making music.: 0.590</title><circle class="s3 ring" cx="549.2" cy="183" r="6"/></g><g class="mark"><title>How do I reset my password? | I forgot my login details.: 0.541</title><circle class="s3 ring" cx="528.8" cy="183" r="6"/></g><g class="mark"><title>The weather is lovely today. | It is sunny and warm outside.: 0.705</title><circle class="s3 ring" cx="597.1" cy="183" r="6"/></g><g class="mark"><title>A man is playing a guitar. | The stock market fell sharply.: -0.064</title><circle class="s2 ring" cx="276.7" cy="197" r="6"/></g><g class="mark"><title>How do I reset my password? | Penguins live in Antarctica.: -0.035</title><circle class="s2 ring" cx="288.8" cy="197" r="6"/></g><g class="mark"><title>The weather is lovely today. | He parked the truck in the garage.: 0.013</title><circle class="s2 ring" cx="308.8" cy="197" r="6"/></g><circle class="s3" cx="230" cy="258" r="6"/><text class="t-tick" x="242.0" y="262.0" text-anchor="start">related pair</text><circle class="s2" cx="350" cy="258" r="6"/><text class="t-tick" x="362.0" y="262.0" text-anchor="start">unrelated pair</text><text class="t-muted" x="480.0" y="262.0" text-anchor="start">cosine similarity (1 = same direction)</text></svg><figcaption>The same numbers as a picture. With raw BERT's [CLS] vector, every pair looks similar (0.776 to 0.951), and an unrelated pair (0.873) scores higher than a related one (0.851). The model fine-tuned for similarity puts all unrelated pairs near 0 and all related pairs above 0.5.</figcaption></figure>

What the numbers say:

- **Raw [CLS] says everything is similar.** Even "the weather is lovely" and "he parked the truck in the garage" get 0.873, higher than the related guitar pair (0.851). You cannot pick a threshold that separates the two groups. The footnote is right.
- **Averaging BERT's outputs is better, but the gap is narrow**: related pairs average 0.758 and unrelated 0.566. The lowest related pair has 0.672, and the highest unrelated pair 0.598.
- **A model fine-tuned for similarity separates them clearly**: unrelated pairs score between -0.064 and 0.013, related pairs between 0.541 and 0.705.

This is only six pairs, so treat it as an illustration, not a benchmark. Sentence-BERT's paper measures the same effect on standard similarity datasets.

**ModernBERT** (Warner et al., December 2024) shows the idea is still alive. It calls encoder-only models like BERT "the workhorse of numerous production pipelines", and brings modern training to them: "Trained on 2 trillion tokens with a native 8192 sequence length". Compare that with BERT's 512 tokens.

> [!PAPER] Warner et al. (2024), ModernBERT · Abstract
> [![The ModernBERT abstract: encoder-only transformer models such as BERT are the workhorse of numerous production pipelines; ModernBERT is trained on 2 trillion tokens with a native 8192 sequence length](/img/papers/bert/p6-modernbert.png)](/img/papers/bert/p6-modernbert.png)
>
> **What it says:** encoders like BERT are "the workhorse of numerous production pipelines". ModernBERT is "Trained on 2 trillion tokens with a native 8192 sequence length".
>
> **What it means:**
>
> ModernBERT is a 2024 encoder from Answer.AI, LightOn and others. Six years after BERT, the same design is still in production use, now with modern training.
>
> The context length is the clearest change: 8,192 tokens against BERT's 512, which is 16 times more. [The limit of 512](bert-what-it-cannot-do.md#limit-1-at-most-512-tokens) shows why that matters.

<figure class="fig"><svg viewBox="0 0 760 432" role="img" aria-label="Each weakness of BERT on the left, and the follow-up model that attacks it on the right: ModernBERT for length, XLNet and ELECTRA for the mask, ELECTRA for the 15% signal, Sentence-BERT for sentence vectors, ALBERT and DistilBERT for size, RoBERTa and SpanBERT for the training recipe."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Which follow-up attacks which weakness</text><rect class="box-mask" x="20.0" y="40.0" width="250.0" height="34.0" rx="8"/><text class="t-note" x="32.0" y="61.0" text-anchor="start">512-token wall (Limit 1)</text><rect class="box-1" x="330.0" y="44.0" width="410.0" height="22.0" rx="6"/><text class="t-tick" x="342.0" y="59.0" text-anchor="start">ModernBERT: 8192 tokens</text><line class="edge" x1="272.0" y1="57.0" x2="326.0" y2="57.0" marker-end="url(#ah)"/><rect class="box-mask" x="20.0" y="84.0" width="250.0" height="60.0" rx="8"/><text class="t-note" x="32.0" y="118.0" text-anchor="start">[MASK] mismatch (Limit 2)</text><rect class="box-1" x="330.0" y="88.0" width="410.0" height="22.0" rx="6"/><text class="t-tick" x="342.0" y="103.0" text-anchor="start">XLNet: no [MASK], permuted order</text><rect class="box-1" x="330.0" y="114.0" width="410.0" height="22.0" rx="6"/><text class="t-tick" x="342.0" y="129.0" text-anchor="start">ELECTRA: real tokens in, real/replaced out</text><line class="edge" x1="272.0" y1="114.0" x2="326.0" y2="114.0" marker-end="url(#ah)"/><rect class="box-mask" x="20.0" y="154.0" width="250.0" height="34.0" rx="8"/><text class="t-note" x="32.0" y="175.0" text-anchor="start">only 15% teach (Limit 3)</text><rect class="box-1" x="330.0" y="158.0" width="410.0" height="22.0" rx="6"/><text class="t-tick" x="342.0" y="173.0" text-anchor="start">ELECTRA: a loss at every token</text><line class="edge" x1="272.0" y1="171.0" x2="326.0" y2="171.0" marker-end="url(#ah)"/><rect class="box-mask" x="20.0" y="198.0" width="250.0" height="34.0" rx="8"/><text class="t-note" x="32.0" y="219.0" text-anchor="start">blanks independent (Limit 4)</text><rect class="box-1" x="330.0" y="202.0" width="410.0" height="22.0" rx="6"/><text class="t-tick" x="342.0" y="217.0" text-anchor="start">XLNet: one at a time, later guesses see earlier</text><line class="edge" x1="272.0" y1="215.0" x2="326.0" y2="215.0" marker-end="url(#ah)"/><rect class="box-mask" x="20.0" y="242.0" width="250.0" height="34.0" rx="8"/><text class="t-note" x="32.0" y="263.0" text-anchor="start">no sentence vector (Limit 5)</text><rect class="box-1" x="330.0" y="246.0" width="410.0" height="22.0" rx="6"/><text class="t-tick" x="342.0" y="261.0" text-anchor="start">Sentence-BERT: fine-tuned for cosine</text><line class="edge" x1="272.0" y1="259.0" x2="326.0" y2="259.0" marker-end="url(#ah)"/><rect class="box-mask" x="20.0" y="286.0" width="250.0" height="60.0" rx="8"/><text class="t-note" x="32.0" y="320.0" text-anchor="start">too big, too slow (Limit 7)</text><rect class="box-1" x="330.0" y="290.0" width="410.0" height="22.0" rx="6"/><text class="t-tick" x="342.0" y="305.0" text-anchor="start">ALBERT: shared layers</text><rect class="box-1" x="330.0" y="316.0" width="410.0" height="22.0" rx="6"/><text class="t-tick" x="342.0" y="331.0" text-anchor="start">DistilBERT: 6 layers, distilled</text><line class="edge" x1="272.0" y1="316.0" x2="326.0" y2="316.0" marker-end="url(#ah)"/><rect class="box-mask" x="20.0" y="356.0" width="250.0" height="60.0" rx="8"/><text class="t-note" x="32.0" y="390.0" text-anchor="start">undertrained recipe</text><rect class="box-1" x="330.0" y="360.0" width="410.0" height="22.0" rx="6"/><text class="t-tick" x="342.0" y="375.0" text-anchor="start">RoBERTa: more data, no NSP, dynamic masks</text><rect class="box-1" x="330.0" y="386.0" width="410.0" height="22.0" rx="6"/><text class="t-tick" x="342.0" y="401.0" text-anchor="start">SpanBERT: mask whole spans</text><line class="edge" x1="272.0" y1="386.0" x2="326.0" y2="386.0" marker-end="url(#ah)"/></svg><figcaption>Which follow-up attacks which weakness. 512-token wall: ModernBERT (8,192 tokens). [MASK] mismatch: XLNet, ELECTRA. Only 15% of tokens teach: ELECTRA. Blanks filled independently: XLNet. No sentence vector: Sentence-BERT. Too big or slow: ALBERT, DistilBERT. Undertrained recipe: RoBERTa, SpanBERT.</figcaption></figure>

## How BERT-style models are used today

Large chatbots get the headlines, but small encoders like BERT do a lot of quiet work. They are fast and cheap to run on every piece of text. ModernBERT's authors call them "the workhorse of numerous production pipelines". Typical jobs:

- **Classification**: spam or not, which team should handle this support ticket, is this review positive. This is the [GLUE recipe](part-4-fine-tuning-and-results.md): `[CLS]` vector, one layer, fine-tune.
- **Finding names and things (NER)**: people, places, products, drug names in text. Each token gets its own label.
- **Search and retrieval**: sentence-embedding models in the Sentence-BERT line turn every document into a vector once, then compare vectors at search time. This is how many "chat with your documents" systems find the right passages.
- **Reranking**: a **cross-encoder** reads the question and one candidate passage together, exactly like BERT's sentence pairs, and scores how well they match. Sentence-BERT describes BERT itself as a cross-encoder: "Two sentences are passed to the transformer network". It is accurate but slow, so it is used to re-order a short list found by the faster vector search.

> [!DEFINITION] Cross-encoder and bi-encoder
> A **cross-encoder** reads two texts together in one input (like BERT's sentence A and sentence B) and outputs one score. A **bi-encoder** turns each text into its own vector separately, so vectors can be computed ahead of time and compared quickly. Sentence-BERT made BERT into a good bi-encoder.

Here is the NER use case with a real public checkpoint, `dslim/bert-base-NER`. By its model card, it is `bert-base-cased`, fine-tuned on the CoNLL-2003 dataset. That is the NER task of the paper's Section 5.3. It has four types: person (PER), location (LOC), organisation (ORG) and miscellaneous (MISC).

```python
from transformers import pipeline
ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
ner("Ada Lovelace was born in London and worked with Charles Babbage on the Analytical Engine.")
```

```text
4. Named entities with dslim/bert-base-NER (BERT-base-cased fine-tuned on CoNLL-2003)
   Ada Lovelace was born in London and worked with Charles Babbage on the Analytical Engine.
     Ada Lovelace           PER   0.999
     London                 LOC   0.999
     Charles Babbage        PER   0.932
     Analy                  ORG   0.723
     Engine                 ORG   0.781
   token by token, for "Analytical Engine":
     Ana                    B-ORG  0.901
     ##ly                   I-ORG  0.544
     Engine                 I-ORG  0.781
```

The people and the place are found with high confidence. "Analytical Engine" shows a weak point. It is a machine and not really an organisation. WordPiece split "Analytical" into `Ana`, `##ly` and `##tical`, and the last piece got no entity label. So the result is broken into "Analy" and "Engine".

The model card warns about this: the model "occassionally tags subword tokens as entities". Section 5.3 of the paper avoids the problem: it labels only the **first** sub-token of [each word](bert-frozen-features.md).

> [!TIP] Try it yourself
> Your shop has 2,000 product texts, and 500 questions come in. How many runs of BERT does a cross-encoder need to score every question with every text? How many does a bi-encoder need?

<details><summary>The answer</summary>

The cross-encoder needs $$2{,}000 \times 500 = 1{,}000{,}000$$ runs. The bi-encoder needs one run for each text and each question, so $$2{,}500$$. The comparisons of vectors come on top, but they are cheap.

</details>

> [!TAKEAWAYS] Key takeaways
> - **XLNet** predicts words in many random orders, so it needs no `[MASK]`.
> - **ELECTRA** checks every token: real or replaced? So all tokens teach, not only 15%.
> - **DeBERTa** keeps two vectors for each token: one for the content, one for the place.
> - The raw `[CLS]` vector is no sentence vector: an unrelated pair got 0.873, more than a related pair with 0.851.
> - A **cross-encoder** reads two texts together; it is more accurate, but slow. A **bi-encoder** gives each text its own vector and is fast. Search often uses both.

## Check yourself

<details><summary>Why does ELECTRA learn from more positions than BERT?</summary>

It must judge every token of the text. BERT gets a loss only at the chosen 15%.

</details>

<details><summary>Where do the 50 million runs come from?</summary>

10,000 sentences make $$10{,}000 \times 9{,}999 / 2$$ pairs, which is about 50 million.

</details>

<details><summary>Why did the name finder break the word "Analytical"?</summary>

WordPiece cut it into three pieces, and each piece got its own tag. The paper avoids this: only the first piece of a word gets a tag.

</details>

The repairs show where BERT is weak. Next, we [measure its limits one by one](bert-what-it-cannot-do.md).

The similarities and the names come from [`bert_part6.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part6.py).

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [XLNet](https://arxiv.org/abs/1906.08237) · [ELECTRA](https://arxiv.org/abs/2003.10555) · [DeBERTa](https://arxiv.org/abs/2006.03654) · [Sentence-BERT](https://arxiv.org/abs/1908.10084) · [ModernBERT](https://arxiv.org/abs/2412.13663) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

