---
title: "Next Sentence Prediction"
description: "The second training task of BERT: is B the real next sentence after A? The loss by hand, the released head on real pairs, 1,000 pairs from Wikipedia, and why raw C is not a sentence vector."
part: 3.3
covers: "§3.1, Task 2, Appendix A.1, footnotes 5 and 6"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

"The man went to the store." What comes next: "He bought a gallon of milk", or "Penguins are flightless birds"? You need no grammar for this. You need to see that two sentences belong together.

Many jobs are of this kind: does this passage answer that question, does this claim follow from that text? Filling in blanks does not train it. So BERT got a second game. How does it work, how good is BERT at it, and what does it leave in the vector of `[CLS]`?

## Task 2: next sentence prediction {§3.1}

> [!PAPER] · §3.1, Task #2
> [![Task 2, Next Sentence Prediction: question answering and natural language inference are based on understanding the relationship between two sentences, which is not directly captured by language modeling. When choosing sentences A and B, 50 percent of the time B is the actual next sentence that follows A, labeled IsNext, and 50 percent of the time it is a random sentence from the corpus, labeled NotNext. C is used for next sentence prediction](/img/papers/bert/p3-nsp.png)](/img/papers/bert/p3-nsp.png)
>
> **What it says:** many tasks, like question answering and natural language inference, depend on "the relationship between two sentences", which language modelling does not teach. So BERT also learns a yes/no task: "50% of the time B is the actual next sentence that follows A (labeled as IsNext), and 50% of the time it is a random sentence from the corpus (labeled as NotNext)". The vector $$C$$ makes the decision.
>
> **What it means:**
>
> Fill-in-the-blank teaches the words inside one text. It does not teach how two texts relate: does this passage answer that question? So the authors add a second game: is B really the sentence after A?
>
> The game has two side effects. It gives the `[CLS]` position a job during pre-training, because its vector $$C$$ makes the decision. And it practises the "two pieces of text" format that many tasks use.

> [!DEFINITION] Binary classification
> Picking one of two answers. The paper calls NSP "binarized": IsNext or NotNext.

> [!DEFINITION] The vector C
> The final output vector of the `[CLS]` token, the first token of every input. BERT uses it as a summary of the whole input for classification.

<figure class="fig"><svg viewBox="0 0 760 310" role="img" aria-label="How next sentence prediction examples are made. Sentence A comes from a document; half of the time B is the real next sentence (IsNext), half of the time a sentence from a random document (NotNext). The final vector C of the [CLS] token makes the two-way decision."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Building one next-sentence example</text><rect class="box" x="20.0" y="44.0" width="200.0" height="120.0" rx="10"/><text class="t-tick" x="120.0" y="64.0" text-anchor="middle">document 1</text><rect class="box-1" x="34.0" y="76.0" width="172.0" height="26.0" rx="5"/><text class="t-tick" x="120.0" y="94.0" text-anchor="middle">sentence A</text><rect class="box-3" x="34.0" y="108.0" width="172.0" height="26.0" rx="5"/><text class="t-tick" x="120.0" y="126.0" text-anchor="middle">the real next sentence</text><rect class="box" x="20.0" y="186.0" width="200.0" height="70.0" rx="10"/><text class="t-tick" x="120.0" y="206.0" text-anchor="middle">document 2 (random)</text><rect class="box-2" x="34.0" y="218.0" width="172.0" height="26.0" rx="5"/><text class="t-tick" x="120.0" y="236.0" text-anchor="middle">some other sentence</text><line class="edge-3" x1="208.0" y1="121.0" x2="236.0" y2="146.0"/><text class="t-val" x="226.0" y="112.0" text-anchor="middle">50%</text><line class="edge-2" x1="208.0" y1="231.0" x2="236.0" y2="166.0"/><text class="t-val" x="226.0" y="226.0" text-anchor="middle">50%</text><rect class="box-on" x="236.0" y="140.0" width="56.0" height="32.0" rx="6"/><text class="t-tick" x="264.0" y="160.0" text-anchor="middle">pick B</text><line class="edge" x1="294.0" y1="140.0" x2="304.0" y2="134.0" marker-end="url(#ah)"/><rect class="box-4" x="306.0" y="116.0" width="56.0" height="30.0" rx="6"/><text class="t-tick" x="334.0" y="135.5" text-anchor="middle">[CLS]</text><rect class="box-1" x="368.0" y="116.0" width="56.0" height="30.0" rx="6"/><text class="t-tick" x="396.0" y="135.5" text-anchor="middle">A</text><rect class="box-4" x="430.0" y="116.0" width="56.0" height="30.0" rx="6"/><text class="t-tick" x="458.0" y="135.5" text-anchor="middle">[SEP]</text><rect class="box" x="492.0" y="116.0" width="56.0" height="30.0" rx="6"/><text class="t-tick" x="520.0" y="135.5" text-anchor="middle">B</text><rect class="box-4" x="554.0" y="116.0" width="56.0" height="30.0" rx="6"/><text class="t-tick" x="582.0" y="135.5" text-anchor="middle">[SEP]</text><rect class="box-1" x="306.0" y="186.0" width="302.0" height="40.0" rx="10"/><text class="t-note" x="457.0" y="211.0" text-anchor="middle">BERT</text><line class="edge" x1="334.0" y1="148.0" x2="334.0" y2="184.0" marker-end="url(#ah)"/><line class="edge" x1="396.0" y1="148.0" x2="396.0" y2="184.0" marker-end="url(#ah)"/><line class="edge" x1="458.0" y1="148.0" x2="458.0" y2="184.0" marker-end="url(#ah)"/><line class="edge" x1="520.0" y1="148.0" x2="520.0" y2="184.0" marker-end="url(#ah)"/><line class="edge" x1="582.0" y1="148.0" x2="582.0" y2="184.0" marker-end="url(#ah)"/><line class="edge" x1="334.0" y1="228.0" x2="334.0" y2="262.0" marker-end="url(#ah)"/><rect class="box-on" x="312.0" y="264.0" width="44.0" height="26.0" rx="6"/><text class="t-math" x="334.0" y="282.0" text-anchor="middle">C</text><line class="edge" x1="358.0" y1="277.0" x2="420.0" y2="277.0" marker-end="url(#ah)"/><rect class="box" x="424.0" y="262.0" width="300.0" height="30.0" rx="8"/><text class="t-tick" x="574.0" y="282.0" text-anchor="middle">IsNext or NotNext? (2 classes)</text></svg><figcaption>How one next-sentence example is made. Sentence A comes from a document. Half of the time B is the real next sentence (IsNext); half of the time it is a sentence from a random document (NotNext). The vector C of the [CLS] token makes the two-way decision.</figcaption></figure>

Here is where NSP lives in the paper's Figure 1: the left-most output, $$C$$, feeds the box marked NSP.

> [!PAPER] · §3, Figure 1
> [![Figure 1 of the BERT paper: in pre-training, the output C of the [CLS] token feeds the NSP head and the output vectors at masked positions feed the Mask LM heads; the caption says the same architectures are used in both pre-training and fine-tuning](/img/papers/bert/p3-figure1.png)](/img/papers/bert/p3-figure1.png)
>
> **What it says:** on the left (pre-training), two kinds of red arrow leave BERT: "NSP" from $$C$$, and "Mask LM" from the output vectors of the masked positions. "The same architectures are used in both pre-training and fine-tuning."
>
> **What it means:**
>
> Think of one camera with two small lenses that clip on top. The camera does almost all the work, and each lens only shapes the result for one job.
>
> Both tasks share one encoder and one forward pass. Only the tiny heads on top differ, and their output layers are replaced at fine-tuning time. (The released code keeps the small pooler on top of $$C$$.) What the encoder learned for them stays.

The NSP loss is cross-entropy over two classes:

$$
\mathcal{L}_{\text{NSP}} = -\log P(y \mid C), \qquad P(\cdot \mid C) = \operatorname{softmax}(W_{\text{NSP}}\, C)
$$

where:

- $$y$$ is the true label, IsNext or NotNext;
- $$C$$ is the final vector of `[CLS]`, with 768 numbers in BERT-base;
- $$W_{\text{NSP}}$$ is a small learned matrix with 2 rows (one score per class) and 768 columns.

Appendix A.1 shows two examples:

> [!PAPER] · Appendix A.1
> [![Two next sentence prediction examples. Input: CLS the man went to MASK store SEP he bought a gallon MASK milk SEP, Label IsNext. Input: CLS the man MASK to the store SEP penguin MASK are flight less birds SEP, Label NotNext](/img/papers/bert/p3-a1-nsp.png)](/img/papers/bert/p3-a1-nsp.png)
>
> **What it says:** "the man went to [MASK] store" followed by "he bought a gallon [MASK] milk" is IsNext. "the man [MASK] to the store" followed by "penguin [MASK] are flight ##less birds" is NotNext.
>
> **What it means:**
>
> The first pair tells a small story: a man goes to the store and buys milk. The second pair jumps from a man at the store to penguins. A reader sees at once which pair belongs together.
>
> Notice that both tasks run on the same input at the same time: the sentences are already masked. `##less` is a [WordPiece fragment](bert-how-text-becomes-tokens.md): "flightless" was split into "flight" and "##less".

### The real NSP head

The released `bert-base-uncased` still contains its trained NSP layer, so we can ask it. Here are the paper's two examples and four pairs of our own:

```text
1. the pre-trained NSP head on single pairs: probability of IsNext
    0.9999  [paper A.1, labelled IsNext]  A: the man went to [MASK] store  |  B: he bought a gallon [MASK] milk
    0.0011  [paper A.1, labelled NotNext]  A: the man [MASK] to the store  |  B: penguin [MASK] are flight ##less birds
    1.0000  [ours, true next]  A: she opened the fridge.  |  B: there was nothing left but an old lemon.
   3.5e-06  [ours, random]  A: she opened the fridge.  |  B: the treaty was signed in 1648 by both parties.
    1.0000  [ours, true next]  A: the match was delayed by rain.  |  B: play finally started two hours late.
   1.1e-05  [ours, random]  A: the match was delayed by rain.  |  B: photosynthesis turns light into chemical energy.
```

All six are right, and very confident. The paper reports how good the final model is in a footnote:

> [!PAPER] · §3.1, footnotes 5 and 6
> [![Footnote 5: the final model achieves 97 to 98 percent accuracy on NSP. Footnote 6: the vector C is not a meaningful sentence representation without fine-tuning, since it was trained with NSP](/img/papers/bert/p3-footnotes.png)](/img/papers/bert/p3-footnotes.png)
>
> **What it says:** footnote 5: "The final model achieves 97%-98% accuracy on NSP." Footnote 6: "The vector C is not a meaningful sentence representation without fine-tuning, since it was trained with NSP."
>
> **What it means:**
>
> Footnote 5 says the task is easy for the model: 97% to 98% right. An easy game may teach less than it seems. [The ablation studies](part-5-ablations.md) test how much NSP really helps.
>
> Footnote 6 is a warning that many people later ignored: do not use raw $$C$$ as a sentence embedding. $$C$$ was trained to answer one yes/no question, not to describe meaning. We test both footnotes on the real model.

**The NSP head, worked by hand.** In the released model, $$C$$ first passes through the **pooler**, a small dense layer on top of `[CLS]`, then a two-way linear classifier:

$$
c = \tanh(C\, W_p + b_p), \qquad s = c\, W^\top + b, \qquad P(\text{IsNext}) = \frac{e^{s_0}}{e^{s_0} + e^{s_1}}
$$

Here $$W_p$$ is $$768 \times 768$$ and $$W$$ is $$2 \times 768$$. Row 0 of $$W$$ is IsNext and row 1 is NotNext. $$s = (s_0, s_1)$$ are the two scores, and $$\tanh$$ squeezes every number into the range -1 to 1. The loss is $$-\log$$ of the right class's probability. On the paper's two Appendix A.1 examples:

```text
A: the man went to [MASK] store | B: he bought a gallon [MASK] milk | label IsNext
  scores W C + b = [5.111, -4.188]   (library: [5.111, -4.188])
  softmax: P(IsNext) = 0.999908, P(NotNext) = 0.000092; loss -log P(IsNext) = 0.000092
A: the man [MASK] to the store | B: penguin [MASK] are flightless birds | label NotNext
  scores W C + b = [-2.080, 4.691]   (library: [-2.080, 4.691])
  softmax: P(IsNext) = 0.001145, P(NotNext) = 0.998855; loss -log P(NotNext) = 0.001146
```

For the first pair, the gap between the two scores is $$5.111 - (-4.188) = 9.299$$, so

$$
P(\text{IsNext}) = \frac{1}{1 + e^{-9.299}} = \frac{1}{1 + 0.000092} = 0.999908
$$

(A two-way softmax only depends on the difference of the two scores, which is why it can be written with a single exponential.)

<figure class="fig"><svg viewBox="0 0 760 296" role="img" aria-label="The next-sentence head on the paper's two examples. The 768 numbers of C (after the pooler layer) are multiplied by W, which has 2 rows, and a bias is added: two scores. Softmax gives P(IsNext) 0.99991 for the first example and P(NotNext) 0.99885 for the second."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Next sentence prediction reads one vector, C, and makes 2 scores</text><rect class="box-ghost" x="27.0" y="53.0" width="18.0" height="172.0" rx="4"/><g class="mark"><rect class="s1" x="30.0" y="56.0" width="12" height="12" rx="2" style="fill-opacity:0.91"/></g><g class="mark"><rect class="s1" x="30.0" y="70.0" width="12" height="12" rx="2" style="fill-opacity:0.62"/></g><g class="mark"><rect class="s1" x="30.0" y="84.0" width="12" height="12" rx="2" style="fill-opacity:0.82"/></g><g class="mark"><rect class="s1" x="30.0" y="98.0" width="12" height="12" rx="2" style="fill-opacity:0.83"/></g><g class="mark"><rect class="s1" x="30.0" y="112.0" width="12" height="12" rx="2" style="fill-opacity:0.70"/></g><g class="mark"><rect class="s1" x="30.0" y="126.0" width="12" height="12" rx="2" style="fill-opacity:0.39"/></g><g class="mark"><rect class="s1" x="30.0" y="140.0" width="12" height="12" rx="2" style="fill-opacity:0.94"/></g><g class="mark"><rect class="s1" x="30.0" y="154.0" width="12" height="12" rx="2" style="fill-opacity:0.56"/></g><g class="mark"><rect class="s1" x="30.0" y="168.0" width="12" height="12" rx="2" style="fill-opacity:0.72"/></g><g class="mark"><rect class="s1" x="30.0" y="182.0" width="12" height="12" rx="2" style="fill-opacity:0.95"/></g><g class="mark"><rect class="s1" x="30.0" y="196.0" width="12" height="12" rx="2" style="fill-opacity:0.51"/></g><g class="mark"><rect class="s1" x="30.0" y="210.0" width="12" height="12" rx="2" style="fill-opacity:0.89"/></g><text class="t-math" x="36.0" y="44.0" text-anchor="middle">C</text><text class="t-tick" x="36.0" y="240.0" text-anchor="middle">768</text><line class="edge" x1="52.0" y1="138.0" x2="80.0" y2="138.0" marker-end="url(#ah)"/><rect class="box-ghost" x="92.0" y="122.0" width="174.0" height="31.0" rx="5"/><rect class="s3" x="96.0" y="126.0" width="10" height="10" rx="2" style="fill-opacity:0.42"/><rect class="s3" x="109.0" y="126.0" width="10" height="10" rx="2" style="fill-opacity:0.62"/><rect class="s3" x="122.0" y="126.0" width="10" height="10" rx="2" style="fill-opacity:0.49"/><rect class="s3" x="135.0" y="126.0" width="10" height="10" rx="2" style="fill-opacity:0.69"/><rect class="s3" x="148.0" y="126.0" width="10" height="10" rx="2" style="fill-opacity:0.55"/><rect class="s3" x="161.0" y="126.0" width="10" height="10" rx="2" style="fill-opacity:0.42"/><rect class="s3" x="174.0" y="126.0" width="10" height="10" rx="2" style="fill-opacity:0.62"/><rect class="s3" x="187.0" y="126.0" width="10" height="10" rx="2" style="fill-opacity:0.49"/><rect class="s3" x="200.0" y="126.0" width="10" height="10" rx="2" style="fill-opacity:0.69"/><rect class="s3" x="213.0" y="126.0" width="10" height="10" rx="2" style="fill-opacity:0.55"/><rect class="s3" x="226.0" y="126.0" width="10" height="10" rx="2" style="fill-opacity:0.42"/><rect class="s3" x="239.0" y="126.0" width="10" height="10" rx="2" style="fill-opacity:0.62"/><rect class="s3" x="252.0" y="126.0" width="10" height="10" rx="2" style="fill-opacity:0.49"/><rect class="s3" x="96.0" y="139.0" width="10" height="10" rx="2" style="fill-opacity:0.55"/><rect class="s3" x="109.0" y="139.0" width="10" height="10" rx="2" style="fill-opacity:0.42"/><rect class="s3" x="122.0" y="139.0" width="10" height="10" rx="2" style="fill-opacity:0.62"/><rect class="s3" x="135.0" y="139.0" width="10" height="10" rx="2" style="fill-opacity:0.49"/><rect class="s3" x="148.0" y="139.0" width="10" height="10" rx="2" style="fill-opacity:0.69"/><rect class="s3" x="161.0" y="139.0" width="10" height="10" rx="2" style="fill-opacity:0.55"/><rect class="s3" x="174.0" y="139.0" width="10" height="10" rx="2" style="fill-opacity:0.42"/><rect class="s3" x="187.0" y="139.0" width="10" height="10" rx="2" style="fill-opacity:0.62"/><rect class="s3" x="200.0" y="139.0" width="10" height="10" rx="2" style="fill-opacity:0.49"/><rect class="s3" x="213.0" y="139.0" width="10" height="10" rx="2" style="fill-opacity:0.69"/><rect class="s3" x="226.0" y="139.0" width="10" height="10" rx="2" style="fill-opacity:0.55"/><rect class="s3" x="239.0" y="139.0" width="10" height="10" rx="2" style="fill-opacity:0.42"/><rect class="s3" x="252.0" y="139.0" width="10" height="10" rx="2" style="fill-opacity:0.62"/><text class="t-math" x="179.0" y="114.0" text-anchor="middle">W</text><text class="t-tick" x="179.0" y="169.0" text-anchor="middle">2 × 768</text><text class="t-muted" x="179.0" y="196.0" text-anchor="middle">C first goes through the</text><text class="t-muted" x="179.0" y="212.0" text-anchor="middle">pooler: 768 × 768, tanh</text><text class="t-math" x="284.0" y="144.0" text-anchor="middle">+ b</text><line class="edge" x1="302.0" y1="138.0" x2="326.0" y2="138.0" marker-end="url(#ah)"/><text class="t-tick t-strong" x="334.0" y="58.0" text-anchor="start">two scores</text><text class="t-tick t-strong" x="504.0" y="58.0" text-anchor="start">softmax</text><text class="t-muted" x="334.0" y="82.0" text-anchor="start">A.1 example 1, label IsNext</text><text class="t-tick" x="334.0" y="102.0" text-anchor="start">IsNext  +5.111</text><g class="mark"><title>P(IsNext) = 0.999908</title><rect class="s3" x="504" y="92" width="150.0" height="14" rx="3"/></g><text class="t-val" x="660.0" y="103.0" text-anchor="start">0.99991</text><text class="t-tick" x="334.0" y="124.0" text-anchor="start">NotNext  -4.188</text><g class="mark"><title>P(NotNext) = 0.000092</title><rect class="s2" x="504" y="114" width="2.0" height="14" rx="3"/></g><text class="t-val" x="512.0" y="125.0" text-anchor="start">0.00009</text><text class="t-muted" x="334.0" y="164.0" text-anchor="start">A.1 example 2 (penguins), label NotNext</text><text class="t-tick" x="334.0" y="184.0" text-anchor="start">IsNext  -2.080</text><g class="mark"><title>P(IsNext) = 0.001145</title><rect class="s3" x="504" y="174" width="2.0" height="14" rx="3"/></g><text class="t-val" x="512.0" y="185.0" text-anchor="start">0.00115</text><text class="t-tick" x="334.0" y="206.0" text-anchor="start">NotNext  +4.691</text><g class="mark"><title>P(NotNext) = 0.998855</title><rect class="s2" x="504" y="196" width="149.8" height="14" rx="3"/></g><text class="t-val" x="659.8" y="207.0" text-anchor="start">0.99885</text><text class="t-muted" x="20.0" y="280.0" text-anchor="start">Both examples: the scores come out exactly as the library computes them; the loss is −log of the right class (0.00009 and 0.0011).</text></svg><figcaption>Next sentence prediction reads one vector, C, and makes two scores. C goes through the pooler, then W (2 × 768) and a bias. Softmax over the two scores gives IsNext 0.99991 for the first A.1 example and NotNext 0.99885 for the second, exactly as the library computes them.</figcaption></figure>

**Checking footnote 5.** We built 1,000 pairs from real Wikipedia text. In 500 of them, B is the true next sentence. In the other 500, B is a random sentence from a different article. Each side has one sentence, and nothing is masked.

```text
2. NSP accuracy on 1000 real sentence pairs from 61 WikiText-103 test articles (one sentence each side, no masks)
   IsNext pairs:  486 of 500 right (97.2%)
   NotNext pairs: 478 of 500 right (95.6%)
   overall:       96.4%
```

96.4% is close to the paper's 97% to 98%, but the two numbers are not the same test. The paper does not say which data its figure comes from. Its "sentences" are also long spans of text, while ours are single sentences. So the two numbers are only roughly alike. Note also that a random sentence from another article is usually about a different topic, which makes NotNext easy to spot. [ALBERT](part-6-impact-and-summary.md) later changed exactly this.

**Checking footnote 6.** If $$C$$ were a good summary of a sentence's meaning, similar sentences would get similar vectors. We compared the raw $$C$$ vectors with **cosine similarity**:

> [!DEFINITION] Cosine similarity
> A number between -1 and 1 that says how much two vectors point the same way. 1 means the same direction. It is the standard way to compare sentence embeddings.

```text
3. cosine similarity of the raw final [CLS] vectors (no fine-tuning)
   0.923  related    A man is playing a guitar on stage.  |  A musician performs a song for the crowd.
   0.909  related    The stock market fell sharply today.  |  Share prices dropped a lot this afternoon.
   0.766  unrelated  A man is playing a guitar on stage.  |  The stock market fell sharply today.
   0.807  unrelated  Penguins cannot fly.  |  The invoice is due next Monday.
   0.977  opposite   I loved this movie.  |  I hated this movie.
```

<figure class="fig"><svg viewBox="0 0 760 240" role="img" aria-label="Footnote 6, measured. Without fine-tuning, the [CLS] vectors of any two sentences point in nearly the same direction. "I loved this movie" and "I hated this movie" score the highest similarity of all."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Cosine similarity of raw [CLS] vectors (1 = same direction)</text><text class="t-tick" x="312.0" y="69.0" text-anchor="end">related: guitar on stage / musician</text><g class="mark"><title>related: guitar on stage / musician: 0.923</title><rect class="s2" x="320.0" y="51.0" width="304.7" height="26.0" rx="3"/></g><text class="t-val" x="630.7" y="69.0" text-anchor="start">0.923</text><text class="t-tick" x="312.0" y="103.0" text-anchor="end">related: stocks fell / prices dropped</text><g class="mark"><title>related: stocks fell / prices dropped: 0.909</title><rect class="s2" x="320.0" y="85.0" width="300.1" height="26.0" rx="3"/></g><text class="t-val" x="626.1" y="103.0" text-anchor="start">0.909</text><text class="t-tick" x="312.0" y="137.0" text-anchor="end">unrelated: guitar / stock market</text><g class="mark"><title>unrelated: guitar / stock market: 0.766</title><rect class="s2" x="320.0" y="119.0" width="252.7" height="26.0" rx="3"/></g><text class="t-val" x="578.7" y="137.0" text-anchor="start">0.766</text><text class="t-tick" x="312.0" y="171.0" text-anchor="end">unrelated: penguins / invoice</text><g class="mark"><title>unrelated: penguins / invoice: 0.807</title><rect class="s2" x="320.0" y="153.0" width="266.2" height="26.0" rx="3"/></g><text class="t-val" x="592.2" y="171.0" text-anchor="start">0.807</text><text class="t-tick" x="312.0" y="205.0" text-anchor="end">opposite: loved it / hated it</text><g class="mark"><title>opposite: loved it / hated it: 0.977</title><rect class="s2" x="320.0" y="187.0" width="322.4" height="26.0" rx="3"/></g><text class="t-val" x="648.4" y="205.0" text-anchor="start">0.977</text></svg><figcaption>Footnote 6, tested on five pairs. All raw [CLS] vectors are fairly similar, even for unrelated sentences. "I loved this movie" and "I hated this movie" get the highest similarity of all.</figcaption></figure>

Every pair scores above 0.76, and the two sentences with **opposite** meanings score highest of all (0.977). Related pairs do score higher than unrelated ones here: above 0.90 against about 0.8. But the score cannot tell "the same meaning" from "the opposite meaning". Five pairs are an illustration, not a proof. They fit footnote 6: without fine-tuning, $$C$$ is not a meaning vector. ([Sentence-BERT](bert-todays-encoders.md) is fine-tuned specially to fix this.)

### NSP and earlier work {§3.1}

> [!PAPER] · §3.1
> [![The NSP task is closely related to representation-learning objectives used in Jernite et al. 2017 and Logeswaran and Lee 2018. However, in prior work, only sentence embeddings are transferred to down-stream tasks, where BERT transfers all parameters to initialize end-task model parameters](/img/papers/bert/p3-nsp-prior.png)](/img/papers/bert/p3-nsp-prior.png)
>
> **What it says:** the idea of learning from the order of sentences is not new (Jernite et al., 2017; Logeswaran and Lee, 2018). The difference: earlier work transferred "only sentence embeddings" to new tasks, while "BERT transfers all parameters".
>
> **What it means:**
>
> Think of two schools that teach the same skill. One sends out a single certificate for each student. The other sends out the whole student. Earlier work kept only one vector per sentence; BERT keeps the whole network.
>
> This is the fine-tuning idea again. The whole network is reused.

The two cited papers, in their own words:

> [!PAPER] Jernite, Bowman, Sontag (2017), Discourse-Based Objectives · §3
> [![The NEXT task of Jernite et al.: two adjacent sentences will generally be more coherent than two more distant ones, so given the first three sentences of a paragraph and five candidates from later in the paragraph, the model must decide which candidate immediately follows the initial three](/img/papers/bert/p3-jernite.png)](/img/papers/bert/p3-jernite.png)
>
> **What it says:** this is one of three "discourse" training tasks in that paper. Its idea: "two adjacent sentences will generally be more coherent than two more distant ones". So the model must "decide which candidate immediately follows the initial three" sentences, out of five.
>
> **What it means:**
>
> The same intuition as NSP, with harder negatives: the wrong candidates come from the same paragraph, not from a random document.
>
> That makes the test harder in a useful way. A wrong sentence from the same paragraph is on the same topic, so the model cannot win by spotting a change of topic. BERT's random sentences are easier to reject.

> [!PAPER] Logeswaran and Lee (2018), An efficient framework for learning sentence representations · Abstract
> [![The quick-thought abstract: reformulate the problem of predicting the context in which a sentence appears as a classification problem; given a sentence and its context, a classifier distinguishes context sentences from other contrastive sentences based on their vector representations](/img/papers/bert/p3-logeswaran.png)](/img/papers/bert/p3-logeswaran.png)
>
> **What it says:** this is the quick-thought paper. They "reformulate the problem of predicting the context in which a sentence appears as a classification problem": a classifier "distinguishes context sentences from other contrastive sentences".
>
> **What it means:**
>
> NSP is this classification in its simplest form. Quick-thought picks the true neighbour out of many sentences; NSP only asks yes or no about one.
>
> The difference, as the BERT paragraph says, is what gets reused afterwards: one sentence vector there, the whole network here.

> [!TIP] Try it yourself
> The two scores of a pair are $$s_0 = 1.0$$ for IsNext and $$s_1 = -1.0$$ for NotNext. What is the probability of IsNext? What is the loss if the true label is NotNext?

<details><summary>The answer</summary>

The gap is 2, so $$P(\text{IsNext}) = 1 / (1 + e^{-2}) = 1 / 1.135 = 0.881$$. NotNext gets $$0.119$$, and the loss is $$-\ln 0.119 = 2.127$$.

</details>

> [!TAKEAWAYS] Key takeaways
> - **Next sentence prediction**: in half of the pairs, B really follows A. In the other half, B is random. The vector $$C$$ decides.
> - The released model was right on **96.4%** of our 1,000 pairs. The paper says 97% to 98%, on a test that it does not describe.
> - Random sentences are easy to spot, because the topic changes.
> - Raw $$C$$ is **not** a sentence vector. "I loved this movie" and "I hated this movie" have a cosine of 0.977.

## Check yourself

<details><summary>What does this task give to the `[CLS]` token?</summary>

A job during pre-training. Without it, no loss of pre-training would use the output at `[CLS]` directly.

</details>

<details><summary>How does BERT differ from earlier work that also predicted neighbours?</summary>

Earlier work passed on one vector for each sentence. BERT passes on all of its weights.

</details>

<details><summary>Why is a wrong sentence from the same paragraph a harder test?</summary>

It has the same topic. The model must then look at order and logic, not only at the subject.

</details>

Two games are ready. Next: [on which text, for how long, and at what speed?](bert-the-training-run.md)

<details>
<summary>Run it yourself</summary>

```bash
pip install torch transformers datasets
python bert_part3_nsp.py         # the NSP head, 1,000 real pairs, raw [CLS] similarities
```

<figure><img src="/img/papers/bert/part3-nsp-run.png" alt="Terminal output of bert_part3_nsp.py: IsNext probabilities for six pairs, accuracy on 1,000 real pairs, and cosine similarities of raw CLS vectors" loading="lazy" /><figcaption>The real output of bert_part3_nsp.py.</figcaption></figure>

</details>

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [Jernite et al.](https://arxiv.org/abs/1705.00557) · [quick-thought](https://arxiv.org/abs/1803.02893) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

