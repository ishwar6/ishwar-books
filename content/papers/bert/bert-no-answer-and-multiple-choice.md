---
title: "No Answer, and Multiple Choice: SQuAD v2.0 and SWAG"
description: "How BERT says that a text holds no answer, with a threshold tuned on 11,873 questions, and how one vector picks the best of four endings. Tables 3 and 4 of the paper."
part: 4.5
covers: "§4.3, §4.4, Tables 3 and 4"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

You ask a passage about BERT: "Who won the football world cup in 2018?" A model that must always mark some words will mark nonsense. A useful model says: it is not in here.

This page reads the last two experiments of Section 4. The first teaches BERT to give no answer, without a single new weight. The second gives it four endings of a story and asks for the best one. In both, we ask: what is compared with what?

## SQuAD v2.0: when there is no answer {§4.3}

> [!PAPER] Rajpurkar, Jia, Liang (2018), Know What You Don't Know (SQuAD 2.0) · Figure 1
> [![Figure 1 of the SQuAD 2.0 paper: a paragraph about the Endangered Species Act with two unanswerable questions written by crowdworkers, each with a plausible but incorrect answer](/img/papers/bert/p4-x-squad2-fig1.png)](/img/papers/bert/p4-x-squad2-fig1.png)
>
> **What it says:** "Two unanswerable questions written by crowdworkers, along with plausible (but incorrect) answers." The questions use words from the paragraph ("1937 treaty"), but the paragraph does not answer them.
>
> **What it means:**
>
> These questions are traps. They reuse words from the paragraph, such as "1937 treaty", but the paragraph does not answer them. Each one even has a "plausible (but incorrect)" answer that a careless reader would pick.
>
> A model that just matches words will answer confidently and be wrong. To score well, a model must also learn when to say "there is no answer".

> [!PAPER] · §4.3
> [![Section 4.3: SQuAD 2.0 allows that no short answer exists in the paragraph. Questions without an answer are treated as having an answer span that starts and ends at the CLS token. For prediction, compare the score of the no-answer span s null equal to S dot C plus E dot C to the score of the best non-null span](/img/papers/bert/p4-squad2.png)](/img/papers/bert/p4-squad2.png)
> [![Section 4.3 continued: s hat i j equals the max over j at least i of S dot T i plus E dot T j. Predict a non-null answer when s hat is greater than s null plus tau, where the threshold tau is selected on the dev set to maximize F1. No TriviaQA. 2 epochs, learning rate 5e-5, batch size 48. A +5.1 F1 improvement over the previous best system](/img/papers/bert/p4-squad2b.png)](/img/papers/bert/p4-squad2b.png)
>
> **What it says:** SQuAD 2.0 adds questions whose answer is **not** in the paragraph, "making the problem more realistic". BERT's fix is "simple": an unanswerable question is trained as if its answer were the span that starts and ends at `[CLS]`. At prediction time, compare the no-answer score $$s_{\text{null}} = S \cdot C + E \cdot C$$ with the best real span score $$\hat{s}_{i,j} = \max_{j \ge i} S \cdot T_i + E \cdot T_j$$, and answer only when $$\hat{s}_{i,j} > s_{\text{null}} + \tau$$, with the threshold $$\tau$$ "selected on the dev set to maximize F1". Settings: 2 epochs, learning rate 5e-5, batch size 48, no TriviaQA. Result: "+5.1 F1" over the previous best system.
>
> **What it means:**
>
> Think of a multiple-choice test that adds one more option to every question: "none of the above". BERT puts that option at the `[CLS]` token. An unanswerable question is trained as if its answer were the span from `[CLS]` to `[CLS]`.
>
> Not a single new weight is needed. The same $$S$$ and $$E$$ learn to point at `[CLS]` when there is nothing to find. At prediction time, the best real span must beat the `[CLS]` option by more than a margin $$\tau$$.
>
> The margin works like a dial. A larger $$\tau$$ makes the model more careful, and the paper sets it on the dev set for the best F1. 

A reminder from SQuAD v1.1: $$T_i$$ is BERT's final vector for token $$i$$, and $$S$$ and $$E$$ are two learned vectors. $$S \cdot T_i$$ scores token $$i$$ as the start of the answer, and $$E \cdot T_j$$ scores token $$j$$ as its end. In training, the softmax over the positions now includes the `[CLS]` token.

The decision rule, written out:

$$
\text{answer with the best span if } \;\hat{s}_{i,j} > s_{\text{null}} + \tau, \quad \text{otherwise say "no answer"}
$$

where:

- $$s_{\text{null}} = S \cdot C + E \cdot C$$ is the score of the "span" that starts and ends at `[CLS]` ($$C$$ is the final vector of `[CLS]`);
- $$\hat{s}_{i,j}$$ is the score of the best real span inside the passage, with $$j \ge i$$;
- $$\tau$$ (the Greek letter tau) is a **threshold**: a number you choose. A larger $$\tau$$ makes the model more careful (it answers less often).

> [!DEFINITION] Threshold
> A cut-off value. The model answers only if the best span beats the no-answer option by more than $$\tau$$. The paper tries values of $$\tau$$ on the dev set and keeps the one with the best F1.

We used a public checkpoint, [`deepset/bert-base-uncased-squad2`](https://huggingface.co/deepset/bert-base-uncased-squad2), which others fine-tuned on SQuAD 2.0. The passage is the abstract of the BERT paper. We computed both scores for two questions that it answers and two that it does not:

```python
s_null = start[0] + end[0]                 # S.C + E.C: [CLS] is token 0
s_hat, i, j = best_span(start, end, passage_tokens)
answer = passage[i..j] if s_hat > s_null + tau else "no answer"
```

```text
SQuAD 2.0 Q: What does BERT stand for?
   s_null = S.C + E.C = 10.18;  best span "Bidirectional Encoder Representations from Transformers" scores 23.25;  difference +13.07
SQuAD 2.0 Q: What is the GLUE score of BERT?
   s_null = S.C + E.C = 11.64;  best span "80.5%" scores 22.88;  difference +11.24
SQuAD 2.0 Q: Who won the football world cup in 2018?
   s_null = S.C + E.C = 21.13;  best span "BERT" scores 1.22;  difference -19.92
SQuAD 2.0 Q: How many layers does BERT have?
   s_null = S.C + E.C = 13.19;  best span "all" scores 16.16;  difference +2.97
```

Now the full rule, with the two parts of each score and with $$\tau = 4.00$$:

```text
Q: What does BERT stand for?
   s_null = S.C + E.C = 5.08 + 5.10 = 10.18
   best span "Bidirectional Encoder Representations from Transformers": S.T_i + E.T_j = 11.69 + 11.56 = 23.25
   tau = +4.00: 23.25 > 14.18 ?  yes -> answer
Q: Who won the football world cup in 2018?
   s_null = S.C + E.C = 10.51 + 10.63 = 21.13
   best span "BERT": S.T_i + E.T_j = 0.33 + 0.89 = 1.22
   tau = +4.00: 1.22 > 25.13 ?  no -> no answer
Q: How many layers does BERT have?
   s_null = S.C + E.C = 6.61 + 6.58 = 13.19
   best span "all": S.T_i + E.T_j = 8.45 + 7.71 = 16.16
   tau = 0:     16.16 > 13.19 ?  yes -> answer
   tau = +4.00: 16.16 > 17.19 ?  no -> no answer
```

The last question shows what $$\tau$$ is for. The abstract does not say how many layers BERT has, and the best span ("all") is nonsense. With $$\tau = 0$$ the model would answer it; with $$\tau = 4$$ it correctly declines.

<figure class="fig"><svg viewBox="0 0 760 236" role="img" aria-label="For each question, the best span score minus the no-answer score. Positive: the model answers with a span. Negative: the no-answer option at [CLS] wins, and the model says there is no answer. Here the threshold tau is 0."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">SQuAD 2.0 model: best span score minus the no-answer score</text><line class="base-line" x1="540.0" y1="36.0" x2="540.0" y2="212.0"/><text class="t-tick" x="20.0" y="59.0" text-anchor="start">What does BERT stand for?</text><g class="mark"><title>What does BERT stand for?: +13.07</title><rect class="s3" x="540.0" y="44" width="117.6" height="22" rx="3"/></g><text class="t-val" x="663.6" y="59.0" text-anchor="start">+13.07</text><text class="t-tick" x="20.0" y="103.0" text-anchor="start">What is the GLUE score of BERT?</text><g class="mark"><title>What is the GLUE score of BERT?: +11.24</title><rect class="s3" x="540.0" y="88" width="101.2" height="22" rx="3"/></g><text class="t-val" x="647.2" y="103.0" text-anchor="start">+11.24</text><text class="t-tick" x="20.0" y="147.0" text-anchor="start">Who won the football world cup in 2018?</text><g class="mark"><title>Who won the football world cup in 2018?: -19.92</title><rect class="s2" x="360.8" y="132" width="179.2" height="22" rx="3"/></g><text class="t-val" x="354.8" y="147.0" text-anchor="end">-19.92</text><text class="t-tick" x="20.0" y="191.0" text-anchor="start">How many layers does BERT have?</text><g class="mark"><title>How many layers does BERT have?: +2.97</title><rect class="s3" x="540.0" y="176" width="26.7" height="22" rx="3"/></g><text class="t-val" x="572.7" y="191.0" text-anchor="start">+2.97</text><text class="t-s3" x="550.0" y="222.0" text-anchor="start">answer: a span wins</text><text class="t-s2" x="530.0" y="222.0" text-anchor="end">abstain: [CLS] wins</text></svg><figcaption>Best span score minus the no-answer score for four questions. Positive bars: a span wins and the model answers. Negative bars: the [CLS] option wins and the model says there is no answer. This uses a threshold of 0.</figcaption></figure>

Read the differences:

- For the two answerable questions, the best span beats the no-answer score easily (+13.07 and +11.24).
- For the football question, nothing in the passage fits: the best span ("BERT") scores only 1.22, while `[CLS]` scores 21.13. The model says "no answer", which is right.
- The last question is the interesting one. "How many layers does BERT have?" sounds like it should be answerable, but the abstract never says. With $$\tau = 0$$ the model answers "**all**" (from "in all layers"), because that span beats $$s_{\text{null}}$$ by +2.97. That is a wrong answer, and the kind of mistake that the threshold $$\tau$$ exists to reduce. With $$\tau$$ over 2.97, the model gives no answer.

### Choosing τ on the dev set

Two scores appear here. **EM** is the share of questions answered exactly right. **F1** also gives credit for shared words. For a question without an answer, both are 100 if the model says "no answer" and 0 if not.

The paper picks $$\tau$$ "on the dev set to maximize F1". We did that on the full SQuAD 2.0 dev set. For every question, we stored $$\hat{s}_{i,j} - s_{\text{null}}$$. Then we tried thresholds from -6 to +6 in steps of 0.25.

```text
SQuAD v2.0 dev: 11873 questions, 5945 have no answer
   tau = 0:    F1 78.47, EM 75.47, answers 56.7% of questions
   best tau = +4.00: F1 78.98, EM 76.22, answers 52.1% of questions  (8.2 min)
```

<figure class="fig"><svg viewBox="0 0 760 300" role="img" aria-label="SQuAD 2.0 dev F1 of the public checkpoint as the threshold tau changes. The paper picks tau on the dev set to maximise F1; this is that search."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="250.0" x2="590" y2="250.0"/><text class="t-tick" x="56.0" y="254.0" text-anchor="end">75</text><line class="grid" x1="64" y1="206.0" x2="590" y2="206.0"/><text class="t-tick" x="56.0" y="210.0" text-anchor="end">76</text><line class="grid" x1="64" y1="162.0" x2="590" y2="162.0"/><text class="t-tick" x="56.0" y="166.0" text-anchor="end">77</text><line class="grid" x1="64" y1="118.0" x2="590" y2="118.0"/><text class="t-tick" x="56.0" y="122.0" text-anchor="end">78</text><line class="grid" x1="64" y1="74.0" x2="590" y2="74.0"/><text class="t-tick" x="56.0" y="78.0" text-anchor="end">79</text><line class="grid" x1="64" y1="30.0" x2="590" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">80</text><text class="t-tick" x="64.0" y="270.0" text-anchor="middle">-6</text><text class="t-tick" x="151.7" y="270.0" text-anchor="middle">-4</text><text class="t-tick" x="239.3" y="270.0" text-anchor="middle">-2</text><text class="t-tick" x="327.0" y="270.0" text-anchor="middle">0</text><text class="t-tick" x="414.7" y="270.0" text-anchor="middle">+2</text><text class="t-tick" x="502.3" y="270.0" text-anchor="middle">+4</text><text class="t-tick" x="590.0" y="270.0" text-anchor="middle">+6</text><polyline class="l1" points="64.0,189.4 75.0,185.0 85.9,179.6 96.9,174.1 107.8,167.3 118.8,161.4 129.8,155.8 140.7,148.5 151.7,143.4 162.6,143.8 173.6,142.0 184.5,135.7 195.5,132.1 206.5,129.8 217.4,126.9 228.4,125.2 239.3,123.2 250.3,118.2 261.2,115.7 272.2,110.7 283.2,108.7 294.1,105.2 305.1,103.8 316.0,102.2 327.0,97.5 338.0,98.5 348.9,98.3 359.9,98.2 370.8,94.3 381.8,94.8 392.8,91.4 403.7,90.1 414.7,87.6 425.6,89.1 436.6,87.4 447.5,86.1 458.5,81.2 469.5,79.0 480.4,77.5 491.4,74.9 502.3,74.8 513.3,80.1 524.2,80.4 535.2,81.1 546.2,83.1 557.1,85.2 568.1,85.6 579.0,88.0 590.0,94.5"/><circle class="s1 ring" cx="502.3" cy="74.8" r="6"/><text class="t-note" x="512.3" y="64.8" text-anchor="start">best τ +4.00: F1 78.98</text><circle class="s2 ring" cx="327.0" cy="97.5" r="5"/><text class="t-tick" x="337.0" y="115.5" text-anchor="start">τ = 0: F1 78.47</text><text class="t-tick" x="327.0" y="290.0" text-anchor="middle">threshold τ (answer only if the best span beats the no-answer score by more than τ)</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">SQuAD 2.0 dev F1</text></svg><figcaption>SQuAD 2.0 dev F1 as the threshold changes. Too low and the model answers questions that have no answer; too high and it refuses questions it could answer. The best tau sits in between.</figcaption></figure>

Of the 11,873 dev questions, 5,945 have no answer. With $$\tau = 0$$, the checkpoint gets F1 78.47. The best threshold on this dev set is $$\tau = +4.00$$, which gives **F1 78.98** (EM 76.22) and makes the model answer 52.1% of the questions. The paper reports only BERT-large on SQuAD 2.0 (81.9 dev F1 in Table 3), so we have no BERT-base number to compare with. The checkpoint's model page reports 78.62 F1 with its own code.

One caution, also for the paper: if you choose $$\tau$$ on the dev set, the dev score looks a little too good. So the number that counts is the **test** score. The SQuAD organisers compute it on hidden answers, with the $$\tau$$ from the dev set.

### Table 3 {§4.3}

> [!PAPER] · §4.3, Table 3
> [![Table 3: SQuAD 2.0 results, excluding systems that use BERT. Human dev EM 86.3 F1 89.0, test 86.9 and 89.5. Number 1 single MIR-MRC test 74.8 and 78.0. Number 2 nlnet 74.2 and 77.1. Published unet ensemble 71.4 and 74.9, SLQA+ 71.4 and 74.4. BERT-large single dev 78.7 and 81.9, test 80.0 and 83.1](/img/papers/bert/p4-table3.png)](/img/papers/bert/p4-table3.png)
>
> **What it says:** one BERT row: BERT-large, a single model, **80.0 EM and 83.1 F1** on the test set. The best earlier single system on the leaderboard had 78.0 test F1.
>
> **What it means:**
>
> The arithmetic: $$83.1 - 78.0 = 5.1$$, the "+5.1 F1" in the text and in the abstract. The table leaves out systems that use BERT, so the comparison is with the best earlier system.
>
> Unlike on SQuAD v1.1, humans are still clearly ahead here, with 89.5 test F1. Knowing when to say "no answer" is harder than finding an answer that is there.

## SWAG: choosing the best ending {§4.4}

> [!PAPER] Zellers et al. (2018), SWAG · Table 1
> [![Table 1 of the SWAG paper: three examples, a woman at a piano, a girl at monkey bars and a woman blow drying a dog, each with four possible endings and the correct one in bold; adversarial filtering ensures that stylistic models find all options equally appealing](/img/papers/bert/p4-x-swag-table1.png)](/img/papers/bert/p4-x-swag-table1.png)
>
> **What it says:** each example is a sentence and four endings; "the correct answer is bolded". The wrong endings were chosen by **adversarial filtering** so that "stylistic models find all options equally appealing".
>
> **What it means:**
>
> Read the piano example. Every ending is fluent and on topic, so surface cues such as style or word choice do not help. That is what the filtering was for.
>
> Choosing well needs commonsense. You sit at a piano and set your fingers on the keys; you do not "smile with someone as the music plays" by default. A model must know how such scenes usually go.

> [!DEFINITION] Adversarial filtering
> Building a test by keeping only the wrong answers that fool existing models. The test is then hard on purpose for the models of its time.

> [!PAPER] · §4.4
> [![Section 4.4: SWAG contains 113k sentence-pair completion examples for grounded commonsense inference; choose the most plausible continuation among four choices. Construct four input sequences, each the given sentence plus one possible continuation. The only new parameter is a vector whose dot product with C gives a score for each choice, normalized with softmax. 3 epochs, learning rate 2e-5, batch size 16. BERT-large outperforms ESIM+ELMo by +27.1% and OpenAI GPT by 8.3%](/img/papers/bert/p4-swag.png)](/img/papers/bert/p4-swag.png)
>
> **What it says:** SWAG has "113k sentence-pair completion examples that evaluate grounded commonsense inference". Given a sentence, "choose the most plausible continuation among four choices". BERT reads four sequences, each "the given sentence (sentence A) and a possible continuation (sentence B)". The only new parameter is "a vector whose dot product with the [CLS] token representation $$C$$ denotes a score for each choice", followed by a softmax over the four. Settings: 3 epochs, learning rate 2e-5, batch size 16.
>
> **What it means:**
>
> Think of a judge who tastes four dishes, one after another, and gives each a mark. BERT reads four separate sequences, each the sentence plus one ending. One new vector turns each `[CLS]` output into a mark.
>
> A softmax then compares the four marks. So a multiple-choice task is solved with one vector of 768 numbers. It shows how far "swap the inputs and outputs" stretches.

> [!DEFINITION] Commonsense inference
> Using everyday knowledge about the world to guess what happens next. "She opened the fridge and..." is much more likely to continue with "took out the milk" than "flew to the moon". "Grounded" means the questions are about concrete, everyday situations.

The scoring, written out for the four choices $$k = 1, \dots, 4$$:

$$
s_k = C_k \cdot w, \qquad P(\text{choice } k) = \frac{e^{s_k}}{\sum_{m=1}^{4} e^{s_m}}
$$

Here $$C_k$$ is the `[CLS]` vector when BERT reads "sentence + ending $$k$$". $$w$$ is the one new vector (768 numbers), and the softmax runs across the four choices. Unlike GLUE, the softmax is not over labels of one input, but over four separate inputs.

A toy example with $$H = 4$$: four `[CLS]` vectors and one learned vector $$w = (2, -1, 0.5, 1)$$. The four are $$C_1 = (0.9, 0.2, -0.1, 0.4)$$, $$C_2 = (-0.3, 0.8, 0.5, -0.6)$$, $$C_3 = (0.1, -0.7, 0.9, 0)$$ and $$C_4 = (0.4, 0.1, -0.2, -0.9)$$.

$$
s_1 = (2)(0.9) + (-1)(0.2) + (0.5)(-0.1) + (1)(0.4) = 1.95, \quad s_2 = -1.75, \quad s_3 = 1.35, \quad s_4 = -0.30
$$

Softmax over the four scores gives $$(0.596,\ 0.015,\ 0.327,\ 0.063)$$. If ending 1 is right, the loss is $$-\log 0.596 = 0.518$$.

<figure class="fig"><svg viewBox="0 0 760 272" role="img" aria-label="SWAG fine-tuning. Each of the four endings is paired with the sentence and read by BERT separately. The [CLS] vector of each pair is multiplied by one learned vector w to give a score, and a softmax over the four scores picks the ending."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">SWAG: one sequence per choice, one score per sequence, softmax across the four</text><rect class="box" x="20.0" y="46.0" width="46.0" height="32.0" rx="6"/><text class="t-muted" x="43.0" y="66.5" text-anchor="middle">[CLS]</text><rect class="box-1" x="70.0" y="46.0" width="190.0" height="32.0" rx="6"/><text class="t-tick" x="165.0" y="66.5" text-anchor="middle">She opened the fridge and</text><rect class="box" x="264.0" y="46.0" width="46.0" height="32.0" rx="6"/><text class="t-muted" x="287.0" y="66.5" text-anchor="middle">[SEP]</text><rect class="box-2" x="314.0" y="46.0" width="180.0" height="32.0" rx="6"/><text class="t-tick" x="404.0" y="66.5" text-anchor="middle">took out a carton of milk.</text><line class="edge" x1="498.0" y1="62.0" x2="528.0" y2="62.0" marker-end="url(#ah)"/><rect class="box-1" x="530.0" y="48.0" width="64.0" height="28.0" rx="6"/><text class="t-note" x="562.0" y="67.0" text-anchor="middle">BERT</text><line class="edge" x1="596.0" y1="62.0" x2="616.0" y2="62.0" marker-end="url(#ah)"/><text class="t-tick" x="620.0" y="67.0" text-anchor="start">C1 . w = s1</text><rect class="box" x="20.0" y="96.0" width="46.0" height="32.0" rx="6"/><text class="t-muted" x="43.0" y="116.5" text-anchor="middle">[CLS]</text><rect class="box-1" x="70.0" y="96.0" width="190.0" height="32.0" rx="6"/><text class="t-tick" x="165.0" y="116.5" text-anchor="middle">She opened the fridge and</text><rect class="box" x="264.0" y="96.0" width="46.0" height="32.0" rx="6"/><text class="t-muted" x="287.0" y="116.5" text-anchor="middle">[SEP]</text><rect class="box-2" x="314.0" y="96.0" width="180.0" height="32.0" rx="6"/><text class="t-tick" x="404.0" y="116.5" text-anchor="middle">flew to the moon.</text><line class="edge" x1="498.0" y1="112.0" x2="528.0" y2="112.0" marker-end="url(#ah)"/><rect class="box-1" x="530.0" y="98.0" width="64.0" height="28.0" rx="6"/><text class="t-note" x="562.0" y="117.0" text-anchor="middle">BERT</text><line class="edge" x1="596.0" y1="112.0" x2="616.0" y2="112.0" marker-end="url(#ah)"/><text class="t-tick" x="620.0" y="117.0" text-anchor="start">C2 . w = s2</text><rect class="box" x="20.0" y="146.0" width="46.0" height="32.0" rx="6"/><text class="t-muted" x="43.0" y="166.5" text-anchor="middle">[CLS]</text><rect class="box-1" x="70.0" y="146.0" width="190.0" height="32.0" rx="6"/><text class="t-tick" x="165.0" y="166.5" text-anchor="middle">She opened the fridge and</text><rect class="box" x="264.0" y="146.0" width="46.0" height="32.0" rx="6"/><text class="t-muted" x="287.0" y="166.5" text-anchor="middle">[SEP]</text><rect class="box-2" x="314.0" y="146.0" width="180.0" height="32.0" rx="6"/><text class="t-tick" x="404.0" y="166.5" text-anchor="middle">the fridge sang a song.</text><line class="edge" x1="498.0" y1="162.0" x2="528.0" y2="162.0" marker-end="url(#ah)"/><rect class="box-1" x="530.0" y="148.0" width="64.0" height="28.0" rx="6"/><text class="t-note" x="562.0" y="167.0" text-anchor="middle">BERT</text><line class="edge" x1="596.0" y1="162.0" x2="616.0" y2="162.0" marker-end="url(#ah)"/><text class="t-tick" x="620.0" y="167.0" text-anchor="start">C3 . w = s3</text><rect class="box" x="20.0" y="196.0" width="46.0" height="32.0" rx="6"/><text class="t-muted" x="43.0" y="216.5" text-anchor="middle">[CLS]</text><rect class="box-1" x="70.0" y="196.0" width="190.0" height="32.0" rx="6"/><text class="t-tick" x="165.0" y="216.5" text-anchor="middle">She opened the fridge and</text><rect class="box" x="264.0" y="196.0" width="46.0" height="32.0" rx="6"/><text class="t-muted" x="287.0" y="216.5" text-anchor="middle">[SEP]</text><rect class="box-2" x="314.0" y="196.0" width="180.0" height="32.0" rx="6"/><text class="t-tick" x="404.0" y="216.5" text-anchor="middle">painted the ocean blue.</text><line class="edge" x1="498.0" y1="212.0" x2="528.0" y2="212.0" marker-end="url(#ah)"/><rect class="box-1" x="530.0" y="198.0" width="64.0" height="28.0" rx="6"/><text class="t-note" x="562.0" y="217.0" text-anchor="middle">BERT</text><line class="edge" x1="596.0" y1="212.0" x2="616.0" y2="212.0" marker-end="url(#ah)"/><text class="t-tick" x="620.0" y="217.0" text-anchor="start">C4 . w = s4</text><line class="edge" x1="708.0" y1="60.0" x2="708.0" y2="216.0"/><line class="edge" x1="708.0" y1="138.0" x2="724.0" y2="138.0" marker-end="url(#ah)"/><text class="t-note" x="728.0" y="134.0" text-anchor="start">soft-</text><text class="t-note" x="728.0" y="150.0" text-anchor="start">max</text><text class="t-tick" x="20.0" y="258.0" text-anchor="start">The same BERT runs four times. The only new weights: one vector w (768 numbers) and one bias.</text></svg><figcaption>SWAG. Each ending is paired with the sentence and read by BERT on its own. One learned vector w turns each [CLS] vector into a score, and a softmax across the four scores picks the ending.</figcaption></figure>

The head in code, checked against `BertForMultipleChoice` (untrained, so the probabilities mean nothing yet; the point is the shapes and the arithmetic):

```python
e = tok([ctx] * 4, endings, return_tensors="pt", padding=True)
e = {k: v.unsqueeze(0) for k, v in e.items()}                # (1 example, 4 choices, tokens)
C = model.bert(**{k: v.view(4, -1) for k, v in e.items()}).pooler_output   # (4, 768)
scores = C @ model.classifier.weight.T + model.classifier.bias           # (4, 1): one score each
probs = torch.softmax(scores.view(1, 4), -1)                 # softmax across the 4 choices
```

```text
SWAG input: (1, 4, 16) = (batch, 4 choices, tokens); the vector w: (1, 768)
scores C.w by hand: [-0.3572, 0.141, -0.337, -0.0369];  library: [-0.3572, 0.141, -0.337, -0.0369]
softmax over the 4 choices (untrained w): [0.198, 0.326, 0.202, 0.273]
```

> [!PAPER] · §4.4, Table 4
> [![Table 4: SWAG dev and test accuracies. ESIM+GloVe 51.9 and 52.7, ESIM+ELMo 59.1 and 59.2, OpenAI GPT test 78.0, BERT-base dev 81.6, BERT-large dev 86.6 and test 86.3. Human expert 85.0, human with 5 annotations 88.0, measured with 100 samples](/img/papers/bert/p4-table4.png)](/img/papers/bert/p4-table4.png)
>
> **What it says:** BERT-large reaches **86.3%** test accuracy. The SWAG authors' own baseline (ESIM+ELMo) has 59.2, OpenAI GPT 78.0. A human expert, measured on 100 samples, scored 85.0.
>
> **What it means:**
>
> The arithmetic: $$86.3 - 59.2 = 27.1$$ and $$86.3 - 78.0 = 8.3$$. These are the "+27.1%" and "8.3%" of the text, and again they are points, not percent.
>
> The striking row is the human one. A human expert scored 85.0 and a single BERT-large scored 86.3, so on this test one model matched an expert human. The human score comes from only 100 samples, so read it as a rough mark.

> [!DEFINITION] ESIM and GloVe
> **ESIM** is a 2017 network designed specially for sentence-pair inference. **GloVe** is a classic set of fixed word vectors from 2014. "ESIM+ELMo" is ESIM with ELMo's contextual vectors as input features: the feature-based approach.

SWAG was built in 2018 to be hard for the models of its day. Within months, a fine-tuned BERT came close to human scores on it. This happened to many benchmarks after BERT: a test is published, and a larger pre-trained model nearly solves it.

> [!TIP] Try it yourself
> For a question, the no-answer score is $$s_{\text{null}} = 6.0$$ and the best span has the score $$9.0$$. What does the model do with $$\tau = 2$$, and with $$\tau = 4$$?

<details><summary>The answer</summary>

With $$\tau = 2$$: $$9.0 > 8.0$$, so it answers. With $$\tau = 4$$: $$9.0 > 10.0$$ is false, so it says "no answer". The same model is bold or careful, and only one number has changed.

</details>

> [!TAKEAWAYS] Key takeaways
> - In SQuAD v2.0, "no answer" is the span at `[CLS]`. Its score is $$S \cdot C + E \cdot C$$.
> - BERT answers only if the best span beats that score by more than $$\tau$$. On our dev run, $$\tau = 4.00$$ raised F1 from 78.47 to **78.98**.
> - BERT-large gets **83.1** test F1, 5.1 points over the best earlier system. Humans get 89.5.
> - For **SWAG**, BERT reads four texts, one for each ending. One new vector scores them, and a softmax compares them. BERT-large gets **86.3%**.

## Check yourself

<details><summary>Why does a model with <em>τ</em> = 0 answer "all" to "How many layers does BERT have?"</summary>

The best span has 16.16 and the no-answer score is 13.19. Nothing asks for a clear win. With $$\tau = 4$$ it must reach 17.19, and it stays silent.

</details>

<details><summary>Why does choosing <em>τ</em> on the dev set make the dev score look better?</summary>

The same questions are used to choose and to report. The fair number comes from questions that were not used for the choice.

</details>

<details><summary>How does the softmax of SWAG differ from that of GLUE?</summary>

In GLUE it runs over the labels of one input. In SWAG it runs over four inputs, each with its own $$C$$.

</details>

BERT wins nearly everywhere. Next we take it apart: [which piece makes the difference?](part-5-ablations.md)

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [SQuAD 2.0](https://arxiv.org/abs/1806.03822) · [SWAG](https://arxiv.org/abs/1808.05326) · [the public SQuAD 2.0 model](https://huggingface.co/deepset/bert-base-uncased-squad2) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)
