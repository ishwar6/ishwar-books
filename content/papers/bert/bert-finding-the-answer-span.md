---
title: "Finding the Answer Span: SQuAD v1.1"
description: "How BERT answers a question by pointing at a start and an end: two new vectors, the span score on a toy table, a public model on 10,570 questions, EM and F1 by hand, and Table 2."
part: 4.4
covers: "§4.2, Table 2"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

Question: "What does BERT stand for?" Take a marker and mark the answer in the abstract of the paper. You wrote nothing. You chose a first word and a last word.

This is the whole task of SQuAD v1.1, and for BERT it needs only two new vectors. How do two dot products for each word become an answer? And how do you mark an answer that is only half right?

## SQuAD v1.1: finding the answer in a paragraph {§4.2}

What a SQuAD example looks like, from the dataset's own paper:

> [!PAPER] Rajpurkar et al. (2016), SQuAD · §1, Figure 1
> [![Figure 1 of the SQuAD paper: a Wikipedia paragraph about precipitation and three questions whose answers, gravity, graupel and within a cloud, are each a segment of text from the passage](/img/papers/bert/p4-x-squad-fig1.png)](/img/papers/bert/p4-x-squad-fig1.png)
>
> **What it says:** a Wikipedia paragraph about precipitation, with three crowd-written questions. "Each of the answers is a segment of text from the passage": "gravity", "graupel", "within a cloud".
>
> **What it means:**
>
> Each answer is a piece of the passage, like a phrase marked with a highlighter. The model never has to *write* anything.
>
> It only has to point at a start word and an end word. That is why two vectors are enough.

> [!PAPER] · §4.2
> [![Section 4.2: the Stanford Question Answering Dataset, SQuAD v1.1, is a collection of 100k crowd-sourced question and answer pairs. Given a question and a passage from](/img/papers/bert/p4-squad-intro.png)](/img/papers/bert/p4-squad-intro.png)
> [![Section 4.2 continued: predict the answer text span in the passage. The question uses the A embedding and the passage the B embedding. Only a start vector S and an end vector E are introduced. The probability of word i being the start is a softmax of S dot T i over the paragraph. The score of a span from i to j is S dot T i plus E dot T j, and the maximum scoring span with j at least i is the prediction. The training objective is the sum of the log-likelihoods of the correct start and end positions. 3 epochs, learning rate 5e-5, batch size 32](/img/papers/bert/p4-squad-se.png)](/img/papers/bert/p4-squad-se.png)
>
> **What it says:** SQuAD v1.1 has "100k crowd-sourced question/answer pairs". Given a question and a Wikipedia passage that contains the answer, predict "the answer text span in the passage". The question goes into segment A, the passage into segment B. The only new weights are "a start vector $$S \in \mathbb{R}^H$$ and an end vector $$E \in \mathbb{R}^H$$". The start probability of word $$i$$ is $$P_i = e^{S \cdot T_i} / \sum_j e^{S \cdot T_j}$$, and the same for the end with $$E$$. A span from $$i$$ to $$j$$ scores $$S \cdot T_i + E \cdot T_j$$, and the best span with $$j \ge i$$ is the answer. Training maximises the log-likelihood of the correct start plus that of the correct end. Settings: 3 epochs, learning rate 5e-5, batch size 32.
>
> **What it means:**
>
> Think of two searchlights that move over the passage. The start vector $$S$$ lights up the word where the answer starts; the end vector $$E$$ lights up the word where it ends. Each light is one dot product with the output vector $$T_i$$ of each token.
>
> A softmax over the paragraph turns the dot products into probabilities. The best pair of start and end, with the end not before the start, is the answer.
>
> So a whole question-answering system comes from two vectors of 768 numbers each, 1,536 new weights in total. (The released code adds 2 bias numbers.) Everything else is the pre-trained BERT.

> [!DEFINITION] Span
> A continuous stretch of tokens inside a text, given by where it starts and where it ends. SQuAD answers are always spans of the passage, like "Bidirectional Encoder Representations from Transformers".

> [!DEFINITION] Crowd-sourced
> Written by many paid online workers rather than by the researchers. For SQuAD, workers read Wikipedia paragraphs and wrote questions whose answers are in the paragraph.

The start probability, written out:

$$
P^{\text{start}}_i = \frac{e^{S \cdot T_i}}{\sum_{j} e^{S \cdot T_j}}
$$

where:

- $$T_i$$ is the final vector of passage token $$i$$ (768 numbers);
- $$S$$ is the learned start vector (768 numbers), and $$S \cdot T_i$$ their dot product: one score per token, high when token $$i$$ "looks like the start of an answer to this question";
- the sum in the bottom runs over all tokens $$j$$ of the paragraph, so the probabilities over the paragraph add up to 1.

The end probability $$P^{\text{end}}_i$$ is the same with $$E$$ in place of $$S$$. To answer, pick the span that maximises

$$
\text{score}(i, j) = S \cdot T_i + E \cdot T_j \qquad \text{with } j \ge i
$$

where $$i$$ is the start token and $$j$$ the end token. The condition $$j \ge i$$ just says an answer cannot end before it starts. Adding the two dot products ranks the spans like multiplying the two probabilities, because the softmax bottoms are the same for every span. So this picks the most likely pair of start and end.

**A toy example.** A passage of four tokens, with these dot products:

$$
S \cdot T = (0.5,\ 1.0,\ 3.0,\ 0.2), \qquad E \cdot T = (2.8,\ 0.1,\ 1.0,\ 1.5)
$$

Every cell of the table is $$S \cdot T_i + E \cdot T_j$$. The largest number in the whole table is 5.8, at $$i = 2, j = 0$$: but that span ends before it starts. Among the cells with $$j \ge i$$ (on the diagonal or to the right of it), the best is 4.5, at $$i = 2, j = 3$$. The softmaxes give $$P^{\text{start}}_2 = 0.782$$ and $$P^{\text{end}}_3 = 0.181$$, so if (2, 3) is the true span, the training loss is $$-\log 0.782 - \log 0.181 = 0.245 + 1.709 = 1.954$$.

<figure class="fig"><svg viewBox="0 0 760 280" role="img" aria-label="A 4 by 4 table of span scores. The highest score sits below the diagonal, where the end comes before the start, so it is not allowed. The best allowed span starts at 2 and ends at 3 with score 4.5."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Span scores score(i, j) = S·Tᵢ + E·Tⱼ, toy passage of 4 tokens</text><text class="t-muted" x="242.0" y="50.0" text-anchor="middle">end j</text><text class="t-muted" x="80.0" y="172.0" text-anchor="middle">start i</text><text class="t-tick" x="173.0" y="70.0" text-anchor="middle">0</text><text class="t-tick" x="219.0" y="70.0" text-anchor="middle">1</text><text class="t-tick" x="265.0" y="70.0" text-anchor="middle">2</text><text class="t-tick" x="311.0" y="70.0" text-anchor="middle">3</text><text class="t-tick" x="140.0" y="107.0" text-anchor="end">0</text><rect class="cell" x="152" y="82" width="42" height="42" rx="4" style="fill-opacity:0.59"/><text class="t-cell on" x="173.0" y="108.0" text-anchor="middle">3.3</text><rect class="cell" x="198" y="82" width="42" height="42" rx="4" style="fill-opacity:0.23"/><text class="t-cell" x="219.0" y="108.0" text-anchor="middle">0.6</text><rect class="cell" x="244" y="82" width="42" height="42" rx="4" style="fill-opacity:0.35"/><text class="t-cell" x="265.0" y="108.0" text-anchor="middle">1.5</text><rect class="cell" x="290" y="82" width="42" height="42" rx="4" style="fill-opacity:0.42"/><text class="t-cell" x="311.0" y="108.0" text-anchor="middle">2.0</text><text class="t-tick" x="140.0" y="153.0" text-anchor="end">1</text><rect class="cell-masked" x="152" y="128" width="42" height="42" rx="4" style="fill-opacity:1.00"/><text class="t-cell" x="173.0" y="154.0" text-anchor="middle">3.8</text><rect class="cell" x="198" y="128" width="42" height="42" rx="4" style="fill-opacity:0.30"/><text class="t-cell" x="219.0" y="154.0" text-anchor="middle">1.1</text><rect class="cell" x="244" y="128" width="42" height="42" rx="4" style="fill-opacity:0.42"/><text class="t-cell" x="265.0" y="154.0" text-anchor="middle">2.0</text><rect class="cell" x="290" y="128" width="42" height="42" rx="4" style="fill-opacity:0.48"/><text class="t-cell" x="311.0" y="154.0" text-anchor="middle">2.5</text><text class="t-tick" x="140.0" y="199.0" text-anchor="end">2</text><rect class="cell-masked" x="152" y="174" width="42" height="42" rx="4" style="fill-opacity:1.00"/><text class="t-cell" x="173.0" y="200.0" text-anchor="middle">5.8</text><rect class="cell-masked" x="198" y="174" width="42" height="42" rx="4" style="fill-opacity:1.00"/><text class="t-cell" x="219.0" y="200.0" text-anchor="middle">3.1</text><rect class="cell" x="244" y="174" width="42" height="42" rx="4" style="fill-opacity:0.68"/><text class="t-cell on" x="265.0" y="200.0" text-anchor="middle">4.0</text><rect class="cell" x="290" y="174" width="42" height="42" rx="4" style="fill-opacity:0.75"/><rect class="box-on" x="288" y="172" width="46" height="46" rx="5" style="fill:none"/><text class="t-cell on" x="311.0" y="200.0" text-anchor="middle">4.5</text><text class="t-tick" x="140.0" y="245.0" text-anchor="end">3</text><rect class="cell-masked" x="152" y="220" width="42" height="42" rx="4" style="fill-opacity:1.00"/><text class="t-cell" x="173.0" y="246.0" text-anchor="middle">3.0</text><rect class="cell-masked" x="198" y="220" width="42" height="42" rx="4" style="fill-opacity:1.00"/><text class="t-cell" x="219.0" y="246.0" text-anchor="middle">0.3</text><rect class="cell-masked" x="244" y="220" width="42" height="42" rx="4" style="fill-opacity:1.00"/><text class="t-cell" x="265.0" y="246.0" text-anchor="middle">1.2</text><rect class="cell" x="290" y="220" width="42" height="42" rx="4" style="fill-opacity:0.38"/><text class="t-cell" x="311.0" y="246.0" text-anchor="middle">1.7</text><text class="t-tick" x="374.0" y="90.0" text-anchor="start">S·T = [0.5, 1.0, 3.0, 0.2]</text><text class="t-tick" x="374.0" y="110.0" text-anchor="start">E·T = [2.8, 0.1, 1.0, 1.5]</text><text class="t-tick" x="374.0" y="140.0" text-anchor="start">highest of all: i=2, j=0, score 5.8</text><text class="t-tick" x="374.0" y="158.0" text-anchor="start">but it ends before it starts: crossed out</text><text class="t-val" x="374.0" y="188.0" text-anchor="start">best with j ≥ i: i=2, j=3, score 4.5</text><text class="t-tick" x="374.0" y="218.0" text-anchor="start">training loss if (2, 3) is right:</text><text class="t-tick" x="374.0" y="236.0" text-anchor="start">−log 0.782 − log 0.181 = 1.954</text></svg><figcaption>The toy span table. Rows are start positions i, columns end positions j, each cell is S·Tᵢ + E·Tⱼ. Cells below the diagonal (end before start) are not allowed; the highest of those, 5.8, is ignored. The best allowed span is (2, 3) with 4.5.</figcaption></figure>

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_bt_span"></div><figcaption>The toy table as towers. First look for the highest of all: it ends before it starts. Then press "Legal spans": six towers fall, and the best answer that is left runs from token 2 to token 3.</figcaption></figure>

The training loss for one example whose true answer starts at token $$s$$ and ends at token $$e$$:

$$
\text{loss} = -\log P^{\text{start}}_{s} - \log P^{\text{end}}_{e}
$$

That is the paper's "sum of the log-likelihoods of the correct start and end positions", with a minus sign so that lower is better.

### Running it

We did **not** fine-tune a SQuAD model ourselves. We used a public BERT-base that someone else fine-tuned on SQuAD v1.1, [`csarron/bert-base-uncased-squad-v1`](https://huggingface.co/csarron/bert-base-uncased-squad-v1). The span search is ours. First we check that the model has the paper's design. Its output layer is a $$2 \times 768$$ matrix: row 0 is $$S$$ and row 1 is $$E$$. Computing $$S \cdot T_i$$ by hand from the hidden states reproduces the model's start scores:

```python
W = model.qa_outputs.weight          # (2, 768): row 0 = S, row 1 = E
out = model(**enc, output_hidden_states=True)
T = out.hidden_states[-1][0]         # T_i for every token, (tokens, 768)
start_by_hand = T @ W[0] + model.qa_outputs.bias[0]     # S . T_i

def best_span(start, end, passage_tokens, max_len=30):
    """max over i <= j of S.T_i + E.T_j, inside the passage, at most 30 tokens long"""
    best = None
    for i in passage_tokens:
        for j in passage_tokens:
            if i <= j < i + max_len and (best is None or start[i] + end[j] > best[0]):
                best = (start[i] + end[j], i, j)
    return best
```

(The real script tries only the 20 best starts and the 20 best ends, like the released `run_squad.py`. That is much faster.) We used the paper's own abstract as the passage. The real output:

```text
SQuAD v1.1 model: the output layer is (2, 768) -> row 0 is the start vector S, row 1 the end vector E (H = 768)
  it also has a bias: start +0.0049, end +0.0048 (a constant added to every position, so it cancels in the softmax)
Q: What does BERT stand for?
   answer: "Bidirectional Encoder Representations from Transformers"  (tokens 21..30, span score S.T_i + E.T_j = 15.16)
   runner-up spans: "Bidirectional Encoder Representations from Transformers." 11.21; "Bidirectional Encoder Representations" 10.90
   most likely start tokens: bid 0.989, transformers 0.009, en 0.001
   check: |S.T_i by hand - model start logit| max = 1.0e-05; softmax with vs without bias differs by 3.6e-07
Q: What is the GLUE score of BERT?
   answer: "80.5%"  (tokens 91..94, span score S.T_i + E.T_j = 16.81)
   runner-up spans: "to 80.5%" 10.68; "80.5% and SQuAD v1.1 question answering Test F1 to 93.2" 10.14
   most likely start tokens: 80 0.996, to 0.002, pushing 0.001
   check: |S.T_i by hand - model start logit| max = 7.6e-06; softmax with vs without bias differs by 1.2e-08
Q: On how many tasks does BERT get new results?
   answer: "eleven"  (tokens 81..81, span score S.T_i + E.T_j = 11.59)
   runner-up spans: "eleven natural language processing tasks" 9.38; "eleven natural language processing" 6.92
   most likely start tokens: eleven 0.990, on 0.002, natural 0.002
   check: |S.T_i by hand - model start logit| max = 8.6e-06; softmax with vs without bias differs by 1.2e-07
Q: What does BERT learn from?
   answer: "Transformers"  (tokens 30..30, span score S.T_i + E.T_j = 9.87)
   runner-up spans: "Bidirectional Encoder Representations from Transformers" 7.65; "Transformers. BERT is designed to pre-train deep bidirectional representations from unlabeled text" 6.76
   most likely start tokens: transformers 0.810, bid 0.088, un 0.061
   check: |S.T_i by hand - model start logit| max = 6.7e-06; softmax with vs without bias differs by 7.5e-08
```

<figure class="fig"><svg viewBox="0 0 780 236" role="img" aria-label="Start and end probabilities over part of the passage, from the public SQuAD v1.1 checkpoint. The start of "Bidirectional" and the end of "transformers" get almost all the probability, so the best span is the expansion of BERT."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Q: What does BERT stand for?</text><text class="t-tick" x="88.0" y="66.0" text-anchor="end">P(start)</text><g class="mark"><title>bert: 0.000</title><rect class="cell" x="97" y="41" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>,: 0.000</title><rect class="cell" x="141" y="41" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>which: 0.000</title><rect class="cell" x="185" y="41" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>stands: 0.000</title><rect class="cell" x="229" y="41" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>for: 0.000</title><rect class="cell" x="273" y="41" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>bid: 0.989</title><rect class="cell" x="317" y="41" width="42" height="38" rx="3" style="fill-opacity:0.989"/></g><text class="t-cell on" x="338.0" y="65.0" text-anchor="middle">0.99</text><g class="mark"><title>##ire: 0.000</title><rect class="cell" x="361" y="41" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>##ction: 0.000</title><rect class="cell" x="405" y="41" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>##al: 0.000</title><rect class="cell" x="449" y="41" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>en: 0.001</title><rect class="cell" x="493" y="41" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>##code: 0.000</title><rect class="cell" x="537" y="41" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>##r: 0.000</title><rect class="cell" x="581" y="41" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>representations: 0.000</title><rect class="cell" x="625" y="41" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>from: 0.000</title><rect class="cell" x="669" y="41" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>transformers: 0.009</title><rect class="cell" x="713" y="41" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><text class="t-tick" x="88.0" y="112.0" text-anchor="end">P(end)</text><g class="mark"><title>bert: 0.000</title><rect class="cell" x="97" y="87" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>,: 0.000</title><rect class="cell" x="141" y="87" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>which: 0.000</title><rect class="cell" x="185" y="87" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>stands: 0.000</title><rect class="cell" x="229" y="87" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>for: 0.000</title><rect class="cell" x="273" y="87" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>bid: 0.000</title><rect class="cell" x="317" y="87" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>##ire: 0.000</title><rect class="cell" x="361" y="87" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>##ction: 0.000</title><rect class="cell" x="405" y="87" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>##al: 0.000</title><rect class="cell" x="449" y="87" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>en: 0.000</title><rect class="cell" x="493" y="87" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>##code: 0.000</title><rect class="cell" x="537" y="87" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>##r: 0.001</title><rect class="cell" x="581" y="87" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>representations: 0.014</title><rect class="cell" x="625" y="87" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="646.0" y="111.0" text-anchor="middle">0.01</text><g class="mark"><title>from: 0.000</title><rect class="cell" x="669" y="87" width="42" height="38" rx="3" style="fill-opacity:0.050"/></g><g class="mark"><title>transformers: 0.966</title><rect class="cell" x="713" y="87" width="42" height="38" rx="3" style="fill-opacity:0.966"/></g><text class="t-cell on" x="734.0" y="111.0" text-anchor="middle">0.97</text><text class="t-tick" x="118.0" y="150.0" text-anchor="end" transform="rotate(-45 118.0 150)">bert</text><text class="t-tick" x="162.0" y="150.0" text-anchor="end" transform="rotate(-45 162.0 150)">,</text><text class="t-tick" x="206.0" y="150.0" text-anchor="end" transform="rotate(-45 206.0 150)">which</text><text class="t-tick" x="250.0" y="150.0" text-anchor="end" transform="rotate(-45 250.0 150)">stands</text><text class="t-tick" x="294.0" y="150.0" text-anchor="end" transform="rotate(-45 294.0 150)">for</text><text class="t-tick" x="338.0" y="150.0" text-anchor="end" transform="rotate(-45 338.0 150)">bid</text><text class="t-tick" x="382.0" y="150.0" text-anchor="end" transform="rotate(-45 382.0 150)">##ire</text><text class="t-tick" x="426.0" y="150.0" text-anchor="end" transform="rotate(-45 426.0 150)">##ction</text><text class="t-tick" x="470.0" y="150.0" text-anchor="end" transform="rotate(-45 470.0 150)">##al</text><text class="t-tick" x="514.0" y="150.0" text-anchor="end" transform="rotate(-45 514.0 150)">en</text><text class="t-tick" x="558.0" y="150.0" text-anchor="end" transform="rotate(-45 558.0 150)">##code</text><text class="t-tick" x="602.0" y="150.0" text-anchor="end" transform="rotate(-45 602.0 150)">##r</text><text class="t-tick" x="646.0" y="150.0" text-anchor="end" transform="rotate(-45 646.0 150)">representations</text><text class="t-tick" x="690.0" y="150.0" text-anchor="end" transform="rotate(-45 690.0 150)">from</text><text class="t-tick" x="734.0" y="150.0" text-anchor="end" transform="rotate(-45 734.0 150)">transformers</text></svg><figcaption>Start and end probabilities over part of the passage for "What does BERT stand for?". Almost all the start probability sits on "bid" (the first piece of "Bidirectional") and almost all the end probability on "transformers", so the best span is the expansion of BERT.</figcaption></figure>

Three things to notice:

- **The formula is exactly the model.** $$S \cdot T_i$$ computed by hand matches the model's start scores to about $$10^{-5}$$ (rounding noise of the GPU). The checkpoint also adds one bias number to every start score. The same number for every token does not change a softmax. In the output, the probabilities differ by less than $$10^{-6}$$.
- **"bid" is a word piece.** The tokenizer cut "Bidirectional" into [pieces](bert-how-text-becomes-tokens.md), and the answer starts at the first piece.
- **It can be wrong.** For "What does BERT learn from?", the model answered "Transformers". The right answer, "unlabeled text", is in the passage, but the phrase "Representations **from** Transformers" probably fooled it.

### Scoring on the full SQuAD v1.1 dev set

One passage proves nothing about quality. So we ran the same checkpoint, with our own span search, on **all** questions of the SQuAD v1.1 dev set. The answers are cleaned in the official way: lower case, no punctuation, no "a/an/the".

> [!DEFINITION] Exact match (EM) and F1 for SQuAD
> **EM** is 1 if the predicted answer is exactly one of the human answers (after normalisation), else 0. **F1** gives partial credit: it counts the words the prediction shares with a human answer, and combines precision and recall. Both are averaged over all questions and shown out of 100.

Written out, for one prediction and one gold answer, after normalising both (lowercase, remove punctuation and the words "a", "an", "the"):

$$
\text{precision} = \frac{\#\text{shared words}}{\#\text{predicted words}}, \qquad \text{recall} = \frac{\#\text{shared words}}{\#\text{gold words}}, \qquad F_1 = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}
$$

When a question has several human answers, the score against the best-matching one counts. Worked examples:

```text
pred "Bidirectional Encoder Representations" | gold "Bidirectional Encoder Representations from Transformers"
   shared words 3, precision 1.000, recall 0.600, F1 0.750, EM 0
pred "the Broncos defeated the Panthers" -> "broncos defeated panthers" | gold "Denver Broncos" -> "denver broncos"
   shared words 1, precision 0.333, recall 0.500, F1 0.400, EM 0
```

For the first: $$F_1 = 2 \times 1 \times 0.6 / (1 + 0.6) = 0.75$$.

<figure class="fig"><svg viewBox="0 0 760 252" role="img" aria-label="Two predictions scored against the gold answer. Shared words are highlighted. A prediction missing two of five gold words gets precision 1, recall 0.6, F1 0.75 and exact match 0."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Exact match and F1: word overlap after normalising (lowercase, no punctuation, no a/an/the)</text><text class="t-muted" x="20.0" y="60.0" text-anchor="start">prediction</text><rect class="box-1" x="110.0" y="44.0" width="135.0" height="24.0" rx="5"/><text class="t-tick" x="177.5" y="60.0" text-anchor="middle">bidirectional</text><rect class="box-1" x="251.0" y="44.0" width="81.0" height="24.0" rx="5"/><text class="t-tick" x="291.5" y="60.0" text-anchor="middle">encoder</text><rect class="box-1" x="338.0" y="44.0" width="153.0" height="24.0" rx="5"/><text class="t-tick" x="414.5" y="60.0" text-anchor="middle">representations</text><text class="t-muted" x="20.0" y="92.0" text-anchor="start">gold</text><rect class="box-1" x="110.0" y="76.0" width="135.0" height="24.0" rx="5"/><text class="t-tick" x="177.5" y="92.0" text-anchor="middle">bidirectional</text><rect class="box-1" x="251.0" y="76.0" width="81.0" height="24.0" rx="5"/><text class="t-tick" x="291.5" y="92.0" text-anchor="middle">encoder</text><rect class="box-1" x="338.0" y="76.0" width="153.0" height="24.0" rx="5"/><text class="t-tick" x="414.5" y="92.0" text-anchor="middle">representations</text><rect class="box" x="497.0" y="76.0" width="54.0" height="24.0" rx="5"/><text class="t-tick" x="524.0" y="92.0" text-anchor="middle">from</text><rect class="box" x="557.0" y="76.0" width="126.0" height="24.0" rx="5"/><text class="t-tick" x="620.0" y="92.0" text-anchor="middle">transformers</text><text class="t-val" x="110.0" y="124.0" text-anchor="start">shared 3:  precision 3/3 = 1.000,  recall 3/5 = 0.600,  F1 = 0.750,  EM = 0</text><text class="t-muted" x="20.0" y="164.0" text-anchor="start">prediction</text><rect class="box-1" x="110.0" y="148.0" width="81.0" height="24.0" rx="5"/><text class="t-tick" x="150.5" y="164.0" text-anchor="middle">broncos</text><rect class="box" x="197.0" y="148.0" width="90.0" height="24.0" rx="5"/><text class="t-tick" x="242.0" y="164.0" text-anchor="middle">defeated</text><rect class="box" x="293.0" y="148.0" width="90.0" height="24.0" rx="5"/><text class="t-tick" x="338.0" y="164.0" text-anchor="middle">panthers</text><text class="t-muted" x="20.0" y="196.0" text-anchor="start">gold</text><rect class="box" x="110.0" y="180.0" width="72.0" height="24.0" rx="5"/><text class="t-tick" x="146.0" y="196.0" text-anchor="middle">denver</text><rect class="box-1" x="188.0" y="180.0" width="81.0" height="24.0" rx="5"/><text class="t-tick" x="228.5" y="196.0" text-anchor="middle">broncos</text><text class="t-val" x="110.0" y="228.0" text-anchor="start">shared 1:  precision 1/3 = 0.333,  recall 1/2 = 0.500,  F1 = 0.400,  EM = 0</text></svg><figcaption>Two predictions scored against the gold answer, word by word. Shared words are highlighted. Missing two of five gold words gives F1 0.75; one shared word out of three predicted and two gold gives F1 0.4. Exact match is 0 for both.</figcaption></figure>

Some passages do not fit in 384 tokens. Each of them is cut into windows of 384 tokens, and neighbouring windows share 128 tokens. (In the released code, each window starts 128 tokens after the one before.) The best span over all windows wins.

```text
SQuAD v1.1 dev: 10570 questions (10753 windows of 384 tokens, stride 128): EM 80.79, F1 88.08  (9.3 min)
   a miss: Q "What was the theme of Super Bowl 50?" predicted "to determine the champion of the National Football League (NFL) for the 2015 season", gold ""golden anniversary""
   a miss: Q "What was the theme of Super Bowl 50?" predicted "to determine the champion of the National Football League (NFL) for the 2015 season", gold ""golden anniversary""
   a miss: Q "How many times have the Panthers been in the Super Bowl?" predicted "eight", gold "2"
```

On all **10,570** dev questions, this checkpoint with our decoding scores **EM 80.79** and **F1 88.08**. Table 2 lists **80.8 EM and 88.5 F1** for the authors' own BERT-base on the same dev set. So a BERT-base fine-tuned by someone else, decoded by our 60 lines of span search, lands within half a point of the paper. (The checkpoint's model page reports EM 80.91 and F1 88.23 with its own code. Small details of the span search can explain such a gap.)

The misses are instructive. "What was the theme of Super Bowl 50?" appears twice, because the dev set has two copies of that question. Both times the model picked a long span about the purpose of the game instead of "golden anniversary".

"How many times have the Panthers been in the Super Bowl?" got the answer "eight", but "2" is right. The number comes from the right paragraph and belongs to the wrong fact.

### Table 2 {§4.2}

Two footnotes qualify Table 2:

> [!PAPER] · §4.2, footnotes 11 and 12
> [![Footnote 11 of the BERT paper: QANet is described in Yu et al. 2018, but the system has improved substantially after publication](/img/papers/bert/p4-footnote11.png)](/img/papers/bert/p4-footnote11.png)
> [![Footnote 12 of the BERT paper: the TriviaQA data used consists of paragraphs from TriviaQA-Wiki formed of the first 400 tokens in documents that contain at least one of the provided possible answers](/img/papers/bert/p4-footnote12.png)](/img/papers/bert/p4-footnote12.png)
>
> **What it says:** QANet on the leaderboard had "improved substantially after publication", so its published paper is not the system in the table. And the TriviaQA data BERT added uses "the first 400 tokens in documents, that contain at least one of the provided possible answers".
>
> **What it means:**
>
> Both footnotes are honesty notes. A leaderboard is a moving target: teams keep improving their systems after their paper comes out. So the QANet row is not the system of the QANet paper.
>
> The second note is about extra data. The "+TriviaQA" rows trained on more question-answer data than systems that used only SQuAD, so they are not directly comparable with them. The paper says how much the extra data adds.

> [!PAPER] · §4.2, Table 2
> [![Table 2: SQuAD 1.1 results. Top leaderboard systems on Dec 10th 2018: Human test EM 82.3 F1 91.2, #1 ensemble nlnet 86.0 and 91.7. Published: BiDAF+ELMo, R.M. Reader. Ours: BERT-base single dev EM 80.8 F1 88.5; BERT-large single 84.1 and 90.9; BERT-large ensemble 85.8 and 91.8; BERT-large single plus TriviaQA dev 84.2 and 91.1, test 85.1 and 91.8; BERT-large ensemble plus TriviaQA dev 86.2 and 92.2, test 87.4 and 93.2. The ensemble is 7 systems with different pre-training checkpoints and fine-tuning seeds](/img/papers/bert/p4-table2.png)](/img/papers/bert/p4-table2.png)
>
> **What it says:** dev and test scores, EM and F1, for the top leaderboard systems on 10 December 2018, the best published systems, and five BERT variants. The best BERT (an ensemble of 7, with TriviaQA) reaches **93.2 test F1**. BERT-base alone reaches 88.5 dev F1.
>
> **What it means:**
>
> The headline is 93.2 test F1, the abstract's SQuAD number. It is above the human F1 of 91.2 in the same table.
>
> That number comes from the strongest setting: an ensemble of 7 models with extra TriviaQA data. A single BERT-base, with no extras, reaches 88.5 dev F1. 

> [!DEFINITION] Ensemble
> Several models trained separately whose answers are combined. Here, "7x systems which use different pre-training checkpoints and fine-tuning seeds". Ensembles are usually a point or two better than any single member, and cost 7 times as much to run.

> [!PAPER] · §4.2
> [![Section 4.2: the top leaderboard systems may use any public data, so BERT first fine-tunes on TriviaQA before SQuAD. The best system outperforms the top leaderboard system by +1.5 F1 as an ensemble and +1.3 F1 as a single system; the single BERT model beats the top ensemble in F1](/img/papers/bert/p4-squad-trivia.png)](/img/papers/bert/p4-squad-trivia.png)
> [![Without TriviaQA fine-tuning data, we only lose 0.1-0.4 F1, still outperforming all existing systems by a wide margin](/img/papers/bert/p4-squad-trivia2.png)](/img/papers/bert/p4-squad-trivia2.png)
>
> **What it says:** leaderboard systems "are allowed to use any public data", so BERT is first fine-tuned on **TriviaQA**, another question-answering dataset, and then on SQuAD. The result beats the top leaderboard system "by +1.5 F1 in ensembling and +1.3 F1 as a single system". Without TriviaQA, "we only lose 0.1-0.4 F1".
>
> **What it means:**
>
> TriviaQA works like a practice exam before the real one. Leaderboard systems may use any public data, so BERT first trains on TriviaQA and then on SQuAD.
>
> The arithmetic: the ensemble's 93.2 test F1 minus the top leaderboard ensemble's 91.7 gives the "+1.5". And the single model with TriviaQA (91.8 test F1) beats that top *ensemble* (91.7). That is the sentence "our single BERT model outperforms the top ensemble system in terms of F1 score".
>
> But the extra data is a small boost, not the reason for the win. Without it, BERT loses only 0.1 to 0.4 F1. BERT-large alone, without TriviaQA, already reaches 90.9 dev F1.

> [!TIP] Try it yourself
> The model answers "in central London" and the human answer is "London". Compute the precision, the recall, F1 and EM.

<details><summary>The answer</summary>

One shared word. Precision is $$1/3$$, recall is $$1/1 = 1$$. So $$F_1 = 2 \times 0.333 \times 1 / 1.333 = 0.5$$. EM is 0, because the two texts are not the same.

</details>

> [!TAKEAWAYS] Key takeaways
> - The new weights are two vectors, $$S$$ and $$E$$: 1,536 numbers. $$S \cdot T_i$$ says how well token $$i$$ starts an answer, and $$E \cdot T_j$$ how well token $$j$$ ends it.
> - The answer is the span with the highest $$S \cdot T_i + E \cdot T_j$$ among the spans with $$j \ge i$$.
> - **EM** asks for the exact answer. **F1** gives credit for shared words.
> - A public BERT-base with our span search gets **EM 80.79 and F1 88.08** on 10,570 questions. The paper has 80.8 and 88.5.
> - The famous **93.2** needs seven BERT-large models together and extra training data.

## Check yourself

<details><summary>Why can the model never answer with a word that is not in the passage?</summary>

It gives scores only to the tokens of the passage. The answer is always a piece of it.

</details>

<details><summary>In the toy table, 5.8 is the largest number. Why is it not chosen?</summary>

It belongs to a start at token 2 and an end at token 0. An answer cannot end before it starts.

</details>

<details><summary>What does TriviaQA change?</summary>

Little. Without this extra training, BERT loses only 0.1 to 0.4 F1.

</details>

In SQuAD v1.1 there is always an answer. In life there often is none. Next: [when should BERT stay silent?](bert-no-answer-and-multiple-choice.md)

<details>
<summary>Run it yourself</summary>

```bash
pip install torch transformers datasets
python bert_part4_squad.py            # the span search, both SQuAD dev sets, with public models
```

<figure><img src="/img/papers/bert/part4-squad-run.png" alt="Terminal output of bert_part4_squad.py: the span search on the abstract, SQuAD v1.1 dev EM and F1, the SQuAD 2.0 null scores and the threshold search" loading="lazy" /><figcaption>The real output of bert_part4_squad.py.</figcaption></figure>

</details>

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [SQuAD](https://arxiv.org/abs/1606.05250) · [the public SQuAD model](https://huggingface.co/csarron/bert-base-uncased-squad-v1) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

