---
title: "The Curve Since 2018"
label: "Background 3"
order: 3
description: "How fast the scores rose after BERT, why two tests were used up in two years each, which three families of models grew, and what a power law says about size. With the sources of each number."
covers: "From GLUE to GPT-3"
date: 2026-10-21
tags: [bert, nlp, history, word2vec, transformers, pre-training]
---

A teacher writes an exam that should last for years. After little more than a year, the class scores better than the people who were paid to take it. So the teacher writes a harder one. It lasts for less than two years.

This happened to GLUE and SuperGLUE, the two exams for language models. This page draws that curve with the numbers from the papers. Then it asks where the gains came from: better ideas, better training, or only more size?

## The curve: scores that rose fast

> [!PAPER] Wang et al. (2019), SuperGLUE: A Stickier Benchmark · Abstract · page 1
> [![The SuperGLUE abstract, with recently surpassed the level of non-expert humans and limited headroom for further research highlighted](/img/papers/bert/pb-superglue.png)](/img/papers/bert/pb-superglue.png)
>
> **What it says:** a little over a year after GLUE appeared, performance on it "recently surpassed the level of non-expert humans", leaving "limited headroom for further research".
>
> **What it means:**
>
> The GLUE authors built their test to last for years. In a little over a year, models built on BERT beat their estimate of human performance. So they built a harder test, SuperGLUE, with tasks chosen because BERT still found them hard.

> [!PAPER] Wang et al. (2019), SuperGLUE: A Stickier Benchmark · Figure 1 · page 2
> [![Figure 1 of SuperGLUE: GLUE scores of submitted systems from BiLSTM+ELMo+Attn through OpenAI GPT, BERT and its variants to XLNet, rescaled so that human performance is 1.0, with the dashed GLUE score line crossing the human line near MT-DNN](/img/papers/bert/pb-glue-curve.png)](/img/papers/bert/pb-glue-curve.png)
>
> **What it says:** GLUE scores of submitted systems, "rescaled to set human performance to 1.0", overall and for each of the nine tasks.
>
> **What it means:**
>
> Read the dashed blue line from left to right. It starts with the ELMo baseline at about 0.8 of human performance, rises a little with GPT, then jumps with BERT. Almost every system after that is a BERT variant: BERT on STILTs, BERT + BAM, SemBERT and others. The line crosses the human line with MT-DNN, a BERT model trained on several tasks at once, and ends above it with XLNet.
>
> The scattered marks show the nine tasks. Some, like QQP (the purple triangles), were above the human level early. Others, like WNLI, stayed below it. An average can pass humans while single tasks still lag.

We collected the scores of the main models from the papers themselves and drew them on one time line:

```text
== 6. The progress curves (scores copied from the papers named)
GLUE (human baseline 87.1):
  2018-04  BiLSTM + ELMo + Attn    70.0   GLUE paper, Table 4 (multi-task)
  2018-06  OpenAI GPT              72.8   BERT paper, §4.1
  2018-10  BERT-large              80.5   BERT paper, §4.1
  2019-06  XLNet                   88.4   ALBERT paper, Table 9
  2019-07  RoBERTa                 88.5   ALBERT paper, Table 9
  2019-09  ALBERT                  89.4   ALBERT paper, Table 9
  2019-10  T5-11B                  90.3   T5 paper, Table 14
SuperGLUE (human baseline 89.8):
  2019-05  BERT-large              69.0   SuperGLUE paper, Table 3
  2019-10  T5-11B                  89.3   DeBERTa paper, §1
  2021-01  DeBERTa-1.5B            89.9   DeBERTa paper, §1 (leaderboard, January 2021)
```

<figure class="fig"><svg viewBox="0 0 720 502" role="img" aria-label="Two panels over time. GLUE rises from 70.0 in April 2018 through GPT 72.8 and BERT 80.5 to T5 90.3, passing the human baseline of 87.1 in 2019. SuperGLUE rises from BERT 69.0 to DeBERTa 89.9, just above its human baseline of 89.8."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Benchmark scores over time (numbers from the papers)</text><text class="t-s1 t-strong" x="56.0" y="54.0" text-anchor="start">GLUE: nine tasks (2018)</text><line class="grid" x1="56" y1="206.8" x2="700" y2="206.8"/><text class="t-tick" x="48.0" y="210.8" text-anchor="end">70</text><line class="grid" x1="56" y1="143.9" x2="700" y2="143.9"/><text class="t-tick" x="48.0" y="147.9" text-anchor="end">80</text><line class="grid" x1="56" y1="80.9" x2="700" y2="80.9"/><text class="t-tick" x="48.0" y="84.9" text-anchor="end">90</text><line class="grid" x1="224.9" y1="62" x2="224.9" y2="232"/><line class="grid" x1="436.1" y1="62" x2="436.1" y2="232"/><line class="grid" x1="647.2" y1="62" x2="647.2" y2="232"/><line class="axis" x1="56" y1="232" x2="700" y2="232"/><line class="l1" stroke-dasharray="5 4" x1="56" y1="99.1" x2="700" y2="99.1"/><text class="t-s1" x="62.0" y="93.1" text-anchor="start">human baseline 87.1</text><polyline class="l1" points="66.6,206.8 101.7,189.2 172.1,140.7 312.9,91.0 330.5,90.3 365.7,84.7 383.3,79.0"/><g class="mark"><title>BiLSTM + ELMo + Attn: 70.0 (GLUE paper, Table 4 (multi-task))</title><circle class="s1 ring" cx="66.6" cy="206.8" r="5"/></g><text class="t-tick" x="74.6" y="222.8" text-anchor="start">BiLSTM + ELMo + Attn 70.0</text><g class="mark"><title>OpenAI GPT: 72.8 (BERT paper, §4.1)</title><circle class="s1 ring" cx="101.7" cy="189.2" r="5"/></g><text class="t-tick" x="109.7" y="203.2" text-anchor="start">OpenAI GPT 72.8</text><g class="mark"><title>BERT-large: 80.5 (BERT paper, §4.1)</title><circle class="s1 ring" cx="172.1" cy="140.7" r="5"/></g><text class="t-tick" x="180.1" y="154.7" text-anchor="start">BERT-large 80.5</text><g class="mark"><title>XLNet: 88.4 (ALBERT paper, Table 9)</title><circle class="s1 ring" cx="312.9" cy="91.0" r="5"/></g><g class="mark"><title>RoBERTa: 88.5 (ALBERT paper, Table 9)</title><circle class="s1 ring" cx="330.5" cy="90.3" r="5"/></g><g class="mark"><title>ALBERT: 89.4 (ALBERT paper, Table 9)</title><circle class="s1 ring" cx="365.7" cy="84.7" r="5"/></g><g class="mark"><title>T5-11B: 90.3 (T5 paper, Table 14)</title><circle class="s1 ring" cx="383.3" cy="79.0" r="5"/></g><text class="t-tick" x="453.7" y="143.9" text-anchor="start">XLNet 88.4 (Jun 2019)</text><text class="t-tick" x="453.7" y="159.9" text-anchor="start">RoBERTa 88.5 (Jul 2019)</text><text class="t-tick" x="453.7" y="175.9" text-anchor="start">ALBERT 89.4 (Sep 2019)</text><text class="t-tick" x="453.7" y="191.9" text-anchor="start">T5-11B 90.3 (Oct 2019)</text><text class="t-muted" x="453.7" y="125.9" text-anchor="start">the four points at the top, left to right:</text><text class="t-s2 t-strong" x="56.0" y="270.0" text-anchor="start">SuperGLUE: eight harder tasks (2019)</text><line class="grid" x1="56" y1="422.8" x2="700" y2="422.8"/><text class="t-tick" x="48.0" y="426.8" text-anchor="end">70</text><line class="grid" x1="56" y1="359.9" x2="700" y2="359.9"/><text class="t-tick" x="48.0" y="363.9" text-anchor="end">80</text><line class="grid" x1="56" y1="296.9" x2="700" y2="296.9"/><text class="t-tick" x="48.0" y="300.9" text-anchor="end">90</text><line class="grid" x1="224.9" y1="278" x2="224.9" y2="448"/><line class="grid" x1="436.1" y1="278" x2="436.1" y2="448"/><line class="grid" x1="647.2" y1="278" x2="647.2" y2="448"/><line class="axis" x1="56" y1="448" x2="700" y2="448"/><line class="l2" stroke-dasharray="5 4" x1="56" y1="298.1" x2="700" y2="298.1"/><text class="t-s2" x="62.0" y="292.1" text-anchor="start">human baseline 89.8</text><polyline class="l2" points="295.3,429.1 383.3,301.3 647.2,297.5"/><g class="mark"><title>BERT-large: 69.0 (SuperGLUE paper, Table 3)</title><circle class="s2 ring" cx="295.3" cy="429.1" r="5"/></g><text class="t-tick" x="303.3" y="433.1" text-anchor="start">BERT-large 69.0</text><g class="mark"><title>T5-11B: 89.3 (DeBERTa paper, §1)</title><circle class="s2 ring" cx="383.3" cy="301.3" r="5"/></g><text class="t-tick" x="375.3" y="293.3" text-anchor="end">T5-11B 89.3</text><g class="mark"><title>DeBERTa-1.5B: 89.9 (DeBERTa paper, §1 (leaderboard, January 2021))</title><circle class="s2 ring" cx="647.2" cy="297.5" r="5"/></g><text class="t-tick" x="639.2" y="315.5" text-anchor="end">DeBERTa-1.5B 89.9</text><text class="t-tick" x="224.9" y="466.0" text-anchor="middle">2019</text><text class="t-tick" x="436.1" y="466.0" text-anchor="middle">2020</text><text class="t-tick" x="647.2" y="466.0" text-anchor="middle">2021</text></svg><figcaption>The learning curve of the field. GLUE (top) climbed from 70.0 to 90.3 in eighteen months and passed its human baseline in 2019. Its harder successor, SuperGLUE (bottom), climbed from BERT's 69.0 to 89.9 in under two years.</figcaption></figure>

The curve has one shape twice. Each benchmark starts with a large gap below the human line, closes it in a year or two, and then has little room left. On GLUE, BERT closed more than half of the gap between GPT and the human baseline in one step. SuperGLUE was designed to be hard for BERT. Even so, models went from 69.0 to above its human level of 89.8 in less than two years. The dates are those of the papers or the leaderboard entries they report.

Two cautions. First, "human performance" here is the score of paid crowd workers with short training, not of experts. Second, passing the human line on a benchmark does not mean that a model understands language as people do. It means that the benchmark has stopped telling good models apart.

> [!PAPER] He et al. (2021), DeBERTa: Decoding-enhanced BERT with Disentangled Attention · §1 · page 2
> [![The DeBERTa introduction, with surpasses the human baseline (89.9 vs. 89.8) for the first time highlighted](/img/papers/bert/pb-deberta.png)](/img/papers/bert/pb-deberta.png)
>
> **What it says:** a single DeBERTa model with 1.5 billion parameters scores 89.9 on SuperGLUE against 89.3 for T5 with 11 billion, and "surpasses the human baseline (89.9 vs. 89.8) for the first time".
>
> **What it means:**
>
> DeBERTa is still a BERT-style encoder trained to fill in blanks. Its main change is to keep separate vectors for what a word is and where it is. It is a fair summary of the encoder branch after BERT: the same basic recipe, refined, beating a model seven times its size.

## Three branches grow from one trunk

After BERT, work split into three branches, following the three ways to use a Transformer.

1. **Encoders, like BERT.** They read the whole input at once and are best at understanding: classification, search, finding names in text. RoBERTa, ALBERT, ELECTRA and DeBERTa refine this branch. [After BERT](part-6-impact-and-summary.md) and [Today's encoders](bert-todays-encoders.md) cover them.
2. **Encoder-decoders, like the original Transformer.** They read an input and write an output. T5 and BART belong here.
3. **Decoders, like GPT.** They read left to right and write the next token. GPT-2 and GPT-3 grew this branch, and today's chat models come from it.

> [!PAPER] Liu et al. (2019), RoBERTa: A Robustly Optimized BERT Pretraining Approach · Abstract · page 1
> [![The RoBERTa abstract, with was significantly undertrained and or exceed the performance of every model highlighted](/img/papers/bert/pb-roberta.png)](/img/papers/bert/pb-roberta.png)
>
> **What it says:** a careful replication shows that "BERT was significantly undertrained". Trained longer on more data, it can "match or exceed the performance of every model" published after it.
>
> **What it means:**
>
> Many papers in 2019 proposed a new objective or a new layer and beat BERT. RoBERTa asked a plain question: what if we just train BERT properly? With ten times the data, bigger batches and no next sentence prediction, the same model caught up with all of them. Much of the progress was the training recipe, not the design.

> [!PAPER] Raffel et al. (2020), Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer · Abstract · page 1
> [![The T5 abstract, with converts all text-based language problems into a text-to-text format highlighted](/img/papers/bert/pb-t5.png)](/img/papers/bert/pb-t5.png)
>
> **What it says:** T5 is "a unified framework that converts all text-based language problems into a text-to-text format".
>
> **What it means:**
>
> BERT needs a different small output layer for each task: one for labels, one for answer spans. T5 makes every task the same shape. The input is text, such as "translate English to German: That is good", and the output is text, such as "Das ist gut". Even a classification answer is written out as a word.
>
> T5 used the full encoder-decoder and a BERT-like pre-training task: hide spans of the input and write them out. Its 11-billion-parameter version topped GLUE at 90.3.

## Bigger and bigger: the scaling curve

> [!PAPER] Brown et al. (2020), Language Models are Few-Shot Learners · §1 · page 4
> [![The passage on model size, with 100 million parameters, 300 million parameters, 1.5 billion parameters, 8 billion parameters, 11 billion parameters, 17 billion parameters and smooth trend of improvement with scale highlighted](/img/papers/bert/pb-gpt3-trend.png)](/img/papers/bert/pb-gpt3-trend.png)
>
> **What it says:** Transformer language models grew "from 100 million parameters" (GPT), "to 300 million parameters" (BERT), to 1.5 billion, 8 billion, 11 billion "and finally 17 billion parameters". Log loss "follows a smooth trend of improvement with scale".
>
> **What it means:**
>
> In two years, the largest language models grew 170 times. BERT-large, with about 340 million parameters, was the second step of this climb. The phrase "smooth trend" points to a 2020 paper that measured exactly how loss falls with size.

<figure class="fig"><svg viewBox="0 0 720 320" role="img" aria-label="Seven models from 2018 to 2020 on a log scale: GPT 100 million, BERT 300 million, GPT-2 1.5 billion, Megatron 8 billion, T5 11 billion, Turing-NLG 17 billion and GPT-3 175 billion parameters."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Model size, as the GPT-3 paper lists it (parameters, log scale)</text><line class="grid" x1="70" y1="264.0" x2="680" y2="264.0"/><text class="t-tick" x="62.0" y="268.0" text-anchor="end">100M</text><line class="grid" x1="70" y1="200.0" x2="680" y2="200.0"/><text class="t-tick" x="62.0" y="204.0" text-anchor="end">1B</text><line class="grid" x1="70" y1="136.0" x2="680" y2="136.0"/><text class="t-tick" x="62.0" y="140.0" text-anchor="end">10B</text><line class="grid" x1="70" y1="72.0" x2="680" y2="72.0"/><text class="t-tick" x="62.0" y="76.0" text-anchor="end">100B</text><polyline class="l1" points="100.0,264.0 191.7,233.5 283.3,188.7 375.0,142.2 466.7,133.4 558.3,121.3 650.0,56.4"/><circle class="s1 ring" cx="100.0" cy="264.0" r="5"/><text class="t-tick t-strong" x="100.0" y="252.0" text-anchor="middle">100M</text><text class="t-tick" x="100.0" y="284.0" text-anchor="middle">GPT</text><text class="t-muted" x="100.0" y="302.0" text-anchor="middle">2018</text><circle class="s2 ring" cx="191.7" cy="233.5" r="5"/><text class="t-tick t-strong" x="191.7" y="221.5" text-anchor="middle">300M</text><text class="t-tick" x="191.7" y="284.0" text-anchor="middle">BERT</text><text class="t-muted" x="191.7" y="302.0" text-anchor="middle">2018</text><circle class="s1 ring" cx="283.3" cy="188.7" r="5"/><text class="t-tick t-strong" x="283.3" y="176.7" text-anchor="middle">1.5B</text><text class="t-tick" x="283.3" y="284.0" text-anchor="middle">GPT-2</text><text class="t-muted" x="283.3" y="302.0" text-anchor="middle">2019</text><circle class="s1 ring" cx="375.0" cy="142.2" r="5"/><text class="t-tick t-strong" x="375.0" y="130.2" text-anchor="middle">8B</text><text class="t-tick" x="375.0" y="284.0" text-anchor="middle">Megatron</text><text class="t-muted" x="375.0" y="302.0" text-anchor="middle">2019</text><circle class="s1 ring" cx="466.7" cy="133.4" r="5"/><text class="t-tick t-strong" x="466.7" y="121.4" text-anchor="middle">11B</text><text class="t-tick" x="466.7" y="284.0" text-anchor="middle">T5</text><text class="t-muted" x="466.7" y="302.0" text-anchor="middle">2019</text><circle class="s1 ring" cx="558.3" cy="121.3" r="5"/><text class="t-tick t-strong" x="558.3" y="109.3" text-anchor="middle">17B</text><text class="t-tick" x="558.3" y="284.0" text-anchor="middle">Turing-NLG</text><text class="t-muted" x="558.3" y="302.0" text-anchor="middle">2020</text><circle class="s1 ring" cx="650.0" cy="56.4" r="5"/><text class="t-tick t-strong" x="650.0" y="44.4" text-anchor="middle">175B</text><text class="t-tick" x="650.0" y="284.0" text-anchor="middle">GPT-3</text><text class="t-muted" x="650.0" y="302.0" text-anchor="middle">2020</text></svg><figcaption>The size curve. On a log scale, each step up the grid is ten times more parameters. From GPT in 2018 to GPT-3 in 2020, the largest models grew 1,750 times.</figcaption></figure>

> [!PAPER] Kaplan et al. (2020), Scaling Laws for Neural Language Models · §1.2 · page 4
> [![Equation 1.1, L(N) = (Nc/N) to the power alphaN, with alphaN about 0.076 and Nc about 8.8 times 10 to the 13, highlighted](/img/papers/bert/pb-kaplan.png)](/img/papers/bert/pb-kaplan.png)
>
> **What it says:** for models trained to convergence on enough data, the test loss follows $$L(N) = (N_c / N)^{\alpha_N}$$, with $$\alpha_N \sim 0.076$$ and $$N_c \sim 8.8 \times 10^{13}$$ non-embedding parameters.
>
> **What it means:**
>
> A **power law** is a curve that becomes a straight line on log-log paper. Here it says that every time you multiply the size of a model by the same factor, the loss shrinks by the same share. There is no point where bigger stops helping, at least over the range the authors measured.

$$
L(N) = \left(\frac{N_c}{N}\right)^{\alpha_N}
$$

Read it this way. $$N$$ is the number of parameters, not counting the word vector tables. $$L$$ is the test loss in nats per token, the average negative log probability of the next token. $$N_c$$ and $$\alpha_N$$ are two constants fitted to the authors' measurements.

A tiny example. Make a model 10 times bigger. The new loss is $$(N_c / 10N)^{0.076} = L(N) \times 10^{-0.076} = 0.839 \, L(N)$$. So each tenfold step cuts the loss by about 16%, whatever the starting size. We applied the law at the sizes the GPT-3 paper lists:

```text
== 5. Kaplan et al. (2020): L(N) = (N_c / N)^alpha_N, alpha_N = 0.076, N_c = 8.8e13 (test loss in nats per token)
GPT (2018)              0.1B parameters -> predicted loss 2.83
BERT-large (2018)       0.3B parameters -> predicted loss 2.60
GPT-2 (2019)            1.5B parameters -> predicted loss 2.30
T5 (2019)              11.0B parameters -> predicted loss 1.98
GPT-3 (2020)          175.0B parameters -> predicted loss 1.60
ten times the parameters multiplies the loss by 10^-0.076 = 0.839
(the law is fitted on non-embedding parameters of models trained on WebText2; the sizes above are total counts)
```

These are predictions for left-to-right models on the authors' web text, not measured losses of BERT or T5, which were trained differently. The point is the shape: from GPT to GPT-3, the law predicts the loss falls from 2.83 to 1.60. With such a law, one can plan a very large training run before it starts.

> [!PAPER] Brown et al. (2020), Language Models are Few-Shot Learners · Abstract · page 1
> [![The GPT-3 abstract, with 175 billion parameters, 10x more than any previous non-sparse language model and without any gradient updates or fine-tuning highlighted](/img/papers/bert/pb-gpt3.png)](/img/papers/bert/pb-gpt3.png)
>
> **What it says:** GPT-3 is a left-to-right language model with "175 billion parameters, 10x more than any previous non-sparse language model". It is applied to tasks "without any gradient updates or fine-tuning", by giving it a few examples as text.
>
> **What it means:**
>
> This turned BERT's recipe around. BERT needs fine-tuning: a labelled data set and some training for each task. GPT-3 needs only a prompt. You write three examples of a task followed by a new question, and the model continues the pattern. This is called **few-shot** or **in-context** learning.
>
> From here the decoder branch led to instruction tuning and to the chat assistants of today. Those models write text, which an encoder like BERT cannot do.

> [!DEFINITION] Few-shot learning (in-context learning)
> Solving a task from a handful of examples given in the prompt, with no change to the model's weights. "Zero-shot" means with no examples at all, only an instruction.

> [!TIP] Try it yourself
> By the power law, how much does the loss fall if a model becomes 100 times larger?

<details><summary>The answer</summary>

Two steps of ten: $$100^{-0.076} = 0.839^2 = 0.705$$. The loss falls by about 30%.

</details>

> [!TAKEAWAYS] Key takeaways
> - **GLUE** rose from 70.0 to 90.3 in eighteen months and passed its human score of 87.1.
> - **SuperGLUE** rose from 69.0 to 89.9. To pass a test does not mean to understand as people do.
> - Three families grew: **encoders** such as RoBERTa, **encoder-decoders** such as T5, and **decoders** such as GPT-3.
> - RoBERTa showed that much of the gain of 2019 was better **training**, not a better design.
> - By the **power law**, ten times more parameters cut the loss by about 16%, for left-to-right models.

## Check yourself

<details><summary>Who is the "human" on the GLUE line?</summary>

Paid crowd workers with a short training. They are not experts.

</details>

<details><summary>How does T5 solve a task with labels?</summary>

It writes the label as text. Each task has text as input and text as output.

</details>

<details><summary>What does GPT-3 need for a new task, and what does BERT need?</summary>

GPT-3 needs some examples in the prompt. BERT needs a labelled data set and some training.

</details>

The decoders grew very large. Why did people still build encoders? Next: [the modern encoders](bert-the-modern-encoders.md).

The law at each size, and the table of scores, come from [`bert_partb.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_partb.py).

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [SuperGLUE](https://arxiv.org/abs/1905.00537) · [RoBERTa](https://arxiv.org/abs/1907.11692) · [T5](https://arxiv.org/abs/1910.10683) · [Scaling laws](https://arxiv.org/abs/2001.08361) · [GPT-3](https://arxiv.org/abs/2005.14165) · [DeBERTa](https://arxiv.org/abs/2006.03654) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

