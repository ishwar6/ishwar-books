---
title: "Reading the GLUE Table, and Trying It Ourselves"
description: "Table 1 of the BERT paper column by column, how its average is made, where the 4.5 and 7.0 points come from, and our own fine-tuning of BERT-base on SST-2 and MRPC."
part: 4.3
covers: "§4.1, Table 1"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

82.1, 79.6, 75.1. These three averages made BERT famous. But a table of forty-five numbers can mislead a reader. Which of them are percentages? What exactly is averaged? Is the jump because of a new idea, or only to a larger model?

This page reads Table 1 slowly. Then we take the released model and follow the recipe on two of the tasks. Do we land near the printed numbers?

## Table 1: the GLUE results {§4.1}

> [!PAPER] · §4.1, footnote 9
> [![Footnote 9 of the BERT paper: the GLUE data set distribution does not include the Test labels, and we only made a single GLUE evaluation server submission for each of BERT-base and BERT-large](/img/papers/bert/p4-footnote9.png)](/img/papers/bert/p4-footnote9.png)
> [![From Section 4.1: BERT-base and OpenAI GPT are nearly identical in terms of model architecture apart from the attention masking; for MNLI, BERT obtains a 4.6% absolute accuracy improvement](/img/papers/bert/p4-gpt-arch.png)](/img/papers/bert/p4-gpt-arch.png)
>
> **What it says:** the test labels are secret, and the authors "only made a single GLUE evaluation server submission" for each model. And "BERT-base and OpenAI GPT are nearly identical in terms of model architecture apart from the attention masking".
>
> **What it means:**
>
> Think of an exam where you can hand in your answers as often as you like and see your mark each time. Sooner or later, you pass by luck. One submission per model means the test numbers were not tuned by many tries against the hidden labels.
>
> The second sentence makes the GPT row a fair comparison: same size, different mask. So the gap between BERT-base and GPT does not come from size. Other differences are left: both directions, the new training tasks, and more text, because GPT was trained on the books only. There are smaller ones too, such as larger batches. [The ablation studies](part-5-ablations.md) test the direction alone.

> [!PAPER] · §4.1, Table 1
> [![Table 1: GLUE test results. Columns MNLI matched and mismatched, QQP, QNLI, SST-2, CoLA, STS-B, MRPC, RTE and Average, with training set sizes below each name. Rows: Pre-OpenAI SOTA 74.0 average, BiLSTM+ELMo+Attn 71.0, OpenAI GPT 75.1, BERT-base 79.6, BERT-large 82.1](/img/papers/bert/p4-table1.png)](/img/papers/bert/p4-table1.png)
>
> **What it says:** GLUE **test** scores, "scored by the evaluation server". The number under each task name is its number of training examples. The Average leaves out WNLI. "F1 scores are reported for QQP and MRPC, Spearman correlations are reported for STS-B, and accuracy scores are reported for the other tasks." BERT-base averages **79.6** and BERT-large **82.1**, against 75.1 for OpenAI GPT.
>
> **What it means:**
>
> Read the last two rows against the GPT row. BERT-base wins every column, and BERT-large wins by more. The averages are 75.1 for GPT, 79.6 for BERT-base and 82.1 for BERT-large.
>
> BERT-base is the important row. It has the same size as GPT, so its 4.5 points over GPT do not come from size. BERT-large adds size on top, and gets 2.5 more points.

How to read it, column by column:

- **The small numbers under the names** are training-set sizes: MNLI has 392k examples, RTE only 2.5k. Keep these in mind: they explain where the biggest gains are.
- **MNLI-(m/mm)** has two numbers: the accuracy on the "matched" and on the "mismatched" test set. Matched texts have the same genres as the training data, mismatched texts have others. BERT-large: 86.7/85.9.
- **QQP, MRPC**: F1 scores. **STS-B**: Spearman correlation. **The rest**: accuracy.
- **Average**: the mean of the nine printed numbers. The caption says it is "slightly different than the official GLUE score" because WNLI is left out.

> [!DEFINITION] F1 for classification
> A score that balances two kinds of mistakes. **Precision**: of the pairs the model called "same meaning", how many really were? **Recall**: of the pairs that really were, how many did it find? F1 is their harmonic mean: $$F_1 = 2PR/(P+R)$$. It is used when one label is much more common than the other, where plain accuracy can look good by always guessing the common label.

> [!DEFINITION] Spearman correlation
> A number from -1 to 1 that says how well two rankings agree. STS-B asks for a similarity score; Spearman compares the order of the model's scores with the order of the human scores. 1 means the same order exactly.

> [!NOTE] A small inaccuracy in the caption
> The caption says accuracy is reported for "the other tasks", which would include CoLA. But GLUE scores CoLA with the **Matthews correlation**, a balanced score from -1 to 1 (Table 1 of the GLUE paper). So the CoLA column, 52.1 and 60.5 for BERT, is most likely that correlation and not an accuracy.

And the rows:

- **Pre-OpenAI SOTA**: the best published result on each task before OpenAI GPT, each from a different specialised system.
- **BiLSTM+ELMo+Attn**: the GLUE paper's own baseline, a recurrent network using ELMo features.
- **OpenAI GPT**: the left-to-right Transformer, fine-tuned the same way.
- **BERT-base and BERT-large**: one model each, one task at a time ("single-model, single task").

> [!PAPER] · §4.1
> [![Section 4.1: batch size 32, fine-tune for 3 epochs for all GLUE tasks; for each task the best learning rate among 5e-5, 4e-5, 3e-5 and 2e-5 on the Dev set. For BERT-large, fine-tuning was sometimes unstable on small datasets, so several random restarts were run and the best model on Dev selected](/img/papers/bert/p4-glue-setup.png)](/img/papers/bert/p4-glue-setup.png)
> [![Section 4.1 results: both BERT models outperform all systems on all tasks, with 4.5% and 7.0% average improvement over the prior state of the art. On the official GLUE leaderboard, BERT-large obtains 80.5, compared to OpenAI GPT with 72.8](/img/papers/bert/p4-glue-results.png)](/img/papers/bert/p4-glue-results.png)
>
> **What it says:** the settings: batch size 32, 3 epochs, and the best learning rate "(among 5e-5, 4e-5, 3e-5, and 2e-5) on the Dev set". For BERT-large, "fine-tuning was sometimes unstable on small datasets, so we ran several random restarts and selected the best model on the Dev set". The results: "4.5% and 7.0% respective average accuracy improvement over the prior state of the art", and on the official leaderboard BERT-large scores **80.5** against GPT's **72.8**.
>
> **What it means:**
>
> The settings are fixed: batch size 32 and 3 epochs, with the best of four learning rates. The grid of Appendix A.3 had three; 4e-5 is new here. For BERT-large on small datasets, the score jumped from run to run, so the authors kept the best of several restarts.
>
> The two averages check out against the table: $$79.6 - 75.1 = 4.5$$ and $$82.1 - 75.1 = 7.0$$, where 75.1 is OpenAI GPT's average, the best earlier row. Note these are **points**, though the paper writes "%".
>
> The leaderboard number 80.5 is the "GLUE score 80.5%" from the abstract. Its "7.7 point" improvement is $$80.5 - 72.8 = 7.7$$, against GPT's 72.8.

> [!DEFINITION] Random restart
> Running the same fine-tuning again with a different random seed: a different shuffle of the training data and a different random starting $$W$$. Small datasets can give very different results from run to run; restarting several times and keeping the best dev score hides the bad runs.

> [!PAPER] · §4.1
> [![BERT-large significantly outperforms BERT-base across all tasks, especially those with very little training data. The effect of model size is explored in Section 5.2](/img/papers/bert/p4-glue-size.png)](/img/papers/bert/p4-glue-size.png)
>
> **What it says:** BERT-large beats BERT-base everywhere, "especially those with very little training data".
>
> **What it means:**
>
> Look at the small tasks in Table 1. CoLA (8.5k examples) goes from 52.1 to 60.5, and RTE (2.5k) goes from 66.4 to 70.1. But the pattern is not clean. MRPC (3.5k) gains only 0.4 points and STS-B (5.7k) only 0.7, the two smallest gains in the table.
>
> Why would a bigger model help most when labels are scarce? One reading: a bigger model learns more in pre-training, so fine-tuning has less left to learn from the labels. With 2,500 examples, that head start counts a lot. [Does size help?](bert-does-size-help.md) looks at it in detail.

**The average, done by hand.** For BERT-large the nine numbers are 86.7, 85.9, 72.1, 92.7, 94.9, 60.5, 86.5, 89.3 and 70.1. They add up to 738.7, and $$738.7 / 9 = 82.1$$. So MNLI counts twice, once for each of its two numbers. The same sum gives 79.6 for BERT-base and 75.1 for GPT.

Such an average mixes accuracies, F1 scores and correlations. It is good for a ranking, but it is not a percentage of anything.

## Our own fine-tune: SST-2 and MRPC {§4.1}

Reading a results table is one thing. Let us run the recipe. We fine-tuned the released `bert-base-uncased` on two GLUE tasks with the paper's settings, on the GPU of the M5 Pro:

- **SST-2** (sentiment, 67,349 training sentences, 872 dev sentences);
- **MRPC** (paraphrase, 3,668 training pairs, 408 dev pairs).

The settings are batch size 32, 3 epochs, dropout 0.1, Adam with weight decay 0.01, and one fixed seed. For SST-2 the learning rate is 2e-5, one value from the paper's grid, without a search. It rises linearly over the first 10% of the steps and then falls linearly to zero, as in the released `run_classifier.py`. The classifier reads the pooled `[CLS]` vector, like the released code.

```python
model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2).to("mps")
opt = torch.optim.AdamW(groups, lr=2e-5, weight_decay=0.01)   # no decay on biases and LayerNorm
steps = 3 * math.ceil(len(train) / 32)                         # 3 epochs, batch 32
warm = int(0.1 * steps)                                        # 10% warmup, then linear decay
sched = LambdaLR(opt, lambda s: s / warm if s < warm else (steps - s) / (steps - warm))

for ids, tt, am, y in batches(train):                          # every weight is trained
    loss = model(input_ids=ids, token_type_ids=tt, attention_mask=am, labels=y).loss
    loss.backward(); clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step(); opt.zero_grad()
```

> [!DEFINITION] Warmup
> Starting training with a very small learning rate and raising it step by step. Big early steps on a fresh random $$W$$ can damage the pre-trained weights under it. Warmup avoids that.

> [!DEFINITION] Weight decay
> A small pull of every weight towards zero at each step, which keeps weights from growing without need. 0.01 is also the value from pre-training.

Here is the SST-2 run, the first and last lines of the real log ([`bert_part4_finetune.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part4_finetune.py)):

```text
task sst2: 67349 training examples, 872 dev examples, device mps
longest training input: 66 tokens; inputs cut at 128: 0
batch 32, 3 epochs = 6315 steps, learning rate 2e-05, warmup 631 steps, weight decay 0.01
before fine-tuning (random classifier layer): dev accuracy 0.4908
step   210/6315  epoch 1  train loss 0.5933  dev accuracy 0.8544  dev F1 0.8486  (82 s)
...
step  6300/6315  epoch 3  train loss 0.0790  dev accuracy 0.9255  dev F1 0.9279  (2888 s)
step  6315/6315  epoch 3  train loss 0.0487  dev accuracy 0.9255  dev F1 0.9279  (2894 s)
FINAL sst2 dev accuracy 0.9255 (807/872), dev F1 0.9279, training time 48.3 minutes
```

<figure class="fig"><svg viewBox="0 0 760 300" role="img" aria-label="Our SST-2 fine-tuning run: dev accuracy (blue, left axis) and training loss (orange, right axis, averaged between evaluations) over 6,315 steps."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="250.0" x2="570" y2="250.0"/><text class="t-tick" x="56.0" y="254.0" text-anchor="end">0.80</text><line class="grid" x1="64" y1="176.7" x2="570" y2="176.7"/><text class="t-tick" x="56.0" y="180.7" text-anchor="end">0.85</text><line class="grid" x1="64" y1="103.3" x2="570" y2="103.3"/><text class="t-tick" x="56.0" y="107.3" text-anchor="end">0.90</text><line class="grid" x1="64" y1="30.0" x2="570" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">0.95</text><text class="t-tick" x="578.0" y="254.0" text-anchor="start">0.0</text><text class="t-tick" x="578.0" y="180.7" text-anchor="start">0.2</text><text class="t-tick" x="578.0" y="107.3" text-anchor="start">0.4</text><text class="t-tick" x="578.0" y="34.0" text-anchor="start">0.6</text><line class="base-line" x1="232.7" y1="30" x2="232.7" y2="250"/><line class="base-line" x1="401.3" y1="30" x2="401.3" y2="250"/><text class="t-tick" x="148.3" y="270.0" text-anchor="middle">epoch 1</text><text class="t-tick" x="317.0" y="270.0" text-anchor="middle">epoch 2</text><text class="t-tick" x="485.7" y="270.0" text-anchor="middle">epoch 3</text><polyline class="l2" points="80.8,32.5 97.7,133.1 114.5,150.3 131.3,163.1 148.1,171.3 165.0,173.5 181.8,181.4 198.6,178.3 215.4,185.6 232.3,185.4 249.1,204.1 265.9,207.5 282.7,209.3 299.6,199.8 316.4,205.1 333.2,205.1 350.1,208.0 366.9,207.9 383.7,207.8 400.5,209.3 417.4,222.4 434.2,221.2 451.0,222.9 467.8,221.7 484.7,219.7 501.5,222.6 518.3,227.5 535.1,219.2 552.0,224.2 568.8,221.0 570.0,232.1"/><polyline class="l1" points="80.8,170.3 97.7,121.5 114.5,129.9 131.3,77.8 148.1,71.0 165.0,82.8 181.8,71.0 198.6,77.8 215.4,69.4 232.3,77.8 249.1,60.9 265.9,52.5 282.7,74.4 299.6,64.3 316.4,77.8 333.2,66.0 350.1,67.7 366.9,71.0 383.7,67.7 400.5,74.4 417.4,67.7 434.2,59.3 451.0,62.6 467.8,71.0 484.7,71.0 501.5,64.3 518.3,59.3 535.1,60.9 552.0,64.3 568.8,66.0 570.0,66.0"/><g class="mark"><title>step 210: dev accuracy 0.8544, train loss 0.5933</title><circle class="s1 ring" cx="80.8" cy="170.3" r="3.5"/></g><g class="mark"><title>step 420: dev accuracy 0.8876, train loss 0.3189</title><circle class="s1 ring" cx="97.7" cy="121.5" r="3.5"/></g><g class="mark"><title>step 630: dev accuracy 0.8819, train loss 0.2718</title><circle class="s1 ring" cx="114.5" cy="129.9" r="3.5"/></g><g class="mark"><title>step 840: dev accuracy 0.9174, train loss 0.2369</title><circle class="s1 ring" cx="131.3" cy="77.8" r="3.5"/></g><g class="mark"><title>step 1050: dev accuracy 0.9220, train loss 0.2145</title><circle class="s1 ring" cx="148.1" cy="71.0" r="3.5"/></g><g class="mark"><title>step 1260: dev accuracy 0.9140, train loss 0.2088</title><circle class="s1 ring" cx="165.0" cy="82.8" r="3.5"/></g><g class="mark"><title>step 1470: dev accuracy 0.9220, train loss 0.1871</title><circle class="s1 ring" cx="181.8" cy="71.0" r="3.5"/></g><g class="mark"><title>step 1680: dev accuracy 0.9174, train loss 0.1956</title><circle class="s1 ring" cx="198.6" cy="77.8" r="3.5"/></g><g class="mark"><title>step 1890: dev accuracy 0.9232, train loss 0.1755</title><circle class="s1 ring" cx="215.4" cy="69.4" r="3.5"/></g><g class="mark"><title>step 2100: dev accuracy 0.9174, train loss 0.1761</title><circle class="s1 ring" cx="232.3" cy="77.8" r="3.5"/></g><g class="mark"><title>step 2310: dev accuracy 0.9289, train loss 0.1251</title><circle class="s1 ring" cx="249.1" cy="60.9" r="3.5"/></g><g class="mark"><title>step 2520: dev accuracy 0.9346, train loss 0.1159</title><circle class="s1 ring" cx="265.9" cy="52.5" r="3.5"/></g><g class="mark"><title>step 2730: dev accuracy 0.9197, train loss 0.1110</title><circle class="s1 ring" cx="282.7" cy="74.4" r="3.5"/></g><g class="mark"><title>step 2940: dev accuracy 0.9266, train loss 0.1369</title><circle class="s1 ring" cx="299.6" cy="64.3" r="3.5"/></g><g class="mark"><title>step 3150: dev accuracy 0.9174, train loss 0.1226</title><circle class="s1 ring" cx="316.4" cy="77.8" r="3.5"/></g><g class="mark"><title>step 3360: dev accuracy 0.9255, train loss 0.1224</title><circle class="s1 ring" cx="333.2" cy="66.0" r="3.5"/></g><g class="mark"><title>step 3570: dev accuracy 0.9243, train loss 0.1145</title><circle class="s1 ring" cx="350.1" cy="67.7" r="3.5"/></g><g class="mark"><title>step 3780: dev accuracy 0.9220, train loss 0.1147</title><circle class="s1 ring" cx="366.9" cy="71.0" r="3.5"/></g><g class="mark"><title>step 3990: dev accuracy 0.9243, train loss 0.1150</title><circle class="s1 ring" cx="383.7" cy="67.7" r="3.5"/></g><g class="mark"><title>step 4200: dev accuracy 0.9197, train loss 0.1109</title><circle class="s1 ring" cx="400.5" cy="74.4" r="3.5"/></g><g class="mark"><title>step 4410: dev accuracy 0.9243, train loss 0.0752</title><circle class="s1 ring" cx="417.4" cy="67.7" r="3.5"/></g><g class="mark"><title>step 4620: dev accuracy 0.9300, train loss 0.0785</title><circle class="s1 ring" cx="434.2" cy="59.3" r="3.5"/></g><g class="mark"><title>step 4830: dev accuracy 0.9278, train loss 0.0738</title><circle class="s1 ring" cx="451.0" cy="62.6" r="3.5"/></g><g class="mark"><title>step 5040: dev accuracy 0.9220, train loss 0.0771</title><circle class="s1 ring" cx="467.8" cy="71.0" r="3.5"/></g><g class="mark"><title>step 5250: dev accuracy 0.9220, train loss 0.0826</title><circle class="s1 ring" cx="484.7" cy="71.0" r="3.5"/></g><g class="mark"><title>step 5460: dev accuracy 0.9266, train loss 0.0747</title><circle class="s1 ring" cx="501.5" cy="64.3" r="3.5"/></g><g class="mark"><title>step 5670: dev accuracy 0.9300, train loss 0.0614</title><circle class="s1 ring" cx="518.3" cy="59.3" r="3.5"/></g><g class="mark"><title>step 5880: dev accuracy 0.9289, train loss 0.0839</title><circle class="s1 ring" cx="535.1" cy="60.9" r="3.5"/></g><g class="mark"><title>step 6090: dev accuracy 0.9266, train loss 0.0703</title><circle class="s1 ring" cx="552.0" cy="64.3" r="3.5"/></g><g class="mark"><title>step 6300: dev accuracy 0.9255, train loss 0.0790</title><circle class="s1 ring" cx="568.8" cy="66.0" r="3.5"/></g><g class="mark"><title>step 6315: dev accuracy 0.9255, train loss 0.0487</title><circle class="s1 ring" cx="570.0" cy="66.0" r="3.5"/></g><text class="t-s1" x="610.0" y="70.0" text-anchor="start">dev accuracy 0.9255</text><text class="t-s2" x="610.0" y="236.1" text-anchor="start">train loss 0.049</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">dev accuracy</text><text class="t-tick" x="578.0" y="18.0" text-anchor="start">loss</text></svg><figcaption>Our SST-2 run. Dev accuracy (blue) is above 0.9 by step 840, before the middle of the first epoch; training loss (orange) keeps falling for all three epochs.</figcaption></figure>

**SST-2: 92.55% dev accuracy** (807 of 872 sentences right), after 6,315 steps. Before fine-tuning, with a random $$W$$, the same model scored 49.1%: a coin flip. The paper reports **92.7** for BERT-base on the SST-2 **dev** set (Table 5) and 93.5 on the hidden **test** set (Table 1). Our single run, with one learning rate and no search, lands at 92.55.

During training, dev accuracy touched 93.5% at step 2,520. We report the model at the end of the 3 epochs. To pick the best moment by its dev score would flatter the dev score.

Note how fast it learns: dev accuracy was already 85.4% after the first 210 steps, which is about 10% of one epoch. Almost all of the knowledge was already in the pre-trained weights; fine-tuning only has to connect it to the two labels.

The run took **48 minutes** on the M5 Pro, including 31 evaluations on the dev set. Other work ran at the same time, so treat this as an upper bound. That matches the paper's "a few hours on a GPU" comfortably.

**MRPC** is the opposite kind of task: only 3,668 training pairs. Here we did what the paper did for GLUE and ran all four learning rates from its grid, one run each, keeping everything else fixed:

| Learning rate | MRPC dev accuracy | F1 | Time |
|---|---|---|---|
| 5e-5 | 87.0% (355/408) | 90.9 | 2.7 min |
| 4e-5 | 84.8% (346/408) | 89.5 | 2.7 min |
| 3e-5 | 83.3% (340/408) | 88.6 | 2.7 min |
| 2e-5 | 83.3% (340/408) | 88.5 | 2.8 min |

<figure class="fig"><svg viewBox="0 0 760 206" role="img" aria-label="Our MRPC grid: the same fine-tuning run with each of the paper's four learning rates. Like the paper, we would keep the best one on the dev set."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="40.0" text-anchor="start">MRPC dev accuracy, one run per learning rate</text><text class="t-tick t-strong" x="162.0" y="69.0" text-anchor="end">lr 5e-5</text><g class="mark"><title>5e-5: 87.0%</title><rect class="s1" x="170.0" y="53.0" width="330.6" height="22.0" rx="3"/></g><text class="t-val" x="506.6" y="69.0" text-anchor="start">87.0%</text><text class="t-tick" x="162.0" y="99.0" text-anchor="end">lr 4e-5</text><g class="mark"><title>4e-5: 84.8%</title><rect class="s1" x="170.0" y="83.0" width="322.3" height="22.0" rx="3"/></g><text class="t-val" x="498.3" y="99.0" text-anchor="start">84.8%</text><text class="t-tick" x="162.0" y="129.0" text-anchor="end">lr 3e-5</text><g class="mark"><title>3e-5: 83.3%</title><rect class="s1" x="170.0" y="113.0" width="316.7" height="22.0" rx="3"/></g><text class="t-val" x="492.7" y="129.0" text-anchor="start">83.3%</text><text class="t-tick" x="162.0" y="159.0" text-anchor="end">lr 2e-5</text><g class="mark"><title>2e-5: 83.3%</title><rect class="s1" x="170.0" y="143.0" width="316.7" height="22.0" rx="3"/></g><text class="t-val" x="492.7" y="159.0" text-anchor="start">83.3%</text><text class="t-muted" x="20.0" y="192.0" text-anchor="start">the paper reports 86.7 for BERT-base (Table 5, dev); bars start at 0</text></svg><figcaption>MRPC dev accuracy for each of the paper's four learning rates, one run each with the same seed.</figcaption></figure>

The best learning rate here is **5e-5**, with **87.0%** dev accuracy (355/408) and F1 90.9. The paper reports **86.7** dev accuracy for BERT-base on MRPC (Table 5). Three honest remarks:

- The same job is not even exactly repeatable. Before the grid, we had run the 2e-5 job once with the same seed and got **81.9%** (334/408), against 83.3% in the grid. Arithmetic on the Apple GPU is not bit-for-bit repeatable, and on 408 dev examples one changed answer moves accuracy by 0.25 points. The paper saw a related problem: with another random start, BERT-large was "sometimes unstable on small datasets". Its model-size study reports an average over 5 random restarts.
- The spread between learning rates is large for such a small dataset, which is exactly what Appendix A.3 warns about ("large data sets ... were far less sensitive to hyperparameter choice than small data sets").
- MRPC is lopsided: 68% of its pairs are paraphrases (the GLUE paper notes this), so always answering "yes" already scores about 68% on dev. Before fine-tuning, our random head answered "no" every time and scored 31.6%, the exact mirror image. This is why GLUE reports F1 next to accuracy for MRPC.

> [!TIP] Try it yourself
> Compute the average of the GPT row in the way of the paper: 82.1, 81.4, 70.3, 87.4, 91.3, 45.4, 80.0, 82.3, 56.0. Then count MNLI only once, with the mean of its two numbers. What changes?

<details><summary>The answer</summary>

The nine numbers add up to $$676.2$$, and $$676.2 / 9 = 75.1$$. With MNLI once, $$(82.1 + 81.4)/2 = 81.75$$, and the eight numbers add up to $$594.45$$. The average is $$74.3$$. The way of averaging alone moves the number by 0.8 points.

</details>

> [!TAKEAWAYS] Key takeaways
> - BERT-base averages **79.6** and BERT-large **82.1** on Table 1. GPT has 75.1. These are points, not percent.
> - BERT-base has the size of GPT, so its 4.5 points do not come from size. They can come from both directions, the new training tasks, more text, or smaller differences in the training.
> - The two largest gains of the large model are on small tasks: CoLA (+8.4) and RTE (+3.7). But two other small tasks, MRPC and STS-B, hardly gain.
> - Our own runs: **92.55%** on SST-2 (paper: 92.7) in 48 minutes, and **87.0%** on MRPC (paper: 86.7).
> - On small data, the same job gave 81.9% and 83.3%. One number from one run says little.

## Check yourself

<details><summary>Why did the authors send only one submission for each model?</summary>

The test labels are secret, but the server shows a score. With many tries, one could tune on the test by luck. One try keeps the score honest.

</details>

<details><summary>Our MRPC score is above the number in the paper. Did we do better?</summary>

No. We chose the best of four learning rates, and one answer more or less is 0.25 points. The two results agree within the noise.

</details>

<details><summary>Why is CoLA's 60.5 so much lower than the others?</summary>

It is most likely a Matthews correlation, where 0 means guessing and 1 is perfect. It must not be read like an accuracy.

</details>

A label for a whole text is the easy shape. Next: [how does BERT point at an answer?](bert-finding-the-answer-span.md)

<details>
<summary>Run it yourself</summary>

```bash
pip install torch transformers datasets
python bert_part4_finetune.py sst2        # fine-tune BERT-base on SST-2, a GPU helps
python bert_part4_finetune.py mrpc 5e-5   # MRPC with one learning rate; try the others too
```

<figure><img src="/img/papers/bert/part4-sst2-run.png" alt="Terminal output of the SST-2 fine-tuning run: dev accuracy every few hundred steps and the final result" loading="lazy" /><figcaption>The real log of the SST-2 fine-tuning run (bert_part4_finetune.py sst2).</figcaption></figure>

<figure><img src="/img/papers/bert/part4-mrpc-run.png" alt="Terminal output of the MRPC fine-tuning run with learning rate 5e-5" loading="lazy" /><figcaption>The real log of the best MRPC run (bert_part4_finetune.py mrpc 5e-5).</figcaption></figure>

</details>

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [GLUE](https://arxiv.org/abs/1804.07461) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

