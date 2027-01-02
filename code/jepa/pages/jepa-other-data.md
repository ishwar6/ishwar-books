---
title: "JEPA for Sound, Graphs, Hearts and Brains"
description: "The same recipe on a dozen other kinds of data: what the patch is, what gets hidden, one checked number for each, and where it did not help at all."
date: 2027-01-02
tags: [jepa, self-supervised-learning]
series: "JEPA, From the Ground Up"
group: 8
motif: grid
accent: "#4fd1a1"
---
A doctor tapes ten wires to your chest, arms and legs and records your heart from twelve directions at once. Now cover half a second of **one** of these lines and ask a model to guess it. It can nearly copy the answer, and it learns little. The line beside it shows the same beat at the same moment.

Cover the half second in **all** lines, and the model has to know how this heart beats. Same data, same network, same loss. The only thing that changed is what we hid.

> [!TIP] The whole idea in one minute
> For a new kind of data, JEPA needs two decisions above all: what is a patch, and what do we hide? People have tried it on sound, graphs, 3D points, hearts, brains, satellites, tables and robots.
>
> The evidence is uneven. For sound and for heart recordings it is good. For most fields we show one paper with its own test. For time series, health records and some tables, a fair comparison found no steady gain. A new field is not proof, and a good mask matters more than the name of the method.

## The recipe in three questions

[I-JEPA](jepa-i-jepa.md) cut a picture into squares, hid blocks, and predicted their embeddings. Nothing in that needs a picture. For other data, ask:

1. **What is a patch?** The smallest piece that means something. One pixel is too small, and so is one number of a sound wave.
2. **What do we hide?** Enough, and in such a way that the answer cannot be copied from a neighbour.
3. **What may be lost?** The predictor can only give back what the context can foretell. Is the thing you need of that kind?

{{SK:od_patch|Four kinds of patch. In the heart recording the hidden part is a moment in all leads, because a single hidden lead could nearly be copied.}}

The second question is the heart example. In medicine a **lead** is one direction of the recording. By Einthoven's law, three of them are tied together: lead II is lead I plus lead III. If lead I shows 0.3 and lead II shows 1.0, then lead III must show $$1.0-0.3=0.7$$. Hiding it is an exercise in subtraction.

ECG-JEPA keeps 8 of the 12 leads, because the other four follow from them exactly. The eight that stay are still much alike. So it cuts 10 seconds into 50 moments of 0.2 seconds and hides the same moments in all leads. In one version that is 60 to 70% of the moments.

{{SCENE:jp_g8_leads|An invented heart. First one patch is hidden, and the lead beside it nearly gives the answer away. Then the moment is hidden in all leads, and the model has to work it out from other beats.}}

The same thought gave video its [tube masks](jepa-v-jepa.md): a hole that stays at one place in all frames.

## The table

We opened the paper for each number.

- **AUC** is the chance that a case with the label gets a higher score than one without it: 1 is perfect and 0.5 is guessing.
- **mAP** is the average precision, in percent, averaged over all kinds of sound.

| Data | A patch is | Hidden | One checked number |
|---|---|---|---|
| **Good evidence** | | | |
| Sound | a square of the spectrogram | 75 to 80% of the squares, at random | MJEPA, frozen: 40.9 mAP on AudioSet-20K. Best rival with full training: 42.4 |
| Ultrasound of the heart | a small block of video | blocks of space and time | pumping measure wrong by 5.97 points on average. Pixel targets: 8.15 |
| Heart current (ECG) | 0.2 seconds of one lead | the same moments in all leads | AUC, frozen: 0.912 against 0.882 on PTB-XL, 0.895 against 0.893 on a second set |
| **One example for each field** | | | |
| Graphs | a group of connected nodes | whole groups | PROTEINS 75.68%, rival S2GAE 76.37% |
| 3D points | 32 neighbouring points | several clusters | ModelNet40 93.7% with a linear probe |
| Brain scans (fMRI) | 16 time steps of one region | regions and times | squared error of age 0.501, rival BrainLM 0.612 |
| Laser scans of roads | a cell of the map from above | half of the cells | 46 to 66% fewer GPU hours than a rebuilding rival |
| Satellite pictures | a square of the picture | a quarter of the squares | search score (F1) 76.4, MAE 60.8 |
| Robot actions | the observations to come | the future | Push-T 41% against 34% |
| Crystals | a whole crystal | nothing; the target is a moved and turned copy | share of new, stable crystals, judged by a learned model: 44.9%, MatterGen 29.2% |
| **Mixed, or no gain** | | | |
| Time series | the window to come | the future | average error: 24 of 49 cells better, 25 worse |
| Tables | a cell | cells, columns or blocks | 32 wins, 70 losses and 13 ties in one large test |
| Brain current (EEG) | a moment of one channel | 60% of the encoder's outputs, in blocks | untrained networks as good for half of the models on two tasks |
| Health records | events of a patient | events | three versions, all below the usual method |

Three things in this table are easy to miss.

**"Against what?" decides the number.** A-JEPA for sound reports 38.4 mAP after training the whole network on labels. In 2026 the MJEPA authors tested the same model frozen, and got 18.0. Both are right. The first says that it is a good start for training, the second that its frozen embeddings are weak on this test.

MJEPA has 40.9 frozen, but with 1 billion parameters against 85 million, and with more data. A version with 300 million, trained on AudioSet alone, has 38.9.

**Rivals can be near.** On four of the eight graph sets the older S2GAE or a supervised network is better. For points, the linear score is strong, yet after full training Point2Vec is ahead with 94.7 to 93.8.

**Most of it is the authors' own test.** Other groups have papers on the same fields, with other tasks. Of these exact numbers we found almost no repeat.

{{SK:od_ladder|How we sorted the fields. "Tested well" means strong rivals and more than one test set. It does not yet mean that outsiders repeated it.}}

## Where the idea fits best: a noisy heart scan

Ultrasound pictures are full of grain, called speckle. It says something about the tissue, but its fine pattern is hard to foretell, and most questions about the heart do not need it. This is a case that JEPA was made for.

EchoJEPA (February 2026) made a close comparison. Two networks had the same size, the same 525,000 videos and roughly the same number of training steps. One predicted embeddings, and the other rebuilt pixels. Masks, learning rate and the size of the predictor were not the same, so the target is the main difference but not the only one:

| Frozen network, same judge | Error of the pumping measure, in points | Names the view correctly |
|---|---|---|
| predicts embeddings | **5.97** | **85.5%** |
| rebuilds pixels | 8.15 | 40.4% |

With 1% of the labels, the JEPA names 57.55% of the views, and EchoPrime, trained with text on far more videos, 21.63%. The largest model saw 18 million videos that are not public, so nobody else can repeat that part.

Why would the grain disturb it less? A predictor cannot foretell the fine grain of a hidden block, so the grain can only raise the loss. The shape of the heart wall can be foretold. This is the authors' explanation, and the test does not prove it.

## Where the same force hurts: a small spot in a lung

Now turn the sentence round. **What the context does not foretell, fades.** A small tumour is not foretold by the healthy tissue around it.

> [!PAPER] Drexel et al. (October 2026, preprint) · abstract · page 1
> [![Abstract of the paper on predictability bias in CT scans, with the two drops in skill marked](/img/jepa/papers/g8-ct-predictability.png)](/img/jepa/papers/g8-ct-predictability.png)
>
> **What it says:** the model learned from 113,611 CT scans. In a test on 756 others, prediction lowers the skill "from 0.388 to 0.271 for pathology", but only "from 0.921 to 0.873 for anatomy". The authors call it predictability bias.
>
> **What it means:** skill is the average precision, rescaled so that 0 is guessing and 1 is perfect. The target embeddings still know about the disease. The *predicted* ones know less. Disease loses $$0.117/0.388=30\%$$ of its skill, and anatomy $$0.048/0.921=5\%$$ (our division).

This is not a defeat of the whole model. Its encoder competes with the best ones when it classifies full scans. It is a warning about the predictor: do not use its guess as a stand-in for the scan. [The case against JEPA](jepa-why-it-is-bad.md) returns to this.

## Where a fair test found no gain

**Time series.** Feng and colleagues (September 2026) took nine forecasting networks and eleven data sets. Each network was trained with and without a JEPA stage before, with three seeds.

{{FIG:od_forecast|Each dot is one network on one data set, from the tables of the paper. Right of zero, JEPA lowered the mean absolute error. The best dot is +12.3%, the worst −15.5%. Counting is ours.}}

The count depends on the measure. With the squared error (RMSE) it is 27 better, 21 worse and one equal. Both say the same: it depends on the network.

> [!PAPER] Feng et al. (September 2026) · Table 2 · page 4
> [![Table of four forecasting networks on six traffic data sets, with and without JEPA pretraining, gains in green and losses in red](/img/jepa/papers/g8-time-series-table.png)](/img/jepa/papers/g8-time-series-table.png)
>
> **What it says:** on traffic data, one network gains in five of six cases and another loses in all six (mean absolute error).
>
> **What it means:** the gain belongs to the pair of network and method. A paper that had tested only STGCN would report a success, and one that had tested only ASTGCN a failure. Both would be honest, and both would be wrong in general.

**Tables.** In one test on 147 data sets, a table model with an extra JEPA loss won 32, lost 70 and tied 13 classification tasks. It won 8 and lost 24 tasks with numbers as the answer. It also took 1.66 times as long. This was one run for each side.

An earlier paper, T-JEPA, found gains for several networks, such as 0.827 to 0.866 on the Adult set. Trees still had 0.873 there. On the Higgs set the same simple network fell from 0.681 to 0.517.

**Brain current.** A study of October 2026 put six EEG models, one of them a JEPA, through three simple controls. With frozen networks, untrained ones matched or beat trained ones for half of the models on sleep and emotion. No frozen model beat the energy in five frequency bands on emotion or on imagined movement. Further training on labels helps some of them: one rebuilding model then beats the bands clearly. So the warning is about frozen EEG models in general, and not only about JEPA.

**Health records.** Three versions of JEPA trained without collapse on hospital data, and all three "consistently underperform" the usual game of guessing hidden events. The events in a record are like words: a few choices, and the choice itself is the message. [Text](jepa-text.md) has the same problem.

## Can you tell in advance?

The papers do not give a rule. This is our reading of the table, and it is a guess to test:

| JEPA has a good chance if | It has a poor chance if |
|---|---|
| the signal has much detail that means nothing (speckle, hiss) | nearly every number is chosen and meaningful (a table row) |
| neighbours share a slow cause (a heart, a melody, a scene) | the answer is a rare, local event (a small bleed) |
| there is a natural patch with a place in space or time | columns have no order and no neighbours |
| unlabelled data are plenty | a simple rule already does well (band power, trees) |

If you try it on your own data, copy the controls and not only the method:

1. the same network **without** pretraining,
2. the same network with a **rebuilding** loss,
3. a simple baseline of your field,
4. three seeds or more, and the spread printed.

Few papers in our table do all four.

## Summary

- A new field needs two decisions above all: what is a patch, and what is hidden. A hidden piece that can be copied from a neighbour teaches little.
- Sound and heart recordings have the best evidence. In one close test on ultrasound, predicting embeddings beat rebuilding pixels clearly.
- Graphs, points, satellites, roads, robots and crystals rest mostly on tests by the authors.
- For forecasting, JEPA lowered the mean error in 24 of 49 cells and raised it in 25.
- Health records and a large test on tables found losses. For EEG, untrained networks are often as good.
- What the context cannot foretell fades from the prediction. That can remove grain, and it can remove a tumour.

These numbers, good and bad, are part of a larger balance. First the good side.

## References

1. Teotia et al. (2026). [MJEPA](https://arxiv.org/abs/2606.25225), sound and video. Fei, Fan and Huang (2023). [A-JEPA](https://arxiv.org/abs/2311.15830).
2. Munim et al. (2026). [EchoJEPA](https://arxiv.org/abs/2602.02603), ultrasound of the heart.
3. Kim (2024). [ECG-JEPA](https://arxiv.org/abs/2410.08559). Dong et al. (2024). [Brain-JEPA](https://arxiv.org/abs/2409.19407).
4. Skenderi et al. (2023). [Graph-JEPA](https://arxiv.org/abs/2309.16014). Saito et al. (2024). [Point-JEPA](https://arxiv.org/abs/2404.16432).
5. Zhu et al. (2025). [AD-L-JEPA](https://arxiv.org/abs/2501.04969), laser scans. Choudhury et al. (2025). [REJEPA](https://arxiv.org/abs/2504.03169), satellites.
6. Vujinović and Kovačević (2025). [ACT-JEPA](https://arxiv.org/abs/2501.14622). Liu et al. (2026). [Crys-JEPA](https://arxiv.org/abs/2605.14759).
7. Drexel et al. (2026). [The Predictability Bias of Joint-Embedding Predictive Learning in Medical Imaging](https://arxiv.org/abs/2610.13237).
8. Feng et al. (2026). [Does Joint-Embedding Predictive Architecture Pretraining Help Time Series Forecasting?](https://arxiv.org/abs/2609.31680)
9. Jeon, Cho and Suh (2026). [Tables](https://arxiv.org/abs/2609.25541) and [EEG](https://arxiv.org/abs/2610.32067). Thimonier et al. (2025). [T-JEPA](https://arxiv.org/abs/2410.05016).
10. Gupta, Delaney and Russo (2026). [Are Joint-Embedding Predictive Objectives Effective for Longitudinal EHRs?](https://arxiv.org/abs/2610.29528)
