---
title: "Start Here: JEPA Models, Papers and a First Month"
description: "Which JEPA models you can download today, with licence and size, the order to read the papers in, four small projects, and a checklist for your own."
date: 2027-01-02
tags: [jepa, self-supervised-learning, world-models]
series: "JEPA, From the Ground Up"
group: 3
motif: blocks
accent: "#4fd1a1"
---

One of the smallest useful world models is a file of 72 MB. That is less than many phone apps. The recordings that it learned from are another matter: 13 GB, compressed, for one game in which a dot pushes a T-shaped block.

This is a good picture of the field at the start of 2027. The models are small enough for a single person. The work is in the data, the training and above all in the checking. So this page answers one question: **what do you do on Monday?**

> [!TIP] The whole idea in one minute
> - For work that may become a product, start with **V-JEPA 2** (MIT, with some Apache files) or **LeWorldModel** (MIT). The older I-JEPA and V-JEPA do not allow commercial use.
> - Read five papers first, and in an order that follows the problems and not the dates.
> - Do four small projects: break a toy, train a small model, probe a large one, plan with a tiny one.
> - Before you believe your own JEPA, ask five questions. The first two need no labels at all.

## What you can download

We opened every licence and every file list again on 2 January 2027. Licences change, so open them once more before you build on them.

### Code

| Repository | What it is | Licence |
|---|---|---|
| [facebookresearch/eb_jepa](https://github.com/facebookresearch/eb_jepa) | small teaching library: images, video, planning | Apache 2.0 |
| [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) | V-JEPA 2, 2-AC and 2.1 | MIT, three files Apache 2.0 |
| [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) | LeWorldModel, trained from pixels | MIT |
| [galilai-group/stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) | environments and planners for world models | MIT |
| [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm) | world model on frozen DINO features | MIT |
| [vladisai/PLDM](https://github.com/vladisai/PLDM) | planning from data without rewards | MIT |
| [facebookresearch/ijepa](https://github.com/facebookresearch/ijepa) | I-JEPA, archived | CC BY-NC 4.0 |
| [facebookresearch/jepa](https://github.com/facebookresearch/jepa) | the first V-JEPA | CC BY-NC 4.0 |
| [facebookresearch/jepa-wms](https://github.com/facebookresearch/jepa-wms) | the large comparison of world models | CC BY-NC 4.0 |
| [galilai-group/lejepa](https://github.com/galilai-group/lejepa) | LeJEPA and SIGReg | **not clear** |

NC means non-commercial: no use that aims at commercial advantage or money, even if the product itself is free. If you share the work, name the authors and the licence.

The last row needs a word. The licence file of the LeJEPA repository says CC BY-NC 4.0, and the package file `pyproject.toml` in the same repository says MIT. A user asked about it on 24 December 2026, and the question is still open. Until somebody answers, treat it as non-commercial. The [formula of SIGReg](jepa-sigreg.md) is free, and it is about 15 lines to write yourself.

### Weights

| Model | Numbers in the file | Size | Licence |
|---|---|---|---|
| LeWorldModel, one game | 18 million | 72 MB | MIT |
| V-JEPA 2, ViT-L | 326 million | 1.3 GB | MIT |
| V-JEPA 2, ViT-H | 654 million | 2.6 GB | MIT |
| V-JEPA 2, ViT-g | 1.03 billion | 4.1 GB | Apache 2.0 |
| V-JEPA 2.1, base | 80 million in the encoder | 1.7 GB | MIT repository |
| I-JEPA, ViT-H/14 | 631 million | 2.5 GB | CC BY-NC 4.0 |
| I-JEPA, ViT-g/16 | 1.01 billion | 4.0 GB | CC BY-NC 4.0 |

Three notes. The V-JEPA 2 files on Hugging Face hold the encoder **and** the predictor. The V-JEPA 2.1 files are training checkpoints, much larger than the encoder alone. The large model has 5.2 GB and the largest 30.2 GB. And for these 2.1 files we found no separate licence, only the one of the repository.

We found no official code or weights for VL-JEPA, the model with language.

### What hardware?

There is a rule of thumb that needs no table. Half precision takes 2 bytes for each number. So 300 million numbers need 0.6 GB, and one billion need 2 GB. This is for the weights only. Video adds much more, because 64 frames become thousands of tokens.

- **A laptop** is enough for every toy in this section. LeWorldModel's 18 million numbers fit too, but its evaluation script asks for CUDA, so you must change the code first. We did not test the official repositories on Apple chips. One trap is known: the README of V-JEPA 2 says that its video reader `decord` does not support macOS.
- **One gaming GPU** is enough to read features out of a ViT-L, clip by clip.
- **One data centre GPU** is what EB-JEPA has in mind. Its README says "up to a few hours on a single GPU card", and its settings are tuned for an H100. On an older card, make the batch smaller.
- **Training a large video JEPA** is not a job for one person. Use the weights.

## In which order to read

By date, you would read many papers that do nearly the same thing. By problem, five papers carry most of the story.

1. **I-JEPA** (2023), [2301.08243](https://arxiv.org/abs/2301.08243). The idea in its cleanest form: hide parts of a picture and predict their embeddings. Read the method and the ablation of the masks. Our pages: [the method](jepa-i-jepa.md) and [the results](jepa-i-jepa-results.md).
2. **VICReg** (2021), [2105.04906](https://arxiv.org/abs/2105.04906). Why the embeddings collapse, and a loss with one term for agreement and two against collapse and repetition. Older than I-JEPA, but easier to value after it. [Our page](jepa-vicreg.md).
3. **LeJEPA** (2025), [2511.08544](https://arxiv.org/abs/2511.08544). One loss in place of the tricks. Read it together with one critic, for example [2611.31216](https://arxiv.org/abs/2611.31216). [Our page](jepa-lejepa-tested.md).
4. **V-JEPA 2** (2025), [2506.09985](https://arxiv.org/abs/2506.09985). From video to a robot arm. [Our page](jepa-v-jepa-2.md).
5. **LeWorldModel** (2026), [2603.19312](https://arxiv.org/abs/2603.19312). A small world model that learns from pixels and recorded actions, without a pretrained encoder. [Our page](jepa-leworldmodel.md).

Then take the cold shower. [The Planning Limits of Latent World Models](https://arxiv.org/abs/2609.39235) and [One-Step Prediction Fidelity Is a Poor Proxy](https://arxiv.org/abs/2610.19375) show where the good numbers end. We discuss both in [Good prediction, bad plan](jepa-good-prediction-bad-plan.md).

While you read, keep the code open next to the paper, because they do not always agree. The I-JEPA paper describes a squared error, and the code uses the smooth L1 loss. The LeWorldModel paper speaks of about 15 million numbers, and the released model has 18 million.

## A first month

Four projects, one for each week. Each one is small, and each one ends with a table that you made yourself.

{{SK:g3_month|Four weeks, from a toy on a laptop to a plan in a world model.}}

### Week 1: break a toy

Build the smallest JEPA that can fail. Take a few random numbers, and add fresh noise twice: these are the two views. Add an encoder with two layers, and the agreement as the only loss. Watch the loss go towards zero and the spread go with it. This is the [collapse](jepa-collapse.md), and seeing it happen on your own screen is worth more than any proof.

Then try the cures, each in a run of its own. Take the [variance and covariance terms](jepa-vicreg.md), then [SIGReg](jepa-sigreg.md), then a [slow teacher](jepa-the-slow-teacher.md) with a blocked gradient. The teacher needs care: in our toy, one that followed too fast collapsed as well. Log three numbers at every step: the loss, the spread, the effective rank.

**You are done when** you can make the same network collapse or stay healthy, from the same start, by changing one number. No GPU is needed.

### Week 2: train a small one

Take EB-JEPA and its CIFAR-10 example. The authors report 91% with a linear probe after 300 epochs, with a ResNet-18. Do not start by chasing this number. Use the settings file `sigreg.yaml` with 30 epochs, and set its weight `loss.lmbd` to 0.1, 1, 10 and 100. (This weight is scaled differently from our λ, so do not compare the two.)

One warning: the script measures on the test pictures of CIFAR-10. If you choose the weight there, you tune on the test. Keep 5,000 training pictures aside for the choice.

> [!PAPER] Terver et al. (2026), EB-JEPA · Figure 1 · page 2
> [![Figure 1 of EB-JEPA: four diagrams of an image JEPA, a video JEPA, a video JEPA with actions, and planning](/img/jepa/papers/g3-ebjepa.png)](/img/jepa/papers/g3-ebjepa.png)
>
> **What it says:** the library has "self-contained implementations" of a JEPA for images, for video and for planning with actions.
>
> **What it means:** the four drawings are also a learning path. In (a) two views of one image must agree. In (b) time enters, and a predictor guesses the next embedding. In (c) the predictor also hears the action. In (d) nothing is trained any more: the actions themselves are searched, so that the embeddings come near the goal. The drawing compares only the last one. The formula in the paper adds up all steps, and that worked better: 97% against 89%. The paper writes z for an embedding, and we write s.

The table in the paper shows why the weight matters. With SIGReg, the best weight gave 90.9% and the worst one 27.2%. With the VICReg terms, one bad setting gave 10.0%, which is no better than guessing among ten classes.

**You are done when** you have your own curve of accuracy against this weight, with three seeds for each point. If you prefer to write the training yourself, follow [Train your own](jepa-train-your-own.md).

### Week 3: probe a big one

Download V-JEPA 2 with the ViT-L. Take a hundred short clips of your own, in two classes that interest you: door opens or door closes, full cup or empty cup. The encoder returns thousands of token embeddings for a clip, 8,192 with 64 frames. Average them into one vector of 1,024 numbers. Train a linear probe on half of the clips and test it on the other half. Clips from the same recording must stay in the same half.

Two comparisons make this a real experiment. First, do the same with a single frame, repeated to the full length. If the score is equal, you have found no sign that your task needs video. Second, shuffle the frames. If the score stays, your probe does not need the order.

With 50 test clips, one clip is 2 points. So repeat the split several times before you believe a small difference.

**You are done when** you can name one thing that the probe can read from the features and one thing that it cannot.

### Week 4: plan with a tiny one

Take the released LeWorldModel for Push-T or for Two Rooms. Let it [plan](jepa-planning.md): try many action sequences in the model, keep the best, act, and repeat.

Two traps wait here. The evaluation script uses **random actions** unless you name a checkpoint with `policy=`. And an [open issue](https://github.com/lucas-maes/le-wm/issues/95) reports that the conversion of the released weights fails. So check in the log that your model is really loaded, and run the random actions too, as your baseline.

Plan for the disk before you plan with the model. The weights have 72 MB, but the recordings have 13.1 GB for Push-T and 3.4 GB for Two Rooms, both compressed. Two Rooms is the kinder start.

The goal is a later frame of the same recording, 25 steps ahead by default, and the plan may take 50 steps. Keep the 50 and move the goal to 50, 75 and 100. Write down the success rate each time, and the one-step prediction error once.

An independent test on Two Rooms, a preprint from August 2026, shows what may come. The released model reached 84% at 25 steps and 12% at 100. It was the same model with the same one-step error, which was clearly better than assuming no motion.

**You are done when** you have this curve, with at least 50 trials for each distance. Ten trials are too few: with 8 successes out of 10, the 95% interval for the true rate goes from 44% to 97%. With 40 out of 50 it goes from 66% to 90%.

## Has your JEPA learned something?

A falling loss says very little. We have a small example from [our own runs](jepa-lejepa-tested.md). Networks trained with agreement only reached a loss of 0.000007, the mean of three seeds. It looks wonderful. Their features were **worse** than before training: 26% of the test images right, against 29%.

{{SK:g3_checks|Five questions in this order. Each "no" tells you where to look before you claim anything.}}

1. **Is the spread far from zero?** Log the standard deviation of each embedding number over a batch, and compare it with the start and with the target of your loss. In our collapsed runs it fell from 0.07 to 0.004, where a healthy run has 1.
2. **Are many directions in use?** Log the [effective rank](jepa-collapse.md) too, and never one without the other. Our collapsed projector output had an effective rank of 61 out of 64. The rank ignores the scale, so it praised a cloud that had shrunk to a dot.
3. **Is it better than an untrained network?** A random convolutional network is not useless. In our runs it got 29% on CIFAR-10 with a k-NN probe, where guessing gives 10%.
4. **Is it better than raw pixels?** With the same probe, tiny 8 by 8 pictures gave 38.8%. A network below this may have learned something, but for this task you do not need it yet. For video prediction, the matching test is to copy the last frame. For planning, it is random actions.
5. **Do three seeds agree?** One good run is a story. Three runs are a hint.

Five times yes is no proof either. The model can still use a shortcut, or the test data can leak into the training.

Then four habits for the comparison with others:

- **Measure the backbone, not only the projector.** The loss works on the projector, and you will use the backbone. One can be healthy while the other is not.
- **Never mix frozen and fine-tuned scores** in one column.
- **Never compare across probes.** A linear, an attentive and a k-NN probe give three different numbers for the same features.
- **Write down what the task needs.** A model that reads digits well may have thrown away their colour. That is fine, until the task asks for the colour.

## If you have only one evening

Copy the code from the [SIGReg page](jepa-sigreg.md) and give it clouds: a ring, a line, two lumps. Then give it embeddings from any model that you have at hand. You will look at embeddings with other eyes afterwards.

## Summary

- For products, V-JEPA 2 and LeWorldModel have open licences. I-JEPA, V-JEPA and JEPA-WMs are non-commercial. The licence of the LeJEPA repository contradicts itself.
- Most weights are small, from 72 MB to a few GB. The data sets and the video tokens are the heavy part.
- Read I-JEPA, VICReg, LeJEPA with a critic, V-JEPA 2 and LeWorldModel, in this order.
- Four weeks: break a toy, train on CIFAR-10, probe a large model with your own clips, plan and find the distance where it fails.
- Check the spread and the rank together, and compare with an untrained network and with raw pixels. Use three seeds.

What is left is revision: [the maths of learning](jepa-the-maths-of-learning.md) collects every formula from the first half of this section.

## References

- Mahmoud Assran and others (2023). [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243).
- Adrien Bardes, Jean Ponce and Yann LeCun (2021). [VICReg](https://arxiv.org/abs/2105.04906).
- Randall Balestriero and Yann LeCun (2025). [LeJEPA](https://arxiv.org/abs/2511.08544), and [issue 55 about its licence](https://github.com/galilai-group/lejepa/issues/55).
- Mahmoud Assran and others (2025). [V-JEPA 2](https://arxiv.org/abs/2506.09985).
- Lucas Maes and others (2026). [LeWorldModel](https://arxiv.org/abs/2603.19312). [Weights and data](https://huggingface.co/collections/quentinll/lewm).
- Joyjeet Singh (2026). [The Evaluation Protocol Determines the Result: An Independent Reproduction of LeWorldModel on TwoRoom](https://arxiv.org/abs/2608.10145). Preprint, August 2026, table 3.
- Basile Terver and others (2026). [A Lightweight Library for Energy-Based Joint-Embedding Predictive Architectures](https://arxiv.org/abs/2602.03604). Version 3, tables 1 and 2.
- V-JEPA 2 on Hugging Face: [ViT-L](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256), [ViT-H](https://huggingface.co/facebook/vjepa2-vith-fpc64-256), [ViT-g](https://huggingface.co/facebook/vjepa2-vitg-fpc64-256). I-JEPA: [ViT-H/14](https://huggingface.co/facebook/ijepa_vith14_1k).
