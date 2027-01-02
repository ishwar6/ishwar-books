---
title: "LeWorldModel: A World Model With Two Loss Terms"
description: "LeWorldModel (2026) learns a world model from raw pixels with two loss terms. Its parts and sizes, the loss, the results, and a test that moved 84% to 14%."
date: 2027-01-02
tags: [jepa, world-models, robotics]
series: "JEPA, From the Ground Up"
group: 7
motif: code
accent: "#4fd1a1"
---

In August 2026 an independent researcher downloaded a published world model and gave it a simple job. A dot must walk from one room to another. The model reached **84%** of the goals. Then the researcher followed an early version of the paper's appendix in place of the code. The weights were the same. The score was **14%**.

Both numbers are true, and this page explains both. The model is **LeWorldModel**, published in March 2026 by Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun and Randall Balestriero. It is the shortest complete recipe for a JEPA world model that we have: pictures in, actions in, two loss terms, one GPU.

Earlier models of this kind paid a price to avoid [collapse](jepa-collapse.md). [DINO-WM](jepa-dino-wm-and-pldm.md) borrowed a frozen encoder. PLDM trained its own encoder, and the version that this paper compares with has seven loss terms and six weights to tune. What is left if you take all of that away?

> [!TIP] The whole idea in one minute
> - One encoder turns each picture into **192 numbers**. One predictor takes these numbers and an action, and guesses the next 192.
> - Loss term 1: the guess must be near the real next embedding. Loss term 2, [SIGReg](jepa-sigreg.md): the cloud of embeddings must look like a round Gaussian cloud. There is no slow copy, no blocked gradient, no decoder and no reward.
> - To act, freeze everything and search for the actions whose imagined end is nearest to the goal.
> - The authors report the best score on two of four tasks. On the easiest task it is the worst of the learned methods, and how you test it matters a great deal.

## The whole model on one page

{{SK:g7_lewm_train|Training. The same encoder sees both pictures. Two numbers go into the loss, and gradients flow back through every part.}}

Follow one picture. It has 224 × 224 pixels in three colours, so 150,528 numbers. A small [Vision Transformer](/papers/vit) cuts it into patches of 14 × 14 pixels. That gives 16 × 16 = 256 patches, and one extra token that sums up the picture, the **[CLS] token**. Only this token leaves the encoder. It passes a small projector and becomes the embedding, a vector of 192 numbers.

Some names: $$x_t$$ is the picture at time $$t$$ and $$f_\theta$$ is the encoder. $$a_t$$ is the action and $$g_\phi$$ is the predictor. (The paper writes $$o_t$$ for the picture and $$z_t$$ for the embedding. We keep $$z$$ for the latent variable, and this model has none.)

$$
s_t = f_\theta(x_t), \qquad \hat s_{t+1} = g_\phi(s_t, a_t)
$$

In words: $$s_t$$ is the embedding of the picture now. $$\hat s_{t+1}$$, with a hat, is the guess of the next embedding. The predictor can also look at a short history. All four released models take three pictures, the present one included.

| Part | What it is | Size |
|---|---|---|
| Encoder $$f_\theta$$ | ViT-Tiny, patch 14, 12 layers, 3 heads, width 192 | about 5M weights |
| Projector | one hidden layer with BatchNorm, after the encoder | 192 numbers out |
| Predictor $$g_\phi$$ | transformer, 6 layers, 16 heads, dropout 0.1, cannot look ahead in time | about 10M weights |
| Second projector | the same kind, after the predictor | 192 numbers out |

An action enters every layer of the predictor as a scale, a shift and a gate for its numbers (AdaLN). All three start at zero, and a closed gate lets the input of a layer pass unchanged. So at the first step of training, the action has no influence.

One detail looks like plumbing and is not. Why is there a projector with BatchNorm? A ViT ends with a LayerNorm, which scales each vector on its own. The authors say that this hinders the anti-collapse term, which has to shape the whole cloud. BatchNorm works across the batch, so the projector gives that term room to move the points.

{{SCENE:jp_g7_frame|One picture becomes one point. The number of values falls from 150,528 to 192. DINO-WM keeps one vector for each of its 196 patches, and LeWorldModel keeps one for the whole picture, so there is far less to compute in each imagined step.}}

## The loss, symbol by symbol

### Term 1: guess the next embedding

$$
\mathcal L_{\text{pred}} = \lVert \hat s_{t+1} - s_{t+1} \rVert_2^2
$$

Subtract the real next embedding from the guess, square each difference, add them up. With two numbers in place of 192: the guess is (0.4, −0.8) and the truth is (0.5, −1.0). The differences are −0.1 and 0.2, and the loss is 0.01 + 0.04 = **0.05**. (The code takes the mean, so it would say 0.025.)

The truth here is not a label. It comes from the same encoder, and the gradient flows into it too. So the encoder can lower this loss in two ways. It can describe the world in a way that is easy to predict. Or it can give every picture the same vector, which the predictor only has to repeat. That is the collapse, and its loss is exactly 0.

### Term 2: keep the cloud round

[SIGReg](jepa-sigreg.md) has its own page, so here is the short form. Take all embeddings of a batch and look at the cloud from many random directions. From each direction you see a shadow, a row of single numbers. Test each shadow against the bell curve.

$$
\text{SIGReg}(S) = \frac1M \sum_{m=1}^{M} T\big(h^{(m)}\big), \qquad h^{(m)} = S\,u^{(m)}
$$

$$S$$ is the table of embeddings, one row for each picture. $$u^{(m)}$$ is a random direction of length 1. $$h^{(m)}$$ is the shadow in that direction. $$M = 1024$$ is the number of directions. $$T$$ is a test from 1983, the Epps–Pulley test. It is 0 for a perfect bell curve and grows when the shadow looks different:

$$
T(h) = \int_{-\infty}^{\infty} e^{-t^2/2}\, \Big| \frac1N \sum_{n=1}^{N} e^{i t h_n} - e^{-t^2/2} \Big|^2 dt
$$

$$N$$ is the number of points, $$h_n$$ is the shadow of point $$n$$, and $$t$$ runs over frequencies. The sum is the "frequency picture" of the shadow. The last term in the bars is the frequency picture of the bell curve. The factor in front makes high frequencies count less.

Now put a collapsed batch in. All points sit at 0, so every $$e^{ith_n}$$ is 1. What remains is

$$
T = \int_{-\infty}^{\infty} e^{-t^2/2}\big(1 - e^{-t^2/2}\big)^2 dt = \sqrt{2\pi}\,\Big(1 - \tfrac{2}{\sqrt2} + \tfrac{1}{\sqrt3}\Big) = 0.409
$$

The released code replaces the integral by a sum over 17 values of $$t$$ from 0 to 3, and gets 0.402. Then it multiplies by the number of points, 128. So a collapsed batch costs **51.5**. A cloud that is truly Gaussian costs about 1 on the same scale.

### Together

$$
\mathcal L = \mathcal L_{\text{pred}} + \lambda\, \text{SIGReg}(S)
$$

$$\lambda$$ is the weight of the anti-collapse term: 0.1 in the paper, 0.09 in the code. With 0.09, a collapse costs 0.09 × 51.5 = 4.6, and a Gaussian cloud only about 0.1.

What could the collapse save? The code takes the mean of the squared errors over the 192 numbers. In a cloud with spread 1, a predictor that always says "the centre of the cloud" has a mean squared error of 1. So the cheat saves at most 1 and costs 4.5 more. It is still possible, and it is now a bad deal.

## Why no slow copy is needed

> [!PAPER] Maes et al. (2026), LeWorldModel, v3 · §3.1 · page 5
> [![The paragraph that says no stop-gradient and no moving average are used](/img/jepa/papers/g7-lewm-noheuristics.png)](/img/jepa/papers/g7-lewm-noheuristics.png)
>
> **What it says:** the model uses no "stop-gradient, exponential moving averages, or additional stabilization heuristics". One weight is left to tune.
>
> **What it means:** [I-JEPA](jepa-i-jepa.md) needs a [slow copy](jepa-the-slow-teacher.md) of the encoder to make its targets. The copy does not make the collapse expensive. A collapsed I-JEPA would still have a loss of zero. The copy changes the **path** of the training, so that in practice the collapse is not reached.
>
> SIGReg changes the **goal** of the training. A collapsed encoder has a high loss, and everybody can read it in the log. In the authors' runs this is enough. The target comes from the same encoder, in the same step, with its gradient switched on. One network less to store, and one schedule less to tune.

This has a practical gain. PLDM must balance six weights, and the authors compare the search for them with a search for one weight by halving the interval. On Push-T they tried six values of $$\lambda$$ from 0.01 to 0.2, and success stayed at 80% or more. At 0.5 it falls sharply.

## Training it

Each training example is a short film: 4 pictures with 4 blocks of actions between and after them. One block holds 5 actions, side by side in one vector, so a step of the model is 5 steps of the world. A batch holds 128 such films.

The data are recordings with actions, 10,000 or 20,000 episodes for each world. There is no reward and no label. Here is the heart of the program, in our notation:

```python
s    = encoder(pictures)                 # (128, 4, 192)
hat  = predictor(s[:, :-1], actions[:, :-1])     # a guess for pictures 2, 3 and 4
pred = ((hat - s[:, 1:])**2).mean()
loss = pred + 0.09 * sigreg(s.transpose(0, 1))   # the cloud of 128 points, for each of the 4 times
```

In training, the predictor always starts from real embeddings. Later, when it plans, it must go on from its own guesses.

The abstract gives the cost: trainable "on a single GPU in a few hours". Versions 1 and 2 of the paper name the card, one NVIDIA L40S. Version 3 does not.

## Acting: now the actions move

{{SK:g7_lewm_speed|The same picture, two ways to keep it. What the predictor must carry decides how long a plan takes.}}

To act, the weights stay fixed. The goal is a picture $$x_g$$, and its embedding is $$s_g = f_\theta(x_g)$$. The model imagines $$H$$ steps, and the cost is the distance between the last imagined embedding and the goal:

$$
E(a_1, \dots, a_H) = \lVert \hat s_H - s_g \rVert_2^2
$$

> [!PAPER] Maes et al. (2026), LeWorldModel, v3 · Figure 4 · page 4
> [![An encoder for the start, a chain of predictors with one action each, a cost against the goal, and a solver that updates the actions](/img/jepa/papers/g7-lewm-plan.png)](/img/jepa/papers/g7-lewm-plan.png)
>
> **What it says:** the start and the goal are encoded, the predictor runs ahead, and a solver changes the actions until the end is near the goal.
>
> **What it means:** look at the dotted arrow at the bottom. In training, the error moves the weights. Here the same kind of error moves the **actions**, and no weight changes. The goal can be any picture of the same world, so nobody has to train again for a new goal.

The search is [CEM](jepa-planning.md): draw 300 plans, keep the best 30, draw new plans around them, repeat. The horizon is 5 steps of the model, so 25 steps of the world. On Push-T the search runs 30 rounds. That is 300 × 30 = 9,000 imagined plans, or 45,000 steps of the predictor. Then the agent carries out the whole plan, 25 steps of the world, before it looks and plans again.

Here the single vector pays. The authors measure 0.98 seconds for one full plan. DINO-WM carries 196 patch vectors through every imagined step, and it needs 47 seconds on their set-up. So LeWorldModel is about 48 times faster than DINO-WM. PLDM also keeps one small vector, and the authors call its speed comparable.

## The results

{{FIG:g7_lewm_results|Success in %, as the authors report it in Figure 6. The bars of DINO-WM are the runs without the position sensors of the robot. A random policy already solves 48% of the cube tasks, and the text says why.}}

In the two rooms a dot must reach a place, often through the door. Reacher is an arm with two joints. In Push-T a dot pushes a T-shaped block to a given place. In the cube task a robot arm moves a cube.

LeWorldModel is first on Push-T (96%) and on Reacher (86%). On the cube, DINO-WM is better, 86% against 74%. And in the two rooms, the easiest world of all, LeWorldModel gets 87% while every other trained method in the figure gets 97% or more.

Be careful with the cube. The test takes its goals from recordings, and often the cube does not move in between. An outside audit found that 38% of the cube goals count as reached before the first action. In the two rooms it is 9%.

The authors offer a possible reason for the weak result in the two rooms. This world has two degrees of freedom: left-right and up-down. SIGReg asks for a cloud that is round in all 192 dimensions. A flat sheet has to bend a lot to come near that. [Why a good prediction can give a bad plan](jepa-good-prediction-bad-plan.md) follows this idea with our own runs.

Three ablations on Push-T are worth remembering:

| Change | Success | What we read in it |
|---|---|---|
| Nothing (three seeds) | 96.0 ± 2.8 | the base |
| A larger predictor (ViT-B in place of ViT-S) | 86.7 ± 3.1 | bigger is not better here |
| Add a loss that draws the picture again | 86.0 ± 7.5 | drawing is not free help |
| No dropout in the predictor | 78 | the small noise matters |

## What the 192 numbers know

The authors freeze the encoder and train small [probes](jepa-i-jepa.md) on the embeddings. On Push-T, a linear probe reads the position of the pushing dot with a correlation of 0.974. For the angle of the block it is 0.902, and a small network reaches 0.990. In the two rooms the position is there with 0.996. So the model that does worst in the two rooms knows very well where the dot is. Hold on to that fact.

The other test is surprise. Play a film, and measure the gap between the predicted and the real next embedding. Then let the dot jump to a random place in the middle of the film.

The error shoots up. The authors find this in all three worlds that they tested ($$p < 0.01$$). When an object only changes its colour, the rise is smaller and not significant.

Some things are weak. In the cube world, the rotation of the cube is hard to read, for DINO-WM and PLDM too. For its yaw angle, even a small network reaches only 0.164 here.

## Where paper and code differ

If you want to rebuild the model, read the code too.

| Item | Paper (v3) | Released code |
|---|---|---|
| Weights in total | about 15M | 18.03M, counted by the reproduction |
| $$\lambda$$ | 0.1 | 0.09 |
| Epochs | 10 | up to 100 |
| Prediction term | a sum in the formula, a mean in the listing | a mean |
| Search rounds outside Push-T | 10 | 30 |
| Pictures seen in the two rooms | 1 | 3 |
| Range of $$t$$ in the test | 0.2 to 4, as an example | 0 to 3, with 17 points |

The fourth row is easy to miss. A sum over 192 numbers is 192 times their mean, so the value of $$\lambda$$ only makes sense with the mean. The reproduction below also found steps that no configuration file names. Pictures and actions are normalised, and the five actions of a block are joined, not added.

## 84% or 14%

> [!PAPER] Singh (2026), an independent reproduction · §1 · page 2
> [![The paragraph that compares the two published test protocols](/img/jepa/papers/g7-repro-protocol.png)](/img/jepa/papers/g7-repro-protocol.png)
>
> **What it says:** the paper's appendix and the released code describe two different tests. On the released weights "these yield 14.0% and 84.0%".
>
> **What it means:** the code picks a goal that lies 25 steps ahead and gives the agent 50 steps. The appendix of the early versions said 100 steps ahead and 150 steps of time. That is a far goal, and the model rarely gets there, even with three times the steps.

In April 2026 the first author called the appendix [a typo](https://github.com/lucas-maes/le-wm/issues/38), and version 3 of the paper, from June, prints the values of the code. So the 87% of the paper belongs to **near goals**. This is no scandal, and it is a lesson: a success rate without the distance to the goal says little.

{{SK:g7_lewm_protocol|The same weights, two tests. In the two rooms, the test decides the score.}}

The reproduction was done by one person with one seed, 50 trips for each number, on this one task. The far test also changes more than the distance. Only 6,056 of the 10,000 recordings are long enough for it. In these, the recorded agent ran out of time.

The researcher's own best model reached 94% (47 of 50) on the near goals. On the far goals it reached 26%. And the least accurate predictor of three was the best there, with 80%. It also saw only one picture at a time, and the others saw three. That is the next puzzle of this section.

## Limits

The authors name four. Planning works only over short distances. The recordings must cover the world well. In a very simple world SIGReg may fit badly. And this recipe needs the actions of every recording, so plain films from the web are not enough.

We add three. SIGReg makes the collapse expensive, and it does not exclude every cheat. If each film has its own background, the encoder can keep only the background. The cloud is then round, the next embedding is easy to guess, and the actions do not matter. [H-JEPA](jepa-hierarchy.md) met this on real robot films. So check that other actions give another future.

All tasks are simulations, each with its own model of its own world. And one vector for a whole picture is cheap, but it must drop something. On tasks with small details, DINO-WM with its 196 patch vectors can have the advantage, as on the cube.

## Summary

- LeWorldModel turns each picture into 192 numbers and predicts the next 192 from an action. The paper counts about 15M weights.
- It has two loss terms: the squared error of the prediction, and SIGReg with one weight $$\lambda$$.
- A collapsed batch costs 51.5 in SIGReg, and a Gaussian one about 1. The authors train without a slow copy and without a blocked gradient.
- A full plan takes 0.98 seconds on the authors' set-up, against 47 seconds for DINO-WM.
- The authors report 96% on Push-T and 86% on Reacher, and only 87% in the two rooms, where the others reach 97% to 100%.
- The embedding knows the position very well, and it is surprised when an object jumps.
- An independent test got 84% for near goals and 14% for far goals with the same weights.

Next, build the smallest possible version yourself, and watch it collapse: [train a world model](jepa-train-a-world-model.md).

## References

- L. Maes, Q. Le Lidec, D. Scieur, Y. LeCun, R. Balestriero, [LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels](https://arxiv.org/abs/2603.19312), March 2026, version 3 of June 2026. Code: [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm).
- J. Sun et al., [INTACT](https://arxiv.org/abs/2607.26056), July 2026, preprint, version 2, page 15: the goals that are reached before the first action.
- J. Singh, [The Evaluation Protocol Determines the Result: An Independent Reproduction of LeWorldModel on TwoRoom](https://arxiv.org/abs/2608.10145), August 2026.
- W. Zhang et al., [H-JEPA](https://arxiv.org/abs/2610.06805), October 2026: the value of SIGReg on exactly Gaussian embeddings (page 20), and the background cheat (page 36).
