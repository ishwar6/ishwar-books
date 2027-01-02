---
title: "DINO-WM and PLDM: Freeze the Eye or Train It?"
description: "Two ways to build a JEPA world model from films and actions: keep a finished image encoder, or train it too. Every loss term, the results, and the price."
date: 2027-01-02
tags: [jepa, world-models, robotics, computer-vision]
series: "JEPA, From the Ground Up"
group: 6
motif: blocks
accent: "#4fd1a1"
---

Four films show an agent in a room. The wall is blue in the first film, green in the second, violet in the third and red in the fourth. You train a network to look at a picture and to predict the next embedding.

The network finds a wonderful trick. It looks only at the **wall**. The wall never changes during a film, so the next embedding is always the same as this one. Perfect prediction! The agent walks through the picture, and the network has not noticed it.

Something like this seems to happen in real training. A team at Meta trained a small world model in two rooms, and trained it again without one term of the loss. The success of the planner fell from **97% to 1%**.

There are two ways out. You can add the term that catches the trick. Or you can use an eye that was finished long before it saw these films.

> [!TIP] The whole idea in one minute
> A JEPA world model has an eye (the encoder) and an imagination (the predictor). **DINO-WM** takes a finished eye, trained on millions of pictures, and freezes it. Almost only the predictor learns, with one simple loss. **PLDM** trains both from the films. This gives a tiny model that fits its world, but it needs four more loss terms, because an eye in training can cheat. Both plan by search: imagine, compare with the goal, choose.

{{SK:dw_two|In short: on the left the eye cannot cheat, because it does not learn. On the right it can, so it is watched.}}

## DINO-WM: borrow the eye

DINO-WM comes from Gaoyue Zhou, Hengkai Pan, Yann LeCun and Lerrel Pinto (November 2024). The eye is DINOv2, an encoder for single photos. It never saw a robot film. Its weights do not move.

It gives no single list for a picture, but one list for each patch: $$14 \times 14 = 196$$ patches with 384 numbers each. This matters, as we will see. The state $$s_t$$ is all 196 lists together.

> [!PAPER] Zhou et al. (2024), DINO-WM · §3 · page 4
> [![The architecture of DINO-WM: DINOv2, a row of predictors with actions, and the planning loss at the end](/img/jepa/papers/g6-dino-wm-architecture.png)](/img/jepa/papers/g6-dino-wm-architecture.png)
>
> **What it says:** from the last pictures, "we optimize the sequence of actions" so that the predicted end comes close to the goal picture. Everything happens in the embedding space. The paper writes z for the embedding, and we write $$s$$.
>
> **What it means:** the blue field is the imagination. DINOv2 works only at its two ends: on the pictures of now and on the picture of the goal. Between them the predictor runs alone. In most tasks one of its steps covers five small actions of the agent, joined to one long list. The dashed orange lines mark the only things that change while it plans: the actions, and with them the last guess.

The predictor is a small transformer with 6 layers and 16 heads, about 19 million numbers. Depending on the task, it sees the last three pictures or only the last one. Each picture may look only at itself and at earlier ones. The action goes through a small network and is attached to every patch. If the robot knows its own pose, that is attached too.

The loss has one term. For each moment, start from the true embeddings and compare the guess with the embedding of the real next picture:

$$
\mathcal L = \big\lVert g_\phi(s_{t-k+1:t},\, a_{t-k+1:t}) - f(o_{t+1}) \big\rVert^2
$$

$$f$$ is the frozen DINOv2, $$o_{t+1}$$ is the next picture, and $$k$$ is the number of pictures in the window. There is no term against [collapse](jepa-collapse.md), because the eye does not learn and so cannot make all pictures equal. (Small networks for the action and the pose of the robot learn too. The formula shows only the picture.)

To plan, DINO-WM uses [CEM and MPC](jepa-planning.md) with the energy $$\lVert \hat s_H - s_g \rVert^2$$. Only the last imagined state counts. No reward appears anywhere.

### What it reached

The authors report success rates over 50 goals. The films show random movements. Only in Push-T, where a stick pushes a block in the form of a T, they are noisy replays of expert demonstrations.

| | Maze | Wall | Reacher | Push-T |
|---|---|---|---|---|
| DINO-WM | 0.98 | 0.96 | 0.92 | 0.90 |
| the same, one list per picture | 0.96 | 0.58 | 0.60 | 0.44 |
| DreamerV3, without reward | 1.00 | 1.00 | 0.64 | 0.30 |

The second row is the best lesson of the paper. It uses the same frozen DINOv2, but only its summary of the picture, one list of 384 numbers. Push-T falls from 0.90 to 0.44. A summary says "a T and a stick". The patches say **where**.

Two warnings belong to this table. DreamerV3 was trained without the reward that it was built for. TD-MPC2 reached 0 on all four tasks in the same test, for the same reason: without reward, its training has lost its teacher. That says nothing about these models in their own game.

{{FIG:dw_data|How DINO-WM learns Push-T with more films, from table 5 of the paper. This is a separate test, so it ends at 0.92 and not at the 0.90 above. The step from 10,000 to 18,500 films brings only four points.}}

And the price: 196 lists are a lot to imagine. One plan took 53 seconds on an A6000 graphics card (100 plans, 10 rounds). One step of the model alone is fast: 0.014 seconds for 32 pictures at once. It is the search that costs.

## PLDM: train the eye too

PLDM ("planning with a latent dynamics model") is by Vlad Sobal, Wancong Zhang and colleagues, also with Yann LeCun (February 2025). Encoder and predictor start from zero and learn together from the same films. The model for two rooms has 2.2 million numbers in total. It was trained on one older V100 card in at most a day.

> [!PAPER] Sobal et al. (2025), PLDM · §1 · page 2
> [![Overview of the PLDM study with a small diagram of the model on the right](/img/jepa/papers/g6-pldm-overview.png)](/img/jepa/papers/g6-pldm-overview.png)
>
> **What it says:** six methods learn from "offline reward-free trajectories", on 23 datasets, and are tested on six kinds of generalisation. (In this figure, s is the picture and z the embedding.)
>
> **What it means:** look at the small drawing on the right. Two green encoders, one blue predictor, and two red boxes. "Similarity" pulls the guess to the truth. "Feature diversity" keeps the embeddings apart. That second box is where the work is hidden.

### The first term: predict

The model starts with the real first picture and then runs on its own guesses, for 16 steps in the published settings:

$$
\mathcal L_{\text{sim}} = \sum_{t=1}^{H} \frac1N \sum_{b=1}^{N} \big\lVert \hat s_{t,b} - s_{t,b} \big\rVert^2
$$

$$N$$ is the number of films in the batch and $$b$$ counts them. $$H$$ is the number of steps. (With several predictors, the paper adds up their losses.) Alone, this term is happy when all embeddings are the same.

### Two old friends: variance and covariance

They come from [VICReg](jepa-vicreg.md), which explains them slowly. Here they are applied to each moment $$t$$ separately:

$$
\mathcal L_{\text{var}} = \frac{1}{Hd} \sum_{t,j} \max\!\Big(0,\; \gamma - \sqrt{\mathrm{Var}(s_{t,:,j}) + \epsilon}\Big)
$$

$$
\mathcal L_{\text{cov}} = \frac1H \sum_t \frac1d \sum_{i \ne j} \big[C(s_t)\big]_{ij}^2
$$

The first says: in every one of the $$d$$ numbers, the spread over the batch must be **at least** $$\gamma$$. The second says: no two numbers may rise and fall together. $$C$$ is the table of covariances, and $$\epsilon$$ a tiny number for safety.

### Two new ones: smoothness and inverse dynamics

$$
\mathcal L_{\text{smooth}} = \sum_t \frac1N \sum_b \lVert s_{t,b} - s_{t+1,b} \rVert^2
$$

$$
\mathcal L_{\text{IDM}} = \sum_t \frac1N \sum_b \big\lVert a_{t,b} - q(s_{t,b}, s_{t+1,b}) \big\rVert^2
$$

The smoothness term keeps neighbours in time close together, so that the way through the space has no jumps. (The paper calls it "time-sim".)

The last term asks a small network $$q$$: here are two embeddings, which **action** lies between them? This is called **inverse dynamics**. An eye that ignores the agent has little to answer with. The full loss adds everything up, with four weights:

$$
\mathcal L = \mathcal L_{\text{sim}} + \alpha \mathcal L_{\text{var}} + \beta \mathcal L_{\text{cov}} + \delta \mathcal L_{\text{smooth}} + \omega \mathcal L_{\text{IDM}}
$$

## The lazy eye, calculated

Back to the four films. Let the lazy eye give two numbers for the colour of the wall: $$(1,1)$$, $$(1,-1)$$, $$(-1,1)$$ and $$(-1,-1)$$. In each film the agent takes two steps: one to the right (+1) and one to the left (−1). In the blue and the violet film right comes first, in the other two left. Now check the terms, with $$\gamma = 1$$ and the average over the two steps.

- **Prediction:** the embedding never changes, so "the same again" is always right. Loss **0**.
- **Variance:** each number takes the values 1, 1, −1, −1. Its variance (with $$N-1$$) is $$4/3$$, its spread 1.155. That is more than 1. Loss **0**.
- **Covariance:** multiply the two numbers of each film: 1, −1, −1, 1. The sum is zero. Loss **0**.
- **Smoothness:** nothing moves. Loss **0**.
- **Inverse dynamics:** right or left? Within a film the two embeddings are the same at both steps, so the answer is the same too. The best one is the average, 0, and the real actions are ±1. Loss **1**.

Four terms give full marks to an eye that is blind for everything we care about. Notice that this is not the usual collapse. The embeddings are spread out nicely. They only describe the wrong thing.

There is a second way to catch it. Ask for spread **along the film** as well. Our lazy eye has none, so it pays 0.99 of at most 1. The PLDM paper says in one sentence that it does this, but its printed formula does not show it. The [published code](https://github.com/vladisai/PLDM) has it as an extra term.

{{SCENE:jp_g6_eyes|Left: four films with a moving agent. Right: where the eye puts them. The eye for the wall gives four points that stand still. The eye for the agent moves with every action. The panel shows all five terms.}}

{{SK:dw_lazy|In short: whatever stays the same is easy to predict. So a predictor alone rewards an eye for what stays the same.}}

Does it matter in real training? Here are two measurements, and they differ.

{{FIG:dw_ablation|PLDM with one term switched off, from page 20 of the paper (its authors' runs). Variance and covariance are vital in both worlds. Inverse dynamics matters in the mazes. For the two rooms both numbers are the same, and the text below says why that is unclear.}}

> [!PAPER] Terver et al. (2026), EB-JEPA · §5 · page 8
> [![Table 4 of EB-JEPA: planners and loss terms in two rooms with a random wall](/img/jepa/papers/g6-eb-jepa-ablation.png)](/img/jepa/papers/g6-eb-jepa-ablation.png)
>
> **What it says:** EB-JEPA is a small open library for JEPAs, with a model of the same five terms. Without inverse dynamics (IDM) the success is "1 ± 1%". All terms together give 97 ± 2%.
>
> **What it means:** look at the title, "randomized wall positions". Here every film has its own wall, which stays the same during the film, like our blue, green, violet and red. The authors speak of "spurious correlations". They did not show what the failed eye sees, so the lazy eye is the likely story, not a proven one.

And why no loss at all in PLDM's two rooms? Here the paper does not fit together. Its table of settings gives inverse dynamics the weight 0 in the two rooms, so perhaps nothing was switched off. The published code gives it the weight 1.072. Our own reading adds two more reasons: the paper mentions no changing walls there, and the spread along the film may already do the job.

### What PLDM reached

In two rooms, with good films, PLDM reached 97.8%. Three other methods were as good. Then the authors removed every film in which the agent passes the door. Now PLDM fell to 34.4 ± 2.7%, while two methods from reinforcement learning stayed at about 100%. What no film shows, this model hardly learns.

The model won elsewhere. Trained in 5 to 40 mazes and tested in new ones, it was the best of the six. And it could take a new task without training. With the sign of the energy turned around, the agent **ran away** from a chaser instead of going to it.

For planning it uses MPPI, and the energy adds up the distance to the goal over all steps. In the two rooms there is a clever extra: five predictors run side by side, and where they disagree, the energy goes up. So the agent avoids places that its model does not know. In the mazes there was only one predictor. All tests are in navigation, and the authors name that as a limit.

## Which one should you take?

| | DINO-WM | PLDM |
|---|---|---|
| The eye | DINOv2, frozen | small, trained from zero |
| Loss | 1 term | 5 printed terms, 4 weights to tune |
| What learns | about 19 million numbers | 2.2 million (two rooms) |
| State | 196 lists of 384 numbers | compact, made for this world |
| Against collapse of the eye | not needed | needed, or 98% becomes 13% |
| Needs | films with actions, 1,000 to 18,500 | films with actions, 3 million steps in two rooms |
| Sees | what matters in photos | what matters in these films |
| Weak point | slow plans, details that DINOv2 ignores | training that can fail quietly |

The rows come from two papers with different tasks. The table compares the recipes, not the scores.

A third recipe tries to have both: [LeWorldModel](jepa-leworldmodel.md) trains the eye from pixels with only two terms.

## What really drives the success?

If a model plans well, which part was it? Basile Terver and colleagues, among them LeCun, took the frozen recipe apart (December 2025, journal version May 2026). They changed **one thing at a time**, in simulators and on robot films. What they found:

| Part | Finding |
|---|---|
| Memory in training | from 1 to 2 pictures is the big jump. Their reason: speed becomes visible. Best: 3 in simulation, 5 on real robot films |
| Eye | DINO (photos) beats V-JEPA (video) here. Their reason: finer borders of objects |
| Rollout in training | add the losses of 1 and 2 steps in simulation, of 1 to 6 steps on real films |
| Pose of the robot | helps, if it is known |
| How the action enters | small differences. Best on average: it scales the layers of the network (AdaLN) |
| Size | a bigger model helps on real films, not in simple simulators |
| Planner | CEM with squared distance is best overall |

With the best choices, they report 78.8% on the wall task against 64.1% for DINO-WM in the same test. On Push-T it is 70.2% against 66.0%. These are means of three seeds. For the real arm there is no success rate: a score compares the planned actions with the recorded ones, with 80 as the best value. There it is 48.2 against 39.4.

You may have noticed that DINO-WM has 66.0 on Push-T here and 90 in its own paper. Both can be right. In its own paper, DINO-WM looks again and plans anew on the way. In the study, one plan must do for all 30 steps of Push-T. **Compare success rates only if the rules of the test are the same.**

The most useful sentence of the study is a sober one. Models that imagine many steps faithfully do not always plan well. [A later page](jepa-good-prediction-bad-plan.md) is about this gap.

## Two cousins

**Causal-JEPA** (ICML 2026) asks whether 196 patches are needed at all. It cuts the picture into a few **objects** and hides the history of whole objects during training, except for their first moment. So the model must guess one thing from the others: if the T moved, something pushed it. In its Push-T test, the patches reached 91.33%. Object lists without hiding reached 76.00%, and with hiding 88.67%. The predictor then reads about 1% of the numbers, and 50 tasks took 673 seconds instead of 5,763.

The name promises more than the paper: the authors say that they do not claim to find true causes.

**Navigation World Models** (December 2024) are the cousin that **draws**. A diffusion model with up to a billion numbers makes the next view from the past views and a movement. It plans with CEM too. But it turns its guess back into a picture, and compares this with the goal picture. It can be looked at, and its mistakes as well: in unknown places it slowly drifts to scenes that look like its training films. It is not a JEPA, even if LeCun is among the authors.

## Limits

- Both recipes need films **with actions**. Most videos in the world have none.
- Both need a goal that can be encoded, usually a picture. "Make tea" is not a picture.
- Both give one answer for the future. If two futures are possible, the squared error takes the [average](jepa-world-models.md).
- Most tests are simulators with simple pictures. A success in a maze is not a success in a kitchen.

## Summary

- DINO-WM freezes DINOv2 and trains a predictor, with one loss term. The eye cannot collapse.
- Patches beat a summary: 0.90 against 0.44 on Push-T with the same eye.
- PLDM trains eye and predictor together. It adds variance, covariance, smoothness and inverse dynamics to the prediction.
- An eye that sees only the wall gets 0 in four of the five printed terms. "Which action was it?" gives it a loss of 1.
- Without inverse dynamics, EB-JEPA fell from 97% to 1% with random walls. PLDM fell from 98.7% to 75.5% in its mazes.
- PLDM was best in new mazes, and weak when no film showed the door (34%).
- The study of the parts: two pictures instead of one, an eye with fine borders, a few steps of rollout, and CEM.

So far the agents lived in small drawn worlds. Next comes [a real arm, in a room that it never saw](jepa-robots.md).

## References

- Zhou, Pan, LeCun and Pinto (2024), [DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning](https://arxiv.org/abs/2411.04983). [Code](https://github.com/gaoyuezhou/dino_wm).
- Sobal, Zhang et al. (2025), [Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models](https://arxiv.org/abs/2502.14819) (PLDM). [Code](https://github.com/vladisai/PLDM).
- Terver et al. (2026), [A Lightweight Library for Energy-Based Joint-Embedding Predictive Architectures](https://arxiv.org/abs/2602.03604) (EB-JEPA). [Code](https://github.com/facebookresearch/eb_jepa).
- Terver et al. (2025), [What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?](https://arxiv.org/abs/2512.24497) [Code](https://github.com/facebookresearch/jepa-wms).
- Nam et al. (2026), [Causal-JEPA](https://arxiv.org/abs/2602.11389).
- Bar et al. (2024), [Navigation World Models](https://arxiv.org/abs/2412.03572).
- Our calculation of the five terms: `code/jepa/g6_examples.py`.
