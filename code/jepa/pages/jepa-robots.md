---
title: "V-JEPA 2-AC: A Robot Arm That Plans in Embedding Space"
description: "How 62 hours of robot video turned a video model into a planner for a real arm: the two losses, the search, the success table and everything behind the 80%."
date: 2027-01-02
tags: [jepa, world-models, robotics, computer-vision]
series: "JEPA, From the Ground Up"
group: 6
motif: blocks
accent: "#4fd1a1"
---

A robot arm stands in a laboratory that it has never seen. Somebody puts a cup on the table and shows the arm, in photos, where the cup should go. The arm has no reward and no instructions. It picks up the cup and sets it down at the right place.

In June 2025, Meta reported that this works in **80%** of the trials. In April 2026, a second paper, partly by the same people, tested the same kind of model on the same kind of task. It reported **0%**, in 50 trials.

Both numbers are honest. In the first test the arm got three photos: the cup in the hand, the cup near the target, the cup in place. In the second it got only the last one. This page explains why two photos matter so much.

> [!TIP] The whole idea in one minute
> **V-JEPA 2-AC** takes the video encoder V-JEPA 2, freezes it, and trains a new predictor on less than 62 hours of robot films. The predictor learns one thing: if the arm moves like this, how does the embedding of the picture change? To act, the robot imagines 800 movements and compares each result with the embedding of the goal photo. It tries again near the best ten, ten times over, does their average, and looks again. In the robot tests it looked only **one step ahead**. So it gets stuck where the way first leads away from the goal, and there a person supplied photos in between.

## An eye that is ready, and a new predictor

The eye is the ViT-g encoder of [V-JEPA 2](jepa-v-jepa-2.md), trained on a collection of more than a million hours of video. Remember this when you read "only 62 hours": that number counts only the second school. The eye does not change any more.

The films come from Droid, an open collection of a robot arm that people steered by hand. The team took only films of at least 4 seconds, from the left camera. That is about 23,000 films, including failed attempts. Droid also notes the task and whether it worked, but the training ignores that. The films are cut to 16 pictures, 4 per second. (The public settings file says 8 pictures.)

{{SK:rb_tokens|In short: each moment is 258 pieces. The predictor reads the past and the present, and writes the next picture as embeddings.}}

At every moment $$t$$ the predictor gets three things:

- **The picture**, as $$s_t$$: $$16 \times 16 = 256$$ patches with 1,408 numbers each.
- **The pose** $$p_t$$ of the hand, 7 numbers: three for the place, three for the angles, one for the gripper.
- **The action** $$a_t$$, 7 numbers: how the pose changes until the next moment.

The predictor is a transformer with about 300 million numbers, 24 layers, 16 heads and a width of 1,024. Its attention is causal by blocks: a patch sees all pieces of its own moment and of earlier ones, never a later one. (The paper writes z for our $$s$$ and s for our $$p$$.)

## Two losses: with the answer, and without it

> [!PAPER] Assran et al. (2025), V-JEPA 2 · §3 · page 10
> [![Training of V-JEPA 2-AC: teacher forcing on the left, rollout on the right](/img/jepa/papers/g6-vjepa2ac-training.png)](/img/jepa/papers/g6-vjepa2ac-training.png)
>
> **What it says:** the model learns with a "teacher forcing loss" (left) and a "rollout loss" (right). The frame encoder is frozen.
>
> **What it means:** compare the row above the encoder on both sides. On the left all grey blocks go in, the true embeddings. On the right only the first grey block goes in, and then purple ones: the model eats its own guesses. The red frames show what is compared. On the left every guess counts, on the right only the last one.

**Teacher forcing** always starts from the truth. Over $$T = 15$$ steps:

$$
\mathcal L_{\text{tf}} = \frac1T \sum_{t=1}^{T} \big\lVert g_\phi(a_{1:t}, p_{1:t}, s_{1:t}) - s_{t+1} \big\rVert_1
$$

The bars with the small 1 mean: add up the absolute differences.

**Rollout** starts from the first picture only. The guess for moment 2 becomes the input for moment 3:

$$
\hat s_2 = g_\phi(a_1, p_1, s_1), \qquad \hat s_3 = g_\phi(a_{1:2}, p_{1:2}, [s_1, \hat s_2])
$$

Actions and poses come from the recording. In the paper, only the end counts, after two steps:

$$
\mathcal L_{\text{roll}} = \lVert \hat s_3 - s_3 \rVert_1, \qquad \mathcal L = \mathcal L_{\text{tf}} + \mathcal L_{\text{roll}}
$$

(The public code takes the average over both guesses.)

Why both? Take a world with one number. The true rule is "next = now + action", every action is 1, and the truth runs 1, 2, 3. Our model is a little lazy: next = now + **0.9** × action.

- With the answer: from 1 it guesses 1.9, from the true 2 it guesses 2.9. Errors 0.1 and 0.1, so $$\mathcal L_{\text{tf}} = 0.1$$.
- Without it: from 1 it guesses 1.9, and from its own 1.9 it guesses **2.8**. The truth is 3, so $$\mathcal L_{\text{roll}} = 0.2$$.

The sum is 0.3. Teacher forcing never sees that an error grows. After six steps on its own, this model is wrong by 0.6, and teacher forcing would still say 0.1.

{{SCENE:jp_g6_rollout|The same small model in three tests. Green is the truth, orange the guess, and a red bar is the error at that step. For this model they stay flat with teacher forcing and grow in a rollout. The third button shows the bug of the next section.}}

## The bug in the second loss

Another team, most of it at Meta, trained the model again from the public code and found a mistake of one step. [The code was repaired](https://github.com/facebookresearch/vjepa2/pull/25) in June 2025, days after the paper. The results of the paper come from the version before.

> [!PAPER] Terver et al. (2025), What Drives Success in Physical Planning · appendix C · page 27
> [![The paragraph on the bug in the rollout loss](/img/jepa/papers/g6-rollout-bug.png)](/img/jepa/papers/g6-rollout-bug.png)
>
> **What it says:** "The 2-step rollout loss is miscomputed" in the code behind the official results. The last guess is compared with the embedding at time $$T$$ instead of $$T + 1$$.
>
> **What it means:** the second guess is about moment 3, but it is graded with the picture of moment 2. So the model is taught to say after two actions what it should say after one.

{{SK:rb_bug|In short: the second guess is about moment 3, but it is graded with moment 2.}}

In our small world a **perfect** model (factor 1) guesses 3 and is compared with 2. Its loss is 1, where it should be 0. Which factor $$w$$ is best under both losses together?

- **Right target:** $$\lvert 1 - w \rvert + \lvert 2 - 2w \rvert$$. The best $$w$$ is 1.
- **Wrong target:** $$\lvert 1 - w \rvert + \lvert 1 - 2w \rvert$$. The first part pulls towards 1, the second pulls twice as hard towards 0.5. The best $$w$$ is **0.5**.

So the winner believes that actions do half of what they do. We also put the lines of the old code into our small world. They differ a little from the formula in the appendix, and the best factor is 0.5 again.

The real model is not that simple. The second team reports that the public model scores "much lower" on its action test than the repaired one. Yet the pictures that a decoder draws from both look about equal. So a picture of the imagination can look fine while the actions in it are wrong.

## From 800 tries to one movement

The goal photo goes through the same encoder and becomes $$s_g$$. The energy is the distance between the goal and the imagined end, $$T$$ steps after now:

$$
E(\hat a_{1:T};\, s_t, p_t, s_g) = \big\lVert \hat s_{t+T} - s_g \big\rVert_1
$$

There is no recording of the future, so the next pose is calculated: pose plus action.

The search is [CEM](jepa-planning.md): 800 random actions per round, keep the 10 best, 10 rounds, then do the average. Although the formula allows $$T$$ steps, the robot tests used $$T = 1$$. That makes 8,000 looks into the future for one movement of at most about 13 centimetres. It takes **16 seconds** on one RTX 4090 card. Then the arm moves, the camera takes a new picture, and everything starts again.

In the simplest test, "move the hand to this place", the hand came within 4 centimetres of the goal in all three cases shown.

### How a cup gets to the plate

The photo shows the cup on the plate and the arm beside it. The useful first steps, down to the cup and around it, do not make the picture more like this photo. A planner that looks one step ahead and asks "is it more like the photo now?" has no reason to do them. It is [the wall of the last pages](jepa-planning.md) in another dress.

{{SK:rb_goals|In short: three photos turn one hard task into three easy ones. The switch comes by the clock.}}

So the team gave the robot three photos, one after the other. First: the cup in the gripper. Then: the cup near the target. Last: the cup on the target. The robot aimed at each for 4, 10 and 4 steps. The model solves each leg, and the person has solved the plan.

## The table, and how to read it

> [!PAPER] Assran et al. (2025), V-JEPA 2 · §4 · page 14
> [![Success rates of Octo and V-JEPA 2-AC in two labs](/img/jepa/papers/g6-vjepa2ac-table2.png)](/img/jepa/papers/g6-vjepa2ac-table2.png)
>
> **What it says:** both models run on two arms in two laboratories that are not in the training films. "Success rates are reported out of 10 trials" for each cell.
>
> **What it means:** look at the rows "Lab 1" and "Lab 2" before the average. To put down a box worked in 80% of the trials in one room and in 50% in the other, with the same weights. To grasp a box worked in 25% on average. The boxes are wide, and the gripper must be very exact.

Who are the opponents? **Octo** is a policy: it goes straight from picture to action. It had learned from more than a million robot films, and the team trained it further on all of Droid. **Cosmos** is a video generator of NVIDIA that draws the future. The team trained it on Droid with the official code and with its own improvements.

The comparison with Cosmos is about time as much as success. Cosmos was allowed 80 candidates instead of 800, and needed 4 minutes for one action. It reached 80% for moving the hand, 20% for grasping a box, and 0% for the rest. A full pick and place would take more than an hour.

The comparison is fair in its rules: same goal photos, same arms. But one team prepared all three models, and its own it knows best. The authors write that they know of no earlier try to control a robot with Cosmos.

And ten trials are few.

{{FIG:rb_trials|Lab 2, ten trials for each point. The lines are exact 95% confidence intervals (our calculation). For putting down the cup, 8 of 10 fits every true rate between 44% and 97%. A lead of 8 to 1 over Octo is hardly chance (Fisher test, p = 0.005). For grasping a box there is no clear winner.}}

## The fine print

- **The goal photos.** Pick and place used two extra photos. Grasping used one.
- **The camera.** There was one simple camera, and nobody told the model where it stands. The team tried several positions by hand until one worked. In a separate test, the error of the direction grew about in line with the camera angle.
- **The distance.** One step ahead. The authors name longer plans as an open problem.
- **The goal as a picture.** You cannot say "tidy up". Somebody must first make the photo of the tidy table.
- **The bug** of the section above.

## What came after

### V-JEPA 2.1: from 60 to 70 to 80

In March 2026 came [V-JEPA 2.1](jepa-v-jepa-2-1.md), an eye with sharper local embeddings. The recipe for the predictor is as before, trained again for the new eye. The grasping of a cup went like this:

| Eye | Candidates | Rounds | Steps ahead | Time on an A100 | Grasp |
|---|---|---|---|---|---|
| V-JEPA 2 | 800 | 10 | 1 | 3 s | 60% |
| V-JEPA 2.1 | 800 | 10 | 1 | 3 s | 70% |
| V-JEPA 2.1 | 300 | 15 | 8 | 14 s | 80% |

The paper speaks of 20 points more. Only the first two rows use the same search. In the last row, three of its settings changed as well. With ten trials, one step in this table is **one** cup, so it proves little. More telling is what the authors write about longer plans: with the new eye they helped, with the old one they made the results worse.

### HWM: 0% from a single photo

Now the second number of the beginning. Wancong Zhang and colleagues (April 2026) trained the same kind of model on about 130 hours of films. Their search was larger: 2,400 candidates, 15 rounds, 6 steps ahead. And they tested what the photos in between are worth:

| Planner | Help on the way | Cup | Box |
|---|---|---|---|
| flat, as in V-JEPA 2-AC | none | 0% | 0% |
| flat, as in V-JEPA 2-AC | one photo, made by a person | 80% | 80% |
| HWM, two levels | goals made by the model itself | 70% | 60% |

This table answers our opening question. Same world model, same arm, and **one** extra photo moves the result from 0% to 80%. So the model knew enough. The search could not find the way with the last photo alone.

HWM adds a second predictor that thinks in larger jumps, and gives the first one its next goal, as an embedding. How this works has [its own page](jepa-hierarchy.md). For comparison, the policy π0.5 reached 68% and 36%. It is told its task in words and also sees through a camera at the wrist.

For the world models, the 50 trials are 10 situations with 5 tries each, and nearly all five tries ended the same way. So think of ten different tests, not of fifty.

### RoboJEPA: does size help?

In October 2026 came RoboJEPA, a preprint from Meta and partners. It keeps the recipe (a frozen V-JEPA 2.1, a predictor with both losses) and makes everything larger. It has 12 kinds of robots and 6,692 hours of films with actions. The predictors go from 22 million to 8 billion numbers.

For each amount of computing, the authors take the model with the smallest error of imagination. These best errors fall along a smooth curve, which also forecast the two largest models well. For longer tasks they ended the training with a rollout loss of 10 steps instead of 2, and with sharper pictures. Together that helped.

On the real arm there was one goal photo and no photos in between. The preprint names 30 tries per task, and 50 for the policy. But 2% or 31% cannot come from 30 tries, so take the numbers as rough:

| Model | Goal | Grasp | Lift | Pick and place |
|---|---|---|---|---|
| RoboJEPA, 22 million | photo | 30% | 2% | 17% |
| RoboJEPA, 2 billion | photo | 43% | 40% | 31% |
| RoboJEPA, 8 billion | photo | 67% | 50% | 27% |
| π0.5 (policy) | words | 5% | 0% | 53% |

Grasping and lifting grow with size, with some steps back between. Pick and place is uneven: 10% to 17% for the five models up to 1 billion, and 21% to 31% for the three above. The largest is not the best, and the policy is far ahead.

The authors call the policies "contextual references", because they get their task in words and not as a photo. They also suspect that "lift" is rare in the words of the Droid films, so the 0% says little about π0.5.

So a better imagination helps, and it is not enough. Our reading: a distance that says "stay here" does not go away with size. The paper does not test this on its own.

## Summary

- V-JEPA 2-AC is a frozen video encoder plus a predictor of about 300 million numbers. The predictor learned from less than 62 hours of robot films, without reward.
- Teacher forcing starts each guess from the truth. The rollout loss lets the model live with its own errors.
- The code behind the paper graded a guess with the wrong moment. In our small world this teaches that actions do half of what they do.
- One action costs 8,000 looks ahead and 16 seconds. Cosmos needed 4 minutes.
- The 80% for a cup came with two extra goal photos and 10 trials per lab.
- A later paper measured 0 of 50 without extra photos, and 80% with one. A second, slower predictor reached 70% without help.
- RoboJEPA shows that size makes the imagination better. One photo for pick and place stays hard: 27% for the largest model.

All these robots borrowed their eye. The next page trains [the whole world model from raw pixels](jepa-leworldmodel.md), with two loss terms.

## References

- Assran et al. (2025), [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985), sections 3 and 4, appendix B. [Code](https://github.com/facebookresearch/vjepa2).
- Terver et al. (2025), [What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?](https://arxiv.org/abs/2512.24497), appendix C.
- Mur-Labadia et al. (2026), [V-JEPA 2.1](https://arxiv.org/abs/2603.14482), table 6.
- Zhang et al. (2026), [Hierarchical Planning with Latent World Models](https://arxiv.org/abs/2604.03208) (HWM), tables 1, 9, 15 and 16.
- Zholus et al. (2026), [RoboJEPA: Scaling Robotic Latent World Models](https://arxiv.org/abs/2610.10515), tables 3 and 12. [Code](https://github.com/facebookresearch/robo_jepa).
- Our calculations: `code/jepa/g6_examples.py` and `code/jepa/g6_planning.py`.
