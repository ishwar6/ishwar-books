---
title: "Why JEPA Is Bad: The Case Against"
description: "Ten weaknesses of JEPA, each with the number that shows it: collapse, a loss that misleads, weak detail, one guess without doubt, and plans that end early."
date: 2027-01-02
tags: [jepa, world-models, robotics]
series: "JEPA, From the Ground Up"
group: 8
motif: graph
accent: "#4fd1a1"
---
A ball goes into a box, and the box closes. Is the ball still there? V-JEPA 2's **encoder**, which sees the video, knows it: a probe on its embeddings finds the ball in nearly every scene. Now ask the **predictor**, the part that is meant to imagine. Half a second after the box has closed, the same probe finds the ball in its guess in only 2% of the scenes.

A trace is left, since a new probe trained on the guesses can still tell these scenes from the empty ones. But the guess no longer says "ball here" in the language of the encoder, and that is what a predictor is for.

> [!TIP] The whole idea in one minute
> JEPA's best idea is also its weak point. It may ignore what it cannot foretell, and nobody tells it what matters. So it can keep the wall and drop the ball, and the loss stays low.
>
> No picture comes out, so a person cannot see the error. It gives one guess and no doubt. Plans hold for a few steps and then fail. For fine detail in still pictures, DINOv3 is mostly better. Some tests that looked like success had shortcuts. None of this kills the idea, but each point has a number.

The marks are the same as on [the page with the good side](jepa-why-it-is-good.md): **strong** means at least two of "outside group", "one change only" and "seen elsewhere". **Fair** means one.

## 1. It wants to collapse

If all embeddings are equal, the prediction is perfect. [Collapse](jepa-collapse.md) is the cheapest answer to the loss, and each JEPA carries a trick against it. It is a [slow copy](jepa-the-slow-teacher.md) with a stop of the gradient, or a [term that spreads the embeddings](jepa-vicreg.md).

The first kind has no full guarantee. A NeurIPS paper of 2026 studied training with a stopped gradient and the best linear predictor. The collapsed point is still stable there. For the slow copy the question is open.

With a good anti-collapse term the total failure is rare. What remains is quieter. A guard can check that the embeddings are spread. It cannot check that they are spread over the *right* things.

A proof from December 2026 makes this sharp. Take a world with two parts. One changes slowly and does not matter, and one changes faster and is the task. The input allows 99% on the task. Yet **every** best solution of the loss, with its anti-collapse term, reaches only 1%.

The space is not too small: an embedding of the same size could hold the task and reach 99%. But the slow part stays the same in 199 of 200 steps, and the task in 98 of 99. The slow part is a little easier to foretell, so the loss takes it.

We can see a like effect in the tiny world of the good page, where each method may keep two numbers. The clutter is now equal in both views, and the signal has a small measuring error:

```
clutter is the same in both views: how well can the signal be read (R2)?
clutter size | rebuild | predict
        0.50 | 0.92    | 0.00
        1.00 | 0.49    | 0.00
```

With new clutter, *predict* had 0.92 everywhere. The method did not change. The world did.

**Strength: strong** as mathematics for small worlds. [A positive theorem](jepa-lejepa-tested.md) exists too. It needs a bell-curve world in which all parts change at the same rate, and an embedding of the right size. How often real training meets the bad case is open.

## 2. Small, rare things fade

What the context cannot foretell drops out of the prediction. In CT scans, a probe that looks for disease loses 30% of its skill when it gets the guess in place of the true embedding. For anatomy it is 5% ([other kinds of data](jepa-other-data.md) defines skill). In the scenes with the box it costs the ball.

{{SK:bad_lost|The CT study. Anatomy repeats, so neighbours foretell it. A small spot does not, and it fades from the guess.}}

The study of the box has good news too. Its authors trained only the predictor, for 3,000 more steps on rendered boxes. On such scenes another test, whether the guess is nearer to "ball" or to "no ball", rose from 0.05 to 1.00. So the encoder gives enough, and the usual training did not ask for it. Cosmos, which generates video, also lost a ball that was carried away in a box. Hidden objects are hard for other models too.

**Strength: fair.** Two preprints from October 2026, two fields.

## 3. The loss does not tell you how good the model is

For language models, a lower loss usually means a better model. Is that true for JEPA? The papers disagree, so here are both sides.

| A lower loss means a better model | It does not |
|---|---|
| LeJEPA, one network, many settings: rank correlation 94.5% | LeWorldModel on Push-T, after the first epoch: $$r=-0.01$$ between error and success |
| LeVJEPA family, 22M to 1B: $$\lvert r\rvert$$ of 0.87 to 0.99 | In a room with a door, 93% less error and no measurable change in success |
| DINO-Foresight, versions of one model: $$-0.97$$ | A constant answer scored 0.77 on one error measure, V-JEPA 2 0.76 |

{{SK:bad_compass|The loss as a compass. Both patterns were measured. On the left a lower loss goes with better results, on the right it changes nothing.}}

The constant answer deserves a second look. An error measure on which a model that always says the same thing nearly ties with V-JEPA 2 is a bad measure. Asked to *find* the right clip among others, the constant has 9.9% and V-JEPA 2 has 87.1%. So the error measure hid a large difference. But simply copying what was already seen has 89.8%, and that is no sign of imagination.

We found no simple rule that separates the two columns. Size does not do it, since both columns contain versions of one model. Task, error measure and the range of models all play a part. So measure the thing you want, and do not trust the loss alone. [Good prediction, bad plan](jepa-good-prediction-bad-plan.md) works through the reasons.

**Strength: strong** that the loss alone is not enough.

## 4. Fine detail: DINOv3 is mostly ahead

For a map of depth or a mask around each object, every patch must be good. The [V-JEPA 2.1 page](jepa-v-jepa-2-1.md) explains how Meta repaired much of this. The result on frozen features, with a linear probe for the first two columns:

| | NYUv2 depth error (lower is better) | ADE20K masks (higher is better) | SSv2 motion |
|---|---|---|---|
| V-JEPA 2, ViT-g | 0.642 | 24.4 | 77.3 |
| V-JEPA 2.1, ViT-G, 2B | **0.307** | 47.9 | **77.7** |
| DINOv3, 7B | 0.309 | **55.9** | 70.1 |

The 70.1 was measured with one clip for each video. With several clips the DINOv3 paper has 70.8 for itself and 75.4 for V-JEPA 2.

> [!PAPER] V-JEPA 2.1 (March 2026) · Table 8 · page 15
> [![Table 8: depth, segmentation and tracking scores for V-JEPA 2, V-JEPA 2.1 and DINOv3 with linear probes](/img/jepa/papers/g8-dense-table.png)](/img/jepa/papers/g8-dense-table.png)
>
> **What it says:** V-JEPA 2.1 has the best number for depth indoors. DINOv3 leads in all three columns of object masks, in depth on roads and in both kinds of tracking.
>
> **What it means:** the jump from 24.4 to 47.9 is large. It came from a new loss, more pictures and a larger network together. In the paper's own step-by-step test, the first change of the loss gave 22.2 to 33.8 and cost 10 points on motion. Later steps won them back. And the smaller DINOv3, with 0.8 billion weights, still has 54.8. For still pictures, JEPA is not the first choice today. On ImageNet the same paper lists 85.5% for its best model and 88.4% for DINOv3. The second number is copied from the DINOv3 paper and uses a simpler probe.

**Strength: strong.** The numbers are from the JEPA side itself, which had no reason to make them look bad.

## 5. Nothing comes out that a person can read

A JEPA returns a list of numbers. You cannot look at its dream of the next second. To get a word, a box or a picture, you train another part on top: a probe, a decoder, a language model. Then a second question appears: did the answer come from the JEPA or from the part on top?

It is the price of a good thing, since [not painting pixels](jepa-why-not-pixels.md) is why it is fast. But errors stay hidden. The ball of our first paragraph was found only because somebody trained a probe and asked.

And judges can disagree. One study had V-JEPA 2 features of a few frames and tried to correct them towards those of the full clip. The correction with the lowest error helped a simple probe, from 14% to 17%. A stronger probe on the same features fell from 38% to 5%. Another group built an exam for 36 trained models. On the question of speed, simple controls that only measured how much the picture changed beat every predictor on average.

**Strength: strong** as a fact of the design. The size of the harm depends on the use.

## 6. One guess, and no doubt

The ball comes to a fork behind the box. Left or right, each with a chance of one half. A JEPA gives one embedding. Under a squared error the best one lies between the two. Under the absolute error of V-JEPA 2 it may be any point between them, and that says no more. [Text](jepa-text.md) has the same problem with each open word.

LeCun's plan had a part for this, the hidden variable $$z$$ of [energy and probability](jepa-energy-and-probability.md): one $$z$$ for each possible future. In the main JEPAs, from I-JEPA to V-JEPA 2.1, $$z$$ only says *where* the hidden patch is. No dice are in it. So the model cannot say "either of these", and it cannot say "I do not know". For a robot near a person, that matters.

**Strength: strong** for the main models. First repairs exist, and [the next page](jepa-what-is-missing.md) has them.

## 7. Plans end early

A plan is made by rolling the predictor forward: guess, then guess from the guess. Small errors grow, and the distance to the goal says little when the goal is far.

{{FIG:bad_plan|Success in simulation when the goal is 5 or 20 steps away. The planner always imagines 5 steps. Orange: the learned model. Green: the true simulator. With the far goal both fail, so a better model alone does not help.}}

> [!PAPER] Alrasheed, Azam and Akhtar (September 2026, preprint) · Figure 1 · page 2
> [![Figure 1 of the paper: where long plans of a latent world model fail](/img/jepa/papers/g8-planning-limit.png)](/img/jepa/papers/g8-planning-limit.png)
>
> **What it says:** with the goal 5 steps away the learned model reaches 76% and the true simulator 92%. With the goal 20 steps away they reach 40% and 41%. A predictor 81 times larger does not help.
>
> **What it means:** the planner imagines only 5 steps, and then it asks which end is nearest to the goal. With a *perfect* model and the true distance that still fails, because the nearest point is not always on the way. Near sub-goals from an expert lift success to 76%. Imagining 20 steps helps as well, from 17% to 29% on a harder set of eight tasks at equal cost.

{{SCENE:jp_g8_reach|This planner looks five steps ahead and goes where the distance to the goal is smallest. With a near goal it arrives. With a goal behind a wall it stands at the wall for ever: the straight distance is about 3 steps, and the marked way is 20. Flags on the way solve it.}}

On the real robot arm, [V-JEPA 2-AC](jepa-robots.md) looks one step ahead, and the pick-and-place tasks had sub-goal pictures chosen by people. With a cup it reached 80% of the tries. With a box it was 80% in one lab and 50% in the other, ten tries for each. Ten tries are few: 8 of 10 fits any true rate from about 44% to 97%.

In April 2026 a second paper tested the same planner with its own training data, 50 tries for each object. With one photo of the end and no sub-goals it never succeeded, with cup or box. With sub-goals chosen by people it reached 80% for both.

Who is to blame, the model, the score or the search? One study changed only the search and removed 55% of the failures, so at least that share came from the search in its nine tests. Another finds that it depends on the task: search in two simple games, the score in two with a robot arm. This is open.

**Strength: strong.** Several groups, the same picture.

## 8. The tasks are small

Push a T-shaped block. Walk through a door between two rooms. Reach a point. Most planning results of this field come from a handful of simulated games with one robot and a clean background. Success rates of two papers can rarely be compared, since goals, steps and tries differ.

Small worlds are also fragile. In one test, a change of the goal picture by 4 of 255 grey levels, too small to see, cut success from 87% to 32%. The attacker knew the model from inside, so this is a worst case.

A turn of the camera is enough as well. V-JEPA 2 should rank a moved object above a change of light. With a still camera it did so with a score of 0.78. After a turn of 30 degrees the score was 0.40, where 0.5 is a coin.

**Strength: fair.** One paper for each point.

## 9. The cheap part hides an expensive one

"Less than 62 hours of robot data" is true for V-JEPA 2-AC, and it is the cost of the last stage. The eye below it was trained on a collection of more than a million hours of video. Actions are also hard to get. Video from the web has none, and each robot has its own.

**Strength: strong** as a fact. Whether it is a weakness depends on who pays for the encoder.

## 10. Some successes had help

- **A shortcut in the test.** V-JEPA scored 98% on IntPhys, a test with possible and impossible scenes. In November 2026 a team at Meta found that the joined clips change their noise at the cut. A detector with no physics solved 99.8% of the pairs.

  Some later JEPAs lost up to 31 points on repaired clips, and others lost nothing. The 98% model itself was not tested again. [Intuitive physics](jepa-intuitive-physics.md) has the full story.
- **A gain from few seeds.** In a test of 22 extra losses for a language model, one gained 2.73 points with the first seed. The mean of three seeds was 0.40. That study did not repeat the full LLM-JEPA recipe, so it does not refute it. It shows how easily such gains appear.
- **A missing control.** For time series, JEPA lowered the mean error in 24 cells and hurt in 25. For brain current, untrained networks were as good for half of the models on two tasks.

These are habits of the whole field. They show here because a JEPA always needs a judge on top.

**Strength: strong** for each case. They do not say that all results are wrong.

## Good and bad side by side

| The good page says | This page adds |
|---|---|
| Ignores noise that is new in each view | Keeps what never changes, and can drop the small thing you need |
| 77.3 on motion | 85.5 against 88.4 on still pictures, for the newest models |
| 15 times faster per action than Cosmos | only a short way ahead, and 20% on grasping a box for both |
| No hand-made pairs | but masks and anti-collapse terms are chosen by hand |
| A lower loss goes with better models across sizes | but not in every test, so the loss alone is no proof |

## Summary

- The loss rewards what is easy to foretell, and that is not always what matters. There is a proof for small worlds and evidence from scans and videos.
- Half a second after a box had closed, the encoder's probe found the ball in 2% of scenes in the predictor's guess. In the encoder it was there in nearly all.
- The loss is a good guide in some tests and useless in others. We found no rule that tells you which in advance.
- DINOv3 leads on object masks and still pictures. V-JEPA 2.1 leads on motion and ties on indoor depth.
- The main models give one guess and no doubt, since $$z$$ is missing.
- With a goal 20 steps away and a look ahead of 5, planning mostly fails even with a perfect simulator: 40% and 41%.
- Some famous numbers need a footnote: shortcuts, few seeds, missing controls.

A list of faults is also a list of work to do. The question is what to repair first.

## References

1. Xie and Alanwar (2026). [Tracking Is Not Permanence](https://arxiv.org/abs/2610.07355). Preprint.
2. Chen (2026). [Why JEPA and LeJEPA Can Fail at Every Global Optimum](https://arxiv.org/abs/2612.26987). Preprint. Arbel, Terver and Ponce (2026). [PEIRA](https://arxiv.org/abs/2605.17671). NeurIPS 2026.
3. Drexel et al. (2026). [The Predictability Bias](https://arxiv.org/abs/2610.13237), CT scans.
4. Cheung and He (2026). [One-Step Prediction Fidelity Is a Poor Proxy](https://arxiv.org/abs/2610.19375). Rozza et al. (2026). [Closer Is Not Always Better](https://arxiv.org/abs/2612.35131).
5. Balestriero and LeCun (2025). [LeJEPA](https://arxiv.org/abs/2511.08544). Liu et al. (2026). [Scaling laws for LeVJEPA](https://arxiv.org/abs/2612.06223).
6. Mur-Labadia et al. (2026). [V-JEPA 2.1](https://arxiv.org/abs/2603.14482). Assran et al. (2025). [V-JEPA 2](https://arxiv.org/abs/2506.09985). Siméoni et al. (2025). [DINOv3](https://arxiv.org/abs/2508.10104).
7. He et al. (2026). [JEPA's Last Exam](https://arxiv.org/abs/2612.45727).
8. Alrasheed, Azam and Akhtar (2026). [The Planning Limits of Latent World Models](https://arxiv.org/abs/2609.39235). Yin et al. (2026). [Measuring the Planner](https://arxiv.org/abs/2611.41001). Jia et al. (2026). [Search or Scoring?](https://arxiv.org/abs/2611.25347)
9. Bhosikar et al. (2026). [GoalPost](https://arxiv.org/abs/2611.00427). Garg et al. (2026). [One Objective Is Not Enough](https://arxiv.org/abs/2612.49893).
10. Zhang et al. (2026). [Hierarchical Planning with Latent World Models](https://arxiv.org/abs/2604.03208). Villar-Corrales et al. (2026). [JEP-AV](https://arxiv.org/abs/2611.37579), with the shortcut in IntPhys. Sengupta (2026). [A JEPA Audit](https://arxiv.org/abs/2605.15394).
11. Feng et al. (2026). [Time series](https://arxiv.org/abs/2609.31680). Jeon, Cho and Suh (2026). [EEG](https://arxiv.org/abs/2610.32067).
