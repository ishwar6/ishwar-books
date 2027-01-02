---
title: "Good Prediction, Bad Plan: Why World Models Get Lost"
description: "A world model can know where it is to a fraction of a pixel and still get lost. Four reasons, each with a test, and the repairs that help in 2026."
date: 2027-01-02
tags: [jepa, world-models, robotics]
series: "JEPA, From the Ground Up"
group: 7
motif: graph
accent: "#4fd1a1"
---

Two rooms, one door, and a small world model that sees only pictures. We ask it to walk through the door, and it arrives in **4%** of the trips. Then we change one thing. We retrain nothing and keep the same search, and we only measure the distance to the goal in another way. Now it arrives in **65%**.

So the model knew the way, or nearly. A small network reads the position of the agent from its embedding with an error of **0.37 pixels**, in a picture of 64 × 64. Something between knowing and acting was broken, and this page finds out what.

It matters beyond our toy. In the two rooms, [LeWorldModel](jepa-leworldmodel.md) has the lowest score of all trained methods, and its probes read the position almost perfectly. In October 2026 a study went on training this model on Push-T with three seeds. After the first round, the one-step error kept falling, and its correlation with success over 15 checkpoints was **−0.010**. That is almost no link.

> [!TIP] The whole idea in one minute
> A plan can fail even if the prediction is good. Here are four reasons.
> - **The ruler.** The planner measures the straight distance in the embedding space. If that space is bent, "near" there is not near on the floor.
> - **The range.** Even a perfect ruler for straight lines does not know about doors. The planner must look far enough to see the detour.
> - **The search.** The planner may never try the plan that works.
> - **The test.** A goal 25 steps away and a goal 100 steps away are two different exams.
>
> The repairs give the model fewer numbers, straighten its space, measure along it, or place goals closer together.

## Suspect 1: the ruler

The planner knows nothing about floors and doors. It has one number for each imagined end, the energy:

$$
E = \lVert \hat s_H - s_g \rVert^2
$$

$$\hat s_H$$ is the embedding after $$H$$ imagined steps, and $$s_g$$ is the embedding of the goal picture. The planner takes the actions with the smallest $$E$$. This works if a smaller distance in the head means a shorter way in the world. The training never promised that.

### A horseshoe with six places

Take a corridor with six places in a row. The model gives each place its own point in the plane, and it bends the corridor into a horseshoe:

$$
\begin{aligned} s_1 &= (0,0), & s_2 &= (0,1), & s_3 &= (0,2), \\ s_6 &= (1,0), & s_5 &= (1,1), & s_4 &= (1,2) \end{aligned}
$$

{{SK:g7_plan_horseshoe|Six places, each with its own point. A probe reads all of them without an error, and the planner is stuck.}}

Prediction is perfect here: each step leads to a clear next point. A probe is perfect as well, because all six points are different. Now stand at place 6 and go to place 1. The distance is 1.

The only way leads over place 5, and there the distance is $$\sqrt{1+1} = 1.41$$. At place 4 it is $$\sqrt{1+4} = 2.24$$. The first two steps in the right direction look like a mistake. An agent that looks one or two steps ahead, and may also wait, stays where it is.

So a probe and a planner ask two different questions. The probe asks: *is the information there?* The planner asks: *is the straight distance right?*

### Why the space must bend

With SIGReg and many numbers, the space cannot stay flat, and the proof is short.

The state of our agent is two numbers, its place on the floor. Suppose the embedding were flat and not bent. Then $$s = Ax + b$$, where $$x$$ is the place, $$A$$ is a fixed table with $$d$$ rows and 2 columns, and $$b$$ is a fixed shift. The covariance of the cloud is $$A\,\text{Cov}(x)\,A^\top$$. Its rank is at most 2: the cloud fills two directions, and the other $$d - 2$$ are empty.

[SIGReg](jepa-sigreg.md) asks for a cloud with the same spread in **all** $$d$$ directions, so for rank $$d$$. With $$d = 2$$ both wishes fit together. With $$d = 32$$ they cannot, so the floor must bend out of its plane.

The proof says "bent", and it does not say "folded". A gentle bend does little harm. In a sheet of paper pressed into a ball, places that were far apart can lie close together. Which of the two we have, one must measure.

### Our measurement

We trained the same model in three versions, with three seeds each. All have the same training: 800 updates on aimless walks. Then each had to make 100 trips inside one room and 100 trips through the door, with at most 40 actions. The planner looks 10 steps ahead, does one step, and looks again. A trip counts if the agent comes within 3 pixels of the goal.

| Model | Position read with an error of | Same room | Through the door |
|---|---|---|---|
| Random walk, no model | | 11% | 2% |
| Prediction alone, 32 numbers | 7.00 px | 16% | 3% |
| With SIGReg, 32 numbers | **0.37 px** | **27%** | 4% |
| With SIGReg, 4 numbers | 2.18 px | 50% | 9% |
| The true world in place of the model | | 94% | 55% |

Read the table twice. SIGReg makes the knowledge far more exact, and the trips do not get much better. Going down to 4 numbers makes the knowledge worse, and the trips **better**. Whatever decides the success here, it is not how well the position is known.

Is it the prediction? Over ten steps of an aimless walk, the model with 32 numbers is wrong by 3.0 pixels, while the agent moves 13.7. But a planner may pick odd actions, where the error can be larger. So we need a better test.

We changed only the ruler. We took 2,000 embeddings from new aimless walks. Two of them get a link if each is among the 15 nearest of the other. The distance to the goal is now the shortest way **along these links**, and not straight through empty space. No weight of the model changed.

| Ruler for the same models | Order of distances is right | Same room | Through the door |
|---|---|---|---|
| 32 numbers, straight line | 0.21 | 27% | 4% |
| 32 numbers, along the cloud | **0.99** | **73%** | **65%** |
| 4 numbers, straight line | 0.29 | 50% | 9% |
| 4 numbers, along the cloud | 0.90 | 67% | 35% |

"Order of distances" is a rank correlation with the walking distance through the middle of the door. It is 1 if the ruler puts all pairs of places in the right order, and 0 if it says nothing. The predictor and the search were the same in both rows. So for most of these trips the prediction was good enough, and the straight line was not.

The ruler needs a good cloud, though. The collapsed model gains almost nothing from it: 19% and 3%. And the three seeds with 4 numbers reached 49%, 49% and only 6% through the door. In the third, 49% of all pairs had no way over the links at all. Probably the two rooms were not joined.

{{SCENE:jp_g7_land|The two rooms as a landscape. Height is the distance from the goal as the planner sees it. Same model, same goal: first the straight line, then the way along the cloud, then the truth.}}

The idea comes from a preprint of October 2026 by a group in Sydney. They tested it on LeWorldModel itself:

> [!PAPER] You et al. (2026), plan along the latent manifold · Figures 1 and 2 · page 2
> [![Cost maps of two rooms: patchy with the straight distance, smooth with the graph distance](/img/jepa/papers/g7-ngc-maps.png)](/img/jepa/papers/g7-ngc-maps.png)
>
> **What it says:** four trips in the two rooms. With the straight "L2 cost" three of the four fail. With the distance along the neighbour graph (NGC) the cost falls smoothly to the goal.
>
> **What it means:** look at the two clouds of dots on the right. Each dot is one place, from near the goal (left) to far away (right). In the upper picture the cost rises steeply in the first 12 pixels, and after that it says nothing. In the lower picture the cost rises all the way. On goals 75 steps away, the authors report 27% success with the straight line and 95% with the graph.

## Suspect 2: the range

Repair the space completely. Give the planner the **true** position, a **perfect** model and a **perfect** search that tries everything. Is it home?

We can compute this exactly on a floor of 15 × 15 squares with a wall and one door. The planner looks at every place within $$H$$ steps. It picks the one that is nearest to the goal in a straight line, does one step towards it, and looks again.

{{FIG:g7_plan_range|All 22,050 trips from one room to the other. Nothing is learned here: the model and the search are perfect. Only the ruler and the range differ.}}

Inside one room it always arrives. Through the door it arrives in 24% of the trips if it looks one step ahead, and in 63% if it looks ten. This time the space is not guilty. The wall itself makes the horseshoe.

One trip from our floor: 8 squares through the wall, 28 steps through the door. The agent arrives only if it can look at least 19 steps ahead. Until then the best place it can see is the one with its nose to the wall.

With the walking distance as its ruler, one step is enough for every trip. So range and ruler can replace each other.

> [!PAPER] Alrasheed et al. (2026), planning limits of latent world models · §5 · page 6
> [![The paragraph with the real simulator: success falls from 92% to 41%](/img/jepa/papers/g7-range.png)](/img/jepa/papers/g7-range.png)
>
> **What it says:** "This weakness comes from the score, not from the predictor." With the real simulator in place of the model, success still falls from 92% to 41% as the target moves from five to twenty steps ahead.
>
> **What it means:** this is the same experiment as ours with robot arms. Here the score is the true distance of hand and objects to the target. The learned model reaches 40% at twenty steps, almost the same as the real world. So even a perfect predictor leaves most of the far goals unreached. In the same study, a predictor with 81 times more weights did not help either.

## Suspect 3: the search

Suppose the model is good and the ruler is good. The planner still has to *find* the plan. In November 2026 a group from Guangzhou asked how many failures belong to the search, and found a small, expensive habit.

Most of these models take actions in blocks of five. The usual planner, [CEM](jepa-planning.md), draws each of the five at random, alone. But the model moves once for each block, so mostly the **mean** of the five counts. And the mean of independent random numbers is small. If each has the standard deviation 1, then

$$
\text{std}\Big(\tfrac15 \sum_{i=1}^{5} a_i\Big) = \frac{1}{\sqrt5} = 0.45
$$

{{SK:g7_plan_block|Five random kicks cancel each other. In the Push-T recordings, the five actions of a block point mostly the same way, and their mean has a standard deviation of 0.89.}}

So the planner tried mostly small, trembling movements, while the recordings are full of long, clear ones. The repair needs no training: draw **one** action and hold it for five steps.

In all nine combinations of model and task in their main test, this was better. Over 1,188 trips for each planner, the failures fell from 135 to 61. The models were the same, so at least 55% of these failures belonged to the search. A still better search could save more. (With 95% confidence, the bound is 38%.)

Holding does not help every planner: one that draws only a single sample became worse on Push-T.

## Suspect 4: the exam

The last suspect is the test itself. The same weights of LeWorldModel got [84% or 14%](jepa-leworldmodel.md) in two published tests. The goal was 25 or 100 steps away, and the agent had 50 or 150 steps. With 50 steps in both, it was 84% and 12%, so it is the far goals that the model misses.

In that reproduction the most accurate of three models was also not the best on far goals. The least accurate one won there, with 80% against 26%. This is one run on one task, and the models also saw different numbers of past pictures.

So ask four questions when you read a success rate. How far away was the goal? How many steps did the agent have? How many trips were counted? Who chose the planner?

## What helps

**Fewer numbers.** If the world has few degrees of freedom, a small embedding needs to bend less. In our runs, 4 numbers in place of 32 lift the trips inside one room from 27% to 50%. The price is a less exact position. And you must know the size of your world: on Push-T the authors of LeWorldModel find that the score falls below about 184 numbers.

**Straighten the space.** If films move through the embedding space on nearly straight lines, the straight distance is a better guide. So add a term for it. With the change $$v_t = s_{t+1} - s_t$$ from one moment to the next,

$$
\mathcal L_{\text{curve}} = 1 - \frac{v_t \cdot v_{t+1}}{\lVert v_t\rVert\,\lVert v_{t+1}\rVert}
$$

The fraction is the cosine of the angle between two steps. It is 1 if they point the same way, and then the loss is 0. In the corner of our horseshoe the path goes up, $$(0,1)$$, then right, $$(1,0)$$. The cosine is 0 and the loss is 1.

> [!PAPER] Wang et al. (2026), Temporal Straightening · Figure 6 · page 6
> [![Distance maps of a U-shaped maze before and after straightening, next to the true walking distance](/img/jepa/papers/g7-straight-maps.png)](/img/jepa/papers/g7-straight-maps.png)
>
> **What it says:** maps of a maze shaped like a U. Blue is near the star, red is far. (a) is a frozen DINOv2 embedding, (b) and (c) are straightened, and (d) is the truth.
>
> **What it means:** this is our horseshoe in a real experiment. In (a) the map is patchy. After straightening, the other arm of the U turns red, although it is close through the wall. The model had only recordings with their actions, and no recording walks through a wall.
>
> In another test the authors train a ResNet encoder without and with the new term. Success in the U maze rises from 66.00% to 98.67%, with a planner that follows the gradient.

**Ask for the action.** Inverse dynamics is a third loss term: from two neighbouring states, guess the action between them. It forces the embedding to keep what the agent can change. [PLDM](jepa-dino-wm-and-pldm.md) has it, and [H-JEPA](jepa-hierarchy.md) needed it on real robot films.

**Learn the walking distance.** In reinforcement learning, a value function can count the steps that are left. One can train the embedding so that its distance behaves like this count. A small study of 2026 compares this with an anti-collapse term. Its best version has a distance that may differ for the way there and the way back. Success rose from 0.89 to 0.96 on a wall task, and from 0.54 to 0.63 in a maze (0.49 with an ordinary distance).

**Put goals closer together.** In the robot study above, plain planning reached 30% on full tasks, and 76% with sub-goals five steps ahead. These came from an expert's recording, so somebody had already solved the task.

An agent can also find its own. A preprint of December 2026 links old recordings into a graph, and the shortest way through it gives the sub-goals. Without any new training, LeWorldModel went from 18% to 74% on Push-T goals 75 steps away. The other way is a second, slower model, and that is the next page.

| Repair | What it changes | What it costs |
|---|---|---|
| Fewer numbers | fewer folds | you must know the world |
| Straightening | the space | one more loss weight |
| Inverse dynamics | what is kept | needs actions |
| Value or graph distance | the ruler | more training, or a stored map |
| Hold actions | the search | no change inside a block |
| Sub-goals | the range | somebody must supply them |

## What we do not claim

Our rooms are a toy: one dot, one door, three seeds, 800 updates. For a robot arm, other repairs may win.

Also, prediction still matters. In the robot study, the learned model was almost as good as the real simulator. In an earlier comparison there, an untrained predictor with the same sub-goals solved only 0.8%. In our rooms, the model with 4 numbers drifts more: 6.6 pixels after ten steps in the head, against 3.0. That may be why it gains less from the better ruler.

And lower error is not useless in general. RoboJEPA (October 2026) compares models from 22 million to 8 billion weights on robot tasks. There, a smaller error over several imagined steps goes with better planning. With an obstacle in the way, this only became clear after training with 10 steps in the head in place of 2. The warning is narrower: inside one training run, the one-step loss may not tell you which checkpoint plans best.

## Summary

- Our model reads the position to 0.37 pixels and reaches only 27% of the goals in its own room.
- A probe asks if the information is there. A planner needs the straight distance to be right.
- A flat floor cannot fill 32 directions, and SIGReg asks for all 32. So the space must bend.
- Measured along the cloud, the same model reaches 73% in its own room and 65% through the door.
- With a perfect model and a perfect search, a straight ruler and ten steps of view, only 63% of the trips find the door.
- One study gives at least 55% of the reported failures to the search: five random actions cancel each other.
- Repairs: fewer numbers, straightening, inverse dynamics, a learned distance, held actions, closer goals.

The last repair needs a model that thinks in long steps: [H-JEPA, more than one clock](jepa-hierarchy.md).

## References

- Our code and results: [g7_rooms.py and g7_range.py](https://github.com/ishwar6/ishwar-books/tree/main/code/jepa).
- Z. You et al., [Latent World Models Should Plan with Distances along the Latent Manifold](https://arxiv.org/abs/2610.25013), October 2026, preprint.
- A. J. Alrasheed, B. Azam, N. Akhtar, [The Planning Limits of Latent World Models](https://arxiv.org/abs/2609.39235), September 2026, preprint.
- K. Yin et al., [Measuring the Planner in Latent World Model Evaluation](https://arxiv.org/abs/2611.41001), November 2026, preprint.
- J. Cheung, Z. He, [One-Step Prediction Fidelity Is a Poor Proxy for Planning Performance in JEPA World Models](https://arxiv.org/abs/2610.19375), October 2026, preprint.
- Y. Wang et al., [Temporal Straightening for Latent Planning](https://arxiv.org/abs/2603.12231), March 2026.
- M. Destrade et al., [Value-Guided Action Planning with JEPA World Models](https://arxiv.org/abs/2601.00844), World Modeling Workshop 2026.
- J. Singh, [an independent reproduction of LeWorldModel](https://arxiv.org/abs/2608.10145), August 2026.
- A. Zholus et al., [RoboJEPA: Scaling Robotic Latent World Models](https://arxiv.org/abs/2610.10515), October 2026, preprint, pages 10 and 11.
- T. Oved, L. Wolf, [Short Hops, Long Plans](https://arxiv.org/abs/2612.11606), December 2026, preprint, Table 4.
