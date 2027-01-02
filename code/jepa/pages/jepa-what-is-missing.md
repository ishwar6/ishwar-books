---
title: "What Is Still Missing in JEPA"
description: "Six open problems of JEPA in order of weight: what is missing, why it is hard, who works on it, and which result would convince us. With a dated list."
date: 2027-01-02
tags: [jepa, world-models, robotics]
series: "JEPA, From the Ground Up"
group: 8
motif: timeline
accent: "#4fd1a1"
---
A robot pushes a box to the left, and it falls off the table. A child would say at once: "If you had pushed to the right, it would still be there." The child saw one world and imagines a second. Everything stays the same except the push.

Until the end of 2026, a JEPA could not do this well. It could predict a push to the right. But whatever it could not see, such as how slippery *this* table was, went back to the average. Then one line of algebra repaired a part of it. The field moves like this now: small, clear steps, with large holes between them.

> [!TIP] The whole idea in one minute
> Six things are missing. They are a reason to keep what matters, a score for real progress, several futures with doubt, long plans, memory, and learning from fewer actions. Behind all six stand fair tests. Each has at least one good paper from 2026, and none is solved. At the end we give our own judgement, marked as ours.

{{SK:miss_order|Our order. The first two come first because the others build on them: a long plan is useless if the embedding has lost the goal, or if the score points the wrong way.}}

## 1. Keep what matters

**What is missing.** The loss keeps what is easy to foretell. [The case against JEPA](jepa-why-it-is-bad.md) has the numbers: signs of disease fade in CT scans, and a ball fades in a closed box. In both cases the encoder still has them, and the predictor's guess has less.

**Why it is hard.** "What matters" depends on the task, and the training has no task. That is the point of learning without labels. A proof of December 2026 shows that the encoder is not safe either: in some worlds every best solution keeps the wrong part.

**Who works on it.** One way is to add a little of the task, such as an action or a second loss. Another is theory: *Drive vs. Decay* (NeurIPS 2026) ran over 800 settings to find which features grow in training and which die. The CT study and the box study measure the damage.

**What would convince us.** One model, trained without labels, that keeps small and rare things on three kinds of data. It should still ignore noise. Measured by a group that did not build it.

## 2. A score for real progress

**What is missing.** A planner picks the action whose guess is nearest to the goal. But near in the embedding is not near in steps. Behind a wall, the goal can be 3 steps away in a straight line and 20 on foot.

**Why it is hard.** The embedding was trained to predict, and nobody asked that its distances count steps.

**Who works on it.** Three ideas from 2026:

- *Straighten the paths.* Temporal straightening (ICML 2026) trains the embedding so that real paths bend less. Then the straight distance says more.
- *Learn the value.* Value-guided planning shapes the space so that distance stands for the cost of the way that is left. Far steps count a little less.
- *Use a map.* Short Hops (December 2026) links recorded states into a graph and plans from one point to the next. On Push-T with the goal 75 steps away, success rose from 15% to 63%.
- *Find the culprit.* Several papers now split each failure between the model, the score and the search.

**What would convince us.** A planner whose learned score is as good as the true number of steps left. It should work on new goals, and in more than simulated mazes.

## 3. Several futures, and doubt

**What is missing.** The ball comes to a fork. A JEPA with a squared error gives one guess in the middle, where the ball never goes. The plan of 2022 had a hidden variable $$z$$ for this ([energy and probability](jepa-energy-and-probability.md)). In the main models $$z$$ only says where to look.

{{SK:miss_z|Without the hidden variable, a squared error leads to one guess, and it lies where the ball never comes out. With it, each value of z should give one real way.}}

**Why it is hard.** In training, $$z$$ is found with a look at the answer. If it may carry anything, it carries the whole answer, and the predictor learns nothing. So the loss has to punish what $$z$$ adds, and nobody knows the right price.

**Who works on it.** Var-JEPA (ICML 2026), S-JEPA (November 2026) and GP-JEPA (December 2026) predict a distribution in place of a point. The gains on pictures are small so far. S-JEPA reports 73.5% on ImageNet with a linear probe, against 72.9% for I-JEPA at the same size, and its main results use a single run. That number also does not test whether the futures are right.

MDN-VJEPA (October 2026) did test that, in a small made-up video world with three known futures. It found all three, and their chances were off by 0.014 on average. Real video is the open step.

Doubt is a second thing. At a known fork the model should say "one of these". In front of something new it should say "I do not know".

For the second there is an encouraging result. A study from Fraunhofer HHI compared a small JEPA with DreamerV3, which also learns to paint. When something in the scene was changed, the JEPA passed the change on to its uncertainty at each stage, and DreamerV3 damped it. The estimate was added after training, in ten simulated worlds.

**What would convince us.** A video model that, at a fork, gives both ways with the right chances, and says "I do not know" when it has not seen the like.

## A repair that fits in one line: what if?

Back to the robot and the box. Let $$a$$ be the action that was really done, and $$z_{\text{obs}}$$ the embedding of what was really seen after it. Here we keep the letter of the paper: this $$z$$ is an embedding and not the hidden variable.

A predictor trained with a squared error gives the average result $$\mu(a)$$ for each action, from the state that it sees. The paper writes $$\mu(z_t,a)$$. The start is the same in both terms, so we leave it out. How would *this* world look after another action $$a'$$? Balestriero, LeCun and Varaku (November 2026) propose:

$$
\hat z(a')=z_{\text{obs}}+\mu(a')-\mu(a)
$$

In words: take what really happened, and add the difference that the model expects between the two actions.

**By hand.** A boat can steer north or east, and a current pushes it. Positions are two numbers.

- On average, north ends at $$\mu(\text{north})=(0,\,2)$$ and east at $$\mu(\text{east})=(2,\,0)$$.
- Today the boat steered north and ended at $$z_{\text{obs}}=(0.6,\,1.5)$$. So the current pushed it by $$(0.6,-0.5)$$.
- What if it had steered east? $$(0.6,1.5)+(2,0)-(0,2)=(2.6,\,-0.5)$$.

The plain predictor says $$(2,0)$$ and forgets the current of today. The repaired guess keeps it.

Why does it work? Write the seen result as average plus surprise, $$z_{\text{obs}}=\mu(a)+u$$. Then the formula gives $$\mu(a')+u$$: the new action with the old surprise. That is exact under two conditions: the surprise does not depend on the action, and the model's expected difference is right. The boat must also not choose its course *because of* a current that the model cannot see.

If the current is stronger in the east, the guess is off by the difference. With a true end at $$(2.9,-0.1)$$ the error is $$\sqrt{0.3^2+0.4^2}=0.5$$.

{{SCENE:jp_g8_whatif|The boat steered north. Violet is the drift away from the average on that day. Carry it over to the other action and you have the answer to "what if?". In the last mode the current differs in the east, and the guess misses.}}

> [!PAPER] Balestriero, LeCun and Varaku (November 2026, preprint) · Figure 1 · page 1
> [![Figure 1 of the paper: the what-if prediction from an observed result and two average predictions](/img/jepa/papers/g8-what-if.png)](/img/jepa/papers/g8-what-if.png)
>
> **What it says:** a trained JEPA world model already has the two averages. The answer to "what if" needs no new training, when the surprise adds to the action in the same way everywhere.
>
> **What it means:** it is a clean answer to a question that JEPA could not answer before. It is also a strong condition. A box at the edge of a table does not add up like a boat in a current: one push too many, and it falls.

## 4. Plans over minutes

**What is missing.** Today's planners imagine a few steps. With a look ahead of 5 and the goal 20 steps away, success is about 40% in simulation. The true simulator in place of the model does no better. A breakfast needs thousands of steps.

**Why it is hard.** Looking further helps, but it costs more, errors add up, and the number of possible plans explodes. People plan in layers: "make tea" before "lift the hand". [Layers](jepa-hierarchy.md) were a central part of the 2022 plan.

**Who works on it.** In April 2026, HWM put a second predictor with larger jumps on top of a frozen encoder. On a real arm with one goal photo, a cup went from 0% to 70% ([robots](jepa-robots.md) has the table). H-JEPA (October 2026) goes further and learns the levels themselves.

> [!PAPER] Zhang, Terver et al. (October 2026, preprint) · Figure 1 · page 1
> [![Figure 1 of the H-JEPA paper: levels with different time steps and their planning results](/img/jepa/papers/g8-hierarchy.png)](/img/jepa/papers/g8-hierarchy.png)
>
> **What it says:** in a simulated maze, three levels raise success from 18% to 73%, with less computing in the planner. The flat model stays near 30% even with far more computing.
>
> **What it means:** a large step in one of four simulated tasks. On Push-T the same three levels made it worse, 17% against 40% for the flat model. With real robot video the authors tested plans only on recorded films, and no robot moved.

**What would convince us.** A real robot that does a task of ten stages from one goal picture, without sub-goals chosen by people.

## 5. Memory

**What is missing.** V-JEPA 2 sees a few seconds at a time. Ask what was in the drawer ten minutes ago, and there is no place where the answer could be.

**Why it is hard.** Attention over long video is costly, and a loss that hides patches inside a short clip never asks for old facts.

**Who works on it.** Two lines. One trains for it. In the study of the hidden ball, 16,000 more steps with the usual tube masks kept moving objects for 1.1 to 1.6 seconds. That is a start, and it is far from a drawer.

The other line asks what is stored at all. A study of October 2026 finds that LeWorldModel's embeddings say *where* a thing is and not *how fast* it moves. A linear probe on three frames in a row did not find the speed either. The authors add a part that is trained to hold it.

**What would convince us.** A model that answers about objects out of sight for minutes, with the camera moving.

## 6. Learn from fewer actions

**What is missing.** Video is plenty, and video with the robot's commands is rare. Each robot has other joints.

**Why it is hard.** From a picture alone, one cannot always tell what was done and what just happened.

**Who works on it.** LaFree (December 2026) learns to guess hidden actions from video first and then trains on labels for 1% of the episodes. Its authors report 75% success over four tasks. A LeWorldModel has 64 to 66% there, whether it gets 1%, 10% or all of the labels. Most of the gain comes from one task, Push-T, and all of it is in simulation. RoboJEPA goes the other way and collects: 6,692 hours with actions, from 12 types of robot.

**What would convince us.** A new robot that learns from one hour of its own data and many hours of other people's video.

## Behind all six: fair tests

A wrong test can make each of these look solved. In 2026 the field began to clean up. *stable-worldmodel* gives one code base for many world models and tasks. [The shortcut in IntPhys](jepa-intuitive-physics.md) was found and repaired. *JEPA's Last Exam* asks for more than one number.

Four habits would help most, and they cost little:

1. a constant answer as a control,
2. an untrained network as a control,
3. several seeds, with the spread printed,
4. a second group that repeats the test.

## The newest work, by date

The month is the first month on arXiv. Most are preprints, and some have a conference by now.

| Month | Work | Why it matters |
|---|---|---|
| Mar 2026 | [V-JEPA 2.1](jepa-v-jepa-2-1.md), [LeWorldModel](jepa-leworldmodel.md) | fine detail; a small world model on one graphics card |
| Apr 2026 | HWM, CoRL 2026 | a real arm plans its own sub-goals |
| May 2026 | Alrasheed et al., NeurIPS 2026 | an outside group finds JEPA features steady under damage |
| Jul 2026 | The JEPA paradox in language | measures why [text](jepa-text.md) is hard |
| Aug 2026 | LeVJEPA | video without slow copy and predictor |
| Sep 2026 | The planning limits; time series test | a far goal defeats a short look ahead; mixed results for forecasts |
| Oct 2026 | H-JEPA; RoboJEPA | levels learned together; 8 billion weights |
| Oct 2026 | Hidden ball; CT scans | what the predictor loses |
| Nov 2026 | What if; S-JEPA, WACV 2027; JEP-AV | other actions; several futures; the IntPhys shortcut |
| Dec 2026 | Language-Reasoning JEPA, ICLR 2027 | planning over steps of a puzzle |
| Dec 2026 | A proof against JEPA and LeJEPA | every best solution can drop the task |

The list runs to the end of December 2026.

## Our judgement

This part is our opinion, built on the three pages before.

**Proven** is a strong word, and we use it for one thing. As a way to learn features from video, JEPA works: for motion, with few labels, and when the picture is bad. At least a part of this was measured from outside.

**Promising** is the small, fast world model for short plans. The speed is real. The success comes from simple games and from robot tests with 10 to 50 tries.

**Not shown** are plans over minutes on a real robot. Nor is a JEPA that replaces a language model, or DINOv3 for still pictures. Here others are ahead today.

And the deepest point: the promise of JEPA is that it ignores what cannot be foretold. The risk of JEPA is the same sentence. Problem 1 decides which of the two wins. If we could read only one paper next year, it would be the one that solves it.

What would change our mind? For the better: a real robot with a task of many stages and no help, or the repair of problem 1 shown by outsiders. For the worse: a model that paints or writes its future and beats JEPA at equal cost, on planning.

## Summary

- The order of weight: keep what matters, a score for progress, several futures and doubt, long plans, memory, fewer action labels.
- Each has a serious paper from 2026, and none is solved.
- "What if" has a one-line answer: what was seen, plus the expected difference between the two actions. It is exact only when the surprise does not depend on the action and the expected difference is right.
- Layers can help: a simulated maze went from 18% to 73%, and a real arm with one goal photo from 0% to 70%. On Push-T they hurt.
- Fair tests need constant and untrained controls, several seeds and a second group.
- Our judgement: good for video features, promising for short plans, not shown for plans over minutes and for language.

Not everyone agrees with this balance, and some of the sharpest people in the field disagree with each other.

## References

1. Chen (2026). [Why JEPA and LeJEPA Can Fail at Every Global Optimum](https://arxiv.org/abs/2612.26987). De Melo Costa et al. (2026). [Drive vs. Decay](https://arxiv.org/abs/2610.02344). NeurIPS 2026.
2. Wang et al. (2026). [Temporal Straightening for Latent Planning](https://arxiv.org/abs/2603.12231). ICML 2026. [Value-Guided Action Planning with JEPA](https://arxiv.org/abs/2601.00844) (2026). Oved and Wolf (2026). [Short Hops, Long Plans](https://arxiv.org/abs/2612.11606).
3. Gögl and Yau (2026). [Var-JEPA](https://arxiv.org/abs/2603.20111). ICML 2026. Giakoumoglou et al. (2026). [S-JEPA](https://arxiv.org/abs/2611.09302). WACV 2027. Huang (2026). [MDN-VJEPA](https://arxiv.org/abs/2610.13956). Rice and Dudley (2026). [GP-JEPA](https://arxiv.org/abs/2612.36031).
4. Baur, Samek and Ma (2026). [Not All World Models Can Doubt](https://arxiv.org/abs/2611.34830).
5. Balestriero, LeCun and Varaku (2026). [Counterfactual World Models](https://arxiv.org/abs/2611.24778).
6. Alrasheed, Azam and Akhtar (2026). [The Planning Limits of Latent World Models](https://arxiv.org/abs/2609.39235). Zhang, Terver et al. (2026). [H-JEPA](https://arxiv.org/abs/2610.06805). Zhang et al. (2026). [Hierarchical Planning with Latent World Models](https://arxiv.org/abs/2604.03208), HWM. CoRL 2026.
7. Xie and Alanwar (2026). [Tracking Is Not Permanence](https://arxiv.org/abs/2610.07355). Zhang et al. (2026). [The Velocity Blind Spot](https://arxiv.org/abs/2610.04585).
8. Cornelissen, Leroux and Simoens (2026). [LaFree World Model](https://arxiv.org/abs/2612.51122). Zholus et al. (2026). [RoboJEPA](https://arxiv.org/abs/2610.10515).
9. Maes et al. (2026). [stable-worldmodel](https://arxiv.org/abs/2605.21800). He et al. (2026). [JEPA's Last Exam](https://arxiv.org/abs/2612.45727).
