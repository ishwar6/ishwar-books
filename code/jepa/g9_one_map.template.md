---
title: "JEPA on One Map: Revise 40 Pages in 20 Minutes"
description: "The whole JEPA section on one map. Then each stage in two minutes: the idea, the formula to remember and the question to ask yourself."
date: 2027-01-02
tags: [jepa, world-models, self-supervised-learning]
series: "JEPA, From the Ground Up"
group: 9
motif: graph
accent: "#4fd1a1"
---

What does JEPA predict? Why can its loss be perfect and the model dead? Why does a round cloud help, and why can a robot with a good model still miss the cup?

If you can answer these four aloud, you have kept most of this section. If not, you need about 20 minutes, and no notes of your own.

Reading a page again feels like learning, but mostly the page just looks familiar. To remember, pull the idea out of your head first, and check it after that. So every map here has a button that hides its notes.

{{BIG}}

## Twenty minutes, in this order

1. **Two minutes.** Hide the notes of the big map. Say one sentence for each branch, then look.
2. **Two minutes for each stage.** Read the question first and answer it aloud. Then read the text, write the formula from memory, and test yourself on the small map.
3. **The last two minutes.** Look at the table at the end. Note the one page you could not explain, and open only that one.

Do it again after a day, after a week and after three weeks. In between, [the cards](jepa-revise-with-cards.md) ask you what you missed.

## Stage 1: predict the meaning

**Ask yourself:** a ball can roll left or right. What does a network draw that must name one picture, and what does JEPA do about it?

A JEPA hides a part of its input. It predicts the embedding of this part, not the part itself. So the encoder may leave out what nobody can foretell.

$$
\hat s_y=g_\phi(f_\theta(x),z),\qquad E=D(\hat s_y,s_y)
$$

The context $$x$$ goes through an encoder, and the predictor $$g_\phi$$ guesses the embedding $$s_y$$ of the target. $$z$$ would carry what $$x$$ cannot tell, but most published models leave it out.

<details><summary>Answer</summary>

It draws the average of both pictures: a pale ball left and a pale ball right. If it names a place, it says the middle, where no ball goes. JEPA lets the encoder drop this detail. [Why not pixels](jepa-why-not-pixels.md) has the proof.

</details>

{{MAP:stage-1}}

## Stage 2: energy, and the trap

**Ask yourself:** your loss falls to zero on the first day. Which three numbers do you check before you celebrate?

An energy says how badly two things fit. If you only lower it for good pairs, the easiest answer is one point for everything. That is collapse. Push other pairs up, put a price on a bad cloud, or let only one side learn.

$$
L=E(x,y)+\frac1\beta\ln\sum_{y'}e^{-\beta E(x,y')}
$$

The first part pulls the true pair down. The second pushes every candidate $$y'$$ up, by its probability. Leave the second part out and you have the trap.

<details><summary>Answer</summary>

The spread of the embeddings, the effective rank, and a probe. The spread finds the point, the rank finds the line, and the probe says if anything useful is left. Compare it with an untrained network, because a linear probe can pass a dead model. See [collapse](jepa-collapse.md).

</details>

{{MAP:stage-2}}

## Stage 3: LeJEPA

**Ask yourself:** for which question is a round cloud the best answer, and for which question does it say nothing?

LeJEPA takes the tricks away. It asks for agreement, and it asks that the cloud looks like a round Gaussian. SIGReg tests this on random shadows of the cloud.

$$
\mathcal L=(1-\lambda)\,\text{agreement}+\lambda\,\text{SIGReg}
$$

Inside SIGReg, each point becomes an arrow. The average arrow should be $$e^{-t^2/2}$$. With $$\lambda=0.05$$ there is one weight to choose.

<details><summary>Answer</summary>

It is the safe bet for a simple probe when nobody knows the task yet. It says nothing about what the embeddings contain. See [why a Gaussian](jepa-why-a-gaussian.md).

</details>

{{MAP:stage-3}}

## Stage 4: pictures

**Ask yourself:** why does the target encoder see the whole photo, although only four blocks are the target?

I-JEPA shows about a quarter of a photo to the encoder. The predictor names the embeddings of four hidden blocks. The targets come from a slow copy of the encoder.

$$
\mathcal L=\frac1M\sum_{i=1}^M\sum_{j\in B_i}\lVert\hat s_j-s_j\rVert^2
$$

$$B_i$$ is one of $$M$$ blocks, and $$j$$ a patch in it. No term forbids the collapse. Three parts of the training hold it off: the predictor, the blocked gradient and the slow copy. Why this works is only partly understood.

<details><summary>Answer</summary>

So that the embedding of each patch knows its surroundings. Cutting at the output, and not at the input, was worth 11 points: 67.3% against 56.1%. See [I-JEPA](jepa-i-jepa.md).

</details>

{{MAP:stage-4}}

## Stage 5: video

**Ask yourself:** a model scores 98% on a physics test. What would you test before you say that it knows physics?

In a film, a hidden patch often still shows in another frame. So V-JEPA hides a tube through all frames. It also changed the loss from squares to absolute values.

$$
\mathcal L=\frac1M\sum_{k=1}^M\lVert\hat s_k-\text{sg}(s_k)\rVert_1
$$

$$M$$ counts the hidden tokens, and sg blocks the gradient. Squares teach the mean, absolute values the median.

<details><summary>Answer</summary>

Whether a detector without any physics can do it too. One did, with 99.8%, because the impossible films had a faint change of noise. See [intuitive physics](jepa-intuitive-physics.md).

</details>

{{MAP:stage-5}}

## Stage 6: world models that act

**Ask yourself:** a probe reads the position from the embedding almost perfectly. Why can the planner still get lost?

Give the predictor an action, and it says what happens if you act. To plan, keep the weights still and search for the actions that end near the goal. Do one step, look, and plan again.

$$
\hat s_{t+1}=g_\phi(\hat s_t,a_t),\qquad\min_{a_0,\dots,a_{H-1}}D(\hat s_H,s_g)
$$

$$s_g$$ is the embedding of the goal picture, and $$H$$ the number of steps that you look ahead.

<details><summary>Answer</summary>

The probe asks if the information is there. The planner needs the straight distance to be right, and the space can be bent. In our test the position was known to 0.37 pixels, and only 27% of the goals in the same room were reached. See [good prediction, bad plan](jepa-good-prediction-bad-plan.md).

</details>

{{MAP:stage-6}}

## Stage 7: beyond vision, and the verdict

**Ask yourself:** "Language models make errors that grow, so we need JEPA." What is right in this sentence, and what does not follow?

JEPA is strong on motion and steady when a picture is damaged. It learns what is easy to foretell, and that is not always what matters. On text, no gain is sure above a strong start. In forecasting it is a draw: 24 cases better, 25 worse.

$$
\text{share of right answers}\;\to\;\frac r{r+e}
$$

Here $$e$$ is the chance of an error in a step, and $$r$$ the chance of a repair. With 1% errors and 20% repairs, 95% are right at any moment of a long answer, though nearly all had an error on the way. Without repair the share goes to zero.

<details><summary>Answer</summary>

Errors do grow if nothing repairs them. But a world model that rolls forward has the same problem. So it is no argument for JEPA alone. See [the debate](jepa-the-debate.md).

</details>

{{MAP:stage-7}}

## Stage 8: the maths

**Ask yourself:** can you get from the energy to SIGReg without a gap, and from one wrong number to a cart that still arrives?

Two chains hold all formulas: [learning](jepa-the-maths-of-learning.md), on four balls, and [acting](jepa-the-maths-of-acting.md), on one cart. If you have time for three lines only, write these:

$$
\begin{aligned}L_i&=E_{ii}-F_i\\T&=0.409\,N\text{ at the collapse}\\\text{new way}&=\Big(1-\frac1{wH}\Big)\text{ old way}\end{aligned}
$$

The first is InfoNCE: own energy minus free energy. The second is the price of a collapsed batch of $$N$$ points in SIGReg. The third says why looking again repairs a model with a wrong belief $$w$$.

<details><summary>Answer</summary>

Energy, share, free energy, InfoNCE, three prices, one blocked side, round cloud, average arrow, SIGReg. Then: median, rollout, plan cost, search, look again. If one link is missing, its neighbours tell you what it must do.

</details>

## Which page for which problem?

| The problem | First look at | What it does not solve |
|---|---|---|
| The loss is perfect, the probe is bad | [collapse](jepa-collapse.md) | it finds the fault, not the cure |
| Too many tricks to tune | [LeJEPA](jepa-lejepa-tested.md) | a weak push near the collapse |
| Few labels, many photos | [I-JEPA results](jepa-i-jepa-results.md) | DINOv2 is often stronger |
| Motion matters | [V-JEPA 2](jepa-v-jepa-2.md) | fine borders of objects |
| A robot, and few recordings | [robots](jepa-robots.md) | far goals from one photo |
| Good model, lost agent | [good prediction, bad plan](jepa-good-prediction-bad-plan.md) | a door also needs a longer look |
| The goal is far away | [hierarchy](jepa-hierarchy.md) | H-JEPA has not yet steered a real robot step by step |
| You want to start today | [start here](jepa-start-here.md) | your own question: bring one |

**Next:** let something else ask the questions: [the cards](jepa-revise-with-cards.md).

## References

- M. Assran et al. (2023), [I-JEPA](https://arxiv.org/abs/2301.08243), and (2025), [V-JEPA 2](https://arxiv.org/abs/2506.09985).
- R. Balestriero, Y. LeCun (2025), [LeJEPA](https://arxiv.org/abs/2511.08544).
- L. Maes et al. (2026), [LeWorldModel](https://arxiv.org/abs/2603.19312).
