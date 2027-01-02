---
title: "Planning With a World Model: CEM, MPPI and MPC by Hand"
description: "How a world model chooses actions: imagine many plans, keep the best, repeat. CEM, MPPI and gradients worked out by hand, and a wall that stops all three."
date: 2027-01-02
tags: [jepa, world-models, robotics, maths]
series: "JEPA, From the Ground Up"
group: 6
motif: graph
accent: "#4fd1a1"
---

An agent stands in a room. The goal is in the next room, and there is a door. The agent has a **perfect** model of this world: whatever it imagines is exactly what would happen. Before each step it imagines 200 plans, five times over. Then it does the first step of the average of the best twenty.

We let it try 60 times. It reached the goal **0** times. Each time it walked straight to the wall and stayed there, looking at the goal through the bricks.

Then we changed one line of the program. Not the model, not the search, only how "far from the goal" is measured. It reached the goal **60** times out of 60.

This page explains both numbers. It needs no neural network, only a small grid and some sums.

> [!TIP] The whole idea in one minute
> A world model says what happens if you act. Planning turns this around: which actions make the thing happen that I want? Give every plan an **energy**: how far from the goal does it end? Then search for the plan with the lowest energy. The usual search tries many random plans, keeps the best few, tries new ones near them, and repeats. Then do only the **first** step, look at the world again, and plan anew.

## Planning is learning with the roles swapped

Training a network means: the data stand still, and the weights move until the loss is small. Planning is the mirror image. The weights stand still, and the **actions** move until the energy is small.

We need four things. $$s_0$$ is the embedding of what the agent knows now: [the state](jepa-world-models.md), not only one picture. $$s_g$$ is the embedding of the goal, for example of a goal picture. $$g_\phi$$ is the predictor, and $$H$$ is the **horizon**, the number of steps that we look ahead. First comes the imagination, step by step:

$$
\hat s_0 = s_0, \qquad \hat s_{t+1} = g_\phi(\hat s_t, a_t)
$$

Then the [energy](jepa-energy.md) of the whole plan. It is low if the plan ends near the goal:

$$
E(a_0, \dots, a_{H-1}) = D(\hat s_H, s_g)
$$

$$D$$ is a distance, such as the sum of squared differences. And planning is this line:

$$
a^*_{0:H-1} = \arg\min_{a_0, \dots, a_{H-1}} E(a_0, \dots, a_{H-1})
$$

In words: among all allowed lists of $$H$$ actions, take the one with the lowest energy. The star marks the winner.

Often the energy adds up the distance at every step, not only at the last one:

$$
E_{\text{all}} = \sum_{t=1}^{H} D(\hat s_t, s_g)
$$

This version likes plans that arrive **early**. We will see that the difference is not small.

> [!PAPER] Assran et al. (2025), V-JEPA 2 · §3 · page 11
> [![Planning with V-JEPA 2-AC: two predictors in a row, a goal image and the distance between them](/img/jepa/papers/g6-vjepa2-planning.png)](/img/jepa/papers/g6-vjepa2-planning.png)
>
> **What it says:** a plan is found by "minimizing the L1 distance between" the imagined state and the goal. The loss is optimised "with respect to the actions", and the search is the cross-entropy method.
>
> **What it means:** read it from left to right. The same encoder turns the picture of now and the picture of the goal into embeddings. Between them, the predictor walks step by step with the actions $$a_1$$ to $$a_t$$. The hills above the actions are bell curves: the plan starts as pure chance, and the search makes the hills narrow. No arrow goes back into the networks. They are finished.

## Six plans on a grid

Now with numbers. Let the embedding be the place of the agent, and let the model be $$\hat s_{t+1} = \hat s_t + a_t$$. The start is $$(0,0)$$, the goal is $$(3,1)$$, and we look $$H = 3$$ steps ahead. The energy is the squared distance from the last place to the goal. Places and actions may be any numbers. We chose six plans with whole numbers, so that you can check them:

| Plan | $$a_0$$ | $$a_1$$ | $$a_2$$ | Ends at | Energy |
|---|---|---|---|---|---|
| A | (1, 0) | (1, 0) | (1, 0) | (3, 0) | 1 |
| B | (1, 1) | (1, 0) | (0, 0) | (2, 1) | 1 |
| C | (0, 1) | (0, 1) | (1, 0) | (1, 2) | 5 |
| D | (1, 0) | (1, 1) | (1, 0) | (3, 1) | **0** |
| E | (1, −1) | (1, 0) | (1, 0) | (3, −1) | 4 |
| F | (−1, 0) | (0, 0) | (1, 1) | (0, 1) | 9 |

Check one: plan C ends at $$(1,2)$$, so its energy is $$(1-3)^2 + (2-1)^2 = 5$$.

{{SK:pl_hand|In short: six random walks from the same start. Only the end of a walk counts here. Green: the three that the search keeps.}}

Plan D is a gift. In a real problem, with 7 numbers per action, no random plan hits the goal. So what do we do with plans that are only **nearly** good?

## The cross-entropy method: keep the best, try again near them

> [!DEFINITION] Cross-entropy method (CEM)
> A search that draws many random plans from a bell curve and keeps the best few, the **elites**. It moves and narrows the curve until it fits them, and draws again.

One round has three steps:

1. Draw $$N$$ plans. Every action $$a_h$$ comes from a bell curve with mean $$\mu_h$$ and standard deviation $$\sigma_h$$.
2. Imagine all of them with the model, and sort them by energy.
3. Keep the $$K$$ best, and compute the new curve from them:

$$
\mu_h = \frac1K \sum_{k \in \text{elites}} a_h^{(k)}, \qquad \sigma_h^2 = \frac1K \sum_{k \in \text{elites}} \big(a_h^{(k)} - \mu_h\big)^2
$$

Here $$a_h^{(k)}$$ is step $$h$$ of plan $$k$$. The two formulas are only the average and the spread of the good plans, for each number of an action on its own.

On our grid with $$K = 3$$ the elites are D, A and B. The new mean of the first step is $$\big((1,0) + (1,0) + (1,1)\big)/3 = (1, 0.33)$$. The second step gives $$(1, 0.33)$$ and the third $$(0.67, 0)$$. This average plan ends at $$(2.67, 0.67)$$, with the energy $$0.33^2 + 0.33^2 = 0.22$$.

The spread tells us even more. All three elites begin with one step to the right, so the spread of that number is **0**. They disagree about up or down, so there it is 0.47. The next round draws plans that surely go right and still try both heights. The search has learned something about the problem.

In practice, one small care is needed: a spread of exactly 0 never grows again. With six plans this happens at once. With hundreds of plans and noise in the numbers it is rare, and many programs also set a lower limit.

Nothing here needs a gradient. The model may be a neural network, a game or a wall with a hard edge. CEM only asks: which plan was better?

## Do one step, then plan again

> [!DEFINITION] Model predictive control (MPC)
> Plan $$H$$ steps, do only the first one (or the first few), look at the real world, and plan again from there.

{{SK:pl_loop|In short: the plan is long, but the promise is short. Every look at the world starts again from the truth.}}

It sounds wasteful to throw away most of a plan. But errors can add up. Say a model exaggerates, and each step multiplies its error by 1.1. After five steps the factor is $$1.1^5 = 1.61$$.

A fresh look starts again from the real state, as far as the camera shows it. It does not undo a bad step, and it does not repair the model. But the model is trusted only for a short time.

Here is the whole machine at work in our two rooms.

{{SCENE:jp_g6_plan|Our planner, calculated live. 40 imagined plans in each round, and the six best of them in green. Three rounds of drawing and choosing, then the agent does one step. Compare the three buttons.}}

## MPPI: everybody votes, good plans vote louder

CEM cuts hard: plan 3 counts fully, plan 4 not at all. **MPPI** (model predictive path integral control, 2015) gives every plan a weight instead:

$$
w_k = \frac{e^{-E_k/\lambda}}{\sum_j e^{-E_j/\lambda}}, \qquad \mu_h = \sum_k w_k\, a_h^{(k)}
$$

$$E_k$$ is the energy of plan $$k$$. The number $$\lambda$$ is a **temperature**. (In this section $$\lambda$$ is otherwise the weight of the anti-collapse term. Here we follow the papers on control.) You know this formula: it is a softmax over minus the energies.

With $$\lambda = 1$$ we need $$e^0 = 1$$ for D, $$e^{-1} = 0.368$$ for A and for B, $$e^{-4} = 0.018$$ for E, $$e^{-5} = 0.007$$ for C and almost nothing for F. The sum is 1.761. So D gets $$1/1.761 = 0.568$$, A and B get 0.209 each, E 0.010, C 0.004. The weighted plan ends at $$(2.78, 0.77)$$, with an energy of 0.098. That is better than the 0.22 of CEM, because D has the loudest voice.

{{FIG:pl_lambda|The weights of the six plans for three temperatures, from our script. Cold (0.25): plan D decides nearly alone. Hot (100): everybody has about one sixth, and the energy no longer matters.}}

A low temperature trusts the best plan, and a high one averages everything. With $$\lambda = 100$$ the mixed plan has an energy of 1.06, worse than plan A. With $$\lambda = 0.25$$ it has 0.0006. Cold looks best here, but only because D is perfect and the model is exact. If one plan looks good by an error of the model, a cold MPPI believes it.

> [!PAPER] Williams et al. (2015), MPPI · §III · page 6
> [![A sentence on the meaning of the MPPI update](/img/jepa/papers/g6-mppi-update.png)](/img/jepa/papers/g6-mppi-update.png)
>
> **What it says:** the update is "simply a reward-weighted average" of random changes to the control.
>
> **What it means:** the paper needs four pages of stochastic calculus to get there, and then sums it up in one sentence. The authors use it for a simulated car and a simulated quadrotor, with a model from physics. Ten years later the same idea plans through learned embeddings, for example in PLDM and TD-MPC2. Details differ: the paper also counts the cost of the control itself, and TD-MPC2 lets only the best 64 of its 512 plans vote.

## Gradients: fast, until something blocks the view

If the model is a neural network, we can also ask for the slope. How does the energy change if I change this action a little? Then we walk downhill:

$$
a_h \leftarrow a_h - \eta\, \frac{\partial E}{\partial a_h}
$$

$$\eta$$ is the step size. In our grid world the energy is $$\lVert a_0 + a_1 + a_2 - s_g \rVert^2$$, so the slope is $$2(\hat s_3 - s_g)$$ for each of the three actions. It points away from the goal, and the minus sign turns us round.

Start with the lazy plan "stand still three times". It ends at $$(0,0)$$, with the energy $$9 + 1 = 10$$. With $$\eta = 0.1$$ every action moves by $$0.1 \cdot 2 \cdot (3,1) = (0.6, 0.2)$$. Together they end at $$(1.8, 0.6)$$, so the energy is $$1.2^2 + 0.4^2 = 1.6$$. The next rounds give 0.256 and 0.041: each leaves 16% of the energy.

For a network, one backward pass gives all slopes at once. That can be far cheaper than hundreds of random plans.

But the slope knows only the next centimetre. Put a wall in between. Before the wall, the slope says "go right". At the wall, pushing harder changes nothing, so that slope is zero, and the plan stays. Such a place, lower than everything near it but not the goal, is called a **local minimum**. The energy of a network can have many.

In the [DINO-WM](jepa-dino-wm-and-pldm.md) paper, gradient planning without new looks reached 0.22 in a maze and 0.28 on a pushing task. CEM reached 0.80 and 0.86 there. A [larger study of 2025](https://arxiv.org/abs/2512.24497) found gradients best on two smooth arm tasks, and poor on navigation.

But the embedding has a say too. [Temporal straightening](https://arxiv.org/abs/2603.12231) (preprint, March 2026) trains an encoder so that films become straighter lines in its space. Its authors report that planning with gradients and fresh looks then rises from 7% to 100% in a world with a wall.

## The wall that no planner could pass

Back to the two rooms. Each room is 5 wide and 10 high. The start is $$(2,2)$$. The goal is $$(4,6)$$ in the same room, or $$(8,2)$$ in the other. The door is far up, between 7 and 8.5.

A step has a length of at most 1. The horizon is 5, and the energy is the squared distance, added up over the five steps.

Each planner got 60 tries (three seeds with 20 tries each). A try counts if the agent comes closer than 0.5 to the goal within 30 steps.

```python
def cem(rng, s, g, H, cost, every=True, N=200, K=20, rounds=5):
    m, d = np.zeros((H, 2)), np.ones((H, 2))              # mean and spread of every action
    for _ in range(rounds):
        p = m + d * rng.standard_normal((N, H, 2))        # 200 plans
        top = np.argsort(roll(s, p, g, cost, every))[:K]  # imagine, sort, keep 20
        m, d = p[top].mean(0), p[top].std(0)
    return m
```

| Goal | Energy | CEM | MPPI | Gradient |
|---|---|---|---|---|
| same room | straight line | 100% | 100% | 100% |
| other room | straight line | **0%** | **0%** | **0%** |
| other room | way on foot | 100% | 100% | 100% |

All three planners fail in the same way: they end near $$(5, 2)$$, flat against the wall. Compare two plans from $$(4.95, 2)$$, where the goal is 3.05 away. Standing still for five steps costs $$5 \cdot 3.05^2 = 46.5$$. Five steps up, towards the door, cost $$46.5 + 1 + 4 + 9 + 16 + 25 = 101.5$$. So the search is not wrong. It prefers the cheaper plan, and the cheaper plan stays at the wall.

{{SK:pl_wall|In short: the energy asks "how near does it look?" The agent needs to know "how long do I still walk?"}}

A bigger search did not help here. With 2,000 plans and ten rounds it was again 0 of 15 tries.

What about a longer look? A plan by hand needs 12 steps through the door. So we gave CEM 15 steps and the energy of the last place only, where this plan has an energy of almost 0. Still 0 of 60 tries, and 0 of 15 with 2,000 plans.

We counted why. Of 1.8 million imagined plans, 3,572 went through the door, about one in 500. **None** of them ended at the goal.

A plan that has just passed the door stands at about $$(5.5, 7.5)$$, and its energy is $$2.5^2 + 5.5^2 = 36.5$$. A plan that waits at the wall has 9. So the search saw the door and threw it away: only 14 of those plans became elites.

Then the one changed line. We measure the **way on foot**. As long as the wall is between the agent and the goal, the distance goes through the middle of the door, $$d = (5, 7.75)$$:

$$
D(s, s_g) = \big(\lVert s - d \rVert + \lVert d - s_g \rVert\big)^2
$$

Everything else stays, also the short horizon. Now standing still at the wall costs 748.6, and five steps up cost 436.5. The agent goes.

CEM and MPPI need 12 steps on average, as many as our plan by hand, and the gradient needs 15.6. We helped, of course: we told the energy where the door is.

Can an embedding learn such a distance from films? [A study](https://arxiv.org/abs/2601.00844) (January 2026) trains it to match the cost of reaching the goal. Its authors report 0.63 instead of 0.54 in small mazes. That helps, but it is far from solved. More on [its own page](jepa-good-prediction-bad-plan.md).

Another way out is to plan on two levels: [first the door, then the steps](jepa-hierarchy.md).

One more line from our runs. We let CEM look only at the energy of the **last** step, with the goal in the same room. It reached the goal in 82% of the tries, against 100% with the sum over all steps. "Be there in five steps" is a true promise, also if you renew it for ever. The authors of the EB-JEPA library report the same direction for a learned model and MPPI: 89% against 97%.

## What one decision costs

Planning is paid in **imagined steps**: plans × rounds × steps ahead.

| Planner | Plans | Rounds | Steps ahead | Imagined steps for one decision |
|---|---|---|---|---|
| PlaNet (2018) | 1,000 | 10 | 12 | 120,000 |
| V-JEPA 2-AC (2025) | 800 | 10 | 1 | 8,000 |
| Cosmos, in the V-JEPA 2 paper | 80 | 10 | 1 | 800 |
| our two rooms | 200 | 5 | 5 | 5,000 |

The last column is our multiplication. Our gradient planner was no bargain: it measured its slopes by trial, which cost 10,000 imagined steps. A network would use backward passes.

The authors of V-JEPA 2 report 16 seconds for one decision, and 4 minutes with Cosmos, on the same card. That is 15 times longer, with a tenth of the plans. Per imagined step the factor is 150.

To guess an embedding was much cheaper here than to make a video. This is the strongest practical argument for planning with a JEPA.

Two details decide more than they seem to:

- **The number of steps ahead.** The price grows with $$H$$, and so do the errors. V-JEPA 2-AC looked one step ahead on the real robot.
- **How the noise is drawn.** Some models take five small actions as one block. If you draw the five independently, they partly cancel: their average has a spread of $$1/\sqrt5 = 0.45$$, not 1. The cloud then stays near the agent. A [preprint of November 2026](https://arxiv.org/abs/2611.41001) found this in published planners. Drawing one action per block and repeating it was better in all nine main comparisons.

## Summary

- Planning means: weights fixed, actions free, find the plan with the lowest energy.
- CEM draws plans, keeps the best few, and fits mean and spread to them. In our example one round gives the energy 0.22.
- MPPI weights all plans by $$e^{-E/\lambda}$$. With $$\lambda = 1$$ the same six plans give 0.098.
- Gradients follow the slope of the energy. They can be cheap, but they stop in local minima.
- MPC does one step and plans again, so the model is trusted only for a short time.
- With a perfect model and a straight-line energy, all three planners reached a goal in the next room in 0% of the tries. With the way on foot it was 100%.
- The price is plans × rounds × steps. Cheap imagined steps are what makes a JEPA planner usable.

We had the true world as our model. Now we have to learn one from films, and the first question is [whether to train the eye as well](jepa-dino-wm-and-pldm.md).

## References

- Hafner et al. (2018), [Learning Latent Dynamics for Planning from Pixels](https://arxiv.org/abs/1811.04551) (PlaNet, CEM in a learned state space).
- Williams, Aldrich and Theodorou (2015), [Model Predictive Path Integral Control](https://arxiv.org/abs/1509.01149).
- Assran et al. (2025), [V-JEPA 2](https://arxiv.org/abs/2506.09985), section 3 and table 3.
- Zhou et al. (2024), [DINO-WM](https://arxiv.org/abs/2411.04983), table 8.
- Terver et al. (2025), [What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?](https://arxiv.org/abs/2512.24497)
- Terver et al. (2026), [EB-JEPA](https://arxiv.org/abs/2602.03604), table 4.
- [Preprint 2611.41001](https://arxiv.org/abs/2611.41001) (November 2026), on how the noise of sampling planners is drawn.
- Wang et al. (2026), [Temporal Straightening for Latent Planning](https://arxiv.org/abs/2603.12231), table 1.
- Destrade et al. (2026), [Value-guided Action Planning with JEPA World Models](https://arxiv.org/abs/2601.00844), table 2.
- Our script: `code/jepa/g6_planning.py`.
