---
title: "The Maths of JEPA World Models: 12 Formulas on One Cart"
description: "Median loss, rollout, error growth, plan cost, CEM, MPPI, MPC, the LeWorldModel loss, distances and two levels: one cart on a rail, worked by hand."
date: 2027-01-02
tags: [jepa, maths, world-models, robotics]
series: "JEPA, From the Ground Up"
group: 9
motif: graph
accent: "#4fd1a1"
---

Push a cart with force 1, and it rolls one metre. You film this three times. In two films it lands at 1. In the third a wheel slips, and it lands at 0.4.

A model that learns from these films with a **squared** error believes that a push moves the cart by 0.8. This one wrong number then walks through the whole page.

It makes a one-step error of 0.2 and a two-step error of 0.4. It makes a plan that misses the goal by **half a metre**. Then one simple idea repairs it, and nobody has to train the model again.

Twelve formulas lie on this way. They are the formulas of [video](jepa-v-jepa.md), [planning](jepa-planning.md) and [world models](jepa-world-models.md), in the order in which you need them.

> [!TIP] The whole idea in one minute
> A world model takes a state and an action and guesses the next state. Its errors add up when it runs on its own guesses. To **plan**, search for the actions whose imagined end is near the goal. **CEM** keeps the best few plans, **MPPI** lets all of them vote, and a gradient walks down the slope. The plan is only as good as the model, so do one step and **look again**. And "near" must mean something: the learned space may not collapse, and it should not bend.

{{SK:g9_act_chain|The way of the page. The first row makes the model, the second uses it, the third asks when the distance to the goal can be trusted.}}

## The running example

The cart stands on a rail. Its place is one number, and here the embedding $$s$$ is this place. The action $$a$$ is the push. The world and the model do this:

$$
\text{world: }s+a\qquad\qquad\text{model: }\hat s=s+0.8\,a
$$

The cart starts at 0. The goal is $$s_g=2$$, and we may push twice.

## Making the model

**1. The median loss.** Which single guess $$c$$ is best for the films 1, 1, 0.4?

$$
L_1(c)=\frac13\sum_i|y_i-c|,\qquad L_2(c)=\frac13\sum_i(y_i-c)^2
$$

Each $$y_i$$ is a place where the cart landed. Look at the slopes. In $$L_2$$ each film pulls with the force $$2(c-y_i)$$, so far films pull harder. The forces cancel at the **mean**, 0.8.

In $$L_1$$ every film pulls with the same force, to the left or to the right. The forces balance when as many films lie below as above. That is the **median**, 1.

| Guess | $$L_1$$ | $$L_2$$ |
|---|---|---|
| 1 | **0.2** | 0.12 |
| 0.8 | 0.267 | **0.08** |

[V-JEPA](jepa-v-jepa.md) changed from squares to $$L_1$$.

**Without this change** one slipped wheel moves every guess. The median has a price too: it is silent about the slip.

We now keep the squared version, 0.8, because we want to see what an error does.

**2. The action-conditioned predictor.** Let the pushes be +1 and −1, equally often. What can a model say that does not see the push?

$$
\hat s_{t+1}=g_\phi(s_t,a_t)\qquad\text{instead of}\qquad\hat s_{t+1}=g_\phi(s_t)
$$

$$g_\phi$$ is the predictor with its weights $$\phi$$. Blind to the push, every guess between −1 and 1 has the mean absolute error **1**. With the push, our lazy model has 0.2.

**Without the action** there is also nothing to search for later.

**3. Two losses: with help, and without.** Push 1 and 1. The cart is at 0, 1, 2. In **teacher forcing** each step starts from the true place. In a **rollout** the second step starts from the first guess:

$$
\mathcal L_{\text{tf}}=\frac1T\sum_{t=1}^T\lvert g_\phi(s_t,a_t)-s_{t+1}\rvert,\qquad\mathcal L_{\text{roll}}=\lvert g_\phi(g_\phi(s_1,a_1),a_2)-s_3\rvert
$$

$$T$$ is the number of steps. With help, the guesses are 0.8 and 1.8, and both miss by 0.2. Without help, they are 0.8 and 1.6, and the last one misses by **0.4**.

[V-JEPA 2-AC](jepa-robots.md) adds the two: $$0.2+0.4=0.6$$. Now write $$w$$ for our 0.8. The first loss is $$1-w$$, and the second is $$2(1-w)$$. So the rollout pushes twice as hard on the same fault.

**Without it** the model never practises on its own guesses. A planner uses nothing else.

**4. The error that grows.** How bad is step $$H$$? Each step adds a fresh error $$\delta$$ and multiplies the old one by $$A$$. In the worst case all errors point the same way:

$$
e_{t+1}=A\,e_t+\delta\quad\Rightarrow\quad e_H=\delta\,(1+A+\dots+A^{H-1})=\delta\,\frac{A^H-1}{A-1}
$$

For the last step, multiply the sum by $$A$$ and subtract the sum: only $$A^H-1$$ survives. On a rail nothing shrinks or stretches, so $$A=1$$, and the sum is simply $$H\delta$$. With $$\delta=0.2$$:

| | 5 steps | 10 steps |
|---|---|---|
| $$A=0.9$$, the world forgets | 0.82 | 1.30 |
| $$A=1$$, the rail | 1.00 | 2.00 |
| $$A=1.1$$, the world stretches | 1.22 | 3.19 |

For $$A=0.9$$ the error never passes $$\delta/(1-A)=2$$. For $$A=1.1$$ it has no limit.

Our cart is such a case, because it only goes right. With pushes to both sides, errors cancel in part.

**If you forget this**, you judge a model by its one-step loss and wonder about its plans.

{{FIG:g9_grow|The same error of 0.2 per step in three worlds. What the world does with an old error matters as much as the error.}}

## Using the model

**5. The cost of a plan.** Which two pushes are good? Imagine them, and measure the end:

$$
E(a_0,a_1)=(\hat s_2-s_g)^2=\big(0.8\,(a_0+a_1)-2\big)^2
$$

Some systems add up the cost over all steps: $$E_{\text{all}}=\sum_t(\hat s_t-s_g)^2$$. Here are five plans:

| Plan | Pushes | End in the model | $$E$$ | $$E_{\text{all}}$$ |
|---|---|---|---|---|
| A | 1, 1 | 1.6 | 0.16 | 1.60 |
| B | 2, 1 | 2.4 | 0.16 | 0.32 |
| C | 0.5, 1 | 1.2 | 0.64 | 3.20 |
| D | 1, 0 | 0.8 | 1.44 | 2.88 |
| E | 0, 0 | 0 | 4.00 | 8.00 |

With $$E$$, plans A and B are equal. With $$E_{\text{all}}$$, B wins because it is early. And look at A: in the world it ends **exactly** at the goal. The model does not know.

**6. CEM.** How do you find a good plan without a slope? Draw plans, keep the $$K$$ best, and draw the next ones around them:

$$
\mu_h=\frac1K\sum_{k\in\text{best}}a_h^{(k)},\qquad\sigma_h^2=\frac1K\sum_{k\in\text{best}}\big(a_h^{(k)}-\mu_h\big)^2
$$

$$a_h^{(k)}$$ is push $$h$$ of plan $$k$$. With $$K=2$$ we keep A and B. The mean is (1.5, 1), with the spread 0.5 for the first push and **0** for the second. In the model this ends at $$0.8\cdot2.5=2$$, so the energy is 0 after one round.

See the danger in the zero. The second push can never change again.

**Without enough plans to keep**, or a smallest spread, the search freezes early.

**7. MPPI.** Why throw three plans away? Let all of them vote, by their energy:

$$
w_k=\frac{e^{-E_k/\lambda}}{\sum_je^{-E_j/\lambda}},\qquad\mu_h=\sum_kw_k\,a_h^{(k)}
$$

The $$w_k$$ are the votes, and $$\lambda$$ is a temperature here, not the weight of a loss. With $$\lambda=0.5$$ the votes are 0.406, 0.406, 0.156, 0.031 and 0.0002. The mean plan is (1.33, 0.97). It ends at 1.84 and has the energy 0.026.

You know these weights. They are the shares of [formula 2](jepa-the-maths-of-learning.md) with $$\beta=1/\lambda$$. They are also the best answer to a fair question. Among all votes that add up to 1, which give a low average energy, but stay spread out?

$$
\min_w\;\sum_kw_kE_k+\lambda\sum_kw_k\ln w_k=-\lambda\ln\sum_ke^{-E_k/\lambda}
$$

The second sum is small when the votes are spread. To check the value, put $$\ln w_k=-E_k/\lambda-\ln Z$$ into the left side, where $$Z$$ is the sum below the fraction. The energies cancel, and $$-\lambda\ln Z$$ is left: the **free energy** again. With our votes both sides give −0.290.

At $$\lambda=0.1$$ only A and B count, and we are back at CEM. At $$\lambda=1000$$ every plan has about one fifth.

**Without a good temperature** MPPI is either the best plan alone or an average of all.

**8. The gradient.** The model is a network, so it has a slope:

$$
\frac{\partial E}{\partial a_h}=2\,(\hat s_2-s_g)\cdot0.8
$$

Start at (0, 0): the slope is $$2\cdot(-2)\cdot0.8=-3.2$$ for both pushes. A step of size 0.2 gives (0.64, 0.64). The energies are 4, 0.95, 0.23, 0.05. Each step multiplies the distance that is left by $$1-0.4\cdot0.64\cdot2=0.49$$.

**Where the landscape has hills**, this walk stops in the nearest hollow. CEM and MPPI can jump over some of them.

{{SCENE:jp_g9_plans|Every point of the floor is a plan, and the height is its energy. Each search finds the valley of the model. The green line shows where the valley of the world lies.}}

**9. Plan, step, look again.** All searches agree on pushes that add up to $$2/0.8=2.5$$. The world moves by 2.5, and the cart stands **0.5 past the goal**. More search cannot help, because the model is wrong.

So do only the first push, look where the cart is, and plan again. This is model predictive control, or MPC. At every look, plan $$H$$ equal pushes for the way that is left, always with the same $$H$$:

$$
a=\frac{s_g-s}{wH}\quad\Rightarrow\quad(s_g-s)_{\text{new}}=\Big(1-\frac1{wH}\Big)(s_g-s)
$$

$$w=0.8$$ is the belief of the model. With $$H=2$$ the factor is $$1-1/1.6=0.375$$. The way that is left is 2, then 0.75, 0.28, 0.11, 0.04.

When does this work? The factor must lie between −1 and 1, so $$wH>\frac12$$. The model may be wrong by a lot, as long as the look itself is right. But with $$w=0.4$$ and $$H=1$$ the cart jumps over the goal, further each time: 2, −3, 4.5, −6.75.

**Without the new look** the error of 0.5 stays for ever.

## When does distance mean anything?

Until now somebody gave us the place. A real model must learn its embedding, and two things can go wrong.

**10. The LeWorldModel loss.** Let the encoder be one number $$c$$: the place $$x$$ gets the embedding $$cx$$. Take three frames with the cart at −1, 0 and 1, and the push 1 between them. [LeWorldModel](jepa-leworldmodel.md) trains both with one loss:

$$
\mathcal L=\lVert\hat s_{t+1}-s_{t+1}\rVert^2+\lambda\,\text{SIGReg}(S)
$$

$$S$$ is the cloud of all embeddings, and $$\lambda=0.1$$ is the weight of the anti-collapse term. A trained predictor would learn these three frames perfectly. We hold it at 0.8, and the rest stands for what no training removes, such as a slipping wheel. So the prediction misses by $$0.2\,c$$, which costs $$0.04\,c^2$$.

| | Prediction | SIGReg | Loss |
|---|---|---|---|
| $$c=1$$ | 0.04 | 0.033 | **0.043** |
| $$c=0$$, all frames equal | 0 | 1.206 | 0.121 |

The best value is $$c=0.876$$. So an error that stays shrinks the space a little, and SIGReg stops it.

**Without the second term** the best encoder is $$c=0$$: a perfect prediction of nothing.

**11. Straight distance against the real way.** Now the rail runs from −1 to 5, and we bend it into an arc of radius 1. The embedding of place $$x$$ is the point $$(\cos x,\sin x)$$. Nothing is lost, because every place has its own point. The predictor can be perfect too: a push turns the point.

But the planner measures in a straight line. For two places with the way $$\Delta$$ between them:

$$
D^2=2-2\cos\Delta=4\sin^2\frac\Delta2,\qquad\frac{dD^2}{d\Delta}=2\sin\Delta
$$

{{SK:g9_rail|The same rail, straight and bent. On the arc, a ruler puts the places −1 and 5 side by side. For the cart they are six steps apart, the longest way of all.}}

The slope is positive only for $$\Delta<\pi$$. Behind half a circle, **more way means less distance**.

Let the cart stand at 0 with the goal 5. Its energy is $$2-2\cos5=1.43$$. One step in the right direction gives 3.31, and two steps give 3.98. But one step **away** from the goal gives $$2-2\cos6=0.08$$.

So a planner that looks 1 to 4 steps ahead rolls back to −1, and stays there, content. Only with a look of 5 steps does it see the goal itself, with the energy 0.

{{FIG:g9_bend|The squared distance that the planner sees, against the way that the cart must go. Up to half a circle it rises. After that it lies.}}

Does the anti-collapse term see this fault? A covariance term does not. Spread the places evenly over the full circle: the covariance matrix has 0.5 and 0.5 on the diagonal and 0 beside it. It is perfectly round.

[SIGReg](jepa-sigreg.md) does notice a clean ring. But it asks for a round cloud, and not for honest distances. A straight rail fills only one direction, so a rail in a round cloud must bend. This is why [a good prediction can make a bad plan](jepa-good-prediction-bad-plan.md).

One repair is to measure along the cloud, from neighbour to neighbour. Each link is $$2\sin\frac12=0.959$$ long, so five links give 4.79, close to the true 5.

**If you trust the straight line**, the plan is as good as the ruler, and no better.

**12. Two levels.** The other repair is a goal that is nearer. An upper level picks a place on the way, and the lower level walks there. With the sub-goal 3, the cart never has more than half a circle in front of it, and no step back looks good. Our planner with a look of one step now arrives in 5 steps.

Two levels also make the search smaller. Let the cart choose between −1, 0 and 1 in each of 6 steps. The upper level jumps 3 steps at once, which gives 7 possible jumps, from −3 to 3:

$$
3^6=729\qquad\text{against}\qquad7^2+2\cdot3^3=103
$$

The first term counts pairs of jumps, the second the two short walks. With 4 moves and 16 steps, the [page on hierarchy](jepa-hierarchy.md) counts 4,294,967,296 against 391,649.

**Without the upper level** each extra step multiplies the work by the number of moves.

The price is a promise: the lower level must be able to reach what the upper one picks.

## One fault, six views

Follow the 0.8 through the page once more.

| Who looks? | What it sees |
|---|---|
| one step, with help (3) | an error of 0.2 |
| two steps, without help (3) | 0.4 |
| five steps on the rail (4) | 1.0 |
| the planner (5 to 8) | nothing, energy 0 |
| the cart after one blind plan (9) | 0.5 past the goal |
| the cart after four looks (9) | 0.04 short of the goal |

The fourth line is the one to keep. **A planner cannot see the faults of its own model.** Only the world can show them.

## Try it

Cover the answers.

1. A fourth film lands at 1. What are the mean and the median now?
2. The model believes $$w=0.5$$ and plans $$H=3$$ steps. What is left of the way after each look?
3. Bend the rail on a circle of radius 2. Does a planner with a look of one step get from 0 to 5?

<details><summary>Answers</summary>

1. The mean is $$3.4/4=0.85$$, the median is still 1.
2. The factor is $$1-1/1.5=\frac13$$. The world moves twice as far as the model thinks, and the cart still arrives.
3. Yes. Now the distance rises up to a way of $$2\pi=6.28$$, and no place is more than 6 from the goal. Less bending makes an honest ruler.

</details>

## Summary

- Squares teach the mean and absolute values the median. One slip gives 0.8 or 1.
- Errors that point the same way grow as $$\delta(A^H-1)/(A-1)$$. On a rail that is $$H\delta$$.
- CEM averages the best plans. MPPI lets all plans vote, with Gibbs weights, and its price is the free energy.
- Looking again multiplies the way that is left by $$1-1/(wH)$$. With the same $$H$$ at every look, this works for every $$wH>\frac12$$.
- The LeWorldModel loss is a squared prediction error plus SIGReg. Without SIGReg the best space is a point.
- On a bent space the straight distance rises only up to half a circle. A round covariance does not protect you, and SIGReg asks for a round cloud, not for a flat one.
- Two levels turn 729 plans into 103, and short legs keep the distance honest.

All forty pages now fit on one sheet: [the map](jepa-revise-on-one-map.md).

## References

- A. Bardes et al. (2024), [Revisiting Feature Prediction for Learning Visual Representations from Video](https://arxiv.org/abs/2404.08471) (V-JEPA): formula 1.
- M. Assran et al. (2025), [V-JEPA 2](https://arxiv.org/abs/2506.09985): formulas 2, 3 and 5.
- G. Williams, A. Aldrich, E. Theodorou (2015), [Model Predictive Path Integral Control](https://arxiv.org/abs/1509.01149): formula 7.
- L. Maes et al. (2026), [LeWorldModel](https://arxiv.org/abs/2603.19312): formula 10.
- Our script: `code/jepa/g9_acting.py`.
