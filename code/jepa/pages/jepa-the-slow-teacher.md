---
title: "BYOL, SimSiam, EMA: Why the Slow Teacher Does Not Collapse"
description: "A predictor, a blocked gradient and a copy that lags behind keep a network alive without negatives. A model you can solve by hand, and its limits."
date: 2027-01-02
tags: [jepa, maths, self-supervised-learning]
series: "JEPA, From the Ground Up"
group: 2
motif: waves
accent: "#4fd1a1"
---

In 2020 a team at DeepMind tried something that should not work. They let a network predict the output of a copy of itself, without negatives. The loss had a perfect and useless solution: say the same thing to every image.

The network did not take it. Its features reached **74.3%** on ImageNet with a linear classifier, better than SimCLR's 69.3%.

Five months later the authors of SimSiam removed one tiny operation from such a system. It blocks the gradient on one side. The accuracy fell from 67.7% to **0.1%**, which is blind guessing among 1,000 classes.

So the collapse is one line away. What holds the network back? I-JEPA and V-JEPA stand on the same trick, so the question matters. This page solves a small case, and then shows where it stops.

> [!TIP] The whole idea in one minute
> - A **student** predicts the output of a **teacher**. The gradient flows into the student only. The teacher is a slow average of the student.
> - The loss still has its best value at collapse. What saves the run is the **way** it is trained, and not the goal.
> - In a one-number model you can see it: with a predictor **and** a blocked gradient, the signal grows to a healthy size. Remove one of them and it dies.
> - "JEPA does not collapse because of EMA" is a hypothesis. In the simplest theories the slow copy sets the **speed**, and not the outcome.

## The three parts

Two looks at one input go into two networks.

{{SK:g2_loop|The machine. The student learns from the loss. The teacher never sees it.}}

**The predictor.** The student has an extra small network $$g_\phi$$ at its end, and the teacher has none. So the two sides are not equal.

**The stop-gradient.** The loss compares the guess with the target $$s_y = f_{\bar\theta}(y)$$:

$$
L = \lVert \hat s_y - \text{sg}(s_y) \rVert^2
$$

> [!DEFINITION] Stop-gradient
> The operation $$\text{sg}(\cdot)$$ keeps the value and sets its gradient to zero. In PyTorch it is `.detach()`. The loss may move the guess towards the target. It may not move the target towards the guess.

**The slow copy.** After each step the weights of the teacher $$\bar\theta$$ move a little towards the weights of the student $$\theta$$:

$$
\bar\theta \leftarrow m\,\bar\theta + (1-m)\,\theta
$$

> [!DEFINITION] EMA, the slow copy
> An exponential moving average of the student's weights, with the momentum $$m$$ just below 1. Old weights fade out by the factor $$m$$ in each step.

How slow is slow? What the teacher was $$n$$ steps ago still counts in it with the factor $$m^n$$. Set this to one half and solve for $$n$$:

$$
m^n = \tfrac12 \quad\Rightarrow\quad n_{1/2} = \frac{\ln 2}{-\ln m} \approx \frac{0.693}{1 - m}
$$

| $$m$$ | 0.9 | 0.99 | 0.996 | 0.999 | 0.9999 |
|---|---|---|---|---|---|
| half-life in steps | 6.6 | 69 | 173 | 693 | 6,931 |

BYOL starts at $$m = 0.996$$ and raises it to 1 during the training. So at first the teacher looks back over some hundred steps, and at the end it stands still.

> [!PAPER] Grill et al. (2020), BYOL · §3.1 · page 4
> [![The online branch has a predictor at its end, the target branch ends with a stop-gradient](/img/jepa/papers/g2-byol.png)](/img/jepa/papers/g2-byol.png)
>
> **What it says:** the upper "online" branch is trained. The lower "target" branch has the same form without the predictor $$q_\theta$$, and its weights $$\xi$$ are a moving average. "sg means stop-gradient".
>
> **What it means:** follow the upper row to its end. There is one box more than below. It does not forbid the collapse: a predictor can pass a constant on. But it changes how the student moves, and we will see how.
>
> Translation: BYOL's $$y$$ is the embedding that later tasks use, and $$z$$ is the projected one that the loss sees. $$\theta$$ and $$\xi$$ are our $$\theta$$ and $$\bar\theta$$, and $$q_\theta$$ is our predictor $$g_\phi$$. BYOL scales both outputs to length 1. Its loss for each direction is then $$2 - 2\cos$$, which is 0 for equal directions and 2 for a right angle.

The authors tested the parts. Without negatives, predictor **and** target network give 72.5% after 300 epochs. Only the predictor gives 0.3%, only the target network 0.2%, and neither of them 0.1%.

## SimSiam: even the slow copy can go

> [!PAPER] Chen and He (2021), SimSiam · §4.1 · page 3
> [![With stop-gradient the loss falls slowly and the spread stays. Without it, the loss hits its minimum at once and the spread is zero](/img/jepa/papers/g2-simsiam-fig2.png)](/img/jepa/papers/g2-simsiam-fig2.png)
>
> **What it says:** "Without stop-gradient it degenerates immediately." The loss is minus the cosine, and it jumps to its lowest value, −1. The spread of the outputs, scaled to length 1, falls to 0. The k-NN accuracy stays near zero.
>
> **What it means:** look at the left plot. The **better** curve is the dead one. This is [the collapse page](jepa-collapse.md) in a real network.
>
> SimSiam uses the student itself as the teacher, with $$m = 0$$. So a slow copy is not necessary to survive. The predictor and the stop-gradient are: without the predictor the accuracy was 0.1% as well.

There is a neat reason why the predictor must be there. Without it, and with the loss written for both directions, each side is blocked once and free once. The two halves add up to the full gradient, only half as large. So the stop-gradient does nothing.

Our toy gives the same picture. It uses squared distances and no scaling to length 1. Five seeds, 2,000 steps, the [ball with 32 sensors](jepa-collapse.md):

| Predictor | Stop-gradient | Slow copy, $$m = 0.99$$ | Spread | Probe $$R^2$$ |
|---|---|---|---|---|
| no | no | no | 0.0003 | 0.00 |
| no | yes | no | 0.0003 | 0.00 |
| yes | no | no | 0.0007 | 0.00 |
| yes | yes | no | 5.8 | 0.73 |
| yes | yes | yes | 3.2 | **0.94** |
| no | yes | yes | 0.027 | 0.84 |

Remember the last row: a slow copy without a predictor did not die here. We come back to it.

## The smallest case that can live or die

Why does it work? Yuandong Tian, Xinlei Chen and Surya Ganguli answered this for linear networks in 2021. We take their theory down to **one number**, so that you can follow every step. Like them, we use the plain squared error without scaling to length 1. (With scaling, one number would only keep its sign.)

The input is one number: $$x_1 = u + n_1$$ for look one, and $$x_2 = u + n_2$$ for look two. The signal $$u$$ is shared and has the variance 1. The dust $$n$$ is different in each look and has the variance $$\sigma^2$$. All have the mean 0, and none depends on another. So

$$
\mathbb E[x_1^2] = 1 + \sigma^2, \qquad \mathbb E[x_1 x_2] = 1 .
$$

The encoder multiplies by $$w$$. The predictor multiplies by $$p$$. The target is $$w x_2$$, with a blocked gradient, and for now without a slow copy. The loss is

$$
J = \tfrac12\, \mathbb E\bigl[(p\,w\,x_1 - \text{sg}(w\,x_2))^2\bigr].
$$

Our question: does $$s = w^2$$, the strength of the signal in the embedding, grow or die? One such direction with its strength is called a **mode**.

**Step 1: the slopes.** Differentiate, and treat the target as a constant:

$$
\frac{\partial J}{\partial p} = \mathbb E[(p w x_1 - w x_2)\, w x_1] = s\,[(1 + \sigma^2)p - 1]
$$

$$
\frac{\partial J}{\partial w} = \mathbb E[(p w x_1 - w x_2)\, p x_1] = p\,w\,[(1 + \sigma^2)p - 1]
$$

**Step 2: let it run.** Gradient descent with tiny steps goes against the slopes. Weight decay $$\eta$$ pulls both numbers to zero. A dot means "speed of change", and $$\dot s = 2 w \dot w$$:

$$
\dot p = s\,[1 - (1+\sigma^2)p] - \eta p, \qquad \dot s = 2 p s\,[1 - (1+\sigma^2) p] - 2\eta s
$$

By hand, with $$\sigma^2 = 0.25$$, $$\eta = 0$$, $$p = 0.5$$ and $$s = 0.25$$: the bracket is $$1 - 1.25 \times 0.5 = 0.375$$. So $$\dot p = 0.25 \times 0.375 = 0.094$$ and $$\dot s = 2 \times 0.5 \times 0.25 \times 0.375 = 0.094$$. Both grow. The signal lives.

**Step 3: two numbers become one.** Calculate the speed of $$s - p^2$$:

$$
\frac{d}{dt}(s - p^2) = \dot s - 2p\dot p = -2\eta\,(s - p^2)
$$

The brackets cancel. So if a run starts with $$s = p^2$$, this stays true for ever: predictor and encoder are tied together. From here on we choose such a start.

(Other starts drift to this line, but they can end elsewhere. With $$\eta = 0.10$$, the start $$p = 0.03$$ dies if $$s = 0.0009$$, and lives if $$s = 0.25$$.)

**Step 4: one equation.**

$$
\dot p = p^2\,[1 - (1+\sigma^2)p] - \eta p
$$

**Step 5: where does it rest?** Set $$\dot p = 0$$. One solution is $$p = 0$$, the collapse. Divide by $$p$$, and the others solve $$(1+\sigma^2)p^2 - p + \eta = 0$$:

$$
p_\pm = \frac{1 \pm \sqrt{1 - 4\eta(1+\sigma^2)}}{2(1+\sigma^2)}
$$

{{SK:g2_cliff|The line of all sizes p for weight decay 0.10. The border at 0.117 decides.}}

**Step 6: read the map.** Take a weight decay between 0 and 0.2. Near zero, $$p^2$$ is much smaller than $$\eta p$$, so $$\dot p < 0$$: small signals die. Between $$p_-$$ and $$p_+$$ the speed is positive, and above $$p_+$$ it is negative again. So $$p_+$$ is the healthy place, $$p_-$$ the border of a cliff, and 0 its bottom.

We let the equations run from two starts:

| Weight decay $$\eta$$ | Border $$p_-$$ | Goal $$p_+$$ | Start at 0.5 ends at | Start at 0.03 ends at |
|---|---|---|---|---|
| 0 | 0 | 0.800 | 0.800 | 0.800 |
| 0.05 | 0.054 | 0.746 | 0.746 | **0** |
| 0.10 | 0.117 | 0.683 | 0.683 | **0** |
| 0.19 | 0.311 | 0.489 | 0.489 | **0** |
| 0.21 | none | none | **0** | **0** |

The last row has no healthy place any more. The root in Step 5 needs $$\eta \le 1/(4(1+\sigma^2)) = 0.2$$. Exactly there, border and goal meet at 0.4. And without weight decay there is no border: every start above zero lives.

Now look at the goal without weight decay: $$p_+ = 1/(1 + \sigma^2) = 0.8$$. It is the share of the signal in the input.

Imagine one copy of our equation for each direction, each with its own $$\sigma^2$$. **The more dust a direction has, the smaller it ends.** With weight decay, a very dusty one disappears. So the mechanism keeps what is **predictable** from look to look. Whether that is useful depends on your task.

> [!PAPER] Tian, Chen and Ganguli (2021), Understanding Self-Supervised Learning Dynamics without Contrastive Pairs · §3 · page 6
> [![Three curves of the speed of p: a saddle at zero without weight decay, two stable points with a little, and only zero with too much](/img/jepa/papers/g2-tian.png)](/img/jepa/papers/g2-tian.png)
>
> **What it says:** red points are stable, green ones are not. Without weight decay, zero is a saddle. With it, "the trivial solution becomes stable near to the origin", and the start must be large enough.
>
> **What it means:** this is our table as a drawing. Panel (b) is the normal case: two stable ends, and a border between them. The paper treats many directions at once. Under its assumptions each one follows its own copy of our equation.

## Now break it

Take $$\eta = 0$$, so that no weight decay helps the dying.

**Without the predictor** ($$p = 1$$ for ever): the speed is $$\dot s = 2s[1 - (1+\sigma^2)] = -2\sigma^2 s$$. Negative, as soon as there is dust. The looks disagree, and a smaller $$w$$ makes the disagreement smaller.

**Without the stop-gradient** the target may move too. Then the loss is

$$
J = \tfrac12\, s\,\bigl[(1+\sigma^2)p^2 - 2p + (1+\sigma^2)\bigr].
$$

The same steps as before give $$\dot s = -2s \times$$ the same bracket. It is smallest at $$p = 1/(1+\sigma^2)$$. Its value there is $$(1+\sigma^2) - \frac{1}{1+\sigma^2}$$, which is 0.45 for our numbers. So whatever $$p$$ does, $$s$$ shrinks at least as fast as $$e^{-0.9\,t}$$.

| Strength $$s$$ at time | 0 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| both parts | 0.25 | 0.46 | 0.62 | 0.64 | 0.64 |
| no predictor | 0.25 | 0.09 | 0.02 | 0.002 | 0.00001 |
| no stop-gradient | 0.25 | 0.03 | 0.001 | 0.00001 | 0 |

{{SCENE:jp_g2_eigen|Your turn. Switch the two parts on and off, then raise the weight decay until the mode falls off the cliff.}}

Here is the picture to keep. With a free target, guess and target walk towards each other, and the cheapest meeting point is zero. With a blocked target, the student hears only "your guess is too small, go up". The next target is a bit larger, and the chase continues until the dust makes a larger guess useless.

## What does the slow copy do, then?

**In the theory of Tian and co-authors** the target becomes $$\tau w$$, with $$\tau$$ below 1 as long as the teacher lags behind a growing student. Without weight decay the goal of the moment is $$\tau/(1+\sigma^2)$$: low at the start, higher later. They call it a curriculum. But it is slower, and with weight decay it also moves the border up.

**A slow copy alone**, without a predictor, can be solved as well. Write $$\bar w$$ for the teacher and $$\beta$$ for its speed:

$$
\dot w = \bar w - (1+\sigma^2)\,w, \qquad \dot{\bar w} = \beta\,(w - \bar w)
$$

With dust, both numbers go to zero for every $$\beta > 0$$. But look at the speed. With $$\beta = 0.05$$ and $$\sigma^2 = 0.25$$, the strength $$s$$ halves every 36 units of time in the end. Without the slow copy it halves every 1.4. So here the teacher only **delays** the collapse.

**In our toy** the networks are not linear. We tested the slow copy alone there too, with three seeds and up to 10,000 steps:

{{FIG:g2_ema|The spread of the embeddings without a predictor. Each horizontal line is a factor of 100.}}

Without memory the cloud dies. With $$m = 0.9$$ it nearly does. With 0.99 it falls to a fifth in 500 steps, and then shrinks very slowly. With 0.999 we saw no death in 10,000 steps, and the probe $$R^2$$ at the end was between 0.95 and 0.98.

Whether it would die later, our runs cannot say. On ImageNet, BYOL without its predictor fell to 0.2%.

**Newer work** goes further:

- *Drive vs. Decay* (October 2026, NeurIPS 2026) studies the first moments of a JEPA near zero. Each direction has a drive and a decay, and the ratio decides. For the simple case (separate directions, real numbers as drives) the momentum "cannot decide whether a mode escapes; it acts as a timescale separator". In the general case it can play a part.
- *PEIRA* (May 2026, NeurIPS 2026) studies student and teacher with the best regularised linear predictor and a stop-gradient. Healthy solutions are stable, but "collapsed equilibria may also be stable attractors", as at our cliff. The authors then propose another objective, called PEIRA, and prove that it has no stable collapse, under their assumptions. They leave the stability with EMA open.
- *SALT* (September 2025, from Apple, ICLR 2026) trains the teacher first, on pixels, and then **freezes** it. The authors report better results than V-JEPA 2 with a frozen encoder, at matched compute. A frozen target cannot collapse.

## So why does JEPA not collapse?

Be careful with the sentence "because of EMA". Even the abstract of SALT says that EMA "prevents representation collapse". Here is what we can defend:

| Claim | Status |
|---|---|
| The loss with predictor, stop-gradient and EMA has collapse as a solution | certain: a constant gives zero |
| SimSiam dies without the stop-gradient, and without the predictor | measured by its authors: 0.1% each |
| BYOL dies without the predictor | measured by its authors: 0.2% |
| EMA is necessary | false in general: SimSiam works without it |
| Predictor and stop-gradient let a healthy size be stable | proved for linear models, under assumptions |
| This is why I-JEPA and V-JEPA work | a hypothesis |

The V-JEPA paper itself is careful. It argues that the slow copy lets the predictor stay close to its best, "thereby preventing collapse", and calls this a hypothesis.

The small case also has limits. The networks are linear. The theory also asks for equal dust in all directions, a symmetric predictor, and a teacher that is a multiple of the student.

One number also hides the hardest part. In many dimensions, predictor and encoder must first agree on the **directions**, and that step can fail. On the small data set STL-10 with a symmetric linear predictor, Tian and co-authors measured 75.1% with EMA and 36.6% without. With an ordinary linear predictor the gap was small: 74.5% and 72.9%.

So the slow teacher is a good trick without a guarantee, and the loss does not tell you if it goes wrong. That is one reason for the search for a loss in which collapse is simply **expensive**.

## Summary

- A student predicts a teacher. The predictor makes the sides unequal, and the stop-gradient blocks the teacher's side. The teacher is a slow average with a half-life of about $$0.69/(1-m)$$ steps.
- Collapse is still the best solution of the loss. SimSiam without stop-gradient reached the minimum of the loss and 0.1% accuracy.
- In one dimension, with a start at $$s = p^2$$: $$\dot p = p^2[1 - (1+\sigma^2)p] - \eta p$$. With a small weight decay it has a healthy point, a border, and the collapse.
- Without the predictor or without the stop-gradient, a dusty signal always shrinks.
- A start below the border dies, and a weight decay above $$1/(4(1+\sigma^2))$$ kills every start.
- In the linear model a slow copy alone only delays the collapse. "JEPA works because of EMA" is not proved.

If a bad cloud should be expensive, what does a **good** cloud look like? LeJEPA has a precise answer, and a proof to go with it: [a round Gaussian](jepa-why-a-gaussian.md).

## References

- J.-B. Grill et al., [Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning](https://arxiv.org/abs/2006.07733) (BYOL), 2020.
- X. Chen, K. He, [Exploring Simple Siamese Representation Learning](https://arxiv.org/abs/2011.10566) (SimSiam), 2020.
- Y. Tian, X. Chen, S. Ganguli, [Understanding Self-Supervised Learning Dynamics without Contrastive Pairs](https://arxiv.org/abs/2102.06810), 2021.
- J. L. De Melo Costa et al., [Drive vs. Decay: On the Training Dynamics of Joint-Embedding Predictive Architectures](https://arxiv.org/abs/2610.02344), October 2026.
- M. Arbel, B. Terver, J. Ponce, [PEIRA: Why JEPA Self-Distillation May Collapse and How to Prevent It](https://arxiv.org/abs/2605.17671), May 2026.
- X. Li et al., [Rethinking JEPA: Compute-Efficient Video SSL with Frozen Teachers](https://arxiv.org/abs/2509.24317) (SALT), September 2025.
- A. Bardes et al., [Revisiting Feature Prediction for Learning Visual Representations from Video](https://arxiv.org/abs/2404.08471) (V-JEPA), 2024.
- Our scripts: `code/jepa/g2_teacher.py` and `code/jepa/g2_toy.py`.
