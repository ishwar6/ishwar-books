---
title: "The Maths of JEPA Training: 15 Formulas on One Batch"
description: "From the energy to InfoNCE, VICReg, the slow copy, SIGReg, LeJEPA and I-JEPA: each formula derived and worked by hand on the same four balls."
date: 2027-01-02
tags: [jepa, maths, self-supervised-learning]
series: "JEPA, From the Ground Up"
group: 9
motif: graph
accent: "#4fd1a1"
---

Here are four balls. Somebody looks at each of them twice and writes down two numbers per look. Now ask five losses what they think of these eight points. They answer **0.25**, **0.43**, **14.27**, **0.088** and **0.046**.

Same points, five prices. Each loss wants something else from the batch, and each has a reason.

This page walks through all of them with one table of numbers. Every formula answers a question that the one before leaves open. So if you forget a link, you can rebuild it from its neighbours. Take a sheet of paper.

> [!TIP] The whole idea in one minute
> An **energy** scores how badly two things fit. Gibbs turns scores into shares, and **InfoNCE** asks for a large share of the right partner. If you do not want opponents, put a price on a bad cloud (**VICReg**), or add a predictor and block one side (**BYOL**, **I-JEPA**). **LeJEPA** names the best cloud for an unknown task, a round Gaussian, and tests each batch for it. All the time, one question decides: what does the loss charge when everything becomes one point?

{{SK:g9_chain|The whole page. Each box leaves one question open, and the next box takes it up.}}

## The batch

The first look gives the guess $$\hat s_i$$ of ball $$i$$, the second the target $$s_i$$. There are $$N=4$$ balls with $$d=2$$ numbers each.

| Ball | Guess $$\hat s_i$$ | Target $$s_i$$ |
|---|---|---|
| A | (1, 1) | (1, 0.5) |
| B | (1, 0) | (1, −0.5) |
| C | (−1, 0) | (−1, 0.5) |
| D | (−1, −1) | (−1, −0.5) |

Number 1 is the same in both looks. Number 2 is always off by a half: a good part of it is dust. Remember this, because every loss below treats the two numbers differently.

{{SK:g9_batch|The eight points. Each line joins the two looks at one ball.}}

## From a distance to a probability

**1. Energy.** [How badly](jepa-energy.md) does target $$k$$ fit guess $$i$$?

$$
E_{ik}=\lVert\hat s_i-s_k\rVert^2
$$

Ball A against the four targets gives 0.25, 2.25, 4.25 and 6.25. Ball B gives 0.25, 0.25, 4.25 and 4.25. So B cannot tell its own target from the one of A.

**Without it** there is nothing to compare.

**2. Gibbs.** How does a score become a share? An energy has no natural zero, so only differences may count. The exponential does this: a shift of all energies becomes a common factor, and the division removes it.

$$
P_{ik}=\frac{e^{-\beta E_{ik}}}{\sum_j e^{-\beta E_{ij}}}
$$

$$\beta$$ says how strictly energies count. We take $$\beta=1$$. For A, subtract 0.25 from all four. The terms are $$e^0$$, $$e^{-2}$$, $$e^{-4}$$, $$e^{-6}$$, or 1, 0.135, 0.018 and 0.002. Their sum is 1.156, so A's own target gets **0.865**. For B it is only 0.491, because two targets fit equally well.

**Without the sum** the numbers do not add up to 1, and nobody can say what a share of 0.3 means.

**3. Free energy.** What is the one energy of a whole set of options?

$$
F_i=-\frac1\beta\ln\sum_k e^{-\beta E_{ik}}
$$

It is a soft minimum. With $$K$$ options it lies between the smallest energy minus $$\ln K/\beta$$ and the smallest energy. For A: $$0.25-\ln 1.156=0.105$$.

The options can also be the values of a [latent variable](jepa-energy-and-probability.md) $$z$$. Let $$z$$ be −½ or +½, added to number 2 of the guess, and keep the smaller energy. Then B has the energies 0, 0, 4, 4. Both near targets now fit perfectly, and the far ones still do not. So $$z$$ has named what the guess left open.

**Without a limit on** $$z$$ this gets lost. If $$z$$ may be any pair of numbers, added to both, it closes every gap. All four energies are 0, and the energy knows nothing.

**4. InfoNCE.** Can B find its partner among four? Take minus the logarithm of the right share:

$$
L_i=-\frac1\beta\ln P_{ii}=E_{ii}-F_i
$$

Own energy minus free energy. A pays $$0.25-0.105=0.145$$, B pays 0.711. C and D mirror them, so the mean is **0.428**.

[SimCLR](jepa-push-apart-or-balance.md) uses cosines, and this changes little. For vectors of length 1, $$\lVert a-b\rVert^2=2-2\cos$$. So $$e^{-\beta E}=e^{-2\beta}e^{2\beta\cos}$$, and the constant factor cancels. The temperature is $$\tau=1/(2\beta)$$. But SimCLR has more candidates: it also counts the other balls of the same look.

The slope tells who is pushed. Differentiate $$E_{ii}+\frac1\beta\ln\sum_k e^{-\beta E_{ik}}$$:

$$
\frac{\partial L_i}{\partial E_{ii}}=1-P_{ii},\qquad\frac{\partial L_i}{\partial E_{ik}}=-P_{ik}
$$

For A: +0.135 on its own target, and −0.117, −0.016, −0.002 on the others. The sum is 0. If all points fall together, every share is ¼ and the loss is $$\ln4=1.386$$. With the candidates of SimCLR it would be $$\ln(2N-1)=\ln7=1.946$$.

**Without the others in the sum** only the pull is left, and that is formula 5.

## Three prices for a bad cloud

What if we want no other balls as opponents?

**5. Invariance.** Keep only the pull, the mean of the own energies:

$$
\text{inv}=\frac1N\sum_i\lVert\hat s_i-s_i\rVert^2
$$

Every ball pays $$0.5^2$$, so the value is **0.25**. A constant encoder pays 0. This is [collapse](jepa-collapse.md), and the next terms put a price on it.

**6. Variance.** Does each number still change from ball to ball?

$$
\text{var}=\frac1d\sum_j\max\Big(0,\,1-\sqrt{\text{Var}_j+\epsilon}\Big)
$$

$$\text{Var}_j$$ is the variance of number $$j$$ over the batch, with the divisor $$N-1$$. The tiny $$\epsilon=0.0001$$ protects the root. In look one the spreads are $$\sqrt{4/3}=1.155$$ and $$\sqrt{2/3}=0.816$$. The first is above 1 and free, the second pays 0.184. The average is 0.092. In look two, number 2 has the spread 0.577, and the average is 0.211.

Why [the root](jepa-vicreg.md)? For two points at $$\pm\delta$$ the variance is $$2\delta^2$$, and its slope $$4\delta$$ dies near the collapse. The root has the slope $$\sqrt2$$ down to very small spreads.

**Without this term** the point is free.

**7. Covariance.** Do two numbers tell the same story?

$$
C=\frac1{N-1}\sum_i(s_i-\bar s)(s_i-\bar s)^\top,\qquad\text{cov}=\frac1d\sum_{j\ne k}C_{jk}^2
$$

$$\bar s$$ is the mean, here 0. In look one, $$C_{12}=(1+0+0+1)/3=0.667$$. The entry appears twice, so the price is $$\frac12\cdot2\cdot0.444=0.444$$. In look two the products cancel: 0.

This term completes the one before. If $$C$$ is zero off the diagonal, its diagonal holds the spread along the main directions. Then "spread 1 in each number" means spread in **every** direction.

**Without it** number 2 may copy number 1, and nobody complains.

Together they are VICReg, with the weights 25, 25 and 1 (the paper's letters are $$\lambda,\mu,\nu$$):

$$
L=25\,\text{inv}+25\,(\text{var}+\text{var}')+(\text{cov}+\text{cov}')
$$

The dash marks the other look. By hand: $$6.25+7.58+0.44=$$ **14.27**.

**8. Barlow Twins.** Can one matrix ask for all three? Correlate number $$j$$ of look one with number $$k$$ of look two, for centred columns:

$$
\mathcal C_{jk}=\frac{\sum_i\hat s_{ij}s_{ik}}{\sqrt{\sum_i\hat s_{ij}^2}\sqrt{\sum_i s_{ik}^2}},\qquad L=\sum_j(1-\mathcal C_{jj})^2+0.005\sum_{j\ne k}\mathcal C_{jk}^2
$$

Number 1 agrees with itself: 1. Number 2 gives $$1/(\sqrt2\cdot1)=0.707$$. Off the diagonal stand 0 and 0.707. So $$L=0.293^2+0.005\cdot0.5=$$ **0.088**.

**Without the second sum** copies are free. And one thing is always free here: a correlation does not see the size of the cloud. Shrink all points a thousand times, and the price stays 0.088.

## A loss that would love to collapse

[BYOL](jepa-the-slow-teacher.md) and I-JEPA use the invariance alone, and they live. How?

**9. Stop-gradient and slow copy.** Who may move?

$$
L=\lVert\hat s-\text{sg}(s)\rVert^2,\qquad\bar\theta\leftarrow m\bar\theta+(1-m)\theta
$$

$$\text{sg}$$ keeps the value and blocks the gradient. $$\theta$$ are the trained weights, $$\bar\theta$$ those of the copy that makes the targets, and $$m$$ is just below 1. For ball A, the guess gets the slope $$2\cdot(0,\,0.5)=(0,1)$$, the target gets 0.

**Without the block** the target gets $$(0,-1)$$, and both walk towards each other.

How far behind is the copy? Let the student walk by $$v$$ in each step, and call the distance $$\ell$$. After a step, the distance is $$\ell+v$$, and the copy leaves the share $$m$$ of it. At rest:

$$
\ell=m(\ell+v)\quad\Rightarrow\quad\ell=\frac{m}{1-m}\,v
$$

With $$m=0.996$$ the copy walks **249 steps** behind. So the target of today is made by the student of some time ago, and it moves smoothly.

**10. The model that you can solve.** Does a blocked gradient keep a number alive? We leave the slow copy out, so the target comes from the student's own weights.

Put one more layer behind our batch. It multiplies a number by $$w$$, and a predictor multiplies the result by $$p$$. For each number, only two averages matter: $$a$$, the mean of $$\hat s^2$$, and $$b$$, the mean of $$\hat s\cdot s$$.

| | $$a$$ | $$b$$ |
|---|---|---|
| number 1 | 1 | 1 |
| number 2 | 0.5 | 0.25 |

The loss is half the mean of $$(pw\hat s-\text{sg}(ws))^2$$. Its slopes are $$w^2(ap-b)$$ for $$p$$ and $$pw(ap-b)$$ for $$w$$. Add weight decay $$\eta$$ and go downhill. If $$w$$ and $$p$$ start equal, they stay equal, and one equation is left. The dot means speed:

$$
\dot p=p^2(b-ap)-\eta p
$$

Set it to zero. One rest is $$p=0$$, the collapse. The others solve $$ap^2-bp+\eta=0$$:

$$
p_\pm=\frac{b\pm\sqrt{b^2-4a\eta}}{2a},\qquad\text{alive only if }\eta\le\frac{b^2}{4a}
$$

$$p_+$$ is the healthy rest, and a start below $$p_-$$ dies. The limit for the weight decay is 0.25 for number 1 and only 0.031 for number 2. With $$\eta=0.02$$, number 2 rests at 0.4, if it starts above 0.1. With $$\eta=0.1$$, number 1 rests at 0.887 and number 2 dies from **every** start.

{{FIG:g9_speed|The speed of p for both numbers, with weight decay 0.1. Above the zero line a number grows, below it shrinks. Number 2 never gets above it.}}

That is dimensional collapse, calculated: the clean number stays, the dusty one goes. [Page 10](jepa-the-slow-teacher.md) has the same model with $$b=1$$ and $$a=1+\sigma^2$$.

**Without the predictor** we have $$p=1$$. Then, with no weight decay, the speed of $$w$$ is $$(b-a)w$$. Dust makes $$b$$ smaller than $$a$$, so a dusty number shrinks for ever.

The model is linear. That it also explains I-JEPA is a hypothesis.

## Which cloud should it be?

**11. Round, for an unknown task.** A linear probe with weight decay $$\gamma$$ learns only a part of a true weight. Without weight decay, noisy labels shake its weights:

$$
\text{learned}=\frac{\mu_j}{\mu_j+\gamma},\qquad\text{shaking}\propto\sum_j\frac1{\mu_j}
$$

$$\mu_j$$ is the sum of the squares along main direction $$j$$ of the cloud. For look one the table of sums is $$\begin{pmatrix}4&2\\2&2\end{pmatrix}$$, with the eigenvalues $$3\pm\sqrt5$$, or 5.24 and 0.76. With $$\gamma=1$$ the probe learns 84% of a task along the long direction and **43%** along the thin one. A round cloud with the same total, 3 and 3, gives 75% for both. The shaking is 1.5 against 0.67.

Probes that average neighbours add one more sum. For straight tasks and tiny neighbourhoods, their squared bias grows with $$J=\int p\,\lVert\nabla\log p\rVert^2$$, where $$p$$ is now the density of the cloud, and not the predictor. With the covariance matrix $$\Sigma$$:

$$
J\;\ge\;\text{tr}(\Sigma^{-1})\;\ge\;\frac{d^2}{\text{tr}\,\Sigma}
$$

Here tr adds up the diagonal. The first sign is "equal" only for a Gaussian, the second only for a round cloud. For our covariance (the table divided by 4) the two bounds are 6 and 2.67. It is the shaking again, times $$N$$.

Read the claim with [its limits](jepa-why-a-gaussian.md). Round is the safe bet for the **worst** task that nobody has told you. It is not best for each task, and it says nothing about what the cloud contains.

**12. The average arrow.** How do you test a shape without a histogram? Look at the [shadow](jepa-sigreg.md) of the cloud on one direction. Each shadow $$x_n$$ becomes an arrow, turned by the angle $$tx_n$$. Average them:

$$
\varphi(t)=\frac1N\sum_n e^{itx_n},\qquad\text{bell curve: }e^{-t^2/2}
$$

The shadow on axis 1 is 1, 1, −1, −1. Up and down cancel, so $$\varphi(t)=\cos t$$: 0.540 at $$t=1$$ and −0.416 at $$t=2$$. The bell has 0.607 and 0.135. On axis 2 the shadow is 1, 0, 0, −1, with $$\varphi=(1+\cos t)/2$$: 0.770 and 0.292.

**Without many directions** a cloud can hide. All shadows together fix its shape, two of them do not.

**13. SIGReg.** Square the gap, weigh it, add it up over $$t$$, and average over random directions:

$$
T=N\int\big|\varphi(t)-e^{-t^2/2}\big|^2e^{-t^2/2}\,dt
$$

Axis 1, with $$t=0,1,2,3$$:

| $$t$$ | $$\varphi$$ | bell | gap² × window |
|---|---|---|---|
| 0 | 1 | 1 | 0 |
| 1 | 0.540 | 0.607 | 0.0027 |
| 2 | −0.416 | 0.135 | 0.0412 |
| 3 | −0.990 | 0.011 | 0.0111 |

Count the last row half: 0.0494. Negative $$t$$ doubles it, and $$N=4$$ gives **0.40**. Axis 2 gives 0.16, and the collapsed batch 1.60. Over all directions, with 17 values of $$t$$, our two looks score 0.38 and 0.26. 

Fair samples of a Gaussian score 1.06 on average, but with four points they scatter widely: one shadow in five scores above 1.6. So even the collapse would not stand out. Four points are too few to accuse anybody.

At the collapse every arrow is 1, and the integral can be solved:

$$
T=N\int(1-e^{-t^2/2})^2e^{-t^2/2}\,dt=N\sqrt{2\pi}\Big(1-\frac2{\sqrt2}+\frac1{\sqrt3}\Big)=0.409\,N
$$

Our 17 values of $$t$$ stop at 3 and give $$0.402\,N$$. The losses below use this version. Close to the collapse, for half of the points at $$+\delta$$ and half at $$-\delta$$, $$\cos t\delta\approx1-t^2\delta^2/2$$ gives

$$
T\approx N\,(0.409-1.62\,\delta^2)
$$

The height is there, but the slope $$3.24\,N\delta$$ fades with $$\delta$$. This is the weak push near the collapse, which the hinge of formula 6 does not have.

## The full losses

**14. LeJEPA.** Agreement and shape, with one weight $$\lambda$$:

$$
\mathcal L=(1-\lambda)\frac1{Vd}\sum_v\lVert\mu-s_v\rVert^2+\lambda\,\frac1V\sum_v\text{SIGReg}(S_v)
$$

Here $$\mu$$ is the centre of the $$V$$ views of one ball, $$s_v$$ one view, $$S_v$$ the whole batch of it. With two looks, each view is half the gap away: $$0.25/4=0.0625$$, divided by $$d$$ gives 0.031. With $$\lambda=0.05$$: $$0.95\cdot0.031+0.05\cdot0.321=$$ **0.046**. The collapse costs 0.080. With 256 balls it would cost 5.15, because the test grows with $$N$$ and the agreement does not.

**Without the second term** we are back at formula 5. **With a small batch** the term is weak. In the scene below, four balls do not defend the dusty number, and 256 do.

{{SCENE:jp_g9_losses|Give each number of the batch a knob that makes it larger or smaller. Every loss is then a landscape over two knobs. Watch which number each loss switches off.}}

**15. I-JEPA.** Let the four balls be four hidden patches of one block. The [paper](jepa-i-jepa.md) adds up the squared distances in a block $$B_i$$ and averages over $$M$$ blocks:

$$
\mathcal L=\frac1M\sum_{i=1}^M\sum_{j\in B_i}\lVert\hat s_j-s_j\rVert^2
$$

With one block: $$4\cdot0.25=$$ **1**. The released code first scales each target to mean 0 and spread 1, so that the size of the targets does not matter. Then it takes the smooth L1 cost, $$e^2/2$$ below an error of 1 and $$|e|-\frac12$$ above. The targets of A and B become $$(1,-1)$$, those of C and D $$(-1,1)$$. The errors in number 2 are 2, 1, 1, 2 and cost 1.5, 0.5, 0.5, 1.5. Over all eight numbers the mean is **0.5**.

**What is left out here** is a price for the collapse. What protects I-JEPA is the way it is trained: a predictor and formula 9. Formula 10 is a simple model of why this can work.

## Who notices the collapse?

Put all points on zero, and read the prices again.

| Loss | Our batch | Collapsed | What holds the cloud open |
|---|---|---|---|
| agreement | 0.25 | **0** | nothing |
| InfoNCE | 0.428 | 1.386 | the other balls |
| VICReg | 14.27 | 49.5 | spread and covariance |
| Barlow Twins | 0.088 | 2 | a constant has no correlation |
| LeJEPA | 0.046 | 0.080 | the shape test |
| I-JEPA (paper) | 1 | **0** | only the way it is trained |

Compare along a row, never down a column. (For Barlow Twins we count a constant as correlation 0, as the released code does.)

## Try it

Cover the answers.

1. Move the guess of B to $$(1,-0.5)$$. What does InfoNCE charge B now?
2. How far behind is a copy with $$m=0.99$$?
3. A number has $$a=b=0.1$$: no dust, but small. How much weight decay does it survive?

<details><summary>Answers</summary>

1. The energies are 1, 0, 5, 4. The right share is $$1/(1+e^{-1}+e^{-5}+e^{-4})=0.718$$, so B pays 0.331 and not 0.711.
2. $$0.99/0.01=99$$ steps.
3. $$b^2/(4a)=0.025$$. So a small number dies like a dusty one. This is one reason to normalise the embeddings.

</details>

## Summary

- Energy, share, free energy, InfoNCE: one chain. InfoNCE is the own energy minus the free energy of all candidates.
- Agreement alone costs 0 at the collapse. Variance forbids the point, covariance forbids the copies.
- With a predictor and a stop-gradient, a number can live only if $$\eta\le b^2/(4a)$$, and only from a start above $$p_-$$. In our batch the dusty number dies first.
- A round cloud is the safe bet for an unknown linear task. The Gaussian needs the neighbour probe and its assumptions.
- SIGReg costs $$0.409\,N$$ at the collapse, and its push fades there.
- LeJEPA has the protection in its loss. I-JEPA has it in its training.

Now the model gets hands: [the maths of acting](jepa-the-maths-of-acting.md) uses one cart on a rail.

## References

- A. Dawid, Y. LeCun (2023), [Introduction to Latent Variable Energy-Based Models](https://arxiv.org/abs/2306.02572): formulas 1 to 3.
- T. Chen et al. (2020), [SimCLR](https://arxiv.org/abs/2002.05709): formula 4.
- A. Bardes, J. Ponce, Y. LeCun (2021), [VICReg](https://arxiv.org/abs/2105.04906): 5 to 7.
- J. Zbontar et al. (2021), [Barlow Twins](https://arxiv.org/abs/2103.03230): 8.
- Y. Tian, X. Chen, S. Ganguli (2021), [Self-Supervised Learning Dynamics without Contrastive Pairs](https://arxiv.org/abs/2102.06810): 10.
- R. Balestriero, Y. LeCun (2025), [LeJEPA](https://arxiv.org/abs/2511.08544): 11 to 14.
- M. Assran et al. (2023), [I-JEPA](https://arxiv.org/abs/2301.08243): 15.
- Our script: `code/jepa/g9_learning.py`.
