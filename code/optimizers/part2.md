---
title: "AdaGrad: A Step Size for Each Weight"
description: "One learning rate for all weights fails when some slopes are large and some are rare. AdaGrad gives each weight its own step, from the slopes it has seen."
date: 2027-01-02
tags: [optimizers, adagrad, adaptive-learning-rate, training]
series: "Optimizers from the Ground Up"
series_part: 5
motif: waves
accent: "#7c9cff"
---

You learn a new language. The word "the" comes in every sentence. After a week you know it well, and the next example teaches you almost nothing. But the word "glacier" comes once a month. When it does, you must learn from it as much as you can.

A model meets words in the same way. So why should all its weights take steps by the same rule, with the same learning rate?

{{SK:o2_words|A common word gives a slope in almost every example. A rare word gives one now and then. With one shared learning rate, the rare word hardly learns.}}

## The failure: one rate for everybody

Look at the smallest case. A model has two weights, and both must go from 0 to 1. The first belongs to a common word, which is in every example. The second belongs to a rare word, which is in every tenth example. When a word is missing, its slope is 0, and its weight does not move.

For a word that is present, the loss is $$(w - 1)^2$$ and the slope is $$2(w - 1)$$. So the first slope is $$2(0 - 1) = -2$$. Plain SGD with a rate of 0.05 makes the step $$0 - 0.05 \times (-2) = 0.1$$. This goes on:

| Examples seen | Common word, plain | Rare word, plain |
|---|---|---|
| 10 | 0.65 | 0.10 |
| 50 | 0.99 | 0.41 |
| 100 | 1.00 | 0.65 |

The common word is finished after 50 examples. The rare word is not finished after 100.

Could we raise the rate for all? Here yes, because both words have the same curve. In a real model one rate must serve thousands of weights with very different slopes. The steepest one sets the limit, and the rare ones wait. That is the [narrow valley](optimizer-what-it-does.md) again.

## The idea: give each weight a record of its slopes

Give each weight a notebook. In it, the weight adds up how large its slopes were so far. A weight with many large slopes has a full notebook, and it takes small steps. A weight with few or small slopes has an almost empty one, and it takes large steps.

This is **AdaGrad**, short for "adaptive gradient". Adaptive means that it changes by itself. The rule has two lines, for each weight alone:

$$
G_t = G_{t-1} + g_t^2
$$

$$
w_{t+1} = w_t - \frac{\eta}{\sqrt{G_t} + \epsilon}\; g_t
$$

- $$G_t$$ is the notebook: the sum of all squared slopes of this weight so far. It starts at 0.
- We square the slopes, so that plus and minus cannot cancel. Only the size counts here.
- We take the square root, so that the result is again on the scale of a slope.
- $$\epsilon$$ ("epsilon") is a tiny number, for example $$10^{-10}$$. It prevents a division by zero.
- $$\eta$$ is the learning rate. It is still shared, but now each weight divides it by its own number.

### Back to the two words

The same two weights again, now with AdaGrad and $$\eta = 0.5$$:

| Examples seen | Common word, AdaGrad | Rare word, AdaGrad |
|---|---|---|
| 10 | 1.00 | 0.50 |
| 50 | 1.00 | 0.95 |
| 100 | 1.00 | 1.00 |

The first time that the rare word comes, its notebook is still empty. So its first step is 0.5, just as long as the first step of the common word. After 100 examples the rare word is done too.

### What the first step looks like

At step 1 the notebook holds only $$g_1^2$$, and its root is the size of $$g_1$$. So the first step is $$\eta\, g_1 / |g_1|$$, which is plus or minus $$\eta$$. **The size of the slope has gone.** A weight with the slope 1,000 and one with the slope 0.001 make a first step of the same length.

## Three steps by hand

We use the valley $$(x^2 + 20y^2)/2$$ with the start $$(10, 1)$$ and the rate $$\eta = 1$$. In all our valley examples the rates are large, so that you can see the steps. A real network needs much smaller ones.

| Step | Slope $$g$$ | Notebook $$G$$ | $$\sqrt{G}$$ | To subtract, $$g/\sqrt G$$ | New weights |
|---|---|---|---|---|---|
| 1 | (10, 20) | (100, 400) | (10, 20) | (1, 1) | (9, 0) |
| 2 | (9, 0) | (181, 400) | (13.45, 20) | (0.669, 0) | (8.331, 0) |
| 3 | (8.331, 0) | (250.4, 400) | (15.82, 20) | (0.526, 0) | (7.805, 0) |

Both weights move by exactly 1 in the first step, although one slope is twice the other. Then $$y$$ is done. That was luck: it started at 1, and the step was 1. There is no jumping between walls.

But look at the moves of $$x$$: 1, then 0.669, then 0.526. They shrink fast, and $$x$$ is still at 7.8. With this rate it takes 121 steps to bring the loss below 0.01. With a rate of 2 it takes 36, and with a rate of 5 only 8. So on such a short walk the fading is no problem.

{{SCENE:opt_o2_own|Plain gradient descent jumps between the walls. AdaGrad takes equally long first steps in both directions, and then walks along the floor. Its steps get shorter and shorter.}}

## Why the square root of a sum of squares?

The formula looks like a guess, but there is a reason. Think of one weight, and ask which fixed rate would have been best for it.

There are two costs. A small rate is slow. A large rate jumps around, and it costs more when the slopes are large. The best rate balances the two:

{{FIG:o2_two|The two costs for a weight with D = 1 and a sum of squares of 100. The best rate is where the lines cross, at 1 divided by the square root of 100.}}

If you work this out for a safe upper bound of the cost, the best rate is $$D / \sqrt{\sum g^2}$$. Here $$D$$ is how far the weight has to go, and $$\sum g^2$$ is the sum of all its squared slopes. AdaGrad has the same form, with $$\eta$$ in the place of $$D$$. So $$\eta$$ is a guess of how far a weight must go. Nobody knows the future slopes, so AdaGrad uses the ones that it has seen. And each weight gets its own answer.

<details><summary>The calculation, step by step</summary>

Let $$w^*$$ be the best place, and $$D$$ the largest distance from it. One step changes the squared distance:

$$
(w_{t+1} - w^*)^2 = (w_t - w^*)^2 - 2\eta\, g_t (w_t - w^*) + \eta^2 g_t^2
$$

This is for one fixed rate. The term $$g_t(w_t - w^*)$$ is the useful one. In a bowl-shaped loss it is at least as large as the loss that is left at step $$t$$. So we want to know how large it can be. Bring it to the left side and add up all steps. The squared distances cancel in pairs, and only the first one, at most $$D^2$$, can stay. Then divide everything by $$2\eta$$:

$$
\sum_t g_t (w_t - w^*) \;\le\; \frac{D^2}{2\eta} + \frac{\eta}{2} \sum_t g_t^2
$$

These are the two costs from above. Their sum is smallest when both are equal:

$$
\frac{D^2}{2\eta} = \frac{\eta}{2}\sum_t g_t^2 \quad\Rightarrow\quad \eta = \frac{D}{\sqrt{\sum_t g_t^2}}
$$

There it is: the distance, divided by the root of the sum of squares. This is the best rate for the **bound**, so it is a reason and not yet a proof. AdaGrad's rate changes at every step, and the paper needs a longer argument for that.

</details>

> [!PAPER] Duchi, Hazan and Singer (2011), Adaptive Subgradient Methods · page 2
> [![The passage that says that infrequent features get high learning rates, so that the learner takes notice](/img/writings/optimizers/o2-adagrad.png)](/img/writings/optimizers/o2-adagrad.png)
>
> **What it says:** common features get very low learning rates and "infrequent features high learning rates". Each time a rare one is seen, "the learner should 'take notice'".
>
> **What it means:**
>
> A "feature" is an input such as "this word is present".
>
> [The paper](https://jmlr.org/papers/v12/duchi11a.html) proves a promise about the worst case. AdaGrad is nearly as good as the best fixed step sizes, chosen afterwards by someone who knows all the slopes. The full method keeps a whole matrix. For large models it is too expensive, so everybody uses the version with one number for each weight.

## On real film reviews

We took 25,000 film reviews and trained a tiny model on them. It must say if a review is good or bad. It has one weight for each of the 20,000 most common words, and it reads all reviews once. Then we test it on 25,000 new ones.

Most of these words are rare: 91% of them are in less than 1 review of 100. "Bad" is in 5,887 reviews. "Unwatchable" is in 102, and it is a very clear sign.

| Rule | Best rate of 5 | Wrong on new reviews | Mean size of a weight, common words | The same, rare words |
|---|---|---|---|---|
| plain SGD | 0.1 | 14.9% | 0.062 | 0.008 |
| momentum 0.9 | 0.03 | 13.5% | 0.104 | 0.019 |
| AdaGrad | 0.03 | **11.7%** | 0.089 | **0.054** |

{{FIG:o2_film|Wrong answers on new reviews for each rule at five learning rates. AdaGrad is better at its best rate, and it is less sensitive to the rate.}}

The last two columns help to explain it. We ignore the signs and call a word rare if it is in less than 1 review of 100. With plain SGD the weights of rare words stay near 0, at 0.008. They hardly moved. With AdaGrad they are about 7 times larger. This fits the idea, although it does not prove that the rare words alone made the difference.

[![Terminal: two words, three steps in the valley, the film reviews with three rules, and the fading step](/img/writings/optimizers/o2_adagrad-run.png)](/img/writings/optimizers/o2_adagrad-run.png)

> [!WARNING] What this test does not show
> One pass is short, and this model is very simple. With more passes plain SGD may catch up. We chose each rate by its result on the same new reviews, so all three numbers are a bit too good. Words are very uneven, and that suits AdaGrad. On other data the gain can be smaller.

## In Python

```python
import math
x, y, Gx, Gy = 10.0, 1.0, 0.0, 0.0
for step in range(3):
    gx, gy = x, 20 * y
    Gx, Gy = Gx + gx**2, Gy + gy**2                  # the notebooks only grow
    x = x - 1.0 * gx / (math.sqrt(Gx) + 1e-10)
    y = y - 1.0 * gy / (math.sqrt(Gy) + 1e-10)
print(round(x, 3))    # 7.805
```

```python
import torch
w = torch.tensor([10.0, 1.0], requires_grad=True)
opt = torch.optim.Adagrad([w], lr=1.0)        # the default rate is 0.01
for step in range(3):
    loss = (w[0]**2 + 20 * w[1]**2) / 2
    opt.zero_grad(); loss.backward(); opt.step()
```

Both reach the same $$x$$. We also compared them over 50 random steps, and they agree exactly (in 64-bit numbers).

## The flaw: a notebook that only grows

Each squared slope is positive. So $$G$$ can only grow, and the rate $$\eta/\sqrt G$$ of this weight can only fall. Take a weight whose slope is 1 at every step. After $$t$$ steps, $$G = t$$, and the step is $$\eta/\sqrt t$$:

| Step | 1 | 4 | 100 | 10,000 |
|---|---|---|---|---|
| Length of the step, with $$\eta = 1$$ | 1 | 0.5 | 0.1 | 0.01 |

{{SK:o2_fade|A slope of 1 at every step. The notebook gets heavier, and the steps get shorter. After a long time the weight hardly moves, even if it still has far to go.}}

For a bowl-shaped loss with noisy slopes a falling rate is useful, and the proof uses it. But a deep network is not one bowl. In the first steps the slopes are often very large, and the notebook never forgets them. Later, when the real work starts, the weight is almost frozen.

> [!TIP] Try it yourself
> Start the valley at $$(10, 1)$$, but write 1,000 into both notebooks before the first step. Will $$x$$ get farther in three steps, or less far? This is what a few wild slopes at the start of training do.

<details><summary>The answer</summary>

Less far. After three steps $$x$$ is at 9.155, and without the 1,000 it is at 7.805.

</details>

## AdaGrad on one card

| | AdaGrad |
|---|---|
| Stores per weight | 1 number, $$G$$ |
| Extra cost | a square, a root and a division for each weight |
| Settings | $$\eta$$ from 0.01 to 0.1 as a start; $$\epsilon = 10^{-10}$$ in PyTorch |
| Good at | rare inputs, such as words; less tuning of $$\eta$$ |
| Weak at | long training: the steps fade and never recover |
| Used by | [GloVe](https://aclanthology.org/D14-1162/), a well-known set of word vectors, with a rate of 0.05 |

> [!TAKEAWAYS]
> - AdaGrad divides the learning rate of each weight by the root of the sum of its squared slopes.
> - Frequent and steep weights take short steps. Rare and flat ones take long steps.
> - The formula balances two costs: to be slow, and to jump around.
> - The sum never shrinks, so the steps fade. In long training this becomes a brake.

## Check yourself

<details><summary>A weight has seen the slopes 3 and 4. The rate is 0.1. How long is the second step?</summary>

The notebook holds $$9 + 16 = 25$$, and its root is 5. The step is $$0.1 \times 4/5 = 0.08$$.

</details>

<details><summary>You multiply the whole loss by 100. What happens to the steps of AdaGrad?</summary>

Almost nothing. Each slope and each root become 100 times larger, and the factor cancels.

</details>

<details><summary>Why does a rare word get a long step when it comes?</summary>

On the days when it was missing, its slope was 0, so nothing was added to its notebook. The division is by a small number.

</details>

**The next problem.** The notebook remembers the first day as clearly as yesterday. What if it could forget? Go on to [RMSProp and AdaDelta](optimizer-rmsprop-and-adadelta.md).

<!--PAGE
slug: optimizer-rmsprop-and-adadelta
title: "RMSProp and AdaDelta: Learn to Forget"
description: "AdaGrad remembers every slope for ever, so its steps fade away. RMSProp uses a moving average instead. AdaDelta goes on and removes the learning rate."
-->

How cold is it this week? Yesterday tells you more than a day last year. Old days should count less and less, and at some point not at all.

[AdaGrad](optimizer-adagrad.md) adds up every slope since the first step, and the oldest counts as much as the newest. This page repairs that with one small change, which is inside Adam and most later optimizers.

{{SK:o2_window|AdaGrad adds every slope for ever. RMSProp lets old slopes fade, so the number follows what happens now.}}

## The failure: frozen by old news

Take one weight. For 100 steps its slope is 10. Then the ground changes, and the slope is 0.1 from now on. The learning rate is 1. How long are the steps of AdaGrad?

- At step 1 the step is 1. At step 100 it is 0.1, because the notebook has filled up.
- At step 101 it is 0.001. The new slope is 100 times smaller, but the notebook still holds the 100 old slopes of size 10.
- At step 400 it is **still 0.001**. 300 small slopes changed almost nothing.

The large slopes are long gone, but they still decide. We want a notebook that forgets.

## The idea: an average of the recent past

We replace the sum by a **moving average**:

$$
v_t = \beta\, v_{t-1} + (1 - \beta)\, g_t^2
$$

$$
w_{t+1} = w_t - \frac{\eta}{\sqrt{v_t} + \epsilon}\; g_t
$$

- $$v_t$$ is the moving average of the squared slopes. It starts at 0.
- $$\beta$$ is the part of the old average that stays. Hinton's slide uses 0.9. PyTorch calls it `alpha` and uses 0.99.
- $$1 - \beta$$ is the part that comes from the new slope. The two parts add up to 1, so $$v$$ stays on the scale of $$g^2$$.

The second line is AdaGrad's. The root of the mean of the squares is called **RMS**, for "root mean square". That gives the name **RMSProp**.

### How long does it remember?

Put the rule into itself a few times:

$$
v_t = (1-\beta)\big(g_t^2 + \beta\, g_{t-1}^2 + \beta^2 g_{t-2}^2 + \beta^3 g_{t-3}^2 + \dots\big)
$$

Each older slope counts $$\beta$$ times as much as the one after it. With $$\beta = 0.9$$, a slope from 10 steps ago counts 0.35 times as much as the new one. From 50 steps ago it counts 0.005 times as much. As a rule of thumb, the average looks back over $$1/(1 - \beta)$$ steps. That is 10 steps for 0.9, 100 for 0.99 and 1,000 for 0.999.

Now the weight from above, with RMSProp and $$\beta = 0.9$$:

| Step | Slope | AdaGrad, step length | RMSProp, step length |
|---|---|---|---|
| 1 | 10 | 1.000 | 3.162 |
| 100 | 10 | 0.100 | 1.000 |
| 101 | 0.1 | 0.001 | 0.011 |
| 150 | 0.1 | 0.001 | 0.138 |
| 200 | 0.1 | 0.001 | 0.889 |
| 400 | 0.1 | 0.001 | 1.000 |

{{FIG:o2_forget|The step length of both rules. At step 101 the slope becomes 100 times smaller. RMSProp forgets the old slopes and takes full steps again. AdaGrad does not recover.}}

After about 100 steps RMSProp takes full steps again. Why not after 10? The old slopes were 100 times larger, so their squares were 10,000 times larger. Even a small rest of them outweighs the new ones for a while.

But look at the first line: 3.162 is too long. The average starts at 0, so at first it is too small. We will meet this again on the next page.

## Why not use only the sign?

If a steady slope always gives a step of length $$\eta$$, why do we need $$v$$ at all? We could look only at the sign of the slope, and always step by $$\eta$$. An old method called **Rprop** works much like this, and it is good when you use all the data for each step.

With small batches it fails. Geoffrey Hinton showed this on his slides with ten batches. Nine of them give the slope +0.1, and one gives −0.9. They add up to 0, so the weight should stay where it is.

{{SK:o2_vote|Nine small votes for left, one loud vote for right. Added up they are equal. If you hear only the sign, nine beat one and the weight runs away.}}

| Rule, with a rate of 0.01 | After 10 steps | After 1,000 steps |
|---|---|---|
| only the sign | −0.08 | −8.00 |
| RMSProp, $$\beta = 0.9$$ | −0.13 | −0.81 |
| RMSProp, $$\beta = 0.99$$ | −0.38 | −0.51 |
| plain SGD | 0 | 0 |

In the first ten steps RMSProp drifts even farther than the sign. Now look at 1,000 steps, which are 100 rounds of the same ten. The sign rule runs away at full speed.

With $$\beta = 0.99$$, RMSProp divides neighbouring slopes by almost the same number, so their sizes still count. With 0.9 the divisor jumps by half when the large slope comes. That is why this weight drifts more.

> [!PAPER] Hinton, Srivastava and Swersky, Neural Networks for Machine Learning, Lecture 6 · slide 29
> [![The slide with the title rmsprop: a mini-batch version of rprop, and its formula](/img/writings/optimizers/o2-rmsprop.png)](/img/writings/optimizers/o2-rmsprop.png)
>
> **What it says:** "why not force the number we divide by to be very similar for adjacent mini-batches?"
>
> **What it means:**
>
> There is no paper for RMSProp. Its source is [this lecture slide](https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf), which credits Tijmen Tieleman. "MeanSquare" is our $$v$$. The slide uses $$\beta = 0.9$$, and it names no learning rate.

## Three steps by hand

RMSProp in our valley, with $$\eta = 0.5$$ and $$\beta = 0.9$$:

| Step | Slope $$g$$ | $$v$$ | To subtract | New weights |
|---|---|---|---|---|
| 1 | (10, 20) | (10, 40) | (1.581, 1.581) | (8.419, −0.581) |
| 2 | (8.419, −11.623) | (16.09, 49.51) | (1.049, −0.826) | (7.369, 0.245) |
| 3 | (7.369, 4.896) | (19.91, 46.95) | (0.826, 0.357) | (6.544, −0.112) |

Check the first step for $$x$$. One tenth of $$10^2$$ is 10. So we subtract $$0.5 \times 10/\sqrt{10} = 1.581$$.

After 20 steps the loss is 1.6, and after 40 steps it is 0.31. But after 60 steps it is 0.76, which is **higher**.

What happened? Near the floor the slopes are small, and $$v$$ becomes small too. Their ratio does not shrink. So the weight takes steps of about 0.5 even when it is already there, and it hops around the goal. RMSProp needs a learning rate that goes down at the end.

## AdaDelta: can we lose the learning rate too?

At almost the same time, in 2012, Matthew Zeiler looked at the same flaw. He found the same moving average. Then he went one step farther, with a question about **units**.

Say that a weight is measured in metres, and the loss in coins. Then a slope is in coins per metre. In RMSProp the slope is divided by a typical slope, and the units cancel. The result is a number without a unit. But the move must be in metres! In RMSProp only $$\eta$$ can bring the metres, and a person has to choose it.

Zeiler's answer is the typical size of the last **moves**. They are in metres:

$$
\Delta_t = -\frac{\sqrt{u_{t-1} + \epsilon}}{\sqrt{v_t + \epsilon}}\; g_t, \qquad u_t = \rho\, u_{t-1} + (1 - \rho)\, \Delta_t^2
$$

- $$\Delta_t$$ ("delta") is the move of the weight: $$w_{t+1} = w_t + \Delta_t$$.
- $$u_t$$ is the moving average of the squared moves. It starts at 0.
- $$\rho$$ ("rho") is the same as our $$\beta$$, for both averages.
- $$\epsilon$$ stands under both roots now, and it has a second task. At the start $$u$$ is 0, so only $$\epsilon$$ allows a first small move.

There is no $$\eta$$ any more. In our valley the first move is $$\sqrt{10^{-6}}/\sqrt{10} \times 10 \approx 0.00316$$, which is tiny. The next are 0.00324 and 0.00330. It has to gain speed from its own small moves, and it needs 1,795 steps to cross our valley.

So the learning rate has not really gone. It hides in $$\epsilon$$, which sets the speed of the start. PyTorch even gives AdaDelta a factor `lr` again, with the default 1.0.

> [!PAPER] Zeiler (2012), ADADELTA: An Adaptive Learning Rate Method · §3 · page 3
> [![The two drawbacks of AdaGrad that the paper wants to repair](/img/writings/optimizers/o2-zeiler.png)](/img/writings/optimizers/o2-zeiler.png)
>
> **What it says:** AdaGrad has two drawbacks: "the continual decay of learning rates throughout training" and the need to choose a global learning rate by hand.
>
> **What it means:**
>
> The moving average repairs the first. The units repair the second, at least in part. [The paper](https://arxiv.org/abs/1212.5701) reports 2.00% wrong on MNIST after 6 passes, close to the best tuned method in its own comparison.

## When the job changes

Forgetting should help most when the world changes. So we made a test. Our digit network learns for 3 passes. Then the job changes: each picture now gets the name of the **next** digit. A 3 must be called "4". The network has to learn the new names.

| Rule, with its rate | Loss after 3 passes | New job, after 100 steps | after 300 steps | after 3 passes |
|---|---|---|---|---|
| plain, 0.3 | 0.065 | 0.190 | 0.117 | 0.056 |
| AdaGrad, 0.03 | 0.082 | 0.285 | 0.175 | 0.080 |
| RMSProp, 0.003 | 0.078 | 0.203 | 0.126 | **0.056** |
| AdaDelta, 1.0 | **0.061** | 0.303 | 0.153 | 0.062 |

RMSProp learns the new job faster than AdaGrad, as we hoped. After three more passes the gap is still there: 0.056 against 0.080. But look at the first row too. Plain SGD does just as well. It has nothing to forget, because it never remembered.

[![Terminal: the step lengths, the vote, three steps in the valley, and the digits with a changed job](/img/writings/optimizers/o2_rmsprop-run.png)](/img/writings/optimizers/o2_rmsprop-run.png)

> [!WARNING] What this test does not show
> On these digits a step for each weight brings little. The numbers are averages of 3 runs, on training pictures. We tried three rates for each rule, and only one for AdaDelta. We kept the best after the first 3 passes. Each time the largest rate won, so a still larger one may be better. The test does not show which rule is best.

## In Python

```python
import math
x, y, vx, vy = 10.0, 1.0, 0.0, 0.0
for step in range(3):
    gx, gy = x, 20 * y
    vx = 0.9 * vx + 0.1 * gx**2            # one tenth new, nine tenths old
    vy = 0.9 * vy + 0.1 * gy**2
    x = x - 0.5 * gx / (math.sqrt(vx) + 1e-8)
    y = y - 0.5 * gy / (math.sqrt(vy) + 1e-8)
print(round(x, 3), round(y, 3))    # 6.544 -0.112
```

```python
import torch
w = torch.tensor([10.0, 1.0], requires_grad=True)
opt = torch.optim.RMSprop([w], lr=0.5, alpha=0.9)    # alpha is our beta; the default is 0.99
# AdaDelta: torch.optim.Adadelta([w], lr=1.0, rho=0.9)
for step in range(3):
    loss = (w[0]**2 + 20 * w[1]**2) / 2
    opt.zero_grad(); loss.backward(); opt.step()
```

Our versions of both rules agree with PyTorch. A common mistake is to copy a rate from SGD. The step is now about $$\eta$$ long for each weight, so 0.1 is huge. Start near 0.001.

## Both on one card

| | RMSProp | AdaDelta |
|---|---|---|
| Stores per weight | 1 number, $$v$$ | 2 numbers, $$v$$ and $$u$$ |
| Extra cost | a square, a root, a division | twice that |
| Settings | $$\eta = 0.001$$, $$\beta = 0.9$$ to 0.99 | $$\rho = 0.9$$ to 0.95, $$\epsilon = 10^{-6}$$ |
| Good at | long training, jobs that change | no search for $$\eta$$ |
| Weak at | too long first steps; hops at the end | a slow start that depends on $$\epsilon$$ |
| Used by | the first [Atari player](https://arxiv.org/abs/1312.5602) of DeepMind | we know of no large model today |

> [!TAKEAWAYS]
> - RMSProp is AdaGrad with a memory that fades. It looks back over about $$1/(1-\beta)$$ steps.
> - A steady slope gives a step of length $$\eta$$, large slope or small.
> - With a long memory, neighbouring batches are divided by nearly the same number, so their sizes still count.
> - AdaDelta replaces the learning rate by the size of its own last moves. The start then depends on $$\epsilon$$.

## Check yourself

<details><summary>Beta is 0.99. About how many steps does the average look back?</summary>

About $$1/(1 - 0.99) = 100$$ steps.

</details>

<details><summary>v is 4, beta is 0.9 and the new slope is 3. What is the new v?</summary>

It is $$0.9 \times 4 + 0.1 \times 9 = 4.5$$.

</details>

<details><summary>Why is the first step of RMSProp longer than the rate?</summary>

The average starts at 0. After one step it holds only a tenth of $$g^2$$ when beta is 0.9. We divide by a number that is too small, so the step is $$\sqrt{10} \approx 3.16$$ times too long.

</details>

**The next problem.** We have two good memories. [Momentum](optimizer-momentum.md) remembers the direction. RMSProp remembers the size. Can one rule have both, and correct the bad first steps? Go on to [Adam](optimizer-adam.md).

<!--PAGE
slug: optimizer-adam
title: "Adam: Two Memories and a Fair Start"
description: "Adam joins momentum and RMSProp, and repairs their weak start. Every line of the rule derived, three steps by hand, and a small language model as a test."
-->

A good hiker uses two things. One is a sense of direction: the path has gone down to the left for a while, so go on. The other is a sense of the ground: here it is rough, so take short steps. With only one of the two, the hiker gets lost or falls.

[Momentum](optimizer-momentum.md) is the sense of direction. [RMSProp](optimizer-rmsprop-and-adadelta.md) is the sense of the ground. **Adam** has both, and it became the standard way to train neural networks.

{{SK:o2_flow|Each slope goes into two memories. One keeps the direction, and one keeps the size. Both are corrected for their start at 0. Then one is divided by the root of the other.}}

## The failure: two half solutions

Our valley shows what each half lacks. Momentum with $$\beta = 0.9$$ and the rate 0.09 shares one learning rate between both weights, and it rolls 5.9 past the floor. RMSProp gives each weight its own step, but near the goal it hops by about half a unit for ever. It has no memory of the direction, so it cannot see that its steps cancel.

And RMSProp made its first step 3.16 times too long. We must understand that before we add more.

## The rule

Adam keeps two moving averages for each weight:

$$
m_t = \beta_1\, m_{t-1} + (1 - \beta_1)\, g_t
$$

$$
v_t = \beta_2\, v_{t-1} + (1 - \beta_2)\, g_t^2
$$

Both start at 0, so their first values are too small. Adam corrects this. The step is called **bias correction**:

$$
\hat m_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat v_t = \frac{v_t}{1 - \beta_2^t}
$$

And it makes the step:

$$
w_{t+1} = w_t - \eta\, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
$$

- $$m_t$$ is the average of the last slopes: the momentum, written as an average. It is called the first moment.
- $$v_t$$ is the average of the last squared slopes, as in RMSProp. It is called the second moment.
- $$\beta_1 = 0.9$$ looks back about 10 steps. $$\beta_2 = 0.999$$ looks back about 1,000 steps.
- $$\hat m_t$$ and $$\hat v_t$$ (say "m hat" and "v hat") are the corrected values.
- $$\beta_1^t$$ means $$\beta_1$$ multiplied by itself $$t$$ times. Here the small $$t$$ is a power.
- $$\eta = 0.001$$ is the usual first try, and $$\epsilon = 10^{-8}$$ prevents a division by zero.

The name comes from "adaptive moment estimation".

## Why the start needs a correction

Say that the slope is always 1. Then a fair average of the slopes is 1. But $$m$$ starts at 0, and after one step it is $$0.9 \times 0 + 0.1 \times 1 = 0.1$$. That is 10 times too small. After two steps it is $$0.9 \times 0.1 + 0.1 = 0.19$$.

Now divide each by $$1 - 0.9^t$$:

$$
\frac{0.1}{1 - 0.9} = 1, \qquad \frac{0.19}{1 - 0.9^2} = \frac{0.19}{0.19} = 1
$$

Both are right now. Why does this number work at every step? Write the average as a sum of all slopes so far:

$$
m_t = (1 - \beta_1)\big(g_t + \beta_1\, g_{t-1} + \dots + \beta_1^{t-1} g_1\big)
$$

If all slopes are equal to $$g$$, we can take $$g$$ out. What is left is $$(1-\beta_1)(1 + \beta_1 + \dots + \beta_1^{t-1})$$. Multiply it out, and nearly all terms cancel in pairs:

$$
(1 - \beta_1)(1 + \beta_1 + \dots + \beta_1^{t-1}) = 1 - \beta_1^t
$$

So $$m_t = (1 - \beta_1^t)\, g$$. The shares of all slopes in this average add up to $$1 - \beta_1^t$$, and not to 1. Divide by that number, and the average is fair from the first step on. The same holds for $$v$$. If the slopes only shake around a fixed value, the correction is still right on average.

Without the correction, the two errors do not cancel. At step 1, $$m$$ is 10 times too small, but $$\sqrt v$$ is $$\sqrt{1000} \approx 32$$ times too small:

| Step, with a steady slope | 1 | 2 | 3 | 10 | 100 | 1,000 |
|---|---|---|---|---|---|---|
| Step length / $$\eta$$, not corrected | 3.16 | 4.25 | 4.95 | 6.53 | 3.24 | 1.26 |
| Step length / $$\eta$$, corrected | 1 | 1 | 1 | 1 | 1 | 1 |

{{FIG:o2_start|The step length for a steady slope. Without the correction the first steps are up to 6.6 times too long, and it takes thousands of steps until that is gone. With it, the length is 1 from the start.}}

The start is the worst time for steps that are six times too long, because the network is still random.

> [!PAPER] Kingma and Ba (2015), Adam: A Method for Stochastic Optimization · Algorithm 1 · page 2
> [![Algorithm 1 of the Adam paper with its default settings](/img/writings/optimizers/o2-adam-alg.png)](/img/writings/optimizers/o2-adam-alg.png)
>
> **What it says:** good default settings are $$\alpha = 0.001$$, $$\beta_1 = 0.9$$, $$\beta_2 = 0.999$$ and $$\epsilon = 10^{-8}$$.
>
> **What it means:**
>
> [The paper](https://arxiv.org/abs/1412.6980) writes $$\alpha$$ for our $$\eta$$ and $$\theta$$ for our $$w$$. All lines hold for each weight alone. These defaults are also the ones in PyTorch today.

## Three steps by hand

Our valley, with $$\eta = 0.5$$ and the usual betas. First the flat weight $$x$$:

| Step | $$g$$ | $$m$$ | $$v$$ | $$\hat m$$ | $$\hat v$$ | To subtract | New $$x$$ |
|---|---|---|---|---|---|---|---|
| 1 | 10 | 1 | 0.1 | 10 | 100 | 0.5 | 9.5 |
| 2 | 9.5 | 1.85 | 0.19015 | 9.737 | 95.12 | 0.499 | 9.001 |
| 3 | 9.001 | 2.5651 | 0.27097 | 9.465 | 90.42 | 0.498 | 8.503 |

Now the steep weight $$y$$:

| Step | $$g$$ | $$m$$ | $$v$$ | $$\hat m$$ | $$\hat v$$ | To subtract | New $$y$$ |
|---|---|---|---|---|---|---|---|
| 1 | 20 | 2 | 0.4 | 20 | 400 | 0.5 | 0.5 |
| 2 | 10 | 2.8 | 0.4996 | 14.737 | 249.92 | 0.466 | 0.034 |
| 3 | 0.678 | 2.5878 | 0.49956 | 9.549 | 166.69 | 0.370 | −0.336 |

Check step 2 for $$y$$. $$m = 0.9 \times 2 + 0.1 \times 10 = 2.8$$. The correction divides by $$1 - 0.9^2 = 0.19$$, which gives 14.737. For $$v$$ it divides by $$1 - 0.999^2 = 0.001999$$.

Both weights start with the same move of 0.5. But in step 3, $$y$$ is almost at the floor and still moves by 0.370. That is the momentum part: Adam can roll too far as well.

{{SCENE:opt_o2_adam|Momentum alone rolls far past the goal. RMSProp alone arrives and then hops around it. Adam goes a little too far, turns back, and comes close.}}

In this small valley Adam needs 77 steps until the loss stays below 0.01. We watched 2,000 steps. With a fixed rate this large, it can jump out again much later.

Plain gradient descent with its best rate needed 44, and good momentum 16. So Adam is not the fastest where everything is smooth and exact. Its strength is elsewhere.

## What Adam's step means

Look at the ratio $$\hat m / \sqrt{\hat v}$$ once more. If the slopes flip for a long time, +1, −1, +1, −1, their average is near 0. Their squares are all 1, so the average of the squares is 1. The ratio is near 0, and the weight almost stands still. If all slopes are +1, the ratio is 1.

What happens in between? Say that the slopes have the mean $$\mu$$ and a noise of the spread $$s$$ around it. Then $$\hat m$$ is close to $$\mu$$. The average of the squares is $$\mu^2 + s^2$$. So:

$$
\frac{\hat m}{\sqrt{\hat v}} \approx \frac{\mu}{\sqrt{\mu^2 + s^2}} = \frac{\pm 1}{\sqrt{1 + (s/\mu)^2}}
$$

This number lies between −1 and 1. It is the **progress** in the right direction for each step, on average, and it says **how sure the direction is**:

| Noise $$s$$, for a mean slope of 1 | 0 | 1 | 3 | 10 |
|---|---|---|---|---|
| Progress per step / $$\eta$$, measured on average | 1.000 | 0.707 | 0.316 | 0.099 |

If all slopes agree, the weight moves by $$\eta$$ at each step. If they are mostly noise, it gets forward slowly. It still shakes: with the noise 10 a single step is about $$0.2\,\eta$$ long, but half of that is back and forth. The size of the slope itself does not matter. So $$\eta$$ has a clear meaning now: it is the usual scale of one step.

> [!PAPER] The same paper · §2.1 · page 3
> [![The passage that says that the steps of Adam are approximately bounded by the stepsize](/img/writings/optimizers/o2-adam-bound.png)](/img/writings/optimizers/o2-adam-bound.png)
>
> **What it says:** the size of the steps is "approximately bounded by the stepsize setting".
>
> **What it means:**
>
> If you know that good weights lie within about 1 of the start, and you plan 1,000 steps, then 0.001 is a reasonable $$\eta$$. With SGD you cannot think like this, because the slope sets the length. The bound is a rule of thumb. Take 1,000 slopes of 1 and then slopes of 10. The steps grow to about $$4.5\,\eta$$ for a while.

We tested this on the digits. We multiplied every slope by 1,000, as if someone had changed the units of the loss:

| One pass over the digits | Wrong, normal slopes | Wrong, slopes × 1,000 |
|---|---|---|
| Adam, rate 0.001 | 6.2% | 6.2% |
| plain SGD, rate 0.1 | 7.2% | 90.2% |

Adam does not notice. Plain SGD makes steps that are 1,000 times too long. Its loss becomes infinite, and the training breaks. We count that as guessing, 90.2% wrong. Each number is one run.

## A small language model

Now the kind of network that made Adam famous. A small transformer with 0.6 million weights reads Wikipedia text and guesses the next letter. Each rule gets 1,000 steps and four learning rates. With its best rate it runs 3 times. This is the average loss on text that it has not seen:

| Rule | Best rate | Loss on new text |
|---|---|---|
| plain SGD | 0.3 | 2.470 |
| momentum 0.9 | 0.3 | 2.323 |
| RMSProp | 0.001 | 2.075 |
| Adam | 0.003 | **1.770** |

{{FIG:o2_lm|The loss on new text during 1,000 steps, each rule with its best rate. This is the first run of each, and the table shows the average of three. At the end every idea has made the loss lower, and Adam has both ideas.}}

The order is the order of our pages. Momentum helps, although in one of its three runs it gained almost nothing. A step for each weight helps more. Both together help most.

[![Terminal: the start with and without correction, three steps, the noise test, and the small language model with four rules](/img/writings/optimizers/o2_adam-run.png)](/img/writings/optimizers/o2_adam-run.png)

> [!WARNING] What this test does not show
> The model is tiny and 1,000 steps are few. Plain SGD would come closer with more steps. We chose each rate on the same new text, with one run for each rate. All rules had a warm-up of 50 steps and a limit on very large slopes, and a limit like that changes plain SGD most.

## In Python

```python
import math
w, m, v = 10.0, 0.0, 0.0                       # the flat weight of the valley
lr, b1, b2, eps = 0.5, 0.9, 0.999, 1e-8
for t in range(1, 4):                          # t starts at 1, or we divide by zero
    g = w
    m = b1 * m + (1 - b1) * g                  # which way
    v = b2 * v + (1 - b2) * g * g              # how large
    m_hat = m / (1 - b1 ** t)                  # the fair start
    v_hat = v / (1 - b2 ** t)
    w = w - lr * m_hat / (math.sqrt(v_hat) + eps)
print(round(w, 3))    # 8.503
```

```python
import torch
w = torch.tensor([10.0, 1.0], requires_grad=True)
opt = torch.optim.Adam([w], lr=0.5, betas=(0.9, 0.999), eps=1e-8)
for t in range(3):
    loss = (w[0]**2 + 20 * w[1]**2) / 2
    opt.zero_grad(); loss.backward(); opt.step()
```

Both give 8.503 for $$x$$. Over 50 random steps in 64-bit numbers, our rule and PyTorch differ by less than $$10^{-15}$$.

> [!TIP] Try it yourself
> Remove the two correction lines and use `m` and `v` directly. Will the first three steps be longer or shorter?

<details><summary>The answer</summary>

Much longer. After three steps $$w$$ is at 3.915 and not at 8.503.

</details>

Two common mistakes. First, Adam's memory belongs to the training: if you stop and continue later, save the optimizer too, and not only the weights. Second, `weight_decay` in `Adam` does not do what most people expect. That is the next page.

## Adam on one card

| | Adam |
|---|---|
| Stores per weight | 2 numbers, $$m$$ and $$v$$. For a model with 7 billion weights in 32-bit numbers that is 56 GB |
| Extra cost | about ten small operations for each weight; little next to the backward walk |
| Settings | $$\eta = 0.001$$, or about 0.0003 for larger transformers; $$\beta_1 = 0.9$$, $$\beta_2 = 0.95$$ to 0.999 |
| Good at | transformers, rare words, slopes of very different sizes, little tuning |
| Weak at | memory; weight decay (next page); it still needs a falling $$\eta$$ at the end |
| Used by | the first [Transformer](https://arxiv.org/abs/1706.03762) with $$\beta_2 = 0.98$$, and [GPT-3](https://arxiv.org/abs/2005.14165) with $$\beta_2 = 0.95$$ |

> [!TAKEAWAYS]
> - Adam keeps an average of the slopes (direction) and an average of their squares (size).
> - Both start at 0, so Adam divides them by $$1 - \beta^t$$. Without that, the first steps have the wrong length. With the usual betas they are several times too long.
> - A usual step is about $$\eta$$ long or shorter. A weight makes less progress when its slopes disagree.
> - Multiply the loss by any positive number, and Adam's steps hardly change, as long as $$\epsilon$$ is small next to the slopes.

## Check yourself

<details><summary>The first slope is −5. Which step does Adam make, with a rate of 0.01?</summary>

After the correction, $$\hat m = -5$$ and $$\hat v = 25$$. The step is $$-0.01 \times (-5)/5 = +0.01$$.

</details>

<details><summary>Why is beta 2 larger than beta 1?</summary>

The size of the slopes changes slowly, and a long average makes the division steady. The direction changes faster, so it needs a shorter memory.

</details>

<details><summary>Adam already corrects its first averages. Why do people still raise the learning rate slowly at the start?</summary>

The correction only makes up for averages that started at 0. At step 1 the two averages still hold a single slope, so they know little. And the network changes fast at the start. Short first steps are safer.

</details>

**The next problem.** Large networks are trained with a gentle pull that keeps the weights small. With SGD everybody added it to the slope. Inside Adam the same trick quietly breaks. Go on to [AdamW](optimizer-adamw.md).

<!--PAGE
slug: optimizer-adamw
title: "AdamW: Weight Decay That Works"
description: "Adding a pull toward zero to the slope works for SGD and fails inside Adam, because Adam divides it away. AdamW moves one term, and large models use it."
-->

A gardener gets a clear order: cut every branch back by a tenth. But the gardener cuts the strong branches by almost nothing, and the weak ones down to the ground. Something between you and the branches changed the order.

This happens in Adam. Take two weights of size 1. One usually sees large slopes, and we call it **loud**. The other sees small slopes, and we call it **quiet**. We ask Adam to shrink both by the same share. It does not.

{{SK:o2_pull|Two weights with the same size and the same wish: pull both back a little. Adam with L2 hardly pulls the loud weight, and it crushes the quiet one. AdamW pulls both by the same share.}}

## Why pull weights back at all?

A network can fit its training data in many ways. Some use huge weights that cancel each other. Such a network often does badly on new data. So we add a gentle pull toward zero: a weight must earn its size.

> [!DEFINITION] Weight decay
> At each step, every weight loses a small share of itself. With the rate $$\eta$$ and the decay $$\lambda$$ ("lambda"), a weight $$w$$ is multiplied by $$1 - \eta\lambda$$.

There is an older way to say almost the same. Add a penalty $$\frac{\lambda}{2} w^2$$ to the loss. Its slope is $$\lambda w$$. This is called **L2 regularization**. For plain SGD the two are equal:

$$
w - \eta\,(g + \lambda w) = (1 - \eta\lambda)\, w - \eta\, g
$$

The left side adds the pull to the slope. The right side shrinks the weight first. It is the same number. So for years programs offered one setting, called `weight_decay`, and added $$\lambda w$$ to the slope. It was right for plain SGD. (With momentum there is a small difference, because L2 also enters the momentum.)

## The failure: Adam divides the pull away

Now put the same thing into Adam. The slope that goes in is $$g + \lambda w$$. [Adam](optimizer-adam.md) then divides by $$\sqrt{\hat v}$$, the typical size of the slopes of this weight. It divides **everything**, and so also the pull. Over many steps the weight feels about:

$$
\text{pull} \approx \eta\, \frac{\lambda w}{\sqrt{\hat v}}
$$

This is a good guide while $$w$$ changes slowly and the pull is small next to the slopes. To be exact, the pull also goes into $$v$$ itself.

Take two weights of size 1 with $$\lambda = 0.1$$. The first is loud: its slopes have the typical size 10. The second is quiet, with slopes of size 0.1.

- The loud weight feels a pull of about $$0.1/10 = 0.01$$ times $$\eta$$.
- For the quiet weight the pull is as large as the slopes, so it also fills $$v$$. The root is about $$\sqrt{0.1^2 + 0.1^2} = 0.14$$. The pull is about $$0.1/0.14 = 0.7$$ times $$\eta$$, some 70 times more.

We let both run for 3,000 steps. The rate is 0.001. Their slopes are only noise, so on average nothing should happen except the decay. The table shows the average of 2,000 runs:

| Rule | Loud weight | Quiet weight |
|---|---|---|
| no decay | 1.00 | 1.00 |
| Adam with L2 | 0.97 | 0.07 |
| AdamW | 0.74 | 0.74 |

{{FIG:o2_two_w|The two weights over 3,000 steps, each as an average of 2,000 runs. With L2 inside Adam, the quiet weight is pulled to zero and the loud one is almost free. With AdamW both follow the same curve.}}

With L2 inside Adam, nobody gets the decay that was asked for.

## The repair: move one term

Keep the pull out of both memories. Let Adam work on the true slope only. Then shrink the weight in a separate step:

$$
w_{t+1} = w_t - \eta\,\lambda\, w_t - \eta\, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
$$

{{SK:o2_where|The same term in two places. Before the memories, it is averaged and divided. After them, it reaches the weight unchanged.}}

Everything else is Adam. This is **AdamW**. The W stands for weight decay, and the separation is called **decoupled** weight decay.

How strong is it? If nothing else happens, a weight is multiplied by $$1 - \eta\lambda$$ at each step. With $$\eta = 0.001$$ and $$\lambda = 0.1$$, after 3,000 steps $$(1 - 0.0001)^{3000} = 0.741$$ is left. Our table shows 0.74. Half is gone after 6,931 steps. With $$\lambda = 0.01$$ it takes 69,314 steps.

### Where does a weight come to rest?

Say that the slopes push a weight outward at every step, always in the same direction. Adam's part is then about $$\eta$$ per step. The pull is $$\eta\lambda w$$, and it grows with the weight. The weight stops where the two are equal:

$$
\eta = \eta\, \lambda\, w \quad\Rightarrow\quad w = \frac{1}{\lambda}
$$

With $$\lambda = 0.1$$ that is 10, and with $$\lambda = 0.01$$ it is 100. The learning rate cancels: it sets how fast the weight gets there, and not where it stops. If the slopes disagree, Adam's part is smaller, and the weight rests closer to 0.

So a weight stays large only when the slopes push it out again and again. That is what "a weight must earn its size" means.

## Three steps by hand

Two weights of size 1, with slopes of 10 and 0.1 in each step. This time the slopes are steady and not noise, and there are only three steps. The rate is 0.01 and $$\lambda = 0.1$$. Adam's part is 0.01 for both, because their slopes are steady. The pull is $$0.01 \times 0.1 = 0.001$$ of the weight.

| Step | Weights now | Pull $$\eta\lambda w$$ | Adam's step | New weights |
|---|---|---|---|---|
| 1 | (1, 1) | 0.001000 | 0.01 | (0.989000, 0.989000) |
| 2 | (0.989, 0.989) | 0.000989 | 0.01 | (0.978011, 0.978011) |
| 3 | (0.978011, 0.978011) | 0.000978 | 0.01 | (0.967033, 0.967033) |

The two weights stay equal, although one slope is 100 times the other. With L2 inside Adam, the pull would be hidden in the slope $$10 + 0.1$$ of the first weight. After the division it would be invisible.

> [!PAPER] Loshchilov and Hutter (2019), Decoupled Weight Decay Regularization · Algorithm 2 · page 3
> [![Algorithm 2: Adam with L2 in pink in line 6, and AdamW in green in line 12](/img/writings/optimizers/o2-adamw-alg.png)](/img/writings/optimizers/o2-adamw-alg.png)
>
> **What it says:** the pink term in line 6 is L2. The green term in line 12 is decoupled weight decay.
>
> **What it means:**
>
> This is the whole idea in one picture: the same term, six lines later. One difference to our formula: in [the paper](https://arxiv.org/abs/1711.05101) the decay is not multiplied by the learning rate $$\alpha$$, only by the schedule $$\eta_t$$. PyTorch multiplies by the learning rate. So a $$\lambda$$ from the paper cannot be copied into PyTorch.

> [!PAPER] The same paper · §2 · page 3
> [![The passage that says that weights with large gradients are regularized less by L2 in adaptive methods](/img/writings/optimizers/o2-adamw-claim.png)](/img/writings/optimizers/o2-adamw-claim.png)
>
> **What it says:** with L2, weights with large typical slopes are "regularized by a smaller relative amount than other weights". Decoupled decay "regularizes all weights with the same rate".
>
> **What it means:**
>
> This is our loud and quiet pair. The authors report up to 15% fewer test errors, relative to Adam with L2, on image tasks.

## A test with little data

Decay matters most when there is too little data. So we gave our digit network only 1,000 pictures, and trained it for 1,000 steps. That is enough to see each one many times. Then we tested it on 10,000 new ones. We tried 4 learning rates with several strengths of decay. We ran each pair 3 times.

{{FIG:o2_grid|Wrong answers on new digits, in percent. Brighter green means fewer mistakes. Each row is a learning rate and each column a strength of decay. The frame marks the best cell of each table. The decay numbers mean different things in the two rules, so compare the patterns and not the columns.}}

| Rule | Best result | At rate and decay | No decay, best rate |
|---|---|---|---|
| Adam with L2 | 11.5% wrong | 0.003 and 0.001 | 11.8% |
| AdamW | 11.7% wrong | 0.01 and 0.03 | 11.8% |

This is not the clear win that you may expect. Both rules are equally good at their best, and a good decay brings almost nothing here. A better learning rate brings about one point.

What the table does show is that too much decay does harm, and most of all L2 inside Adam. Go along the row for the rate 0.003 in the left table: 11.5% becomes 13.6%, and then 29.2%. At 0.1 every row is far worse. AdamW loses too with a very large decay, but only up to 16.3%. One cell, 18.1%, breaks the pattern: its neighbours are at 11.8%. So runs at the rate 0.01 are probably unstable.

[![Terminal: one step without a slope, the loud and the quiet weight, three steps by hand, and the two tables](/img/writings/optimizers/o2_adamw-run.png)](/img/writings/optimizers/o2_adamw-run.png)

> [!WARNING] What this test does not show
> This network is tiny and the run is short. We picked the best cells on the same 10,000 pictures, so they are a bit too good, and small gaps mean nothing. Decay acts slowly: with a rate of 0.001 and a decay of 0.1, only about 10% of a weight goes away in 1,000 steps. The gains in the paper come from image networks that trained for many epochs. Our run neither confirms nor denies them.

## In Python

```python
import math
def adamw_step(w, g, m, v, t, lr=0.001, b1=0.9, b2=0.999, eps=1e-8, decay=0.01):
    m = b1 * m + (1 - b1) * g                 # the true slope only, no decay here
    v = b2 * v + (1 - b2) * g * g
    step = (m / (1 - b1**t)) / (math.sqrt(v / (1 - b2**t)) + eps)
    w = w - lr * decay * w - lr * step        # the pull is outside
    return w, m, v
w, m, v = 1.0, 0.0, 0.0
for t in (1, 2, 3):
    w, m, v = adamw_step(w, 10.0, m, v, t, lr=0.01, decay=0.1)
print(round(w, 6))    # 0.967033
```

In practice, some weights get no decay. Bias terms and the scales of normalization layers are often left out. They are few, and a pull to zero can disturb them.

```python
import torch
net = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.LayerNorm(16), torch.nn.Linear(16, 1))
pull = [p for p in net.parameters() if p.dim() >= 2]     # matrices
free = [p for p in net.parameters() if p.dim() < 2]      # biases and scales
opt = torch.optim.AdamW([{'params': pull, 'weight_decay': 0.1},
                         {'params': free, 'weight_decay': 0.0}], lr=3e-4, betas=(0.9, 0.95))
```

A common mistake: `torch.optim.Adam(..., weight_decay=0.1)` still means L2 inside the slope. If you want decay, write `AdamW`.

How do you find good settings on a small budget? [Racing AdamW on a laptop](racing-adamw-on-a-laptop.md) does exactly that, run by run. [The Transformer paper, part 5](/papers/transformer/part-5-training) shows Adam with its first learning-rate plan.

## AdamW on one card

| | AdamW |
|---|---|
| Stores per weight | 2 numbers, as Adam |
| Extra cost | one more multiplication |
| Settings | $$\lambda = 0.01$$ to 0.1; $$\eta$$ about 0.0003 for a small transformer, less for a large one; $$\beta_2 = 0.95$$ or 0.999 |
| Good at | transformers; $$\eta$$ and $$\lambda$$ are easier to tune one after the other |
| Weak at | memory; each weight is treated alone, so the shape of a matrix is ignored |
| Used by | [LLaMA](https://arxiv.org/abs/2302.13971), [Llama 3](https://arxiv.org/abs/2407.21783) and [DeepSeek-V3](https://arxiv.org/abs/2412.19437) |

> [!TAKEAWAYS]
> - Weight decay takes the same small share from every weight at every step.
> - For plain SGD it is equal to L2. For Adam it is not: the division makes the pull weak for loud weights and strong for quiet ones.
> - AdamW moves the pull out of the slope, and applies it directly to the weight.
> - In PyTorch the share is the learning rate times `weight_decay`.

## Check yourself

<details><summary>The rate is 0.01 and the decay is 0.1. Which share of a weight disappears at each step?</summary>

The share is $$0.01 \times 0.1 = 0.001$$, one part in a thousand.

</details>

<details><summary>You lower the learning rate during training. What happens to the decay in PyTorch?</summary>

It gets weaker too, because the pull is the rate times the decay times the weight.

</details>

<details><summary>Why does L2 inside Adam pull quiet weights so hard?</summary>

Adam divides by the typical slope of the weight. For a quiet weight this is a small number, so the pull becomes large.

</details>

**The next problem.** Adam has other weak places. Some people proved that it can walk the wrong way. Others found that its first steps are wild. Do you need the repairs, with names such as AMSGrad, RAdam and Adan? Go on to [The Repairs of Adam](optimizer-adam-repairs.md).

<!--PAGE
slug: optimizer-adam-repairs
title: "The Repairs of Adam: AMSGrad, AdaMax, NAdam, RAdam, AdaBelief, Adan"
description: "Six optimizers that change one thing in Adam. For each: what broke, the one changed line, and a small number that shows it. Then an honest race."
-->

Your bicycle works well, but the chain jumps now and then. One friend sells you a new chain. Another changes the wheels, and a third one the brakes. Each can show you the exact road where the old bicycle failed. Do you need all of it? That depends on your road.

This is the story of [Adam](optimizer-adam.md) after 2015. Many people found a place where it fails, and each changed one part. This page shows six of these changes. Each section has the same form: what broke, the changed line, one number.

{{SK:o2_tree|Adam in the middle and six repairs around it. Each one changes one part: the memory of the size, the memory of the direction, or the start.}}

| Name | The question it asks | Numbers per weight | In PyTorch |
|---|---|---|---|
| Adam | | 2 | `Adam` |
| AMSGrad | What if an important large slope is forgotten? | 3 | `Adam(amsgrad=True)` |
| AdaMax | Is the largest recent slope enough? | 2 | `Adamax` |
| NAdam | Can we turn sooner? | 2 | `NAdam` |
| RAdam | Can we trust the first few slopes? | 2 | `RAdam` |
| AdaBelief | How surprising was this slope? | 2 | no |
| Adan | Can the change of the slope help us look ahead? | 4 | no |

You need not remember the names. AMSGrad and RAdam teach the most, so read those two with care.

The rule once more, so that we can point at its parts. The slope is $$g$$, and the rest is from the last pages:

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1)\, g_t
$$

$$
v_t = \beta_2 v_{t-1} + (1-\beta_2)\, g_t^2
$$

$$
w_{t+1} = w_t - \eta\, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
$$

## AMSGrad: do not forget a large slope

**What broke.** Adam's memory $$v$$ forgets.

What if the important slope is rare? Take one weight $$x$$ between −1 and 1. Its slopes come in rounds of three: $$4, -1, -1$$. Together they are $$+2$$, so the weight should go down, to $$x = -1$$.

Adam goes the wrong way. Turn the momentum off ($$\beta_1 = 0$$), leave out the bias correction, and take a short memory, $$\beta_2 = 1/17$$.

When the 4 comes, it enters $$v$$ at once, and the step is divided by about 4. When the two −1 come, $$v$$ has already forgotten the 4. They are divided by about 1. The three moves, in units of $$\eta$$, are:

$$
-1.029 + 0.739 + 0.976 \approx +0.687
$$

So each round moves the weight up by 0.687 steps. We start at $$x = 0$$ with $$\eta = 0.01$$.

If a step would leave the range from −1 to 1, we stop at its edge. Adam ends at $$+1$$, the worst possible place.

**The change.** Keep the largest $$v$$ that you have ever seen, and divide by that:

$$
v_t^{\max} = \max(v_{t-1}^{\max},\, v_t)
$$

| Steps | 3 | 30 | 300 | 3,000 |
|---|---|---|---|---|
| $$x$$ with Adam | 0.007 | 0.069 | 0.687 | **1.000** |
| $$x$$ with AMSGrad | −0.005 | −0.051 | −0.514 | **−0.995** |

{{FIG:o2_ams|The same slopes for both rules. Adam walks to +1, where the loss is highest. AMSGrad walks to −1, where it is lowest.}}

> [!PAPER] Reddi, Kale and Kumar (2018), On the Convergence of Adam and Beyond · §3 · page 4
> [![The example with the slopes C, minus 1 and minus 1, on which Adam goes to the wrong end](/img/writings/optimizers/o2-amsgrad.png)](/img/writings/optimizers/o2-amsgrad.png)
>
> **What it says:** two of three steps see the slope −1, "which moves the algorithm in the wrong direction", and the large slope cannot make up for it.
>
> **What it means:**
>
> The large slope is $$C$$, and our example uses $$C = 4$$. [The paper](https://arxiv.org/abs/1904.09237) also shows an error in the original proof that Adam always arrives. Our example has a very short memory, so that you can see the failure fast. The paper proves that other examples exist for the usual betas too. That it can happen does not say how often it does.

In PyTorch it is a switch: `torch.optim.Adam(..., amsgrad=True)`. It stores a third number for each weight.

## AdaMax: the largest slope in place of the average

**What could be simpler.** This one comes from the Adam paper itself. The average of squares needs a square, a root and a correction of the start. What about the largest recent slope?

$$
u_t = \max(\beta_2\, u_{t-1},\, |g_t|)
$$

$$
w_{t+1} = w_t - \frac{\eta}{1 - \beta_1^t}\,\frac{m_t}{u_t}
$$

$$u_t$$ is the largest size so far, and it fades slowly. $$u$$ starts at 0, and programs add a tiny $$\epsilon$$ so that they never divide by 0. It needs no correction: after the first step it is already $$|g_1|$$, and not a small part of it.

**One number.** For the slopes 1, 1, 10, 1, 1, $$u$$ is 1, 1, 10, 9.99, 9.98. The root of Adam's $$\hat v$$ is 1, 1, 5.83, 5.08, 4.56. So AdaMax reacts fully to one large slope, and it forgets it slowly. That is safe and sometimes too careful. The paper suggests $$\eta = 0.002$$.

{{SK:o2_max|One loud slope among quiet ones. Adam's value rises to 5.83 and sinks soon. The maximum jumps to the top and comes down very slowly.}}

## NAdam: look ahead, inside Adam

**What could be better.** Adam's direction is plain momentum. [Nesterov](optimizer-nesterov.md) showed that a look ahead brakes earlier. Timothy Dozat put it into Adam.

**The change.** In the step, do not use the old average. Use a mix that already contains the next step of the momentum:

$$
\hat m_t \;\to\; \frac{\beta_1\, m_t}{1 - \beta_1^{t+1}} + \frac{(1 - \beta_1)\, g_t}{1 - \beta_1^t}
$$

The new slope counts more: once inside $$m_t$$ and once alone. Say that the slope was 1 for a long time and is now −1. Adam's average goes from 1 to $$0.9 - 0.1 = 0.8$$. NAdam uses $$0.9 \times 0.8 - 0.1 = 0.62$$. It turns earlier.

This is the same form that PyTorch uses for Nesterov. `torch.optim.NAdam` also uses a smaller share of momentum at the start, which grows slowly, as in [Dozat's report](https://cs229.stanford.edu/proj2015/054_report.pdf).

## RAdam: do not trust a memory of three steps

**What broke.** At the start, $$v$$ is an average of very few squares. One divided by its root can be almost anything. We drew random slopes with a spread of 1, many times. The right value of $$1/\sqrt{\hat v}$$ is 1. This is what you get, in 90 of 100 cases:

| Slopes seen | 1 | 2 | 5 | 10 | 100 | 1,000 |
|---|---|---|---|---|---|---|
| from | 0.51 | 0.57 | 0.67 | 0.74 | 0.90 | 0.96 |
| to | 15.04 | 4.33 | 2.11 | 1.59 | 1.13 | 1.04 |

So after one slope the factor can be 0.5 or 15, and sometimes it is even larger. The very first step is still safe, because $$\hat m$$ is the same single slope and the two cancel. But in the next steps $$v$$ is a poor guide. The authors say that this is why Adam goes wrong early. That is their explanation, and not a proof.

People knew a cure that nobody could explain well: start with a tiny learning rate and raise it. That is the **warm-up**.

**The change.** RAdam, for "rectified Adam", calculates how unsure $$v$$ is, and makes the step shorter to match. In the first 5 steps it does not use $$v$$ at all, and takes a momentum step. Then it multiplies Adam's step by a factor $$r_t$$:

| Step | 1 to 5 | 6 | 10 | 100 | 1,000 | 10,000 |
|---|---|---|---|---|---|---|
| $$r_t$$ for $$\beta_2 = 0.999$$ | no $$v$$ | 0.026 | 0.049 | 0.215 | 0.645 | 1.000 |

<details><summary>Where the factor comes from</summary>

The number of slopes that the average really holds is called $$\rho_t$$. It starts at 1 and ends at $$\rho_\infty = 2/(1 - \beta_2) - 1 = 1999$$:

$$
\rho_t = \rho_\infty - \frac{2\, t\, \beta_2^t}{1 - \beta_2^t}, \qquad r_t = \sqrt{\frac{(\rho_t - 4)(\rho_t - 2)\,\rho_\infty}{(\rho_\infty - 4)(\rho_\infty - 2)\,\rho_t}}
$$

[The paper](https://arxiv.org/abs/1908.03265) treats the slopes as random numbers with the mean 0 and estimates the variance of $$1/\sqrt{\hat v}$$. Their approximation works only for more than 4 slopes, so the formula starts after that. The authors use the limit 4, and PyTorch uses 5. The factor $$r_t$$ is chosen so that $$r_t/\sqrt{\hat v}$$ has the same variance at every step.

</details>

So RAdam is a warm-up that is built in.

{{FIG:o2_rect|The factor of RAdam over the first 10,000 steps, for the usual beta of 0.999. It starts at step 6. Before that, RAdam takes a momentum step, and its length depends on the slope.}}

## AdaBelief: divide by the surprise

**What broke.** Adam divides by the size of the slope. Take a weight whose slope is 1 at every step. Nothing is uncertain here, and Adam gives it a step of $$\eta$$. Could it not go faster?

Now take a slope that jumps between +1 and −1. Adam's memory $$v$$ is the same for both.

**The change.** Do not average the squares of the slopes. Average the squares of the **surprise**, the distance between the slope and what $$m$$ expected:

$$
s_t = \beta_2\, s_{t-1} + (1 - \beta_2)\,(g_t - m_t)^2 + \epsilon
$$

Then use $$s$$ where Adam uses $$v$$. If the slopes come as expected, the surprise is small, and the step is long.

| Noise around a mean slope of 1 | 0.1 | 1 | 3 |
|---|---|---|---|
| Adam, progress per step / $$\eta$$ | 1.00 | 0.71 | 0.32 |
| AdaBelief, progress per step / $$\eta$$ | 10.79 | 1.08 | 0.36 |

With little noise the steps are more than 10 times longer. That is the strength and the danger: $$\eta$$ is no longer the usual scale of a step. [The paper](https://arxiv.org/abs/2010.07468) reports fast training and good results on new data. The method is not in PyTorch.

## Adan: Nesterov with a third memory

**What broke.** Real Nesterov needs the slope at a look-ahead point. So the program must move all weights there and back, or use a trick.

**The change.** Use the **change** of the slope, $$g_t - g_{t-1}$$, to guess the slope ahead. Adan keeps three averages: $$m$$ for the slopes, $$d$$ for the changes, and $$n$$ for the squares of the corrected slope.

$$
m_t = (1 - \beta_1)\, m_{t-1} + \beta_1\, g_t
$$

$$
d_t = (1 - \beta_2)\, d_{t-1} + \beta_2\,(g_t - g_{t-1})
$$

$$
n_t = (1 - \beta_3)\, n_{t-1} + \beta_3\,\big(g_t + (1 - \beta_2)(g_t - g_{t-1})\big)^2
$$

$$
w_{t+1} = \frac{1}{1 + \eta\lambda}\Big(w_t - \frac{\eta}{\sqrt{n_t} + \epsilon}\,\big(m_t + (1 - \beta_2)\, d_t\big)\Big)
$$

Careful: in [this paper](https://arxiv.org/abs/2208.06677) each $$\beta$$ is the part of the **new** value. So its $$\beta_1 = 0.02$$ is 0.98 in Adam's way of writing. The averages start at $$m = g$$, $$d = 0$$ and $$n = g^2$$ with the first slope, so no correction is needed. Adan stores the last slope too, which makes 4 numbers for each weight. The authors report the same quality as other optimizers with half the training on several vision and language models. We did not test that.

## All of them in one race

We gave all seven the same small job: one pass over the digits, in batches of 64. Each rule got the same five learning rates and 3 runs for each. This is the rate with the lowest loss on the training pictures:

| Rule | Best rate | Loss | Wrong on new digits |
|---|---|---|---|
| NAdam | 0.003 | 0.123 | 4.31% |
| AdaBelief | 0.003 | 0.124 | 4.35% |
| Adam | 0.003 | 0.131 | 4.67% |
| AMSGrad | 0.003 | 0.132 | 4.70% |
| AdaMax | 0.01 | 0.135 | 4.60% |
| RAdam | 0.01 | 0.158 | 5.56% |
| Adan | 0.01 | 0.168 | 5.66% |

Look at the gaps. From the best rule to the worst there is about 1.4%. Now look at Adam alone. With the rate 0.0003 it gets 8.3% wrong, and with 0.03 it gets 7.6%. **The learning rate matters more than the choice among these seven.**

[![Terminal: the numbers of every repair on this page, and the race of seven rules on the digits](/img/writings/optimizers/o2_repairs-run.png)](/img/writings/optimizers/o2_repairs-run.png)

> [!WARNING] What this test does not show
> It is one small network and one short pass. RAdam spends a large part of this pass in its careful start, and a long training would hide that. Adan was made for long memories and large jobs. Three runs are few, so do not read a ranking from gaps of 0.3%.

> [!PAPER] Schmidt, Schneider and Hennig (2021), Descending through a Crowded Valley · page 1
> [![The abstract: Adam remains a strong contender, with newer methods failing to significantly and consistently outperform it](/img/writings/optimizers/o2-valley15.png)](/img/writings/optimizers/o2-valley15.png)
>
> **What it says:** Adam "remains a strong contender, with newer methods failing to significantly and consistently outperform it".
>
> **What it means:**
>
> [The authors](https://arxiv.org/abs/2007.01547) tested 15 optimizers on 8 problems with more than 50,000 runs. No single one won everywhere. To try several optimizers with their default settings worked about as well as to tune a single one. AMSGrad, NAdam, RAdam and AdaBelief were in the test. Adan came later.

## In Python

Most repairs are one changed line. This function is Adam, AMSGrad and AdaBelief in one:

```python
import math
def step(w, g, s, lr=0.001, b1=0.9, b2=0.999, eps=1e-8, kind='adam'):
    s['t'] += 1
    s['m'] = b1 * s['m'] + (1 - b1) * g
    seen = g - s['m'] if kind == 'adabelief' else g          # the surprise, or the slope
    s['v'] = b2 * s['v'] + (1 - b2) * seen**2 + (eps if kind == 'adabelief' else 0)
    s['top'] = max(s['top'], s['v'])
    v = s['top'] if kind == 'amsgrad' else s['v']            # the largest, or the latest
    m_hat, v_hat = s['m'] / (1 - b1**s['t']), v / (1 - b2**s['t'])
    return w - lr * m_hat / (math.sqrt(v_hat) + eps)
for kind in ('adam', 'amsgrad', 'adabelief'):
    w, s = 10.0, {'t': 0, 'm': 0.0, 'v': 0.0, 'top': 0.0}
    for _ in range(3):
        w = step(w, w, s, lr=0.5, kind=kind)
    print(kind, round(w, 3))
# adam 8.503
# amsgrad 8.503
# adabelief 8.253
```

```python
import torch
w = torch.tensor([10.0, 1.0], requires_grad=True)
opt = torch.optim.RAdam([w], lr=0.001)
# the others: torch.optim.NAdam([w]), torch.optim.Adamax([w]), torch.optim.Adam([w], amsgrad=True)
```

> [!TIP] Try it yourself
> In the AMSGrad example, change the slopes to $$2, -1, -1$$. Their sum is now 0. Where should the weight go, and where does Adam take it?

<details><summary>The answer</summary>

Nowhere: with a sum of 0, every place is equally good. Adam still walks up. After 300 steps it is at 0.90, and then it stops at +1.

</details>

## When do you need one of them?

- Your training blows up in the first steps, and you have no warm-up: add a warm-up, or try RAdam.
- Rare and very large slopes decide your task: try AMSGrad.
- You want to test if a look ahead helps: NAdam is an easy swap. Tune the rate again.
- In all other cases: use [AdamW](optimizer-adamw.md), and spend the time on the learning rate.

## The path so far

| The problem | The idea | Optimizer |
|---|---|---|
| some slopes are rare | a rate for each weight | AdaGrad |
| old slopes decide for ever | let them fade | RMSProp |
| recent slopes disagree | remember the direction too | Adam |
| the averages start at 0 | bias correction | Adam |
| the pull toward zero gets divided | shrink the weight directly | AdamW |
| one special weakness | change that one part | the repairs |

## The repairs on one card

| | The six repairs |
|---|---|
| Stores per weight | 2 numbers; 3 for AMSGrad; 4 for Adan |
| Extra cost | a few operations more than Adam |
| Settings | as Adam, with $$\eta = 0.002$$ for AdaMax and NAdam in PyTorch; search $$\eta$$ again for each |
| Good at | the one failure that each was made for |
| Weak at | a clear gain over a well-tuned Adam is rare |
| Used by | we know of no source that names one for a large language model that is widely used |

> [!TAKEAWAYS]
> - Each repair changes one part: the size memory (AMSGrad, AdaMax, AdaBelief), the direction (NAdam, Adan) or the start (RAdam).
> - Adam can walk the wrong way when large slopes are rare and its memory is short. AMSGrad never forgets the largest one.
> - RAdam is a warm-up that is built in. It waits until the average of squares can be trusted.
> - In large fair tests, no repair beats a well-tuned Adam everywhere.

## Check yourself

<details><summary>Why does AMSGrad divide by the largest v and not by the newest?</summary>

So that the rare large slope still counts when the small ones come. All slopes of a round are then divided by nearly the same number, and their sum decides the direction.

</details>

<details><summary>A slope is exactly 2 at every step. What does AdaBelief do after some time?</summary>

The surprise goes toward 0, so it divides by a very small number. The steps become much longer than $$\eta$$.

</details>

<details><summary>You already use a warm-up of 1,000 steps. Will RAdam help you much?</summary>

Probably not. Both make the first steps short, for the same reason.

</details>

**The next problem.** All rules so far worry about single weights. When thousands of computers share one huge batch, another thing breaks: whole layers need steps of different sizes. Go on to [LARS and LAMB](optimizer-lars-and-lamb.md).
