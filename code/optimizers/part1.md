---
title: "What an Optimizer Does: One Step Downhill"
description: "How a model learns from its own mistakes: the loss, the slope, the step, and the learning rate. Three steps by hand, then the same rule on a real network."
date: 2027-01-02
tags: [optimizers, gradient-descent, learning-rate, training]
series: "Optimizers from the Ground Up"
series_part: 1
motif: waves
accent: "#7c9cff"
---

You stand on a hill in thick fog. You want to reach the lowest point, but you cannot see it. You can only feel the ground under your feet. What do you do?

You feel which way the ground goes down. You take one step that way. Then you feel again. Every optimizer in this section grows out of this one idea, and large AI models learn with it.

{{SK:o1_fog|In the fog you feel only the slope under your feet. Step downhill, then feel again. You never need to see the whole hill.}}

> [!TIP] This section in one minute
> A model has many numbers inside, and training changes them a little at a time. The **optimizer** is the rule that decides each change. This page gives the simplest rule. Each later page starts from one failure of the rule before it, and then repairs it. The path goes from plain steps to momentum, and then to Adam and its relatives.
>
> Newer models also use Muon. It has [its own page](/papers/deepseek-v4/part-7-the-muon-optimizer), and it runs against AdamW [on a laptop](racing-adamw-on-a-laptop.md).

## A model with one number

We start with the smallest model we can think of. It must learn the price of a kilo of apples. The true price is 3 coins, but the model does not know that.

The model has one number inside, called $$w$$. Its guess for the price is simply $$w$$. At the start $$w = 0$$, so it says that apples are free.

In a real model nobody can read the right weights from a price tag. There the weights are many, and they work together to make a guess. We use one weight that **is** the guess, so that you can follow every change.

> [!DEFINITION] Weight
> A number inside a model that training can change. Our model has one. A large language model has billions. The letter is $$w$$.

How wrong is a guess? Take the guess minus the truth. This is the **error**. Multiply it by itself, and we call the result the **loss**:

$$
L(w) = (w - 3)^2
$$

The little 2 means "times itself". If the model says 1, the error is $$1 - 3 = -2$$. The loss is $$(-2) \times (-2) = 4$$.

| The guess $$w$$ | Error $$w - 3$$ | Loss |
|---|---|---|
| 0 | −3 | 9 |
| 1 | −2 | 4 |
| 2 | −1 | 1 |
| 3 | 0 | **0** |
| 4 | 1 | 1 |

Two things happen when we multiply an error by itself. A guess that is too low and one that is too high both get a positive loss. And a large mistake counts much more than a small one.

Draw these points on paper, and you get a valley with its floor at $$w = 3$$. Learning means: walk to the floor.

## The slope tells you which way to go

The model cannot see the floor. But it can ask a small question: if I make $$w$$ a tiny bit larger, does the loss go up or down?

Try it at $$w = 1$$, where the loss is 4. Move to $$w = 1.01$$. The loss becomes $$(1.01 - 3)^2 = 3.9601$$. It fell by 0.0399, and we moved by 0.01. So the change for each unit that we move is

$$
\frac{3.9601 - 4}{0.01} = -3.99
$$

This number is an estimate of the **slope**. It is the average over the small piece from 1 to 1.01. At the point 1 itself, the slope is −4, as we will see in a moment. The minus sign says that the ground goes down when $$w$$ grows. So we should make $$w$$ larger.

### A rule for the slope

It would be slow to try a nudge each time. We can find a rule once, and only multiplication is needed. Call the nudge $$h$$. Write $$d$$ for the error $$w - 3$$. After the nudge the error is $$d + h$$.

1. The new loss is $$(d + h)(d + h) = d^2 + 2dh + h^2$$.
2. Take away the old loss $$d^2$$. What is left is $$2dh + h^2$$.
3. Divide by the nudge $$h$$. What is left is $$2d + h$$.
4. Make the nudge as small as you like. The $$h$$ disappears, and the slope is $$2d$$.

$$
g = 2\,(w - 3)
$$

We write $$g$$ for the slope. At $$w = 1$$ it is $$2 \times (1 - 3) = -4$$. Our nudge gave −3.99, and the small difference is exactly the $$h$$ of step 3.

> [!DEFINITION] Gradient
> The slope of the loss for each weight of a model. With one weight it is one number. With a billion weights it is a list of a billion slopes. A computer finds them all in one backward walk through the model, called backpropagation.

## The step

Now we know the direction. How far should we go? The simplest answer is: far where the ground is steep, and a short way where it is almost flat. So we multiply the slope by a small fixed number, for example 0.1. We go against the slope, because the slope points uphill.

At $$w = 0$$ the slope is −6. The new weight is

$$
0 - 0.1 \times (-6) = 0.6
$$

The slope is negative, and we subtract it. So the weight grows, toward 3. That is the right way. Here is the same step with letters:

$$
w_{t+1} = w_t - \eta \, g_t
$$

Read it from left to right. The next weight $$w_{t+1}$$ is the weight now, $$w_t$$, minus the **learning rate** $$\eta$$ times the slope $$g_t$$. The small $$t$$ counts the steps. The sign $$\eta$$ is a Greek letter, and you say "eta".

This rule is called **gradient descent**. Descent means going down.

### Three steps by hand

Start at $$w = 0$$ with a learning rate of 0.1.

| Step | Weight now | Slope $$2(w-3)$$ | Move $$-0.1 \times$$ slope | New weight | New loss |
|---|---|---|---|---|---|
| 1 | 0 | −6 | +0.6 | 0.6 | 5.76 |
| 2 | 0.6 | −4.8 | +0.48 | 1.08 | 3.6864 |
| 3 | 1.08 | −3.84 | +0.384 | 1.464 | 2.3593 |

The loss falls at each step. Look at the moves too: 0.6, then 0.48, then 0.384. They get shorter by themselves, because the ground gets flatter near the floor. Nobody had to tell the model to slow down.

### Why going against the slope works

Is it certain that the loss goes down? Look at a small move. A slope of −6 says that the loss changes by about −6 times the move. We move by $$-\eta g$$. So the change of the loss is about

$$
g \times (-\eta g) = -\eta\, g^2
$$

A number times itself is never negative, and $$\eta$$ is positive. So the change is negative: the loss goes down, unless the slope is 0. In our valley that happens only on the floor. This holds when the step is small. If the step is large, the ground bends before you land, and the promise is gone. That is the next problem.

## The learning rate: too small, right, too large

Everything hangs on one number, $$\eta$$. Here are the same valley and the same start, with five learning rates:

| Learning rate | $$w$$ after step 1 | step 2 | step 3 | step 10 | What you see |
|---|---|---|---|---|---|
| 0.01 | 0.06 | 0.12 | 0.18 | 0.55 | it creeps |
| 0.1 | 0.60 | 1.08 | 1.46 | 2.68 | steady |
| 0.5 | 3.00 | 3.00 | 3.00 | 3.00 | there in one step |
| 0.9 | 5.40 | 1.08 | 4.54 | 2.68 | it jumps from side to side |
| 1.1 | 6.60 | −1.32 | 8.18 | −15.58 | it flies away |

{{SK:o1_rates|Too small: you arrive late. Right: you arrive soon. Large: you jump across, but each jump is shorter. Too large: each jump is longer than the last.}}

Look at the rates 0.1 and 0.9. Both reach 2.68 after ten steps, although one walks and the other jumps. Why?

Look at the error $$d = w - 3$$ and put the slope $$2d$$ into the rule:

$$
d_{t+1} = d_t - \eta \cdot 2 d_t = (1 - 2\eta)\, d_t
$$

Each step multiplies the error by the same number, $$1 - 2\eta$$. With $$\eta = 0.1$$ that is 0.8, so 20% of the error goes away. With $$\eta = 0.9$$ it is −0.8. The minus sign means that you land on the other side. With $$\eta = 1.1$$ it is −1.2, and the error **grows** by 20% each time.

So the rule is safe only while $$1 - 2\eta$$ lies between −1 and 1. Here that means a learning rate below 1.

## Two weights: a narrow valley

Real models have more than one weight, and the ground is not equally steep in every direction. We need only two weights to see what goes wrong. Call them $$x$$ and $$y$$:

$$
L(x, y) = \frac{x^2 + 20\,y^2}{2}
$$

The lowest point is $$(0, 0)$$. This is a long, narrow valley. Along $$x$$ it is almost flat. Along $$y$$ the walls are steep: the 20 makes them so. We start at $$(10, 1)$$, where the loss is $$(100 + 20)/2 = 60$$.

The slopes come from the same rule as before. The slope of $$x^2/2$$ is $$x$$, and the slope of $$20y^2/2$$ is $$20y$$. So at the start the gradient is $$(10, 20)$$. The weight $$x$$ has ten times farther to go, but its slope is only half as large.

> [!DEFINITION] Curvature
> How fast the slope changes when you move. Here it is 1 for $$x$$ and 20 for $$y$$. A large curvature means steep walls that close in quickly.

Now put each slope into the step rule:

$$
x_{t+1} = (1 - \eta)\, x_t, \qquad y_{t+1} = (1 - 20\eta)\, y_t
$$

Both weights must use the same $$\eta$$, and they want different ones. For $$y$$, the factor $$1 - 20\eta$$ must stay above −1. That means $$\eta < 2/20 = 0.1$$. For every valley of this bowl shape:

$$
\eta < \frac{2}{\text{largest curvature}}
$$

So the steepest direction sets the limit for everybody. A real network is not one clean bowl, and its curvature changes while it learns. Its steepest direction can also lie across many weights. There the formula is a guide, and not an exact limit. With $$\eta = 0.09$$, just below the limit, $$x$$ keeps 91% of its distance at each step. It is slow, and it is not allowed to hurry.

{{FIG:o1_valley|The valley from above, with 20 steps for each learning rate. At 0.09 the path jumps across the valley while it creeps along it. At 0.03 it does not jump, but it is even slower along the floor. Both axes are weights. Each dotted oval joins points with the same loss, like a height line on a hiking map.}}

| Learning rate | Steps until the loss stays below 0.01 |
|---|---|
| 0.05 | 84 |
| 0.09 | 46 |
| 0.0952 | **44** |
| 0.11 | never: it flies away |

No fixed learning rate does better than 44 steps here. The best one makes both factors equally large: $$1 - \eta = 20\eta - 1$$ gives $$\eta = 2/21 \approx 0.0952$$. Remember this valley and this number. Every optimizer on the next pages has to cross it.

{{SCENE:opt_o1_rate|The same valley as a landscape, with one ball and real steps. Choose a learning rate. At 0.05 the ball drops to the floor and then creeps. At 0.09 it jumps from wall to wall. At 0.105 each jump to the side is longer than the last.}}

## In Python

The whole optimizer is one line. This is the narrow valley with a learning rate of 0.09:

```python
x, y = 10.0, 1.0
for step in range(3):
    gx, gy = x, 20 * y          # the two slopes
    x, y = x - 0.09 * gx, y - 0.09 * gy
    print(round(x, 4), round(y, 4))
# 9.1 -0.8
# 8.281 0.64
# 7.5357 -0.512
```

In PyTorch you write only the loss. `backward()` finds the slopes, and `step()` moves the weights:

```python
import torch
w = torch.tensor([10.0, 1.0], requires_grad=True)
opt = torch.optim.SGD([w], lr=0.09)
for step in range(3):
    loss = (w[0]**2 + 20 * w[1]**2) / 2
    opt.zero_grad()     # forget the old slopes
    loss.backward()     # find the new slopes
    opt.step()          # w = w - lr * slope
```

It gives the same three points. The name `SGD` has an extra S, which [the next page](optimizer-sgd-and-mini-batches.md) explains. Forgetting `zero_grad()` is a common mistake: PyTorch then adds the new slopes to the old ones.

## The same rule on a real network

Does one line really teach anything? We took a small network with 55,050 weights: three layers, with 64 units in each of the two hidden ones. It sees a picture of a handwritten digit and must say which digit it is. The 60,000 training pictures are the well-known MNIST set.

The network does not look at all pictures before each step. It takes the average slope of 64 pictures, makes a step, and goes on to the next 64. The next page is about this trick. After 938 steps it has read all pictures about once. Then we test it on 10,000 pictures that it has never seen. A blind guess is wrong about 90% of the time.

The loss is a new one, because the answer is a class and not a price. The network gives each digit a chance, and the loss is minus the logarithm of the chance of the right digit. This is called cross-entropy. If all ten digits get the chance 0.1, the loss is $$-\ln 0.1 = 2.303$$.

{{FIG:o1_digits|One pass over the digits with eight learning rates. Too small and it has hardly started. Too large and it learns nothing. Mean of 3 runs each.}}

[![Terminal: one weight with six learning rates, two weights, the check against PyTorch, and the digits with eight learning rates](/img/writings/optimizers/o1_step-run.png)](/img/writings/optimizers/o1_step-run.png)

With a learning rate of 0.3 the network is wrong on only 4.9% of the new digits. With 0.0001 it is still at the level of a blind guess, and with 3.0 it is too. Nothing else changed between these runs.

> [!WARNING] What this test does not show
> The best rate here is 0.3 for this network, this data and one pass. It is not a good rate for other models. What carries over is the shape of the curve: bad on both sides, good in the middle.

> [!TIP] Try it yourself
> Change `0.09` in the first program to `0.05`. What happens to $$y$$ after one step, and why?

<details><summary>The answer</summary>

It becomes 0 at once. The factor for $$y$$ is $$1 - 20 \times 0.05 = 0$$. This is the perfect rate for the steep weight. The flat weight still keeps 95% of its distance at each step, so the walk takes 84 steps.

</details>

## Gradient descent on one card

Every page of this section ends with a card like this one. The rows are always the same, so you can compare.

| | Gradient descent |
|---|---|
| Stores per weight | nothing extra |
| Extra cost | none: one multiplication and one subtraction for each weight |
| Settings | the learning rate $$\eta$$. Try some value such as 0.1, then 3 times more and 3 times less. In our valley 0.1 is already too much |
| Good at | simple, exact, easy to understand; a fair thing to compare with |
| Weak at | narrow valleys: the steepest direction limits all the others |
| Used by | the base of this section: every later rule also moves against something that is built from the slopes |

> [!TAKEAWAYS]
> - The **loss** says how wrong the model is. The **gradient** says, for each weight, which way is uphill.
> - Gradient descent moves each weight against its slope: $$w_{t+1} = w_t - \eta g_t$$.
> - The learning rate decides everything. Too small creeps, too large flies away.
> - In a bowl, the safe limit is 2 divided by the largest curvature. So the steepest direction slows down all the others.

## Check yourself

<details><summary>The loss is (w − 5) times itself, and w is 2. What is the slope, and where does a step with rate 0.1 land?</summary>

The slope is $$2 \times (2 - 5) = -6$$. The step is $$2 + 0.6 = 2.6$$, which is closer to 5.

</details>

<details><summary>Why is there a minus sign in the rule?</summary>

The slope points uphill. We want to go down, so we move the other way.

</details>

<details><summary>Why is 0.1 fine for the apples and not for the narrow valley?</summary>

The apples have the curvature 2, so the limit is 1. The steep weight of the valley has the curvature 20, so the limit is 0.1. At exactly 0.1 it jumps between 1 and −1 for ever.

</details>

<details><summary>A valley has curvature 1 in one direction and 50 in another. What is the largest safe learning rate?</summary>

It must be below $$2/50 = 0.04$$. The flat direction could use a much larger one, but it has to share.

</details>

**The next problem.** The true slope of our network needs all 60,000 pictures for each single step. That is far too slow, so we already took a shortcut and used 64. How can 64 pictures know which way to go? Go on to [Small Batches, Noisy Slopes](optimizer-sgd-and-mini-batches.md).

<!--PAGE
slug: optimizer-sgd-and-mini-batches
title: "Small Batches, Noisy Slopes: SGD"
description: "Why a model learns from a few examples at a time, how wrong such a slope is, what the batch size buys, and why the weights never come to rest."
-->

A cook wants to know if a pot of soup needs salt. Does the cook drink the whole pot? No. One spoon is enough, if the soup is well stirred. The spoon can mislead a little, but it takes a second and not an hour.

Training a model works the same way. The [last page](optimizer-what-it-does.md) moved each weight against its slope. But the true slope is an average over **all** examples, and there can be billions. So we taste a spoon.

{{SK:o1_soup|All examples give the exact slope, but one step takes very long. A few random examples give a slope that is a bit wrong, and you can take many steps in the same time.}}

## Four shops, one price

Last time one shop sold apples for 3 coins. Now there are four shops, with prices 1, 2, 4 and 5. The model still has one weight $$w$$, one guess for all shops. The loss is the average of the four:

$$
L(w) = \frac{(w-1)^2 + (w-2)^2 + (w-4)^2 + (w-5)^2}{4}
$$

The best single guess is the average price, which is 3. Start again at $$w = 0$$. Each shop $$y$$ has its own slope, $$2(w - y)$$:

| Shop price | 1 | 2 | 4 | 5 | Average |
|---|---|---|---|---|---|
| Slope at $$w = 0$$ | −2 | −4 | −8 | −10 | **−6** |

The true slope is −6. To know it, we had to ask all four shops. What if we ask only one or two?

Take the shops with prices 1 and 5. Their slopes are −2 and −10, and the average is −6. This pair is exactly right. Take 1 and 2, and you get −3. That is too small.

There are six ways to choose two different shops. Their average slopes are −3, −5, −6, −6, −7 and −9. Each of them says "go up", which is right. Most are not exactly −6. But the average of these six numbers is −6 again.

That is the important fact. **A slope from a few random examples is usually a bit wrong, and it is right on average.** It must be a fair choice: every example has the same chance. (If you walk through a shuffled list, the later batches are not quite free, because they get what is left. In practice this does no harm.)

> [!DEFINITION] Mini-batch
> The few examples that the model looks at before one step. Their number is the **batch size**, $$B$$. Most people just say "batch". One walk through all examples is called an **epoch**.

## The rule

$$
g_t = \frac{1}{B} \sum_{i \in \text{batch}} \nabla L_i(w_t), \qquad w_{t+1} = w_t - \eta\, g_t
$$

In words: take the slope of each example in the batch, add them, and divide by how many there are. The sign $$\nabla L_i$$ means "the gradient for example number $$i$$". The sign $$\sum$$ means "add them all". The second part is the old step rule, with no change.

This is **stochastic gradient descent**, or **SGD**. "Stochastic" means that chance plays a part. Strictly, SGD once meant a batch of one. Today people use the name for any small batch.

### Three steps by hand

Ask one shop at a time. Chance gives us the shops with prices 4, 1 and 5. The learning rate is 0.1.

| Step | Shop | Weight now | Slope $$2(w - y)$$ | New weight |
|---|---|---|---|---|
| 1 | 4 | 0 | −8 | 0.8 |
| 2 | 1 | 0.8 | −0.4 | 0.84 |
| 3 | 5 | 0.84 | −8.32 | 1.672 |

Compare it with gradient descent, which asks all four shops before each step:

| Method | Steps | Shops asked | Weight at the end |
|---|---|---|---|
| all four shops | 3 | 12 | 1.464 |
| one shop for each step | 3 | 3 | 1.672 |

So this noisy walk got farther with a quarter of the questions. That was a lucky order. On average, three steps with one shop each also end at 1.464.

## How noisy is a slope?

One spoon of soup can mislead. Ten spoons, mixed, mislead less. How much less? We can work it out.

> [!DEFINITION] Spread
> The typical distance between one value and the average. Take each distance, multiply it by itself, average these, and take the square root. Before the square root, the number is called the **variance**. Mathematicians call the spread the **standard deviation**.

Our four slopes lie 4, 2, 2 and 4 away from −6. Their squares are 16, 4, 4 and 16, and the average is 10. So the variance is 10, and the spread is $$\sqrt{10} \approx 3.16$$.

Now write each price on a card. Draw a card, note it, and put it back. So the same shop can come many times, even in one batch, and a batch can be as large as you like. The draws are **independent**: one tells you nothing about the next. Take the average of $$B$$ such draws:

1. When we add independent numbers, their variances add. The sum of $$B$$ slopes has the variance $$B \times 10$$.
2. Then we divide the sum by $$B$$. Each distance shrinks $$B$$ times, so each squared distance shrinks $$B \times B$$ times.
3. What is left is $$(B \times 10)/(B \times B) = 10/B$$.

With $$s$$ for the spread of one example, this gives:

$$
\text{spread of a batch slope} = \frac{s}{\sqrt{B}}
$$

A batch of 16 has a spread of $$3.16/4 \approx 0.79$$. A batch of 100 has $$3.16/10 \approx 0.32$$. Look at the price, though. **To make the noise 2 times smaller, you need 4 times more examples.** For 10 times smaller, you need 100 times more. Large batches pay less and less.

If you do not put the cards back, things change a little. When you draw without repeats from a small set, the spread is smaller. With all four shops in one batch it is 0.

### The same law in a real network

We took our digit network with 55,050 weights after 200 steps of training. We measured the true slope with all 60,000 pictures. Then we compared it with slopes from random batches. Each of these slopes is a list of 55,050 numbers, so the error is a list too. Its length is the root of the sum of its squares. For each batch size we took many batches, averaged the squared lengths, and took the root.

{{SK:o1_arrows|The thick arrow is the true slope. Slopes from single examples point all over the place. Slopes from larger batches stay close to it. All of them are right on average.}}

{{FIG:o1_noise|The error of a batch slope, as a multiple of the true slope. Each time the batch grows 4 times, the error halves, close to the formula. Both axes grow by factors.}}

With 64 pictures, the error is 2.6 times as long as the true slope itself. That sounds hopeless, but the network learns well from such slopes. The error points in a new direction each time, so much of it cancels over many steps. The true slope changes only slowly, so it adds up.

> [!PAPER] McCandlish and others (2018), An Empirical Model of Large-Batch Training · §2.2 · page 5
> [![The passage that says that the variance of a batch gradient scales inversely with the batch size](/img/writings/optimizers/o1-noise.png)](/img/writings/optimizers/o1-noise.png)
>
> **What it says:** the average over random batches is the true gradient. "Its variance scales inversely with the batch size".
>
> **What it means:**
>
> This is our formula for many weights at once. [The paper](https://arxiv.org/abs/1812.06162) goes on to ask when a larger batch stops helping. Its answer is a number that compares the noise with the true slope. Below it, a larger batch saves steps. Far above it, you pay for examples and gain almost nothing.

## The walk does not come to rest

Noise has a second effect. Suppose that the model already has the perfect weight, $$w = 3$$. The true slope is 0, so it should stay. But the next shop has the price 5, and its slope is −4. So the weight moves away. The next shop pulls it back, or farther off.

{{FIG:o1_hover|One walk with a rate of 0.1 and one shop at each step. It comes near 3 quickly. Then it wanders around it and does not stop. The band shows the typical distance from our formula.}}

The weight keeps moving, but the size of its swings settles down. A smaller learning rate makes the swings smaller:

| Learning rate | Typical distance, formula | Measured over 4,000 walks |
|---|---|---|
| 0.3 | 1.035 | 1.035 |
| 0.1 | 0.527 | 0.527 |
| 0.01 | 0.159 | 0.158 |

<details><summary>Where the formula comes from</summary>

Write $$e = w - 3$$ for the error, and $$z = y - 3$$ for the surprise of one shop. The slope is $$2(w - y) = 2(e - z)$$. Put it into the step rule:

$$
e_{t+1} = (1 - 2\eta)\, e_t + 2\eta\, z_t
$$

The first part pulls the weight home. The second part kicks it away. Once the walk has settled, the variance $$V$$ of $$e$$ is the same before and after a step. The variance of a price is $$s_y^2 = 2.5$$. Each shop is a new, free choice, so $$e$$ and $$z$$ are independent and their variances add. So:

$$
V = (1-2\eta)^2\, V + 4\eta^2 s_y^2
\quad\Rightarrow\quad
V = \frac{\eta\, s_y^2}{1 - \eta}
$$

For the last step, bring both $$V$$ to one side. Their factor is $$1 - (1-2\eta)^2 = 4\eta - 4\eta^2$$. Then divide. This holds for rates between 0 and 1. The typical distance is $$\sqrt V$$. For $$\eta = 0.1$$ it is $$\sqrt{0.25/0.9} = 0.527$$.

</details>

So a smaller rate gives a calmer end, and a slower start. If one weight could please every shop at once, there would be no kicks, and the walk would rest. That is why people begin with a large learning rate and lower it later.

## Large batch, larger step

Say that you have more computers, and you can use a batch 4 times as large. You now take 4 times fewer steps for the same pictures. Should each step be longer?

Look at four small steps in a row. If the weights hardly change between them, all four slopes are taken at nearly the same place. Together they move the weight, against the slope, by

$$
\eta\, g_1 + \eta\, g_2 + \eta\, g_3 + \eta\, g_4 = 4\eta \cdot \frac{g_1 + g_2 + g_3 + g_4}{4}
$$

The last fraction is nearly the slope of one batch that is 4 times as large. So one large step with the rate $$4\eta$$ does about the work of four small ones. It is not exact, because the weights do move a little in between.

> [!PAPER] Goyal and others (2017), Accurate, Large Minibatch SGD · §2.1 · page 2
> [![The linear scaling rule in a box: when the minibatch size is multiplied by k, multiply the learning rate by k](/img/writings/optimizers/o1-goyal.png)](/img/writings/optimizers/o1-goyal.png)
>
> **What it says:** "When the minibatch size is multiplied by k, multiply the learning rate by k."
>
> **What it means:**
>
> [The authors](https://arxiv.org/abs/1706.02677) trained an image network on 256 GPUs in one hour with batches of 8,192 pictures. They report the same accuracy as with 256 pictures. They also had to start with a small rate and raise it slowly, which is called a **warm-up**. Above about 8,000 pictures the accuracy fell.

We tried the rule on our digits. Each row is one pass over the same 60,000 pictures, in full batches only. What is left over at the end is not used, so a batch of 64 gives 937 steps.

| Batch size | Steps | Wrong with rate 0.1 | Rate by the rule | Wrong with that rate |
|---|---|---|---|---|
| 16 | 3,750 | **4.6%** | 0.025 | 6.9% |
| 64 | 937 | 6.8% | 0.1 | 6.8% |
| 256 | 234 | 11.5% | 0.4 | 6.7% |
| 1,024 | 58 | 37.6% | 1.6 | 60.5% |
| 4,096 | 14 | 72.5% | 6.4 | 89.5% |

From 16 to 256 the rule works very well: 6.9%, 6.8% and 6.7%. At 1,024 it breaks. With 1.6 the steps are probably too long for the steep directions, and we used no warm-up. We did not test which of the two it is. A longer step can replace several short ones only while it is still a safe step.

[![Terminal: the four shops, the wandering weight, the noise in a network, and the digits with five batch sizes](/img/writings/optimizers/o1_sgd-run.png)](/img/writings/optimizers/o1_sgd-run.png)

> [!WARNING] What this test does not show
> One pass over easy pictures is a short race. The batch size also changes how well a long-trained model does on new data, and people still argue about how much. This run says nothing about that.

## In Python

```python
import random
random.seed(1)
prices, w = [1, 2, 4, 5], 0.0
for step in range(1000):
    batch = random.sample(prices, 2)                  # two shops, chosen by chance
    slope = sum(2 * (w - y) for y in batch) / 2
    w = w - 0.01 * slope
print(round(w, 1))   # close to 3
```

In PyTorch the optimizer does not know about batches. The batch lives in the loss, and `DataLoader` mixes and cuts the data. It mixes once for each epoch, so each shop comes exactly once per epoch:

```python
import torch
data = torch.tensor([1.0, 2.0, 4.0, 5.0])
loader = torch.utils.data.DataLoader(data, batch_size=2, shuffle=True)
w = torch.zeros(1, requires_grad=True)
opt = torch.optim.SGD([w], lr=0.01)
for epoch in range(500):
    for y in loader:
        loss = ((w - y) ** 2).mean()     # the mean over the batch
        opt.zero_grad(); loss.backward(); opt.step()
```

Two common mistakes: to forget `shuffle=True`, so that the spoon always comes from the same corner of the pot. And to use `.sum()` in place of `.mean()`, so that the step grows with the batch.

## SGD on one card

| | SGD with mini-batches |
|---|---|
| Stores per weight | nothing extra |
| Extra cost | none; each step is cheaper than a step with all data |
| Settings | learning rate $$\eta$$ and batch size $$B$$. Start with a batch of 32 to 256, and change $$\eta$$ together with $$B$$ |
| Good at | huge data sets; the first part of training |
| Weak at | it still creeps along narrow valleys, and it wanders at the end unless $$\eta$$ gets smaller |
| Used by | the batch idea is part of every optimizer that follows |

> [!TAKEAWAYS]
> - A slope from a few random examples is a bit wrong, and right on average.
> - The noise shrinks with the square root of the batch size. Half the noise costs 4 times the examples.
> - While the examples disagree, a fixed rate keeps the weights moving. A smaller rate at the end makes them calmer.
> - When the batch grows $$k$$ times, try a learning rate $$k$$ times larger. This works while the slope hardly changes within one long step.

## Check yourself

<details><summary>A batch of 25 has a spread of 2. What is the spread for a batch of 100?</summary>

The batch is 4 times larger, so the spread is $$\sqrt{4} = 2$$ times smaller. It is 1.

</details>

<details><summary>The weight is at the perfect place. Why does SGD move it?</summary>

The slope of the whole data set is 0 there, but the slope of one batch usually is not. SGD sees only the batch.

</details>

<details><summary>You go from a batch of 64 with rate 0.1 to a batch of 128. Which rate do you try first?</summary>

0.2. Then check that the loss does not jump up. If it does, begin with a smaller rate and raise it slowly.

</details>

**The next problem.** SGD forgets everything after each step. In the narrow valley it jumps left, then right, then left, and never notices. What if it remembered its last steps? Go on to [Momentum](optimizer-momentum.md).

<!--PAGE
slug: optimizer-momentum
title: "Momentum: Steps That Remember"
description: "SGD jumps from wall to wall in a narrow valley. Momentum adds up the last slopes, so jumps cancel and steady progress grows. Derived from a ball with friction."
-->

Push a full shopping trolley. Each push is small. But you push the same way again and again, and the small pushes add up to a good speed. If you push forward, then backward, then forward, the trolley hardly moves.

Plain SGD never uses this. It takes each step as if it were the first one. **Momentum** is the idea to let the pushes add up.

{{SK:o1_swing|Pushes in the same direction add up. Pushes that change direction cancel. Momentum does this for the slope of each weight.}}

## The failure: 44 steps for a short walk

Here is [the narrow valley](optimizer-what-it-does.md) again: $$L(x, y) = (x^2 + 20y^2)/2$$, with the start at $$(10, 1)$$. Look at the slopes of plain gradient descent with a rate of 0.09:

| Step | Slope of $$x$$ | Slope of $$y$$ |
|---|---|---|
| 1 | 10 | 20 |
| 2 | 9.1 | −16 |
| 3 | 8.28 | 12.8 |
| 4 | 7.54 | −10.24 |

The slope of $$x$$ says the same thing every time: go left. It is right, and it is small. The slope of $$y$$ changes its mind at every step: down, up, down, up. It is large, and most of it is wasted.

A person who saw these two columns would know what to do. Trust the steady one, and go faster. Do not trust the one that flips. But gradient descent sees only one row at a time.

## The rule: keep a running sum

Give each weight a second number, $$m$$, its **momentum**. At each step, shrink the old momentum a little and add the new slope. Then move against the momentum, and not only against the slope:

$$
m_t = \beta\, m_{t-1} + g_t
$$

$$
w_{t+1} = w_t - \eta\, m_t
$$

- $$m_t$$ is the momentum at step $$t$$. It starts at 0.
- $$\beta$$ ("beta") says how much of the old momentum stays. It lies between 0 and 1. A common value is 0.9.
- $$g_t$$ is the slope now, and $$\eta$$ is the learning rate.

With $$\beta = 0$$ nothing is remembered, and we are back at plain SGD.

### What happens to a steady slope

Say that the slope is 1 at every step, and $$\beta = 0.9$$. Then $$m$$ is 1, then $$0.9 + 1 = 1.9$$, then $$0.9 \times 1.9 + 1 = 2.71$$. It grows, but not for ever. It stops when the part that is lost equals the part that is added. Call that value $$m^*$$:

$$
m^* = \beta\, m^* + 1 \quad\Rightarrow\quad m^*(1 - \beta) = 1 \quad\Rightarrow\quad m^* = \frac{1}{1-\beta}
$$

With $$\beta = 0.9$$ this is $$1/0.1 = 10$$. **A steady slope gets a step that is 10 times longer.** With 0.99 it is 100 times longer.

### What happens to a slope that flips

Now let the slope flip at every step: −1, +1, −1, +1. Once it has settled, $$m$$ flips too, with a fixed size $$a$$. Before a step it is $$-a$$, and after it $$+a$$:

$$
a = -\beta\, a + 1 \quad\Rightarrow\quad a = \frac{1}{1+\beta}
$$

With $$\beta = 0.9$$ this is $$1/1.9 \approx 0.53$$. So a slope that flips gets a step that is about half as long. Steady directions become 10 times faster, and flipping ones about 2 times slower. That is just what the person above wanted.

{{SK:o1_sum|The momentum after four slopes. Each old slope shrinks to 90% at every step. Same signs make a high pile. Changing signs eat each other. After many steps the piles are 10 and about 0.53.}}

## Three steps by hand

A rate of 0.04 and $$\beta = 0.5$$ keep the numbers short. Each pair is ($$x$$, $$y$$).

| Step | Slope $$g$$ | Momentum $$m$$ | New weights |
|---|---|---|---|
| 1 | (10, 20) | (10, 20) | (9.6, 0.2) |
| 2 | (9.6, 4) | (14.6, 14) | (9.016, −0.36) |
| 3 | (9.016, −7.2) | (16.316, −0.2) | (8.3634, −0.352) |

Check step 2. Half of the old momentum (10, 20) is (5, 10). Add the slope (9.6, 4), and you get (14.6, 14). Times 0.04 that is a move of (0.584, 0.56).

Look at the third row. The momentum of $$x$$ has grown to 16.3, while its slope is only 9. For $$y$$, half of the old momentum 14 is 7. Add the new slope −7.2, and you get −0.2. So $$y$$ moves by only $$0.04 \times 0.2 = 0.008$$.

But look at step 2 as well. There $$y$$ had a slope of only 4, and it moved past the floor, from 0.2 to −0.36. Momentum also carries you too far.

## Where it comes from: a ball with friction

There is a second way to see the rule. Imagine a heavy ball that rolls in the valley. Physics says that its speed changes for two reasons. The slope pushes it downhill, and friction takes away a part of its speed.

In this picture, $$\beta$$ is the share of the speed that friction leaves. With $$\beta = 0.9$$ the ball loses 10% of its speed in each tick. With $$\beta = 1$$ there is no friction, and the ball would roll up and down for ever. The Russian mathematician Boris Polyak published the method [in 1964](https://www.mathnet.ru/eng/zvmmf7713). It is often called the **heavy ball** method.

<details><summary>From the ball to the rule, line by line</summary>

Let $$u$$ be how far the ball moves in one tick of a clock. In one tick, friction removes the share $$r$$ of the speed. The slope adds a push of size $$\eta g$$ downhill:

$$
u_{t+1} = u_t - r\,u_t - \eta\, g_t = (1 - r)\, u_t - \eta\, g_t
$$

Then the ball moves: $$w_{t+1} = w_t + u_{t+1}$$. Now write $$\beta = 1 - r$$ and $$u_{t+1} = -\eta\, m_t$$. Put this in and divide by $$-\eta$$. You get $$m_t = \beta m_{t-1} + g_t$$, which is our rule.

</details>

> [!NOTE] Two ways to write it
> Many papers use an average: $$m_t = \beta m_{t-1} + (1 - \beta) g_t$$. Then $$m$$ is 10 times smaller for $$\beta = 0.9$$. With a learning rate that is 10 times larger, the walk is exactly the same. PyTorch uses the sum, as we do here. Adam uses the average. Check which one you have before you copy a learning rate.

## How much faster?

{{FIG:o1_mom|Plain gradient descent at its best rate after 16 steps, and momentum 0.5 after 17. Both start at the right, and the big dot is the lowest point. Momentum loses its jumps early and covers the long way in a few large steps.}}

| Rule | Steps until the loss stays below 0.01 |
|---|---|
| plain, its best rate 0.0952 | 44 |
| momentum 0.5, rate 0.09 | 17 |
| momentum 0.4026, rate 0.13358 (from a formula, see below) | 16 |
| momentum 0.46, rate 0.138 (the best of 3,678 pairs that we tried) | **10** |
| momentum 0.9, rate 0.09 | 83 |

Good momentum needs between a quarter and two fifths of the steps. But the last row is a warning. With $$\beta = 0.9$$ the ball is too heavy for this small valley. It rolls past the floor, turns, rolls past it again, and needs 83 steps. More memory is not always better.

{{SCENE:opt_o1_momentum|A light and a heavy ball in the same valley. Without memory the ball jumps between the walls. With a beta of 0.5 it runs along the valley. With 0.9 it is too heavy: it shoots past the floor and swings back.}}

> [!PAPER] Sutskever, Martens, Dahl and Hinton (2013), On the importance of initialization and momentum in deep learning · §2 · page 2
> [![The definition of classical momentum: the velocity accumulates in directions of persistent reduction](/img/writings/optimizers/o1-momentum.png)](/img/writings/optimizers/o1-momentum.png)
>
> **What it says:** momentum "accumulates a velocity vector in directions of persistent reduction in the objective".
>
> **What it means:**
>
> "Persistent" is our steady slope. The paper writes $$\mu$$ for our $$\beta$$, $$\varepsilon$$ for our $$\eta$$ and $$\theta$$ for our $$w$$. Its $$v$$ is our $$-\eta m$$. [The authors](http://proceedings.mlr.press/v28/sutskever13.html) report that well-tuned momentum and a good start trained deep networks much better than plain SGD did.

<details><summary>Where the best settings come from, and the promise of a square root</summary>

Momentum has a memory of one step, so each weight follows a rule with two old values. Subtract the step rule at time $$t-1$$, times $$\beta$$, from the one at time $$t$$. With the slope $$c\,w$$ for curvature $$c$$ you get:

$$
w_{t+1} = (1 + \beta - \eta c)\, w_t - \beta\, w_{t-1}
$$

Try $$w_t = r^t$$. Then $$r^2 - (1 + \beta - \eta c)\, r + \beta = 0$$. The two answers multiply to $$\beta$$. If the equation has no real answer, both have the size $$\sqrt{\beta}$$. The weight swings, and in the long run the swings shrink by $$\sqrt\beta$$ per step, **whatever the curvature is**. That is the gain: the flat and the steep direction now run at the same speed.

There is no real answer when $$(1 + \beta - \eta c)^2 < 4\beta$$, which is the same as $$(1 - \sqrt\beta)^2 < \eta c < (1 + \sqrt\beta)^2$$. We want this for the smallest and the largest curvature. The smallest $$\beta$$ that can reach both ends puts them exactly on the two limits. There the two answers are equal, and the shrinking is still $$\sqrt\beta$$ per step in the long run. With $$R$$ for largest over smallest curvature, this gives

$$
\beta = \left(\frac{\sqrt R - 1}{\sqrt R + 1}\right)^2, \qquad \eta = \left(\frac{2}{\sqrt{c_{\max}} + \sqrt{c_{\min}}}\right)^2
$$

Here $$R = 20$$, so $$\beta \approx 0.4026$$ and $$\eta \approx 0.13358$$. In the long run the distance then shrinks by about 0.635 per step. Plain descent at its best keeps $$19/21 \approx 0.905$$. It takes about 4.5 plain steps to do the same as one of these, and $$\sqrt{20} \approx 4.5$$. Our count was 44 against 16, which is less, because momentum needs some steps to get going. The formula is best for the long run and for every curvature in between. For this one start and this one goal, our search found a better pair.

The same equation shows that the safe range grows. At the limit $$r = -1$$, which gives $$\eta c < 2(1 + \beta)$$. For plain descent it was $$\eta c < 2$$. For $$c = 20$$ the rate must stay below 0.1 without momentum, and below 0.19 with $$\beta = 0.9$$. We measured the same limits.

</details>

> [!PAPER] The same paper · §2 · page 2
> [![Polyak showed that momentum needs the square root of R times fewer iterations than steepest descent](/img/writings/optimizers/o1-polyak.png)](/img/writings/optimizers/o1-polyak.png)
>
> **What it says:** Polyak showed that momentum can need "√R-times fewer iterations than steepest descent".
>
> **What it means:**
>
> $$R$$ compares the steepest with the flattest direction. In our valley it is 20, and the gain is about 4.5 in the long run. In a valley with $$R = 10{,}000$$ it would be 100. The narrower the valley, the more momentum helps. This is proved near a lowest point and for exact slopes, not for noisy ones.

The paper prints $$\mu$$ without the square that we have on $$\beta$$. We checked the squared form with our own calculation.

## On the digits

[![Terminal: the growth of the momentum, three steps, the valley, the safe range, and the digits](/img/writings/optimizers/o1_momentum-run.png)](/img/writings/optimizers/o1_momentum-run.png)

We trained our digit network again, for one pass, with six or more learning rates for each $$\beta$$.

| $$\beta$$ | Best rate | Loss at the best rate | Loss at the fixed rate 0.01 |
|---|---|---|---|
| 0 (plain) | 0.3 | 0.140 | 0.868 |
| 0.5 | 0.3 | **0.119** | 0.447 |
| 0.9 | 0.1 | 0.133 | 0.223 |
| 0.99 | 0.01 | 0.166 | 0.166 |

At the same small rate, momentum looks like magic: 0.223 against 0.868. But a part of that is only a longer step, because $$\beta = 0.9$$ makes steady steps 10 times longer. Plain SGD with a rate of 0.1 reaches 0.220. When each rule gets its own best rate, the gap is small. Best means the lowest loss on 10,000 of the training pictures.

> [!WARNING] What this test does not show
> These digits are an easy valley with noisy slopes, and the run is short. Momentum helps most in narrow valleys and with large batches, where the slopes are less noisy. But take the lesson with you: **compare two optimizers only after you have tuned both.**

## In Python

```python
x, y, mx, my = 10.0, 1.0, 0.0, 0.0
for step in range(3):
    gx, gy = x, 20 * y
    mx, my = 0.5 * mx + gx, 0.5 * my + gy      # shrink the old, add the new
    x, y = x - 0.04 * mx, y - 0.04 * my
print(round(x, 4), round(y, 4))    # 8.3634 -0.352
```

```python
import torch
w = torch.tensor([10.0, 1.0], requires_grad=True)
opt = torch.optim.SGD([w], lr=0.04, momentum=0.5)   # the default is momentum=0
for step in range(3):
    loss = (w[0]**2 + 20 * w[1]**2) / 2
    opt.zero_grad(); loss.backward(); opt.step()
```

Both end at the same point. PyTorch also has a setting `dampening`. From the second step on, it multiplies the new slope by 1 minus its value. Leave it at 0.

## Momentum on one card

| | SGD with momentum |
|---|---|
| Stores per weight | 1 number, $$m$$ |
| Extra cost | one more multiplication and addition for each weight |
| Settings | $$\beta = 0.9$$ is the usual start. Then tune $$\eta$$; try about 10 times less than for plain SGD |
| Good at | long narrow valleys; it calms slopes that flip |
| Weak at | it rolls past the goal; one learning rate for all weights |
| Used by | [ResNet](https://arxiv.org/abs/1512.03385), the image network, with $$\beta = 0.9$$ |

> [!TAKEAWAYS]
> - Momentum keeps a shrinking sum of old slopes and moves against that sum. For a few steps the loss can even rise.
> - A steady slope gets a step $$1/(1-\beta)$$ times longer. A slope that flips gets a shorter one.
> - It is a ball with friction: $$\beta$$ is the share of the speed that stays.
> - Too much momentum rolls past the goal. In our valley 0.5 was far better than 0.9.

## Check yourself

<details><summary>The slope is always 2 and beta is 0.8. Which value does the momentum reach?</summary>

It reaches $$2/(1 - 0.8) = 10$$.

</details>

<details><summary>You change beta from 0.9 to 0.99 and keep the learning rate. What is likely to happen?</summary>

Steady steps become 10 times longer, so the training may become unstable. Lower the learning rate about 10 times as a first try.

</details>

<details><summary>Why does momentum help the flat direction more than the steep one?</summary>

In the flat direction the slope keeps its sign, so the slopes add up. In the steep direction the walk crosses the floor again and again, the slope changes its sign, and the sum stays small.

</details>

**The next problem.** A heavy ball cannot stop in time. It learns that it has gone too far only after it has gone too far. Could it look first? Go on to [Nesterov: Look Before You Step](optimizer-nesterov.md).

<!--PAGE
slug: optimizer-nesterov
title: "Nesterov: Look Before You Step"
description: "Momentum rolls past its goal. Nesterov's change is tiny: measure the slope at the place where you are about to land. Why that acts as a brake, and how PyTorch hides it."
-->

You ride a bicycle down a hill, fast. There is a wall at the bottom. Do you look at the road under your front wheel? No. You look at the place where you will be in a moment, and you brake early.

[Momentum](optimizer-momentum.md) looks under the wheel. It measures the slope where it stands, and then its speed carries it somewhere else. Nesterov's change is to look ahead first.

{{SK:o1_bike|Momentum reads the slope under the wheel. Nesterov reads it at the place where the speed will take you, so the brake comes one moment earlier.}}

## The failure: too heavy to stop

Take the narrow valley with a rate of 0.04 and a strong momentum, $$\beta = 0.9$$. The ball starts at $$x = 10$$, and the floor is at 0. It gains speed, rolls through 0, and comes to a stop only at $$x = -4.36$$. Then it must come all the way back. In the steep direction $$y$$ it swings from wall to wall.

It needs 82 steps to settle. Plain gradient descent at its best needed 44. All that speed was no help.

What went wrong in one single step? After step 1 the ball is at $$(9.6, 0.2)$$ with the momentum $$(10, 20)$$. The floor for $$y$$ is very close, at 0. Momentum measures the slope right there: it is $$20 \times 0.2 = 4$$, which still says "go on down". But the old momentum alone will carry $$y$$ by $$0.04 \times 0.9 \times 20 = 0.72$$, far beyond the floor. The slope is honest about the wrong place.

## The rule: measure where you will land

We already know most of the next move before we measure anything. The old momentum will move us by $$-\eta\beta\, m_{t-1}$$. So go there in your mind, measure the slope **there**, and then make the real step:

$$
g_t = \nabla L\big(w_t - \eta\beta\, m_{t-1}\big)
$$

$$
m_t = \beta\, m_{t-1} + g_t, \qquad w_{t+1} = w_t - \eta\, m_t
$$

The second line is the momentum of the last page, with no change. Only the place of the measurement is new. The sign $$\nabla L(\cdot)$$ means "the slope of the loss at this place". The place $$w_t - \eta\beta m_{t-1}$$ is called the **look-ahead point**.

{{SK:o1_two|The second step of the steep weight y, with real numbers. Both start at 0.2. Momentum measures there and lands far beyond the floor. Nesterov measures at −0.52, and the slope there pushes it back.}}

If the look-ahead point is still on the way down, the slope there agrees, and nothing is lost. If it lies beyond the floor, the slope there has already changed its sign. It pushes back, one step earlier than momentum would.

## Three steps by hand

Rate 0.04 and $$\beta = 0.9$$. The factor $$\eta\beta$$ is 0.036.

| Step | Look-ahead point | Slope there | Momentum | New weights |
|---|---|---|---|---|
| 1 | (10, 1) | (10, 20) | (10, 20) | (9.6, 0.2) |
| 2 | (9.24, −0.52) | (9.24, −10.4) | (18.24, 7.6) | (8.8704, −0.104) |
| 3 | (8.2138, −0.3776) | (8.2138, −7.552) | (24.6298, −0.712) | (7.8852, −0.0755) |

Step 1 has no momentum yet, so nothing is different. In step 2 the look-ahead point for $$y$$ is $$0.2 - 0.036 \times 20 = -0.52$$. That is beyond the floor, and the slope there is −10.4. It cancels most of the old push of 18. So $$y$$ lands at −0.104.

Ordinary momentum would have used the slope +4 at this moment. Its momentum would be $$18 + 4 = 22$$, and $$y$$ would land at $$0.2 - 0.88 = -0.68$$. That is more than 6 times farther out.

## Why it acts as a brake

Let us put the slope of a valley with curvature $$c$$ into the rule. There the slope at a place $$w$$ is $$c\,w$$. So the slope at the look-ahead point is

$$
g_t = c\,(w_t - \eta\beta\, m_{t-1}) = c\,w_t - \eta c\,\beta\, m_{t-1}
$$

Put it into the line for the momentum, and collect the two parts with $$m_{t-1}$$:

$$
m_t = \beta\, m_{t-1} + c\,w_t - \eta c\,\beta\, m_{t-1} = \underbrace{\beta\,(1 - \eta c)}_{\text{the } \beta \text{ that is felt}} m_{t-1} + c\,w_t
$$

Compare this with ordinary momentum, $$m_t = \beta m_{t-1} + c\,w_t$$. It is the same rule, but with a smaller $$\beta$$ where the ground is steep. In our valley with $$\eta = 0.04$$:

- The flat direction has $$c = 1$$. It feels $$0.9 \times 0.96 = 0.864$$, so it keeps almost all of its speed.
- The steep direction has $$c = 20$$. It feels $$0.9 \times 0.2 = 0.18$$, so it is braked hard.

Nobody told the rule which direction is steep. It found out by looking ahead. Sutskever and his co-authors proved this in their Theorem 2.1.

{{FIG:o1_nag|The steep weight y over the first 30 steps, with the same rate and the same beta. Ordinary momentum swings for a long time. Nesterov is calm after a few steps.}}

| Same settings, $$\eta = 0.04$$, $$\beta = 0.9$$ | Momentum | Nesterov |
|---|---|---|
| Steps until the loss stays below 0.01 | 82 | **54** |
| How far $$x$$ rolls past the floor | 4.36 | 3.08 |
| Shrink factor per step in the long run, steep | 0.949 | 0.424 |
| Shrink factor per step in the long run, flat | 0.949 | 0.930 |

A shrink factor of 0.424 means that the swings lose more than half of their size for each step, on average over many steps. A single step can still go outward.

Nesterov is better in both directions, but it is not perfect. The ball still rolls 3.08 past the floor in the flat direction, because the brake is weak there. And 54 steps is still far more than the 17 of momentum with $$\beta = 0.5$$. Looking ahead makes a large $$\beta$$ less dangerous. It does not choose $$\beta$$ for you.

> [!PAPER] Sutskever, Martens, Dahl and Hinton (2013), On the importance of initialization and momentum in deep learning · §2.1 · page 3
> [![The passage that compares where classical momentum and Nesterov's method compute the gradient](/img/writings/optimizers/o1-nag.png)](/img/writings/optimizers/o1-nag.png)
>
> **What it says:** the look-ahead "seems to allow NAG to change v in a quicker and more responsive way".
>
> **What it means:**
>
> NAG stands for Nesterov's accelerated gradient, after Yurii Nesterov's paper of 1983. He wrote it in another form, for smooth bowl-shaped losses and exact slopes. [These authors](http://proceedings.mlr.press/v28/sutskever13.html) showed that it is momentum with a look ahead.
>
> He let $$\beta$$ grow by a fixed plan, with a small enough rate. Then the loss above the minimum falls at least like $$1/T^2$$ after $$T$$ steps. For plain descent the promise is $$1/T$$. A fixed $$\beta = 0.9$$, as here, does not have this promise.

## The price: a smaller safe range

The brake has a cost. If $$\eta c$$ is larger than 1, then $$1 - \eta c$$ is negative, and the felt $$\beta$$ turns against you. So Nesterov becomes unstable earlier than momentum.

The limit is a little lower than before:

$$
\eta c < \frac{2 + 2\beta}{1 + 2\beta}
$$

For $$\beta = 0.9$$ and $$c = 20$$ the rate must stay below 0.06786, so 0.067 is safe. For ordinary momentum the limit was 0.19. We measured both limits, and they agree with the formulas. If you turn on Nesterov and the loss explodes, lower the learning rate.

<details><summary>Where this limit comes from</summary>

Write the step rule as $$\eta\, m_{t-1} = w_{t-1} - w_t$$. Then the look-ahead point is $$a_t = w_t + \beta(w_t - w_{t-1})$$, and the new weight is $$w_{t+1} = a_t - \eta\, c\, a_t = (1 - \eta c)\, a_t$$. Put $$a_t$$ in, and you have a rule for two old values: $$w_{t+1} = (1+\beta)(1 - \eta c)\,w_t - \beta(1-\eta c)\,w_{t-1}$$.

At the limit the walk jumps between $$+1$$ and $$-1$$ for ever. With $$w_t = (-1)^t$$ and $$k = 1 - \eta c$$ the rule says $$1 + (1+\beta)k + \beta k = 0$$, so $$k = -1/(1 + 2\beta)$$.

</details>

## How PyTorch does it without moving

There is a practical problem. A training program measures the slope at the weights that it has. To look ahead, it would have to move all weights, measure, and move them back.

There is a neat way around it: **store the look-ahead point itself**. The slope is then measured where the weights really are, and no extra move is needed. [PyTorch's SGD](https://docs.pytorch.org/docs/2.16/generated/torch.optim.SGD.html) does this.

<details><summary>The rule for the look-ahead point</summary>

Call it $$a_t = w_t - \eta\beta\, m_{t-1}$$. The next one is $$a_{t+1} = w_{t+1} - \eta\beta\, m_t$$. Put in $$w_{t+1} = w_t - \eta m_t$$:

$$
a_{t+1} = w_t - \eta\, m_t - \eta\beta\, m_t
$$

We want only $$a$$ on the right side. So replace $$w_t$$ by $$a_t + \eta\beta\, m_{t-1}$$, and use $$m_t - \beta m_{t-1} = g_t$$:

$$
a_{t+1} = a_t - \eta\,\big(m_t - \beta m_{t-1}\big) - \eta\beta\, m_t = a_t - \eta\,\big(g_t + \beta\, m_t\big)
$$

This is the line in PyTorch, where $$m$$ is called the buffer $$b$$. The two forms agree as long as the learning rate and $$\beta$$ stay the same.

</details>

> [!WARNING] Compare the right columns
> The weights that you see in PyTorch are the look-ahead points, and not the last column of our table. After one step PyTorch shows (9.24, −0.52). That is the look-ahead point of our row 2.

```python
x, y, mx, my = 10.0, 1.0, 0.0, 0.0
lr, beta = 0.04, 0.9
for step in range(3):
    gx, gy = x - lr * beta * mx, 20 * (y - lr * beta * my)   # slopes at the look-ahead point
    mx, my = beta * mx + gx, beta * my + gy
    x, y = x - lr * mx, y - lr * my
print(round(x, 4), round(y, 4))                                    # 7.8852 -0.0755
ahead = (x - lr * beta * mx, y - lr * beta * my)
print(round(ahead[0], 4), round(ahead[1], 4))                      # 6.9985 -0.0499
```

```python
import torch
w = torch.tensor([10.0, 1.0], requires_grad=True)
opt = torch.optim.SGD([w], lr=0.04, momentum=0.9, nesterov=True)
for step in range(3):
    loss = (w[0]**2 + 20 * w[1]**2) / 2
    opt.zero_grad(); loss.backward(); opt.step()
print(w.data)    # the look-ahead point: 6.9985, -0.0499
```

## On the digits

[![Terminal: three steps with the look-ahead point, the comparison in the valley, the safe range, and the digits](/img/writings/optimizers/o1_nesterov-run.png)](/img/writings/optimizers/o1_nesterov-run.png)

| One pass over the digits, the rate with the lowest loss of 7 | Loss | Wrong on new digits |
|---|---|---|
| momentum 0.9 | 0.133 | 4.7% |
| Nesterov 0.9 | 0.129 | 4.8% |
| momentum 0.99 | 0.166 | 5.7% |
| Nesterov 0.99 | **0.153** | 5.5% |

With $$\beta = 0.9$$ there is no real difference. With 0.99 Nesterov has the lower loss. A look ahead should matter more when the ball is heavy, so this fits. But it is no proof: 3 runs are few, the gap is small, and the best rate for 0.99 is 10 times smaller.

> [!PAPER] Goyal and others (2017), Accurate, Large Minibatch SGD · §5.1 · page 6
> [![The authors use Nesterov momentum but note that standard momentum is equally effective](/img/writings/optimizers/o1-goyal-nag.png)](/img/writings/optimizers/o1-goyal-nag.png)
>
> **What it says:** "We use Nesterov momentum [...] but note that standard momentum [...] is equally effective."
>
> **What it means:**
>
> [The team](https://arxiv.org/abs/1706.02677) that trained an image network in an hour saw the same as we did. With noisy slopes and $$\beta = 0.9$$, the look ahead is often a small matter. Theory about exact slopes does not carry over by itself.

> [!TIP] Try it yourself
> Run the first program for 2 steps. Then replace the line with the slopes by `gx, gy = x, 20 * y`, which is ordinary momentum. Which one is closer to 0 in $$y$$?

<details><summary>The answer</summary>

Nesterov gives $$y = -0.104$$, and ordinary momentum gives $$y = -0.68$$. Now try 100 steps with `beta = 0.99`.

</details>

## Nesterov on one card

| | SGD with Nesterov momentum |
|---|---|
| Stores per weight | 1 number, $$m$$ |
| Extra cost | almost none in the PyTorch form |
| Settings | $$\beta = 0.9$$. Search $$\eta$$ again: a rate that was near the limit for momentum is too large here |
| Good at | a large $$\beta$$: it brakes in steep directions by itself |
| Weak at | small gain with noisy slopes; a smaller safe range for $$\eta$$ |
| Used by | the one-hour ImageNet training of Goyal and others; the idea lives on in [NAdam and Adan](optimizer-adam-repairs.md) |

## The path so far

| Rule | The question | What it changes |
|---|---|---|
| gradient descent | Which way is down? | a step against the slope |
| SGD | Must I see every example first? | the slope comes from a small batch |
| momentum | Can old slopes help? | a shrinking sum of slopes |
| Nesterov | Can I brake earlier? | the slope comes from the look-ahead point |

> [!TAKEAWAYS]
> - Nesterov measures the slope at the place where the old momentum is about to land.
> - In a steep direction this works like a smaller $$\beta$$: $$\beta(1 - \eta c)$$ in place of $$\beta$$.
> - It makes large values of $$\beta$$ calmer, and it lowers the largest safe learning rate.
> - PyTorch stores the look-ahead point as the weight, so it needs no second slope.

## Check yourself

<details><summary>What is the only difference between momentum and Nesterov?</summary>

The place where the slope is measured. Momentum uses the current weights. Nesterov uses the point where the old momentum alone would take them.

</details>

<details><summary>Beta is 0.9, the rate is 0.05 and the curvature is 10. Which beta does this direction feel?</summary>

It feels $$0.9 \times (1 - 0.5) = 0.45$$.

</details>

<details><summary>Why are the two rules the same in the first step?</summary>

The momentum starts at 0. So the look-ahead point is the starting point itself.

</details>

**The next problem.** All rules so far share one learning rate among all weights. But in plain gradient descent on our valley, the flat weight could use a rate near 1, and the steep one must stay below 0.1. Why not give each weight its own? Go on to [AdaGrad](optimizer-adagrad.md).
