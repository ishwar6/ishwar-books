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

<figure class="fig sketch"><svg viewBox="0 0 600 370" role="img" aria-label="A person on a hill in fog. Only the ground under the feet is visible. An arrow points one step downhill. The lowest point is hidden in the fog."><path class="sk-l0 sk-thick" d="M19.5 95.1 C31.2 98.8, 64.3 106.3, 89.4 118.8 C114.5 131.3, 143.3 150.6, 170.1 170 C196.8 189.4, 223.4 216.2, 249.9 235.3 C276.5 254.3, 304.3 273.8, 329.4 284.5 C354.5 295.1, 377 298.9, 400.4 299.1 C423.7 299.3, 439.7 302.4, 469.5 285.9 C499.3 269.3, 560.6 214.1, 579.1 199.7 M20.9 96.6 C33 100.1, 66.4 105.2, 91.2 117.6 C116 130, 143 151.4, 169.5 171.1 C196 190.8, 223.2 216.8, 250.1 235.8 C277 254.7, 306 274.2, 330.8 285 C355.6 295.8, 375.7 300.7, 398.8 300.6 C422 300.6, 439.4 301.6, 469.7 284.8 C500 267.9, 562.4 213.2, 580.7 199.3"/><circle class="sk-f1" cx="150" cy="90" r="12"/><path class="sk-l1" d="M156 79.2 C158.1 80.3, 159.3 83.6, 160.2 85.8 C161.2 88.1, 162.2 90.3, 161.6 92.7 C161 95, 159 98.4, 156.7 100.1 C154.4 101.7, 150.2 103.1, 147.7 102.7 C145.1 102.4, 142.5 100, 141.2 98 C139.9 96.1, 139.9 93.5, 139.7 91 C139.5 88.6, 138.7 85.1, 139.9 83.1 C141 81.1, 143.9 79.3, 146.7 79 C149.5 78.6, 154.8 80.3, 156.8 81 C158.8 81.8, 158.8 83.5, 158.8 83.7 M152.7 78.8 C154.9 79.4, 156.9 82.3, 158.6 84.5 C160.3 86.6, 163.2 89.6, 162.8 91.8 C162.4 94.1, 158.2 96.1, 156.2 97.8 C154.2 99.4, 153 101.9, 150.9 101.9 C148.8 102, 145.2 99.9, 143.5 98.2 C141.7 96.4, 141 93.9, 140.4 91.3 C139.9 88.7, 139.3 84.9, 140.2 82.9 C141.1 80.8, 143.9 79.8, 146.1 79.1 C148.3 78.5, 152.5 79.3, 153.5 78.9 C154.6 78.6, 152.7 77, 152.4 77"/><path class="sk-l1 sk-thick" d="M149.7 102.7 C151.4 105.9, 149.1 113.7, 150.9 129.5 M150.2 102.4 C149.9 112.2, 150.8 124.2, 150.9 130.9"/><path class="sk-l1 sk-thick" d="M148.4 129.6 C146.9 136.1, 146.6 139.4, 137.9 154.1 M150.6 129.6 C147.4 133.7, 145.8 138.7, 139.1 152.6"/><path class="sk-l1 sk-thick" d="M151.6 128.5 C152.8 135.2, 156.3 139.8, 159.2 152.3 M151 131 C153.1 136.1, 155.6 141, 159.6 152.3"/><path class="sk-l1 sk-thick" d="M150.3 111.7 C151.5 112.1, 156.3 115.5, 168.5 118.6 M149.1 110.2 C154.9 113.4, 159.3 115, 168 120"/><path class="sk-l2 sk-thick" d="M177.1 132.6 C189.4 139.7, 202.3 151.6, 239.9 179.2 M177.5 131.4 C193.8 145.7, 209.8 156.9, 238.5 177.8"/><path class="sk-l2" d="M237.2 177.8 C236 177, 232.1 178.1, 224.6 176.3 M238 178.3 C233.8 177.6, 230.4 177.2, 225.4 176.4"/><path class="sk-l2" d="M238.3 177.4 C236.8 176.1, 236 172.4, 233.3 166.6 M238.1 178 C236.7 174.2, 234.6 170.1, 233 165.6"/><text class="sk-t sk-c2 sk-b" x="262" y="128" font-size="20" text-anchor="start">one step downhill</text><path class="sk-l0 sk-dash" d="M288.2 189.9 C292.2 188.5, 303.7 181.3, 310.7 181.4 C317.7 181.5, 323.9 190.4, 330.3 190.5 C336.7 190.5, 342.2 181.6, 349.2 181.6 C356.2 181.6, 368.4 189, 372.1 190.4 M287.2 189 C291.2 187.4, 303.2 180, 310.3 180 C317.4 180, 323.4 188.9, 329.8 188.9 C336.3 188.9, 342.1 179.6, 349 179.9 C355.9 180.3, 367.2 189.4, 371.1 190.9"/><path class="sk-l0 sk-dash" d="M377.5 167.3 C381.3 165.7, 393.1 158.3, 400.2 158.3 C407.2 158.3, 413.4 167.3, 419.9 167.3 C426.4 167.3, 432.4 158.1, 439.3 158.3 C446.3 158.5, 457.6 167.1, 461.4 168.6 M378.9 169 C382.7 167.5, 392.8 159.4, 399.5 159.2 C406.3 159, 412.6 168, 419.3 167.9 C425.9 167.9, 431.9 158.6, 439.2 158.8 C446.4 159, 458.7 167.5, 462.7 169.2"/><path class="sk-l0 sk-dash" d="M458.6 120.7 C462.4 119.2, 472.9 111.2, 479.7 111.1 C486.5 111, 492.9 120, 499.5 120 C506.1 119.9, 512.3 110.7, 519.5 110.9 C526.6 111, 538.6 119.1, 542.5 120.8 M457.8 120.2 C461.5 118.9, 472 112.2, 478.8 112.4 C485.6 112.5, 491.9 121.1, 498.7 121 C505.4 120.8, 512.2 112, 519.4 111.7 C526.5 111.3, 537.9 117.2, 541.6 118.7"/><path class="sk-l0 sk-dash" d="M407.9 226.1 C411.6 224.7, 422.3 217.8, 429.2 217.9 C436.1 218, 442.4 226.7, 449.1 226.6 C455.8 226.6, 462.5 217.7, 469.6 217.4 C476.7 217.2, 488.1 223.7, 491.7 225.1 M406.7 225.4 C410.7 223.8, 423.5 216.8, 430.9 216.7 C438.3 216.7, 444.4 225.3, 450.9 225.2 C457.3 225, 462.5 215.7, 469.6 215.7 C476.6 215.6, 489.5 223.3, 493.3 225"/><path class="sk-l0 sk-dash" d="M309.1 235.6 C313 234, 325.3 226.8, 332.6 226.8 C339.8 226.8, 346.1 235.6, 352.6 235.4 C359.1 235.3, 364.7 226.2, 371.7 226.1 C378.8 226.1, 391.1 233.7, 394.9 235.3 M310.4 234.6 C314.3 233.1, 325.2 227.6, 332.2 227.9 C339.2 228.2, 345.7 236.4, 352.3 236.2 C358.9 235.9, 364.8 226.7, 371.8 226.5 C378.7 226.4, 390.6 233.9, 394.2 235.3"/><text class="sk-t" x="506" y="76" font-size="24" text-anchor="middle">fog</text><circle class="sk-f3" cx="404" cy="300" r="7"/><path class="sk-l3" d="M404.6 292.6 C405.7 292.6, 407.3 294, 408.2 294.9 C409.1 295.9, 410 296.8, 410 298.3 C410.1 299.9, 409.2 303.1, 408.5 304.4 C407.7 305.7, 406.7 305.8, 405.4 306.1 C404 306.4, 401.7 306.9, 400.3 306.4 C399 305.9, 397.6 304.2, 397.1 303 C396.6 301.8, 396.8 300.3, 397.4 299 C397.9 297.7, 399.2 296.1, 400.4 295 C401.7 293.9, 404.2 292.6, 404.8 292.4 C405.5 292.2, 404.3 293.7, 404.4 294 M407.2 292.5 C408.3 292.8, 409.8 293.6, 410.1 295 C410.4 296.4, 409.2 299.1, 409 301 C408.9 302.9, 410 305.5, 409.3 306.4 C408.6 307.3, 406.5 306.5, 405 306.2 C403.5 306, 401.4 305.8, 400.3 304.8 C399.3 303.7, 399.2 301, 398.8 299.8 C398.4 298.7, 397.3 298.9, 397.8 297.9 C398.3 296.9, 400.1 294.8, 401.6 293.8 C403 292.8, 405.9 292.1, 406.6 292 C407.3 291.9, 406.1 292.8, 405.7 293.2"/><text class="sk-t sk-c3" x="404" y="340" font-size="20" text-anchor="middle">the lowest point, which you cannot see</text><text class="sk-t sk-c1" x="112" y="40" font-size="20" text-anchor="middle">feel the slope here</text><path class="sk-l1" d="M120.9 49.1 C123.5 54.9, 130.9 60.5, 142.6 74.5 M120.8 50.9 C126.7 57.9, 132.9 64.3, 142.3 75.5"/><path class="sk-l1" d="M141.9 75.3 C139.8 74.7, 136.7 74.5, 130.4 72.2 M141.6 76 C138.4 75.1, 134.8 73.4, 129.9 71.6"/><path class="sk-l1" d="M141.4 76.4 C141 74.2, 141.5 71, 139.5 62.9 M141.8 75.7 C141.2 72.2, 140.4 68.3, 139.6 62.8"/></svg><figcaption>In the fog you feel only the slope under your feet. Step downhill, then feel again. You never need to see the whole hill.</figcaption></figure>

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

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="Four valleys with a walking ball. A small rate gives tiny steps. A good rate reaches the floor soon. A large rate jumps across the floor with shorter and shorter jumps. A too large rate jumps higher each time."><path class="sk-l0" d="M10.4 86.7 C13 97.6, 20 133.2, 25.8 153.2 C31.6 173.3, 39.3 193.8, 45.1 207 C50.8 220.3, 55.4 226.6, 60.4 232.5 C65.5 238.4, 70.2 242.5, 75.4 242.5 C80.7 242.4, 86.7 238.3, 91.9 232.3 C97.1 226.4, 101 220.2, 106.5 206.9 C112 193.5, 118.9 172, 124.7 152.1 C130.6 132.2, 138.9 98.2, 141.7 87.4 M11.8 88.3 C14.8 98.9, 22.2 132, 27.6 152 C33.1 172, 39 194.6, 44.5 208.1 C50 221.6, 55.2 227.2, 60.6 233 C66 238.8, 71.8 242.9, 76.8 243 C81.8 243.1, 85.3 240.1, 90.3 233.9 C95.3 227.7, 100.7 219.5, 106.7 205.8 C112.7 192.1, 120.7 171.2, 126.3 151.7 C132 132.2, 138.1 99.9, 140.7 89"/><circle class="sk-f1" cx="16.480000000000004" cy="104.976" r="6.5"/><path class="sk-l1" d="M20.1 99.2 C21.3 99.9, 21.4 101.9, 21.9 103 C22.4 104.1, 23.4 104.8, 23.1 106 C22.9 107.2, 21.7 109.3, 20.3 110.3 C18.9 111.3, 16.2 112.3, 14.8 112.1 C13.3 111.9, 12 110.2, 11.5 109.2 C10.9 108.1, 11.6 107, 11.4 105.7 C11.2 104.4, 10 102.5, 10.5 101.4 C11 100.4, 12.8 99.6, 14.3 99.4 C15.9 99.2, 18.6 99.8, 19.7 100.1 C20.8 100.5, 20.9 101.4, 21 101.5 M17.6 99.1 C18.7 99.5, 19.6 101.3, 20.7 102.4 C21.7 103.6, 24.4 105, 24.1 106.1 C23.9 107.1, 20.3 107.7, 19.2 108.6 C18 109.5, 18.2 111.3, 17.1 111.3 C16.1 111.3, 14 109.8, 13.1 108.7 C12.3 107.7, 12.3 106.5, 12 105.1 C11.7 103.7, 10.9 101.4, 11.3 100.4 C11.7 99.5, 13.3 99.5, 14.5 99.3 C15.7 99.1, 18 99.6, 18.4 99.2 C18.9 98.9, 17.6 97.3, 17.3 97.3"/><circle class="sk-f1" cx="21.439999999999998" cy="125.584" r="6.5"/><path class="sk-l1" d="M22 119.2 C23.2 119.5, 25.6 120, 26.7 121.1 C27.8 122.1, 28.7 124.1, 28.6 125.6 C28.5 127.1, 26.9 129, 26 130.1 C25 131.2, 24.3 131.8, 22.9 132.1 C21.5 132.5, 18.7 132.8, 17.6 132.2 C16.4 131.6, 16 130, 15.9 128.7 C15.7 127.3, 16.1 125.3, 16.5 123.9 C16.9 122.4, 16.9 120.6, 18.3 119.8 C19.6 119.1, 23.3 119.5, 24.4 119.4 C25.6 119.3, 25.4 119, 25.2 119.2 M23.7 120.1 C25.1 120.6, 26.4 121.5, 27.1 122.4 C27.8 123.4, 28.2 124.5, 27.9 125.8 C27.6 127.1, 26.2 129.3, 25.3 130.1 C24.3 130.9, 23.2 130.4, 22.1 130.8 C21.1 131.1, 20 132.3, 19.2 132.1 C18.4 131.8, 18.1 130.5, 17.2 129.3 C16.4 128, 14.1 126, 14 124.6 C13.9 123.1, 15.2 121.5, 16.8 120.6 C18.3 119.7, 22.5 119.4, 23.4 119.4 C24.4 119.4, 22.8 120.7, 22.6 120.5"/><path class="sk-l1 sk-dash" d="M14.9 104.6 C16.3 111, 19.1 114.1, 19.3 127.7 M17 104.6 C17.1 108.5, 18.6 113.2, 20.6 126.2"/><circle class="sk-f1" cx="25.779999999999994" cy="142.146" r="6.5"/><path class="sk-l1" d="M24.5 136.4 C25.5 135.7, 26.3 135.6, 27.3 135.8 C28.2 136.1, 29.4 136.6, 30.3 138 C31.2 139.3, 32.6 142.4, 32.7 144 C32.8 145.7, 31.8 147.1, 30.9 148.1 C30 149.1, 28.4 150.2, 27 150 C25.7 149.8, 23.9 148, 22.8 147.1 C21.6 146.2, 20.3 145.8, 20.1 144.6 C19.9 143.3, 20.4 141, 21.4 139.5 C22.3 138, 24.7 136.3, 25.7 135.8 C26.6 135.3, 27 136.2, 26.9 136.4 M23.7 134.6 C24.9 133.9, 26.1 133.9, 27.6 134.9 C29 135.9, 32 138.9, 32.6 140.6 C33.3 142.2, 31.9 143.7, 31.5 144.8 C31 146, 30.6 146.9, 29.7 147.8 C28.8 148.7, 27.2 150.6, 26 150.3 C24.8 150.1, 23.4 147.7, 22.6 146.3 C21.8 144.8, 21 142.9, 21 141.7 C21 140.5, 22 140.1, 22.5 139.1 C23.1 138.1, 24.2 136.1, 24.5 135.6 C24.8 135.1, 24.4 136.3, 24.3 136.2"/><path class="sk-l1 sk-dash" d="M21.7 127.1 C20.4 128.9, 22.3 133.4, 26.2 140.9 M20.7 125.7 C22.9 130.5, 23.8 134, 25.8 142.2"/><circle class="sk-f1" cx="30.119999999999997" cy="157.336" r="6.5"/><path class="sk-l1" d="M31.4 152 C32.8 152.3, 34.9 153.1, 35.6 153.8 C36.4 154.5, 36.2 154.9, 36 156.1 C35.8 157.2, 35.4 159.5, 34.5 160.7 C33.6 161.9, 31.9 162.9, 30.7 163.1 C29.6 163.3, 29 162.3, 27.8 161.8 C26.6 161.3, 24.1 161.3, 23.5 160.1 C22.9 158.9, 23.5 155.8, 24.1 154.6 C24.6 153.4, 25.6 153.5, 26.9 153.1 C28.2 152.7, 31 152.3, 31.8 152.1 C32.6 151.8, 31.7 151.9, 31.6 151.8 M27.2 152.5 C28.1 151.7, 29.9 150.2, 30.9 150.6 C32 150.9, 32.4 153.4, 33.4 154.7 C34.4 155.9, 37 156.6, 37 157.9 C37.1 159.2, 34.9 161.5, 33.7 162.3 C32.4 163, 30.5 162.1, 29.6 162.5 C28.8 162.8, 29.2 164.4, 28.5 164.1 C27.8 163.8, 25.9 162.4, 25.4 160.6 C24.9 158.9, 25.5 155.1, 25.6 153.7 C25.6 152.2, 25.6 152.2, 25.7 151.9 C25.8 151.6, 25.5 151.9, 26.1 151.9"/><path class="sk-l1 sk-dash" d="M24 141.7 C27.8 143.7, 25.8 149.8, 29.2 156.9 M25.7 142.8 C26.3 147.1, 28.5 151.6, 30.9 156.9"/><text class="sk-t sk-c1 sk-b" x="76" y="42" font-size="22" text-anchor="middle">too small</text><text class="sk-t" x="76" y="282" font-size="20" text-anchor="middle">you arrive</text><text class="sk-t" x="76" y="308" font-size="20" text-anchor="middle">late</text><path class="sk-l0" d="M160 88 C162.6 98.8, 169.7 132.2, 175.7 152 C181.6 171.8, 190 193.3, 195.7 206.8 C201.3 220.4, 204.4 227.4, 209.6 233.3 C214.8 239.2, 221.5 242.1, 226.9 242.2 C232.3 242.3, 237 239.6, 242 233.7 C247.1 227.8, 251.6 220.5, 257.3 207 C262.9 193.5, 270.6 172.5, 276.1 152.6 C281.7 132.7, 288.1 98.3, 290.4 87.3 M161.2 87.4 C164.2 98.4, 171.7 133, 177.4 153 C183.1 173.1, 190.1 194.2, 195.4 207.7 C200.7 221.3, 204.2 228.4, 209.3 234.2 C214.4 240, 221 242.8, 226.2 242.6 C231.4 242.4, 235.3 239.2, 240.6 233.1 C245.9 227, 252 219.4, 257.9 205.9 C263.7 192.5, 270 171.9, 275.6 152.4 C281.3 132.9, 289.1 99.9, 291.6 88.9"/><circle class="sk-f3" cx="166.48000000000002" cy="104.976" r="6.5"/><path class="sk-l3" d="M169.4 98.1 C170.6 98.5, 172 100.9, 172.6 102.2 C173.2 103.4, 173.4 104.2, 172.9 105.6 C172.5 107.1, 171.4 109.8, 170.1 110.7 C168.9 111.7, 166.7 111.5, 165.4 111.4 C164.1 111.3, 163 111.1, 162.4 110.1 C161.7 109.1, 161.7 107, 161.4 105.5 C161 104, 159.8 102.3, 160.2 101.3 C160.7 100.3, 162.7 100.1, 164.2 99.6 C165.6 99.1, 167.9 98.2, 168.9 98.4 C169.9 98.7, 170.2 100.9, 170.2 101.2 M167 97.8 C168.1 97.9, 169.2 99.8, 170.3 100.7 C171.5 101.6, 174 101.9, 174 103 C174 104.2, 171.4 106.1, 170.3 107.6 C169.2 109.1, 168.6 111.9, 167.4 112.2 C166.2 112.5, 164 110.4, 163.2 109.5 C162.3 108.6, 163 108.1, 162.3 106.8 C161.7 105.6, 159.4 103.5, 159.4 102.2 C159.3 100.9, 161 99.7, 162 99 C163 98.3, 164.7 98.4, 165.4 98.1 C166.2 97.8, 166.5 96.9, 166.5 97.3"/><circle class="sk-f3" cx="195" cy="199" r="6.5"/><path class="sk-l3" d="M194.8 191.8 C196.1 191.8, 197.4 192.6, 198.6 193.8 C199.8 194.9, 201.7 197, 201.8 198.7 C201.9 200.4, 200 202.9, 199.2 203.9 C198.4 204.9, 198.2 204.6, 197 204.7 C195.8 204.7, 193.4 204.7, 192.1 204.2 C190.9 203.7, 189.9 202.9, 189.5 201.8 C189.2 200.6, 189.6 198.6, 190 197.2 C190.3 195.8, 190.9 194.4, 191.7 193.5 C192.6 192.6, 194.4 191.7, 195 191.7 C195.7 191.7, 195.7 193.1, 195.7 193.3 M193.3 192.5 C194.1 192.2, 195.6 193.7, 196.9 194.3 C198.2 195, 200.6 194.9, 201.1 196.2 C201.6 197.6, 200.1 201, 199.8 202.4 C199.5 203.9, 200.3 204.2, 199.2 204.8 C198 205.4, 194.2 206.1, 192.9 206 C191.6 205.9, 192 205.4, 191.4 204.3 C190.7 203.3, 189.2 201.5, 189.2 199.8 C189.2 198, 190.4 195.3, 191.2 194 C192 192.7, 193.3 191.9, 194 191.9 C194.7 192, 195.3 194, 195.3 194.2"/><path class="sk-l3 sk-dash" d="M168.1 104.3 C172.5 122.4, 177.9 141.1, 194.7 200.2 M165.7 104.7 C179.5 140.4, 190.1 176.3, 195.6 199.6"/><circle class="sk-f3" cx="211.12" cy="225.936" r="6.5"/><path class="sk-l3" d="M209.1 219.6 C210.1 219, 212.1 218.9, 213.1 219.2 C214 219.6, 214.3 220.5, 215 221.6 C215.8 222.8, 217.6 224.4, 217.5 226 C217.4 227.5, 215.6 229.8, 214.5 230.8 C213.5 231.9, 212.2 231.8, 211.2 232.1 C210.2 232.4, 209.4 233.2, 208.4 232.5 C207.5 231.8, 206.2 229.6, 205.6 228.2 C204.9 226.7, 203.9 225.2, 204.6 223.7 C205.4 222.1, 209 219.7, 210 218.9 C211.1 218.2, 211.2 218.9, 210.9 219.2 M208.5 221.2 C209.6 220.8, 210.7 220.9, 212.2 220.9 C213.6 221, 216.3 220.5, 217.1 221.6 C218 222.7, 217.7 225.7, 217.3 227.4 C217 229.1, 216 230.6, 215 231.7 C214.1 232.9, 212.6 234.2, 211.6 234.1 C210.6 234, 210 232.5, 208.9 231.3 C207.8 230.2, 205.6 228.6, 205.1 227.3 C204.6 225.9, 205.5 224.5, 205.8 223.2 C206.1 221.8, 206.4 219.4, 206.9 219.1 C207.4 218.7, 208.7 220.5, 208.9 220.8"/><path class="sk-l3 sk-dash" d="M194.1 200.4 C197.9 206, 200.3 209.3, 209.1 228 M195 199.3 C198.6 204.4, 203.3 211.2, 210.5 226"/><circle class="sk-f3" cx="226" cy="234" r="6.5"/><path class="sk-l3" d="M226.5 227.1 C227.6 227.1, 229.1 228.4, 229.9 229.3 C230.7 230.2, 231.5 230.9, 231.5 232.4 C231.6 233.9, 230.8 236.9, 230.1 238.1 C229.4 239.3, 228.5 239.3, 227.2 239.6 C226 239.9, 223.8 240.4, 222.5 239.9 C221.2 239.5, 220 237.9, 219.5 236.8 C219.1 235.6, 219.3 234.4, 219.8 233.1 C220.4 231.9, 221.5 230.5, 222.7 229.5 C223.9 228.4, 226.2 227.1, 226.8 226.9 C227.4 226.8, 226.2 228.2, 226.4 228.5 M229 227 C230 227.3, 231.4 227.9, 231.7 229.2 C231.9 230.6, 230.7 233.1, 230.6 234.9 C230.4 236.7, 231.6 239.2, 231 240 C230.4 240.8, 228.4 240, 227 239.7 C225.6 239.4, 223.6 239.4, 222.6 238.4 C221.7 237.4, 221.6 234.8, 221.2 233.7 C220.9 232.7, 219.8 233, 220.2 232.1 C220.6 231.2, 222.4 229.2, 223.7 228.3 C225.1 227.3, 227.8 226.6, 228.4 226.5 C229.1 226.4, 227.9 227.3, 227.6 227.7"/><path class="sk-l3 sk-dash" d="M211.9 225.2 C213.2 227.3, 218.7 229.2, 226.5 232.7 M211.8 226.7 C215.8 228.9, 220 230.5, 226.2 233.6"/><text class="sk-t sk-c3 sk-b" x="226" y="42" font-size="22" text-anchor="middle">right</text><text class="sk-t" x="226" y="282" font-size="20" text-anchor="middle">you arrive</text><text class="sk-t" x="226" y="308" font-size="20" text-anchor="middle">soon</text><path class="sk-l0" d="M311.5 87.5 C314.1 98.2, 320.1 132.9, 325.6 152.7 C331 172.5, 338.6 193, 344.4 206.6 C350.3 220.2, 355.3 228.2, 360.6 234.1 C365.9 239.9, 371.2 242.1, 376.5 241.9 C381.7 241.8, 387.3 239, 392.2 233.2 C397.1 227.4, 400.6 220.4, 406.1 207.1 C411.7 193.7, 419.9 173, 425.7 153.1 C431.5 133.1, 438.4 98.3, 441.1 87.3 M310.7 86.6 C313.7 97.5, 321.3 131.1, 327.2 151.2 C333.1 171.3, 340.7 193.8, 346.4 207.4 C352 220.9, 356 226.7, 360.8 232.5 C365.7 238.3, 370.6 242.2, 375.6 242.2 C380.6 242.1, 385.7 238.4, 390.8 232.3 C395.9 226.3, 400.5 219.3, 406.2 206.1 C411.9 192.9, 419.4 172.7, 425 153.1 C430.6 133.6, 437.3 100, 439.8 88.9"/><circle class="sk-f2" cx="316.48" cy="104.976" r="6.5"/><path class="sk-l2" d="M318.7 99.4 C319.9 99.4, 320.4 100.4, 321.1 101.4 C321.8 102.4, 322.9 104, 322.7 105.3 C322.5 106.6, 321 108, 319.9 108.9 C318.8 109.8, 317.1 110.7, 316 110.6 C314.9 110.6, 314.1 109.7, 313.3 108.8 C312.5 107.9, 312 106.5, 311.4 105.3 C310.9 104, 309.6 102.1, 310 101.2 C310.5 100.3, 312.7 100.1, 314.1 99.8 C315.4 99.5, 317.3 99.3, 318.2 99.3 C319 99.2, 319.2 99.3, 319.3 99.3 M316.3 100.2 C317.4 100.1, 318.6 98.8, 319.8 99.3 C321 99.9, 323.4 102.3, 323.6 103.5 C323.8 104.7, 321.7 105.5, 321.2 106.5 C320.7 107.5, 321.6 108.9, 320.8 109.4 C320 110, 318 110, 316.7 109.8 C315.4 109.7, 313.9 109.3, 313 108.3 C312.1 107.3, 311.1 104.9, 311.1 103.9 C311 102.9, 312.1 103.4, 312.9 102.3 C313.7 101.2, 315.2 98.1, 315.7 97.3 C316.2 96.5, 315.9 97.4, 315.7 97.7"/><circle class="sk-f2" cx="419.4" cy="165.4" r="6.5"/><path class="sk-l2" d="M420.7 159.6 C421.9 159.6, 422.7 160.9, 423.6 161.7 C424.4 162.6, 425.5 163.7, 425.8 164.8 C426.2 165.9, 426.1 167.2, 425.5 168.4 C424.9 169.7, 423.4 171.9, 422 172.4 C420.7 172.9, 418.8 172.1, 417.5 171.4 C416.2 170.6, 414.7 169.1, 414.1 167.8 C413.6 166.5, 414 164.7, 414.3 163.5 C414.6 162.2, 415.2 160.9, 416.1 160.2 C417 159.5, 418.8 159.6, 419.7 159.4 C420.5 159.2, 420.9 159, 421.1 159 M417.1 158.2 C418.4 157.7, 419.4 158.8, 420.6 159.6 C421.9 160.4, 424.1 161.8, 424.8 163.2 C425.5 164.5, 425.1 166.3, 424.8 167.7 C424.6 169.1, 424.3 170.7, 423.6 171.5 C422.9 172.3, 422 173, 420.9 172.5 C419.7 172, 418.1 169.5, 416.6 168.8 C415.2 168, 412.8 168.7, 412.2 167.9 C411.7 167.1, 412.4 164.9, 413.4 163.8 C414.5 162.7, 417.7 161.5, 418.7 161.1 C419.6 160.7, 419.1 161.2, 419 161.3"/><path class="sk-l2 sk-dash" d="M316.8 103.9 C338.5 117, 356.6 129.9, 420.9 165.6 M316.6 104.8 C352.8 126.3, 388 146.9, 419.3 166"/><circle class="sk-f2" cx="345" cy="199" r="6.5"/><path class="sk-l2" d="M342.3 194.3 C343.3 193.5, 343.8 191.9, 345.2 191.9 C346.5 192, 349.5 193.4, 350.5 194.6 C351.4 195.9, 351 198, 350.8 199.4 C350.5 200.8, 349.6 201.8, 348.8 202.8 C348.1 203.9, 347.2 205.3, 346.2 205.6 C345.1 205.9, 343.8 205.7, 342.7 204.9 C341.6 204.2, 340.3 202.3, 339.6 201 C339 199.7, 338.1 198.3, 338.7 197.1 C339.3 195.9, 342.3 194.2, 343.1 193.7 C344 193.2, 343.9 193.8, 343.8 193.8 M348.4 193.3 C349.5 194, 350 195.5, 350.6 196.9 C351.2 198.4, 352.1 200.4, 351.8 201.9 C351.5 203.3, 349.8 204.9, 348.9 205.4 C347.9 205.8, 347.7 205.1, 346.2 204.5 C344.6 204, 340.5 202.7, 339.4 202 C338.4 201.2, 340.2 201.1, 340.1 200 C339.9 198.9, 338.1 196.7, 338.5 195.3 C338.9 193.9, 340.8 191.8, 342.3 191.7 C343.9 191.6, 346.6 194.1, 347.6 194.5 C348.6 194.9, 348.6 194.5, 348.4 194.1"/><path class="sk-l2 sk-dash" d="M417.2 166.5 C405.6 171.2, 387.7 181.2, 344.8 200.1 M420.3 165.8 C389.3 177.6, 359.8 191.1, 345.8 199.1"/><circle class="sk-f2" cx="397.08" cy="217.816" r="6.5"/><path class="sk-l2" d="M396.9 212.3 C398.3 212, 400.6 211.9, 401.5 212.5 C402.4 213.1, 402 214.7, 402.2 215.9 C402.5 217.2, 403.6 218.6, 403 220.1 C402.5 221.5, 400.3 224, 398.9 224.7 C397.5 225.4, 396 225.2, 394.6 224.5 C393.3 223.7, 391.4 221.5, 390.8 220.2 C390.2 218.9, 390.3 218, 390.8 216.9 C391.3 215.8, 392.4 214.4, 393.7 213.6 C395 212.8, 397.7 212.5, 398.6 212.2 C399.5 211.9, 399.5 211.8, 399.4 211.8 M396.2 212.8 C397.8 212.8, 401.6 214.1, 402.5 214.6 C403.4 215.1, 401.5 214.3, 401.6 215.7 C401.7 217.1, 403.8 221.4, 403.3 222.8 C402.7 224.3, 399.9 224.4, 398.3 224.4 C396.7 224.5, 394.7 223.8, 393.7 223 C392.8 222.1, 392.8 220.2, 392.6 219.3 C392.5 218.4, 392.7 218.9, 392.6 217.7 C392.6 216.4, 391.6 212.7, 392.3 211.8 C392.9 210.9, 395.6 212.5, 396.5 212.4 C397.4 212.4, 397.9 211.8, 397.9 211.5"/><path class="sk-l2 sk-dash" d="M344.7 197.8 C355.9 204.4, 367.2 205.1, 395.1 219.8 M344.5 200 C357.8 202.9, 369.6 208.4, 396.6 217.4"/><text class="sk-t sk-c2 sk-b" x="376" y="42" font-size="22" text-anchor="middle">large</text><text class="sk-t" x="376" y="282" font-size="20" text-anchor="middle">jumps get</text><text class="sk-t" x="376" y="308" font-size="20" text-anchor="middle">shorter</text><path class="sk-l0" d="M459.2 87 C462 97.6, 469.6 131.6, 475.3 151.5 C480.9 171.4, 487.6 192.8, 493 206.4 C498.4 219.9, 502.6 227.1, 507.7 233 C512.9 238.9, 518.6 241.7, 524.1 241.6 C529.5 241.6, 535.2 238.4, 540.4 232.7 C545.5 226.9, 549.4 220.7, 554.9 207.2 C560.4 193.7, 567.4 171.7, 573.3 151.7 C579.1 131.7, 587.1 98, 589.7 87.2 M458.2 88.7 C461.1 99.3, 469.3 132.5, 475 152.2 C480.7 172, 487 193.5, 492.5 207.1 C497.9 220.6, 502.4 227.9, 507.5 233.7 C512.6 239.5, 517.7 241.6, 523 241.8 C528.2 241.9, 533.7 240.3, 539.1 234.4 C544.5 228.5, 549.8 220.1, 555.3 206.2 C560.9 192.4, 566.7 170.6, 572.3 151 C577.8 131.5, 585.9 99.6, 588.8 88.8"/><circle class="sk-fbad" cx="493" cy="199" r="6.5"/><path class="sk-lbad" d="M494.5 191.8 C495.8 191.9, 497.5 193, 498.3 194.2 C499 195.4, 498.9 197.4, 498.9 199 C499 200.6, 499.3 202.9, 498.4 203.8 C497.4 204.8, 494.8 204.5, 493.1 204.6 C491.5 204.7, 489.4 204.8, 488.6 204.3 C487.7 203.8, 488.4 202.6, 488 201.4 C487.6 200.2, 485.9 198.4, 486.4 197 C486.8 195.7, 489 194.2, 490.5 193.4 C492 192.5, 494 191.7, 495.1 191.9 C496.3 192.1, 497.3 194.1, 497.2 194.5 M489 193.1 C490.5 192, 493.9 191.4, 495.6 191.7 C497.3 191.9, 498.9 193.1, 499.3 194.4 C499.8 195.8, 498.6 197.9, 498.3 199.5 C497.9 201.2, 498.1 203.4, 497.3 204.3 C496.5 205.1, 494.6 204.6, 493.4 204.6 C492.3 204.6, 491.6 204.9, 490.4 204.1 C489.3 203.3, 486.9 201.1, 486.3 199.7 C485.8 198.4, 486.9 197.2, 487.3 196.2 C487.8 195.1, 488.5 194.3, 489.2 193.5 C489.9 192.8, 491.4 191.7, 491.5 191.9"/><circle class="sk-fbad" cx="562.44" cy="180.184" r="6.5"/><path class="sk-lbad" d="M562.9 172.9 C564.2 172.9, 566.2 174.3, 567.1 175.3 C568.1 176.4, 568.3 177.8, 568.5 179.2 C568.7 180.6, 568.7 182.6, 568.2 183.9 C567.7 185.2, 566.7 186.3, 565.6 186.9 C564.5 187.5, 563 187.9, 561.6 187.5 C560.2 187.2, 558.1 186, 557.3 184.8 C556.6 183.6, 557 181.9, 557.3 180.2 C557.6 178.6, 558.2 176, 559.1 174.8 C560 173.5, 561.9 172.7, 562.8 172.6 C563.8 172.6, 565 174.1, 565 174.5 M566.1 175.2 C567.3 175.8, 567.6 176.1, 567.9 177.2 C568.3 178.3, 568.7 180.1, 568.2 181.8 C567.7 183.5, 566.4 186.7, 565.1 187.5 C563.9 188.2, 561.6 186.5, 560.5 186.2 C559.3 185.9, 558.6 186.7, 558 185.5 C557.5 184.4, 557.3 181.1, 557.4 179.2 C557.4 177.3, 557.6 175.1, 558.5 174.2 C559.4 173.4, 561.6 173.8, 562.7 173.9 C563.8 174, 565 175, 565.2 174.8 C565.5 174.7, 564.3 172.9, 564.3 172.9"/><path class="sk-lbad sk-dash" d="M492.1 197.6 C505.7 197, 519.5 190.7, 561.4 179.5 M494 199 C515.8 193.9, 538.4 186.3, 561.6 180.8"/><circle class="sk-fbad" cx="475.64" cy="148.824" r="6.5"/><path class="sk-lbad" d="M478.7 142.4 C479.8 143.1, 480.9 145.7, 481.4 147.1 C482 148.5, 482.6 149.8, 482 150.9 C481.4 152, 479.3 153.1, 478 153.8 C476.6 154.5, 475.1 155.2, 474 154.9 C473 154.7, 472.3 153.4, 471.6 152.4 C471 151.4, 470.2 150.2, 470.1 148.8 C470 147.4, 470.5 144.8, 471.1 143.7 C471.8 142.6, 472.7 142.4, 474.1 142.1 C475.5 141.9, 479 142.1, 479.7 142.2 C480.3 142.3, 478.3 142.5, 478 142.6 M475.1 141 C476.3 140.9, 479.8 143.2, 481.1 144.5 C482.3 145.8, 482.6 147, 482.6 148.7 C482.5 150.4, 481.7 153.6, 480.8 154.8 C479.9 156.1, 478.3 156.4, 477 156.1 C475.8 155.9, 474.3 154, 473.3 153.3 C472.3 152.6, 471.4 152.9, 470.9 151.8 C470.4 150.7, 469.9 147.8, 470.3 146.5 C470.8 145.1, 472.8 144.4, 473.6 143.8 C474.5 143.1, 474.5 142.4, 475.3 142.3 C476.1 142.2, 478.1 143.1, 478.3 143.2"/><path class="sk-lbad sk-dash" d="M563.4 181 C543.8 174.1, 530.1 167.7, 477.2 149 M562.1 180.8 C531 169.6, 498.2 157.4, 475.8 148.9"/><circle class="sk-fbad" cx="584.14" cy="102.27400000000003" r="6.5"/><path class="sk-lbad" d="M583.2 96 C584.3 95.8, 585.6 95.6, 586.9 96.3 C588.2 97, 590.6 98.7, 591.1 100.1 C591.5 101.6, 590.4 103.5, 589.7 104.9 C588.9 106.2, 587.7 107.8, 586.5 108.2 C585.4 108.6, 584.1 107.7, 582.7 107.4 C581.3 107.1, 578.9 107.5, 578.1 106.5 C577.3 105.4, 577.4 102.5, 577.9 101.2 C578.3 99.8, 579.6 99.3, 580.8 98.4 C581.9 97.4, 584 95.8, 584.8 95.6 C585.6 95.4, 585.6 97, 585.4 97.1 M582.6 96.3 C583.6 96.1, 584.2 96.9, 585.7 97.6 C587.2 98.3, 590.6 99.7, 591.5 100.6 C592.5 101.4, 592.2 102, 591.2 102.9 C590.2 103.8, 586.7 105.3, 585.5 106.2 C584.4 107, 585.1 108, 584.3 107.8 C583.4 107.7, 581.4 106.5, 580.3 105.3 C579.3 104.1, 578.1 101.5, 578.1 100.6 C578.1 99.6, 579.3 100.3, 580.2 99.6 C581.2 98.8, 583.2 96.6, 583.8 96.1 C584.5 95.5, 584.4 96.2, 584.1 96.4"/><path class="sk-lbad sk-dash" d="M474.1 147.3 C499.7 136.5, 520.2 129.5, 584 103.3 M476 147.8 C498 139.7, 521.6 130.3, 585.2 101.8"/><text class="sk-t sk-cbad sk-b" x="524" y="42" font-size="22" text-anchor="middle">too large</text><text class="sk-t" x="524" y="282" font-size="20" text-anchor="middle">jumps get</text><text class="sk-t" x="524" y="308" font-size="20" text-anchor="middle">longer</text></svg><figcaption>Too small: you arrive late. Right: you arrive soon. Large: you jump across, but each jump is shorter. Too large: each jump is longer than the last.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="The narrow valley seen from above. With a learning rate of 0.09 the path jumps across the valley at each step. With 0.03 it goes straight to the floor and then creeps."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><clipPath id="vm22234"><rect x="52" y="44" width="652" height="212"/></clipPath><ellipse class="edge-dim" cx="225.9" cy="150.0" rx="61.5" ry="24.8" clip-path="url(#vm22234)"/><ellipse class="edge-dim" cx="225.9" cy="150.0" rx="137.5" ry="55.5" clip-path="url(#vm22234)"/><ellipse class="edge-dim" cx="225.9" cy="150.0" rx="238.1" ry="96.2" clip-path="url(#vm22234)"/><ellipse class="edge-dim" cx="225.9" cy="150.0" rx="336.7" ry="136.0" clip-path="url(#vm22234)"/><ellipse class="edge-dim" cx="225.9" cy="150.0" rx="476.2" ry="192.3" clip-path="url(#vm22234)"/><line class="axis" x1="52" y1="256" x2="704" y2="256"/><line class="axis" x1="52" y1="44" x2="52" y2="256"/><text class="t-tick" x="225.9" y="273.0" text-anchor="middle">0</text><text class="t-tick" x="443.2" y="273.0" text-anchor="middle">5</text><text class="t-tick" x="660.5" y="273.0" text-anchor="middle">10</text><text class="t-tick" x="44.0" y="232.5" text-anchor="end">-1</text><text class="t-tick" x="44.0" y="154.0" text-anchor="end">0</text><text class="t-tick" x="44.0" y="75.5" text-anchor="end">1</text><text class="t-tick" x="378.0" y="292.0" text-anchor="middle">x, the flat direction</text><text class="t-tick" x="8.0" y="34.0" text-anchor="start">y, steep</text><polyline class="l2" clip-path="url(#vm22234)" points="660.5,71.5 621.4,212.8 585.8,99.7 553.4,190.2 523.9,117.8 497.1,175.7 472.7,129.4 450.5,166.5 430.3,136.8 411.9,160.5 395.1,141.6 379.9,156.7 366.0,144.6 353.4,154.3 341.9,146.5 331.5,152.8 322.0,147.8 313.3,151.8 305.5,148.6 298.3,151.1 291.8,149.1"/><g class="mark"><title>rate 0.09, step 0: (10, 1), loss 60</title><circle class="s2" cx="660.5" cy="71.5" r="3.4"/></g><g class="mark"><title>rate 0.09, step 1: (9.1, -0.8), loss 47.8</title><circle class="s2" cx="621.4" cy="212.8" r="3.4"/></g><g class="mark"><title>rate 0.09, step 2: (8.28, 0.64), loss 38.4</title><circle class="s2" cx="585.8" cy="99.7" r="3.4"/></g><g class="mark"><title>rate 0.09, step 3: (7.54, -0.512), loss 31</title><circle class="s2" cx="553.4" cy="190.2" r="3.4"/></g><g class="mark"><title>rate 0.09, step 4: (6.86, 0.41), loss 25.2</title><circle class="s2" cx="523.9" cy="117.8" r="3.4"/></g><g class="mark"><title>rate 0.09, step 5: (6.24, -0.328), loss 20.5</title><circle class="s2" cx="497.1" cy="175.7" r="3.4"/></g><g class="mark"><title>rate 0.09, step 6: (5.68, 0.262), loss 16.8</title><circle class="s2" cx="472.7" cy="129.4" r="3.4"/></g><g class="mark"><title>rate 0.09, step 7: (5.17, -0.21), loss 13.8</title><circle class="s2" cx="450.5" cy="166.5" r="3.4"/></g><g class="mark"><title>rate 0.09, step 8: (4.7, 0.168), loss 11.3</title><circle class="s2" cx="430.3" cy="136.8" r="3.4"/></g><g class="mark"><title>rate 0.09, step 9: (4.28, -0.134), loss 9.34</title><circle class="s2" cx="411.9" cy="160.5" r="3.4"/></g><g class="mark"><title>rate 0.09, step 10: (3.89, 0.107), loss 7.7</title><circle class="s2" cx="395.1" cy="141.6" r="3.4"/></g><g class="mark"><title>rate 0.09, step 11: (3.54, -0.0859), loss 6.35</title><circle class="s2" cx="379.9" cy="156.7" r="3.4"/></g><g class="mark"><title>rate 0.09, step 12: (3.22, 0.0687), loss 5.25</title><circle class="s2" cx="366.0" cy="144.6" r="3.4"/></g><g class="mark"><title>rate 0.09, step 13: (2.93, -0.055), loss 4.34</title><circle class="s2" cx="353.4" cy="154.3" r="3.4"/></g><g class="mark"><title>rate 0.09, step 14: (2.67, 0.044), loss 3.58</title><circle class="s2" cx="341.9" cy="146.5" r="3.4"/></g><g class="mark"><title>rate 0.09, step 15: (2.43, -0.0352), loss 2.97</title><circle class="s2" cx="331.5" cy="152.8" r="3.4"/></g><g class="mark"><title>rate 0.09, step 16: (2.21, 0.0281), loss 2.45</title><circle class="s2" cx="322.0" cy="147.8" r="3.4"/></g><g class="mark"><title>rate 0.09, step 17: (2.01, -0.0225), loss 2.03</title><circle class="s2" cx="313.3" cy="151.8" r="3.4"/></g><g class="mark"><title>rate 0.09, step 18: (1.83, 0.018), loss 1.68</title><circle class="s2" cx="305.5" cy="148.6" r="3.4"/></g><g class="mark"><title>rate 0.09, step 19: (1.67, -0.0144), loss 1.39</title><circle class="s2" cx="298.3" cy="151.1" r="3.4"/></g><g class="mark"><title>rate 0.09, step 20: (1.52, 0.0115), loss 1.15</title><circle class="s2" cx="291.8" cy="149.1" r="3.4"/></g><rect class="s2" x="142" y="12" width="12" height="12" rx="2"/><text class="t-note" x="160.0" y="23.0" text-anchor="start">rate 0.09</text><polyline class="l1" clip-path="url(#vm22234)" points="660.5,71.5 647.5,118.6 634.8,137.4 622.6,145.0 610.7,148.0 599.1,149.2 587.9,149.7 577.1,149.9 566.5,149.9 556.3,150.0 546.4,150.0 536.8,150.0 527.5,150.0 518.4,150.0 509.6,150.0 501.1,150.0 492.9,150.0 484.9,150.0 477.1,150.0 469.5,150.0 462.2,150.0"/><g class="mark"><title>rate 0.03, step 0: (10, 1), loss 60</title><circle class="s1" cx="660.5" cy="71.5" r="3.4"/></g><g class="mark"><title>rate 0.03, step 1: (9.7, 0.4), loss 48.6</title><circle class="s1" cx="647.5" cy="118.6" r="3.4"/></g><g class="mark"><title>rate 0.03, step 2: (9.41, 0.16), loss 44.5</title><circle class="s1" cx="634.8" cy="137.4" r="3.4"/></g><g class="mark"><title>rate 0.03, step 3: (9.13, 0.064), loss 41.7</title><circle class="s1" cx="622.6" cy="145.0" r="3.4"/></g><g class="mark"><title>rate 0.03, step 4: (8.85, 0.0256), loss 39.2</title><circle class="s1" cx="610.7" cy="148.0" r="3.4"/></g><g class="mark"><title>rate 0.03, step 5: (8.59, 0.0102), loss 36.9</title><circle class="s1" cx="599.1" cy="149.2" r="3.4"/></g><g class="mark"><title>rate 0.03, step 6: (8.33, 0.0041), loss 34.7</title><circle class="s1" cx="587.9" cy="149.7" r="3.4"/></g><g class="mark"><title>rate 0.03, step 7: (8.08, 0.00164), loss 32.6</title><circle class="s1" cx="577.1" cy="149.9" r="3.4"/></g><g class="mark"><title>rate 0.03, step 8: (7.84, 0.000655), loss 30.7</title><circle class="s1" cx="566.5" cy="149.9" r="3.4"/></g><g class="mark"><title>rate 0.03, step 9: (7.6, 0.000262), loss 28.9</title><circle class="s1" cx="556.3" cy="150.0" r="3.4"/></g><g class="mark"><title>rate 0.03, step 10: (7.37, 0.000105), loss 27.2</title><circle class="s1" cx="546.4" cy="150.0" r="3.4"/></g><g class="mark"><title>rate 0.03, step 11: (7.15, 4.19e-05), loss 25.6</title><circle class="s1" cx="536.8" cy="150.0" r="3.4"/></g><g class="mark"><title>rate 0.03, step 12: (6.94, 1.68e-05), loss 24.1</title><circle class="s1" cx="527.5" cy="150.0" r="3.4"/></g><g class="mark"><title>rate 0.03, step 13: (6.73, 6.71e-06), loss 22.6</title><circle class="s1" cx="518.4" cy="150.0" r="3.4"/></g><g class="mark"><title>rate 0.03, step 14: (6.53, 2.68e-06), loss 21.3</title><circle class="s1" cx="509.6" cy="150.0" r="3.4"/></g><g class="mark"><title>rate 0.03, step 15: (6.33, 1.07e-06), loss 20.1</title><circle class="s1" cx="501.1" cy="150.0" r="3.4"/></g><g class="mark"><title>rate 0.03, step 16: (6.14, 4.29e-07), loss 18.9</title><circle class="s1" cx="492.9" cy="150.0" r="3.4"/></g><g class="mark"><title>rate 0.03, step 17: (5.96, 1.72e-07), loss 17.8</title><circle class="s1" cx="484.9" cy="150.0" r="3.4"/></g><g class="mark"><title>rate 0.03, step 18: (5.78, 6.87e-08), loss 16.7</title><circle class="s1" cx="477.1" cy="150.0" r="3.4"/></g><g class="mark"><title>rate 0.03, step 19: (5.61, 2.75e-08), loss 15.7</title><circle class="s1" cx="469.5" cy="150.0" r="3.4"/></g><g class="mark"><title>rate 0.03, step 20: (5.44, 1.1e-08), loss 14.8</title><circle class="s1" cx="462.2" cy="150.0" r="3.4"/></g><rect class="s1" x="254.39999999999998" y="12" width="12" height="12" rx="2"/><text class="t-note" x="272.4" y="23.0" text-anchor="start">rate 0.03</text><circle class="s3 ring" cx="225.9" cy="150.0" r="6"/><text class="t-note" x="660.5" y="59.5" text-anchor="middle">start</text><text class="t-note" x="609.4" y="226.8" text-anchor="end">after step 1 with 0.09</text><text class="t-note" x="225.9" y="176.0" text-anchor="middle">lowest loss</text></svg><figcaption>The valley from above, with 20 steps for each learning rate. At 0.09 the path jumps across the valley while it creeps along it. At 0.03 it does not jump, but it is even slower along the floor. Both axes are weights. Each dotted oval joins points with the same loss, like a height line on a hiking map.</figcaption></figure>

| Learning rate | Steps until the loss stays below 0.01 |
|---|---|
| 0.05 | 84 |
| 0.09 | 46 |
| 0.0952 | **44** |
| 0.11 | never: it flies away |

No fixed learning rate does better than 44 steps here. The best one makes both factors equally large: $$1 - \eta = 20\eta - 1$$ gives $$\eta = 2/21 \approx 0.0952$$. Remember this valley and this number. Every optimizer on the next pages has to cross it.

<figure class="scene3d"><div class="scene3d-box" data-scene="opt_o1_rate"></div><figcaption>The same valley as a landscape, with one ball and real steps. Choose a learning rate. At 0.05 the ball drops to the floor and then creeps. At 0.09 it jumps from wall to wall. At 0.105 each jump to the side is longer than the last.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 720 320" role="img" aria-label="Share of new digits that are wrong after one pass, for eight learning rates: 0.0001: 91.2%, 0.001: 80.9%, 0.01: 21.8%, 0.03: 10.4%, 0.1: 6.8%, 0.3: 4.9%, 1: 5.7%, 3: 89.6%."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="270.0" x2="570" y2="270.0"/><text class="t-tick" x="56.0" y="274.0" text-anchor="end">0</text><line class="grid" x1="64" y1="211.0" x2="570" y2="211.0"/><text class="t-tick" x="56.0" y="215.0" text-anchor="end">25</text><line class="grid" x1="64" y1="152.0" x2="570" y2="152.0"/><text class="t-tick" x="56.0" y="156.0" text-anchor="end">50</text><line class="grid" x1="64" y1="93.0" x2="570" y2="93.0"/><text class="t-tick" x="56.0" y="97.0" text-anchor="end">75</text><line class="grid" x1="64" y1="34.0" x2="570" y2="34.0"/><text class="t-tick" x="56.0" y="38.0" text-anchor="end">100</text><text class="t-tick" x="64.0" y="290.0" text-anchor="middle">0.0001</text><text class="t-tick" x="177.0" y="290.0" text-anchor="middle">0.001</text><text class="t-tick" x="290.0" y="290.0" text-anchor="middle">0.01</text><text class="t-tick" x="344.0" y="290.0" text-anchor="middle">0.03</text><text class="t-tick" x="403.1" y="290.0" text-anchor="middle">0.1</text><text class="t-tick" x="457.0" y="290.0" text-anchor="middle">0.3</text><text class="t-tick" x="516.1" y="290.0" text-anchor="middle">1</text><text class="t-tick" x="570.0" y="290.0" text-anchor="middle">3</text><line class="axis" x1="64" y1="270" x2="570" y2="270"/><polyline class="l2" points="64.0,54.7 177.0,79.0 290.0,218.5 344.0,245.5 403.1,254.0 457.0,258.5 516.1,256.6 570.0,58.6"/><g class="mark"><title>SGD, learning rate 0.0001: 91.2</title><circle class="s2 ring" cx="64.0" cy="54.7" r="5"/></g><g class="mark"><title>SGD, learning rate 0.001: 80.9</title><circle class="s2 ring" cx="177.0" cy="79.0" r="5"/></g><g class="mark"><title>SGD, learning rate 0.01: 21.8</title><circle class="s2 ring" cx="290.0" cy="218.5" r="5"/></g><g class="mark"><title>SGD, learning rate 0.03: 10.4</title><circle class="s2 ring" cx="344.0" cy="245.5" r="5"/></g><g class="mark"><title>SGD, learning rate 0.1: 6.8</title><circle class="s2 ring" cx="403.1" cy="254.0" r="5"/></g><g class="mark"><title>SGD, learning rate 0.3: 4.86</title><circle class="s2 ring" cx="457.0" cy="258.5" r="5"/></g><g class="mark"><title>SGD, learning rate 1: 5.67</title><circle class="s2 ring" cx="516.1" cy="256.6" r="5"/></g><g class="mark"><title>SGD, learning rate 3: 89.6</title><circle class="s2 ring" cx="570.0" cy="58.6" r="5"/></g><rect class="s2" x="588" y="38" width="10" height="10" rx="2"/><text class="t-note" x="604.0" y="47.0" text-anchor="start">SGD</text><text class="t-note" x="457.0" y="244.5" text-anchor="middle">4.86</text><text class="t-tick" x="317.0" y="310.0" text-anchor="middle">learning rate (equal distances are equal factors)</text><text class="t-tick" x="14.0" y="20.0" text-anchor="start">% of new digits wrong</text></svg><figcaption>One pass over the digits with eight learning rates. Too small and it has hardly started. Too large and it learns nothing. Mean of 3 runs each.</figcaption></figure>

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

