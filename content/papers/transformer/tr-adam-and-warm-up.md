---
title: "Adam and the Warm-Up: How Far to Move"
description: "Every weight gets its own step size, and the speed of all of them rises and then falls. Both rules by hand, in code and against PyTorch."
part: 5.2
covers: "§5.3, Equation 3"
date: 2026-10-18
tags: [transformer, attention, training, adam, learning-rate, label-smoothing, dropout]
---

You ride a new bicycle down a hill for the first time. You start slowly, because you do not know the brakes yet. Then you let it run, and near the end you slow down.

Training a network is such a ride. After each batch, a **gradient** tells every weight which way reduces the error. It does not say how far to go. The paper uses two rules for that. **Adam** sets the step of each weight, and a **schedule** sets the speed of all of them. This page works out both with small numbers.

## The optimizer: Adam {§5.3}

> [!PAPER] · §5.3
> [![The first sentence of Section 5.3: the Adam optimizer with beta1 = 0.9, beta2 = 0.98 and epsilon = 10 to the minus 9](/img/papers/transformer/p5-adam.png)](/img/papers/transformer/p5-adam.png)
>
> **What it says:** "We used the Adam optimizer with β1 = 0.9, β2 = 0.98 and ϵ = 10⁻⁹."
>
> **What it means:**
>
> The gradient tells each weight which way is downhill. Plain gradient descent takes a step of the same scale for every weight: learning rate × gradient. That is a problem when some weights get huge gradients and others get tiny ones. One learning rate is too large for the first group and too small for the second.
>
> Adam gives each weight its own step size. It keeps two running averages for each weight: the mean of its recent gradients, and the mean of their squares. It divides the first by the square root of the second. A weight with steady large gradients and a weight with steady small gradients then both move by about one learning rate per step.
>
> The paper changes two of Adam's usual settings. Most code uses β2 = 0.999 and ϵ = 10⁻⁸; the paper uses 0.98 and 10⁻⁹. A test on this page shows why β2 matters.

> [!DEFINITION] Learning rate
> The number that scales each weight update. Too small, and training is slow. Too large, and the updates overshoot and the loss jumps up or becomes "NaN" (not a number). Most training runs change the learning rate over time; that plan is the learning-rate schedule.

Here are the Adam rules for one weight θ with gradient g at step t:

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2
$$

$$
\hat m_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^t}, \qquad \theta_t = \theta_{t-1} - \text{lr}\cdot\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
$$

Read it left to right. The first line keeps two running means: $$m_t$$ for the gradient and $$v_t$$ for its square. The numbers $$\beta_1$$ and $$\beta_2$$ say how much of the old average to keep at each step. Both averages start at 0, so they are too small at first; dividing by $$1-\beta^t$$ corrects this ("bias correction"). The update divides the mean by the root of the mean square. $$\epsilon$$ only guards against a division by zero.

<figure class="fig sketch"><svg viewBox="0 0 600 370" role="img" aria-label="Adam keeps two running means of the gradient: its direction and its size. The step is the first divided by the root of the second."><path class="sk-f0" d="M26 122L130 122Q142 122 142 134L142 194Q142 206 130 206L26 206Q14 206 14 194L14 134Q14 122 26 122Z"/><path class="sk-l0" d="M23.8 120.6 C48.7 123, 67.7 122.7, 128.3 120.6 M25.4 121.8 C61.3 123, 99.4 123, 129.9 121.2 M130 122 C137.1 120.6, 141.7 125.7, 142.5 135.7 M130.7 122.6 C140.4 121.5, 142.5 125.7, 142.7 136.2 M142 135.9 C142.7 154.4, 143.3 171.2, 141.6 196 M141.3 134.1 C140.8 150.6, 142.1 165.5, 142.4 194.9 M142 194 C140.6 201.7, 137.1 205.9, 128.7 208.2 M143.3 194.6 C140.9 200.7, 135.5 207, 127.7 203.7 M130.2 205.5 C93.1 207.5, 52.5 205.8, 28.2 207.3 M129 207 C105.2 205.6, 79.2 206, 27 205.8 M26 206 C19.6 207.8, 16 201.5, 12.3 192.6 M27.5 204.3 C18.5 208.1, 13 203.1, 16.3 195.2 M13.6 195.7 C16.1 172.3, 15.7 156.1, 14.4 135.3 M13.5 192.9 C13.1 171, 13.6 149.9, 14.3 134.6 M14 134 C14.7 127.7, 18.5 120.4, 27.3 120 M14.8 135.6 C15.5 125.3, 18.8 122.8, 27.6 123.7 M26 122 C26 122, 26 122, 26 122 M26 122 C26 122, 26 122, 26 122"/><text class="sk-t sk-b" x="78" y="158" font-size="20" text-anchor="middle">gradient</text><text class="sk-t sk-cq" x="78" y="183.6" font-size="19.5" text-anchor="middle">now</text><path class="sk-f1" d="M208 32L398 32Q410 32 410 44L410 128Q410 140 398 140L208 140Q196 140 196 128L196 44Q196 32 208 32Z"/><path class="sk-l1" d="M208.9 33.9 C245.4 29.7, 285.7 30.6, 397.6 33.3 M207.8 31 C279 30.3, 348.6 31.9, 398.4 30.9 M398 32 C407.8 30.1, 410 34.7, 410.9 42.5 M397.8 32.4 C404.8 33.2, 408.8 36.7, 411.1 45.4 M410.3 42.1 C409 64.6, 410.3 84.6, 408 130 M410.3 44.3 C410.2 63, 409.5 80.1, 409 127.9 M410 128 C410.7 134, 404.6 142.1, 396.8 139.7 M411.1 126.5 C411.3 136.3, 405.7 140.1, 397.9 142 M396.6 140.4 C324.4 139.1, 249.5 140.9, 210.2 141.7 M398.6 141 C346.1 140.2, 291.9 139.8, 208 139.9 M208 140 C202.1 139.9, 198 133.9, 197.5 126.1 M206.3 138.4 C200.9 141.3, 195.9 136.9, 194.6 126.8 M194.6 126.5 C195.7 104.2, 196.5 78, 196.8 45.8 M196.2 127.5 C195.7 104.1, 195 81.1, 195.9 43.2 M196 44 C197.1 33.8, 201.6 31.1, 206.6 31.9 M197.2 44.9 C197.4 34.1, 199.1 30.4, 208 31.5 M208 32 C208 32, 208 32, 208 32 M208 32 C208 32, 208 32, 208 32"/><text class="sk-t sk-b" x="303" y="67.2" font-size="20" text-anchor="middle">mean m</text><text class="sk-t sk-cq" x="303" y="92.8" font-size="19.5" text-anchor="middle">which way</text><text class="sk-t sk-cq" x="303" y="118.4" font-size="19.5" text-anchor="middle">was it lately?</text><path class="sk-f2" d="M208 190L398 190Q410 190 410 202L410 286Q410 298 398 298L208 298Q196 298 196 286L196 202Q196 190 208 190Z"/><path class="sk-l2" d="M207.7 190.7 C247.2 188.8, 282.9 190.9, 398.9 189.5 M208.2 190.4 C282.5 189.5, 357.9 190.5, 398.9 190.9 M398 190 C406.1 192, 410.3 196.1, 411.3 201.7 M397 190.1 C406.2 187.9, 412.1 195.7, 411.6 202.7 M410.6 200.7 C411.4 232.2, 409.1 264.7, 410.8 288 M409 202.5 C409.7 233.7, 409.1 265.7, 409.9 284.9 M410 286 C408.3 294.8, 404.2 297.8, 396.9 299.6 M411 286.8 C408.6 295.9, 407.9 297.2, 400.1 299.3 M399.5 299.3 C357.1 299, 317.2 299.9, 210.2 295.8 M398 299 C339.7 297.1, 280.4 297.9, 207.1 298.1 M208 298 C198.3 296, 198 294.6, 196.4 288 M207.4 296.4 C201.4 298.5, 196.8 294.7, 196.1 287.5 M197.9 285.7 C193.3 263.6, 195.3 244.3, 197.2 199.9 M196.9 286.2 C196.5 253.2, 196.8 220.5, 195.5 202.1 M196 202 C197.5 192.4, 198.2 189.8, 208.4 191.8 M197.7 202.2 C197.2 196, 202.5 191.1, 206.4 192.2 M208 190 C208 190, 208 190, 208 190 M208 190 C208 190, 208 190, 208 190"/><text class="sk-t sk-b" x="303" y="225.2" font-size="20" text-anchor="middle">mean v</text><text class="sk-t sk-cq" x="303" y="250.8" font-size="19.5" text-anchor="middle">how large</text><text class="sk-t sk-cq" x="303" y="276.4" font-size="19.5" text-anchor="middle">was it lately?</text><path class="sk-l1" d="M144.4 149.6 C153 142.4, 163.6 131.3, 187.9 102.1 M146.6 149.6 C154.3 138.8, 164.2 128.4, 189.1 100.6"/><path class="sk-l1" d="M190.6 99.5 C189.8 102.9, 189.9 105.5, 187.4 112.9 M190.3 100.4 C189.7 103.4, 189.2 106.3, 187.5 112.9"/><path class="sk-l1" d="M190.1 100.6 C186.8 100.7, 184.7 102, 177.8 103.4 M189.7 100.1 C186.9 101.3, 183.7 102, 177.6 103.9"/><path class="sk-l2" d="M145.1 178.6 C154.1 187.5, 163.8 200.9, 191.9 233.2 M145.5 177.4 C157.2 193.9, 168.8 207.3, 190.5 231.8"/><path class="sk-l2" d="M189.2 231.8 C188.2 230.4, 184.4 230.9, 177.3 227.4 M190 232.3 C186 230.8, 182.8 229.4, 178.1 227.4"/><path class="sk-l2" d="M190.3 231.4 C189.4 230, 189.1 226.1, 188.2 219.9 M190.1 232 C189.6 228, 188.5 223.6, 187.9 218.9"/><path class="sk-f3" d="M474 110L574 110Q586 110 586 122L586 206Q586 218 574 218L474 218Q462 218 462 206L462 122Q462 110 474 110Z"/><path class="sk-l3 sk-hatch" d="M465.1 112.8 C465.1 112.8, 465.1 112.8, 465.1 112.8 M465.1 112.8 C465.1 112.8, 465.1 112.8, 465.1 112.8 M464.3 126.9 C469.1 122.8, 472.8 120.7, 476.4 112.5 M465 126.9 C466.9 124.6, 470.2 120.1, 478.1 112.7 M465.2 140.1 C471.8 136.1, 474.6 128.3, 489.2 112.8 M464.6 140.9 C472.7 130.3, 482.9 120.2, 488 113.3 M465.6 156 C477.3 138.8, 491 124.2, 500.2 112.8 M465.9 154.6 C477.3 141.9, 488.1 127.4, 501.1 112.8 M465.9 170 C476.6 157.5, 484.9 142.1, 510.7 111.1 M465 167.4 C475.8 156.2, 488.6 142.6, 512.5 112.3 M464.4 183.6 C481.3 164.1, 500.9 142.8, 526 115 M465.8 181.9 C481.6 162.9, 497.6 144.7, 524.1 112.5 M465 196.9 C478.4 180.7, 497 160.9, 536.2 111.2 M465.7 194.9 C487.5 170.8, 507.2 146.4, 535.8 111.8 M465 207.2 C483.8 186.8, 501.3 164, 549.8 111.4 M464.4 209.5 C489.5 182.3, 513.4 153.6, 548.6 112.7 M471.1 213.4 C490.7 194.2, 507.4 172.4, 561.5 114.4 M471 214.3 C498.8 184.2, 525.3 153.7, 559.7 112.6 M484.7 216.5 C509.8 186, 533.6 158.1, 571.3 112.8 M484.2 214.6 C514.9 180.3, 546.3 142.7, 572.4 114.1 M494.1 213.3 C519.5 183.6, 548.1 153, 583 112.8 M496.5 215.4 C518.4 191.2, 539.9 166, 583.2 113.8 M507.9 213.5 C530.2 188.6, 554.5 159.3, 583.6 129.3 M508.6 213.8 C524.5 193, 542.5 173.9, 584.9 127 M517.7 217.3 C545 187.6, 566.6 158.9, 585.5 139.6 M519 215.7 C536.3 194.4, 555.2 174.1, 583.5 141.9 M530.3 213.3 C545.7 200.9, 559.4 183.9, 581.8 154.1 M531.6 214.7 C545.3 200.6, 559.9 183.2, 582.6 155.3 M544.9 215.1 C556.9 196.1, 575.9 178.1, 583.5 169.5 M544 216.2 C555 200.5, 567.9 186.5, 583.8 168.5 M554.7 214.8 C561.9 205.8, 567.1 199.6, 585.1 180.8 M554.4 216 C565.1 204.5, 573.2 192.8, 583 182.2 M567.1 216.6 C569.5 212.1, 577 204.4, 583 198.1 M566.5 215.8 C569.8 210, 573.9 207.8, 584 196.1 M579.9 214.8 C580.2 213.1, 580.9 213.2, 583.8 208.8 M579.1 214.5 C581.3 213.2, 582.9 211.2, 583.9 209.7"/><path class="sk-l3" d="M472.4 110.4 C492.4 110.5, 512.3 109.2, 572.4 108.5 M475.1 110.5 C509.7 110.7, 546 111, 574.1 110.9 M574 110 C581.7 107.9, 584.1 112.5, 585.9 122.3 M575 108.3 C583.5 111.6, 584.4 113.9, 586.1 121.5 M584.6 120.9 C587.5 141.3, 586.4 155.9, 587 207.8 M586.4 121.7 C585.9 154.7, 586.8 189.3, 586 205.9 M586 206 C587.1 215.1, 581 217.7, 573.9 217 M585.9 207.6 C588.4 213.7, 581 219.8, 573.4 218.9 M571.9 217.4 C555.8 218.4, 535.1 216.7, 476.1 219.8 M573.4 218.9 C535.6 217.9, 497.3 218.2, 474.2 219.1 M474 218 C464.2 218, 463.7 214.7, 461.7 203.9 M473.9 217 C465.7 217.3, 460.2 213.1, 463.2 203.8 M460.3 206.3 C462.3 178.7, 460.7 145.7, 461.8 123.9 M462 206.8 C462.3 184, 461.9 159.7, 462.4 122.5 M462 122 C462.5 112.5, 468 111.1, 475.3 109.4 M462.7 120.9 C462.1 111.6, 465.1 112, 474.9 109.2 M474 110 C474 110, 474 110, 474 110 M474 110 C474 110, 474 110, 474 110"/><text class="sk-t sk-b" x="524" y="158" font-size="20" text-anchor="middle">step</text><text class="sk-t" x="524" y="183.6" font-size="20" text-anchor="middle">m ÷ √v</text><path class="sk-l1" d="M415.6 91.3 C423.1 100.5, 431.6 110.4, 457.7 143.2 M413.3 91.7 C432.5 110.4, 449 129.3, 458.6 142.6"/><path class="sk-l1" d="M458.1 141.3 C456.3 140.5, 453.6 140.1, 446 137.9 M457.9 141.6 C455.6 141, 452.8 140.6, 446 138.2"/><path class="sk-l1" d="M457.7 142.5 C457.3 139.9, 456.6 136.6, 454.9 129.9 M458 142.1 C457.3 138.8, 457.2 136.1, 455.4 129.2"/><path class="sk-l2" d="M411.8 242.3 C423.8 231.5, 431.5 219.9, 457.3 188.3 M414.4 241.5 C424.6 228.1, 436.2 214.8, 457.8 187.8"/><path class="sk-l2" d="M458.3 187.7 C457.3 190.4, 458 193.1, 456.4 200.3 M458.3 188.3 C457.8 191.8, 457.4 195.1, 456.2 200.7"/><path class="sk-l2" d="M457.9 187.3 C455.8 188.5, 452.8 189.9, 446.4 192.8 M457.6 188 C454.5 189.6, 450.9 190.4, 446 192.1"/><text class="sk-t" x="300" y="350" font-size="20" text-anchor="middle">A weight with large gradients does not get a huge step.</text></svg><figcaption>In short: Adam remembers the direction of the gradient and its size, and divides one by the other.</figcaption></figure>

A worked step. Take lr = 0.001, start from $$m = v = 0$$, and let the first gradient be $$g = 0.5$$. Then $$m_1 = 0.1 \times 0.5 = 0.05$$ and $$v_1 = 0.02 \times 0.25 = 0.005$$. Bias correction gives $$\hat m = 0.05 / 0.1 = 0.5$$ and $$\hat v = 0.005 / 0.02 = 0.25$$. The step is $$0.001 \times 0.5 / \sqrt{0.25} = 0.001$$. Our script prints the same:

```text
gradient g = 0.5: m = 0.0500  v = 0.005000  m_hat = 0.5000  v_hat = 0.2500  step = 0.001000  new w = 0.999000
same first step with g = 50.0: step = 0.001000 (Adam steps do not grow with the gradient)
```

A gradient 100 times larger gives the same step. That is the point of Adam: the step size is set by the learning rate, not by the scale of the gradient.

Now β2. A running average with factor β remembers about $$1/(1-\beta)$$ steps. With 0.999, that is about 1,000 steps; with 0.98, about 50. We fed one weight a gradient of 1.0 for 200 steps, then a sudden jump to 10.0. We measured each step in units of the learning rate.

<figure class="fig"><svg viewBox="0 0 780 300" role="img" aria-label="The size of one Adam step, in units of the learning rate, when the gradient jumps from 1 to 10 at step 200. With beta2 = 0.98 the step grows to about 1.56 and is back near 1 by step 300. With beta2 = 0.999 it grows to about 2.76 and is still 1.34 at step 400."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="250.0" x2="540" y2="250.0"/><text class="t-tick" x="56.0" y="254.0" text-anchor="end">0</text><line class="grid" x1="64" y1="176.7" x2="540" y2="176.7"/><text class="t-tick" x="56.0" y="180.7" text-anchor="end">1</text><line class="grid" x1="64" y1="103.3" x2="540" y2="103.3"/><text class="t-tick" x="56.0" y="107.3" text-anchor="end">2</text><line class="grid" x1="64" y1="30.0" x2="540" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">3</text><text class="t-tick" x="64.0" y="270.0" text-anchor="middle">200</text><text class="t-tick" x="183.0" y="270.0" text-anchor="middle">250</text><text class="t-tick" x="302.0" y="270.0" text-anchor="middle">300</text><text class="t-tick" x="421.0" y="270.0" text-anchor="middle">350</text><text class="t-tick" x="540.0" y="270.0" text-anchor="middle">400</text><line class="axis" x1="64" y1="250" x2="540" y2="250"/><polyline class="l2" points="64.0,176.7 66.4,169.8 68.8,161.0 75.9,144.8 87.8,135.7 183.0,159.0 302.0,171.4 540.0,176.0"/><g class="mark"><title>β2 = 0.98 (paper), 200: 1.00</title><circle class="s2 ring" cx="64.0" cy="176.7" r="5"/></g><g class="mark"><title>β2 = 0.98 (paper), 201: 1.09</title><circle class="s2 ring" cx="66.4" cy="169.8" r="5"/></g><g class="mark"><title>β2 = 0.98 (paper), 202: 1.21</title><circle class="s2 ring" cx="68.8" cy="161.0" r="5"/></g><g class="mark"><title>β2 = 0.98 (paper), 205: 1.44</title><circle class="s2 ring" cx="75.9" cy="144.8" r="5"/></g><g class="mark"><title>β2 = 0.98 (paper), 210: 1.56</title><circle class="s2 ring" cx="87.8" cy="135.7" r="5"/></g><g class="mark"><title>β2 = 0.98 (paper), 250: 1.24</title><circle class="s2 ring" cx="183.0" cy="159.0" r="5"/></g><g class="mark"><title>β2 = 0.98 (paper), 300: 1.07</title><circle class="s2 ring" cx="302.0" cy="171.4" r="5"/></g><g class="mark"><title>β2 = 0.98 (paper), 400: 1.01</title><circle class="s2 ring" cx="540.0" cy="176.0" r="5"/></g><polyline class="l3" points="64.0,176.7 66.4,137.9 68.8,112.3 75.9,70.5 87.8,47.9 183.0,97.2 302.0,130.0 540.0,151.5"/><g class="mark"><title>β2 = 0.999 (common default), 200: 1.00</title><circle class="s3 ring" cx="64.0" cy="176.7" r="5"/></g><g class="mark"><title>β2 = 0.999 (common default), 201: 1.53</title><circle class="s3 ring" cx="66.4" cy="137.9" r="5"/></g><g class="mark"><title>β2 = 0.999 (common default), 202: 1.88</title><circle class="s3 ring" cx="68.8" cy="112.3" r="5"/></g><g class="mark"><title>β2 = 0.999 (common default), 205: 2.45</title><circle class="s3 ring" cx="75.9" cy="70.5" r="5"/></g><g class="mark"><title>β2 = 0.999 (common default), 210: 2.76</title><circle class="s3 ring" cx="87.8" cy="47.9" r="5"/></g><g class="mark"><title>β2 = 0.999 (common default), 250: 2.08</title><circle class="s3 ring" cx="183.0" cy="97.2" r="5"/></g><g class="mark"><title>β2 = 0.999 (common default), 300: 1.64</title><circle class="s3 ring" cx="302.0" cy="130.0" r="5"/></g><g class="mark"><title>β2 = 0.999 (common default), 400: 1.34</title><circle class="s3 ring" cx="540.0" cy="151.5" r="5"/></g><line class="grid" x1="546.0" y1="151.5" x2="556.0" y2="151.5"/><rect class="s3" x="560.0" y="146.5" width="10" height="10" rx="2"/><text class="t-note" x="576.0" y="155.5" text-anchor="start">β2 = 0.999 (common default): 1.34</text><line class="grid" x1="546.0" y1="176.0" x2="556.0" y2="176.0"/><rect class="s2" x="560.0" y="171.0" width="10" height="10" rx="2"/><text class="t-note" x="576.0" y="180.0" text-anchor="start">β2 = 0.98 (paper): 1.01</text><text class="t-tick" x="302.0" y="290.0" text-anchor="middle">training step</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">step size ÷ learning rate</text></svg><figcaption>After step 200 the gradient jumps from 1 to 10, and the Adam step grows for a while. The drawing uses eight chosen steps. With the paper's β2 = 0.98, the step is 1.56 learning rates at step 210 and back to 1.07 by step 300. With β2 = 0.999, it is 2.76 at step 210 and still 1.34 at step 400.</figcaption></figure>

With 0.999, the mean of squares still remembers the small old gradients. So it is too small, and the step grows to almost three learning rates. We also looked at every step: the true peaks are 2.786 at step 213, and 1.568 at step 212 for 0.98.

Why about 2.8 and not 10? The new large gradient enters both averages. The mean in the numerator moves to 10 within a few dozen steps, because $$\beta_1 = 0.9$$ remembers only about 10 steps. The mean of squares in the denominator follows more slowly. Until it arrives, the quotient is larger than 1.

With 0.98, the memory is short and the step stays near its normal size. In a Transformer, gradient sizes change fast early in training, so a short memory keeps the steps under control. The paper does not give this reason in words; this test shows the effect.

### Adam in code

**Method 1: from scratch.** Here is Adam as a small class. It keeps one $$m$$ and one $$v$$ for every weight, with the same shape as the weight. Each line of `step` is one piece of the two equations.

```python
class AdamByHand:
    """Adam, Section 5.3 of the paper, written out. One m and one v for every weight."""
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.98, eps=1e-9):
        self.params = list(params)
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = [torch.zeros_like(p) for p in self.params]   # running mean of the gradient
        self.v = [torch.zeros_like(p) for p in self.params]   # running mean of the squared gradient
        self.t = 0                                             # step counter

    @torch.no_grad()
    def step(self):
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            m.mul_(self.beta1).add_((1 - self.beta1) * g)          # m = b1 m + (1 - b1) g
            v.mul_(self.beta2).add_((1 - self.beta2) * g * g)      # v = b2 v + (1 - b2) g^2
            m_hat = m / (1 - self.beta1 ** self.t)                 # bias correction: m and v start at 0
            v_hat = v / (1 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (v_hat.sqrt() + self.eps)       # the step
```

The `@torch.no_grad()` line tells PyTorch that the update itself is not part of the model. The trailing underscore in `mul_` and `add_` means "change this tensor in place", so `m` and `v` keep their memory from step to step.

**Method 2: with the library.** PyTorch's Adam takes the paper's numbers as arguments: `torch.optim.Adam(params, lr=1e-3, betas=(0.9, 0.98), eps=1e-9)`. We made two copies of one 4 × 3 weight matrix. Our class trained the first copy and PyTorch trained the second, on the same loss, for five steps.

```python
A = nn.Parameter(W0.clone())             # copy 1, trained by our Adam
B = nn.Parameter(W0.clone())             # copy 2, trained by PyTorch's Adam
ours = AdamByHand([A], lr=1e-3)
lib = torch.optim.Adam([B], lr=1e-3, betas=(0.9, 0.98), eps=1e-9)
for t in range(1, 6):
    for P, o in ((A, ours), (B, lib)):
        P.grad = None
        loss = ((X @ P - Y) ** 2).mean()  # the same loss for both copies
        loss.backward()
        o.step()
```

```text
step 1: loss 3.714999   max |A - B| = 0.0e+00   mean |change of a weight| = 0.001000
step 2: loss 3.708678   max |A - B| = 0.0e+00   mean |change of a weight| = 0.002000
step 3: loss 3.702367   max |A - B| = 0.0e+00   mean |change of a weight| = 0.003000
step 4: loss 3.696066   max |A - B| = 0.0e+00   mean |change of a weight| = 0.004000
step 5: loss 3.689773   max |A - B| = 0.0e+00   mean |change of a weight| = 0.004999
```

The two copies are identical to the last bit after every step. Look at the last column too. After step $$t$$, the mean change of a weight is $$t \times 0.001$$: one learning rate per step. The twelve weights have gradients of very different sizes, and Adam still gives them steps of almost the same size. That is the property of the worked example, now on a real matrix.

It holds here because each gradient changes little in five steps. When a gradient changes its sign often, its mean is small, and so is the step.

## The warm-up schedule {§5.3, Eq. 3}

> [!PAPER] · §5.3 · Eq. 3
> [![Equation 3 of the paper, lrate = d_model to the minus 0.5 times the minimum of step_num to the minus 0.5 and step_num times warmup_steps to the minus 1.5, followed by the sentence that it increases the learning rate linearly for the first warmup_steps steps and then decreases it with the inverse square root of the step number, with warmup_steps = 4000](/img/papers/transformer/p5-eq3.png)](/img/papers/transformer/p5-eq3.png)
>
> **What it says:** "This corresponds to increasing the learning rate linearly for the first warmup_steps training steps, and decreasing it thereafter proportionally to the inverse square root of the step number. We used warmup_steps = 4000."
>
> **What it means:**
>
> Think of a new driver on an icy road. At the start they go slowly, because they do not yet know how the car responds. Once they have a feel for it, they speed up. Near the end of the trip they slow down again to park exactly. The schedule does the same: a slow start, a peak, then a long, gentle slow-down.
>
> Why a slow start? At step 1, the weights are random, and both of Adam's running averages start at 0. Its estimate of the gradient size comes from only a few steps, so it can be badly wrong. A large learning rate then makes large, wrong updates, and training can break before it begins. 4,000 small steps give Adam time to learn the scale of the gradients.
>
> Why the slow-down? Late in training, the model is near a good solution. Large steps would make it jump around that point. Smaller steps let it settle in. The square root makes the fall gentle: at four times the step number, the rate is half as large.

Here is Eq. 3 in standard notation, with $$s$$ for the step number and $$w$$ for the number of warm-up steps:

$$
\text{lr}(s) = d_{\text{model}}^{-0.5}\cdot\min\!\left(s^{-0.5},\; s\cdot w^{-1.5}\right)
$$

Read it from the right. The second term in the brackets, $$s \cdot w^{-1.5}$$, grows in a straight line with $$s$$. The first term, $$s^{-0.5}$$, falls with the step number. The min picks the smaller one, so the rate first rises with the line and then follows the falling curve. The two terms are equal at the peak, $$s = w$$, where both are $$w^{-0.5}$$. The factor $$d_{\text{model}}^{-0.5}$$ in front sets the overall height: a wider model gets a lower rate.

A worked example for the base model, $$d_{\text{model}} = 512$$ and $$w = 4000$$. The front factor is $$512^{-0.5} = 0.04419$$. At the peak, $$4000^{-0.5} = 0.01581$$, so the rate is $$0.04419 \times 0.01581 = 0.000699$$. At step 1,000, the line gives $$1000 \times 4000^{-1.5} = 0.00395$$, so the rate is $$0.000175$$, a quarter of the peak. At step 16,000, four times the peak step, the rate is $$0.04419 \times 16000^{-0.5} = 0.000349$$, half the peak.

```text
step   1,000: d=512 -> 0.0001747   d=1024 -> 0.0001235
step   4,000: d=512 -> 0.0006988   d=1024 -> 0.0004941
step  16,000: d=512 -> 0.0003494   d=1024 -> 0.0002471
step 100,000: d=512 -> 0.0001398   d=1024 -> 0.0000988
step 300,000: d=512 -> 0.0000807   d=1024 -> 0.0000571
```

<figure class="fig"><svg viewBox="0 0 780 320" role="img" aria-label="The learning rate of Eq. 3 over the first 20,000 steps. It rises in a straight line to 7.0 in units of 0.0001 at step 4,000 for d_model 512, and to 4.9 for d_model 1024, then falls with one over the square root of the step."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="270.0" x2="580" y2="270.0"/><text class="t-tick" x="56.0" y="274.0" text-anchor="end">0</text><line class="grid" x1="64" y1="210.0" x2="580" y2="210.0"/><text class="t-tick" x="56.0" y="214.0" text-anchor="end">2</text><line class="grid" x1="64" y1="150.0" x2="580" y2="150.0"/><text class="t-tick" x="56.0" y="154.0" text-anchor="end">4</text><line class="grid" x1="64" y1="90.0" x2="580" y2="90.0"/><text class="t-tick" x="56.0" y="94.0" text-anchor="end">6</text><line class="grid" x1="64" y1="30.0" x2="580" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">8</text><text class="t-tick" x="64.0" y="290.0" text-anchor="middle">0</text><text class="t-tick" x="167.2" y="290.0" text-anchor="middle">4,000</text><text class="t-tick" x="270.4" y="290.0" text-anchor="middle">8,000</text><text class="t-tick" x="373.6" y="290.0" text-anchor="middle">12,000</text><text class="t-tick" x="476.8" y="290.0" text-anchor="middle">16,000</text><text class="t-tick" x="580.0" y="290.0" text-anchor="middle">20,000</text><line class="axis" x1="64" y1="270" x2="580" y2="270"/><polyline class="l2" points="64.0,270.0 76.9,243.8 89.8,217.6 102.7,191.4 115.6,165.2 128.5,139.0 141.4,112.8 154.3,86.6 167.2,60.4 180.1,72.4 193.0,82.5 205.9,91.2 218.8,98.8 231.7,105.6 244.6,111.5 257.5,116.9 270.4,121.8 283.3,126.2 296.2,130.2 309.1,134.0 322.0,137.4 334.9,140.6 347.8,143.6 360.7,146.4 373.6,149.0 386.5,151.4 399.4,153.7 412.3,155.9 425.2,157.9 438.1,159.9 451.0,161.7 463.9,163.5 476.8,165.2 489.7,166.8 502.6,168.3 515.5,169.8 528.4,171.2 541.3,172.5 554.2,173.8 567.1,175.1 580.0,176.2"/><g class="mark"><title>d_model 512 (base), 0: 0</title><circle class="s2 ring" cx="64.0" cy="270.0" r="5"/></g><g class="mark"><title>d_model 512 (base), 500: 0.9</title><circle class="s2 ring" cx="76.9" cy="243.8" r="5"/></g><g class="mark"><title>d_model 512 (base), 1,000: 1.7</title><circle class="s2 ring" cx="89.8" cy="217.6" r="5"/></g><g class="mark"><title>d_model 512 (base), 1,500: 2.6</title><circle class="s2 ring" cx="102.7" cy="191.4" r="5"/></g><g class="mark"><title>d_model 512 (base), 2,000: 3.5</title><circle class="s2 ring" cx="115.6" cy="165.2" r="5"/></g><g class="mark"><title>d_model 512 (base), 2,500: 4.4</title><circle class="s2 ring" cx="128.5" cy="139.0" r="5"/></g><g class="mark"><title>d_model 512 (base), 3,000: 5.2</title><circle class="s2 ring" cx="141.4" cy="112.8" r="5"/></g><g class="mark"><title>d_model 512 (base), 3,500: 6.1</title><circle class="s2 ring" cx="154.3" cy="86.6" r="5"/></g><g class="mark"><title>d_model 512 (base), 4,000: 7.0</title><circle class="s2 ring" cx="167.2" cy="60.4" r="5"/></g><g class="mark"><title>d_model 512 (base), 4,500: 6.6</title><circle class="s2 ring" cx="180.1" cy="72.4" r="5"/></g><g class="mark"><title>d_model 512 (base), 5,000: 6.2</title><circle class="s2 ring" cx="193.0" cy="82.5" r="5"/></g><g class="mark"><title>d_model 512 (base), 5,500: 6.0</title><circle class="s2 ring" cx="205.9" cy="91.2" r="5"/></g><g class="mark"><title>d_model 512 (base), 6,000: 5.7</title><circle class="s2 ring" cx="218.8" cy="98.8" r="5"/></g><g class="mark"><title>d_model 512 (base), 6,500: 5.5</title><circle class="s2 ring" cx="231.7" cy="105.6" r="5"/></g><g class="mark"><title>d_model 512 (base), 7,000: 5.3</title><circle class="s2 ring" cx="244.6" cy="111.5" r="5"/></g><g class="mark"><title>d_model 512 (base), 7,500: 5.1</title><circle class="s2 ring" cx="257.5" cy="116.9" r="5"/></g><g class="mark"><title>d_model 512 (base), 8,000: 4.9</title><circle class="s2 ring" cx="270.4" cy="121.8" r="5"/></g><g class="mark"><title>d_model 512 (base), 8,500: 4.8</title><circle class="s2 ring" cx="283.3" cy="126.2" r="5"/></g><g class="mark"><title>d_model 512 (base), 9,000: 4.7</title><circle class="s2 ring" cx="296.2" cy="130.2" r="5"/></g><g class="mark"><title>d_model 512 (base), 9,500: 4.5</title><circle class="s2 ring" cx="309.1" cy="134.0" r="5"/></g><g class="mark"><title>d_model 512 (base), 10,000: 4.4</title><circle class="s2 ring" cx="322.0" cy="137.4" r="5"/></g><g class="mark"><title>d_model 512 (base), 10,500: 4.3</title><circle class="s2 ring" cx="334.9" cy="140.6" r="5"/></g><g class="mark"><title>d_model 512 (base), 11,000: 4.2</title><circle class="s2 ring" cx="347.8" cy="143.6" r="5"/></g><g class="mark"><title>d_model 512 (base), 11,500: 4.1</title><circle class="s2 ring" cx="360.7" cy="146.4" r="5"/></g><g class="mark"><title>d_model 512 (base), 12,000: 4.0</title><circle class="s2 ring" cx="373.6" cy="149.0" r="5"/></g><g class="mark"><title>d_model 512 (base), 12,500: 4.0</title><circle class="s2 ring" cx="386.5" cy="151.4" r="5"/></g><g class="mark"><title>d_model 512 (base), 13,000: 3.9</title><circle class="s2 ring" cx="399.4" cy="153.7" r="5"/></g><g class="mark"><title>d_model 512 (base), 13,500: 3.8</title><circle class="s2 ring" cx="412.3" cy="155.9" r="5"/></g><g class="mark"><title>d_model 512 (base), 14,000: 3.7</title><circle class="s2 ring" cx="425.2" cy="157.9" r="5"/></g><g class="mark"><title>d_model 512 (base), 14,500: 3.7</title><circle class="s2 ring" cx="438.1" cy="159.9" r="5"/></g><g class="mark"><title>d_model 512 (base), 15,000: 3.6</title><circle class="s2 ring" cx="451.0" cy="161.7" r="5"/></g><g class="mark"><title>d_model 512 (base), 15,500: 3.5</title><circle class="s2 ring" cx="463.9" cy="163.5" r="5"/></g><g class="mark"><title>d_model 512 (base), 16,000: 3.5</title><circle class="s2 ring" cx="476.8" cy="165.2" r="5"/></g><g class="mark"><title>d_model 512 (base), 16,500: 3.4</title><circle class="s2 ring" cx="489.7" cy="166.8" r="5"/></g><g class="mark"><title>d_model 512 (base), 17,000: 3.4</title><circle class="s2 ring" cx="502.6" cy="168.3" r="5"/></g><g class="mark"><title>d_model 512 (base), 17,500: 3.3</title><circle class="s2 ring" cx="515.5" cy="169.8" r="5"/></g><g class="mark"><title>d_model 512 (base), 18,000: 3.3</title><circle class="s2 ring" cx="528.4" cy="171.2" r="5"/></g><g class="mark"><title>d_model 512 (base), 18,500: 3.2</title><circle class="s2 ring" cx="541.3" cy="172.5" r="5"/></g><g class="mark"><title>d_model 512 (base), 19,000: 3.2</title><circle class="s2 ring" cx="554.2" cy="173.8" r="5"/></g><g class="mark"><title>d_model 512 (base), 19,500: 3.2</title><circle class="s2 ring" cx="567.1" cy="175.1" r="5"/></g><g class="mark"><title>d_model 512 (base), 20,000: 3.1</title><circle class="s2 ring" cx="580.0" cy="176.2" r="5"/></g><polyline class="l3" points="64.0,270.0 76.9,251.5 89.8,232.9 102.7,214.4 115.6,195.9 128.5,177.4 141.4,158.8 154.3,140.3 167.2,121.8 180.1,130.2 193.0,137.4 205.9,143.6 218.8,149.0 231.7,153.7 244.6,157.9 257.5,161.7 270.4,165.2 283.3,168.3 296.2,171.2 309.1,173.8 322.0,176.2 334.9,178.5 347.8,180.6 360.7,182.6 373.6,184.4 386.5,186.1 399.4,187.8 412.3,189.3 425.2,190.8 438.1,192.1 451.0,193.5 463.9,194.7 476.8,195.9 489.7,197.0 502.6,198.1 515.5,199.1 528.4,200.1 541.3,201.1 554.2,202.0 567.1,202.9 580.0,203.7"/><g class="mark"><title>d_model 1024 (big), 0: 0</title><circle class="s3 ring" cx="64.0" cy="270.0" r="5"/></g><g class="mark"><title>d_model 1024 (big), 500: 0.6</title><circle class="s3 ring" cx="76.9" cy="251.5" r="5"/></g><g class="mark"><title>d_model 1024 (big), 1,000: 1.2</title><circle class="s3 ring" cx="89.8" cy="232.9" r="5"/></g><g class="mark"><title>d_model 1024 (big), 1,500: 1.9</title><circle class="s3 ring" cx="102.7" cy="214.4" r="5"/></g><g class="mark"><title>d_model 1024 (big), 2,000: 2.5</title><circle class="s3 ring" cx="115.6" cy="195.9" r="5"/></g><g class="mark"><title>d_model 1024 (big), 2,500: 3.1</title><circle class="s3 ring" cx="128.5" cy="177.4" r="5"/></g><g class="mark"><title>d_model 1024 (big), 3,000: 3.7</title><circle class="s3 ring" cx="141.4" cy="158.8" r="5"/></g><g class="mark"><title>d_model 1024 (big), 3,500: 4.3</title><circle class="s3 ring" cx="154.3" cy="140.3" r="5"/></g><g class="mark"><title>d_model 1024 (big), 4,000: 4.9</title><circle class="s3 ring" cx="167.2" cy="121.8" r="5"/></g><g class="mark"><title>d_model 1024 (big), 4,500: 4.7</title><circle class="s3 ring" cx="180.1" cy="130.2" r="5"/></g><g class="mark"><title>d_model 1024 (big), 5,000: 4.4</title><circle class="s3 ring" cx="193.0" cy="137.4" r="5"/></g><g class="mark"><title>d_model 1024 (big), 5,500: 4.2</title><circle class="s3 ring" cx="205.9" cy="143.6" r="5"/></g><g class="mark"><title>d_model 1024 (big), 6,000: 4.0</title><circle class="s3 ring" cx="218.8" cy="149.0" r="5"/></g><g class="mark"><title>d_model 1024 (big), 6,500: 3.9</title><circle class="s3 ring" cx="231.7" cy="153.7" r="5"/></g><g class="mark"><title>d_model 1024 (big), 7,000: 3.7</title><circle class="s3 ring" cx="244.6" cy="157.9" r="5"/></g><g class="mark"><title>d_model 1024 (big), 7,500: 3.6</title><circle class="s3 ring" cx="257.5" cy="161.7" r="5"/></g><g class="mark"><title>d_model 1024 (big), 8,000: 3.5</title><circle class="s3 ring" cx="270.4" cy="165.2" r="5"/></g><g class="mark"><title>d_model 1024 (big), 8,500: 3.4</title><circle class="s3 ring" cx="283.3" cy="168.3" r="5"/></g><g class="mark"><title>d_model 1024 (big), 9,000: 3.3</title><circle class="s3 ring" cx="296.2" cy="171.2" r="5"/></g><g class="mark"><title>d_model 1024 (big), 9,500: 3.2</title><circle class="s3 ring" cx="309.1" cy="173.8" r="5"/></g><g class="mark"><title>d_model 1024 (big), 10,000: 3.1</title><circle class="s3 ring" cx="322.0" cy="176.2" r="5"/></g><g class="mark"><title>d_model 1024 (big), 10,500: 3.0</title><circle class="s3 ring" cx="334.9" cy="178.5" r="5"/></g><g class="mark"><title>d_model 1024 (big), 11,000: 3.0</title><circle class="s3 ring" cx="347.8" cy="180.6" r="5"/></g><g class="mark"><title>d_model 1024 (big), 11,500: 2.9</title><circle class="s3 ring" cx="360.7" cy="182.6" r="5"/></g><g class="mark"><title>d_model 1024 (big), 12,000: 2.9</title><circle class="s3 ring" cx="373.6" cy="184.4" r="5"/></g><g class="mark"><title>d_model 1024 (big), 12,500: 2.8</title><circle class="s3 ring" cx="386.5" cy="186.1" r="5"/></g><g class="mark"><title>d_model 1024 (big), 13,000: 2.7</title><circle class="s3 ring" cx="399.4" cy="187.8" r="5"/></g><g class="mark"><title>d_model 1024 (big), 13,500: 2.7</title><circle class="s3 ring" cx="412.3" cy="189.3" r="5"/></g><g class="mark"><title>d_model 1024 (big), 14,000: 2.6</title><circle class="s3 ring" cx="425.2" cy="190.8" r="5"/></g><g class="mark"><title>d_model 1024 (big), 14,500: 2.6</title><circle class="s3 ring" cx="438.1" cy="192.1" r="5"/></g><g class="mark"><title>d_model 1024 (big), 15,000: 2.6</title><circle class="s3 ring" cx="451.0" cy="193.5" r="5"/></g><g class="mark"><title>d_model 1024 (big), 15,500: 2.5</title><circle class="s3 ring" cx="463.9" cy="194.7" r="5"/></g><g class="mark"><title>d_model 1024 (big), 16,000: 2.5</title><circle class="s3 ring" cx="476.8" cy="195.9" r="5"/></g><g class="mark"><title>d_model 1024 (big), 16,500: 2.4</title><circle class="s3 ring" cx="489.7" cy="197.0" r="5"/></g><g class="mark"><title>d_model 1024 (big), 17,000: 2.4</title><circle class="s3 ring" cx="502.6" cy="198.1" r="5"/></g><g class="mark"><title>d_model 1024 (big), 17,500: 2.4</title><circle class="s3 ring" cx="515.5" cy="199.1" r="5"/></g><g class="mark"><title>d_model 1024 (big), 18,000: 2.3</title><circle class="s3 ring" cx="528.4" cy="200.1" r="5"/></g><g class="mark"><title>d_model 1024 (big), 18,500: 2.3</title><circle class="s3 ring" cx="541.3" cy="201.1" r="5"/></g><g class="mark"><title>d_model 1024 (big), 19,000: 2.3</title><circle class="s3 ring" cx="554.2" cy="202.0" r="5"/></g><g class="mark"><title>d_model 1024 (big), 19,500: 2.2</title><circle class="s3 ring" cx="567.1" cy="202.9" r="5"/></g><g class="mark"><title>d_model 1024 (big), 20,000: 2.2</title><circle class="s3 ring" cx="580.0" cy="203.7" r="5"/></g><line class="grid" x1="586.0" y1="176.2" x2="596.0" y2="176.2"/><rect class="s2" x="600.0" y="171.2" width="10" height="10" rx="2"/><text class="t-note" x="616.0" y="180.2" text-anchor="start">d_model 512 (base): 3.1</text><line class="grid" x1="586.0" y1="203.7" x2="596.0" y2="203.7"/><rect class="s3" x="600.0" y="198.7" width="10" height="10" rx="2"/><text class="t-note" x="616.0" y="207.7" text-anchor="start">d_model 1024 (big): 2.2</text><text class="t-tick" x="322.0" y="310.0" text-anchor="middle">training step</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">learning rate (× 0.0001)</text></svg><figcaption>The learning rate of Eq. 3 over the first 20,000 steps. Both curves rise in a straight line until step 4,000, then fall with one over the square root of the step. The base model (d_model = 512) peaks at 0.000699; the big model (d_model = 1024) peaks at 0.000494.</figcaption></figure>

At the last step of the base run, step 100,000, the rate is 0.000140, one fifth of the peak. The big model never uses a higher rate than 0.000494, because its front factor is $$1024^{-0.5} = 0.03125$$. The paper does not say why it ties the rate to $$d_{\text{model}}$$. A fair reading: wider layers sum more numbers in each product. So the same change to each weight moves the output more, and a smaller rate balances that.

Warm-up became a standard part of Transformer training after this paper. Later work by Xiong et al. (2020) gives one reason. In the paper's design, [layer normalization comes after the residual sum](tr-residual-connections-and-layer-norm.md) ("post-norm"). Such networks can fail without warm-up. Moving the normalization before each sub-layer ("pre-norm") makes training less sensitive to it.

### The schedule in code

**Method 1: from scratch.** Eq. 3 is one line of Python. We split it into its two terms, so each name matches a part of the formula.

```python
def lrate(step_num, d_model=512, warmup_steps=4000):
    """Eq. 3 of the paper. step_num starts at 1."""
    rise = step_num * warmup_steps ** -1.5      # straight line up during warm-up
    fall = step_num ** -0.5                     # 1 / sqrt(step) after warm-up
    return d_model ** -0.5 * min(rise, fall)    # the smaller of the two, scaled by the width
```

**Method 2: with the library.** PyTorch has a scheduler for any formula: `LambdaLR`. It multiplies the optimizer's learning rate by a function of the step. Two details make it match the paper. First, we give the optimizer `lr=1.0`, so the product is the value of our function. Second, `LambdaLR` counts from 0 and the paper counts from 1, so we shift by one.

```python
# Method 2: PyTorch. LambdaLR multiplies the optimizer's lr by f(k), where k counts calls of
# scheduler.step() and starts at 0. So we set lr = 1.0 and shift k by one: f(k) = lrate(k + 1).
w = nn.Parameter(torch.zeros(1))
opt = torch.optim.Adam([w], lr=1.0, betas=(0.9, 0.98), eps=1e-9)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda k: lrate(k + 1))

worst = 0.0
for step_num in range(1, 20001):
    lib = opt.param_groups[0]['lr']             # the lr that this step uses
    ours = lrate(step_num)
    worst = max(worst, abs(lib - ours))
    if step_num in (1, 1000, 4000, 16000):
        log(f'step {step_num:>6,}: by hand {ours:.7f}   LambdaLR {lib:.7f}')
    opt.step()                                  # (no gradient here; only the schedule matters)
    sched.step()
```

```text
step      1: by hand 0.0000002   LambdaLR 0.0000002
step  1,000: by hand 0.0001747   LambdaLR 0.0001747
step  4,000: by hand 0.0006988   LambdaLR 0.0006988
step 16,000: by hand 0.0003494   LambdaLR 0.0003494
max abs difference over 20,000 steps: 0.0e+00
```

The two agree at every one of the 20,000 steps. A common bug is to forget the shift. Then `LambdaLR` asks for step 0, and $$0^{-0.5}$$ is a division by zero. The order of the two calls matters too: `opt.step()` uses the current rate, and `sched.step()` then moves to the next one.

> [!TIP] Try it yourself
> What is the learning rate of the base model at step 2,000? And at step 64,000?
>
> <details><summary>Show the answer</summary>
>
> Step 2,000 is half of the warm-up, so the rate is half of the peak: 0.000349. Step 64,000 is 16 times the peak step. The rate falls by $$\sqrt{16} = 4$$, to 0.000175.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Adam divides the mean of the gradients by their typical size.** So a steady gradient moves its weight by about one learning rate per step, large or small.
> - **$$\beta_2 = 0.98$$ gives Adam a short memory,** about 50 steps. Its steps return to normal sooner after a jump.
> - **The learning rate rises for 4,000 steps** and then falls like $$1/\sqrt{\text{step}}$$. For the base model the peak is 0.000699.
> - **The warm-up protects the start,** when Adam knows little about the gradients.

## Check yourself

<details><summary>The first gradient is 50 in place of 0.5. Why is the first step the same?</summary>

After the correction, the mean is $$g$$ and the mean square is $$g^2$$. So the quotient is $$g/|g|$$. That is 1 for any positive gradient and −1 for any negative one, as long as it is much larger than $$\epsilon$$.

</details>

<details><summary>Why does Adam need the bias correction?</summary>

Both averages start at 0. Without the correction, they would be too small in the first steps.

</details>

<details><summary>Why does a wider model get a lower rate?</summary>

The paper does not say. A fair reading is that a wider layer adds up more numbers, so the same change of each weight moves the output more.

</details>

**Next:** the model can also learn too well, and [two kinds of noise prevent it](tr-dropout-and-label-smoothing.md).

## The paper and the code

`tx_part5.py` makes the curves. `tx_part5_code.py` holds `AdamByHand` and `lrate`. `tx_part5_checks.py` finds the true peaks.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §5.3 · [Adam](https://arxiv.org/abs/1412.6980) · [Xiong et al. 2020, on layer normalization and warm-up](https://arxiv.org/abs/2002.04745) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

