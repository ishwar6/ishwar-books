---
title: "Sophia: A Cheap Look at the Curvature"
description: "Adam divides by the size of the gradient. Sophia divides by the curvature, which tells how far the lowest point is, and clips the result. How to measure curvature without the full matrix, three steps by hand, a run, and why the claimed speed-up is disputed."
date: 2027-01-02
tags: [optimizers, deep-learning, large-batch, training]
series: "Optimizers from the Ground Up"
series_part: 13
motif: waves
accent: "#7c9cff"
---

Stand on a slope in thick fog. You feel how steep the ground is. Can you tell how far away the bottom is? No. A wide valley and a narrow one can have the same slope at your feet.

<figure class="fig sketch"><svg viewBox="0 0 600 350" role="img" aria-label="Two bowls. A wide bowl bends slowly and a narrow bowl bends fast. At the marked points both have the same slope, but the bottom is far away in the wide bowl and near in the narrow one."><path class="sk-l1 sk-thick" d="M21.5 87.2 C27.3 99.1, 44.3 139.4, 55.9 159.8 C67.5 180.2, 79.5 196.3, 91.1 209.6 C102.7 222.8, 114.1 232.3, 125.4 239.2 C136.8 246, 147.8 250.5, 159.4 250.5 C171 250.4, 183.4 245.8, 194.9 239 C206.4 232.1, 217.2 222.8, 228.5 209.4 C239.8 196, 251 178.9, 262.6 158.7 C274.3 138.4, 292.7 99.7, 298.6 87.9 M22.9 88.7 C29.1 100.4, 46.4 138.2, 57.7 158.6 C69 178.9, 79.2 197.1, 90.5 210.6 C101.8 224.1, 113.9 232.9, 125.6 239.6 C137.3 246.4, 149.5 250.9, 160.8 251 C172.1 251.1, 182 247.6, 193.3 240.5 C204.7 233.4, 216.9 222, 228.7 208.3 C240.5 194.6, 252.8 178.1, 264.2 158.3 C275.7 138.5, 291.9 101.4, 297.6 89.5"/><path class="sk-l2 sk-thick" d="M378.6 74.1 C381.9 86.9, 390.9 128.5, 396.8 150.6 C402.6 172.7, 407.8 191.9, 413.7 206.6 C419.6 221.3, 425.9 231.5, 432.1 238.8 C438.2 246.2, 444.7 250.6, 450.5 250.7 C456.4 250.8, 461.4 247, 467.2 239.4 C473.1 231.8, 479.6 220, 485.8 205.1 C492 190.3, 498.5 172.1, 504.5 150.4 C510.5 128.7, 518.7 87.6, 521.7 74.6 M377.8 73.5 C381.1 86.4, 390.6 129.7, 396.5 151.6 C402.3 173.6, 406.9 190.5, 412.9 205.2 C418.9 219.9, 426.2 231.9, 432.3 239.6 C438.4 247.3, 443.7 251.4, 449.7 251.3 C455.6 251.2, 461.8 246.3, 467.9 238.8 C474 231.4, 480.2 221.3, 486.2 206.5 C492.2 191.7, 497.8 172, 503.9 149.9 C510.1 127.8, 519.9 86.5, 523.1 74"/><circle class="sk-f3" cx="248" cy="184.176" r="10"/><path class="sk-l3" d="M249.2 174.3 C251.1 174.7, 254.2 175.7, 255.8 177.4 C257.3 179, 258.6 182, 258.5 184.2 C258.3 186.5, 256.5 189.4, 255 191.1 C253.6 192.7, 252.1 193.8, 250 194.3 C247.9 194.8, 244.2 194.9, 242.4 193.9 C240.7 192.9, 239.7 190.6, 239.3 188.4 C238.9 186.3, 239.4 183.4, 240 181.2 C240.7 179, 241.2 176.4, 243.2 175.3 C245.2 174.2, 250.4 174.7, 252 174.6 C253.7 174.5, 253.4 174.4, 253.2 174.6 M250.7 175.1 C252.8 175.7, 255 177.1, 256.2 178.6 C257.3 180.2, 258 182.2, 257.7 184.3 C257.5 186.3, 255.8 189.5, 254.4 190.9 C253 192.4, 251.1 192.4, 249.4 192.9 C247.7 193.4, 245.7 194.4, 244.2 193.8 C242.8 193.2, 241.9 191.2, 240.7 189.2 C239.6 187.3, 237.3 184.2, 237.4 182 C237.6 179.8, 239.4 177.4, 241.6 176.1 C243.7 174.9, 249.1 174.5, 250.5 174.4 C251.8 174.3, 249.9 175.7, 249.6 175.6"/><circle class="sk-f3" cx="472" cy="233.544" r="10"/><path class="sk-l3" d="M471.3 223.6 C473.1 223.3, 474.8 224.7, 476.3 226 C477.7 227.3, 479.5 229.5, 480.1 231.5 C480.7 233.6, 480.6 236.6, 479.9 238.4 C479.1 240.2, 477.6 241.4, 475.7 242.2 C473.8 243.1, 470.7 244, 468.7 243.5 C466.7 242.9, 464.6 240.4, 463.7 238.7 C462.8 237.1, 462.8 235.8, 463.2 233.6 C463.5 231.4, 464.1 227.2, 465.7 225.5 C467.2 223.8, 471.2 224, 472.4 223.4 C473.5 222.9, 472.8 222.2, 472.7 222.4 M472 221.7 C473.7 221.2, 476.5 222, 477.8 223.8 C479.2 225.5, 480 229.9, 480.3 232.1 C480.6 234.4, 480.8 235.3, 479.7 237.3 C478.7 239.3, 475.6 243.2, 473.9 244.1 C472.3 245, 471.4 243.5, 469.9 242.8 C468.5 242, 466.6 241.2, 465.4 239.4 C464.2 237.7, 462.5 234.4, 462.5 232.3 C462.6 230.1, 464.4 228.2, 465.8 226.7 C467.1 225.3, 469.4 223.9, 470.6 223.5 C471.9 223.1, 473 224.2, 473.4 224.3"/><path class="sk-l3 sk-dash" d="M207.6 245.5 C220.8 224.3, 237.9 201.1, 283.2 130.6 M207 248 C226 219.9, 244.5 192.2, 283.6 130.6"/><path class="sk-l3 sk-dash" d="M446.3 274.1 C456.7 255.4, 469.5 239.5, 504.5 184.2 M445.1 272.6 C460.9 250.9, 475.5 227.7, 504 185.6"/><path class="sk-l1 sk-thick" d="M247.1 282.6 C231 281.7, 215.2 284.4, 165.9 283.2 M247.5 281.4 C224.4 282.2, 200.4 280.7, 164.5 281.8"/><path class="sk-l1" d="M163.2 281.8 C166.9 280, 167.8 280, 174.7 275.1 M164 282.3 C167 280.2, 170.8 278.2, 175.5 275.1"/><path class="sk-l1" d="M164.3 281.4 C165.9 284, 168.3 284, 175.2 289.4 M164.1 282 C167.8 284.2, 170.9 286.1, 174.9 288.4"/><path class="sk-l2 sk-thick" d="M477.7 283.6 C473.4 282.8, 467.9 280.2, 451.4 282.3 M478.7 281.2 C468.5 282, 459.3 283, 449.7 280.9"/><path class="sk-l2" d="M449.4 282.2 C451.7 280.6, 453.9 278.8, 460.6 274.8 M450.4 282.2 C453.8 279.6, 457.9 277.2, 461.2 275.6"/><path class="sk-l2" d="M450.6 281.7 C452.3 282.9, 454.4 284.2, 461 289.1 M449.7 281.9 C454.7 284.4, 458.8 286.9, 461.4 288.9"/><text class="sk-t sk-c1 sk-b" x="160" y="40" font-size="22" text-anchor="middle">bends slowly</text><text class="sk-t sk-c2 sk-b" x="450" y="40" font-size="22" text-anchor="middle">bends fast</text><text class="sk-t" x="206" y="312" font-size="20" text-anchor="middle">far to go</text><text class="sk-t" x="464" y="312" font-size="20" text-anchor="middle">near</text><text class="sk-t sk-b" x="300" y="342" font-size="20" text-anchor="middle">both dots have the same slope</text></svg><figcaption>The slope is the same at both dots, but the way to the bottom is four times longer on the left.</figcaption></figure>

You need one more number: how fast the slope changes when you move. This is the **curvature**. If the slope is 10 and it falls by 2 with each metre, the bottom is 5 metres away.

[Lion](optimizer-lion.md) sees only the direction of the slope. Adam divides by the size of past gradients, and this is not the curvature either. In our valley, both can only guess.

> [!TIP] The whole idea in one minute
> Slope divided by curvature is the distance to the bottom. **Sophia** uses this for every weight. Curvature is expensive to measure, so it takes a cheap estimate once in ten steps. The estimate can be wrong, so it limits every step to the learning rate.

## The equation, and where it comes from

### The perfect step for one weight

Near the place where you are, a loss with one weight looks like a parabola:

$$
L(w + \Delta) \approx L(w) + g\,\Delta + \tfrac{1}{2} h\,\Delta^2
$$

$$g$$ is the slope and $$h$$ is the curvature, the second derivative. To find the lowest point, take the derivative with respect to $$\Delta$$ and set it to zero:

$$
g + h\,\Delta = 0 \quad\Rightarrow\quad \Delta = -\frac{g}{h}
$$

This is **Newton's step**. In our valley the curvature is 1 for $$x$$ and 20 for $$y$$. From $$(10, 1)$$ with gradient $$(10, 20)$$, the step is $$(-10/1,\ -20/20) = (-10, -1)$$. One step, and we are at the lowest point.

### Two things go wrong

**First, the curvature can be zero or negative.** On top of a hill the surface bends down, and $$h < 0$$. Then $$-g/h$$ points **up**.

Take the loss $$x^4/4 - x^2/2$$ from $$x = 0.3$$. The slope is $$0.3^3 - 0.3 = -0.273$$, and the curvature is $$3 \times 0.09 - 1 = -0.73$$. Newton's step is $$-0.374$$. It lands at −0.074, next to the top of the hill at 0, and not near the lowest point at 1.

**Second, one noisy estimate near zero** makes the step enormous.

### The repair: a clip

Sophia allows no step longer than the learning rate:

$$
w_{t+1} = w_t - \eta\ \text{clip}\!\left(\frac{m_t}{\max(\gamma h_t,\ \epsilon)},\ 1\right)
$$

- $$m_t$$ is the average gradient, as in Adam, with $$\beta_1 = 0.965$$ in the authors' code.
- $$h_t$$ is the average of the curvature estimates, one number for each weight.
- $$\gamma$$ decides how much to trust the curvature. The paper uses 0.01 or 0.05.
- $$\epsilon$$ is a tiny number. If $$h_t$$ is negative or zero, it takes its place.
- $$\text{clip}(z, 1)$$ cuts $$z$$ to the range from −1 to 1.

Weight decay is applied first and apart, as in [AdamW](optimizer-adamw.md).

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="The step of Sophia against the ratio of average gradient to gamma times curvature. Between minus 1 and 1 the step grows in proportion, which is the Newton part. Outside it is flat, which is the sign part."><path class="sk-l0" d="M39.1 189.4 C144.8 191.7, 248.1 191.5, 559.3 189.4 M39.8 189.9 C221.3 192.6, 403.7 192.6, 560 189.7"/><path class="sk-l0" d="M300.7 41.4 C300.6 95.4, 302.3 152.2, 299.7 321 M299.8 39.3 C298.1 143.4, 297.4 248.5, 300.3 319.2"/><path class="sk-l2 sk-thick" d="M59.7 280.7 C91.2 278.7, 118.9 280.8, 210.9 279.5 M60.2 280.4 C118.8 279.5, 178.5 280.4, 210.9 280.9"/><path class="sk-l3 sk-thick" d="M208.7 279.7 C243.6 247.3, 281 210.5, 388.3 101.7 M210.5 279.7 C246.5 242.1, 285.4 203.9, 389.3 100.5"/><path class="sk-l2 sk-thick" d="M391.6 98.5 C420.5 100.4, 452 100.6, 539.2 100.3 M391 101 C426.1 99.6, 461.5 99.3, 539.6 100.3"/><text class="sk-t sk-c2 sk-b" x="470" y="80" font-size="20" text-anchor="middle">only the sign</text><text class="sk-t sk-c2 sk-b" x="130" y="312" font-size="20" text-anchor="middle">only the sign</text><text class="sk-t sk-c3 sk-b" x="236" y="138" font-size="20" text-anchor="end">Newton’s step</text><path class="sk-l3" d="M238.3 143.7 C252.6 146.2, 270.6 151.2, 322.5 158.6 M237.1 142.2 C259.9 147.3, 281.1 150.9, 322 160"/><path class="sk-l3" d="M321.7 160.2 C319.5 160.6, 317.3 162.3, 310.4 164.6 M321.8 159.8 C318.4 161.4, 314.8 162, 309.9 164.1"/><path class="sk-l3" d="M321.2 159.8 C320.7 157.5, 317.5 157.1, 312.1 150.9 M322 160.3 C318.8 157.4, 316.4 154.8, 312.9 150.9"/><path class="sk-l0" d="M390.8 180.6 C389.2 186.5, 389.6 186.7, 390.1 199.7 M390.2 182 C390.6 187.3, 389.5 192, 389.4 197.4"/><path class="sk-l0" d="M209.8 183.3 C210.7 185.7, 210.9 186.9, 211.1 198.2 M210.5 181.3 C209.9 187.5, 210.2 193.7, 209.7 197.2"/><text class="sk-t" x="390" y="222" font-size="20" text-anchor="middle">1</text><text class="sk-t" x="206" y="176" font-size="20" text-anchor="middle">−1</text><text class="sk-t" x="312" y="56" font-size="20" text-anchor="start">step</text><text class="sk-t" x="556" y="222" font-size="20" text-anchor="end">m / (γ h)</text><text class="sk-t" x="300" y="352" font-size="21" text-anchor="middle">trust the curvature while the step is small,</text><text class="sk-t sk-b" x="300" y="382" font-size="21" text-anchor="middle">and never go further than the learning rate</text></svg><figcaption>Sophia is two optimizers in one. In the middle it takes Newton's step, outside it takes the step of the sign.</figcaption></figure>

In the middle part, the step is $$(\eta/\gamma)\, m/h$$: Newton's step times $$\eta/\gamma$$.

When the curvature is negative, the lower part is the tiny $$\epsilon$$. The fraction becomes very large, the clip cuts it to ±1, and only the sign is left. The sign always points down. So Sophia leaves the hill where Newton gets stuck.

<figure class="scene3d"><div class="scene3d-box" data-scene="opt_o3_hill"></div><figcaption>Three rules on a valley with a saddle in the middle. Newton's step rests on the saddle. Sophia leaves it, and comes to rest at the lowest point.</figcaption></figure>

## How to measure curvature cheaply

With $$n$$ weights, the full table of second derivatives, the **Hessian** $$H$$, has $$n^2$$ entries. For a million weights that is a million million numbers. Sophia wants only its diagonal: one number for each weight. There are two ways to get it.

### Way one: random signs

There is a cheap way to get $$Hu$$ for any list $$u$$, without ever writing down $$H$$. It costs about as much as a few gradients. Now choose $$u$$ at random: each entry is +1 or −1, like a coin. Then multiply $$u$$ and $$Hu$$ entry by entry. For the first weight of two:

$$
u_1 (Hu)_1 = u_1 (H_{11} u_1 + H_{12} u_2) = H_{11} u_1^2 + H_{12}\, u_1 u_2
$$

$$u_1^2$$ is always 1. And $$u_1 u_2$$ is +1 half of the time and −1 the other half, so on average it is 0. What is left is $$H_{11}$$, the curvature that we want.

Check it with $$H = \begin{pmatrix} 1 & 2 \\ 2 & 20 \end{pmatrix}$$. The coin gives $$u = (1, 1)$$ or $$u = (1, -1)$$, or the same with all signs turned.

| $$u$$ | $$Hu$$ | $$u \odot Hu$$ |
|---|---|---|
| (1, 1) | (3, 22) | (3, 22) |
| (1, −1) | (−1, −18) | (−1, 18) |
| Average | | **(1, 20)** |

The sign $$\odot$$ means: multiply entry by entry. This is **Hutchinson's estimator**. The version of Sophia that uses it is called Sophia-H. The paper draws $$u$$ from a bell curve, and the average is the same.

### Way two: let the model make up its own labels

A language model gives a probability for each next word. Draw a word from these probabilities and pretend that it was the right answer. Compute the gradient $$\hat g$$ for this made-up label. Square it. On average, this is a part of the curvature that is never negative.

See it for one yes or no question.

The input is $$x = 2$$, and the model says "yes" with $$p = 0.8$$. The gradient for the weight is $$(p - 1)x = -0.4$$ if the label is "yes", and $$p\,x = 1.6$$ if it is "no".

- Average of the gradient: $$0.8 \times (-0.4) + 0.2 \times 1.6 = 0$$.
- Average of its square: $$0.8 \times 0.16 + 0.2 \times 2.56 = 0.64$$.
- True curvature of this loss: $$p(1 - p)x^2 = 0.16 \times 4 = 0.64$$.

They are equal. This works only with labels from the model itself. With the real labels, the average gradient is not 0, and the square measures something else.

With a batch of $$B$$ examples, $$\hat g$$ is an average, and averaging makes the noise smaller. The terms between different examples cancel, because each average is 0. So the mean of $$\hat g^2$$ is $$B$$ times too small, and the estimate is

$$
\hat h = B\ \hat g \odot \hat g
$$

The paper calls this the **Gauss-Newton-Bartlett** estimator, and the version Sophia-G. It needs only one more gradient. Sophia does it every 10 steps, so the average cost is small.

## Steps by hand

The valley again, with true curvatures 1 and 20, no averages, $$\eta = 2$$ and $$\gamma = 2$$. The step is $$2\,\text{clip}(g / (2h), 1)$$.

| Step | Place | $$g / (2h)$$ for $$x$$ | Step in $$x$$ | $$g / (2h)$$ for $$y$$ | Step in $$y$$ | New place |
|---|---|---|---|---|---|---|
| 1 | (10, 1) | $$10/2 = 5$$, cut to 1 | −2 | $$20/40 = 0.5$$ | −1 | (8, 0) |
| 2 | (8, 0) | 4, cut to 1 | −2 | 0 | 0 | (6, 0) |
| 3 | (6, 0) | 3, cut to 1 | −2 | 0 | 0 | (4, 0) |

The steep weight $$y$$ is done after one step. The flat weight walks at the speed limit of 2, and after step 5 it is exactly at 0. It does not jump around the lowest point, because there the curvature sets the step.

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="The valley from above. Gradient descent takes three small steps and zigzags. The step of Newton lands on the lowest point at once. Sophia walks with a limited step length and then closes in on the lowest point."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><clipPath id="vm89627"><rect x="52" y="44" width="652" height="212"/></clipPath><ellipse class="edge-dim" cx="378.0" cy="150.0" rx="41.9" ry="24.8" clip-path="url(#vm89627)"/><ellipse class="edge-dim" cx="378.0" cy="150.0" rx="93.7" ry="55.5" clip-path="url(#vm89627)"/><ellipse class="edge-dim" cx="378.0" cy="150.0" rx="162.3" ry="96.2" clip-path="url(#vm89627)"/><ellipse class="edge-dim" cx="378.0" cy="150.0" rx="229.6" ry="136.0" clip-path="url(#vm89627)"/><ellipse class="edge-dim" cx="378.0" cy="150.0" rx="324.7" ry="192.3" clip-path="url(#vm89627)"/><line class="axis" x1="52" y1="256" x2="704" y2="256"/><line class="axis" x1="52" y1="44" x2="52" y2="256"/><text class="t-tick" x="81.6" y="273.0" text-anchor="middle">-10</text><text class="t-tick" x="229.8" y="273.0" text-anchor="middle">-5</text><text class="t-tick" x="378.0" y="273.0" text-anchor="middle">0</text><text class="t-tick" x="526.2" y="273.0" text-anchor="middle">5</text><text class="t-tick" x="674.4" y="273.0" text-anchor="middle">10</text><text class="t-tick" x="44.0" y="232.5" text-anchor="end">-1</text><text class="t-tick" x="44.0" y="154.0" text-anchor="end">0</text><text class="t-tick" x="44.0" y="75.5" text-anchor="end">1</text><text class="t-tick" x="378.0" y="292.0" text-anchor="middle">x, the flat direction</text><text class="t-tick" x="8.0" y="34.0" text-anchor="start">y, steep</text><polyline class="l2" clip-path="url(#vm89627)" points="674.4,71.5 647.7,212.8 623.4,99.7 601.3,190.2"/><g class="mark"><title>gradient descent, step 0: (10, 1), loss 60</title><circle class="s2" cx="674.4" cy="71.5" r="3.4"/></g><g class="mark"><title>gradient descent, step 1: (9.1, -0.8), loss 47.8</title><circle class="s2" cx="647.7" cy="212.8" r="3.4"/></g><g class="mark"><title>gradient descent, step 2: (8.28, 0.64), loss 38.4</title><circle class="s2" cx="623.4" cy="99.7" r="3.4"/></g><g class="mark"><title>gradient descent, step 3: (7.54, -0.512), loss 31</title><circle class="s2" cx="601.3" cy="190.2" r="3.4"/></g><rect class="s2" x="142" y="12" width="12" height="12" rx="2"/><text class="t-note" x="160.0" y="23.0" text-anchor="start">gradient descent</text><polyline class="l1" clip-path="url(#vm89627)" points="674.4,71.5 378.0,150.0"/><g class="mark"><title>Newton, step 0: (10, 1), loss 60</title><circle class="s1" cx="674.4" cy="71.5" r="3.4"/></g><g class="mark"><title>Newton, step 1: (0, 0), loss 0</title><circle class="s1" cx="378.0" cy="150.0" r="3.4"/></g><rect class="s1" x="307.6" y="12" width="12" height="12" rx="2"/><text class="t-note" x="325.6" y="23.0" text-anchor="start">Newton</text><polyline class="l3" clip-path="url(#vm89627)" points="674.4,71.5 615.1,150.0 555.8,150.0 496.5,150.0 437.3,150.0 378.0,150.0 378.0,150.0 378.0,150.0 378.0,150.0"/><g class="mark"><title>Sophia, step 0: (10, 1), loss 60</title><circle class="s3" cx="674.4" cy="71.5" r="3.4"/></g><g class="mark"><title>Sophia, step 1: (8, 0), loss 32</title><circle class="s3" cx="615.1" cy="150.0" r="3.4"/></g><g class="mark"><title>Sophia, step 2: (6, 0), loss 18</title><circle class="s3" cx="555.8" cy="150.0" r="3.4"/></g><g class="mark"><title>Sophia, step 3: (4, 0), loss 8</title><circle class="s3" cx="496.5" cy="150.0" r="3.4"/></g><g class="mark"><title>Sophia, step 4: (2, 0), loss 2</title><circle class="s3" cx="437.3" cy="150.0" r="3.4"/></g><g class="mark"><title>Sophia, step 5: (0, 0), loss 0</title><circle class="s3" cx="378.0" cy="150.0" r="3.4"/></g><g class="mark"><title>Sophia, step 6: (0, 0), loss 0</title><circle class="s3" cx="378.0" cy="150.0" r="3.4"/></g><g class="mark"><title>Sophia, step 7: (0, 0), loss 0</title><circle class="s3" cx="378.0" cy="150.0" r="3.4"/></g><g class="mark"><title>Sophia, step 8: (0, 0), loss 0</title><circle class="s3" cx="378.0" cy="150.0" r="3.4"/></g><rect class="s3" x="397.20000000000005" y="12" width="12" height="12" rx="2"/><text class="t-note" x="415.2" y="23.0" text-anchor="start">Sophia</text><circle class="s3 ring" cx="378.0" cy="150.0" r="6"/></svg><figcaption>Gradient descent zigzags, Newton jumps, and Sophia walks at a limited speed and then stops at the right place.</figcaption></figure>

## In code

```python
if t % 10 == 0:                                  # a fresh look at the curvature
    drawn = torch.multinomial(logits.softmax(-1), 1)[:, 0]     # labels from the model
    ghat  = grad(cross_entropy(logits, drawn), w)
    h = b2 * h + (1 - b2) * B * ghat * ghat      # B = number of predicted words
m = b1 * m + (1 - b1) * g
w = w * (1 - lr * wd)
w = w - lr * (m / (gamma * h).clamp(min=1e-15)).clamp(-1, 1)
```

PyTorch has no Sophia. The authors publish [their code](https://github.com/Liuhong99/Sophia), and our rule follows it line by line. We did not run the two side by side. We tested the parts: the numbers by hand above, and the curvature estimate against exact second derivatives.

## A real run

We trained the small letter model once more, for 400 steps with a batch of 64. AdamW and Sophia-G got the same number of learning rates to try.

| Optimizer | Loss on new text, three starts | Weights in the middle part of the clip, last 50 steps |
|---|---|---|
| AdamW | 1.932 | |
| Sophia-G, $$\gamma = 0.01$$ | 2.233 | 2% |
| Sophia-G, $$\gamma = 0.05$$ | 2.234 | 8% |

<figure class="fig"><svg viewBox="0 0 720 320" role="img" aria-label="Held-out loss of a letter model during training. At the end: AdamW 1.908, Sophia, γ = 0.01 2.220, Sophia, γ = 0.05 2.222"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="270.0" x2="550" y2="270.0"/><text class="t-tick" x="56.0" y="274.0" text-anchor="end">1.80</text><line class="grid" x1="64" y1="226.4" x2="550" y2="226.4"/><text class="t-tick" x="56.0" y="230.4" text-anchor="end">2.00</text><line class="grid" x1="64" y1="182.7" x2="550" y2="182.7"/><text class="t-tick" x="56.0" y="186.7" text-anchor="end">2.20</text><line class="grid" x1="64" y1="139.1" x2="550" y2="139.1"/><text class="t-tick" x="56.0" y="143.1" text-anchor="end">2.40</text><line class="grid" x1="64" y1="95.5" x2="550" y2="95.5"/><text class="t-tick" x="56.0" y="99.5" text-anchor="end">2.60</text><line class="grid" x1="64" y1="51.8" x2="550" y2="51.8"/><text class="t-tick" x="56.0" y="55.8" text-anchor="end">2.80</text><text class="t-tick" x="64.0" y="290.0" text-anchor="middle">50</text><text class="t-tick" x="133.4" y="290.0" text-anchor="middle">100</text><text class="t-tick" x="202.9" y="290.0" text-anchor="middle">150</text><text class="t-tick" x="272.3" y="290.0" text-anchor="middle">200</text><text class="t-tick" x="341.7" y="290.0" text-anchor="middle">250</text><text class="t-tick" x="411.1" y="290.0" text-anchor="middle">300</text><text class="t-tick" x="480.6" y="290.0" text-anchor="middle">350</text><text class="t-tick" x="550.0" y="290.0" text-anchor="middle">400</text><line class="axis" x1="64" y1="270" x2="550" y2="270"/><polyline class="l3" points="64.0,135.9 133.4,147.6 202.9,182.0 272.3,204.1 341.7,221.2 411.1,231.6 480.6,241.8 550.0,246.5"/><g class="mark"><title>AdamW, 50: 2.41</title><circle class="s3 ring" cx="64.0" cy="135.9" r="5"/></g><g class="mark"><title>AdamW, 100: 2.36</title><circle class="s3 ring" cx="133.4" cy="147.6" r="5"/></g><g class="mark"><title>AdamW, 150: 2.20</title><circle class="s3 ring" cx="202.9" cy="182.0" r="5"/></g><g class="mark"><title>AdamW, 200: 2.10</title><circle class="s3 ring" cx="272.3" cy="204.1" r="5"/></g><g class="mark"><title>AdamW, 250: 2.02</title><circle class="s3 ring" cx="341.7" cy="221.2" r="5"/></g><g class="mark"><title>AdamW, 300: 1.98</title><circle class="s3 ring" cx="411.1" cy="231.6" r="5"/></g><g class="mark"><title>AdamW, 350: 1.93</title><circle class="s3 ring" cx="480.6" cy="241.8" r="5"/></g><g class="mark"><title>AdamW, 400: 1.91</title><circle class="s3 ring" cx="550.0" cy="246.5" r="5"/></g><polyline class="l1" points="64.0,105.7 133.4,123.1 202.9,134.1 272.3,150.4 341.7,161.2 411.1,170.0 480.6,174.5 550.0,178.4"/><g class="mark"><title>Sophia, γ = 0.01, 50: 2.55</title><circle class="s1 ring" cx="64.0" cy="105.7" r="5"/></g><g class="mark"><title>Sophia, γ = 0.01, 100: 2.47</title><circle class="s1 ring" cx="133.4" cy="123.1" r="5"/></g><g class="mark"><title>Sophia, γ = 0.01, 150: 2.42</title><circle class="s1 ring" cx="202.9" cy="134.1" r="5"/></g><g class="mark"><title>Sophia, γ = 0.01, 200: 2.35</title><circle class="s1 ring" cx="272.3" cy="150.4" r="5"/></g><g class="mark"><title>Sophia, γ = 0.01, 250: 2.30</title><circle class="s1 ring" cx="341.7" cy="161.2" r="5"/></g><g class="mark"><title>Sophia, γ = 0.01, 300: 2.26</title><circle class="s1 ring" cx="411.1" cy="170.0" r="5"/></g><g class="mark"><title>Sophia, γ = 0.01, 350: 2.24</title><circle class="s1 ring" cx="480.6" cy="174.5" r="5"/></g><g class="mark"><title>Sophia, γ = 0.01, 400: 2.22</title><circle class="s1 ring" cx="550.0" cy="178.4" r="5"/></g><polyline class="l2" points="64.0,105.7 133.4,123.0 202.9,133.7 272.3,151.4 341.7,161.7 411.1,168.8 480.6,174.8 550.0,178.0"/><g class="mark"><title>Sophia, γ = 0.05, 50: 2.55</title><circle class="s2 ring" cx="64.0" cy="105.7" r="5"/></g><g class="mark"><title>Sophia, γ = 0.05, 100: 2.47</title><circle class="s2 ring" cx="133.4" cy="123.0" r="5"/></g><g class="mark"><title>Sophia, γ = 0.05, 150: 2.42</title><circle class="s2 ring" cx="202.9" cy="133.7" r="5"/></g><g class="mark"><title>Sophia, γ = 0.05, 200: 2.34</title><circle class="s2 ring" cx="272.3" cy="151.4" r="5"/></g><g class="mark"><title>Sophia, γ = 0.05, 250: 2.30</title><circle class="s2 ring" cx="341.7" cy="161.7" r="5"/></g><g class="mark"><title>Sophia, γ = 0.05, 300: 2.26</title><circle class="s2 ring" cx="411.1" cy="168.8" r="5"/></g><g class="mark"><title>Sophia, γ = 0.05, 350: 2.24</title><circle class="s2 ring" cx="480.6" cy="174.8" r="5"/></g><g class="mark"><title>Sophia, γ = 0.05, 400: 2.22</title><circle class="s2 ring" cx="550.0" cy="178.0" r="5"/></g><line class="grid" x1="556.0" y1="178.0" x2="566.0" y2="178.0"/><rect class="s2" x="570.0" y="173.0" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="182.0" text-anchor="start">Sophia, γ = 0.05: 2.22</text><line class="grid" x1="556.0" y1="178.4" x2="566.0" y2="195.0"/><rect class="s1" x="570.0" y="190.0" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="199.0" text-anchor="start">Sophia, γ = 0.01: 2.22</text><line class="grid" x1="556.0" y1="246.5" x2="566.0" y2="246.5"/><rect class="s3" x="570.0" y="241.5" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="250.5" text-anchor="start">AdamW: 1.91</text><text class="t-tick" x="307.0" y="310.0" text-anchor="middle">training step, first new seed</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">held-out loss</text></svg><figcaption>Loss on new text during training, first of the three starts. Sophia stays behind AdamW in this short run. Its two lines lie almost on each other.</figcaption></figure>

Sophia is clearly worse here. The last column gives a likely reason. The authors advise that 10% to 50% of the weights should be in the middle part, where the curvature counts. In our run it was 2% and 8%. For nearly all weights only the sign was left, so Sophia worked almost like Lion.

Why? The average $$h$$ starts at 0 and gets one new value in ten steps. In 400 steps it gets 40 values, each with a share of 1%. So it reaches only $$1 - 0.99^{40} = 33\%$$ of its full size. Too small an $$h$$ makes the fraction too large, and the clip cuts it.

![A terminal window with the steps on the valley, the estimate from random signs and the loss of each optimizer](/img/writings/optimizers/o3_curve-run.png)

*The output of our script `o3_curve.py`. Ten random draws give a poor estimate of the curvature, 10,000 give a good one.*

**What this does not show.** Sophia was made for long runs, and ours is very short. This run does not test the authors' claim. It shows that the settings of a long run do not carry over to a short one.

## What the paper claims, and the dispute

![The abstract of the Sophia paper, with the rule and the claim of a double speed highlighted](/img/writings/optimizers/o3-sophia.png)

*From [Sophia: A Scalable Stochastic Second-order Optimizer for Language Model Pre-training](https://arxiv.org/abs/2305.14342), Liu, Li, Hall, Liang and Ma, 2023.*

The authors trained GPT models of 125 million to 1.5 billion weights. They report the same loss as AdamW in half of the steps.

Others did not find this. [Kaddour and others](https://arxiv.org/abs/2307.06440) trained BERT and T5 models with a fixed budget of time in 2023. Sophia was no faster than the AdamW baseline. In 2025, a second group looked for the reason.

![A paragraph of a later study that explains why the AdamW baseline in the Sophia code had a small learning rate](/img/writings/optimizers/o3-sophia-check.png)

*From [Fantastic Pretraining Optimizers and Where to Find Them](https://arxiv.org/abs/2509.02046), Wen and others, 2025.*

Their finding: in the code base that Sophia used, the data was not fully mixed. There AdamW needs a smaller learning rate, and a small rate makes it slow. With well mixed data, AdamW can use a larger rate, and most of the gap goes away. Their own test found Sophia behind AdamW in short runs and slightly ahead in longer ones.

The lesson is larger than Sophia. A comparison is only as good as the tuning of the **old** method.

## Sophia at a glance

| | |
|---|---|
| Stores per weight | 2 numbers (8 bytes), as Adam |
| Extra cost | one more gradient every 10 steps; the authors report below 5% in time |
| Settings | $$\eta$$ near that of AdamW, $$\gamma$$ 0.01 to 0.05, curvature every 10 steps |
| Good at | directions with very different curvature |
| Weak at | the curvature code depends on the loss; its gain over a tuned AdamW is disputed |
| Used by | we found no large public model that reports it |

Learn from Sophia, but start with AdamW. Try Sophia when you have the budget to tune both.

> [!TAKEAWAYS]
> - Slope divided by curvature is the distance to the bottom of a parabola.
> - Where the curvature is negative, Newton's step goes up. The clip turns it into a safe step of the sign.
> - Random signs, or labels drawn from the model, give the curvature of each weight without the full matrix.
> - The claim of double speed did not hold in later tests with a well tuned AdamW.

## Check yourself

<details>
<summary>The slope is −6 and the curvature is 3. Where is the lowest point of the parabola?</summary>

At $$-(-6)/3 = +2$$ from here.

</details>

<details>
<summary>What does Sophia do when its curvature estimate is exactly zero?</summary>

It divides by the tiny $$\epsilon$$. The clip cuts the result to ±1, so the weight moves by $$\eta$$ against the slope.

</details>

<details>
<summary>Why must the labels for the curvature come from the model and not from the data?</summary>

Only then is the average gradient zero and the average square equal to the curvature part. With real labels it measures the errors of the model as well.

</details>

## The next problem

Sophia uses curvature to get down faster. But curvature tells one more thing: whether you ended in a narrow hole or in a wide plain. Does it matter which one? [Sharpness-aware minimization](optimizer-sharpness-aware.md) says yes.

