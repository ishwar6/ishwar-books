---
title: "Lion: Only the Sign"
description: "signSGD and Lion move every weight by the same amount, up or down. Why this works, where it comes from, how a program search found Lion, and how it compares with AdamW at three batch sizes."
date: 2027-01-02
tags: [optimizers, deep-learning, large-batch, training]
series: "Optimizers from the Ground Up"
series_part: 12
motif: waves
accent: "#7c9cff"
---

Adam divides each average gradient by its typical size. After the division, most steps are near +1 or −1, times the learning rate. All the work with $$v$$, and the 4 bytes for each weight, are there to get a number close to plus or minus one.

Look at the first step of Adam. After bias correction, $$\hat m = g$$ and $$\hat v = g^2$$. So, without the tiny $$\epsilon$$, the step is $$g / \sqrt{g^2}$$, which is exactly $$+1$$ or $$-1$$. Why not take the sign at once and never store $$v$$?

> [!TIP] The whole idea in one minute
> **signSGD** looks only at the direction of each slope and moves every weight by the same amount. It is simple, but a single noisy gradient can flip the sign. **Lion** takes the sign of an average. It stores one number for each weight, half as much as Adam.

## The idea: a vote with hands

A group decides whether to open a window. You do not ask each person for a long speech. You ask for a hand: yes or no. One loud person cannot win alone, and counting is fast.

The sign does this with slopes. A slope of 10 and a slope of 0.001 give the same vote.

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="Three weights with slopes 10, minus 0.2 and 0.001. Gradient descent moves them by bars of very different lengths. The sign moves each of them by the same length, only the direction differs."><text class="sk-t sk-b" x="90" y="36" font-size="22" text-anchor="middle">slope</text><text class="sk-t sk-c2 sk-b" x="280" y="36" font-size="22" text-anchor="middle">gradient descent</text><text class="sk-t sk-c1 sk-b" x="490" y="36" font-size="22" text-anchor="middle">sign</text><path class="sk-l0 sk-dash" d="M278.1 54.8 C282.1 102.9, 280.6 149.5, 278.6 288.8 M279.5 55.9 C280.2 137.5, 281.6 219.3, 279.9 289.3"/><path class="sk-l0 sk-dash" d="M490.8 57.6 C490.4 102.2, 492.3 149.8, 489.7 291.1 M489.8 55.2 C488.3 142.3, 487.6 230.4, 490.3 289.1"/><text class="sk-t" x="90" y="101" font-size="24" text-anchor="middle">10</text><path class="sk-l2 sk-thick" d="M279.7 94.7 C259.2 92.1, 234.8 94.2, 170.9 93.5 M280.2 94.4 C236.8 93.1, 194.6 94, 170.9 94.9"/><path class="sk-l2" d="M169.4 93.9 C171.7 93.4, 174.6 91.7, 180.4 88 M170.2 93.9 C172.1 92.3, 174.7 91, 180.8 87.5"/><path class="sk-l2" d="M170.6 93.5 C172.5 95.6, 175.2 97, 180.9 100.8 M170.3 94.4 C172.9 95.9, 175.6 97.4, 181 100.8"/><path class="sk-l1 sk-thick" d="M490.3 95.7 C475.6 93.5, 464.4 94.9, 428.5 92.6 M489.1 94.2 C474.4 95, 458.3 94.1, 428 94"/><path class="sk-l1" d="M427.7 94.2 C430.2 92.3, 432.8 91.9, 439.8 87.7 M427.8 93.8 C431 92.4, 433.9 90, 439.3 87.2"/><path class="sk-l1" d="M427.2 93.8 C430.8 94.7, 431.7 97.4, 438.7 100.5 M428 94.3 C431 96.2, 434.7 98.2, 439.5 100.5"/><text class="sk-t" x="90" y="177" font-size="24" text-anchor="middle">−0.2</text><path class="sk-l2 sk-thick" d="M280.7 168.8 C282.2 171.3, 285.3 168.7, 294.1 171.5 M280.2 170 C284.9 170.1, 288.4 169.7, 293.5 169.5"/><path class="sk-l2" d="M293.9 170.6 C292.1 171.6, 289.9 172, 283.4 176.8 M294.2 169.7 C290.2 172.3, 286.5 174.9, 282.7 176.3"/><path class="sk-l2" d="M293.4 170.2 C291.2 168.5, 289 166.7, 282.3 162.8 M294.4 170.2 C289.7 167.4, 285.7 165.1, 282.9 163.6"/><path class="sk-l1 sk-thick" d="M491.6 169.3 C502.7 168.3, 514.7 168.2, 551.7 171.2 M489.3 169.7 C514.8 169, 538.3 168.7, 552.6 170.6"/><path class="sk-l1" d="M552.1 169.3 C550.5 170.6, 548.1 172.3, 541.2 176.5 M551.9 169.6 C549.8 171.2, 547.3 173, 541.2 176.8"/><path class="sk-l1" d="M551.7 170.5 C549.6 169.1, 547.1 167, 540.1 164 M552 170.1 C549.4 168.2, 547.2 166.9, 540.6 163.3"/><text class="sk-t" x="90" y="253" font-size="24" text-anchor="middle">0.001</text><circle class="sk-f2" cx="280" cy="246" r="4.5"/><path class="sk-l2" d="M280.4 241.2 C281.1 241.2, 282 242.2, 282.6 242.8 C283.1 243.4, 283.7 243.6, 283.7 244.6 C283.6 245.7, 283 248.2, 282.5 249 C282 249.8, 281.6 249.4, 280.7 249.6 C279.8 249.8, 278.2 250.3, 277.3 250 C276.4 249.7, 275.5 248.6, 275.2 247.8 C275 247.1, 275.2 246.4, 275.7 245.6 C276.1 244.8, 277 243.9, 277.8 243.1 C278.6 242.3, 280.2 241.1, 280.6 241 C281 240.9, 280 242.2, 280.1 242.5 M282.4 240.9 C283.1 241.1, 284 241.4, 284.1 242.3 C284.1 243.3, 282.7 245.3, 282.7 246.6 C282.6 248, 284 249.9, 283.7 250.4 C283.5 251, 282 249.9, 281 249.6 C280 249.4, 278.5 249.5, 277.8 248.8 C277.2 248, 277.4 245.9, 277.1 245.3 C276.8 244.7, 275.7 245.6, 275.9 245.1 C276.1 244.6, 277.4 243, 278.4 242.2 C279.4 241.4, 281.4 240.5, 281.8 240.4 C282.2 240.3, 281.3 241.2, 281 241.6"/><path class="sk-l1 sk-thick" d="M490.9 245.1 C476.5 245.1, 467 245.5, 428.6 244.5 M490.8 246.9 C474 247.4, 457.5 246.8, 428.3 245.5"/><path class="sk-l1" d="M427.9 245.3 C430.4 244.1, 432.1 243.3, 439.8 239.7 M427.6 246 C431.2 244.3, 434.4 242, 439.4 239"/><path class="sk-l1" d="M427.4 246.4 C429.5 248.1, 432.6 248.9, 438.7 252.5 M427.8 245.7 C431.3 248.4, 434.6 250.6, 438.8 252.3"/><text class="sk-t sk-b" x="300" y="330" font-size="22" text-anchor="middle">down the slope, always the same stride</text><text class="sk-t" x="300" y="362" font-size="20" text-anchor="middle">no slope is too small to count, and none is too large</text></svg><figcaption>Three weights with very different slopes. Gradient descent hardly moves the third one. The sign moves all three equally.</figcaption></figure>

## The equation, and where it comes from

signSGD is one line:

$$
w_{t+1} = w_t - \eta\, \text{sign}(g_t)
$$

- $$\text{sign}(g)$$ is $$+1$$ where the slope is positive, $$-1$$ where it is negative, and 0 where it is zero.
- $$\eta$$ is now a distance: each weight moves by exactly $$\eta$$.

Is the sign only a trick? No. It is the best step under one certain rule. Suppose no weight may move by more than $$\eta$$. Which step lowers the loss most? For a small step $$\Delta$$, the loss changes by about

$$
g \cdot \Delta = g_1 \Delta_1 + g_2 \Delta_2 + \dots + g_n \Delta_n
$$

Each weight has its own term, and each $$\Delta_i$$ can be chosen alone, between $$-\eta$$ and $$+\eta$$. To make $$g_i \Delta_i$$ as low as possible, go as far as you may, against the slope. So $$\Delta_i = -\eta\, \text{sign}(g_i)$$.

Gradient descent is the answer to another rule: the length of the whole step is limited. So **each optimizer is steepest descent, with its own way to measure a step**. [Muon](/papers/deepseek-v4/part-7-the-muon-optimizer) follows the same thought with whole matrices.

### What a sign loses

A sign forgets sizes, and sometimes this is wrong. Suppose a weight sees the gradient $$-1$$ in three of four batches, and $$+4$$ in the fourth. The average is $$(-3 + 4)/4 = +0.25$$, so the weight should go down. But the sign votes "up" three times and "down" once. signSGD goes the wrong way.

Averages help here. If you first average and then take the sign, the rare large gradient counts again. This is the reason for the next step.

## Lion: average first, then the sign

Lion keeps one average $$m$$ and uses it in two ways:

$$
u_t = \text{sign}\big(\beta_1 m_{t-1} + (1 - \beta_1)\, g_t\big)
$$

$$
m_t = \beta_2 m_{t-1} + (1 - \beta_2)\, g_t
$$

$$
w_{t+1} = w_t - \eta\,(u_t + \lambda w_t)
$$

- $$m_{t-1}$$ is the memory from before this step. It starts at zero.
- $$\beta_1 = 0.9$$ makes the mix for today: 90% memory and 10% new gradient.
- $$\beta_2 = 0.99$$ updates the memory slowly, with 1% of the new gradient.
- $$\lambda w_t$$ is weight decay outside the sign, as in [AdamW](optimizer-adamw.md).

<figure class="fig sketch"><svg viewBox="0 0 600 390" role="img" aria-label="Lion as a flow. The new gradient goes two ways. Ten percent of it is mixed with the memory for the step of today, and then only the sign is kept. One percent of it goes into the memory for later."><path class="sk-f2" d="M32 150L138 150Q150 150 150 162L150 212Q150 224 138 224L32 224Q20 224 20 212L20 162Q20 150 32 150Z"/><path class="sk-l2" d="M29.8 148.6 C55.1 151, 74.5 150.7, 136.3 148.6 M31.4 149.8 C68 151, 106.8 151, 137.9 149.2 M138 150 C145.1 148.6, 149.7 153.7, 150.5 163.7 M138.7 150.6 C148.4 149.5, 150.5 153.7, 150.7 164.2 M150 163.9 C150.7 179.3, 151.3 193.1, 149.6 214 M149.3 162.1 C148.9 175.9, 150.2 188.1, 150.4 212.9 M150 212 C148.6 219.7, 145.1 223.9, 136.7 226.2 M151.3 212.6 C148.9 218.7, 143.5 225, 135.7 221.7 M138.2 223.5 C100.3 225.6, 59 223.8, 34.2 225.3 M137 225 C112.8 223.5, 86.3 223.9, 33 223.8 M32 224 C25.6 225.8, 22 219.5, 18.3 210.6 M33.5 222.3 C24.5 226.1, 19 221.1, 22.3 213.2 M19.6 213.7 C22.1 193.7, 21.7 180.7, 20.4 163.3 M19.5 210.9 C19.2 192.7, 19.7 175.3, 20.3 162.6 M20 162 C20.7 155.7, 24.5 148.4, 33.3 148 M20.8 163.6 C21.5 153.3, 24.8 150.8, 33.6 151.7 M32 150 C32 150, 32 150, 32 150 M32 150 C32 150, 32 150, 32 150"/><text class="sk-t sk-b" x="85" y="181" font-size="20" text-anchor="middle">new</text><text class="sk-t sk-b" x="85" y="206.6" font-size="20" text-anchor="middle">gradient</text><path class="sk-f1" d="M244 40L380 40Q392 40 392 52L392 108Q392 120 380 120L244 120Q232 120 232 108L232 52Q232 40 244 40Z"/><path class="sk-l1" d="M244.9 41.9 C270.6 38.1, 300.1 39.1, 379.6 41.3 M243.8 39 C295 38.6, 344.5 40.2, 380.4 38.9 M380 40 C389.8 38.1, 392 42.7, 392.9 50.5 M379.8 40.4 C386.8 41.2, 390.8 44.7, 393.1 53.4 M392.3 50.1 C390.7 65.9, 392 79.2, 390 110 M392.3 52.3 C392.2 64.8, 391.4 75.7, 391 107.9 M392 108 C392.7 114, 386.6 122.1, 378.8 119.7 M393.1 106.5 C393.3 116.3, 387.7 120.1, 379.9 122 M378.6 120.4 C327.4 119.3, 273.5 121.1, 246.2 121.7 M380.6 121 C343 120.4, 303.8 119.9, 244 119.9 M244 120 C238.1 119.9, 234 113.9, 233.5 106.1 M242.3 118.4 C236.9 121.3, 231.9 116.9, 230.6 106.8 M230.6 106.5 C231.9 92.4, 232.7 74.5, 232.8 53.8 M232.2 107.5 C231.9 91.9, 231.2 76.8, 231.9 51.2 M232 52 C233.1 41.8, 237.6 39.1, 242.6 39.9 M233.2 52.9 C233.4 42.1, 235.1 38.4, 244 39.5 M244 40 C244 40, 244 40, 244 40 M244 40 C244 40, 244 40, 244 40"/><text class="sk-t sk-b" x="312" y="61.7" font-size="19.5" text-anchor="middle">mix for today</text><text class="sk-t" x="312" y="86.6" font-size="19.5" text-anchor="middle">90% memory</text><text class="sk-t" x="312" y="111.6" font-size="19.5" text-anchor="middle">10% new</text><path class="sk-f3" d="M470 44L570 44Q582 44 582 56L582 104Q582 116 570 116L470 116Q458 116 458 104L458 56Q458 44 470 44Z"/><path class="sk-l3" d="M469.7 44.7 C491.2 42.5, 508.9 44.7, 570.9 43.5 M470.2 44.4 C509.2 43.4, 549.3 44.4, 570.9 44.9 M570 44 C578.1 46, 582.3 50.1, 583.3 55.7 M569 44.1 C578.2 41.9, 584.1 49.7, 583.6 56.7 M582.6 54.7 C583.1 72.9, 580.7 92.2, 582.8 106 M581 56.5 C582.1 74.2, 581.6 92.8, 581.9 102.9 M582 104 C580.3 112.8, 576.2 115.8, 568.9 117.6 M583 104.8 C580.6 113.9, 579.9 115.2, 572.1 117.3 M571.5 117.3 C548.2 116.1, 527.4 117, 472.2 113.8 M570 117 C539.7 115.2, 508.5 116, 469.1 116.1 M470 116 C460.3 114, 460 112.6, 458.4 106 M469.4 114.4 C463.4 116.5, 458.8 112.7, 458.1 105.5 M459.9 103.7 C455.7 90.8, 457.7 80.7, 459.2 53.9 M458.9 104.2 C458.5 85.2, 458.8 66.6, 457.5 56.1 M458 56 C459.5 46.4, 460.2 43.8, 470.4 45.8 M459.7 56.2 C459.2 50, 464.5 45.1, 468.4 46.2 M470 44 C470 44, 470 44, 470 44 M470 44 C470 44, 470 44, 470 44"/><text class="sk-t sk-b" x="520" y="74" font-size="20" text-anchor="middle">sign</text><text class="sk-t" x="520" y="99.6" font-size="20" text-anchor="middle">+1 or −1</text><path class="sk-f4" d="M244 256L380 256Q392 256 392 268L392 324Q392 336 380 336L244 336Q232 336 232 324L232 268Q232 256 244 256Z"/><path class="sk-l4" d="M242.4 255.6 C269.9 259.5, 298.9 258.5, 377.9 258.1 M244.6 255.6 C272.4 256.3, 301.9 256.6, 379.1 256.6 M380 256 C386.4 257.5, 392.6 261.1, 393.7 268.8 M378.1 255.9 C389.7 255.6, 392.4 257.7, 394 267.9 M392.9 267.2 C389.7 282.6, 392.4 302.6, 391.1 326 M392 268.6 C391.2 286.5, 393 305.2, 392.7 324.2 M392 324 C392.3 331.2, 390.1 338, 379 335 M392.9 322.7 C392.9 330.5, 387 334.2, 379.2 336.7 M379.9 338.1 C346.6 334, 316.5 334, 246.2 334.3 M379.3 337 C334 336.1, 286.1 336.1, 244.3 336.2 M244 336 C234.8 336.4, 233.9 331, 231.2 325.5 M244.6 334.5 C237.8 335.7, 233.8 332.5, 233.5 323.2 M232.9 324.8 C233.3 313.4, 232.1 298.3, 233.6 266.4 M231.4 324.8 C233.2 307.5, 232.3 290.3, 231 269 M232 268 C234 259, 235.2 256.5, 246.2 255.3 M234.1 267.5 C233.1 260.8, 236.8 254.7, 245.9 255.9 M244 256 C244 256, 244 256, 244 256 M244 256 C244 256, 244 256, 244 256"/><text class="sk-t sk-b" x="312" y="277.7" font-size="19.5" text-anchor="middle">memory m</text><text class="sk-t" x="312" y="302.6" font-size="19.5" text-anchor="middle">99% old</text><text class="sk-t" x="312" y="327.6" font-size="19.5" text-anchor="middle">1% new</text><path class="sk-l2" d="M153.6 168.5 C166.8 155, 183.5 139.6, 227.2 92.3 M153 171 C171.3 152, 189.3 133.4, 227.6 92.3"/><path class="sk-l2" d="M228.1 92.6 C226.6 94.5, 226.4 97.5, 225.2 104.2 M227.7 92.1 C227.4 95.5, 226.5 98.5, 225 104.7"/><path class="sk-l2" d="M227.7 92.2 C225.4 92.4, 223.2 94, 216.1 95.7 M227.8 91.8 C224.4 93.1, 220.7 93.5, 215.6 95.2"/><path class="sk-l2" d="M149.8 205.4 C168.2 221.1, 179.7 241.7, 226.8 289.4 M151.9 206.8 C173.6 232.5, 197.4 257.6, 229 289.5"/><path class="sk-l2" d="M228.3 289.4 C225.2 289.7, 222.9 287.6, 215.6 287 M228.1 290 C224.2 288.9, 219.7 287.5, 215.3 286"/><path class="sk-l2" d="M227.9 290.6 C227.9 287.7, 227.4 284.2, 226 277.4 M228.2 289.7 C227.2 285.6, 226.5 281.6, 225.4 276.9"/><path class="sk-l1 sk-thick" d="M392.4 80.4 C404.4 80.2, 416.3 78.9, 452.4 78.5 M395.1 80.5 C415.2 80.3, 437 80.7, 454.1 80.9"/><path class="sk-l1" d="M454.6 79.7 C451.9 81, 449.5 82.3, 442.7 87.1 M453.7 79.9 C450.1 82.5, 445.7 85, 443.1 86.9"/><path class="sk-l1" d="M454.1 79.3 C452.5 77.9, 450.1 77, 443.2 73.1 M453.9 79.6 C451.9 78.4, 449.3 77.5, 443.2 73.4"/><path class="sk-l4 sk-dash" d="M311.1 253.4 C310.9 227.8, 310 200.1, 309.9 126 M312 252.3 C311 222.1, 312.1 193.7, 311.3 124.1"/><path class="sk-l4" d="M311.2 124.1 C313.9 126.4, 314.8 128.3, 318.4 135.2 M312.1 123.8 C313.3 126.5, 315.2 129.2, 318.6 135.1"/><path class="sk-l4" d="M312.3 123.7 C310.3 126, 310 128.4, 305.5 134.6 M312.3 124.3 C310.5 127.4, 308.7 130.2, 305.4 135"/><text class="sk-t sk-c4" x="330" y="196" font-size="20" text-anchor="start">used first</text><text class="sk-t sk-c3 sk-b" x="520" y="152" font-size="20" text-anchor="middle">the step</text><text class="sk-t" x="408" y="292" font-size="20" text-anchor="start">then refreshed,</text><text class="sk-t" x="408" y="320" font-size="20" text-anchor="start">for tomorrow</text><text class="sk-t sk-b" x="300" y="374" font-size="22" text-anchor="middle">one memory, used with two speeds</text></svg><figcaption>The new gradient counts for 10% today and for 1% in the memory.</figcaption></figure>

Why two different numbers? The memory should be long, so that noise cancels. But a long memory is slow to react. So Lion gives the newest gradient extra weight for today only. This is close to the look ahead of [Nesterov](optimizer-nesterov.md).

Lion has no bias correction. Only the sign of the mix counts, not its size. In the first steps the memory is still small, so the newest gradient weighs more.

### A wall around the weights

The sign also gives weight decay a clear meaning. A weight moves by $$-\eta(u + \lambda w)$$, and $$u$$ is at most 1 in size. If $$|w|$$ is above $$1/\lambda$$, then $$\lambda |w|$$ is above 1, and the decay is stronger than any vote. The weight must shrink. So with $$\lambda = 1$$, weights are pushed back whenever they leave the range from −1 to 1. A later paper, [Lion Secretly Solves Constrained Optimization](https://arxiv.org/abs/2310.05898), works this out in full.

## Three steps by hand

The valley $$f = (x^2 + 20y^2)/2$$ from $$(10, 1)$$, with $$\eta = 0.5$$ and no weight decay:

| Step | Gradient | Mix $$0.9m + 0.1g$$ | Sign | New place | Memory $$m$$ after | Loss |
|---|---|---|---|---|---|---|
| 1 | (10, 20) | (1, 2) | (+, +) | (9.5, 0.5) | (0.1, 0.2) | 47.625 |
| 2 | (9.5, 10) | (1.04, 1.18) | (+, +) | (9, 0) | (0.194, 0.298) | 40.5 |
| 3 | (9, 0) | (1.07, 0.27) | (+, +) | (8.5, −0.5) | (0.282, 0.295) | 38.625 |

See step 3. The steep weight is exactly at its best place, $$y = 0$$, with slope 0.

The memory is still positive, so it moves on, by a full 0.5. This is the price of the sign: **a step never gets shorter by itself**. At step 20, Lion passes exactly through the lowest point, and then it walks on. From step 31 to 40 its loss lies between 2.00 and 17.62. Only a falling learning rate can bring Lion to rest.

## In code

```python
def lion_step(w, g, m, lr, b1=0.9, b2=0.99, wd=0.0):
    u = torch.sign(b1 * m + (1 - b1) * g)     # vote with the old memory
    m = b2 * m + (1 - b2) * g                 # then refresh it
    return w - lr * (u + wd * w), m
```

PyTorch has no Lion. The authors publish [their code](https://github.com/google/automl/tree/master/lion). For signSGD there is a nice check inside PyTorch: Adam with both $$\beta$$ at 0 and $$\epsilon = 0$$ is $$g / \sqrt{g^2}$$, which is the sign. Our signSGD and `torch.optim.Adam(..., betas=(0, 0), eps=0)` agree to 16 digits after 25 steps.

## Votes between many GPUs

signSGD has a second use. When many GPUs train one model, they must send each other their gradients. A full number takes 32 bits, a sign only 1. [Bernstein and others](https://arxiv.org/abs/1802.04434) let each worker send its signs and take the majority.

We tried it for one weight with a true slope of 1 and noise three times as large. One worker finds the right direction in 63% of the cases. A majority of 27 finds it in 92%. Sending full numbers gets 96%, for 32 times the traffic.

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="How often the direction is right, against the number of workers that vote. 1 workers: 63% with one bit each, 63% with full numbers. 3 workers: 69% with one bit each, 72% with full numbers. 9 workers: 79% with one bit each, 84% with full numbers. 27 workers: 92% with one bit each, 96% with full numbers. 81 workers: 99% with one bit each, 100% with full numbers"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="250.0" x2="550" y2="250.0"/><text class="t-tick" x="56.0" y="254.0" text-anchor="end">50</text><line class="grid" x1="64" y1="206.0" x2="550" y2="206.0"/><text class="t-tick" x="56.0" y="210.0" text-anchor="end">60</text><line class="grid" x1="64" y1="162.0" x2="550" y2="162.0"/><text class="t-tick" x="56.0" y="166.0" text-anchor="end">70</text><line class="grid" x1="64" y1="118.0" x2="550" y2="118.0"/><text class="t-tick" x="56.0" y="122.0" text-anchor="end">80</text><line class="grid" x1="64" y1="74.0" x2="550" y2="74.0"/><text class="t-tick" x="56.0" y="78.0" text-anchor="end">90</text><line class="grid" x1="64" y1="30.0" x2="550" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">100</text><text class="t-tick" x="64.0" y="270.0" text-anchor="middle">1</text><text class="t-tick" x="185.5" y="270.0" text-anchor="middle">3</text><text class="t-tick" x="307.0" y="270.0" text-anchor="middle">9</text><text class="t-tick" x="428.5" y="270.0" text-anchor="middle">27</text><text class="t-tick" x="550.0" y="270.0" text-anchor="middle">81</text><line class="axis" x1="64" y1="250" x2="550" y2="250"/><polyline class="l2" points="64.0,192.4 185.5,153.4 307.0,100.0 428.5,48.3 550.0,30.6"/><g class="mark"><title>full numbers, 1: 63.1</title><circle class="s2 ring" cx="64.0" cy="192.4" r="5"/></g><g class="mark"><title>full numbers, 3: 72.0</title><circle class="s2 ring" cx="185.5" cy="153.4" r="5"/></g><g class="mark"><title>full numbers, 9: 84.1</title><circle class="s2 ring" cx="307.0" cy="100.0" r="5"/></g><g class="mark"><title>full numbers, 27: 95.8</title><circle class="s2 ring" cx="428.5" cy="48.3" r="5"/></g><g class="mark"><title>full numbers, 81: 99.9</title><circle class="s2 ring" cx="550.0" cy="30.6" r="5"/></g><polyline class="l1" points="64.0,192.4 185.5,165.8 307.0,120.4 428.5,65.9 550.0,33.6"/><g class="mark"><title>one bit each, 1: 63.1</title><circle class="s1 ring" cx="64.0" cy="192.4" r="5"/></g><g class="mark"><title>one bit each, 3: 69.1</title><circle class="s1 ring" cx="185.5" cy="165.8" r="5"/></g><g class="mark"><title>one bit each, 9: 79.4</title><circle class="s1 ring" cx="307.0" cy="120.4" r="5"/></g><g class="mark"><title>one bit each, 27: 91.8</title><circle class="s1 ring" cx="428.5" cy="65.9" r="5"/></g><g class="mark"><title>one bit each, 81: 99.2</title><circle class="s1 ring" cx="550.0" cy="33.6" r="5"/></g><line class="grid" x1="556.0" y1="30.6" x2="566.0" y2="30.6"/><rect class="s2" x="570.0" y="25.6" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="34.6" text-anchor="start">full numbers: 99.9</text><line class="grid" x1="556.0" y1="33.6" x2="566.0" y2="47.6"/><rect class="s1" x="570.0" y="42.6" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="51.6" text-anchor="start">one bit each: 99.2</text><text class="t-tick" x="307.0" y="290.0" text-anchor="middle">number of workers</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">right direction, %</text></svg><figcaption>A majority of one-bit votes is a little worse than a full average, and far cheaper to send. From our script, 200,000 rounds for each point.</figcaption></figure>

## A real run: AdamW against Lion at three batch sizes

We trained the small letter model of the [page before this one](optimizer-adafactor-and-8-bit-adam.md) again. Each row reads the same number of text pieces, 25,600, so a larger batch means fewer steps. Both optimizers got five learning rates to try, with two random starts each. Then the best rate ran with three new starts. Weight decay was 0.1 for AdamW and 1.0 for Lion.

| Batch | Steps | AdamW | Lion |
|---|---|---|---|
| 16 | 1,600 | 1.748 | 1.881 |
| 64 | 400 | 1.932 | 2.147 |
| 256 | 100 | 2.386 | 2.380 |

<figure class="fig"><svg viewBox="0 0 720 314" role="img" aria-label="Held-out loss of a letter model at three batch sizes. batch 16, 1,600 steps: AdamW 1.748, Lion 1.881. batch 64, 400 steps: AdamW 1.932, Lion 2.147. batch 256, 100 steps: AdamW 2.386, Lion 2.380."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="190.0" y1="20" x2="190.0" y2="280"/><text class="t-tick" x="190.0" y="296.0" text-anchor="middle">1.6</text><line class="grid" x1="278.0" y1="20" x2="278.0" y2="280"/><text class="t-tick" x="278.0" y="296.0" text-anchor="middle">1.8</text><line class="grid" x1="366.0" y1="20" x2="366.0" y2="280"/><text class="t-tick" x="366.0" y="296.0" text-anchor="middle">2.0</text><line class="grid" x1="454.0" y1="20" x2="454.0" y2="280"/><text class="t-tick" x="454.0" y="296.0" text-anchor="middle">2.2</text><line class="grid" x1="542.0" y1="20" x2="542.0" y2="280"/><text class="t-tick" x="542.0" y="296.0" text-anchor="middle">2.4</text><line class="grid" x1="630.0" y1="20" x2="630.0" y2="280"/><text class="t-tick" x="630.0" y="296.0" text-anchor="middle">2.6</text><text class="t-title" x="12.0" y="34.0" text-anchor="start">batch 16, 1,600 steps</text><text class="t-note" x="178.0" y="62.0" text-anchor="end">AdamW</text><line class="l3" x1="251.4" y1="58" x2="259.1" y2="58"/><g class="mark"><title>AdamW: 1.748, from 1.740 to 1.757</title><circle class="s3 ring" cx="255.0" cy="58" r="6"/></g><text class="t-note" x="644.0" y="62.0" text-anchor="start">1.748</text><text class="t-note" x="178.0" y="89.0" text-anchor="end">Lion</text><line class="l1" x1="311.4" y1="85" x2="315.4" y2="85"/><g class="mark"><title>Lion: 1.881, from 1.876 to 1.885</title><circle class="s1 ring" cx="313.8" cy="85" r="6"/></g><text class="t-note" x="644.0" y="89.0" text-anchor="start">1.881</text><text class="t-title" x="12.0" y="122.0" text-anchor="start">batch 64, 400 steps</text><text class="t-note" x="178.0" y="150.0" text-anchor="end">AdamW</text><line class="l3" x1="325.5" y1="146" x2="345.1" y2="146"/><g class="mark"><title>AdamW: 1.932, from 1.908 to 1.952</title><circle class="s3 ring" cx="336.2" cy="146" r="6"/></g><text class="t-note" x="644.0" y="150.0" text-anchor="start">1.932</text><text class="t-note" x="178.0" y="177.0" text-anchor="end">Lion</text><line class="l1" x1="420.5" y1="173" x2="439.5" y2="173"/><g class="mark"><title>Lion: 2.147, from 2.124 to 2.167</title><circle class="s1 ring" cx="430.6" cy="173" r="6"/></g><text class="t-note" x="644.0" y="177.0" text-anchor="start">2.147</text><text class="t-title" x="12.0" y="210.0" text-anchor="start">batch 256, 100 steps</text><text class="t-note" x="178.0" y="238.0" text-anchor="end">AdamW</text><line class="l3" x1="523.0" y1="234" x2="553.5" y2="234"/><g class="mark"><title>AdamW: 2.386, from 2.357 to 2.426</title><circle class="s3 ring" cx="535.8" cy="234" r="6"/></g><text class="t-note" x="644.0" y="238.0" text-anchor="start">2.386</text><text class="t-note" x="178.0" y="265.0" text-anchor="end">Lion</text><line class="l1" x1="532.5" y1="261" x2="534.4" y2="261"/><g class="mark"><title>Lion: 2.380, from 2.378 to 2.383</title><circle class="s1 ring" cx="533.4" cy="261" r="6"/></g><text class="t-note" x="644.0" y="265.0" text-anchor="start">2.380</text><text class="t-tick" x="410.0" y="312.0" text-anchor="middle">held-out loss, three seeds, lower is better</text></svg><figcaption>Loss on new text, lower is better. Lion is behind with small batches and level with the largest one.</figcaption></figure>

With small batches AdamW is clearly better. With a batch of 256 they are level, and Lion stores half as much. This fits the sign: a small batch gives a noisy gradient, and noise flips signs.

We also ran the two simpler rules with a batch of 64. Pure signSGD gets 2.269. The sign of a plain average with $$\beta = 0.9$$ gets 2.093, here even a little better than Lion. So most of the gain comes from averaging before the sign.

![A terminal window with three steps of Lion, the votes of several workers and the loss at three batch sizes](/img/writings/optimizers/o3_sign-run.png)

*The output of our script `o3_sign.py`.*

**What this does not show.** The model is tiny and the runs are short. The best rate of signSGD was the largest that we tried, so a larger one might help it. Lion's own paper tested far larger models.

## What the paper claims

Lion was not designed by a person. In 2023 a group at Google wrote optimizers as short programs, started from AdamW, and let a search change them at random. The search kept the programs that trained small models best. People then removed the parts that did nothing.

![The program of Lion from the paper, next to two graphs that compare it with AdamW](/img/writings/optimizers/o3-lion-program.png)

*From [Symbolic Discovery of Optimization Algorithms](https://arxiv.org/abs/2302.06675), Chen and others, 2023.*

The authors report a better result for a vision transformer on ImageNet, 77.44% against 75.48%. With strong changes to the pictures during training, the gap fell to 0.65 points. They also say openly where it does not help.

![A paragraph of the Lion paper on its limits, with the sentence about small batches highlighted](/img/writings/optimizers/o3-lion-limits.png)

*The same paper on its limits. On a large language data set, Lion and AdamW were equal.*

Others tested it later. In [a study from 2025](https://arxiv.org/abs/2509.02046) with careful tuning, Lion stayed close to AdamW on language models. In the [benchmark of 2026](https://arxiv.org/abs/2607.04033), with no weight decay, it was worse at 1 billion weights: a perplexity of 17.02 against 14.48.

## Lion at a glance

| | |
|---|---|
| Stores per weight | 1 number (4 bytes), half of Adam |
| Extra cost | none; the step is simpler than Adam's |
| Settings | $$\eta$$ 3 to 10 times smaller than for AdamW, $$\lambda$$ 3 to 10 times larger; $$\beta$$ 0.9 and 0.99 |
| Good at | large batches, less memory, large models for pictures |
| Weak at | small batches; it needs a schedule that ends low |
| Used by | [MPT-7B](https://www.databricks.com/blog/mpt-7b), a language model of MosaicML |

Do not take your learning rate from AdamW. A step of Adam is often far below $$\eta$$, but a step of Lion is always $$\eta$$.

> [!TAKEAWAYS]
> - The first step of Adam is already a pure sign.
> - The sign is the best step when no weight may move more than $$\eta$$.
> - Lion takes the sign of an average and stores one number for each weight.
> - Its step never shrinks by itself, so the learning rate must fall.
> - Later tests find it close to AdamW, not clearly better.

## Check yourself

<details>
<summary>A weight sees slopes 0.5, 0.5 and −3. What do signSGD and the sign of the average do?</summary>

signSGD steps down twice and up once: one step down in total. The average is $$-2/3$$, so its sign says up. They disagree.

</details>

<details>
<summary>Why does Lion need a smaller learning rate than AdamW?</summary>

Each of its steps has the full size $$\eta$$ for every weight. Adam's steps are smaller when the gradient is noisy.

</details>

<details>
<summary>With weight decay 0.5, at what size does the decay win over any vote?</summary>

Above $$1/0.5 = 2$$.

</details>

## The next problem

Lion knows the direction of each slope and nothing else. It cannot know how far the lowest point is. For that you need to know how fast the slope changes: the curvature. [Sophia](optimizer-sophia.md) finds a cheap way to measure it.

