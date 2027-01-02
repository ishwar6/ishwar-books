---
title: "Adam: Two Memories and a Fair Start"
description: "Adam joins momentum and RMSProp, and repairs their weak start. Every line of the rule derived, three steps by hand, and a small language model as a test."
date: 2027-01-02
tags: [optimizers, adagrad, adaptive-learning-rate, training]
series: "Optimizers from the Ground Up"
series_part: 7
motif: waves
accent: "#7c9cff"
---

A good hiker uses two things. One is a sense of direction: the path has gone down to the left for a while, so go on. The other is a sense of the ground: here it is rough, so take short steps. With only one of the two, the hiker gets lost or falls.

[Momentum](optimizer-momentum.md) is the sense of direction. [RMSProp](optimizer-rmsprop-and-adadelta.md) is the sense of the ground. **Adam** has both, and it became the standard way to train neural networks.

<figure class="fig sketch"><svg viewBox="0 0 600 440" role="img" aria-label="The slope goes into two boxes, the average of slopes and the average of squares. Each is divided by a number that corrects its start at 0. The first is divided by the root of the second, times the rate, and that is the step."><path class="sk-f0" d="M232 16L368 16Q380 16 380 28L380 58Q380 70 368 70L232 70Q220 70 220 58L220 28Q220 16 232 16Z"/><path class="sk-l0" d="M229.8 14.6 C261.1 17.2, 286.5 16.9, 366.3 14.6 M231.4 15.8 C278.5 17.4, 327.7 17.4, 367.9 15.2 M368 16 C375.1 14.6, 379.7 19.7, 380.5 29.7 M368.7 16.6 C378.4 15.5, 380.5 19.7, 380.7 30.2 M380 29.9 C380.6 39.1, 381.2 46.7, 379.6 60 M379.3 28.1 C379.1 36.5, 380.4 43.4, 380.4 58.9 M380 58 C378.6 65.7, 375.1 69.9, 366.7 72.2 M381.3 58.6 C378.9 64.7, 373.5 71, 365.7 67.7 M368.2 69.5 C319.4 71.8, 267.1 70.1, 234.2 71.3 M367 71 C335.5 69.4, 301.7 69.8, 233 69.8 M232 70 C225.6 71.8, 222 65.5, 218.3 56.6 M233.5 68.3 C224.5 72.1, 219 67.1, 222.3 59.2 M219.6 59.7 C222.1 46.3, 221.7 40, 220.4 29.3 M219.5 56.9 C219.4 46.1, 219.9 36.1, 220.3 28.6 M220 28 C220.7 21.7, 224.5 14.4, 233.3 14 M220.8 29.6 C221.5 19.3, 224.8 16.8, 233.6 17.7 M232 16 C232 16, 232 16, 232 16 M232 16 C232 16, 232 16, 232 16"/><text class="sk-t sk-b" x="300" y="49.8" font-size="20" text-anchor="middle">slope g</text><path class="sk-l1 sk-thick" d="M250.9 75.9 C231.5 80.8, 215.8 88.5, 159.6 109.3 M249.8 73 C216.8 86.6, 182.5 100.8, 160.4 106.9"/><path class="sk-l1" d="M159.9 108.3 C162 105.4, 162.8 104.1, 168.4 97.6 M160.1 108.1 C163.1 103.7, 166.6 100.1, 168.4 98.1"/><path class="sk-l1" d="M159.4 107.9 C162.1 109.2, 165.3 109.3, 172 111.1 M160.2 107.9 C162.5 108.2, 165.4 108.8, 172.5 110.5"/><path class="sk-l3 sk-thick" d="M351.6 72.5 C368.9 81.4, 388.4 88.4, 439.2 108.3 M351 75 C371.8 82.1, 393.1 89.8, 439.6 108.3"/><path class="sk-l3" d="M440.1 108.6 C436.7 108.4, 434.6 109.4, 427.4 109.8 M439.7 108.1 C436.8 108.9, 433.5 109.2, 427.2 110.3"/><path class="sk-l3" d="M439.7 108.2 C438.4 105.7, 437.1 104.5, 432.6 98.2 M439.8 107.8 C437.7 105.4, 435.3 102, 432.1 97.7"/><path class="sk-f1" d="M52 112L248 112Q260 112 260 124L260 176Q260 188 248 188L52 188Q40 188 40 176L40 124Q40 112 52 112Z"/><path class="sk-l1" d="M49.8 111.4 C92.9 110.5, 128.4 114.4, 246.8 111.4 M51.9 112.8 C109.7 114.9, 169.4 114.9, 249 111.5 M248 112 C256.4 111.5, 261.7 117.5, 258.8 125.2 M247.1 111 C258.3 113.5, 258.5 117.8, 258.8 125.9 M262.1 125.6 C258.5 136.8, 259.7 144.8, 261.4 177.9 M259.6 123.1 C259.5 141.4, 259.9 158.6, 259.6 176.7 M260 176 C259.5 185.5, 256.3 190, 247.5 190.2 M260.3 175.1 C260.3 183.9, 253.5 187.6, 245.9 185.9 M246.1 189.2 C183.1 187.8, 117.7 188.8, 54.1 188.3 M247.1 188.9 C192 190.1, 136.8 188.7, 52.9 188.7 M52 188 C45 189.5, 41.8 185.2, 38.9 175.4 M52.8 186.8 C42.5 189.6, 40.5 183.7, 42.1 175.8 M41.3 177.2 C42.7 161, 41.8 150.2, 38.7 124.4 M40.1 174.9 C40.2 157.9, 39 140.1, 39.5 124.1 M40 124 C39.2 117.2, 42.9 111, 52.4 110.1 M39.4 125 C40.5 117.1, 43.1 111.2, 52.6 112.9 M52 112 C52 112, 52 112, 52 112 M52 112 C52 112, 52 112, 52 112"/><text class="sk-t sk-b" x="150" y="144" font-size="20" text-anchor="middle">m: which way</text><text class="sk-t" x="150" y="169.6" font-size="20" text-anchor="middle">average of g</text><path class="sk-f3" d="M352 112L548 112Q560 112 560 124L560 176Q560 188 548 188L352 188Q340 188 340 176L340 124Q340 112 352 112Z"/><path class="sk-l3" d="M352.9 110.3 C390.3 116.1, 430 112.3, 548.1 114.1 M352.3 112 C415.4 111, 476.8 110.4, 547.2 111.2 M548 112 C554.7 111, 561.9 116.5, 559.2 122 M546.3 110.7 C554.7 110.1, 561.8 113.8, 559.2 125.1 M558 126.2 C560.9 142.2, 558.4 158.6, 559.8 177.8 M560.6 123.3 C560.8 138.8, 561.3 153.4, 560.5 175.7 M560 176 C561.5 183.9, 555.9 187.7, 547.7 187.7 M560.2 177.4 C557.6 185.5, 555.7 186.6, 548.1 190.2 M549 190.1 C477.7 184.6, 409.2 184.7, 354.1 188.8 M548.7 188.9 C485.5 188.9, 422.7 188.8, 351.9 188.8 M352 188 C345.5 187.5, 341.8 183.6, 342.1 174.9 M354 186.9 C342.9 188.8, 341.4 183.5, 338.4 178.5 M340.3 174 C340.5 165.6, 340.8 151.6, 339.1 124.9 M340.8 175.5 C340.9 162.9, 340.7 149.3, 339.1 124.9 M340 124 C339.6 117.7, 343.9 111.7, 354.1 112 M339.8 124.3 C340.4 116, 346.5 113.8, 351 110.7 M352 112 C352 112, 352 112, 352 112 M352 112 C352 112, 352 112, 352 112"/><text class="sk-t sk-b" x="450" y="144" font-size="20" text-anchor="middle">v: how large</text><text class="sk-t" x="450" y="169.6" font-size="20" text-anchor="middle">average of g × g</text><path class="sk-l1 sk-thick" d="M149.7 193.6 C150.9 198.7, 151 202.2, 151.4 222.3 M150.7 191.2 C149.8 202.3, 150.2 213.5, 149.7 220.9"/><path class="sk-l1" d="M149.4 222.2 C148.1 219.7, 146.7 217, 142.7 210.3 M150.4 222.2 C147.4 217.9, 144.9 213.9, 143.4 211.2"/><path class="sk-l1" d="M150.6 221.7 C151.4 219.3, 152.6 217.1, 156.6 211.3 M149.7 221.9 C152.9 217.5, 155.3 213.2, 156.9 211.1"/><path class="sk-l3 sk-thick" d="M450.3 190.1 C452.2 195.9, 451.6 203, 451 221.4 M449.6 190.9 C450.3 197.6, 449.5 205, 451.1 222.3"/><path class="sk-l3" d="M449.7 222.5 C448.5 220.2, 446.8 217.3, 442.6 211.6 M450 222.1 C448.4 219.2, 447.2 216.9, 443.1 210.9"/><path class="sk-l3" d="M449.2 222.1 C451.8 219.9, 452.7 217.4, 456.4 211 M450.1 221.8 C451.4 218.9, 453.3 216.2, 456.6 210.8"/><path class="sk-f2" d="M52 226L248 226Q260 226 260 238L260 268Q260 280 248 280L52 280Q40 280 40 268L40 238Q40 226 52 226Z"/><path class="sk-l2" d="M52.9 225.1 C90.1 226.9, 132.3 227.3, 248.6 224.5 M52.8 226.9 C105.6 225.7, 158.7 225.1, 248.3 225.5 M248 226 C256 225.8, 259.5 228, 261.9 239.9 M249.2 227.5 C254.6 226.1, 259.8 230, 262.4 238.7 M260.2 239.9 C258.9 245.5, 261.4 254.3, 261.6 269.7 M261 238.5 C261.2 247.9, 260.9 259.2, 259.8 267.5 M260 268 C257.9 277.8, 257.1 281.8, 248.5 279.6 M259.2 267.8 C259 273.7, 255.8 282.2, 248.2 282.4 M246.9 279.4 C183.4 283.7, 123.5 282.1, 54.1 279.9 M248.8 280.8 C176.5 278.6, 106.9 278.9, 51.8 279.5 M52 280 C44.9 279.1, 41.6 277.3, 38.2 267.7 M53.3 279.4 C45.9 280.4, 37.9 274, 38.2 269.2 M42.1 269.9 C39.8 259.1, 39.8 245.4, 41.7 238 M39.2 267.5 C39.6 261.7, 39.8 255.5, 40.5 238.4 M40 238 C38.1 231.2, 42.3 226.2, 53.2 226.2 M38.4 237.7 C39.4 231.8, 44.7 226.1, 50 223.9 M52 226 C52 226, 52 226, 52 226 M52 226 C52 226, 52 226, 52 226"/><text class="sk-t" x="150" y="259.8" font-size="20" text-anchor="middle">m / (1 − β₁ᵗ)</text><path class="sk-f2" d="M352 226L548 226Q560 226 560 238L560 268Q560 280 548 280L352 280Q340 280 340 268L340 238Q340 226 352 226Z"/><path class="sk-l2" d="M351.7 224 C391.9 222.9, 429.5 224.5, 549.9 227.1 M351 226.1 C409.2 227, 466.1 225.8, 548.7 225.2 M548 226 C554.3 225.3, 559.7 231.4, 557.9 236.6 M548.3 227.3 C556 227.8, 558.1 231, 557.8 238 M560.5 236 C561.2 248.1, 560.1 262.4, 560 269.7 M559.8 238.7 C559.3 246.4, 559.1 256, 560.6 268.7 M560 268 C560 276.1, 556.7 279.6, 548.7 281.5 M559.1 270.1 C561.4 275.3, 557.9 281.3, 550.4 281.8 M549.8 280.3 C482.4 280.5, 415 278, 354.1 280.3 M548.2 280.8 C470 277.4, 392.8 279.1, 353 279.7 M352 280 C345.4 281.6, 341.6 275.6, 341.4 267.2 M350 279.4 C346.3 279.6, 338.8 273.8, 339.6 266.8 M341.1 266.6 C338.6 258.4, 339.7 249.5, 342.1 238.5 M339.9 268.2 C340.1 258.7, 339.2 248.8, 340.1 237.1 M340 238 C338.5 231.8, 343.3 226.9, 350.6 228.1 M338.9 237 C339.2 230.6, 343 223.7, 353.5 226.6 M352 226 C352 226, 352 226, 352 226 M352 226 C352 226, 352 226, 352 226"/><text class="sk-t" x="450" y="259.8" font-size="20" text-anchor="middle">v / (1 − β₂ᵗ)</text><path class="sk-l1 sk-thick" d="M158.4 285.2 C173.7 294.7, 192.1 301.5, 238.8 325.4 M159.4 283.3 C184.2 298.4, 208.7 311.9, 239 325"/><path class="sk-l1" d="M240.6 326 C237.4 326.5, 235.6 326.5, 227.1 327.5 M239.9 326.2 C236.1 326.5, 231.4 326.6, 226.8 327.1"/><path class="sk-l1" d="M240.1 325.6 C239.4 323.9, 237.1 322, 233.8 315 M240.1 326 C237.8 322.1, 235 317.9, 233.2 315.1"/><path class="sk-l3 sk-thick" d="M439.1 281.8 C423.1 291.2, 408.7 301.7, 358.4 324.5 M440.5 283.1 C409.6 299.4, 380 315.9, 360.4 326.4"/><path class="sk-l3" d="M359.2 326.4 C361.8 323.2, 362.1 322.1, 366.7 315.3 M360.3 326.2 C362.4 321.5, 365.1 317.1, 367 314.9"/><path class="sk-l3" d="M360.3 326 C362.1 326.8, 365.1 327, 373.4 326.5 M359.7 325.9 C363.1 326, 365.9 325.9, 372.7 326.7"/><path class="sk-f4" d="M162 330L438 330Q450 330 450 342L450 394Q450 406 438 406L162 406Q150 406 150 394L150 342Q150 330 162 330Z"/><path class="sk-l4" d="M161.8 329.1 C217.6 333.4, 273.5 331, 436.5 331.5 M161.6 330.8 C228.5 329.6, 294.4 330.4, 437.7 329.6 M438 330 C445.7 330.1, 451.7 332.9, 450.6 340.1 M436.8 329.7 C445.9 328.8, 451.1 332.2, 451 341.6 M448.2 344.1 C448.9 355.5, 448.4 371.8, 451.8 395.5 M450.1 341.7 C449.8 362.3, 450.9 381.2, 449.9 394.5 M450 394 C450.8 404, 447.9 407.7, 439.5 407.5 M448.2 394.6 C447.8 402.5, 448 405.8, 435.6 408 M437.8 407.5 C353.4 404.2, 269.7 404.4, 163.6 405.5 M438.2 406.5 C373.1 406.2, 307.1 406.1, 162.7 406.4 M162 406 C154.8 407.2, 151.4 403.3, 151.9 394 M163.7 405.9 C154.3 405.1, 150.3 403.5, 149.4 396.5 M148.4 392.1 C148 381.3, 148.8 368.2, 150.3 341.6 M150.5 394.2 C150 379.4, 149.5 362.5, 149.3 342.8 M150 342 C151.5 335.3, 156 331.5, 164.1 327.9 M151.9 340.4 C148.2 336.4, 156.4 331.1, 162.5 329.8 M162 330 C162 330, 162 330, 162 330 M162 330 C162 330, 162 330, 162 330"/><text class="sk-t sk-b" x="300" y="362" font-size="20" text-anchor="middle">corrected m / root of v</text><text class="sk-t" x="300" y="387.6" font-size="20" text-anchor="middle">times the learning rate</text><text class="sk-t" x="300" y="432" font-size="21" text-anchor="middle">the step for this weight</text></svg><figcaption>Each slope goes into two memories. One keeps the direction, and one keeps the size. Both are corrected for their start at 0. Then one is divided by the root of the other.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 720 320" role="img" aria-label="Step length for a steady slope. Without the correction it starts at 3.2, rises to 6.6 at step 12 and is still 1.26 at step 1,000. With it, it is always 1."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="270.0" x2="570" y2="270.0"/><text class="t-tick" x="56.0" y="274.0" text-anchor="end">0</text><line class="grid" x1="64" y1="236.3" x2="570" y2="236.3"/><text class="t-tick" x="56.0" y="240.3" text-anchor="end">1</text><line class="grid" x1="64" y1="202.6" x2="570" y2="202.6"/><text class="t-tick" x="56.0" y="206.6" text-anchor="end">2</text><line class="grid" x1="64" y1="168.9" x2="570" y2="168.9"/><text class="t-tick" x="56.0" y="172.9" text-anchor="end">3</text><line class="grid" x1="64" y1="135.1" x2="570" y2="135.1"/><text class="t-tick" x="56.0" y="139.1" text-anchor="end">4</text><line class="grid" x1="64" y1="101.4" x2="570" y2="101.4"/><text class="t-tick" x="56.0" y="105.4" text-anchor="end">5</text><line class="grid" x1="64" y1="67.7" x2="570" y2="67.7"/><text class="t-tick" x="56.0" y="71.7" text-anchor="end">6</text><line class="grid" x1="64" y1="34.0" x2="570" y2="34.0"/><text class="t-tick" x="56.0" y="38.0" text-anchor="end">7</text><text class="t-tick" x="64.0" y="290.0" text-anchor="middle">1</text><text class="t-tick" x="190.5" y="290.0" text-anchor="middle">10</text><text class="t-tick" x="317.0" y="290.0" text-anchor="middle">100</text><text class="t-tick" x="443.5" y="290.0" text-anchor="middle">1,000</text><text class="t-tick" x="570.0" y="290.0" text-anchor="middle">10,000</text><line class="axis" x1="64" y1="270" x2="570" y2="270"/><polyline class="l2" points="64.0,163.4 102.1,126.7 124.4,103.1 140.2,86.5 152.4,74.6 162.4,65.8 170.9,59.5 178.2,54.9 190.5,49.9 200.5,48.5 212.8,50.6 222.8,55.5 233.8,64.0 243.0,73.2 254.4,86.6 263.8,98.6 274.3,112.3 285.1,126.0 295.8,138.6 306.8,150.6 317.0,160.7 327.5,170.2 338.2,178.8 348.7,186.5 359.1,193.4 369.7,199.7 380.2,205.2 390.8,210.2 401.3,214.7 411.8,218.6 422.4,222.0 432.9,225.0 443.5,227.6 454.1,229.8 464.6,231.6 475.1,233.0 485.7,234.1 496.2,235.0 506.7,235.5 517.3,235.9 527.8,236.1 538.4,236.2 548.9,236.3 559.5,236.3 570.0,236.3"/><polyline class="l3" points="64.0,236.3 102.1,236.3 124.4,236.3 140.2,236.3 152.4,236.3 162.4,236.3 170.9,236.3 178.2,236.3 190.5,236.3 200.5,236.3 212.8,236.3 222.8,236.3 233.8,236.3 243.0,236.3 254.4,236.3 263.8,236.3 274.3,236.3 285.1,236.3 295.8,236.3 306.8,236.3 317.0,236.3 327.5,236.3 338.2,236.3 348.7,236.3 359.1,236.3 369.7,236.3 380.2,236.3 390.8,236.3 401.3,236.3 411.8,236.3 422.4,236.3 432.9,236.3 443.5,236.3 454.1,236.3 464.6,236.3 475.1,236.3 485.7,236.3 496.2,236.3 506.7,236.3 517.3,236.3 527.8,236.3 538.4,236.3 548.9,236.3 559.5,236.3 570.0,236.3"/><rect class="s2" x="584" y="231.3" width="10" height="10" rx="2"/><text class="t-note" x="600.0" y="240.3" text-anchor="start">not corrected</text><rect class="s3" x="584" y="249.3" width="10" height="10" rx="2"/><text class="t-note" x="600.0" y="258.3" text-anchor="start">corrected</text><text class="t-tick" x="317.0" y="310.0" text-anchor="middle">step (equal distances are equal factors)</text><text class="t-tick" x="14.0" y="20.0" text-anchor="start">step length / learning rate</text></svg><figcaption>The step length for a steady slope. Without the correction the first steps are up to 6.6 times too long, and it takes thousands of steps until that is gone. With it, the length is 1 from the start.</figcaption></figure>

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

<figure class="scene3d"><div class="scene3d-box" data-scene="opt_o2_adam"></div><figcaption>Momentum alone rolls far past the goal. RMSProp alone arrives and then hops around it. Adam goes a little too far, turns back, and comes close.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 720 320" role="img" aria-label="Loss of a small language model on new text over 1,000 steps, each rule at its best rate. At the end: plain 2.47, momentum 0.9 2.27, RMSProp 2.10, Adam 1.77."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="270.0" x2="560" y2="270.0"/><text class="t-tick" x="56.0" y="274.0" text-anchor="end">1.5</text><line class="grid" x1="64" y1="211.0" x2="560" y2="211.0"/><text class="t-tick" x="56.0" y="215.0" text-anchor="end">2</text><line class="grid" x1="64" y1="152.0" x2="560" y2="152.0"/><text class="t-tick" x="56.0" y="156.0" text-anchor="end">2.5</text><line class="grid" x1="64" y1="93.0" x2="560" y2="93.0"/><text class="t-tick" x="56.0" y="97.0" text-anchor="end">3</text><line class="grid" x1="64" y1="34.0" x2="560" y2="34.0"/><text class="t-tick" x="56.0" y="38.0" text-anchor="end">3.5</text><text class="t-tick" x="119.1" y="290.0" text-anchor="middle">200</text><text class="t-tick" x="229.3" y="290.0" text-anchor="middle">400</text><text class="t-tick" x="339.6" y="290.0" text-anchor="middle">600</text><text class="t-tick" x="449.8" y="290.0" text-anchor="middle">800</text><text class="t-tick" x="560.0" y="290.0" text-anchor="middle">1,000</text><line class="axis" x1="64" y1="270" x2="560" y2="270"/><polyline class="l2" points="64.0,107.2 119.1,127.4 174.2,134.9 229.3,141.8 284.4,147.9 339.6,150.1 394.7,152.1 449.8,153.5 504.9,152.6 560.0,155.9"/><g class="mark"><title>plain, 100: 2.88</title><circle class="s2 ring" cx="64.0" cy="107.2" r="4.5"/></g><g class="mark"><title>plain, 200: 2.71</title><circle class="s2 ring" cx="119.1" cy="127.4" r="4.5"/></g><g class="mark"><title>plain, 300: 2.65</title><circle class="s2 ring" cx="174.2" cy="134.9" r="4.5"/></g><g class="mark"><title>plain, 400: 2.59</title><circle class="s2 ring" cx="229.3" cy="141.8" r="4.5"/></g><g class="mark"><title>plain, 500: 2.54</title><circle class="s2 ring" cx="284.4" cy="147.9" r="4.5"/></g><g class="mark"><title>plain, 600: 2.52</title><circle class="s2 ring" cx="339.6" cy="150.1" r="4.5"/></g><g class="mark"><title>plain, 700: 2.5</title><circle class="s2 ring" cx="394.7" cy="152.1" r="4.5"/></g><g class="mark"><title>plain, 800: 2.49</title><circle class="s2 ring" cx="449.8" cy="153.5" r="4.5"/></g><g class="mark"><title>plain, 900: 2.49</title><circle class="s2 ring" cx="504.9" cy="152.6" r="4.5"/></g><g class="mark"><title>plain, 1,000: 2.47</title><circle class="s2 ring" cx="560.0" cy="155.9" r="4.5"/></g><polyline class="l1" points="64.0,74.3 119.1,139.7 174.2,150.4 229.3,153.9 284.4,157.0 339.6,158.8 394.7,162.6 449.8,167.4 504.9,174.8 560.0,179.1"/><g class="mark"><title>momentum 0.9, 100: 3.16</title><circle class="s1 ring" cx="64.0" cy="74.3" r="4.5"/></g><g class="mark"><title>momentum 0.9, 200: 2.6</title><circle class="s1 ring" cx="119.1" cy="139.7" r="4.5"/></g><g class="mark"><title>momentum 0.9, 300: 2.51</title><circle class="s1 ring" cx="174.2" cy="150.4" r="4.5"/></g><g class="mark"><title>momentum 0.9, 400: 2.48</title><circle class="s1 ring" cx="229.3" cy="153.9" r="4.5"/></g><g class="mark"><title>momentum 0.9, 500: 2.46</title><circle class="s1 ring" cx="284.4" cy="157.0" r="4.5"/></g><g class="mark"><title>momentum 0.9, 600: 2.44</title><circle class="s1 ring" cx="339.6" cy="158.8" r="4.5"/></g><g class="mark"><title>momentum 0.9, 700: 2.41</title><circle class="s1 ring" cx="394.7" cy="162.6" r="4.5"/></g><g class="mark"><title>momentum 0.9, 800: 2.37</title><circle class="s1 ring" cx="449.8" cy="167.4" r="4.5"/></g><g class="mark"><title>momentum 0.9, 900: 2.31</title><circle class="s1 ring" cx="504.9" cy="174.8" r="4.5"/></g><g class="mark"><title>momentum 0.9, 1,000: 2.27</title><circle class="s1 ring" cx="560.0" cy="179.1" r="4.5"/></g><polyline class="l3" points="64.0,146.1 119.1,152.1 174.2,157.6 229.3,163.3 284.4,174.3 339.6,183.0 394.7,191.9 449.8,194.8 504.9,199.8 560.0,199.7"/><g class="mark"><title>RMSProp, 100: 2.55</title><circle class="s3 ring" cx="64.0" cy="146.1" r="4.5"/></g><g class="mark"><title>RMSProp, 200: 2.5</title><circle class="s3 ring" cx="119.1" cy="152.1" r="4.5"/></g><g class="mark"><title>RMSProp, 300: 2.45</title><circle class="s3 ring" cx="174.2" cy="157.6" r="4.5"/></g><g class="mark"><title>RMSProp, 400: 2.4</title><circle class="s3 ring" cx="229.3" cy="163.3" r="4.5"/></g><g class="mark"><title>RMSProp, 500: 2.31</title><circle class="s3 ring" cx="284.4" cy="174.3" r="4.5"/></g><g class="mark"><title>RMSProp, 600: 2.24</title><circle class="s3 ring" cx="339.6" cy="183.0" r="4.5"/></g><g class="mark"><title>RMSProp, 700: 2.16</title><circle class="s3 ring" cx="394.7" cy="191.9" r="4.5"/></g><g class="mark"><title>RMSProp, 800: 2.14</title><circle class="s3 ring" cx="449.8" cy="194.8" r="4.5"/></g><g class="mark"><title>RMSProp, 900: 2.09</title><circle class="s3 ring" cx="504.9" cy="199.8" r="4.5"/></g><g class="mark"><title>RMSProp, 1,000: 2.1</title><circle class="s3 ring" cx="560.0" cy="199.7" r="4.5"/></g><polyline class="l4" points="64.0,152.8 119.1,165.3 174.2,183.8 229.3,200.5 284.4,210.9 339.6,220.7 394.7,225.8 449.8,231.6 504.9,235.6 560.0,238.4"/><g class="mark"><title>Adam, 100: 2.49</title><circle class="s4 ring" cx="64.0" cy="152.8" r="4.5"/></g><g class="mark"><title>Adam, 200: 2.39</title><circle class="s4 ring" cx="119.1" cy="165.3" r="4.5"/></g><g class="mark"><title>Adam, 300: 2.23</title><circle class="s4 ring" cx="174.2" cy="183.8" r="4.5"/></g><g class="mark"><title>Adam, 400: 2.09</title><circle class="s4 ring" cx="229.3" cy="200.5" r="4.5"/></g><g class="mark"><title>Adam, 500: 2</title><circle class="s4 ring" cx="284.4" cy="210.9" r="4.5"/></g><g class="mark"><title>Adam, 600: 1.92</title><circle class="s4 ring" cx="339.6" cy="220.7" r="4.5"/></g><g class="mark"><title>Adam, 700: 1.87</title><circle class="s4 ring" cx="394.7" cy="225.8" r="4.5"/></g><g class="mark"><title>Adam, 800: 1.83</title><circle class="s4 ring" cx="449.8" cy="231.6" r="4.5"/></g><g class="mark"><title>Adam, 900: 1.79</title><circle class="s4 ring" cx="504.9" cy="235.6" r="4.5"/></g><g class="mark"><title>Adam, 1,000: 1.77</title><circle class="s4 ring" cx="560.0" cy="238.4" r="4.5"/></g><rect class="s2" x="574" y="150.9" width="10" height="10" rx="2"/><text class="t-note" x="590.0" y="159.9" text-anchor="start">plain</text><rect class="s1" x="574" y="174.1" width="10" height="10" rx="2"/><text class="t-note" x="590.0" y="183.1" text-anchor="start">momentum 0.9</text><rect class="s3" x="574" y="194.7" width="10" height="10" rx="2"/><text class="t-note" x="590.0" y="203.7" text-anchor="start">RMSProp</text><rect class="s4" x="574" y="233.4" width="10" height="10" rx="2"/><text class="t-note" x="590.0" y="242.4" text-anchor="start">Adam</text><text class="t-tick" x="312.0" y="310.0" text-anchor="middle">step</text><text class="t-tick" x="14.0" y="20.0" text-anchor="start">loss on new text</text></svg><figcaption>The loss on new text during 1,000 steps, each rule with its best rate. This is the first run of each, and the table shows the average of three. At the end every idea has made the loss lower, and Adam has both ideas.</figcaption></figure>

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

