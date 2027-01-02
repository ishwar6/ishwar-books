---
title: "A Dial for Thinking"
description: "One model that thinks briefly or for a long time, set by a number from 1 to 100. We build the price for each token, derive why it works, and read the curves with care."
part: 12
covers: "§5.1.4, §5.3.3, Table 2, Figures 9, 11 and 12, Appendices B.2, B.3 and C"
date: 2027-01-02
tags: [deepseek, reinforcement-learning, reasoning, test-time-compute, llm]
---

"How long should I think about it?" asks Mira's new assistant.

It is a fair question. If you ask for the way to the kitchen, the answer should not take an hour. If you ask for a mistake in a contract, please take the hour.

Many models that reason write their thoughts down, token by token, and each token costs work. Until now you often had to choose between a quick model and a careful one. This page is about one model with a dial.

## Just tell it {§5.1.4}

> [!PAPER] · §5.1.4 · page 29
> [![The effort is a number in the instruction](/img/papers/deepseek-v41/p12-effort.png)](/img/papers/deepseek-v41/p12-effort.png)
>
> **What it says:** the authors use "a scalar effort level" as "an explicit conditioning signal". They put one line before the instructions of the model: the effort, in a range from 1 to 100, where "higher values request more thorough reasoning".
>
> **What it means:**
>
> **Scalar** means a single number. The whole dial is a line of text. There is no second model and no switch inside.

But why should a model think less because it reads the number 25? It must learn in training that 25 means "tokens are dear today". So the authors let the number change the reward.

## The price of a token {§5.1.4}

> [!PAPER] · §5.1.4 · page 29
> [![Equations 9 and 10: the price falls with the effort](/img/papers/deepseek-v41/p12-penalty.png)](/img/papers/deepseek-v41/p12-penalty.png)
>
> **What it says:** each answer gets a deduction for its length. The price "decreases exponentially with the requested effort". The first setting, $$k_0$$, controls "the overall pressure toward shorter reasoning".
>
> **What it means:**
>
> Each answer gets a reward in training, and from it we subtract a fee for its length. The price $$k(b)$$ is for $$L_{norm}$$ tokens, not for one. With a small effort it is high, and with a large effort nearly zero. The fee never grows beyond $$C_{max}$$.

The fee for one answer:

$$
r^{\text{len}} = -\min\left\{C_{max},\; k(b)\, \frac{\ell}{L_{norm}}\right\}
$$

And its price, which depends on the effort:

$$
k(b) = k_0 \exp\left(-\frac{b - b_{min}}{\tau}\right), \qquad \tau = \lambda\, \overline{\Delta b}
$$

| Sign | Meaning | Our example |
|---|---|---|
| $$b$$ | the effort | 25, 50, 75, 100 |
| $$\ell$$ | number of tokens of thinking | 10,000 |
| $$L_{norm}$$ | a reference length | 10,000 |
| $$C_{max}$$ | the largest possible fee | 0.5 |
| $$k_0$$ | the price at the lowest effort | 0.3 |
| $$b_{min}$$ | the lowest effort in training | 25 |
| $$\tau$$ | how fast the price falls | 30 |
| $$\lambda, \overline{\Delta b}$$ | a factor, and the average step between the trained efforts | $$1.2 \times 25 = 30$$ |

The paper does not publish its values. Ours are only for calculating. For an answer with 10,000 tokens:

- At effort 25: $$k = 0.3 \times e^{0} = 0.3$$. The fee is 0.3.
- At effort 50: $$k = 0.3 \times e^{-25/30} = 0.13$$. The fee is 0.13.
- At effort 100: $$k = 0.3 \times e^{-75/30} = 0.025$$. The fee is 0.025.

Why is there a largest fee? Without it, a very long but correct answer could end up with less reward than a short wrong one. Say a right answer earns 1 and a wrong one 0. With a limit of 0.5, being right then always pays more than being brief.

## Compare like with like {§5.1.4}

> [!PAPER] · §5.1.4 · page 29
> [![Equation 8: answers form groups with the same effort](/img/papers/deepseek-v41/p12-groups.png)](/img/papers/deepseek-v41/p12-groups.png)
>
> **What it says:** for each question, several answers are written at each effort. Answers with the same question and effort "form a subgroup". So answers from different levels "are not directly compared".
>
> **What it means:**
>
> Equation 8 says only this: take question $$x$$ and effort $$b$$, and let the model write $$M_b$$ answers. In this kind of training, an answer is good if it is better than the average of its group.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="One question, asked at two settings. Answers are compared only inside their own group."><path class="sk-f4" d="M222 20L378 20Q390 20 390 32L390 58Q390 70 378 70L222 70Q210 70 210 58L210 32Q210 20 222 20Z"/><path class="sk-l4" d="M219.8 18.6 C255.1 21.4, 284.5 21.1, 376.3 18.6 M221.4 19.8 C275.5 21.7, 331.7 21.7, 377.9 19.2 M378 20 C385.1 18.6, 389.7 23.7, 390.5 33.7 M378.7 20.6 C388.4 19.5, 390.5 23.7, 390.7 34.2 M390 33.9 C390.6 41.9, 391.2 48.2, 389.6 60 M389.3 32.1 C389.1 39.5, 390.4 45.2, 390.4 58.9 M390 58 C388.6 65.7, 385.1 69.9, 376.7 72.2 M391.3 58.6 C388.9 64.7, 383.5 71, 375.7 67.7 M378.2 69.5 C322.1 72, 262.5 70.3, 224.2 71.3 M377 71 C340.6 69.3, 302 69.7, 223 69.8 M222 70 C215.6 71.8, 212 65.5, 208.3 56.6 M223.5 68.3 C214.5 72.1, 209 67.1, 212.3 59.2 M209.6 59.7 C212.1 47.6, 211.7 42.7, 210.4 33.3 M209.5 56.9 C209.4 47.6, 209.9 39, 210.3 32.6 M210 32 C210.7 25.7, 214.5 18.4, 223.3 18 M210.8 33.6 C211.5 23.3, 214.8 20.8, 223.6 21.7 M222 20 C222 20, 222 20, 222 20 M222 20 C222 20, 222 20, 222 20"/><text class="sk-t sk-b" x="300" y="51.8" font-size="20" text-anchor="middle">one question</text><path class="sk-l0" d="M250.9 75.9 C231.6 81.2, 215.8 89.3, 159.6 111.3 M249.8 73 C216.8 87.3, 182.5 102.3, 160.4 108.9"/><path class="sk-l0" d="M159.9 110.3 C162 107.3, 162.7 106, 168.2 99.5 M160.1 110.1 C163.1 105.7, 166.5 102, 168.2 99.9"/><path class="sk-l0" d="M159.4 109.9 C162.1 111.1, 165.3 111.2, 172.1 112.8 M160.2 109.9 C162.5 110.2, 165.4 110.7, 172.5 112.3"/><path class="sk-l0" d="M351.6 72.5 C368.9 81.8, 388.4 89.2, 439.2 110.3 M351 75 C371.8 82.6, 393.1 90.8, 439.6 110.3"/><path class="sk-l0" d="M440.1 110.6 C436.7 110.3, 434.6 111.3, 427.4 111.6 M439.7 110.1 C436.8 110.8, 433.4 111.1, 427.2 112.1"/><path class="sk-l0" d="M439.7 110.2 C438.4 107.6, 437.2 106.5, 432.8 100.1 M439.8 109.8 C437.8 107.3, 435.4 103.9, 432.3 99.6"/><path class="sk-f2" d="M42 116L258 116Q270 116 270 128L270 234Q270 246 258 246L42 246Q30 246 30 234L30 128Q30 116 42 116Z"/><path class="sk-l2" d="M40.1 115.5 C86.7 114.8, 126.7 118.1, 256.9 115.5 M41.9 116.7 C105.8 118.8, 171.3 118.8, 258.8 115.6 M258 116 C266.4 115.5, 271.7 121.5, 268.8 129.2 M257.1 115 C268.3 117.5, 268.5 121.8, 268.8 129.9 M272.1 129.6 C268.4 152.5, 269.6 172.2, 271.4 235.9 M269.6 127.1 C269.1 163.6, 269.5 199, 269.6 234.7 M270 234 C269.5 243.5, 266.3 248, 257.5 248.2 M270.3 233.1 C270.3 241.9, 263.5 245.6, 255.9 243.9 M256.4 247.1 C186.6 245.9, 114.6 246.7, 43.9 246.3 M257.2 246.8 C196.4 247.9, 135.4 246.7, 42.7 246.6 M42 246 C35 247.5, 31.8 243.2, 28.9 233.4 M42.8 244.8 C32.5 247.6, 30.5 241.7, 32.1 233.8 M31.3 235.2 C33.3 204.7, 32.5 179.6, 28.7 128.4 M30.1 232.9 C30 197.5, 28.8 161.4, 29.5 128.1 M30 128 C29.2 121.2, 32.9 115, 42.4 114.1 M29.4 129 C30.5 121.1, 33.1 115.2, 42.6 116.9 M42 116 C42 116, 42 116, 42 116 M42 116 C42 116, 42 116, 42 116"/><text class="sk-t sk-b" x="150" y="162.2" font-size="20" text-anchor="middle">effort 25</text><text class="sk-t" x="150" y="187.8" font-size="20" text-anchor="middle">each token is dear</text><text class="sk-t" x="150" y="213.4" font-size="20" text-anchor="middle">extra tokens cost</text><path class="sk-f3" d="M342 116L558 116Q570 116 570 128L570 234Q570 246 558 246L342 246Q330 246 330 234L330 128Q330 116 342 116Z"/><path class="sk-l3" d="M342.8 114.5 C384.4 119.8, 428 116.5, 558.1 117.8 M342.3 116 C411.7 115, 479.7 114.5, 557.3 115.3 M558 116 C564.7 115, 571.9 120.5, 569.2 126 M556.3 114.7 C564.7 114.1, 571.8 117.8, 569.2 129.1 M568 130.2 C570.9 165, 568.4 200, 569.8 235.8 M570.6 127.3 C571.1 158.4, 571.6 188.7, 570.5 233.7 M570 234 C571.5 241.9, 565.9 245.7, 557.7 245.7 M570.2 235.4 C567.6 243.5, 565.7 244.6, 558.1 248.2 M558.8 247.8 C480.8 242.9, 405 243, 343.9 246.7 M558.6 246.8 C489.1 246.9, 420 246.8, 341.9 246.7 M342 246 C335.5 245.5, 331.8 241.6, 332.1 232.9 M344 244.9 C332.9 246.8, 331.4 241.5, 328.4 236.5 M330.3 232 C330.8 211.4, 331.2 185.2, 329.1 128.9 M330.8 233.5 C330.9 207.4, 330.7 180.3, 329.1 128.9 M330 128 C329.6 121.7, 333.9 115.7, 344.1 116 M329.8 128.3 C330.4 120, 336.5 117.8, 341 114.7 M342 116 C342 116, 342 116, 342 116 M342 116 C342 116, 342 116, 342 116"/><text class="sk-t sk-b" x="450" y="162.2" font-size="20" text-anchor="middle">effort 100</text><text class="sk-t" x="450" y="187.8" font-size="20" text-anchor="middle">tokens are cheap</text><text class="sk-t" x="450" y="213.4" font-size="20" text-anchor="middle">long ones may win</text><text class="sk-t" x="300" y="192" font-size="30" text-anchor="middle">|</text><text class="sk-t" x="300" y="290" font-size="21" text-anchor="middle">never compared across the wall</text></svg><figcaption>An answer is compared only with others at the same effort. The example below shows why.</figcaption></figure>

Here are two answers at effort 25. Both are right, with reward 1. One has 5,000 tokens, the other 10,000. Their fees are 0.15 and 0.3, so they get 0.85 and 0.7.

The average is 0.775. The short answer is 0.075 above it and is strengthened. The long one is 0.075 below.

At effort 100, the same two answers get 0.988 and 0.975. They are almost equal. There, being brief counts for very little.

Now put all four into one group. The average is 0.878, and both answers at effort 25 lie below it. So the good short answer would be weakened too. Two groups prevent this.

## Why cut the price by a fixed factor? {§C}

We want each turn of the dial to add the same number of tokens. Suppose that the help of a further token halves every 4,000 tokens. To move the stopping point by 4,000, the price must then halve too: 8, 4, 2, 1. The cuts are 4, 2 and 1, but the factor is always the same.

The appendix shows this with a formula. It starts from a question you know: when do you stop thinking?

<figure class="fig sketch"><svg viewBox="0 0 600 290" role="img" aria-label="When to stop thinking. Each further minute helps less. Stop when it helps less than it costs."><path class="sk-l0" d="M59.1 229.4 C160.8 231.6, 260.1 231.5, 559.3 229.4 M59.8 229.9 C234.3 232.4, 409.7 232.5, 560 229.7"/><path class="sk-l0" d="M60.9 231.9 C58.5 191.2, 60.8 154.2, 59.6 41.3 M59.8 229 C62.6 159, 61.7 90.1, 60.4 38.9"/><path class="sk-f3" d="M88 80L120 80Q132 80 132 92L132 216Q132 228 120 228L88 228Q76 228 76 216L76 92Q76 80 88 80Z"/><path class="sk-l3" d="M87.7 80.7 C95.6 78.4, 99.7 80.5, 120.9 79.5 M88.2 80.4 C100.5 79.3, 114 80.3, 120.9 80.9 M120 80 C128.1 82, 132.3 86.1, 133.3 91.7 M119 80.1 C128.2 77.9, 134.1 85.7, 133.6 92.7 M132.6 90.7 C133.9 136.9, 131.5 184.1, 132.8 218 M131 92.5 C131.2 138.6, 130.6 185.6, 131.9 214.9 M132 216 C130.3 224.8, 126.2 227.8, 118.9 229.6 M133 216.8 C130.6 225.9, 129.9 227.2, 122.1 229.3 M121.5 229.3 C112.6 227.3, 106.3 228.3, 90.2 225.8 M120 229 C110.9 227.3, 100.8 228.1, 87.1 228.1 M88 228 C78.3 226, 78 224.6, 76.4 218 M87.4 226.4 C81.4 228.5, 76.8 224.7, 76.1 217.5 M77.9 215.7 C72.8 183.3, 74.8 153.8, 77.2 89.9 M76.9 216.2 C76.5 167.6, 76.9 119.3, 75.5 92.1 M76 92 C77.5 82.4, 78.2 79.8, 88.4 81.8 M77.7 92.2 C77.2 86, 82.5 81.1, 86.4 82.2 M88 80 C88 80, 88 80, 88 80 M88 80 C88 80, 88 80, 88 80"/><path class="sk-f3" d="M166 125L198 125Q210 125 210 137L210 216Q210 228 198 228L166 228Q154 228 154 216L154 137Q154 125 166 125Z"/><path class="sk-l3" d="M164.4 124.6 C171.1 127.2, 179.2 126.2, 195.9 127.1 M166.6 124.6 C172.2 124.3, 179.5 124.7, 197.1 125.6 M198 125 C204.4 126.5, 210.6 130.1, 211.7 137.8 M196.1 124.9 C207.7 124.6, 210.4 126.7, 212 136.9 M210.9 136.2 C207.4 158.5, 210.1 185.3, 209.1 218 M210 137.6 C209.2 163, 211 189.2, 210.7 216.2 M210 216 C210.3 223.2, 208.1 230, 197 227 M210.9 214.7 C210.9 222.5, 205 226.2, 197.2 228.7 M197.9 230.1 C189.1 226.1, 183.5 226.2, 168.2 226.3 M197.3 229 C188 228.1, 176.1 228.1, 166.3 228.2 M166 228 C156.8 228.4, 155.9 223, 153.2 217.5 M166.6 226.5 C159.8 227.7, 155.8 224.5, 155.5 215.2 M154.9 216.8 C155.5 200.4, 154.3 180.3, 155.6 135.4 M153.4 216.8 C155.3 192.6, 154.4 168.5, 153 138 M154 137 C156 128, 157.2 125.5, 168.2 124.3 M156.1 136.5 C155.1 129.8, 158.8 123.7, 167.9 124.9 M166 125 C166 125, 166 125, 166 125 M166 125 C166 125, 166 125, 166 125"/><path class="sk-f3" d="M244 156L276 156Q288 156 288 168L288 216Q288 228 276 228L244 228Q232 228 232 216L232 168Q232 156 244 156Z"/><path class="sk-l3" d="M245.6 154.5 C250.9 156.8, 258.8 157, 275.2 156.3 M245 157 C252.4 156.7, 260.1 156.4, 275.6 156.3 M276 156 C285.1 157, 288.8 160.1, 290 170 M277.7 155.7 C282 157.3, 286.6 158.7, 290.5 167.1 M289.2 167.8 C288.2 180, 287.2 191.4, 289.9 217.9 M289 168.8 C288.5 181.5, 288.3 195.2, 287.3 215.2 M288 216 C285.9 226, 285.7 227.8, 275.2 228.9 M288.7 217 C286.3 224.1, 285.1 230.4, 277.4 228 M274.4 226.6 C265.5 230.1, 260.7 229.3, 246.2 226.8 M276.9 229 C262.9 228.9, 251.4 228, 243.3 228.3 M244 228 C235.4 226.5, 233.9 225.7, 230 216.9 M245.7 226.6 C238.2 226.9, 229.7 224.3, 229.8 217.8 M231.9 218 C231.1 197.6, 231 180.1, 234 166.9 M232.2 215.2 C231.6 206.6, 231.7 195.6, 232.8 167.7 M232 168 C230 159.5, 236.2 157.2, 243.5 157.2 M230.1 166.8 C232.9 159.6, 235.1 157.3, 244.3 153.7 M244 156 C244 156, 244 156, 244 156 M244 156 C244 156, 244 156, 244 156"/><path class="sk-f3" d="M322 178L354 178Q366 178 366 190L366 216Q366 228 354 228L322 228Q310 228 310 216L310 190Q310 178 322 178Z"/><path class="sk-l3" d="M322.3 179.7 C326.4 178.2, 334 179.6, 354.5 176.6 M321.1 178.2 C330.5 178.8, 338.4 177.8, 354 178 M354 178 C361.4 178.5, 367.1 181.1, 364 188.8 M354.8 177.4 C361.5 176, 368 181.8, 363.9 188.3 M367.5 190.4 C364.3 199, 364.1 210.5, 366.3 217.9 M365.8 191 C366.5 196, 366.5 202.2, 366.2 216.4 M366 216 C365.9 224.4, 363.2 230, 353.3 226.4 M366.6 214.9 C366.6 225.7, 360.3 229.4, 352.5 227.3 M355.2 227.5 C346.4 228.9, 337.9 227.2, 324.2 227.3 M354.3 228.9 C346.4 227.6, 339.4 227.9, 322.6 228.4 M322 228 C313.9 228.9, 311.9 224.1, 311.2 216.4 M320.5 226.6 C311.6 226.1, 308.6 224.1, 309.2 215.5 M308.9 214.8 C311.4 205.1, 308.1 196.3, 307.9 189.4 M310.9 215.9 C309.2 208.7, 310.4 199, 310.4 190.5 M310 190 C308.4 182.1, 315.3 179.9, 323.3 176.7 M308.6 188 C310.8 180.4, 316.5 176.9, 320.7 178.4 M322 178 C322 178, 322 178, 322 178 M322 178 C322 178, 322 178, 322 178"/><path class="sk-f0" d="M400 194L432 194Q444 194 444 206L444 216Q444 228 432 228L400 228Q388 228 388 216L388 206Q388 194 400 194Z"/><path class="sk-l0" d="M399.1 194.6 C406.2 192.8, 413.6 195.4, 433.9 195.2 M399.5 193.4 C408.6 194.8, 416.8 193.3, 432.5 193.8 M432 194 C442.1 194, 445.4 196.1, 442.4 206 M432 193.2 C440.9 193.7, 444.2 198.8, 442.3 203.6 M444.9 206.5 C444.3 208.1, 444.6 210.7, 443.3 216.9 M444.4 205.5 C443.6 209.8, 443.7 213.6, 444.5 215.7 M444 216 C445.9 222.7, 440.8 227.8, 431.4 228.3 M444.5 217.2 C441.9 222.3, 440.4 228.5, 432.7 226.6 M431.7 228.4 C422.8 227.6, 410.7 229.5, 402.1 227.8 M431.7 228.9 C423.6 228.4, 416.9 227.9, 399.6 228.6 M400 228 C392.4 227, 389.8 222.5, 388 215.9 M399.6 226.7 C390 230.4, 387.5 223.9, 388.7 218.2 M387 216 C387.7 213.3, 388.9 209.9, 387.2 206 M387.7 216.2 C387.9 213.3, 387.9 211.2, 388 205.6 M388 206 C386.8 198.6, 389.9 192.2, 398.6 194.6 M387 207.7 C388.7 200.3, 392.8 195.6, 402.2 192.2 M400 194 C400 194, 400 194, 400 194 M400 194 C400 194, 400 194, 400 194"/><path class="sk-f0" d="M478 205L510 205Q522 205 522 217L522 216Q522 228 510 228L478 228Q466 228 466 216L466 217Q466 205 478 205Z"/><path class="sk-l0" d="M475.8 204.4 C486.1 203.2, 488.8 207, 508.8 204.4 M477.9 205.8 C486.6 205.8, 497.4 205.9, 511 204.5 M510 205 C518.4 204.5, 523.7 210.5, 520.8 218.2 M509.1 204 C520.3 206.5, 520.5 210.8, 520.8 218.9 M522.1 217.1 C521.9 216.9, 522 216.5, 522.1 216.1 M522 217 C522 216.7, 522 216.3, 522 216 M522 216 C521.5 225.5, 518.3 230, 509.5 230.2 M522.3 215.1 C522.3 223.9, 515.5 227.6, 507.9 225.9 M508.1 229.2 C499.3 227.3, 488 228.2, 480.1 228.3 M509.1 228.9 C500.7 229.2, 492.1 227.8, 478.9 228.7 M478 228 C471 229.5, 467.8 225.2, 464.9 215.4 M478.8 226.8 C468.5 229.6, 466.5 223.7, 468.1 215.8 M466.1 216.1 C466.1 216.2, 466 216.6, 465.9 217 M466 215.9 C466 216.3, 466 216.7, 466 217 M466 217 C465.2 210.2, 468.9 204, 478.4 203.1 M465.4 218 C466.5 210.1, 469.1 204.2, 478.6 205.9 M478 205 C478 205, 478 205, 478 205 M478 205 C478 205, 478 205, 478 205"/><path class="sk-l2 sk-dash" d="M60.4 189.3 C159.7 193.2, 259.9 191.7, 560 190.8 M60.1 190 C220.4 188.8, 380 188.6, 559.7 189.7"/><text class="sk-t sk-c2" x="480" y="168" font-size="20" text-anchor="middle">price of a token</text><text class="sk-t sk-c3" x="330" y="70" font-size="21" text-anchor="middle">what one more token adds</text><text class="sk-t" x="420" y="262" font-size="21" text-anchor="middle">stop here</text><text class="sk-t" x="190" y="262" font-size="21" text-anchor="middle">go on thinking</text></svg><figcaption>Each further token helps less than the one before. Stop when it helps less than it costs.</figcaption></figure>

> [!PAPER] · Appendix C · page 49
> [![Equations 11 and 12: the fee again](/img/papers/deepseek-v41/p12-appc1.png)](/img/papers/deepseek-v41/p12-appc1.png)
>
> **What it says:** the appendix repeats "the length deduction" and its price. Then it takes one problem, with a chance $$p_x(\ell)$$ "of being solved after" $$\ell$$ tokens.
>
> **What it means:**
>
> Equations 11 and 12 are Equations 9 and 10 with simpler signs. New is the chance $$p_x(\ell)$$. It goes up with more thinking, but more and more slowly.

Let a right answer earn 1 and a wrong one 0. Then the average reward is the chance to be right, less the fee. We leave out the limit of the fee for now. The best length $$\ell^*$$ is where this is largest, and $$\arg\max$$ means just that:

$$
\ell^*(b) = \arg\max_{\ell \ge 0}\left[p(\ell) - k(b)\,\frac{\ell}{L_{norm}}\right]
$$

**Step 1.** At the top of a hill, the slope is zero. So what one more token adds must be equal to what it costs:

$$
p'(\ell^*) = \frac{k(b)}{L_{norm}}
$$

**Step 2.** Assume that the help of a further token fades by a fixed factor: $$p'(\ell) = a\, e^{-\ell/s}$$. Here $$a$$ is the help at the very beginning, and $$s$$ tells how slowly the help fades.

**Step 3.** Put both together. On the left is an exponential in $$\ell$$, on the right is one in $$b$$:

$$
a\, e^{-\ell^*/s} = \frac{k_0}{L_{norm}}\, e^{-(b - b_{min})/\tau}
$$

**Step 4.** Take the logarithm of both sides. It undoes an exponential, and turns a product into a sum:

$$
\log a - \frac{\ell^*}{s} = \log k_0 - \log L_{norm} - \frac{b - b_{min}}{\tau}
$$

Now bring $$\ell^*$$ to one side and multiply by $$s$$. This holds as long as the top lies above zero and the fee is below its limit:

$$
\ell^*(b) = s \log(a L_{norm}) - s \log k_0 + \frac{s}{\tau}(b - b_{min})
$$

Look at what is left of $$b$$: a straight line. Turn the dial by the same amount, and the length grows by the same amount:

$$
\ell^*(b_2) - \ell^*(b_1) = \frac{s}{\tau}(b_2 - b_1)
$$

> [!PAPER] · Appendix C · page 50
> [![Equations 13 to 17: from the best length to a straight line](/img/papers/deepseek-v41/p12-appc2.png)](/img/papers/deepseek-v41/p12-appc2.png)
>
> **What it says:** if the benefit "decays approximately exponentially", the result is "a simple first-order affine trend". This is "a local reward-level approximation, not a claim that measured average lengths must be linear".
>
> **What it means:**
>
> **Affine** is a straight line that need not start at zero. The authors are careful here, and that is good: a real model is not obliged to follow the line.

Let us test it. Our example problem is solved with chance $$0.9\,(1 - e^{-\ell/6000})$$. So $$s = 6{,}000$$ and $$a = 0.9 / 6{,}000 = 0.00015$$. We tried every length up to 60,000 tokens and took the best:

[![Terminal: the best length for four efforts, and how straight the measured lines are](/img/papers/deepseek-v41/v41_part12_dial-run.png)](/img/papers/deepseek-v41/v41_part12_dial-run.png)

<figure class="fig"><svg viewBox="0 0 660 292" role="img" aria-label="Three curves. Each rises, has a top and falls. With more effort the top lies further to the right: 9,657, 14,657 and 24,657 tokens."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Chance to solve, minus the price of the thinking (our example problem)</text><line class="grid" x1="60" x2="540" y1="247" y2="247"/><text class="t-tick" x="54.0" y="251.0" text-anchor="end">-0.25</text><line class="grid" x1="60" x2="540" y1="206" y2="206"/><text class="t-tick" x="54.0" y="210.0" text-anchor="end">0</text><line class="grid" x1="60" x2="540" y1="165" y2="165"/><text class="t-tick" x="54.0" y="169.0" text-anchor="end">0.25</text><line class="grid" x1="60" x2="540" y1="124" y2="124"/><text class="t-tick" x="54.0" y="128.0" text-anchor="end">0.5</text><line class="grid" x1="60" x2="540" y1="83" y2="83"/><text class="t-tick" x="54.0" y="87.0" text-anchor="end">0.75</text><line class="grid" x1="60" x2="540" y1="42" y2="42"/><text class="t-tick" x="54.0" y="46.0" text-anchor="end">1</text><text class="t-tick" x="60.0" y="264.0" text-anchor="middle">0</text><text class="t-tick" x="180.0" y="264.0" text-anchor="middle">10,000</text><text class="t-tick" x="300.0" y="264.0" text-anchor="middle">20,000</text><text class="t-tick" x="420.0" y="264.0" text-anchor="middle">30,000</text><text class="t-tick" x="540.0" y="264.0" text-anchor="middle">40,000</text><text class="t-note" x="300.0" y="282.0" text-anchor="middle">tokens of thinking</text><polyline class="l1" points="60.0,206.0 66.0,196.7 72.0,188.3 78.0,180.7 84.0,174.0 90.0,168.0 96.0,162.7 102.0,158.0 108.0,153.9 114.0,150.3 120.0,147.1 126.0,144.5 132.0,142.2 138.0,140.3 144.0,138.8 150.0,137.6 156.0,136.7 162.0,136.0 168.0,135.6 174.0,135.4 180.0,135.5 186.0,135.7 192.0,136.1 198.0,136.7 204.0,137.4 210.0,138.3 216.0,139.3 222.0,140.4 228.0,141.6 234.0,142.9 240.0,144.3 246.0,145.8 252.0,147.4 258.0,149.0 264.0,150.7 270.0,152.5 276.0,154.3 282.0,156.2 288.0,158.1 294.0,160.1 300.0,162.1 306.0,164.1 312.0,166.2 318.0,168.3 324.0,170.4 330.0,172.6 336.0,174.8 342.0,177.0 348.0,179.2 354.0,181.4 360.0,183.7 366.0,186.0 372.0,188.3 378.0,190.6 384.0,192.9 390.0,195.2 396.0,197.5 402.0,199.9 408.0,202.3 414.0,204.6 420.0,207.0 426.0,209.4 432.0,211.8 438.0,214.2 444.0,216.6 450.0,219.0 456.0,221.4 462.0,223.8 468.0,226.2 474.0,228.6 480.0,231.0 486.0,233.5 492.0,235.9 498.0,238.3 504.0,240.7 510.0,243.2 516.0,245.6 522.0,248.1 528.0,250.5 534.0,252.9 540.0,255.4"/><circle class="s1 ring" cx="175.9" cy="135.4" r="6"><title>effort 25: best at 9,657 tokens</title></circle><text class="t-strong" x="548.0" y="245.4" text-anchor="start">effort 25</text><polyline class="l2" points="60.0,206.0 66.0,195.3 72.0,185.5 78.0,176.6 84.0,168.4 90.0,161.0 96.0,154.3 102.0,148.2 108.0,142.7 114.0,137.7 120.0,133.2 126.0,129.2 132.0,125.5 138.0,122.3 144.0,119.3 150.0,116.7 156.0,114.4 162.0,112.4 168.0,110.6 174.0,109.0 180.0,107.7 186.0,106.5 192.0,105.5 198.0,104.7 204.0,104.0 210.0,103.5 216.0,103.1 222.0,102.8 228.0,102.6 234.0,102.6 240.0,102.6 246.0,102.7 252.0,102.9 258.0,103.1 264.0,103.4 270.0,103.8 276.0,104.2 282.0,104.7 288.0,105.2 294.0,105.8 300.0,106.4 306.0,107.1 312.0,107.8 318.0,108.5 324.0,109.2 330.0,110.0 336.0,110.8 342.0,111.6 348.0,112.4 354.0,113.3 360.0,114.1 366.0,115.0 372.0,115.9 378.0,116.8 384.0,117.8 390.0,118.7 396.0,119.7 402.0,120.6 408.0,121.6 414.0,122.6 420.0,123.5 426.0,124.5 432.0,125.5 438.0,126.5 444.0,127.5 450.0,128.5 456.0,129.6 462.0,130.6 468.0,131.6 474.0,132.6 480.0,133.7 486.0,134.7 492.0,135.7 498.0,136.8 504.0,137.8 510.0,138.9 516.0,139.9 522.0,141.0 528.0,142.0 534.0,143.1 540.0,144.1"/><circle class="s2 ring" cx="235.9" cy="102.6" r="6"><title>effort 50: best at 14,657 tokens</title></circle><text class="t-strong" x="548.0" y="154.1" text-anchor="start">effort 50</text><polyline class="l3" points="60.0,206.0 66.0,194.4 72.0,183.7 78.0,174.0 84.0,165.0 90.0,156.7 96.0,149.1 102.0,142.2 108.0,135.8 114.0,129.9 120.0,124.6 126.0,119.6 132.0,115.1 138.0,111.0 144.0,107.2 150.0,103.7 156.0,100.5 162.0,97.6 168.0,95.0 174.0,92.5 180.0,90.3 186.0,88.3 192.0,86.4 198.0,84.8 204.0,83.2 210.0,81.8 216.0,80.6 222.0,79.4 228.0,78.4 234.0,77.4 240.0,76.6 246.0,75.8 252.0,75.1 258.0,74.5 264.0,73.9 270.0,73.5 276.0,73.0 282.0,72.6 288.0,72.3 294.0,72.0 300.0,71.7 306.0,71.5 312.0,71.3 318.0,71.2 324.0,71.1 330.0,71.0 336.0,70.9 342.0,70.8 348.0,70.8 354.0,70.8 360.0,70.8 366.0,70.8 372.0,70.8 378.0,70.9 384.0,70.9 390.0,71.0 396.0,71.1 402.0,71.2 408.0,71.3 414.0,71.4 420.0,71.5 426.0,71.6 432.0,71.8 438.0,71.9 444.0,72.0 450.0,72.2 456.0,72.3 462.0,72.5 468.0,72.6 474.0,72.8 480.0,73.0 486.0,73.1 492.0,73.3 498.0,73.5 504.0,73.7 510.0,73.8 516.0,74.0 522.0,74.2 528.0,74.4 534.0,74.6 540.0,74.7"/><circle class="s3 ring" cx="355.9" cy="70.8" r="6"><title>effort 100: best at 24,657 tokens</title></circle><text class="t-strong" x="548.0" y="70.7" text-anchor="start">effort 100</text></svg><figcaption>With a lower price, the top of the hill moves to the right. The limit of the fee is left out here, as in the appendix.</figcaption></figure>

The tried-out length and Equation 16 agree to the token: 9,657 at effort 25, and 5,000 more for each 25 steps.

By hand: at effort 25 the last term is zero, and the rest is $$6{,}000 \log(0.00015 \times 10{,}000 / 0.3) = 6{,}000 \log 5 \approx 9{,}657$$. Each 25 steps add $$6{,}000 / 30 \times 25 = 5{,}000$$.

## Does the real model follow? {§5.3.3}

> [!PAPER] · Figure 9 · page 35
> [![Figure 9: score and length for ten settings of the dial](/img/papers/deepseek-v41/p12-figure9.png)](/img/papers/deepseek-v41/p12-figure9.png)
>
> **What it says:** the solid line is the share of solved tasks (left scale), the dashed line the number of written tokens (right scale). Both are drawn for efforts "from 25 to 100".
>
> **What it means:**
>
> The dashed lines climb overall, as the dial promises. The first box is an average of eight tests. There, the dashed line is nearly straight. We laid the best straight line through its dots, and it explains 96% of the ups and downs. In the two boxes with agents, the last step to 100 jumps far above the line.

We read the dots from the drawing in the PDF and plotted them in another way: what do you get for your tokens?

<figure class="fig"><svg viewBox="0 0 720 282" role="img" aria-label="Three curves from effort 25 to effort 100. All end higher than they start. The first rises fast and then slowly. The other two go up and down on the way, and the last step costs many tokens."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Each dot is one setting of the dial (read from Figure 9 of the paper)</text><text class="t-strong" x="134.0" y="52.0" text-anchor="middle">eight reasoning tests</text><line class="grid" x1="46" x2="226" y1="220.6" y2="220.6"/><text class="t-tick" x="40.0" y="224.6" text-anchor="end">65</text><line class="grid" x1="46" x2="226" y1="163.4" y2="163.4"/><text class="t-tick" x="40.0" y="167.4" text-anchor="end">70</text><line class="grid" x1="46" x2="226" y1="106.3" y2="106.3"/><text class="t-tick" x="40.0" y="110.3" text-anchor="end">75</text><text class="t-tick" x="96.3" y="250.0" text-anchor="middle">10k</text><text class="t-tick" x="146.6" y="250.0" text-anchor="middle">20k</text><text class="t-tick" x="196.9" y="250.0" text-anchor="middle">30k</text><polyline class="l1" points="104.8,196.6 114.4,176.0 133.0,146.3 136.0,149.7 147.1,134.9 169.7,118.9 181.8,115.4 174.7,112.0 178.8,112.0 205.4,91.4"/><circle class="s1 ring" cx="104.8" cy="196.6" r="4"><title>effort 25: 67.1% with 11.7k tokens</title></circle><circle class="s1 ring" cx="114.4" cy="176.0" r="4"><title>effort 30: 68.9% with 13.6k tokens</title></circle><circle class="s1 ring" cx="133.0" cy="146.3" r="4"><title>effort 40: 71.5% with 17.3k tokens</title></circle><circle class="s1 ring" cx="136.0" cy="149.7" r="4"><title>effort 50: 71.2% with 17.9k tokens</title></circle><circle class="s1 ring" cx="147.1" cy="134.9" r="4"><title>effort 60: 72.5% with 20.1k tokens</title></circle><circle class="s1 ring" cx="169.7" cy="118.9" r="4"><title>effort 70: 73.9% with 24.6k tokens</title></circle><circle class="s1 ring" cx="181.8" cy="115.4" r="4"><title>effort 75: 74.2% with 27.0k tokens</title></circle><circle class="s1 ring" cx="174.7" cy="112.0" r="4"><title>effort 80: 74.5% with 25.6k tokens</title></circle><circle class="s1 ring" cx="178.8" cy="112.0" r="4"><title>effort 90: 74.5% with 26.4k tokens</title></circle><circle class="s1 ring" cx="205.4" cy="91.4" r="4"><title>effort 100: 76.3% with 31.7k tokens</title></circle><text class="t-tick" x="111.8" y="208.6" text-anchor="start">25</text><text class="t-tick" x="203.4" y="82.4" text-anchor="middle">100</text><text class="t-strong" x="366.0" y="52.0" text-anchor="middle">DeepSWE</text><line class="grid" x1="278" x2="458" y1="220.6" y2="220.6"/><text class="t-tick" x="272.0" y="224.6" text-anchor="end">65</text><line class="grid" x1="278" x2="458" y1="163.4" y2="163.4"/><text class="t-tick" x="272.0" y="167.4" text-anchor="end">70</text><line class="grid" x1="278" x2="458" y1="106.3" y2="106.3"/><text class="t-tick" x="272.0" y="110.3" text-anchor="end">75</text><text class="t-tick" x="356.2" y="250.0" text-anchor="middle">100k</text><text class="t-tick" x="434.4" y="250.0" text-anchor="middle">200k</text><polyline class="l1" points="346.8,208.0 354.0,195.4 356.1,180.6 355.1,193.1 361.5,206.9 371.9,170.3 380.3,161.1 380.2,176.0 384.2,144.0 444.8,115.4"/><circle class="s1 ring" cx="346.8" cy="208.0" r="4"><title>effort 25: 66.1% with 88.0k tokens</title></circle><circle class="s1 ring" cx="354.0" cy="195.4" r="4"><title>effort 30: 67.2% with 97.2k tokens</title></circle><circle class="s1 ring" cx="356.1" cy="180.6" r="4"><title>effort 40: 68.5% with 99.9k tokens</title></circle><circle class="s1 ring" cx="355.1" cy="193.1" r="4"><title>effort 50: 67.4% with 98.6k tokens</title></circle><circle class="s1 ring" cx="361.5" cy="206.9" r="4"><title>effort 60: 66.2% with 106.8k tokens</title></circle><circle class="s1 ring" cx="371.9" cy="170.3" r="4"><title>effort 70: 69.4% with 120.1k tokens</title></circle><circle class="s1 ring" cx="380.3" cy="161.1" r="4"><title>effort 75: 70.2% with 130.8k tokens</title></circle><circle class="s1 ring" cx="380.2" cy="176.0" r="4"><title>effort 80: 68.9% with 130.7k tokens</title></circle><circle class="s1 ring" cx="384.2" cy="144.0" r="4"><title>effort 90: 71.7% with 135.8k tokens</title></circle><circle class="s1 ring" cx="444.8" cy="115.4" r="4"><title>effort 100: 74.2% with 213.3k tokens</title></circle><text class="t-tick" x="353.8" y="220.0" text-anchor="start">25</text><text class="t-tick" x="442.8" y="106.4" text-anchor="middle">100</text><text class="t-strong" x="598.0" y="52.0" text-anchor="middle">Terminal-Bench</text><line class="grid" x1="510" x2="690" y1="232.0" y2="232.0"/><text class="t-tick" x="504.0" y="236.0" text-anchor="end">80</text><line class="grid" x1="510" x2="690" y1="174.9" y2="174.9"/><text class="t-tick" x="504.0" y="178.9" text-anchor="end">85</text><line class="grid" x1="510" x2="690" y1="117.7" y2="117.7"/><text class="t-tick" x="504.0" y="121.7" text-anchor="end">90</text><text class="t-tick" x="554.0" y="250.0" text-anchor="middle">25k</text><text class="t-tick" x="598.0" y="250.0" text-anchor="middle">50k</text><text class="t-tick" x="642.0" y="250.0" text-anchor="middle">75k</text><polyline class="l1" points="541.2,204.6 551.0,187.4 557.7,195.4 556.1,153.1 566.0,192.0 580.8,140.6 605.6,126.9 590.1,144.0 594.0,97.1 664.9,109.7"/><circle class="s1 ring" cx="541.2" cy="204.6" r="4"><title>effort 25: 82.4% with 17.7k tokens</title></circle><circle class="s1 ring" cx="551.0" cy="187.4" r="4"><title>effort 30: 83.9% with 23.3k tokens</title></circle><circle class="s1 ring" cx="557.7" cy="195.4" r="4"><title>effort 40: 83.2% with 27.1k tokens</title></circle><circle class="s1 ring" cx="556.1" cy="153.1" r="4"><title>effort 50: 86.9% with 26.2k tokens</title></circle><circle class="s1 ring" cx="566.0" cy="192.0" r="4"><title>effort 60: 83.5% with 31.8k tokens</title></circle><circle class="s1 ring" cx="580.8" cy="140.6" r="4"><title>effort 70: 88.0% with 40.2k tokens</title></circle><circle class="s1 ring" cx="605.6" cy="126.9" r="4"><title>effort 75: 89.2% with 54.3k tokens</title></circle><circle class="s1 ring" cx="590.1" cy="144.0" r="4"><title>effort 80: 87.7% with 45.5k tokens</title></circle><circle class="s1 ring" cx="594.0" cy="97.1" r="4"><title>effort 90: 91.8% with 47.7k tokens</title></circle><circle class="s1 ring" cx="664.9" cy="109.7" r="4"><title>effort 100: 90.7% with 88.0k tokens</title></circle><text class="t-tick" x="548.2" y="216.6" text-anchor="start">25</text><text class="t-tick" x="662.9" y="100.7" text-anchor="middle">100</text><text class="t-note" x="360.0" y="272.0" text-anchor="middle">tokens written for one answer. Upwards: solved, in percent</text></svg><figcaption>More tokens mostly go with better scores, but not at every dot. On the two agent tests, the last step is the most costly one.</figcaption></figure>

> [!PAPER] · §5.3.3 · page 34
> [![The claim about the curves](/img/papers/deepseek-v41/p12-claim.png)](/img/papers/deepseek-v41/p12-claim.png)
>
> **What it says:** "accuracy improves monotonically" on reasoning and software tasks, with the largest gains in "the low-to-mid budget range".
>
> **What it means:**
>
> **Monotonically** means: never down. The dots say something a little different. On DeepSWE, the score falls from 68.5% at effort 40 to 66.2% at effort 60. Each curve ends higher than it starts, but there are dips.

Two more sentences of the paper are rounder than its figure. It says that the largest effort needs "roughly 2.5×" the tokens of the smallest. We read 2.7 times for reasoning, 2.4 for DeepSWE and 5.0 for Terminal-Bench. It also says that efforts of 60 to 80 need "less than half" of the largest budget. We read 63% to 85% for reasoning, 50% to 61% for DeepSWE, and 36% to 62% for Terminal-Bench.

## Every box on its own {§B.2, B.3}

> [!PAPER] · Figure 11 · page 49
> [![Figure 11: the dial with three frameworks](/img/papers/deepseek-v41/p12-figure11.png)](/img/papers/deepseek-v41/p12-figure11.png)
>
> **What it says:** the effort "drives trajectory length consistently but correlates only weakly with accuracy". The appendix adds that the response "is not monotone, with plateaus and dips".
>
> **What it means:**
>
> Three programs around the model, two tests. In the first box, the score moves between 65% and 70% with hardly any direction until the last dot. So with some frameworks, more thinking brought little.

> [!PAPER] · Figure 12 · page 50
> [![Figure 12: eight reasoning tests one by one](/img/papers/deepseek-v41/p12-figure12.png)](/img/papers/deepseek-v41/p12-figure12.png)
>
> **What it says:** the same dial on "eight reasoning-intensive benchmarks". The length grows by "a uniform 2.0–3.1× increase".
>
> **What it means:**
>
> Look at two extremes. MathArena Apex has very hard problems: the score goes from about 25% to 66%. SimpleQA-Verified asks for facts: between 42% and 44% at every setting. In these two tests, longer thinking helped much to solve and little to remember.

The text of the appendix says that no test ever gets worse with more effort. In the figure, each of the eight lines has at least one small step down. All end higher than they start. One small riddle stays. For the questions of HLE with text only, the last dot lies near 40.1%. Table 3 of the paper says 39.1%, and does not explain the difference.

## Three positions on the dial {§5.1.4}

> [!PAPER] · Table 2 · page 30
> [![Table 2: three names for three efforts](/img/papers/deepseek-v41/p12-table2.png)](/img/papers/deepseek-v41/p12-table2.png)
>
> **What it says:** users choose between three names, which stand for the efforts 100, 75 and 50.
>
> **What it means:**
>
> A dial with 100 positions is hard to use. Three names are enough for most people. The weights are the same for all three.

And what about 60 or 90, if the model was trained with only a few levels?

> [!PAPER] · §5.1.4 · page 30
> [![Values between the trained ones also work](/img/papers/deepseek-v41/p12-tiers.png)](/img/papers/deepseek-v41/p12-tiers.png)
>
> **What it says:** "a single model checkpoint can move between different operating regimes", and "intermediate values can be used at deployment".
>
> **What it means:**
>
> At effort 60, the average length lies between those of 50 and 75, as you would hope. The score need not: in two of the three boxes it is lower than at 50. Figure 9 has ten settings. The paper does not say which of them were used in training.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_v41_dial"></div><figcaption>The reward for each length and each effort, without the limit of the fee. Turn the dial and watch the top move. Then look from above: the tops lie on a straight line.</figcaption></figure>

> [!WARNING] What these tests do not show
> Our check of Appendix C uses a made-up problem for which the assumption holds exactly. It shows that the algebra is right, not that real problems behave so. The scores are read from a drawing, and can be off by about 0.2 points. And the paper does not say how much of a dip is chance.

> [!TIP] Try it yourself
> With our settings, at which effort would the best length be 12,657 tokens?

<details><summary>The answer</summary>

That is 3,000 more than at effort 25. Each step of the dial adds $$6{,}000 / 30 = 200$$ tokens. So you need 15 steps: effort 40.

</details>

> [!TAKEAWAYS]
> - The effort is one number in the instruction. Training gives it a meaning.
> - Each token has a price, and the price falls by a fixed factor as the effort grows.
> - Answers are compared only with answers of the same effort.
> - If the help of more thinking fades exponentially, an exponential price makes the length a straight line.
> - In the figures, the length follows the dial well. The score rises overall, but not at each step.
> - Longer thinking helped much on hard problems and hardly on a test of facts.

## Check yourself

<details><summary>What would happen if all efforts had the same price?</summary>

The number in the instruction would change nothing in the reward. This training would give the model no reason to read it.

</details>

<details><summary>What does a smaller τ do?</summary>

The price falls faster with the effort. By Equation 17 the lengths then lie further apart, so the dial becomes more sensitive.

</details>

<details><summary>Where does the formula for the best length stop being true?</summary>

At two ends. If already the first token costs more than it helps, the formula gives a negative length, and zero is better than any short answer. And it stops where the fee has reached its limit $$C_{max}$$. From there, more tokens cost nothing extra, so the condition "help equals price" no longer holds. Then a long answer beyond the limit can even be the best one, so both must be compared. The paper, too, treats this region apart.

</details>

Short answers and long ones are now trained together. That creates a new problem: the short ones are ready first. [Part 13](part-13-training-without-waiting.md) shows what to do with them.

## The page on one map

<figure class="fig sketch mm"><svg viewBox="0 0 600 497" role="group" aria-label="Mind map: A dial for thinking"><path class="sk-f0" d="M264 196L336 196Q352 196 352 212L352 285Q352 301 336 301L264 301Q248 301 248 285L248 212Q248 196 264 196Z"/><path class="sk-l0" d="M262.4 196.4 C276.8 196.3, 291.1 195, 334.4 194.5 M265.1 196.5 C289.6 196.4, 315.7 196.8, 336.1 196.9 M336 196 C346.4 193.9, 350.1 199.9, 351.9 212.3 M337 194.3 C348.2 197.6, 350.4 201.2, 352.1 211.5 M350.6 210.9 C353.4 229.1, 352.4 241.3, 353 286.8 M352.4 211.7 C351.9 240.4, 352.8 270.6, 352 284.9 M352 285 C353.1 296.7, 345.6 300.7, 335.9 300 M351.9 286.6 C354.4 295.4, 345.7 302.8, 335.4 301.9 M333.9 300.4 C323.4 301.6, 308.3 299.9, 266.1 302.8 M335.4 301.9 C308.5 300.6, 281.1 301, 264.2 302.1 M264 301 C251.5 301, 249.7 296.3, 247.7 282.9 M263.9 300 C253.1 300.3, 246.2 294.7, 249.2 282.8 M246.3 285.3 C248.3 261.6, 246.7 232.4, 247.8 213.9 M248 285.8 C248.2 266, 247.8 244.7, 248.4 212.5 M248 212 C248.5 199.8, 255.3 197.1, 265.3 195.4 M248.7 210.9 C248.1 198.9, 252.4 198, 264.9 195.2 M264 196 C264 196, 264 196, 264 196 M264 196 C264 196, 264 196, 264 196"/><text class="sk-t sk-b" x="300" y="230.2" font-size="19.5" text-anchor="middle">A dial</text><text class="sk-t sk-b" x="300" y="255.1" font-size="19.5" text-anchor="middle">for</text><text class="sk-t sk-b" x="300" y="280.1" font-size="19.5" text-anchor="middle">thinking</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="196.0" rx="10"/><path class="sk-l2 sk-thick" d="M248 228.5C242 228.5 242 41.0 236 41.0"/><path class="sk-l2" d="M248 230.1C242 230.1 242 42.6 236 42.6"/><path class="sk-f2" d="M11 8L223 8Q233 8 233 18L233 64Q233 74 223 74L11 74Q1 74 1 64L1 18Q1 8 11 8Z"/><path class="sk-l2" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.7 34.1, 234.3 46.6, 232.6 66 M232.3 18.1 C231.9 30.8, 233.2 41.9, 233.4 64.9 M233 64 C231.6 70.3, 228.7 73.9, 221.7 76.2 M234.3 64.6 C231.9 69.3, 227.2 75, 220.7 71.7 M223.1 73.6 C146.5 76.1, 66.8 74.6, 12.9 75.1 M222.1 74.9 C172 73.2, 120 73.6, 11.9 73.8 M11 74 C5.9 75.8, 3 70.2, -0.7 62.6 M12.5 72.3 C4.8 76.1, 0 71.8, 3.3 65.2 M0.6 65.7 C3.1 47, 2.7 35.4, 1.4 19.3 M0.5 62.9 C0.3 46.2, 0.8 30.2, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">A number from 1 to</text><text class="sk-t sk-b" x="117" y="60.1" font-size="19.5" text-anchor="middle">100</text><g class="mm-n"><path class="sk-l2" d="M7.9 79.9 C6.9 99.6, 9.2 123, 6.6 191.3 M6.8 77 C6.3 119, 5.4 162.1, 7.4 188.9"/><text class="sk-t" x="20" y="103" font-size="19.5" text-anchor="start">written in the</text><text class="sk-t" x="20" y="128" font-size="19.5" text-anchor="start">instruction</text><text class="sk-t" x="20" y="162" font-size="19.5" text-anchor="start">one model, many</text><text class="sk-t" x="20" y="187" font-size="19.5" text-anchor="start">settings</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="230.0" width="234" height="121.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 248.5C242 248.5 242 250.5 236 250.5"/><path class="sk-l1" d="M248 250.1C242 250.1 242 252.1 236 252.1"/><path class="sk-f1" d="M11 230L223 230Q233 230 233 240L233 261Q233 271 223 271L11 271Q1 271 1 261L1 240Q1 230 11 230Z"/><path class="sk-l1" d="M10.7 230.7 C54.5 229, 94.8 230.8, 223.8 229.5 M11.2 230.4 C94.1 229.6, 178 230.5, 223.8 230.8 M223 230 C229.8 232, 233.3 235.4, 234.3 239.7 M222 230.1 C229.9 227.9, 235.1 235.1, 234.6 240.7 M233.6 238.7 C233.8 247, 231.4 256.4, 233.8 263 M232 240.5 C233.5 248.1, 232.9 256.6, 232.9 259.9 M233 261 C231.3 268.5, 227.8 270.8, 221.9 272.6 M234 261.8 C231.6 269.6, 231.5 270.2, 225.1 272.3 M224.3 272.1 C177.5 272.1, 132.9 272.9, 12.9 269.1 M223 271.9 C157.7 270.2, 91.6 270.9, 10.2 271.1 M11 271 C2.6 269, 3 268.3, 1.4 263 M10.4 269.4 C5.7 271.5, 1.8 268.4, 1.1 262.5 M2.9 260.7 C-0.9 254.7, 1.1 251.5, 2.2 237.9 M1.9 261.2 C1.5 252.8, 1.8 244.7, 0.5 240.1 M1 240 C2.5 231.7, 2.5 229.8, 11.4 231.8 M2.7 240.2 C2.2 235.3, 6.8 231.1, 9.4 232.2 M11 230 C11 230, 11 230, 11 230 M11 230 C11 230, 11 230, 11 230"/><text class="sk-t sk-b" x="117" y="257.1" font-size="19.5" text-anchor="middle">A price for tokens</text><g class="mm-n"><path class="sk-l1" d="M5.4 274.6 C6.3 289.2, 8 300.6, 4.9 339.1 M7.6 274.6 C6.9 287.3, 7.4 300.9, 6.1 337.6"/><text class="sk-t" x="20" y="300" font-size="19.5" text-anchor="start">high at low effort</text><text class="sk-t" x="20" y="334" font-size="19.5" text-anchor="start">falls by a fixed factor</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="377.0" width="234" height="112.0" rx="10"/><path class="sk-l4 sk-thick" d="M248 268.5C242 268.5 242 397.5 236 397.5"/><path class="sk-l4" d="M248 270.1C242 270.1 242 399.1 236 399.1"/><path class="sk-f4" d="M11 377L223 377Q233 377 233 387L233 408Q233 418 223 418L11 418Q1 418 1 408L1 387Q1 377 11 377Z"/><path class="sk-l4" d="M12.4 375.6 C53.9 377.2, 97.6 377.4, 222.3 377.3 M11.8 377.9 C61.6 376.1, 111.5 375.8, 222.6 377.3 M223 377 C230.8 378, 233.8 380.4, 235 389 M224.7 376.7 C227.7 378.3, 231.6 379.1, 235.5 386.1 M234.2 386.8 C233.4 392.8, 232.5 398.1, 234.9 409.9 M234 387.8 C233.2 393, 233 399.1, 232.3 407.2 M233 408 C230.9 416.7, 231.3 417.8, 222.2 418.9 M233.7 409 C231.3 414.8, 230.8 420.4, 224.4 418 M221.6 416.8 C166.1 421.9, 114.2 421.2, 12.9 417 M223.8 418.8 C141.5 419, 61.4 418.2, 10.4 418.3 M11 418 C3.7 416.5, 2.9 416.4, -1 408.9 M12.7 416.6 C6.6 416.9, -1.3 415, -1.2 409.8 M0.9 410 C0 399.8, 0 392.6, 3 385.9 M1.2 407.2 C0.3 404.3, 0.5 399, 1.8 386.7 M1 387 C-1 379.8, 4.6 378.2, 10.5 378.2 M-0.9 385.8 C1.9 380, 3.4 378.3, 11.3 374.7 M11 377 C11 377, 11 377, 11 377 M11 377 C11 377, 11 377, 11 377"/><text class="sk-t sk-b" x="117" y="404.1" font-size="19.5" text-anchor="middle">Fair groups</text><g class="mm-n"><path class="sk-l4" d="M7.3 423.7 C4.3 432.6, 5.5 444.6, 7.5 473.6 M6.1 422.2 C7.5 436.4, 7.2 449.1, 7 475"/><text class="sk-t" x="20" y="447" font-size="19.5" text-anchor="start">compare only at the</text><text class="sk-t" x="20" y="472" font-size="19.5" text-anchor="start">same effort</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="82.0" width="234" height="146.0" rx="10"/><path class="sk-l3 sk-thick" d="M352 238.5C358 238.5 358 102.5 364 102.5"/><path class="sk-l3" d="M352 240.1C358 240.1 358 104.1 364 104.1"/><path class="sk-f3" d="M377 82L589 82Q599 82 599 92L599 113Q599 123 589 123L377 123Q367 123 367 113L367 92Q367 82 377 82Z"/><path class="sk-l3" d="M376.2 82.5 C419.3 79.6, 462.5 81.9, 590.6 83.1 M376.6 81.5 C435.6 83.5, 493.8 82.2, 589.4 81.8 M589 82 C597.8 82, 600.4 83.4, 597.4 92 M589 81.2 C596.6 81.7, 599.2 86.1, 597.3 89.6 M600.8 93 C599.7 96.5, 600.2 101.9, 597.7 114.9 M599.8 91 C598.3 100, 598.5 108, 600 112.4 M599 113 C600.9 118.4, 596.4 122.8, 588.4 123.3 M599.5 114.2 C596.9 117.9, 596.1 123.5, 589.7 121.6 M588.7 123.3 C524.6 121, 457.6 122.6, 378.9 122.8 M588.7 123.8 C535.6 124, 483.8 123.5, 376.7 123.5 M377 123 C370.8 122, 368.8 118.1, 367 112.9 M376.6 121.7 C368.4 125.4, 366.5 119.5, 367.7 115.2 M364.9 113 C366.4 107.2, 368.7 100.1, 365.3 91.9 M366.4 113.5 C366.8 107.4, 366.8 102.9, 366.9 91.2 M367 92 C365.8 86, 368.2 80.2, 375.6 82.6 M366 93.7 C367.7 87.7, 371.1 83.6, 379.2 80.2 M377 82 C377 82, 377 82, 377 82 M377 82 C377 82, 377 82, 377 82"/><text class="sk-t sk-b" x="483" y="109.1" font-size="19.5" text-anchor="middle">Why this curve?</text><g class="mm-n"><path class="sk-l3" d="M370.8 126.4 C374 142.5, 370.3 163.8, 371.8 213.4 M372.9 127.8 C371.8 153.4, 373 179.5, 374 213.5"/><text class="sk-t" x="386" y="152" font-size="19.5" text-anchor="start">help fades, price</text><text class="sk-t" x="386" y="177" font-size="19.5" text-anchor="start">fades</text><text class="sk-t" x="386" y="211" font-size="19.5" text-anchor="start">so the length is a line</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="294.0" width="234" height="121.0" rx="10"/><path class="sk-l0 sk-thick" d="M352 258.5C358 258.5 358 314.5 364 314.5"/><path class="sk-l0" d="M352 260.1C358 260.1 358 316.1 364 316.1"/><path class="sk-f0" d="M377 294L589 294Q599 294 599 304L599 325Q599 335 589 335L377 335Q367 335 367 325L367 304Q367 294 377 294Z"/><path class="sk-l0" d="M377.8 292.5 C418.6 297.8, 461.4 294.5, 589.1 295.8 M377.3 294 C445.5 293, 512.1 292.5, 588.3 293.3 M589 294 C594.4 293, 600.9 297.9, 598.2 302 M587.3 292.7 C594.4 292.1, 600.8 295.1, 598.2 305.1 M597 306.2 C599.9 311.5, 597.4 317.1, 598.8 326.8 M599.6 303.3 C599.6 309.8, 600.2 315.5, 599.5 324.7 M599 325 C600.5 331.6, 595.5 334.7, 588.7 334.7 M599.2 326.4 C596.6 333.2, 595.4 333.6, 589.1 337.2 M589.8 336.8 C513.2 331.9, 438.9 332, 378.9 335.7 M589.6 335.8 C521.4 335.9, 453.6 335.8, 376.9 335.7 M377 335 C371.8 334.5, 368.8 331.2, 369.1 323.9 M379 333.9 C369.2 335.8, 368.4 331.1, 365.4 327.5 M367.3 323 C367.3 321.6, 367.7 314.6, 366.1 304.9 M367.8 324.5 C367.9 319.7, 367.6 313.8, 366.1 304.9 M367 304 C366.6 299.1, 370.2 293.7, 379.1 294 M366.8 304.3 C367.4 297.3, 372.8 295.8, 376 292.7 M377 294 C377 294, 377 294, 377 294 M377 294 C377 294, 377 294, 377 294"/><text class="sk-t sk-b" x="483" y="321.1" font-size="19.5" text-anchor="middle">Measured</text><g class="mm-n"><path class="sk-l0" d="M372.7 340.6 C373.7 352.1, 373.9 362, 374.4 401.3 M373.7 338.2 C372.5 360.2, 372.9 382.4, 372.7 399.9"/><text class="sk-t" x="386" y="364" font-size="19.5" text-anchor="start">length follows the dial</text><text class="sk-t" x="386" y="398" font-size="19.5" text-anchor="start">scores rise, with dips</text></g></g></svg><figcaption>The whole page: a number in the instruction sets the price of each token in training, and so one model learns to think briefly or for long.</figcaption></figure>

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)
