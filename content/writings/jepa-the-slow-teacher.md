---
title: "BYOL, SimSiam, EMA: Why the Slow Teacher Does Not Collapse"
description: "A predictor, a blocked gradient and a copy that lags behind keep a network alive without negatives. A model you can solve by hand, and its limits."
date: 2027-01-02
tags: [jepa, maths, self-supervised-learning]
series: "JEPA, From the Ground Up"
motif: waves
accent: "#4fd1a1"
series_part: 10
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

<figure class="fig sketch"><svg viewBox="0 0 600 402" role="img" aria-label="The student reads look one and the predictor guesses. The teacher reads look two. The loss compares both. The gradient goes back through the predictor and the student only. The teacher is a slow moving average of the student."><path class="sk-f1" d="M30 76L98 76Q110 76 110 88L110 122Q110 134 98 134L30 134Q18 134 18 122L18 88Q18 76 30 76Z"/><path class="sk-l1" d="M27.8 74.6 C45.5 76.7, 57.3 76.4, 96.3 74.6 M29.4 75.8 C52.7 76.5, 78.2 76.6, 97.9 75.2 M98 76 C105.1 74.6, 109.7 79.7, 110.5 89.7 M98.7 76.6 C108.4 75.5, 110.5 79.7, 110.7 90.2 M110 89.9 C110.6 100.4, 111.2 109.2, 109.6 124 M109.3 88.1 C109 97.6, 110.3 105.5, 110.4 122.9 M110 122 C108.6 129.7, 105.1 133.9, 96.7 136.2 M111.3 122.6 C108.9 128.7, 103.5 135, 95.7 131.7 M98.2 133.5 C74.2 135.2, 46.8 133.5, 32.2 135.3 M97 135 C82 133.7, 64.7 134.1, 31 133.8 M30 134 C23.6 135.8, 20 129.5, 16.3 120.6 M31.5 132.3 C22.5 136.1, 17 131.1, 20.3 123.2 M17.6 123.7 C20.1 109, 19.7 101.4, 18.4 89.3 M17.5 120.9 C17.4 108.7, 17.9 97.1, 18.3 88.6 M18 88 C18.7 81.7, 22.5 74.4, 31.3 74 M18.8 89.6 C19.5 79.3, 22.8 76.8, 31.6 77.7 M30 76 C30 76, 30 76, 30 76 M30 76 C30 76, 30 76, 30 76"/><text class="sk-t" x="64" y="111.8" font-size="20" text-anchor="middle">look 1</text><path class="sk-l1" d="M112.9 106.9 C118.6 103.9, 128.1 104.9, 147.6 106.3 M111.8 104 C125.9 104.2, 138.4 105.8, 148.4 103.9"/><path class="sk-l1" d="M147.9 105.3 C146.2 105.7, 143.2 107.8, 137.2 111.5 M148.1 105.1 C143.6 107.4, 139.6 110.3, 137.2 112"/><path class="sk-l1" d="M147.4 104.9 C145.3 104.2, 143.7 102.5, 136.1 99 M148.2 104.9 C145.4 103.2, 143.2 101.9, 136.5 98.5"/><path class="sk-f1" d="M164 72L266 72Q278 72 278 84L278 126Q278 138 266 138L164 138Q152 138 152 126L152 84Q152 72 164 72Z"/><path class="sk-l1" d="M165.6 70.5 C184.9 72.6, 206.8 72.8, 265.2 72.3 M165 73 C188.9 72, 213 71.7, 265.6 72.3 M266 72 C275.1 73, 278.8 76.1, 280 86 M267.7 71.7 C272 73.3, 276.6 74.7, 280.5 83.1 M279.2 83.8 C278.2 94.6, 277.3 104.7, 279.9 127.9 M279 84.8 C278.4 95.8, 278.2 107.8, 277.3 125.2 M278 126 C275.9 136, 275.7 137.8, 265.2 138.9 M278.7 127 C276.3 134.1, 275.1 140.4, 267.4 138 M264.4 136.6 C237.4 141, 214.4 140.2, 166.2 136.8 M266.9 139 C226.3 139, 188.1 138.1, 163.3 138.3 M164 138 C155.4 136.5, 153.9 135.7, 150 126.9 M165.7 136.6 C158.2 136.9, 149.7 134.3, 149.8 127.8 M151.9 128 C151 109.9, 151 94.7, 154 82.9 M152.2 125.2 C151.5 117.9, 151.7 108.2, 152.8 83.7 M152 84 C150 75.5, 156.2 73.2, 163.5 73.2 M150.1 82.8 C152.9 75.6, 155.1 73.3, 164.3 69.7 M164 72 C164 72, 164 72, 164 72 M164 72 C164 72, 164 72, 164 72"/><text class="sk-t sk-b" x="215" y="99" font-size="20" text-anchor="middle">student</text><text class="sk-t sk-cq" x="215" y="124.6" font-size="19.5" text-anchor="middle">learns</text><path class="sk-l1" d="M280.3 106.7 C285.2 105.2, 293.6 106.6, 316.5 103.6 M279.1 105.2 C289.5 105.8, 298.5 104.8, 316 105"/><path class="sk-l1" d="M315.7 105.2 C313.7 106, 311.8 108.3, 305.5 112.1 M315.8 104.8 C312.7 107.1, 309.4 108.4, 305 111.6"/><path class="sk-l1" d="M315.2 104.8 C314.4 103, 310.9 103, 304.4 98.1 M316 105.3 C312.3 103.1, 309.4 101.1, 305.2 98.1"/><path class="sk-f2" d="M332 72L434 72Q446 72 446 84L446 126Q446 138 434 138L332 138Q320 138 320 126L320 84Q320 72 332 72Z"/><path class="sk-l2" d="M332.9 70.3 C351.5 74.9, 372.4 71.1, 434.1 74.1 M332.3 72 C365.3 71.6, 396.6 71, 433.2 71.2 M434 72 C440.7 71, 447.9 76.5, 445.2 82 M432.3 70.7 C440.7 70.1, 447.8 73.8, 445.2 85.1 M444 86.2 C446.9 98.8, 444.4 111.7, 445.8 127.8 M446.6 83.3 C446.7 95.9, 447.3 107.7, 446.5 125.7 M446 126 C447.5 133.9, 441.9 137.7, 433.7 137.7 M446.2 127.4 C443.6 135.5, 441.7 136.6, 434.1 140.2 M435 140.1 C397 135.4, 361.7 135.5, 334.1 138.8 M434.7 138.9 C401.5 138.3, 368.7 138.2, 331.9 138.8 M332 138 C325.5 137.5, 321.8 133.6, 322.1 124.9 M334 136.9 C322.9 138.8, 321.4 133.5, 318.4 128.5 M320.3 124 C320.4 117.8, 320.8 106.1, 319.1 84.9 M320.8 125.5 C320.9 115.4, 320.7 104.3, 319.1 84.9 M320 84 C319.6 77.7, 323.9 71.7, 334.1 72 M319.8 84.3 C320.4 76, 326.5 73.8, 331 70.7 M332 72 C332 72, 332 72, 332 72 M332 72 C332 72, 332 72, 332 72"/><text class="sk-t sk-b" x="383" y="99" font-size="20" text-anchor="middle">predictor</text><text class="sk-t sk-cq" x="383" y="124.6" font-size="19.5" text-anchor="middle">learns</text><path class="sk-l2" d="M447.7 109.6 C461.6 118.1, 474.6 125.2, 513.4 156.3 M448.7 107.2 C469.5 124.5, 491.7 141.9, 511.7 154.9"/><path class="sk-l2" d="M511.4 156.2 C508.9 155.6, 506.2 154.9, 498.5 154.2 M512.4 156.2 C507.1 155.4, 502.4 155, 499.1 155"/><path class="sk-l2" d="M512.6 155.7 C511.1 153.2, 510 150.8, 507 144.4 M511.7 155.9 C510.4 151.3, 508.4 146.5, 507.3 144.2"/><path class="sk-f3" d="M30 266L98 266Q110 266 110 278L110 312Q110 324 98 324L30 324Q18 324 18 312L18 278Q18 266 30 266Z"/><path class="sk-l3" d="M30.3 264.1 C45.7 264, 58.7 265.2, 99 265.4 M29.6 264.9 C44.4 265.2, 57.6 266.5, 99.1 266.3 M98 266 C106.7 267.3, 108.6 271, 110.7 276.3 M97.3 263.8 C105.3 266, 110 272, 111 276 M109.2 278.1 C111.5 286.4, 111.9 296, 112.1 313.8 M110.2 278 C108.9 287.6, 110.2 298.9, 109.4 312.2 M110 312 C110.7 317.8, 104.1 323.7, 98.2 322.4 M109.6 313.7 C112.1 317.9, 104.3 323.9, 96.7 323.5 M97.2 325.2 C81.4 323.1, 62.6 324.1, 32.1 322.4 M98.4 324.8 C81.4 325.4, 62.9 323.9, 30.5 323.1 M30 324 C21.3 324.6, 19.7 321.8, 19.7 313.2 M32.2 323.1 C22.6 321.7, 18.1 318.7, 17 310.1 M18.7 310.3 C19.7 301.2, 20.5 295.6, 18.6 276.5 M17.3 311.9 C18.1 301.3, 17.5 293.3, 17.6 278 M18 278 C19.3 269.6, 21.6 264.1, 30.4 264.9 M19.6 279.9 C17.8 270.3, 22.7 268.3, 27.7 265.7 M30 266 C30 266, 30 266, 30 266 M30 266 C30 266, 30 266, 30 266"/><text class="sk-t" x="64" y="301.8" font-size="20" text-anchor="middle">look 2</text><path class="sk-l3" d="M111.1 296.4 C118.8 296.8, 125.1 294.8, 145.9 297 M112 295.3 C119.9 294.4, 129.1 295, 147.3 295.1"/><path class="sk-l3" d="M147.2 295.1 C146.3 296.5, 143.7 297.6, 136.6 301.8 M148.1 294.8 C144.9 296.2, 142.4 297.9, 136.8 301.6"/><path class="sk-l3" d="M148.3 294.7 C145.3 293.5, 144.2 292.2, 137.1 287.8 M148.3 295.3 C145.3 293.6, 142.3 291.6, 137 288.1"/><path class="sk-f3" d="M164 258L266 258Q278 258 278 270L278 320Q278 332 266 332L164 332Q152 332 152 320L152 270Q152 258 164 258Z"/><path class="sk-l3" d="M163.7 256 C185.1 255.7, 203.8 257.3, 267.9 259.1 M163 258.1 C193.8 258.9, 223.4 257.7, 266.7 257.2 M266 258 C272.3 257.3, 277.7 263.4, 275.9 268.6 M266.3 259.3 C274 259.8, 276.1 263, 275.8 270 M278.5 268 C279.1 287.8, 278 309.8, 278 321.7 M277.8 270.7 C277.2 284.6, 277 300.5, 278.6 320.7 M278 320 C278 328.1, 274.7 331.6, 266.7 333.5 M277.1 322.1 C279.4 327.3, 275.9 333.3, 268.4 333.8 M267.8 332.3 C232.5 332.4, 197.3 329.9, 166.1 332.3 M266.2 332.8 C225.2 330.3, 185.3 332, 165 331.7 M164 332 C157.4 333.6, 153.6 327.6, 153.4 319.2 M162 331.4 C158.3 331.6, 150.8 325.8, 151.6 318.8 M153.1 318.6 C150.8 304, 152 288.7, 154.1 270.5 M151.9 320.2 C152.3 304.1, 151.4 287.6, 152.1 269.1 M152 270 C150.5 263.8, 155.3 258.9, 162.6 260.1 M150.9 269 C151.2 262.6, 155 255.7, 165.5 258.6 M164 258 C164 258, 164 258, 164 258 M164 258 C164 258, 164 258, 164 258"/><text class="sk-t sk-b" x="215" y="289" font-size="20" text-anchor="middle">teacher</text><text class="sk-t sk-cq" x="215" y="314.6" font-size="19.5" text-anchor="middle">slow copy</text><path class="sk-l3" d="M278.7 296 C325.8 279.3, 374.2 260.2, 511.1 205.5 M279.5 294.4 C352.5 269.3, 424.6 241.8, 511.2 205.2"/><path class="sk-l3" d="M512.6 206 C510.3 208.4, 509.5 210.3, 504.1 217 M511.9 206.2 C509.7 209.6, 506.7 212.9, 503.8 216.6"/><path class="sk-l3" d="M512.1 205.6 C510.1 205.7, 506.7 205.5, 499.7 203.8 M512.1 206 C507.6 205.3, 502.6 204.2, 499.2 204"/><circle class="sk-f0" cx="536" cy="180" r="29"/><path class="sk-l0" d="M522.3 156.4 C526.8 153.1, 533.6 150.4, 539.4 151.2 C545.3 152, 553.6 156.4, 557.5 161.2 C561.4 166, 563.2 173.9, 563 180 C562.8 186.1, 560 192.9, 556.4 197.6 C552.8 202.3, 546.8 206.9, 541.3 208.2 C535.8 209.4, 528.5 208.2, 523.4 205.2 C518.3 202.1, 513.1 195.6, 510.8 189.9 C508.5 184.2, 507.2 176.8, 509.6 171 C511.9 165.2, 521.9 157.6, 524.9 154.9 C527.9 152.2, 527.4 154.3, 527.5 154.6 M548.1 154.2 C553.3 156.6, 558.2 162.7, 560.8 168.4 C563.3 174.1, 564.9 182.3, 563.4 188.3 C562 194.3, 556.9 201.1, 552.3 204.3 C547.6 207.4, 541.7 208.4, 535.6 207.5 C529.4 206.5, 519.9 202.8, 515.6 198.7 C511.3 194.7, 510.5 189, 509.9 183.1 C509.3 177.3, 509 169.1, 511.9 163.9 C514.9 158.6, 521.7 152.9, 527.6 151.5 C533.5 150.1, 544 154.8, 547.4 155.5 C550.8 156.1, 548.3 155.5, 548 155.5"/><text class="sk-t sk-b" x="536" y="186.8" font-size="20" text-anchor="middle">loss</text><path class="sk-lbad sk-thick" d="M380.8 236.1 C390.1 239.2, 393.1 248.5, 412.8 266.1 M383.9 235.4 C394.4 247.1, 406.5 259, 413.8 265.1"/><path class="sk-lbad sk-thick" d="M413.9 234.9 C405.6 242.9, 400.7 249, 384.1 264.3 M412.1 234.6 C407 241.3, 400.2 247.3, 382.1 264.8"/><text class="sk-t sk-cbad sk-b" x="400" y="306" font-size="20" text-anchor="middle">stop-gradient</text><path class="sk-l0 sk-thick" d="M205.7 140.8 C206.6 165.4, 207.5 184.7, 204 255.9 M205.5 143 C206.4 168.3, 205.8 196.2, 205.5 253.5"/><path class="sk-l0" d="M205.4 254.7 C203.9 251.8, 202.8 248.9, 199.1 242.9 M206 254.1 C204 250.8, 202.7 248, 199.3 242.6"/><path class="sk-l0" d="M206.6 254.3 C207.2 251.5, 208.7 249, 212.9 242.3 M206.1 253.8 C207.6 250.4, 209.7 248, 212.9 242.5"/><text class="sk-t sk-b" x="218" y="192" font-size="20" text-anchor="start">0.4% new,</text><text class="sk-t sk-b" x="218" y="216" font-size="20" text-anchor="start">99.6% old</text><path class="sk-l2 sk-dash" d="M540.6 148.1 C539.1 138.8, 538.5 108.6, 529.9 92.7 C521.3 76.8, 511 61, 489.3 52.7 C467.5 44.4, 432.6 44.6, 399.5 42.8 C366.4 41.1, 318.3 40.8, 290.4 42 C262.6 43.3, 242.1 48.8, 232.4 50.2 M539.8 147.4 C538.3 137.8, 537.3 107.4, 529.1 91.4 C521 75.4, 512.7 59.6, 491.1 51.3 C469.5 42.9, 433 42.8, 399.4 41.3 C365.8 39.8, 317.6 41, 289.5 42.4 C261.5 43.7, 240.3 48.3, 230.9 49.5"/><path class="sk-l2" d="M221.7 63.5 C222.1 62, 222.5 58.6, 224 51 M222.4 64 C222.8 60.1, 223.6 55.4, 224.1 51.5"/><path class="sk-l2" d="M221.2 64.7 C224.8 63.6, 227.1 62.3, 234.5 60.8 M221.7 63.7 C226.1 62.9, 230.2 61.6, 234.3 60.3"/><text class="sk-t sk-c2 sk-b" x="370" y="28" font-size="20" text-anchor="middle">gradient</text><text class="sk-t sk-b" x="300" y="382" font-size="21" text-anchor="middle">only one side learns, the other one follows</text></svg><figcaption>The machine. The student learns from the loss. The teacher never sees it.</figcaption></figure>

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

<figure class="fig sketch"><svg viewBox="0 0 600 322" role="img" aria-label="The size p of one mode as a number line. With weight decay 0.10 there is a border at 0.117. A start below the border shrinks to zero. A start above it grows or shrinks to 0.683."><path class="sk-l0 sk-thick" d="M39.1 149.4 C146.8 151.7, 252.1 151.6, 569.3 149.4 M39.8 149.9 C224.8 152.6, 410.7 152.6, 570 149.7"/><path class="sk-lbad sk-thick" d="M106.9 111.9 C95.9 109.6, 88.6 110.6, 58 111.3 M105.8 109 C88.9 109.7, 70.4 111.3, 58.8 108.9"/><path class="sk-lbad" d="M58.3 110.3 C61 108.1, 62.4 107.5, 69.9 103.1 M58.5 110.1 C62.8 107.1, 67.4 104.8, 69.8 103.6"/><path class="sk-lbad" d="M57.8 109.9 C60.2 112.1, 63 113, 68.8 117.5 M58.6 109.9 C60.6 111.1, 63.1 112.7, 69.2 116.9"/><path class="sk-l3 sk-thick" d="M135.2 108.8 C189.3 110, 245.4 110.2, 407.8 110.3 M134.7 110.8 C199.2 108.7, 263.7 108.5, 408.1 110.2"/><path class="sk-l3" d="M408.5 110.6 C405.4 111.3, 403.6 113.1, 397.4 116.2 M408.1 110.1 C405.7 112, 402.7 113.4, 397.3 116.7"/><path class="sk-l3" d="M408.1 110.2 C406.1 108.4, 404.3 108, 397.9 103.7 M408.2 109.8 C405.2 108.3, 401.9 105.9, 397.4 103.2"/><path class="sk-l3 sk-thick" d="M563 109.4 C544.5 107.9, 518.4 111.7, 452 109.4 M565.1 110.8 C530.8 109, 498.5 109, 454.2 109.5"/><path class="sk-l3" d="M453.5 109.4 C455.1 109.3, 457.5 106.6, 464.4 104 M453.3 110 C457 107.9, 460 105.5, 464.1 103"/><path class="sk-l3" d="M453.1 110.6 C455.8 111.6, 458 112, 464.8 116.8 M453.4 109.7 C457 112.3, 460.9 114.9, 464.2 116.3"/><circle class="sk-fbad" cx="50" cy="150" r="14"/><path class="sk-lbad" d="M50.6 135.4 C53.3 135.4, 56.5 137.3, 58.7 139.6 C60.9 141.9, 63.7 145.9, 63.9 149.2 C64.1 152.5, 61.7 157, 60 159.3 C58.3 161.6, 56.4 162.5, 53.7 162.9 C51.1 163.4, 46.6 163.1, 44 161.9 C41.4 160.7, 39 158.4, 38.1 155.8 C37.1 153.2, 37.4 149, 38.2 146.1 C39 143.2, 40.6 140.1, 42.8 138.3 C45 136.5, 49.6 135.5, 51.2 135.3 C52.8 135.2, 52.3 136.8, 52.3 137.2 M47.6 136.1 C49.9 135.6, 53.4 137.7, 55.9 139.2 C58.5 140.7, 62 142.3, 62.9 145.2 C63.8 148.1, 62.2 153.6, 61.3 156.5 C60.3 159.4, 59.8 161.2, 57.2 162.5 C54.7 163.8, 48.9 164.7, 46.2 164.2 C43.4 163.7, 42.1 162, 40.6 159.7 C39.1 157.3, 37 153.5, 37.1 150.2 C37.2 146.9, 39.3 142.2, 41.1 139.8 C43 137.3, 46.8 135.8, 48.3 135.5 C49.7 135.2, 49.6 137.6, 49.7 137.9"/><circle class="sk-f0" cx="115.52000000000001" cy="150" r="14"/><path class="sk-l0" d="M113.1 135.5 C115.7 135.1, 119.3 136.6, 121.9 138.4 C124.6 140.2, 127.7 143.5, 128.9 146.1 C130 148.7, 130 151.2, 128.8 154 C127.7 156.8, 124.6 161.4, 121.9 163.1 C119.3 164.9, 115.8 165, 112.9 164.5 C110 163.9, 106.4 162.1, 104.8 159.7 C103.1 157.3, 102.7 153.5, 102.9 150.2 C103.1 146.9, 103.5 142.5, 106.1 140 C108.7 137.5, 115.7 135.7, 118.4 135.3 C121.1 134.9, 122.8 137.5, 122.5 137.9 M113.1 137 C116 136.5, 119.4 137.2, 121.6 138.3 C123.9 139.3, 125.4 140.8, 126.4 143.2 C127.5 145.6, 128.4 149.9, 128 152.7 C127.5 155.6, 126 158.6, 123.7 160.4 C121.4 162.2, 116.8 163.4, 114.1 163.5 C111.4 163.6, 109.8 162.7, 107.5 160.8 C105.3 158.8, 101.5 154.9, 100.8 151.7 C100.1 148.6, 101.5 144.4, 103.4 141.7 C105.4 139.1, 111.4 136.3, 112.6 135.7 C113.9 135, 110.9 137.7, 111.1 137.8"/><circle class="sk-f3" cx="432.48" cy="150" r="14"/><path class="sk-l3" d="M427.3 136.8 C429.6 135.5, 433.6 135.2, 436.1 135.9 C438.5 136.6, 440.4 138.8, 442.1 141.2 C443.7 143.6, 446.1 147.3, 445.9 150.5 C445.7 153.6, 443.1 157.9, 441 160.1 C438.9 162.3, 435.9 163.2, 433.4 163.7 C430.9 164.2, 428.1 164.5, 425.9 162.9 C423.7 161.4, 421.2 157.4, 420.1 154.4 C419.1 151.4, 418 147.8, 419.5 144.7 C421 141.6, 427.4 137.2, 429.4 135.7 C431.4 134.2, 431.7 135.4, 431.5 135.9 M426.9 138.4 C429.2 137.3, 432.5 137.2, 435.4 137.7 C438.3 138.1, 442.6 138.9, 444.3 141.3 C446 143.7, 446.2 148.8, 445.7 152.1 C445.2 155.4, 443.4 158.9, 441.4 161.2 C439.3 163.5, 436.1 165.6, 433.6 165.7 C431 165.8, 428.5 163.7, 426.2 161.6 C423.9 159.5, 420.5 156.2, 419.6 153.3 C418.7 150.4, 419.8 146.8, 420.8 144 C421.7 141.1, 424.2 137.2, 425.3 136.2 C426.4 135.2, 427.1 137.7, 427.3 138.1"/><text class="sk-t sk-cbad sk-b" x="50" y="196" font-size="20" text-anchor="middle">0</text><text class="sk-t sk-b" x="121.52000000000001" y="196" font-size="20" text-anchor="middle">0.117</text><text class="sk-t sk-c3 sk-b" x="432.48" y="196" font-size="20" text-anchor="middle">0.683</text><text class="sk-t sk-cbad sk-b" x="44" y="74" font-size="20" text-anchor="start">dies</text><text class="sk-t sk-c3 sk-b" x="285.2" y="74" font-size="20" text-anchor="middle">grows</text><text class="sk-t sk-cbad" x="50" y="228" font-size="20" text-anchor="start">collapse</text><text class="sk-t" x="165.52" y="196" font-size="20" text-anchor="start">the border</text><text class="sk-t sk-c3" x="432.48" y="228" font-size="20" text-anchor="middle">the mode lives</text><text class="sk-t sk-b" x="300" y="290" font-size="21" text-anchor="middle">weight decay 0.10: a start below 0.117 is lost</text></svg><figcaption>The line of all sizes p for weight decay 0.10. The border at 0.117 decides.</figcaption></figure>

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

<figure class="scene3d"><div class="scene3d-box" data-scene="jp_g2_eigen"></div><figcaption>Your turn. Switch the two parts on and off, then raise the weight decay until the mode falls off the cliff.</figcaption></figure>

Here is the picture to keep. With a free target, guess and target walk towards each other, and the cheapest meeting point is zero. With a blocked target, the student hears only "your guess is too small, go up". The next target is a bit larger, and the chase continues until the dust makes a larger guess useless.

## What does the slow copy do, then?

**In the theory of Tian and co-authors** the target becomes $$\tau w$$, with $$\tau$$ below 1 as long as the teacher lags behind a growing student. Without weight decay the goal of the moment is $$\tau/(1+\sigma^2)$$: low at the start, higher later. They call it a curriculum. But it is slower, and with weight decay it also moves the border up.

**A slow copy alone**, without a predictor, can be solved as well. Write $$\bar w$$ for the teacher and $$\beta$$ for its speed:

$$
\dot w = \bar w - (1+\sigma^2)\,w, \qquad \dot{\bar w} = \beta\,(w - \bar w)
$$

With dust, both numbers go to zero for every $$\beta > 0$$. But look at the speed. With $$\beta = 0.05$$ and $$\sigma^2 = 0.25$$, the strength $$s$$ halves every 36 units of time in the end. Without the slow copy it halves every 1.4. So here the teacher only **delays** the collapse.

**In our toy** the networks are not linear. We tested the slow copy alone there too, with three seeds and up to 10,000 steps:

<figure class="fig"><svg viewBox="0 0 720 360" role="img" aria-label="Spread of the embeddings against training steps, on a logarithmic scale, mean of three seeds. Without memory the spread falls to about two millionths. With momentum 0.9 it falls below one ten-thousandth. With 0.99 it stays near 0.02, and with 0.999 near 0.05."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="310.0" x2="520" y2="310.0"/><text class="t-tick" x="56.0" y="314.0" text-anchor="end">10⁻⁶</text><line class="grid" x1="64" y1="216.7" x2="520" y2="216.7"/><text class="t-tick" x="56.0" y="220.7" text-anchor="end">10⁻⁴</text><line class="grid" x1="64" y1="123.3" x2="520" y2="123.3"/><text class="t-tick" x="56.0" y="127.3" text-anchor="end">0.01</text><line class="grid" x1="64" y1="30.0" x2="520" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">1</text><text class="t-tick" x="64.0" y="330.0" text-anchor="middle">0</text><text class="t-tick" x="155.2" y="330.0" text-anchor="middle">2,000</text><text class="t-tick" x="292.0" y="330.0" text-anchor="middle">5,000</text><text class="t-tick" x="520.0" y="330.0" text-anchor="middle">10,000</text><line class="axis" x1="64" y1="310" x2="520" y2="310"/><polyline class="l2" points="64.0,68.2 86.8,156.4 109.6,175.8 155.2,196.9 292.0,239.7 520.0,292.1"/><g class="mark"><title>no slow copy, 0: 0.152</title><circle class="s2 ring" cx="64.0" cy="68.2" r="5"/></g><g class="mark"><title>no slow copy, 500: 0.002</title><circle class="s2 ring" cx="86.8" cy="156.4" r="5"/></g><g class="mark"><title>no slow copy, 1,000: 8×10⁻⁴</title><circle class="s2 ring" cx="109.6" cy="175.8" r="5"/></g><g class="mark"><title>no slow copy, 2,000: 3×10⁻⁴</title><circle class="s2 ring" cx="155.2" cy="196.9" r="5"/></g><g class="mark"><title>no slow copy, 5,000: 3×10⁻⁵</title><circle class="s2 ring" cx="292.0" cy="239.7" r="5"/></g><g class="mark"><title>no slow copy, 10,000: 2×10⁻⁶</title><circle class="s2 ring" cx="520.0" cy="292.1" r="5"/></g><polyline class="l4" points="64.0,68.2 86.8,134.3 109.6,155.2 155.2,186.0 292.0,224.0 520.0,225.5"/><g class="mark"><title>momentum 0.9, 0: 0.152</title><circle class="s4 ring" cx="64.0" cy="68.2" r="5"/></g><g class="mark"><title>momentum 0.9, 500: 0.006</title><circle class="s4 ring" cx="86.8" cy="134.3" r="5"/></g><g class="mark"><title>momentum 0.9, 1,000: 0.002</title><circle class="s4 ring" cx="109.6" cy="155.2" r="5"/></g><g class="mark"><title>momentum 0.9, 2,000: 5×10⁻⁴</title><circle class="s4 ring" cx="155.2" cy="186.0" r="5"/></g><g class="mark"><title>momentum 0.9, 5,000: 7×10⁻⁵</title><circle class="s4 ring" cx="292.0" cy="224.0" r="5"/></g><g class="mark"><title>momentum 0.9, 10,000: 6×10⁻⁵</title><circle class="s4 ring" cx="520.0" cy="225.5" r="5"/></g><polyline class="l1" points="64.0,68.2 86.8,99.9 109.6,101.6 155.2,103.1 292.0,105.1 520.0,107.4"/><g class="mark"><title>momentum 0.99, 0: 0.152</title><circle class="s1 ring" cx="64.0" cy="68.2" r="5"/></g><g class="mark"><title>momentum 0.99, 500: 0.032</title><circle class="s1 ring" cx="86.8" cy="99.9" r="5"/></g><g class="mark"><title>momentum 0.99, 1,000: 0.029</title><circle class="s1 ring" cx="109.6" cy="101.6" r="5"/></g><g class="mark"><title>momentum 0.99, 2,000: 0.027</title><circle class="s1 ring" cx="155.2" cy="103.1" r="5"/></g><g class="mark"><title>momentum 0.99, 5,000: 0.025</title><circle class="s1 ring" cx="292.0" cy="105.1" r="5"/></g><g class="mark"><title>momentum 0.99, 10,000: 0.022</title><circle class="s1 ring" cx="520.0" cy="107.4" r="5"/></g><polyline class="l3" points="64.0,68.2 86.8,92.0 109.6,92.0 155.2,91.1 292.0,90.6 520.0,90.8"/><g class="mark"><title>momentum 0.999, 0: 0.152</title><circle class="s3 ring" cx="64.0" cy="68.2" r="5"/></g><g class="mark"><title>momentum 0.999, 500: 0.047</title><circle class="s3 ring" cx="86.8" cy="92.0" r="5"/></g><g class="mark"><title>momentum 0.999, 1,000: 0.047</title><circle class="s3 ring" cx="109.6" cy="92.0" r="5"/></g><g class="mark"><title>momentum 0.999, 2,000: 0.049</title><circle class="s3 ring" cx="155.2" cy="91.1" r="5"/></g><g class="mark"><title>momentum 0.999, 5,000: 0.05</title><circle class="s3 ring" cx="292.0" cy="90.6" r="5"/></g><g class="mark"><title>momentum 0.999, 10,000: 0.05</title><circle class="s3 ring" cx="520.0" cy="90.8" r="5"/></g><line class="grid" x1="526.0" y1="90.8" x2="536.0" y2="90.8"/><rect class="s3" x="540.0" y="85.8" width="10" height="10" rx="2"/><text class="t-note" x="556.0" y="94.8" text-anchor="start">momentum 0.999: 0.05</text><line class="grid" x1="526.0" y1="107.4" x2="536.0" y2="107.8"/><rect class="s1" x="540.0" y="102.8" width="10" height="10" rx="2"/><text class="t-note" x="556.0" y="111.8" text-anchor="start">momentum 0.99: 0.022</text><line class="grid" x1="526.0" y1="225.5" x2="536.0" y2="225.5"/><rect class="s4" x="540.0" y="220.5" width="10" height="10" rx="2"/><text class="t-note" x="556.0" y="229.5" text-anchor="start">momentum 0.9: 6×10⁻⁵</text><line class="grid" x1="526.0" y1="292.1" x2="536.0" y2="292.1"/><rect class="s2" x="540.0" y="287.1" width="10" height="10" rx="2"/><text class="t-note" x="556.0" y="296.1" text-anchor="start">no slow copy: 2×10⁻⁶</text><text class="t-tick" x="292.0" y="350.0" text-anchor="middle">training steps</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">spread (std)</text></svg><figcaption>The spread of the embeddings without a predictor. Each horizontal line is a factor of 100.</figcaption></figure>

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
