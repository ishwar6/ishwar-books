---
title: "The Maths in One Chain: Twelve Formulas, One Small Example"
description: "From the dot product to the gated memory: twelve formulas, each with a small sum to do by hand before you look."
date: 2027-01-01
tags: [attention, transformers, llm]
series: "Attention, From the Ground Up"
series_part: 37
motif: graph
accent: "#4fd1a1"
---

Can you write down attention from an empty sheet, and then all that came after it? You need twelve formulas. Each one answers a question that the one before leaves open, so you can find your way along the chain if you forget a link.

Cover the right answer, do the sum, then open it. All numbers come from the pages of this section.

<figure class="fig sketch mm"><svg viewBox="0 0 600 615" role="group" aria-label="Mind map: Twelve formulas"><path class="sk-f0" d="M264 267.5L336 267.5Q352 267.5 352 283.5L352 331.5Q352 347.5 336 347.5L264 347.5Q248 347.5 248 331.5L248 283.5Q248 267.5 264 267.5Z"/><path class="sk-l0" d="M264.3 265.6 C280.5 265.6, 294.3 266.7, 337 266.9 M263.6 266.4 C279.2 266.7, 293.2 268, 337.1 267.8 M336 267.5 C347.4 268.8, 350.6 273.8, 352.7 281.8 M335.3 265.3 C346 267.5, 352 274.8, 353 281.5 M351.2 283.6 C353.7 295.7, 354 308.9, 354.1 333.3 M352.2 283.5 C350.9 297.3, 352.2 312.8, 351.4 331.7 M352 331.5 C352.7 340, 344.7 347.2, 336.2 345.9 M351.6 333.2 C354.1 340, 345 347.4, 334.7 347 M335.2 348.7 C318.4 346.5, 298.6 347.5, 266.1 345.9 M336.4 348.3 C318.3 348.9, 298.8 347.5, 264.5 346.6 M264 347.5 C252.6 348.1, 249.7 344, 249.7 332.7 M266.2 346.6 C253.9 345.2, 248.1 340.8, 247 329.6 M248.7 329.8 C249.8 316.9, 250.6 307.4, 248.6 282 M247.3 331.4 C247.9 316.8, 247.4 304.7, 247.6 283.5 M248 283.5 C249.3 272.4, 252.9 265.6, 264.4 266.4 M249.6 285.4 C247.8 273.1, 254.1 269.8, 261.7 267.2 M264 267.5 C264 267.5, 264 267.5, 264 267.5 M264 267.5 C264 267.5, 264 267.5, 264 267.5"/><text class="sk-t sk-b" x="300" y="301.6" font-size="19.5" text-anchor="middle">Twelve</text><text class="sk-t sk-b" x="300" y="326.6" font-size="19.5" text-anchor="middle">formulas</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="298.0" rx="10"/><path class="sk-l2 sk-thick" d="M248 287.5C242 287.5 242 41.0 236 41.0"/><path class="sk-l2" d="M248 289.1C242 289.1 242 42.6 236 42.6"/><path class="sk-f2" d="M11 8L223 8Q233 8 233 18L233 64Q233 74 223 74L11 74Q1 74 1 64L1 18Q1 8 11 8Z"/><path class="sk-l2" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.7 34.1, 234.3 46.6, 232.6 66 M232.3 18.1 C231.9 30.8, 233.2 41.9, 233.4 64.9 M233 64 C231.6 70.3, 228.7 73.9, 221.7 76.2 M234.3 64.6 C231.9 69.3, 227.2 75, 220.7 71.7 M223.1 73.6 C146.5 76.1, 66.8 74.6, 12.9 75.1 M222.1 74.9 C172 73.2, 120 73.6, 11.9 73.8 M11 74 C5.9 75.8, 3 70.2, -0.7 62.6 M12.5 72.3 C4.8 76.1, 0 71.8, 3.3 65.2 M0.6 65.7 C3.1 47, 2.7 35.4, 1.4 19.3 M0.5 62.9 C0.3 46.2, 0.8 30.2, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">How do I look back</text><text class="sk-t sk-b" x="117" y="60.1" font-size="19.5" text-anchor="middle">once?</text><g class="mm-n"><path class="sk-l2" d="M7.8 79.6 C7.4 120.1, 9.4 163.8, 6.7 293.1 M6.8 77.1 C5.5 156.9, 4.7 237.6, 7.3 291.1"/><text class="sk-t" x="20" y="103" font-size="19.5" text-anchor="start">1  q · k</text><text class="sk-t" x="20" y="137" font-size="19.5" text-anchor="start">2  ÷ √d</text><text class="sk-t" x="20" y="171" font-size="19.5" text-anchor="start">3  softmax</text><text class="sk-t" x="20" y="205" font-size="19.5" text-anchor="start">4  add the values by</text><text class="sk-t" x="20" y="230" font-size="19.5" text-anchor="start">share</text><text class="sk-t" x="20" y="264" font-size="19.5" text-anchor="start">5  mask: minus</text><text class="sk-t" x="20" y="289" font-size="19.5" text-anchor="start">infinity, before step 3</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="332.0" width="234" height="112.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 307.5C242 307.5 242 352.5 236 352.5"/><path class="sk-l1" d="M248 309.1C242 309.1 242 354.1 236 354.1"/><path class="sk-f1" d="M11 332L223 332Q233 332 233 342L233 363Q233 373 223 373L11 373Q1 373 1 363L1 342Q1 332 11 332Z"/><path class="sk-l1" d="M10.7 332.7 C54.5 331, 94.8 332.8, 223.8 331.5 M11.2 332.4 C94.1 331.6, 178 332.5, 223.8 332.8 M223 332 C229.8 334, 233.3 337.4, 234.3 341.7 M222 332.1 C229.9 329.9, 235.1 337.1, 234.6 342.7 M233.6 340.7 C233.8 349, 231.4 358.4, 233.8 365 M232 342.5 C233.5 350.1, 232.9 358.6, 232.9 361.9 M233 363 C231.3 370.5, 227.8 372.8, 221.9 374.6 M234 363.8 C231.6 371.6, 231.5 372.2, 225.1 374.3 M224.3 374.1 C177.5 374.1, 132.9 374.9, 12.9 371.1 M223 373.9 C157.7 372.2, 91.6 372.9, 10.2 373.1 M11 373 C2.6 371, 3 370.3, 1.4 365 M10.4 371.4 C5.7 373.5, 1.8 370.4, 1.1 364.5 M2.9 362.7 C-0.9 356.7, 1.1 353.5, 2.2 339.9 M1.9 363.2 C1.5 354.8, 1.8 346.7, 0.5 342.1 M1 342 C2.5 333.7, 2.5 331.8, 11.4 333.8 M2.7 342.2 C2.2 337.3, 6.8 333.1, 9.4 334.2 M11 332 C11 332, 11 332, 11 332 M11 332 C11 332, 11 332, 11 332"/><text class="sk-t sk-b" x="117" y="359.1" font-size="19.5" text-anchor="middle">How does it learn?</text><g class="mm-n"><path class="sk-l1" d="M5.4 376.6 C6.2 389.4, 7.9 399, 4.9 432.1 M7.6 376.6 C6.8 387.4, 7.4 399, 6.1 430.6"/><text class="sk-t" x="20" y="402" font-size="19.5" text-anchor="start">6  slope of a share: a</text><text class="sk-t" x="20" y="427" font-size="19.5" text-anchor="start">× (1 − a)</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="470.0" width="234" height="137.0" rx="10"/><path class="sk-l4 sk-thick" d="M248 327.5C242 327.5 242 503.0 236 503.0"/><path class="sk-l4" d="M248 329.1C242 329.1 242 504.6 236 504.6"/><path class="sk-f4" d="M11 470L223 470Q233 470 233 480L233 526Q233 536 223 536L11 536Q1 536 1 526L1 480Q1 470 11 470Z"/><path class="sk-l4" d="M12.4 468.6 C53.9 470.2, 97.6 470.4, 222.3 470.3 M11.8 470.9 C61.6 469.1, 111.5 468.8, 222.6 470.3 M223 470 C230.8 471, 233.8 473.4, 235 482 M224.7 469.7 C227.7 471.3, 231.6 472.1, 235.5 479.1 M234.2 479.8 C233.2 491.5, 232.2 502.5, 234.9 527.9 M234 480.8 C233.4 492.9, 233.3 506.1, 232.3 525.2 M233 526 C230.9 534.7, 231.3 535.8, 222.2 536.9 M233.7 527 C231.3 532.8, 230.8 538.4, 224.4 536 M221.6 534.8 C166.1 539.9, 114.2 539.2, 12.9 535 M223.8 536.8 C141.5 537, 61.4 536.2, 10.4 536.3 M11 536 C3.7 534.5, 2.9 534.4, -1 526.9 M12.7 534.6 C6.6 534.9, -1.3 533, -1.2 527.8 M0.9 528 C0.1 508.4, 0 491.7, 3 478.9 M1.2 525.2 C0.6 517, 0.7 506.5, 1.8 479.7 M1 480 C-1 472.8, 4.6 471.2, 10.5 471.2 M-0.9 478.8 C1.9 473, 3.4 471.3, 11.3 467.7 M11 470 C11 470, 11 470, 11 470 M11 470 C11 470, 11 470, 11 470"/><text class="sk-t sk-b" x="117" y="497.1" font-size="19.5" text-anchor="middle">How does it know</text><text class="sk-t sk-b" x="117" y="522.1" font-size="19.5" text-anchor="middle">the order?</text><g class="mm-n"><path class="sk-l4" d="M7.3 541.7 C4.3 550.6, 5.5 562.6, 7.5 591.6 M6.1 540.2 C7.5 554.4, 7.2 567.1, 7 593"/><text class="sk-t" x="20" y="565" font-size="19.5" text-anchor="start">7  turn q and k: the</text><text class="sk-t" x="20" y="590" font-size="19.5" text-anchor="start">distance stays</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="8.0" width="234" height="171.0" rx="10"/><path class="sk-lbad sk-thick" d="M352 287.5C358 287.5 358 28.5 364 28.5"/><path class="sk-lbad" d="M352 289.1C358 289.1 358 30.1 364 30.1"/><path class="sk-fbad" d="M377 8L589 8Q599 8 599 18L599 39Q599 49 589 49L377 49Q367 49 367 39L367 18Q367 8 377 8Z"/><path class="sk-lbad" d="M376.2 8.5 C419.3 5.6, 462.5 7.9, 590.6 9.1 M376.6 7.5 C435.6 9.5, 493.8 8.2, 589.4 7.8 M589 8 C597.8 8, 600.4 9.4, 597.4 18 M589 7.2 C596.6 7.7, 599.2 12.1, 597.3 15.6 M600.8 19 C599.7 22.5, 600.2 27.9, 597.7 40.9 M599.8 17 C598.3 26, 598.5 34, 600 38.4 M599 39 C600.9 44.4, 596.4 48.8, 588.4 49.3 M599.5 40.2 C596.9 43.9, 596.1 49.5, 589.7 47.6 M588.7 49.3 C524.6 47, 457.6 48.6, 378.9 48.8 M588.7 49.8 C535.6 50, 483.8 49.5, 376.7 49.5 M377 49 C370.8 48, 368.8 44.1, 367 38.9 M376.6 47.7 C368.4 51.4, 366.5 45.5, 367.7 41.2 M364.9 39 C366.4 33.2, 368.7 26.1, 365.3 17.9 M366.4 39.5 C366.8 33.4, 366.8 28.9, 366.9 17.2 M367 18 C365.8 12, 368.2 6.2, 375.6 8.6 M366 19.7 C367.7 13.7, 371.1 9.6, 379.2 6.2 M377 8 C377 8, 377 8, 377 8 M377 8 C377 8, 377 8, 377 8"/><text class="sk-t sk-b" x="483" y="35.1" font-size="19.5" text-anchor="middle">What does it store?</text><g class="mm-n"><path class="sk-lbad" d="M370.8 52.4 C373.8 73.5, 370.1 99.8, 371.8 164.4 M372.9 53.8 C371.8 86.9, 372.9 120.4, 374 164.5"/><text class="sk-t" x="386" y="78" font-size="19.5" text-anchor="start">8  2 × layers × heads</text><text class="sk-t" x="386" y="103" font-size="19.5" text-anchor="start">× size × bytes</text><text class="sk-t" x="386" y="137" font-size="19.5" text-anchor="start">9  note × matrix:</text><text class="sk-t" x="386" y="162" font-size="19.5" text-anchor="start">move the matrix to q</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="239.0" width="234" height="112.0" rx="10"/><path class="sk-l0 sk-thick" d="M352 307.5C358 307.5 358 259.5 364 259.5"/><path class="sk-l0" d="M352 309.1C358 309.1 358 261.1 364 261.1"/><path class="sk-f0" d="M377 239L589 239Q599 239 599 249L599 270Q599 280 589 280L377 280Q367 280 367 270L367 249Q367 239 377 239Z"/><path class="sk-l0" d="M377.8 237.5 C418.6 242.8, 461.4 239.5, 589.1 240.8 M377.3 239 C445.5 238, 512.1 237.5, 588.3 238.3 M589 239 C594.4 238, 600.9 242.9, 598.2 247 M587.3 237.7 C594.4 237.1, 600.8 240.1, 598.2 250.1 M597 251.2 C599.9 256.5, 597.4 262.1, 598.8 271.8 M599.6 248.3 C599.6 254.8, 600.2 260.5, 599.5 269.7 M599 270 C600.5 276.6, 595.5 279.7, 588.7 279.7 M599.2 271.4 C596.6 278.2, 595.4 278.6, 589.1 282.2 M589.8 281.8 C513.2 276.9, 438.9 277, 378.9 280.7 M589.6 280.8 C521.4 280.9, 453.6 280.8, 376.9 280.7 M377 280 C371.8 279.5, 368.8 276.2, 369.1 268.9 M379 278.9 C369.2 280.8, 368.4 276.1, 365.4 272.5 M367.3 268 C367.3 266.6, 367.7 259.6, 366.1 249.9 M367.8 269.5 C367.9 264.7, 367.6 258.8, 366.1 249.9 M367 249 C366.6 244.1, 370.2 238.7, 379.1 239 M366.8 249.3 C367.4 242.3, 372.8 240.8, 376 237.7 M377 239 C377 239, 377 239, 377 239 M377 239 C377 239, 377 239, 377 239"/><text class="sk-t sk-b" x="483" y="266.1" font-size="19.5" text-anchor="middle">How many pairs?</text><g class="mm-n"><path class="sk-l0" d="M372.7 285.6 C373.8 295.3, 373.9 303.4, 374.4 337.3 M373.7 283.2 C372.6 302.1, 373 321.2, 372.7 335.9"/><text class="sk-t" x="386" y="309" font-size="19.5" text-anchor="start">10  n(n+1)/2, or</text><text class="sk-t" x="386" y="334" font-size="19.5" text-anchor="start">about n × window</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="411.0" width="234" height="196.0" rx="10"/><path class="sk-l3 sk-thick" d="M352 327.5C358 327.5 358 444.0 364 444.0"/><path class="sk-l3" d="M352 329.1C358 329.1 358 445.6 364 445.6"/><path class="sk-f3" d="M377 411L589 411Q599 411 599 421L599 467Q599 477 589 477L377 477Q367 477 367 467L367 421Q367 411 377 411Z"/><path class="sk-l3" d="M375.6 411.4 C418 412.1, 460.4 411, 587.6 409.7 M377.9 411.5 C453.4 412.5, 530.4 412.8, 589.1 411.8 M589 411 C595.4 408.9, 597.1 412.9, 598.9 421.3 M590 409.3 C597.2 412.6, 597.4 414.2, 599.1 420.5 M597.6 419.9 C600.3 432.5, 599.2 439.2, 600 468.8 M599.4 420.7 C598.8 438.7, 599.7 458.3, 599 466.9 M599 467 C600.1 474.7, 594.6 476.7, 588.9 476 M598.9 468.6 C601.4 473.4, 594.7 478.8, 588.4 477.9 M587.1 476.5 C548 476.7, 504.9 475.3, 378.9 478.6 M588.5 477.8 C507.1 477.8, 425.2 478.1, 377.2 478 M377 477 C368.5 477, 368.7 474.3, 366.7 464.9 M376.9 476 C370.1 476.3, 365.2 472.7, 368.2 464.8 M365.3 467.3 C367.5 453, 365.9 433.3, 366.8 422.9 M367 467.8 C366.9 455.2, 366.5 441.2, 367.4 421.5 M367 421 C367.5 412.8, 372.3 412.1, 378.3 410.4 M367.7 419.9 C367.1 411.9, 369.4 413, 377.9 410.2 M377 411 C377 411, 377 411, 377 411 M377 411 C377 411, 377 411, 377 411"/><text class="sk-t sk-b" x="483" y="438.1" font-size="19.5" text-anchor="middle">Can the past fit on</text><text class="sk-t sk-b" x="483" y="463.1" font-size="19.5" text-anchor="middle">one page?</text><g class="mm-n"><path class="sk-l3" d="M374.6 480.3 C373.4 502.2, 373 524.6, 372.7 594.2 M372.3 480.7 C375.3 523.7, 374.9 566.4, 373.6 593.6"/><text class="sk-t" x="386" y="506" font-size="19.5" text-anchor="start">11  Q(K turned × V):</text><text class="sk-t" x="386" y="531" font-size="19.5" text-anchor="start">one matrix</text><text class="sk-t" x="386" y="565" font-size="19.5" text-anchor="start">12  fade by alpha,</text><text class="sk-t" x="386" y="590" font-size="19.5" text-anchor="start">close beta of the gap</text></g></g></svg><figcaption>The chain in six steps. Each branch is one question, and its notes are the formulas that answer it.</figcaption></figure>

## Look back once

**1. Score.** How well does a question fit a label? Multiply and add: $$r_j = q \cdot k_j$$.

Try it: $$q$$ = (2, 2, 0, 0), and the key of "cat" is (1, 1, 0, 0).

<details>
<summary>Answer</summary>

2 × 1 + 2 × 1 = **4**. The keys of "sat", "mat" and "it" give 0, 2 and 0.

</details>

**2. Shrink.** Why not use the scores as they are? With $$d$$ independent random numbers of mean 0 and variance 1, the variance of a score is $$d$$. A large spread makes softmax choose one word. So divide by the spread: $$s_j = r_j / \sqrt{d}$$.

Try it with $$d = 4$$.

<details>
<summary>Answer</summary>

√4 = 2, so the scores 4, 0, 2, 0 become **2, 0, 1, 0**.

</details>

**3. Share.** How do scores become parts of one whole?

$$
a_j = \frac{e^{s_j}}{\sum_l e^{s_l}}
$$

Try it. You need $$e^2$$ = 7.39, $$e^1$$ = 2.72 and $$e^0$$ = 1.

<details>
<summary>Answer</summary>

The sum is 7.39 + 1 + 2.72 + 1 = 12.11. The shares are **0.61, 0.08, 0.22, 0.08**.

</details>

**4. Mix.** What does the word take home? $$z = \sum_j a_j v_j$$.

Try it: "cat" hands over (10, 0), "mat" (0, 10), and the others nothing.

<details>
<summary>Answer</summary>

0.61 × (10, 0) + 0.22 × (0, 10) = **(6.1, 2.2)**. So "it" now carries mostly *living*.

</details>

**5. Hide.** What if a word may not be seen? Add $$-\infty$$ to its score $$s_j$$, **before** step 3. Its share becomes 0, and the others are divided by what is left.

Try it: hide "mat".

<details>
<summary>Answer</summary>

The sum is now 7.39 + 1 + 1 = 9.39. "cat" gets 7.39 ÷ 9.39 = **0.79**.

</details>

## Learn from it

**6. The slope.** How does a share change when a score changes?

$$
\frac{\partial a_i}{\partial s_j} = a_i(\delta_{ij} - a_j)
$$

Here $$\delta_{ij}$$ is 1 if $$i = j$$, and 0 otherwise. Show "mat" again, and try it for "cat" and its own score.

<details>
<summary>Answer</summary>

0.61 × (1 − 0.61) = **0.24**. At a share of 0.999 it would be 0.001. Then almost no training signal comes through, and that is the reason for step 2.

</details>

## Know the order

**7. Turn.** How does the score learn the distance? Turn both vectors by their places, and use $$R_m^\top R_n = R_{n-m}$$:

$$
(R_m q) \cdot (R_n k) = q^\top R_{n-m}\, k
$$

Try it with $$q$$ = (2, 1) at place 3, $$k$$ = (1, 3) at place 1, and 30° for each place. For a distance of 2, the score is 5 × cos 60° + 5 × sin 60°.

<details>
<summary>Answer</summary>

5 × 0.5 + 5 × 0.866 = **6.83**. Move both words by 6 places, and nothing changes.

</details>

## Pay the bill

**8. Store.** What does one token leave behind? With ordinary heads, MQA or GQA it is $$2 \times L \times H_{kv} \times d_h \times b$$ bytes.

Try it for Llama 3.1 8B: 32 layers, 8 key/value heads, 128 numbers in each key, 2 bytes.

<details>
<summary>Answer</summary>

2 × 32 × 8 × 128 × 2 = 131,072 bytes, or **128 KiB**. With all 32 heads it would be 512 KiB.

</details>

**9. Never open the note.** A short note $$c$$ holds the key, $$k = cW$$. Must you build every key? No, move the matrix to the query:

$$
q \cdot (cW) = (q\,W^\top) \cdot c
$$

Try it: $$q$$ = (1, 2), $$c$$ = (2, 1), and $$W$$ has the rows (1, 0) and (1, 1).

<details>
<summary>Answer</summary>

Open the note: $$cW$$ = 2 × (1, 0) + 1 × (1, 1) = (3, 1), and the score is 3 + 2 = **5**. Or change the query once: (1, 3), and 1 × 2 + 3 × 1 = **5**.

</details>

## Look at fewer words

**10. Count.** Each word reads itself and all earlier words: $$n(n+1)/2$$ pairs. With a window of $$w \le n$$ words, $$w(w+1)/2 + (n-w)\,w$$ are left.

Try it with 8 words and a window of 3.

<details>
<summary>Answer</summary>

8 × 9 ÷ 2 = **36** pairs. With the window: 6 + 5 × 3 = **21**.

</details>

## Keep one page

**11. Move the brackets.** Without softmax, $$(QK^\top)V = Q(K^\top V)$$. So the past is one matrix, $$S_t = S_{t-1} + v_t k_t^\top$$. If you divide by the total of the scores, you also keep the sum of the keys. Random keys disturb each other, and the error is about $$\sqrt{(n-1)/d}$$.

Try it: 16 facts, and keys of 64 numbers.

<details>
<summary>Answer</summary>

√(15 ÷ 64) = **0.48**. The test on [the delta rule](attention-the-delta-rule.md) measured 0.49.

</details>

**12. Fade and correct.** How do you replace a fact? Fade the memory by $$\alpha$$. Then close a part $$\beta$$ of the gap:

$$
S_t = \alpha_t S_{t-1}\big(I - \beta_t k_t k_t^\top\big) + \beta_t v_t k_t^\top
$$

Try it with one number. The memory says 4, the new value is 10, and both gates are 0.5.

<details>
<summary>Answer</summary>

Fade: 0.5 × 4 = 2. Correct: 2 + 0.5 × (10 − 2) = **6**.

</details>

## The short proofs

Each of these fits on a few lines. Say the first step, and the rest follows.

| Claim | First step | Full proof |
|---|---|---|
| The spread of a score is √d | The variances of $$d$$ independent products add up | [Scaling](attention-maths-scaling-and-gradients.md#how-far-a-random-sum-spreads) |
| RoPE keeps only the distance | Turning back is the transpose | [Position](attention-maths-position.md) |
| The average is the best shared key | Set the slope of the summed squares to 0 | [Memory](attention-maths-memory-and-compute.md) |
| $$1 + 2 + \dots + n = n(n+1)/2$$ | Write the sum twice, once backwards | [Work](attention-maths-work-and-sparse.md) |
| The delta rule is learning | Take the slope of half the squared gap | [Linear memory](attention-maths-linear-memory.md) |

To look up any other formula, use [the list of all equations](attention-every-equation.md).

**Next:** [the cards](attention-revise-with-cards.md) mix all of it, so that you cannot lean on the order.
