---
title: "FP8 Sums: How DeepSeek-V3 Kept One-Byte Training Exact Enough"
description: "Why a long FP8 sum loses small numbers, the move to FP32 every 128 products, what stays in a wider format, and how later models were trained."
date: 2026-11-10
tags: [deepseek, training, fp8, parallelism, llm]
series: "DeepSeek, From the Ground Up"
series_part: 11
motif: grid
accent: "#5b9cf5"
---

[The page before this one](deepseek-fp8-training.md) stored numbers in one byte and gave each group of 128 its own scale. This page puts those numbers to work in matrix products. It is the last of four pages on how DeepSeek-V3 was trained.

Two questions carry the page. How do you add thousands of coarse products without losing the small ones? And which numbers must never be coarse? Then we look at whether the run held, and at how the later models changed the recipe.

## The second problem: adding up

A matrix product is a long sum. Each output number is a dot product: multiply pairs, then add up thousands of products.

$$
y = \sum_{k=1}^{K} a_k \, b_k
$$

$$a_k$$ and $$b_k$$ are the two numbers of pair $$k$$, and $$K$$ is how many pairs there are. This is the textbook dot product. In the report's test, $$K$$ = 4,096. The products of FP8 numbers are fine. The running sum needs more care, because the chip keeps only the top bits of it.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §3.3.2 · page 17
> [![The Increasing Accumulation Precision paragraph, with limited to retaining around 14 bits, maximum relative error of nearly 2% and copied to FP32 registers on CUDA Cores highlighted](/img/deepseek/papers/p3-accum.png)](/img/deepseek/papers/p3-accum.png)
> [![The end of the paragraph: setting NC = 128 elements, equivalent to 4 WGMMAs, is the minimal interval that improves precision without substantial overhead; and E4M3 on all tensors, highlighted](/img/deepseek/papers/p3-nc128.png)](/img/deepseek/papers/p3-nc128.png)
>
> **What it says:** the FP8 matrix units of the H800 add up with a precision "limited to retaining around 14 bits", far below FP32. For two random matrices with inner size 4,096, this gives "a maximum relative error of nearly 2%". The fix: every so often, the partial sums are "copied to FP32 registers on CUDA Cores". "Setting $$N_C$$ = 128 elements, equivalent to 4 WGMMAs" is the smallest interval that helps without much slowdown. The page also says V3 uses E4M3 "on all tensors".
>
> **What it means:**
>
> Picture adding up a long shopping list on a calculator that shows only four digits. The first items are fine. But once the total is in the thousands, small items like 0.35 vanish in the rounding, and the error grows with every line. The fix is to add 128 lines on the small calculator, write the subtotal on paper in full, clear the calculator, and continue.
>
> The cost is that Tensor Cores must stop and hand partial sums to slower CUDA Cores. DeepSeek hides that too: on the H800, two groups of threads take turns, so one copies while the other multiplies. The same stop is the moment to divide out the scales of each group, which we come to below.

A tiny version, with decimal digits. Say the register keeps 3 significant digits. The running sum is 100, and ten more products of 0.4 arrive.

- **All in the narrow register.** $$100 + 0.4 = 100.4$$, which is cut to 100. The same happens ten times. The result is 100. The true sum is 104, so the error is $$4 / 104 = 3.8\%$$.
- **In pieces.** Add the ten small products in a fresh register: 0.4, 0.8, 1.2, up to 4.0. Every one fits in 3 digits. Then add that subtotal to a wide total: $$100 + 4 = 104$$. The error is zero.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_p3_pieces"></div><figcaption>The tiny version in 3D: a running sum of 100 and ten products of 0.4. Add them one at a time and each one vanishes. Then press “In pieces”: they are added to each other first, and the sum is 104. The plates are not to scale.</figcaption></figure>

How much can one addition lose? Take a simple register that keeps the top 14 bits of each result and cuts the rest. If the running sum $$y$$ lies between $$2^{e}$$ and $$2^{e+1}$$, the last bit it keeps is worth $$2^{e-13}$$. Everything below that bit is cut:

$$
\text{loss in one addition} < 2^{e-13} \le \frac{|y|}{2^{13}} = \frac{|y|}{8{,}192}
$$

For a sum of 1,000, $$e = 9$$, because 1,000 lies between 512 and 1,024. The last bit is worth $$2^{-4} = 0.0625$$, so a product of 0.05 disappears. That is up to about 0.012% of the sum each time, and 4,096 additions can lose it again and again. A short sum of 128 products stays small, so its last bit is worth less. This bound is ours, and it is for the simple register.

The real chip differs in one way. The ISCA paper (page 6) names its format: **FP22**, with 1 sign bit, 8 exponent bits and 13 mantissa bits. It lines up 32 products at a time to the largest one and cuts off the bits below, and only then adds. So the loss follows the largest product, not the result. In $$1 - 1 + 2^{-16}$$, the last term is cut before the sum, and the result is 0. When large terms cancel, the error can be the whole answer.

<figure class="fig sketch"><svg viewBox="0 0 600 430" role="img" aria-label="A loop with three stops. Add 128 products in the narrow register that keeps about 14 bits. Copy the subtotal to a wide FP32 total. Clear the register. Go round 32 times for 4,096 products."><text class="sk-t sk-b" x="300" y="30" font-size="22" text-anchor="middle">adding 4,096 products</text><path class="sk-f1" d="M182 52L418 52Q430 52 430 64L430 118Q430 130 418 130L182 130Q170 130 170 118L170 64Q170 52 182 52Z"/><path class="sk-l1" d="M180.2 50.8 C230.8 53.7, 276.5 53.4, 416.6 50.8 M181.5 51.9 C263.6 54.3, 347.5 54.3, 417.9 51.3 M418 52 C425.1 50.6, 429.7 55.7, 430.5 65.7 M418.7 52.6 C428.4 51.5, 430.5 55.7, 430.7 66.2 M430 65.9 C430.7 82.5, 431.3 97.5, 429.6 120 M429.3 64.1 C428.8 79, 430.1 92.2, 430.4 118.9 M430 118 C428.6 125.7, 425.1 129.9, 416.7 132.2 M431.3 118.6 C428.9 124.7, 423.5 131, 415.7 127.7 M418.1 129.6 C332.7 132.2, 244.4 130.8, 183.8 131.1 M417.2 130.8 C361.2 129.2, 303.3 129.5, 182.8 129.8 M182 130 C175.6 131.8, 172 125.5, 168.3 116.6 M183.5 128.3 C174.5 132.1, 169 127.1, 172.3 119.2 M169.6 119.7 C172.1 98.3, 171.7 84.1, 170.4 65.3 M169.5 116.9 C169.2 97.3, 169.7 78.3, 170.3 64.6 M170 64 C170.7 57.7, 174.5 50.4, 183.3 50 M170.8 65.6 C171.5 55.3, 174.8 52.8, 183.6 53.7 M182 52 C182 52, 182 52, 182 52 M182 52 C182 52, 182 52, 182 52"/><text class="sk-t sk-b" x="300" y="85" font-size="20" text-anchor="middle">add 128 products</text><text class="sk-t sk-cq" x="300" y="110.6" font-size="19.5" text-anchor="middle">narrow, keeps 14 bits</text><path class="sk-f4" d="M378 232L574 232Q586 232 586 244L586 298Q586 310 574 310L378 310Q366 310 366 298L366 244Q366 232 378 232Z"/><path class="sk-l4 sk-hatch" d="M369.2 234.8 C369.2 234.8, 369.2 234.8, 369.2 234.8 M369.2 234.8 C369.2 234.8, 369.2 234.8, 369.2 234.8 M369.6 250 C371.2 246.4, 376.4 241.8, 381.9 235.6 M368.4 248.4 C373 244.3, 376.1 239.2, 381.2 235.2 M370.2 263.4 C373.5 256.6, 379.5 250, 391.8 233.9 M368.3 262.1 C377.2 251.2, 388.1 240.8, 392.9 234.7 M370.5 278 C383.8 261.5, 397.7 246.1, 403.3 236.1 M369 276.8 C383.2 262, 394.6 246.6, 405.5 235.5 M368.3 292.1 C385 275.2, 398.8 254.3, 416.8 233 M369.4 289.2 C380 279.5, 390.1 267.2, 417.2 235.2 M367.6 303.5 C384.7 287.2, 400.5 271.9, 430.5 237 M370 304.3 C384.3 287.5, 397.2 271.5, 427.9 235.2 M372.7 311.6 C393.9 290.3, 414 265.6, 441.6 232.8 M374.6 311.1 C390.9 292.8, 406.8 272.5, 439.8 233.7 M384.9 311.7 C398.3 294.5, 411.7 279.9, 451.6 233.7 M386.2 312.3 C408.9 284.7, 431.6 259.2, 451.5 235.9 M396.6 311.7 C411.4 297.6, 426.3 279.5, 466 236.9 M397.1 310.5 C421.3 283.6, 444.4 258.1, 464.5 234.4 M409.4 311 C433.8 285.8, 455.9 257.9, 474.7 236.1 M409.7 311.7 C427.2 290.7, 445.5 269, 475.8 236.1 M420.1 311.5 C435.8 291, 453.5 274.1, 486.9 233.4 M421.9 312 C438.3 294.9, 452 277.7, 488.7 234.4 M435.2 311.5 C452 293.7, 469.2 273.3, 501.3 234.8 M435.1 310 C447.9 294, 463.5 277.1, 500.3 234.2 M445.9 313.7 C465 288.8, 485.2 266.2, 512.3 234.9 M445.9 312.4 C468.8 286.4, 492.1 260.4, 511.9 235.5 M458.2 311.7 C474.7 295.3, 487.8 275, 523.9 233.8 M457.2 311.8 C479.8 286, 501.1 261, 522.7 235 M469.3 310.3 C495.1 280.4, 522.9 250.4, 536.7 236.9 M470.5 312.5 C491.4 285.4, 516 258.8, 536.3 234.7 M480.2 312.3 C501.8 285, 522.2 261.5, 549.7 235.3 M481.7 312.3 C506 283.5, 529.7 255, 547.1 234.4 M492.4 313.1 C508.3 295.3, 525.1 276.4, 560.6 237.1 M492.7 311.1 C513.7 287.7, 535.4 265.2, 559.5 235.5 M504.7 313.1 C518.2 294.9, 533.7 280.8, 570.7 235 M505.3 312.1 C524 292.4, 541.2 270.1, 571.3 234.7 M517.1 312.6 C535.4 291.7, 556.5 270.3, 581.8 236.6 M516.5 311 C533.5 293.3, 550.4 273.6, 583.2 235.5 M528.7 310.9 C549.1 287.8, 572.6 264.3, 584.1 246.9 M529.4 310.5 C548.2 287.1, 569.1 264.5, 583.9 249.6 M542.3 310.1 C553.4 297.2, 561 285.8, 584.7 261.8 M541.5 310.7 C557.9 292.2, 573.4 273.6, 583.1 263.6 M551.4 309.8 C564.5 299.9, 574.4 285, 582.7 274.7 M554 311.4 C565.2 297.1, 577.1 285.7, 584.3 277.4 M564.8 309.8 C571.8 303.8, 576.7 299.4, 583.3 289.1 M565.1 310.5 C571.3 302.7, 579.4 296, 582.5 289.8 M576.3 312.8 C578.3 309, 580.9 308.2, 583.1 304.6 M576.6 311.8 C578 309.7, 579.6 308.6, 583.2 303.9"/><path class="sk-l4" d="M377.7 232.7 C418.4 230.8, 455.3 232.9, 574.9 231.5 M378.2 232.4 C454.8 231.6, 532.6 232.5, 574.9 232.9 M574 232 C582.1 234, 586.3 238.1, 587.3 243.7 M573 232.1 C582.2 229.9, 588.1 237.7, 587.6 244.7 M586.6 242.7 C587.1 263.1, 584.7 284.6, 586.8 300 M585 244.5 C586.1 264.5, 585.5 285.3, 585.9 296.9 M586 298 C584.3 306.8, 580.2 309.8, 572.9 311.6 M587 298.8 C584.6 307.9, 583.9 309.2, 576.1 311.3 M575.5 311.3 C531.8 311.1, 490.7 312, 380.2 307.8 M574 311 C513.8 309.1, 452.7 309.9, 377.1 310.1 M378 310 C368.3 308, 368 306.6, 366.4 300 M377.4 308.4 C371.4 310.5, 366.8 306.7, 366.1 299.5 M367.9 297.7 C363.7 283.2, 365.7 271.6, 367.2 241.9 M366.9 298.2 C366.5 276.9, 366.8 255.9, 365.5 244.1 M366 244 C367.5 234.4, 368.2 231.8, 378.4 233.8 M367.7 244.2 C367.2 238, 372.5 233.1, 376.4 234.2 M378 232 C378 232, 378 232, 378 232 M378 232 C378 232, 378 232, 378 232"/><text class="sk-t sk-b" x="476" y="265" font-size="20" text-anchor="middle">copy the subtotal</text><text class="sk-t sk-cq" x="476" y="290.6" font-size="19.5" text-anchor="middle">to a wide FP32 total</text><path class="sk-f0" d="M26 232L222 232Q234 232 234 244L234 298Q234 310 222 310L26 310Q14 310 14 298L14 244Q14 232 26 232Z"/><path class="sk-l0" d="M24.4 231.6 C63.9 236.3, 104.9 235.3, 219.9 234.1 M26.6 231.6 C67.2 232.8, 109.5 233.2, 221.1 232.6 M222 232 C228.4 233.5, 234.6 237.1, 235.7 244.8 M220.1 231.9 C231.7 231.6, 234.4 233.7, 236 243.9 M234.9 243.2 C231.7 258, 234.4 277.4, 233.1 300 M234 244.6 C233.2 261.8, 235 279.9, 234.7 298.2 M234 298 C234.3 305.2, 232.1 312, 221 309 M234.9 296.7 C234.9 304.5, 229 308.2, 221.2 310.7 M221.9 312.1 C174.4 307.9, 130.2 307.9, 28.2 308.3 M221.3 311 C155.3 310.1, 86.6 310, 26.3 310.2 M26 310 C16.8 310.4, 15.9 305, 13.2 299.5 M26.6 308.5 C19.8 309.7, 15.8 306.5, 15.5 297.2 M14.9 298.8 C15.3 287.9, 14.1 273.2, 15.6 242.4 M13.4 298.8 C15.2 282.1, 14.3 265.5, 13 245 M14 244 C16 235, 17.2 232.5, 28.2 231.3 M16.1 243.5 C15.1 236.8, 18.8 230.7, 27.9 231.9 M26 232 C26 232, 26 232, 26 232 M26 232 C26 232, 26 232, 26 232"/><text class="sk-t sk-b" x="124" y="265" font-size="20" text-anchor="middle">clear the register</text><text class="sk-t sk-cq" x="124" y="290.6" font-size="19.5" text-anchor="middle">start from zero</text><path class="sk-l0 sk-thick" d="M434.2 104.7 C444.2 112.4, 481.7 130.6, 492.7 150.9 C503.8 171.3, 499.1 214.4, 500.4 226.9 M433.2 104.2 C443.5 112, 483.4 129.2, 494.5 149.4 C505.6 169.6, 498.9 212.7, 500 225.5"/><path class="sk-l0" d="M500.1 226.6 C498.4 223.5, 497.9 221.6, 495.4 213.4 M499.7 226.1 C498.9 223.2, 497.5 219.8, 495.2 213.9"/><path class="sk-l0" d="M499.7 226.2 C501.7 223.6, 503.7 222.6, 509.1 216.5 M499.8 225.8 C502.3 223.5, 504.4 220.2, 508.6 216"/><path class="sk-l0 sk-thick" d="M359.8 275.4 C339.3 273.9, 311.2 277.7, 238.8 275.4 M361.9 276.8 C324.6 274.9, 289.3 274.9, 241 275.5"/><path class="sk-l0" d="M240.3 275.4 C241.9 275.3, 244.3 272.6, 251.2 270 M240.1 276 C243.8 273.9, 246.8 271.5, 250.9 269"/><path class="sk-l0" d="M239.9 276.6 C242.6 277.6, 244.8 278, 251.6 282.8 M240.2 275.7 C243.8 278.3, 247.7 280.9, 251 282.3"/><path class="sk-l0 sk-thick" d="M99.5 225.3 C100.8 212.7, 95.7 170.4, 106.8 150.1 C117.9 129.7, 156.1 111.1, 165.9 103.3 M100.9 227 C102.2 214.5, 95.4 171.4, 106.2 150.9 C116.9 130.4, 155.4 111.8, 165.3 103.9"/><path class="sk-l0" d="M166.6 103.7 C164.6 105.7, 163 107.8, 158.4 115.1 M165.7 103.9 C163.6 108, 160.5 112, 158.7 114.9"/><path class="sk-l0" d="M166.1 103.3 C164.2 102.9, 161.4 103, 153.5 102.2 M165.9 103.6 C163.5 103.5, 160.6 103.6, 153.5 102.5"/><text class="sk-t sk-c3 sk-b" x="300" y="190" font-size="22" text-anchor="middle">32 times</text><text class="sk-t sk-cq" x="300" y="216" font-size="20" text-anchor="middle">round</text><path class="sk-l0 sk-dash" d="M13.6 338.6 C128.3 341.4, 242.4 340.6, 585.2 338.8 M14 338.1 C143.8 338.8, 274.1 339.1, 585.7 338"/><text class="sk-t" x="300" y="374" font-size="20" text-anchor="middle">Small sums lose little in a narrow register.</text><text class="sk-t sk-b" x="300" y="404" font-size="20" text-anchor="middle">Only the wide total holds the large sum.</text></svg><figcaption>In short: a loop. Add 128 products in the fast, narrow register. Copy the subtotal to a wide FP32 total. Clear the register and go round again, 32 times for 4,096 products.</figcaption></figure>

We cannot run the H800's Tensor Cores on a laptop, so we built a model of the idea. Our accumulator keeps only 14 significant bits and cuts off the rest after every addition. It adds products one at a time, not 32 together as the chip does. We add 4,096 products of FP8-rounded random numbers, for 4,096 dot products, two ways:

```python
for k in range(K):
    low = keep_bits(low + prod[:, k])                 # (1) everything in the narrow accumulator
    part = keep_bits(part + prod[:, k])               # (2) narrow accumulator for 128 terms...
    if (k + 1) % 128 == 0:
        total = (total + part).float().double()       # ...then moved into an FP32 total
        part.zero_()
```

```
D. SIMULATION: 4,096 dot products of length K = 4,096 (FP8-rounded random inputs)
   narrow accumulator for all 4,096 terms   max error 0.4638%   mean error 0.0643%
   narrow for 128 terms, then FP32          max error 0.0045%   mean error 0.0009%
   (error = |result - exact sum| / sum of |terms|, so it does not blow up when the sum is near zero)
```

The error here is measured against the size of the terms, not of the result:

$$
\text{error} = \frac{|\hat{y} - y|}{\sum_{k} |a_k \, b_k|}
$$

$$\hat{y}$$ is the result of the narrow sum and $$y$$ is the exact sum. The bottom adds the sizes of all products. In the tiny example above, the bottom is $$100 + 10 \times 0.4 = 104$$, and the error is $$4 / 104 = 3.8\%$$. Dividing by the result itself would explode when positive and negative products cancel to a sum near zero.

<figure class="fig"><svg viewBox="0 0 720 210" role="img" aria-label="Simulated accumulation error: 0.46% worst case when all 4,096 products go through the narrow accumulator, 0.0045% when the partial sum moves to FP32 every 128 products."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">SIMULATION: adding up 4,096 products with a 14-bit accumulator</text><text class="t-tick t-strong" x="20.0" y="66.0" text-anchor="start">narrow sum of all 4,096</text><g class="mark"><title>narrow sum of all 4,096: max 0.4638%</title><rect class="s2" x="220" y="50" width="260.0" height="22" rx="3"/></g><text class="t-val" x="488.0" y="66.0" text-anchor="start">worst 0.4638%   mean 0.0643%</text><text class="t-tick t-strong" x="20.0" y="126.0" text-anchor="start">narrow for 128, then FP32</text><g class="mark"><title>narrow for 128, then FP32: max 0.0045%</title><rect class="s1" x="220" y="110" width="3.0" height="22" rx="3"/></g><text class="t-val" x="231.0" y="126.0" text-anchor="start">worst 0.0045%   mean 0.0009%</text><text class="t-tick" x="20.0" y="176.0" text-anchor="start">Error = |result - exact sum| / (sum of |terms|), over 4,096 dot products. A model of the idea,</text><text class="t-tick" x="20.0" y="196.0" text-anchor="start">not the H800 circuit. The V3 report does not say how its "nearly 2%" is measured.</text></svg><figcaption>Our simulation of a 14-bit accumulator. Adding all 4,096 products in it gives a worst-case error of 0.46%; moving the subtotal to FP32 every 128 products cuts it about 100 times. This is a model of the effect, not of the chip.</figcaption></figure>

Moving the subtotal every 128 terms cuts the worst error of our 4,096 trials about 100 times. Do not set our 0.46% beside the report's "nearly 2%". The report does not say what it divides by, and its circuit is not our plain cut-off. Only the direction of the result carries over.

### Why 128 fits both ideas

The two repairs meet in one number. Products are added in pieces of 128, and scales also change every 128 numbers. Each piece has its own scales, so each subtotal must be scaled back before it joins the total. The report says this in words, and the equation is ours. It takes two moves:

1. A stored number is close to the true number times its scale. So $$a_k \approx q^{a}_{k} / s^{a}_{g}$$ and $$b_k \approx q^{b}_{k} / s^{b}_{g}$$, and the product of a pair is $$q^{a}_{k} q^{b}_{k} / (s^{a}_{g} s^{b}_{g})$$.
2. Inside one piece, all 128 pairs share the same two scales. A shared divisor can be taken out of the sum:

$$
\hat{y} = \sum_{g} \frac{\sum_{k \in g} q^{a}_{k} \, q^{b}_{k}}{s^{a}_{g} \, s^{b}_{g}}
$$

$$g$$ counts the pieces of 128 products. $$q^{a}_{k}$$ and $$q^{b}_{k}$$ are the stored one-byte numbers of pair $$k$$. $$s^{a}_{g}$$ and $$s^{b}_{g}$$ are the two scales of piece $$g$$, and $$\hat{y}$$ is the finished sum.

Take two pieces with subtotals 80 and 120. Their scale products are 8 and 4. The answer is $$80/8 + 120/4 = 10 + 30 = 40$$. Adding first gives 200, and no single scale can turn that into the right answer for every input. So the chip must stop at each piece anyway, and the move to FP32 comes at the same stop.

## What stays in higher precision

FP8 is not used everywhere. Figure 6 shows the plan for one linear layer.

The three products of that layer, **Fprop**, **Dgrad** and **Wgrad**, are on [the page before](deepseek-fp8-training.md#the-three-products-of-a-linear-layer).

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · Figure 6 and §3.3.1 · page 15
> [![Figure 6: the three GEMMs of a linear layer, Fprop, Dgrad and Wgrad, each taking FP8 inputs and accumulating in FP32, with BF16 inputs and outputs and FP32 master weights, weight gradients and optimizer states](/img/deepseek/papers/p3-fig6.png)](/img/deepseek/papers/p3-fig6.png)
> [![Page 15: original precision kept for the embedding module, the output head, MoE gating modules, normalization operators and attention operators, highlighted](/img/deepseek/papers/p3-fp8-keep.png)](/img/deepseek/papers/p3-fp8-keep.png)
>
> **What it says:** all three GEMMs of a linear layer run in FP8: Fprop (forward), Dgrad (gradient for the input) and Wgrad (gradient for the weights). Figure 6 shows each one with a sum in FP32. The original precision, BF16 or FP32, is kept for "the embedding module, the output head, MoE gating modules, normalization operators, and attention operators".
>
> **What it means:**
>
> The rule is: FP8 where the arithmetic is, high precision where the risk is. The linear layers hold almost all the FLOPs, so they go to FP8. The parts that are cheap or touchy stay wide. The gate picks experts, and a small rounding error there would send a token to the wrong expert. Normalisation divides by a computed size. The output head turns numbers into probabilities over 128K tokens.
>
> The FP32 sum is the two-step sum of this page: 128 products in the narrow register, then FP32.
>
> Note the converters in the figure, marked "To FP8" and "To BF16". Every arrow is a cast with its own fine-grained scale. The master copy of every weight stays in FP32, and the FP8 weights are made from it. Some FP8 activations live longer: V3 saves them for the backward pass or sends them to other GPUs.

The rest of the precision plan, from §3.3.3 (page 18), fits in a table:

| Item | Format in V3 | Why |
|---|---|---|
| Linear layer products (Fprop, Dgrad, Wgrad) | FP8 E4M3 inputs; 128 products in the narrow register, then FP32 | Most of the arithmetic |
| Master weights, weight gradients | FP32 | Small updates must not round away |
| AdamW first and second moments | BF16 | Report: no "observable performance degradation" |
| Activations saved for backward | FP8, tile-scaled | Memory |
| Input of the linear after attention | Custom E5M6 | Attention's backward needs it; precision-sensitive |
| SwiGLU input in MoE | FP8, output recomputed | Memory |
| Token dispatch to experts | FP8 | Halves network traffic |
| Combine back from experts | BF16 | Report: kept to "preserve training precision" |
| Embedding, output head, gate, norms, attention | BF16 or FP32 | Sensitive or cheap |

### The AdamW step, and why master weights stay wide

The table keeps the master weights in FP32, because small updates must not round away. The training rule shows how small an update is. V3 uses **AdamW**. For one weight $$w$$, a step is

$$
\Delta w = -\eta \left( \frac{\hat m}{\sqrt{\hat v} + \epsilon} + \lambda w \right)
$$

$$\eta$$ is the learning rate. $$\hat m$$ is a running average of the weight's gradient, and $$\hat v$$ is one of its square. The hats mean that both are corrected for their start at zero. $$\epsilon$$ is a tiny number that stops a division by zero, and $$\lambda = 0.1$$ is the weight decay. The rule comes from the [AdamW paper](https://arxiv.org/abs/1711.05101), Algorithm 2, line 12. We write it as PyTorch does, where the learning rate also multiplies the decay. The V3 report gives the constants and no equation. [The maths page](deepseek-the-maths-of-one-training-step.md#the-step-that-deepseek-v3-takes) builds the two averages step by step.

The point here is the size. If the gradient is always 2, then $$\hat m = 2$$ and $$\hat v = 4$$, and the fraction is $$2 / \sqrt{4} = 1$$, if we leave out the tiny $$\epsilon$$. If it is always 200, the fraction is $$200 / \sqrt{40{,}000} = 1$$ again. The gradient's size cancels. So for a small weight, a step is about as large as the learning rate, or smaller when the gradient changes sign.

Now compare that step with the gap between two neighbouring numbers of the format. Rounding goes to the nearest mark, so a weight that sits on a mark stays there when

$$
|\Delta w| < \frac{\text{gap}}{2}
$$

This is our own reading of the rounding rule. V3's weights start at random with a standard deviation of 0.006. Near 0.006, BF16 numbers are $$2^{-15} = 0.0000305$$ apart. At the end of the run the learning rate is only 0.0000073, and half a gap is 0.0000153:

```
10. One weight near 0.006 and one optimizer step: does the step survive the rounding?
   the BF16 number nearest to 0.006 is 0.006012; the marks there are 2^-15 = 0.0000305 apart
   a step of 0.0002200: a BF16 weight moves by 0.0002136, an FP32 weight by 0.0002200
   a step of 0.0000073: a BF16 weight moves by 0.0000000, an FP32 weight by 0.0000073
```

A BF16 weight of this size would stay where it is, step after step, and the end of the run would teach it nothing. For a smaller weight, the marks are closer. Near 0.001, half a gap is only 0.0000038, and the same step survives. So BF16 would freeze the larger weights first. The FP32 master copy adds up the small steps, and the FP8 copy moves when they reach a mark.

<figure class="fig sketch"><svg viewBox="0 0 600 440" role="img" aria-label="A zoom-in. Above, a line of BF16 numbers with one small piece circled near 0.006. Below, the piece enlarged: marks 0.0000305 apart. A late step of 0.0000073 covers a quarter of a gap. In BF16 the weight falls back to its mark, in FP32 it keeps the step."><text class="sk-t sk-b" x="14" y="30" font-size="21" text-anchor="start">the BF16 numbers near 0.006</text><path class="sk-l0 sk-thick" d="M13.1 61.4 C129.2 63.8, 242.9 63.7, 585.3 61.4 M13.8 61.9 C213.5 64.8, 414.1 64.8, 586 61.7"/><path class="sk-l0" d="M30.8 55.5 C29.6 56.6, 31.4 60.5, 29.7 71 M29.8 53.2 C30.3 59.5, 29.6 66.7, 30.3 69.1"/><path class="sk-l0" d="M45.1 54.6 C46.5 55.9, 44.6 60.8, 46.2 69.6 M45.5 54.3 C45.3 59.7, 46.1 66.7, 46.1 70.7"/><path class="sk-l0" d="M59.5 53.7 C59.9 58.6, 61.3 61, 59.1 71.7 M61.3 53.7 C60.4 56.7, 60.8 60.3, 60.1 70.5"/><path class="sk-l0" d="M77.5 52.8 C76.8 57.9, 78 61.3, 75.6 70.3 M77 54.8 C76.8 58.6, 76.9 62.1, 75.9 70.2"/><path class="sk-l0" d="M91.9 55.4 C89.8 57.2, 90.8 61.5, 92 68.9 M90.9 54.2 C91.9 58.8, 91.7 62.1, 91.6 70"/><path class="sk-l0" d="M106.2 54.5 C106.7 56.4, 107.5 61.7, 108.5 71 M106.6 53.5 C106.5 58.9, 106 62.2, 107.4 69.8"/><path class="sk-l0" d="M120.6 53.6 C123.6 55.7, 120.6 62, 121.4 69.6 M122.3 54.6 C121.6 59.1, 122.5 63.9, 123.2 69.6"/><path class="sk-l0" d="M138.6 52.6 C137 58.5, 137.4 58.7, 137.9 71.7 M138 54 C138.4 59.3, 137.3 64, 137.2 69.4"/><path class="sk-l0" d="M153 55.3 C153.9 57.7, 154.1 58.9, 154.3 70.2 M153.7 53.3 C153.1 59.5, 153.4 65.7, 152.9 69.2"/><path class="sk-l0" d="M167.3 54.3 C167.3 57, 167.2 59.2, 167.3 68.8 M169.5 54.4 C168.2 59.7, 168.2 65.7, 168.7 70.7"/><path class="sk-l0" d="M185.3 53.4 C184.2 56.3, 183.9 59.4, 183.7 70.9 M183.4 53.8 C185 59.8, 184.7 65.8, 184.5 70.5"/><path class="sk-l0" d="M199.7 52.5 C201.1 55.5, 200.6 59.6, 200.2 69.5 M199.1 53.1 C199.6 56.8, 199 61.1, 200.3 70.3"/><path class="sk-l0" d="M214 55.1 C214.5 58.3, 213.8 59.9, 213.2 71.6 M214.8 54.3 C214.7 57, 215.5 61.2, 214.3 70"/><path class="sk-l0" d="M228.4 54.2 C231.5 57.6, 230.5 60.1, 229.6 70.2 M230.5 53.6 C229.4 57.2, 229.9 61.2, 230 69.8"/><path class="sk-l0" d="M246.4 53.3 C244.8 56.8, 247.2 60.3, 246.1 68.8 M246.2 54.7 C246.2 59.1, 246.4 63, 245.8 69.6"/><path class="sk-l0" d="M260.8 52.4 C261.8 56.1, 260.4 60.6, 262.5 70.9 M260.2 54.1 C261.3 59.3, 261.1 63, 261.6 69.4"/><path class="sk-l0" d="M275.1 55 C274.7 58.9, 276.7 60.8, 275.5 69.5 M275.9 53.4 C275.9 59.5, 275.5 64.8, 275.6 69.2"/><path class="sk-l0" d="M293.1 54.1 C291.6 58.2, 293.4 61.1, 291.9 71.6 M291.6 54.5 C292.7 59.6, 292 64.8, 291.4 70.7"/><path class="sk-l0" d="M307.5 53.2 C308.6 57.4, 306.6 61.3, 308.4 70.2 M307.3 53.9 C307.4 59.8, 306.3 64.8, 307.1 70.5"/><path class="sk-l0" d="M321.8 52.3 C322 56.7, 323.3 61.5, 321.3 68.8 M323 53.2 C322.4 60, 322.9 66.6, 322.9 70.3"/><path class="sk-l0" d="M336.2 54.9 C338.9 55.9, 336.5 61.8, 337.8 70.9 M338.7 54.4 C337.5 60.2, 337.6 66.6, 338.7 70.1"/><path class="sk-l0" d="M354.2 54 C352.3 58.7, 353.2 62, 354.3 69.5 M352.7 53.7 C353.9 57.2, 353.7 60.2, 352.7 69.9"/><path class="sk-l0" d="M368.6 53 C369.2 58, 369.9 58.7, 367.2 71.6 M368.4 54.8 C369 57.3, 368.5 62, 368.4 69.6"/><path class="sk-l0" d="M382.9 55.7 C382.6 57.3, 383.1 59, 383.7 70.1 M384.1 54.2 C384.1 57.5, 385 62, 384.2 69.4"/><path class="sk-l0" d="M400.9 54.7 C399.5 56.5, 399.8 59.2, 400.1 68.7 M399.8 53.5 C398.7 57.7, 399.3 63.8, 400 69.2"/><path class="sk-l0" d="M415.3 53.8 C416.4 55.8, 416.5 59.4, 416.6 70.8 M415.5 54.6 C415.5 59.6, 415.8 63.8, 415.7 70.7"/><path class="sk-l0" d="M429.6 52.9 C429.8 58.6, 429.6 59.7, 429.5 69.4 M431.2 54 C430.2 59.8, 430.2 63.8, 429.8 70.5"/><path class="sk-l0" d="M444 55.5 C446.7 57.8, 446.3 59.9, 446 71.5 M445.2 53.3 C445.3 60, 444.9 65.6, 445.5 70.3"/><path class="sk-l0" d="M462 54.6 C459.7 57.1, 462.6 60.2, 462.5 70.1 M460.9 54.5 C462.1 60.2, 461.5 65.6, 461.3 70.1"/><path class="sk-l0" d="M476.4 53.7 C476.6 56.4, 475.8 60.4, 475.4 68.7 M476.6 53.8 C476.7 60.3, 475.8 65.6, 477.1 69.9"/><path class="sk-l0" d="M490.7 52.8 C493.5 55.6, 492.5 60.6, 491.9 70.8 M492.3 53.2 C491.8 57.3, 492.3 61, 492.8 69.7"/><path class="sk-l0" d="M508.7 55.4 C506.9 58.4, 505.7 60.9, 508.3 69.4 M508 54.3 C506.5 57.5, 506.7 61, 506.8 69.4"/><path class="sk-l0" d="M523.1 54.5 C523.8 57.7, 522.4 61.1, 521.3 71.5 M522 53.6 C523.3 57.7, 523.2 62.8, 522.6 69.2"/><path class="sk-l0" d="M537.5 53.6 C537.2 56.9, 539.1 61.3, 537.7 70.1 M537.7 54.7 C538.4 57.8, 537.9 62.8, 538.4 70.8"/><path class="sk-l0" d="M551.8 52.7 C554.1 56.2, 552.3 61.6, 554.2 68.7 M553.4 54.1 C553 58, 554 62.8, 554.1 70.5"/><path class="sk-l0" d="M569.8 55.3 C567.5 55.5, 569 61.8, 570.7 70.8 M569.1 53.5 C569.8 60, 568.8 64.6, 568.2 70.3"/><path class="sk-f2" d="M292 46L308 46Q316 46 316 54L316 70Q316 78 308 78L292 78Q284 78 284 70L284 54Q284 46 292 46Z"/><path class="sk-l2" d="M291.8 46.4 C295.1 47.1, 299.6 47.7, 307.2 45.4 M292.4 46.6 C297.7 46.7, 303.6 45.8, 307.5 46.1 M308 46 C311.2 47.8, 317.1 46.9, 317.5 55.5 M308.1 46.9 C313 43.7, 318.2 46.1, 318.3 53 M314.5 55.2 C316.3 60.5, 316.8 63.7, 316.9 70.9 M316.7 54 C316.8 58.5, 316.2 64.5, 316.5 70 M316 70 C314.1 76.7, 313.4 79.5, 306.9 79.5 M316.7 71.9 C316.6 73.2, 315.4 79.9, 306 80.4 M308 78.8 C302.5 78.3, 299.4 79.2, 293.6 79.5 M308.3 78.4 C302.7 78.1, 297.7 78.6, 292.5 78.1 M292 78 C286.3 78.5, 285 75.7, 282.6 71.6 M292.3 78.9 C288 76.2, 282.2 74, 282.9 69.8 M285.6 71.2 C282.3 66.1, 282.3 59.8, 285 52.3 M283.6 70.2 C283.9 65.7, 284.3 62.5, 283.9 53.8 M284 54 C282.5 48.9, 285.4 44.3, 292.3 44.2 M283.1 55.6 C285.3 49.7, 285.6 43.7, 290.6 44.3 M292 46 C292 46, 292 46, 292 46 M292 46 C292 46, 292 46, 292 46"/><path class="sk-l2 sk-dash" d="M282.7 79.4 C236.9 87.6, 185.6 95.2, 40.3 129.5 M284.7 79.9 C195.6 96.4, 107.7 114, 39.9 127.9"/><path class="sk-l2 sk-dash" d="M317.3 78.5 C364.6 88.3, 414.3 96.9, 561.3 128 M315.2 79.3 C408.8 96.5, 503.6 114.6, 560.3 127.7"/><text class="sk-t sk-cq" x="300" y="124" font-size="20" text-anchor="middle">enlarged</text><path class="sk-l0 sk-thick" d="M30.1 210.6 C138.5 210.8, 247 210.8, 569.4 209.3 M29.8 210.2 C140.2 209.3, 249.8 208.9, 570.3 209.7"/><path class="sk-l0 sk-thick" d="M89.1 184.3 C87.9 196.4, 88.5 203.7, 89.9 236.9 M89.9 183.7 C90.1 195.8, 89.1 208.2, 89.1 235"/><path class="sk-l0 sk-thick" d="M507.8 183.2 C509.9 195.5, 510.2 204, 511.2 235.1 M510.2 185.1 C510 196.7, 510.8 209.6, 509.5 237"/><text class="sk-t" x="300" y="266" font-size="20" text-anchor="middle">one BF16 gap: 0.0000305</text><circle class="sk-f1" cx="510" cy="210" r="11"/><path class="sk-l1" d="M506.1 200.3 C508 199.3, 509.2 200, 511.2 200.4 C513.1 200.8, 516.1 201.1, 517.8 202.9 C519.4 204.6, 521 208.4, 521 210.9 C521.1 213.5, 519.7 216.7, 518 218.2 C516.4 219.7, 513.6 219.7, 511.2 219.8 C508.8 220, 505.4 220.2, 503.7 219.1 C502 218, 501.4 215.2, 500.8 213.1 C500.3 211, 499.4 208.8, 500.2 206.5 C501.1 204.2, 504.4 200.3, 505.8 199.1 C507.1 198, 508.3 199.2, 508.4 199.5 M509.9 198.5 C512.1 198, 514 198, 515.4 199.4 C516.8 200.8, 517.7 204.2, 518.4 206.8 C519.2 209.3, 520.8 212.4, 520.1 214.7 C519.3 217, 515.5 219.5, 513.7 220.5 C511.9 221.5, 511 221.4, 509.1 220.5 C507.3 219.7, 504.2 217, 502.5 215.4 C500.8 213.8, 499 212.6, 499.1 210.8 C499.1 208.9, 500.9 205.9, 502.6 204.3 C504.4 202.6, 508.4 201.4, 509.6 200.9 C510.9 200.4, 510.6 201.1, 510.2 201.2"/><circle class="sk-f3" cx="409.533312" cy="210" r="11"/><path class="sk-l3" d="M412.5 199.6 C414.5 200.2, 416.9 202.3, 418.1 204.3 C419.3 206.4, 420 209.5, 419.7 211.9 C419.4 214.4, 418.2 217.5, 416.5 219.1 C414.7 220.6, 411.6 221.3, 409.3 221.3 C407 221.2, 404.1 220.4, 402.5 218.9 C401 217.5, 400.1 215, 399.8 212.6 C399.6 210.3, 399.8 207, 400.8 204.8 C401.9 202.6, 404.1 200.4, 406.2 199.6 C408.3 198.7, 411.9 199.6, 413.5 199.8 C415.1 200, 415.7 200.6, 415.7 200.9 M406.6 199.4 C408.4 198.5, 410.1 197.8, 412.2 198.8 C414.4 199.8, 418 203.2, 419.4 205.3 C420.7 207.4, 420.9 209.2, 420.6 211.4 C420.2 213.6, 418.7 217.2, 417 218.6 C415.4 219.9, 412.9 219.5, 410.6 219.7 C408.3 219.8, 404.9 220.6, 403.2 219.3 C401.4 218, 400.8 214.6, 400.1 211.8 C399.5 209, 398.4 204.4, 399.3 202.6 C400.1 200.8, 404.1 201.3, 405.2 201 C406.3 200.8, 405.8 201.2, 406.1 201.1"/><path class="sk-l2 sk-thick" d="M502.4 192.1 C487.4 189.8, 468.7 191.5, 414.3 190.2 M503.2 192.8 C475.8 190.6, 447.3 191, 414.4 192.2"/><path class="sk-l2" d="M414.1 191.6 C415.4 191.2, 417.3 189.4, 425.4 185.6 M413.4 192 C417 189.4, 421.2 187.8, 424.4 185.3"/><path class="sk-l2" d="M413.6 191.2 C416.1 193.7, 417.9 194.9, 424.3 198.4 M413.5 191.7 C417.8 194.7, 421.3 196.8, 424.5 198.6"/><text class="sk-t sk-c2 sk-b" x="445.766656" y="170" font-size="20" text-anchor="middle">one late step: 0.0000073</text><path class="sk-l0 sk-dash" d="M13.6 290.4 C127.8 292.6, 243.6 292.9, 586.2 290.7 M14.1 290.2 C228.2 291.1, 442.6 290.5, 586 289.7"/><path class="sk-fbad" d="M26 310L278 310Q290 310 290 322L290 368Q290 380 278 380L26 380Q14 380 14 368L14 322Q14 310 26 310Z"/><path class="sk-lbad" d="M24.2 310 C76.5 308.3, 125.7 310.1, 279.4 310 M26.6 309.8 C125.4 312.7, 225.3 312.8, 278.4 309.2 M278 310 C285.5 310.1, 290 313.5, 291.8 320.1 M276.8 308.1 C287.7 308.2, 291.6 313.8, 287.6 321.8 M291.8 321.7 C291.3 333.8, 291.7 346.1, 289.2 368.9 M289.6 321.8 C289.8 338.5, 289.1 353.5, 289.7 367.4 M290 368 C290.2 375.5, 285.1 381.3, 278.4 382.1 M289.1 366.6 C288.7 378.1, 283.8 380.8, 277 379.1 M277.2 378.6 C198.5 379.1, 115.3 378.7, 27.6 379.2 M277.7 380.3 C193 382.3, 107.9 381.3, 26.1 379.6 M26 380 C19.7 379.2, 14.7 374.2, 16 367.8 M27 381.7 C19.4 378.9, 13.4 377.2, 14.7 369.8 M12.7 366.1 C15.9 357.7, 12.6 344.4, 15.3 321.4 M13.3 366.9 C14.5 350.9, 14 335.9, 13.2 321.1 M14 322 C13.1 312.1, 20.2 308, 25.3 309.1 M13.8 323.9 C13.5 316, 16.9 309.2, 25.8 311.2 M26 310 C26 310, 26 310, 26 310 M26 310 C26 310, 26 310, 26 310"/><text class="sk-t sk-b" x="152" y="339" font-size="20" text-anchor="middle">BF16 weight</text><text class="sk-t sk-cq" x="152" y="364.6" font-size="19.5" text-anchor="middle">back to its old mark</text><path class="sk-f3" d="M322 310L574 310Q586 310 586 322L586 368Q586 380 574 380L322 380Q310 380 310 368L310 322Q310 310 322 310Z"/><path class="sk-l3 sk-hatch" d="M312.9 313.1 C312.9 313.1, 312.9 313.1, 312.9 313.1 M312.9 313.1 C312.9 313.1, 312.9 313.1, 312.9 313.1 M313 328.3 C319.6 322.8, 322.5 315.2, 324.6 312.3 M313 325.9 C317.6 323.2, 320.3 318.8, 325.4 312.7 M313 341.9 C317.2 333.3, 324.1 328.2, 338.9 314.4 M312.1 341.8 C321.9 330.2, 332.1 319.2, 336.8 312.7 M312 354.1 C327 340.9, 340.5 324, 348.8 312.9 M312.2 353.9 C326.7 338.2, 342.6 321.4, 348.9 311.6 M313 367.3 C327.5 356.6, 337.3 342.6, 362 312.6 M313 367.6 C323.5 357.2, 333.4 345.8, 360.1 313.9 M318.1 378.1 C330.8 360.2, 342.6 343.5, 371 313.1 M317.3 376.3 C337.7 355, 356.1 331.2, 371.9 313 M327.7 376.4 C347 360.3, 363.1 338.2, 383 312.3 M328.4 378 C346.1 356.9, 363.6 337.9, 383.8 312.2 M341 377.2 C356.8 356.1, 372.5 337.5, 397.6 314.7 M339.7 376.8 C357 357.3, 374.2 338.8, 395.6 312.1 M353.9 374.8 C374.1 352.2, 398.2 327.8, 409.4 314 M353.1 376.5 C365.9 360, 378.6 345, 408.1 312.7 M366.7 378.5 C376.8 361.9, 389.6 352, 418.6 313.1 M364.1 376 C376 362.6, 389 347.4, 420.6 311.8 M376.8 375.2 C389.7 360.2, 407.7 338.7, 433.4 315.3 M377.6 376.6 C390.4 360.4, 404.8 344.8, 431.3 312.2 M390.4 378.7 C406.2 358.4, 422.6 342.5, 443.2 315.1 M388.2 376.2 C409.2 353.1, 429.3 329.3, 444 312.3 M399.7 375.1 C419.5 356.8, 435.1 334.5, 458.2 315.2 M400.7 377.5 C418.1 356.7, 436.5 336.3, 456.9 312.8 M413.8 376.1 C430 358.2, 445 338.7, 468.5 312.4 M413.3 376.8 C424.7 361.2, 439.5 345.7, 468.9 312 M422.4 378.4 C445.3 352, 466.6 330.5, 478.7 311.7 M425.2 377.1 C441.7 357.3, 456.7 336.9, 480.3 312.5 M434.6 377.1 C452.4 359.5, 466.7 340.4, 490.2 315.4 M436.4 377.2 C450.2 361.3, 462.8 348.1, 492 314.2 M448 377.4 C464.4 358.9, 484.2 337.2, 503.3 311.3 M447.4 377.9 C468.4 353.1, 490.1 327.6, 504.6 312.7 M459.8 378.4 C477.9 357.9, 491.9 338.3, 514.5 314.2 M460.3 378 C477.6 355.8, 497.8 334.5, 516.6 313.4 M472.5 379.1 C489.7 356.1, 508.5 332.2, 527.1 314.7 M472.6 377.9 C487.5 357.2, 505.6 338.1, 528.3 312.6 M482.9 375.8 C495.2 362.8, 507 348.1, 538.4 312.4 M483.2 377.7 C499.8 357.7, 515.9 340.3, 540.5 312.3 M495.6 377.5 C509.5 361, 523.6 342, 552.4 311.3 M495.9 376.9 C508.4 361.3, 519.6 347.7, 551.6 312.8 M509.1 375.4 C522.9 357.5, 540.4 341, 562.3 314 M507.2 376 C519.4 364.3, 529.6 349.9, 563.1 312.3 M520.7 376.1 C543.5 352.6, 561.9 325.2, 575 313.7 M518.7 377.8 C533.6 357.8, 551.8 339.5, 574.7 314 M532.8 376.2 C544.6 360.6, 557.5 346.2, 581.7 318.8 M532 377.3 C549.9 357.6, 565.2 337.8, 582.7 318.5 M545.6 378.2 C556.3 362.1, 566.4 351.4, 581 332.7 M542.7 376.1 C556.5 363.2, 568.4 348.9, 582.5 332.2 M554.8 378 C564.6 365.6, 576.9 354.3, 585.3 343.9 M556.6 376.1 C563.7 367.1, 571.7 356.6, 582.6 344.9 M569.7 376.8 C572.2 367.9, 577.5 361, 582.6 357.8 M567.5 376.9 C571.3 371.2, 576.5 365.6, 583.7 359.2 M580 376.5 C580.1 375.6, 580.4 375.1, 583 373.2 M579.7 376.4 C580.7 375.7, 581.7 374.1, 582.7 372.9"/><path class="sk-l3" d="M321.8 311.7 C372 309.3, 424.3 309.4, 574 310.7 M321.4 310.3 C382.5 310.1, 442.2 309.1, 573.4 310.6 M574 310 C582.5 309, 586.6 315.9, 584.1 322.5 M575.5 312 C581.5 311.7, 584.1 315.8, 584.5 320.3 M584 322.9 C587.7 338.3, 585.1 352.2, 586.3 368.8 M585.3 322.2 C586.1 333.9, 585.7 344.2, 585.2 367.6 M586 368 C585.8 376.7, 580.2 381.2, 574.6 381.5 M584.8 366.7 C584.4 376.3, 584.1 378.9, 572.4 377.7 M574.3 380 C481.3 381.8, 388.7 380, 323.6 380 M574.5 380.3 C522.3 382.3, 469 381.7, 322.3 379.8 M322 380 C312.4 379.7, 310.6 375.4, 309.7 366.8 M320.9 381.9 C316.3 382.4, 311.2 376.8, 308.4 370.2 M311.1 368.5 C312 348.4, 311.1 332.4, 312.1 322.4 M310.7 368.2 C309.5 350.7, 311.1 333.9, 310.5 322.9 M310 322 C309.9 313.3, 313.8 309.4, 320.4 308.5 M310.7 322.5 C309.2 313.6, 314.5 309.4, 323.7 311.7 M322 310 C322 310, 322 310, 322 310 M322 310 C322 310, 322 310, 322 310"/><text class="sk-t sk-b" x="448" y="339" font-size="20" text-anchor="middle">FP32 weight</text><text class="sk-t sk-cq" x="448" y="364.6" font-size="19.5" text-anchor="middle">keeps the step</text><text class="sk-t sk-b" x="300" y="420" font-size="20" text-anchor="middle">Many lost steps add up to nothing.</text></svg><figcaption>In short: a zoom on the BF16 numbers near 0.006. The marks are 0.0000305 apart, and one late step is 0.0000073. The BF16 weight falls back to its old mark. The FP32 weight keeps the step.</figcaption></figure>

Did it work? The report checked FP8 against BF16 before trusting it.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §3.3 · page 15
> [![The FP8 introduction on page 15, with tile-wise grouping with 1 x Nc elements, block-wise grouping with Nc x Nc, and relative loss error remains consistently below 0.25% highlighted](/img/deepseek/papers/p3-fp8-025.png)](/img/deepseek/papers/p3-fp8-025.png)
>
> **What it says:** on two smaller models similar to V2-Lite and V2, each trained for about 1T tokens, "the relative loss error of our FP8-training model remains consistently below 0.25%" compared with BF16, "a level well within the acceptable range of training randomness".
>
> **What it means:**
>
> Before betting a two-month run on FP8, DeepSeek ran the same models twice, once in each format, and compared the loss curves. Appendix B.1 gives the sizes: about 16B parameters on 1.33T tokens, and about 230B on 0.9T tokens. A gap under 0.25% is small enough, in the report's judgement, to pass as the normal randomness of training.
>
> This is a test at a smaller scale. The 671B run itself has no BF16 twin. The evidence for full size is the model's results and the stability claim below.

The FP8 kernels became DeepGEMM, released in February 2025. The report itself says its tile-and-block design is "highly consistent with the idea of microscaling formats", which NVIDIA's Blackwell GPUs support in hardware.

> [!TIP] In production
> The main training libraries behind V3 are public, from DeepSeek's Open-Source Week in February 2025. They are **DualPipe** (the schedule), **DeepEP** (expert-parallel all-to-all), **DeepGEMM** (FP8 GEMMs) and **3FS** (the file system). The released V3 checkpoint also ships in FP8 E4M3 with 128 × 128 block scales, the same block size that training used for weights.

## Did it hold?

A cheap number format is only worth something if the run finishes cleanly.

### No irrecoverable loss spikes, no rollbacks

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §1 · page 4
> [![Page 4: during pre-training on 14.8T high-quality and diverse tokens, we did not encounter any irrecoverable loss spikes or have to roll back, highlighted](/img/deepseek/papers/p3-stable.png)](/img/deepseek/papers/p3-stable.png)
>
> **What it says:** "The pre-training process is remarkably stable. Throughout the entire training process, we did not encounter any irrecoverable loss spikes or have to roll back."
>
> **What it means:**
>
> In a long run, the loss sometimes jumps up suddenly. Usually it recovers. Sometimes it does not, and the team must reload a checkpoint from hours or days before, change something and try again. That is a **rollback**, and each one burns GPU time that a cost table may or may not show.
>
> The word "irrecoverable" matters. The sentence does not say the loss never jumped. It says no jump needed a rollback. The report shows no loss curve for the 14.8T-token run, so this is a statement we cannot check.

The claim matters because FP8 was new at this scale. A stable run also supports the cost table: 2,664K hours for one clean pass.

### When stability is not free: V4

V3's clean run is easier to value next to a run that was not clean. The V4 report is open about trouble:

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §4.2.3 · page 26
> [![Section 4.2.3 of the V4 report: we encountered notable instability challenges during training; simple rollbacks could temporarily restore the training state; the occurrence of spikes is consistently tied to outliers in the MoE layers, highlighted](/img/deepseek/papers/p3-v4-instability.png)](/img/deepseek/papers/p3-v4-instability.png)
>
> **What it says:** "We encountered notable instability challenges during training." Rollbacks "could temporarily restore the training state" but did not stop spikes from coming back. The spikes are "consistently tied to outliers in the MoE layers".
>
> **What it means:**
>
> V4 is bigger: 1.6T parameters for V4-Pro. It also trains with a new optimizer and new attention. Spikes came back, and DeepSeek fixed them with two tricks, described in the V4 report. One computes the routing from slightly older weights only when a spike starts; the other clamps SwiGLU values. The lesson for V3: its stability was real, but not automatic. The next, larger model did not get it for free.

## How V3.1, V3.2 and V4 were trained differently

DeepSeek did not train every later model from scratch. The table collects what each source states; where a cell is empty, the source does not say.

| Model | Starting point | New training tokens | Context | Precision | Hardware and cost |
|---|---|---|---|---|---|
| V3 (Dec 2024) | Random weights | 14.8T at 4K, plus 2 × 62.9B for long context | 128K | FP8, 1 × 128 and 128 × 128 scales | 2,048 H800; 2.788M GPU hours |
| V3.1 (Aug 2025) | The V3 base checkpoint | 630B at 32K and 209B at 128K | 128K | FP8 with UE8M0 scales | Not stated |
| V3.2 (Dec 2025) | The base checkpoint of V3.1-Terminus | 2.1B indexer warm-up, then 943.7B with sparse attention | 128K | Not restated | Not stated |
| V4-Flash / V4-Pro (Apr 2026) | Random weights | 32T / 33T | 4K growing to 1M during pre-training | FP8 framework; experts prepared for FP4 in post-training | Not stated |
| V4.1-Flash (Sep 2026) | Random weights | 45T multimodal tokens | 64K, then 1M | Released file: FP4 experts, FP8 for most other weights, BF16 or FP32 for the rest | NVIDIA and Ascend 950DT; counts and cost not stated |

Sources: V3.1 model card; V3.2 report (arXiv 2512.02556, page 4); V4 report (arXiv 2606.19348, pages 5 and 25); V4.1-Flash report (arXiv 2609.19969, page 22) and the [API change log](https://api-docs.deepseek.com/updates/) of 14 December 2026.

Three changes stand out. First, V3.1 and V3.2 continue training V3's weights; they are not new pre-training runs. V3.1 also changed the form of the FP8 scales to UE8M0, in which every scale is a power of two. Its model card says this is for "compatibility with microscaling data formats". V3.2 added sparse attention ([the page on sparse attention](deepseek-5-sparse-attention-and-v3-2.md)) in about 946B more tokens.

Second, V4 is a new run, and the recipe changed a lot. It trains on twice the data and uses the Muon optimizer for most weights instead of AdamW alone. It grows the sequence length to 1M tokens during pre-training. Its routed experts are served in FP4, a 4-bit format. They learn it in post-training: the FP32 master weight is rounded to FP4, turned back into FP8, and used in an FP8 product. So the gradient steps of the experts still use FP8 arithmetic, and it can "fully reuse the existing FP8 training framework" (V4 report, pages 33 and 34). V4's sparse-attention indexer is the exception: its scores are computed in FP4. V4.1-Flash keeps a fixed batch of 100.6 million tokens and reports training "with no instability".

Third, the reports of V3.2, V4 and V4.1 and the card of V3.1 give no GPU hours. Only R1 has a second public table: 147K GPU hours on top of the V3 base, or $294K (R1 paper, page 37). Any cost you read for V4 is somebody's estimate.

We checked this again on 1 January 2027. The two newest releases, V4.1-Flash-1017 and V4.1-Flash-1214 (14 December 2026), come with release notes and no new report. The change log says that V4.1-Flash "was jointly trained on NVIDIA and Ascend 950DT GPUs". It gives no training tokens, no number of chips and no cost. [The page on the late-2026 models](deepseek-late-2026-releases.md) explains what training the same network again can change. The training libraries are still maintained: the DeepGEMM news of 26 November 2026 lists faster fused kernels for expert layers and stochastic rounding for FP8 products.

**That is the whole of V3's training.** A bill of GPU hours, a plan that fits a weak link, a schedule that hides the network, and one-byte numbers with a scale for each small group.

> [!TAKEAWAYS]
> - The H800 keeps only about 14 significant bits when it adds FP8 products. V3 scales each subtotal back and moves the subtotal to **FP32 every 128** products.
> - An AdamW step is about as large as the learning rate. Late in the run that is smaller than half a BF16 gap for weights near 0.006 and above, so the **master weights stay in FP32**.
> - The embedding, the output head, the gate, the norms and attention stay in BF16 or FP32. On two smaller models, the FP8 loss stayed within **0.25%** of BF16.
> - The report claims **no irrecoverable loss spikes and no rollbacks**. V4's report, by contrast, describes spikes and rollbacks.
> - V3.1 and V3.2 continued V3's weights. V4 is a new run with FP4 experts. DeepSeek has published no GPU hours for V3.1, V3.2, V4 or V4.1.

**Next.** The run on these pages made **V3-Base**. Two families grew from it. V3, the chat model, is the base plus 5K GPU hours of post-training. It learned from 1.5M example conversations in two passes, this time with a mask between packed examples. Then came reinforcement learning with GRPO (report, Section 5). R1, which made DeepSeek famous a month later, started from the same base and used reinforcement learning. [The page on R1](deepseek-4-r1-and-reasoning-by-rl.md) explains GRPO, R1-Zero, the four-stage R1 pipeline and the $294K figure. The equations of the whole series, from zero, are on [the maths page](deepseek-10-the-maths-from-zero.md).

## References

- DeepSeek-AI (2024). DeepSeek-V3 Technical Report. [arXiv 2412.19437](https://arxiv.org/abs/2412.19437)
- DeepSeek-AI (2025). DeepSeek-V3.2. [arXiv 2512.02556](https://arxiv.org/abs/2512.02556)
- DeepSeek-AI (2026). DeepSeek-V4. [arXiv 2606.19348](https://arxiv.org/abs/2606.19348)
- DeepSeek-AI (2026). DeepSeek-V4.1-Flash. [arXiv 2609.19969](https://arxiv.org/abs/2609.19969)
- DeepSeek-V3.1 model card: [huggingface.co/deepseek-ai/DeepSeek-V3.1](https://huggingface.co/deepseek-ai/DeepSeek-V3.1)
- Loshchilov and Hutter (2017). Decoupled Weight Decay Regularization (AdamW). [arXiv 1711.05101](https://arxiv.org/abs/1711.05101)
- Zhao et al. (2025). Insights into DeepSeek-V3 (ISCA 2025). [arXiv 2505.09343](https://arxiv.org/abs/2505.09343)
- Code: [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [DualPipe](https://github.com/deepseek-ai/DualPipe), [DeepEP](https://github.com/deepseek-ai/DeepEP), [3FS](https://github.com/deepseek-ai/3FS)
- DeepSeek API news, 14 December 2026: [DeepSeek-V4.1-Flash-1214 Release](https://api-docs.deepseek.com/news/news261214)
- Our scripts: `code/deepseek/part3_fp8.py`, `part3_numbers.py`, `figs_part3.py`, `shots_part3.py`, `sketches_p3.mjs`
