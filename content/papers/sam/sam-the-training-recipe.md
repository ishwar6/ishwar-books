---
title: "The Training Recipe: Why Eleven Rounds Are Cheap"
description: "One pass of the encoder costs as much as 1,650 clicks. That fact decides how SAM trains. We count the work, play the eleven rounds on a real mask and read the recipe line by line."
part: 3.5
covers: "§3 (Efficiency), Appendix A (Training algorithm, Training recipe)"
date: 2026-10-17
tags: [sam, segmentation, vision-transformer, attention, computer-vision]
---

SAM reads a photo once, with a very large network, the image encoder. Then it answers each click with a very small one. The first step is like a long ride to a museum, and each click is a short look at one painting. After such a ride, you stay and look at many. **How cheap is a click really, and how did the authors use that when they trained the model?** We count every operation, time it, and then read the recipe.

## Efficiency {§3}

> [!PAPER] · §3 · page 5
> [![The Efficiency paragraph of Section 3: the prompt encoder and the mask decoder run in a web browser, on CPU, in about 50 ms](/img/papers/sam/p3-efficiency.png)](/img/papers/sam/p3-efficiency.png)
>
> **What it says:** "The overall model design is largely motivated by efficiency. Given a precomputed image embedding, the prompt encoder and mask decoder run in a web browser, on CPU, in ∼50ms."
>
> **What it means:**
>
> Now we can see where each design choice saves time. The prompt encoder is a few sines and cosines plus a sum. The decoder works at width 256 and halves the width where it touches the image. It uses only 7 tokens for the first click, and a few more later. It runs only two layers. The neck shrinks the encoder's output to 256 channels, so that all of this stays cheap.
>
> "In a web browser, on CPU" means that the click-to-mask step needs no graphics card at all. The released browser example loads an image embedding that was made before, and it runs only the small parts.

We counted the operations of each part and timed them on our laptop:

```text
image encoder ViT-H: 5.96 TFLOPs per picture
prompt encoder + mask decoder: 3.62 GFLOPs per prompt = 0.06% of the encoder
MPS  image encoder  2999.4 ms  (patch embed 7.0, windowed block 81.9, global block 217.5, neck 2.7)   prompt encoder 0.40 ms   mask decoder 6.02 ms   both 6.49 ms
CPU  image encoder  6779.2 ms  (patch embed 19.2, windowed block 245.7, global block 358.0, neck 8.7)   prompt encoder 0.05 ms   mask decoder 14.44 ms   both 15.82 ms
```

<figure class="fig"><svg viewBox="0 0 780 288" role="img" aria-label="The image encoder of ViT-H needs about 5.5 trillion operations for one picture; the prompt encoder and the mask decoder need about 3.6 billion for one click, less than 0.1 percent. On the laptop GPU, almost all the time goes to the 32 transformer blocks."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Work for one picture and one click, SAM ViT-H</text><line class="grid" x1="250.0" y1="40.0" x2="250.0" y2="116.0"/><text class="t-muted" x="250.0" y="130.0" text-anchor="middle">1</text><line class="grid" x1="345.0" y1="40.0" x2="345.0" y2="116.0"/><text class="t-muted" x="345.0" y="130.0" text-anchor="middle">10</text><line class="grid" x1="440.0" y1="40.0" x2="440.0" y2="116.0"/><text class="t-muted" x="440.0" y="130.0" text-anchor="middle">100</text><line class="grid" x1="535.0" y1="40.0" x2="535.0" y2="116.0"/><text class="t-muted" x="535.0" y="130.0" text-anchor="middle">1,000</text><line class="grid" x1="630.0" y1="40.0" x2="630.0" y2="116.0"/><text class="t-muted" x="630.0" y="130.0" text-anchor="middle">10,000</text><text class="t-tick" x="240.0" y="62.0" text-anchor="end">image encoder</text><g class="mark"><title>image encoder: 5.96 TFLOPs</title><rect class="s2" x="250" y="48" width="358.7" height="20" rx="3"/></g><text class="t-val" x="614.7" y="63.0" text-anchor="start">5.96 TFLOPs</text><text class="t-tick" x="240.0" y="96.0" text-anchor="end">prompt encoder + decoder</text><g class="mark"><title>prompt encoder + decoder: 3.62 GFLOPs</title><rect class="s3" x="250" y="82" width="53.1" height="20" rx="3"/></g><text class="t-val" x="309.1" y="97.0" text-anchor="start">3.62 GFLOPs</text><text class="t-muted" x="440.0" y="146.0" text-anchor="middle">billions of floating-point operations (GFLOPs, log scale)</text><text class="t-title" x="20.0" y="186.0" text-anchor="start">Time on our laptop GPU (ms)</text><g class="mark"><title>28 windowed blocks: 2,292.9 ms</title><rect class="s2" x="20.0" y="200" width="533.8" height="26"/></g><g class="mark"><title>4 global blocks: 869.8 ms</title><rect class="s3" x="553.8" y="200" width="202.5" height="26"/></g><g class="mark"><title>patch embed + neck: 9.7 ms</title><rect class="s4" x="756.2" y="200" width="2.3" height="26"/></g><g class="mark"><title>prompt encoder + decoder: 6.5 ms</title><rect class="s1" x="758.5" y="200" width="1.5" height="26"/></g><rect class="s2" x="20" y="241" width="10" height="10" rx="2"/><text class="t-tick" x="36.0" y="250.0" text-anchor="start">28 windowed blocks: 2,293 ms</text><rect class="s3" x="400" y="241" width="10" height="10" rx="2"/><text class="t-tick" x="416.0" y="250.0" text-anchor="start">4 global blocks: 870 ms</text><rect class="s4" x="20" y="263" width="10" height="10" rx="2"/><text class="t-tick" x="36.0" y="272.0" text-anchor="start">patch embed + neck: 9.7 ms</text><rect class="s1" x="400" y="263" width="10" height="10" rx="2"/><text class="t-tick" x="416.0" y="272.0" text-anchor="start">prompt encoder + decoder: 6.5 ms</text></svg><figcaption>Top: the work for one picture and one click. The image encoder needs 5.96 trillion operations; the prompt encoder and the mask decoder need 3.62 billion, 0.06% of the encoder. Bottom: on the laptop GPU, almost all the time goes to the 32 blocks of the encoder.</figcaption></figure>

The encoder does about 1,650 times more work than the decoder. Appendix A says that the decoder "requires less than 1% of the image encoder's compute"; our count gives 0.06%, so "less than 1%" is modest. On the CPU, the prompt encoder and the decoder together take 16 ms, well under the paper's 50 ms in a browser.

Look inside the encoder's time. A windowed block takes 82 ms on the GPU, and a global block takes 218 ms. The four global blocks are one eighth of the blocks, but they take more than a quarter of the encoder's time. With 32 global blocks, the encoder would be more than twice as slow on this computer.

## Training: a game of clicks {§A}

For each correct mask, a program plays the user. It opens with a random point of the mask or a shaken box. Each later point comes from the error region, the pixels that the last mask missed or added. The last mask goes back in as raw scores. [The training game](sam-the-training-game.md) explains each rule with its formula. Here we ask why the authors could afford so many rounds.

> [!PAPER] · §A · page 17
> [![Appendix A: 11 iterations in total, possible because the decoder needs less than 1% of the encoder compute](/img/papers/sam/p3-a-train-3.png)](/img/papers/sam/p3-a-train-3.png)
>
> **What it says:** there are "11 total iterations": one first prompt, 8 sampled points, and two rounds with no new point, "so it can learn to refine its own mask predictions". This is possible "because our lightweight mask decoder requires less than 1% of the image encoder's compute".
>
> **What it means:**
>
> The two empty rounds are a clever exercise. SAM gets its last mask and all the earlier clicks, but no new one. It can learn to clean up its own work: to close small holes and to smooth a ragged edge.
>
> The last sentence is the economic reason for the whole game. The encoder runs once for each picture, and the 11 rounds reuse its embedding. Each round costs only a decoder pass.
>
> Earlier interactive methods ran their whole network for each round, so each round was expensive, and they used only a few.

We played the same game with the released model. The target is the left cat, and the first click is random this time.

```text
target: the left cat (50,517 pixels). Rounds without a new point: [8, 11]
  round  1: first point (233, 105), foreground                                             points 1  IoU 0.953  predicted 1.005
  round  2: point (188, 298) from the error region (2,391 px), foreground (missed pixel)   points 2  IoU 0.995  predicted 1.015
  round  3: point (77, 164) from the error region (253 px), background (extra pixel)       points 3  IoU 0.995  predicted 1.002
  ...
  round  8: no new point: only the previous mask                                           points 7  IoU 0.996  predicted 1.001
  ...
  round 11: no new point: only the previous mask                                           points 9  IoU 0.996  predicted 1.002
noisy box for training: sides 312 x 419 px -> noise std 20.0, 20.0 px (10% of the side, at most 20); box [5, 53, 317, 472] -> [1, 13, 312, 455]; IoU with the target 0.995
```

<figure><img src="/img/papers/sam/p3-rounds.png" alt="Three copies of the photo with the left cat masked in blue. Round 1 has one green point on the cat's head, IoU 0.953. Round 2 adds a green point on the tail, IoU 0.995. Round 11 shows nine points, green and red, IoU 0.996" loading="lazy" /><figcaption>Rounds 1, 2 and 11 of the training game. Green points are foreground points (missed pixels), red points are background points (extra pixels). One correction point lifts the IoU from 0.953 to 0.995.</figcaption></figure>

The first random click gives an IoU of 0.953. The first mask missed the tail: the error region has 2,391 pixels, and the second point lands on the tail. After it, the IoU is 0.995 and the error region shrinks to about 250 pixels at the edge. The later rounds change little.

Our target is SAM's own mask, so the released model starts close to it. This run shows the steps of the game. It cannot show how large the errors were in the real training.

Look also at the column "predicted". The IoU head says 1.005 and 1.015. A true IoU can never be above 1. The IoU head is a plain MLP with no limit at the end, so it can overshoot a little when it is very sure.

## The recipe, line by line {§A}

The appendix ends with the recipe. One **step** of the training takes 256 pictures, measures the error and changes the weights a little. The **learning rate** says how large that change is.

> [!PAPER] · §A · pages 17 and 18
> [![Appendix A, the training recipe: AdamW, warm-up, learning rate 8e-4, 90k iterations, batch 256, weight decay, drop path, layer-wise decay, 256 GPUs](/img/papers/sam/p3-a-recipe.png)](/img/papers/sam/p3-a-recipe.png)
>
> [![Appendix A, page 18: up to 64 masks per GPU, and masks that cover more than 90% of the image are removed](/img/papers/sam/p3-a-recipe-2.png)](/img/papers/sam/p3-a-recipe-2.png)
>
> **What it says:** "AdamW", "a linear learning rate warmup" for "250 iterations", a learning rate of "8e−4", "90k iterations (∼2 SA-1B epochs)", decreases by 10 at 60k and at 86,666 iterations, "The batch size is 256 images", "weight decay (wd) to 0.1", "drop path" with "a rate of 0.4", "a layer-wise learning rate decay" of "0.8", "No data augmentation is applied", "256 GPUs", and "up to 64 randomly sampled masks per GPU". Masks that "cover more than 90% of the image" are removed.
>
> **What it means:**
>
> AdamW is the standard rule that turns gradients into weight updates. An **epoch** is one full pass over the dataset, and a **batch** is the set of pictures of one update.
>
> 90,000 iterations of 256 pictures is 23 million pictures, about two passes over SA-1B. That is a short training for a model of this size, because each picture carries about 100 masks. With up to 64 masks per picture and 11 rounds each, the decoder runs up to 704 times for each encoder pass. The game of clicks is cheap only because of the split into a heavy encoder and a light decoder.
>
> "No data augmentation" is a confident choice. Most vision models flip, crop and recolour their training pictures to see more variety. SA-1B is so large and so varied that SAM does not need it. The masks that cover almost the whole picture are removed, because "the whole picture" is rarely the object that a user wants.

Our script did the arithmetic and drew the schedule:

```text
90,000 iterations x 256 images = 23,040,000 pictures seen = 2.09 passes over 11M pictures
masks: up to 64 per GPU, 1 picture per GPU (256 pictures on 256 GPUs) -> up to 704 decoder runs per picture per iteration (64 masks x 11 rounds)
```

<figure class="fig"><svg viewBox="0 0 780 290" role="img" aria-label="The learning rate of SAM training: a warm-up to 0.0008 over 250 iterations, then 0.0008 until iteration 60,000, 0.00008 until 86,666, and 0.000008 until the end at 90,000."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="20.0" text-anchor="start">Learning rate during training (log scale)</text><line class="grid" x1="80.0" y1="173.4" x2="720.0" y2="173.4"/><text class="t-tick" x="72.0" y="177.4" text-anchor="end">1e-5</text><line class="grid" x1="80.0" y1="112.8" x2="720.0" y2="112.8"/><text class="t-tick" x="72.0" y="116.8" text-anchor="end">1e-4</text><line class="grid" x1="80.0" y1="52.2" x2="720.0" y2="52.2"/><text class="t-tick" x="72.0" y="56.2" text-anchor="end">1e-3</text><text class="t-tick" x="80.0" y="254.0" text-anchor="middle">0k</text><text class="t-tick" x="293.3" y="254.0" text-anchor="middle">30k</text><text class="t-tick" x="506.7" y="254.0" text-anchor="middle">60k</text><text class="t-tick" x="720.0" y="254.0" text-anchor="middle">90k</text><line class="axis" x1="80" y1="234" x2="720" y2="234"/><polyline class="l2" points="80.0,203.4 80.1,140.3 80.1,123.3 80.2,113.0 80.3,105.7 80.4,99.9 80.4,95.2 80.5,91.2 80.6,87.8 80.6,84.7 80.7,82.0 80.8,79.5 80.9,77.2 80.9,75.1 81.0,73.2 81.1,71.4 81.1,69.7 81.2,68.1 81.3,66.6 81.4,65.2 81.4,63.9 81.5,62.6 81.6,61.4 81.6,60.2 81.7,59.1 81.8,58.1 81.8,58.1 81.9,58.1 82.0,58.1 82.1,58.1 82.1,58.1 84.3,58.1 86.4,58.1 88.5,58.1 90.7,58.1 92.8,58.1 94.9,58.1 97.1,58.1 99.2,58.1 101.3,58.1 103.5,58.1 105.6,58.1 107.7,58.1 109.9,58.1 112.0,58.1 114.1,58.1 116.3,58.1 118.4,58.1 120.5,58.1 122.7,58.1 124.8,58.1 126.9,58.1 129.1,58.1 131.2,58.1 133.3,58.1 135.5,58.1 137.6,58.1 139.7,58.1 141.9,58.1 144.0,58.1 146.1,58.1 148.3,58.1 150.4,58.1 152.5,58.1 154.7,58.1 156.8,58.1 158.9,58.1 161.1,58.1 163.2,58.1 165.3,58.1 167.5,58.1 169.6,58.1 171.7,58.1 173.9,58.1 176.0,58.1 178.1,58.1 180.3,58.1 182.4,58.1 184.5,58.1 186.7,58.1 188.8,58.1 190.9,58.1 193.1,58.1 195.2,58.1 197.3,58.1 199.5,58.1 201.6,58.1 203.7,58.1 205.9,58.1 208.0,58.1 210.1,58.1 212.3,58.1 214.4,58.1 216.5,58.1 218.7,58.1 220.8,58.1 222.9,58.1 225.1,58.1 227.2,58.1 229.3,58.1 231.5,58.1 233.6,58.1 235.7,58.1 237.9,58.1 240.0,58.1 242.1,58.1 244.3,58.1 246.4,58.1 248.5,58.1 250.7,58.1 252.8,58.1 254.9,58.1 257.1,58.1 259.2,58.1 261.3,58.1 263.5,58.1 265.6,58.1 267.7,58.1 269.9,58.1 272.0,58.1 274.1,58.1 276.3,58.1 278.4,58.1 280.5,58.1 282.7,58.1 284.8,58.1 286.9,58.1 289.1,58.1 291.2,58.1 293.3,58.1 295.5,58.1 297.6,58.1 299.7,58.1 301.9,58.1 304.0,58.1 306.1,58.1 308.3,58.1 310.4,58.1 312.5,58.1 314.7,58.1 316.8,58.1 318.9,58.1 321.1,58.1 323.2,58.1 325.3,58.1 327.5,58.1 329.6,58.1 331.7,58.1 333.9,58.1 336.0,58.1 338.1,58.1 340.3,58.1 342.4,58.1 344.5,58.1 346.7,58.1 348.8,58.1 350.9,58.1 353.1,58.1 355.2,58.1 357.3,58.1 359.5,58.1 361.6,58.1 363.7,58.1 365.9,58.1 368.0,58.1 370.1,58.1 372.3,58.1 374.4,58.1 376.5,58.1 378.7,58.1 380.8,58.1 382.9,58.1 385.1,58.1 387.2,58.1 389.3,58.1 391.5,58.1 393.6,58.1 395.7,58.1 397.9,58.1 400.0,58.1 402.1,58.1 404.3,58.1 406.4,58.1 408.5,58.1 410.7,58.1 412.8,58.1 414.9,58.1 417.1,58.1 419.2,58.1 421.3,58.1 423.5,58.1 425.6,58.1 427.7,58.1 429.9,58.1 432.0,58.1 434.1,58.1 436.3,58.1 438.4,58.1 440.5,58.1 442.7,58.1 444.8,58.1 446.9,58.1 449.1,58.1 451.2,58.1 453.3,58.1 455.5,58.1 457.6,58.1 459.7,58.1 461.9,58.1 464.0,58.1 466.1,58.1 468.3,58.1 470.4,58.1 472.5,58.1 474.7,58.1 476.8,58.1 478.9,58.1 481.1,58.1 483.2,58.1 485.3,58.1 487.5,58.1 489.6,58.1 491.7,58.1 493.9,58.1 496.0,58.1 498.1,58.1 500.3,58.1 502.4,58.1 504.5,58.1 506.7,118.7 508.8,118.7 510.9,118.7 513.1,118.7 515.2,118.7 517.3,118.7 519.5,118.7 521.6,118.7 523.7,118.7 525.9,118.7 528.0,118.7 530.1,118.7 532.3,118.7 534.4,118.7 536.5,118.7 538.7,118.7 540.8,118.7 542.9,118.7 545.1,118.7 547.2,118.7 549.3,118.7 551.5,118.7 553.6,118.7 555.7,118.7 557.9,118.7 560.0,118.7 562.1,118.7 564.3,118.7 566.4,118.7 568.5,118.7 570.7,118.7 572.8,118.7 574.9,118.7 577.1,118.7 579.2,118.7 581.3,118.7 583.5,118.7 585.6,118.7 587.7,118.7 589.9,118.7 592.0,118.7 594.1,118.7 596.3,118.7 598.4,118.7 600.5,118.7 602.7,118.7 604.8,118.7 606.9,118.7 609.1,118.7 611.2,118.7 613.3,118.7 615.5,118.7 617.6,118.7 619.7,118.7 621.9,118.7 624.0,118.7 626.1,118.7 628.3,118.7 630.4,118.7 632.5,118.7 634.7,118.7 636.8,118.7 638.9,118.7 641.1,118.7 643.2,118.7 645.3,118.7 647.5,118.7 649.6,118.7 651.7,118.7 653.9,118.7 656.0,118.7 658.1,118.7 660.3,118.7 662.4,118.7 664.5,118.7 666.7,118.7 668.8,118.7 670.9,118.7 673.1,118.7 675.2,118.7 677.3,118.7 679.5,118.7 681.6,118.7 683.7,118.7 685.9,118.7 688.0,118.7 690.1,118.7 692.3,118.7 694.4,118.7 696.5,179.3 698.7,179.3 700.8,179.3 702.9,179.3 705.1,179.3 707.2,179.3 709.3,179.3 711.5,179.3 713.6,179.3 715.7,179.3 717.9,179.3 720.0,179.3"/><text class="t-note" x="293.3" y="50.1" text-anchor="middle">8e-4 after 250 warm-up steps</text><text class="t-note" x="599.1" y="110.7" text-anchor="middle">÷10 at 60k</text><text class="t-note" x="707.9" y="171.3" text-anchor="end">÷10 at 86,666</text><text class="t-tick" x="400.0" y="276.0" text-anchor="middle">training iteration (256 pictures each)</text></svg><figcaption>The learning rate of SAM training. It rises to 0.0008 in the first 250 iterations, stays there until iteration 60,000, drops to 0.00008, and drops again to 0.000008 at iteration 86,666, until the end at 90,000.</figcaption></figure>

The layer-wise decay gives each block of the encoder its own learning rate. The paper gives only the factor 0.8. With the usual rule of the MAE code, each block gets 0.8 times the rate of the block above it:

```text
  mask decoder and neck  8e-4 x 0.8^0  = 8.00e-04
  block 32 (last)        8e-4 x 0.8^1  = 6.40e-04
  block 16               8e-4 x 0.8^17 = 1.80e-05
  block 1 (first)        8e-4 x 0.8^32 = 6.34e-07
  patch embedding        8e-4 x 0.8^33 = 5.07e-07
```

The learning rate of the first block is about 1,260 times smaller than that of the decoder. MAE already taught the early blocks, and small steps help to keep that knowledge. The late blocks and the new decoder can change more.

> [!DEFINITION] Learning rate and warm-up
> The **learning rate** sets the size of each change to the weights. Too large, and training jumps around; too small, and it crawls. **Warm-up** starts with a tiny rate and raises it step by step, here over 250 iterations. The first updates of a new decoder are unreliable. A **step-wise decay** cuts the rate at fixed points, for fine adjustments at the end.

> [!DEFINITION] Weight decay and drop path
> Two ways to stop a model from memorising its training data. **Weight decay** pulls every weight a little toward 0 at each step. **Drop path** skips whole blocks of the encoder at random during training, here with a rate of 0.4. So no block can rely too much on one other block.

> [!TAKEAWAYS] Key takeaways
> - **Two budgets.** The encoder needs 5.96 TFLOPs for each picture. A click needs 3.62 GFLOPs, which is 0.06% of that.
> - **So eleven rounds are almost free.** Each round reuses the same image embedding and runs only the light decoder.
> - **One point repairs a lot.** In our game, the second point lifted the IoU from 0.953 to 0.995.
> - **The recipe:** AdamW, 90,000 steps of 256 pictures (about two passes over SA-1B), and no data augmentation.
> - **Old knowledge gets small steps.** With a layer-wise decay of 0.8, the learning rate of the first block is about 1,260 times smaller than that of the decoder.

## Check yourself

<details>
<summary>The batch is 256 pictures. How many steps is one pass over 11 million pictures?</summary>

$$11{,}000{,}000 / 256 \approx 42{,}969$$ steps. So 90,000 steps are about 2.09 passes.

</details>

<details>
<summary>A picture has 64 sampled masks and 11 rounds. How much decoder work is that, compared with one encoder pass?</summary>

$$704 \times 3.62$$ GFLOPs is about 2.5 TFLOPs, and the encoder needs 5.96. Even 704 decoder runs cost less than half of one encoder pass.

</details>

<details>
<summary>The IoU head predicted 1.015. Why is that possible?</summary>

It is a plain MLP with no limit at its end. When it is very sure, it can go a little above 1, although a true IoU cannot.

</details>

## Try it yourself

Compute the learning rate of block 24 with the layer-wise rule. Block 32 gets $$8 \times 10^{-4} \times 0.8^1$$, and each block further down gets one more factor of 0.8. (Block 24 gets $$0.8^9$$, so about $$1.07 \times 10^{-4}$$.) Which blocks have a rate below one tenth of the decoder's? (Blocks 1 to 22.)

**Next:** [The data engine](part-4-data-engine-and-sa-1b.md) shows where the masks for all this training came from.

<details>
<summary>Run it yourself</summary>

The script [`code/papers/sam/sam_part3.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/sam/sam_part3.py) reads the configuration and counts the weights of the three models. It follows the shapes through ViT-H and computes the positional code of the click by hand. It runs the mask decoder again by hand, counts the FLOPs and times each part. It also computes the losses and plays the 11-round training game. Every number of this part is in `results/part3.json`.

```bash
pip install torch transformers datasets pillow
python sam_part3.py        # uses facebook/sam-vit-base, -large and -huge (about 3.8 GB in total)
```

<figure><img src="/img/papers/sam/part3-run.png" alt="Terminal output of sam_part3.py: the configuration and weights of the three image encoders, the shapes through ViT-H, the windowed attention numbers, and the positional encoding of the click worked by hand" loading="lazy" /><figcaption>The first part of the output of sam_part3.py, as it ran for this article.</figcaption></figure>

</details>

## The paper and the code

[Segment Anything](https://arxiv.org/abs/2304.02643) (ICCV 2023) · [code and weights](https://github.com/facebookresearch/segment-anything) · [our scripts for this part](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/sam)

