---
title: "The Price of One Step at a Time"
label: "Background 4"
order: 4
description: "Six days on 96 GPUs: what it cost to read a sentence word by word, a small timing of our own, and the list of ideas that the Transformer keeps or drops."
covers: "Wu et al. 2016, §8.3; Gehring et al. 2017, Abstract"
date: 2026-10-18
tags: [transformer, rnn, lstm, seq2seq, attention, history]
---

Give a hundred cooks a hundred potatoes to peel, and the job takes a minute. Give them one recipe where each step needs the step before, and ninety-nine of them stand and wait.

In 2016, the best translation systems were such a recipe. They were stacks of LSTMs, networks that read a sentence one word after the other, with [attention](tr-the-first-attention.md) on top. This page asks what that waiting cost, and which of the older ideas the Transformer could keep.

## The price of one step at a time

By 2016, the best translation systems were large stacks of LSTMs with attention. They were good, but they were slow to train. The reason is the chain in $$h_t = f(x_t, h_{t-1})$$. Here $$h_t$$ is the note that the network keeps after word $$t$$, and $$x_t$$ is the word itself. So step $$t$$ must wait for step $$t-1$$.

> [!PAPER] Wu et al. (2016), GNMT · §8.3
> [![A line from the GNMT paper: it takes around 6 days to train a basic model using 96 NVIDIA K80 GPUs](/img/papers/transformer/pb-gnmt-time.png)](/img/papers/transformer/pb-gnmt-time.png)
>
> **What it says:** "On WMT En→Fr, it takes around 6 days to train a basic model using 96 NVIDIA K80 GPUs."
>
> **What it means:**
>
> GNMT was Google's production translation system in 2016. It had 8 LSTM layers in the encoder and 8 in the decoder, with attention between them. To train it on English to French took almost a week on 96 GPUs, the chips of graphics cards.
>
> A graphics card has thousands of small calculators that work at the same time. It is fast when it can give many independent calculations to them. An RNN gives it one step, waits, then gives it the next step. The batch of sentences runs in parallel, but the words inside each sentence do not. The GNMT paper describes many tricks to win back some parallel work, such as putting each layer on its own card.

The sentence does not say how much computing that is. Multiply it out: $$96 \times 6 = 576$$ GPU-days. That is about a year and seven months of work for one GPU, if the work could be split perfectly.

We measured the same effect on a laptop CPU. One LSTM layer and one self-attention layer, both with $$d = 512$$, read a batch of 32 sequences of $$n$$ tokens. The LSTM must take $$n$$ steps in a row. Self-attention compares all the tokens in one step.

<figure><img src="/img/papers/transformer/partb-run.png" alt="Terminal output of tx_partb.py: one RNN step by hand, the size of the gradient over 1 to 50 steps for a tanh RNN and two LSTMs, the attention example by hand, and the time of an LSTM and a self-attention layer for 16, 64 and 256 tokens" loading="lazy" /><figcaption>The full output of tx_partb.py, as it ran for this article.</figcaption></figure>

For 256 tokens, the LSTM step loop took 121.6 ms, the built-in `nn.LSTM` took 99.1 ms, and the self-attention layer took 33.0 ms. Both times grow with $$n$$. But the LSTM grows because it needs more steps in a row, and more calculators cannot shorten a chain. Self-attention grows because it does more work in each step, and more hardware does help. We also ran [a test on a laptop GPU](tr-one-word-at-a-time.md#real-layers-on-a-laptop-gpu). It uses another recurrent layer and another way to take the time, so the two tests cannot be compared directly.

What this run cannot show: these are untrained layers, with no decoder and no training step, on a CPU. It measures one forward pass only. It does not reproduce any number from the papers. Two other pages do the full count behind Table 1 of the Transformer paper: [the work](part-4-why-self-attention.md), and [the waiting steps and paths](tr-waiting-steps-and-paths.md).

> [!PAPER] Gehring et al. (2017), ConvS2S · Abstract
> [![The abstract of the ConvS2S paper: an architecture based entirely on convolutions, where computations over all elements can be fully parallelized](/img/papers/transformer/pb-conv-abstract.png)](/img/papers/transformer/pb-conv-abstract.png)
>
> **What it says:** "Compared to recurrent models, computations over all elements can be fully parallelized during training", and "the number of non-linearities is fixed and independent of the input length".
>
> **What it means:**
>
> In May 2017, one month before the Transformer, a team at Facebook removed the recurrence. Their model uses **convolutions**: each layer looks at a small window of neighbour tokens, for example 3 words. All windows of a layer can be computed at the same time, so training is fast. They kept attention between the encoder and the decoder, now with a dot-product score and in every layer of the decoder.
>
> The second phrase is about the vanishing gradient. In an RNN, the path from the first word to the last word passes through $$n$$ steps, so it gets longer with the sentence. In ConvS2S, the path has a fixed number of layers. But there is a cost: a window of 3 words means that two words far apart need many layers to meet. The Transformer's answer is to let every word look at every other word in one layer.

## What the Transformer keeps, and what it drops

Now you can read the Transformer paper as an answer. It keeps the **encoder and decoder** of sequence to sequence, and the **next-word loss** of the decoder. It keeps **attention** from the 2015 paper, with a dot-product score, which Luong's paper also tested. And it keeps the goal of ConvS2S: **all positions at once** in training.

It drops the recurrence completely. (When it writes, its decoder still gives one word at a time.) No equation inside its layers needs the state of the word before. Inside one sentence, words find each other with attention too. Each word of the input attends to the other words of the input, and this is **self-attention**. [Earlier models had used it too](tr-the-models-that-came-closest.md). New is that it takes the place of the recurrence.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="What the Transformer keeps from older models, what it drops, and what takes its place."><path class="sk-f3" d="M26 14L280 14Q292 14 292 26L292 264Q292 276 280 276L26 276Q14 276 14 264L14 26Q14 14 26 14Z"/><path class="sk-l3" d="M24.2 12.9 C78.4 15.7, 127.7 15.5, 278.6 12.9 M25.5 13.9 C113.9 16.4, 204.1 16.4, 279.9 13.3 M280 14 C287.1 12.6, 291.7 17.7, 292.5 27.7 M280.7 14.6 C290.4 13.5, 292.5 17.7, 292.7 28.2 M292 27.6 C293.4 101, 293.9 173, 291.7 265.7 M291.4 26.1 C289.5 90.3, 290.6 153.2, 292.3 264.7 M292 264 C290.6 271.7, 287.1 275.9, 278.7 278.2 M293.3 264.6 C290.9 270.7, 285.5 277, 277.7 273.7 M280.1 275.6 C188.1 278.3, 93.3 276.9, 27.8 277 M279.2 276.8 C218.8 275.2, 156.6 275.5, 26.8 275.8 M26 276 C19.6 277.8, 16 271.5, 12.3 262.6 M27.5 274.3 C18.5 278.1, 13 273.1, 16.3 265.2 M13.6 265.4 C15.6 183.5, 15.3 107.5, 14.4 27.1 M13.6 263.1 C12 175.3, 12.4 88.1, 14.3 26.5 M14 26 C14.7 19.7, 18.5 12.4, 27.3 12 M14.8 27.6 C15.5 17.3, 18.8 14.8, 27.6 15.7 M26 14 C26 14, 26 14, 26 14 M26 14 C26 14, 26 14, 26 14"/><path class="sk-fbad" d="M320 14L574 14Q586 14 586 26L586 264Q586 276 574 276L320 276Q308 276 308 264L308 26Q308 14 320 14Z"/><path class="sk-lbad" d="M320.8 15.5 C370.3 11.7, 423 12.5, 573.7 15 M319.8 13.2 C414.6 12.3, 508.1 13.6, 574.3 13.1 M574 14 C583.8 12.1, 586 16.7, 586.9 24.5 M573.8 14.4 C580.8 15.2, 584.8 18.7, 587.1 27.4 M586.2 24.4 C586.2 83.1, 587.3 139.8, 584.3 265.7 M586.2 26.2 C586.4 78.9, 585.8 130.4, 585.2 263.9 M586 264 C586.7 270, 580.6 278.1, 572.8 275.7 M587.1 262.5 C587.3 272.3, 581.7 276.1, 573.9 278 M572.9 276.3 C475.5 275.1, 375.9 276.6, 321.8 277.4 M574.5 276.8 C504.2 276.1, 432.6 275.7, 320 275.9 M320 276 C314.1 275.9, 310 269.9, 309.5 262.1 M318.3 274.4 C312.9 277.3, 307.9 272.9, 306.6 262.8 M306.8 262.7 C306.9 194.8, 307.6 123.6, 308.7 27.5 M308.2 263.6 C307.3 197, 306.7 130.8, 307.9 25.4 M308 26 C309.1 15.8, 313.6 13.1, 318.6 13.9 M309.2 26.9 C309.4 16.1, 311.1 12.4, 320 13.5 M320 14 C320 14, 320 14, 320 14 M320 14 C320 14, 320 14, 320 14"/><text class="sk-t sk-c3 sk-b" x="153" y="50" font-size="24" text-anchor="middle">keeps</text><text class="sk-t sk-cbad sk-b" x="447" y="50" font-size="24" text-anchor="middle">drops</text><path class="sk-l3 sk-thick" d="M31.8 98.4 C34.2 98.7, 34.4 101.5, 40 105.7 M32.1 98.2 C34.9 100.7, 38.3 104.4, 40 106.5"/><path class="sk-l3 sk-thick" d="M37.9 105.6 C40.9 104.4, 45.6 99.8, 51.9 90.1 M40.1 105.6 C41.8 101.3, 45.4 97.8, 53.1 88.6"/><text class="sk-t" x="66" y="94" font-size="20" text-anchor="start">an encoder</text><text class="sk-t" x="66" y="118" font-size="20" text-anchor="start">and a decoder</text><path class="sk-l3 sk-thick" d="M32.9 163.2 C33.9 166.1, 36.2 167.8, 39.1 172.2 M32.5 164.5 C34.2 166.4, 36 168.1, 39.3 172.2"/><path class="sk-l3 sk-thick" d="M39.8 173.7 C40.6 168.5, 44.7 166.3, 54.5 152.6 M38.6 172.2 C43.5 168.2, 46.9 162.7, 54 154"/><text class="sk-t" x="66" y="160" font-size="20" text-anchor="start">attention:</text><text class="sk-t" x="66" y="184" font-size="20" text-anchor="start">score, weigh, mix</text><path class="sk-l3 sk-thick" d="M31.5 230.3 C33.3 231, 35.4 234, 40.5 238.7 M31.7 229.7 C33.8 232.6, 35.5 234, 39.8 237.9"/><path class="sk-l3 sk-thick" d="M37.3 237.4 C44.2 232.5, 43.4 232.8, 52.8 219.4 M39.4 238.8 C42.9 233.2, 48.4 227.9, 55 219.5"/><text class="sk-t" x="66" y="226" font-size="20" text-anchor="start">all positions at</text><text class="sk-t" x="66" y="250" font-size="20" text-anchor="start">once in training</text><path class="sk-lbad sk-thick" d="M328.9 88.3 C330.2 95, 333.9 94.5, 344.1 108.1 M328.3 90 C333.9 95.3, 337.6 99.8, 343.2 105.2"/><path class="sk-lbad sk-thick" d="M343.7 91.6 C341.7 93.9, 338.7 94.6, 329.4 106.3 M344.7 89.2 C338.4 95.5, 333.4 101.9, 327.7 104.9"/><text class="sk-t" x="360" y="94" font-size="20" text-anchor="start">reading word</text><text class="sk-t" x="360" y="118" font-size="20" text-anchor="start">after word</text><path class="sk-lbad sk-thick" d="M326.4 156.4 C329.6 159.1, 332.7 161, 342.4 170.5 M329.1 156.5 C333.3 161.8, 339.1 167.9, 344.1 172.9"/><path class="sk-lbad sk-thick" d="M345.6 155.3 C341.1 158.2, 337.5 161.3, 327.7 173.2 M343.3 155.7 C339 161.9, 332.5 167.8, 328.6 172.6"/><text class="sk-t" x="360" y="160" font-size="20" text-anchor="start">the note that goes</text><text class="sk-t" x="360" y="184" font-size="20" text-anchor="start">from step to step</text><path class="sk-lbad sk-thick" d="M328.3 220.1 C333.4 223.1, 335.9 227.5, 345 237.4 M327.6 220.9 C331.6 224.7, 334.1 229.2, 345.1 238.3"/><path class="sk-lbad sk-thick" d="M343.1 223.4 C340.4 226.4, 336.4 227.5, 325.9 240 M344 222.3 C340.2 224.8, 337.6 229.1, 327.3 238.1"/><text class="sk-t" x="360" y="226" font-size="20" text-anchor="start">waiting for the</text><text class="sk-t" x="360" y="250" font-size="20" text-anchor="start">step before</text><path class="sk-f1" d="M26 296L574 296Q586 296 586 308L586 372Q586 384 574 384L26 384Q14 384 14 372L14 308Q14 296 26 296Z"/><path class="sk-l1 sk-hatch" d="M16.7 299.4 C16.7 299.4, 16.7 299.4, 16.7 299.4 M16.7 299.4 C16.7 299.4, 16.7 299.4, 16.7 299.4 M16.2 313.5 C21 310.6, 22.1 306.4, 28.6 299.4 M16.8 313.2 C22.1 308.9, 25.2 302.9, 27.9 300.2 M15.2 326.7 C24.3 317.5, 32.1 306.6, 42.9 296.9 M17 326.1 C22.4 319.1, 28.6 312, 41 298.8 M15.4 338.6 C29.6 325.3, 43 313.1, 52.9 298.3 M16.3 340.2 C26.5 329.6, 36.4 317.8, 52.9 297.9 M18 354.5 C29.9 339.2, 40.7 324.5, 67 299.8 M17.7 353.2 C31.3 338.3, 46.3 320.4, 64 299.2 M19.3 367.4 C38.5 340.2, 60.7 315.5, 75.2 296.8 M16.2 367.1 C40.6 340.8, 65 315.2, 77.5 298.6 M18.4 379.6 C40.9 351.4, 63.1 325.5, 86.3 299.5 M17.4 380.7 C40.3 354.4, 63.4 329.7, 88.2 299.2 M30.3 382.4 C42.6 364.1, 61.9 344.3, 100.7 301 M29 380.9 C53.8 352.9, 78.9 323.9, 99.4 299.7 M40.3 379.4 C59.6 358.3, 81.9 334.7, 112.9 300.5 M39.9 381.4 C60.6 359, 80.1 336.7, 113.1 298 M51.7 381.1 C75.6 359.5, 94.3 333.2, 123.9 298.4 M52.8 380.5 C70.9 360.8, 90.2 339.2, 124.7 299.6 M63.5 379.4 C89.9 349.6, 117.2 320.3, 138.5 298.2 M64.5 381.1 C91.1 349.8, 116.3 321.9, 136.7 299.7 M77 379.1 C102.3 354.5, 123.2 327.1, 148.6 299.9 M77.3 381.7 C103.2 349.7, 130.8 320.2, 148 299 M87.6 379.3 C112.4 357.1, 131 333.4, 161.1 297.3 M88.8 380.8 C109.7 355.2, 132.1 331.9, 159 299.3 M99.7 383.2 C118.1 361.1, 136 341.1, 170.4 299.9 M101.1 381.7 C117.7 361.8, 135.6 341, 172.5 298.1 M112.6 380.2 C138.6 348.3, 166.6 317.8, 183.8 298.2 M112.8 380.4 C128.5 362.1, 146.5 343.1, 184.6 299.3 M123.3 382.4 C148.8 354.1, 175.9 322.7, 198 298.7 M125.5 380.7 C151.5 352, 177.8 320.2, 196 299.1 M138.7 379.9 C162.7 352.4, 189.5 319.3, 209.7 299.2 M137.5 380.2 C150.8 364, 167.2 348, 209.1 299.4 M146.4 381.8 C168.5 358.4, 186.2 338.8, 220.4 300.7 M149.4 380.9 C171.5 355.5, 193.2 329.7, 220.2 299.7 M159.2 380.4 C184.7 352.3, 211.1 319.3, 232.1 301 M159 382.2 C180.5 358.4, 199 336.4, 231 300.2 M171.4 379.5 C200.2 350.6, 227.2 317.6, 244.9 297.6 M172.3 380.7 C189.5 363.2, 205.4 345.8, 244.1 299.4 M186.2 379.9 C208.6 357, 229.2 327.1, 256.7 298 M184 381.7 C200.5 361.6, 218.3 343.6, 254.6 299.6 M195.1 380.9 C213.2 360.3, 233.1 340.5, 268.4 297.7 M195.2 380.3 C217.4 356.5, 238.9 331.7, 267 298.8 M207.9 380 C231.8 351.6, 260.5 323.1, 277.4 297.7 M208.3 381.6 C229.2 355.9, 248.3 334.4, 278.7 298.6 M220.6 382.3 C236.2 367.2, 248.2 348.4, 290.6 299.8 M219.9 380.7 C242.1 354.7, 264.8 328.3, 291.5 298.9 M232.8 381.6 C250.2 359.5, 265.9 344.1, 303.3 299.3 M231.2 380.6 C257 353, 281.4 325, 303.6 300.1 M243.8 380.6 C264.7 360.1, 281.6 336, 313.3 297.2 M243.5 380.3 C265.2 355.5, 285.4 330.5, 315.7 299.5 M254 380 C277 355.5, 299.8 331.2, 326.6 297.5 M256.4 381 C278.6 352.2, 303.9 324.7, 327.8 298.5 M265.9 381.3 C289.5 357, 311 329.6, 339 297.7 M267.7 380.6 C287.5 357.9, 307.2 335.1, 339.2 298.8 M278.8 380.7 C307 350, 334.4 318, 352.6 298.2 M279.9 380.8 C303 354.5, 326.3 327, 352 299.4 M292.3 379.3 C314.1 358.6, 331.8 332.3, 361.8 297.2 M292.1 380.2 C314.4 353.7, 337.4 327.8, 361.7 300.2 M301.2 381.7 C326.7 352.9, 354.2 319.2, 372.5 301.1 M302.4 381.5 C330.3 350.5, 357.5 318.1, 375 300 M314.3 380.7 C343.5 349.5, 366.2 320.9, 384.8 297.2 M314.3 381.1 C332.1 359.6, 351.5 338.4, 385.9 298.9 M328.8 382.1 C346.7 358.3, 369.3 331.8, 398.6 299.3 M327.8 380.5 C348 358.3, 370.8 333.6, 399.6 299.4 M340 380.5 C352.9 361.3, 371.3 346.7, 409.2 298.5 M340.2 380.2 C354.1 365.1, 367.9 349.4, 410.5 297.8 M350 380.2 C373.1 353, 397 323.3, 422.2 300 M351.4 380.7 C368 360, 386.6 339.2, 422.2 300.4 M360.9 379.3 C385.7 355.7, 410 331.7, 434.8 300.6 M362.9 382.5 C380.1 363.5, 395.2 343, 433.2 300 M373.4 382.3 C398 357.8, 418.5 330, 447.6 298.8 M374.1 380.9 C404.4 348.3, 432.6 315.9, 445.4 298 M385.7 379.3 C404.2 360.2, 423.3 335.8, 459.1 298 M386.2 380.9 C408.1 356.7, 428.3 334.7, 458.1 298.9 M401 380.4 C426.4 349.4, 457.2 314.9, 471.9 300.3 M398.9 381.2 C416.7 359.6, 434.2 337.9, 470.9 299.3 M411.7 382.6 C429.1 359.6, 446.4 338.6, 480.3 299.6 M410.5 380.3 C430.6 357.1, 449.1 334, 482 299.1 M422.3 380.9 C439.1 360.9, 453.8 344.4, 493.8 300.7 M423.5 381.8 C444.5 355.6, 464.7 334, 493.2 299.6 M433.3 383 C463.6 347.6, 491.2 317.4, 505.6 297.7 M433.4 380.6 C462.7 351.9, 489.4 319.2, 506.2 300 M444.8 382.9 C462.6 364.2, 476.4 347, 517.5 300.5 M445.8 382.2 C470.5 350.6, 496.4 321.8, 518 299.5 M459.3 383.2 C488.2 351.3, 511.7 318.4, 529.5 299.5 M457.5 380.2 C482.7 352.5, 506.2 324.6, 530.6 298.6 M471.8 382.2 C498.2 349.9, 526.4 315.2, 542.4 298.1 M471.3 381.8 C490.2 357.3, 509.6 335.1, 542.3 299.3 M480.5 379.3 C499.4 360.7, 518.1 337.8, 553.4 297.8 M482.8 381.7 C508.1 349.5, 535 319, 553.3 298.1 M496.1 382.4 C520.6 347.1, 548 319.4, 567.2 299.1 M494.7 381.6 C511.6 363, 528.6 343.5, 565.7 300 M504.3 383.1 C525.2 358.6, 541.9 337.1, 577 297.6 M505.7 381.7 C522 361.8, 539.1 342.6, 578.1 299.4 M517.4 382.2 C537 361.7, 551.3 342.7, 583.7 304.5 M518.5 380.2 C540.6 354.5, 563.2 327.5, 583.5 306.8 M528.8 382.4 C547.5 363.2, 561 342.5, 584.6 319.3 M530.4 380.9 C542.5 368.8, 552.4 355.6, 584.2 318.5 M542.5 383.2 C551.3 367.8, 565.8 356, 583.9 331.5 M543 380 C557.4 363.6, 572.6 344.6, 583.6 332.5 M553.4 382.6 C564.3 367.5, 573.8 358.2, 585.5 346.6 M553.6 380.9 C563.1 371.8, 569.9 360.9, 583.3 347.2 M564.5 380.6 C568.2 376.1, 576.4 371.1, 582 359 M564.6 382.1 C572.3 373.6, 578.7 365.6, 583.3 359.9 M578.2 381.1 C578.2 379.1, 579.4 378.7, 582.4 374.2 M577.6 380.9 C579.8 379.1, 581.8 376.7, 583.3 374.5"/><path class="sk-l1" d="M26.4 295.7 C135.2 297.4, 246 297.5, 574.2 295.4 M26.3 296.4 C174.1 295, 322 294.7, 574.1 295.8 M574 296 C582 295.8, 585.5 298, 587.9 309.9 M575.2 297.5 C580.6 296.1, 585.8 300, 588.4 308.7 M586.2 309.9 C584.6 324.2, 587.2 341.6, 587.6 373.7 M587 308.5 C587.5 330, 587.2 353.5, 585.8 371.5 M586 372 C583.9 381.8, 583.1 385.8, 574.5 383.6 M585.2 371.8 C585 377.7, 581.8 386.2, 574.2 386.4 M573.6 383.8 C398.5 387.3, 224.8 386.7, 26.8 383.9 M574.3 384.3 C375.7 381.9, 178.2 382.1, 25.9 383.8 M26 384 C18.9 383.1, 15.6 381.3, 12.2 371.7 M27.3 383.4 C19.9 384.4, 11.9 378, 12.2 373.2 M16.1 373.9 C13.6 350.9, 13.5 325, 15.7 308 M13.2 371.5 C13.7 358.2, 14 344.5, 14.5 308.4 M14 308 C12.1 301.2, 16.3 296.2, 27.2 296.2 M12.4 307.7 C13.4 301.8, 18.7 296.1, 24 293.9 M26 296 C26 296, 26 296, 26 296 M26 296 C26 296, 26 296, 26 296"/><text class="sk-t sk-b" x="300" y="334" font-size="20" text-anchor="middle">in its place: self-attention</text><text class="sk-t" x="300" y="359.6" font-size="20" text-anchor="middle">the words of one sentence look at each other</text></svg><figcaption>In short: the ideas of the older models that stay in the Transformer, the ones that go, and the one that takes their place.</figcaption></figure>

> [!TIP] Try it yourself
> A layer with centred windows of 3 words (one on each side) connects neighbours only. Two such layers connect words that are 2 places apart. How many layers connect two words that are 10 places apart?
>
> <details><summary>Show the answer</summary>
>
> Each layer moves information by 1 place to each side, so it takes 10 layers. Self-attention needs 1.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **The quality was good, the speed was not.** GNMT needed about 6 days on 96 GPUs for one basic model.
> - **A chain cannot be split.** More calculators help with much work at the same time. They do not help when each step waits for the one before.
> - **In our test with 256 tokens,** an LSTM layer took 99.1 ms and a self-attention layer 33.0 ms on a laptop CPU.
> - **The Transformer keeps** the encoder and decoder, the next-word loss and attention. It drops the recurrence.

## Check yourself

<details><summary>Why does the time of both layers grow with the length, but for different reasons?</summary>

The LSTM needs more steps in a row. Self-attention needs more work in each step, and that work can be shared between many calculators.

</details>

<details><summary>What is self-attention?</summary>

Attention inside one sentence: each word looks at the other words of the same sentence.

</details>

<details><summary>ConvS2S had already removed the recurrence. What was left to improve?</summary>

Its windows are small, so two words far apart need many layers to meet.

</details>

**Next:** the paper makes its claim in one sentence: [attention is all you need](part-1-the-big-idea.md).

## The paper and the code

`tx_partb.py` does the timing.

[Wu et al. 2016](https://arxiv.org/abs/1609.08144) · [Gehring et al. 2017](https://arxiv.org/abs/1705.03122) · [Paper (arXiv 1706.03762)](https://arxiv.org/abs/1706.03762) · [Our code for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)
