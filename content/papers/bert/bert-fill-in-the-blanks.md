---
title: "Fill in the Blanks: the Fix and the Three Promises"
description: "How BERT learns from both sides at once: hide a word and ask for it back. The masked language model with a small loss example, the second task, the three contributions, and the papers BERT answers."
part: 1.4
covers: "§1"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

Cover a word on this page with your thumb and guess it. You read what stands before it and after it. You cannot cheat, because the answer is under your thumb.

A model that reads from both sides has a problem with the usual training game, "guess the next word": it can see the next word. This page shows the way out that the paper chose. Then it reads the three promises that the authors make, and lists the papers they answer.

## BERT's fix: fill in the blanks {§1}

If language models are one-directional by nature, how do you pre-train a two-directional model? Here is the paper's answer.

> [!PAPER] · §1
> [![The fourth paragraph of the introduction: BERT alleviates the unidirectionality constraint by using a masked language model pre-training objective, inspired by the Cloze task. The masked language model randomly masks some of the tokens from the input, and the objective is to predict the original vocabulary id of the masked word](/img/papers/bert/p1-intro-mlm.png)](/img/papers/bert/p1-intro-mlm.png)
> [![The paragraph continues on page 2: based only on its context. The MLM objective enables the representation to fuse the left and the right context. In addition, a next sentence prediction task jointly pre-trains text-pair representations](/img/papers/bert/p1-intro-mlm2.png)](/img/papers/bert/p1-intro-mlm2.png)
>
> **What it says:** BERT uses a **"masked language model" (MLM)**, "inspired by the Cloze task". It "randomly masks some of the tokens from the input", and the model must "predict the original vocabulary id of the masked word based only on its context". This lets the representation "fuse the left and the right context". A second task, **"next sentence prediction"**, teaches the model about pairs of sentences.
>
> **What it means:**
>
> Think of a school worksheet with blanks: "The cat ____ on the mat." To fill a blank, you read the words before it and after it. You cannot cheat, because the answer is not on the page.
>
> That is the reason the trick works, though the paragraph does not spell it out. A normal language model must hide the future, or the next word would give away its own answer. With masking, the answer is hidden in place, so the model may look both ways safely.
>
> So the task changes from predicting the *next* word to predicting a *hidden* word, using everything around it. This one change makes deep bidirectional pre-training possible.

> [!DEFINITION] Cloze task
> A fill-in-the-blank test: "The cat ____ on the mat." Readers fill in the missing word from the context. The paper takes the name from there.

> [!DEFINITION] Masking
> Hiding a token from the model by replacing it with the special token `[MASK]`. The model must work out what was there.

> [!DEFINITION] Vocabulary id
> Every token the model knows has a number, its **id**, in a fixed list called the **vocabulary**. BERT's vocabulary has about 30,000 tokens. "Predict the original vocabulary id" just means "say which word was hidden".

**How a blank becomes a loss.** Hide one word. The model gives every word of its vocabulary a chance. The loss is the negative logarithm of the chance that it gave to the hidden word:

$$
\text{loss} = -\ln p(\text{hidden word} \mid \text{all the other words})
$$

Here $$p$$ is a number between 0 and 1, and the bar means "given". A chance of 1 costs nothing. A small chance costs a lot.

<figure class="fig sketch"><svg viewBox="0 0 600 392" role="img" aria-label="The same blank twice. Top: only the left side &quot;i went to the&quot; is visible, and shop, park, bank or doctor could all fit. Bottom: both sides are visible, &quot;i went to the&quot; and &quot;to deposit my paycheck&quot;, and BERT says bank with 0.901."><text class="sk-t sk-b" x="10" y="32" font-size="22" text-anchor="start">From one side</text><path class="sk-f1" d="M22 50L168 50Q180 50 180 62L180 96Q180 108 168 108L22 108Q10 108 10 96L10 62Q10 50 22 50Z"/><path class="sk-l1" d="M19.8 48.6 C53.1 51.3, 80.5 51, 166.3 48.6 M21.4 49.8 C72 51.6, 124.7 51.6, 167.9 49.2 M168 50 C175.1 48.6, 179.7 53.7, 180.5 63.7 M168.7 50.6 C178.4 49.5, 180.5 53.7, 180.7 64.2 M180 63.9 C180.6 74.4, 181.2 83.2, 179.6 98 M179.3 62.1 C179 71.6, 180.3 79.5, 180.4 96.9 M180 96 C178.6 103.7, 175.1 107.9, 166.7 110.2 M181.3 96.6 C178.9 102.7, 173.5 109, 165.7 105.7 M168.2 107.5 C115.7 109.9, 59.8 108.2, 24.2 109.3 M167 109 C133.1 107.4, 96.9 107.8, 23 107.8 M22 108 C15.6 109.8, 12 103.5, 8.3 94.6 M23.5 106.3 C14.5 110.1, 9 105.1, 12.3 97.2 M9.6 97.7 C12.1 83, 11.7 75.4, 10.4 63.3 M9.5 94.9 C9.4 82.7, 9.9 71.1, 10.3 62.6 M10 62 C10.7 55.7, 14.5 48.4, 23.3 48 M10.8 63.6 C11.5 53.3, 14.8 50.8, 23.6 51.7 M22 50 C22 50, 22 50, 22 50 M22 50 C22 50, 22 50, 22 50"/><text class="sk-t" x="95" y="85.8" font-size="20" text-anchor="middle">i went to the</text><path class="sk-f2" d="M226 50L298 50Q310 50 310 62L310 96Q310 108 298 108L226 108Q214 108 214 96L214 62Q214 50 226 50Z"/><path class="sk-l2" d="M226.9 51.9 C239.8 48.6, 256.5 49.6, 297.6 51.3 M225.8 49 C253.3 49, 279.1 50.6, 298.4 48.9 M298 50 C307.8 48.1, 310 52.7, 310.9 60.5 M297.8 50.4 C304.8 51.2, 308.8 54.7, 311.1 63.4 M310.3 60.1 C308.6 70.7, 309.9 78.8, 308 98 M310.3 62.3 C310.1 69.9, 309.4 76, 309 95.9 M310 96 C310.7 102, 304.6 110.1, 296.8 107.7 M311.1 94.5 C311.3 104.3, 305.7 108.1, 297.9 110 M296.6 108.4 C270.2 107.6, 241.2 109.4, 228.2 109.7 M298.6 109 C278.7 108.6, 257.2 108.1, 226 107.9 M226 108 C220.1 107.9, 216 101.9, 215.5 94.1 M224.3 106.4 C218.9 109.3, 213.9 104.9, 212.6 94.8 M212.6 94.5 C214 86.9, 214.8 75.4, 214.8 63.8 M214.2 95.5 C213.9 86.1, 213.2 77.1, 213.9 61.2 M214 62 C215.1 51.8, 219.6 49.1, 224.6 49.9 M215.2 62.9 C215.4 52.1, 217.1 48.4, 226 49.5 M226 50 C226 50, 226 50, 226 50 M226 50 C226 50, 226 50, 226 50"/><text class="sk-t sk-b" x="262" y="85.8" font-size="20" text-anchor="middle">?</text><path class="sk-f0" d="M356 50L578 50Q590 50 590 62L590 96Q590 108 578 108L356 108Q344 108 344 96L344 62Q344 50 356 50Z"/><path class="sk-l0 sk-hatch" d="M347.2 52.7 C347.2 52.7, 347.2 52.7, 347.2 52.7 M347.2 52.7 C347.2 52.7, 347.2 52.7, 347.2 52.7 M345.9 67.2 C352.5 62.9, 354.1 58.3, 358.6 55.1 M346.8 67.7 C351.3 61.2, 356 56.6, 359.4 54.1 M348.7 80.6 C351.3 76.2, 359.1 69.8, 372.8 54.2 M346.4 81.3 C352.6 73.4, 360 65.7, 371.1 52.2 M347.3 94.3 C357.2 83.7, 365 74.5, 381.5 52.2 M347.7 92.8 C354.5 84.5, 363.6 74.6, 382.1 52 M346.7 107.4 C366.4 85.4, 384.8 65.2, 395.7 51.5 M348.5 105.6 C361.7 93.4, 373.4 76.7, 393.8 52.5 M361.1 107.7 C371.8 94.8, 379.3 84.8, 407.9 53.3 M359.5 105.7 C376 88.8, 393.5 70.5, 407 52.8 M373.9 106.4 C387.6 90.9, 401.5 77.4, 416.7 54.7 M371.6 106.5 C383.1 92.9, 395 78.5, 419.7 53.6 M386.2 105.9 C393.2 93.6, 402.3 81.3, 430.4 52.2 M383.4 106.2 C395.6 93.1, 405.5 81.8, 430.7 53.5 M396.7 107.1 C413.1 85.9, 428.3 65.1, 441.2 53.1 M397.2 107 C412.2 89.3, 427.2 69.2, 441.9 54 M409.1 105.2 C428.3 85.6, 444.4 68.1, 452.8 52.2 M409.3 105.3 C424.1 88.5, 439.8 69.8, 454.7 52.7 M417.9 107.7 C438.5 87.4, 456.4 63.8, 467.2 51.4 M418.9 105.9 C435.3 88.9, 450.6 71.2, 465.5 53 M431.2 105 C448.8 88.6, 464.2 68.9, 480.3 50.8 M432.2 107 C441.8 94.4, 453.6 79.6, 478.5 53.6 M445.1 105 C460.1 85.9, 475.7 69.6, 488.4 53.7 M443.4 106.9 C458.9 90.7, 471.3 73, 489.7 52 M457.5 104.3 C470.2 91.4, 483.1 73.5, 501.2 53 M456.5 106.5 C466.5 94, 479.3 80.9, 502.4 52.2 M467.4 105.5 C485.8 85.4, 504 65.8, 515.7 55.3 M467.5 106.2 C478.5 95.4, 488.2 83.6, 513.2 53.6 M481.3 105.3 C497.8 86.4, 513.8 65.1, 526.1 53.6 M478.5 107.4 C488.9 95.2, 498.9 84.9, 526.5 53.7 M489.7 107.9 C509.4 91.2, 522.3 71.2, 537.4 51.2 M492.1 107.3 C507.1 87.3, 523.9 69.5, 539 53.1 M505 104.2 C515.5 90.5, 528.2 78.2, 551.6 52.7 M504.4 105.4 C517.9 88.8, 533.2 74.3, 550 53.8 M515.7 107 C525.2 92.1, 539.6 80.6, 561 52.2 M514.7 106.2 C525.3 95.7, 533.8 84.6, 560.5 52.5 M528.5 104 C540.5 89.9, 556.9 73.7, 572.7 51.3 M526.6 106.4 C539.9 91, 552.1 77, 574 53 M541.1 105.3 C552.8 89.3, 568.6 68.7, 585.3 55.2 M539.5 105.8 C549.5 93, 562 79.8, 585 52.4 M549.2 105.2 C562.5 93.1, 574.4 76.2, 591.4 56.5 M551.4 107.1 C564 91.2, 578.5 74.6, 593.6 58.5 M562.2 108.5 C571.5 96.7, 578.6 88.2, 594.7 73.2 M562.7 106.4 C572.7 93.4, 583.1 83, 592.1 71.4 M575.2 105.7 C580.1 99, 587.2 93.5, 591.3 86.1 M575.2 105.3 C581.2 100.2, 586.6 94.8, 593.5 85.7"/><path class="sk-l0 sk-dash" d="M354.6 49.7 C399.3 54, 445.2 53.1, 576.2 51.8 M356.5 49.7 C402.8 50.9, 450.7 51.2, 577.2 50.5 M578 50 C584.4 51.5, 590.6 55.1, 591.7 62.8 M576.1 49.9 C587.7 49.6, 590.4 51.7, 592 61.9 M590.9 61.2 C588 70.1, 590.7 83.5, 589.1 98 M590 62.6 C589.2 73.3, 591.1 84.8, 590.7 96.2 M590 96 C590.3 103.2, 588.1 110, 577 107 M590.9 94.7 C590.9 102.5, 585 106.2, 577.2 108.7 M577.9 109.8 C524.5 106.1, 473.8 106.2, 357.9 106.6 M577.4 108.8 C502.1 108.1, 424.6 108, 356.3 108.2 M356 108 C346.8 108.4, 345.9 103, 343.2 97.5 M356.6 106.5 C349.8 107.7, 345.8 104.5, 345.5 95.2 M344.9 96.8 C345.1 90.2, 343.9 79.9, 345.6 60.4 M343.4 96.8 C345.1 86.1, 344.2 75.5, 343 63 M344 62 C346 53, 347.2 50.5, 358.2 49.3 M346.1 61.5 C345.1 54.8, 348.8 48.7, 357.9 49.9 M356 50 C356 50, 356 50, 356 50 M356 50 C356 50, 356 50, 356 50"/><text class="sk-t sk-cq" x="467" y="85.8" font-size="19.5" text-anchor="middle">hidden</text><path class="sk-l1 sk-thick" d="M183.6 77.5 C188.1 79.8, 195.2 80, 209.2 79.3 M183 80 C189.5 79.8, 196.2 79.5, 209.6 79.3"/><path class="sk-l1" d="M210.1 79.6 C207 80.3, 205.2 82.1, 199 85.2 M209.7 79.1 C207.3 81, 204.3 82.4, 198.9 85.7"/><path class="sk-l1" d="M209.7 79.2 C207.7 77.4, 205.9 77, 199.5 72.7 M209.8 78.8 C206.8 77.3, 203.5 74.9, 199 72.2"/><text class="sk-t sk-c2" x="262" y="148" font-size="20" text-anchor="middle">shop? park? bank? doctor?</text><path class="sk-l0 sk-dash" d="M9.1 181.8 C126.7 181.7, 241.3 183.3, 589.5 181.8 M10 182.3 C183 185.1, 356.8 185.1, 590.4 181.8"/><text class="sk-t sk-b" x="10" y="222" font-size="22" text-anchor="start">From both sides</text><path class="sk-f1" d="M22 240L168 240Q180 240 180 252L180 286Q180 298 168 298L22 298Q10 298 10 286L10 252Q10 240 22 240Z"/><path class="sk-l1" d="M22.9 238.3 C50.3 243.4, 80 239.7, 168.1 242.1 M22.3 240 C69.4 239.3, 114.7 238.7, 167.2 239.2 M168 240 C174.7 239, 181.9 244.5, 179.2 250 M166.3 238.7 C174.7 238.1, 181.8 241.8, 179.2 253.1 M178 254.2 C180.9 264, 178.4 274.1, 179.8 287.8 M180.6 251.3 C180.7 261.6, 181.3 271, 180.5 285.7 M180 286 C181.5 293.9, 175.9 297.7, 167.7 297.7 M180.2 287.4 C177.6 295.5, 175.7 296.6, 168.1 300.2 M169 300.1 C115.4 295, 64.5 295.1, 24.1 298.8 M168.7 298.9 C121.4 298.6, 74.7 298.5, 21.9 298.8 M22 298 C15.5 297.5, 11.8 293.6, 12.1 284.9 M24 296.9 C12.9 298.8, 11.4 293.5, 8.4 288.5 M10.3 284 C10.3 279.6, 10.7 269.8, 9.1 252.9 M10.8 285.5 C10.9 277.4, 10.7 268.3, 9.1 252.9 M10 252 C9.6 245.7, 13.9 239.7, 24.1 240 M9.8 252.3 C10.4 244, 16.5 241.8, 21 238.7 M22 240 C22 240, 22 240, 22 240 M22 240 C22 240, 22 240, 22 240"/><text class="sk-t" x="95" y="275.8" font-size="20" text-anchor="middle">i went to the</text><path class="sk-f3" d="M226 240L298 240Q310 240 310 252L310 286Q310 298 298 298L226 298Q214 298 214 286L214 252Q214 240 226 240Z"/><path class="sk-l3" d="M225.7 241.6 C241.4 240.4, 256 237.9, 299.4 240.3 M226.7 239.2 C250.6 240.1, 275.6 241.1, 297.7 238.9 M298 240 C307.4 238.4, 307.8 243.5, 309.6 251.1 M299.9 238.5 C306.1 239.9, 310.1 242.9, 309.7 252.3 M308.3 250.3 C308.9 260.3, 311.5 269.7, 308.2 287.8 M309.4 251.5 C308.7 259.9, 309.4 267.5, 309.1 286.9 M310 286 C309.1 292.3, 305.4 299.9, 297.8 299.5 M310.1 285.3 C310 292.1, 307.9 295.7, 300.3 299.5 M297.4 296.6 C269.1 300.3, 244.2 299.5, 228.1 299.3 M298.1 298.9 C272.8 299, 246.4 298, 224.9 299 M226 298 C220.1 300, 215.8 291.9, 214.9 284.4 M224.7 296.9 C217.3 298.1, 216.3 293.3, 213.8 286.2 M213.3 285.2 C212.3 272.3, 213.8 260.6, 213.4 253.4 M213.3 286.2 C213.2 274.1, 214 260.7, 214.9 251.6 M214 252 C214 241.9, 218.9 240.4, 225.5 241.9 M214.3 251.6 C214.2 242.8, 218.8 239.4, 228.5 241.4 M226 240 C226 240, 226 240, 226 240 M226 240 C226 240, 226 240, 226 240"/><text class="sk-t sk-b" x="262" y="275.8" font-size="20" text-anchor="middle">?</text><path class="sk-f1" d="M356 240L578 240Q590 240 590 252L590 286Q590 298 578 298L356 298Q344 298 344 286L344 252Q344 240 356 240Z"/><path class="sk-l1" d="M354.6 240.4 C399.1 241.2, 443.4 240.1, 576.6 238.7 M356.9 240.5 C436.1 241.5, 516.7 241.8, 578.1 240.8 M578 240 C585.7 237.9, 588.1 242.5, 589.9 252.3 M579 238.3 C587.5 241.6, 588.4 243.9, 590.1 251.5 M588.6 250.9 C591.2 261, 590.2 265.3, 591 287.8 M590.4 251.7 C589.8 265, 590.7 279.8, 590 285.9 M590 286 C591.1 295.1, 585 297.7, 577.9 297 M589.9 287.6 C592.4 293.7, 585 299.8, 577.4 298.9 M576.2 297.5 C535 297.7, 489.9 296.3, 357.8 299.5 M577.5 298.8 C492.2 298.9, 406.4 299.2, 356.1 298.9 M356 298 C346.2 298, 345.7 294.7, 343.7 283.9 M355.9 297 C347.7 297.3, 342.2 293.1, 345.2 283.8 M342.3 286.3 C344.6 276.2, 342.9 260.7, 343.8 253.9 M344 286.8 C343.8 277.5, 343.4 266.7, 344.4 252.5 M344 252 C344.5 242.5, 350 241.1, 357.3 239.4 M344.7 250.9 C344.1 241.6, 347.1 242, 356.9 239.2 M356 240 C356 240, 356 240, 356 240 M356 240 C356 240, 356 240, 356 240"/><text class="sk-t" x="467" y="275.8" font-size="20" text-anchor="middle">to deposit my paycheck</text><path class="sk-l1 sk-thick" d="M183.6 268.3 C187.9 267.6, 193.1 267.5, 209.7 270.2 M181.3 268.7 C193.8 268.3, 204.1 268, 210.6 269.6"/><path class="sk-l1" d="M210.1 268.3 C208.5 269.6, 206.1 271.3, 199.2 275.5 M209.9 268.6 C207.8 270.2, 205.3 272, 199.2 275.8"/><path class="sk-l1" d="M209.7 269.5 C207.6 268.1, 205.1 266, 198.1 263 M210 269.1 C207.4 267.2, 205.2 265.9, 198.6 262.3"/><path class="sk-l1 sk-thick" d="M339.8 269.3 C337.8 269.6, 331.1 268.7, 313.3 269.3 M342.4 268.5 C334.2 267.7, 327.9 267.7, 313.8 268.8"/><path class="sk-l1" d="M314.3 268.7 C315.8 267.5, 319.1 266.3, 325.4 261.8 M314.3 269.3 C317.3 267.5, 320.4 265.5, 325.2 262.1"/><path class="sk-l1" d="M313.9 268.3 C316.5 269.8, 318.2 271.7, 325.8 276.1 M313.6 269 C317.3 271.2, 320.5 272.8, 325.4 275.4"/><path class="sk-l3 sk-thick" d="M260.4 303.2 C259.8 310.5, 262.2 315.3, 260.8 333.4 M261.4 301.3 C261.3 312.6, 260.8 322.9, 261 333"/><path class="sk-l3" d="M262.6 334 C260.7 332.1, 260.2 329.8, 255.4 323.6 M261.9 334.2 C260.1 330.5, 257.6 326.6, 255.1 323.2"/><path class="sk-l3" d="M262.1 333.6 C264 331.9, 264.5 329.9, 269.2 322.9 M262.1 334 C264.6 330.1, 266.5 325.8, 268.7 323.1"/><text class="sk-t sk-c3 sk-b" x="262" y="366" font-size="23" text-anchor="middle">bank: 0.901</text></svg><figcaption>One blank, seen from one side and from both sides. From the left alone, many places fit. With the right side too, BERT gives "bank" a chance of 0.901.</figcaption></figure>

Take two blanks that we gave to the real BERT. In "i went to the `[MASK]` to deposit my paycheck.", it gave "bank" 0.901, so the loss is $$-\ln 0.901 = 0.104$$. In "the kid `[MASK]` at the dog.", it gave "smiles" 0.0008, so the loss is $$-\ln 0.0008 = 7.13$$. Training moves the weights so that such losses get smaller, over billions of words.

Why can an ordinary language model not simply look both ways? Each word would see its own answer. [The page on masking](part-3-pre-training.md) shows this with a small experiment. Then [the 80/10/10 rule](bert-the-80-10-10-rule.md) gives the exact recipe, which has a few surprising details.

The paragraph ends with a second task, **next sentence prediction**. Given two pieces of text, guess whether the second really came right after the first. Many tasks are about *pairs*: does this text answer this question? Does this sentence follow from that one? Ordinary language modelling never practises that. [Next sentence prediction](bert-next-sentence-prediction.md) has its own page.

## The three contributions {§1}

> [!PAPER] · §1
> [![The contributions of the paper as three bullet points: the importance of bidirectional pre-training; pre-trained representations reduce the need for heavily-engineered task-specific architectures; BERT advances the state of the art for eleven NLP tasks. The code and models are released on GitHub](/img/papers/bert/p1-contributions.png)](/img/papers/bert/p1-contributions.png)
>
> **What it says:** the authors list what is new in their paper as three contributions. (1) Bidirectional pre-training matters, and BERT is deeply bidirectional, unlike GPT (one direction) and unlike ELMo's "shallow concatenation of independently trained left-to-right and right-to-left LMs". (2) Pre-trained representations "reduce the need for many heavily-engineered task-specific architectures". (3) BERT "advances the state of the art for eleven NLP tasks", and the code and models are public.
>
> **What it means:**
>
> A list of contributions works like a contract. The authors state their promises here, and the rest of the paper must pay each one with evidence.
>
> The first claim attacks both rivals at once: GPT for its single direction, ELMo for joining its two directions only at the end. The second claim is about cost, because many tasks still had their own network, designed by hand. The third claim is the proof that the recipe works.
>
> Each claim is tested later in the paper: claim 1 by the [ablation studies](part-5-ablations.md), claims 2 and 3 by the [experiments](part-4-fine-tuning-and-results.md).

Let us unpack each contribution.

**1. Deep, not shallow, bidirectionality.** ELMo reads a sentence with two separate networks, one from each side, and joins the results at the end. In BERT, every layer of one network mixes both sides. [One mask apart](bert-one-mask-apart.md) draws the difference.

> [!DEFINITION] Architecture
> The design of a model: which layers it has, in what order, and how they connect. A "task-specific architecture" is a design built by hand for one task.

**2. Less hand-made machinery.** Before BERT, the best question-answering systems and the best sentiment classifiers were different, carefully designed networks. With BERT, the same model plus one small output layer does both. GPT had started this, and BERT extends it, for example to tasks with an answer for each word.

**3. Eleven state-of-the-art results**, plus public code and weights. The public release is a big reason BERT spread so fast: anyone could download the model and fine-tune it on a single GPU. Our runs use that release.

> [!DEFINITION] NLP
> Natural language processing: the field of making computers work with human language (text and speech).

## Who's who: the papers BERT is talking to

The paper names a handful of earlier works again and again. Here they are in one place.

| Short name | Paper | Year | What it is, in one line | Role in the BERT paper |
|---|---|---|---|---|
| Transformer | Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) | 2017 | the attention-only network for translation | BERT is its encoder half |
| ELMo | Peters et al. (2018a), [*Deep contextualized word representations*](https://arxiv.org/abs/1802.05365) | 2018 | two one-way LSTM language models, concatenated | the feature-based rival; "shallow" bidirectional |
| OpenAI GPT | Radford et al., [*Improving Language Understanding by Generative Pre-Training*](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) | 2018 | a left-to-right Transformer, fine-tuned per task | the fine-tuning rival; BERT-base copies its size |
| ULMFiT | Howard and Ruder, [*Universal Language Model Fine-tuning for Text Classification*](https://arxiv.org/abs/1801.06146) | 2018 | an LSTM language model fine-tuned per task | an earlier fine-tuning approach |
| Semi-supervised sequence learning | Dai and Le, [*Semi-supervised Sequence Learning*](https://arxiv.org/abs/1511.01432) | 2015 | pre-train an LSTM, then fine-tune it | one of the first pre-train-then-fine-tune papers |
| word2vec | Mikolov et al., [*Distributed Representations of Words and Phrases and their Compositionality*](https://arxiv.org/abs/1310.4546) | 2013 | one fixed vector per word, learned from its neighbours | the classic pre-trained word embeddings |
| GloVe | Pennington et al., [*GloVe: Global Vectors for Word Representation*](https://aclanthology.org/D14-1162/) | 2014 | word vectors from word co-occurrence counts | the other classic word embeddings |
| Skip-thought | Kiros et al., [*Skip-Thought Vectors*](https://arxiv.org/abs/1506.06726) | 2015 | a sentence vector trained to predict nearby sentences | [sentence-level pre-training](bert-word-and-sentence-vectors.md) |
| CoVe | McCann et al., [*Learned in Translation: Contextualized Word Vectors*](https://arxiv.org/abs/1708.00107) | 2017 | word vectors from a translation encoder | [transfer from a labelled task](bert-elmo-and-fine-tuning.md) |

[GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), which our tests use, came out a few months after BERT, so the paper does not cite it. We use it because it is a free left-to-right model of similar size.

> [!TIP] Try it yourself
> A model fills three blanks. It gives the right words the chances 0.5, 0.25 and 0.01. What is the average loss? Which blank costs most?

<details><summary>The answer</summary>

The losses are $$0.693$$, $$1.386$$ and $$4.605$$. Their average is $$6.684 / 3 = 2.228$$. The last blank alone makes 69% of the sum. Training therefore works hardest on the words that the model finds least likely.

</details>

> [!TAKEAWAYS] Key takeaways
> - BERT trains with a **masked language model**: hide some words, and predict each one from both sides. The answer is not in the input, so looking both ways is safe.
> - The loss of one blank is $$-\ln p$$ of the right word: 0.104 for "bank" at 0.901, and 7.13 for "smiles" at 0.0008.
> - A second task, **next sentence prediction**, teaches the model about pairs of texts.
> - The paper makes three promises: depth in both directions matters, task machinery becomes small, and eleven tasks improve. Later sections test each one.

## Check yourself

<details><summary>Why does masking allow a model to look in both directions?</summary>

The word to guess is replaced by `[MASK]`. So no path in the network leads from the answer to the guess, whichever way the model looks.

</details>

<details><summary>What does "predict the original vocabulary id" mean?</summary>

Say which word was hidden. Every token has a number in a fixed list, and the model must choose the right number out of about 30,000.

</details>

<details><summary>Which promise needs an experiment that takes BERT apart?</summary>

The first. To show that two directions matter, one must train the same model with one direction. The paper does this in its [ablation studies](part-5-ablations.md).

</details>

Next: none of this came from nowhere. [Word and sentence vectors](bert-word-and-sentence-vectors.md) had been learned from plain text for years.

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [BERT code and weights](https://github.com/google-research/bert) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

