---
title: "The Big Idea: Attention Is All You Need"
description: "The claim of the paper in its own words: attention alone can replace the recurrent networks that translated text. We read the title and the abstract, and a released Transformer translates a sentence."
part: 1.1
covers: "Title, Abstract"
date: 2026-10-18
tags: [transformer, attention, machine-translation, recurrent-networks, nlp]
---

A colleague hands you a paper with one short claim as its title: one helper part of our best machines can do the whole job. The other parts, which everybody spent years on, can go. Would you believe it?

In June 2017, a team from Google made exactly this claim about translation models. Most strong models of the time read a sentence one word after the other. Theirs reads all the words in one step. It is called the **Transformer**, and most large language models of today use its design. This page reads the title and the summary of the paper, and lets a released Transformer translate a sentence.

> [!TIP] Try the demo
> Follow a date through a small Transformer in your browser, step by step, and look inside the attention of a real translator: [the interactive demo](/papers/transformer/demo).

> [!DEFINITION] Definition boxes
> A yellow box like this explains one technical word, the first time that the word occurs. If you know the word, skip the box.

## The title {§Title}

> [!PAPER] · Title
> [![The title of the paper: Attention Is All You Need](/img/papers/transformer/p1-title.png)](/img/papers/transformer/p1-title.png)
>
> **What it says:** "Attention Is All You Need."
>
> **What it means:**
>
> The title is a claim, and a bold one. In 2017, a translation model was a large machine with many parts. Recurrent layers read the words in order. Convolutional layers looked at small windows of words. An attention step helped the two halves of the model talk to each other. Attention was a helper part, added to a recurrent network.
>
> The title says that the helper can do this job alone: all the traffic between words. Remove the recurrent layers and the convolutions, keep attention, and the model gets better and faster. The rest of the paper is the evidence for this claim.
>
> The word "need" is also exact. The paper does not say that attention is the best part of a model. It says that the other parts are not necessary. The model still has large feed-forward layers and [some other pieces](part-2-the-architecture.md). They hold more weights than the attention layers. But the only step that moves information between words is attention.

> [!DEFINITION] Attention
> A step in which one word looks at a set of words and takes a weighted average. Each word is a **vector**, a list of numbers. The weights say how much each word matters for this one. They are never negative, and they add up to 1. With one number for each word: the numbers 2 and 10 with the weights 0.75 and 0.25 give $$0.75 \times 2 + 0.25 \times 10 = 4$$.
>
> The network computes the weights from the vectors themselves, so they change from sentence to sentence. [Part 3](part-3-attention.md) gives the exact equation.

## The abstract {§Abstract}

> [!PAPER] · Abstract
> [![The first sentences of the abstract, with sequence transduction models, recurrent or convolutional neural networks, an encoder and a decoder, and through an attention mechanism highlighted](/img/papers/transformer/p1-abstract-1.png)](/img/papers/transformer/p1-abstract-1.png)
>
> **What it says:** "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder. The best performing models also connect the encoder and decoder through an attention mechanism."
>
> **What it means:**
>
> "Sequence transduction" is a long name for a familiar job: a sequence goes in, and a different sequence comes out. Translation is the main example. "The dog sat on the mat" goes in, and "Der Hund saß auf der Matte" comes out. The two sentences can have different lengths and a different word order.
>
> The first sentence describes the standard machine for this job in 2017. An **encoder** reads the input sentence and turns it into numbers. A **decoder** reads those numbers and writes the output sentence, one word at a time. Both halves were recurrent or convolutional networks. The Background pages explain [the recurrent kind](background-the-road-to-the-transformer.md) and [the other steps on the road](tr-the-price-of-one-step-at-a-time.md).
>
> The second sentence names the best version of that machine. Its decoder does not only get one summary of the input. At each output word, it looks back at all the input words and decides which ones matter now. That look-back is the attention step, and it came from translation research in 2014 and 2015.

> [!DEFINITION] Encoder and decoder
> The two halves of a translation model. The **encoder** reads the input sentence and makes one vector for each input word. The **decoder** uses those vectors to write the output sentence, one word at a time. Each new word depends on the input and on the words that the decoder already wrote.

> [!DEFINITION] Token
> One unit of text that a model reads or writes. It is often a whole word, but it can also be a piece of a word or a punctuation mark. The translation model on this page splits "Matte" into the two tokens "Matt" and "e".

> [!PAPER] · Abstract
> [![The middle of the abstract, with the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions, more parallelizable and significantly less time to train highlighted](/img/papers/transformer/p1-abstract-2.png)](/img/papers/transformer/p1-abstract-2.png)
>
> **What it says:** the paper proposes "the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely". On two translation tasks, the models are "superior in quality while being more parallelizable and requiring significantly less time to train".
>
> **What it means:**
>
> This is the big idea in one sentence. Keep the encoder and the decoder. Keep attention. Remove the recurrent layers and the convolutions. Attention is no longer a bridge between two recurrent networks. It is the material of the whole building.
>
> The second sentence makes two claims, and both are surprising. Usually, a faster model is a worse model, and you pay for speed with quality. Here the paper claims better translations and a shorter training time at the same moment.
>
> "More parallelizable" is the reason for the speed. A recurrent network must finish word 1 before it can start word 2. Attention has no such order, so a GPU can process all the words of a sentence at the same time. [The next page](tr-one-word-at-a-time.md) shows why and measures it.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="Before: two recurrent networks with attention as a bridge between them. The Transformer: attention is the material of both halves."><text class="sk-t sk-b" x="16" y="32" font-size="23" text-anchor="start">before</text><path class="sk-f0" d="M28 52L194 52Q206 52 206 64L206 136Q206 148 194 148L28 148Q16 148 16 136L16 64Q16 52 28 52Z"/><path class="sk-l0" d="M25.8 50.6 C63.1 53.4, 94.5 53.2, 192.3 50.6 M27.4 51.8 C85 53.8, 144.7 53.8, 193.9 51.2 M194 52 C201.1 50.6, 205.7 55.7, 206.5 65.7 M194.7 52.6 C204.4 51.5, 206.5 55.7, 206.7 66.2 M206 65.9 C206.8 88.1, 207.4 108.6, 205.6 138 M205.3 64.1 C204.7 83.8, 205.9 101.9, 206.4 136.9 M206 136 C204.6 143.7, 201.1 147.9, 192.7 150.2 M207.3 136.6 C204.9 142.7, 199.5 149, 191.7 145.7 M194.2 147.5 C134.4 150.1, 71.2 148.3, 30.2 149.3 M193 149 C154.2 147.3, 113.2 147.7, 29 147.8 M28 148 C21.6 149.8, 18 143.5, 14.3 134.6 M29.5 146.3 C20.5 150.1, 15 145.1, 18.3 137.2 M15.6 137.7 C18.1 110.4, 17.7 90.1, 16.4 65.3 M15.5 134.9 C15 108.6, 15.5 83, 16.3 64.6 M16 64 C16.7 57.7, 20.5 50.4, 29.3 50 M16.8 65.6 C17.5 55.3, 20.8 52.8, 29.6 53.7 M28 52 C28 52, 28 52, 28 52 M28 52 C28 52, 28 52, 28 52"/><text class="sk-t sk-b" x="111" y="94" font-size="20" text-anchor="middle">reader</text><text class="sk-t" x="111" y="119.6" font-size="20" text-anchor="middle">a loop</text><path class="sk-f0" d="M406 52L572 52Q584 52 584 64L584 136Q584 148 572 148L406 148Q394 148 394 136L394 64Q394 52 406 52Z"/><path class="sk-l0" d="M406.9 53.9 C438.6 49.9, 474.1 50.8, 571.6 53.3 M405.8 51 C468.1 50.5, 528.8 52.1, 572.4 50.9 M572 52 C581.8 50.1, 584 54.7, 584.9 62.5 M571.8 52.4 C578.8 53.2, 582.8 56.7, 585.1 65.4 M584.3 62.1 C582.9 81.7, 584.2 98.9, 582 138 M584.3 64.3 C584.2 80.3, 583.5 94.8, 583 135.9 M584 136 C584.7 142, 578.6 150.1, 570.8 147.7 M585.1 134.5 C585.3 144.3, 579.7 148.1, 571.9 150 M570.6 148.4 C507.7 147.2, 442.1 149, 408.2 149.7 M572.6 149 C526.7 148.3, 479.2 147.8, 406 147.9 M406 148 C400.1 147.9, 396 141.9, 395.5 134.1 M404.3 146.4 C398.9 149.3, 393.9 144.9, 392.6 134.8 M392.6 134.5 C393.8 115.7, 394.5 93.1, 394.8 65.8 M394.2 135.5 C393.8 115.4, 393.1 95.8, 393.9 63.2 M394 64 C395.1 53.8, 399.6 51.1, 404.6 51.9 M395.2 64.9 C395.4 54.1, 397.1 50.4, 406 51.5 M406 52 C406 52, 406 52, 406 52 M406 52 C406 52, 406 52, 406 52"/><text class="sk-t sk-b" x="489" y="94" font-size="20" text-anchor="middle">writer</text><text class="sk-t" x="489" y="119.6" font-size="20" text-anchor="middle">a loop</text><path class="sk-l1 sk-thick" d="M209.7 100.7 C246.8 98.7, 280.1 100.9, 388.9 99.5 M210.2 100.4 C279.8 99.5, 350.5 100.5, 388.9 100.9"/><path class="sk-l1" d="M387.4 99.9 C385.3 101.9, 383.7 102.9, 376.1 107.5 M388.2 99.9 C385.4 101, 383.2 102.6, 376.5 106.9"/><path class="sk-l1" d="M388.6 99.5 C385.9 99, 384.2 97.7, 376.6 93.4 M388.3 100.4 C385.7 98.9, 383.2 97.2, 376.7 93.4"/><text class="sk-t sk-c1 sk-b" x="300" y="84" font-size="20" text-anchor="middle">attention</text><text class="sk-t sk-cq" x="300" y="128" font-size="19.5" text-anchor="middle">only a bridge</text><path class="sk-l0 sk-dash" d="M16.1 188.7 C128.8 189.7, 242.9 190.2, 584.2 187.4 M15.7 188.1 C161.7 187.8, 307.1 187.4, 584 188"/><text class="sk-t sk-b" x="16" y="230" font-size="23" text-anchor="start">the Transformer</text><path class="sk-f1" d="M28 250L194 250Q206 250 206 262L206 334Q206 346 194 346L28 346Q16 346 16 334L16 262Q16 250 28 250Z"/><path class="sk-l1 sk-hatch" d="M19.3 252.6 C19.3 252.6, 19.3 252.6, 19.3 252.6 M19.3 252.6 C19.3 252.6, 19.3 252.6, 19.3 252.6 M19.4 268.6 C21.2 262.6, 23.7 259.9, 31.9 254.5 M18.2 266.8 C21.3 263.5, 23.8 259.6, 31 252.7 M18.1 282 C29.1 270, 35.6 264.7, 43.4 254.5 M18.6 279.3 C24.8 272.7, 31.8 265.2, 41.6 252.3 M18.3 292.7 C29.6 280.1, 43.2 267, 54 253.7 M19.6 294.4 C30.4 281.8, 40.8 269.1, 55.1 252.6 M18.3 308.7 C36.3 288.9, 52.5 268.7, 66.7 253.6 M17.9 307.1 C33.5 293.7, 45.8 277.1, 66.6 251.9 M20.5 319.3 C39.9 299.8, 58.2 276.7, 77.6 250.9 M18.4 321.6 C39.4 297.5, 60.7 271.9, 79.2 253.4 M18.7 336.7 C34.2 315.6, 53.9 295, 89.7 253.3 M19 335 C37.9 312.9, 56.3 290.9, 90.1 253.2 M23.8 342.5 C43.1 323.4, 59.3 305.5, 101 254.6 M24.5 343.7 C41.8 325.9, 58.3 306.4, 103.1 254.3 M34.2 343.7 C59.5 318.1, 82.2 295.1, 115.3 255 M36.6 343.6 C61.1 313.8, 86.4 285.7, 113.6 254 M49.2 341.6 C77 310.5, 102.9 278.3, 125.2 253.7 M46.8 343.6 C78.4 309.2, 109.3 274.9, 126.1 253.7 M58 343.6 C82.9 317.7, 107.7 287.9, 139.7 251.6 M60.5 343.8 C87.2 312.6, 112.2 284.1, 139.4 253.2 M72.8 343.2 C90.6 318.2, 113.7 294.2, 151.8 251.7 M72.1 343.9 C99.9 311.2, 127.7 278.3, 151.1 252.6 M83.5 342.5 C100.5 324.9, 117.9 307.1, 160.9 253.3 M83.5 344.3 C112.5 311.3, 141.5 277.2, 162.6 253.6 M96 343.1 C111.4 326, 130.9 305.1, 174.4 253.2 M95.1 342.7 C121.5 314.2, 145.1 287.1, 174.5 253.6 M105.4 341.5 C138.2 306.6, 167.9 272.3, 187.1 252.7 M107.8 342.8 C130.4 317.3, 154.9 291.8, 184.9 252.7 M117.3 341.5 C141 323, 157.7 298.5, 195.9 254.7 M119 343.1 C151.4 308, 181.4 272.9, 197.7 252.7 M132.4 342.4 C157 316.8, 180.1 287.6, 201.5 261.6 M132.1 343.6 C152.4 318.9, 174 294.4, 203.1 260 M143 345.8 C158.8 324.7, 171.7 306.9, 203 273.5 M142.1 344.8 C157.3 327.8, 170.2 309.9, 203.3 273.9 M156.1 344 C170.6 326.1, 182.2 311.5, 203.3 286.4 M155.4 344.1 C166.4 332, 177.9 318.6, 204 287.7 M168.7 344.7 C172.6 337.1, 181.1 327, 201.4 300.4 M167.8 343 C176.3 332.6, 184.7 322.5, 202 302.9 M177.6 345.6 C187 337.3, 190.1 329.6, 204.8 313.8 M179.5 343.7 C184.5 337.1, 190 329.2, 203.2 314.7 M189.4 342.5 C195 339.6, 197 334.6, 202.6 327.6 M190.2 343.5 C193.8 339, 199.7 334.6, 202.8 329.3"/><path class="sk-l1" d="M25.8 249.4 C62.9 248.5, 92.4 252.3, 192.8 249.4 M27.9 250.8 C76.7 252.5, 127.5 252.6, 195 249.5 M194 250 C202.4 249.5, 207.7 255.5, 204.8 263.2 M193.1 249 C204.3 251.5, 204.5 255.8, 204.8 263.9 M208.1 263.6 C204.5 279.1, 205.7 291.4, 207.4 335.9 M205.6 261.1 C205.4 286.1, 205.7 310.1, 205.6 334.7 M206 334 C205.5 343.5, 202.3 348, 193.5 348.2 M206.3 333.1 C206.3 341.9, 199.5 345.6, 191.9 343.9 M192.1 347.2 C139 345.7, 83.5 346.7, 30.1 346.3 M193.1 346.9 C146.6 347.9, 99.9 346.5, 28.9 346.7 M28 346 C21 347.5, 17.8 343.2, 14.9 333.4 M28.8 344.8 C18.5 347.6, 16.5 341.7, 18.1 333.8 M17.3 335.2 C18.9 313.7, 18.1 297.6, 14.7 262.4 M16.1 332.9 C16.1 309.1, 14.9 284.5, 15.5 262.1 M16 262 C15.2 255.2, 18.9 249, 28.4 248.1 M15.4 263 C16.5 255.1, 19.1 249.2, 28.6 250.9 M28 250 C28 250, 28 250, 28 250 M28 250 C28 250, 28 250, 28 250"/><text class="sk-t sk-b" x="111" y="292" font-size="20" text-anchor="middle">reader</text><text class="sk-t" x="111" y="317.6" font-size="20" text-anchor="middle">attention</text><path class="sk-f1" d="M406 250L572 250Q584 250 584 262L584 334Q584 346 572 346L406 346Q394 346 394 334L394 262Q394 250 406 250Z"/><path class="sk-l1 sk-hatch" d="M397.3 252.6 C397.3 252.6, 397.3 252.6, 397.3 252.6 M397.3 252.6 C397.3 252.6, 397.3 252.6, 397.3 252.6 M398.1 267.3 C400 261.7, 405.3 257.3, 408.6 252.2 M396.8 267.4 C400.8 260.8, 406.6 257.5, 408.7 253.1 M397 280.6 C405.2 268.9, 415.4 259.7, 422.9 254.7 M396.7 279.5 C402.9 273.5, 409.7 266.1, 420 253.6 M398.3 293.8 C406.6 282.2, 419.4 269.2, 432.2 254.4 M396.7 294.9 C405.3 283.7, 416 273.8, 432.5 251.9 M399 306.5 C412.8 287.5, 429.9 269.7, 446.4 254.8 M397.5 307.1 C414.8 287.9, 435.3 265.9, 443.9 252.8 M398.7 322.1 C412.9 302.5, 433.5 279.2, 458.8 252 M397.4 320.9 C420.2 294.9, 441.2 270.4, 457.3 252.7 M398.1 337.2 C412.9 317.3, 427.5 301.6, 466.2 252.2 M396.4 334.5 C415.8 311.9, 436.5 287.5, 467.6 252.6 M403.2 342 C418.4 323.7, 439.1 304.8, 480.6 251.4 M402.3 344.6 C432.8 308.9, 464.4 273.8, 481.2 253.6 M415.7 345.4 C433.8 324.9, 449.7 301.3, 492.1 251.6 M413.6 343.1 C435.9 316.7, 460.8 287.9, 492.6 252.9 M425.4 345.3 C446.6 323.4, 461.2 302.2, 503.4 254.5 M425 344 C449.2 316.2, 474.3 288.5, 503.7 253.1 M436.1 345.3 C467 309.3, 494.9 276.6, 517.9 251.7 M437.1 343.1 C464.9 312.3, 490.6 280.9, 517.3 252.2 M451 344.6 C465.8 323.3, 485.1 301, 527.3 252.3 M448.4 343.6 C465.7 324.3, 483.1 303.8, 529.4 253.3 M463.3 344.7 C487.9 316.2, 511.8 283.8, 539.5 255 M461.9 344.2 C485 315.2, 508.5 288.8, 540.2 253 M471.4 343.7 C503.2 310.2, 532.4 273.2, 550.8 251.2 M472.7 343 C502.2 312.2, 528.2 279.4, 551.4 252.1 M487.2 342.8 C515.2 309, 546.3 272.7, 562.6 253.7 M485.2 343.3 C503.1 321.5, 521.4 301.1, 565 252.3 M497.7 345.6 C524.8 310.5, 553.8 275.5, 574.9 250.9 M497.3 342.5 C520.4 317.9, 543.3 291.4, 576.3 253.4 M509.6 341.3 C535.7 316.8, 559.7 285.4, 581.4 262.6 M509.1 343.3 C535.8 311, 561.7 279.8, 581.9 261.5 M520.4 343.3 C541.8 317.4, 563.5 296.2, 582.3 273 M521.6 344.6 C539 322.3, 558 299.4, 580.4 274.1 M534.7 343.6 C544.2 330.8, 553.7 322.9, 579.2 286.1 M533 343.1 C549.1 324.3, 565.7 305.6, 580.6 288 M544.9 341.7 C553.2 333.3, 563 324.8, 581.2 300.4 M545.6 343.5 C554.2 334.1, 563 323.4, 580.3 301.1 M556.5 342.6 C562.1 338.6, 566.8 328.9, 579.4 316.2 M556.8 342.7 C564.3 334.5, 572.5 324.5, 580.4 316.7 M567.6 342.7 C572.3 338.3, 579.4 332.4, 583.1 327.7 M569.7 344.4 C571.3 340.3, 574.4 336.8, 580.3 328.2"/><path class="sk-l1" d="M405.7 251.6 C440.2 250.1, 473.6 247.6, 573.4 250.3 M406.7 249.2 C462.7 250.2, 519.8 251.2, 571.7 248.9 M572 250 C581.4 248.4, 581.8 253.5, 583.6 261.1 M573.9 248.5 C580.1 249.9, 584.1 252.9, 583.7 262.3 M582.3 260.3 C583 280.8, 585.6 300.7, 582.2 335.8 M583.4 261.5 C582.3 279.1, 583.1 295.9, 583.1 334.9 M584 334 C583.1 340.3, 579.4 347.9, 571.8 347.5 M584.1 333.3 C584 340.1, 581.9 343.7, 574.3 347.5 M571.4 344.6 C507.6 348.8, 447.3 348, 408.1 347.3 M572.1 346.9 C513.5 347.7, 453.9 346.7, 404.9 347 M406 346 C400.1 348, 395.8 339.9, 394.9 332.4 M404.7 344.9 C397.3 346.1, 396.3 341.3, 393.8 334.2 M393.3 333.2 C392.3 305.6, 393.8 279.1, 393.4 263.4 M393.3 334.2 C393.4 308.4, 394.2 281.4, 394.9 261.6 M394 262 C394 251.9, 398.9 250.4, 405.5 251.9 M394.3 261.6 C394.2 252.8, 398.8 249.4, 408.5 251.4 M406 250 C406 250, 406 250, 406 250 M406 250 C406 250, 406 250, 406 250"/><text class="sk-t sk-b" x="489" y="292" font-size="20" text-anchor="middle">writer</text><text class="sk-t" x="489" y="317.6" font-size="20" text-anchor="middle">attention</text><path class="sk-l1 sk-thick" d="M208.4 298.4 C244 299.1, 279.6 297.7, 386.4 296.5 M211.1 298.5 C274 299.4, 338.6 299.7, 388.1 298.9"/><path class="sk-l1" d="M388.6 297.7 C385.9 299, 383.5 300.3, 376.7 305.1 M387.7 297.9 C384.1 300.5, 379.7 303, 377.1 304.9"/><path class="sk-l1" d="M388.1 297.3 C386.5 295.9, 384.1 295, 377.2 291.1 M387.9 297.6 C385.9 296.4, 383.3 295.5, 377.2 291.4"/><text class="sk-t sk-c1 sk-b" x="300" y="282" font-size="20" text-anchor="middle">attention</text><text class="sk-t" x="300" y="384" font-size="20" text-anchor="middle">No loop. Attention is the whole building.</text></svg><figcaption>In short: attention was a bridge between two loops. The Transformer builds both halves from attention.</figcaption></figure>

> [!DEFINITION] Parallel computation
> Work that a computer can do at the same time on many cores, because no piece of the work waits for another piece. A GPU has thousands of small cores. It is fast only when the work can be split in this way. Work in which each step needs the result of the step before it is **sequential**: more cores do not make it faster.

> [!PAPER] · Abstract
> [![The results sentences of the abstract, with 28.4 BLEU, by over 2 BLEU, 41.8, 3.5 days on eight GPUs and small fraction of the training costs highlighted](/img/papers/transformer/p1-abstract-3.png)](/img/papers/transformer/p1-abstract-3.png)
>
> **What it says:** the model gets "28.4 BLEU on the WMT 2014 English-to-German translation task", better than the best earlier results, "including ensembles, by over 2 BLEU". On English-to-French, it gets "41.8 after training for 3.5 days on eight GPUs, a small fraction of the training costs of the best models from the literature".
>
> **What it means:**
>
> **BLEU** is the score that translation research uses (the next yellow box explains it). WMT 2014 is a public competition with shared training data and fixed test sentences, so all teams measure on the same sentences. A gain of 2 BLEU on a mature benchmark is a large step.
>
> The word "ensembles" matters. An **ensemble** is several models that write one translation together, often with the average of their next-word probabilities. It usually scores higher than one model, but it costs several times more to train and to run. A single Transformer beat the earlier ensembles on English-to-German.
>
> The last claim is about cost. Eight GPUs for 3.5 days is a modest budget for a model that sets a new record. [Part 6](part-6-results-and-impact.md) reads Table 2 of the paper, which compares the training cost of each model in floating-point operations.

> [!DEFINITION] BLEU
> A score from 0 to 100 for a machine translation. It counts the word sequences of 1, 2, 3 and 4 words in the output that also occur in a human translation. Outputs that are too short lose points. Take the output "the cat sat on mat" and the human reference "the cat sat on the mat". All 5 single words occur in the reference, and 3 of the 4 pairs occur ("on mat" does not). Higher BLEU means more overlap with the human translation.

> [!PAPER] · Abstract
> [![The last sentence of the abstract, with generalizes well and English constituency parsing highlighted](/img/papers/transformer/p1-abstract-4.png)](/img/papers/transformer/p1-abstract-4.png)
>
> **What it says:** "We show that the Transformer generalizes well to other tasks by applying it successfully to English constituency parsing both with large and limited training data."
>
> **What it means:**
>
> A new model that wins on one task can be a lucky fit for that task. So the paper tries a second task that is very different from translation. In **constituency parsing**, the input is a sentence and the output is its grammar tree. The tree shows which words form a phrase, and how the phrases nest.
>
> "Limited training data" is the hard test. Large models with few examples often memorise the examples and fail on new sentences. The paper reports that the Transformer did well in both settings, and [a later page](tr-parsing-and-what-came-next.md) reads the numbers. This sentence was an early hint that the design is general.

> [!DEFINITION] Constituency parsing
> The task of finding the grammar tree of a sentence. For "The cat sat on the mat", the tree groups "The cat" as a noun phrase and "on the mat" as a prepositional phrase. It then groups "sat on the mat" as the verb phrase. A model can write the tree as a sequence of brackets, so parsing is also a sequence transduction task.

## A released Transformer, translating one sentence

The paper's own weights are not on the public model hubs. So we use a released model with the same shapes as the paper's base model: Helsinki-NLP/opus-mt-en-de, a Transformer (MarianMT) that translates English into German. Our script loads it and translates one sentence:

```text
== 1. A released Transformer: Helsinki-NLP/opus-mt-en-de
encoder layers 6, decoder layers 6, d_model 512, heads 8, d_ff 2048, vocabulary 58,101
parameters: 74,410,496
English: The dog sat on the mat because it was tired.
source tokens (12): ['▁The', '▁dog', '▁sat', '▁on', '▁the', '▁mat', '▁because', '▁it', '▁was', '▁tired', '.', '</s>']
German : Der Hund saß auf der Matte, weil er müde war.
output tokens (15): ['<pad>', '▁Der', '▁Hund', '▁saß', '▁auf', '▁der', '▁Matt', 'e', ',', '▁weil', '▁er', '▁müde', '▁war', '.', '</s>']
```

Apart from the vocabulary, the shapes match the base model of the paper. It has 6 encoder layers and 6 decoder layers, with vectors of 512 numbers. It has 8 attention heads and 2,048 numbers inside each feed-forward layer. Later pages explain [the layers](part-2-the-architecture.md), [the heads](tr-multi-head-attention.md) and [the feed-forward network](tr-feed-forward-and-embeddings.md).

The English sentence becomes 12 tokens. The mark "▁" means "a new word starts here", and `</s>` marks the end of the sentence. The output list has 15 entries, because this model puts `<pad>` in front as a start signal. It wrote the other 14 itself.

The translation is correct, and one detail is worth a close look. In German, "Hund" (dog) is masculine and "Matte" (mat) is feminine. So "it" becomes "er" for the dog and "sie" for the mat. The model wrote "er". That fits "dog", six words earlier, and not the closer "mat". One sentence does not show how the model chose, but it shows the task.

A translation model must get many such links between distant words right.

This model is not the paper's model. Marian was trained later, on different data, with its own vocabulary. It shows the design and the shapes, not the paper's BLEU scores.

> [!TIP] Try it yourself
> Work out the two counts of BLEU for the output "the dog sat on a mat" and the human translation "the dog sat on the mat". How many single words match, and how many pairs of neighbours?
>
> <details><summary>Show the answer</summary>
>
> Five of the 6 words match ("a" does not). Of the 5 pairs, 3 match: "the dog", "dog sat" and "sat on". The pairs "on a" and "a mat" do not.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **The claim:** a translation model needs no recurrent layers and no convolutions. Attention alone can move all the information between words.
> - **An encoder reads, a decoder writes.** The decoder writes the output one token at a time.
> - **The results in the abstract:** 28.4 BLEU from English to German, over 2 BLEU better than the best before. English to French got 41.8 (the text of §6.1 says 41.0).
> - **A released model with the same shapes** has 74.4 million parameters. It wrote "er" for "it", the right word for the dog.

## Check yourself

<details><summary>The title says "all you need". What else is in the model?</summary>

Small feed-forward layers and some other pieces. But only attention moves information from one word to another.

</details>

<details><summary>Why does the paper also test grammar trees?</summary>

To show that the design is not a lucky fit for translation.

</details>

<details><summary>Why does a German translation show what the model did with "it"?</summary>

German must choose "er" for the dog or "sie" for the mat. The word that it writes shows which noun it linked.

</details>

**Next:** why was [reading one word at a time](tr-one-word-at-a-time.md) such a problem?

## The paper and the code

`tx_part1.py` loads the released model and translates the sentence.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) (NeurIPS 2017) · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

