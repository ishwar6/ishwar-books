---
title: "The Big Idea: Attention Is All You Need"
description: "Why the best translation models of 2016 were slow to train, and the claim that attention alone can replace them. We read the title, the abstract and the first two sections, and we run a released Transformer that translates English into German."
part: 1
covers: "Title, Abstract, §1, §2"
date: 2026-10-18
tags: [transformer, attention, machine-translation, recurrent-networks, nlp]
---

In June 2017, a team from Google put a short paper on arXiv. It described a translation model that reads a whole sentence in one step. The best models of the time read it one word after the other. The model is the **Transformer**, and its design now runs almost every large language model.

Each piece below shows the exact lines of the paper, then explains them.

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
> The title says that the helper can do the whole job. Remove the recurrent layers and the convolutions, keep attention, and the model gets better and faster. The rest of the paper is the evidence for this claim.
>
> The word "need" is also exact. The paper does not say that attention is the best part of a model. It says that the other parts are not necessary. The model still has small feed-forward layers and some other pieces (Part 2 shows all of them). But the only step that moves information between words is attention.

> [!DEFINITION] Attention
> A step in which one word vector looks at a set of other word vectors and takes a weighted average of them. The weights say how much each other word matters for this word. They are positive and add up to 1. The network computes the weights from the vectors themselves, so they change from sentence to sentence. [Part 3](part-3-attention.md) gives the exact equation.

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
> The first sentence describes the standard machine for this job in 2017. An **encoder** reads the input sentence and turns it into numbers. A **decoder** reads those numbers and writes the output sentence, one word at a time. Both halves were recurrent or convolutional networks. The [Background page](background-the-road-to-the-transformer.md) explains both kinds.
>
> The second sentence names the best version of that machine. Its decoder does not only get one summary of the input. At each output word, it looks back at all the input words and decides which ones matter now. That look-back is the attention step, and it came from translation research in 2014 and 2015.

> [!DEFINITION] Encoder and decoder
> The two halves of a translation model. The **encoder** reads the input sentence and makes one vector for each input word. The **decoder** uses those vectors to write the output sentence, one word at a time. Each new word depends on the input and on the words that the decoder already wrote.

> [!DEFINITION] Token
> One unit of text that a model reads or writes. It is often a whole word, but it can also be a piece of a word or a punctuation mark. Our translation model below splits "Matte" into the two tokens "Matt" and "e".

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
> "More parallelizable" is the reason for the speed. A recurrent network must finish word 1 before it can start word 2. Attention has no such order, so a GPU can process all the words of a sentence at the same time. The next section of this page shows why, and our run measures it.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="Before: two recurrent networks with attention as a bridge between them. The Transformer: attention is the material of both halves."><text class="sk-t sk-b" x="16" y="32" font-size="23" text-anchor="start">before</text><path class="sk-f0" d="M28 52L194 52Q206 52 206 64L206 136Q206 148 194 148L28 148Q16 148 16 136L16 64Q16 52 28 52Z"/><path class="sk-l0" d="M25.8 50.6 C63.1 53.4, 94.5 53.2, 192.3 50.6 M27.4 51.8 C85 53.8, 144.7 53.8, 193.9 51.2 M194 52 C201.1 50.6, 205.7 55.7, 206.5 65.7 M194.7 52.6 C204.4 51.5, 206.5 55.7, 206.7 66.2 M206 65.9 C206.8 88.1, 207.4 108.6, 205.6 138 M205.3 64.1 C204.7 83.8, 205.9 101.9, 206.4 136.9 M206 136 C204.6 143.7, 201.1 147.9, 192.7 150.2 M207.3 136.6 C204.9 142.7, 199.5 149, 191.7 145.7 M194.2 147.5 C134.4 150.1, 71.2 148.3, 30.2 149.3 M193 149 C154.2 147.3, 113.2 147.7, 29 147.8 M28 148 C21.6 149.8, 18 143.5, 14.3 134.6 M29.5 146.3 C20.5 150.1, 15 145.1, 18.3 137.2 M15.6 137.7 C18.1 110.4, 17.7 90.1, 16.4 65.3 M15.5 134.9 C15 108.6, 15.5 83, 16.3 64.6 M16 64 C16.7 57.7, 20.5 50.4, 29.3 50 M16.8 65.6 C17.5 55.3, 20.8 52.8, 29.6 53.7 M28 52 C28 52, 28 52, 28 52 M28 52 C28 52, 28 52, 28 52"/><text class="sk-t sk-b" x="111" y="94" font-size="20" text-anchor="middle">reader</text><text class="sk-t" x="111" y="119.6" font-size="20" text-anchor="middle">a loop</text><path class="sk-f0" d="M406 52L572 52Q584 52 584 64L584 136Q584 148 572 148L406 148Q394 148 394 136L394 64Q394 52 406 52Z"/><path class="sk-l0" d="M406.9 53.9 C438.6 49.9, 474.1 50.8, 571.6 53.3 M405.8 51 C468.1 50.5, 528.8 52.1, 572.4 50.9 M572 52 C581.8 50.1, 584 54.7, 584.9 62.5 M571.8 52.4 C578.8 53.2, 582.8 56.7, 585.1 65.4 M584.3 62.1 C582.9 81.7, 584.2 98.9, 582 138 M584.3 64.3 C584.2 80.3, 583.5 94.8, 583 135.9 M584 136 C584.7 142, 578.6 150.1, 570.8 147.7 M585.1 134.5 C585.3 144.3, 579.7 148.1, 571.9 150 M570.6 148.4 C507.7 147.2, 442.1 149, 408.2 149.7 M572.6 149 C526.7 148.3, 479.2 147.8, 406 147.9 M406 148 C400.1 147.9, 396 141.9, 395.5 134.1 M404.3 146.4 C398.9 149.3, 393.9 144.9, 392.6 134.8 M392.6 134.5 C393.8 115.7, 394.5 93.1, 394.8 65.8 M394.2 135.5 C393.8 115.4, 393.1 95.8, 393.9 63.2 M394 64 C395.1 53.8, 399.6 51.1, 404.6 51.9 M395.2 64.9 C395.4 54.1, 397.1 50.4, 406 51.5 M406 52 C406 52, 406 52, 406 52 M406 52 C406 52, 406 52, 406 52"/><text class="sk-t sk-b" x="489" y="94" font-size="20" text-anchor="middle">writer</text><text class="sk-t" x="489" y="119.6" font-size="20" text-anchor="middle">a loop</text><path class="sk-l1 sk-thick" d="M209.7 100.7 C246.8 98.7, 280.1 100.9, 388.9 99.5 M210.2 100.4 C279.8 99.5, 350.5 100.5, 388.9 100.9"/><path class="sk-l1" d="M387.4 99.9 C385.3 101.9, 383.7 102.9, 376.1 107.5 M388.2 99.9 C385.4 101, 383.2 102.6, 376.5 106.9"/><path class="sk-l1" d="M388.6 99.5 C385.9 99, 384.2 97.7, 376.6 93.4 M388.3 100.4 C385.7 98.9, 383.2 97.2, 376.7 93.4"/><text class="sk-t sk-c1 sk-b" x="300" y="84" font-size="20" text-anchor="middle">attention</text><text class="sk-t sk-cq" x="300" y="128" font-size="18" text-anchor="middle">only a bridge</text><path class="sk-l0 sk-dash" d="M16.1 188.7 C128.8 189.7, 242.9 190.2, 584.2 187.4 M15.7 188.1 C161.7 187.8, 307.1 187.4, 584 188"/><text class="sk-t sk-b" x="16" y="230" font-size="23" text-anchor="start">the Transformer</text><path class="sk-f1" d="M28 250L194 250Q206 250 206 262L206 334Q206 346 194 346L28 346Q16 346 16 334L16 262Q16 250 28 250Z"/><path class="sk-l1 sk-hatch" d="M19.3 252.6 C19.3 252.6, 19.3 252.6, 19.3 252.6 M19.3 252.6 C19.3 252.6, 19.3 252.6, 19.3 252.6 M19.4 268.6 C21.2 262.6, 23.7 259.9, 31.9 254.5 M18.2 266.8 C21.3 263.5, 23.8 259.6, 31 252.7 M18.1 282 C29.1 270, 35.6 264.7, 43.4 254.5 M18.6 279.3 C24.8 272.7, 31.8 265.2, 41.6 252.3 M18.3 292.7 C29.6 280.1, 43.2 267, 54 253.7 M19.6 294.4 C30.4 281.8, 40.8 269.1, 55.1 252.6 M18.3 308.7 C36.3 288.9, 52.5 268.7, 66.7 253.6 M17.9 307.1 C33.5 293.7, 45.8 277.1, 66.6 251.9 M20.5 319.3 C39.9 299.8, 58.2 276.7, 77.6 250.9 M18.4 321.6 C39.4 297.5, 60.7 271.9, 79.2 253.4 M18.7 336.7 C34.2 315.6, 53.9 295, 89.7 253.3 M19 335 C37.9 312.9, 56.3 290.9, 90.1 253.2 M23.8 342.5 C43.1 323.4, 59.3 305.5, 101 254.6 M24.5 343.7 C41.8 325.9, 58.3 306.4, 103.1 254.3 M34.2 343.7 C59.5 318.1, 82.2 295.1, 115.3 255 M36.6 343.6 C61.1 313.8, 86.4 285.7, 113.6 254 M49.2 341.6 C77 310.5, 102.9 278.3, 125.2 253.7 M46.8 343.6 C78.4 309.2, 109.3 274.9, 126.1 253.7 M58 343.6 C82.9 317.7, 107.7 287.9, 139.7 251.6 M60.5 343.8 C87.2 312.6, 112.2 284.1, 139.4 253.2 M72.8 343.2 C90.6 318.2, 113.7 294.2, 151.8 251.7 M72.1 343.9 C99.9 311.2, 127.7 278.3, 151.1 252.6 M83.5 342.5 C100.5 324.9, 117.9 307.1, 160.9 253.3 M83.5 344.3 C112.5 311.3, 141.5 277.2, 162.6 253.6 M96 343.1 C111.4 326, 130.9 305.1, 174.4 253.2 M95.1 342.7 C121.5 314.2, 145.1 287.1, 174.5 253.6 M105.4 341.5 C138.2 306.6, 167.9 272.3, 187.1 252.7 M107.8 342.8 C130.4 317.3, 154.9 291.8, 184.9 252.7 M117.3 341.5 C141 323, 157.7 298.5, 195.9 254.7 M119 343.1 C151.4 308, 181.4 272.9, 197.7 252.7 M132.4 342.4 C157 316.8, 180.1 287.6, 201.5 261.6 M132.1 343.6 C152.4 318.9, 174 294.4, 203.1 260 M143 345.8 C158.8 324.7, 171.7 306.9, 203 273.5 M142.1 344.8 C157.3 327.8, 170.2 309.9, 203.3 273.9 M156.1 344 C170.6 326.1, 182.2 311.5, 203.3 286.4 M155.4 344.1 C166.4 332, 177.9 318.6, 204 287.7 M168.7 344.7 C172.6 337.1, 181.1 327, 201.4 300.4 M167.8 343 C176.3 332.6, 184.7 322.5, 202 302.9 M177.6 345.6 C187 337.3, 190.1 329.6, 204.8 313.8 M179.5 343.7 C184.5 337.1, 190 329.2, 203.2 314.7 M189.4 342.5 C195 339.6, 197 334.6, 202.6 327.6 M190.2 343.5 C193.8 339, 199.7 334.6, 202.8 329.3"/><path class="sk-l1" d="M25.8 249.4 C62.9 248.5, 92.4 252.3, 192.8 249.4 M27.9 250.8 C76.7 252.5, 127.5 252.6, 195 249.5 M194 250 C202.4 249.5, 207.7 255.5, 204.8 263.2 M193.1 249 C204.3 251.5, 204.5 255.8, 204.8 263.9 M208.1 263.6 C204.5 279.1, 205.7 291.4, 207.4 335.9 M205.6 261.1 C205.4 286.1, 205.7 310.1, 205.6 334.7 M206 334 C205.5 343.5, 202.3 348, 193.5 348.2 M206.3 333.1 C206.3 341.9, 199.5 345.6, 191.9 343.9 M192.1 347.2 C139 345.7, 83.5 346.7, 30.1 346.3 M193.1 346.9 C146.6 347.9, 99.9 346.5, 28.9 346.7 M28 346 C21 347.5, 17.8 343.2, 14.9 333.4 M28.8 344.8 C18.5 347.6, 16.5 341.7, 18.1 333.8 M17.3 335.2 C18.9 313.7, 18.1 297.6, 14.7 262.4 M16.1 332.9 C16.1 309.1, 14.9 284.5, 15.5 262.1 M16 262 C15.2 255.2, 18.9 249, 28.4 248.1 M15.4 263 C16.5 255.1, 19.1 249.2, 28.6 250.9 M28 250 C28 250, 28 250, 28 250 M28 250 C28 250, 28 250, 28 250"/><text class="sk-t sk-b" x="111" y="292" font-size="20" text-anchor="middle">reader</text><text class="sk-t" x="111" y="317.6" font-size="20" text-anchor="middle">attention</text><path class="sk-f1" d="M406 250L572 250Q584 250 584 262L584 334Q584 346 572 346L406 346Q394 346 394 334L394 262Q394 250 406 250Z"/><path class="sk-l1 sk-hatch" d="M397.3 252.6 C397.3 252.6, 397.3 252.6, 397.3 252.6 M397.3 252.6 C397.3 252.6, 397.3 252.6, 397.3 252.6 M398.1 267.3 C400 261.7, 405.3 257.3, 408.6 252.2 M396.8 267.4 C400.8 260.8, 406.6 257.5, 408.7 253.1 M397 280.6 C405.2 268.9, 415.4 259.7, 422.9 254.7 M396.7 279.5 C402.9 273.5, 409.7 266.1, 420 253.6 M398.3 293.8 C406.6 282.2, 419.4 269.2, 432.2 254.4 M396.7 294.9 C405.3 283.7, 416 273.8, 432.5 251.9 M399 306.5 C412.8 287.5, 429.9 269.7, 446.4 254.8 M397.5 307.1 C414.8 287.9, 435.3 265.9, 443.9 252.8 M398.7 322.1 C412.9 302.5, 433.5 279.2, 458.8 252 M397.4 320.9 C420.2 294.9, 441.2 270.4, 457.3 252.7 M398.1 337.2 C412.9 317.3, 427.5 301.6, 466.2 252.2 M396.4 334.5 C415.8 311.9, 436.5 287.5, 467.6 252.6 M403.2 342 C418.4 323.7, 439.1 304.8, 480.6 251.4 M402.3 344.6 C432.8 308.9, 464.4 273.8, 481.2 253.6 M415.7 345.4 C433.8 324.9, 449.7 301.3, 492.1 251.6 M413.6 343.1 C435.9 316.7, 460.8 287.9, 492.6 252.9 M425.4 345.3 C446.6 323.4, 461.2 302.2, 503.4 254.5 M425 344 C449.2 316.2, 474.3 288.5, 503.7 253.1 M436.1 345.3 C467 309.3, 494.9 276.6, 517.9 251.7 M437.1 343.1 C464.9 312.3, 490.6 280.9, 517.3 252.2 M451 344.6 C465.8 323.3, 485.1 301, 527.3 252.3 M448.4 343.6 C465.7 324.3, 483.1 303.8, 529.4 253.3 M463.3 344.7 C487.9 316.2, 511.8 283.8, 539.5 255 M461.9 344.2 C485 315.2, 508.5 288.8, 540.2 253 M471.4 343.7 C503.2 310.2, 532.4 273.2, 550.8 251.2 M472.7 343 C502.2 312.2, 528.2 279.4, 551.4 252.1 M487.2 342.8 C515.2 309, 546.3 272.7, 562.6 253.7 M485.2 343.3 C503.1 321.5, 521.4 301.1, 565 252.3 M497.7 345.6 C524.8 310.5, 553.8 275.5, 574.9 250.9 M497.3 342.5 C520.4 317.9, 543.3 291.4, 576.3 253.4 M509.6 341.3 C535.7 316.8, 559.7 285.4, 581.4 262.6 M509.1 343.3 C535.8 311, 561.7 279.8, 581.9 261.5 M520.4 343.3 C541.8 317.4, 563.5 296.2, 582.3 273 M521.6 344.6 C539 322.3, 558 299.4, 580.4 274.1 M534.7 343.6 C544.2 330.8, 553.7 322.9, 579.2 286.1 M533 343.1 C549.1 324.3, 565.7 305.6, 580.6 288 M544.9 341.7 C553.2 333.3, 563 324.8, 581.2 300.4 M545.6 343.5 C554.2 334.1, 563 323.4, 580.3 301.1 M556.5 342.6 C562.1 338.6, 566.8 328.9, 579.4 316.2 M556.8 342.7 C564.3 334.5, 572.5 324.5, 580.4 316.7 M567.6 342.7 C572.3 338.3, 579.4 332.4, 583.1 327.7 M569.7 344.4 C571.3 340.3, 574.4 336.8, 580.3 328.2"/><path class="sk-l1" d="M405.7 251.6 C440.2 250.1, 473.6 247.6, 573.4 250.3 M406.7 249.2 C462.7 250.2, 519.8 251.2, 571.7 248.9 M572 250 C581.4 248.4, 581.8 253.5, 583.6 261.1 M573.9 248.5 C580.1 249.9, 584.1 252.9, 583.7 262.3 M582.3 260.3 C583 280.8, 585.6 300.7, 582.2 335.8 M583.4 261.5 C582.3 279.1, 583.1 295.9, 583.1 334.9 M584 334 C583.1 340.3, 579.4 347.9, 571.8 347.5 M584.1 333.3 C584 340.1, 581.9 343.7, 574.3 347.5 M571.4 344.6 C507.6 348.8, 447.3 348, 408.1 347.3 M572.1 346.9 C513.5 347.7, 453.9 346.7, 404.9 347 M406 346 C400.1 348, 395.8 339.9, 394.9 332.4 M404.7 344.9 C397.3 346.1, 396.3 341.3, 393.8 334.2 M393.3 333.2 C392.3 305.6, 393.8 279.1, 393.4 263.4 M393.3 334.2 C393.4 308.4, 394.2 281.4, 394.9 261.6 M394 262 C394 251.9, 398.9 250.4, 405.5 251.9 M394.3 261.6 C394.2 252.8, 398.8 249.4, 408.5 251.4 M406 250 C406 250, 406 250, 406 250 M406 250 C406 250, 406 250, 406 250"/><text class="sk-t sk-b" x="489" y="292" font-size="20" text-anchor="middle">writer</text><text class="sk-t" x="489" y="317.6" font-size="20" text-anchor="middle">attention</text><path class="sk-l1 sk-thick" d="M208.4 298.4 C244 299.1, 279.6 297.7, 386.4 296.5 M211.1 298.5 C274 299.4, 338.6 299.7, 388.1 298.9"/><path class="sk-l1" d="M388.6 297.7 C385.9 299, 383.5 300.3, 376.7 305.1 M387.7 297.9 C384.1 300.5, 379.7 303, 377.1 304.9"/><path class="sk-l1" d="M388.1 297.3 C386.5 295.9, 384.1 295, 377.2 291.1 M387.9 297.6 C385.9 296.4, 383.3 295.5, 377.2 291.4"/><text class="sk-t sk-c1 sk-b" x="300" y="282" font-size="20" text-anchor="middle">attention</text><text class="sk-t" x="300" y="384" font-size="20" text-anchor="middle">No loop. Attention is the whole building.</text></svg><figcaption>In short: attention was a bridge between two loops. The Transformer builds both halves from attention.</figcaption></figure>

> [!DEFINITION] Parallel computation
> Work that a computer can do at the same time on many cores, because no piece of the work waits for another piece. A GPU has thousands of small cores. It is fast only when the work can be split in this way. Work in which each step needs the result of the step before it is **sequential**: more cores do not make it faster.

> [!PAPER] · Abstract
> [![The results sentences of the abstract, with 28.4 BLEU, by over 2 BLEU, 41.8, 3.5 days on eight GPUs and small fraction of the training costs highlighted](/img/papers/transformer/p1-abstract-3.png)](/img/papers/transformer/p1-abstract-3.png)
>
> **What it says:** the model gets "28.4 BLEU on the WMT 2014 English-to-German translation task", better than the best earlier results, "including ensembles, by over 2 BLEU". On English-to-French, it gets "41.8 after training for 3.5 days on eight GPUs, a small fraction of the training costs of the best models from the literature".
>
> **What it means:**
>
> **BLEU** is the score that translation research uses (the yellow box below explains it). WMT 2014 is a public competition with fixed training data and fixed test sentences, so all teams measure on the same sentences. A gain of 2 BLEU on a mature benchmark is a large step.
>
> The word "ensembles" matters. An **ensemble** is several models that vote on each translation. Ensembles score higher than one model, but they cost several times more to train and to run. A single Transformer beat the earlier ensembles on English-to-German.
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
> "Limited training data" is the hard test. Large models with few examples often memorise the examples and fail on new sentences. The paper reports that the Transformer did well in both settings. Part 6 reads the numbers. This sentence was the first hint that the design is general, and the years after 2017 confirmed it.

> [!DEFINITION] Constituency parsing
> The task of finding the grammar tree of a sentence. For "The cat sat on the mat", the tree groups "The cat" as a noun phrase and "on the mat" as a prepositional phrase. It then groups "sat on the mat" as the verb phrase. A model can write the tree as a sequence of brackets, so parsing is also a sequence transduction task.

### A released Transformer, translating one sentence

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

The shapes match the base model of the paper. It has 6 encoder layers and 6 decoder layers, with vectors of 512 numbers. It has 8 attention heads and 2,048 numbers inside each feed-forward layer. Part 2 explains each of these numbers. The English sentence becomes 12 tokens. The mark "▁" means "a space comes before this token", and `</s>` marks the end of the sentence.

The translation is correct, and one detail shows real understanding. In German, "Hund" (dog) is masculine and "Matte" (mat) is feminine. So "it" becomes "er" for the dog and "sie" for the mat. The model wrote "er": it linked "it" with "dog", six words earlier, and not with the closer "mat". This kind of link between distant words is what the rest of this page is about.

This model is not the paper's model. Marian was trained later, on different data, with its own vocabulary. It shows the design and the shapes, not the paper's BLEU scores.

## The problem with recurrence {§1}

> [!PAPER] · §1
> [![The first paragraph of the Introduction, with recurrent neural networks, long short-term memory, gated recurrent and language modeling and machine translation highlighted](/img/papers/transformer/p1-intro-1.png)](/img/papers/transformer/p1-intro-1.png)
>
> **What it says:** "Recurrent neural networks, long short-term memory [13] and gated recurrent [7] neural networks in particular, have been firmly established as state of the art approaches in sequence modeling and transduction problems such as language modeling and machine translation."
>
> **What it means:**
>
> The introduction starts with the opponent. In 2017, the recurrent network was the standard tool for text. The **LSTM** (1997) and the **GRU** (2014) are improved recurrent networks that remember information over more words. Google's own translation service used a large LSTM model in 2016.
>
> "Firmly established" tells you how big the claim of the title is. The paper does not attack a weak method. It attacks the method that every strong system of the time used. To replace it, the new model must be better on the same tasks, and the paper must show it with numbers.

> [!DEFINITION] Recurrent neural network (RNN)
> A network that reads a sequence one element at a time. It keeps a vector called the **hidden state**, its memory of everything that it has read. At each step, it combines the old hidden state with the new word and makes the next hidden state. The **LSTM** and the **GRU** are recurrent networks with gates: small learned switches that decide what to keep and what to forget.

> [!PAPER] · §1
> [![The second paragraph of the Introduction, with the hidden states h_t as a function of h_(t-1) and the input for position t, the sequential nature that precludes parallelization within training examples, and the fundamental constraint of sequential computation highlighted](/img/papers/transformer/p1-intro-2.png)](/img/papers/transformer/p1-intro-2.png)
>
> **What it says:** recurrent models "generate a sequence of hidden states $$h_t$$, as a function of the previous hidden state $$h_{t-1}$$ and the input for position $$t$$". "This inherently sequential nature precludes parallelization within training examples." Tricks have made recurrent models faster, but "the fundamental constraint of sequential computation, however, remains."
>
> **What it means:**
>
> This paragraph is the heart of the paper's argument. Think of a line of people who pass a message by whispering. Person 5 cannot start before person 4 finishes. A hundred people in the line need a hundred turns, and more people do not shorten the line.
>
> A recurrent network is that line. To compute the state of word 5, it needs the state of word 4. So a sentence of 50 words needs 50 steps, one after the other, even on a GPU with thousands of cores. "Within training examples" is the exact point. The GPU can still work on many sentences at the same time, but not on the words of one sentence.
>
> Why not just process more sentences at the same time? The paper answers: "memory constraints limit batching across examples". Each sentence in a batch needs memory for all its hidden states. Long sentences fill the memory of the GPU quickly. So the number of sentences in a batch is limited, and the GPU waits.

> [!DEFINITION] Batch
> A group of training examples that the network processes together, in one pass. A GPU is fast with large batches, because it can work on all the examples at the same time. The size of a batch is limited by the memory of the GPU.

The paper writes the recurrence in words. In symbols, it is this:

$$
h_t = f(h_{t-1},\, x_t)
$$

Read it from left to right. $$h_t$$ is the hidden state after word $$t$$, a vector. $$h_{t-1}$$ is the hidden state after the word before. $$x_t$$ is the vector of word $$t$$. $$f$$ is a function with learned weights, the same function at every step. The arrow of time is inside the formula: you cannot compute $$h_t$$ before you have $$h_{t-1}$$.

The most basic recurrent network uses this $$f$$:

$$
h_t = \tanh\left(W h_{t-1} + U x_t\right)
$$

Here $$W$$ and $$U$$ are learned matrices, and $$\tanh$$ squeezes each number into the range from -1 to 1. To see the problem with long sentences, shrink everything to one number. Let $$W = 0.5$$, $$U = 1$$ and $$h_0 = 0$$. The first word has the value 1, and every later word has the value 0. Our script follows the trace of the first word:

```text
== 2. The recurrence h_t = tanh(w * h_(t-1) + u * x_t), with w = 0.5, u = 1.0, h_0 = 0
  t=1: x=1  h = tanh(0.5 x 0.0000 + 1.0 x 1) = tanh(1.0000) = 0.7616
  t=2: x=0  h = tanh(0.5 x 0.7616 + 1.0 x 0) = tanh(0.3808) = 0.3634
  t=3: x=0  h = tanh(0.5 x 0.3634 + 1.0 x 0) = tanh(0.1817) = 0.1797
  t=4: x=0  h = tanh(0.5 x 0.1797 + 1.0 x 0) = tanh(0.0899) = 0.0896
  t=5: x=0  h = tanh(0.5 x 0.0896 + 1.0 x 0) = tanh(0.0448) = 0.0448
  t=6: x=0  h = tanh(0.5 x 0.0448 + 1.0 x 0) = tanh(0.0224) = 0.0224
  the trace of word 1 shrinks by about half at each step: it must pass through every later state
```

Check the first line by hand: $$0.5 \times 0 + 1 \times 1 = 1$$, and $$\tanh(1) = 0.7616$$. At each later step, the old value is multiplied by 0.5, so the trace of word 1 halves. After five more words, only 0.0224 is left. Real networks have learned weights and gates, and the LSTM was designed to slow this fading. But two facts stay: word 1 reaches word 6 only through all the states between them, and the six steps must run in order.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tf_turns"></div><figcaption>Time runs into the picture. The recurrent network builds its six states in six turns, and the trace of word 1 shrinks from 0.7616 to 0.0224. Self-attention makes all six new vectors in one turn. Switch between the two and compare the depth.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 720 452" role="img" aria-label="Two diagrams. Top: a recurrent network reads six words one at a time, and each state h1 to h6 waits for the one before it. Bottom: self-attention computes six new word vectors at once, each one reading all six words."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">A recurrent network: one state after the other</text><rect class="box" x="60.0" y="120.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="97.0" y="139.5" text-anchor="middle">The</text><rect class="box-1" x="60.0" y="62.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="97.0" y="81.5" text-anchor="middle">h1</text><line class="edge" x1="97.0" y1="120.0" x2="97.0" y2="94.0" marker-end="url(#ah)"/><rect class="box" x="160.0" y="120.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="197.0" y="139.5" text-anchor="middle">cat</text><rect class="box-1" x="160.0" y="62.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="197.0" y="81.5" text-anchor="middle">h2</text><line class="edge" x1="197.0" y1="120.0" x2="197.0" y2="94.0" marker-end="url(#ah)"/><line class="path" x1="134.0" y1="77.0" x2="158.0" y2="77.0" marker-end="url(#ah-on)"/><rect class="box" x="260.0" y="120.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="297.0" y="139.5" text-anchor="middle">sat</text><rect class="box-1" x="260.0" y="62.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="297.0" y="81.5" text-anchor="middle">h3</text><line class="edge" x1="297.0" y1="120.0" x2="297.0" y2="94.0" marker-end="url(#ah)"/><line class="path" x1="234.0" y1="77.0" x2="258.0" y2="77.0" marker-end="url(#ah-on)"/><rect class="box" x="360.0" y="120.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="397.0" y="139.5" text-anchor="middle">on</text><rect class="box-1" x="360.0" y="62.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="397.0" y="81.5" text-anchor="middle">h4</text><line class="edge" x1="397.0" y1="120.0" x2="397.0" y2="94.0" marker-end="url(#ah)"/><line class="path" x1="334.0" y1="77.0" x2="358.0" y2="77.0" marker-end="url(#ah-on)"/><rect class="box" x="460.0" y="120.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="497.0" y="139.5" text-anchor="middle">the</text><rect class="box-1" x="460.0" y="62.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="497.0" y="81.5" text-anchor="middle">h5</text><line class="edge" x1="497.0" y1="120.0" x2="497.0" y2="94.0" marker-end="url(#ah)"/><line class="path" x1="434.0" y1="77.0" x2="458.0" y2="77.0" marker-end="url(#ah-on)"/><rect class="box" x="560.0" y="120.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="597.0" y="139.5" text-anchor="middle">mat</text><rect class="box-on" x="560.0" y="62.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="597.0" y="81.5" text-anchor="middle">h6</text><line class="edge" x1="597.0" y1="120.0" x2="597.0" y2="94.0" marker-end="url(#ah)"/><line class="path" x1="534.0" y1="77.0" x2="558.0" y2="77.0" marker-end="url(#ah-on)"/><text class="t-note" x="20.0" y="178.0" text-anchor="start">Step t must wait for step t - 1. The word "The" reaches h6 through 5 later states.</text><text class="t-title" x="20.0" y="230.0" text-anchor="start">Self-attention: every word looks at every word in one step</text><rect class="box" x="60.0" y="380.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="97.0" y="399.5" text-anchor="middle">The</text><rect class="box-1" x="60.0" y="264.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="97.0" y="283.5" text-anchor="middle">The'</text><rect class="box" x="160.0" y="380.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="197.0" y="399.5" text-anchor="middle">cat</text><rect class="box-1" x="160.0" y="264.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="197.0" y="283.5" text-anchor="middle">cat'</text><rect class="box" x="260.0" y="380.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="297.0" y="399.5" text-anchor="middle">sat</text><rect class="box-1" x="260.0" y="264.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="297.0" y="283.5" text-anchor="middle">sat'</text><rect class="box" x="360.0" y="380.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="397.0" y="399.5" text-anchor="middle">on</text><rect class="box-1" x="360.0" y="264.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="397.0" y="283.5" text-anchor="middle">on'</text><rect class="box" x="460.0" y="380.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="497.0" y="399.5" text-anchor="middle">the</text><rect class="box-1" x="460.0" y="264.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="497.0" y="283.5" text-anchor="middle">the'</text><rect class="box" x="560.0" y="380.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="597.0" y="399.5" text-anchor="middle">mat</text><rect class="box-on" x="560.0" y="264.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="597.0" y="283.5" text-anchor="middle">mat'</text><line class="path" x1="97.0" y1="380.0" x2="597.0" y2="296.0" marker-end="url(#ah-on)"/><line class="path" x1="197.0" y1="380.0" x2="597.0" y2="296.0" marker-end="url(#ah-on)"/><line class="path" x1="297.0" y1="380.0" x2="597.0" y2="296.0" marker-end="url(#ah-on)"/><line class="path" x1="397.0" y1="380.0" x2="597.0" y2="296.0" marker-end="url(#ah-on)"/><line class="path" x1="497.0" y1="380.0" x2="597.0" y2="296.0" marker-end="url(#ah-on)"/><line class="path" x1="597.0" y1="380.0" x2="597.0" y2="296.0" marker-end="url(#ah-on)"/><line class="edge" x1="97.0" y1="380.0" x2="97.0" y2="296.0"/><line class="edge" x1="197.0" y1="380.0" x2="97.0" y2="296.0"/><line class="edge" x1="297.0" y1="380.0" x2="97.0" y2="296.0"/><line class="edge" x1="397.0" y1="380.0" x2="97.0" y2="296.0"/><line class="edge" x1="497.0" y1="380.0" x2="97.0" y2="296.0"/><line class="edge" x1="597.0" y1="380.0" x2="97.0" y2="296.0"/><line class="edge" x1="97.0" y1="380.0" x2="197.0" y2="296.0"/><line class="edge" x1="197.0" y1="380.0" x2="197.0" y2="296.0"/><line class="edge" x1="297.0" y1="380.0" x2="197.0" y2="296.0"/><line class="edge" x1="397.0" y1="380.0" x2="197.0" y2="296.0"/><line class="edge" x1="497.0" y1="380.0" x2="197.0" y2="296.0"/><line class="edge" x1="597.0" y1="380.0" x2="197.0" y2="296.0"/><line class="edge" x1="97.0" y1="380.0" x2="297.0" y2="296.0"/><line class="edge" x1="197.0" y1="380.0" x2="297.0" y2="296.0"/><line class="edge" x1="297.0" y1="380.0" x2="297.0" y2="296.0"/><line class="edge" x1="397.0" y1="380.0" x2="297.0" y2="296.0"/><line class="edge" x1="497.0" y1="380.0" x2="297.0" y2="296.0"/><line class="edge" x1="597.0" y1="380.0" x2="297.0" y2="296.0"/><line class="edge" x1="97.0" y1="380.0" x2="397.0" y2="296.0"/><line class="edge" x1="197.0" y1="380.0" x2="397.0" y2="296.0"/><line class="edge" x1="297.0" y1="380.0" x2="397.0" y2="296.0"/><line class="edge" x1="397.0" y1="380.0" x2="397.0" y2="296.0"/><line class="edge" x1="497.0" y1="380.0" x2="397.0" y2="296.0"/><line class="edge" x1="597.0" y1="380.0" x2="397.0" y2="296.0"/><line class="edge" x1="97.0" y1="380.0" x2="497.0" y2="296.0"/><line class="edge" x1="197.0" y1="380.0" x2="497.0" y2="296.0"/><line class="edge" x1="297.0" y1="380.0" x2="497.0" y2="296.0"/><line class="edge" x1="397.0" y1="380.0" x2="497.0" y2="296.0"/><line class="edge" x1="497.0" y1="380.0" x2="497.0" y2="296.0"/><line class="edge" x1="597.0" y1="380.0" x2="497.0" y2="296.0"/><text class="t-note" x="20.0" y="438.0" text-anchor="start">All six outputs are computed together. "The" reaches the new "mat" in one step.</text></svg><figcaption>Top: a recurrent network computes the states h1 to h6 one after the other, so the first word reaches h6 only through five later states. Bottom: self-attention computes six new vectors together, and each one reads all six words directly. The highlighted lines show the six links of the last word.</figcaption></figure>

### The loop and the matrix product, in code

The figure is the whole argument of §1, and it fits in two short functions. The first is a recurrent layer, our **Method 1**. Read the `for` line: step `t` uses `h`, and `h` is the result of step `t - 1`. There is no way to start step 5 before step 4 is done.

```python
def rnn_layer(X, W, U, b):
    """Method 1: a recurrent layer. X is (batch, n, d). Step t cannot start before step t - 1 ends."""
    B, n, d = X.shape
    h = torch.zeros(B, d)                               # h_0
    states = []
    for t in range(n):                                  # n steps, one after the other
        h = torch.tanh(X[:, t] @ W.T + h @ U.T + b)     # (B, d): needs the h of the step before
        states.append(h)
    return torch.stack(states, 1)                       # (B, n, d)
```

The second is self-attention in its most basic form, with no learned weights: each word is its own query, key and value. [Part 3](part-3-attention.md) adds the learned matrices and the heads. Here we only need the shape of the computation. There is no loop over words. One matrix product compares every word with every word, a softmax turns each row into weights, and a second product mixes the words.

```python
def attention_layer(X):
    """Method 1: self-attention with no learned weights, Q = K = V = X. All n rows in one go."""
    d = X.shape[-1]
    scores = X @ X.transpose(1, 2) / math.sqrt(d)      # (B, n, n): every word against every word
    weights = torch.softmax(scores, dim=-1)             # each row adds up to 1
    return weights @ X                                  # (B, n, d): a weighted mix for every word at once
```

Follow the shapes for a batch of 32 sentences of 12 words, each word a vector of 512 numbers. `X` has the shape (32, 12, 512). `X.transpose(1, 2)` swaps the last two axes, so it has the shape (32, 512, 12). Their product has the shape (32, 12, 12): for each sentence, a table of 12 × 12 scores. The division by $$\sqrt{d}$$ keeps the scores in a useful range; Part 3 explains it.

Our **Method 2** is the library: `nn.RNN` for the loop, with the same weights, and `F.scaled_dot_product_attention`, the attention function that PyTorch ships. We also run two small tests. First, we compute row 7 of the attention output alone. Second, we change only word 3 and measure how much each output moves.

```python
# Each attention row needs only X, not the other outputs: compute row 7 alone.
with torch.no_grad():
    row7 = torch.softmax(X[:, 7:8] @ X.transpose(1, 2) / math.sqrt(d), -1) @ X     # (B, 1, d)
log(f'  attention row 7 computed alone, from X only: max |row 7 alone - row 7 of the full product| = {diff(row7[:, 0], A_ours[:, 7]):.1e}')

# Change word 3 only, and see which outputs move. Small word vectors keep the attention weights spread out.
with torch.no_grad():
    Xs = 0.05 * torch.randn(B, n, d)                    # (B, 12, 512)
    Xs2 = Xs.clone(); Xs2[:, 3] += 0.05                 # the same sentence, word 3 changed
    move_rnn = (rnn_layer(Xs2, W, U, b) - rnn_layer(Xs, W, U, b)).abs().amax(dim=(0, 2))   # (12,): one number per output
    move_att = (attention_layer(Xs2) - attention_layer(Xs)).abs().amax(dim=(0, 2))
```

```text
== 1. Sequential against parallel (width d = 512, batch 32)
  X (32, 12, 512)
  RNN loop: 12 steps in order -> (32, 12, 512); max |ours - nn.RNN| = 8.3e-07
  attention: 1 product X X^T (32, 12, 12), softmax, 1 product with X -> (32, 12, 512); max |ours - F.scaled_dot_product_attention| = 1.2e-07
  attention row 7 computed alone, from X only: max |row 7 alone - row 7 of the full product| = 0.0e+00
  change word 3 only; largest change of each output 0..11:
    RNN       0.000 0.000 0.000 0.089 0.053 0.031 0.016 0.013 0.005 0.003 0.002 0.001
    attention 0.004 0.004 0.004 0.006 0.004 0.004 0.004 0.004 0.004 0.004 0.004 0.004
```

Both of our functions agree with the library to less than one millionth. Now read the last four lines, because they are the point of §1.

Row 7 of attention, computed alone, is exactly row 7 of the full product. It needs only the inputs `X`, not any other output. So the 12 rows can go to 12 groups of GPU cores at the same time. The RNN has no such row: $$h_7$$ needs $$h_6$$, which needs $$h_5$$, and so on.

The change test shows the two kinds of path. In the RNN, outputs 0 to 2 do not move at all, because they were computed before word 3. Output 3 moves by 0.089, and then the change fades along the chain: 0.053, 0.031, and only 0.001 at output 11. That is the fading trace of the [Background](background-the-road-to-the-transformer.md) page, in a real layer of 512 numbers.

In attention, every output moves, even outputs 0, 1 and 2, which come before word 3. The change reaches output 11 as strongly as output 0, because each output reads word 3 directly, in one step. Output 3 moves a little more, because word 3 is also its own query.

A learner often reads "parallel" as "no dependencies at all". That is wrong. Each attention output depends on every input word, as the second row shows. What attention removes is the dependence of one *output* on another *output*. All the inputs are known at the start, so all the outputs can start at once.

How long does each take on a laptop CPU? The script times all four versions, with 16, 64 and 256 words:

```python
def fastest(f, k=10):
    f()
    best = 1e9
    for _ in range(k):
        t0 = time.perf_counter(); f(); best = min(best, time.perf_counter() - t0)
    return best * 1000
```

```text
   time on the CPU (4 threads), forward pass only, fastest of 10 runs, random weights
     n  steps in order  our loop ms  nn.RNN ms  our attention ms  SDPA ms
    16         16 vs 1          2.1        1.8               0.3      0.1
    64         64 vs 1          9.0        7.4               0.7      0.5
   256        256 vs 1         51.9       38.2               7.9      4.3
```

We take the fastest of 10 runs, because a slow run usually means that the computer did something else at that moment. The library's `nn.RNN` is faster than our loop, because its loop is written in C++. But it still takes 256 steps in order for 256 words. Our attention and the library's SDPA (scaled dot-product attention) take one step of matrix products at every length.

Keep the warnings in mind. These are untrained layers with no learned query, key and value matrices, on a CPU with 4 threads. The times change from run to run. And attention's work grows with $$n^2$$: at 256 words, the score table has 256 × 256 entries for each sentence. The next table shows what happens on a GPU and at 1,024 words.

### Real layers on a laptop GPU

How much does the order cost with real layers on a GPU? We timed one GRU layer and one self-attention layer, both with vectors of 512 numbers, on batches of 32 random sentences. The **GRU** is a recurrent layer with gates, a lighter cousin of the LSTM. The attention layer is PyTorch's `nn.MultiheadAttention`, with learned matrices and 8 heads. The script `tx_part1.py` also writes the GRU as the loop that it is:

```python
def gru_loop(x):
    """The GRU of §1, written as the loop that it is: step t needs h_(t-1)."""
    cell = torch.nn.GRUCell(d, d)
    cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh = gru.weight_ih_l0, gru.weight_hh_l0, gru.bias_ih_l0, gru.bias_hh_l0
    h = torch.zeros(x.shape[0], d)
    for t in range(x.shape[1]):
        h = cell(x[:, t], h)
    return h
```

The cell gets the weights of the full GRU layer, and the `for` loop takes one word per step. The output:

```text
== 3. One GRU layer (a loop over the words) against one self-attention layer (all words at once)
   width 512, batch 32, device mps (Apple M5 Pro laptop GPU), forward pass only, fastest of 20 runs
 words n  GRU steps   GRU ms  attention steps  attention ms  GRU / attention
      16         16      2.3                1           0.7             3.3x
      64         64      6.8                1           2.0             3.4x
     256        256     18.4                1           4.8             3.8x
    1024       1024     75.5                1          39.1             1.9x
check: the library GRU equals our step-by-step loop, max difference 3.3e-07
```

The GRU needs $$n$$ steps in order; the attention layer needs one. On our laptop GPU, the attention layer was 1.9 to 3.8 times faster at every length.

The last line checks that the library GRU is the loop that we wrote by hand. The two results differ by less than one part in a million.

This table needs two warnings. First, attention is not free. Each word compares itself with every other word, so the work grows with $$n^2$$, and the gap gets smaller at 1,024 words. [Part 4](part-4-why-self-attention.md) counts this cost exactly.

Second, these are single layers with random weights, timed on a laptop while other jobs ran. The ratio jumps from run to run. The table shows the shape of the problem, not the paper's training speed-up.

### Training is parallel, writing is not

There is a subtle point that the abstract does not say. The Transformer's decoder still writes a translation one token at a time, because each new word depends on the words before it. The parallel speed-up is in **training**. During training, the correct German sentence is known in advance, so the model can predict every position at the same time. This trick is **teacher forcing**.

<figure class="fig sketch"><svg viewBox="0 0 600 470" role="img" aria-label="In training, the correct sentence is known, so one call predicts every word. In writing, each word needs its own call."><text class="sk-t sk-c3 sk-b" x="16" y="30" font-size="23" text-anchor="start">training: one call</text><text class="sk-t sk-cq" x="584" y="30" font-size="18" text-anchor="end">the answer is known</text><path class="sk-f3" d="M28 104L572 104Q584 104 584 116L584 140Q584 152 572 152L28 152Q16 152 16 140L16 116Q16 104 28 104Z"/><path class="sk-l3 sk-hatch" d="M19.2 106.8 C19.2 106.8, 19.2 106.8, 19.2 106.8 M19.2 106.8 C19.2 106.8, 19.2 106.8, 19.2 106.8 M17.1 122.6 C24 117.2, 26.8 114.3, 32.6 106.7 M18 121.1 C22.4 117.7, 25.8 114.4, 30.3 107 M19.8 136.1 C29.2 125.9, 38 113.6, 43.3 108 M18.2 135.1 C24.5 126.6, 32 118.8, 42.7 107.2 M17.3 147.3 C30.2 136.6, 43.1 122.9, 53.2 105.5 M18.4 148.5 C29.5 135.4, 40.6 124.9, 54.7 106.8 M30.3 148 C38.2 138.4, 44.3 129, 66 108.8 M30.9 148.3 C43.8 135.1, 57.4 119.2, 66.4 107.9 M42.7 147.7 C51.2 138.1, 62 127.5, 76.7 106.2 M42.4 149.1 C54.4 134.2, 66.9 120.6, 78.9 107.6 M54.4 148.6 C63.7 135, 74.5 120.9, 90.1 105.3 M54 149.7 C63.1 139.2, 70.7 129.5, 90 106 M65.9 150 C70.9 140.1, 82.5 130.9, 100.8 109.4 M64.8 148.7 C75 138.5, 82.8 127.9, 102.6 108.3 M78.8 148.8 C85 138.6, 94.1 128.9, 114.4 106.2 M77.2 148.8 C91.1 134.3, 102.8 119.2, 115.2 106.9 M87.6 149.3 C102.5 138.8, 109.8 124, 124.6 105.4 M90.2 148.4 C98.6 139.3, 106.2 129.9, 127.1 107.3 M99.6 148.7 C113 135.1, 126.8 120.2, 139 105.3 M102.1 149.3 C114.2 135.2, 125.8 121.6, 137.7 108 M112.1 147 C127.9 132.9, 142.3 116.9, 150.4 108.7 M113 148.6 C126.7 132, 142.8 116.6, 150.2 107 M125.2 149.9 C133.8 139.7, 144.5 131.5, 164.2 106 M124.8 149.7 C138.2 133.5, 152.7 119.2, 162.1 106.7 M136.8 151.6 C149.3 136.2, 163.7 121.6, 174.7 109 M138 149.7 C144.2 140.2, 153.7 131.6, 173.2 107.7 M149.1 147.6 C164.6 133.4, 177.7 115.7, 185.8 108.4 M149.2 149.2 C160.2 137.6, 169.4 126, 185.3 108 M160.7 148.3 C171.1 139.7, 180.9 126.9, 197 107 M162.2 148.4 C173.1 135.6, 185.7 122.1, 197.8 107.1 M172.4 147.3 C183.3 137.6, 196.7 123.2, 211.9 108.5 M172.7 148.2 C183.2 138.4, 192.9 125.9, 210.2 107.9 M183 149.3 C199.8 132.2, 211 119.3, 222.2 107.2 M184.7 148.3 C194.5 139.4, 202.3 129.3, 222.9 107.6 M196.3 150.8 C207.8 134.4, 221.4 119.6, 235.7 105.8 M196.3 150.6 C207.3 136.7, 217.8 125.1, 234.5 107.7 M206.9 150.4 C217.2 140.5, 229.6 126.1, 247.3 105.3 M208 149.3 C218.7 137.9, 228 127.4, 245.6 106.6 M221.4 147.5 C235.3 134.3, 246.8 118.7, 256.3 106.8 M221.4 150.3 C232.8 134.6, 246.5 121.3, 257.8 106.6 M230.9 147.7 C241.7 141.1, 248.8 129.4, 269.7 105.2 M231.7 149 C242 139.4, 250.6 129.5, 268.5 106.3 M244.7 148.8 C251.9 139.9, 262.4 126.4, 279.3 108 M244.8 150.1 C257.1 132.4, 271.4 119.2, 280.4 106.9 M255.5 149.5 C264.9 143.1, 270.1 133.9, 294.8 108.4 M256.7 148.2 C267.9 136.4, 280 122.5, 292.9 105.9 M268.6 148.2 C277.9 141.7, 285.4 131.1, 305 107.4 M268.1 150.1 C279.5 136.2, 290.4 122.2, 304.3 106.9 M278.8 149.2 C290.1 140.6, 297.5 129.1, 317.8 105.1 M279.4 149.9 C293.5 134.7, 306.5 119.1, 317.1 107.4 M291.7 147.5 C301.2 137.7, 314.1 125.3, 327.3 105.1 M291.8 148.6 C303.7 136.5, 315.6 121.9, 328.5 107.7 M305.2 147.8 C314 140.8, 321 130.3, 341 105.1 M303.6 149.1 C314.4 137, 325.8 124.7, 341.8 107.7 M316 150.5 C324.1 136.7, 335.3 126.8, 353.5 106.7 M317.1 149.8 C327.6 135.4, 339.7 123.6, 354 107.8 M330 147 C336.2 139.6, 346.6 127.6, 363.4 104.5 M328.5 149.5 C336.8 139.6, 346.4 129.5, 364.8 106.3 M337.6 149.7 C353.7 135.5, 369.9 117.9, 377.2 109.4 M340.3 149.6 C354.7 132.1, 368.4 116.6, 376.6 106.9 M353 149.2 C366.2 135.2, 376.9 122.1, 389.4 108.1 M352.2 149.4 C363.2 133.4, 378 118.4, 389 106.4 M364.4 148.2 C375.4 138.4, 385.3 123.6, 400.5 107.2 M364 149.8 C374.9 137.4, 385.8 123.2, 400.1 106.5 M377.6 149 C383.5 135.6, 396 128.1, 410.6 106.8 M376.9 148.9 C386.9 138.3, 395.7 126.5, 411.8 107.3 M387.5 148.8 C402.3 132.9, 413.3 116.2, 423.2 105.5 M388.7 148.2 C398.8 138, 408 124.5, 425.4 107.1 M400.2 148.9 C412.2 135.1, 429.6 119.8, 435.4 107.1 M398.6 150 C407 141.6, 414.4 130.6, 435.6 107.6 M412.4 149.9 C424.3 138.5, 434.8 122, 447.1 108.6 M410.4 148.6 C421.1 137.8, 431.5 127.4, 448.5 106.9 M421.6 147.3 C435 136.4, 448.1 119, 461.9 108.3 M422.5 149.3 C434.8 137, 445.7 125, 460.1 106.4 M436.1 149 C446.3 135.6, 462.3 122.4, 471.2 106 M435.4 148.6 C445.5 136.3, 456.4 125.6, 473.1 107.2 M449.2 149.7 C458.5 138.1, 467.2 124.5, 482 107.2 M448.1 148.9 C455.8 138.9, 463.7 130, 484.8 106.3 M459.3 150.5 C466.3 141.2, 476.4 131.6, 494.8 105.7 M459.7 149.3 C467.5 138.9, 475.9 129.1, 496.1 106.8 M470.6 151.6 C479.6 136.1, 492.1 128.6, 506.1 105.4 M470.6 148.6 C486.1 133.5, 498.9 117, 508.5 106.9 M481 151.5 C493.7 138, 503.2 128.1, 521 107.7 M482.7 150.5 C494.6 135.8, 505.7 122.5, 519.7 108.1 M496.8 151.5 C507.8 135.7, 519.9 122.9, 530.1 105.8 M494.7 149 C509.1 132.7, 522.1 117.3, 532.7 106.3 M507.5 151.1 C519 137.1, 529.8 119.3, 543.9 108.2 M506.6 148.8 C514.5 139.8, 524.1 129.7, 543.9 106.4 M516.9 148.5 C531.6 133.5, 545.9 121.1, 555.6 106.5 M518.4 148.6 C527.1 137.2, 536.7 127.1, 556.3 107.4 M533.1 148 C545.4 130.1, 561.3 117.6, 568.5 106.6 M530.4 149.9 C543.5 134.2, 557.1 119.5, 567.2 106.9 M542 151.6 C557.1 133.9, 569.5 117.5, 580.6 105.3 M543.1 148.9 C552.8 138.1, 562.3 126.4, 578.7 108.1 M552.9 149.7 C562.9 139.8, 572.9 127.7, 582.9 116.6 M554 148.3 C562.9 139.1, 571.3 130.6, 580.7 119.6 M564.7 148.3 C572.7 141.8, 577.4 137.7, 581.9 133.4 M567.5 149.2 C570.7 146.6, 571.9 142.2, 581.1 131.7 M579 149.4 C579.1 147.7, 581 147.4, 582.2 144.9 M578.5 149.3 C579.4 148, 580.6 146.6, 581.8 145.6"/><path class="sk-l3" d="M28.4 104.8 C136.6 101.9, 246.3 102.3, 571.8 104.5 M27.9 103.6 C230 102.5, 431.3 103.1, 572.2 103.6 M572 104 C581.8 102.1, 584 106.7, 584.9 114.5 M571.8 104.4 C578.8 105.2, 582.8 108.7, 585.1 117.4 M584.3 114.1 C582.5 122.3, 583.8 128, 582 142 M584.3 116.3 C584.1 121.7, 583.4 125.6, 583 139.9 M584 140 C584.7 146, 578.6 154.1, 570.8 151.7 M585.1 138.5 C585.3 148.3, 579.7 152.1, 571.9 154 M571.4 152.2 C360.7 151.1, 148.8 151.9, 28.9 152.7 M572.2 152.4 C421.7 151.7, 270.4 151.5, 28 152 M28 152 C22.1 151.9, 18 145.9, 17.5 138.1 M26.3 150.4 C20.9 153.3, 15.9 148.9, 14.6 138.8 M14.6 138.5 C16.1 133.8, 16.9 125.3, 16.8 117.8 M16.2 139.5 C16 132.9, 15.3 126.7, 15.9 115.2 M16 116 C17.1 105.8, 21.6 103.1, 26.6 103.9 M17.2 116.9 C17.4 106.1, 19.1 102.4, 28 103.5 M28 104 C28 104, 28 104, 28 104 M28 104 C28 104, 28 104, 28 104"/><text class="sk-t sk-b" x="300" y="134.8" font-size="20" text-anchor="middle">decoder</text><path class="sk-f0" d="M52 184L168 184Q180 184 180 196L180 212Q180 224 168 224L52 224Q40 224 40 212L40 196Q40 184 52 184Z"/><path class="sk-l0" d="M51.7 184.7 C76.4 182.6, 97.3 184.7, 168.9 183.5 M52.2 184.4 C97.4 183.4, 143.8 184.4, 168.9 184.9 M168 184 C176.1 186, 180.3 190.1, 181.3 195.7 M167 184.1 C176.2 181.9, 182.1 189.7, 181.6 196.7 M180.5 194.9 C180.6 201.3, 178.7 208.5, 180.6 213.6 M179.2 196.4 C180.4 202.2, 180 208.7, 179.9 211.1 M180 212 C178.3 220.8, 174.2 223.8, 166.9 225.6 M181 212.8 C178.6 221.9, 177.9 223.2, 170.1 225.3 M169.5 225.3 C142.8 224.2, 118.6 225.2, 54.2 221.8 M168 225 C132.7 223.2, 96.5 224, 51.1 224.1 M52 224 C42.3 222, 42 220.6, 40.4 214 M51.4 222.4 C45.4 224.5, 40.8 220.7, 40.1 213.5 M41.6 211.7 C38.5 207.1, 40.1 204.8, 41 194.3 M40.7 212.1 C40.4 205.7, 40.7 199.5, 39.6 196.1 M40 196 C41.5 186.4, 42.2 183.8, 52.4 185.8 M41.7 196.2 C41.2 190, 46.5 185.1, 50.4 186.2 M52 184 C52 184, 52 184, 52 184 M52 184 C52 184, 52 184, 52 184"/><text class="sk-t" x="110" y="210.8" font-size="20" text-anchor="middle">start</text><path class="sk-l0" d="M108.4 179.6 C108.5 177.2, 110.2 171.6, 107.9 159.1 M110.6 179.6 C109.1 174.1, 109.6 169.6, 109.1 157.6"/><path class="sk-l0" d="M110.6 156.5 C111.6 159.5, 113.5 161.8, 116.4 168.3 M110.3 157.4 C111.9 160, 113.5 162.5, 116.6 168.2"/><path class="sk-l0" d="M110.1 157.6 C107.9 159.2, 107 161.9, 103.5 167.6 M109.7 157.1 C108.4 160.2, 106.6 162.7, 103.3 168.2"/><path class="sk-f0" d="M242 184L358 184Q370 184 370 196L370 212Q370 224 358 224L242 224Q230 224 230 212L230 196Q230 184 242 184Z"/><path class="sk-l0" d="M241.1 184.6 C265 182.1, 289.2 184.7, 359.9 185.2 M241.5 183.4 C273.9 185.2, 305.4 183.7, 358.5 183.8 M358 184 C368.1 184, 371.4 186.1, 368.4 196 M358 183.2 C366.9 183.7, 370.2 188.8, 368.3 193.6 M371.4 196.8 C370.5 199.3, 370.9 203.5, 368.9 213.5 M370.7 195.2 C369.4 202.1, 369.6 208.2, 370.8 211.5 M370 212 C371.9 218.7, 366.8 223.8, 357.4 224.3 M370.5 213.2 C367.9 218.3, 366.4 224.5, 358.7 222.6 M357.7 224.4 C323.1 222.7, 285.2 224.6, 244.1 223.8 M357.7 224.9 C328.6 224.7, 300.9 224.2, 241.6 224.6 M242 224 C234.4 223, 231.8 218.5, 230 211.9 M241.6 222.7 C232 226.4, 229.5 219.9, 230.7 214.2 M228.3 212 C229.5 207.6, 231.4 202.2, 228.6 195.9 M229.5 212.4 C229.9 207.7, 229.8 204.3, 230 195.4 M230 196 C228.8 188.6, 231.9 182.2, 240.6 184.6 M229 197.7 C230.7 190.3, 234.8 185.6, 244.2 182.2 M242 184 C242 184, 242 184, 242 184 M242 184 C242 184, 242 184, 242 184"/><text class="sk-t" x="300" y="210.8" font-size="20" text-anchor="middle">Die</text><path class="sk-l0" d="M297.8 179.4 C301.9 173.5, 298.2 172.8, 298.8 156.4 M299.9 180.8 C299.1 173.6, 300.3 166.7, 301 156.5"/><path class="sk-l0" d="M300.3 156.4 C301 159.8, 302.5 160.7, 306.7 168.9 M300.1 157 C302.4 160.6, 304.1 164, 306.4 167.9"/><path class="sk-l0" d="M299.9 157.6 C299 159.5, 297.7 160.8, 293.8 168.2 M300.2 156.7 C297.7 160.8, 295.5 165, 293.2 167.8"/><path class="sk-f0" d="M432 184L548 184Q560 184 560 196L560 212Q560 224 548 224L432 224Q420 224 420 212L420 196Q420 184 432 184Z"/><path class="sk-l0" d="M430.4 184.4 C453.6 184.6, 476.7 183.3, 546.4 182.5 M433.1 184.5 C473.5 184.8, 515.6 185.2, 548.1 184.9 M548 184 C555.7 181.9, 558.1 186.5, 559.9 196.3 M549 182.3 C557.5 185.6, 558.4 187.9, 560.1 195.5 M558.9 195.1 C560.9 200.9, 560.1 202, 560.8 213.4 M560.3 195.7 C559.8 202, 560.5 209.4, 560 212 M560 212 C561.1 221.1, 555 223.7, 547.9 223 M559.9 213.6 C562.4 219.7, 555 225.8, 547.4 224.9 M545.9 223.4 C526.5 224.3, 502.6 222.6, 434.1 225.8 M547.4 224.9 C503.4 224.1, 458.9 224.4, 432.2 225.1 M432 224 C422.2 224, 421.7 220.7, 419.7 209.9 M431.9 223 C423.7 223.3, 418.2 219.1, 421.2 209.8 M418.6 212.3 C420.5 208.1, 419.2 199.6, 419.9 197.5 M420 212.6 C419.7 208.2, 419.4 202.6, 420.3 196.4 M420 196 C420.5 186.5, 426 185.1, 433.3 183.4 M420.7 194.9 C420.1 185.6, 423.1 186, 432.9 183.2 M432 184 C432 184, 432 184, 432 184 M432 184 C432 184, 432 184, 432 184"/><text class="sk-t" x="490" y="210.8" font-size="20" text-anchor="middle">Katze</text><path class="sk-l0" d="M491.6 179.3 C490.3 174.2, 489.9 169.5, 489.7 158.2 M489.3 179.7 C490.7 170.8, 490.3 161.7, 490.6 157.6"/><path class="sk-l0" d="M490.1 156.3 C492.1 158.5, 493.2 161.1, 497.1 167.9 M489.9 156.6 C491.5 159.1, 492.6 161.8, 497.1 168.3"/><path class="sk-l0" d="M489.7 157.5 C488.5 159.7, 486.9 161.2, 482.6 168.9 M490 157.1 C488.4 159.2, 487.3 162, 483.1 168.2"/><path class="sk-l3" d="M107.8 100.3 C111.2 96.1, 110.1 90.8, 109.3 78.3 M110.4 99.5 C109.4 93.5, 110 88.1, 109.8 77.8"/><path class="sk-l3" d="M110.3 77.7 C111 80.1, 113.4 82.5, 116.9 88.6 M110.3 78.3 C112.1 81.3, 114 84.1, 116.8 89"/><path class="sk-l3" d="M109.9 77.3 C109 79.8, 107 82.6, 104 89.5 M109.6 78 C108.2 81.5, 106.2 84.3, 103.6 88.9"/><text class="sk-t sk-b" x="110" y="70" font-size="20" text-anchor="middle">Die</text><path class="sk-l3" d="M298.4 101.2 C298.4 97.7, 300.9 91.7, 298.8 77.4 M299.4 99.3 C299.6 93.7, 299.1 87.2, 299 77"/><path class="sk-l3" d="M300.6 78 C301.3 80.7, 303.4 82.8, 306.8 89.8 M299.9 78.2 C302.6 81.8, 304.6 85.4, 306.5 89.5"/><path class="sk-l3" d="M300.1 77.6 C299.3 80.3, 297.1 82.9, 293.8 89.2 M300.1 78 C297.7 82, 294.9 85.7, 293.3 89.4"/><text class="sk-t sk-b" x="300" y="70" font-size="20" text-anchor="middle">Katze</text><path class="sk-l3" d="M489.1 97.8 C489.4 94.9, 491.1 92.6, 488.4 76.5 M490.5 99.1 C489.9 91.7, 490.4 84.1, 490.4 78.4"/><path class="sk-l3" d="M489.2 78.4 C491.7 79.6, 492 83, 496.6 89.5 M490.3 78.2 C492.4 82.4, 495.2 86.8, 497 89.2"/><path class="sk-l3" d="M490.3 78 C488.2 80.9, 487.2 83.2, 483.7 88.9 M489.7 77.9 C488.8 80.3, 487.2 82.5, 483 89.1"/><text class="sk-t sk-b" x="490" y="70" font-size="20" text-anchor="middle">saß</text><path class="sk-l0 sk-dash" d="M15.9 251.5 C129.9 255.2, 243.9 253.9, 583.2 252.8 M15.8 252.4 C152.7 251.9, 289.1 252.3, 583.8 251.8"/><text class="sk-t sk-c2 sk-b" x="16" y="292" font-size="23" text-anchor="start">writing: one call per word</text><path class="sk-f2" d="M52 316L168 316Q180 316 180 328L180 356Q180 368 168 368L52 368Q40 368 40 356L40 328Q40 316 52 316Z"/><path class="sk-l2" d="M50.4 318.1 C73.1 315.6, 96.9 313.8, 167.3 316.2 M51.9 316.2 C82 316.1, 113.5 316.5, 168 315.3 M168 316 C174 315.6, 181.9 317.9, 180.9 327.3 M166 315.5 C177.3 316.5, 179.4 319.2, 181.4 326.9 M178.5 326.3 C181.6 335.6, 181.7 340.2, 180.2 357.5 M178.9 327.9 C180.9 337.8, 180 346.1, 180.7 355.5 M180 356 C178.4 364.4, 177.5 367.5, 169.7 367 M178 354.5 C180.1 366.1, 175.1 366.8, 167.8 369.3 M166.2 366.5 C129.1 367.2, 89.3 370.9, 54.1 367.9 M167.6 368.7 C135.5 367.1, 104.9 368.2, 51.9 368.7 M52 368 C45.4 367.3, 41.4 363.7, 40.8 355.5 M50.5 368 C44.7 366.4, 41.2 365.3, 40.8 356.2 M41.8 355.3 C40.4 348.7, 38 341.9, 40.7 328.1 M39 356.8 C40.8 349.3, 39.2 343.9, 41 327.4 M40 328 C41.9 321.8, 42.7 313.8, 51.4 315.8 M37.9 330.1 C38.1 321.3, 44.7 314.7, 50.9 313.6 M52 316 C52 316, 52 316, 52 316 M52 316 C52 316, 52 316, 52 316"/><text class="sk-t sk-b" x="110" y="348.8" font-size="20" text-anchor="middle">call 1</text><path class="sk-l2" d="M111.6 372.9 C109.9 375.9, 110.2 380.1, 110.7 394.4 M110.3 371.4 C108.9 377.7, 109.6 386.5, 110.5 395"/><path class="sk-l2" d="M110.1 395.9 C109.2 393.2, 107.9 391.1, 104 385.2 M110.2 396.3 C108.1 393, 106.2 389.2, 103.6 385.2"/><path class="sk-l2" d="M109.7 395.5 C110.9 394.4, 112.2 391.2, 116.3 384.6 M110.4 396 C112.2 392.6, 114.4 388.5, 116.4 385.1"/><text class="sk-t sk-b" x="110" y="420" font-size="20" text-anchor="middle">Die</text><path class="sk-l2" d="M143.8 413.9 C162.1 401.7, 177.7 388.3, 226.2 353.9 M145.2 411.2 C173.1 392.6, 200.5 371.9, 225.7 352.4"/><path class="sk-l2" d="M226.3 352.3 C224.4 354.4, 224.7 356.7, 221.7 364.1 M225.9 352.2 C224.6 356.6, 222.5 360.8, 221.2 364.1"/><path class="sk-l2" d="M225.9 351.9 C223.5 351.8, 220.5 352.5, 212.5 352.7 M226 351.9 C221.1 352.6, 215.6 352.7, 213.3 353.3"/><path class="sk-f2" d="M242 316L358 316Q370 316 370 328L370 356Q370 368 358 368L242 368Q230 368 230 356L230 328Q230 316 242 316Z"/><path class="sk-l2" d="M240.4 314.5 C267.3 312.9, 289.2 315.2, 357.8 317 M242.4 315 C266.2 316.8, 291.3 317.2, 359 315.6 M358 316 C365.3 316.4, 369.5 319.7, 369.2 326.8 M358.8 313.8 C367.2 318.5, 372.4 321.4, 369.6 326.5 M370.7 326 C370.3 338.3, 371.1 348.6, 372 357.3 M369.3 326.9 C369.3 333.5, 369.6 339, 370 355.3 M370 356 C369.3 361.9, 364.3 369.6, 356.1 367 M371.5 357.3 C371.6 362.3, 365.1 370.4, 358 369.5 M358.5 368.2 C322 369.5, 288.1 367.1, 244.1 366.9 M357.7 368.6 C322.1 369.2, 285.9 368.5, 241.8 367.4 M242 368 C234.8 366.9, 231.2 365.4, 231.3 356.3 M244.2 368.5 C232.7 365.9, 227.7 363.8, 230.5 354.8 M229.2 354.8 C230.7 345.4, 232.2 338.7, 229 327.2 M229.6 356.8 C229.5 344.8, 230.6 335.7, 230.3 326.9 M230 328 C230.4 321.3, 235.4 314.4, 240.5 315.9 M230.9 329.5 C232.1 318, 233 318.1, 240 317.8 M242 316 C242 316, 242 316, 242 316 M242 316 C242 316, 242 316, 242 316"/><text class="sk-t sk-b" x="300" y="348.8" font-size="20" text-anchor="middle">call 2</text><path class="sk-l2" d="M301.6 373.8 C299.4 378.3, 297.9 382.2, 301.2 395.2 M300.8 372.4 C298.8 377.3, 299 382.6, 299.3 395.3"/><path class="sk-l2" d="M300.1 396.2 C299.1 393.9, 297.2 391.8, 292.6 385.5 M299.6 395.8 C298.5 393, 296.8 390.6, 293.2 384.5"/><path class="sk-l2" d="M299.7 395.8 C300.9 393.6, 303.1 391.9, 306.5 384.9 M299.8 396.3 C301.8 392.7, 303.5 389.9, 306.8 385.2"/><text class="sk-t sk-b" x="300" y="420" font-size="20" text-anchor="middle">Katze</text><path class="sk-l2" d="M333.8 410.3 C352.5 399.2, 366.2 390, 416.7 350.3 M335.7 412.1 C359.6 394.2, 384.6 376.5, 416.7 352.7"/><path class="sk-l2" d="M416.3 352.6 C414.4 353.7, 414 357.5, 411.8 364.4 M416 351.8 C414.8 356.2, 412.8 359.9, 410.7 364.2"/><path class="sk-l2" d="M415.9 352.2 C413.4 352.7, 411.4 353.3, 402.7 353 M416.2 352.3 C411.7 352.8, 407.5 352.8, 402.9 353.4"/><path class="sk-f2" d="M432 316L548 316Q560 316 560 328L560 356Q560 368 548 368L432 368Q420 368 420 356L420 328Q420 316 432 316Z"/><path class="sk-l2" d="M430.4 315.3 C457 317.7, 477.1 315.3, 548.3 317.8 M432.9 315.9 C473.6 317.6, 515.6 318, 547.9 315.9 M548 316 C556.6 317.3, 561.4 321.6, 561.9 326.3 M547.3 316.6 C557.1 315.4, 560.4 318.5, 557.7 326.2 M558.4 330.1 C558.3 335.4, 559.7 341.5, 559.5 357.1 M559.6 328.1 C559.1 334.8, 560.7 343.2, 559.3 355.1 M560 356 C560.1 363.7, 555.6 367.2, 547 367 M560.6 355.7 C557.9 363.5, 555.2 368.9, 548.2 369.7 M546.5 369.9 C519.2 367.4, 486.8 367.7, 434 366 M547.8 368.5 C506.5 368.3, 464.6 368, 431.7 368.3 M432 368 C424.1 366.6, 421 362.7, 421.8 357.1 M433.5 369 C425.7 370.5, 419.2 362.4, 420.3 358.5 M420.9 354.3 C420.2 347.8, 421.3 342.2, 421.6 326.3 M420.2 356.8 C420.4 346, 419.8 336.6, 419.5 328.6 M420 328 C418.9 320.8, 423.7 315, 434 316.1 M419.5 328.9 C421.1 319.9, 426.3 316.4, 434 317 M432 316 C432 316, 432 316, 432 316 M432 316 C432 316, 432 316, 432 316"/><text class="sk-t sk-b" x="490" y="348.8" font-size="20" text-anchor="middle">call 3</text><path class="sk-l2" d="M491.6 370.2 C489.5 376.3, 490.5 379.9, 491.6 396.1 M489.1 371.1 C489.3 381.6, 491.2 390.6, 490.3 395.6"/><path class="sk-l2" d="M490.1 396.5 C489 393.2, 487.9 391, 482.8 384.3 M489.8 396.2 C488.9 393.8, 487.4 391.3, 483.6 384.6"/><path class="sk-l2" d="M489.7 396.1 C490.9 394.4, 492.4 391.1, 496.7 385.2 M489.9 395.9 C491.5 393.5, 492.7 391.3, 496.4 384.5"/><text class="sk-t sk-b" x="490" y="420" font-size="20" text-anchor="middle">saß</text><text class="sk-t" x="300" y="458" font-size="20" text-anchor="middle">Each new word goes back in as input.</text></svg><figcaption>In short: training knows the full answer, so all words are predicted together. Writing must go word by word.</figcaption></figure>

```text
== 4. Marian: score a known German sentence in one call, or write it one token per call
German tokens m = 14
teacher forcing: 1 decoder call gives logits of shape (1, 14, 58101) (one row per position), 67 ms
  the 14 predicted tokens equal the generated ones: True; mean loss 0.203
generation: 14 decoder calls, one per token, 146 ms
```

With the known German sentence of 14 tokens, one call of the decoder gives 14 rows of scores, one row for each position. Each row has 58,101 scores, one for each token in the vocabulary. The best token in each row is exactly the token that the model generated. Writing the same sentence from nothing needed 14 calls, one after the other. A recurrent decoder needs the loop in both cases; the Transformer needs it only when it writes.

> [!DEFINITION] Teacher forcing
> A way to train a decoder. At each position, the decoder gets the correct earlier words, not its own guesses, and it predicts the next word. Because all the inputs are known, a Transformer can compute the predictions for all positions in one pass. A mask stops each position from looking at later words ([Part 3](part-3-attention.md) shows it).

### Teacher forcing in code

The table above came from one line, `model(**enc, labels=labels)`, and the library hid the work. Here we do each step ourselves with the same released model, so that nothing is hidden. The German sentence is the model's own translation of our English sentence: 14 tokens, the last one `</s>`.

**Step 1: shift the sentence.** At position $$t$$, the decoder must predict token $$t$$ of the German sentence. So its input at position $$t$$ must be the token *before* it. We build the input by putting a start token in front and dropping the last token:

```python
start = torch.tensor([[cfg.decoder_start_token_id]])          # Marian uses <pad> (id 58100) as the start token
dec_in = torch.cat([start, labels[:, :-1]], dim=1)            # (1, m): drop the last token, put start in front
dec_lib = shift_tokens_right(labels, cfg.pad_token_id, cfg.decoder_start_token_id)
```

`labels[:, :-1]` takes every token except the last one. The library has a function for this step, `shift_tokens_right`, and we compare with it.

**Step 2: one call for all positions.** We give the model the English ids and the whole shifted German input at once:

```python
with torch.no_grad():
    out = model(**src, decoder_input_ids=dec_in)
logits = out.logits                                           # (1, m, 58101): one row of scores per position
```

**Step 3: the loss by hand.** The loss is the next-token loss of the Background page: $$-\log p$$ of the right token, averaged over the positions.

$$
\text{loss} = -\frac{1}{m} \sum_{t=0}^{m-1} \log p\left(y_t \mid y_{<t},\ \text{English}\right)
$$

Here $$m = 14$$ is the number of German tokens, $$y_t$$ is the right token at position $$t$$, and $$y_{<t}$$ are the tokens before it. In code, `log_softmax` turns each row of scores into log-probabilities. Then we pick, in each row, the entry of the right token:

```python
logp = torch.log_softmax(logits, dim=-1)                      # (1, m, 58101)
logp_right = logp[0, torch.arange(m), labels[0]]              # (m,): log p of the right token at each position
loss_ours = -logp_right.mean()
with torch.no_grad():
    loss_lib = model(**src, labels=labels).loss               # Method 2: the library shifts and averages for us
```

The line with `torch.arange(m)` is the one that needs a second look. It picks one number from each row: row 0 at column `labels[0, 0]`, row 1 at column `labels[0, 1]`, and so on. The result is 14 log-probabilities, one per position. Here is the output, with a table of what the decoder reads and what it must predict at each position:

```text
== 2. Teacher forcing with Helsinki-NLP/opus-mt-en-de
  English ids (1, 12); German labels (1, 14): ['▁Der', '▁Hund', '▁saß', '▁auf', '▁der', '▁Matt', 'e', ',', '▁weil', '▁er', '▁müde', '▁war', '.', '</s>']
  decoder input (1, 14): ['<pad>', '▁Der', '▁Hund', '▁saß', '▁auf', '▁der', '▁Matt', 'e', ',', '▁weil', '▁er', '▁müde', '▁war', '.']
  same as the library shift_tokens_right: True
  one call: logits (1, 14, 58101)
  loss by hand 0.2030; library loss 0.2030; difference 1.5e-08
  pos   decoder reads   must predict  p(right)   top guess
    0           <pad>           ▁Der     0.796        ▁Der
    1            ▁Der          ▁Hund     0.946       ▁Hund
    2           ▁Hund           ▁saß     0.723        ▁saß
    3            ▁saß           ▁auf     0.782        ▁auf
    4            ▁auf           ▁der     0.767        ▁der
    5            ▁der          ▁Matt     0.915       ▁Matt
    6           ▁Matt              e     0.914           e
    7               e              ,     0.771           ,
    8               ,          ▁weil     0.837       ▁weil
    9           ▁weil            ▁er     0.565         ▁er
   10             ▁er          ▁müde     0.830       ▁müde
   11           ▁müde           ▁war     0.881        ▁war
   12            ▁war              .     0.900           .
   13               .           </s>     0.889        </s>
  top guess equals the label at 14 of 14 positions
```

Read the table diagonally. The token that position 1 must predict, `▁Hund`, is the token that position 2 reads. Each row sees only the tokens above it. Our loss, 0.2030, equals the library's loss and the 0.203 of the earlier run.

The lowest probability is 0.565, for "er" at position 9. That is the word whose gender depends on "dog", six words back. The model is right, but less sure than anywhere else in the sentence. Hard links between distant words are the hard part of translation.

Why does this need a mask? Position 3 reads `▁saß`, and it must predict `▁auf`. But `▁auf` is also in the input, at position 4. Without a mask, position 3 could look one place to the right and copy the answer. The loss would be almost 0, and the model would learn nothing useful. The decoder's mask hides the later positions, so each row must really predict.

> [!DEFINITION] Logits
> The raw scores that a model gives to each token of the vocabulary, before the softmax. A higher logit means a more likely token. The softmax turns one row of 58,101 logits into 58,101 probabilities that add up to 1.

### Writing: one decoder call per token

When the model translates a new sentence, it does not have the German sentence. It must write it. Here is the generation loop written out, our **Method 1**:

```python
def greedy(model, src, max_new=40):
    """Method 1: our own generation loop. The encoder runs once; the decoder runs once per new token."""
    enc_out = model.get_encoder()(**src)                      # (1, 12, 512), reused at every step
    ys = torch.tensor([[cfg.decoder_start_token_id]])         # (1, 1): only the start token
    step_logits = []
    for _ in range(max_new):
        logits = model(encoder_outputs=enc_out, attention_mask=src.attention_mask, decoder_input_ids=ys).logits
        last = logits[:, -1].clone()                          # (1, 58101): scores for the next token only
        last[:, cfg.pad_token_id] = -float('inf')             # never write the start/pad token (generate does the same)
        nxt = last.argmax(-1, keepdim=True)                   # (1, 1): the most likely token
        step_logits.append(logits[0, -1])
        ys = torch.cat([ys, nxt], dim=1)                      # feed it back in: the input grows by one
        if nxt.item() == cfg.eos_token_id:
            break
    return ys, torch.stack(step_logits)
```

The encoder runs once, and its 12 vectors are kept. The decoder runs inside the loop. At each step, it reads all the tokens so far, and we keep only the scores of the last position. We pick the best token and append it, so `ys` grows from shape (1, 1) to (1, 2), (1, 3) and so on. The loop is the same chain as in a recurrent network: step 5 needs the token of step 4.

**Method 2** is the library's `model.generate` with one beam and no sampling, which is greedy decoding. We compare the two outputs, and we also compare the scores of our loop with the teacher-forced scores of Step 2:

```text
== 3. Writing the translation: our greedy loop against model.generate
  ours    : Der Hund saß auf der Matte, weil er müde war.  (14 decoder calls)
  generate: Der Hund saß auf der Matte, weil er müde war.
  same tokens: True
  max |teacher-forced logits - loop logits at the same position| = 1.0e-05
```

Our loop and the library write the same 14 tokens. The last line is the important one. The scores that the loop computed one step at a time equal the scores of the single teacher-forced call, to 0.00001. So the one parallel call computes exactly what 14 separate calls compute. This is why the Transformer can train on all positions at once and still learn the same thing that it does when it writes.

Our loop is slow on purpose: at every step, it runs the decoder again over all the earlier tokens. Real code keeps the keys and values of earlier positions in a cache, so each step only computes the new position. That makes each step cheaper, but the steps still run in order.


> [!PAPER] · §1
> [![The third paragraph of the Introduction, with without regard to their distance and used in conjunction with a recurrent network highlighted](/img/papers/transformer/p1-intro-3.png)](/img/papers/transformer/p1-intro-3.png)
>
> **What it says:** attention mechanisms allow "modeling of dependencies without regard to their distance in the input or output sequences". But "in all but a few cases", they "are used in conjunction with a recurrent network".
>
> **What it means:**
>
> Here is the good news that sits next to the bad news. In a recurrent network, word 1 reaches word 30 only through 29 states, and the signal fades on the way. Attention has no such road. When the decoder writes a word, it can look straight at any input word, the first one or the last one, at the same cost.
>
> A **dependency** is a link between two words that the model must get right. "It" depends on "dog" in our example, because the dog decides the gender of "er". Some dependencies span many words, for example a verb at the end of a long German sentence.
>
> The last sentence names the strange situation of 2017. The strong part, attention, was used as an addition to the weak part, the recurrent network. The loop was still there, and so was its speed limit. The next paragraph draws the obvious conclusion.

> [!PAPER] · §1
> [![The last paragraph of the Introduction, with eschewing recurrence, relying entirely on an attention mechanism, global dependencies and twelve hours on eight P100 GPUs highlighted](/img/papers/transformer/p1-intro-4.png)](/img/papers/transformer/p1-intro-4.png)
>
> **What it says:** the Transformer is "a model architecture eschewing recurrence and instead relying entirely on an attention mechanism to draw global dependencies between input and output". It reaches a new state of the art "after being trained for as little as twelve hours on eight P100 GPUs".
>
> **What it means:**
>
> "Eschewing" means "keeping away from". The paper removes the loop completely. Every link between words, inside the input, inside the output and between the two, goes through attention. "Global" means that each word can reach every other word in the sentence, not only its neighbours.
>
> Twelve hours on eight GPUs is the training time of the smaller base model (§5.2 gives it, and [Part 5](part-5-training.md) reads it). The P100 was a strong NVIDIA data-centre GPU in 2016. Earlier top systems, such as Google's LSTM translation model of 2016, trained for days on many more GPUs. So the claim is not "slightly faster". It is a model that a single machine can train overnight.

## The models that came closest {§2}

The second section of the paper is short. It names the models that had already tried to remove the loop, and it says why they were not enough.

> [!PAPER] · §2
> [![The first paragraph of the Background section, with Extended Neural GPU, ByteNet, ConvS2S, computing hidden representations in parallel, linearly for ConvS2S and logarithmically for ByteNet, constant number of operations, reduced effective resolution and Multi-Head Attention highlighted](/img/papers/transformer/p1-background-1.png)](/img/papers/transformer/p1-background-1.png)
>
> **What it says:** the Extended Neural GPU, ByteNet and ConvS2S use convolutional networks, "computing hidden representations in parallel for all input and output positions". But the number of operations to relate two positions "grows in the distance between positions, linearly for ConvS2S and logarithmically for ByteNet". In the Transformer, it is "a constant number of operations", at the cost of "reduced effective resolution", which "Multi-Head Attention" counteracts.
>
> **What it means:**
>
> Convolutional models had already solved the speed problem. A convolution looks at a small window of neighbouring words, and it can process all the windows of a sentence at the same time. So these models trained in parallel, like the Transformer.
>
> Their weakness is reach. One layer with a window of 3 words links each word only with its close neighbours. To connect two words far apart, the signal must climb through many layers, like news that travels from village to village. ConvS2S needs more layers in proportion to the distance. ByteNet spaces its windows wider in each layer, so it needs fewer layers, but the number still grows. The paper cites earlier work: the longer this path, the harder it is to learn the link.
>
> In the Transformer, any two words are one attention step apart. The cost is a blur. Attention mixes many words into one weighted average, and an average loses detail. Imagine that "it" needs "dog" for its gender and "tired" for its meaning. One average of the two is neither. The fix is several attention steps side by side, each free to look at a different word: **multi-head attention**, which [Part 3](part-3-attention.md) explains.

> [!DEFINITION] Convolutional layer (for text)
> A layer that slides a small window along the sentence, for example 3 words wide. At each place, it computes a weighted sum of the vectors in the window with learned weights. All the places can be computed at the same time. A **dilated** convolution skips words. Its window covers, for example, every second or every fourth word. So it reaches further with the same number of weights.

How many layers does a signal climb? Take a causal convolution of width $$k$$, as in ConvS2S's decoder: each layer reaches $$k - 1$$ more words back. With $$L$$ layers, the reach is $$L(k-1)$$ words. Now take ByteNet-style dilated layers of width 2, with gaps of 1, 2, 4, 8 words: the reach after $$L$$ layers is $$1 + 2 + 4 + \dots + 2^{L-1} = 2^L - 1$$. To link two words $$d$$ positions apart, the number of layers is:

$$
L_{\text{conv}} = \left\lceil \frac{d}{k-1} \right\rceil, \qquad L_{\text{dilated}} = \left\lceil \log_2 (d+1) \right\rceil, \qquad L_{\text{attention}} = 1
$$

The brackets $$\lceil \cdot \rceil$$ round up to the next whole number. A worked case: $$d = 10$$ and $$k = 3$$ give $$\lceil 10 / 2 \rceil = 5$$ convolution layers and $$\lceil \log_2 11 \rceil = \lceil 3.46 \rceil = 4$$ dilated layers. A recurrent network needs 10 steps. Our script prints the table for four distances:

```text
== 5. Layers a signal crosses between two words d positions apart
   ConvS2S: kernel width 3, each layer reaches 2 more words back; ByteNet: kernel width 2, dilations 1, 2, 4, ...
    d  recurrent  ConvS2S  ByteNet  self-attention
    2          2        1        2               1
   10         10        5        4               1
   50         50       25        6               1
  200        200      100        8               1
```

At 200 words apart, a recurrent network needs 200 steps and a ConvS2S-style stack needs 100 layers. The dilated stack needs 8. Self-attention needs 1 at every distance. These are idealised counts for one layout of each model; the real ConvS2S and ByteNet use other widths. [Part 4](part-4-why-self-attention.md) reads the paper's own table of these costs, Table 1.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="Steps to link two words that are 200 positions apart: recurrent 200, ConvS2S 100, ByteNet 8, self-attention 1."><text class="sk-t sk-b" x="16" y="32" font-size="22" text-anchor="start">linking two words that are 200 apart</text><text class="sk-t" x="152" y="90" font-size="19.5" text-anchor="end">recurrent</text><path class="sk-fbad" d="M172 60L546 60Q554 60 554 68L554 96Q554 104 546 104L172 104Q164 104 164 96L164 68Q164 60 172 60Z"/><path class="sk-lbad sk-hatch" d="M167 63 C167 63, 167 63, 167 63 M167 63 C167 63, 167 63, 167 63 M165.7 78 C172.1 72.9, 174.9 70.1, 180.3 62.9 M166.5 76.6 C170.6 73.3, 173.9 70.2, 178.1 63.2 M167.6 92.3 C177.2 81.9, 186.3 69.2, 191.8 63.5 M166 91.3 C172.5 82.6, 180.2 74.6, 191.2 62.7 M167.8 100.5 C179.8 90.7, 191.9 78, 201 61.7 M168.8 101.7 C179.2 89.5, 189.5 79.9, 202.5 63 M182.1 99.7 C189.1 91.1, 194.3 82.7, 213.8 65 M182.7 100 C194 88.5, 206.2 74.2, 214.2 64.1 M194.5 99.4 C201.9 90.9, 211.7 81.5, 224.5 62.5 M194.2 100.8 C204.8 87.4, 216 75.3, 226.7 63.8 M206.1 100.3 C214.2 88.1, 223.9 75.4, 237.9 61.6 M205.8 101.4 C214 92, 220.6 83.4, 237.8 62.2 M217.7 101.7 C222 92.5, 232.8 84.2, 249.3 64.9 M216.5 100.4 C226 91.1, 232.9 81.5, 251 63.7 M230.5 100.5 C236.1 91.2, 244.4 82.3, 262.8 61.7 M228.9 100.5 C241.7 87.4, 252.2 73.6, 263.6 62.3 M239.4 101 C253 91.9, 259.2 78.4, 272.4 61.7 M242 100.1 C249.5 92.1, 256.2 83.6, 274.9 63.5 M251.3 100.4 C263.5 88.3, 276 74.8, 286.8 61.5 M253.9 101 C264.7 88.4, 275 76.2, 285.5 64.2 M263.9 98.7 C278.1 86.4, 291.1 72, 298.2 64.9 M264.7 100.3 C276.9 85.4, 291.5 71.9, 298 63.2 M276.2 102.4 C284.1 93, 294 85.7, 312 62.3 M275.9 102.2 C288.1 87.3, 301.4 74.4, 309.9 62.9 M288.5 103.3 C299.9 89.2, 313.1 76, 323.2 64.5 M289.7 101.4 C295.2 92.6, 304 84.9, 321.7 63.2 M300.9 99.3 C315 86.6, 326.9 70.4, 334.2 63.8 M300.9 100.9 C311 90.4, 319.3 79.8, 333.7 63.5 M312.5 100 C321.9 92.5, 330.7 80.9, 344.8 63.2 M313.9 100.1 C323.6 88.7, 334.9 76.7, 345.7 63.3 M324.1 99 C333.8 90.8, 345.9 77.8, 359.7 64.8 M324.5 99.9 C333.9 91.3, 342.5 80.1, 358 64.1 M334.7 101 C350.2 85.5, 360 74.2, 370 63.5 M336.5 100 C345.3 92.2, 352.2 83.2, 370.7 63.9 M348.1 102.5 C358.3 87.6, 370.6 74.3, 383.5 62 M348 102.3 C358 89.7, 367.3 79.5, 382.3 63.9 M358.7 102.1 C368.1 93.1, 379.6 79.7, 395.7 60.8 M359.7 101 C369.5 90.7, 378 81.1, 394 62.1 M373.1 99.2 C385.5 87.7, 395.6 73.8, 404.1 63 M373.1 102 C383.2 87.9, 395.5 76.1, 405.6 62.8 M382.6 99.4 C392.5 93.8, 398.8 83.1, 417.5 61.4 M383.4 100.7 C392.8 92.2, 400.5 83.3, 416.3 62.5 M396.4 100.5 C402.6 92.7, 412.1 80.4, 427.1 64.2 M396.5 101.8 C407.5 85.7, 420.4 74.2, 428.2 63.1 M407.2 101.2 C415.8 95.7, 420.2 87.4, 442.6 64.6 M408.4 99.9 C418.4 89.4, 429.3 76.9, 440.7 62.1 M420.3 99.9 C429 94.2, 435.7 84.3, 453.4 62.9 M419.8 101.8 C430.3 89.1, 440.1 76.3, 452.8 62.4 M430.5 100.9 C441.2 93.2, 447.8 82.5, 466.3 60.6 M431.2 101.6 C444.1 87.7, 455.8 73.6, 465.6 62.9 M443.5 99.2 C451.8 90.8, 463.5 79.8, 475.1 61.4 M443.5 100.3 C454.3 89.6, 464.9 76.5, 476.3 63.9 M456.9 99.5 C464.9 93.6, 470.9 84.2, 488.8 61.3 M455.3 100.8 C465 90, 475.2 79, 489.6 63.9 M467.8 102.2 C474.9 89.5, 485.1 80.8, 501.3 62.9 M468.9 101.5 C478.1 88.5, 489 78.1, 501.8 64 M481.1 99.5 C486.5 93, 496.2 81.8, 511.2 60.8 M479.6 102 C487.1 93, 496 83.8, 512.6 62.5 M489.4 101.4 C504.2 88.7, 519.1 72.5, 525.7 64.9 M492 101.3 C505.1 85.3, 517.5 71.3, 525.1 62.3 M504.7 100.9 C516.8 88.1, 526.4 76.3, 537.8 63.5 M504 101.1 C513.8 86.4, 527.5 72.8, 537.5 61.9 M516.1 99.9 C526 91.5, 534.7 78.1, 548.3 63.4 M515.8 101.5 C525.5 90.5, 535.1 77.6, 547.9 62.7 M529.3 100.7 C531.9 91.4, 540.8 88, 549.2 73.6 M528.7 100.6 C534.9 93.8, 540.3 86.1, 550.4 74.1 M539.3 100.6 C544.9 95.5, 546.7 89.8, 550.2 86 M540.3 100 C543.4 97.5, 545.6 92.3, 552.1 87.5"/><path class="sk-lbad" d="M172.6 61.1 C246.4 57.7, 322.6 58.2, 545.8 60.8 M171.9 59.4 C311 58.3, 449.2 59.3, 546.2 59.3 M546 60 C553.1 58.1, 554 61.3, 554.9 66.5 M545.8 60.4 C550.1 61.2, 552.8 63.4, 555.1 69.4 M554.3 66.1 C552.5 75.2, 553.8 81.9, 552 98 M554.3 68.3 C554.1 74.6, 553.4 79.4, 553 95.9 M554 96 C554.7 99.4, 549.9 106.1, 544.8 103.7 M555.1 94.5 C555.3 101.6, 551 104.1, 545.9 106 M545.2 104.2 C400.8 103.1, 254.8 104.2, 173.3 105.1 M546.4 104.6 C442.9 103.8, 338.4 103.5, 172 104 M172 104 C168.8 103.9, 166 99.2, 165.5 94.1 M170.3 102.4 C167.6 105.3, 163.9 102.2, 162.6 94.8 M162.6 94.5 C164 88.6, 164.8 78.9, 164.8 69.8 M164.2 95.5 C164 87.8, 163.3 80.5, 163.9 67.2 M164 68 C165.1 60.5, 168.2 59.1, 170.6 59.9 M165.2 68.9 C165.4 60.8, 165.8 58.4, 172 59.5 M172 60 C172 60, 172 60, 172 60 M172 60 C172 60, 172 60, 172 60"/><text class="sk-t sk-b" x="359" y="90" font-size="20" text-anchor="middle">200 steps</text><text class="sk-t" x="152" y="156" font-size="19.5" text-anchor="end">ConvS2S</text><path class="sk-f2" d="M172 126L351 126Q359 126 359 134L359 162Q359 170 351 170L172 170Q164 170 164 162L164 134Q164 126 172 126Z"/><path class="sk-l2 sk-hatch" d="M166.9 129.2 C166.9 129.2, 166.9 129.2, 166.9 129.2 M166.9 129.2 C166.9 129.2, 166.9 129.2, 166.9 129.2 M166.2 142.9 C172.8 138.5, 174.4 133.9, 178.9 130.8 M167.1 143.3 C171.6 136.8, 176.2 132.3, 179.7 129.7 M168.3 157 C171.1 152.4, 179.1 145.9, 193.1 129.8 M166 157.7 C172.4 149.6, 180 141.7, 191.4 127.8 M168.9 168.4 C178.5 158.2, 186 149.5, 201.8 127.9 M169.3 166.9 C175.8 159, 184.6 149.5, 202.4 127.7 M178.8 169.5 C193.4 153.3, 206.9 138.8, 215.3 127.9 M180.6 167.7 C190.4 159.3, 198.6 146.5, 213.4 128.9 M193.2 169.8 C201.2 160, 206 153.2, 227.6 129.7 M191.6 167.8 C203.7 155.7, 217 142.3, 226.7 129.2 M206 168.5 C216 156.9, 226.3 147.7, 236.4 131.1 M203.7 168.6 C212 158.7, 220.9 147.8, 239.4 130 M218.3 168 C222.8 158.7, 229.4 149.3, 250.7 127.9 M215.5 168.3 C224.8 158.4, 231.9 150.4, 251 129.2 M228.8 169.1 C241 153.2, 251.7 137.6, 261.5 128.8 M229.3 169.1 C240.2 156, 251.1 140.5, 262.2 129.6 M240.6 168 C255.4 153.2, 267.2 140.6, 273.1 127.9 M240.7 168.1 C251.7 155.7, 263.5 141.3, 275 128.4 M250 169.7 C265.8 155.1, 278.9 137, 286.9 127.8 M251 168 C263.5 155.7, 274.7 142.8, 285.1 129.4 M263.3 167 C276.6 155.4, 287.8 140.6, 300 127.2 M264.3 169.1 C271 160, 279.7 148.7, 298.1 130 M277.2 167.1 C287.8 153.1, 298.9 141.8, 308.1 130.1 M275.5 168.9 C287.2 157.1, 296 143.7, 309.4 128.5 M289.6 166.4 C298.5 157.7, 307.8 144, 321.4 128.6 M288.6 168.6 C295.6 159.3, 305.5 149.7, 322.7 127.9 M299.5 167.6 C313.1 152.7, 326.7 138.5, 336 131 M299.6 168.3 C307.9 160.4, 315.1 151.5, 333.5 129.2 M313.4 167.3 C325.6 153.5, 337 137.4, 346.4 129.2 M310.6 169.4 C318.4 160.1, 325.9 152.7, 346.8 129.4 M321.8 169.9 C337 158.2, 345.5 143.2, 356.4 128.3 M324.2 169.4 C334.6 154.7, 346.9 142.1, 358 130.3 M337.1 166.3 C341.1 160, 347.5 155.1, 358.8 143.4 M336.5 167.5 C342.1 159.7, 349.7 153.9, 357.2 144.6 M347.7 168.8 C348.9 164.8, 353.4 163.2, 356.5 156.9 M347 168.3 C349.6 166.6, 350.9 164.3, 356.1 157.1"/><path class="sk-l2" d="M170.4 125.6 C206.5 130.1, 244.1 129.1, 348.9 128.1 M172.6 125.6 C209.6 126.7, 248.3 127, 350.1 126.6 M351 126 C354.8 127.5, 359.6 129.8, 360.7 134.8 M349.1 125.9 C358 125.6, 359.4 126.4, 361 133.9 M359.9 133.2 C357 140.3, 359.8 151.9, 358.1 164 M359 134.6 C358.2 143.3, 360.1 152.9, 359.7 162.2 M359 162 C359.3 166.5, 358.4 172, 350 169 M359.9 160.7 C359.9 165.8, 355.3 168.2, 350.2 170.7 M350.9 172.1 C307.4 167.9, 267.2 168, 174.2 168.3 M350.3 171 C290.2 170.1, 227.4 170, 172.3 170.2 M172 170 C165.5 170.4, 165.9 166.3, 163.2 163.5 M172.6 168.5 C168.5 169.7, 165.8 167.8, 165.5 161.2 M164.9 162.8 C165.1 157.5, 163.9 148.5, 165.6 132.4 M163.4 162.8 C165.1 153.9, 164.2 145.1, 163 135 M164 134 C166 127.6, 165.9 126.5, 174.2 125.3 M166.1 133.5 C165.1 129.5, 167.5 124.7, 173.9 125.9 M172 126 C172 126, 172 126, 172 126 M172 126 C172 126, 172 126, 172 126"/><text class="sk-t sk-b" x="371" y="156" font-size="20" text-anchor="start">100 layers</text><text class="sk-t" x="152" y="222" font-size="19.5" text-anchor="end">ByteNet</text><path class="sk-f4" d="M171.8 192L171.79999999999998 192Q179.6 192 179.6 199.8L179.6 228.2Q179.6 236 171.79999999999998 236L171.8 236Q164 236 164 228.2L164 199.8Q164 192 171.8 192Z"/><path class="sk-l4" d="M171.8 192 C171.8 192, 171.8 192, 171.8 192 M171.8 192 C171.8 192, 171.8 192, 171.8 192 M171.8 192 C178.1 193, 180.4 194.7, 181.6 201.8 M173.5 191.7 C175 193.3, 178.2 193.3, 182.1 198.9 M180.8 199.6 C180 207.3, 179 214.3, 181.5 230.1 M180.6 200.6 C179.9 207.8, 179.7 216, 178.9 227.4 M179.6 228.2 C177.5 235.4, 178.7 235.8, 171 236.9 M180.3 229.2 C177.9 233.5, 178.1 238.4, 173.2 236 M171.8 236 C171.8 236, 171.8 236, 171.8 236 M171.8 236 C171.8 236, 171.8 236, 171.8 236 M171.8 236 C166 234.5, 165.9 235.1, 162 229.1 M173.5 234.6 C168.8 234.9, 161.7 233.7, 161.8 230 M163.9 230.2 C163 217.2, 163 207.2, 166 198.7 M164.2 227.4 C163.4 222.9, 163.6 216.1, 164.8 199.5 M164 199.8 C162 194.1, 166.8 193.2, 171.3 193.2 M162.1 198.6 C164.9 194.2, 165.7 193.3, 172.1 189.7 M171.8 192 C171.8 192, 171.8 192, 171.8 192 M171.8 192 C171.8 192, 171.8 192, 171.8 192"/><text class="sk-t sk-b" x="191.6" y="222" font-size="20" text-anchor="start">8 layers</text><text class="sk-t sk-b" x="152" y="288" font-size="19.5" text-anchor="end">self-attention</text><path class="sk-f3" d="M166.5 258L166.5 258Q169 258 169 260.5L169 299.5Q169 302 166.5 302L166.5 302Q164 302 164 299.5L164 260.5Q164 258 166.5 258Z"/><path class="sk-l3" d="M166.5 258 C166.5 258, 166.5 258, 166.5 258 M166.5 258 C166.5 258, 166.5 258, 166.5 258 M166.5 258 C167.6 258.5, 170.1 257.9, 167 259.3 M167.3 257.4 C167.6 256, 171 258.6, 166.9 258.8 M170.5 260.9 C167.2 274.2, 167 290.3, 169.3 301.4 M168.8 261.5 C169.5 269.6, 169.5 278.7, 169.2 299.9 M169 299.5 C168.9 301.5, 169.4 304, 165.8 300.4 M169.6 298.4 C169.6 302.9, 166.4 303.4, 165 301.3 M166.5 302 C166.5 302, 166.5 302, 166.5 302 M166.5 302 C166.5 302, 166.5 302, 166.5 302 M166.5 302 C164.7 302.9, 165.9 301.3, 165.2 299.9 M165 300.6 C162.4 300.1, 162.6 301.3, 163.2 299 M162.9 298.3 C165.3 284.2, 162.1 270.9, 161.9 259.9 M164.9 299.4 C163.1 288.1, 164.2 274.2, 164.4 261 M164 260.5 C162.4 258.9, 166.1 259.9, 167.8 256.7 M162.6 258.5 C164.8 257.3, 167.3 256.9, 165.2 258.4 M166.5 258 C166.5 258, 166.5 258, 166.5 258 M166.5 258 C166.5 258, 166.5 258, 166.5 258"/><text class="sk-t sk-b" x="181" y="288" font-size="20" text-anchor="start">1 step</text></svg><figcaption>In short: how many steps a signal needs between two distant words. The numbers are the last row of the table above.</figcaption></figure>

> [!PAPER] · §2
> [![The self-attention paragraph of the Background section, with relating different positions of a single sequence and compute a representation of the sequence highlighted](/img/papers/transformer/p1-background-2.png)](/img/papers/transformer/p1-background-2.png)
>
> **What it says:** "Self-attention, sometimes called intra-attention is an attention mechanism relating different positions of a single sequence in order to compute a representation of the sequence."
>
> **What it means:**
>
> In translation attention, the decoder looks at the encoder: a German word looks at English words. That is attention between two sequences. **Self-attention** turns the look inward. The words of one sentence look at the other words of the same sentence.
>
> Why look inward? Because the meaning of a word depends on its neighbours. "Bank" next to "river" is not "bank" next to "money". After one step of self-attention, the vector of "bank" carries some of the vector of "river". It becomes a vector for "bank in this sentence". That is what "a representation of the sequence" means: one vector for each word, in its context.
>
> The idea was not new. The paper lists earlier uses in reading comprehension, summaries and sentence vectors. What was new is the next paragraph.

> [!DEFINITION] Self-attention
> Attention in which the words of one sequence attend to the words of the same sequence. Each word gets a new vector: a weighted average of the vectors of all the words, with the weights computed from the words themselves. The encoder of the Transformer uses only self-attention to read the input.

> [!PAPER] · §2
> [![The last paragraph of the Background section, with first transduction model relying entirely on self-attention and without using sequence-aligned RNNs or convolution highlighted](/img/papers/transformer/p1-background-3.png)](/img/papers/transformer/p1-background-3.png)
>
> **What it says:** "the Transformer is the first transduction model relying entirely on self-attention to compute representations of its input and output without using sequence-aligned RNNs or convolution."
>
> **What it means:**
>
> This sentence states what is new, and it is careful. Attention was not new. Self-attention was not new. What was new is a full translation model, encoder and decoder, with no recurrent layer and no convolution at all.
>
> "Sequence-aligned" is the precise word for the loop. A recurrent network aligns its computation with the order of the words: step 1 for word 1, step 2 for word 2. The Transformer drops this alignment.
>
> But word order still matters in language, and attention by itself ignores it. "dog bites man" and "man bites dog" contain the same words. So the model must get the order from somewhere else. [Part 2](part-2-the-architecture.md) shows the answer: position encodings, added to each word vector.

> [!TAKEAWAYS] Key takeaways
> - **The claim:** a translation model needs no recurrent layers and no convolutions. Attention alone can move all the information between words.
> - **Sequence transduction** turns one sequence into another, for example English into German. An encoder reads the input, and a decoder writes the output one token at a time.
> - **The problem with recurrence:** $$h_t = f(h_{t-1}, x_t)$$. Each state waits for the one before it, so the words of one sentence cannot be processed in parallel. In our one-number example, the trace of word 1 fell from 0.7616 to 0.0224 in six steps.
> - **On our laptop GPU,** one self-attention layer was 1.9 to 3.8 times faster than one GRU layer for 16 to 1,024 words. Attention's work grows with $$n^2$$, which Part 4 counts.
> - **Training is parallel, writing is not:** with teacher forcing, Marian scored a 14-token German sentence in 1 decoder call. Writing it took 14 calls.
> - **In code, the two claims are a few lines each.** Each attention row needs only the inputs, so all rows can start together; each RNN state needs the state before it. Our teacher-forced loss (0.2030) equals the library's, and our 14-call greedy loop gives the same scores as the single call, to 0.00001.
> - **Path length:** between two words 200 positions apart, a recurrent network needs 200 steps, a width-3 convolution stack 100 layers and a dilated stack 8. Self-attention needs 1.
> - **The price** of one-step links is a blur from averaging. Multi-head attention fixes it.
> - **The results:** 28.4 BLEU on WMT 2014 English-to-German, over 2 BLEU above the best earlier results, ensembles included. 41.8 BLEU on English-to-French after 3.5 days on 8 GPUs.
> - **A released model with the paper's base shapes** (opus-mt-en-de: 6 + 6 layers, d_model 512, 8 heads, d_ff 2048) has 74.4 million parameters. It chose "er" for "it", which links "it" to the dog.

**Next, in Part 2:** §3 and Figure 1 of the paper, the architecture. Part 2 opens the encoder and the decoder and follows each shape through the released model. It covers the residual connections, layer normalisation, the feed-forward layers, the embeddings and the position encodings.

<details>
<summary>Run it yourself</summary>

The script behind this part is [`code/papers/transformer/tx_part1.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/transformer/tx_part1.py). It loads the released translation model and translates one sentence. It works the recurrence by hand and times a GRU layer against an attention layer. It also compares teacher forcing with generation, and prints the path lengths. Every number is saved in `results/part1.json`. The second script, [`tx_part1_scratch.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/transformer/tx_part1_scratch.py), holds the code of the sections "The loop and the matrix product, in code", "Teacher forcing in code" and "Writing: one decoder call per token".

```bash
pip install torch transformers sentencepiece
python tx_part1.py           # downloads Helsinki-NLP/opus-mt-en-de (about 300 MB)
python tx_part1_scratch.py   # the loop and the matrix product, teacher forcing and the greedy loop by hand
```

<figure><img src="/img/papers/transformer/part1-run.png" alt="Terminal output of tx_part1.py: the shapes of the released model and its translation, the recurrence worked by hand, the GRU and attention timing table, teacher forcing against generation, and the path-length table" loading="lazy" /><figcaption>The full output of tx_part1.py, as it ran for this article.</figcaption></figure>

</details>

> [!TIP] Try it
> Follow a date through a small Transformer in your browser, step by step, and look inside the attention of a real translator: [the interactive demo](/papers/transformer/demo).

## The paper and the code

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) (NeurIPS 2017) · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [our scripts for this part](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)
