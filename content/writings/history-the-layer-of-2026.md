---
title: "The Layer of 2026: What Changed Since the Transformer"
description: "Pre-norm, RMSNorm, SwiGLU, RoPE, FlashAttention and shared keys: who replaced each part of the 2017 Transformer, when and why, with a small model changed step by step."
date: 2027-01-01
tags: [history, llm, deep-learning]
series: "How AI Got Here"
series_part: 25
motif: blocks
accent: "#f27aa0"
---

In February 2020, Noam Shazeer of Google ended a paper of a few pages with one of the most honest lines in the field. His small change to a part of the Transformer worked better, and he did not know why:

> "We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence."
>
> Noam Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202), 2020

It is a joke, and it is also true. The Transformer of 2017 is still the base of almost every language model. But if you open one layer of 2026, nearly every part has been exchanged. Each part has its own small story, its own people and its own reason.

> [!TIP] The whole idea in one minute
> A language model is a stack of equal layers. Each layer has **attention**, where tokens look at each other, and a **feed-forward network**, where each token is worked on alone.
>
> Since 2017 the skeleton stayed. The **norm** moved and became simpler. The feed-forward network got a **gate**. Positions became **rotations**. And attention learned to respect the slow memory of the chip, first in training and then in use. Most changes make the same model cheaper, not cleverer.

## The old layer and the new one

<figure class="fig"><svg viewBox="0 0 720 528" role="img" aria-label="Two stacks side by side. The 2017 layer adds sine positions, runs multi-head attention, then add and LayerNorm, a ReLU feed-forward, then add and LayerNorm. The 2026 layer runs RMSNorm, attention with RoPE and shared keys and values, a residual add, RMSNorm, a SwiGLU or mixture-of-experts feed-forward, and another residual add."><text class="t-title" x="10" y="22">One Transformer layer, 2017 and 2026</text><text class="t-note" x="170" y="44" text-anchor="middle">2017: "Attention Is All You Need"</text><text class="t-muted" x="170" y="388" text-anchor="middle">tokens in</text><rect class="box" x="70" y="310" width="200" height="40" rx="6"/><text class="t-note" x="170" y="326" text-anchor="middle">+ sine positions</text><text class="t-muted" x="170" y="343" text-anchor="middle">(added once, at the input)</text><polyline class="edge" points="170,366 170,350"/><polygon class="arrow" points="170.0,350.0 174.0,358.0 166.0,358.0"/><rect class="box-2" x="70" y="254" width="200" height="40" rx="6"/><text class="t-note" x="170" y="270" text-anchor="middle">Multi-head attention</text><text class="t-muted" x="170" y="287" text-anchor="middle">every head has its own K, V</text><polyline class="edge" points="170,310 170,294"/><polygon class="arrow" points="170.0,294.0 174.0,302.0 166.0,302.0"/><rect class="box" x="70" y="198" width="200" height="40" rx="6"/><text class="t-note" x="170" y="214" text-anchor="middle">Add, then LayerNorm</text><text class="t-muted" x="170" y="231" text-anchor="middle">(post-norm)</text><polyline class="edge" points="170,254 170,238"/><polygon class="arrow" points="170.0,238.0 174.0,246.0 166.0,246.0"/><rect class="box-3" x="70" y="142" width="200" height="40" rx="6"/><text class="t-note" x="170" y="158" text-anchor="middle">Feed-forward</text><text class="t-muted" x="170" y="175" text-anchor="middle">ReLU, 4d wide</text><polyline class="edge" points="170,198 170,182"/><polygon class="arrow" points="170.0,182.0 174.0,190.0 166.0,190.0"/><rect class="box" x="70" y="96" width="200" height="30" rx="6"/><text class="t-note" x="170" y="115.5" text-anchor="middle">Add, then LayerNorm</text><polyline class="edge" points="170,142 170,126"/><polygon class="arrow" points="170.0,126.0 174.0,134.0 166.0,134.0"/><polyline class="edge" points="170,96 170,80"/><polygon class="arrow" points="170.0,80.0 174.0,88.0 166.0,88.0"/><text class="t-muted" x="170" y="74" text-anchor="middle">next layer</text><text class="t-muted" x="30" y="462">Dense: every token uses every weight.</text><text class="t-muted" x="30" y="480">Encoder and decoder, for translation.</text><text class="t-muted" x="30" y="498">Base model: 65M parameters.</text><text class="t-note" x="530" y="44" text-anchor="middle">2026: a typical decoder (Llama 3, DeepSeek-V3)</text><text class="t-muted" x="530" y="424" text-anchor="middle">tokens in</text><rect class="box-on" x="430" y="346" width="200" height="40" rx="6"/><text class="t-note" x="530" y="362" text-anchor="middle">RMSNorm</text><text class="t-muted" x="530" y="379" text-anchor="middle">(pre-norm, before the block)</text><polyline class="edge" points="530,402 530,386"/><polygon class="arrow" points="530.0,386.0 534.0,394.0 526.0,394.0"/><rect class="box-2" x="430" y="290" width="200" height="40" rx="6"/><text class="t-note" x="530" y="306" text-anchor="middle">Attention with RoPE</text><text class="t-muted" x="530" y="323" text-anchor="middle">GQA or MLA: smaller store</text><polyline class="edge" points="530,346 530,330"/><polygon class="arrow" points="530.0,330.0 534.0,338.0 526.0,338.0"/><rect class="box" x="430" y="244" width="200" height="30" rx="6"/><text class="t-note" x="530" y="263.5" text-anchor="middle">Add (residual)</text><polyline class="edge" points="530,290 530,274"/><polygon class="arrow" points="530.0,274.0 534.0,282.0 526.0,282.0"/><rect class="box-on" x="430" y="198" width="200" height="30" rx="6"/><text class="t-note" x="530" y="217.5" text-anchor="middle">RMSNorm</text><polyline class="edge" points="530,244 530,228"/><polygon class="arrow" points="530.0,228.0 534.0,236.0 526.0,236.0"/><rect class="box-3" x="430" y="142" width="200" height="40" rx="6"/><text class="t-note" x="530" y="158" text-anchor="middle">SwiGLU feed-forward,</text><text class="t-muted" x="530" y="175" text-anchor="middle">often a mixture of experts</text><polyline class="edge" points="530,198 530,182"/><polygon class="arrow" points="530.0,182.0 534.0,190.0 526.0,190.0"/><rect class="box" x="430" y="96" width="200" height="30" rx="6"/><text class="t-note" x="530" y="115.5" text-anchor="middle">Add (residual)</text><polyline class="edge" points="530,142 530,126"/><polygon class="arrow" points="530.0,126.0 534.0,134.0 526.0,134.0"/><polyline class="edge" points="530,96 530,80"/><polygon class="arrow" points="530.0,80.0 534.0,88.0 526.0,88.0"/><text class="t-muted" x="530" y="74" text-anchor="middle">next layer</text><text class="t-muted" x="390" y="462">Decoder only; 128K to 1M+ tokens.</text><text class="t-muted" x="390" y="480">Often sparse: a few experts per token.</text><text class="t-muted" x="390" y="498">Llama 3 405B: 126 layers deep.</text><line class="edge-dim" x1="360" y1="36" x2="360" y2="510"/></svg><figcaption>The layer of 2017 and a typical layer of 2026. The same skeleton, other parts.</figcaption></figure>

We will go through the parts in the order of time. Other pages of this site explain several of them in full, so this page tells the story and gives the links.

## 2018 and 2019: the norm moves, then gets simpler

### From the main road to the side road

A token travels through the layers as a vector, a long list of numbers. That is the main road. Each block reads the vector, works on a side road, and *adds* its result back to it.

A deep network multiplies numbers again and again. They can grow without limit or shrink to nothing. A **normalisation layer** brings each vector back to a standard size.

The Transformer of 2017 did that on the main road: add the result of a block, then normalise everything ("post-norm"). GPT-2, in 2019, moved the norm to the input of each block ("pre-norm"). Its paper says this was similar to an earlier network for images.

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="Two roads through a layer. In 2017 the norm stands on the main road, so the signal must pass through it. Later the norm stands on the side road, and the main road stays free."><text class="sk-t sk-cbad sk-b" x="20" y="32" font-size="21" text-anchor="start">2017: the norm is on the main road</text><path class="sk-l1 sk-thick" d="M18.4 119 C83.4 121.8, 144.1 121.6, 328.8 119 M19.6 119.9 C127.6 122.6, 237.1 122.6, 330 119.4"/><path class="sk-fbad" d="M346 94L422 94Q434 94 434 106L434 134Q434 146 422 146L346 146Q334 146 334 134L334 106Q334 94 346 94Z"/><path class="sk-lbad" d="M346.9 95.9 C360.6 92.6, 378.1 93.6, 421.6 95.3 M345.8 93 C374.7 93, 402 94.6, 422.4 92.9 M422 94 C431.8 92.1, 434 96.7, 434.9 104.5 M421.8 94.4 C428.8 95.2, 432.8 98.7, 435.1 107.4 M434.3 104.1 C432.5 113.2, 433.8 119.9, 432 136 M434.3 106.3 C434.1 112.6, 433.4 117.4, 433 133.9 M434 134 C434.7 140, 428.6 148.1, 420.8 145.7 M435.1 132.5 C435.3 142.3, 429.7 146.1, 421.9 148 M420.6 146.4 C392.7 145.5, 362.1 147.4, 348.2 147.7 M422.6 147 C401.6 146.6, 379 146.1, 346 145.9 M346 146 C340.1 145.9, 336 139.9, 335.5 132.1 M344.3 144.4 C338.9 147.3, 333.9 142.9, 332.6 132.8 M332.6 132.5 C334 126.6, 334.8 116.9, 334.8 107.8 M334.2 133.5 C334 125.8, 333.3 118.5, 333.9 105.2 M334 106 C335.1 95.8, 339.6 93.1, 344.6 93.9 M335.2 106.9 C335.4 96.1, 337.1 92.4, 346 93.5 M346 94 C346 94, 346 94, 346 94 M346 94 C346 94, 346 94, 346 94"/><text class="sk-t sk-b" x="384" y="126.8" font-size="20" text-anchor="middle">norm</text><path class="sk-l1 sk-thick" d="M437.7 120.7 C468.4 118.7, 495.3 120.8, 584.9 119.5 M438.2 120.4 C495.2 119.5, 553.4 120.4, 584.9 120.9"/><path class="sk-l1" d="M583.4 119.9 C581.3 121.9, 579.7 122.9, 572.1 127.5 M584.2 119.9 C581.4 121, 579.2 122.6, 572.5 126.9"/><path class="sk-l1" d="M584.6 119.5 C581.9 119, 580.2 117.7, 572.6 113.4 M584.3 120.4 C581.7 118.9, 579.2 117.2, 572.7 113.4"/><path class="sk-l0" d="M70.3 117.7 C79.7 108.8, 92.1 102.6, 126.5 76.6 M69.1 116.2 C84.5 107, 98.6 96.3, 126 78"/><path class="sk-l0" d="M125.7 78.2 C124.8 80, 124 83.3, 121.2 90.2 M125.8 77.8 C124.3 81.5, 122.5 84.2, 120.7 89.7"/><path class="sk-l0" d="M125.2 77.8 C124 77.5, 120.1 79, 112.6 78.5 M126 78.3 C121.8 78.3, 118.3 78.5, 113.4 78.5"/><path class="sk-f2" d="M142 52L248 52Q260 52 260 64L260 86Q260 98 248 98L142 98Q130 98 130 86L130 64Q130 52 142 52Z"/><path class="sk-l2" d="M142.9 50.3 C162.3 54.9, 184 51.2, 248.1 54.1 M142.3 52 C176.6 51.6, 209.1 51, 247.2 51.2 M248 52 C254.7 51, 261.9 56.5, 259.2 62 M246.3 50.7 C254.7 50.1, 261.8 53.8, 259.2 65.1 M258 66.2 C260.9 71.9, 258.4 77.8, 259.8 87.8 M260.6 63.3 C260.6 70.1, 261.2 76.1, 260.5 85.7 M260 86 C261.5 93.9, 255.9 97.7, 247.7 97.7 M260.2 87.4 C257.6 95.5, 255.7 96.6, 248.1 100.2 M249 100.1 C209.5 95.4, 172.8 95.5, 144.1 98.8 M248.7 98.9 C214.2 98.3, 180.2 98.2, 141.9 98.8 M142 98 C135.5 97.5, 131.8 93.6, 132.1 84.9 M144 96.9 C132.9 98.8, 131.4 93.5, 128.4 88.5 M130.3 84 C130.3 82.4, 130.7 75.2, 129.1 64.9 M130.8 85.5 C130.9 80.4, 130.6 74.3, 129.1 64.9 M130 64 C129.6 57.7, 133.9 51.7, 144.1 52 M129.8 64.3 C130.4 56, 136.5 53.8, 141 50.7 M142 52 C142 52, 142 52, 142 52 M142 52 C142 52, 142 52, 142 52"/><text class="sk-t" x="195" y="81.8" font-size="20" text-anchor="middle">attention</text><path class="sk-l0" d="M263.7 79.6 C270.1 83.8, 275.4 86.5, 291.4 104.3 M264.7 77.2 C272.7 86.9, 282 96.8, 289.7 102.9"/><path class="sk-l0" d="M289.4 104.2 C286.9 103.2, 284.4 102.1, 276.8 100.3 M290.4 104.2 C285.2 102.7, 280.6 101.7, 277.4 101.2"/><path class="sk-l0" d="M290.6 103.7 C289.5 101.1, 288.7 98.5, 286.8 91.8 M289.7 103.9 C289.1 99, 287.7 94.1, 287.1 91.6"/><circle class="sk-f3" cx="302" cy="120" r="15"/><path class="sk-l3" d="M296.4 105.9 C298.8 104.5, 303.1 104.2, 305.8 104.9 C308.5 105.7, 310.6 108, 312.3 110.6 C314.1 113.2, 316.6 117.2, 316.4 120.6 C316.2 123.9, 313.4 128.5, 311.2 130.8 C309 133.2, 305.8 134.2, 303 134.7 C300.3 135.2, 297.3 135.4, 294.9 133.7 C292.5 132.1, 289.9 127.9, 288.7 124.7 C287.6 121.5, 286.5 117.6, 288.1 114.3 C289.8 111, 296.5 106.3, 298.6 104.8 C300.7 103.2, 301.1 104.4, 300.9 104.9 M296 107.5 C298.5 106.2, 302 106.1, 305.1 106.7 C308.2 107.2, 312.8 108.2, 314.6 110.7 C316.5 113.3, 316.7 118.7, 316.2 122.2 C315.7 125.7, 313.7 129.5, 311.6 131.9 C309.4 134.3, 305.9 136.6, 303.2 136.7 C300.4 136.8, 297.6 134.6, 295.2 132.4 C292.7 130.2, 289.2 126.7, 288.3 123.6 C287.3 120.4, 288.4 116.6, 289.4 113.6 C290.5 110.5, 293.2 106.4, 294.4 105.3 C295.6 104.2, 296.2 106.8, 296.4 107.2"/><text class="sk-t sk-b" x="302" y="126.8" font-size="20" text-anchor="middle">+</text><text class="sk-t sk-c3 sk-b" x="20" y="212" font-size="21" text-anchor="start">since GPT-2: the norm is on the side road</text><path class="sk-l1 sk-thick" d="M19.6 316.6 C132.7 319.4, 245.2 318.6, 583.2 316.8 M20 316.1 C148 316.8, 276.4 317, 583.7 316"/><path class="sk-l1" d="M583.2 316.1 C582.3 317.5, 579.7 318.6, 572.6 322.8 M584.1 315.8 C580.9 317.2, 578.4 318.9, 572.8 322.6"/><path class="sk-l1" d="M584.3 315.7 C581.3 314.5, 580.2 313.2, 573.1 308.8 M584.3 316.3 C581.3 314.6, 578.3 312.6, 573 309.1"/><path class="sk-l0" d="M69.7 310 C79.4 302.2, 87 295.8, 117.9 273.1 M69 312.1 C83.1 301.2, 96.4 288.3, 116.7 271.2"/><path class="sk-l0" d="M115.4 272.4 C114.5 275.2, 114.5 277.1, 111.6 284.1 M115.8 271.7 C114.5 276.1, 113.1 280, 111.6 284"/><path class="sk-l0" d="M116.6 272 C113.4 272.8, 111.6 273.1, 103.3 275 M115.9 272.2 C112.1 273, 107.5 273.6, 103 274.6"/><path class="sk-f3" d="M132 244L200 244Q212 244 212 256L212 278Q212 290 200 290L132 290Q120 290 120 278L120 256Q120 244 132 244Z"/><path class="sk-l3" d="M132.3 243 C147.5 244, 158.6 244.9, 201.5 244.2 M132.1 243.9 C156.6 244, 179.5 243.1, 199.9 244.6 M200 244 C210 246.1, 212.6 246.4, 211 258.2 M202.2 244.6 C207.2 246, 209.9 247.1, 211.2 253.7 M213.4 255.8 C211.4 263.3, 212.4 270.4, 211.5 279.6 M212.5 255 C211.4 265.1, 211.8 273, 212.9 278 M212 278 C213.6 285.7, 207.3 291.8, 201 288.4 M210.7 278.2 C210.4 285.1, 206.3 288.5, 198.9 289.7 M201.5 288.5 C184.6 291.6, 170 290.9, 134.1 291.8 M200.5 290.8 C179.8 289.1, 159.9 290.2, 132.3 290 M132 290 C122.7 290.2, 121.5 285.1, 117.9 280 M133.5 289.6 C122.6 292.3, 121.6 288.3, 118.8 279.8 M118.1 275.8 C121.2 272.4, 121.5 270.8, 118.8 258 M119.9 277.9 C121 271.8, 121 266.8, 121 255.5 M120 256 C119.8 247.1, 121.9 242.7, 131.5 243 M120.2 257.3 C118.8 250.1, 123 244.6, 133.8 242.9 M132 244 C132 244, 132 244, 132 244 M132 244 C132 244, 132 244, 132 244"/><text class="sk-t sk-b" x="166" y="273.8" font-size="20" text-anchor="middle">norm</text><path class="sk-l0" d="M215.1 264.8 C221.7 266.6, 229.8 268.6, 246.4 265.5 M216.5 266.1 C227.9 267.1, 240.5 267.8, 248.4 267.4"/><path class="sk-l0" d="M247.2 267.4 C246.2 267.8, 242.9 270.3, 236.8 274.1 M248.3 267.2 C243.3 269.5, 238.9 272.2, 237.2 273.7"/><path class="sk-l0" d="M248.3 267 C245.3 266.3, 243.4 265, 237.2 260.1 M247.7 266.9 C245.9 265.4, 243.3 263.7, 236.5 260.2"/><path class="sk-f2" d="M264 244L370 244Q382 244 382 256L382 278Q382 290 370 290L264 290Q252 290 252 278L252 256Q252 244 264 244Z"/><path class="sk-l2" d="M263.7 242.8 C285.7 246.3, 307.7 243.2, 368 245.9 M263.5 245 C289.7 243.4, 314.5 244.4, 369.5 243.5 M370 244 C377.7 244.1, 383.7 246.9, 382.6 254.1 M368.8 243.7 C377.9 242.8, 383.1 246.2, 383 255.6 M380.2 258.1 C381.3 260.7, 380.8 268.2, 383.8 279.5 M382.1 255.7 C381.9 264.9, 383 272.4, 381.9 278.5 M382 278 C382.8 288, 379.9 291.7, 371.5 291.5 M380.2 278.6 C379.8 286.5, 380 289.8, 367.6 292 M369.7 292 C337.7 288.4, 306.6 288.6, 266.1 289.4 M370.2 290.7 C345.8 290.3, 320.3 290.2, 264.9 290.6 M264 290 C256.8 291.2, 253.4 287.3, 253.9 278 M265.7 289.9 C256.3 289.1, 252.3 287.5, 251.4 280.5 M250.4 276.1 C250.1 272.9, 250.8 267.4, 252.3 255.6 M252.5 278.2 C252.3 272.4, 251.9 264.5, 251.3 256.8 M252 256 C253.5 249.3, 258 245.5, 266.1 241.9 M253.9 254.4 C250.2 250.4, 258.4 245.1, 264.5 243.8 M264 244 C264 244, 264 244, 264 244 M264 244 C264 244, 264 244, 264 244"/><text class="sk-t" x="317" y="273.8" font-size="20" text-anchor="middle">attention</text><path class="sk-l0" d="M384.4 274.1 C392 277.5, 400.6 281.3, 425.3 300.2 M385.9 272.2 C396.4 278.8, 408 286.5, 426 299.3"/><path class="sk-l0" d="M426.6 300.3 C423.3 299.5, 420.8 299.1, 413.3 298.5 M426.1 299.8 C422 299.4, 418.6 299.9, 413.2 298.7"/><path class="sk-l0" d="M426.1 299.9 C425.5 297, 424.4 294.8, 421.4 288.5 M426.2 300.3 C424.5 296.7, 423.1 292.8, 421 288.5"/><circle class="sk-f3" cx="440" cy="316" r="15"/><path class="sk-l3" d="M434.7 300.8 C437.4 299.3, 441.5 299.9, 444.5 301 C447.4 302.1, 451.1 304.3, 452.6 307.5 C454.2 310.7, 454.2 316.5, 453.6 319.9 C453 323.4, 451.2 326.1, 449 328 C446.8 330, 443.7 331.7, 440.6 331.6 C437.4 331.4, 432.3 329.1, 430 327.1 C427.7 325.1, 427.2 322.6, 426.7 319.6 C426.2 316.6, 425.5 312.1, 427 308.9 C428.6 305.6, 434 301.3, 435.8 300 C437.6 298.6, 437.9 300.5, 438 300.7 M444.4 302.8 C446.9 303.6, 449.5 305.3, 450.8 307.9 C452.2 310.5, 453 315, 452.7 318.4 C452.4 321.7, 451 325.4, 449.1 327.9 C447.2 330.4, 444.3 333.3, 441.3 333.3 C438.4 333.2, 433.8 329.9, 431.4 327.8 C429 325.6, 427.9 323.3, 427.1 320.2 C426.3 317, 425.4 312, 426.7 309 C428 306, 431.6 303.1, 434.7 301.9 C437.9 300.7, 444 301.5, 445.7 301.7 C447.4 301.8, 445 302.5, 445 302.9"/><text class="sk-t sk-b" x="440" y="322.8" font-size="20" text-anchor="middle">+</text><text class="sk-t sk-c1" x="584" y="352" font-size="20" text-anchor="end">the main road stays free</text></svg><figcaption>With the norm on the side road, a clear path runs from the last layer to the first. Corrections can travel along it without being rescaled at every layer.</figcaption></figure>

Why does it help? In 2020, Ruibin Xiong and colleagues worked it out. With the norm on the main road, the corrections near the last layers are very large at the start of training. So training must start with very small steps, a phase called **warm-up**. With pre-norm the corrections have a normal size from the start.

### Leave out the mean

In 2019, Biao Zhang and Rico Sennrich asked which half of the usual norm is needed. LayerNorm does two things: it moves the average to zero, and it fixes the size. They wrote that "re-centering" may be "dispensable". So they left it out:

$$
\text{RMSNorm}(x)_i = \frac{x_i}{\sqrt{\frac{1}{d} \sum_{j=1}^{d} x_j^2 + \epsilon}} \; g_i
$$

$$x$$ is the vector of one token, with $$d$$ numbers. The root is the **root mean square**: square each number, take the average, take the root. $$\epsilon$$ is a tiny number that prevents a division by zero. $$g_i$$ is a learned scale.

Take $$x = [1, 2, 3, 4]$$ and $$g = 1$$. The average of the squares is $$30/4 = 7.5$$, and its root is 2.739. The result is $$[0.365, 0.730, 1.095, 1.461]$$. The direction of the vector is the same; only its length changed. In their tests the quality was about the same, and the running time was 7% to 64% lower. The largest gain came from a version that reads only a part of the vector.

## 2020: a gate in the feed-forward network

Most weights of a simple model are in its feed-forward networks. In 2017 that was: make the vector wider, set negative numbers to zero, make it narrow again. In 2016, Yann Dauphin and colleagues at Facebook had used another design in networks for language: a **gate**. Shazeer tried that idea inside the Transformer, in several versions. The winner that spread is **SwiGLU**:

$$
\text{FFN}(x) = \big( \text{SiLU}(x W) \odot x V \big) W_2, \qquad \text{SiLU}(z) = \frac{z}{1 + e^{-z}}
$$

$$W$$ and $$V$$ are two matrices that make the vector $$x$$ wider, and $$W_2$$ makes it narrow again. The sign $$\odot$$ means: multiply number by number. One path carries the content. The other path decides how much of it passes, like a tap. **SiLU** is a smooth curve: large numbers pass, very negative ones become almost zero.

Take one place where $$xW = 2$$ and $$xV = 3$$. SiLU(2) is 1.7616, so $$1.7616 \times 3 = 5.285$$ goes on. If $$xV$$ were 0, nothing would pass.

Three matrices instead of two would cost more. So the inner width is made smaller, about $$\frac{8}{3}d$$ and not $$4d$$. Then both designs have $$8d^2$$ weights, and the comparison is fair.

> [!PAPER] Shazeer (2020), GLU Variants Improve Transformer · §4 Conclusions · page 3
> [![The conclusion of the GLU variants paper, with We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence highlighted](/img/writings/history/h-swiglu.png)](/img/writings/history/h-swiglu.png)
>
> **What it says:** the new versions give better results, are "simple to implement, and have no apparent computational drawbacks".
>
> **What it means:**
>
> Much of a modern layer was found in this way: try some versions and keep the one with the lower loss. SwiGLU is now in Llama, Qwen, DeepSeek and Mistral models. The explanation is still incomplete.

It is not the last word. Kimi K3, from 2026, uses a changed version called SiTU-GLU, because its makers saw numbers grow too large in a very large model.

## 2021: positions become rotations

In attention, each token makes three vectors: a **query** $$q$$, a **key** $$k$$ and a **value** $$v$$. The query of token $$i$$ is compared with the keys of all tokens $$j$$ up to $$i$$:

$$
a_{ij} = \frac{\exp(q_i \cdot k_j / \sqrt{d_h})}{\sum_{r \le i} \exp(q_i \cdot k_r / \sqrt{d_h})}, \qquad y_i = \sum_{j \le i} a_{ij} v_j
$$

$$d_h$$ is the length of these vectors. The fraction is a **softmax**: it turns scores into shares that add up to 1. With scores 0 and $$\ln 3$$ the shares are $$\frac14$$ and $$\frac34$$. If the values are 2 and 6, the output is $$0.5 + 4.5 = 5$$.

Nothing in this formula knows the order of words. The Transformer of 2017 added a pattern of waves to each token at the input. [The page on positions before RoPE](attention-position-before-rope.md) tells about the many attempts that followed.

In early 2021, Jianlin Su, of Zhuiyi Technology in Shenzhen, described another way in a series of blog posts in Chinese. In April of that year his paper appeared. In the same days, the open group EleutherAI wrote [an English article](https://blog.eleuther.ai/rotary-embeddings/) about it and tested it in their own models. That is how the idea travelled.

The idea is a clock hand. Take two numbers of a token's vector as the tip of a hand. Turn the hand a little for each position in the text.

<figure class="fig sketch"><svg viewBox="0 0 600 340" role="img" aria-label="Two pairs of clock hands. The words cat and sat are two places apart at the start of a text and also later. All hands have turned, but the angle between the two hands is the same."><circle class="sk-f0" cx="140" cy="130" r="95"/><path class="sk-l0" d="M109.7 39.6 C119.2 34.1, 131.9 32.8, 143.5 33.4 C155 34.1, 168.5 38.4, 178.9 43.6 C189.2 48.9, 197.8 56.1, 205.4 64.9 C213 73.7, 220.3 84.8, 224.3 96.6 C228.3 108.3, 229.9 122.9, 229.3 135.3 C228.8 147.7, 225.8 159.9, 220.9 170.9 C215.9 181.9, 207.8 193.1, 199.5 201.3 C191.3 209.5, 181.9 215.8, 171.2 219.9 C160.4 224, 146.6 226.2, 135 225.7 C123.4 225.3, 111.7 222.3, 101.5 217.2 C91.3 212, 81.3 203.8, 73.8 194.8 C66.3 185.9, 60.4 175, 56.5 163.5 C52.5 151.9, 49.7 138, 50.1 125.6 C50.5 113.2, 53.7 100.3, 58.7 89.1 C63.7 78, 71.3 66.8, 80.1 58.6 C88.9 50.4, 105.8 42.8, 111.5 39.9 C117.2 37, 113.5 39.7, 114.1 41.1 M130.3 33.8 C140.5 31.3, 154.3 34.6, 165.2 38.4 C176.2 42.2, 187.1 49.1, 196.2 56.7 C205.4 64.3, 214.7 73, 220.3 83.9 C225.9 94.8, 229.2 109.6, 229.9 122.2 C230.7 134.9, 228.4 148.4, 224.8 159.8 C221.2 171.3, 215.4 181.8, 208.2 190.9 C200.9 200.1, 191.1 208.9, 181.3 214.7 C171.5 220.6, 161 225.1, 149.4 226 C137.9 227, 123.3 224.1, 112.1 220.2 C100.9 216.4, 90.9 210.6, 82.1 203.1 C73.2 195.7, 64.1 186.2, 59 175.6 C54 165.1, 52.3 151.9, 51.7 139.6 C51.1 127.4, 52.1 113.6, 55.2 101.9 C58.3 90.3, 63.2 79.3, 70.4 69.6 C77.6 60, 88.4 49.6, 98.5 44 C108.5 38.4, 125 37.5, 130.7 36.1 C136.4 34.6, 132.3 34.2, 132.6 35.4"/><path class="sk-l1 sk-thick" d="M140.9 131.9 C141.9 113, 147 97.8, 153.9 50.5 M139.8 129 C146.7 99.4, 151.1 71.1, 154.6 48.2"/><path class="sk-l1" d="M154.1 49.5 C155.7 51.1, 155.7 54.3, 159.2 61.2 M154.3 49.4 C156 53.7, 158.2 58.8, 159.2 61.7"/><path class="sk-l1" d="M153.7 49.1 C152.1 51.8, 151 53.4, 145 59.8 M154.4 49.1 C152.2 51, 150.6 53.2, 145.4 59.3"/><text class="sk-t sk-c1 sk-b" x="160.4904849646978" y="26.701531662632704" font-size="20" text-anchor="middle">cat</text><path class="sk-l2 sk-thick" d="M141.6 128.5 C155.6 125, 172.5 119.6, 216.3 102.3 M141 131 C159.2 123.7, 177.4 116.8, 216.6 102.3"/><path class="sk-l2" d="M217.2 102.6 C214.6 103.9, 213.4 106.4, 209.1 111.6 M216.7 102 C215.1 104.9, 212.9 107.1, 208.9 112.1"/><path class="sk-l2" d="M216.7 102.2 C214.5 101.2, 212.2 101.6, 205 99.9 M216.9 101.7 C213.4 101.5, 209.6 100.2, 204.5 99.4"/><text class="sk-t sk-c2 sk-b" x="250.8837292527372" y="98.6937439475251" font-size="20" text-anchor="middle">sat</text><text class="sk-t" x="140" y="276" font-size="20" text-anchor="middle">places 1 and 3</text><circle class="sk-f0" cx="450" cy="130" r="95"/><path class="sk-l0" d="M436.5 40.1 C446.9 37.3, 460.7 38.2, 471.9 40.9 C483.2 43.6, 495 49.4, 504.1 56.5 C513.1 63.6, 520.4 73.4, 526.3 83.4 C532.3 93.4, 537.9 104.7, 539.7 116.3 C541.5 128, 540.3 141.6, 537.3 153.3 C534.4 164.9, 529.2 177, 522.1 186.2 C515.1 195.4, 504.9 202.7, 495 208.5 C485.2 214.3, 474.3 219.2, 463 221.1 C451.7 223, 438.3 222.7, 427.2 219.7 C416.1 216.6, 405.9 210.1, 396.7 202.8 C387.5 195.6, 377.9 185.8, 372.1 176 C366.3 166.1, 363.3 155.3, 361.9 143.7 C360.5 132.1, 360.9 118, 363.7 106.3 C366.6 94.7, 372.4 83, 379.1 73.8 C385.9 64.7, 394 57, 404.3 51.3 C414.5 45.6, 434.4 41.3, 440.5 39.7 C446.6 38, 440.9 40, 440.9 41.2 M480.9 44.5 C491.2 46.8, 502.4 53.9, 510.8 61.8 C519.3 69.7, 526.7 81.2, 531.5 91.9 C536.4 102.7, 539.7 114.5, 540 126.4 C540.3 138.4, 537.6 152.1, 533.5 163.4 C529.3 174.7, 522.9 185.8, 515.1 194.4 C507.3 203, 497 210, 486.6 214.8 C476.3 219.6, 464.5 223.1, 453.1 223.2 C441.8 223.3, 429.5 219.8, 418.6 215.2 C407.6 210.6, 395.5 203.5, 387.2 195.5 C378.8 187.6, 373.2 178.2, 368.4 167.7 C363.6 157.3, 359 144.4, 358.7 132.6 C358.3 120.9, 362.1 108.3, 366.5 97.1 C370.9 86, 377 74.3, 384.9 65.8 C392.9 57.3, 403.7 51, 413.9 46.3 C424.2 41.6, 435.2 37.7, 446.5 37.6 C457.8 37.5, 476 44.4, 481.8 45.7 C487.6 47.1, 482 44.3, 481.3 45.6"/><path class="sk-l1 sk-thick" d="M450.9 128.3 C459.3 144.8, 470.3 153.7, 502.8 194.9 M450.3 130 C468 150, 483.5 169.5, 501.9 192"/><path class="sk-l1" d="M502.6 193.4 C500.6 192.2, 498.2 190.5, 490.9 188.7 M503 192.5 C498.5 191.4, 494.5 190.3, 490.3 188.2"/><path class="sk-l1" d="M502.2 193 C501.8 190.2, 501.3 187.1, 500.1 179.5 M503.1 193 C501.8 188.1, 501 183.5, 500.7 180.3"/><text class="sk-t sk-c1 sk-b" x="525.8489379430116" y="222.79697762932554" font-size="20" text-anchor="middle">cat</text><path class="sk-l2 sk-thick" d="M451.6 129.3 C444.7 144.5, 438.7 159.8, 421.6 208.2 M449.3 129.7 C441.1 159.5, 430 188.8, 422.6 207.7"/><path class="sk-l2" d="M422.1 206.4 C422.2 203.8, 421.5 201.6, 419.8 194.1 M421.8 206.7 C421.6 204.2, 420.8 202.1, 419.8 194.4"/><path class="sk-l2" d="M421.6 207.6 C423.8 206, 425.5 203.6, 431.3 199.6 M422 207.2 C424.1 204.9, 426.8 203.3, 431.8 198.9"/><text class="sk-t sk-c2 sk-b" x="409.6416230875711" y="242.24557352802174" font-size="20" text-anchor="middle">sat</text><text class="sk-t" x="450" y="276" font-size="20" text-anchor="middle">places 101 and 103</text><text class="sk-t sk-b" x="300" y="324" font-size="20" text-anchor="middle">both hands turned; the angle stayed the same</text></svg><figcaption>Attention compares directions. The turning changes the angle between two hands only by how far apart the words are.</figcaption></figure>

This is **rotary position embedding**, or RoPE. Its key fact fits in one line:

$$
\big( R(m\theta)\, q \big)^{\top} \big( R(n\theta)\, k \big) = q^{\top} R\big( (n - m)\theta \big)\, k
$$

$$q$$ and $$k$$ are two numbers each. They come from the query of one token, which says what it looks for, and the key of another, which says what that one offers. $$R$$ turns a pair by an angle. $$m$$ and $$n$$ are the two positions, and $$\theta$$ is the angle for one step. On the right side, only the distance $$n - m$$ is left.

Check it with $$q = (1, 0.5)$$, $$k = (0.8, -0.2)$$ and $$\theta = 0.3$$. At positions 3 and 1 the score is 0.2389. At positions 102 and 100 it is again 0.2389. At positions 5 and 1, four apart, it is $$-0.3056$$.

Turn the hands yourself.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_h7_hands"></div><figcaption>The two hands of the example. Each turns by 0.3 for every position, and the middle dial compares them. Positions 3 and 1 and positions 102 and 100 give the same angle. Press "5 and 1": another distance, another angle.</figcaption></figure>

> [!PAPER] Su et al. (2021), RoFormer: Enhanced Transformer with Rotary Position Embedding · Figure 1 · page 5
> [![Figure 1 of the RoFormer paper: a query or key pair x1, x2 at position m is rotated by m theta to give the position-encoded pair; below, each pair of the vector gets its own theta, for positions 1 to 6](/img/writings/history/h-rope-fig.png)](/img/writings/history/h-rope-fig.png)
>
> **What it says:** "Implementation of Rotary Position Embedding (RoPE)."
>
> **What it means:**
>
> The top box is the clock hand. The lower box is a whole vector, cut into pairs. Each pair turns at its own speed: fast pairs see near words, slow pairs see far ones. Nothing is added to the vector, and nothing new is learned.

<figure class="fig"><svg viewBox="0 0 720 380" role="img" aria-label="Two circles. On the left, a query rotated for position 3 and a key rotated for position 1. On the right, the same vectors rotated for positions 7 and 5. The angle between them is the same in both, so the dot product is 0.2389 in both."><text class="t-title" x="10" y="22">RoPE: turn each pair of numbers by an angle that grows with position</text><text class="t-note" x="190" y="50" text-anchor="middle">positions 3 and 1</text><line class="axis" x1="75" y1="190" x2="305" y2="190"/><line class="axis" x1="190" y1="305" x2="190" y2="75"/><circle class="box-ghost" cx="190" cy="190" r="105"/><line class="edge-on" x1="190" y1="190" x2="211.6" y2="87.2"/><polygon class="arrow-on" points="211.6,87.2 213.9,95.9 206.0,94.3"/><text class="t-note" x="213.652" y="81.4585" text-anchor="start">q at position 3</text><line class="edge-2" x1="190" y1="190" x2="294.8" y2="184.2"/><polygon class="arrow-2" points="294.8,184.2 287.1,188.7 286.6,180.7"/><text class="t-note" x="304.826" y="187.676" text-anchor="start">k at position 1</text><text class="t-note" x="530" y="50" text-anchor="middle">positions 7 and 5: both turned 4θ more</text><line class="axis" x1="415" y1="190" x2="645" y2="190"/><line class="axis" x1="530" y1="305" x2="530" y2="75"/><circle class="box-ghost" cx="530" cy="190" r="105"/><line class="edge-on" x1="530" y1="190" x2="442.1" y2="132.6"/><polygon class="arrow-on" points="442.1,132.6 450.9,133.7 446.6,140.4"/><text class="t-note" x="433.677" y="131.175" text-anchor="end">q at 7</text><line class="edge-2" x1="530" y1="190" x2="562.6" y2="90.2"/><polygon class="arrow-2" points="562.6,90.2 563.9,99.0 556.3,96.6"/><text class="t-note" x="565.714" y="84.6861" text-anchor="start">k at 5</text><text class="t-note" x="360" y="340" text-anchor="middle">The angle between q and k is the same in both pictures, so the dot product is the same: 0.2389.</text><text class="t-muted" x="360" y="362" text-anchor="middle">Attention sees only the distance, 2 tokens, not where the pair sits. (θ = 0.3, from our script.)</text></svg><figcaption>The same query and key at two places in a text. The angle between them is equal.</figcaption></figure>

[The page on RoPE](attention-rope.md) explains the speeds and the base. Long texts need slower hands, and [reading more than it was trained on](attention-longer-than-trained.md) covers the methods. Llama 3, for example, went from 8K to 128K tokens in six steps.

## Change one part at a time

Do these parts really help? We took a small Transformer of six layers that predicts the next letter, and changed one part at a time.

<figure class="fig"><svg viewBox="0 0 720 256" role="img" aria-label="Mean test loss: the layer of 2017 1.482, + norm before the block 1.509, + RMSNorm 1.513, + SwiGLU 1.463, + RoPE 1.404."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-note" x="214.0" y="41.0" text-anchor="end">the layer of 2017</text><line class="l1" x1="506.1" y1="36" x2="510.7" y2="36"/><g class="mark"><title>seed 0: 1.481</title><circle class="s1 ring" cx="506.1" cy="36.0" r="5"/></g><g class="mark"><title>seed 1: 1.483</title><circle class="s1 ring" cx="510.7" cy="36.0" r="5"/></g><text class="t-note" x="524.7" y="41.0" text-anchor="start">1.482</text><text class="t-note" x="214.0" y="83.0" text-anchor="end">+ norm before the block</text><line class="l1" x1="576.2" y1="78" x2="581.1" y2="78"/><g class="mark"><title>seed 0: 1.508</title><circle class="s1 ring" cx="576.2" cy="78.0" r="5"/></g><g class="mark"><title>seed 1: 1.510</title><circle class="s1 ring" cx="581.1" cy="78.0" r="5"/></g><text class="t-note" x="595.1" y="83.0" text-anchor="start">1.509</text><text class="t-note" x="214.0" y="125.0" text-anchor="end">+ RMSNorm</text><line class="l1" x1="571.9" y1="120" x2="606.0" y2="120"/><g class="mark"><title>seed 0: 1.507</title><circle class="s1 ring" cx="571.9" cy="120.0" r="5"/></g><g class="mark"><title>seed 1: 1.520</title><circle class="s1 ring" cx="606.0" cy="120.0" r="5"/></g><text class="t-note" x="620.0" y="125.0" text-anchor="start">1.513</text><text class="t-note" x="214.0" y="167.0" text-anchor="end">+ SwiGLU</text><line class="l1" x1="436.3" y1="162" x2="481.5" y2="162"/><g class="mark"><title>seed 0: 1.454</title><circle class="s1 ring" cx="436.3" cy="162.0" r="5"/></g><g class="mark"><title>seed 1: 1.472</title><circle class="s1 ring" cx="481.5" cy="162.0" r="5"/></g><text class="t-note" x="495.5" y="167.0" text-anchor="start">1.463</text><text class="t-note" x="214.0" y="209.0" text-anchor="end">+ RoPE</text><line class="l1" x1="304.0" y1="204" x2="305.3" y2="204"/><g class="mark"><title>seed 0: 1.404</title><circle class="s1 ring" cx="304.0" cy="204.0" r="5"/></g><g class="mark"><title>seed 1: 1.404</title><circle class="s1 ring" cx="305.3" cy="204.0" r="5"/></g><text class="t-note" x="319.3" y="209.0" text-anchor="start">1.404</text><text class="t-tick" x="226.0" y="12.0" text-anchor="start">test loss, lower (left) is better; each dot is one seed, the number is the mean</text></svg><figcaption>Each row keeps all changes of the rows above it. So the last row shows what RoPE adds to all the others, not RoPE alone. Our own run, two starts for each version.</figcaption></figure>

<figure><a href="/img/writings/history/h7_layer-run.png"><img src="/img/writings/history/h7_layer-run.png" alt="Terminal output of h7_layer.py: five versions of a small Transformer with their weights and test losses for two seeds" loading="lazy" /></a><figcaption>Real output: five versions, two starts each.</figcaption></figure>

From the first row to the last, the loss fell from 1.482 to 1.404, with about the same number of weights. But not every step helped. Moving the norm made this small model a little worse, from 1.482 to 1.509. Leaving out the mean changed almost nothing. The gate and the rotations brought the gain.

That fits the story. The norm moved to make *deep* networks easy to start, and six layers with a warm-up have no such problem. RMSNorm was made to save time, not to lower the loss.

Do not read more into it than that. The model is tiny, the runs are short, and the settings were not tuned for each version. Another size could give another order.

## 2022: attention meets the memory

### The slow part was not the arithmetic

Every token looks at itself and at all tokens before it. The later ones are hidden, because the model must learn to predict them. For $$n$$ tokens that is a table of $$n \times n$$ scores. At 8,192 tokens, one table in 16-bit numbers takes 128 MiB, for one head of one layer. At 131,072 tokens it takes 32 GiB.

For years, people tried to compute only a part of the table. Tri Dao, then a student at Stanford, saw something odd. Those methods did fewer calculations, but they were often not faster. The time was lost in moving numbers between the chip's large, slow memory and its small, fast one. He later said where he learned to see that:

> "I learned a ton from just talking to systems people because they kind of figured this stuff out a while ago."
>
> Tri Dao, [Latent Space podcast](https://www.latent.space/p/flashattention), 2023

> [!PAPER] Dao et al. (2022), FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness · Figure 1 · page 2
> [![Figure 1 of FlashAttention: left, the GPU memory pyramid of SRAM at 19 TB/s and 20 MB, HBM at 1.5 TB/s and 40 GB and CPU DRAM; middle, blocks of K, V and Q copied to SRAM in an outer and inner loop; right, attention on GPT-2 taking about 15 ms in PyTorch and about 2 ms as one fused kernel](/img/writings/history/h-flash-fig.png)](/img/writings/history/h-flash-fig.png)
>
> **What it says:** FlashAttention "uses tiling to prevent materialization of the large $$N \times N$$ attention matrix". On GPT-2 it gives "a 7.6× speedup on the attention computation".
>
> **What it means:**
>
> Cut the table into tiles that fit in the fast memory. Finish one tile, update a running result, and forget the tile. The running result also keeps the largest score and the sum so far. With them, the earlier part can be scaled again when a new tile comes. So the shares of a whole row still add up to 1. The full table never exists, and the answer is exact.

[The cost of attention, and FlashAttention](attention-the-cost-and-flashattention.md) shows how the tiles work. The arithmetic still grows with $$n^2$$; it is the traffic that falls.

## 2019 to 2024: attention meets the user

When a model writes, it keeps the **keys** and **values** of all earlier tokens, so that it does not compute them again. That store is the [KV cache](llm-inference-2-kv-cache.md). For a long chat it can be larger than the model's share of the chip. Its size for one token is:

$$
\text{bytes} = 2 \times L \times H_{kv} \times d_h \times b
$$

The 2 is for keys and values. $$L$$ is the number of layers, $$H_{kv}$$ the number of key-value heads, $$d_h$$ the size of a head and $$b$$ the bytes for each number. A model in the shape of Llama 3 70B has 80 layers and 64 heads of size 128. With full attention it needs $$2 \times 80 \times 64 \times 128 \times 2 = 2{,}621{,}440$$ bytes for each token. A chat of 128K tokens would need 320 GiB.

Three answers followed, and each came from the same pain:

| Year | Who | Idea | Same shape, for each token |
|---|---|---|---|
| 2019 | Noam Shazeer, Google | **MQA**: all heads share one key and one value | 40 KiB |
| 2023 | Joshua Ainslie and colleagues, Google | **GQA**: small groups of heads share | 320 KiB with 8 groups |
| 2024 | DeepSeek | **MLA**: store one small summary and a short key for the position | not used in this shape |

Shazeer's paper of 2019 already says it: when a model writes token by token, the speed is limited by reading keys and values from memory. Full sharing saves most and can cost quality. Groups are the middle way, and Llama 3 uses them.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model · Figure 3 · page 7
> [![Figure 3 of DeepSeek-V2: four panels comparing multi-head, grouped-query, multi-query and multi-head latent attention; striped boxes mark what is cached during inference; in MLA only one compressed latent KV vector is cached and projected into keys and values](/img/writings/history/h-mla-fig.png)](/img/writings/history/h-mla-fig.png)
>
> **What it says:** "Through jointly compressing the keys and values into a latent vector, MLA significantly reduces the KV cache during inference."
>
> **What it means:**
>
> The striped boxes are what stays in memory. In the last panel, one small vector stays, and every head still gets its own keys and values from it. The figure leaves out one thing: a short extra key for the position is stored too.

<figure class="fig"><svg viewBox="0 0 720 334" role="img" aria-label="A bar chart of KV-cache size per token. Llama 3 70B shape: 2,560 KiB with multi-head attention, 320 KiB with grouped-query attention, 40 KiB with multi-query attention. DeepSeek-V3 shape: 3,904 KiB with multi-head attention and 68.6 KiB with multi-head latent attention."><text class="t-title" x="10" y="22">KV cache for one token, all layers, 16-bit numbers</text><text class="t-note" x="10" y="64">Llama 3 70B shape, MHA (64 KV heads)</text><rect class="box-4" x="330" y="44" width="150.8" height="28" rx="4"/><text class="t-val" x="488.82" y="63">2,560 KiB</text><text class="t-muted" x="712" y="63" text-anchor="end">320 GiB</text><text class="t-note" x="10" y="108">Llama 3 70B, GQA (8 KV heads, as built)</text><rect class="box-1" x="330" y="88" width="18.9" height="28" rx="4"/><text class="t-val" x="356.852" y="107">320 KiB</text><text class="t-muted" x="712" y="107" text-anchor="end">40 GiB</text><text class="t-note" x="10" y="152">Llama 3 70B shape, MQA (1 KV head)</text><rect class="box" x="330" y="132" width="3.0" height="28" rx="4"/><text class="t-val" x="341" y="151">40 KiB</text><text class="t-muted" x="712" y="151" text-anchor="end">5 GiB</text><text class="t-note" x="10" y="210">DeepSeek-V3 shape, MHA (128 heads)</text><rect class="box-4" x="330" y="190" width="230.0" height="28" rx="4"/><text class="t-val" x="568" y="209">3,904 KiB</text><text class="t-muted" x="712" y="209" text-anchor="end">488 GiB</text><text class="t-note" x="10" y="254">DeepSeek-V3, MLA (576 numbers a layer, as built)</text><rect class="box-1" x="330" y="234" width="4.0" height="28" rx="4"/><text class="t-val" x="342.041" y="253">68.6 KiB</text><text class="t-muted" x="712" y="253" text-anchor="end">8.6 GiB</text><text class="t-muted" x="712" y="40" text-anchor="end">at 128K tokens</text><text class="t-muted" x="10" y="300">GQA cuts the Llama cache 8 times. MLA cuts the DeepSeek cache 56.9 times, because it stores one small latent</text><text class="t-muted" x="10" y="318">vector per layer and rebuilds the keys and values from it. An 80 GB GPU cannot even hold the MHA cache for one long chat.</text></svg><figcaption>The store for one token in two model shapes. DeepSeek-V3 keeps 576 numbers in each of 61 layers, 512 for the summary and 64 for the position: 70,272 bytes, which is 57 times less than full attention in the same shape.</figcaption></figure>

[GQA](attention-gqa.md) and [MLA](attention-mla.md) have their own pages.

## What came of it, and what may come next

In 2026 the parts are no longer the same everywhere. Norms, gates and rotations are almost common ground. Attention is where labs differ. Several large models of 2026, from Qwen and Kimi among others, use cheap **linear attention** in most layers and full attention in every fourth one. Others, such as DeepSeek-V3.2 and Mistral Large 4, let each token look only at the 2,048 most useful earlier ones. [What the models of 2026 use](attention-what-models-use-now.md) keeps the full table.

What may come next? One line of work changes the main road itself: Kimi K3 lets a layer choose among the results of earlier blocks of layers. Another asks a model to search for better layers by itself. Nobody knows yet whether the next part will be found by a theory or by another lucky try.

> [!NOTE] A thought
> When I put the dates side by side, I see two kinds of progress. Some parts came from asking what is really needed, like RMSNorm. Others came from looking at where the time goes, like FlashAttention. Both are open to a person with one good question, and neither needed the largest computer in the world.

> [!TAKEAWAYS]
> - The skeleton of 2017 is alive: attention, feed-forward network, and a main road through all layers.
> - The norm moved to the side road and lost its mean (RMSNorm). The feed-forward network got a gate (SwiGLU).
> - RoPE turns pairs of numbers, so that attention sees distances and not places.
> - FlashAttention gives the same answer with far less memory traffic.
> - MQA, GQA and MLA make the store of keys and values small, so that a model can serve long chats.

## Check yourself

<details><summary>RMSNorm of the vector [3, 4], with a scale of 1: what is it?</summary>

The average of the squares is $$(9 + 16)/2 = 12.5$$, and its root is 3.536. The result is $$[0.849, 1.131]$$.

</details>

<details><summary>With RoPE, the word "not" stands two places before "good". Does their score depend on where they are in the text?</summary>

The turning adds nothing for the place. Later in the text both are turned more, but the angle between them stays the same. So for the same two vectors only the distance counts. The vectors themselves can still change with the words around them.

</details>

<details><summary>FlashAttention gives the same answer and does not skip any scores. How can it be faster?</summary>

Most of the time went into moving the large table to slow memory and back. The tiles stay in fast memory, so most of that traffic disappears.

</details>

<details><summary>A model has 64 heads and changes from one key-value head for each to 8 shared ones. How much smaller is its cache?</summary>

Eight times smaller, because the size is proportional to the number of key-value heads.

</details>

Next: [A Team of Experts, and Many Senses](history-experts-and-many-senses.md), on models that use only a few of their weights at a time.

