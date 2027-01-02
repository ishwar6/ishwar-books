---
title: "Quantization: Fewer Bits, and What They Cost in Quality"
description: "How rounding weights, activations and the KV cache to 8 or 4 bits works, what it did to a real model, and how AWQ and SmoothQuant help."
date: 2026-10-11
tags: [inference, serving, production, llm]
series: "LLM Inference from the Ground Up"
series_part: 25
motif: graph
accent: "#e8846b"
---

Store every number in 8 bits instead of 16, and [the plan for 100 requests per second](inference-how-many-gpus.md) needs 3 GPUs instead of 6. (In the simulation one H100 passed at 80 requests per second instead of 30. The plan uses 70% of that and adds one spare.)

That plan puts the weights, the KV cache and the arithmetic in 8 bits, at the peak speed of the chip. It sounds like a free gift. But every number was rounded, and the model now computes with slightly wrong values. When do the answers get worse?

You need two facts from that page. **Decode**, which writes the answer token by token, mostly waits for memory: each step reads all the weights. It also reads the **KV cache**, the notes of every running request. **BF16** is the usual 16-bit format, and **FP8** and **INT8** use 8 bits.

## Quantization: a cost lever with a quality price

**Quantization** stores each number as a short code, plus a shared **scale** that turns codes back into values.

Decode at a small batch waits for the weights to arrive, so fewer bytes mean a shorter step. The weights of Llama 3.1 8B are 16.1 GB in BF16 and 8.0 GB in FP8. In INT4 with group scales they are about 4.3 GB. A step reads all but the input table: 15.0, 7.5 and 4.0 GB. On an H100 SXM that takes at least 4.5, 2.2 and 1.2 ms, at its peak of 3.35 TB/s. This counts an output layer in the smaller format too. The question is what happens to the answers.

## Rounding with a ruler

Think of measuring with a ruler that has only a few marks. With 4 bits you get 7 marks on each side of zero, and one of the 16 codes stays unused. The largest weight must fit on the ruler. So one large weight stretches the marks apart, and all small weights fall between them.

The basic method is round-to-nearest, with one scale for each row of the weight matrix. For $$b$$-bit codes:

$$
s = \frac{\max_j |w_j|}{2^{b-1} - 1}, \qquad q_j = \operatorname{round}\!\left(\frac{w_j}{s}\right), \qquad \hat w_j = s \cdot q_j, \qquad |w_j - \hat w_j| \le \frac{s}{2}
$$

$$w_j$$ are the weights of one row. The scale $$s$$ is the distance between two marks. It is the largest weight, without its sign, divided by the largest code: 127 for 8 bits and 7 for 4 bits. (In a row of zeros every code is 0, and any positive scale will do.) $$q_j$$ is the stored code, and $$\hat w_j$$ is the value the model computes with. The last part says that no weight moves by more than half the distance between two marks.

**An example.** Take the row $$w = (0.12,\ -0.03,\ 0.05,\ 0.90)$$ in 4 bits. The scale is 0.90 ÷ 7 = 0.1286. The codes are (1, 0, 0, 7), and the model now computes with (0.129, 0, 0, 0.900). Two of four weights became zero, because one large weight set the marks for all.

Now give each pair its own scale. The first pair has $$s = 0.12 / 7 = 0.0171$$, codes (7, −2) and values (0.120, −0.034), so the −0.03 survives. The second pair still contains the 0.90, so its 0.05 still becomes zero. A large weight now harms only its own group. This is **group quantization**.

<figure class="scene3d"><div class="scene3d-box" data-scene="ruler"></div><figcaption>The four weights of the example, each above its own ruler. Let them fall with 4 bits, with a scale for each pair, and with 8 bits. A weight that lands on the long mark has become zero.</figcaption></figure>

The common format "INT4 g128" keeps one scale and one zero point for every 128 weights, about 0.25 bits more for each weight. The zero point says which code means zero. Almost every group has weights on both sides of zero. Then the marks can run about from the smallest to the largest weight, $$s = (\max w - \min w) / 15$$, and all 16 codes are available. The zero point is rounded to a whole code, so the ends can move a little.

Code also needs a smallest allowed $$s$$, for a group of equal weights. If all weights of a group have the same sign, a real format must first stretch the range to include zero. My script leaves this out.

<figure class="fig sketch"><svg viewBox="0 0 600 520" role="img" aria-label="A 4-bit ruler for the weights 0.12, 0.03, 0.05 and 0.90. With one scale the marks are 0.129 apart, so 0.03 and 0.05 fall to 0. In a pair of its own, 0.03 goes to 0.034. The 0.05 shares a pair with 0.90 and is still lost."><text class="sk-t sk-cbad sk-b" x="14" y="30" font-size="22" text-anchor="start">one scale for all</text><text class="sk-t sk-cq" x="586" y="30" font-size="19.5" text-anchor="end">marks 0.129 apart</text><path class="sk-l0 sk-thick" d="M29.1 153.4 C139.6 155.7, 247.7 155.6, 573.3 153.4 M29.8 153.9 C219.7 156.7, 410.5 156.7, 574 153.7"/><path class="sk-l0" d="M30.9 145.9 C29.5 147.2, 31.8 152.2, 29.6 165.3 M29.8 143 C30.3 150.9, 29.4 159.9, 30.4 162.9"/><path class="sk-l0" d="M107.4 144.7 C109.1 146.3, 106.7 152.5, 108.7 163.5 M107.9 144.4 C107.7 151.1, 108.6 159.9, 108.6 164.9"/><path class="sk-l0" d="M183.9 143.6 C184.3 149.8, 186.1 152.8, 183.3 166.1 M186 143.6 C185 147.3, 185.5 151.9, 184.5 164.6"/><path class="sk-l0" d="M264.7 142.5 C263.9 148.9, 265.4 153.1, 262.3 164.3 M264.1 145 C263.9 149.7, 264.1 154.1, 262.7 164.3"/><path class="sk-l0" d="M341.2 145.7 C338.6 148, 339.8 153.4, 341.4 162.6 M340 144.2 C341.2 150, 341 154.2, 340.9 164"/><path class="sk-l0" d="M417.6 144.6 C418.2 147, 419.2 153.7, 420.4 165.2 M418.1 143.4 C418 150.2, 417.4 154.2, 419.1 163.8"/><path class="sk-l0" d="M494.1 143.4 C497.8 146.1, 494.1 154, 495.1 163.4 M496.2 144.8 C495.3 150.4, 496.5 156.4, 497.2 163.5"/><path class="sk-l0" d="M574.9 142.3 C573 149.6, 573.4 149.9, 574.1 166.1 M574.3 144 C574.8 150.6, 573.4 156.4, 573.2 163.2"/><circle class="sk-f1" cx="46" cy="108" r="8"/><path class="sk-l1" d="M49.5 99.8 C51 100.3, 52.7 103, 53.4 104.5 C54.1 106, 54.3 107.2, 53.8 109 C53.4 110.7, 52 113.8, 50.5 114.9 C49 116.1, 46.4 116, 44.8 115.9 C43.2 115.8, 41.8 115.4, 40.9 114.2 C40 113, 39.9 110.5, 39.5 108.7 C39.1 106.9, 37.9 104.8, 38.6 103.6 C39.2 102.3, 41.5 101.8, 43.3 101.2 C45.1 100.6, 48 99.9, 49.2 100.2 C50.4 100.5, 50.7 102.8, 50.6 103.1 M46.6 99.4 C48 99.5, 49.5 101.6, 50.9 102.7 C52.2 103.8, 54.9 104.4, 55 105.9 C55 107.4, 52.3 109.7, 51 111.5 C49.8 113.3, 48.8 116.2, 47.3 116.6 C45.8 117, 43.2 114.9, 42.1 113.8 C41 112.8, 41.3 112, 40.6 110.5 C39.8 109, 37.5 106.5, 37.5 104.9 C37.5 103.2, 39.4 101.7, 40.6 100.9 C41.9 100, 44.1 100, 45 99.6 C46 99.3, 46.1 98.4, 46.1 98.9"/><circle class="sk-f4" cx="66" cy="108" r="8"/><path class="sk-l4" d="M66 99.3 C67.5 99.3, 69.2 100.4, 70.6 101.8 C72 103.1, 74.1 105.6, 74.2 107.6 C74.4 109.6, 72.4 112.5, 71.4 113.8 C70.4 115, 69.8 115, 68.4 115.1 C66.9 115.3, 64 115.2, 62.5 114.6 C61 113.9, 59.7 112.8, 59.3 111.4 C58.8 109.9, 59.2 107.5, 59.6 105.8 C60.1 104.1, 60.8 102.4, 61.9 101.3 C63.1 100.2, 65.4 99.3, 66.3 99.2 C67.1 99.2, 67 100.6, 67 100.9 M64.2 100 C65.3 99.7, 67.2 101.3, 68.7 102.1 C70.3 102.9, 72.9 103.2, 73.5 104.8 C74 106.5, 72.5 110.3, 72.1 112 C71.6 113.8, 72.2 114.4, 70.8 115.1 C69.4 115.9, 65.2 116.6, 63.6 116.4 C62 116.3, 62 115.5, 61.2 114.2 C60.4 112.9, 58.8 110.7, 58.8 108.7 C58.8 106.6, 60.2 103.5, 61.2 101.9 C62.2 100.4, 64 99.5, 64.8 99.4 C65.7 99.4, 66.1 101.5, 66.2 101.7"/><circle class="sk-f3" cx="116.53333333333333" cy="108" r="8"/><path class="sk-l3" d="M115.1 99.5 C116.6 99.3, 118.6 100.5, 120.1 101.6 C121.7 102.7, 123.8 104.8, 124.6 106.2 C125.3 107.6, 125.2 108.3, 124.5 110 C123.8 111.6, 121.7 114.8, 120.1 115.9 C118.5 117, 116.5 116.9, 114.9 116.5 C113.2 116.2, 111 115.2, 110.1 113.8 C109.2 112.4, 109.3 110.2, 109.6 108.2 C109.8 106.2, 110 103.4, 111.5 101.9 C113 100.4, 117 99.4, 118.6 99.2 C120.2 99.1, 121.3 100.8, 120.9 101.1 M115.6 100.9 C117.4 100.7, 119.2 101.2, 120.3 101.7 C121.4 102.2, 121.8 102.5, 122.3 103.8 C122.8 105, 123.6 107.6, 123.5 109.2 C123.3 110.8, 122.7 112.4, 121.4 113.5 C120.1 114.5, 117.1 115.3, 115.6 115.5 C114.1 115.7, 113.9 115.5, 112.5 114.5 C111.2 113.4, 108.1 111.1, 107.5 109.2 C106.9 107.3, 107.8 104.8, 109.1 103.2 C110.4 101.6, 114.4 99.8, 115.2 99.5 C115.9 99.2, 113.4 101.5, 113.5 101.5"/><circle class="sk-f2" cx="574" cy="108" r="8"/><path class="sk-l2" d="M571.4 100.3 C572.6 99.6, 575 99.4, 576.3 99.8 C577.5 100.2, 578.1 101.4, 579 102.8 C580 104.2, 581.9 106.3, 581.8 108.1 C581.7 110, 579.7 112.7, 578.4 114 C577.2 115.2, 575.6 115.3, 574.3 115.7 C573 116, 571.7 116.7, 570.5 115.8 C569.3 115, 567.8 112.4, 567.1 110.7 C566.4 108.9, 565.3 107, 566.2 105.1 C567.1 103.3, 571.3 100.4, 572.5 99.6 C573.7 98.7, 573.9 99.4, 573.6 99.8 M570.8 101.9 C572.1 101.4, 573.7 101.4, 575.4 101.5 C577.1 101.7, 580.2 101.5, 581.2 102.8 C582.2 104.1, 582 107.6, 581.6 109.6 C581.2 111.6, 580.1 113.5, 578.9 114.9 C577.7 116.2, 575.9 117.7, 574.6 117.7 C573.3 117.6, 572.3 116, 571 114.6 C569.6 113.3, 567.2 111.4, 566.6 109.7 C566.1 108.1, 567 106.2, 567.4 104.6 C567.8 102.9, 568.6 100.2, 569.2 99.7 C569.8 99.2, 571 101.2, 571.2 101.5"/><text class="sk-t" x="8" y="84" font-size="19.5" text-anchor="start">0.03, 0.05</text><text class="sk-t" x="140.53333333333333" y="84" font-size="19.5" text-anchor="middle">0.12</text><text class="sk-t sk-c2 sk-b" x="560" y="84" font-size="19.5" text-anchor="middle">0.90</text><path class="sk-lbad" d="M43.1 119.4 C41.3 124, 38 126.8, 29.9 144 M44 118.3 C41.2 122.6, 39.5 128.7, 31.3 142.1"/><path class="sk-lbad" d="M31.2 142.1 C32.2 139.6, 31.6 136.7, 30.7 129.1 M32.1 141.8 C31.5 138.4, 31.5 135.2, 30.9 129"/><path class="sk-lbad" d="M32.3 141.7 C33.8 140.5, 37 139.2, 43.2 134.5 M32.3 142.3 C35.2 140.4, 38.3 138.3, 43.1 134.9"/><path class="sk-lbad" d="M61.7 116 C58.2 121.6, 51.7 128, 39.9 143.1 M61 118.1 C55.4 125.8, 48.3 131.5, 38.7 141.2"/><path class="sk-lbad" d="M37.4 142.4 C38.1 140.2, 39.6 137.1, 40.7 129.2 M37.8 141.7 C38.8 138.3, 39.6 134.5, 40.8 129"/><path class="sk-lbad" d="M38.6 142 C40.5 141.9, 43.8 141.1, 50.7 139.6 M37.9 142.2 C42.6 141, 46.5 139.9, 50.4 139.2"/><path class="sk-l0" d="M114.9 117 C114.8 123.1, 111 128.7, 109.2 142.2 M114.7 117.9 C112.3 126.7, 108.6 134.3, 107.6 142.6"/><path class="sk-l0" d="M107.4 141.2 C106.8 139.2, 106.7 137.5, 103.8 128.9 M107.9 141.7 C106.4 137.3, 105.3 132.8, 104.5 129.6"/><path class="sk-l0" d="M107 142.4 C110.1 139.6, 110.9 139, 117.1 133.5 M108.1 142.2 C111.2 138.4, 115 134.9, 117.5 133.1"/><path class="sk-l0" d="M574.9 117.9 C572.6 124.7, 573.7 129.6, 575.1 141.3 M573.1 117.6 C574.6 122.8, 574.4 127.5, 573.1 141.8"/><path class="sk-l0" d="M573.9 141.6 C572.8 140.1, 571.8 136.8, 566.6 131.6 M573.8 142.4 C572.4 139.1, 570.6 136.8, 567.1 130.7"/><path class="sk-l0" d="M573.4 142.7 C574.6 139.8, 576.1 136.9, 580.5 130.9 M574 142.1 C575.5 138.8, 577.7 136, 580.7 130.6"/><text class="sk-t sk-cbad sk-b" x="30" y="194" font-size="21" text-anchor="middle">0</text><text class="sk-t sk-b" x="111.73155555555554" y="194" font-size="20" text-anchor="middle">0.129</text><text class="sk-t sk-b" x="560" y="194" font-size="20" text-anchor="middle">0.900</text><text class="sk-t sk-cbad sk-b" x="300" y="228" font-size="20" text-anchor="middle">two small weights are lost</text><path class="sk-l0 sk-dash" d="M14.6 252.4 C128.4 253.2, 243 253, 586.3 251.4 M14.1 251.8 C175.6 249.1, 337.9 249.9, 586.2 251.6"/><text class="sk-t sk-c3 sk-b" x="14" y="292" font-size="22" text-anchor="start">a scale for each pair</text><text class="sk-t sk-cq" x="586" y="292" font-size="19.5" text-anchor="end">first pair: 0.017 apart</text><path class="sk-l0 sk-thick" d="M30.1 395.9 C139.5 393.3, 248.4 393.5, 574.8 396.4 M30.3 396.3 C195.9 395.7, 361.8 395.3, 574.4 396.4"/><path class="sk-l0" d="M29.1 384.6 C29.2 391.7, 29.1 393.1, 28.9 405.3 M31 386 C29.7 393.3, 29.7 398.3, 29.2 406.7"/><path class="sk-l0" d="M105.5 387.9 C108.9 390.8, 108.4 393.4, 108 407.9 M106.9 385.2 C107 393.5, 106.6 400.5, 107.4 406.4"/><path class="sk-l0" d="M186.4 386.8 C183.5 389.9, 187.2 393.7, 187 406.1 M185 386.6 C186.5 393.7, 185.8 400.5, 185.5 406.1"/><path class="sk-l0" d="M262.8 385.6 C263.1 388.9, 262.2 394, 261.6 404.4 M263.1 385.8 C263.3 393.9, 262.1 400.5, 263.7 405.8"/><path class="sk-l0" d="M339.3 384.5 C342.7 388, 341.5 394.3, 340.7 407 M341.2 385 C340.6 390.1, 341.3 394.8, 341.9 405.6"/><path class="sk-l0" d="M420.1 387.8 C418 391.5, 416.4 394.6, 419.7 405.2 M419.3 386.4 C417.4 390.4, 417.6 394.8, 417.9 405.3"/><path class="sk-l0" d="M496.6 386.6 C497.6 390.6, 495.8 394.9, 494.4 407.9 M495.2 385.5 C496.9 390.6, 496.8 397, 496 405"/><path class="sk-l0" d="M573.1 385.5 C572.8 389.7, 575.1 395.2, 573.4 406.1 M573.3 386.9 C574.2 390.8, 573.7 397, 574.2 407"/><circle class="sk-f1" cx="166" cy="350" r="8"/><path class="sk-l1" d="M162.1 343.4 C163.5 342.6, 166.8 341.2, 168.5 341.4 C170.2 341.7, 171.6 343.3, 172.2 344.9 C172.9 346.4, 172.7 348.9, 172.6 350.6 C172.4 352.3, 172.5 353.9, 171.4 355.2 C170.2 356.6, 167.4 358.4, 165.6 358.7 C163.8 359.1, 161.8 358.3, 160.7 357.2 C159.7 356.1, 159.7 354, 159.3 352.3 C159 350.6, 158.3 348.7, 158.8 347.1 C159.3 345.5, 161.6 343.4, 162.4 342.8 C163.2 342.2, 163.3 343.3, 163.6 343.5 M167.2 342.3 C168.4 342.3, 169.8 342.1, 170.6 343.5 C171.5 344.9, 171.9 349, 172.2 350.9 C172.5 352.9, 173 353.9, 172.3 355 C171.6 356.1, 169.7 357.1, 167.9 357.5 C166.2 357.9, 163.3 358.1, 162 357.2 C160.6 356.2, 160.4 353.2, 160 351.8 C159.6 350.4, 159 350.3, 159.6 348.8 C160.2 347.3, 162.3 344, 163.4 342.7 C164.4 341.4, 165.3 341.1, 166.1 341.3 C166.8 341.4, 167.8 343.4, 167.7 343.6"/><circle class="sk-f3" cx="574" cy="350" r="8"/><path class="sk-l3" d="M576.9 343.4 C578.7 344.2, 581 345.3, 581.8 346.8 C582.5 348.2, 582 350.4, 581.6 352 C581.1 353.6, 580.6 355.4, 579.2 356.6 C577.8 357.8, 574.5 359.3, 572.9 359.1 C571.4 359, 570.9 357.2, 570 355.7 C569 354.1, 567.4 351.5, 567 350 C566.7 348.4, 567.2 347.5, 568.1 346.2 C568.9 344.8, 570.3 342.4, 571.9 342 C573.5 341.7, 576.4 343.5, 577.7 344.1 C579 344.8, 579.5 345.8, 579.7 346 M572.8 342.9 C574.7 342.4, 578.3 342.3, 579.8 342.9 C581.4 343.5, 581.8 344.9, 582 346.5 C582.3 348.1, 582.4 350.7, 581.4 352.3 C580.5 353.9, 577.8 355.4, 576.2 356.1 C574.5 356.8, 572.7 356.6, 571.4 356.5 C570.1 356.4, 569.5 356.7, 568.6 355.5 C567.6 354.3, 565.5 351.3, 565.5 349.3 C565.5 347.3, 567.2 345.1, 568.6 343.7 C570 342.4, 573.2 341.1, 573.8 341 C574.5 340.9, 572.6 342.6, 572.5 343.1"/><text class="sk-t" x="166" y="330" font-size="19.5" text-anchor="middle">0.03</text><text class="sk-t" x="560" y="330" font-size="19.5" text-anchor="middle">0.12</text><path class="sk-l3" d="M165.7 361.5 C170 366.7, 175.4 371.9, 184.5 382.2 M166.5 361.7 C173.3 369.4, 180.4 375.6, 184.9 383.1"/><path class="sk-l3" d="M184.9 382.8 C183.6 382.3, 180 380.6, 173.2 379.8 M185.8 383 C180.9 381.8, 176.5 380.5, 173 379.1"/><path class="sk-l3" d="M186.1 382.4 C184.7 380.3, 184.6 377.3, 183.7 370.2 M185.2 382.7 C184.2 378.3, 184 373.3, 183.2 370.1"/><path class="sk-l3" d="M574.3 362.4 C575.4 363.9, 576.1 368.4, 572.6 381.3 M573.5 361.5 C574.5 365.7, 573.9 369.4, 574.8 382.3"/><path class="sk-l3" d="M573.7 383.1 C572.2 381.5, 571 378.2, 567.3 372.2 M573.9 382.9 C572.5 380.5, 570.6 378.3, 567 371.5"/><path class="sk-l3" d="M573.2 382.7 C575.5 381.2, 577 378.2, 581.1 371.6 M574.1 383.4 C575.4 380.2, 577.3 377.5, 580.5 372.2"/><text class="sk-t sk-c3 sk-b" x="185.49333333333334" y="436" font-size="20" text-anchor="middle">0.034</text><text class="sk-t sk-c3 sk-b" x="560" y="436" font-size="20" text-anchor="middle">0.120</text><text class="sk-t sk-c3 sk-b" x="300" y="472" font-size="20" text-anchor="middle">the 0.03 survives</text><text class="sk-t sk-cbad" x="300" y="504" font-size="20" text-anchor="middle">0.05 is paired with 0.90: still lost</text></svg><figcaption>In short: the largest weight sets the marks for everybody who shares its scale. A smaller group limits the damage. The four weights of the example in 4 bits, drawn without their signs.</figcaption></figure>

## What each format does to a real model

**Perplexity** measures how surprised a model is by real text:

$$
\text{PPL} = \exp\!\left(-\frac{1}{N} \sum_{i=1}^{N} \ln p_i\right)
$$

$$N$$ is the number of predicted tokens, and $$p_i$$ is the probability the model gave to the token that really came next. If every $$p_i$$ is 1/15, the perplexity is exactly 15. Lower is better.

I rounded Qwen2.5-0.5B in several formats and measured each on the WikiText-2 test set of 299,078 tokens. The rounded weights are turned back into 32-bit floats before the model runs. So this shows the effect of the rounding alone. A server that computes in 8 bits can differ a little, and nothing here is about speed.

<figure class="fig"><svg viewBox="0 0 760 472" role="img" aria-label="Measured WikiText-2 perplexity of Qwen2.5-0.5B under each quantization scheme. 8-bit weights cost almost nothing; INT4 per channel and INT3 are much worse; group-128 and AWQ scales recover most of the INT4 loss; INT8 activations with one scale per tensor collapse."><defs><marker id="ah6" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Qwen2.5-0.5B on WikiText-2 (299,078 tokens): perplexity, lower is better</text><text class="t-note" x="20.0" y="58.0" text-anchor="start">weights only</text><text class="t-tick" x="240.0" y="82.0" text-anchor="end">BF16 (baseline)</text><g class="mark"><title>BF16 (baseline): perplexity 14.651 (+0.000), 942 MiB, top-1 agreement 100.0%</title><rect class="s1" x="250.0" y="70.0" width="193.4" height="16.0" rx="3"/></g><text class="t-tick" x="449.4" y="83.0" text-anchor="start">14.65 (+0.00)</text><text class="t-tick" x="240.0" y="106.0" text-anchor="end">INT8 per-channel</text><g class="mark"><title>INT8 per-channel: perplexity 14.682 (+0.031), 601 MiB, top-1 agreement 97.2%</title><rect class="s1" x="250.0" y="94.0" width="193.8" height="16.0" rx="3"/></g><text class="t-tick" x="449.8" y="107.0" text-anchor="start">14.68 (+0.03)</text><text class="t-tick" x="240.0" y="130.0" text-anchor="end">FP8 E4M3 per-channel</text><g class="mark"><title>FP8 E4M3 per-channel: perplexity 14.769 (+0.118), 601 MiB, top-1 agreement 95.0%</title><rect class="s1" x="250.0" y="118.0" width="195.0" height="16.0" rx="3"/></g><text class="t-tick" x="451.0" y="131.0" text-anchor="start">14.77 (+0.12)</text><text class="t-tick" x="240.0" y="154.0" text-anchor="end">INT4 per-channel</text><g class="mark"><title>INT4 per-channel: perplexity 33.180 (+18.529), 430 MiB, top-1 agreement 54.9%</title><rect class="s2" x="250.0" y="142.0" width="330.0" height="16.0" rx="3"/></g><text class="t-tick" x="586.0" y="155.0" text-anchor="start">33.18 (+18.53), off scale</text><text class="t-tick" x="240.0" y="178.0" text-anchor="end">INT4 g128</text><g class="mark"><title>INT4 g128: perplexity 17.459 (+2.808), 441 MiB, top-1 agreement 77.0%</title><rect class="s3" x="250.0" y="166.0" width="230.5" height="16.0" rx="3"/></g><text class="t-tick" x="486.5" y="179.0" text-anchor="start">17.46 (+2.81)</text><text class="t-tick" x="240.0" y="202.0" text-anchor="end">INT4 g128 + AWQ scales</text><g class="mark"><title>INT4 g128 + AWQ scales: perplexity 16.758 (+2.107), 441 MiB, top-1 agreement 80.8%</title><rect class="s3" x="250.0" y="190.0" width="221.2" height="16.0" rx="3"/></g><text class="t-tick" x="477.2" y="203.0" text-anchor="start">16.76 (+2.11)</text><text class="t-tick" x="240.0" y="226.0" text-anchor="end">INT3 g128</text><g class="mark"><title>INT3 g128: perplexity 56.083 (+41.432), 398 MiB, top-1 agreement 46.4%</title><rect class="s2" x="250.0" y="214.0" width="330.0" height="16.0" rx="3"/></g><text class="t-tick" x="586.0" y="227.0" text-anchor="start">56.08 (+41.43), off scale</text><text class="t-note" x="20.0" y="258.0" text-anchor="start">weights + activations</text><text class="t-tick" x="240.0" y="282.0" text-anchor="end">FP8 W8A8 (per-token act.)</text><g class="mark"><title>FP8 W8A8 (per-token act.): perplexity 14.870 (+0.219), 601 MiB, top-1 agreement 93.2%</title><rect class="s1" x="250.0" y="270.0" width="196.3" height="16.0" rx="3"/></g><text class="t-tick" x="452.3" y="283.0" text-anchor="start">14.87 (+0.22)</text><text class="t-tick" x="240.0" y="306.0" text-anchor="end">INT8 W8A8 (per-token act.)</text><g class="mark"><title>INT8 W8A8 (per-token act.): perplexity 14.999 (+0.348), 601 MiB, top-1 agreement 91.8%</title><rect class="s3" x="250.0" y="294.0" width="198.0" height="16.0" rx="3"/></g><text class="t-tick" x="454.0" y="307.0" text-anchor="start">15.00 (+0.35)</text><text class="t-tick" x="240.0" y="330.0" text-anchor="end">INT8 W8A8 (per-tensor act.)</text><g class="mark"><title>INT8 W8A8 (per-tensor act.): perplexity 79.797 (+65.146), 601 MiB, top-1 agreement 40.5%</title><rect class="s2" x="250.0" y="318.0" width="330.0" height="16.0" rx="3"/></g><text class="t-tick" x="586.0" y="331.0" text-anchor="start">79.80 (+65.15), off scale</text><text class="t-note" x="20.0" y="362.0" text-anchor="start">KV cache only</text><text class="t-tick" x="240.0" y="386.0" text-anchor="end">FP8 KV, one scale per layer</text><g class="mark"><title>FP8 KV, one scale per layer: perplexity 15.169 (+0.518), 942 MiB, top-1 agreement 90.1%</title><rect class="s3" x="250.0" y="374.0" width="200.2" height="16.0" rx="3"/></g><text class="t-tick" x="456.2" y="387.0" text-anchor="start">15.17 (+0.52)</text><text class="t-tick" x="240.0" y="410.0" text-anchor="end">FP8 KV, scale per token+head</text><g class="mark"><title>FP8 KV, scale per token+head: perplexity 15.134 (+0.483), 942 MiB, top-1 agreement 90.6%</title><rect class="s3" x="250.0" y="398.0" width="199.8" height="16.0" rx="3"/></g><text class="t-tick" x="455.8" y="411.0" text-anchor="start">15.13 (+0.48)</text><line class="drop" x1="443.4" y1="38.0" x2="443.4" y2="420.0"/><text class="t-tick" x="443.4" y="436.0" text-anchor="middle">BF16 14.65</text><rect class="s1" x="50.0" y="449.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="68.0" y="460.0" text-anchor="start">within 0.25 of BF16</text><rect class="s3" x="225.0" y="449.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="243.0" y="460.0" text-anchor="start">within 3</text><rect class="s2" x="323.0" y="449.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="341.0" y="460.0" text-anchor="start">worse</text></svg><figcaption>Measured on Qwen2.5-0.5B: WikiText-2 perplexity for each format (lower is better; the dashed line is BF16). Start with the 4-bit rows: groups of 128 with a zero point bring INT4 from 33.18 down to 17.46, and AWQ to 16.76.</figcaption></figure>

1. **8-bit weights are almost free.** INT8 adds 0.03 to the 14.65 of BF16, and FP8 adds 0.12. The model still picks the same next token 97% and 95% of the time.
2. **4-bit weights need care.** With one scale per row, INT4 more than doubles perplexity, to 33.2. With groups of 128, which also have a zero point, it is 17.5. With [the AWQ method](#awq-be-gentle-with-the-weights-that-matter) it is 16.8. That is much better, but it is not the same model. Plain rounding to 3 bits, also in groups of 128, breaks this model (56.1). I did not try AWQ with 3 bits.
3. **Activations are harder than weights.** These are the numbers that flow between the layers. With one scale per token, 8 bits are fine: 14.87 for FP8 and 15.00 for INT8. With one scale for all the inputs of a layer in a window of 1,024 tokens, INT8 gives 79.8. (A live server could not even know that scale, because it includes later tokens.) The weights are in 8 bits in these runs too.
4. **An FP8 KV cache costs more than FP8 weights** on this model. Keys and values always have their own scales. The cache adds 0.52 with one pair of scales per layer and window, and 0.48 with a pair for every token and head.

Large models seem to lose less. In AWQ's Table 4, INT4 g128 with plain rounding adds 5%, 2% and 4% to Llama-2 7B, 13B and 70B. Our 0.5B model lost 19%. But the models differ in more than size, so this does not prove that size is the reason. Measure your own model on your own task before you ship 4 bits.

## AWQ: be gentle with the weights that matter

> [!PAPER] Lin et al. (2024), AWQ · Figure 2 · page 3
> [![Figure 2 of the AWQ paper: (a) round-to-nearest INT3 quantization of a weight matrix gives perplexity 43.2 on OPT-6.7B; (b) keeping the 1% of weight channels that see large activations in FP16 gives 13.0 but mixed precision is not hardware-efficient; (c) scaling those weight channels up before quantization, and the activations down by the same factor, also gives 13.0 with a plain INT3 format](/img/serving/paper-awq-fig2.png)](/img/serving/paper-awq-fig2.png)
>
> **What it says:** plain rounding to 3 bits gives OPT-6.7B a perplexity of 43.2. Keeping the 1% of weight channels that see large activations in FP16 gives 13.0. Scaling those channels up before the rounding also gives 13.0, with every weight in INT3.
>
> **What it means:**
>
> A weight does harm only through what it is multiplied with. Some input channels carry large numbers, so a rounding error in their weights is multiplied by a large number. Those few channels decide the quality.
>
> Keeping them in 16 bits works, but a mixed format is slow on hardware. Panel (c) is the clever step. Make those weights larger before the rounding, so that they use more marks of the ruler. Make their inputs smaller by the same factor.

The trick changes nothing before the rounding, because the two factors cancel:

$$
W x = \left(W \operatorname{diag}(s)\right)\left(\operatorname{diag}(s)^{-1} x\right)
$$

$$W$$ is the weight matrix, $$x$$ the input, and $$\operatorname{diag}(s)$$ multiplies each input channel by its own positive factor. This $$s$$ is not the scale of the ruler. In numbers: a weight of 0.05 times an input of 40 is 2, and so is 0.20 times 10. On the 4-bit ruler of the example, with marks 0.1286 apart, 0.05 becomes 0 and the result is lost. But 0.20 becomes 0.257, and the result is 2.57.

What remains is to choose the factors. Try several ways to stretch the ruler, run some sample text through each, and keep the one whose outputs are closest to the original:

$$
\min_{s}\ \left\lVert W X - Q\!\left(W \operatorname{diag}(s)\right) \operatorname{diag}(s)^{-1} X \right\rVert^2
$$

$$X$$ holds sample inputs and $$Q$$ is the rounding. AWQ does not search every factor. It takes $$s = \overline{|x|}^{\alpha}$$, the average size of each channel to a power $$\alpha$$. Then it tries a small set of values between 0 and 1 for $$\alpha$$. My shorter version took INT4 g128 from 17.46 to 16.76, a quarter of the way back to BF16, with no extra bits.

<details>
<summary>The paper's results on large models, and GPTQ</summary>

> [!PAPER] Lin et al. (2024), AWQ · Table 4 · page 7
> [![Table 4 of the AWQ paper: WikiText-2 perplexity of Llama-2 7B, 13B, 70B and LLaMA 7B to 65B. FP16 5.47, 4.88, 3.32 for Llama-2. INT4 g128: RTN 5.73, 4.98, 3.46; GPTQ 5.69, 4.98, 3.42; AWQ 5.60, 4.97, 3.41. INT3 g128: RTN 6.66, 5.52, 3.98; AWQ 6.24, 5.32, 3.74](/img/serving/paper-awq-table4.png)](/img/serving/paper-awq-table4.png)
>
> **What it says:** at 4 bits, plain rounding (RTN), GPTQ and AWQ all stay close to FP16 on models from 7B to 70B, and AWQ is slightly best. At 3 bits the gaps open up.
>
> **What it means:**
>
> GPTQ (Frantar et al., 2022) is the other widely used method. It rounds the weights one column at a time and adjusts the ones that are left, so that they cancel the error made so far. Both methods write ordinary INT4 g128 files that serving engines load directly.

</details>

## Why activations are hard: outliers

Weights are fixed and fairly even. Activations change with every input, and in large models a few channels carry values tens of times larger than the rest. Those few set the scale for everybody, and all other values fall on a handful of marks. That is the likely reason for our 79.8.

> [!PAPER] Xiao et al. (2023), SmoothQuant · Figure 4 · page 4
> [![Figure 4 of SmoothQuant: 3D plots of the absolute values of a linear layer's input activations and weights in OPT-13B. Original activations have a few channels with magnitudes above 70 and are hard to quantize; after SmoothQuant the activations are flat and easy, while the weights become slightly less flat but still easy](/img/serving/paper-smoothquant-fig4.png)](/img/serving/paper-smoothquant-fig4.png)
>
> **What it says:** in OPT-13B, a few channels of the activations have values above 70 and the rest are small. After SmoothQuant the activations are flat, and the weights are only a little less flat.
>
> **What it means:**
>
> The spikes stand in the same channels, whatever the input. So part of their size can move from the activation into the weight, with the same free scaling as in AWQ. Then both sides are easy to round.
>
> This matters for speed. With weights and activations in 8 bits, prefill can run on the 8-bit cores of an H100. At their peak they do twice as many operations per second as in BF16. Weight-only formats mostly help decode.

## FP8, and the KV cache in FP8

**FP8 (E4M3)** has 1 sign bit, 4 exponent bits and 3 mantissa bits. It reaches 448, and its marks stand closer together near zero, so it handles a wide range better than the even marks of INT8. H100-class GPUs compute in FP8 directly.

The option `--kv-cache-dtype fp8` stores the notes in 8 bits. Twice as many tokens fit, and each step reads half as many bytes of notes. The weights do not change. Take an 8B model and 64 requests with 1,125 tokens each, [the example of the plan](inference-how-many-gpus.md#step-3-how-much-arithmetic-and-how-much-reading). A step reads 19.7 GB instead of 24.4 GB, 19% less. The time saved can be smaller if the attention code must convert the notes back. With FlashAttention 3, vLLM computes the attention in FP8 as well.

I expected the quality loss to come from outliers. But separate scales for every token and head helped only a little. With one scale for the keys and one for the values, per layer and window, the loss was 0.52. Now it was 0.48. One possible reason is FP8 itself. Its three mantissa bits can move a number by up to 1/16 of its size, and more for very small ones. This test cannot prove it.

In vLLM, plain `fp8` uses the scales in the checkpoint, and 1.0 if there are none. Its documentation recommends calibrating them on a dataset.

<details>
<summary>Research notes: how the formats were measured</summary>

[![Terminal output of quant.py, the perplexity of Qwen2.5-0.5B on WikiText-2 for each scheme. BF16 gives 14.651, INT8 per channel 14.682 and FP8 per channel 14.769. INT4 gives 33.180 per channel, 17.459 with groups of 128, and 16.758 with AWQ scales. INT3 g128 gives 56.083. With activations too, FP8 gives 14.870 and INT8 14.999 per token, but 79.797 per tensor. An FP8 KV cache gives 15.169 with one scale per layer and 15.134 with one per token and head.](/img/serving/quant-run.png)](/img/serving/quant-run.png)

- The text was read in 292 windows of 1,024 tokens, which leaves out the last 70. The first token of each window is not predicted, so $$N$$ = 292 × 1,023 = 298,716. The embedding table, which this model shares with its output layer, stays in BF16.
- The share of equal next tokens compares each format with BF16 on the first 24 windows. The output also has the KL divergence between the two predictions, 0 for identical ones: 0.003 for INT8 weights and 0.20 for INT4 g128.
- The test used PyTorch 2.14, which had no FP8 type on the Apple GPU, so the script rounds to the E4M3 values in software. (PyTorch 2.15 added the type.) On 199,000 random values and 1,000 evenly spaced ones near zero it matches PyTorch's own conversion exactly.
- The AWQ version tries $$\alpha$$ from 0 to 1 in steps of 0.05, on 4,096 tokens of training text. It does so for each group of layers that read the same input.
- The KV runs take the scales from the data, separately for keys and values. With one pair per layer, that includes later tokens, which a live server cannot know. They round the keys before the rotary position encoding, while vLLM stores and rounds them after it. So they do not measure vLLM's default, a fixed scale of 1.0. vLLM's `fp8_per_token_head` type has a scale per token and head.
- Weight-only INT4 helps speed most at small batches, which wait for memory. At large batches decode depends more on arithmetic.

</details>

> [!TAKEAWAYS]
> - Quantization stores a short code and a shared scale. In the basic method the largest value sets the scale, so it harms all others that share it.
> - On Qwen2.5-0.5B, 8-bit weights added only 0.03 (INT8) and 0.12 (FP8) to a perplexity of 14.65.
> - With one scale per row, 4 bits gave 33.2. Groups of 128 with a zero point brought that to 17.5, and AWQ to 16.8.
> - Activations have outliers. INT8 with one scale for a whole window gave 79.8, and with one scale per token 15.0.
> - An FP8 KV cache added about 0.5. Measure your own model on your own task.

## Check yourself

<details><summary>Round the weights (0.70, 0.04) to 4 bits with one scale. What is left of the 0.04?</summary>

The scale is 0.70 ÷ 7 = 0.10. The 0.04 is 0.4 of a mark, so it becomes 0. With a scale of its own it would survive.

</details>

<details><summary>Why can AWQ multiply some weights by 4 without changing the model?</summary>

It divides the inputs of the same channels by 4, so the product is the same. Only the rounding changes: the larger weights use more marks of the ruler.

</details>

<details><summary>Which format should you try first, and why?</summary>

8-bit weights. They halve the bytes of every rounded weight, and in this test they cost almost no quality. By calculation the whole test model shrinks by only 36%, from 942 to 601 MiB. Its large embedding table stays in BF16. FP8 also lets an H100 compute on its faster 8-bit cores.

</details>

**Next:** [Many Fine-Tunes on One Model: Multi-LoRA Serving](inference-multi-lora.md). Fewer bits make one copy of the weights smaller. The next step is to share that copy between many versions of the model.

## References

1. J. Lin et al. [*AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*](https://arxiv.org/abs/2306.00978). MLSys 2024.
2. G. Xiao et al. [*SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*](https://arxiv.org/abs/2211.10438). ICML 2023.
3. E. Frantar et al. [*GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*](https://arxiv.org/abs/2210.17323). ICLR 2023.
4. P. Micikevicius et al. [*FP8 Formats for Deep Learning*](https://arxiv.org/abs/2209.05433). 2022.
5. vLLM. [Quantization](https://docs.vllm.ai/en/latest/features/quantization/) and [Quantized KV cache](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/).
6. Dataset: S. Merity et al. [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) (test split, raw).

