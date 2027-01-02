---
title: "Train Your Own I-JEPA on a Laptop"
description: "A small I-JEPA in one Python file: the masks, the training step, the slow copy and the probes, with honest results and everything that went wrong."
date: 2027-01-02
tags: [jepa, self-supervised-learning, computer-vision]
series: "JEPA, From the Ground Up"
motif: code
accent: "#4fd1a1"
series_part: 16
---

Our first model was dead after half an epoch. It gave almost the same embedding to every test picture. We let it run on, and it seemed to learn. A linear probe named 33.3% of the test pictures correctly before training, and **40.0%** after four epochs.

This page trains a small I-JEPA in one Python file, from the masks to the exam. It also shows how to tell a dead model from a living one. All runs were made on a laptop with an Apple M5 Pro. Ten epochs took between 5 and 12 minutes of pure training, while the graphics chip also did other work.

> [!TIP] The whole idea in one minute
> Four short pieces of code make an I-JEPA: the holes, the two networks, the step with its slow copy, and the probes.
>
> Without its protection, the model collapses at once. The loss looks perfect, and the effective rank and the linear probe even rise. The spread gives it away.
>
> With the real recipe, ten epochs without labels give 48.7% with a linear probe, and twenty give 54.7%. Raw pixels give 41.1%. The same network trained with labels gets 67.5%.

## The plan

We use CIFAR-10: 50,000 training pictures and 10,000 test pictures of ten kinds of things, 32 by 32 pixels. The labels stay in a drawer until the exam. The three networks are those of [the I-JEPA page](jepa-i-jepa.md), cut down to laptop size:

| | I-JEPA, ViT-B/16 | Ours |
|---|---|---|
| Picture, patch, grid | 224, 16, 14 × 14 | 32, 4, 8 × 8 |
| Encoder | 768 wide, 12 blocks | 192 wide, 6 blocks: 2.68 million weights |
| Predictor | 384 wide, 6 blocks | 96 wide, 3 blocks: 0.37 million weights |
| Batch, steps per epoch | 2048, about 625 | 128, 390 |

A score means nothing alone. So ask four questions first. What do the **raw pixels** give, without any network? What does the **untrained** network give? What does the same network reach **with labels**? And what does a **broken** recipe give?

<figure class="fig sketch"><svg viewBox="0 0 600 418" role="img" aria-label="Three ways to train the same networks. The real recipe: the target comes from a slow copy and gets no gradient. The broken one: the target comes from the encoder itself and the gradient flows through it. The third: the same, with a price for a cloud that is not round."><text class="sk-t sk-b" x="14" y="38" font-size="20" text-anchor="start">ijepa</text><path class="sk-f1" d="M26 54L126 54Q138 54 138 66L138 110Q138 122 126 122L26 122Q14 122 14 110L14 66Q14 54 26 54Z"/><path class="sk-l1" d="M23.8 52.6 C47.9 54.9, 66.1 54.6, 124.3 52.6 M25.4 53.8 C59.9 55, 96.6 55, 125.9 53.2 M126 54 C133.1 52.6, 137.7 57.7, 138.5 67.7 M126.7 54.6 C136.4 53.5, 138.5 57.7, 138.7 68.2 M138 67.9 C138.7 81.4, 139.3 93.4, 137.6 112 M137.3 66.1 C136.9 78.3, 138.2 88.9, 138.4 110.9 M138 110 C136.6 117.7, 133.1 121.9, 124.7 124.2 M139.3 110.6 C136.9 116.7, 131.5 123, 123.7 119.7 M126.2 121.5 C90.5 123.5, 51.4 121.8, 28.2 123.3 M125 123 C102.2 121.6, 77.2 122, 27 121.8 M26 122 C19.6 123.8, 16 117.5, 12.3 108.6 M27.5 120.3 C18.5 124.1, 13 119.1, 16.3 111.2 M13.6 111.7 C16.1 93.7, 15.7 82.7, 14.4 67.3 M13.5 108.9 C13.3 93, 13.8 77.7, 14.3 66.6 M14 66 C14.7 59.7, 18.5 52.4, 27.3 52 M14.8 67.6 C15.5 57.3, 18.8 54.8, 27.6 55.7 M26 54 C26 54, 26 54, 26 54 M26 54 C26 54, 26 54, 26 54"/><text class="sk-t" x="76" y="94.8" font-size="20" text-anchor="middle">encoder</text><path class="sk-l1" d="M144.9 89.9 C149.8 87, 158.5 87.9, 175.6 89.3 M143.8 87 C156.4 87.3, 167.4 88.9, 176.4 86.9"/><path class="sk-l1" d="M175.9 88.3 C174.2 88.7, 171.2 90.8, 165.2 94.5 M176.1 88.1 C171.6 90.4, 167.6 93.3, 165.2 95"/><path class="sk-l1" d="M175.4 87.9 C173.3 87.2, 171.7 85.5, 164.1 82 M176.2 87.9 C173.4 86.2, 171.2 84.9, 164.5 81.5"/><path class="sk-f2" d="M194 54L288 54Q300 54 300 66L300 110Q300 122 288 122L194 122Q182 122 182 110L182 66Q182 54 194 54Z"/><path class="sk-l2" d="M195.6 52.5 C213.3 54.6, 233.6 54.8, 287.2 54.3 M195 55 C217 54.1, 239.2 53.8, 287.6 54.3 M288 54 C297.1 55, 300.8 58.1, 302 68 M289.7 53.7 C294 55.3, 298.6 56.7, 302.5 65.1 M301.2 65.8 C300.2 77.1, 299.3 87.6, 301.9 111.9 M301 66.8 C300.4 78.4, 300.2 90.9, 299.3 109.2 M300 110 C297.9 120, 297.7 121.8, 287.2 122.9 M300.7 111 C298.3 118.1, 297.1 124.4, 289.4 122 M286.4 120.6 C261.4 124.9, 240.6 124.1, 196.2 120.8 M288.9 123 C251.3 123, 216.2 122.1, 193.3 122.3 M194 122 C185.4 120.5, 183.9 119.7, 180 110.9 M195.7 120.6 C188.2 120.9, 179.7 118.3, 179.8 111.8 M181.9 112 C181 93.1, 181 77.2, 184 64.9 M182.2 109.2 C181.6 101.5, 181.7 91.3, 182.8 65.7 M182 66 C180 57.5, 186.2 55.2, 193.5 55.2 M180.1 64.8 C182.9 57.6, 185.1 55.3, 194.3 51.7 M194 54 C194 54, 194 54, 194 54 M194 54 C194 54, 194 54, 194 54"/><text class="sk-t" x="241" y="94.8" font-size="20" text-anchor="middle">predictor</text><path class="sk-l2" d="M306.3 89.7 C310.4 88.2, 318 89.6, 338.5 86.6 M305.1 88.2 C314.5 88.8, 322.4 87.8, 338 88"/><path class="sk-l2" d="M337.7 88.2 C335.7 89, 333.8 91.3, 327.5 95.1 M337.8 87.8 C334.7 90.1, 331.4 91.4, 327 94.6"/><path class="sk-l2" d="M337.2 87.8 C336.4 86, 332.9 86, 326.4 81.1 M338 88.3 C334.3 86.1, 331.4 84.1, 327.2 81.1"/><path class="sk-fbad" d="M356 54L404 54Q416 54 416 66L416 110Q416 122 404 122L356 122Q344 122 344 110L344 66Q344 54 356 54Z"/><path class="sk-lbad" d="M356.9 52.3 C364.7 56.2, 374.8 52.5, 404.1 56.1 M356.3 54 C372 53.9, 386 53.3, 403.2 53.2 M404 54 C410.7 53, 417.9 58.5, 415.2 64 M402.3 52.7 C410.7 52.1, 417.8 55.8, 415.2 67.1 M414 68.2 C416.9 81.5, 414.4 95.1, 415.8 111.8 M416.6 65.3 C416.8 78.5, 417.3 90.8, 416.5 109.7 M416 110 C417.5 117.9, 411.9 121.7, 403.7 121.7 M416.2 111.4 C413.6 119.5, 411.7 120.6, 404.1 124.2 M405 124.1 C386.1 119.9, 369.9 120, 358.1 122.8 M404.7 122.9 C388.7 121.9, 373.2 121.9, 355.9 122.8 M356 122 C349.5 121.5, 345.8 117.6, 346.1 108.9 M358 120.9 C346.9 122.8, 345.4 117.5, 342.4 112.5 M344.3 108 C344.4 101.4, 344.8 89.2, 343.1 66.9 M344.8 109.5 C344.9 98.9, 344.7 87.3, 343.1 66.9 M344 66 C343.6 59.7, 347.9 53.7, 358.1 54 M343.8 66.3 C344.4 58, 350.5 55.8, 355 52.7 M356 54 C356 54, 356 54, 356 54 M356 54 C356 54, 356 54, 356 54"/><text class="sk-t" x="380" y="94.8" font-size="20" text-anchor="middle">loss</text><path class="sk-f3" d="M474 54L574 54Q586 54 586 66L586 110Q586 122 574 122L474 122Q462 122 462 110L462 66Q462 54 474 54Z"/><path class="sk-l3" d="M473.7 55.6 C495 54.4, 515.2 51.8, 575.4 54.3 M474.7 53.2 C508.2 54.1, 542.7 55.1, 573.7 52.9 M574 54 C583.4 52.4, 583.8 57.5, 585.6 65.1 M575.9 52.5 C582.1 53.9, 586.1 56.9, 585.7 66.3 M584.3 64.3 C584.9 77.1, 587.5 89.2, 584.2 111.8 M585.4 65.5 C584.6 76.3, 585.3 86.4, 585.1 110.9 M586 110 C585.1 116.3, 581.4 123.9, 573.8 123.5 M586.1 109.3 C586 116.1, 583.9 119.7, 576.3 123.5 M573.4 120.6 C534.5 124.4, 499.1 123.7, 476.1 123.3 M574.1 122.9 C538.8 123.2, 502.6 122.2, 472.9 123 M474 122 C468.1 124, 463.8 115.9, 462.9 108.4 M472.7 120.9 C465.3 122.1, 464.3 117.3, 461.8 110.2 M461.3 109.2 C460.3 92.4, 461.8 76.8, 461.4 67.4 M461.3 110.2 C461.3 94.5, 462.1 77.5, 462.9 65.6 M462 66 C462 55.9, 466.9 54.4, 473.5 55.9 M462.3 65.6 C462.2 56.8, 466.8 53.4, 476.5 55.4 M474 54 C474 54, 474 54, 474 54 M474 54 C474 54, 474 54, 474 54"/><text class="sk-t" x="524" y="94.8" font-size="20" text-anchor="middle">slow copy</text><path class="sk-l3" d="M454.4 88.4 C447.2 87.5, 439.9 86.2, 418.4 86.5 M457.1 88.5 C442.4 87.5, 429.3 87.8, 420.1 88.9"/><path class="sk-l3" d="M420.6 87.7 C422.3 86.2, 424.4 84.8, 431 81.7 M419.7 87.9 C424.6 85.2, 428.7 82.5, 431.4 81.5"/><path class="sk-l3" d="M420.1 87.3 C423 88.6, 425 90.4, 431.5 94.5 M419.9 87.6 C422.4 89.2, 424.4 91, 431.5 94.8"/><text class="sk-t sk-c3 sk-b" x="586" y="38" font-size="20" text-anchor="end">no gradient back</text><text class="sk-t sk-b" x="14" y="172" font-size="20" text-anchor="start">collapse</text><path class="sk-f1" d="M26 188L126 188Q138 188 138 200L138 244Q138 256 126 256L26 256Q14 256 14 244L14 200Q14 188 26 188Z"/><path class="sk-l1" d="M25.1 189.4 C45.6 190.6, 64.7 188.6, 123.9 190 M26 188.3 C48.5 187.7, 72.2 188.4, 125.3 188.1 M126 188 C133 188.8, 136.9 192, 139.1 199.5 M124.5 190 C134.8 189.7, 136.2 189.9, 139.5 202.3 M137.6 200.7 C136.4 215.5, 137.5 235.1, 138.5 245.7 M137 200.2 C138.1 210.4, 139.6 222.4, 138.3 243.2 M138 244 C136.3 252.6, 136 257.9, 126.3 256.3 M137.5 243.6 C137.4 251.5, 134.5 255, 126.9 254.8 M128 258.1 C98.3 255.5, 70.7 255.6, 28.1 254.9 M125.8 256.8 C97.9 256.4, 67 256.3, 25.5 255.3 M26 256 C17.8 254.6, 15.7 252.2, 14.6 244.7 M24.9 255.2 C19 258, 15 250.5, 14.4 244.8 M13.7 243.5 C13.6 234.7, 15.6 222.9, 15 199 M14 244.5 C14.6 226, 12.9 209.7, 13.1 200.9 M14 200 C15.7 192.1, 18.6 186.8, 28.1 188.8 M16 201.1 C13.7 191.1, 17.1 187.9, 27.2 190.4 M26 188 C26 188, 26 188, 26 188 M26 188 C26 188, 26 188, 26 188"/><text class="sk-t" x="76" y="228.8" font-size="20" text-anchor="middle">encoder</text><path class="sk-l1" d="M141.8 222.3 C151.8 222.4, 157.1 221.5, 175.3 222.3 M144.4 221.5 C151.1 221.4, 159.7 221.4, 175.8 221.8"/><path class="sk-l1" d="M176.3 221.7 C173.4 223.1, 172.2 224.6, 165.1 228.2 M176.3 222.3 C173.3 224.2, 170.3 225.8, 165 228.5"/><path class="sk-l1" d="M175.9 221.3 C174 220.2, 171.2 219.5, 165.5 215.7 M175.6 222 C172.8 220.3, 169.5 217.9, 165.1 215"/><path class="sk-f2" d="M194 188L288 188Q300 188 300 200L300 244Q300 256 288 256L194 256Q182 256 182 244L182 200Q182 188 194 188Z"/><path class="sk-l2" d="M192.4 189.2 C211 190.3, 232.2 188.7, 286.8 187.4 M193.4 187.3 C222.9 189.4, 251.7 189.7, 287 187 M288 188 C297 186.8, 300 192.4, 298.2 199.8 M287.5 189.1 C297.4 186.5, 301.4 194.1, 298.3 199.2 M300.8 198.6 C299.1 215.5, 298.7 229.3, 298.4 245.6 M300.8 200.9 C300.4 210.5, 300.4 222.3, 299.2 243.7 M300 244 C302 250.5, 296.2 257.8, 288.8 255 M299 244 C298.7 252.9, 295 256.3, 287.6 257.1 M288.2 257.2 C254.3 254.4, 221.1 255.5, 196.1 256.8 M287.5 256.8 C266.1 255.3, 244.2 256, 194 255.8 M194 256 C188 255.7, 183.5 250, 182.2 242.7 M193.2 255.5 C183.7 254.8, 181.7 249.6, 183 245.5 M182.1 243.8 C183 229.8, 180.9 217.4, 180.1 201 M182.6 244.8 C181.7 234.4, 181.8 223.3, 181.6 199.9 M182 200 C181 189.9, 186.3 189.7, 194.3 187.6 M181.3 198.3 C181.1 191.4, 188.4 188.4, 193.9 186.4 M194 188 C194 188, 194 188, 194 188 M194 188 C194 188, 194 188, 194 188"/><text class="sk-t" x="241" y="228.8" font-size="20" text-anchor="middle">predictor</text><path class="sk-l2" d="M307.6 222.1 C312.4 223.6, 321 223.2, 338.2 224 M305.8 222.7 C317.8 222, 327.5 221.8, 337.4 222.9"/><path class="sk-l2" d="M338.1 221.6 C336.4 223.5, 333.3 225.1, 327.4 228.8 M338.1 222 C334.2 224.5, 329.7 226.5, 326.8 228.9"/><path class="sk-l2" d="M337.7 221.2 C335.5 220.4, 333.9 219.8, 326.3 214.7 M338.2 221.7 C333.8 219.4, 329.7 217.2, 327 215.4"/><path class="sk-fbad" d="M356 188L404 188Q416 188 416 200L416 244Q416 256 404 256L356 256Q344 256 344 244L344 200Q344 188 356 188Z"/><path class="sk-lbad" d="M353.8 189.1 C366.8 186, 373.4 189.3, 403.8 189.1 M356.9 188.4 C374.3 188.3, 393.6 188.4, 404.8 188.1 M404 188 C410.7 189.1, 417.1 192.8, 415.8 200.2 M404.5 188.1 C414.1 188.4, 415.5 193.2, 416.1 201.2 M418 201 C415.8 211.1, 418.3 219.2, 416.7 245.5 M416.3 199.4 C416.8 212.8, 415.3 224.4, 416.4 244.2 M416 244 C417.2 252.9, 410.4 257.7, 405.3 258.1 M414.4 244.4 C414.1 254.3, 409.6 257.6, 402.2 254.3 M402.4 256.3 C393.4 256.2, 379.4 253.7, 358.1 254.4 M403.3 256.7 C386.9 256.9, 368.2 256.3, 356.6 256.3 M356 256 C347.7 256.7, 345.4 252.2, 343.9 245 M355.4 255.8 C347.4 256.7, 342.4 253.9, 345.6 246.2 M344.4 244.2 C346.3 229.2, 344.7 216.2, 343.6 198.6 M343.1 242.9 C344 231.9, 343.7 219.3, 344.1 199 M344 200 C344.6 192.2, 348 188.1, 354.6 186.4 M345 199.8 C342.5 191.7, 348.7 188.8, 354.6 187.4 M356 188 C356 188, 356 188, 356 188 M356 188 C356 188, 356 188, 356 188"/><text class="sk-t" x="380" y="228.8" font-size="20" text-anchor="middle">loss</text><path class="sk-f1" d="M474 188L574 188Q586 188 586 200L586 244Q586 256 574 256L474 256Q462 256 462 244L462 200Q462 188 474 188Z"/><path class="sk-l1" d="M474.9 187.9 C492.6 190.1, 513.8 190.2, 575.1 187.3 M473.1 187.6 C496.7 186.9, 518.4 186.3, 573.1 187.8 M574 188 C583.4 188.6, 587.4 191.9, 586.2 201.3 M573.6 187.9 C580.5 190.1, 583.8 194.2, 586.5 200.4 M583.9 201.5 C588.2 215.5, 587 231, 585.1 245.5 M585.1 199.5 C585.8 210.7, 586.7 220, 585 243.3 M586 244 C584.8 251.2, 580 255.5, 575.4 255.6 M584.3 242.3 C586.5 250.9, 581.8 256.7, 574.4 253.6 M575.3 257.1 C546.7 256.5, 518.3 257.5, 476.1 254.9 M574.9 256.7 C554.5 255.4, 532.4 256.1, 473.6 256.4 M474 256 C466.3 254.8, 463.4 250.6, 460.7 244.5 M474.6 255.8 C465.9 255.9, 461.4 253.7, 460 243.8 M461.4 245.4 C462.2 229.1, 461.8 217, 462 199.1 M461.8 243.6 C462.6 227.5, 463.4 209.5, 461.7 199.9 M462 200 C463 192.7, 467 188.8, 474.3 188.4 M463.4 199.1 C460.4 190.6, 465 186.4, 476.1 190.1 M474 188 C474 188, 474 188, 474 188 M474 188 C474 188, 474 188, 474 188"/><text class="sk-t" x="524" y="216" font-size="20" text-anchor="middle">same</text><text class="sk-t" x="524" y="241.6" font-size="20" text-anchor="middle">encoder</text><path class="sk-lbad sk-thick" d="M419.7 232.8 C427.7 235.4, 435.7 232.3, 454 235.9 M419.5 235 C428.9 233.4, 436.9 234.4, 455.5 233.5"/><path class="sk-lbad" d="M455.4 234.7 C453 235.4, 451 236.1, 444.6 240.8 M456 234.1 C453 235.4, 450.5 237.3, 444.9 240.4"/><path class="sk-lbad" d="M456.6 234.3 C453.7 232.3, 451.5 230.7, 445.1 226.7 M456.1 233.8 C452.5 231.8, 449.6 230.6, 445 226.9"/><path class="sk-l1" d="M456.3 209.8 C450.4 208.5, 443.3 209.1, 422 211 M456.7 210.8 C445.6 211.1, 435 210.2, 420.9 210.9"/><path class="sk-l1" d="M419.7 209.5 C421.9 209.3, 424 207, 430.8 203 M420.4 210 C423.6 208.1, 427.3 205.4, 430.9 203.5"/><path class="sk-l1" d="M419.2 210.7 C422.6 211.7, 424.7 212.5, 431.2 217.4 M419.7 209.7 C423.6 212.6, 427.4 214.9, 431 216.8"/><text class="sk-t sk-cbad sk-b" x="586" y="172" font-size="20" text-anchor="end">gradient flows back</text><text class="sk-t sk-b" x="14" y="306" font-size="20" text-anchor="start">sigreg</text><path class="sk-f1" d="M26 322L126 322Q138 322 138 334L138 378Q138 390 126 390L26 390Q14 390 14 378L14 334Q14 322 26 322Z"/><path class="sk-l1" d="M26.9 322.8 C44.4 321.5, 68.1 321.3, 127.6 322.1 M25.6 322.6 C63.8 321.6, 99.9 321, 126.1 322.1 M126 322 C132.3 323.5, 136.9 327.7, 136.5 334.8 M124.1 320.3 C132.4 321, 138.8 325.3, 136.6 334.1 M138.1 335.2 C138.1 345.2, 137.4 359.3, 138.9 379.3 M137.5 334.8 C137.2 347, 137.2 360.3, 138.5 377 M138 378 C137.6 387.1, 133.2 391.6, 123.9 389.6 M139.8 379.1 C139.9 386.1, 133.8 389.2, 126.6 387.8 M125.2 388.4 C101 388.4, 78 392.2, 28.1 388 M127 390.6 C101.6 391.4, 76.6 390.3, 25.5 389.1 M26 390 C17.7 388.4, 15.2 386.3, 13.3 379.3 M25.9 390.3 C15.8 389.5, 14.9 386.3, 11.7 376.5 M15.2 378.8 C13.5 366.6, 12.7 356.8, 12.2 332.2 M14.4 377.6 C14.4 363.1, 13.5 345.3, 12.9 333.4 M14 334 C13.5 326.2, 17.4 323.4, 25.4 322.5 M14.1 332.5 C16.4 326.4, 20.3 323.8, 27.1 323.3 M26 322 C26 322, 26 322, 26 322 M26 322 C26 322, 26 322, 26 322"/><text class="sk-t" x="76" y="362.8" font-size="20" text-anchor="middle">encoder</text><path class="sk-l1" d="M143.7 355.6 C150.6 355.2, 156 356.2, 174.5 354.4 M144 355.8 C156.8 356.1, 168.1 354.9, 176.6 355.8"/><path class="sk-l1" d="M175.4 355.5 C174.5 356.7, 171.8 358.8, 164.8 363.1 M176.1 355.6 C173.5 357.3, 171.4 358.9, 165.2 362.5"/><path class="sk-l1" d="M176.6 356.6 C173.6 355.2, 170.8 353.5, 165.3 349 M176.3 356.1 C173.1 354.4, 170.6 352.8, 164.6 349"/><path class="sk-f2" d="M194 322L288 322Q300 322 300 334L300 378Q300 390 288 390L194 390Q182 390 182 378L182 334Q182 322 194 322Z"/><path class="sk-l2" d="M194.3 322.6 C214.1 323.7, 231.2 324, 286.1 323.9 M193 321.5 C218.5 321.2, 242.3 322.5, 287.8 321 M288 322 C296.3 321.4, 300 328.2, 300 335.2 M287.1 323.8 C295 322.9, 299 324.4, 300.5 336.1 M301.3 333.2 C299.6 349.6, 297.4 366.8, 298.8 379.3 M299.1 333.3 C300.7 347.1, 301.4 360.2, 299.5 377.5 M300 378 C298.9 385, 297.8 391.5, 286.4 388.4 M301.2 379.5 C301.3 387.5, 294.4 390.5, 287.3 390.1 M289.8 391.9 C256.8 389.9, 223.7 390.1, 196 389.9 M288.7 390.6 C253 390.6, 215.7 390.4, 194.1 389.6 M194 390 C187.8 389.4, 183.1 384.1, 180.9 377.2 M194.1 390.6 C185.6 391.4, 181.5 385.4, 180.3 377.1 M183.6 379.2 C182.9 366, 182.4 355.6, 181.7 334.2 M183.1 377.9 C182.7 360.6, 181.4 343.5, 181.4 334.6 M182 334 C183.2 324, 185 321.8, 196 321.3 M183.8 334.1 C183.8 326.7, 186.6 324.3, 193.8 324.3 M194 322 C194 322, 194 322, 194 322 M194 322 C194 322, 194 322, 194 322"/><text class="sk-t" x="241" y="362.8" font-size="20" text-anchor="middle">predictor</text><path class="sk-l2" d="M305.1 355.5 C311.2 355.5, 320 357, 337.4 356.1 M305.3 356.9 C314.8 355.4, 323.1 356.1, 338.2 357"/><path class="sk-l2" d="M337.2 355.4 C336 356.9, 333 359.2, 327.1 362.1 M337.9 356 C334.5 357.6, 331.6 359.6, 327.1 362.9"/><path class="sk-l2" d="M338.3 356.6 C335.1 353.9, 333.5 354, 327.6 349.6 M338 355.8 C334.8 354.3, 330.8 352, 326.5 349.4"/><path class="sk-fbad" d="M356 322L404 322Q416 322 416 334L416 378Q416 390 404 390L356 390Q344 390 344 378L344 334Q344 322 356 322Z"/><path class="sk-lbad" d="M355.7 322.5 C365.5 323.4, 376.7 324.1, 403 321.2 M356.5 322.7 C372.7 322.9, 389.5 321.7, 403.4 322.1 M404 322 C409.9 323.8, 417.1 324.2, 417.5 335.5 M404.1 322.9 C411.7 319.7, 418.2 323.5, 418.3 333 M414.1 335.5 C416.3 349.6, 417 361, 417.1 379.2 M416.8 334 C417.1 347.3, 416.3 362.3, 416.6 378 M416 378 C414.1 387.3, 412 391.5, 402.9 391.5 M416.7 379.9 C416.6 383.8, 414 391.9, 402 392.4 M404 391 C390.5 390.8, 379.9 391.9, 358 391.9 M404.4 390.5 C388.3 389.9, 373 390.5, 356.6 390.2 M356 390 C347.6 390.5, 345 386.3, 342.6 379.6 M356.3 390.9 C349.3 388.2, 342.2 384.6, 342.9 377.8 M346 379.5 C341.8 365.5, 341.8 350.1, 345.2 331.8 M343.5 378.2 C343.8 366.9, 344.3 357.2, 343.9 333.7 M344 334 C342.5 326.3, 346.7 320.3, 356.3 320.2 M343.1 335.6 C345.3 327, 346.9 319.7, 354.6 320.3 M356 322 C356 322, 356 322, 356 322 M356 322 C356 322, 356 322, 356 322"/><text class="sk-t" x="380" y="362.8" font-size="20" text-anchor="middle">loss</text><path class="sk-f1" d="M474 322L574 322Q586 322 586 334L586 378Q586 390 574 390L474 390Q462 390 462 378L462 334Q462 322 474 322Z"/><path class="sk-l1" d="M472.4 321.3 C495.8 323.5, 512.7 321.1, 574.3 323.8 M474.9 321.9 C509.8 323.4, 546 323.8, 573.9 321.9 M574 322 C582.6 323.3, 587.4 327.6, 587.9 332.3 M573.3 322.6 C583.1 321.4, 586.4 324.5, 583.7 332.2 M584.4 336.1 C584.3 345.2, 585.7 355.2, 585.5 379.1 M585.6 334.1 C584.9 345.1, 586.5 357.8, 585.3 377.1 M586 378 C586.1 385.7, 581.6 389.2, 573 389 M586.6 377.7 C583.9 385.5, 581.2 390.9, 574.2 391.7 M572.5 391.9 C549.4 389.4, 521.2 389.6, 476 388 M573.8 390.5 C538.3 390.4, 502 390.1, 473.7 390.3 M474 390 C466.1 388.6, 463 384.7, 463.8 379.1 M475.5 391 C467.7 392.5, 461.2 384.4, 462.3 380.5 M462.9 376.3 C462.1 365.3, 463.2 355.3, 463.6 332.3 M462.2 378.8 C462.4 362.4, 461.8 347.4, 461.5 334.6 M462 334 C460.9 326.8, 465.7 321, 476 322.1 M461.5 334.9 C463.1 325.9, 468.3 322.4, 476 323 M474 322 C474 322, 474 322, 474 322 M474 322 C474 322, 474 322, 474 322"/><text class="sk-t" x="524" y="350" font-size="20" text-anchor="middle">same</text><text class="sk-t" x="524" y="375.6" font-size="20" text-anchor="middle">encoder</text><path class="sk-lbad sk-thick" d="M421.6 366.2 C426.4 367.3, 434.7 366.1, 457.6 368.1 M419.1 367.1 C432.9 368.1, 448.6 367.8, 456.3 367.6"/><path class="sk-lbad" d="M456.1 368.5 C454.2 368.8, 452.2 370.1, 444.4 374.1 M455.8 368.2 C454 369.5, 451.5 370.5, 445.1 374.5"/><path class="sk-lbad" d="M455.7 368.1 C453.3 367.4, 451.2 365, 444.8 361.6 M455.9 367.9 C453.5 366.5, 450.7 365.2, 444.5 361"/><path class="sk-l1" d="M453.8 343.2 C449.2 345.1, 442.2 343.1, 421.2 343.1 M456.2 345.1 C446.6 343.5, 438.5 343.6, 419.5 345"/><path class="sk-l1" d="M420.3 343.3 C421.5 342.8, 425.3 341.2, 430.5 337.9 M420.2 344.1 C423.4 342, 425.7 340.1, 431.1 337.5"/><path class="sk-l1" d="M419.9 344.5 C422.1 345.1, 424.2 346.6, 431 350.7 M420.4 343.8 C423.4 345.7, 426.6 348, 431.3 350.9"/><text class="sk-t sk-c4 sk-b" x="586" y="306" font-size="20" text-anchor="end">+ keep the cloud round</text></svg><figcaption>Three ways to train the same encoder and predictor. The main change is on the right side.</figcaption></figure>

The whole program is one file, [g4_train.py](https://github.com/ishwar6/ishwar-books/blob/main/code/jepa/g4_train.py). Here are its four pieces. All code on this page is from that file, with a few lines left out where you see three dots.

## Piece 1: the holes

Four target blocks, one large context, and no target patch in the context. On our grid of 64 patches, a target has 8, 9 or 12 patches.

```python
def sample_masks(n, m=4):
    h, w = block_size((.15, .2), (.75, 1.5)); H, W = block_size((.85, 1.), (1., 1.))
    ...
    targets = place(m * n, h, w).flatten(1)
    context = place(n, H, W).flatten(1) & ~targets.view(m, n, -1).any(0)                # no target patch may stay
    c = int(context.sum(1).min())                               # all pictures of a batch keep the same number
    ...
    keep = (torch.rand(n, GRID * GRID) + context).topk(c).indices   # a random choice, so the cut has no favourite corner
```

`place` draws random corners and returns a yes/no grid. `context` is such a grid too. The lists of a batch must have the same length, so each picture keeps only `c` patches, as many as the poorest picture has.

The last line does that cut. The official code always drops the patches at the bottom, and here we do it differently. We add a random number between 0 and 1 to each patch. Visible patches then have more than 1, so the `c` largest are a random choice among them.

There are two smaller differences. We draw area and aspect ratio separately, and our blocks may touch the last row and column.

## Piece 2: the networks

The encoder is a plain Vision Transformer. Two lines make it a JEPA encoder:

```python
    def forward(self, x, keep=None):
        x = self.patch(x).flatten(2).transpose(1, 2) + self.pos     # the address goes in first ...
        if keep is not None: x = pick(x, keep)                      # ... then the hidden patches go out
        return self.norm(self.blocks(x))
```

The order matters. Drop the patches first, and the encoder no longer knows where the others were.

The predictor gets the context and a question for each hidden patch:

```python
    def forward(self, s_x, context, targets):
        m, n, k = targets.shape; pos = self.pos.expand(n, -1, -1)
        seen = self.inp(s_x) + pick(pos, context)
        ask = self.hole + torch.cat([pick(pos, t) for t in targets])                       # [m*n, k, d]: the address of each hole
        x = self.blocks(torch.cat([seen.repeat(m, 1, 1), ask], 1))                         # each target block is guessed alone
        return self.out(self.norm(x[:, -k:]))
```

`self.hole` is the one learned vector that says "something is missing here". Only the address makes one question different from the next. The `repeat` puts the four blocks of a photo into the batch as four separate tasks, so they cannot help each other.

## Piece 3: the step

```python
    if A.arm == 'ijepa':
        with torch.no_grad(): s_y = F.layer_norm(slow(x), (DIM,))   # the slow copy sees the FULL picture; no gradient
    else: s_y = enc(x)                                              # the two other arms: same network, gradient flows
    goal = pick(s_y.repeat(4, 1, 1), flat)                          # cut the targets out of the OUTPUT
    guess = pred(enc(x, context), context, targets)
    if A.arm != 'sigreg': return F.smooth_l1_loss(guess, goal)
```

Read the second line twice. `torch.no_grad()` and `slow` are two parts of the protection against [collapse](jepa-collapse.md). The predictor is [the third](jepa-the-slow-teacher.md), and it is in all our runs. After the optimiser has moved the encoder, the copy follows:

```python
        m = A.ema + (1 - A.ema) * step / total                      # from 0.996 up to 1
        with torch.no_grad(): torch._foreach_lerp_(list(slow.parameters()), list(enc.parameters()), 1 - m)
```

`lerp` is the moving average $$\bar\theta \leftarrow \bar\theta + (1 - m)(\theta - \bar\theta)$$, for all weights at once. It is the same formula as $$m\,\bar\theta + (1 - m)\,\theta$$.

> [!PAPER] Assran et al. (2023), I-JEPA · Appendix A.1 · page 12
> [![The paragraph of the paper about optimisation: AdamW, batch size 2048, the learning rate, the weight decay and the momentum](/img/jepa/papers/g4-recipe.png)](/img/jepa/papers/g4-recipe.png)
>
> **What it says:** the learning rate climbs and then falls on a cosine. The slow copy starts with a "momentum value of 0.996", which grows to 1 during training.
>
> **What it means:** we keep this shape and change the scale. Our rate climbs for a tenth of the run to 0.001, then falls. We keep the weight decay at 0.05, which the paper also tried. Our batch is 16 times smaller. Ten epochs make 3,900 steps, and the paper's 300 epochs make about 187,000.

Three small things in the file are not shown here. Each training picture is a random crop, 30% to 100% of its area, scaled back to 32 pixels. There are no flips and no colour changes. Weight decay acts on the matrices only, not on biases and norms. And for I-JEPA the exam reads the slow copy, while for the other runs it reads the trained encoder.

## Piece 4: is it alive, and is it any good?

The loss cannot answer this, because a dead model has a perfect loss. We read four meters at every check.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="Four meters for a training run. The loss can be low for a dead model. The spread of the embeddings shows a collapse at once. The effective rank shows how many directions are used. The probe shows if the embeddings are useful, but it can hide a tiny spread."><circle class="sk-fbad" cx="78" cy="124" r="54"/><path class="sk-lbad" d="M60.8 72.6 C67.9 68.8, 77.8 67.9, 86.2 69.6 C94.7 71.3, 105.1 76.9, 111.5 82.8 C118 88.7, 122.2 96.7, 125 105 C127.7 113.3, 129.4 123.5, 128.1 132.7 C126.7 141.9, 122.1 152.8, 116.6 159.9 C111.1 167, 103 172.3, 94.9 175.3 C86.8 178.3, 76.3 179.6, 68.1 177.9 C59.9 176.3, 52.3 171.1, 45.9 165.2 C39.4 159.3, 32.3 150.7, 29.3 142.3 C26.2 133.9, 25.9 123.5, 27.6 114.6 C29.3 105.7, 33.4 95.9, 39.4 89 C45.3 82.1, 59.1 75.9, 63.1 73.2 C67.2 70.5, 63.5 72.2, 63.6 72.9 M90.7 71.1 C99.1 72.4, 108 78.6, 114 84.7 C120.1 90.8, 124.4 99.1, 126.9 107.5 C129.4 116, 131.4 126.7, 129.3 135.5 C127.2 144.3, 120.4 153.6, 114.2 160.4 C108 167.2, 100.1 173.4, 92 176.3 C83.9 179.2, 73.7 180.2, 65.8 177.9 C57.8 175.7, 50.3 169, 44.3 162.9 C38.3 156.9, 32.7 149.7, 29.8 141.5 C27 133.3, 25.6 122.7, 27.2 113.6 C28.9 104.5, 33.7 93.7, 39.5 86.7 C45.3 79.7, 53.7 74.4, 62.2 71.8 C70.6 69.2, 86 71.5, 90.2 71.3 C94.4 71, 88 69.7, 87.5 70.3"/><path class="sk-lbad sk-thick" d="M78.9 129.9 C70.5 123.9, 66 121.3, 43.6 111.3 M77.8 127 C66.2 121, 52.6 115.9, 44.4 108.9"/><text class="sk-t sk-b" x="78" y="48" font-size="22" text-anchor="middle">loss</text><text class="sk-t" x="78" y="216" font-size="20" text-anchor="middle">falls also when</text><text class="sk-t" x="78" y="241.6" font-size="20" text-anchor="middle">the model dies</text><circle class="sk-f3" cx="226" cy="124" r="54"/><path class="sk-l3" d="M234.8 69.6 C242.9 70.5, 253 75.6, 259.7 81.6 C266.4 87.5, 272.4 96.7, 275.2 105.5 C277.9 114.3, 277.7 125.3, 276 134.4 C274.4 143.5, 270.8 153, 265.1 160.1 C259.5 167.3, 250.2 174.1, 242.2 177.3 C234.1 180.5, 224.9 181.2, 216.8 179.5 C208.7 177.7, 200.1 173, 193.6 166.8 C187.1 160.6, 180.5 151.3, 177.7 142.5 C174.9 133.7, 175.1 123.1, 176.9 113.9 C178.6 104.7, 182.9 94.2, 188.3 87.3 C193.7 80.4, 200.4 75, 209.1 72.2 C217.9 69.5, 235 70.4, 240.9 70.8 C246.7 71.2, 244.5 73.6, 244.3 74.6 M246.9 74.2 C254.4 77, 262.3 83.4, 267.5 91.1 C272.6 98.7, 276.5 110.5, 277.5 120.1 C278.6 129.8, 277.6 140.6, 273.6 149.1 C269.6 157.5, 260.9 165.6, 253.4 170.8 C245.9 176, 236.7 179.5, 228.6 180.1 C220.6 180.7, 212.6 178.5, 205.2 174.6 C197.8 170.8, 189.3 164.9, 184.3 156.9 C179.2 149, 175.8 136.1, 174.9 126.8 C174 117.6, 175.6 109.3, 179.1 101.3 C182.6 93.3, 188.8 84.3, 195.7 78.9 C202.6 73.4, 211.7 69.2, 220.5 68.5 C229.4 67.7, 243.9 73.2, 248.6 74.4 C253.4 75.6, 249.4 74.7, 248.8 75.7"/><path class="sk-l3 sk-thick" d="M224.4 127.6 C230.4 125, 238.2 118.8, 253.9 104.1 M226.6 127.6 C231.5 121.8, 238.4 116.6, 255.1 102.6"/><text class="sk-t sk-b" x="226" y="48" font-size="22" text-anchor="middle">spread</text><text class="sk-t" x="226" y="216" font-size="20" text-anchor="middle">near zero:</text><text class="sk-t" x="226" y="241.6" font-size="20" text-anchor="middle">collapse</text><circle class="sk-f1" cx="374" cy="124" r="54"/><path class="sk-l1" d="M355.9 72.1 C363 67.9, 372.6 67, 380.7 68.1 C388.8 69.3, 397.8 72.9, 404.7 78.8 C411.6 84.8, 418.7 94.7, 422.1 103.7 C425.6 112.7, 426.7 123.4, 425.5 132.8 C424.4 142.1, 420.5 152.7, 415.3 159.9 C410 167.1, 401.9 172.5, 393.9 176 C385.9 179.6, 375.6 182.2, 367.2 181.1 C358.8 179.9, 350.3 175.1, 343.6 169.2 C336.9 163.3, 330.5 154.3, 327.2 145.6 C323.8 136.9, 322.4 126.2, 323.5 117 C324.6 107.8, 326.7 98.5, 333.6 90.2 C340.5 82, 357.7 71.1, 364.9 67.4 C372.1 63.7, 376.5 67.1, 376.7 68 M352.3 73.2 C359.3 68.5, 370.6 66.4, 379.3 67.4 C388 68.4, 397.4 73.7, 404.5 79.1 C411.6 84.5, 418.1 91.6, 421.7 99.8 C425.3 108, 426.9 118.8, 426.2 128.4 C425.5 138.1, 422.5 149.9, 417.3 157.7 C412.2 165.6, 403.5 171.6, 395.4 175.5 C387.4 179.3, 377.8 182, 369.2 180.9 C360.5 179.9, 350.7 174.5, 343.7 169.1 C336.7 163.7, 330.8 156.7, 327.1 148.6 C323.4 140.5, 320.5 130, 321.6 120.5 C322.6 111, 328.2 99.2, 333.5 91.4 C338.7 83.5, 349.6 76.4, 353 73.5 C356.4 70.5, 353.7 73, 353.8 73.7"/><path class="sk-l1 sk-thick" d="M374.3 129.7 C374.9 120, 378.5 113.4, 386.5 86.6 M373.1 128.2 C377.2 118.6, 380.1 107.4, 386 88"/><text class="sk-t sk-b" x="374" y="48" font-size="22" text-anchor="middle">rank</text><text class="sk-t" x="374" y="216" font-size="20" text-anchor="middle">how many</text><text class="sk-t" x="374" y="241.6" font-size="20" text-anchor="middle">directions</text><circle class="sk-f2" cx="522" cy="124" r="54"/><path class="sk-l2" d="M529.8 73.7 C538.1 74.4, 548 79.1, 554.6 84.1 C561.2 89.1, 566.3 96.1, 569.2 103.9 C572.1 111.7, 573.4 122.4, 572.1 131 C570.8 139.7, 566.5 149.1, 561.4 155.7 C556.3 162.4, 549.4 167.7, 541.5 171.1 C533.5 174.4, 522.2 176.8, 513.7 175.6 C505.1 174.4, 496.6 169, 490.1 163.7 C483.6 158.5, 477.7 151.9, 474.6 144.1 C471.5 136.4, 470.4 125.9, 471.5 117.2 C472.6 108.5, 475.8 98.9, 481 91.9 C486.3 85, 494.1 78.2, 502.8 75.3 C511.5 72.3, 527.4 74.1, 533.4 74.3 C539.5 74.5, 538.9 75.8, 539 76.5 M511.9 74.1 C519.6 71.6, 528.6 73.4, 536.3 75.7 C544.1 78.1, 552 81.8, 558.2 88.2 C564.3 94.7, 571 105.6, 573.3 114.4 C575.5 123.2, 574.2 133.1, 571.6 140.8 C569 148.6, 564.3 155.1, 557.6 160.6 C550.9 166.2, 540.3 172.3, 531.6 174.4 C522.9 176.4, 513.1 175.7, 505.5 173 C497.8 170.3, 491.4 164.2, 485.8 157.9 C480.1 151.6, 473.5 143.7, 471.7 135.2 C469.9 126.8, 472 115.6, 474.8 107.4 C477.6 99.1, 482.1 91.1, 488.2 85.6 C494.3 80.1, 507.5 76.4, 511.5 74.4 C515.4 72.4, 511.9 73.1, 511.8 73.6"/><path class="sk-l2 sk-thick" d="M519.8 127.4 C529.1 120.2, 530.6 118, 546.8 97.4 M521.9 128.8 C528.9 119.8, 537.9 110.9, 549 97.5"/><text class="sk-t sk-b" x="522" y="48" font-size="22" text-anchor="middle">probe</text><text class="sk-t" x="522" y="216" font-size="20" text-anchor="middle">useful? but it</text><text class="sk-t" x="522" y="241.6" font-size="20" text-anchor="middle">enlarges dust</text><text class="sk-t sk-b" x="300" y="300" font-size="21" text-anchor="middle">read all four, and never the loss alone</text></svg><figcaption>Four meters. Each one can be fooled, but hardly all of them together.</figcaption></figure>

**The spread.** Take the mean embedding $$\bar s_n$$ of each of $$N$$ test pictures. For each of the $$d$$ numbers, compute the standard deviation over the pictures. Then average:

$$
\text{spread} = \frac1d \sum_{j=1}^{d} \sqrt{\frac{1}{N-1} \sum_{n=1}^{N} \big(\bar s_{n,j} - \mu_j\big)^2}
$$

$$\mu_j$$ is the mean of number $$j$$ over the pictures. If all pictures get the same embedding, the spread is 0.

**The effective rank.** How many directions does the cloud use? Let $$\lambda_i$$ be the variances of the cloud along its main axes, and $$p_i = \lambda_i / \sum_k \lambda_k$$ their shares. Then:

$$
\text{rank} = \exp\Big(-\sum_i p_i \ln p_i\Big)
$$

Two equal shares of 0.5 give $$e^{\ln 2} = 2$$. Shares of 0.9 and 0.1 give $$e^{0.325} = 1.38$$. [Other formulas](jepa-collapse.md) carry the same name, so compare only values from one formula.

**The two probes.** They are [the exams](jepa-i-jepa-results.md) of the last page: 20 nearest neighbours, and one linear layer. Here is the line that will matter later:

```python
    mean, std = a.mean(0), a.std(0) + 1e-6; a, b = (a - mean) / std, (b - mean) / std
```

It brings every number of the embedding to the same scale before the linear layer. That is normal practice. It is also a trap.

## First run: no protection

We start with the broken recipe. The target comes from the same network, and the gradient flows through it. Four epochs are enough:

| Epoch | Loss | Spread | Effective rank | k-NN | Linear probe |
|---|---|---|---|---|---|
| 0, random weights | | 0.3360 | 2.4 | 31.0 | 33.3 |
| 0.5 | 0.00020 | 0.0044 | 5.9 | 32.6 | 36.4 |
| 2 | 0.00002 | 0.0016 | 9.1 | 29.9 | 39.6 |
| 4 | 0.00001 | **0.0012** | 11.2 | 27.3 | **40.0** |

Read it as a tired engineer would. The loss is almost perfect. The rank goes up, so the cloud seems richer. The linear probe climbs by 6.6 points. At epoch 2 it is at 39.6%, and our healthy run has 40.3% at the same time.

But two columns warn you. The k-NN score ends below the untrained network, and the spread is about 270 times smaller than at the start.

<figure class="scene3d"><div class="scene3d-box" data-scene="jp_g4_cloud"></div><figcaption>Ninety test pictures in two of our runs, at the real places of their embeddings. Choose a recipe and watch the cloud and the loss together.</figcaption></figure>

Why does the probe pass a dead model? Look again at the line that brings every number to the same scale. It divides by the standard deviation. With a spread of 0.0012, it multiplies what is left by about 800. The embeddings are dust, but the dust still has a faint order, and the probe looks through a microscope.

There is an easy test. Add random noise with a standard deviation of 0.01 to every number of the embedding, and repeat the exams:

| | Linear probe | with noise | k-NN | with noise |
|---|---|---|---|---|
| No protection, 4 epochs | 40.0 | **16.6** | 27.3 | **11.9** |
| I-JEPA, 10 epochs | 48.6 | 48.7 | 46.1 | 46.0 |

Guessing gives 10%. Noise that the healthy model does not feel wipes out the dead one. The test measures how large the differences are, not whether they exist. Multiply the dead embeddings by 250 first, and the noise would do little.

One point of fairness. Our broken recipe lacks three things: the stop-gradient, the slow copy, and the layer normalisation of the targets. We did not test them one by one. The SIGReg run below also has targets without normalisation, and a squared error in place of smooth L1.

## Second run: the real recipe

Now the target comes from the slow copy, without a gradient. We ran ten epochs with three different random seeds. Every other row is a single run.

| Run | Spread | Rank | k-NN | Linear probe |
|---|---|---|---|---|
| Raw pixels | | | 45.7 | 41.1 |
| Untrained network | 0.336 | 2.4 | 31.0 | 33.3 |
| No protection, 4 epochs | 0.0012 | 11.2 | 27.3 | 40.0 |
| **I-JEPA, 10 epochs, 3 seeds** | 0.287 to 0.307 | 8.9 to 10.2 | **45.9** | **48.7** |
| I-JEPA, 20 epochs | 0.340 | 17.3 | **54.1** | **54.7** |
| SIGReg in place of the copy, 10 epochs | 0.708 | 4.6 | 30.6 | 31.6 |
| With labels, 10 epochs | 0.591 | 12.3 | 67.4 | 67.5 |

<figure class="fig"><svg viewBox="0 0 640 344" role="img" aria-label="Linear probe accuracy against epochs for our runs, with raw pixels as a dashed line. with labels: 67.5 percent; I-JEPA, 20 epochs: 54.7 percent; I-JEPA, 10 epochs: 48.6 percent; SIGReg: 31.6 percent; no protection: 40.0 percent; raw pixels 41.1 percent."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-tick" x="0.0" y="20.0" text-anchor="start">linear probe, % right</text><line class="grid" x1="44" y1="290.0" x2="484" y2="290.0"/><text class="t-tick" x="36.0" y="294.0" text-anchor="end">30</text><line class="grid" x1="44" y1="240.0" x2="484" y2="240.0"/><text class="t-tick" x="36.0" y="244.0" text-anchor="end">40</text><line class="grid" x1="44" y1="190.0" x2="484" y2="190.0"/><text class="t-tick" x="36.0" y="194.0" text-anchor="end">50</text><line class="grid" x1="44" y1="140.0" x2="484" y2="140.0"/><text class="t-tick" x="36.0" y="144.0" text-anchor="end">60</text><line class="grid" x1="44" y1="90.0" x2="484" y2="90.0"/><text class="t-tick" x="36.0" y="94.0" text-anchor="end">70</text><line class="grid" x1="44" y1="40.0" x2="484" y2="40.0"/><text class="t-tick" x="36.0" y="44.0" text-anchor="end">80</text><text class="t-tick" x="44.0" y="310.0" text-anchor="middle">0</text><text class="t-tick" x="154.0" y="310.0" text-anchor="middle">5</text><text class="t-tick" x="264.0" y="310.0" text-anchor="middle">10</text><text class="t-tick" x="374.0" y="310.0" text-anchor="middle">15</text><text class="t-tick" x="484.0" y="310.0" text-anchor="middle">20</text><text class="t-tick" x="264.0" y="332.0" text-anchor="middle">epochs</text><line class="axis" stroke-dasharray="5 5" x1="44" y1="234.4" x2="484" y2="234.4"/><text class="t-note" x="492.0" y="238.4" text-anchor="start">raw pixels 41.1</text><polyline class="l1" points="44.0,273.4 88.0,162.6 132.0,140.4 176.0,123.0 220.0,103.8 264.0,102.3"/><g class="mark"><title>labels, epoch 0.0: 33.3%</title><circle class="s1 ring" cx="44.0" cy="273.4" r="4"/></g><g class="mark"><title>labels, epoch 2.0: 55.5%</title><circle class="s1 ring" cx="88.0" cy="162.6" r="4"/></g><g class="mark"><title>labels, epoch 4.0: 59.9%</title><circle class="s1 ring" cx="132.0" cy="140.4" r="4"/></g><g class="mark"><title>labels, epoch 6.0: 63.4%</title><circle class="s1 ring" cx="176.0" cy="123.0" r="4"/></g><g class="mark"><title>labels, epoch 8.0: 67.2%</title><circle class="s1 ring" cx="220.0" cy="103.8" r="4"/></g><g class="mark"><title>labels, epoch 10.0: 67.5%</title><circle class="s1 ring" cx="264.0" cy="102.3" r="4"/></g><text class="t-note" x="273.0" y="106.3" text-anchor="start">with labels 67.5</text><polyline class="l3" points="44.0,273.4 132.0,214.0 220.0,181.5 308.0,173.7 396.0,168.6 484.0,166.6"/><g class="mark"><title>ijepa, epoch 0.0: 33.3%</title><circle class="s3 ring" cx="44.0" cy="273.4" r="4"/></g><g class="mark"><title>ijepa, epoch 4.0: 45.2%</title><circle class="s3 ring" cx="132.0" cy="214.0" r="4"/></g><g class="mark"><title>ijepa, epoch 8.0: 51.7%</title><circle class="s3 ring" cx="220.0" cy="181.5" r="4"/></g><g class="mark"><title>ijepa, epoch 12.0: 53.3%</title><circle class="s3 ring" cx="308.0" cy="173.7" r="4"/></g><g class="mark"><title>ijepa, epoch 16.0: 54.3%</title><circle class="s3 ring" cx="396.0" cy="168.6" r="4"/></g><g class="mark"><title>ijepa, epoch 20.0: 54.7%</title><circle class="s3 ring" cx="484.0" cy="166.6" r="4"/></g><text class="t-note" x="493.0" y="170.6" text-anchor="start">I-JEPA, 20 epochs 54.7</text><polyline class="l3" points="44.0,273.4 88.0,238.3 132.0,217.0 176.0,205.0 220.0,199.4 264.0,196.9"/><g class="mark"><title>ijepa, epoch 0.0: 33.3%</title><circle class="s3 ring" cx="44.0" cy="273.4" r="4"/></g><g class="mark"><title>ijepa, epoch 2.0: 40.3%</title><circle class="s3 ring" cx="88.0" cy="238.3" r="4"/></g><g class="mark"><title>ijepa, epoch 4.0: 44.6%</title><circle class="s3 ring" cx="132.0" cy="217.0" r="4"/></g><g class="mark"><title>ijepa, epoch 6.0: 47.0%</title><circle class="s3 ring" cx="176.0" cy="205.0" r="4"/></g><g class="mark"><title>ijepa, epoch 8.0: 48.1%</title><circle class="s3 ring" cx="220.0" cy="199.4" r="4"/></g><g class="mark"><title>ijepa, epoch 10.0: 48.6%</title><circle class="s3 ring" cx="264.0" cy="196.9" r="4"/></g><polyline class="l4" points="44.0,273.4 88.0,287.6 132.0,283.2 176.0,280.1 220.0,282.1 264.0,281.8"/><g class="mark"><title>sigreg, epoch 0.0: 33.3%</title><circle class="s4 ring" cx="44.0" cy="273.4" r="4"/></g><g class="mark"><title>sigreg, epoch 2.0: 30.5%</title><circle class="s4 ring" cx="88.0" cy="287.6" r="4"/></g><g class="mark"><title>sigreg, epoch 4.0: 31.4%</title><circle class="s4 ring" cx="132.0" cy="283.2" r="4"/></g><g class="mark"><title>sigreg, epoch 6.0: 32.0%</title><circle class="s4 ring" cx="176.0" cy="280.1" r="4"/></g><g class="mark"><title>sigreg, epoch 8.0: 31.6%</title><circle class="s4 ring" cx="220.0" cy="282.1" r="4"/></g><g class="mark"><title>sigreg, epoch 10.0: 31.6%</title><circle class="s4 ring" cx="264.0" cy="281.8" r="4"/></g><text class="t-note" x="273.0" y="285.8" text-anchor="start">SIGReg 31.6</text><polyline class="l2" points="44.0,273.4 55.0,258.1 66.0,247.6 77.0,244.7 88.0,242.2 99.0,241.6 110.0,241.0 121.0,240.4 132.0,240.2"/><g class="mark"><title>collapse, epoch 0.0: 33.3%</title><circle class="s2 ring" cx="44.0" cy="273.4" r="4"/></g><g class="mark"><title>collapse, epoch 0.5: 36.4%</title><circle class="s2 ring" cx="55.0" cy="258.1" r="4"/></g><g class="mark"><title>collapse, epoch 1.0: 38.5%</title><circle class="s2 ring" cx="66.0" cy="247.6" r="4"/></g><g class="mark"><title>collapse, epoch 1.5: 39.1%</title><circle class="s2 ring" cx="77.0" cy="244.7" r="4"/></g><g class="mark"><title>collapse, epoch 2.0: 39.6%</title><circle class="s2 ring" cx="88.0" cy="242.2" r="4"/></g><g class="mark"><title>collapse, epoch 2.5: 39.7%</title><circle class="s2 ring" cx="99.0" cy="241.6" r="4"/></g><g class="mark"><title>collapse, epoch 3.0: 39.8%</title><circle class="s2 ring" cx="110.0" cy="241.0" r="4"/></g><g class="mark"><title>collapse, epoch 3.5: 39.9%</title><circle class="s2 ring" cx="121.0" cy="240.4" r="4"/></g><g class="mark"><title>collapse, epoch 4.0: 40.0%</title><circle class="s2 ring" cx="132.0" cy="240.2" r="4"/></g><text class="t-note" x="141.0" y="262.2" text-anchor="start">no protection 40.0</text></svg><figcaption>The linear probe during our runs. Each dot is one check on the 10,000 test pictures. I-JEPA with 10 epochs is seed 0.</figcaption></figure>

**Does it beat the pixels?** With the linear probe, clearly: 7.5 points. With k-NN after ten epochs, no. 45.9 against 45.7 is a tie, because 10,000 test pictures alone make a score uncertain by about half a point. Our three seeds lie within 0.1 of each other in the linear probe, and that is partly luck.

**What does it take, then?** Time. We doubled the training to 20 epochs, about 11 minutes. Now I-JEPA beats the pixels on both exams: 54.7 against 41.1, and 54.1 against 45.7. This is one seed, but the lead is far larger than that uncertainty.

**How far is it from labels?** The same encoder with labels reaches 67.5 in the same ten epochs. So our I-JEPA has covered less than half of the way from the untrained network to that mark.

### A model that is alive and useless

Our third recipe is the one with [SIGReg](jepa-sigreg.md). The gradient flows through both sides, and a penalty asks the cloud of embeddings to look like a round bell. It did prevent the collapse. The spread is even larger than I-JEPA's. But the linear probe gives 31.6%, less than before training.

So we looked inside. Remove the address, and ask how much of the variance between patches lies inside a photo. In the untrained network it is 71%, in our I-JEPA 57%, and in the SIGReg run 31%. The patches of one photo say much of the same thing, and that is easy to predict.

But the cloud never became round. At the end, the penalty was still about six times as large as for a truly Gaussian batch. It made up most of the loss that was left. So this run shows a training that got stuck. It does not show what a round cloud is worth.

In fact, [our other small test](jepa-lejepa-tested.md) on CIFAR-10 had the opposite result. There a little SIGReg lifted the k-NN score from 29% to 47%. The two tests differ in many ways:

| | The other test, SIGReg helps | This test, it does not |
|---|---|---|
| What must agree | two crops of a photo, with new colours | hidden and visible patches of one crop |
| SIGReg acts on | one vector for each photo, after a projector | single patches, straight from the encoder |
| The cloud | 256 points, 64 numbers each | 128 points, 192 numbers each |
| Network | convolutions | Vision Transformer |
| Runs | 5 weights, 3 seeds | 1 weight, 1 seed |

We did not test which of these matters. So do not read our row as a verdict on SIGReg.

## What went wrong on the way

**A larger batch was worse.** We began with 256 pictures per batch. After five epochs the linear probe gave 37.4%. With 128 pictures, it gave 42.4%. The larger batch makes half as many steps, but that is not the whole reason.

After 975 steps, the small batch was already at 40.3%, and the large one ended there with 37.4%. We did not change the learning rate with the batch, and we do not know the cause.

These are single runs, and we chose by looking at test scores. Only the I-JEPA recipe got such a choice, and it was worth 5 points at that moment. So the table favours I-JEPA over our other runs.

**The address can drown the picture.** The encoder adds a position code to each patch. What share of the variance between patch embeddings comes from the address alone? With PyTorch's default weights in the patch layer, it is 22% before training. With the small weights of the official code, a standard deviation of 0.02, it is 76%.

Our patches have only 48 numbers, and the paper's have 768, so our picture signal is much weaker. A predictor that knows the address then knows most of the answer. We kept the default weights.

**The loss went the wrong way.** With two of three seeds it rose by more than half between epoch 2 and epoch 10, for example from 0.032 to 0.054. The linear probe rose at the same time, from 40.3% to 48.6%.

In the long run the loss fell a little at the end, and the probe still climbed. The target is not fixed. As the slow copy learns, its embeddings hold more, and more is harder to guess. So you cannot choose a model by this loss.

## How far to trust this

- **Small pictures, small network, short training.** CIFAR-10 pictures have 64 patches, and the paper trains at least 300 epochs on 25 times as many photos.
- **Raw pixels are a strong rival here.** At 32 by 32 pixels, colour and rough shape already say a lot, such as the blue around many ships. We did not test large photos.
- **One seed** for every row except the main one.
- **We saw the test scores while we chose the batch size.** A clean study keeps a third set of pictures for such choices.

> [!PAPER] Mo and Tong (2024), C-JEPA · Table 9 · page 19
> [![Table of I-JEPA and C-JEPA with small Vision Transformers on ImageNet after 100 epochs: k-NN, linear probe and fine-tuning](/img/jepa/papers/g4-small-vit.png)](/img/jepa/papers/g4-small-vit.png)
>
> **What it says:** I-JEPA with a ViT-S/16 reaches 24.36% with k-NN and 29.61% with a linear probe on ImageNet, after 100 epochs.
>
> **What it means:** small models are hard for this method, also for other people with more machines. The same table gives 76.87% after fine-tuning with all labels. The exam decides what you see. These numbers are from authors who propose a rival method.

## Run it yourself

You need PyTorch, NumPy, PyArrow and Pillow. The first line puts CIFAR-10 into the Hugging Face cache.

```bash
hf download uoft-cs/cifar10 --repo-type dataset
python g4_train.py --arm pixels --epochs 0            # the free answer
python g4_train.py --arm collapse --epochs 4          # watch it die
python g4_train.py --arm ijepa --epochs 10 --checks 5 # the real recipe
```

Each run prints one line per check. Look at the spread first. If it falls below a tenth of its first value and stays there, stop the run.

Good next experiments: change `--ema`, use `--masks random`, or train for 100 epochs. Change one thing at a time, and use three seeds before you believe a small difference.

## Summary

- An I-JEPA needs four pieces: masks, two small networks with a slow copy, one smooth L1 loss, and probes.
- Without stop-gradient, slow copy and normalised targets, the spread fell about 270 times within four epochs, and the loss looked perfect.
- The linear probe still gave 40.0% on the dead model, because it rescales the embeddings. Noise of 0.01 brought it down to 16.6%.
- With the real recipe, ten epochs gave 48.7% with a linear probe (three seeds), against 41.1% for raw pixels and 67.5% with labels. Twenty epochs gave 54.7% (one seed), and beat the pixels with k-NN too.
- A cloud that is wide is alive, but not always useful. Our SIGReg run got stuck with a healthy spread and scored 31.6%. Our other test, with two crops and a projector, went well.
- The loss of a healthy run can rise while the model improves. Never choose a model by it.

Next: [V-JEPA](jepa-v-jepa.md) does the same with video, where a hole goes through time.

## References

- Assran et al. (2023). [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243). Appendix A.1, and the [released code](https://github.com/facebookresearch/ijepa).
- Mo and Tong (2024). [Connecting Joint-Embedding Predictive Architecture with Contrastive Self-supervised Learning](https://arxiv.org/abs/2410.19560). Table 9.
- Balestriero and LeCun (2025). [LeJEPA](https://arxiv.org/abs/2511.08544). The SIGReg term, and the weight of 0.05 that we start from.
- Krizhevsky (2009). [CIFAR-10 and CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html).

