---
title: "How Many GPUs Do You Need, and What Does a Token Cost?"
description: "Five steps on paper, from a traffic guess to a number of H100s for an 8B model, and then the price of a token with equations and examples."
date: 2026-10-11
tags: [inference, serving, production, llm]
series: "LLM Inference from the Ground Up"
series_part: 23
motif: graph
accent: "#e8846b"
---

Your manager expects 100 requests per second at the busiest hour and asks two questions. How many GPUs do we need? And what will a request cost? This page answers both on paper.

You need one idea from [the page on capacity](inference-capacity-of-one-server.md). One GPU is worth the highest traffic at which almost every request keeps the **SLO**, the promise about latency. In that promise, **TTFT** is the time to the first token and **TPOT** the average gap between tokens. **Prefill** reads the prompt, **decode** writes the answer, and the **KV cache** holds the notes of every running request.

No NVIDIA GPU was available, so these are published numbers, arithmetic and simulation. They describe the best case.

## Capacity planning on paper

The example is Llama 3.1 8B on NVIDIA H100 SXM GPUs with 80 GB. Assume that you have not measured your own model, settings and traffic yet. Published numbers and five steps give a first answer.

The inputs are the model's configuration, the H100 datasheet (989 TFLOP/s of BF16, 3.35 TB/s) and some **assumptions**. The traffic is one of them: 100 requests per second at the busiest hour. Prompts have 1,000 tokens and answers 250, on average.

<figure class="fig sketch"><svg viewBox="0 0 600 500" role="img" aria-label="Capacity planning in five steps: 408,000 tokens fit on one GPU, 800 requests are in flight, the arithmetic needs 1.44 GPUs, one GPU serves 30 requests per second in time, so 100 requests per second need 6 GPUs."><text class="sk-t sk-b" x="300" y="30" font-size="23" text-anchor="middle">100 requests per second. How many GPUs?</text><path class="sk-l0" d="M37.8 114.6 C42 123.4, 40.2 130.3, 38.3 150.6 M39.4 115.8 C39.2 128.2, 40.9 140.8, 39.9 151.2"/><circle class="sk-f1" cx="40" cy="90" r="23"/><path class="sk-l1" d="M50.7 69.2 C54.8 71.2, 58 77, 59.8 81.4 C61.6 85.9, 62.8 91.3, 61.6 95.9 C60.3 100.6, 56.5 106.5, 52.3 109.5 C48.2 112.4, 41.2 114.5, 36.4 113.9 C31.6 113.2, 26.4 109.4, 23.6 105.7 C20.7 102, 19.7 96.5, 19.3 91.6 C19 86.7, 19.1 80.3, 21.6 76.3 C24.1 72.4, 28.9 68.6, 34.3 68.1 C39.7 67.5, 50 71.2, 53.9 72.8 C57.7 74.5, 57.6 77.7, 57.6 78 M45.8 68.1 C50.1 69.3, 54.5 74.3, 57.4 78.5 C60.2 82.7, 63.8 88.7, 63.1 93.3 C62.4 97.9, 56.8 102.8, 53.2 106.1 C49.5 109.4, 45.6 113, 41.3 113.1 C36.9 113.3, 30.6 110.3, 27.1 107.1 C23.6 103.8, 21.3 98.6, 20.3 93.7 C19.2 88.8, 19 81.8, 21 77.6 C23 73.5, 27.9 70.3, 32.1 68.7 C36.4 67.2, 44.5 68.6, 46.7 68.2 C48.9 67.9, 45.8 66.3, 45.5 66.6"/><text class="sk-t sk-b" x="40" y="97.48" font-size="22" text-anchor="middle">1</text><text class="sk-t sk-b" x="78" y="86" font-size="21" text-anchor="start">What fits on one GPU?</text><text class="sk-t sk-cq" x="78" y="112" font-size="19.5" text-anchor="start">weights first, then KV cache</text><path class="sk-f1" d="M424 52L574 52Q586 52 586 64L586 116Q586 128 574 128L424 128Q412 128 412 116L412 64Q412 52 424 52Z"/><path class="sk-l1" d="M423.7 52.7 C455.2 50.7, 482.9 52.8, 574.9 51.5 M424.2 52.4 C482.8 51.5, 542.5 52.4, 574.9 52.9 M574 52 C582.1 54, 586.3 58.1, 587.3 63.7 M573 52.1 C582.2 49.9, 588.1 57.7, 587.6 64.7 M586.6 62.7 C587.1 82.4, 584.7 103.2, 586.8 118 M585 64.5 C586.1 83.7, 585.5 103.8, 585.9 114.9 M586 116 C584.3 124.8, 580.2 127.8, 572.9 129.6 M587 116.8 C584.6 125.9, 583.9 127.2, 576.1 129.3 M575.5 129.3 C541.6 128.6, 510.2 129.5, 426.2 125.8 M574 129 C528.2 127.1, 481.3 128, 423.1 128.1 M424 128 C414.3 126, 414 124.6, 412.4 118 M423.4 126.4 C417.4 128.5, 412.8 124.7, 412.1 117.5 M413.9 115.7 C409.7 101.7, 411.7 90.6, 413.2 61.9 M412.9 116.2 C412.5 95.7, 412.8 75.5, 411.5 64.1 M412 64 C413.5 54.4, 414.2 51.8, 424.4 53.8 M413.7 64.2 C413.2 58, 418.5 53.1, 422.4 54.2 M424 52 C424 52, 424 52, 424 52 M424 52 C424 52, 424 52, 424 52"/><text class="sk-t sk-b" x="499" y="82.8" font-size="24" text-anchor="middle">408,000</text><text class="sk-t sk-cq" x="499" y="113.5" font-size="19.5" text-anchor="middle">tokens</text><path class="sk-l0" d="M38.4 203.6 C39 213, 40.8 219.2, 37.9 242.1 M40.6 203.6 C39.7 210.7, 40.2 218.8, 39.1 240.6"/><circle class="sk-f1" cx="40" cy="178" r="23"/><path class="sk-l1" d="M32.9 156.2 C36.7 154, 42.2 153.8, 46.3 155.2 C50.5 156.7, 55 160.2, 57.7 164.7 C60.4 169.2, 62.7 176.9, 62.3 182.3 C62 187.7, 59 193.4, 55.6 196.8 C52.1 200.3, 46.5 203.2, 41.8 203.1 C37.1 203.1, 31.2 199.8, 27.4 196.6 C23.6 193.4, 20 188.9, 19 184 C18.1 179.1, 18.6 172.2, 21.8 167.3 C25 162.3, 34.6 156.4, 38.3 154.4 C42 152.5, 44 155.1, 43.9 155.6 M34.9 153.5 C39.2 151.9, 44.9 152.8, 49.3 155.6 C53.7 158.4, 59.5 165.1, 61.4 170.2 C63.2 175.3, 62 181.6, 60.4 186.3 C58.9 191, 55.8 195.6, 52 198.4 C48.2 201.3, 42.3 204.1, 37.8 203.3 C33.3 202.4, 28.1 197.7, 25.1 193.5 C22 189.3, 19.7 182.8, 19.6 177.9 C19.6 173, 22 168, 24.6 164.1 C27.3 160.2, 33.9 156, 35.7 154.5 C37.6 153.1, 35.6 155.2, 35.5 155.4"/><text class="sk-t sk-b" x="40" y="185.48" font-size="22" text-anchor="middle">2</text><text class="sk-t sk-b" x="78" y="174" font-size="21" text-anchor="start">How much is in flight?</text><text class="sk-t sk-cq" x="78" y="200" font-size="19.5" text-anchor="start">Little's law: 100 × 8 s</text><path class="sk-f1" d="M424 140L574 140Q586 140 586 152L586 204Q586 216 574 216L424 216Q412 216 412 204L412 152Q412 140 424 140Z"/><path class="sk-l1" d="M424.3 141.7 C452 141.1, 483.2 142.5, 574.5 138.6 M423.1 140.2 C462.7 140.5, 500.9 139.6, 574 140 M574 140 C581.4 140.5, 587.1 143.1, 584 150.8 M574.8 139.4 C581.5 138, 588 143.8, 583.9 150.3 M587.5 152.4 C584.1 170.3, 583.9 191.1, 586.3 205.9 M585.8 153 C586.4 164.1, 586.4 176.2, 586.2 204.4 M586 204 C585.9 212.4, 583.2 218, 573.3 214.4 M586.6 202.9 C586.6 213.7, 580.3 217.4, 572.5 215.3 M575.2 215.5 C533 217, 491.2 215.3, 426.2 215.3 M574.3 216.9 C541 215.9, 508.6 216.2, 424.6 216.4 M424 216 C415.9 216.9, 413.9 212.1, 413.2 204.4 M422.5 214.6 C413.6 214.1, 410.6 212.1, 411.2 203.5 M410.9 202.8 C413.3 184.3, 410.1 166.5, 409.9 151.4 M412.9 203.9 C410.9 188.4, 412.1 170.4, 412.4 152.5 M412 152 C410.4 144.1, 417.3 141.9, 425.3 138.7 M410.6 150 C412.8 142.4, 418.5 138.9, 422.7 140.4 M424 140 C424 140, 424 140, 424 140 M424 140 C424 140, 424 140, 424 140"/><text class="sk-t sk-b" x="499" y="170.8" font-size="24" text-anchor="middle">800</text><text class="sk-t sk-cq" x="499" y="201.5" font-size="19.5" text-anchor="middle">requests</text><path class="sk-l0" d="M39.1 292.6 C39.5 298.2, 40.4 308.1, 41.9 329.2 M39.5 291.4 C39.2 302.6, 38.6 311.1, 40.5 327.8"/><circle class="sk-f2" cx="40" cy="266" r="23"/><path class="sk-l2" d="M36 245 C40.1 244.2, 46.8 244.6, 50.9 246.9 C55 249.2, 59.3 254.4, 60.7 258.9 C62 263.5, 60.7 270, 59.1 274.2 C57.5 278.5, 54.8 282.4, 51 284.7 C47.1 287, 40.5 288.6, 35.9 288 C31.3 287.3, 26.3 284.5, 23.3 280.6 C20.3 276.7, 17.6 269.5, 17.8 264.6 C18 259.7, 21.1 254.7, 24.4 251.3 C27.7 248, 35.1 246, 37.6 244.7 C40.1 243.5, 39.4 243.7, 39.4 243.8 M47.6 246.8 C51.3 248.1, 55.6 251.3, 58 255.6 C60.4 260, 62.4 268.1, 61.8 272.6 C61.2 277.1, 57.9 280.2, 54.2 282.8 C50.6 285.3, 45 288, 40 288.1 C34.9 288.2, 27.2 286.4, 23.8 283.3 C20.5 280.2, 20.3 274.1, 19.8 269.3 C19.4 264.4, 18.8 258.5, 21 254.2 C23.2 249.9, 28.6 244.9, 33.1 243.4 C37.7 242, 45.7 245, 48.3 245.3 C50.9 245.6, 48.8 244.8, 48.7 245.4"/><text class="sk-t sk-b" x="40" y="273.48" font-size="22" text-anchor="middle">3</text><text class="sk-t sk-b" x="78" y="262" font-size="21" text-anchor="start">How much arithmetic?</text><text class="sk-t sk-cq" x="78" y="288" font-size="19.5" text-anchor="start">to read all the prompts</text><path class="sk-f2" d="M424 228L574 228Q586 228 586 240L586 292Q586 304 574 304L424 304Q412 304 412 292L412 240Q412 228 424 228Z"/><path class="sk-l2" d="M424.9 226.3 C453.1 231.5, 483.6 227.8, 574.1 230.1 M424.3 228 C472.7 227.3, 519.3 226.7, 573.2 227.2 M574 228 C580.7 227, 587.9 232.5, 585.2 238 M572.3 226.7 C580.7 226.1, 587.8 229.8, 585.2 241.1 M584 242.2 C586.9 258.2, 584.4 274.6, 585.8 293.8 M586.6 239.3 C586.8 254.8, 587.3 269.4, 586.5 291.7 M586 292 C587.5 299.9, 581.9 303.7, 573.7 303.7 M586.2 293.4 C583.6 301.5, 581.7 302.6, 574.1 306.2 M575 306.1 C520 301, 467.7 301.1, 426.1 304.8 M574.7 304.9 C526.1 304.6, 478.1 304.5, 423.9 304.8 M424 304 C417.5 303.5, 413.8 299.6, 414.1 290.9 M426 302.9 C414.9 304.8, 413.4 299.5, 410.4 294.5 M412.3 290 C412.5 281.6, 412.8 267.6, 411.1 240.9 M412.8 291.5 C412.9 278.9, 412.7 265.3, 411.1 240.9 M412 240 C411.6 233.7, 415.9 227.7, 426.1 228 M411.8 240.3 C412.4 232, 418.5 229.8, 423 226.7 M424 228 C424 228, 424 228, 424 228 M424 228 C424 228, 424 228, 424 228"/><text class="sk-t sk-b" x="499" y="258.8" font-size="24" text-anchor="middle">1.44</text><text class="sk-t sk-cq" x="499" y="289.5" font-size="19.5" text-anchor="middle">GPUs, or more</text><path class="sk-l0" d="M39.7 381.6 C40.8 387.9, 41 392.6, 41.4 416.3 M40.7 379.2 C39.7 392.3, 40.1 405.6, 39.7 414.9"/><circle class="sk-f4" cx="40" cy="354" r="23"/><path class="sk-l4" d="M41.5 330.5 C45.9 330.6, 51.4 333.7, 54.8 337.4 C58.3 341.1, 62 347.4, 62.4 352.6 C62.7 357.8, 59.6 364.7, 56.8 368.5 C54.1 372.4, 50.2 374.7, 45.8 375.6 C41.3 376.5, 34.5 376, 30.3 373.9 C26 371.9, 22 367.8, 20.3 363.4 C18.6 359, 18.7 352.4, 20 347.6 C21.3 342.9, 24.3 337.7, 28 334.9 C31.8 332, 40 330.9, 42.7 330.5 C45.4 330.2, 44.3 332.2, 44.3 332.7 M36.8 331.2 C40.7 330.4, 46.6 333.2, 50.7 335.8 C54.8 338.4, 59.7 342.1, 61.1 346.8 C62.5 351.5, 60.7 359.5, 59 364.2 C57.3 368.8, 55.1 372.5, 50.9 374.6 C46.8 376.7, 38.6 377.8, 34.1 376.9 C29.5 375.9, 26.3 372.8, 23.7 368.9 C21.1 365, 18.4 358.8, 18.6 353.5 C18.9 348.3, 21.9 341.3, 25 337.5 C28.2 333.7, 35.1 331.3, 37.4 330.6 C39.7 329.9, 38.7 332.7, 38.8 333.2"/><text class="sk-t sk-b" x="40" y="361.48" font-size="22" text-anchor="middle">4</text><text class="sk-t sk-b" x="78" y="350" font-size="21" text-anchor="start">How much fits in the SLO?</text><text class="sk-t sk-cq" x="78" y="376" font-size="19.5" text-anchor="start">the simulator, one GPU</text><path class="sk-f4" d="M424 316L574 316Q586 316 586 328L586 380Q586 392 574 392L424 392Q412 392 412 380L412 328Q412 316 424 316Z"/><path class="sk-l4" d="M425.6 315.3 C454.3 313.5, 483.9 313.5, 573.7 317.2 M423.3 315.7 C482.7 314.1, 539.9 313.8, 574.6 316.6 M574 316 C580 317.8, 584.4 322, 586.3 329.5 M574.2 314.1 C579.9 314.3, 587.7 320.9, 586.6 326.8 M584.9 327.5 C585.3 346.2, 585 362.5, 585.3 381.8 M585.2 327.8 C585.8 345.6, 584.7 364.9, 586.8 379 M586 380 C584.7 387.4, 580.5 393.9, 574 392.9 M585.8 379.5 C585.7 389.3, 583.2 392.9, 575.6 392.2 M574.7 392.3 C541.4 393.4, 508.6 395.3, 426.1 389.9 M575 392.9 C541.2 393.3, 507.6 392.8, 423.2 391 M424 392 C414.7 390.1, 413.7 387, 410.5 381.7 M425 391.1 C416.2 390.5, 411.2 386.9, 409.6 380.5 M413.7 381.5 C410.3 364.1, 409.8 347.9, 412.2 326 M412.7 379.2 C411.3 361.3, 411.9 339.4, 412 327.1 M412 328 C412.9 319, 414.6 317.8, 422.6 317.4 M413.1 326.2 C411.9 321.5, 418.4 315.6, 423.3 317.9 M424 316 C424 316, 424 316, 424 316 M424 316 C424 316, 424 316, 424 316"/><text class="sk-t sk-b" x="499" y="346.8" font-size="24" text-anchor="middle">30</text><text class="sk-t sk-cq" x="499" y="377.5" font-size="19.5" text-anchor="middle">per second</text><circle class="sk-f3" cx="40" cy="442" r="23"/><path class="sk-l3" d="M31 420.7 C34.8 418.4, 41.3 417.9, 45.6 419 C49.8 420.2, 53.7 423.8, 56.4 427.8 C59.1 431.8, 62.2 437.9, 61.9 443 C61.6 448.1, 58.1 454.8, 54.7 458.4 C51.4 462, 46.2 464.1, 41.9 464.7 C37.6 465.4, 32.5 465.1, 28.7 462.5 C25 459.9, 21.1 453.9, 19.5 449 C17.9 444.1, 16.7 438.1, 19.2 433.1 C21.7 428.1, 31.3 421.3, 34.5 419 C37.6 416.6, 38.2 418.4, 38.1 419 M30.8 422.1 C34.7 420.1, 40.4 419.9, 45.1 420.9 C49.8 421.9, 56 424.1, 58.8 428.1 C61.6 432.1, 62.4 439.7, 61.7 444.9 C61.1 450.2, 58.2 456, 54.9 459.6 C51.6 463.3, 46.2 466.6, 41.8 466.8 C37.5 467, 32.6 464.2, 28.8 461.1 C25 457.9, 20.3 452.5, 18.9 447.6 C17.6 442.8, 18.9 436.7, 20.6 432.1 C22.3 427.5, 27.4 421.6, 29.2 420 C31 418.3, 31 421.4, 31.3 422"/><text class="sk-t sk-b" x="40" y="449.48" font-size="22" text-anchor="middle">5</text><text class="sk-t sk-b" x="78" y="438" font-size="21" text-anchor="start">How many GPUs?</text><text class="sk-t sk-cq" x="78" y="464" font-size="19.5" text-anchor="start">100 ÷ (0.7 × 30), + 1 spare</text><path class="sk-f3" d="M424 404L574 404Q586 404 586 416L586 468Q586 480 574 480L424 480Q412 480 412 468L412 416Q412 404 424 404Z"/><path class="sk-l3 sk-hatch" d="M414.9 407.1 C414.9 407.1, 414.9 407.1, 414.9 407.1 M414.9 407.1 C414.9 407.1, 414.9 407.1, 414.9 407.1 M416.1 421.8 C418.2 417.5, 421.1 414.8, 427.5 406.2 M414.8 419.6 C419.4 415.6, 422.9 413.3, 427.3 407.7 M416.7 435.9 C423.1 428.5, 429.2 417.1, 438.2 406.7 M414.6 435.5 C422.9 425.3, 433 415.1, 439.1 407 M414.9 447.9 C425.3 436.1, 433.3 425.8, 451.1 407.9 M413.9 447.6 C421.1 441, 430.5 431.9, 450.3 407.1 M417.2 463.3 C432 443, 451.3 421.8, 463.8 407.6 M416.3 460.9 C426.7 449.2, 439.6 434.1, 463.1 408.3 M414.6 474.5 C437.3 447.3, 464.9 420.5, 473.4 407 M415.5 474.8 C433 455.9, 450.5 435.4, 474 407.4 M419 481 C443.3 457.4, 468.3 429, 487.5 407.7 M420.1 481.4 C441.1 458.5, 461.5 435.7, 486.8 407.2 M431.5 483.6 C449 465.5, 462.5 445.5, 498.2 408.1 M432.1 482.4 C451.6 463.3, 467.2 443.1, 498.7 407.8 M447.1 483.8 C464.5 459.4, 486.1 434, 509.5 405.5 M444.6 482.6 C463.5 462.4, 482.6 442.3, 509.8 406.2 M459 482.3 C474 461.2, 489.3 444.2, 522 407.9 M458 482.4 C483.1 453, 509.8 422.8, 522.1 406.4 M467.6 483.8 C483.8 465.2, 496.8 449.2, 533.8 406.5 M469.3 481.3 C485.5 462.1, 502.7 442.5, 533.3 407.5 M482.3 482.7 C498.1 466.2, 512.3 443.5, 545.3 405.8 M481.4 481.7 C503.7 456.5, 528.1 428.6, 545.5 406.1 M494.6 484.3 C510.4 466.2, 525 446.2, 556.9 408.6 M493.2 482.5 C516.1 456.1, 537 431.3, 557.5 406.2 M503 481.6 C530.3 456.2, 553.9 427.4, 569.5 406.4 M504.3 482.4 C524.8 456.6, 546.8 431.4, 569.1 406.6 M517.1 480.5 C542 454.9, 569.3 425.9, 581.2 405.4 M516.2 482.2 C540 454.3, 564.8 427.3, 581.8 406.1 M528.5 481.3 C548.1 461.5, 564.1 440.7, 588.3 412.2 M528.4 481.9 C546.9 460.7, 567.8 437.4, 589.8 413.6 M538.9 481.4 C556.1 468.2, 568.9 451.5, 587.8 426 M540 482.3 C557.9 460.5, 575.8 441.1, 588.8 427 M552.5 482.4 C560.5 471.7, 568.4 464.8, 587.5 441.1 M552.2 481.6 C562.9 469.7, 573 458.7, 589.7 438.7 M563.1 481.4 C568.8 475.9, 573.2 470.4, 588.5 453.5 M563.4 482.5 C571.8 472.9, 579.8 464.2, 589.3 453.4 M574.2 481.9 C579.6 479.3, 582.6 474.7, 587.5 465.6 M575.4 482.4 C580 477.5, 585 471.7, 589.7 466.1"/><path class="sk-l3" d="M421.8 404.3 C455.4 404, 484.3 403.1, 573.3 404.3 M424.4 403.5 C460.4 404.8, 498.3 404.9, 573.8 403.8 M574 404 C583.7 404.3, 585.2 407, 587.5 416.7 M576 405.8 C584.2 402.4, 587.5 407, 588 417.5 M585.9 417.3 C586.7 434.1, 584.1 450.5, 584.9 469.7 M586 416.4 C586.1 425.9, 585.6 437.3, 584.9 468.4 M586 468 C586.3 475, 583.6 479.6, 574.4 482.2 M585.4 469.9 C587.7 477.1, 579.6 478.1, 572.1 478.1 M574.5 478.5 C528.4 481.8, 485.2 481.1, 426.1 479.4 M573.2 480.8 C524.1 478.1, 477.1 477.1, 424.7 479.4 M424 480 C416.4 481.1, 413.6 474.5, 411.4 468.2 M424.1 479.3 C417.5 481.2, 414 474.3, 413.8 466.5 M410.7 468.7 C413.9 446.6, 412.6 428.2, 413.3 415.5 M412.7 466.9 C411 451.8, 412.5 436.6, 412.9 415.5 M412 416 C414.1 408.7, 417.6 403.5, 423.5 402.3 M410 416.4 C411.5 405.9, 418.4 401.5, 423.6 404.1 M424 404 C424 404, 424 404, 424 404 M424 404 C424 404, 424 404, 424 404"/><text class="sk-t sk-b" x="499" y="434.8" font-size="24" text-anchor="middle">6</text><text class="sk-t sk-cq" x="499" y="465.5" font-size="19.5" text-anchor="middle">GPUs</text></svg><figcaption>In short: five questions lead from a traffic guess to a number of GPUs. Llama 3.1 8B in BF16 on H100s, with assumed traffic and a simulated best case for one GPU.</figcaption></figure>

### Step 1: what fits in memory

The GPU holds the weights, some working memory, and the KV cache. The KV cache gets what the first two leave ([how many conversations fit](inference-kv-cache-capacity.md#how-many-conversations-fit)):

$$
M_{\text{KV}} = u \cdot M_{\text{GPU}} - P \cdot b_w - M_{\text{reserve}}, \qquad N_{\text{tokens}} = \frac{M_{\text{KV}}}{k}
$$

- $$M_{\text{GPU}}$$ is the memory of the GPU, 80 GB, and $$u$$ is the share the engine may use, here 0.92.
- $$P$$ is the number of weights, 8.03 billion, and $$b_w$$ the bytes for each, 2 in the 16-bit format **BF16**.
- $$M_{\text{reserve}}$$ is for activations, CUDA graphs and the runtime. I **assume** 4 GB.
- $$k$$ is the KV cache of one token. It is 2 (key and value) × 32 layers × 8 heads × 128 numbers × 2 bytes = 131,072 bytes, or 128 KiB. See [what exactly is stored](llm-inference-2-kv-cache.md#what-exactly-is-stored).

$$
M_{\text{KV}} = 73.6 - 16.06 - 4 = 53.54\ \text{GB}, \qquad N_{\text{tokens}} = \frac{53.54 \times 10^9}{131{,}072} \approx 408{,}000
$$

<figure class="fig"><svg viewBox="0 0 760 244" role="img" aria-label="H100 80 GB budget for Llama 3.1 8B: BF16 leaves 53.5 GB for KV (408,477 tokens); FP8 weights and KV leave 61.6 GB (939,483 tokens)."><defs><marker id="ah6" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-note" x="30.0" y="32.0" text-anchor="start">BF16 weights + BF16 KV</text><g class="mark"><title>weights 16.1 GB</title><rect class="s2" x="30.0" y="40.0" width="120.4" height="30.0" rx="3"/></g><text class="t-tick" x="90.2" y="60.0" text-anchor="middle">weights 16.1 GB</text><g class="mark"><title>reserve 4.0 GB</title><rect class="s3" x="150.4" y="40.0" width="30.0" height="30.0" rx="3"/></g><g class="mark"><title>KV cache 53.5 GB</title><rect class="s1" x="180.4" y="40.0" width="401.5" height="30.0" rx="3"/></g><text class="t-tick" x="381.2" y="60.0" text-anchor="middle">KV cache 53.5 GB</text><g class="mark"><title> 6.4 GB</title><rect class="waste" x="582.0" y="40.0" width="48.0" height="30.0" rx="3"/></g><text class="t-tick" x="30.0" y="90.0" text-anchor="start">KV space holds 408,477 tokens (128 KiB each)</text><text class="t-note" x="30.0" y="124.0" text-anchor="start">FP8 weights + FP8 KV</text><g class="mark"><title>weights 8.0 GB</title><rect class="s2" x="30.0" y="132.0" width="60.2" height="30.0" rx="3"/></g><g class="mark"><title>reserve 4.0 GB</title><rect class="s3" x="90.2" y="132.0" width="30.0" height="30.0" rx="3"/></g><g class="mark"><title>KV cache 61.6 GB</title><rect class="s1" x="120.2" y="132.0" width="461.8" height="30.0" rx="3"/></g><text class="t-tick" x="351.1" y="152.0" text-anchor="middle">KV cache 61.6 GB</text><g class="mark"><title> 6.4 GB</title><rect class="waste" x="582.0" y="132.0" width="48.0" height="30.0" rx="3"/></g><text class="t-tick" x="30.0" y="182.0" text-anchor="start">KV space holds 939,483 tokens (64 KiB each)</text><text class="t-tick" x="576.0" y="200.0" text-anchor="end">92% of 80 GB</text><line class="drop" x1="582.0" y1="30.0" x2="582.0" y2="206.0"/><rect class="s2" x="30.0" y="219.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="48.0" y="230.0" text-anchor="start">weights</text><rect class="s3" x="121.0" y="219.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="139.0" y="230.0" text-anchor="start">reserve 4 GB (assumed)</text><rect class="s1" x="317.0" y="219.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="335.0" y="230.0" text-anchor="start">KV cache</text><rect class="waste" x="415.0" y="219.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="433.0" y="230.0" text-anchor="start">left unused</text></svg><figcaption>Where 80 GB goes for Llama 3.1 8B (arithmetic from published specs; the 4 GB reserve is an assumption). Storing weights and KV cache in FP8 more than doubles the tokens that fit.</figcaption></figure>

A request in progress holds 1,125 tokens on average: its 1,000-token prompt plus half of its answer. So about 360 requests fit at once.

> [!NOTE] Where 0.92 comes from
> It was vLLM's default for `--gpu-memory-utilization` up to version 0.33. Since 0.34 the default is 1.0 where vLLM can measure the free memory after its warm-up. It stays at 0.92 where vLLM must estimate. For a paper plan 0.92 is a careful choice.

### Step 2: how much is in flight

Assume 0.5 s to the first token and 30 ms for each of the 249 tokens after it. A request then takes $$W = 0.5 + 249 \times 0.03 \approx 8$$ s, and [Little's law](llm-inference-6-serving-in-production.md#littles-law-how-many-are-inside) (requests inside = arrival rate × time inside) gives

$$
L = \lambda W = 100 \times 8 = 800\ \text{requests}, \qquad 800 \times 1{,}125 \times 131{,}072\ \text{bytes} = 118\ \text{GB of KV cache}.
$$

One GPU has room for 53.5 GB. If each request holds its cache for those 8 seconds, **memory alone says at least 3 GPUs**: $$\lceil 118 / 53.5 \rceil = 3$$.

This assumes that nobody waits in a queue, and it counts the whole prompt from the first moment, a little too much.

It also treats every request as average. Real lengths vary, and long answers stay longer, so at any moment you find more of them. While they are written, the average answer in progress has

$$
E[\text{tokens written so far}] \approx \frac{E[N^2]}{2\,E[N]}
$$

$$N$$ is the length of an answer and $$E$$ means the average. Take answers of 100 and 400 tokens, equally common. The long one takes four times as long, so 80% of the answers you find are long ones. On average they are half done: 0.2 × 50 + 0.8 × 200 = 170 tokens. The simple rule, half of the mean of 250, gives only 125. The simulation in Step 4 includes this effect.

### Step 3: how much arithmetic, and how much reading

[The roofline](inference-roofline.md#the-roofline-both-limits-in-one-picture) gives the least possible time for each phase: the work divided by the peak rate of the chip.

**Prefill** is limited by arithmetic. Each prompt token needs one multiplication and one addition per weight in the layers, plus the attention to the tokens before it:

$$
t_{\text{prompt token}} \ge \frac{2 P_{\ell} + 2\, n_{\ell}\, d\, n}{F} = \frac{(13.96 + 0.26) \times 10^9}{989 \times 10^{12}} = 14.4\ \mu\text{s}
$$

- $$P_{\ell}$$ is the number of weights in the layers, 6.98 billion. The input table (0.53 billion) is only looked up. The output layer (also 0.53 billion) is needed once, for the last token of the prompt.
- $$n_{\ell} = 32$$ is the number of layers, $$d = 4{,}096$$ the width and $$n = 1{,}000$$ the length of the prompt. A token looks at $$n/2$$ earlier tokens on average. Each look costs $$4d$$ operations in every layer.
- $$F$$ is the peak arithmetic rate, 989 TFLOP/s.

The traffic brings 100,000 prompt tokens per second, so prefill needs 100,000 × 14.4 µs = 1.44 seconds of GPU time every second. **That is at least 1.44 GPUs** at a speed that no real kernel reaches.

**Decode** is limited by reading. One step reads the weights once, plus the notes of every request in the batch, and makes one token for each. The input table stays behind, because a step [needs only one row of it](inference-inside-one-step.md#why-the-weights-cannot-stay-on-the-chip) for each token. So we store 16.06 GB and read 15.0 GB:

$$
t_{\text{step}}(B) \ge \frac{P' \cdot b_w + B \cdot c \cdot k}{\text{BW}}, \qquad t_{\text{token}} = \frac{t_{\text{step}}(B)}{B}
$$

$$P'$$ is the 7.50 billion weights that a step reads, $$B$$ the batch size, $$c$$ the average context in tokens, and BW the memory bandwidth. For $$B = 64$$ and $$c = 1{,}125$$:

$$
t_{\text{step}} = \frac{15.01 \times 10^9 + 64 \times 1{,}125 \times 131{,}072}{3.35 \times 10^{12}} = \frac{24.45 \times 10^9}{3.35 \times 10^{12}} = 7.30\ \text{ms}, \qquad \frac{7.30\ \text{ms}}{64} = 114\ \mu\text{s per token}
$$

<figure class="fig"><svg viewBox="0 0 760 300" role="img" aria-label="Roofline time per generated token for Llama 3.1 8B on an H100 falls from 4,524 microseconds at batch 1 to 53 at batch 512, but never reaches the 14 microseconds a prompt token costs in prefill."><defs><marker id="ah6" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="90.0" y1="240.0" x2="690.0" y2="240.0"/><text class="t-tick" x="82.0" y="244.0" text-anchor="end">10 µs</text><line class="grid" x1="90.0" y1="205.7" x2="690.0" y2="205.7"/><text class="t-tick" x="82.0" y="209.7" text-anchor="end">30 µs</text><line class="grid" x1="90.0" y1="168.0" x2="690.0" y2="168.0"/><text class="t-tick" x="82.0" y="172.0" text-anchor="end">100 µs</text><line class="grid" x1="90.0" y1="133.7" x2="690.0" y2="133.7"/><text class="t-tick" x="82.0" y="137.7" text-anchor="end">300 µs</text><line class="grid" x1="90.0" y1="96.0" x2="690.0" y2="96.0"/><text class="t-tick" x="82.0" y="100.0" text-anchor="end">1,000 µs</text><line class="grid" x1="90.0" y1="61.7" x2="690.0" y2="61.7"/><text class="t-tick" x="82.0" y="65.7" text-anchor="end">3,000 µs</text><text class="t-tick" x="90.0" y="258.0" text-anchor="middle">1</text><text class="t-tick" x="290.0" y="258.0" text-anchor="middle">8</text><text class="t-tick" x="423.3" y="258.0" text-anchor="middle">32</text><text class="t-tick" x="490.0" y="258.0" text-anchor="middle">64</text><text class="t-tick" x="556.7" y="258.0" text-anchor="middle">128</text><text class="t-tick" x="623.3" y="258.0" text-anchor="middle">256</text><text class="t-tick" x="690.0" y="258.0" text-anchor="middle">512</text><line class="axis" x1="90.0" y1="240.0" x2="690.0" y2="240.0"/><text class="t-tick" x="390.0" y="280.0" text-anchor="middle">sequences decoded together (batch)</text><text class="t-tick" x="82.0" y="28.0" text-anchor="start">time per generated token (roofline, H100)</text><polyline class="l1" points="90.0,48.8 290.0,111.8 423.3,148.9 490.0,163.9 556.7,175.4 623.3,183.2 690.0,188.0"/><g class="mark"><title>batch 1: 4524 us per token, step 4.5 ms</title><circle class="s1" cx="90.0" cy="48.8" r="4"/></g><g class="mark"><title>batch 8: 604 us per token, step 4.8 ms</title><circle class="s1" cx="290.0" cy="111.8" r="4"/></g><g class="mark"><title>batch 32: 184 us per token, step 5.9 ms</title><circle class="s1" cx="423.3" cy="148.9" r="4"/></g><g class="mark"><title>batch 64: 114 us per token, step 7.3 ms</title><circle class="s1" cx="490.0" cy="163.9" r="4"/></g><g class="mark"><title>batch 128: 79 us per token, step 10.1 ms</title><circle class="s1" cx="556.7" cy="175.4" r="4"/></g><g class="mark"><title>batch 256: 62 us per token, step 15.7 ms</title><circle class="s1" cx="623.3" cy="183.2" r="4"/></g><g class="mark"><title>batch 512: 53 us per token, step 27.0 ms</title><circle class="s1" cx="690.0" cy="188.0" r="4"/></g><line class="l2" x1="90.0" y1="228.6" x2="690.0" y2="228.6"/><text class="t-tick" x="690.0" y="220.6" text-anchor="end">prefill: 14.4 µs per prompt token (limited by arithmetic)</text><text class="t-val" x="104.0" y="47.8" text-anchor="start">4,524 µs</text><text class="t-val" x="498.0" y="155.9" text-anchor="start">114 µs</text><text class="t-val" x="698.0" y="180.0" text-anchor="start">53 µs</text></svg><figcaption>Roofline cost of one generated token for Llama 3.1 8B on an H100 (arithmetic). A bigger batch shares the weight read, but every request still reads its own notes. So the cost flattens out far above the 14 microseconds of a prompt token. (Our memory holds about 360 such requests, so the last point is out of reach.)</figcaption></figure>

Keep two times apart. Each of the 64 users waits 7.30 ms for the next token, instead of 4.52 ms alone. But the GPU made 64 tokens in that time, so it **spent** only 114 µs on each. Batching makes one user a little slower and every token much cheaper.

In GPU time, a generated token goes from 4,524 µs alone to 114 µs at batch 64. It can never make it as cheap as a prompt token, because each request's own notes must be read in every step.

The same limit can be written as [work per byte](inference-roofline.md#up-the-slope-of-the-roofline). One request adds $$F_1$$ = 15.6 GFLOP of work and $$K$$ = 0.147 GB of notes to a step. However big the batch, a step gets at most $$F_1 / K$$ = 15.6 ÷ 0.147 ≈ 106 FLOPs for each byte. An H100 needs 295 to keep its cores busy, so decode always waits for memory here.

Turn the same formula around and it gives the largest batch that could keep a promise, if nothing else took time. With TPOT ≤ 50 ms, the step may read 0.05 × 3.35 × 10¹² = 167.5 GB:

$$
B_{\max} = \frac{\text{TPOT} \cdot \text{BW} - P' \cdot b_w}{c \cdot k} = \frac{167.5 - 15.0}{0.1475} \approx 1{,}034\ \text{requests}
$$

Step 1 found room for only about 360. On this GPU, with this model and these lengths, **memory fills long before the streams get too slow**, at peak bandwidth and with decode alone. Real streams slow down sooner. [My small engine on the M5 Pro](inference-capacity-of-one-server.md#a-batching-engine-fills-its-seats-first) was different: its streams were too slow long before its 256 seats were full. That is why you calculate both.

### Step 4: how much fits inside the SLO

Steps 1 to 3 give bounds. To find what is possible with random arrivals, I gave [my simulated engine](inference-capacity-of-one-server.md#a-batching-engine-fills-its-seats-first) the H100's limits. Each step now takes the larger of its arithmetic time and its reading time. The settings are the defaults of vLLM 0.36.0's API server on an H100: 8,192 tokens per step and up to 1,024 requests. The SLO is TTFT ≤ 500 ms and TPOT ≤ 50 ms, for **99%** of requests.

The lengths are random now, as in real traffic. A separate sample of 20,000 requests averages 1,106 prompt and 274 answer tokens, about 10% more than the plan.

<figure class="fig"><svg viewBox="0 0 760 330" role="img" aria-label="Simulated share of requests inside the SLO against offered load on one H100 at the roofline: BF16 holds 99% up to 30 requests per second, FP8 up to 80."><defs><marker id="ah6" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="90.0" y1="270.0" x2="690.0" y2="270.0"/><text class="t-tick" x="82.0" y="274.0" text-anchor="end">0%</text><line class="grid" x1="90.0" y1="222.5" x2="690.0" y2="222.5"/><text class="t-tick" x="82.0" y="226.5" text-anchor="end">25%</text><line class="grid" x1="90.0" y1="175.0" x2="690.0" y2="175.0"/><text class="t-tick" x="82.0" y="179.0" text-anchor="end">50%</text><line class="grid" x1="90.0" y1="127.5" x2="690.0" y2="127.5"/><text class="t-tick" x="82.0" y="131.5" text-anchor="end">75%</text><line class="grid" x1="90.0" y1="80.0" x2="690.0" y2="80.0"/><text class="t-tick" x="82.0" y="84.0" text-anchor="end">100%</text><text class="t-tick" x="90.0" y="288.0" text-anchor="middle">10</text><text class="t-tick" x="156.7" y="288.0" text-anchor="middle">20</text><text class="t-tick" x="223.3" y="288.0" text-anchor="middle">30</text><text class="t-tick" x="290.0" y="288.0" text-anchor="middle">40</text><text class="t-tick" x="356.7" y="288.0" text-anchor="middle">50</text><text class="t-tick" x="423.3" y="288.0" text-anchor="middle">60</text><text class="t-tick" x="490.0" y="288.0" text-anchor="middle">70</text><text class="t-tick" x="556.7" y="288.0" text-anchor="middle">80</text><text class="t-tick" x="623.3" y="288.0" text-anchor="middle">90</text><text class="t-tick" x="690.0" y="288.0" text-anchor="middle">100</text><line class="axis" x1="90.0" y1="270.0" x2="690.0" y2="270.0"/><text class="t-tick" x="390.0" y="310.0" text-anchor="middle">requests per second offered to one H100</text><text class="t-tick" x="82.0" y="68.0" text-anchor="start">requests inside the SLO (TTFT &lt;= 500 ms and TPOT &lt;= 50 ms)</text><polyline class="l2" points="90.0,80.0 123.3,80.0 156.7,80.0 190.0,80.0 223.3,80.0 256.7,165.8 290.0,211.5"/><g class="mark"><title>BF16 10 req/s: 100.0% inside SLO, TTFT p99 110 ms</title><circle class="s2" cx="90.0" cy="80.0" r="3.5"/></g><g class="mark"><title>BF16 15 req/s: 100.0% inside SLO, TTFT p99 126 ms</title><circle class="s2" cx="123.3" cy="80.0" r="3.5"/></g><g class="mark"><title>BF16 20 req/s: 100.0% inside SLO, TTFT p99 150 ms</title><circle class="s2" cx="156.7" cy="80.0" r="3.5"/></g><g class="mark"><title>BF16 25 req/s: 100.0% inside SLO, TTFT p99 162 ms</title><circle class="s2" cx="190.0" cy="80.0" r="3.5"/></g><g class="mark"><title>BF16 30 req/s: 100.0% inside SLO, TTFT p99 187 ms</title><circle class="s2" cx="223.3" cy="80.0" r="3.5"/></g><g class="mark"><title>BF16 35 req/s: 54.8% inside SLO, TTFT p99 3374 ms</title><circle class="s2" cx="256.7" cy="165.8" r="3.5"/></g><g class="mark"><title>BF16 40 req/s: 30.8% inside SLO, TTFT p99 17361 ms</title><circle class="s2" cx="290.0" cy="211.5" r="3.5"/></g><text class="t-val" x="243.3" y="103.9" text-anchor="start">BF16: 30 req/s</text><polyline class="l1" points="90.0,80.0 123.3,80.0 156.7,80.0 190.0,80.0 223.3,80.0 256.7,80.0 290.0,80.0 323.3,80.0 356.7,80.0 390.0,80.0 423.3,80.0 456.7,80.0 490.0,80.0 523.3,80.0 556.7,80.0 590.0,139.6 623.3,242.6"/><g class="mark"><title>FP8 10 req/s: 100.0% inside SLO, TTFT p99 47 ms</title><circle class="s1" cx="90.0" cy="80.0" r="3.5"/></g><g class="mark"><title>FP8 15 req/s: 100.0% inside SLO, TTFT p99 48 ms</title><circle class="s1" cx="123.3" cy="80.0" r="3.5"/></g><g class="mark"><title>FP8 20 req/s: 100.0% inside SLO, TTFT p99 54 ms</title><circle class="s1" cx="156.7" cy="80.0" r="3.5"/></g><g class="mark"><title>FP8 25 req/s: 100.0% inside SLO, TTFT p99 58 ms</title><circle class="s1" cx="190.0" cy="80.0" r="3.5"/></g><g class="mark"><title>FP8 30 req/s: 100.0% inside SLO, TTFT p99 61 ms</title><circle class="s1" cx="223.3" cy="80.0" r="3.5"/></g><g class="mark"><title>FP8 35 req/s: 100.0% inside SLO, TTFT p99 64 ms</title><circle class="s1" cx="256.7" cy="80.0" r="3.5"/></g><g class="mark"><title>FP8 40 req/s: 100.0% inside SLO, TTFT p99 66 ms</title><circle class="s1" cx="290.0" cy="80.0" r="3.5"/></g><g class="mark"><title>FP8 45 req/s: 100.0% inside SLO, TTFT p99 72 ms</title><circle class="s1" cx="323.3" cy="80.0" r="3.5"/></g><g class="mark"><title>FP8 50 req/s: 100.0% inside SLO, TTFT p99 84 ms</title><circle class="s1" cx="356.7" cy="80.0" r="3.5"/></g><g class="mark"><title>FP8 55 req/s: 100.0% inside SLO, TTFT p99 88 ms</title><circle class="s1" cx="390.0" cy="80.0" r="3.5"/></g><g class="mark"><title>FP8 60 req/s: 100.0% inside SLO, TTFT p99 94 ms</title><circle class="s1" cx="423.3" cy="80.0" r="3.5"/></g><g class="mark"><title>FP8 65 req/s: 100.0% inside SLO, TTFT p99 103 ms</title><circle class="s1" cx="456.7" cy="80.0" r="3.5"/></g><g class="mark"><title>FP8 70 req/s: 100.0% inside SLO, TTFT p99 113 ms</title><circle class="s1" cx="490.0" cy="80.0" r="3.5"/></g><g class="mark"><title>FP8 75 req/s: 100.0% inside SLO, TTFT p99 127 ms</title><circle class="s1" cx="523.3" cy="80.0" r="3.5"/></g><g class="mark"><title>FP8 80 req/s: 100.0% inside SLO, TTFT p99 145 ms</title><circle class="s1" cx="556.7" cy="80.0" r="3.5"/></g><g class="mark"><title>FP8 85 req/s: 68.6% inside SLO, TTFT p99 1338 ms</title><circle class="s1" cx="590.0" cy="139.6" r="3.5"/></g><g class="mark"><title>FP8 90 req/s: 14.4% inside SLO, TTFT p99 8865 ms</title><circle class="s1" cx="623.3" cy="242.6" r="3.5"/></g><text class="t-val" x="576.7" y="103.9" text-anchor="start">FP8: 80 req/s</text><line class="base-line" x1="90.0" y1="81.9" x2="690.0" y2="81.9"/><text class="t-tick" x="694.0" y="85.9" text-anchor="start">99%</text><line class="l2" x1="90.0" y1="20.0" x2="112.0" y2="20.0"/><text class="t-tick" x="118.0" y="24.0" text-anchor="start">BF16 weights + KV</text><line class="l1" x1="261.0" y1="20.0" x2="283.0" y2="20.0"/><text class="t-tick" x="289.0" y="24.0" text-anchor="start">FP8 weights + KV</text></svg><figcaption>Simulated on the H100 roofline: share of requests inside the SLO against offered load. The fall is a cliff, not a slope. At 35 requests per second the BF16 server can no longer keep up, its KV cache fills, and the queue grows until the traffic stops.</figcaption></figure>

At 30 requests per second, all requests are on time. At 35, only 54.8% are. Between the two, the KV cache fills up and the engine starts to evict requests and compute them again, 143 times in this run. That adds work at the worst time.

I tested in steps of 5. So **30 requests per second** is the highest tested rate that passes in BF16. Finer steps or another sample can move it.

Now store the weights and the KV cache in 8 bits, and compute in 8 bits too (**FP8**), always at the peak rate. Each step reads half the bytes, more than twice as many tokens fit, and the cores do 1,979 TFLOP/s instead of 989. The same GPU then holds **80** in this sample and fails at 85. All three changes count: at 80 the prompts alone need more arithmetic than the BF16 cores can do.

But 80 is close to the edge. I drew three other samples of random requests, and in one of them only 78% were on time. At 75 all passed, and the plan below stays the same.

This says nothing about quality. My [quality tests](inference-quantization.md#what-each-format-does-to-a-real-model) use a smaller model, and none has weights, activations and KV cache in FP8 together. So test the whole combination, for speed and quality.

### Step 5: the number of GPUs

$$
N_{\text{GPU}} = \left\lceil \frac{\lambda_{\text{peak}}}{\rho_{\text{target}} \cdot \mu_{\text{SLO}}} \right\rceil + N_{\text{spare}}
$$

$$\lambda_{\text{peak}}$$ is the peak traffic. $$\mu_{\text{SLO}}$$ is what one GPU holds inside the SLO, from Step 4. $$\rho_{\text{target}}$$ is the share of that you plan to use. $$N_{\text{spare}}$$ is the number of extra GPUs, so that losing one does not break the promise.

Why not plan for 100%? Because $$\mu_{\text{SLO}}$$ is a best case for one traffic mix, and real traffic comes in bursts. A target of 70% is a common starting point, not a law.

$$
N_{\text{GPU}} = \left\lceil \frac{100}{0.7 \times 30} \right\rceil + 1 = \lceil 4.76 \rceil + 1 = 6, \qquad \text{in FP8:}\ \left\lceil \frac{100}{0.7 \times 80} \right\rceil + 1 = 3
$$

Memory asked for 3 GPUs, prefill arithmetic for 2, and the queue for 4 at full use. The largest one decides, and then you add headroom. One decision about the number format halves the hardware.

<figure class="scene3d"><div class="scene3d-box" data-scene="fleet"></div><figcaption>Each tank is one GPU. Memory, reading and traffic each ask for a different number. Press "The plan" to see the largest need spread over five GPUs that are not full, with a sixth one as a spare.</figcaption></figure>

> [!WARNING] A paper plan is optimistic
> The roofline assumes perfect kernels and no time lost between steps. Real engines reach a fraction of it. So run `vllm bench serve` on one real GPU with your traffic. Raise `--request-rate` step by step, with `--goodput ttft:500 tpot:50`, and repeat each rate. Add `--save-result`. In the saved file, the share on time is `request_goodput` × `duration` ÷ (`completed` + `failed`). Put the highest rate with 99% on time in place of $$\mu_{\text{SLO}}$$, and keep the rest of the formula.

> [!PAPER] Agrawal et al. (2024), Sarathi-Serve · Figure 10 · page 11
> [![Figure 10 of Sarathi-Serve: bar charts of maximum capacity in queries per second for Mistral-7B and Yi-34B with Orca, vLLM and Sarathi-Serve under strict (SLO-S) and relaxed (SLO-R) latency SLOs, on two datasets. Sarathi-Serve reaches 2.78x, 2.15x, 4.00x and 2.44x the capacity on openchat_sharegpt4 and 1.69x to 1.97x on arxiv_summarization](/img/serving/paper-sarathi-capacity.png)](/img/serving/paper-sarathi-capacity.png)
>
> **What it says:** on one A100, Mistral-7B serves about 2 queries per second of chat traffic inside the strict SLO with Sarathi-Serve. With Orca, or with the vLLM of early 2024, it serves fewer than 1.
>
> **What it means:**
>
> "Capacity" here is the same idea as our $$\mu_{\text{SLO}}$$, with another promise. The p99 of the single gaps must stay inside the limit, and the median wait for the first step below 2 seconds. The model and the GPU are the same in each group of bars. Only the serving system changed: its scheduler, and for Orca also its use of memory. In this example, capacity changed by more than 2.5 times.
>
> So capacity belongs to the whole stack: model, GPU, engine version, settings and traffic. No datasheet contains it. (Their prompts and answers are long, so do not compare the absolute numbers with Step 4.)

<details>
<summary>Research notes: the output of the capacity plan</summary>

This is the output of `capacity_read.py`.

```text
1. MEMORY on one H100 (80 GB), Llama 3.1 8B in BF16
   usable: 80 GB x 0.92 = 73.6 GB
   weights: 8.03 B params x 2 bytes = 16.06 GB
   reserve for activations and runtime (assumption): 4.0 GB
   KV cache space: 53.54 GB / 131,072 bytes per token = 408,477 tokens
   with FP8 weights and FP8 KV: weights 8.03 GB, KV space 61.57 GB / 65,536 B = 939,483 tokens (2.3x)

2. TRAFFIC (assumed): 100 requests/s at peak, 1000 prompt and 250 output tokens on average
   prefill work: 100,000 tokens/s;  output: 25,000 tokens/s, 24,900 of them in decode steps
   Little's law with W = 0.5 s + 249 x 30 ms = 8.0 s: L = 100 x 8.0 = 800 requests in flight
   their KV cache (prompt + half the answer each): 800 x 1125 x 128 KiB = 118.0 GB (220% of the KV space)

3. ROOFLINE COSTS (H100: 989 TFLOP/s dense BF16, 3.35 TB/s)
   prefill: 2 x 6.98 B + attention = 14.2 GFLOP per token -> 14.4 us per token at 100% of peak (69,546 tokens/s)
   decode step, every sequence with 1,125 tokens of context:
    batch  bytes read  step ms  us/token  tokens/s
        1      15.2GB     4.52    4524.4       221
        8      16.2GB     4.83     604.1     1,655
       32      19.7GB     5.89     184.0     5,434
       64      24.4GB     7.30     114.0     8,770
      128      33.9GB    10.11      79.0    12,655
      256      52.8GB    15.75      61.5    16,255
      512      90.5GB    27.02      52.8    18,951
   lower bound from memory: ceil(118.0 GB / 53.5 GB) = 3 GPUs
   lower bound from prefill arithmetic alone: 100,000 tokens/s x 14.4 us = 1.44 GPU-seconds per second

4. SIMULATED CAPACITY of one H100 at the roofline (engine.py; budget 8,192 tokens/step, up to 1,024 sequences)
   workload: lognormal prompts (mean 1106) and outputs (mean 274); SLO: TTFT <= 500 ms and TPOT <= 50 ms
    format  rate   tok/s  TTFT p99  TPOT p99  batch  preempt  SLO met
      BF16    10    2721     110ms     7.8ms     16        0   100.0%
      BF16    15    3998     126ms     9.7ms     29        0   100.0%
      BF16    20    5216     150ms    12.6ms     46        0   100.0%
      BF16    25    6355     162ms    17.3ms     70        0   100.0%
      BF16    30    7559     187ms    24.5ms    108        0   100.0%
      BF16    35    8471    3374ms    35.2ms    177      143    54.8%
      BF16    40    8607   17361ms    37.1ms    209      292    30.8%
   BF16: highest tested rate with >= 99% of requests inside the SLO: 30 requests/s
       FP8    10    2755      47ms     3.1ms      7        0   100.0%
       FP8    15    4120      48ms     3.5ms     11        0   100.0%
       FP8    20    5443      54ms     3.9ms     16        0   100.0%
       FP8    25    6734      58ms     4.3ms     22        0   100.0%
       FP8    30    8041      61ms     4.8ms     29        0   100.0%
       FP8    35    9599      64ms     5.5ms     39        0   100.0%
       FP8    40   10714      66ms     6.4ms     47        0   100.0%
       FP8    45   12009      72ms     7.3ms     59        0   100.0%
       FP8    50   13340      84ms     8.4ms     75        0   100.0%
       FP8    55   14656      88ms     9.9ms     97        0   100.0%
       FP8    60   15868      94ms    11.9ms    122        0   100.0%
       FP8    65   17050     103ms    14.6ms    158        0   100.0%
       FP8    70   18261     113ms    17.9ms    203        0   100.0%
       FP8    75   19328     127ms    21.9ms    260        0   100.0%
       FP8    80   20536     145ms    27.7ms    356        0   100.0%
       FP8    85   21180    1338ms    34.5ms    466       93    68.6%
       FP8    90   20885    8865ms    35.0ms    467      178    14.4%
   FP8: highest tested rate with >= 99% of requests inside the SLO: 80 requests/s

5. GPUs FOR 100 requests/s AT PEAK (this workload)
   BF16: per-GPU bound 30 req/s, planned at 100% of it -> ceil(100 / 30.0) = 4 GPUs
   BF16: per-GPU bound 30 req/s, planned at 70% of it -> ceil(100 / 21.0) = 5 GPUs, +1 spare for a failure = 6
   FP8: per-GPU bound 80 req/s, planned at 100% of it -> ceil(100 / 80.0) = 2 GPUs
   FP8: per-GPU bound 80 req/s, planned at 70% of it -> ceil(100 / 56.0) = 2 GPUs, +1 spare for a failure = 3
```

The simulated requests have lognormal lengths. The latencies, the output rates and the SLO shares skip the first tenth of the requests. The rates include the slow end of the run, so they lie a little below rate × length. Evictions and busy seconds count the whole run. The other samples gave this:

```text
7. OTHER SAMPLES: share of requests inside the SLO (evictions), seeds 11, 12, 13, 14; seed 12 is the one of section 4
   BF16 30 requests/s: 100.0% (0)  100.0% (0)  100.0% (0)  100.0% (0)
    FP8 75 requests/s: 100.0% (0)  100.0% (0)  100.0% (0)  100.0% (0)
    FP8 80 requests/s:  78.4% (57)  100.0% (0)  100.0% (4)  100.0% (0)
```

The per-step token budget and batch limit were read in `vllm/engine/arg_utils.py`.

</details>

## Cost per million tokens

Many API price lists have three prices: input, cached input and output tokens, with output the most expensive. The capacity plan already contains the reason.

A GPU costs money every hour, busy or not. A token costs the GPU time it used:

$$
\text{cost per million tokens} = \frac{p_{\text{GPU}}}{3600} \times t_{\text{token}} \times 10^6 \times \frac{1}{\eta}
$$

$$p_{\text{GPU}}$$ is the price of one GPU for one hour. It differs by provider and month, so $2 is an **assumption** here. $$t_{\text{token}}$$ is the GPU time of one token in seconds. $$\eta$$ (eta) is the share of the hours you pay for in which the GPU does useful work.

### Reading is cheap, writing is not

Take the simulated H100 at 30 requests per second, and split its busy time into prefill and decode.

<figure class="fig"><svg viewBox="0 0 760 238" role="img" aria-label="At the operating point the GPU spends 43% of its time on prompt tokens and 57% on decode tokens; a decode token costs 5.2 times a prompt token."><defs><marker id="ah6" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Where one GPU-second goes at the BF16 operating point (roofline)</text><rect class="s2" x="40.0" y="44.0" width="256.5" height="34.0" rx="3"/><rect class="s1" x="296.5" y="44.0" width="343.5" height="34.0" rx="3"/><text class="t-tick" x="168.2" y="66.0" text-anchor="middle">prompt tokens 43%</text><text class="t-tick" x="468.2" y="66.0" text-anchor="middle">decode tokens 57%</text><text class="t-note" x="40.0" y="106.0" text-anchor="start">Per token: prompt 14.4 us, decode 75.4 us (5.2x)</text><text class="t-tick" x="40.0" y="140.0" text-anchor="start">$2.00 per GPU-hour:</text><text class="t-tick" x="220.0" y="140.0" text-anchor="start">$0.008 per 1M prompt tokens</text><text class="t-tick" x="450.0" y="140.0" text-anchor="start">$0.042 per 1M decode tokens</text><text class="t-tick" x="40.0" y="166.0" text-anchor="start">$3.00 per GPU-hour:</text><text class="t-tick" x="220.0" y="166.0" text-anchor="start">$0.012 per 1M prompt tokens</text><text class="t-tick" x="450.0" y="166.0" text-anchor="start">$0.063 per 1M decode tokens</text><text class="t-tick" x="40.0" y="192.0" text-anchor="start">$4.00 per GPU-hour:</text><text class="t-tick" x="220.0" y="192.0" text-anchor="start">$0.016 per 1M prompt tokens</text><text class="t-tick" x="450.0" y="192.0" text-anchor="start">$0.084 per 1M decode tokens</text><text class="t-tick" x="40.0" y="224.0" text-anchor="start">Best-case prices: 100% busy and at the roofline. Divide by your real utilisation and efficiency.</text></svg><figcaption>How the busy time divides between prompt tokens and decode tokens at 30 requests per second (simulated, roofline). A decode token costs 5.2 times a prompt token, because each decode step reads the weights and all the notes again for one token per request.</figcaption></figure>

A prompt token gets the 14.4 µs of Step 3. All the other busy time goes to the **decode tokens**, those made in decode steps, 75.4 µs for each, **5.2 times more**. Many steps do both kinds of work at once, so any split needs such a rule.

In dollars, with a GPU that is always busy ($$\eta = 1$$):

$$
\frac{2}{3600} \times 75.4 \times 10^{-6} \times 10^6 = \$0.042\ \text{per million decode tokens}
$$

and $0.008 per million prompt tokens. These are **best-case prices**, at perfect speed and for this mix of traffic. Two divisions bring them closer to reality: by the real speed of your engine against the roofline, and by the average utilisation. At 30% average utilisation every price is 1 ÷ 0.3 = 3.3 times higher.

**Cached input** is cheaper still, because its prefill is skipped. [A test on a small model](llm-inference-5-sglang-vs-vllm.md#measured-on-a-real-model) on the M5 Pro used an 8,192-token prefix and 64 new tokens. With the prefix cached, the prefill took 22.3 ms instead of 462.3 ms. The notes still occupy memory while they wait for the next request. That is why the discount usually has conditions, such as a minimum length or a limited lifetime.

### Think in requests

Users send requests, not tokens. Add the two kinds separately. Take a prompt of 1,000 tokens with an answer of 250. The prefill gives the first token, so 249 decode steps remain. That is 1,000 × 14.4 + 249 × 75.4 ≈ 33,200 µs of GPU time.

Do not use the same 75.4 µs for a very long answer. Each new token makes the notes longer, and every later step reads them all. The notes of one request alone cost at least

$$
t_{\text{notes}} \ge \frac{k}{\text{BW}} \left[ (N-1)\,n + \frac{(N-1)(N-2)}{2} \right]
$$

$$n$$ is the length of the prompt, $$N$$ the length of the answer, $$k$$ the bytes of one cached token, and BW the bandwidth. The first term reads the prompt's notes once per step. The second reads the answer's own notes, which grow from step to step.

For 250 tokens that is 11 ms. For 4,000 tokens it is 469 ms: **16 times more tokens, 43 times more reading**. With its prefill, the long request costs at least 484 ms.

A long document with a short answer is the opposite case, mostly prefill. One average price per token hides all of this. At $2 per hour, 1,000 requests with 1,000 and 250 tokens cost 1.8 cents, again at best. The simulated random traffic cost 2.1 cents, with the slow end of its run.

The bill for the whole plan is higher. Six GPUs cost $12 per hour. At a steady 100 requests per second they serve 360,000 requests in that hour, so 1,000 requests cost **3.3 cents**. At night the same six GPUs cost the same, for fewer requests.

### Four ways to pay less

The formula has a price, a time per token and a utilisation, so every saving works on one of them.

<figure class="fig sketch"><svg viewBox="0 0 600 440" role="img" aria-label="Four ways to pay less. Bigger batches: 4,524 to 114 microseconds per token. Fewer bits: 6 GPUs to 3. Reused prefixes: 462.3 to 22.3 milliseconds of prefill. Fewer idle hours: 30 percent busy costs 3.3 times more."><text class="sk-t sk-b" x="300" y="30" font-size="23" text-anchor="middle">four ways to pay less for a token</text><path class="sk-f1" d="M26 50L280 50Q292 50 292 62L292 218Q292 230 280 230L26 230Q14 230 14 218L14 62Q14 50 26 50Z"/><path class="sk-l1" d="M24.2 48.9 C78.4 51.7, 127.7 51.5, 278.6 48.9 M25.5 49.9 C113.9 52.4, 204.1 52.4, 279.9 49.3 M280 50 C287.1 48.6, 291.7 53.7, 292.5 63.7 M280.7 50.6 C290.4 49.5, 292.5 53.7, 292.7 64.2 M292 63.9 C293.3 112, 293.9 158.4, 291.6 220 M291.3 62.1 C289.8 104.4, 291.1 145, 292.4 218.9 M292 218 C290.6 225.7, 287.1 229.9, 278.7 232.2 M293.3 218.6 C290.9 224.7, 285.5 231, 277.7 227.7 M280.1 229.6 C188.1 232.3, 93.3 230.9, 27.8 231 M279.2 230.8 C218.8 229.2, 156.6 229.5, 26.8 229.8 M26 230 C19.6 231.8, 16 225.5, 12.3 216.6 M27.5 228.3 C18.5 232.1, 13 227.1, 16.3 219.2 M13.6 219.7 C16 164.5, 15.6 116.3, 14.4 63.3 M13.5 216.9 C12.3 159.5, 12.8 102.8, 14.3 62.6 M14 62 C14.7 55.7, 18.5 48.4, 27.3 48 M14.8 63.6 C15.5 53.3, 18.8 50.8, 27.6 51.7 M26 50 C26 50, 26 50, 26 50 M26 50 C26 50, 26 50, 26 50"/><text class="sk-t sk-c1 sk-b" x="153" y="84" font-size="22" text-anchor="middle">bigger batches</text><text class="sk-t" x="34" y="116" font-size="19.5" text-anchor="start">4,524 µs per token</text><path class="sk-f0" d="M39 126L267 126Q272 126 272 131L272 143Q272 148 267 148L39 148Q34 148 34 143L34 131Q34 126 39 126Z"/><path class="sk-l0" d="M39.8 127.6 C84.1 123.8, 131.6 124.6, 266.7 127.1 M38.8 125.2 C124 124.4, 207.8 125.7, 267.3 125.1 M267 126 C272.1 124.1, 272 126.3, 272.9 129.5 M266.8 126.4 C269.1 127.2, 270.8 128.4, 273.1 132.4 M272.2 129.8 C271.1 134.2, 271.9 137.1, 270.8 144.2 M272.2 131.2 C272.1 133.9, 271.6 135.7, 271.4 142.9 M272 143 C272.7 144.4, 268.9 150.1, 265.8 147.7 M273.1 141.5 C273.3 146.6, 270 148.1, 266.9 150 M265.8 148.3 C178.6 147.1, 89.1 148.7, 40.9 149.5 M267.5 148.8 C204.4 148.1, 140 147.7, 39 147.9 M39 148 C37.8 147.9, 36 144.2, 35.5 141.1 M37.3 146.4 C36.6 149.3, 33.9 147.2, 32.6 141.8 M33.1 142.1 C34.1 140, 34.5 135.6, 34.5 132.1 M34.1 142.7 C34 139.4, 33.6 136.4, 33.9 130.5 M34 131 C35.1 125.5, 37.2 125.1, 37.6 125.9 M35.2 131.9 C35.4 125.8, 34.8 124.4, 39 125.5 M39 126 C39 126, 39 126, 39 126 M39 126 C39 126, 39 126, 39 126"/><text class="sk-t sk-b" x="34" y="178" font-size="20" text-anchor="start">114 µs</text><path class="sk-f1" d="M36.72727272727273 188L37.27272727272727 188Q40 188 40 190.72727272727272L40 207.27272727272728Q40 210 37.27272727272727 210L36.72727272727273 210Q34 210 34 207.27272727272728L34 190.72727272727272Q34 188 36.72727272727273 188Z"/><path class="sk-l1" d="M36.7 188 C36.9 188, 36.9 188, 37.3 188 M36.7 188 C36.9 188, 37.2 188, 37.3 188 M37.3 188 C39.2 190, 40.3 191, 41.3 190.4 M36.3 188.1 C39.3 185.9, 42.1 190.6, 41.6 191.4 M40.5 189.6 C40.6 196.2, 38.7 203.6, 40.6 208.9 M39.2 191.1 C40.4 197.2, 40 203.9, 39.9 206.4 M40 207.3 C38.3 209.9, 37.3 209.8, 36.2 211.6 M41 208.1 C38.6 211, 40.9 209.2, 39.3 211.3 M37.3 210 C37.1 210, 37 210, 36.8 209.9 M37.3 210 C37.1 210, 37 210, 36.7 210 M36.7 210 C33.2 208, 36 209.7, 34.4 209.2 M36.1 208.4 C36.3 210.5, 34.8 209.8, 34.1 208.8 M35.6 207 C32.4 202.2, 34.1 199.8, 35 189 M34.8 207.4 C34.4 200.8, 34.7 194.4, 33.5 190.8 M34 190.7 C35.5 187.3, 33.1 187.8, 37.1 189.8 M35.7 190.9 C35.2 190.9, 37.4 189.1, 35.1 190.2 M36.7 188 C36.7 188, 36.7 188, 36.7 188 M36.7 188 C36.7 188, 36.7 188, 36.7 188"/><path class="sk-f4" d="M320 50L574 50Q586 50 586 62L586 218Q586 230 574 230L320 230Q308 230 308 218L308 62Q308 50 320 50Z"/><path class="sk-l4" d="M318.7 49.7 C369.7 54.1, 422 53.3, 572.3 51.7 M320.5 49.7 C373.7 51.1, 428.3 51.4, 573.3 50.5 M574 50 C580.4 51.5, 586.6 55.1, 587.7 62.8 M572.1 49.9 C583.7 49.6, 586.4 51.7, 588 61.9 M586.9 61.2 C582.4 106.4, 585.1 156.1, 585.1 220 M586 62.6 C585.1 113.1, 586.9 164.5, 586.7 218.2 M586 218 C586.3 225.2, 584.1 232, 573 229 M586.9 216.7 C586.9 224.5, 581 228.2, 573.2 230.7 M573.9 231.7 C513 228.2, 454.7 228.3, 321.8 228.7 M573.5 230.8 C487 230.1, 398.4 230, 320.2 230.2 M320 230 C310.8 230.4, 309.9 225, 307.2 219.5 M320.6 228.5 C313.8 229.7, 309.8 226.5, 309.5 217.2 M308.9 218.8 C310.1 185.7, 308.9 148.9, 309.6 60.4 M307.4 218.8 C309.7 171.5, 308.8 124.3, 307 63 M308 62 C310 53, 311.2 50.5, 322.2 49.3 M310.1 61.5 C309.1 54.8, 312.8 48.7, 321.9 49.9 M320 50 C320 50, 320 50, 320 50 M320 50 C320 50, 320 50, 320 50"/><text class="sk-t sk-c4 sk-b" x="447" y="84" font-size="22" text-anchor="middle">fewer bits</text><text class="sk-t" x="328" y="116" font-size="19.5" text-anchor="start">6 GPUs in BF16</text><path class="sk-f0" d="M333 126L561 126Q566 126 566 131L566 143Q566 148 561 148L333 148Q328 148 328 143L328 131Q328 126 333 126Z"/><path class="sk-l0" d="M334.3 124.7 C379.1 126.2, 425.9 126.3, 560.3 126.3 M333.8 126.9 C387.3 125, 441 124.7, 560.6 126.3 M561 126 C565.5 127, 566.8 127.8, 568 133 M562.7 125.7 C562.4 127.3, 564.6 126.4, 568.5 130.1 M566.7 130.9 C566.3 134.4, 565.7 137.4, 567.2 144.2 M566.6 131.5 C566.1 134.4, 566 137.9, 565.6 142.5 M566 143 C563.9 148.3, 566 147.8, 560.2 148.9 M566.7 144 C564.3 146.4, 565.5 150.4, 562.4 148 M559.6 146.8 C500 152, 443.8 151.3, 334.8 147 M561.8 148.8 C473.5 149, 387.2 148.2, 332.4 148.3 M333 148 C329 146.5, 329.9 148.1, 326 143.9 M334.7 146.6 C331.9 146.9, 325.7 146.6, 325.8 144.8 M328 144.2 C327.4 138.3, 327.4 134.2, 329.2 130.3 M328.1 142.5 C327.6 140.9, 327.7 137.8, 328.5 130.8 M328 131 C326 127.2, 329.9 127.2, 332.5 127.2 M326.1 129.8 C328.9 127.3, 328.8 127.3, 333.3 123.7 M333 126 C333 126, 333 126, 333 126 M333 126 C333 126, 333 126, 333 126"/><text class="sk-t sk-b" x="328" y="178" font-size="20" text-anchor="start">3 GPUs in FP8</text><path class="sk-f4" d="M333 188L442 188Q447 188 447 193L447 205Q447 210 442 210L333 210Q328 210 328 205L328 193Q328 188 333 188Z"/><path class="sk-l4 sk-hatch" d="M331 191 C331 191, 331 191, 331 191 M331 191 C331 191, 331 191, 331 191 M329.4 202.9 C332.5 199.1, 336.7 197.9, 345 191.2 M332.2 205.1 C335.4 199.7, 340.7 194.8, 342.5 190.1 M339.2 205.4 C343.8 202.5, 350 195.8, 357.2 189.8 M340.1 207.4 C344.9 201.6, 352 195.3, 356 190.4 M353.5 207.1 C358.4 203.1, 360.4 199, 365.6 189.4 M352.9 206.9 C355.4 204.4, 360 198.5, 366 190.3 M365 209 C367.8 204.3, 369.9 198.6, 377.6 191.4 M364 206.2 C368.1 204.5, 370.5 199.7, 377.6 191 M375.1 208.7 C381.3 202.8, 388.8 196.2, 389.9 191 M377 207.1 C380.9 204, 383.8 199, 389.8 192.1 M389.7 208.4 C392.8 204.9, 394.1 200.5, 400.5 191.4 M387.7 208.2 C391.1 203.3, 395.4 199, 402.7 191.1 M402 206.4 C404.5 203.6, 406.6 200.2, 412.6 191.6 M400.1 207.9 C403.9 202, 409.4 197.7, 414.3 190 M413.5 206.5 C417.5 203.5, 421.9 198.9, 426 189.9 M411.5 207.5 C416.6 201.6, 422.3 195.8, 426.6 189.9 M424.5 205.5 C430.5 202.2, 434.3 196.4, 436.8 189.4 M424.4 208.2 C428 201.7, 433.2 197, 439 191.2 M435.2 206.6 C439.7 202.5, 443.9 200.9, 444.2 196.4 M435.8 206.8 C438.7 204.8, 440.3 202.3, 444.9 197"/><path class="sk-l4" d="M332.1 188.6 C354.6 186.1, 377.4 188.7, 443.9 189.2 M332.5 187.4 C362.9 189.2, 392.5 187.6, 442.5 187.8 M442 188 C447.5 188, 448.4 187.8, 445.4 193 M442 187.2 C446.2 187.7, 447.2 190.5, 445.3 190.6 M448.1 193.6 C447.4 195.5, 447.7 198.6, 446.2 206.1 M447.5 192.4 C446.6 197.6, 446.7 202.1, 447.6 204.7 M447 205 C448.9 207.1, 446.1 209.8, 441.4 210.3 M447.5 206.2 C444.9 206.6, 445.8 210.5, 442.7 208.6 M441.7 210.4 C409.2 208.8, 373.5 210.6, 335.1 209.8 M441.7 210.9 C414.3 210.7, 388.4 210.2, 332.6 210.6 M333 210 C330.1 209, 329.8 206.8, 328 204.9 M332.6 208.7 C327.7 212.4, 327.5 208.2, 328.7 207.2 M326.8 205 C327.6 201.7, 329 197.6, 327 192.9 M327.6 205.3 C327.9 201.8, 327.9 199.2, 328 192.5 M328 193 C326.8 190.3, 327.5 186.2, 331.6 188.6 M327 194.7 C328.7 192, 330.4 189.6, 335.2 186.2 M333 188 C333 188, 333 188, 333 188 M333 188 C333 188, 333 188, 333 188"/><path class="sk-f2" d="M26 244L280 244Q292 244 292 256L292 412Q292 424 280 424L26 424Q14 424 14 412L14 256Q14 244 26 244Z"/><path class="sk-l2" d="M24.2 243.5 C78.2 242.9, 126 246, 279 243.5 M25.9 244.6 C101.2 246.9, 178 247, 280.8 243.6 M280 244 C288.4 243.5, 293.7 249.5, 290.8 257.2 M279.1 243 C290.3 245.5, 290.5 249.8, 290.8 257.9 M294.1 257.6 C290.3 291.3, 291.5 321.9, 293.4 413.9 M291.6 255.1 C290.8 308.4, 291.2 360.7, 291.6 412.7 M292 412 C291.5 421.5, 288.3 426, 279.5 426.2 M292.3 411.1 C292.3 419.9, 285.5 423.6, 277.9 421.9 M278.5 425 C196 424, 111.6 424.8, 27.7 424.2 M279.3 424.7 C207.6 425.9, 135.8 424.8, 26.7 424.6 M26 424 C19 425.5, 15.8 421.2, 12.9 411.4 M26.8 422.8 C16.5 425.6, 14.5 419.7, 16.1 411.8 M15.3 413.2 C17.9 369.5, 17.1 331.2, 12.7 256.4 M14.1 410.9 C13.8 358.5, 12.6 305.4, 13.5 256.1 M14 256 C13.2 249.2, 16.9 243, 26.4 242.1 M13.4 257 C14.5 249.1, 17.1 243.2, 26.6 244.9 M26 244 C26 244, 26 244, 26 244 M26 244 C26 244, 26 244, 26 244"/><text class="sk-t sk-c2 sk-b" x="153" y="278" font-size="22" text-anchor="middle">reused prefixes</text><text class="sk-t" x="34" y="310" font-size="19.5" text-anchor="start">462.3 ms prefill</text><path class="sk-f0" d="M39 320L267 320Q272 320 272 325L272 337Q272 342 267 342L39 342Q34 342 34 337L34 325Q34 320 39 320Z"/><path class="sk-l0" d="M39.8 318.6 C83.9 323.8, 129.9 320.6, 267.1 321.8 M39.3 320 C112.6 319, 184.4 318.5, 266.3 319.3 M267 320 C269.1 319, 273.9 322.2, 271.2 323 M265.3 318.7 C269 318.1, 273.8 319.5, 271.2 326.1 M270.8 326.3 C272.5 329.3, 271.1 332.5, 271.9 338.1 M272.4 324.6 C272.4 328.3, 272.7 331.5, 272.3 336.8 M272 337 C273.5 340.2, 270.2 341.7, 266.7 341.7 M272.2 338.4 C269.6 341.8, 270.1 340.6, 267.1 344.2 M267.8 343.8 C185.5 338.9, 105.5 339, 40.8 342.7 M267.6 342.8 C194.2 342.9, 121.3 342.9, 38.9 342.7 M39 342 C37.2 341.5, 35.8 339.9, 36.1 335.9 M41 340.9 C34.6 342.8, 35.4 339.8, 32.4 339.5 M34.2 335.8 C34.2 335.1, 34.4 331.1, 33.4 325.5 M34.5 336.7 C34.5 334, 34.4 330.6, 33.5 325.6 M34 325 C33.6 323.4, 35.6 319.7, 41.1 320 M33.8 325.3 C34.4 321.6, 38.1 321.8, 38 318.7 M39 320 C39 320, 39 320, 39 320 M39 320 C39 320, 39 320, 39 320"/><text class="sk-t sk-b" x="34" y="372" font-size="20" text-anchor="start">22.3 ms</text><path class="sk-f2" d="M39 382L40.48042396712091 382Q45.48042396712091 382 45.48042396712091 387L45.48042396712091 399Q45.48042396712091 404 40.48042396712091 404L39 404Q34 404 34 399L34 387Q34 382 39 382Z"/><path class="sk-l2" d="M39 382.1 C39.4 382, 39.7 381.9, 40.6 382 M39.1 381.9 C39.5 382, 40 382.1, 40.5 381.9 M40.5 382 C45.2 380.4, 43.3 383.2, 45 386.1 M42.3 380.5 C43.9 381.9, 45.6 382.5, 45.2 387.3 M44.5 386 C44.8 389.7, 46.4 393, 44.4 400.1 M45.1 386.7 C44.8 389.7, 45.2 392.3, 45 399.5 M45.5 399 C44.6 400.6, 43.2 405.9, 40.3 405.5 M45.5 398.3 C45.5 400.4, 45.7 401.7, 42.7 405.5 M40.4 403.9 C39.8 404.1, 39.4 404.1, 39.2 404.1 M40.5 404.1 C40 404, 39.4 404, 38.9 404.1 M39 404 C37.7 406, 35.8 400.3, 34.9 397.4 M37.7 402.9 C35 404.1, 36.3 401.6, 33.8 399.2 M33.6 398.5 C33 394.1, 33.9 390.3, 33.7 387.8 M33.6 399.1 C33.5 394.9, 34 389.9, 34.5 386.8 M34 387 C34 381.6, 36.6 382.4, 38.5 383.9 M34.3 386.6 C34.2 382.4, 36.4 381.4, 41.5 383.4 M39 382 C39 382, 39 382, 39 382 M39 382 C39 382, 39 382, 39 382"/><path class="sk-f3" d="M320 244L574 244Q586 244 586 256L586 412Q586 424 574 424L320 424Q308 424 308 412L308 256Q308 244 320 244Z"/><path class="sk-l3" d="M318.7 244.3 C369.5 245.3, 420.3 244.2, 572.7 242.8 M320.9 244.4 C411.7 245.6, 503.9 245.9, 574.1 244.7 M574 244 C581.7 241.9, 584.1 246.5, 585.9 256.3 M575 242.3 C583.5 245.6, 584.4 247.9, 586.1 255.5 M584.6 254.9 C587.9 290.2, 586.8 319.5, 587 413.8 M586.4 255.7 C586.1 317.2, 587 380.2, 586 411.9 M586 412 C587.1 421.1, 581 423.7, 573.9 423 M585.9 413.6 C588.4 419.7, 581 425.8, 573.4 424.9 M572.3 423.6 C524.5 423.5, 473 422.2, 321.7 425.4 M573.5 424.7 C475.7 425.1, 377.5 425.3, 320.1 424.9 M320 424 C310.2 424, 309.7 420.7, 307.7 409.9 M319.9 423 C311.7 423.3, 306.2 419.1, 309.2 409.8 M306.3 412.3 C307.9 359.6, 306.3 301.3, 307.8 257.9 M308 412.8 C309 370.6, 308.6 326.8, 308.4 256.5 M308 256 C308.5 246.5, 314 245.1, 321.3 243.4 M308.7 254.9 C308.1 245.6, 311.1 246, 320.9 243.2 M320 244 C320 244, 320 244, 320 244 M320 244 C320 244, 320 244, 320 244"/><text class="sk-t sk-c3 sk-b" x="447" y="278" font-size="22" text-anchor="middle">fewer idle hours</text><text class="sk-t" x="328" y="310" font-size="19.5" text-anchor="start">30% busy: 3.3 ×</text><path class="sk-f0" d="M333 320L561 320Q566 320 566 325L566 337Q566 342 561 342L333 342Q328 342 328 337L328 325Q328 320 333 320Z"/><path class="sk-l0" d="M334.3 319.4 C378.8 317.3, 424.2 317.3, 560.7 321 M332.4 319.8 C421.5 317.7, 508.8 317.5, 561.5 320.5 M561 320 C562.4 321.8, 564.4 323.6, 566.3 326.5 M561.2 318.1 C562.2 318.3, 567.7 322.6, 566.6 323.8 M565.4 324.7 C565.4 329.5, 565.2 332.8, 565.6 338.1 M565.5 324.9 C566.1 328.9, 565.4 333.8, 566.5 336.4 M566 337 C564.7 339.8, 562.9 343.9, 561 342.9 M565.8 336.5 C565.7 341.6, 565.5 342.9, 562.6 342.2 M561.6 342.3 C510.7 343.7, 460.3 345.3, 334.8 340.2 M561.9 342.7 C510.7 343.8, 459.7 343.4, 332.3 341.2 M333 342 C328.4 340.1, 329.7 339.4, 326.5 338.7 M334 341.1 C329.8 340.5, 327.2 339.2, 325.6 337.5 M329 337.9 C327.2 333.4, 326.9 329.7, 328.1 323.8 M328.4 336.5 C327.8 333.1, 328.2 327.3, 328 324.5 M328 325 C328.9 320.7, 328.2 321.8, 331.6 321.4 M329.1 323.2 C327.9 323.1, 332.1 319.6, 332.3 321.9 M333 320 C333 320, 333 320, 333 320 M333 320 C333 320, 333 320, 333 320"/><text class="sk-t sk-b" x="328" y="372" font-size="20" text-anchor="start">100% busy: 1 ×</text><path class="sk-f3" d="M333 382L395.1212121212121 382Q400.1212121212121 382 400.1212121212121 387L400.1212121212121 399Q400.1212121212121 404 395.1212121212121 404L333 404Q328 404 328 399L328 387Q328 382 333 382Z"/><path class="sk-l3 sk-hatch" d="M331.3 384.7 C331.3 384.7, 331.3 384.7, 331.3 384.7 M331.3 384.7 C331.3 384.7, 331.3 384.7, 331.3 384.7 M329.5 400.8 C336.8 394.8, 337.5 389.6, 343.9 383.8 M330.1 398.7 C334.6 395.3, 336.4 392.7, 342.1 385.9 M338.5 407.4 C340 399.7, 346.8 394.6, 355.3 387.2 M336.8 405.2 C340.6 399.4, 345.5 394, 354.6 385.9 M349.5 407.6 C355.5 397, 362.7 388.2, 366.6 383.6 M348.8 405.4 C355.2 398.7, 361 393.1, 367.4 384.7 M358.9 404.5 C367.8 402.3, 369.4 394.7, 379.3 384.7 M359.6 405.3 C365.2 402.9, 368.3 397.1, 378.7 384.4 M374.4 407.6 C378.1 399.7, 381.4 394.9, 390.3 386.2 M372.6 406.3 C379.6 398.7, 386.3 390.2, 391.4 385.4 M384.1 404 C392.1 398.1, 394.8 390.4, 399.7 388.9 M385.1 406 C390.2 400, 394.1 394.9, 400.7 388.1"/><path class="sk-l3" d="M332.1 383.4 C345 384.2, 356.5 382.1, 393.1 384 M333 382.3 C346.9 381.5, 362 382.2, 394.5 382.1 M395.1 382 C397.5 382.8, 399 383.6, 401.2 386.5 M393.6 384 C399.2 383.7, 398.3 381.6, 401.6 389.3 M399.9 387.4 C399.4 390.6, 400 396.7, 400.4 400 M399.5 387.1 C400 389.6, 400.9 393.2, 400.3 398.5 M400.1 399 C398.5 402.9, 400.5 405.9, 395.4 404.3 M399.6 398.6 C399.5 401.8, 398.9 403, 396 402.8 M397.1 406.1 C377.7 403.1, 360.4 403.2, 335.1 402.9 M394.9 404.8 C378.1 403.9, 358.2 403.8, 332.5 403.3 M333 404 C329.5 402.6, 329.7 402.5, 328.6 399.7 M331.9 403.2 C330.7 406, 329 400.8, 328.4 399.8 M327.8 398.7 C327.7 396.8, 328.9 393.1, 328.6 386.4 M328 399.3 C328.4 393.9, 327.4 390, 327.5 387.5 M328 387 C329.7 383.8, 330.3 380.8, 335.1 382.8 M330 388.1 C327.7 382.8, 328.7 381.9, 334.2 384.4 M333 382 C333 382, 333 382, 333 382 M333 382 C333 382, 333 382, 333 382"/></svg><figcaption>In short: four levers lower the cost of a token, and none of them changes the price of the GPU. The prefill times are measured on a small model. The rest is arithmetic and simulation for Llama 3.1 8B on H100s.</figcaption></figure>

**Bigger batches** share each read of the weights: 4,524 µs per token alone, 114 µs at batch 64. **Fewer bits** make each read shorter, at [a price in quality](inference-quantization.md#quantization-a-cost-lever-with-a-quality-price). **Reused prefixes** skip prefill, if [the router](inference-routing-and-autoscaling.md#routing-across-replicas) finds the server that has them. **Fewer idle hours** are the job of [autoscaling](inference-routing-and-autoscaling.md#autoscaling-and-cold-starts).

<details>
<summary>Research notes: the output of the cost calculation</summary>

```text
6. COST PER MILLION TOKENS at the BF16 SLO operating point (GPU price is an ASSUMPTION; scale linearly)
   GPU busy 132 s for 3,922,012 prompt tokens and 1,002,160 decode tokens (the first token of each answer comes from its prefill)
   prompt tokens: 56 s -> 14.4 us each;  decode tokens: 76 s -> 75.4 us each (ratio 5.2x)
   $2.00/GPU-hour: $0.008 per 1M prompt tokens, $0.042 per 1M decode tokens (at the roofline, full utilisation)
   $3.00/GPU-hour: $0.012 per 1M prompt tokens, $0.063 per 1M decode tokens (at the roofline, full utilisation)
   $4.00/GPU-hour: $0.016 per 1M prompt tokens, $0.084 per 1M decode tokens (at the roofline, full utilisation)
   this simulated traffic at $2/GPU-hour, with the slow end of the run: $0.0206 per 1,000 requests
   GPU time of an average request, 1,000 prompt + 250 generated tokens (the prefill gives the first): 1,000 x 14.4 + 249 x 75.4 = 33,146 us,
      at $2/GPU-hour $0.0184 per 1,000 such requests
   at 50% average utilisation (traffic is not always at peak): costs x 2.0
   at 30% average utilisation (traffic is not always at peak): costs x 3.3
```

The sum for one request uses the unrounded costs per token. The GPU also made 3,600 first tokens during prefill, so it wrote 1,005,760 in all.

</details>

> [!TAKEAWAYS]
> - Memory: 53.5 GB are left for the KV cache of an 8B model in BF16, about 408,000 tokens. FP8 more than doubles that.
> - GPUs = peak traffic ÷ (0.7 × what one GPU holds on time), rounded up, plus a spare. For 100 requests per second: 6 in BF16, 3 in FP8.
> - These are best cases from a simulation. Replace the capacity of one GPU with your own measurement.
> - A token from a decode step cost 5.2 times a prompt token. Every such step reads the weights and all the notes again.
> - Four levers lower the price: bigger batches, fewer bits, reused prefixes and fewer idle hours.

## Check yourself

<details><summary>The traffic is 50 requests per second instead of 100. How many H100s in BF16, at 70% and with one spare?</summary>

50 ÷ (0.7 × 30) = 2.4, rounded up to 3, plus 1 spare: 4 GPUs. Half the traffic does not halve the bill, because of the rounding and the spare.

</details>

<details><summary>Answers take 16 s instead of 8 s. What does memory alone ask for?</summary>

By Little's law 1,600 requests are in flight, if each holds its cache for 16 s. With the same notes for each, that is 236 GB. 236 ÷ 53.5 = 4.4, so at least 5 GPUs.

</details>

<details><summary>Why can a bigger batch never make a generated token as cheap as a prompt token here?</summary>

The batch shares the read of the weights, but each request's own notes are read in every step. That part does not shrink.

</details>

**Next:** [What Breaks in LLM Serving, and How to See It](inference-what-breaks-in-production.md). A plan assumes a good day, and that page shows the bad ones.

## References

1. A. Agrawal et al. [*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*](https://arxiv.org/abs/2403.02310). OSDI 2024.
2. NVIDIA. [H100 Tensor Core GPU](https://www.nvidia.com/en-us/data-center/h100/) (SXM: 80 GB, 3.35 TB/s, 989 dense BF16 TFLOP/s).
3. Llama Team, Meta. [*The Llama 3 Herd of Models*](https://arxiv.org/abs/2407.21783), Table 3 (8B: 32 layers, width 4,096, 8 KV heads). 2024.
4. vLLM. [Optimization and tuning](https://docs.vllm.ai/en/latest/configuration/optimization/), and in the source the [cache config](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/cache.py) and the [engine defaults](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/engine/arg_utils.py).

