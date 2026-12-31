---
title: "How DeepSeek-V3 Was Trained on 2,048 GPUs"
description: "How DeepSeek-V3 was trained: 14.8T tokens on 2,048 GPUs, a schedule that hides network time, 8-bit numbers, and what the $5.576M covers."
date: 2026-11-10
tags: [deepseek, training, fp8, parallelism, llm]
series: "DeepSeek, From the Ground Up"
series_part: 7
motif: grid
accent: "#5b9cf5"
---

In December 2024, one small table in a technical report went round the world. It says that the full training of DeepSeek-V3 took **2.788 million GPU hours**. At $2 per hour, that is **$5.576M**. Headlines made it "the $6 million model".

The table is correct, and it is easy to misread. It counts one run on **2,048 GPUs** that read **14.8 trillion tokens** in less than two months. It does not count the years of work that made that run possible.

[The page on the V3 architecture](deepseek-2-the-v3-architecture.md) took the model apart: 671B parameters, of which 37B work on each token. This page is about the run that trained it. First we work out the bill by hand and test it against the laws of arithmetic. Then we follow the run itself: the data, the learning rate and the stretch to long inputs.

Two more pages finish the story. [The cluster and DualPipe](deepseek-dualpipe-and-the-training-cluster.md) shows how 2,048 GPUs shared one model. [FP8 training](deepseek-fp8-training.md) shows how most of the arithmetic ran on one-byte numbers.

<figure class="fig sketch"><svg viewBox="0 0 600 500" role="img" aria-label="The path of the page. One: the bill, worked by hand. Two: does the compute add up. Three: the data. Four: the learning rate and the batch. Five: the stretch to 128K tokens. Then two more pages: the cluster and DualPipe, and FP8 training."><circle class="sk-f2" cx="30" cy="40" r="20"/><path class="sk-l2" d="M23.7 20.9 C26.9 19.2, 31.8 18.8, 35.7 20.4 C39.6 21.9, 45 26.6, 47 30.4 C48.9 34.2, 48.4 39, 47.5 43 C46.7 47, 44.9 51.5, 41.9 54.5 C38.9 57.5, 33.7 60.7, 29.6 60.9 C25.5 61, 20.6 58.2, 17.5 55.4 C14.3 52.5, 11.1 48, 10.6 43.7 C10.1 39.3, 12.3 33.2, 14.5 29.4 C16.7 25.5, 21.9 22, 23.6 20.6 C25.4 19.2, 24.7 20.8, 24.9 21.2 M39 21.8 C42.3 23.6, 46.2 28.8, 47.6 32.9 C49 36.9, 48.5 41.9, 47.5 46 C46.5 50.1, 44.7 54.9, 41.6 57.3 C38.5 59.8, 33.2 61.5, 29 60.8 C24.8 60.2, 19 56.8, 16.3 53.4 C13.5 50, 13.1 44.8, 12.6 40.4 C12.2 36, 11.7 30.4, 13.7 27.1 C15.8 23.8, 20.7 21.2, 24.7 20.5 C28.7 19.7, 35.3 22.6, 37.7 22.8 C40.2 22.9, 39.4 20.9, 39.5 21.3"/><text class="sk-t sk-b" x="30" y="46.8" font-size="20" text-anchor="middle">1</text><text class="sk-t sk-b" x="66" y="35" font-size="22" text-anchor="start">The bill, worked by hand</text><text class="sk-t sk-cq" x="66" y="62" font-size="19.5" text-anchor="start">tokens, GPU hours, days, dollars</text><path class="sk-l0" d="M30.9 65.9 C29.5 69.2, 31.8 76.2, 29.6 95.3 M29.8 63 C30.2 74.6, 29.3 87.3, 30.4 92.9"/><path class="sk-l0" d="M29.9 94.3 C29.1 91.2, 26.9 89.7, 23.6 82.7 M30.1 94.1 C27.4 89.4, 25.1 85.3, 23.6 83.2"/><path class="sk-l0" d="M29.4 93.9 C30.8 92.5, 32.8 89.9, 35.9 83.6 M30.2 93.9 C31.1 91.3, 32.8 89.1, 36.4 83.1"/><circle class="sk-f2" cx="30" cy="116" r="20"/><path class="sk-l2" d="M23.9 97.1 C27.3 95.2, 31.9 95, 35.4 96.2 C39 97.4, 43 100.4, 45.3 104.3 C47.7 108.3, 49.8 115.2, 49.5 119.9 C49.3 124.6, 46.6 129.5, 43.7 132.5 C40.7 135.5, 35.8 138.1, 31.7 138 C27.6 137.9, 22.4 134.9, 19.1 132.1 C15.8 129.3, 12.6 125.6, 11.8 121.4 C11 117.2, 11.5 111, 14.3 106.7 C17.1 102.4, 25.4 97.2, 28.6 95.6 C31.8 93.9, 33.5 96.2, 33.4 96.6 M25.5 94.6 C29.2 93.2, 34.1 93.9, 37.9 96.3 C41.8 98.8, 47.1 104.9, 48.7 109.3 C50.4 113.8, 49.1 119.2, 47.8 123.3 C46.4 127.4, 43.8 131.3, 40.5 133.7 C37.3 136.2, 32.2 138.9, 28.3 138.1 C24.4 137.4, 19.8 133.1, 17.2 129.4 C14.6 125.7, 12.5 120.1, 12.5 115.9 C12.4 111.6, 14.5 107.4, 16.8 104.1 C19.1 100.7, 24.7 96.9, 26.3 95.6 C27.8 94.3, 26.2 96.3, 26.1 96.4"/><text class="sk-t sk-b" x="30" y="122.8" font-size="20" text-anchor="middle">2</text><text class="sk-t sk-b" x="66" y="111" font-size="22" text-anchor="start">Does the compute add up?</text><text class="sk-t sk-cq" x="66" y="138" font-size="19.5" text-anchor="start">a check from first principles</text><path class="sk-l0" d="M30.3 141.7 C27.6 146, 28.8 153.4, 30.5 168.6 M29.1 140.2 C30.4 148.5, 30.1 155.3, 30 170"/><path class="sk-l0" d="M29.7 170.2 C28.7 167.5, 27.7 166.2, 24 159.3 M29.8 169.8 C28.1 167.1, 26 163.5, 23.5 158.8"/><path class="sk-l0" d="M29.2 169.8 C32 167.1, 32 166.2, 36.3 158.7 M30 170.3 C31.7 166.9, 34.1 163.5, 37 158.7"/><circle class="sk-f1" cx="30" cy="192" r="20"/><path class="sk-l1" d="M22 173.1 C25.5 171.3, 31.2 172.8, 35.2 174.3 C39.1 175.7, 43.5 178.3, 45.8 181.6 C48.2 185, 49.8 190.1, 49.3 194.2 C48.9 198.4, 46.1 203.9, 43.2 206.6 C40.2 209.4, 35.7 210.6, 31.6 210.7 C27.5 210.8, 22.1 209.4, 18.6 207.1 C15.1 204.7, 12 200.4, 10.9 196.4 C9.8 192.4, 9.8 186.6, 12 182.9 C14.2 179.2, 21.5 176, 24.1 174.3 C26.7 172.5, 27.4 172.2, 27.4 172.3 M35.6 171.6 C39.7 172.5, 43.9 177.1, 46 180.4 C48.1 183.8, 48.4 187.4, 48.3 191.7 C48.1 196, 48 203, 45.3 206.1 C42.7 209.2, 36.8 209.9, 32.3 210.2 C27.8 210.5, 21.7 210.3, 18.5 208.1 C15.3 206, 14.1 201.4, 13.3 197.4 C12.4 193.3, 11.8 187.7, 13.3 183.8 C14.9 179.8, 18.8 175.4, 22.5 173.5 C26.1 171.7, 33 172.8, 35.2 172.7 C37.4 172.5, 36 172.1, 35.9 172.4"/><text class="sk-t sk-b" x="30" y="198.8" font-size="20" text-anchor="middle">3</text><text class="sk-t sk-b" x="66" y="187" font-size="22" text-anchor="start">The data</text><text class="sk-t sk-cq" x="66" y="214" font-size="19.5" text-anchor="start">14.8 trillion tokens</text><path class="sk-l0" d="M29.7 217.6 C30.9 222.7, 31 226.2, 31.4 246.3 M30.7 215.2 C29.8 226.3, 30.2 237.5, 29.7 244.9"/><path class="sk-l0" d="M29.4 246.2 C28.1 243.7, 26.7 241, 22.7 234.3 M30.4 246.2 C27.4 241.9, 24.9 237.9, 23.4 235.2"/><path class="sk-l0" d="M30.6 245.7 C31.4 243.3, 32.6 241.1, 36.6 235.3 M29.7 245.9 C32.9 241.5, 35.3 237.2, 36.9 235.1"/><circle class="sk-f1" cx="30" cy="268" r="20"/><path class="sk-l1" d="M22.3 249.4 C25.5 247.5, 31.3 247, 34.9 248 C38.5 249, 41.8 252.1, 44.1 255.6 C46.5 259, 49.3 264.4, 49.1 268.9 C48.8 273.3, 45.6 279.2, 42.7 282.3 C39.7 285.5, 35.3 287.1, 31.6 287.7 C27.8 288.3, 23.5 288.2, 20.3 286 C17.1 283.7, 13.6 278.4, 12.2 274.1 C10.8 269.9, 9.6 264.7, 11.8 260.3 C14 255.9, 22.5 250, 25.3 247.9 C28 245.8, 28.6 247.4, 28.4 247.9 M22 250.9 C25.4 249.2, 30.3 249, 34.4 249.8 C38.4 250.6, 44.1 252.4, 46.5 255.9 C48.9 259.3, 49.5 266.1, 48.9 270.7 C48.3 275.3, 45.8 280.3, 42.9 283.5 C40 286.7, 35.3 289.6, 31.6 289.8 C27.8 289.9, 23.8 287.4, 20.4 284.6 C17.1 281.8, 12.9 277, 11.7 272.9 C10.5 268.7, 11.7 263.4, 13.2 259.4 C14.6 255.4, 18.8 250.2, 20.4 248.7 C22 247.3, 22.2 250.2, 22.5 250.7"/><text class="sk-t sk-b" x="30" y="274.8" font-size="20" text-anchor="middle">4</text><text class="sk-t sk-b" x="66" y="263" font-size="22" text-anchor="start">The schedule</text><text class="sk-t sk-cq" x="66" y="290" font-size="19.5" text-anchor="start">learning rate and batch size</text><path class="sk-l0" d="M29.1 293.4 C29.7 299.4, 28.8 303.3, 27.9 324 M30 292.3 C29.9 298, 31 305.5, 29.3 322.1"/><path class="sk-l0" d="M29.2 322.1 C29.1 319.9, 27.4 317.4, 23 311 M30.1 321.8 C28.1 318.8, 26.7 316.1, 23.2 310.8"/><path class="sk-l0" d="M30.3 321.7 C30.9 319.6, 33.3 317.5, 36.9 310.3 M30.3 322.3 C32.1 319.3, 34 316.1, 36.8 310.7"/><circle class="sk-f1" cx="30" cy="344" r="20"/><path class="sk-l1" d="M20.4 325.7 C23.8 323.6, 30.6 323, 34.6 324 C38.7 324.9, 42.3 328.4, 44.6 331.7 C47 334.9, 48.9 339, 48.8 343.4 C48.8 347.8, 46.8 354.4, 44.3 357.9 C41.8 361.5, 37.8 363.9, 33.7 364.7 C29.6 365.5, 23.5 365.2, 19.8 362.7 C16.1 360.2, 12.7 354.2, 11.4 349.7 C10 345.2, 9.6 339.9, 11.7 335.6 C13.8 331.3, 21 325.9, 23.7 323.9 C26.5 322, 28 323.6, 28.2 323.8 M28.7 323.7 C32.7 323.1, 40.3 324.4, 43.5 327.2 C46.7 330, 47.6 335.9, 47.9 340.6 C48.1 345.3, 47 351.6, 44.9 355.5 C42.9 359.3, 38.9 362.5, 35.5 363.9 C32.1 365.3, 28 365.3, 24.6 363.8 C21.2 362.3, 17.3 358.7, 14.9 354.8 C12.6 350.8, 10.2 344.5, 10.6 340.2 C11 335.9, 14.3 332.1, 17.4 329 C20.5 325.9, 27.2 322.6, 29.1 321.5 C31 320.5, 28.6 321.8, 28.9 322.5"/><text class="sk-t sk-b" x="30" y="350.8" font-size="20" text-anchor="middle">5</text><text class="sk-t sk-b" x="66" y="339" font-size="22" text-anchor="start">The long context</text><text class="sk-t sk-cq" x="66" y="366" font-size="19.5" text-anchor="start">from 4K to 128K tokens</text><path class="sk-l0 sk-dash" d="M9.4 398.5 C125.3 399.3, 242.4 398.6, 589.5 397.7 M9.8 397.7 C191 400.2, 372 400.3, 589.6 397.6"/><text class="sk-t sk-b" x="10" y="430" font-size="21" text-anchor="start">the next two pages</text><path class="sk-f0" d="M22 444L282 444Q294 444 294 456L294 478Q294 490 282 490L22 490Q10 490 10 478L10 456Q10 444 22 444Z"/><path class="sk-l0" d="M23.3 444.1 C74 447.5, 127.8 447.2, 282.1 445.6 M21.8 444.5 C109.7 442.1, 195.7 441.9, 281.6 444.7 M282 444 C289.3 442.3, 294.3 447.4, 292.6 457 M280.6 444.8 C287.8 444.3, 293.7 446, 292.7 454.4 M295.1 455.2 C295.5 461.8, 295.8 468.8, 295.2 479.6 M293.5 457.1 C294.7 461.8, 294.9 466.6, 294.1 478.9 M294 478 C293.6 487.3, 289.8 489.6, 282.9 490.9 M292.8 475.9 C295.1 488.5, 291.2 489.4, 283.8 490.4 M280.9 491.6 C180.6 489.6, 78 489.7, 23.7 491.1 M281.1 490.6 C213.1 489.3, 143.3 489.2, 21.3 489.9 M22 490 C12.1 492.1, 11.5 486.7, 9.1 476.1 M22.3 489.6 C12.1 488, 10.7 488.5, 12.4 477.1 M9.1 479 C8.8 473.4, 8 467.3, 8.4 457.5 M9.1 477.2 C10.5 469.5, 9.4 462.9, 9.2 456.8 M10 456 C9.4 446.5, 15.3 442, 24.1 445.5 M9.7 458 C8.9 446.2, 14.7 442, 20.3 445.1 M22 444 C22 444, 22 444, 22 444 M22 444 C22 444, 22 444, 22 444"/><text class="sk-t" x="152" y="473.8" font-size="20" text-anchor="middle">the cluster and DualPipe</text><path class="sk-f0" d="M318 444L578 444Q590 444 590 456L590 478Q590 490 578 490L318 490Q306 490 306 478L306 456Q306 444 318 444Z"/><path class="sk-l0" d="M318.3 443.2 C371.5 443.5, 421.6 444.2, 579.2 444.2 M318.1 443.9 C410.7 443.5, 502 442.8, 577.9 444.5 M578 444 C588 446.1, 590.6 446.4, 589 458.2 M580.2 444.6 C585.2 446, 587.9 447.1, 589.2 453.7 M591.4 455.8 C589.4 463.3, 590.4 470.4, 589.5 479.6 M590.5 455 C589.4 465.1, 589.8 473, 590.9 478 M590 478 C591.6 485.7, 585.3 491.8, 579 488.4 M588.7 478.2 C588.4 485.1, 584.3 488.5, 576.9 489.7 M579.2 488.8 C521.9 489.9, 466.3 489.4, 319.7 491.5 M578.4 490.6 C500.2 488.4, 422.6 489.3, 318.3 490 M318 490 C308.7 490.2, 307.5 485.1, 303.9 480 M319.5 489.6 C308.6 492.3, 307.6 488.3, 304.8 479.8 M304.1 475.8 C307.2 472.4, 307.5 470.8, 304.8 458 M305.9 477.9 C307 471.8, 307 466.8, 307 455.5 M306 456 C305.8 447.1, 307.9 442.7, 317.5 443 M306.2 457.3 C304.8 450.1, 309 444.6, 319.8 442.9 M318 444 C318 444, 318 444, 318 444 M318 444 C318 444, 318 444, 318 444"/><text class="sk-t" x="448" y="473.8" font-size="20" text-anchor="middle">FP8 training</text></svg><figcaption>The path of this page. The first two stops are about the number in the headlines. The next three follow the run from the data to a 128K-token window. The two boxes at the bottom are the two pages that come after this one.</figcaption></figure>

> [!TIP] The whole idea in one minute
> V3 was pre-trained on **14.8T tokens** on **2,048 NVIDIA H800** GPUs. The H800 is a version of the H100 with slower links between GPUs. The run took **2.788M GPU hours**. The $5.576M is that number times an assumed rental price of $2. It leaves out research and test runs, and it does not say what DeepSeek really spent on machines, people and data.
>
> Three ideas kept the run small. DeepSeek cut the model into **16 pipeline stages** and spread the experts of each layer over **64 GPUs**. It never split one matrix across GPUs. A schedule called **DualPipe** lets the GPU compute while the network moves data. And most matrix products ran in **FP8**, an 8-bit number format, with one scale for each small group of numbers.

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="The four stages of training DeepSeek-V3 and their share of the 2,788K H800 GPU hours."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">DeepSeek-V3, from random weights to a chat model</text><rect class="box-1" x="20.0" y="44.0" width="155.0" height="104.0" rx="10"/><text class="t-note" x="97.5" y="68.0" text-anchor="middle">Pre-training</text><text class="t-tick" x="97.5" y="92.0" text-anchor="middle">14.8T tokens</text><text class="t-tick" x="97.5" y="112.0" text-anchor="middle">4K-token sequences</text><text class="t-strong t-tick" x="97.5" y="134.0" text-anchor="middle">2,664K GPU hours</text><line class="edge" x1="177.0" y1="96.0" x2="193.0" y2="96.0" marker-end="url(#ah)"/><rect class="box-3" x="195.0" y="44.0" width="155.0" height="104.0" rx="10"/><text class="t-note" x="272.5" y="68.0" text-anchor="middle">Context, phase 1</text><text class="t-tick" x="272.5" y="92.0" text-anchor="middle">62.9B tokens</text><text class="t-tick" x="272.5" y="112.0" text-anchor="middle">32K-token sequences</text><text class="t-strong t-tick" x="272.5" y="134.0" text-anchor="middle">1,000 steps</text><line class="edge" x1="352.0" y1="96.0" x2="368.0" y2="96.0" marker-end="url(#ah)"/><rect class="box-3" x="370.0" y="44.0" width="155.0" height="104.0" rx="10"/><text class="t-note" x="447.5" y="68.0" text-anchor="middle">Context, phase 2</text><text class="t-tick" x="447.5" y="92.0" text-anchor="middle">62.9B tokens</text><text class="t-tick" x="447.5" y="112.0" text-anchor="middle">128K-token sequences</text><text class="t-strong t-tick" x="447.5" y="134.0" text-anchor="middle">1,000 steps</text><line class="edge" x1="527.0" y1="96.0" x2="543.0" y2="96.0" marker-end="url(#ah)"/><rect class="box-2" x="545.0" y="44.0" width="155.0" height="104.0" rx="10"/><text class="t-note" x="622.5" y="68.0" text-anchor="middle">Post-training</text><text class="t-tick" x="622.5" y="92.0" text-anchor="middle">supervised, then</text><text class="t-tick" x="622.5" y="112.0" text-anchor="middle">reinforcement learning</text><text class="t-strong t-tick" x="622.5" y="134.0" text-anchor="middle">5K GPU hours</text><path class="drop" d="M195,154 V162 H525 V154"/><text class="t-tick t-strong" x="360.0" y="176.0" text-anchor="middle">both phases together: 119K GPU hours</text><text class="t-label" x="20.0" y="194.0" text-anchor="start">Share of the 2,788K GPU hours</text><g class="mark"><title>pre-training 95.6%</title><rect class="s1" x="20.0" y="204" width="649.8" height="24" rx="3"/></g><g class="mark"><title>context 4.3%</title><rect class="s3" x="669.8" y="204" width="29.0" height="24" rx="3"/></g><g class="mark"><title>post 0.2%</title><rect class="s2" x="698.8" y="204" width="2.0" height="24" rx="3"/></g><text class="t-tick" x="24.0" y="246.0" text-anchor="start">pre-training: 2,664K (95.6%)</text><text class="t-tick" x="700.0" y="246.0" text-anchor="end">context 119K (4.3%), post 5K (0.2%)</text><text class="t-muted" x="20.0" y="276.0" text-anchor="start">GPU hours from V3 report Table 1 (p.5). Token counts of the two phases: our arithmetic from p.23.</text></svg><figcaption>The whole training of DeepSeek-V3. Pre-training on 4K-token sequences takes 95.6% of the GPU hours. Two short phases then stretch the context to 32K and 128K tokens, and post-training takes only 5K GPU hours.</figcaption></figure>

Pre-training is next-token prediction with a cross-entropy loss. The [training overview](how-models-are-trained-today.md) on this site walks through that loop, so this page does not repeat it.

## The bill, worked by hand

> [!DEFINITION] GPU hour
> One GPU that runs for one hour. It is a unit of work, like a person-day. Eight GPUs that run for three hours use 8 × 3 = 24 GPU hours. So do 24 GPUs that run for one hour.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · Table 1 and §1 · page 5
> [![Table 1: training costs in H800 GPU hours, pre-training 2664K, context extension 119K, post-training 5K, total 2788K, and in USD 5.328M, 0.238M, 0.01M and 5.576M, assuming 2 dollars per GPU hour](/img/deepseek/papers/p3-cost.png)](/img/deepseek/papers/p3-cost.png)
> [![The cost paragraph on page 5, with 180K H800 GPU hours, 3.7 days on our cluster with 2048 H800 GPUs, and excluding the costs associated with prior research and ablation experiments highlighted](/img/deepseek/papers/p3-cost-text.png)](/img/deepseek/papers/p3-cost-text.png)
>
> **What it says:** each trillion tokens takes "180K H800 GPU hours, i.e., 3.7 days on our cluster with 2048 H800 GPUs". Pre-training costs 2,664K GPU hours, context extension 119K and post-training 5K, so 2.788M in total. At "$2 per GPU hour", that is $5.576M. The costs "include only the official training of DeepSeek-V3, excluding the costs associated with prior research and ablation experiments on architectures, algorithms, or data".
>
> **What it means:**
>
> The table is GPU hours, priced as if rented. It is a valuation, not a bill that somebody paid. The number answers one narrow question: what would the final run cost on rented H800s at $2 per hour?
>
> The last sentence is the important one, and many headlines dropped it. The design of V3 came out of many smaller test runs: MLA or not, how many experts, FP8 or BF16. None of that work is in the $5.576M.

Four small equations turn tokens into dollars. Each one is a multiplication or a division, and you can check every line with a phone calculator.

### From tokens to GPU hours

The report gives a rate: how much GPU work one trillion tokens needs. Work is the rate times the amount.

$$
H = r \times D
$$

$$H$$ is the GPU hours. $$r$$ is the rate, in GPU hours for each trillion tokens. $$D$$ is the number of training tokens, in trillions.

A small example first. Say a small model needs 10 GPU hours for each trillion tokens, and you train it on 3 trillion. Then $$H = 10 \times 3 = 30$$ GPU hours.

Now V3. The report gives $$r$$ = 180K GPU hours and $$D$$ = 14.8:

$$
H = 180\text{K} \times 14.8 = 2{,}664\text{K GPU hours}
$$

That is the pre-training row of the table. Add the two other rows to get the total: 2,664K + 119K + 5K = **2,788K GPU hours**.

<figure class="fig sketch"><svg viewBox="0 0 600 430" role="img" aria-label="Three bars of GPU hours, drawn to scale. Pre-training: 2,664K. Context extension: 119K. Post-training: 5K. Together 2,788K GPU hours. Times an assumed 2 dollars, that is 5.576 million dollars."><text class="sk-t sk-b" x="14" y="30" font-size="22" text-anchor="start">GPU hours, to scale</text><text class="sk-t sk-cq" x="586" y="30" font-size="20" text-anchor="end">95.6% is pre-training</text><path class="sk-f1" d="M26 46L542 46Q554 46 554 58L554 84Q554 96 542 96L26 96Q14 96 14 84L14 58Q14 46 26 46Z"/><path class="sk-l1" d="M25.1 45.4 C130 47.6, 232.5 47.5, 541.3 45.4 M25.8 45.9 C205.9 48.5, 386.9 48.5, 542 45.7 M542 46 C549.1 44.6, 553.7 49.7, 554.5 59.7 M542.7 46.6 C552.4 45.5, 554.5 49.7, 554.7 60.2 M554 59.9 C554.6 67.9, 555.2 74.2, 553.6 86 M553.3 58.1 C553.1 65.5, 554.4 71.2, 554.4 84.9 M554 84 C552.6 91.7, 549.1 95.9, 540.7 98.2 M555.3 84.6 C552.9 90.7, 547.5 97, 539.7 93.7 M542.1 95.8 C354 98, 164.6 97.3, 26.9 96.5 M541.6 96.4 C417.2 95.2, 291.9 95.3, 26.4 95.9 M26 96 C19.6 97.8, 16 91.5, 12.3 82.6 M27.5 94.3 C18.5 98.1, 13 93.1, 16.3 85.2 M13.6 85.7 C16.1 73.6, 15.7 68.7, 14.4 59.3 M13.5 82.9 C13.4 73.6, 13.9 65, 14.3 58.6 M14 58 C14.7 51.7, 18.5 44.4, 27.3 44 M14.8 59.6 C15.5 49.3, 18.8 46.8, 27.6 47.7 M26 46 C26 46, 26 46, 26 46 M26 46 C26 46, 26 46, 26 46"/><text class="sk-t sk-b" x="284" y="77.8" font-size="20" text-anchor="middle">pre-training: 2,664K</text><path class="sk-f1" d="M20 116L32 116Q38 116 38 122L38 160Q38 166 32 166L20 166Q14 166 14 160L14 122Q14 116 20 116Z"/><path class="sk-l1" d="M20.6 117.1 C22 115.4, 25.8 116, 31.8 116.8 M19.9 115.4 C24.8 115.6, 28.7 116.6, 32.2 115.4 M32 116 C37.8 114.1, 38 116.7, 38.9 120.5 M31.8 116.4 C34.8 117.2, 36.8 118.7, 39.1 123.4 M38.3 120.1 C36.6 131.6, 37.9 140.7, 36 162 M38.3 122.3 C38.1 130.8, 37.4 137.8, 37 159.9 M38 160 C38.7 162, 34.6 168.1, 30.8 165.7 M39.1 158.5 C39.3 164.3, 35.7 166.1, 31.9 168 M31.2 166.2 C27.5 165.9, 22.2 166.9, 21.3 167 M32.3 166.6 C29.1 166.4, 24.8 166.1, 20 166 M20 166 C18.1 165.9, 16 161.9, 15.5 158.1 M18.3 164.4 C16.9 167.3, 13.9 164.9, 12.6 158.8 M12.6 158.5 C14 149.7, 14.8 137.1, 14.8 123.8 M14.2 159.5 C13.9 149, 13.2 138.9, 13.9 121.2 M14 122 C15.1 115.8, 17.6 115.1, 18.6 115.9 M15.2 122.9 C15.4 116.1, 15.1 114.4, 20 115.5 M20 116 C20 116, 20 116, 20 116 M20 116 C20 116, 20 116, 20 116"/><text class="sk-t" x="50" y="148" font-size="20" text-anchor="start">context extension: 119K</text><path class="sk-f1" d="M15 186L17 186Q18 186 18 187L18 235Q18 236 17 236L15 236Q14 236 14 235L14 187Q14 186 15 186Z"/><path class="sk-l1" d="M15 186.1 C15.5 185.8, 15.7 186.1, 17.1 185.9 M15 186 C15.8 185.9, 16.7 186, 17.1 186.1 M17 186 C17.8 188, 18.3 188.4, 19.3 186.7 M16 186.1 C17.9 183.9, 20.1 188.1, 19.6 187.7 M18.6 185.7 C19.1 203.9, 16.7 223.2, 18.8 237 M17 187.5 C18.1 205.2, 17.6 223.8, 17.9 233.9 M18 235 C16.3 236.5, 15.8 235.8, 15.9 237.6 M19 235.8 C16.6 237.6, 19.5 235.2, 19.1 237.3 M17.1 236.1 C16.5 235.9, 16.1 236, 15.2 235.8 M17 236.1 C16.5 235.9, 15.8 236, 14.9 236 M15 236 C12.6 234, 16 236.3, 14.4 237 M14.4 234.4 C15.7 236.5, 14.8 236.4, 14.1 236.5 M15.9 234.7 C11.7 221.8, 13.7 211.7, 15.2 184.9 M14.9 235.2 C14.5 216.2, 14.8 197.6, 13.5 187.1 M14 187 C15.5 184.7, 12.5 185.8, 15.4 187.8 M15.7 187.2 C15.2 188.3, 16.8 187.1, 13.4 188.2 M15 186 C15 186, 15 186, 15 186 M15 186 C15 186, 15 186, 15 186"/><text class="sk-t" x="30" y="218" font-size="20" text-anchor="start">post-training: 5K</text><path class="sk-l0 sk-thick" d="M13.4 257.8 C127.9 261.7, 243 261.2, 585.1 258.8 M14.2 257.8 C135.9 259.7, 258.2 259.8, 585.6 258.2"/><text class="sk-t" x="14" y="294" font-size="21" text-anchor="start">total</text><text class="sk-t sk-b" x="300" y="294" font-size="22" text-anchor="middle">2,788K GPU hours</text><path class="sk-f1" d="M26 322L168 322Q180 322 180 334L180 372Q180 384 168 384L26 384Q14 384 14 372L14 334Q14 322 26 322Z"/><path class="sk-l1" d="M27.6 320.5 C54.9 322.4, 84.8 322.6, 167.2 322.3 M27 323 C60.3 321.6, 93.7 321.3, 167.6 322.3 M168 322 C177.1 323, 180.8 326.1, 182 336 M169.7 321.7 C174 323.3, 178.6 324.7, 182.5 333.1 M181.2 333.8 C180.3 343.7, 179.3 352.9, 181.9 373.9 M181 334.8 C180.4 344.7, 180.2 355.6, 179.3 371.2 M180 372 C177.9 382, 177.7 383.8, 167.2 384.9 M180.7 373 C178.3 380.1, 177.1 386.4, 169.4 384 M166.4 382.6 C129 387.5, 95.7 386.7, 28.2 382.8 M168.9 385 C113.1 385.1, 59.6 384.1, 25.3 384.3 M26 384 C17.4 382.5, 15.9 381.7, 12 372.9 M27.7 382.6 C20.2 382.9, 11.7 380.3, 11.8 373.8 M13.9 374 C13 357.4, 13 343.7, 16 332.9 M14.2 371.2 C13.5 364.7, 13.6 355.8, 14.8 333.7 M14 334 C12 325.5, 18.2 323.2, 25.5 323.2 M12.1 332.8 C14.9 325.6, 17.1 323.3, 26.3 319.7 M26 322 C26 322, 26 322, 26 322 M26 322 C26 322, 26 322, 26 322"/><text class="sk-t sk-b" x="97" y="347" font-size="20" text-anchor="middle">2,788,000</text><text class="sk-t sk-cq" x="97" y="372.6" font-size="19.5" text-anchor="middle">measured</text><text class="sk-t sk-b" x="204" y="362" font-size="30" text-anchor="middle">×</text><path class="sk-f2" d="M240 322L326 322Q338 322 338 334L338 372Q338 384 326 384L240 384Q228 384 228 372L228 334Q228 322 240 322Z"/><path class="sk-l2 sk-dash" d="M240.3 323.7 C255.2 322.6, 273.6 324, 326.5 320.6 M239.1 322.2 C262.3 322.6, 284.1 321.7, 326 322 M326 322 C333.4 322.5, 339.1 325.1, 336 332.8 M326.8 321.4 C333.5 320, 340 325.8, 335.9 332.3 M339.5 334.4 C336.2 347.3, 336 363.1, 338.3 373.9 M337.8 335 C338.5 342.8, 338.5 351.7, 338.2 372.4 M338 372 C337.9 380.4, 335.2 386, 325.3 382.4 M338.6 370.9 C338.6 381.7, 332.3 385.4, 324.5 383.3 M327.2 383.5 C303.1 384.9, 279.4 383.2, 242.2 383.3 M326.3 384.9 C306.8 383.7, 288.2 384.1, 240.6 384.4 M240 384 C231.9 384.9, 229.9 380.1, 229.2 372.4 M238.5 382.6 C229.6 382.1, 226.6 380.1, 227.2 371.5 M226.9 370.8 C229.3 357, 226.1 344.1, 225.9 333.4 M228.9 371.9 C227.1 360.9, 228.2 347.4, 228.4 334.5 M228 334 C226.4 326.1, 233.3 323.9, 241.3 320.7 M226.6 332 C228.8 324.4, 234.5 320.9, 238.7 322.4 M240 322 C240 322, 240 322, 240 322 M240 322 C240 322, 240 322, 240 322"/><text class="sk-t sk-b" x="283" y="347" font-size="20" text-anchor="middle">$2</text><text class="sk-t sk-cq" x="283" y="372.6" font-size="19.5" text-anchor="middle">assumed</text><text class="sk-t sk-b" x="362" y="362" font-size="30" text-anchor="middle">=</text><path class="sk-f3" d="M398 322L574 322Q586 322 586 334L586 372Q586 384 574 384L398 384Q386 384 386 372L386 334Q386 322 398 322Z"/><path class="sk-l3 sk-hatch" d="M389 324.9 C389 324.9, 389 324.9, 389 324.9 M389 324.9 C389 324.9, 389 324.9, 389 324.9 M389.8 340.1 C391.6 334.1, 394.1 331.5, 402.3 326 M388.6 338.4 C391.7 335, 394.2 331.2, 401.4 324.3 M387.8 354.3 C399.1 342.1, 405.7 336.5, 413.8 326 M388.4 351.6 C394.7 344.8, 401.9 337.1, 412 323.9 M388.7 364.2 C399.7 351.9, 413.1 339.1, 423.8 326 M390 366 C400.6 353.6, 410.8 341.1, 424.9 324.9 M388.7 380.3 C406.5 360.8, 422.4 340.8, 436.4 325.9 M388.3 378.6 C403.7 365.5, 415.8 349, 436.4 324.2 M401.4 378.8 C417 363.5, 431.6 344.7, 447.3 323.2 M399.3 381 C416.4 361.5, 433.7 340.4, 449 325.7 M411.4 382.6 C421.5 367.5, 435.8 353, 460.1 324.8 M411.7 380.9 C424.8 365.9, 437.2 350.9, 460.5 324.7 M423.8 380.1 C436.3 368.5, 446 358.2, 471.4 326.1 M424.4 381.2 C435.2 370.2, 445.6 357.8, 473.5 325.8 M434.1 381.3 C450.9 365.3, 465.4 351.7, 485.7 326.5 M436.5 381.2 C451.5 362.2, 467.4 345, 484 325.5 M449.1 379.2 C466.4 360.1, 481.7 340, 494.9 326 M446.7 381.2 C466.5 359.9, 485.9 338.8, 495.8 326 M457.9 381.2 C473.4 366, 489 346.8, 509.5 323.9 M460.4 381.3 C476.9 361.6, 491.7 344.8, 509.2 325.5 M472.7 380.8 C482.6 365.4, 497.5 350.7, 521.5 324.1 M472.1 381.5 C488.7 361.2, 505.8 340.8, 520.8 324.9 M483.4 380.1 C494.1 369.4, 505.5 358.4, 531.3 324.9 M483.4 381.9 C501.6 361.2, 519.7 339.7, 533 325.2 M495.9 380.7 C505 370.9, 518 357.4, 544.8 324.8 M495 380.2 C511.9 362.4, 526.2 346, 544.9 325.1 M505.3 379.1 C526.5 357.6, 544.2 337, 556.9 325 M507.7 380.4 C521.2 365.1, 536.9 349.6, 554.7 325 M517.2 379.1 C533.4 369.2, 542.8 353.1, 565.6 327 M518.9 380.7 C539.2 359.2, 557.1 337.9, 567.4 325 M532.3 380 C549 363.6, 564.1 343.5, 578.5 325.6 M532 381.2 C545.3 364.4, 560.1 347.8, 580.1 324 M542.9 383.3 C553.6 368, 561.4 356, 583.2 333.7 M542.1 382.4 C552.7 370.6, 560.8 358.2, 583.5 334.1 M556.1 381.6 C564.8 370.1, 570.8 362, 583.5 346.6 M555.3 381.7 C561.7 374.6, 568.7 366.4, 584.2 347.9 M568.6 382.2 C569 379, 573.7 373.3, 582.3 359.9 M567.7 380.6 C571.4 375.6, 574.9 371, 582.8 362.4 M578.3 381.9 C580.6 380.1, 580.7 378.6, 583.9 375.2 M578.9 381.2 C579.8 380, 580.8 378.3, 583.4 375.5"/><path class="sk-l3" d="M395.8 321.4 C434.9 320.5, 466.4 324.3, 572.8 321.4 M397.9 322.8 C449.7 324.7, 503.5 324.7, 575 321.5 M574 322 C582.4 321.5, 587.7 327.5, 584.8 335.2 M573.1 321 C584.3 323.5, 584.5 327.8, 584.8 335.9 M588.1 335.6 C584.5 343.8, 585.8 348.7, 587.4 373.9 M585.6 333.1 C585.6 346.6, 585.9 359.2, 585.6 372.7 M586 372 C585.5 381.5, 582.3 386, 573.5 386.2 M586.3 371.1 C586.3 379.9, 579.5 383.6, 571.9 381.9 M572.1 385.2 C515.7 383.8, 456.9 384.7, 400.1 384.3 M573.1 384.9 C523.7 386, 474.2 384.6, 398.9 384.7 M398 384 C391 385.5, 387.8 381.2, 384.9 371.4 M398.8 382.8 C388.5 385.6, 386.5 379.7, 388.1 371.8 M387.3 373.2 C388.5 360.7, 387.7 353.6, 384.7 334.4 M386.1 370.9 C386.3 358.7, 385.1 345.6, 385.5 334.1 M386 334 C385.2 327.2, 388.9 321, 398.4 320.1 M385.4 335 C386.5 327.1, 389.1 321.2, 398.6 322.9 M398 322 C398 322, 398 322, 398 322 M398 322 C398 322, 398 322, 398 322"/><text class="sk-t sk-b" x="486" y="361.2" font-size="24" text-anchor="middle">$5.576M</text><text class="sk-t" x="300" y="416" font-size="20" text-anchor="middle">Change the $2 and only the last box changes.</text></svg><figcaption>In short: three rows of GPU hours, drawn to scale. Pre-training is 95.6% of the work. The dollars are the total times an assumed $2.</figcaption></figure>

### From GPU hours to days

GPU hours say how much work was done, not how long it took. Divide the work by the number of GPUs and you get hours on the clock. Divide by 24 and you get days.

$$
\text{days} = \frac{H}{G \times 24}
$$

$$G$$ is the number of GPUs that work at the same time. The example from the definition: 24 GPU hours on 8 GPUs is $$24 / 8 = 3$$ hours.

For V3, $$G$$ = 2,048. One trillion tokens takes $$180{,}000 / (2{,}048 \times 24) = 3.66$$ days, which the report rounds to 3.7. The whole of pre-training takes $$2{,}664{,}000 / (2{,}048 \times 24) = 54.2$$ days. That matches "less than two months". Our script checks every row:

```
4. The cost paragraph (V3 p.5), checked
   180K GPU hours per trillion tokens x 14.8 = 2,664K GPU hours (paper: 2,664K)
   180K GPU hours / 2,048 GPUs / 24 = 3.66 days per trillion tokens (paper: 3.7)
   pre-training        2,664K GPU hours =  54.2 days on 2,048 GPUs = $5.328M at $2/hour
   context extension     119K GPU hours =   2.4 days on 2,048 GPUs = $0.238M at $2/hour
   post-training           5K GPU hours =   0.1 days on 2,048 GPUs = $0.010M at $2/hour
   total               2,788K GPU hours =  56.7 days on 2,048 GPUs = $5.576M at $2/hour
```

The days assume that all 2,048 GPUs worked on this run the whole time. The report states the 3.7 days in the same way.

### From GPU hours to dollars

The last step is the only one with a guess in it.

$$
\text{cost} = H \times p
$$

$$p$$ is the price of one GPU hour. With the small example, 30 GPU hours at $2 cost $60. For V3:

$$
\text{cost} = 2{,}788{,}000 \times \$2 = \$5{,}576{,}000
$$

The GPU hours are a measurement. The $2 is an assumption that the report states openly: "assuming the rental price of H800 is $2 per GPU hour". If you think the fair price is $1, the total is $2.788M. At $4, it is $11.152M. The equation stays the same, and the number of GPU hours does not move.

### The same rate, turned round

A rate of 180K GPU hours for each trillion tokens is hard to picture. Turn it over, and it says how many tokens one GPU reads in one hour.

$$
\text{tokens for each GPU hour} = \frac{10^{12}}{r}
$$

In the small example, $$10^{12} / 10$$ gives 100 billion tokens for each GPU hour. For V3 the result is far smaller, because the model is far larger:

```
4b. The rate, turned round (DERIVED from "180K GPU hours per trillion tokens")
   tokens per GPU hour: 1e12 / 180,000 = 5,555,556
   tokens per GPU second: 5,555,556 / 3,600 = 1,543
   whole cluster: 2,048 x 1,543.21 = 3,160,494 tokens per second, or 273.1B a day
   one full step of 62,914,560 tokens: 19.9 seconds
   at $2 per GPU hour: $0.36 per million tokens, $360,000 per trillion tokens
```

So the run trained on about **1,543 tokens** each second for every GPU. That is a share, not a trip: no single GPU holds the whole model, so each token visits many GPUs. The whole cluster read about 3.16 million tokens a second. One step at the full batch held about 63 million tokens, so it took about 20 seconds. At the assumed price, a million training tokens cost $0.36.

These lines are our arithmetic, but DeepSeek later published a measurement to test them. Table 4 of its hardware paper (Zhao et al., page 10) times V3 training on 2,048 GPUs. It lists **19.926 seconds** for a step and **272.8B tokens** a day. We derived 19.9 seconds and 273.1B.

### What the number counts, and what it does not

> [!DEFINITION] Ablation
> A test run that removes or changes one part of a design to see if the part matters. A lab runs many of them, at smaller scale, before the final run.

The report excludes "prior research and ablation experiments" in so many words. V3 needed many of them. The FP8 test runs on models of 16B and 230B parameters, on [the FP8 page](deepseek-fp8-training.md), are two examples.

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="The training cost counts only GPU hours of the final run at a rental price; research, hardware, staff and data work are not in it."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">What the $5.576M covers, and what it does not</text><rect class="box-1" x="20.0" y="44.0" width="330.0" height="230.0" rx="12"/><text class="t-note" x="185.0" y="68.0" text-anchor="middle">Counted (V3 report Table 1)</text><text class="t-tick" x="36.0" y="98.0" text-anchor="start">the final pre-training run: 2,664K h</text><text class="t-tick" x="36.0" y="124.0" text-anchor="start">context extension: 119K h</text><text class="t-tick" x="36.0" y="150.0" text-anchor="start">post-training of V3: 5K h</text><text class="t-tick" x="36.0" y="176.0" text-anchor="start">priced at an assumed $2 per</text><text class="t-tick" x="36.0" y="202.0" text-anchor="start">H800 GPU hour (a rental rate)</text><text class="t-strong t-tick" x="185.0" y="258.0" text-anchor="middle">= 2,788K GPU hours</text><rect class="box-ghost" x="370.0" y="44.0" width="330.0" height="230.0" rx="12"/><text class="t-note" x="535.0" y="68.0" text-anchor="middle">Not counted</text><text class="t-tick" x="386.0" y="98.0" text-anchor="start">research and ablation runs (stated)</text><text class="t-tick" x="386.0" y="122.0" text-anchor="start">collecting and cleaning the data</text><text class="t-tick" x="386.0" y="146.0" text-anchor="start">the salaries of the researchers</text><text class="t-tick" x="386.0" y="170.0" text-anchor="start">what DeepSeek paid for its GPUs</text><text class="t-tick" x="386.0" y="194.0" text-anchor="start">the internal R1 model that made</text><text class="t-tick" x="386.0" y="218.0" text-anchor="start">V3's reasoning training data</text><text class="t-tick" x="386.0" y="242.0" text-anchor="start">failed or restarted runs, if any</text><text class="t-muted" x="20.0" y="294.0" text-anchor="start">Left: what the paper states. Right: the paper names the first item; the rest are our reading.</text></svg><figcaption>What the $5.576M counts and what it does not. Only the GPU hours of the final run, at an assumed rental price, are inside. The paper names research and ablations as excluded. The other items on the right are our reading. A rental price can include power, cooling and wear, but the report gives no breakdown of the $2.</figcaption></figure>

Two more things are outside, and they are less obvious. First, V3's reasoning training data came from "an internal DeepSeek-R1 model" (report, pages 28 and 29). The cost of that model is not in the 5K post-training hours. Second, the R1 paper later gave its own cost: $294K for R1-Zero and R1 on top of the V3 base. [The page on R1](deepseek-4-r1-and-reasoning-by-rl.md) covers that number and what it excludes.

> [!WARNING] Third-party estimates are not DeepSeek's numbers
> The analysts at SemiAnalysis (31 January 2025) estimated that DeepSeek has access to about 50,000 Hopper GPUs and server spending of about $1.6B. These are **estimates by an outside firm**, not confirmed by DeepSeek. The hardware is also shared with other work, so the estimates are not a training cost either. Dario Amodei, the head of a competing lab, wrote in January 2025 that V3 was "an expected point on an ongoing cost reduction curve". Both are opinions about the context. Neither changes what the table measures.

So the honest reading is narrow. The table says what the final run would cost on rented H800s at $2 an hour. The next section asks if 2.788M GPU hours is a believable amount of work for this model.

## Does the compute add up?

The bill rests on one measured number, the GPU hours. Can we check 2,664K GPU hours from first principles? There is a well-known rule of thumb for the arithmetic of training.

Every parameter that a token touches does one multiply and one add in the forward pass. Those are 2 floating-point operations (**FLOPs**). The backward pass does about twice the forward work: one product for the gradient of the input, one for the gradient of the weight. So each parameter costs about 6 FLOPs for each token.

$$
C \approx 6 \, N \, D
$$

$$C$$ is the total compute in FLOPs. $$N$$ is the number of parameters each token uses. For a mixture-of-experts model that is the **active** parameters, not the total. $$D$$ is the number of training tokens. The rule ignores attention's own arithmetic, which grows with sequence length, and some small extras.

A tiny example: a dense model of 1B parameters on 1B tokens needs about $$6 \times 10^9 \times 10^9 = 6 \times 10^{18}$$ FLOPs. For V3, with 37B active parameters and 14.8T tokens:

$$
C \approx 6 \times 37 \times 10^{9} \times 14.8 \times 10^{12} \approx 3.3 \times 10^{24} \text{ FLOPs}
$$

The ISCA paper gives a more careful number: about 250 GFLOPs for each token at sequence length 4,096, which includes attention. That gives $$250 \times 10^{9} \times 14.8 \times 10^{12} = 3.7 \times 10^{24}$$ FLOPs.

> [!PAPER] Zhao et al. (2025), Insights into DeepSeek-V3 · Table 2 · page 4
> [![Table 2 of the ISCA paper: training cost per token at sequence length 4096, DeepSeek-V2 MoE 155 GFLOPS per token, DeepSeek-V3 MoE 250, Qwen-72B dense 394, LLaMA-405B dense 2448, with V3 highlighted](/img/deepseek/papers/p3-isca-flops.png)](/img/deepseek/papers/p3-isca-flops.png)
>
> **What it says:** at "sequence length of 4096", training costs "250 GFLOPS/Token" for V3 with 671B parameters, against 394 for the dense Qwen-72B and 2,448 for the dense LLaMA-405B.
>
> **What it means:**
>
> 6 × 37B is 222 GFLOPs, so the extra 28 is roughly attention and the other parts our rule skips. The comparison is the point of the table. V3 has nine times the parameters of Qwen-72B, yet each token costs less to train. That is the mixture-of-experts bargain from [the architecture page](deepseek-2-the-v3-architecture.md), measured in FLOPs.

Now divide by the time. The speed each GPU must reach is

$$
\text{speed} = \frac{C}{H \times 3{,}600}
$$

$$H$$ is the GPU hours of pre-training, and 3,600 turns hours into seconds. With the tiny example on 100 GPU hours: $$6 \times 10^{18} / 360{,}000 = 1.7 \times 10^{13}$$ FLOPs a second, or 17 TFLOPS. For V3, 2,664K GPU hours is $$9.59 \times 10^{9}$$ GPU-seconds:

```
5. Compute estimate (pre-training only)
   6 x N x D = 6 x 37e9 x 14.8e12 = 3.286e+24 FLOPs
   ISCA paper, 250 GFLOPs per token x 14.8e12 = 3.700e+24 FLOPs
   GPU-seconds: 2,664,000 x 3,600 = 9.5904e+09
   6ND : 343 TFLOPS per GPU on average = 35% of dense BF16 peak (990), 17% of dense FP8 peak (1979)
   ISCA: 386 TFLOPS per GPU on average = 39% of dense BF16 peak (990), 19% of dense FP8 peak (1979)
```

So each GPU did about 340 to 390 trillion useful operations a second, averaged over the run. The peaks come from NVIDIA's H100 SXM page, which lists 1,979 BF16 and 3,958 FP8 TFLOPS "with sparsity"; dense is half. We assume the H800 has the same Tensor Cores, because the ISCA paper says it is "similar to the H100" apart from FP64 and NVLink.

Is 19% of the FP8 peak low? Not for this job. Attention, normalisation, the gate and the output head run in BF16 or FP32. Scaling and moving subtotals take time. A part of each GPU drives the network and does no arithmetic. And real models never reach the peak.

DeepSeek's own measurement agrees. The same Table 4 lists **385 TFLOPS** for each GPU, or 38.94% of the BF16 peak. That counts only the half of the attention scores that a left-to-right model needs. Our line from the 250 GFLOPs figure gives 386 TFLOPS and 39%.

Epoch AI, a research group, ran the 6ND sum in January 2025 and put the use of the GPUs at "around 23%". Its share looks higher than our 17% only because it assumed the slower PCIe card, with a peak of $$1.5 \times 10^{15}$$ FP8 operations a second. The hardware paper says that DeepSeek uses the SXM version.

The useful conclusion is the reverse one: the claimed GPU hours are physically reasonable. They need no hidden extra compute, and they are not so small that they need a miracle.

> [!WARNING] This check has error bars
> 6ND is an approximation, and the 250 GFLOPs and the 385 TFLOPS both come from DeepSeek. The numbers fit together, and they fit the hardware. No outsider has measured the run.

## The data: 14.8 trillion tokens

DeepSeek says little about its data, but what it says is specific. The report changes three things compared with V2: more maths and code, more languages, and less repetition.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §4.1 · pages 21 and 22
> [![The opening of section 4.1 on page 21, with enhancing the ratio of mathematical and programming samples and expanding multilingual coverage highlighted](/img/deepseek/papers/p3-data.png)](/img/deepseek/papers/p3-data.png)
> [![Page 22: the rest of the data paragraph, the FIM paragraph with the PSM format and the tokenizer paragraph, with do not incorporate cross-sample attention masking, 14.8T high-quality and diverse, the FIM rate of 0.1, Byte-level BPE and 128K tokens highlighted](/img/deepseek/papers/p3-data2.png)](/img/deepseek/papers/p3-data2.png)
>
> **What it says:** the corpus raises "the ratio of mathematical and programming samples" and widens languages beyond English and Chinese. Documents are packed together, but the authors "do not incorporate cross-sample attention masking". The corpus holds "14.8T high-quality and diverse tokens". Fill-in-the-middle is "applied at a rate of 0.1". The tokenizer is "Byte-level BPE" with "128K tokens".
>
> **What it means:**
>
> A training sequence is 4,096 tokens long, but most documents are shorter. So the pipeline packs several documents end to end into one sequence, like suitcases in a car boot. Without a mask, a token at the start of document two can still look back at document one. DeepSeek accepts that small leak. V4 changed its mind: its report says it now masks between documents.
>
> The report gives no table of sources and no percentages. It does not say how many tokens are code or maths, or how often a document repeats. We know the direction of the changes, not their size.

> [!DEFINITION] Fill-in-the-middle (FIM)
> A way to teach a left-to-right model to fill a gap. Cut a document into prefix, middle and suffix, then reorder it as prefix, suffix, middle, with special marker tokens. The model still only predicts the next token, but now it learns to write a middle that fits both sides. Code editors need exactly this.

<figure class="fig"><svg viewBox="0 0 720 250" role="img" aria-label="A small code file split into prefix, middle and suffix, then reordered as prefix, suffix, middle with special tokens."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Fill-in-the-middle: one document, cut in three and reordered (PSM)</text><text class="t-label" x="20.0" y="56.0" text-anchor="start">Original file</text><rect class="box-1" x="20.0" y="66.0" width="230.0" height="32.0" rx="6"/><text class="t-mono" x="135.0" y="86.5" text-anchor="middle">def area(r):</text><rect class="box-2" x="254.0" y="66.0" width="230.0" height="32.0" rx="6"/><text class="t-mono" x="369.0" y="86.5" text-anchor="middle">return 3.14159 * r * r</text><rect class="box-3" x="488.0" y="66.0" width="212.0" height="32.0" rx="6"/><text class="t-mono" x="594.0" y="86.5" text-anchor="middle"># end of file</text><text class="t-tick" x="135.0" y="116.0" text-anchor="middle">prefix</text><text class="t-tick" x="369.0" y="116.0" text-anchor="middle">middle</text><text class="t-tick" x="594.0" y="116.0" text-anchor="middle">suffix</text><text class="t-label" x="20.0" y="150.0" text-anchor="start">What the model reads in training (10% of documents)</text><rect class="box" x="20.0" y="160.0" width="104.0" height="32.0" rx="6"/><text class="t-tick" x="72.0" y="180.5" text-anchor="middle">&lt;|fim_begin|&gt;</text><rect class="box-1" x="128.0" y="160.0" width="104.0" height="32.0" rx="6"/><text class="t-tick" x="180.0" y="180.5" text-anchor="middle">def area(r):</text><rect class="box" x="236.0" y="160.0" width="96.0" height="32.0" rx="6"/><text class="t-tick" x="284.0" y="180.5" text-anchor="middle">&lt;|fim_hole|&gt;</text><rect class="box-3" x="336.0" y="160.0" width="104.0" height="32.0" rx="6"/><text class="t-tick" x="388.0" y="180.5" text-anchor="middle"># end of file</text><rect class="box" x="444.0" y="160.0" width="92.0" height="32.0" rx="6"/><text class="t-tick" x="490.0" y="180.5" text-anchor="middle">&lt;|fim_end|&gt;</text><rect class="box-2" x="540.0" y="160.0" width="112.0" height="32.0" rx="6"/><text class="t-tick" x="596.0" y="180.5" text-anchor="middle">return 3.14...</text><rect class="box" x="656.0" y="160.0" width="60.0" height="32.0" rx="6"/><text class="t-tick" x="686.0" y="180.5" text-anchor="middle">&lt;|eos|&gt;</text><text class="t-tick" x="20.0" y="222.0" text-anchor="start">The middle comes last, so plain next-token prediction learns to write it from both sides.</text><text class="t-muted" x="20.0" y="242.0" text-anchor="start">Format and rate from V3 report §4.1 (p.22); our own example file.</text></svg><figcaption>Fill-in-the-middle in the PSM order of the V3 report. The file is cut in three, and the middle moves to the end, so ordinary next-token training learns to complete a gap. V3 does this to 10% of documents.</figcaption></figure>

The tokenizer paragraph hides a small fix. Some new tokens join punctuation with a line break. That compresses text, but a prompt that ends without a line break then looks unusual to the model. So during training, DeepSeek randomly splits some joined tokens back into two, and the model learns both forms.

<details><summary>Research notes: what the R1 paper later added about the data</summary>

The Nature version of the R1 paper (arXiv 2501.12948 v2, Supplementary A.1, page 13) adds a disclosure about the V3 base: "we exclusively use plain web pages and e-books, without incorporating any synthetic data." It then admits that "some web pages contain a significant number of OpenAI-model-generated answers", so the base model may learn from other models indirectly. The same document gives the knowledge cutoff of V3-Base as July 2024 and describes 10-gram decontamination that removed about six million potential maths texts (page 40). None of this is in the V3 report itself.

</details>

## The schedule: learning rate and batch size

A training run does not use one learning rate from start to end. V3's starts with a short warm-up of 2,000 steps. Then come four parts, which the report gives in tokens.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §4.2 · pages 22 and 23
> [![The training hyper-parameters paragraph on page 22, with the warm-up to 2.2e-4 in 2K steps, the constant rate until 10T tokens, the cosine decay to 2.2e-5 in 4.3T tokens and the final 500B tokens highlighted](/img/deepseek/papers/p3-lr.png)](/img/deepseek/papers/p3-lr.png)
> [![Page 23: the batch size grows from 3072 to 15360 in the first 469B tokens, and routed experts are spread over 64 GPUs on 8 nodes, highlighted](/img/deepseek/papers/p3-batch.png)](/img/deepseek/papers/p3-batch.png)
>
> **What it says:** the learning rate rises "linearly" from 0 to 2.2 × 10⁻⁴ "during the first 2K steps". It stays constant "until the model consumes 10T" tokens, then decays to 2.2 × 10⁻⁵ "in 4.3T tokens, following a cosine decay curve". The "final 500B tokens" use 2.2 × 10⁻⁵ for 333B tokens, then 7.3 × 10⁻⁶ for 167B. The "batch size is gradually increased from 3072 to 15360 in the training of the first 469B tokens".
>
> **What it means:**
>
> Think of learning to park a car. At first you make big turns of the wheel, because you are far from the spot. Near the end you make tiny corrections. A learning rate schedule does the same.
>
> The long flat part covers two thirds of the run. The cosine part slowly brakes. The last two small steps are the final, careful touches.
>
> The batch ramp follows the same logic from the other side. Early on, the weights are bad and almost any batch points in a useful direction, so small, cheap batches are enough. Later, the useful signal is subtle and noisy, and a bigger batch averages away more noise. The report does not say how the batch grows: in steps or in a straight line.

The cosine part has a standard formula. The report names the curve but does not print it, so this is the usual form:

$$
\eta(t) = \eta_{\min} + \frac{1}{2}\left(\eta_{\max} - \eta_{\min}\right)\left(1 + \cos\frac{\pi t}{T_{d}}\right)
$$

Here $$\eta(t)$$ is the learning rate after $$t$$ tokens of the decay phase. $$\eta_{\max} = 2.2 \times 10^{-4}$$ is where it starts and $$\eta_{\min} = 2.2 \times 10^{-5}$$ is where it ends. $$T_d = 4.3\text{T}$$ is the length of the decay. At $$t = 0$$ the cosine is 1 and $$\eta = \eta_{\max}$$; at $$t = T_d$$ it is $$-1$$ and $$\eta = \eta_{\min}$$.

Check the middle by hand. At $$t = T_d / 2$$ the cosine is 0, so $$\eta = 2.2 \times 10^{-5} + 0.5 \times 1.98 \times 10^{-4} = 1.21 \times 10^{-4}$$. Our script prints the same value at 12.15T tokens. The four parts, with the warm-up inside the first, also add up: 10 + 4.3 + 0.333 + 0.167 = 14.8T tokens.

<figure class="fig"><svg viewBox="0 0 720 340" role="img" aria-label="Left: the learning rate holds at 2.2e-4 until 10T tokens, falls along a cosine to 2.2e-5 by 14.3T, then steps to 7.3e-6. Right: the batch grows from 3,072 to 15,360 sequences over the first 469B tokens."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Learning rate and batch size during pre-training</text><line class="grid" x1="70.0" y1="286.0" x2="430.0" y2="286.0"/><text class="t-tick" x="64.0" y="290.0" text-anchor="end">0.0</text><line class="grid" x1="70.0" y1="240.2" x2="430.0" y2="240.2"/><text class="t-tick" x="64.0" y="244.2" text-anchor="end">0.5</text><line class="grid" x1="70.0" y1="194.3" x2="430.0" y2="194.3"/><text class="t-tick" x="64.0" y="198.3" text-anchor="end">1.0</text><line class="grid" x1="70.0" y1="148.5" x2="430.0" y2="148.5"/><text class="t-tick" x="64.0" y="152.5" text-anchor="end">1.5</text><line class="grid" x1="70.0" y1="102.7" x2="430.0" y2="102.7"/><text class="t-tick" x="64.0" y="106.7" text-anchor="end">2.0</text><text class="t-tick" x="70.0" y="304.0" text-anchor="middle">0T</text><text class="t-tick" x="191.6" y="304.0" text-anchor="middle">5T</text><text class="t-tick" x="313.2" y="304.0" text-anchor="middle">10T</text><text class="t-tick" x="430.0" y="304.0" text-anchor="middle">14.8T</text><line class="axis" x1="70.0" y1="286.0" x2="430.0" y2="286.0"/><polyline class="l1" points="70.0,286.0 70.7,84.3 71.2,84.3 72.4,84.3 73.6,84.3 74.9,84.3 76.1,84.3 77.3,84.3 78.5,84.3 79.7,84.3 80.9,84.3 82.2,84.3 83.4,84.3 84.6,84.3 85.8,84.3 87.0,84.3 88.2,84.3 89.5,84.3 90.7,84.3 91.9,84.3 93.1,84.3 94.3,84.3 95.5,84.3 96.8,84.3 98.0,84.3 99.2,84.3 100.4,84.3 101.6,84.3 102.8,84.3 104.1,84.3 105.3,84.3 106.5,84.3 107.7,84.3 108.9,84.3 110.1,84.3 111.4,84.3 112.6,84.3 113.8,84.3 115.0,84.3 116.2,84.3 117.4,84.3 118.6,84.3 119.9,84.3 121.1,84.3 122.3,84.3 123.5,84.3 124.7,84.3 125.9,84.3 127.2,84.3 128.4,84.3 129.6,84.3 130.8,84.3 132.0,84.3 133.2,84.3 134.5,84.3 135.7,84.3 136.9,84.3 138.1,84.3 139.3,84.3 140.5,84.3 141.8,84.3 143.0,84.3 144.2,84.3 145.4,84.3 146.6,84.3 147.8,84.3 149.1,84.3 150.3,84.3 151.5,84.3 152.7,84.3 153.9,84.3 155.1,84.3 156.4,84.3 157.6,84.3 158.8,84.3 160.0,84.3 161.2,84.3 162.4,84.3 163.6,84.3 164.9,84.3 166.1,84.3 167.3,84.3 168.5,84.3 169.7,84.3 170.9,84.3 172.2,84.3 173.4,84.3 174.6,84.3 175.8,84.3 177.0,84.3 178.2,84.3 179.5,84.3 180.7,84.3 181.9,84.3 183.1,84.3 184.3,84.3 185.5,84.3 186.8,84.3 188.0,84.3 189.2,84.3 190.4,84.3 191.6,84.3 192.8,84.3 194.1,84.3 195.3,84.3 196.5,84.3 197.7,84.3 198.9,84.3 200.1,84.3 201.4,84.3 202.6,84.3 203.8,84.3 205.0,84.3 206.2,84.3 207.4,84.3 208.6,84.3 209.9,84.3 211.1,84.3 212.3,84.3 213.5,84.3 214.7,84.3 215.9,84.3 217.2,84.3 218.4,84.3 219.6,84.3 220.8,84.3 222.0,84.3 223.2,84.3 224.5,84.3 225.7,84.3 226.9,84.3 228.1,84.3 229.3,84.3 230.5,84.3 231.8,84.3 233.0,84.3 234.2,84.3 235.4,84.3 236.6,84.3 237.8,84.3 239.1,84.3 240.3,84.3 241.5,84.3 242.7,84.3 243.9,84.3 245.1,84.3 246.4,84.3 247.6,84.3 248.8,84.3 250.0,84.3 251.2,84.3 252.4,84.3 253.6,84.3 254.9,84.3 256.1,84.3 257.3,84.3 258.5,84.3 259.7,84.3 260.9,84.3 262.2,84.3 263.4,84.3 264.6,84.3 265.8,84.3 267.0,84.3 268.2,84.3 269.5,84.3 270.7,84.3 271.9,84.3 273.1,84.3 274.3,84.3 275.5,84.3 276.8,84.3 278.0,84.3 279.2,84.3 280.4,84.3 281.6,84.3 282.8,84.3 284.1,84.3 285.3,84.3 286.5,84.3 287.7,84.3 288.9,84.3 290.1,84.3 291.4,84.3 292.6,84.3 293.8,84.3 295.0,84.3 296.2,84.3 297.4,84.3 298.6,84.3 299.9,84.3 301.1,84.3 302.3,84.3 303.5,84.3 304.7,84.3 305.9,84.3 307.2,84.3 308.4,84.3 309.6,84.3 310.8,84.3 312.0,84.3 313.2,84.3 314.5,84.4 315.7,84.6 316.9,84.9 318.1,85.3 319.3,85.8 320.5,86.5 321.8,87.3 323.0,88.2 324.2,89.2 325.4,90.3 326.6,91.6 327.8,92.9 329.1,94.4 330.3,95.9 331.5,97.6 332.7,99.4 333.9,101.3 335.1,103.3 336.4,105.3 337.6,107.5 338.8,109.8 340.0,112.1 341.2,114.5 342.4,117.0 343.6,119.6 344.9,122.3 346.1,125.0 347.3,127.8 348.5,130.7 349.7,133.6 350.9,136.6 352.2,139.6 353.4,142.7 354.6,145.8 355.8,148.9 357.0,152.1 358.2,155.4 359.5,158.6 360.7,161.9 361.9,165.2 363.1,168.5 364.3,171.8 365.5,175.1 366.8,178.4 368.0,181.7 369.2,185.0 370.4,188.3 371.6,191.6 372.8,194.8 374.1,198.0 375.3,201.2 376.5,204.4 377.7,207.5 378.9,210.6 380.1,213.6 381.4,216.6 382.6,219.5 383.8,222.4 385.0,225.2 386.2,227.9 387.4,230.5 388.6,233.1 389.9,235.6 391.1,238.1 392.3,240.4 393.5,242.7 394.7,244.8 395.9,246.9 397.2,248.9 398.4,250.8 399.6,252.5 400.8,254.2 402.0,255.8 403.2,257.3 404.5,258.6 405.7,259.8 406.9,261.0 408.1,262.0 409.3,262.9 410.5,263.7 411.8,264.3 413.0,264.9 414.2,265.3 415.4,265.6 416.6,265.8 417.8,265.8 419.1,265.8 420.3,265.8 421.5,265.8 422.7,265.8 423.9,265.8 425.1,265.8 426.4,279.3 427.6,279.3 428.8,279.3 430.0,279.3"/><text class="t-tick" x="20.0" y="56.0" text-anchor="start">learning rate (x 10⁻⁴)</text><text class="t-tick" x="250.0" y="324.0" text-anchor="middle">tokens seen</text><text class="t-tick" x="191.6" y="76.3" text-anchor="middle">constant 2.2 x 10⁻⁴ (after 2,000 warm-up steps)</text><text class="t-tick" x="366.8" y="157.7" text-anchor="start">cosine</text><text class="t-tick" x="400.0" y="267.4" text-anchor="end">0.22, then 0.073</text><line class="grid" x1="500.0" y1="286.0" x2="700.0" y2="286.0"/><text class="t-tick" x="494.0" y="290.0" text-anchor="end">0</text><line class="grid" x1="500.0" y1="217.2" x2="700.0" y2="217.2"/><text class="t-tick" x="494.0" y="221.2" text-anchor="end">5,000</text><line class="grid" x1="500.0" y1="148.5" x2="700.0" y2="148.5"/><text class="t-tick" x="494.0" y="152.5" text-anchor="end">10,000</text><line class="grid" x1="500.0" y1="74.8" x2="700.0" y2="74.8"/><text class="t-tick" x="494.0" y="78.8" text-anchor="end">15,360</text><text class="t-tick" x="500.0" y="304.0" text-anchor="middle">0B</text><text class="t-tick" x="566.7" y="304.0" text-anchor="middle">200B</text><text class="t-tick" x="656.3" y="304.0" text-anchor="middle">469B</text><text class="t-tick" x="700.0" y="304.0" text-anchor="middle">600B</text><line class="axis" x1="500.0" y1="286.0" x2="700.0" y2="286.0"/><polyline class="l2" points="500.0,243.8 503.3,240.2 506.7,236.6 510.0,233.0 513.3,229.3 516.7,225.7 520.0,222.1 523.3,218.5 526.7,214.9 530.0,211.3 533.3,207.7 536.7,204.1 540.0,200.5 543.3,196.9 546.7,193.3 550.0,189.7 553.3,186.1 556.7,182.5 560.0,178.9 563.3,175.3 566.7,171.7 570.0,168.1 573.3,164.5 576.7,160.9 580.0,157.3 583.3,153.7 586.7,150.1 590.0,146.5 593.3,142.9 596.7,139.3 600.0,135.7 603.3,132.1 606.7,128.5 610.0,124.9 613.3,121.3 616.7,117.7 620.0,114.1 623.3,110.5 626.7,106.9 630.0,103.3 633.3,99.7 636.7,96.1 640.0,92.5 643.3,88.8 646.7,85.2 650.0,81.6 653.3,78.0 656.7,74.8 660.0,74.8 663.3,74.8 666.7,74.8 670.0,74.8 673.3,74.8 676.7,74.8 680.0,74.8 683.3,74.8 686.7,74.8 690.0,74.8 693.3,74.8 696.7,74.8 700.0,74.8"/><text class="t-tick" x="450.0" y="56.0" text-anchor="start">sequences per step</text><text class="t-tick" x="600.0" y="324.0" text-anchor="middle">tokens seen (first 600B)</text><text class="t-muted" x="593.3" y="162.2" text-anchor="start">ramp shape not given;</text><text class="t-muted" x="593.3" y="178.2" text-anchor="start">drawn straight</text></svg><figcaption>The two schedules of V3's pre-training, drawn from the numbers on pages 22 and 23. The warm-up of 2,000 steps is only about 0.2% of the run, so it looks like a vertical line. The learning rate then stays flat until 10T tokens and brakes along a cosine. The batch grows five times over the first 469B tokens; the report does not give the shape of that ramp.</figcaption></figure>

How many steps did the run take? The report does not say, but the batch sizes let us estimate it. One step reads a batch of sequences, so

$$
\text{tokens in a step} = \text{batch size} \times \text{sequence length}, \qquad \text{steps} = \frac{\text{tokens}}{\text{tokens in a step}}
$$

A small example: a batch of 2 sequences of 4 tokens is 8 tokens in a step, so 80 tokens take 10 steps. At V3's full batch, a step holds $$15{,}360 \times 4{,}096 = 62{,}914{,}560$$ tokens. The 14.331T tokens after the ramp take $$14.331 \times 10^{12} / 62{,}914{,}560 = 227{,}785$$ steps. The ramp needs one more formula, because the batch changes while the tokens go by. Assume that it grows in a straight line with the tokens read (the report does not say):

$$
\text{steps in the ramp} = \frac{D_r}{L \, (b_1 - b_0)} \, \ln\frac{b_1}{b_0}
$$

$$D_r$$ is the tokens in the ramp and $$L$$ is the sequence length. $$b_0$$ and $$b_1$$ are the first and last batch sizes, and $$\ln$$ is the natural logarithm. The logarithm is there because small batches use up more steps for each token than large ones. A small case: 80 tokens, sequences of 4, and a batch that grows from 1 to 2 give $$80 / (4 \times 1) \times 0.693 = 13.9$$ steps. That lies between the 20 steps of batch 1 and the 10 of batch 2.

For V3, $$\ln(15{,}360 / 3{,}072) = \ln 5 = 1.609$$, so the ramp takes $$469 \times 10^{9} / (4{,}096 \times 12{,}288) \times 1.609 = 14{,}997$$ steps. That gives about **243,000 steps** for the whole run.

```
2. Tokens per optimizer step
   start: 3,072 x 4,096 = 12,582,912 tokens   full: 15,360 x 4,096 = 62,914,560 tokens
   steps in the 469B-token ramp (linear ramp assumed): 14,997
   steps after the ramp: (14.8T - 469B) / 62,914,560 = 227,785
   total: about 242,782 steps
```

The same paragraph sets the other knobs. AdamW with $$\beta_1 = 0.9$$, $$\beta_2 = 0.95$$ and weight decay 0.1, gradient clipping at 1.0, initial weights with standard deviation 0.006. Two knobs from [the architecture page](deepseek-2-the-v3-architecture.md) also change during the run. The multi-token prediction loss weight drops from 0.3 to 0.1 after 10T tokens. The bias update speed of the aux-loss-free balancer is 0.001 until 14.3T tokens, then 0. So the balancing biases stop moving for the last 500B tokens.

## Stretching the context to 128K tokens

Pre-training used 4K-token sequences, because attention costs grow with sequence length. A chat model must read much longer inputs. So after pre-training, DeepSeek ran two short phases on longer sequences.

A model trained at 4K positions has never seen the RoPE angles of position 100,000 ([the architecture page](deepseek-2-the-v3-architecture.md) explains RoPE).

> [!DEFINITION] YaRN
> A recipe to stretch RoPE to longer inputs. It slows down the rotations, so long positions map to angles the model already knows. It treats the slow and fast parts of the rotation differently, and scales attention up a little to keep it sharp. A short training phase then lets the model adapt.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §4.3 · page 23
> [![Section 4.3 on page 23, with two additional training phases each comprising 1000 steps, from 4K to 32K and then to 128K, 32K with batch size 1920 and 128K with batch size 480 highlighted](/img/deepseek/papers/p3-yarn.png)](/img/deepseek/papers/p3-yarn.png)
>
> **What it says:** after pre-training, DeepSeek applies YaRN and runs "two additional training phases, each comprising 1000 steps", growing the window "from 4K to 32K and then to 128K". Phase 1 uses "32K, and the batch size is 1920". Phase 2 uses 128K, and "the batch size is reduced to 480". The report says YaRN is applied to the decoupled RoPE key, with scale $$s = 40$$, and the learning rate is $$7.3 \times 10^{-6}$$ in both phases.
>
> **What it means:**
>
> Look at the two batch sizes. Four times longer sequences, four times fewer of them. So each step holds the same number of tokens: $$1{,}920 \times 32{,}768$$ and $$480 \times 131{,}072$$ are both about 62.9M. Each phase reads about 62.9B tokens, less than half a percent of pre-training.
>
> The decoupled key ties back to MLA on [the architecture page](deepseek-2-the-v3-architecture.md). In MLA, position lives in a small separate part of 64 numbers. The query has such a part and the key has one. Both rotate, and the released code gives both the same stretched angles. The rest of the query and the key does not rotate, so it needs no stretching. The learning rate is the final one of pre-training, so the model changes gently.

A long input spreads attention over many more tokens, so each score counts for less. YaRN makes up for that with one fixed factor that makes the scores larger. The report gives it as

$$
\sqrt{t} = 0.1 \ln s + 1
$$

$$s$$ is the scale of the stretch, which DeepSeek sets to 40. $$\ln$$ is the natural logarithm. $$\sqrt{t}$$ is the factor that the query side and the key side each get. A check with a round number: for $$s = 1$$, no stretch, $$\ln 1 = 0$$ and the factor is exactly 1. For $$s = 40$$, $$\ln 40 = 3.689$$, so the factor is $$0.1 \times 3.689 + 1 = 1.369$$.

A score is a product of a query and a key, so the factor enters twice. The released inference code (`model.py`) multiplies every attention score by its square, $$1.369^2 = 1.874$$. It does so when the model is set up for a window longer than 4,096 tokens. The report does not say why $$s$$ is 40 and not 32, the ratio of 128K to 4K.

These two phases cost 119K GPU hours for about 126B tokens. With the first equation of this page turned round, that is $$119\text{K} / 0.1258 = 946\text{K}$$ GPU hours per trillion tokens, 5.3 times the pre-training rate. The report does not explain the gap. Our reading is that attention costs grow with the length of a sequence.

The V3.1 model card, months later, gives a useful cross-check. It says the 32K phase "has been increased 10-fold to 630B tokens" and the 128K phase "extended by 3.3x to 209B tokens". Our numbers give 10.0 and 3.32 times the V3 phases.

**That is the bill and the run.** The cost is GPU hours times an assumed price, for the final run only, and the hours fit the arithmetic of the model. The run itself is plain: one pass over 14.8T tokens with a long flat learning rate, then two short phases for long inputs.

> [!TAKEAWAYS]
> - The cost is **2.788M H800 GPU hours**, or **$5.576M** at an assumed $2 per hour. It excludes research and ablations, and it does not show data work, salaries or the R1 model that made V3's reasoning data.
> - The rate is 180K GPU hours for each trillion tokens. Turned round, one GPU trained on about **1,543 tokens a second**, and pre-training took **54.2 days** on 2,048 GPUs.
> - 6ND gives about **3.3 × 10²⁴** FLOPs, about 340 TFLOPS for each GPU over the run. DeepSeek's own measurement is **385 TFLOPS**, 39% of the BF16 peak.
> - The corpus has **14.8T tokens**, with more maths, code and languages than V2's. The report gives no table of sources.
> - After a warm-up of 2,000 steps, the learning rate held at **2.2 × 10⁻⁴** until 10T tokens. It fell along a cosine to 2.2 × 10⁻⁵, and ended at 7.3 × 10⁻⁶. The batch grew from 3,072 to **15,360** sequences, about 63M tokens in a step.
> - YaRN stretched the context from 4K to **128K** tokens in two phases of 1,000 steps, about 62.9B tokens each. Those phases cost 5.3 times more GPU hours for each token than pre-training.

**Next.** A bill this small needs a cluster that wastes little time. [The cluster and DualPipe](deepseek-dualpipe-and-the-training-cluster.md) shows the 2,048 GPUs and the plan that splits one model over them. It ends with the schedule that hides the network behind the compute.

## References

- DeepSeek-AI (2024). DeepSeek-V3 Technical Report. [arXiv 2412.19437](https://arxiv.org/abs/2412.19437)
- Zhao et al. (2025). Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures (ISCA 2025). [arXiv 2505.09343](https://arxiv.org/abs/2505.09343)
- DeepSeek-AI (2025). DeepSeek-R1 (the Nature version, for the data disclosure). [arXiv 2501.12948](https://arxiv.org/abs/2501.12948)
- Peng et al. (2023). YaRN: Efficient Context Window Extension of Large Language Models. [arXiv 2309.00071](https://arxiv.org/abs/2309.00071)
- DeepSeek-V3.1 model card: [huggingface.co/deepseek-ai/DeepSeek-V3.1](https://huggingface.co/deepseek-ai/DeepSeek-V3.1)
- DeepSeek-V3 inference code, `model.py`: [github.com/deepseek-ai/DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)
- NVIDIA H100 specifications: [nvidia.com/en-us/data-center/h100](https://www.nvidia.com/en-us/data-center/h100/)
- Third-party views: [SemiAnalysis, DeepSeek Debates](https://newsletter.semianalysis.com/p/deepseek-debates); [Dario Amodei, On DeepSeek and Export Controls](https://www.darioamodei.com/post/on-deepseek-and-export-controls); [Epoch AI, What went into training DeepSeek-R1?](https://epoch.ai/gradient-updates/what-went-into-training-deepseek-r1)
- Our scripts: `code/deepseek/part3_numbers.py`, `figs_part3.py`, `shots_part3.py`, `sketches_p3.mjs`

