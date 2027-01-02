---
title: "Running vLLM: Full Memory, Startup Log, Settings and Metrics"
description: "One command starts a vLLM server. What its loop does in each step, what happens when the blocks run out, how to compute the two startup lines by hand, and which settings and metrics to watch."
date: 2026-09-28
tags: [inference, vllm, llm]
series: "LLM Inference from the Ground Up"
series_part: 13
motif: blocks
accent: "#c4a1ff"
---

You start a vLLM server, and a long log runs over the screen. How many requests will it hold? What does it do when the memory is full? And which numbers tell you that it is in trouble?

First, a few ideas from the pages before. In **prefill**, the model reads the prompt and stores keys and values for each token, the **KV cache**. In **decode**, it uses them to write the answer, one token per step. The cache sits in [blocks](llm-inference-3-vllm.md) of a fixed number of tokens, taken from a **free pool**. The batch is [refilled at every step](inference-continuous-batching.md). Long prompts are read [in slices](inference-continuous-batching.md#chunked-prefill). Full blocks have [names](inference-sharing-kv-blocks.md), so a shared start is found again.

## The whole engine, in one loop

One short loop runs once for each step.

1. **Plan.** First come the running requests that need their next token, then slices of waiting prompts, within the token budget. Look up each new prompt's full blocks by name before taking new ones. If a waiting request does not fit, it stays in the queue. If a running request needs a block and none is free, **preempt** a running request, normally the newest: stop it and take its blocks back.
2. **Run.** Lay every scheduled token end to end in one batch, with each request's start, length and block table, and run the model once. The attention kernel reads and writes blocks through the tables.
3. **Tidy up.** Append each new token to its request. Finished requests give up their blocks. Those that no other request uses go to the free pool, and full ones keep their names for the prefix cache. Then loop.

<figure class="fig sketch"><svg viewBox="0 0 600 440" role="img" aria-label="The engine loop. Plan: every running answer first, then slices of new prompts. Run the model once. Tidy up: add the tokens and free the blocks of finished requests. Then plan again."><text class="sk-t sk-b" x="300" y="30" font-size="22" text-anchor="middle">one trip around the loop is one step</text><path class="sk-f0" d="M26 66L114 66Q126 66 126 78L126 142Q126 154 114 154L26 154Q14 154 14 142L14 78Q14 66 26 66Z"/><path class="sk-l0" d="M23.8 64.6 C45.5 66.8, 61.3 66.6, 112.3 64.6 M25.4 65.8 C55.7 66.8, 88.2 66.8, 113.9 65.2 M114 66 C121.1 64.6, 125.7 69.7, 126.5 79.7 M114.7 66.6 C124.4 65.5, 126.5 69.7, 126.7 80.2 M126 79.9 C126.8 99.6, 127.4 117.7, 125.6 144 M125.3 78.1 C124.7 95.7, 126 111.6, 126.4 142.9 M126 142 C124.6 149.7, 121.1 153.9, 112.7 156.2 M127.3 142.6 C124.9 148.7, 119.5 155, 111.7 151.7 M114.2 153.5 C82.9 155.4, 48.2 153.7, 28.2 155.3 M113 155 C93.1 153.6, 71 154, 27 153.8 M26 154 C19.6 155.8, 16 149.5, 12.3 140.6 M27.5 152.3 C18.5 156.1, 13 151.1, 16.3 143.2 M13.6 143.7 C16.1 119, 15.7 101.4, 14.4 79.3 M13.5 140.9 C13.1 117.6, 13.6 94.9, 14.3 78.6 M14 78 C14.7 71.7, 18.5 64.4, 27.3 64 M14.8 79.6 C15.5 69.3, 18.8 66.8, 27.6 67.7 M26 66 C26 66, 26 66, 26 66 M26 66 C26 66, 26 66, 26 66"/><text class="sk-t sk-b" x="70" y="104" font-size="20" text-anchor="middle">queue</text><text class="sk-t sk-cq" x="70" y="129.6" font-size="19.5" text-anchor="middle">new ones</text><path class="sk-l0" d="M130.9 111.9 C136.2 109, 145.3 109.9, 163.6 111.3 M129.8 109 C143.2 109.3, 154.9 110.8, 164.4 108.9"/><path class="sk-l0" d="M163.9 110.3 C162.2 110.7, 159.2 112.8, 153.2 116.5 M164.1 110.1 C159.6 112.4, 155.6 115.3, 153.2 117"/><path class="sk-l0" d="M163.4 109.9 C161.3 109.2, 159.7 107.5, 152.1 104 M164.2 109.9 C161.4 108.2, 159.2 106.9, 152.5 103.5"/><path class="sk-f4" d="M182 56L418 56Q430 56 430 68L430 152Q430 164 418 164L182 164Q170 164 170 152L170 68Q170 56 182 56Z"/><path class="sk-l4" d="M183.3 54.7 C229.7 56.1, 278.1 56.3, 417.3 56.3 M182.8 56.8 C238.2 54.9, 293.7 54.7, 417.6 56.3 M418 56 C427.1 57, 430.8 60.1, 432 70 M419.7 55.7 C424 57.3, 428.6 58.7, 432.5 67.1 M431.2 67.8 C429.8 88.2, 428.8 107.8, 431.9 153.9 M431 68.8 C430.9 91.5, 430.7 115.3, 429.3 151.2 M430 152 C427.9 162, 427.7 163.8, 417.2 164.9 M430.7 153 C428.3 160.1, 427.1 166.4, 419.4 164 M416.6 162.8 C355 168, 296.7 167.3, 183.8 163 M418.8 164.8 C327.4 165, 238.1 164.2, 181.4 164.3 M182 164 C173.4 162.5, 171.9 161.7, 168 152.9 M183.7 162.6 C176.2 162.9, 167.7 160.3, 167.8 153.8 M169.9 154 C169.2 120, 169.1 88.8, 172 66.9 M170.2 151.2 C169.9 135.1, 170.1 116.5, 170.8 67.7 M170 68 C168 59.5, 174.2 57.2, 181.5 57.2 M168.1 66.8 C170.9 59.6, 173.1 57.3, 182.3 53.7 M182 56 C182 56, 182 56, 182 56 M182 56 C182 56, 182 56, 182 56"/><text class="sk-t sk-b" x="300" y="89.3" font-size="22" text-anchor="middle">1  plan</text><text class="sk-t sk-cq" x="300" y="117.5" font-size="19.5" text-anchor="middle">running answers first,</text><text class="sk-t sk-cq" x="300" y="145.6" font-size="19.5" text-anchor="middle">then prompt slices</text><path class="sk-f2" d="M338 250L574 250Q586 250 586 262L586 334Q586 346 574 346L338 346Q326 346 326 334L326 262Q326 250 338 250Z"/><path class="sk-l2 sk-hatch" d="M329.1 252.9 C329.1 252.9, 329.1 252.9, 329.1 252.9 M329.1 252.9 C329.1 252.9, 329.1 252.9, 329.1 252.9 M327.5 264.8 C330.5 261, 334.8 259.8, 343 253.2 M330.2 267 C333.5 261.6, 338.7 256.7, 340.5 252.1 M327.4 278.6 C334.9 272.2, 344.1 262, 355.3 251.7 M328.3 280.6 C336.8 270.7, 347.6 260.1, 354.1 252.4 M329.9 293.9 C340.6 282.9, 348.6 271.9, 363.7 251.3 M329.3 293.7 C336.9 285.2, 346.7 273.2, 364.1 252.2 M329 310.1 C340.5 294.8, 351.5 278.9, 375.6 253.4 M328 307.4 C340.5 296.9, 350.9 282.9, 375.6 252.9 M327.9 322.7 C350.9 298.7, 374.6 273.5, 388 252.9 M329.8 321.1 C345.8 304.3, 360.2 286.1, 387.9 254.1 M330.7 336 C347.6 315.5, 363.2 294.6, 398.6 253.3 M328.7 335.8 C347.2 312.9, 366.7 291, 400.8 253 M335.8 342.3 C352.6 323.8, 368.8 304.2, 410.7 253.5 M333.9 343.8 C358.1 313.7, 383.8 286.1, 412.3 251.9 M346.6 343.1 C369.8 318.3, 393.7 291.2, 423.4 252.6 M344.7 344.1 C371.3 314.7, 398 284.8, 424 252.6 M357.7 342.2 C384.3 316.6, 408 287.9, 434.9 251.4 M357.5 344.8 C381.6 315.1, 407.5 286.6, 437.1 253.1 M367.7 343 C398.5 307.7, 429.7 276.8, 447.2 251.8 M368.7 343.2 C388.1 323.3, 405.9 301.8, 448.2 252.8 M380 345.3 C413.8 311.4, 442.3 273, 460.6 254 M382.4 342.6 C406.3 314.2, 432.7 285.2, 460.7 253.7 M393 345.4 C419.6 312.9, 445 279.8, 473.3 252 M392.6 343.9 C410 325.8, 426.1 308.3, 473.2 252.4 M405.5 344.6 C435.2 314.3, 459.1 281.1, 485.6 251.6 M404.5 344.2 C437.4 306.8, 467.6 270.1, 483.2 251.6 M415.5 345.5 C449.7 310, 480.8 274.6, 495.9 252.5 M416.7 343.9 C434.8 323.5, 451.2 304.4, 495.9 254.3 M428 344.2 C458 310.3, 486.6 275.1, 507.3 254.7 M429.7 343.7 C455.5 312.4, 483.3 279.9, 508.2 253.8 M442.6 343.3 C460 324.3, 481.6 297.9, 519.8 253 M440.2 343 C461.4 321, 482.8 297.6, 520.8 252.3 M451.5 344.3 C469.4 322.8, 488.3 304.4, 533.3 252.1 M454 343.4 C469.5 323.9, 486.6 305.3, 531.5 253.3 M466.3 343.7 C487.3 315, 514.2 285.9, 542.7 253.5 M466 343 C486.8 318.5, 510 292.7, 543.1 253.5 M477.1 342 C496.8 316.3, 520.4 294, 555.7 250.8 M476.5 344.1 C504.1 310.4, 532.3 278.7, 554.8 252 M486.9 345.3 C519.4 308.7, 547 273.2, 566.3 252.4 M489.6 343.3 C518.2 308.3, 550.8 272.3, 567.9 253.5 M499.1 342.6 C529.5 313.9, 555.2 281.4, 579.5 251.5 M500.2 343.4 C530.4 309.1, 559.1 276.1, 579.1 253.9 M510.9 342.7 C532.6 318.5, 553 299.2, 581.9 261.8 M511.9 343.2 C536.1 315.1, 560.9 288, 582.5 261.2 M522.7 343.3 C540.9 324.4, 558.2 306.3, 581.9 274.3 M525.3 343.2 C535.9 328.5, 548.6 314.9, 583.8 277.1 M537.7 344.4 C545.8 329.8, 557.4 322.1, 581.8 290.7 M537.6 343.6 C553.5 322, 572.3 301.8, 584.1 290.7 M548.5 343.8 C557.1 332.1, 569.3 317.7, 584.1 301.2 M548.8 342.9 C555.9 336.2, 563.4 327.7, 582.8 303.3 M562.1 343.5 C565.7 335.8, 573.4 326.3, 583.7 316.9 M559.5 343.5 C566.2 337.7, 571.7 330.9, 583.3 317.3 M573.7 344 C575.9 339.6, 579.2 337.8, 584.1 332.2 M571.3 343.8 C575.9 340.9, 579 337.3, 584 331.8"/><path class="sk-l2" d="M337.2 250.5 C385.1 247.5, 433.1 249.7, 575.6 251 M337.6 249.5 C403.2 251.5, 468.2 250.2, 574.4 249.8 M574 250 C584.1 250, 587.4 252.1, 584.4 262 M574 249.2 C582.9 249.7, 586.2 254.8, 584.3 259.6 M587.8 263 C586.4 281.1, 586.9 301.2, 584.7 335.9 M586.8 261 C585.7 289.6, 585.9 317.2, 587 333.4 M586 334 C587.9 340.7, 582.8 345.8, 573.4 346.3 M586.5 335.2 C583.9 340.3, 582.4 346.5, 574.7 344.6 M573.7 346.3 C502.2 343.8, 427.9 345.4, 339.8 345.8 M573.8 346.8 C514.7 347, 456.8 346.6, 337.7 346.5 M338 346 C330.4 345, 327.8 340.5, 326 333.9 M337.6 344.7 C328 348.4, 325.5 341.9, 326.7 336.2 M323.9 334 C324.9 312.8, 327.3 290.3, 324.3 261.9 M325.4 334.5 C325.4 316.7, 325.4 300.4, 325.9 261.2 M326 262 C324.8 254.6, 327.9 248.2, 336.6 250.6 M325 263.7 C326.7 256.3, 330.8 251.6, 340.2 248.2 M338 250 C338 250, 338 250, 338 250 M338 250 C338 250, 338 250, 338 250"/><text class="sk-t sk-b" x="456" y="291.4" font-size="22" text-anchor="middle">2  run</text><text class="sk-t sk-cq" x="456" y="319.6" font-size="19.5" text-anchor="middle">the model, once</text><path class="sk-f3" d="M26 250L262 250Q274 250 274 262L274 334Q274 346 262 346L26 346Q14 346 14 334L14 262Q14 250 26 250Z"/><path class="sk-l3" d="M24.2 249.5 C74.6 248.8, 118.7 252.1, 261 249.5 M25.9 250.7 C95.8 252.9, 167.3 252.9, 262.8 249.6 M262 250 C270.4 249.5, 275.7 255.5, 272.8 263.2 M261.1 249 C272.3 251.5, 272.5 255.8, 272.8 263.9 M276.1 263.6 C272.5 279.1, 273.7 291.4, 275.4 335.9 M273.6 261.1 C273.4 286.1, 273.7 310.1, 273.6 334.7 M274 334 C273.5 343.5, 270.3 348, 261.5 348.2 M274.3 333.1 C274.3 341.9, 267.5 345.6, 259.9 343.9 M260.4 347 C184 346, 105.4 346.8, 27.8 346.3 M261.2 346.8 C194.7 347.9, 128 346.7, 26.7 346.6 M26 346 C19 347.5, 15.8 343.2, 12.9 333.4 M26.8 344.8 C16.5 347.6, 14.5 341.7, 16.1 333.8 M15.3 335.2 C16.9 313.7, 16.1 297.6, 12.7 262.4 M14.1 332.9 C14.1 309.1, 12.9 284.5, 13.5 262.1 M14 262 C13.2 255.2, 16.9 249, 26.4 248.1 M13.4 263 C14.5 255.1, 17.1 249.2, 26.6 250.9 M26 250 C26 250, 26 250, 26 250 M26 250 C26 250, 26 250, 26 250"/><text class="sk-t sk-b" x="144" y="291.4" font-size="22" text-anchor="middle">3  tidy up</text><text class="sk-t sk-cq" x="144" y="319.6" font-size="19.5" text-anchor="middle">add tokens, free blocks</text><path class="sk-l4 sk-thick" d="M376.9 168.3 C385.9 186.9, 397.5 197.8, 432.1 245.1 M376.3 170 C395.1 193.3, 411.7 216, 431.2 242.2"/><path class="sk-l4" d="M431.9 243.6 C429.9 242.3, 427.6 240.5, 420.4 238.3 M432.2 242.7 C427.9 241.4, 423.9 240.1, 419.8 237.9"/><path class="sk-l4" d="M431.4 243.2 C431.2 240.3, 430.8 237.3, 430 229.6 M432.4 243.2 C431.3 238.2, 430.7 233.7, 430.6 230.4"/><path class="sk-l2 sk-thick" d="M321.6 297.3 C312.5 297.2, 304.3 297.1, 280.7 299.2 M319.3 297.7 C306 298, 290.6 297.7, 281.6 298.6"/><path class="sk-l2" d="M281.1 297.3 C284 295.9, 286 295, 292.5 291.1 M280.9 297.6 C283.4 296.4, 285.5 295.5, 292.5 291.4"/><path class="sk-l2" d="M280.7 298.5 C283.1 299.9, 285 300.5, 291.4 305.4 M281 298.1 C283.5 299.3, 286.4 301, 291.9 304.7"/><path class="sk-l3 sk-thick" d="M165.8 244.3 C180.1 229.7, 190.1 214.2, 223.3 171.3 M168.4 243.5 C181.8 225.6, 196.4 207.5, 223.8 170.8"/><path class="sk-l3" d="M224.3 170.7 C223.4 173.4, 224.1 176.1, 222.7 183.4 M224.3 171.3 C223.9 174.8, 223.6 178.1, 222.6 183.7"/><path class="sk-l3" d="M223.9 170.3 C221.9 171.5, 218.8 173, 212.6 176.2 M223.6 171 C220.5 172.7, 217 173.6, 212.2 175.5"/><path class="sk-l3" d="M142.4 353.2 C141.7 362.1, 144.1 368.5, 142.8 391.4 M143.4 351.3 C143.2 365.1, 142.7 377.9, 143 391"/><path class="sk-l3" d="M144.6 392 C142.7 390.1, 142.2 387.8, 137.4 381.6 M143.9 392.2 C142.1 388.5, 139.6 384.6, 137.1 381.2"/><path class="sk-l3" d="M144.1 391.6 C146 389.9, 146.5 387.9, 151.2 380.9 M144.1 392 C146.6 388.1, 148.5 383.8, 150.7 381.1"/><text class="sk-t" x="144" y="420" font-size="20" text-anchor="middle">finished answers leave</text></svg><figcaption>In short: every step plans a mix of short decodes and prompt slices, runs the model once, and gives freed blocks to the next request.</figcaption></figure>

Planning takes CPU time. So that the GPU does not wait, current versions plan the next step while the GPU still runs this one, called asynchronous scheduling. Another page shows [what that saves](inference-request-order.md#prepare-the-next-batch-while-the-gpu-runs-the-current-one).

## When memory runs out anyway

Paging makes memory go much further, but a GPU can still fill up. Many long answers can grow at once, and each one needs a new block every $$B$$ tokens, the block size. When a running request needs a block and none is free, the scheduler **preempts** a running request: it stops it, takes its blocks back, and puts it back in the queue. By default that is the one that joined last, which can be the very request that needs the block. With priority scheduling, the lowest priority gives way first.

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §4.5 · page 8
> [![The start of section 4.5, with output lengths are not known a priori and can run out of the GPU's physical blocks highlighted](/img/writings/llm-inference/p3-preempt.png)](/img/writings/llm-inference/p3-preempt.png)
>
> **What it says:** "output lengths are not known a priori", so as requests grow, vLLM "can run out of the GPU's physical blocks to store the newly generated KV cache".
>
> **What it means:**
>
> A slab system knows at admission that a request will fit to the end. A paged system admits requests on the bet that they will not all grow long at once. When the bet is wrong, it needs a plan.
>
> The plan has two rules. The request that arrived last gives way first, so that early requests always make progress. And a request gives up all its blocks at once, never some of them, because attention needs every block of a sequence in every step.

There are two ways to take the blocks back.

- **Swap**: copy the blocks to CPU memory, and copy them back when the request runs again.
- **Recompute**: drop the blocks. When the request runs again, join its prompt **and** the tokens it already wrote into one new prompt. Then prefill it, in several steps if it is long. With prefix caching, vLLM reuses the longest unbroken run of cached blocks from the start.

<figure class="fig"><svg viewBox="0 0 760 256" role="img" aria-label="When memory runs out, normally the newest running request gives way: either its blocks are copied to CPU memory and back, or they are freed and rebuilt later with one prefill."><defs><marker id="p3preempt-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="p3preempt-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box" x="20.0" y="70.0" width="170.0" height="110.0" rx="5"/><text class="t-note" x="105.0" y="92.0" text-anchor="middle">GPU memory is full</text><text class="t-tick" x="105.0" y="116.0" text-anchor="middle">request C is the</text><text class="t-tick" x="105.0" y="133.0" text-anchor="middle">newest arrival:</text><text class="t-tick" x="105.0" y="150.0" text-anchor="middle">it gives way</text><text class="t-title" x="240.0" y="40.0" text-anchor="start">swap</text><rect class="box-2" x="240.0" y="52.0" width="220.0" height="50.0" rx="5"/><text class="t-note" x="350.0" y="72.0" text-anchor="middle">copy all of C's blocks</text><text class="t-tick" x="350.0" y="90.0" text-anchor="middle">to CPU memory</text><rect class="box-2" x="510.0" y="52.0" width="230.0" height="50.0" rx="5"/><text class="t-note" x="625.0" y="72.0" text-anchor="middle">later: copy them back</text><text class="t-tick" x="625.0" y="90.0" text-anchor="middle">over the CPU-GPU link</text><text class="t-title" x="240.0" y="150.0" text-anchor="start">recompute (the V1 default)</text><rect class="box-1" x="240.0" y="162.0" width="220.0" height="50.0" rx="5"/><text class="t-note" x="350.0" y="182.0" text-anchor="middle">free all of C's blocks</text><text class="t-tick" x="350.0" y="200.0" text-anchor="middle">and keep only its tokens</text><rect class="box-1" x="510.0" y="162.0" width="230.0" height="50.0" rx="5"/><text class="t-note" x="625.0" y="182.0" text-anchor="middle">later: one prefill over</text><text class="t-tick" x="625.0" y="200.0" text-anchor="middle">prompt + tokens so far</text><line class="edge" x1="192.0" y1="110.0" x2="236.0" y2="78.0" marker-end="url(#p3preempt-a)"/><line class="edge" x1="192.0" y1="140.0" x2="236.0" y2="186.0" marker-end="url(#p3preempt-a)"/><line class="edge" x1="462.0" y1="77.0" x2="506.0" y2="77.0" marker-end="url(#p3preempt-a)"/><line class="edge" x1="462.0" y1="187.0" x2="506.0" y2="187.0" marker-end="url(#p3preempt-a)"/><text class="t-tick" x="20.0" y="244.0" text-anchor="start">Either way, C loses all its blocks at once and comes back later with the same text. Its answer does not change.</text></svg><figcaption>When a running request needs a block and none is free, normally the newest running request gives way. Swap copies its blocks to CPU memory and back later. Recompute frees them and rebuilds them later with one prefill over the prompt and the tokens written so far, or less if some blocks are still cached.</figcaption></figure>

Swapping moves the whole cache of the request twice, out and back. Recomputing reads the whole text once more.

$$
t_{\text{swap}} \ge \frac{2 \, n \, b}{W}
$$

$$
t_{\text{recompute}} \approx t_{\text{prefill}}(n)
$$

$$n$$ is the number of tokens in the cache, and $$b$$ is the size of one token's keys and values. $$W$$ is the speed of the link between GPU and CPU memory. Take 4,096 tokens of Llama 3.1 8B. One token takes 128 KiB in BF16 ([the sum](llm-inference-2-kv-cache.md#what-exactly-is-stored)), so this is 512 MiB. A PCIe Gen5 x16 link carries at most about 64 GB/s in each direction. So the two copies take at least 2 × 0.537 ÷ 64 = 0.017 s, or 17 ms.

But small pieces make the link slower than its peak. An early vLLM (v0.2) copied the keys and the values of each layer separately. Its blocks had 16 tokens, so 4,096 tokens fill 256 of them. The keys of one layer in one block take 16 × 8 heads × 128 × 2 bytes = 32 KiB. That makes 256 blocks × 32 layers × 2 = 16,384 such pieces for each trip.

Recomputing sounds wasteful, but look at Qwen2.5-0.5B on an Apple M5 Pro. There, writing 1,024 tokens takes about 1,024 × 10 ms = 10 s of decode steps. One prefill over 1,024 tokens took [47.9 ms](inference-roofline.md#short-and-long-prompts) in my first run, and 49.6 ms in a saved repeat. The slow part is never done again. The equation assumes that nothing is left in the prefix cache.

The paper compared the two. Recomputing took about 40 ms at every block size. Swapping took far longer with tiny blocks, about the same at 16, and a little less above that.

<details>
<summary>The paper on swapping and recomputation</summary>

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §4.5 · page 8
> [![The paragraphs on swapping and recomputation, with we copy evicted blocks to the CPU memory, recompute the KV, concatenated with the original user prompt as a new and one prompt phase iteration highlighted](/img/writings/llm-inference/p3-swap-recompute.png)](/img/writings/llm-inference/p3-swap-recompute.png)
>
> **What it says:** for swapping, "we copy evicted blocks to the CPU memory". For recomputation, the tokens generated so far are "concatenated with the original user prompt as a new prompt", and their KV cache "can be generated in one prompt phase iteration".
>
> **What it means:**
>
> Writing those tokens took many slow decode steps. One prefill rebuilds their keys and values in one pass.

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §7.3 · page 13
> [![The comparison of swapping and recomputation, with swapping incurs excessive overhead with small block sizes, never higher than 20% of swapping's latency and comparable end-to-end highlighted](/img/writings/llm-inference/p3-swap-vs-recompute.png)](/img/writings/llm-inference/p3-swap-vs-recompute.png)
>
> **What it says:** "swapping incurs excessive overhead with small block sizes". Recomputation's overhead is "never higher than 20% of swapping's latency". For block sizes from 16 to 64, the two give "comparable end-to-end performance".
>
> [![Figure 19 of the paper: on the left, the time of recomputing and swapping in milliseconds for block sizes from 1 to 256; on the right, the normalized latency in seconds per token](/img/papers/vllm/p5-figure19.png)](/img/papers/vllm/p5-figure19.png)
>
> **What it means:**
>
> Small blocks hurt swapping because each block is a separate small copy, and the CPU-GPU link is efficient only for large copies. Recomputation never reads the old blocks, so their size does not matter.
>
> The "20%" does not match the paper's own chart. In Figure 19, panel (a) shows the time of each method in milliseconds. Recomputing takes about 40 ms at every size, and swapping both ways falls from about 137 ms to about 33 ms. Panel (b) shows the latency of the whole server, in seconds per token. Later engines chose recomputation, which needs no CPU memory and no copies.

</details>

In vLLM V1 the default is **recompute**. The docs say it "has lower overhead in the V1 architecture". The engine also tries to avoid the problem. Before it admits a new request, it checks that the free blocks can hold the whole prompt, not only the first slice. Shared blocks already in use need no new room. With `--kv-offloading-size`, the CPU's memory becomes a second, larger home for cached blocks.

Preemption is a warning sign in production. If the logs show it often, the server is short of KV memory, and the [settings below](#the-settings-that-matter) help.

## Running vLLM yourself

All of this starts with one command. These steps are for Linux and an NVIDIA GPU of compute capability 7.5 or higher, such as an A100 or an H100. (vLLM also [runs on other hardware](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/).) The weights take 16 GB, one request of the full 131,072 tokens takes 17 GB more, and the engine needs working memory. If the weights fit but the cache does not, set a shorter `--max-model-len`. A T4 cannot hold these weights: use a smaller model there.

Llama 3.1 is a gated model: accept its terms on Hugging Face first, then log in with `hf auth login`. This starts a server:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct --host 127.0.0.1
```

The server loads the weights onto the GPU. Then it answers requests on port 8000, in the same format as the OpenAI API. `--host 127.0.0.1` lets only programs on the same machine reach it. Without it, vLLM listens on every network address and asks for no password. Before you open it to others, [protect it](https://docs.vllm.ai/en/stable/usage/security/) with a firewall and a login in front.

Settings go on the same line. This example asks for shorter requests and an FP8 cache. FP8 is less precise and can change the answers, so [compare the quality](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/) on your own prompts first:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --host 127.0.0.1 \
  --max-model-len 8192 \
  --kv-cache-dtype fp8
```

### The two lines to look for at startup

Two lines in the startup log tell you how big the KV cache is. In vLLM v0.32.0 their format is:

```text
Available KV cache memory: %s GiB
GPU KV cache size: %s tokens, Maximum concurrency for %s tokens per request: %.2fx
```

In this version, the first line is the memory budget for KV blocks. The second line turns it into tokens. "Maximum concurrency" is how many requests of the full `--max-model-len` could have their whole cache in memory at the same time. Shorter requests need less, so more of them fit.

### Computing those lines yourself

> [!NOTE] Newer versions measure instead
> Since v0.34.0, vLLM on NVIDIA and AMD GPUs normally sizes the cache from the memory that is free after warm-up, minus a safety margin. So an early estimate in the log can differ from the final size: read the last cache-size line. The [release notes](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) advise you to leave `--gpu-memory-utilization` out. Lower it when other work needs GPU memory that vLLM cannot see at startup.

You can still estimate both lines by hand. Two equations are enough, with the [size of one token's keys and values](llm-inference-2-kv-cache.md#what-exactly-is-stored), 128 KiB here, for $$b$$.

$$
\text{blocks} = \left\lfloor \frac{u \times M - W - A}{B \times b} \right\rfloor
$$

$$
\text{concurrency} = \frac{\text{blocks}}{\lceil L / B \rceil}
$$

$$M$$ is the GPU's memory, and $$u$$ is the share that vLLM plans to use (`--gpu-memory-utilization`). $$W$$ is the size of the weights, and $$A$$ is the working memory. The bottom of the first fraction is the size of one block. $$B$$ is the number of tokens in a block, 16 in this version. $$L$$ is the longest request that you allow.

The numbers below are **computed, not measured**. They follow the formulas of vLLM v0.32.0, for Llama 3.1 8B on one 80 GB H100.

1. **What vLLM may use.** 80 GB × 0.92 = 73.60 GB.
2. **What is left for the cache.** Take away the weights, 16.06 GB, and the working memory. vLLM measures the working memory in a test run at startup. We assume 4 GB. That leaves 53.54 GB, which the log shows as 49.86 GiB.
3. **Blocks.** One block of 16 tokens is 2 MiB. GB counts in thousands and MiB in 1,024s, so 53,540,000,000 ÷ 2,097,152 = 25,529 blocks, which is 408,464 tokens.
4. **Concurrency.** Llama 3.1 8B allows 131,072 tokens by default. One request that long needs 8,192 blocks, and 25,529 ÷ 8,192 = 3.12. The log shows this ratio.

<figure class="fig"><svg viewBox="0 0 760 326" role="img" aria-label="The startup arithmetic for Llama 3.1 8B on an H100: memory for the cache, then blocks and tokens, then how many full-length requests fit."><defs><marker id="p3startupmath-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="p3startupmath-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">1. how much memory the KV cache gets</text><rect class="box" x="20.0" y="34.0" width="110.0" height="52.0" rx="5"/><text class="t-strong" x="75.0" y="56.0" text-anchor="middle">80 GB</text><text class="t-tick" x="75.0" y="76.0" text-anchor="middle">H100 memory</text><rect class="box" x="142.0" y="34.0" width="110.0" height="52.0" rx="5"/><text class="t-strong" x="197.0" y="56.0" text-anchor="middle">× 0.92</text><text class="t-tick" x="197.0" y="76.0" text-anchor="middle">utilization</text><rect class="box-3" x="264.0" y="34.0" width="110.0" height="52.0" rx="5"/><text class="t-strong" x="319.0" y="56.0" text-anchor="middle">73.60 GB</text><text class="t-tick" x="319.0" y="76.0" text-anchor="middle">vLLM may use</text><rect class="box" x="386.0" y="34.0" width="110.0" height="52.0" rx="5"/><text class="t-strong" x="441.0" y="56.0" text-anchor="middle">− 16.06 GB</text><text class="t-tick" x="441.0" y="76.0" text-anchor="middle">weights</text><rect class="box" x="508.0" y="34.0" width="110.0" height="52.0" rx="5"/><text class="t-strong" x="563.0" y="56.0" text-anchor="middle">− 4 GB</text><text class="t-tick" x="563.0" y="76.0" text-anchor="middle">working, assumed</text><rect class="box-3" x="630.0" y="34.0" width="110.0" height="52.0" rx="5"/><text class="t-strong" x="685.0" y="56.0" text-anchor="middle">53.54 GB</text><text class="t-tick" x="685.0" y="76.0" text-anchor="middle">= 49.86 GiB</text><text class="t-title" x="20.0" y="122.0" text-anchor="start">2. how many blocks and tokens that is</text><rect class="box-1" x="20.0" y="134.0" width="225.0" height="52.0" rx="5"/><text class="t-strong" x="132.0" y="156.0" text-anchor="middle">2 MiB</text><text class="t-tick" x="132.0" y="176.0" text-anchor="middle">one block: 16 tokens × 128 KiB</text><rect class="box-1" x="265.0" y="134.0" width="225.0" height="52.0" rx="5"/><text class="t-strong" x="377.0" y="156.0" text-anchor="middle">25,529 blocks</text><text class="t-tick" x="377.0" y="176.0" text-anchor="middle">53.54 GB ÷ 2 MiB</text><rect class="box-1" x="510.0" y="134.0" width="225.0" height="52.0" rx="5"/><text class="t-strong" x="622.0" y="156.0" text-anchor="middle">408,464 tokens</text><text class="t-tick" x="622.0" y="176.0" text-anchor="middle">blocks × 16</text><text class="t-title" x="20.0" y="222.0" text-anchor="start">3. how many requests of the longest allowed length fit</text><rect class="box-2" x="20.0" y="234.0" width="350.0" height="52.0" rx="5"/><text class="t-mono" x="34.0" y="256.0" text-anchor="start">--max-model-len 131,072</text><text class="t-tick" x="34.0" y="276.0" text-anchor="start">8,192 blocks each</text><text class="t-big" x="356.0" y="268.0" text-anchor="end">3.12x</text><rect class="box-2" x="390.0" y="234.0" width="350.0" height="52.0" rx="5"/><text class="t-mono" x="404.0" y="256.0" text-anchor="start">--max-model-len 8,192</text><text class="t-tick" x="404.0" y="276.0" text-anchor="start">512 blocks each</text><text class="t-big" x="726.0" y="268.0" text-anchor="end">49.86x</text><text class="t-tick" x="20.0" y="312.0" text-anchor="start">Computed with vLLM v0.32.0's formulas, not measured. The real log differs a little: the profiling run measures the working memory.</text></svg><figcaption>The startup arithmetic, computed for Llama 3.1 8B on one H100 with vLLM v0.32.0's formulas. 73.60 GB may be used, 53.54 GB is left after the weights and the working memory, which is 25,529 blocks or 408,464 tokens.</figcaption></figure>

The number of full-length requests is rounded down:

$$
N_{\text{full}} = \left\lfloor \frac{K - 1}{\lceil L / B \rceil} \right\rfloor
$$

$$K$$ is the number of blocks. One is subtracted because vLLM keeps one block for itself, as an empty placeholder. Here three requests can reach the full length together, and 25,528 − 3 × 8,192 = 952 blocks are left for shorter ones.

With `--max-model-len 8192`, the cache is the same size, but each full request needs only 512 blocks, so the concurrency becomes 49.86x. With `--kv-cache-dtype fp8`, each block is 1 MiB, and the cache doubles to 816,944 tokens. [My simulation of paging](inference-paging-capacity.md#how-many-more-requests-fit) kept 90% of memory, so its budget was a little smaller.

> [!TIP] See it on a real GPU
> [vLLM on a free GPU](llm-inference-8-vllm-on-colab.md) runs a smaller model, Qwen2.5-1.5B, on a free Colab T4, with a notebook you can open yourself. There the [hand arithmetic](inference-kv-cache-budget.md#check-the-kv-cache-by-hand) gave about 313,824 tokens, and the real log said 313,920. Other pages of that experiment [load the server until latency breaks](inference-overload-and-goodput.md#past-capacity-every-stream-slows-down) and [force preemption](inference-kv-cache-budget.md#a-kv-cache-too-small).

### The settings that matter

These are the settings people tune most often.

| Flag | What it controls |
|---|---|
| `--gpu-memory-utilization` | GPU memory vLLM plans for; no hard limit. The default was 0.90 up to v0.19 and 0.92 up to v0.33. Since v0.34 it is 1.0 where vLLM measures the free memory itself, and 0.92 elsewhere. |
| `--max-model-len` | Longest prompt + answer allowed. A lower value means less memory for each request in the worst case. |
| `--max-num-seqs` | Most sequences in one step. |
| `--max-num-batched-tokens` | Token budget for each step. Smaller: smoother streaming. Larger: faster first token. |
| `--block-size` | Tokens in each KV block: 16 by default up to v0.33, 64 since v0.34, unless the attention kernel asks for another size. |
| `--kv-cache-dtype` | Store the cache in `fp8` to fit about twice as many tokens ([FP8 cache](inference-smaller-kv-cache.md#round-the-numbers-an-fp8-cache)). |
| `--enable-prefix-caching` | Reuse cached blocks across requests (on by default). |

Names and defaults change between releases, so check the version you run. `vllm --version` prints it, `vllm serve --help=all` lists every flag, and `vllm serve --help=CacheConfig` only those of the cache. Some defaults are set at startup, from the model and the hardware.

### Watching the ideas at work: the metrics

A running server publishes numbers at `http://localhost:8000/metrics`, in the text format of Prometheus, a common monitoring tool.

**Are requests waiting?**

- `vllm:num_requests_waiting` is the queue. A short burst is normal. If it keeps growing, more work probably arrives than the server can do. `vllm:num_requests_waiting_by_reason` tells waiting for capacity from other reasons.
- `vllm:num_requests_running` counts the running requests. A step can skip some. If it is low while requests wait, look at the memory and at `--max-num-seqs`.
- `vllm:time_to_first_token_seconds` shows what the queue and long prefills cost the user.

**Is the cache full?**

- `vllm:kv_cache_usage_perc` is the share of blocks in use, and 1 means 100%. High is fine. Stuck near 1 with a growing queue is not.
- `vllm:num_preemptions` counts preemptions since the start, so a request stopped three times adds three. If it rises fast, the cache is too small for the load.
- `vllm:prefix_cache_hits` and `vllm:prefix_cache_queries` count prompt tokens. Divide them to see how much the prefix cache finds.

Counters like the last three only go up, until the server restarts. To see recent traffic, divide the rates over the same time window. Prometheus adds `_total` to a counter's name:

```text
sum(rate(vllm:prefix_cache_hits_total[5m]))
/
sum(rate(vllm:prefix_cache_queries_total[5m]))
```

**Do users see pauses?**

- `vllm:inter_token_latency_seconds` records each gap between two outputs of the stream. One output can hold several tokens. Spikes can come from long prefills, a large batch, preemption or another stall.
- `vllm:request_time_per_output_token_seconds` keeps one average for each request (TPOT). It can hide a stall: gaps of 10, 10 and 100 ms become one entry of 40 ms.

By default, the server also logs a short summary every 10 seconds. The page on [what breaks in production](inference-what-breaks-in-production.md#what-breaks-in-production) turns these metrics into a dashboard and alerts.

## Beyond one GPU

A model too large for one GPU is split across several. The most common split is [tensor parallelism](inference-tensor-parallelism.md#tensor-parallelism-split-every-layer): every GPU computes its own part of every layer. For attention, each GPU takes some of the heads.

Every GPU processes the same tokens, so the scheduler keeps **one** block table for each request. In each step it sends the new entries to all GPUs. Block 7 means the same thing on every GPU, but each GPU stores only the keys and values of its own heads in it.

<figure class="fig"><svg viewBox="0 0 760 268" role="img" aria-label="Tensor parallelism on two GPUs: the scheduler keeps one block table; both GPUs use the same block numbers, and each stores the keys and values of its own heads."><defs><marker id="p3tpblocks-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="p3tpblocks-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-3" x="20.0" y="70.0" width="200.0" height="90.0" rx="5"/><text class="t-strong" x="120.0" y="94.0" text-anchor="middle">scheduler</text><text class="t-tick" x="120.0" y="116.0" text-anchor="middle">one block table per request</text><text class="t-mono" x="120.0" y="140.0" text-anchor="middle">A: [7, 1, 3]</text><rect class="box" x="300.0" y="30.0" width="440.0" height="90.0" rx="5"/><text class="t-title" x="316.0" y="52.0" text-anchor="start">GPU 0</text><text class="t-tick" x="370.0" y="52.0" text-anchor="start">stores KV heads 0 to 3 of every layer</text><rect class="box-1" x="316.0" y="68.0" width="126.0" height="36.0" rx="5"/><text class="t-note" x="379.0" y="91.0" text-anchor="middle">#7: heads 0-3</text><rect class="box-1" x="456.0" y="68.0" width="126.0" height="36.0" rx="5"/><text class="t-note" x="519.0" y="91.0" text-anchor="middle">#1: heads 0-3</text><rect class="box-1" x="596.0" y="68.0" width="126.0" height="36.0" rx="5"/><text class="t-note" x="659.0" y="91.0" text-anchor="middle">#3: heads 0-3</text><line class="edge" x1="222.0" y1="115.0" x2="296.0" y2="75.0" marker-end="url(#p3tpblocks-a)"/><rect class="box" x="300.0" y="140.0" width="440.0" height="90.0" rx="5"/><text class="t-title" x="316.0" y="162.0" text-anchor="start">GPU 1</text><text class="t-tick" x="370.0" y="162.0" text-anchor="start">stores KV heads 4 to 7 of every layer</text><rect class="box-1" x="316.0" y="178.0" width="126.0" height="36.0" rx="5"/><text class="t-note" x="379.0" y="201.0" text-anchor="middle">#7: heads 4-7</text><rect class="box-1" x="456.0" y="178.0" width="126.0" height="36.0" rx="5"/><text class="t-note" x="519.0" y="201.0" text-anchor="middle">#1: heads 4-7</text><rect class="box-1" x="596.0" y="178.0" width="126.0" height="36.0" rx="5"/><text class="t-note" x="659.0" y="201.0" text-anchor="middle">#3: heads 4-7</text><line class="edge" x1="222.0" y1="115.0" x2="296.0" y2="185.0" marker-end="url(#p3tpblocks-a)"/><text class="t-tick" x="20.0" y="256.0" text-anchor="start">Both GPUs use the same block numbers. Each one keeps only its own share of the heads (Llama 3.1 8B has 8 KV heads).</text></svg><figcaption>Tensor parallelism on two GPUs. The scheduler keeps one block table for each request. Both GPUs use the same block numbers, and each stores the keys and values of its own four KV heads.</figcaption></figure>

<figure class="scene3d"><div class="scene3d-box" data-scene="block"></div><figcaption>One block of Llama 3.1 8B, opened up. Left to right: 8 heads. Bottom to top: 16 tokens. Front to back: 32 layers. On two GPUs it splits between the heads. Both halves keep the same number, so one block table is enough for both.</figcaption></figure>

Two more ideas build on this engine. The first gives **prefill and decode their own GPUs** and moves the KV cache from one to the other. DistServe (Zhong et al., OSDI 2024) counted the requests per GPU while over 90% of them met their latency targets. On chatbot traffic, that was 2.0 to 4.6 times as many as with the vLLM of that time. Against DeepSpeed-MII it was up to 7.4 times. On summaries with OPT-66B, it met targets 12.6 times tighter than vLLM. The page on [separate GPUs for prefill and decode](inference-split-prefill-and-decode.md#disaggregated-prefill-and-decode) covers it in depth.

The second is **speculative decoding**. A cheap helper guesses the next few tokens, and the big model checks them all in one pass. On a lightly loaded GPU, that pass [may cost much less](inference-inside-one-step.md#the-idle-cores-can-guess) than one step for each guess. The gain depends on the context, the batch and how many guesses are right.

> [!TAKEAWAYS]
> - Each step plans the running answers first, then prompt slices, runs the model once, and frees blocks that no request uses any more.
> - When a running request needs a block and none is free, normally the newest running request gives way. vLLM computes its lost blocks again later.
> - The startup log follows from a short sum: usable memory minus weights and working memory, divided by the size of a block.
> - Watch three things: how full the cache is, how many requests wait, and how long users wait between tokens.

**Check yourself**

<details>
<summary>Why is it not a disaster to throw away the whole cache of a request?</summary>

The tokens are still known. Prefill over them rebuilds the keys and values, in one or a few steps. Blocks still in the prefix cache are reused, and the slow decode steps are not repeated.

</details>

<details>
<summary>A GPU has 1,000 blocks of 16 tokens, and each request may reach 4,096 tokens. How many full-length requests fit?</summary>

One request needs 4,096 ÷ 16 = 256 blocks. vLLM keeps one block for itself, and 999 ÷ 256 = 3.9, so three fit at full length. Shorter requests can use the rest.

</details>

<details>
<summary>The cache is at 99%, the queue grows, and preemptions rise fast. What does it mean, and what can you try?</summary>

The server is short of KV memory. Lower --max-model-len or --max-num-seqs, test an FP8 cache, or add GPU memory.

</details>

<details>
<summary>The startup arithmetic: p3_vllm_startup.py</summary>

The script `code/writings/llm-inference/p3_vllm_startup.py` works out the two startup lines with vLLM v0.32.0's formulas. Its output:

```text
1. vLLM may use 0.92 x 80 GB = 73.60 GB
2. minus weights 16.06 GB and working memory 4 GB = 53.54 GB for the KV cache
   log line: Available KV cache memory: 49.86 GiB

--kv-cache-dtype auto (BF16): one block = 65,536 bytes per layer x 32 layers = 2 MiB
3. blocks = 53.54 GB / 2 MiB = 25,529 blocks = 408,464 tokens
4. --max-model-len 131,072: 8,192 blocks per request -> log line: GPU KV cache size: 408,464 tokens, Maximum concurrency for 131,072 tokens per request: 3.12x
4. --max-model-len 8,192: 512 blocks per request -> log line: GPU KV cache size: 408,464 tokens, Maximum concurrency for 8,192 tokens per request: 49.86x
   requests of 1,024 tokens (prompt + answer): 398 fit at once
   requests of 4,096 tokens (prompt + answer): 99 fit at once

--kv-cache-dtype fp8: one block = 32,768 bytes per layer x 32 layers = 1 MiB
3. blocks = 53.54 GB / 1 MiB = 51,059 blocks = 816,944 tokens
4. --max-model-len 131,072: 8,192 blocks per request -> log line: GPU KV cache size: 816,944 tokens, Maximum concurrency for 131,072 tokens per request: 6.23x
4. --max-model-len 8,192: 512 blocks per request -> log line: GPU KV cache size: 816,944 tokens, Maximum concurrency for 8,192 tokens per request: 99.72x
   requests of 1,024 tokens (prompt + answer): 797 fit at once
   requests of 4,096 tokens (prompt + answer): 199 fit at once
```

The size of one block, from `code/writings/llm-inference/p3_paging.py`:

```text
one block of Llama 3.1 8B: 512 bytes for one token in one head of one layer x 8 heads x 16 tokens = 64 KiB for one layer, x 32 layers = 2 MiB; with 4 heads on each of 2 GPUs 1 MiB on each
```

</details>

## References

1. W. Kwon et al. [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180). SOSP 2023.
2. vLLM documentation: [Optimization and tuning](https://docs.vllm.ai/en/stable/configuration/optimization/), [Engine arguments](https://docs.vllm.ai/en/stable/configuration/engine_args/), [Production metrics](https://docs.vllm.ai/en/stable/usage/metrics/).
3. vLLM source, v0.32.0: [cache configuration](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/config/cache.py) (block size, prefix caching and memory defaults), [kv_cache_utils.py](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/core/kv_cache_utils.py) (the KV cache size and concurrency log line), [gpu_worker.py](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/worker/gpu_worker.py) (the available KV memory) and [metrics/loggers.py](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/metrics/loggers.py) (the metric names).
4. vLLM: [release notes of v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) and the [scheduler of v0.36.0](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py) (who gives way).
5. Y. Zhong et al. [*DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*](https://arxiv.org/abs/2401.09670). OSDI 2024.

**Next:** [Speculative decoding](llm-inference-4-speculative-decoding.md). A cheap helper guesses several tokens, and the big model checks them all in one step.
