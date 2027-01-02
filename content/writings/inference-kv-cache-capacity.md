---
title: "How Many Conversations Fit on One GPU"
description: "Size a GPU by hand. With Llama 3.1 8B on an 80 GB H100, 104 conversations of 4,096 tokens fit beside the weights, but only 3 of 128K tokens. Then see why every step must also read all of those notes."
date: 2026-09-28
tags: [inference, kv-cache, llm]
series: "LLM Inference from the Ground Up"
series_part: 6
motif: kv
accent: "#5fd4b0"
---

You have one NVIDIA H100 with 80 GB of memory, and you want to serve Llama 3.1 8B to as many people as you can. How many conversations can run at once, and how long will each step take? (H100 means the SXM version here, which reads 3.35 TB per second. The 80 GB PCIe card has slower memory, about 2 TB per second.)

Two facts from [the page on the KV cache](llm-inference-2-kv-cache.md) answer both. A **token** is a piece of text, a word or a part of one, and each step writes one token for every conversation. A model keeps notes on every token of a conversation, called the **KV cache**, and they stay in GPU memory. For Llama 3.1 8B, one token leaves 128 KiB, which is 131,072 bytes. The [size formula](llm-inference-2-kv-cache.md#what-exactly-is-stored) gives this number for models that store plain keys and values, and here it is called $$b$$.

## How many conversations fit

Think of a car park. Staff cars take some spaces all day: the weights. A few are kept free for deliveries: the **working memory**. It holds the numbers a step creates on its way, the CUDA graphs and the GPU's own software. The rest is for visitors. How many fit depends on how long each car is, and a long conversation is a long car.

$$
\text{conversations} = \left\lfloor \frac{M - \text{working memory} - W}{T \times b} \right\rfloor
$$

$$M$$ is the memory of the GPU, and $$W$$ is the size of the weights. The top of the fraction is the room left for notes. The bottom is the notes of one conversation with $$T$$ tokens in the cache. The brackets mean "round down", because half a conversation is no use.

Take an H100 with 80 GB, and conversations of 4,096 tokens.

1. **Room for notes.** Keep 10% for working memory, and 72 GB is left. The model has 8,030,261,248 weights of 2 bytes each, so they take 16,060,522,496 bytes, or 16.1 GB. That leaves 55,939,477,504 bytes for the notes, or 55.9 GB.
2. **The same room in tokens.** Divide the exact number by the 131,072 bytes of one token. The GPU has room for **426,784 tokens**.
3. **Divide by the length.** 426,784 ÷ 4,096 = 104.2, so **104 conversations** fit, with 800 token slots left.

The 10% is our assumption. The real amount depends on the engine, the model and the batch. ([The page on batching](inference-batching.md#limit-2-every-conversation-brings-its-own-notes) kept nothing back, so its limit was 119.) And 80 GB is the number on the data sheet. For a real plan, use the memory that your own card reports.

On a real server, conversations have different lengths. Then the question is whether they fit **together**. If the server can give out one token slot at a time, and no two conversations share notes, the test is:

$$
T_1 + T_2 + \cdots + T_n \ \le\ \left\lfloor \frac{M - \text{working memory} - W}{b} \right\rfloor
$$

$$T_1$$ to $$T_n$$ are the lengths of the $$n$$ conversations. The right side is the 426,784 tokens from step 2. For example, 100 chats of 4,096 tokens and two of 8,192 use 409,600 + 16,384 = 425,984 slots, so they fit.

Many servers give out notes in **blocks** of $$B$$ slots, and a block belongs to one conversation. Then count blocks, and round each conversation up:

$$
\left\lceil \frac{T_1}{B} \right\rceil + \cdots + \left\lceil \frac{T_n}{B} \right\rceil \ \le\ \left\lfloor \frac{M - \text{working memory} - W}{B \times b} \right\rfloor
$$

With blocks of 16 slots, the H100 has room for 26,674 blocks. A chat with 4,096 tokens in the cache fills 256 blocks, so 104 chats fill 26,624 and leave 50.

The count is a snapshot, because every conversation keeps growing. Each step adds one token to the cache of each chat. With 104 chats, the 800 free slots are enough for 7 more steps, if the server gives out single slots. With blocks of 16, all the last blocks are full, and the next step needs 104 new ones. Only 50 are left, so a conversation must wait or leave. [The page on paging](llm-inference-3-vllm.md) explains such blocks.

In the other direction, conversations that begin with the same tokens can often share the notes of that beginning, and then more fit. [Prefix caching](inference-sharing-kv-blocks.md#prefix-caching-reuse-across-time) explains how.

<figure class="fig sketch"><svg viewBox="0 0 600 420" role="img" aria-label="An 80 GB H100 as a car park. The weights take 16.1 GB, 10 percent is kept for working memory, and 55.9 GB is left for notes: 8 rows of 13 spaces, one for each of 104 conversations of 4,096 tokens."><text class="sk-t sk-b" x="300" y="30" font-size="23" text-anchor="middle">one 80 GB GPU as a car park</text><path class="sk-f0" d="M26 52L574 52Q586 52 586 64L586 276Q586 288 574 288L26 288Q14 288 14 276L14 64Q14 52 26 52Z"/><path class="sk-l0" d="M25.1 51.4 C136.4 53.7, 245.3 53.6, 573.3 51.4 M25.8 51.9 C217.1 54.7, 409.3 54.7, 574 51.7 M574 52 C581.1 50.6, 585.7 55.7, 586.5 65.7 M574.7 52.6 C584.4 51.5, 586.5 55.7, 586.7 66.2 M586 65.7 C587.4 131, 587.9 194.9, 585.7 277.8 M585.3 64.1 C583.6 121.3, 584.7 177.2, 586.3 276.8 M586 276 C584.6 283.7, 581.1 287.9, 572.7 290.2 M587.3 276.6 C584.9 282.7, 579.5 289, 571.7 285.7 M574.1 287.8 C374.4 290.1, 173.3 289.4, 26.9 288.5 M573.6 288.4 C441.4 287.1, 308.4 287.3, 26.4 287.9 M26 288 C19.6 289.8, 16 283.5, 12.3 274.6 M27.5 286.3 C18.5 290.1, 13 285.1, 16.3 277.2 M13.6 277.5 C15.7 204.1, 15.4 136.9, 14.4 65.1 M13.6 275 C12.1 196.9, 12.5 119.4, 14.3 64.5 M14 64 C14.7 57.7, 18.5 50.4, 27.3 50 M14.8 65.6 C15.5 55.3, 18.8 52.8, 27.6 53.7 M26 52 C26 52, 26 52, 26 52 M26 52 C26 52, 26 52, 26 52"/><path class="sk-f2" d="M40 66L140 66Q152 66 152 78L152 262Q152 274 140 274L40 274Q28 274 28 262L28 78Q28 66 40 66Z"/><path class="sk-l2" d="M40.9 67.9 C59.4 64.4, 81.7 65.4, 139.6 67.3 M39.8 65 C77.6 64.9, 113.8 66.4, 140.4 64.9 M140 66 C149.8 64.1, 152 68.7, 152.9 76.5 M139.8 66.4 C146.8 67.2, 150.8 70.7, 153.1 79.4 M152.3 76.1 C151.8 122.4, 153.1 166.2, 150 264 M152.3 78.3 C152.4 119.1, 151.7 158.4, 151 261.9 M152 262 C152.7 268, 146.6 276.1, 138.8 273.7 M153.1 260.5 C153.3 270.3, 147.7 274.1, 139.9 276 M138.6 274.4 C101.4 273.5, 61.4 275.3, 42.2 275.7 M140.6 275 C113 274.5, 83.7 274, 40 273.9 M40 274 C34.1 273.9, 30 267.9, 29.5 260.1 M38.3 272.4 C32.9 275.3, 27.9 270.9, 26.6 260.8 M26.6 260.5 C27 208.8, 27.8 153.2, 28.8 79.8 M28.2 261.5 C27.3 210.1, 26.6 159.1, 27.9 77.2 M28 78 C29.1 67.8, 33.6 65.1, 38.6 65.9 M29.2 78.9 C29.4 68.1, 31.1 64.4, 40 65.5 M40 66 C40 66, 40 66, 40 66 M40 66 C40 66, 40 66, 40 66"/><text class="sk-t sk-b" x="90" y="138.4" font-size="20" text-anchor="middle">weights</text><text class="sk-t" x="90" y="164" font-size="20" text-anchor="middle">16.1 GB</text><text class="sk-t sk-cq" x="90" y="189.6" font-size="19.5" text-anchor="middle">staff cars,</text><text class="sk-t sk-cq" x="90" y="215.2" font-size="19.5" text-anchor="middle">all day</text><path class="sk-f0" d="M174 66L222 66Q234 66 234 78L234 262Q234 274 222 274L174 274Q162 274 162 262L162 78Q162 66 174 66Z"/><path class="sk-l0" d="M173.7 66.7 C184.8 64.4, 192.1 66.6, 222.9 65.5 M174.2 66.4 C192.8 65.3, 212.5 66.3, 222.9 66.9 M222 66 C230.1 68, 234.3 72.1, 235.3 77.7 M221 66.1 C230.2 63.9, 236.1 71.7, 235.6 78.7 M234.6 76.7 C236.5 145, 234.1 214.3, 234.8 264 M233 78.5 C232.4 147.1, 231.9 216.5, 233.9 260.9 M234 262 C232.3 270.8, 228.2 273.8, 220.9 275.6 M235 262.8 C232.6 271.9, 231.9 273.2, 224.1 275.3 M223.5 275.3 C211.2 273.5, 201.5 274.4, 176.2 271.8 M222 275 C207.9 273.3, 192.9 274.1, 173.1 274.1 M174 274 C164.3 272, 164 270.6, 162.4 264 M173.4 272.4 C167.4 274.5, 162.8 270.7, 162.1 263.5 M163.9 261.7 C158.1 214, 160.1 169.1, 163.2 75.9 M162.9 262.2 C162.6 190.2, 162.9 118.5, 161.5 78.1 M162 78 C163.5 68.4, 164.2 65.8, 174.4 67.8 M163.7 78.2 C163.2 72, 168.5 67.1, 172.4 68.2 M174 66 C174 66, 174 66, 174 66 M174 66 C174 66, 174 66, 174 66"/><text class="sk-t sk-b" x="198" y="151.2" font-size="20" text-anchor="middle">10%</text><text class="sk-t sk-cq" x="198" y="176.8" font-size="19.5" text-anchor="middle">for</text><text class="sk-t sk-cq" x="198" y="202.4" font-size="19.5" text-anchor="middle">work</text><path class="sk-f4" d="M249 66L568 66Q571 66 571 69L571 199Q571 202 568 202L249 202Q246 202 246 199L246 69Q246 66 249 66Z"/><path class="sk-l4" d="M247.9 65.7 C311.9 70.1, 376.9 69.4, 566.5 67.5 M249.4 65.7 C316.6 67.4, 385.1 67.6, 567.4 66.4 M568 66 C568.4 67.5, 571.6 68.1, 572.7 69.8 M566.1 65.9 C571.7 65.6, 571.4 64.7, 573 68.9 M571.9 68.2 C567.7 105.6, 570.4 147.6, 570.1 201 M571 69.6 C570.1 111.6, 572 154.5, 571.7 199.2 M571 199 C571.3 200.2, 572.1 204, 567 201 M571.9 197.7 C571.9 199.5, 569 200.2, 567.2 202.7 M567.9 203.5 C491.8 200.4, 418 200.4, 250.5 200.8 M567.5 202.7 C458.4 202.1, 347.4 202, 249.2 202.1 M249 202 C245.8 202.4, 247.9 200, 245.2 200.5 M249.6 200.5 C248.8 201.7, 247.8 201.5, 247.5 198.2 M246.9 199.8 C247.9 172.4, 246.7 141.2, 247.6 67.4 M245.4 199.8 C247.5 160.3, 246.7 120.9, 245 70 M246 69 C248 66, 246.2 66.5, 251.2 65.3 M248.1 68.5 C247.1 67.8, 247.8 64.7, 250.9 65.9 M249 66 C249 66, 249 66, 249 66 M249 66 C249 66, 249 66, 249 66"/><path class="sk-l4" d="M247.1 81.9 C311.4 82.9, 377.4 83.1, 570.4 83.2 M246.7 83.7 C323 81.5, 399.4 81.3, 570.7 83.2"/><path class="sk-l4" d="M246.2 101.2 C309.6 101.7, 375.5 102.6, 571.4 99 M245.4 100.1 C329.5 100, 412.6 99.4, 571 100"/><path class="sk-l4" d="M245.3 117.4 C310.9 114.4, 376.6 116.3, 572.3 117.8 M245.7 116.6 C336 118.6, 425.8 117.5, 571.3 116.8"/><path class="sk-l4" d="M244.5 133.6 C312.2 133.2, 374.6 135.8, 570.2 133.6 M245.9 134.5 C342.5 137.1, 440.5 137.2, 571.7 133.6"/><path class="sk-l4" d="M246.7 149.8 C310.4 155, 375.7 152.4, 571.1 152.4 M246.2 151 C350.5 149.7, 453.6 149.3, 570.5 150.5"/><path class="sk-l4" d="M245.8 169.1 C311.7 167.7, 376.8 166, 572 168.2 M246.5 167.4 C357.1 168.3, 468.4 169, 570.8 167.3"/><path class="sk-l4" d="M244.9 185.3 C309.9 186.5, 374.9 185.6, 569.9 184 M246.7 185.4 C363.6 186.8, 481.5 187.1, 571.1 185.6"/><path class="sk-l4" d="M272.6 65.3 C271.4 92, 271 119.2, 270.7 203.2 M270.3 65.7 C273.6 117.9, 273.2 169.9, 271.6 202.6"/><path class="sk-l4" d="M296.3 64.1 C298.5 91.1, 297.9 119.5, 297 201.4 M295.6 64.9 C295.8 93.4, 295 122.6, 297.1 202.3"/><path class="sk-l4" d="M320.1 67.4 C321.3 94.6, 320.4 119.8, 318.9 204 M321 66.3 C321.5 96.1, 322.6 127.6, 320.3 202.1"/><path class="sk-l4" d="M343.8 66.3 C348.4 93.7, 347.3 120.1, 345.3 202.3 M346.4 65.5 C343.7 98.8, 344.4 132.6, 345.8 201.8"/><path class="sk-l4" d="M371.9 65.1 C371.2 92.8, 374.2 120.4, 371.6 200.5 M371.8 66.9 C371.7 103.7, 372 139.8, 371.3 201.5"/><path class="sk-l4" d="M395.7 64 C398.3 91.8, 396.7 120.7, 397.9 203.1 M395 66.1 C397.5 106.4, 397.3 144.8, 396.7 201.2"/><path class="sk-l4" d="M419.4 67.2 C417.5 95.3, 420 121, 419.8 201.4 M420.4 65.3 C419.6 109.1, 419.1 151.9, 420 201"/><path class="sk-l4" d="M447.6 66.1 C444.7 94.4, 446.9 121.3, 446.2 204 M445.8 66.7 C447.6 111.8, 446.7 156.9, 445.4 202.9"/><path class="sk-l4" d="M471.3 65 C471.8 93.5, 469.3 121.5, 472.5 202.2 M471.1 65.9 C469.8 114.5, 468.5 161.9, 470.9 202.6"/><path class="sk-l4" d="M495.1 63.8 C494.6 92.6, 496.2 121.8, 494.4 200.5 M496.5 65.1 C495.6 117.2, 496.1 169.1, 496.4 202.4"/><path class="sk-l4" d="M518.8 67.1 C521.7 91.6, 518.7 122.1, 520.8 203.1 M521.9 66.4 C521.3 119.9, 521.5 174, 521.8 202.1"/><path class="sk-l4" d="M546.9 65.9 C544.5 95.1, 545.6 122.4, 547.1 201.3 M545.1 65.6 C545.7 95.4, 545.4 124.6, 545.1 201.8"/><text class="sk-t sk-c4 sk-b" x="408" y="236" font-size="22" text-anchor="middle">notes: 55.9 GB</text><text class="sk-t sk-cq" x="408" y="264" font-size="19.5" text-anchor="middle">8 rows of 13 spaces</text><path class="sk-l4 sk-thick" d="M407.7 292.8 C408.5 300.6, 409.4 303.1, 406 323.9 M407.5 295 C408.3 300.1, 407.6 307.8, 407.5 321.5"/><path class="sk-l4" d="M407.4 322.7 C405.9 319.8, 404.8 316.9, 401.1 310.9 M408 322.1 C406 318.8, 404.7 316, 401.3 310.6"/><path class="sk-l4" d="M408.6 322.3 C409.2 319.5, 410.7 317, 414.9 310.3 M408.1 321.8 C409.6 318.4, 411.7 316, 414.9 310.5"/><path class="sk-f4" d="M258 328L558 328Q570 328 570 340L570 394Q570 406 558 406L258 406Q246 406 246 394L246 340Q246 328 258 328Z"/><path class="sk-l4 sk-hatch" d="M249.3 330.7 C249.3 330.7, 249.3 330.7, 249.3 330.7 M249.3 330.7 C249.3 330.7, 249.3 330.7, 249.3 330.7 M248.3 345.9 C253.6 342.1, 256.6 335.5, 260.5 329.8 M248.8 344.9 C252.4 340.4, 256 335, 260.3 330.5 M247.9 359 C255.2 350.4, 258.1 344.7, 274.8 330.2 M249.6 359.3 C254 351, 259.2 344.5, 272.8 331.7 M250.4 372.7 C257.1 365.3, 264.3 354.1, 286.2 330.7 M249.6 372.9 C260.9 360.3, 271.3 346.8, 285.5 329.9 M248.1 386.2 C262.6 367.3, 279.3 352, 295.9 329.8 M247.9 385.5 C265.9 368.4, 281.7 349.6, 296.2 329.9 M248.1 398.2 C269.8 378.1, 287.4 351.4, 308.7 331 M250.2 399.7 C265.7 382.7, 278.4 366.3, 309.8 330.6 M257.6 405.7 C280.7 373.6, 305.5 346.8, 318.4 329.8 M257.8 403.2 C280.8 375, 306.1 348.4, 319.2 330.3 M270.3 405.9 C286.9 384.3, 299.9 365.6, 332.8 331.6 M268.3 404.7 C287.3 383.6, 302.8 365.2, 332.1 332 M279.9 403 C308 374.3, 330.1 346.4, 346.4 329.5 M280.8 402.7 C307 375.2, 331 346, 343.9 330.4 M294.7 403.9 C319.7 374.1, 342.2 346.4, 356.8 330.8 M292.3 402.7 C317.9 375.1, 341.1 347.7, 356.6 330.4 M304.5 403.2 C328.6 378.3, 348.5 353.1, 367.3 331.1 M305.3 404.1 C330.8 374, 354.5 344.8, 367.6 330.3 M318.2 405.4 C337.8 380.5, 357.6 358.3, 378.8 330.7 M317.7 404 C337.1 381.3, 357.5 359.3, 379.4 330.7 M329.2 402.1 C344.4 386.1, 359.9 371.5, 391.8 330.7 M328.8 403.2 C347.9 381.6, 365.9 359.5, 390.8 332 M342.4 404.5 C364.7 376.2, 390.7 346.1, 405.9 333 M341.7 403.8 C356.3 386, 373.1 369.4, 404.5 330.2 M353.9 401.9 C378.3 377.7, 398.4 347.3, 413.9 331.6 M352 403.7 C368.7 385, 385.1 365.5, 415.6 331.2 M365.1 402.9 C387.3 379, 408.9 356.1, 427.4 330 M365.6 404 C386.8 379.8, 407 356.6, 427.4 330.6 M378.5 404 C391 389.3, 402.7 371.2, 439.6 329 M376.1 402.8 C393.1 384.9, 410.3 364.6, 441 331.8 M386.9 403.4 C403.6 382.4, 422.5 364.9, 452.3 329 M389.1 404.9 C407.6 380.1, 428.1 356.5, 451.4 330.3 M398.7 405.1 C417.4 383.2, 437.3 363.9, 465.1 331.6 M399.3 403 C423.4 379.9, 443.6 354.3, 463.3 331.8 M414.6 402 C431.2 384.4, 448.8 362.9, 474.5 330 M411.7 404.1 C437.3 377.3, 461.1 349.4, 476.1 331.9 M422.9 401.3 C442.9 379.9, 461.7 358, 485.5 331.4 M424.5 404.6 C439.5 387, 454.2 369.2, 488.3 330.8 M436.3 404.2 C450.9 387.1, 463.6 372.6, 498.4 330.3 M436.4 403.3 C454.1 384.7, 470.8 365.4, 499.8 330.5 M448.9 403.6 C462.9 386.8, 477.3 369.5, 510.1 331.7 M449.2 402.3 C460.8 386.5, 474.5 372.6, 510.8 331 M460.7 403 C480.5 384.5, 496.9 362.4, 523.6 332.1 M459.3 404.5 C481.1 380.9, 500.2 357.2, 523.1 330.7 M472.1 402.7 C485.5 384.1, 501.8 369.2, 536 330.1 M471.5 404.3 C492.5 380.7, 514.1 355.1, 535.3 332 M482.5 404.9 C504.6 376.5, 531.3 350.1, 548.1 329.4 M483.6 402.6 C503.9 382.7, 521.9 360.3, 548 330.6 M494.3 404.1 C509.6 386.6, 524 375.7, 557 331.2 M495.1 404.1 C521.5 376.3, 544.7 348.4, 558.9 331.6 M506 401.8 C519.6 388.4, 535.3 375, 565.8 333.6 M508.3 404.1 C529.5 377.4, 550.1 353.5, 567 335.3 M521.9 404.1 C533.1 389.3, 547.5 369.9, 567.1 350.1 M519.6 404.2 C534.2 389.5, 547 373, 566.1 350.4 M532.4 405.8 C539.2 395.5, 546.1 387.1, 567.7 364.8 M530.8 403.8 C540.6 394.8, 548.5 385.1, 566.3 362.3 M543.7 402.8 C548.1 398.3, 553.3 389.9, 567.7 377.1 M543.8 403.8 C551.5 393.4, 559.5 385.2, 566.9 377.1 M555.1 405.4 C560.5 400.8, 559.8 397.4, 566.4 389.4 M555 403.8 C558.8 399.6, 561.6 395.1, 566.8 391.1"/><path class="sk-l4" d="M257.3 327 C317.3 329.6, 377.2 327.7, 557.2 327.5 M258.8 328 C355.7 329.5, 453.5 328.4, 557.4 328.5 M558 328 C567.7 326.1, 568.4 331.3, 572.1 338.5 M557.8 326.8 C566.6 328.6, 569.2 334.3, 567.7 341.6 M569.5 340.1 C569.7 353.3, 572 363.6, 569.7 395.4 M569.7 340.4 C570.1 361.3, 569.7 383, 571 395 M570 394 C570 401.9, 566.1 407.6, 560 406.2 M572 394.9 C572.2 403.9, 566.5 407.1, 559.3 405.2 M556.5 406.8 C498.6 406, 437.2 406.8, 259.5 407 M558 406.5 C444.9 406.4, 332.7 406.9, 257.4 406.8 M258 406 C248.6 403.9, 247.3 401.2, 247.6 391.9 M260 406.2 C252 407.1, 245 402.7, 246 392.1 M244.8 392.5 C245.4 379.8, 246.6 360.7, 247.8 341.6 M245 394.5 C246.4 375.9, 245.6 356.5, 245.8 339.8 M246 340 C244.7 331.1, 251.7 328, 258.3 329.1 M245.2 340 C243.6 329.7, 250.7 329.6, 257.2 328.8 M258 328 C258 328, 258 328, 258 328 M258 328 C258 328, 258 328, 258 328"/><text class="sk-t sk-b" x="408" y="360.4" font-size="22" text-anchor="middle">104 conversations</text><text class="sk-t" x="408" y="388.6" font-size="22" text-anchor="middle">of 4,096 tokens</text><text class="sk-t" x="120" y="362" font-size="20" text-anchor="middle">When it is full,</text><text class="sk-t" x="120" y="388" font-size="20" text-anchor="middle">the rest wait.</text></svg><figcaption>In short: the weights and the working memory take their share first. The notes get what is left, and that space sets how many conversations fit. The 10% for working memory is our assumption.</figcaption></figure>

Conversations of 32,768 tokens are 8 times longer, so only **13** fit. At the full 128K (131,072) tokens, one cache is 17.2 GB, and only **3** fit. Those three cannot grow any more, because 128K is the limit for the prompt and the answer together. So when you plan, count the answer you expect as well as the prompt.

**This number caps the batch**, the group of conversations that the GPU writes for in one step. On the server we are sizing, a step can include only the conversations whose notes are in GPU memory. (Some engines can keep part of the cache in CPU memory, and pay with extra transfers.)

By this count, the arithmetic is not the limit here. Even with all 104 conversations, the GPU spends most of its time waiting for data. For every byte it reads, it has about 25 calculations to do. To stay busy at full bandwidth, it needs about 295. [The roofline page](inference-roofline.md#up-the-slope-of-the-roofline) works that out.

> [!PAPER] Kwon et al. (2023) · §3 · page 4
> [![The paragraph on the large KV cache, with 800 KB of space, as much as 1.6 GB and only a few tens of requests could highlighted](/img/papers/vllm/p2-large-kv.png)](/img/papers/vllm/p2-large-kv.png)
>
> **What it says:** for the 13B-parameter OPT model, the KV cache of one token needs "800 KB of space": 2 × 5,120 × 40 × 2 bytes. A request can be 2,048 tokens long, so its cache can be "as much as 1.6 GB". Even if all GPU memory went to the cache, "only a few tens of requests could" fit.
>
> **What it means:**
>
> This is [our size formula](llm-inference-2-kv-cache.md#what-exactly-is-stored) on an older model. OPT-13B has 40 layers and stores keys and values of 5,120 numbers per layer (all its heads together). It has no shared heads, so its cost per token is more than six times that of Llama 3.1 8B.
>
> The paper rounds its units. Exactly, a token needs 800 KiB, and a request needs 1,677,721,600 bytes, about 1.68 GB.

<details>
<summary>The paper's picture of a real card, in its Figure 1</summary>

> [!PAPER] Kwon et al. (2023) · Figure 1 · page 1
> [![Figure 1 of the paper: on a 40 GB A100 serving a 13B model, the parameters take 26 GB (65%) and the KV cache more than 30%, with a small part for other data](/img/papers/vllm/p1-figure1.png)](/img/papers/vllm/p1-figure1.png)
>
> **What it says:** when a 13B model is served on an NVIDIA A100 with 40 GB, the parameters take 26 GB, about 65% of memory, and "persist in GPU memory throughout serving". The KV cache takes more than 30%, and it is "(de)allocated per serving request".
>
> **What it means:**
>
> Look at the left box. The grey part, the weights, never changes. The small yellow part is working memory, and its contents change in every step. The red part is the cache. Requests come and go, and each one takes cache memory and later releases it. A modern engine may keep the notes of a finished request for reuse, until it needs the space.

</details>

## Every step reads all the notes

Room is the first cost of the notes. The second is the time to read them.

The cache saves the work of computing old tokens again. But the notes must still be **read**. The new token compares its query with every old key, and mixes every old value. So a step reads two things: the weights, once for the whole batch, and the notes of every conversation in it. The conversations share the weights. Each one brings its own notes.

A step does not read all 16.1 GB of weights. A part of 1.05 GB is the table that turns each input token into a vector. A step needs only one row of it for each token. So a step reads 15.0 GB of weights.

<figure class="scene3d"><div class="scene3d-box" data-scene="reads"></div><figcaption>One step of Llama 3.1 8B goes up through the 32 layers. In each layer it reads the weights once and the notes of every conversation. The volumes are to scale: the notes of 28 chats are as large as the weights. The 13 long chats bring as many notes as 104 short ones, for an eighth of the people.</figcaption></figure>

Count each of these bytes once, and ignore all other traffic. That gives the least time a decode step can take:

$$
t_{\text{step}} \ \ge\ \frac{W_{\text{read}} + b \times (T_1 + T_2 + \cdots + T_n)}{\text{bandwidth}}
$$

$$W_{\text{read}}$$ is the part of the weights that a step reads, 15.0 GB for Llama 3.1 8B. $$b$$ is the bytes per token from the size formula.

$$T_1$$ to $$T_n$$ are the lengths of the conversations. The bandwidth is how many bytes per second the memory delivers. This is a best case. It leaves out the arithmetic and the writing of new notes. It also leaves out the fixed cost of starting the kernels, the small programs that run on the GPU. It also assumes that every token looks at the whole text, and that no two conversations share notes.

Put in the 104 chats from above, on an H100 that reads 3,350 GB per second:

$$
t_{\text{step}} \ \ge\ \frac{15.01 + 55.83 \text{ GB}}{3{,}350 \text{ GB/s}} = 21.1 \text{ ms}
$$

The same for three batches:

| The batch | Weights | Notes | Least time for one step |
|---|---|---|---|
| one chat of 4,096 tokens | 15.0 GB, 4.5 ms | 0.54 GB, 0.16 ms | 4.6 ms |
| one chat of almost 128K tokens | 15.0 GB, 4.5 ms | 17.2 GB, 5.1 ms | 9.6 ms |
| 104 chats of 4,096 tokens | 15.0 GB, 4.5 ms | 55.8 GB, 16.7 ms | 21.1 ms |

(Each time is rounded on its own.) One long conversation costs as much reading time as the whole model, for every token. When the memory is full, the notes take almost four times as long to read as the weights.

<figure class="fig sketch"><svg viewBox="0 0 600 424" role="img" aria-label="What one decode step reads on an H100. A short chat: the weights, 4.5 ms. One chat of almost 128K tokens: the weights, 4.5 ms, and its notes, 5.1 ms more."><text class="sk-t sk-b" x="14" y="30" font-size="22" text-anchor="start">to write one token, read all of this</text><text class="sk-t" x="14" y="80" font-size="21" text-anchor="start">a short chat</text><path class="sk-f2" d="M26 96L264 96Q276 96 276 108L276 160Q276 172 264 172L26 172Q14 172 14 160L14 108Q14 96 26 96Z"/><path class="sk-l2" d="M24.2 94.8 C75.2 97.7, 121.3 97.4, 262.6 94.8 M25.5 95.9 C108.3 98.3, 192.9 98.3, 263.9 95.3 M264 96 C271.1 94.6, 275.7 99.7, 276.5 109.7 M264.7 96.6 C274.4 95.5, 276.5 99.7, 276.7 110.2 M276 109.9 C276.7 125.9, 277.3 140.3, 275.6 162 M275.3 108.1 C274.9 122.4, 276.1 135.2, 276.4 160.9 M276 160 C274.6 167.7, 271.1 171.9, 262.7 174.2 M277.3 160.6 C274.9 166.7, 269.5 173, 261.7 169.7 M264.1 171.6 C178 174.2, 88.9 172.8, 27.8 173 M263.2 172.8 C206.7 171.2, 148.4 171.5, 26.8 171.8 M26 172 C19.6 173.8, 16 167.5, 12.3 158.6 M27.5 170.3 C18.5 174.1, 13 169.1, 16.3 161.2 M13.6 161.7 C16.1 141, 15.7 127.4, 14.4 109.3 M13.5 158.9 C13.2 140, 13.7 121.8, 14.3 108.6 M14 108 C14.7 101.7, 18.5 94.4, 27.3 94 M14.8 109.6 C15.5 99.3, 18.8 96.8, 27.6 97.7 M26 96 C26 96, 26 96, 26 96 M26 96 C26 96, 26 96, 26 96"/><text class="sk-t sk-b" x="145" y="127.4" font-size="22" text-anchor="middle">weights</text><text class="sk-t sk-cq" x="145" y="155.6" font-size="19.5" text-anchor="middle">4.5 ms</text><path class="sk-l0 sk-dash" d="M14.4 200.8 C128.2 197.8, 243.5 198.2, 585.8 200.5 M13.9 199.6 C226.3 198.4, 438.1 199, 586.2 199.6"/><text class="sk-t" x="14" y="242" font-size="21" text-anchor="start">one chat of almost 128K tokens</text><path class="sk-f2" d="M26 258L264 258Q276 258 276 270L276 322Q276 334 264 334L26 334Q14 334 14 322L14 270Q14 258 26 258Z"/><path class="sk-l2" d="M25.7 258.6 C74.6 257.1, 120.3 258.9, 264.8 257.6 M26.1 258.4 C119.3 257.7, 213.4 258.5, 264.7 258.7 M264 258 C272.1 260, 276.3 264.1, 277.3 269.7 M263 258.1 C272.2 255.9, 278.1 263.7, 277.6 270.7 M276.6 268.7 C277.1 288.4, 274.7 309.2, 276.8 324 M275 270.5 C276.1 289.7, 275.5 309.8, 275.9 320.9 M276 322 C274.3 330.8, 270.2 333.8, 262.9 335.6 M277 322.8 C274.6 331.9, 273.9 333.2, 266.1 335.3 M265.2 335.1 C213 335.3, 162.9 336.1, 27.8 332.2 M264 334.8 C190.6 333.2, 116.4 333.9, 25.2 334 M26 334 C16.3 332, 16 330.6, 14.4 324 M25.4 332.4 C19.4 334.5, 14.8 330.7, 14.1 323.5 M15.9 321.7 C11.7 307.7, 13.7 296.6, 15.2 267.9 M14.9 322.2 C14.5 301.7, 14.8 281.5, 13.5 270.1 M14 270 C15.5 260.4, 16.2 257.8, 26.4 259.8 M15.7 270.2 C15.2 264, 20.5 259.1, 24.4 260.2 M26 258 C26 258, 26 258, 26 258 M26 258 C26 258, 26 258, 26 258"/><text class="sk-t sk-b" x="145" y="289.4" font-size="22" text-anchor="middle">weights</text><text class="sk-t sk-cq" x="145" y="317.6" font-size="19.5" text-anchor="middle">4.5 ms</text><path class="sk-f4" d="M296 258L552 258Q564 258 564 270L564 322Q564 334 552 334L296 334Q284 334 284 322L284 270Q284 258 296 258Z"/><path class="sk-l4 sk-hatch" d="M286.8 261.2 C286.8 261.2, 286.8 261.2, 286.8 261.2 M286.8 261.2 C286.8 261.2, 286.8 261.2, 286.8 261.2 M288.5 274.3 C289.8 271.4, 293.6 265.3, 298.1 259.8 M287.3 274.7 C289.8 270.3, 293.7 268.8, 298.5 262 M289.4 287.6 C295 281.2, 300.3 275, 311.6 259.8 M286.6 288 C295.6 277.7, 306.3 267.3, 311.5 261.6 M285.7 301.1 C300.6 288.9, 309.6 273.2, 321.8 262.5 M285.7 301.5 C297.9 290.1, 309.8 277.3, 323.1 260.5 M289.2 315.5 C301.8 299.4, 316.4 285.4, 336.7 259.8 M287.1 314.9 C301.5 299.3, 317.7 279.5, 334.7 261.8 M286.1 327.5 C309.6 302.2, 335.1 273.2, 346.9 260.1 M287.1 329.3 C301.2 312.4, 315.8 295.5, 345.5 260.9 M292.9 337 C308.9 317.3, 328 293.3, 357.8 262.6 M292.9 335.6 C309.5 317.2, 325.2 297.2, 359.1 261.8 M305.2 336.1 C318.8 319.9, 332.1 304.5, 371.3 260.6 M305 336 C327.2 310.9, 349.2 285.7, 369.9 260.9 M319 338.3 C340.4 309.2, 362.1 283.6, 383 259.2 M317.2 337.1 C339.3 311.5, 362 285.3, 381.5 261.2 M331 335.3 C345.5 317.6, 357.6 303.7, 393.1 262.5 M328.8 336.9 C355.1 306.7, 381.6 275.5, 393.7 261.2 M339.1 338.2 C359.9 313.2, 379.6 290.1, 405.4 259.2 M341.6 336.3 C356.9 317.6, 371 300.1, 406.7 261.3 M355 337.1 C368.8 321.1, 382.3 302.4, 416.4 261.7 M352.9 336.1 C370 314.6, 389.6 293.4, 418.2 261.3 M366.5 336.4 C378.3 322.5, 394.3 302.7, 430.5 263 M365.3 337.2 C382.7 314.9, 400.8 296, 429.1 261.3 M374.5 337.2 C403 309, 427.9 279.5, 440.6 261.9 M375.7 337.1 C400.7 307.6, 423.8 279.9, 442.1 261.4 M387.6 336.6 C412.7 308.3, 441.6 276.5, 452.4 259.1 M388.8 335.8 C405.7 313.9, 424.6 293.9, 454.4 260 M401.5 336.9 C416 319, 433.5 298, 464.7 261.6 M400.9 336.7 C417.1 316.9, 434.9 297.9, 466 260.7 M410.5 336.9 C427.5 320.6, 444.9 300, 475.7 260.2 M412.8 335.7 C437.3 305.9, 462.3 277.8, 477.8 261.3 M423.7 334.8 C445.4 311.5, 465.2 289.7, 489.7 260.9 M424.1 336 C447.1 309, 467.9 284.2, 490.2 261.3 M436.6 337.2 C448.6 321.6, 461.6 304.3, 502.4 262.1 M435.1 337.2 C458.6 308.5, 482.3 281.5, 502.2 261.5 M445.9 337.3 C462 318.9, 479.2 301.1, 511.6 259.1 M448.2 336 C470.9 309, 496.2 281.2, 514.4 259.9 M462 336.4 C472.4 318.5, 486.2 304.2, 523.8 261.9 M459.7 336.8 C478.7 314.1, 497.2 290.9, 524.9 261.2 M470.5 334.9 C486.8 317.4, 506.6 296.5, 539.7 259 M472.3 337.2 C492 313.6, 508.9 294, 538.1 260.4 M483.1 337.2 C501.8 315.4, 517.4 295.4, 548.1 260.8 M483.7 336.6 C506.4 309.5, 529 284.1, 548.1 260.8 M496.5 337.7 C519.7 307.7, 545.4 279.1, 562.7 260.7 M495.9 336.6 C507.2 320.2, 522.3 305.3, 560.4 261.3 M506.6 334.8 C520.2 323.5, 530.7 308.3, 560.5 274.4 M508.5 337.3 C526.2 313.6, 545.6 292.4, 560.7 274.2 M521 334.5 C532.4 318.5, 547.4 301.5, 562.5 286.8 M519.3 336.8 C530.8 323.6, 541.5 310.2, 560.1 289.9 M529.9 337.1 C542.8 322, 552.6 309.2, 559.1 303 M532.4 336.2 C538.6 326.3, 547.7 317.2, 561.5 302.1 M543.4 337.6 C549.2 327.8, 553.9 322.6, 561 315.9 M544.1 335.7 C549.8 327.8, 557.4 322.2, 560.4 315.4 M555.4 336.7 C556.9 334.4, 558.9 331.7, 560.6 330 M555.7 336 C557.1 334.2, 558.7 332.6, 561.2 329.7"/><path class="sk-l4" d="M297.3 256.8 C347.6 258.1, 400.1 258.2, 551.4 258.3 M296.8 258.8 C356.9 256.8, 417.1 256.6, 551.7 258.2 M552 258 C561.1 259, 564.8 262.1, 566 272 M553.7 257.7 C558 259.3, 562.6 260.7, 566.5 269.1 M565.2 269.8 C564.1 282.9, 563.2 295.2, 565.9 323.9 M565 270.8 C564.5 284.6, 564.3 299.4, 563.3 321.2 M564 322 C561.9 332, 561.7 333.8, 551.2 334.9 M564.7 323 C562.3 330.1, 561.1 336.4, 553.4 334 M550.7 332.9 C483.8 338.1, 420.3 337.4, 297.7 333.1 M552.8 334.8 C453.8 335, 356.9 334.2, 295.5 334.3 M296 334 C287.4 332.5, 285.9 331.7, 282 322.9 M297.7 332.6 C290.2 332.9, 281.7 330.3, 281.8 323.8 M283.9 324 C283.1 302.1, 283.1 283.1, 286 268.9 M284.2 321.2 C283.6 311.8, 283.8 300, 284.8 269.7 M284 270 C282 261.5, 288.2 259.2, 295.5 259.2 M282.1 268.8 C284.9 261.6, 287.1 259.3, 296.3 255.7 M296 258 C296 258, 296 258, 296 258 M296 258 C296 258, 296 258, 296 258"/><text class="sk-t sk-b" x="424" y="289.4" font-size="22" text-anchor="middle">its notes</text><text class="sk-t sk-cq" x="424" y="317.6" font-size="19.5" text-anchor="middle">5.1 ms</text><text class="sk-t sk-b" x="300" y="382" font-size="21" text-anchor="middle">The next token reads all of it again.</text><text class="sk-t sk-cq" x="300" y="410" font-size="19.5" text-anchor="middle">least times on an H100</text></svg><figcaption>In short: a step reads the weights once, and it also reads all the notes of every conversation in the batch. For one chat of almost 128K tokens, the notes take longer to read than the model. A chat of 4,096 tokens adds only 0.16 ms, so the picture leaves its notes out. Least times on an H100, from bandwidth alone.</figcaption></figure>

I also measured a small model, Qwen2.5-0.5B on an Apple M5 Pro. This is not a running server. I timed one step at a fixed length, again and again, and kept the fastest run.

<figure class="fig"><svg viewBox="0 0 760 320" role="img" aria-label="Decode step time as the context grows, for 1 and 16 sequences."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="264.0" x2="610" y2="264.0"/><text class="t-tick" x="56" y="268.0" text-anchor="end">0</text><line class="grid" x1="64" y1="225.0" x2="610" y2="225.0"/><text class="t-tick" x="56" y="229.0" text-anchor="end">10</text><line class="grid" x1="64" y1="186.0" x2="610" y2="186.0"/><text class="t-tick" x="56" y="190.0" text-anchor="end">20</text><line class="grid" x1="64" y1="147.0" x2="610" y2="147.0"/><text class="t-tick" x="56" y="151.0" text-anchor="end">30</text><line class="grid" x1="64" y1="108.0" x2="610" y2="108.0"/><text class="t-tick" x="56" y="112.0" text-anchor="end">40</text><line class="grid" x1="64" y1="69.0" x2="610" y2="69.0"/><text class="t-tick" x="56" y="73.0" text-anchor="end">50</text><line class="grid" x1="64" y1="30.0" x2="610" y2="30.0"/><text class="t-tick" x="56" y="34.0" text-anchor="end">60</text><text class="t-tick" x="64.0" y="284" text-anchor="middle">0</text><text class="t-tick" x="200.5" y="284" text-anchor="middle">2,048</text><text class="t-tick" x="337.0" y="284" text-anchor="middle">4,096</text><text class="t-tick" x="473.5" y="284" text-anchor="middle">6,144</text><text class="t-tick" x="610.0" y="284" text-anchor="middle">8,192</text><line class="axis" x1="64" y1="264" x2="610" y2="264"/><polyline class="l1" points="72.5,226.5 132.2,226.5 337.0,221.1 610.0,216.5"/><g class="mark"><title>batch 1, 128 tokens of context: 9.6 ms per step</title><circle class="s1 ring" cx="72.5" cy="226.5" r="5"/></g><g class="mark"><title>batch 1, 1,024 tokens of context: 9.6 ms per step</title><circle class="s1 ring" cx="132.2" cy="226.5" r="5"/></g><g class="mark"><title>batch 1, 4,096 tokens of context: 11.0 ms per step</title><circle class="s1 ring" cx="337.0" cy="221.1" r="5"/></g><g class="mark"><title>batch 1, 8,192 tokens of context: 12.2 ms per step</title><circle class="s1 ring" cx="610.0" cy="216.5" r="5"/></g><text class="t-note" x="622" y="220.5" text-anchor="start">batch 1: 12.2 ms</text><polyline class="l2" points="72.5,222.4 132.2,199.1 337.0,141.9 610.0,66.7"/><g class="mark"><title>batch 16, 128 tokens of context: 10.7 ms per step</title><circle class="s2 ring" cx="72.5" cy="222.4" r="5"/></g><g class="mark"><title>batch 16, 1,024 tokens of context: 16.6 ms per step</title><circle class="s2 ring" cx="132.2" cy="199.1" r="5"/></g><g class="mark"><title>batch 16, 4,096 tokens of context: 31.3 ms per step</title><circle class="s2 ring" cx="337.0" cy="141.9" r="5"/></g><g class="mark"><title>batch 16, 8,192 tokens of context: 50.6 ms per step</title><circle class="s2 ring" cx="610.0" cy="66.7" r="5"/></g><text class="t-note" x="622" y="70.7" text-anchor="start">batch 16: 50.6 ms</text><text class="t-tick" x="337" y="310" text-anchor="middle">tokens in the context of each sequence</text><text class="t-tick" x="14" y="18" text-anchor="start">ms per decode step</text></svg><figcaption>Time per decode step as the context grows, on Qwen2.5-0.5B (Apple M5 Pro GPU). From 128 to 8,192 tokens, the step grows from 9.6 to 12.2 ms for one sequence. For sixteen it grows from 10.7 to 50.6 ms, 4.7 times.</figcaption></figure>

For **one** sequence the step grows slowly, from 9.6 ms at 128 tokens to 12.2 ms at 8,192. Its cache is only 96 MiB at 8,192 tokens, tiny next to the 0.99 GB of weights. For **16** sequences the step takes 10.7 ms at 128 tokens and **50.6 ms** at 8,192. Their notes are then 1.5 GiB, more than the weights, and every step reads all of it. But reading is not the only cost that grows. Longer texts also need more arithmetic, and this simple cache copies its notes to a new place in every step. The test does not separate the three.

A slower step can still serve more people. At 8,192 tokens, a step of 12.2 ms means 1,000 ÷ 12.2 = 82 tokens per second for one conversation. With 16, each would get only 20, but together they would get 316. That is about 4 times as much, and each person waits longer. These are rates worked out from one step, not from a long run.

So [smaller notes](inference-smaller-kv-cache.md#smaller-notes-share-compress-round) help twice: more conversations fit, and each step has less to read.

## Summary

> [!TAKEAWAYS]
> - The notes get what is left after the weights and the working memory. Divide that room by the notes of one conversation, and round down.
> - With 10% kept for working memory, one 80 GB H100 fits **104** conversations of 4,096 tokens with Llama 3.1 8B. At 32,768 tokens it fits **13**, and at 128K only **3**, which cannot grow any more.
> - That number caps the batch. It is a snapshot, because every conversation keeps growing.
> - For a best case, count one read of the weights and one read of the notes of every conversation. On an H100 SXM, 104 chats of 4,096 tokens need at least **21.1 ms** per step. Only 4.5 ms of that is for the weights.

Can you answer these without looking back?

<details>
<summary>How many conversations of 8,192 tokens fit on the same H100?</summary>

426,784 ÷ 8,192 = 52.1, so 52. Twice the length gives half the conversations.

</details>

<details>
<summary>Why do 13 chats of 32,768 tokens have the same least time per step as 104 chats of 4,096?</summary>

Both batches hold 425,984 tokens. So both bring the same bytes of notes, and both read the weights once. The real times can differ, because 104 new tokens need more arithmetic than 13.

</details>

<details>
<summary>A GPU has twice the bandwidth but the same memory. What changes?</summary>

The time to read the bytes halves, so the least time of a step halves too. A real step may gain less, because the arithmetic and the start of each kernel do not get faster. The number of conversations that fit stays the same, because it depends only on capacity.

</details>

<details>
<summary>The script behind the numbers</summary>

The H100 times and the slot counts come from `p2_kv_numbers.py`:

```text
== 4. One decode step of Llama 3.1 8B on an H100 must read (3.35 TB/s)
  weights stored 16.1 GB, read in every step 15.0 GB -> at least 4.5 ms
  one 128K-token cache 17.2 GB (16 GiB) -> at least 5.1 ms more
  on an 80 GB H100, after the weights: room for 3 such conversations at full length (63.9 GB / 17.2 GB)
  104 conversations of 4,096 tokens: 55.8 GB of cache -> 16.7 ms more, 21.1 ms for the step
  a batch of n conversations: bytes of cache, least time for a step, most tokens per second (bandwidth alone)
      1 x  4,096 tokens:  0.54 GB,  4.64 ms,  215 for each,   215 together
     28 x  4,096 tokens: 15.03 GB,  8.97 ms,  112 for each, 3,122 together
    104 x  4,096 tokens: 55.83 GB, 21.15 ms,   47 for each, 4,918 together
     13 x 32,768 tokens: 55.83 GB, 21.15 ms,   47 for each,   615 together
  room for notes with 10% kept back: 55,939,477,504 bytes = 426,784 tokens; 104 x 4,096 = 425,984, left 800; in blocks of 16 tokens: 50 blocks
```

The timings of the small model come from `p2_timing.py`, which is shown on [the page on the KV cache](llm-inference-2-kv-cache.md#summary).

</details>

**Next:** [A smaller KV cache](inference-smaller-kv-cache.md). It shows four ways to shrink the notes, and how many conversations then fit on real GPUs.

## References

1. W. Kwon et al. [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180). SOSP 2023. (Figure 1; 800 KB per token for OPT-13B.)
2. NVIDIA, [H100 Tensor Core GPU](https://www.nvidia.com/en-us/data-center/h100/) (the SXM version: 3.35 TB/s memory bandwidth, 80 GB) and the [H100 PCIe product brief](https://www.nvidia.com/content/dam/en-zz/Solutions/gtcs22/data-center/h100/PB-11133-001_v01.pdf) (about 2 TB/s).
3. Model config: [Llama 3.1 8B](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct).

