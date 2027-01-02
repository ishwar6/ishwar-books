---
title: "The Big Idea: One Memory, Many Readers"
description: "The first pages of the paper in its own words: a larger model whose memory of a text is four times smaller. We rebuild its main chart and read its second one dot by dot."
part: 1
covers: "Title, Abstract, Figures 1 and 2, §1"
date: 2027-01-02
tags: [deepseek, kv-cache, long-context, mixture-of-experts, llm]
---

The archive house has 40 floors. In the old house, almost every floor had its own cabinet about the same book. Carrying a book in meant filling dozens of cabinets.

In the new house there are four. Nearly all other floors walk to the nearest cabinet below them. Only for the newest lines of the book does each floor still keep notes of its own. The book is described less often, and yet the house answers better than before.

That is DeepSeek-V4.1-Flash, and a floor is one **layer** of the model. This page shows the idea in the paper's own words. Each box holds a piece of the paper, and then what it means.

## The title {§Title}

> [!PAPER] · Title · page 1
> [![The title of the paper](/img/papers/deepseek-v41/p1-title.png)](/img/papers/deepseek-v41/p1-title.png)
>
> **What it says:** "DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression"
>
> **What it means:**
>
> A **token** is a piece of text, often a word or a part of one. While a model reads, it stores numbers for each token, called keys and values. Later tokens can look them up, so the whole old text need not be read again. This memory is the **KV cache**.
>
> "Compression" means to keep it in fewer bytes. So the title does not promise a cleverer model. It promises a model that needs less room.

## The problem {§Abstract}

> [!PAPER] · Abstract · page 1
> [![Agents read much, reading is expensive, and caches are large](/img/papers/deepseek-v41/p1-problem.png)](/img/papers/deepseek-v41/p1-problem.png)
>
> **What it says:** work has become "increasingly input-heavy". Reading, called prefill, "remains computationally expensive", and "large KV caches continue to strain HBM and SSD capacity".
>
> **What it means:**
>
> "Input-heavy" means that the model reads far more than it writes. An agent opens files, pages and tool results, and answers with a few lines. HBM is the fast memory on the GPU, and SSD is the disk. [The Background page](background-the-road-to-v4-1.md) counts such a session.

There are three costs: the work of reading, the room for the memory, and the time to move it. V4.1 works on all three: it calculates less, stores less, and so has less to move.

## The model in four numbers {§Abstract}

> [!PAPER] · Abstract · page 1
> [![552B weights, a million tokens, 16B active for writing and 8B for reading](/img/papers/deepseek-v41/p1-model.png)](/img/papers/deepseek-v41/p1-model.png)
>
> **What it says:** the model has "552B backbone parameters" and contexts "of up to one million tokens". It "activates 16B parameters per token during decode but only 8B parameters during prefill".
>
> **What it means:**
>
> **Parameters**, or weights, are the trained numbers of a model. B is a billion. The model is a **mixture of experts**: it has many groups of weights, and each token uses only a few. So 552 billion are there, and 16 billion work on a token. "Backbone" means the main part. Beside it stand [tables with another 196 billion](part-8-look-up-and-guess-ahead.md).
>
> The new part is the second number. While the model reads (**prefill**), only 8 billion work. While it writes (**decode**), it is 16 billion. Most tokens of a long text pass only half of the floors. The last 128 tokens also pass the other half. The upper half still knows the whole text, because it uses a cabinet that the lower half has filled.

V4-Flash had 284 billion weights and 13 billion at work. So the main part of V4.1-Flash is almost twice as large. A usual design would also have a larger memory. Here it got smaller.

## Smaller in two places {§Abstract}

> [!PAPER] · Abstract · page 1
> [![890 bytes per token on the GPU, and one eighth on disk](/img/papers/deepseek-v41/p1-bytes.png)](/img/papers/deepseek-v41/p1-bytes.png)
>
> **What it says:** "cross-layer KV cache reuse" and "FP4 KV caching" reduce the global cache to "890 bytes per token, roughly 1/4" of V4-Flash. With "SWA Bounded Replay", the persistent cache falls to "roughly 1/8".
>
> **What it means:**
>
> "Cross-layer reuse" is the shared cabinet. "FP4" is a number with only 4 bits. Both make the **global** cache smaller, the one that grows with the text and lies on the GPU.
>
> The **persistent** cache is the long-lived copy, for a text that may come back. There, V4.1 also leaves out a part that V4 stored: the **windows**, the notes of each layer about the newest 128 tokens. V4 saved a copy of them at each question and each answer. V4.1 computes them again, quickly and nearly the same.

Where do a quarter and an eighth come from? Start on the GPU. The idea in one sentence: if a text has $$N$$ tokens and each leaves $$b$$ bytes, the memory is

$$
\text{memory} = b \times N
$$

With 890 bytes and 1,048,576 tokens, that is 933 million bytes, or 0.93 GB. A server cannot change $$N$$, because the visitor brings the text. It can only change $$b$$.

Our script rebuilds $$b$$ for four generations from the published settings:

[![Terminal: bytes per token of four models, and how many texts fit in 40 GB](/img/papers/deepseek-v41/v41_part1_room-run.png)](/img/papers/deepseek-v41/v41_part1_room-run.png)

We also asked what each of the two cuts gives alone. In V4.1, three lists have one entry for two tokens, and one list has an entry for each. So two tokens leave five entries. With the number formats of V4, an entry has 652 bytes. That would be $$5 \times 652 / 2 = 1{,}630$$ bytes for a token. With the new formats it has 356, and $$5 \times 356 / 2 = 890$$.

 So the new plan of lists gives a factor of about 2.2, and smaller numbers give about 1.8. The plan contains more than sharing: V4.1 also presses the text less. Sharing alone is counted in [Part 4](part-4-one-memory-for-many-layers.md). Together:

$$
\frac{3{,}514}{1{,}630} \times \frac{1{,}630}{890} \approx 2.16 \times 1.83 \approx 3.95
$$

<figure class="fig sketch"><svg viewBox="0 0 600 300" role="img" aria-label="Three stairs going down. 3,514 bytes in V4-Flash. 1,630 bytes with the new plan of lists. 890 bytes when the numbers also have 4 bits."><path class="sk-f2" d="M32 40L178 40Q190 40 190 52L190 248Q190 260 178 260L32 260Q20 260 20 248L20 52Q20 40 32 40Z"/><path class="sk-l2" d="M29.8 38.6 C63.1 41.3, 90.5 41, 176.3 38.6 M31.4 39.8 C82 41.6, 134.7 41.6, 177.9 39.2 M178 40 C185.1 38.6, 189.7 43.7, 190.5 53.7 M178.7 40.6 C188.4 39.5, 190.5 43.7, 190.7 54.2 M190 53.9 C191.5 114.3, 192.1 173.1, 189.6 250 M189.3 52.1 C187.4 105.1, 188.7 156.5, 190.4 248.9 M190 248 C188.6 255.7, 185.1 259.9, 176.7 262.2 M191.3 248.6 C188.9 254.7, 183.5 261, 175.7 257.7 M178.2 259.5 C125.7 261.9, 69.8 260.2, 34.2 261.3 M177 261 C143.1 259.4, 106.9 259.8, 33 259.8 M32 260 C25.6 261.8, 22 255.5, 18.3 246.6 M33.5 258.3 C24.5 262.1, 19 257.1, 22.3 249.2 M19.6 249.7 C22 181.2, 21.6 119.7, 20.4 53.3 M19.5 246.9 C18 174.7, 18.5 103.2, 20.3 52.6 M20 52 C20.7 45.7, 24.5 38.4, 33.3 38 M20.8 53.6 C21.5 43.3, 24.8 40.8, 33.6 41.7 M32 40 C32 40, 32 40, 32 40 M32 40 C32 40, 32 40, 32 40"/><text class="sk-t sk-b" x="105" y="131.2" font-size="20" text-anchor="middle">3,514</text><text class="sk-t" x="105" y="156.8" font-size="20" text-anchor="middle">bytes</text><text class="sk-t sk-cq" x="105" y="182.4" font-size="19.5" text-anchor="middle">V4-Flash</text><path class="sk-f4" d="M227 148L373 148Q385 148 385 160L385 248Q385 260 373 260L227 260Q215 260 215 248L215 160Q215 148 227 148Z"/><path class="sk-l4" d="M227.9 149.9 C255.6 146, 287.1 147, 372.6 149.3 M226.8 147 C281.7 146.6, 334.9 148.2, 373.4 146.9 M373 148 C382.8 146.1, 385 150.7, 385.9 158.5 M372.8 148.4 C379.8 149.2, 383.8 152.7, 386.1 161.4 M385.3 158.1 C384 181.5, 385.3 202.5, 383 250 M385.3 160.3 C385.2 179.8, 384.5 197.9, 384 247.9 M385 248 C385.7 254, 379.6 262.1, 371.8 259.7 M386.1 246.5 C386.3 256.3, 380.7 260.1, 372.9 262 M371.6 260.4 C316.5 259.3, 258.7 261.1, 229.2 261.7 M373.6 261 C333.2 260.4, 291.3 259.9, 227 259.9 M227 260 C221.1 259.9, 217 253.9, 216.5 246.1 M225.3 258.4 C219.9 261.3, 214.9 256.9, 213.6 246.8 M213.6 246.5 C214.7 223, 215.4 195.7, 215.8 161.8 M215.2 247.5 C214.7 223, 214 198.9, 214.9 159.2 M215 160 C216.1 149.8, 220.6 147.1, 225.6 147.9 M216.2 160.9 C216.4 150.1, 218.1 146.4, 227 147.5 M227 148 C227 148, 227 148, 227 148 M227 148 C227 148, 227 148, 227 148"/><text class="sk-t sk-b" x="300" y="198" font-size="20" text-anchor="middle">1,630</text><text class="sk-t" x="300" y="223.6" font-size="20" text-anchor="middle">bytes</text><path class="sk-f3" d="M422 200L568 200Q580 200 580 212L580 248Q580 260 568 260L422 260Q410 260 410 248L410 212Q410 200 422 200Z"/><path class="sk-l3" d="M421.7 200.7 C452.4 198.7, 479.3 200.8, 568.9 199.5 M422.2 200.4 C479.2 199.5, 537.4 200.4, 568.9 200.9 M568 200 C576.1 202, 580.3 206.1, 581.3 211.7 M567 200.1 C576.2 197.9, 582.1 205.7, 581.6 212.7 M580.6 210.7 C580.9 224.5, 578.6 239.4, 580.8 250 M579 212.5 C580.3 225.7, 579.7 239.8, 579.9 246.9 M580 248 C578.3 256.8, 574.2 259.8, 566.9 261.6 M581 248.8 C578.6 257.9, 577.9 259.2, 570.1 261.3 M569.5 261.3 C536.4 260.5, 505.9 261.5, 424.2 257.8 M568 261 C523.4 259.1, 477.8 260, 421.1 260.1 M422 260 C412.3 258, 412 256.6, 410.4 250 M421.4 258.4 C415.4 260.5, 410.8 256.7, 410.1 249.5 M411.9 247.7 C407.9 237.8, 409.9 230.8, 411.2 209.9 M410.9 248.2 C410.5 233.9, 410.8 220, 409.5 212.1 M410 212 C411.5 202.4, 412.2 199.8, 422.4 201.8 M411.7 212.2 C411.2 206, 416.5 201.1, 420.4 202.2 M422 200 C422 200, 422 200, 422 200 M422 200 C422 200, 422 200, 422 200"/><text class="sk-t sk-b" x="495" y="236.8" font-size="20" text-anchor="middle">890 bytes</text><path class="sk-l0" d="M195.1 69.3 C205.6 72.5, 240.3 77.7, 257.9 89.5 C275.5 101.3, 293.7 131.9, 300.8 140.2 M196.3 71 C206.7 74.2, 239.7 78.7, 257.1 90.4 C274.4 102.1, 293.3 133.1, 300.6 141.3"/><path class="sk-l0" d="M300.6 139.5 C298 138.9, 296.3 137.5, 288.8 133 M300.3 140.4 C297.8 138.8, 295.3 137, 289 133"/><path class="sk-l0" d="M300.1 140.6 C299.6 137.4, 300.3 135.3, 301.4 126.6 M299.7 140.1 C300.4 137, 300.6 133.3, 301.2 127.1"/><text class="sk-t" x="330" y="66" font-size="21" text-anchor="middle">a new plan</text><text class="sk-t sk-c4" x="330" y="94" font-size="20" text-anchor="middle">2.2 times less</text><path class="sk-l0" d="M392.6 159.6 C401.6 160.7, 429 159.8, 445.2 165.6 C461.3 171.4, 482 189.5, 489.6 194.3 M391.8 158.6 C400.8 159.9, 428.4 161.1, 444.6 166.7 C460.7 172.4, 481 188.3, 488.8 192.7"/><path class="sk-l0" d="M489.2 193.8 C488.1 192.6, 484.3 193.3, 477 190.3 M490 194.3 C485.9 193, 482.6 192, 477.8 190.4"/><path class="sk-l0" d="M490.3 193.4 C489.2 192, 488.8 188.1, 487.2 182 M490.1 194 C489.3 190, 487.9 185.7, 486.9 181"/><text class="sk-t" x="494" y="132" font-size="21" text-anchor="middle">4-bit numbers</text><text class="sk-t sk-c3" x="494" y="160" font-size="20" text-anchor="middle">1.8 times less</text><text class="sk-t" x="300" y="290" font-size="20" text-anchor="middle">for each token of the text</text></svg><figcaption>Two cuts, one after the other. The step in the middle is our own count. Such a model does not exist.</figcaption></figure>

Now the disk. In V4, by the paper, about half of it was global memory and about half was windows of recent text. Call each half $$\tfrac12$$. V4.1 stores no windows there, and its global memory is a quarter:

$$
\frac12 \times \frac14 = \frac18
$$

<figure class="fig sketch"><svg viewBox="0 0 600 290" role="img" aria-label="What lies on disk. In V4: half global memory, half windows. In V4.1: the windows are gone and the global memory is a quarter. One eighth is left."><text class="sk-t sk-b" x="130" y="74" font-size="23" text-anchor="middle">V4</text><path class="sk-f2" d="M182 36L358 36Q370 36 370 48L370 90Q370 102 358 102L182 102Q170 102 170 90L170 48Q170 36 182 36Z"/><path class="sk-l2" d="M179.8 34.6 C219.1 37.5, 252.5 37.2, 356.3 34.6 M181.4 35.8 C242.5 37.9, 305.7 38, 357.9 35.2 M358 36 C365.1 34.6, 369.7 39.7, 370.5 49.7 M358.7 36.6 C368.4 35.5, 370.5 39.7, 370.7 50.2 M370 49.9 C370.6 62.8, 371.2 74.1, 369.6 92 M369.3 48.1 C369 59.7, 370.2 69.8, 370.4 90.9 M370 90 C368.6 97.7, 365.1 101.9, 356.7 104.2 M371.3 90.6 C368.9 96.7, 363.5 103, 355.7 99.7 M358.2 101.5 C294.8 104.1, 227.9 102.4, 184.2 103.3 M357 103 C315.8 101.3, 272.4 101.7, 183 101.8 M182 102 C175.6 103.8, 172 97.5, 168.3 88.6 M183.5 100.3 C174.5 104.1, 169 99.1, 172.3 91.2 M169.6 91.7 C172.1 74.3, 171.7 64, 170.4 49.3 M169.5 88.9 C169.3 73.7, 169.8 59.2, 170.3 48.6 M170 48 C170.7 41.7, 174.5 34.4, 183.3 34 M170.8 49.6 C171.5 39.3, 174.8 36.8, 183.6 37.7 M182 36 C182 36, 182 36, 182 36 M182 36 C182 36, 182 36, 182 36"/><text class="sk-t" x="270" y="75.8" font-size="20" text-anchor="middle">global</text><path class="sk-f4" d="M386 36L562 36Q574 36 574 48L574 90Q574 102 562 102L386 102Q374 102 374 90L374 48Q374 36 386 36Z"/><path class="sk-l4" d="M386.9 37.9 C420.6 33.8, 458.1 34.7, 561.6 37.3 M385.8 35 C451.8 34.4, 516.2 36, 562.4 34.9 M562 36 C571.8 34.1, 574 38.7, 574.9 46.5 M561.8 36.4 C568.8 37.2, 572.8 40.7, 575.1 49.4 M574.3 46.1 C572.6 58.6, 573.9 68.6, 572 92 M574.3 48.3 C574.1 57.7, 573.4 65.6, 573 89.9 M574 90 C574.7 96, 568.6 104.1, 560.8 101.7 M575.1 88.5 C575.3 98.3, 569.7 102.1, 561.9 104 M560.6 102.4 C493.8 101.2, 424.4 103, 388.2 103.7 M562.6 103 C513.9 102.3, 463.6 101.8, 386 101.9 M386 102 C380.1 101.9, 376 95.9, 375.5 88.1 M384.3 100.4 C378.9 103.3, 373.9 98.9, 372.6 88.8 M372.6 88.5 C374 78.5, 374.7 64.7, 374.8 49.8 M374.2 89.5 C373.9 77.8, 373.2 66.6, 373.9 47.2 M374 48 C375.1 37.8, 379.6 35.1, 384.6 35.9 M375.2 48.9 C375.4 38.1, 377.1 34.4, 386 35.5 M386 36 C386 36, 386 36, 386 36 M386 36 C386 36, 386 36, 386 36"/><text class="sk-t" x="474" y="75.8" font-size="20" text-anchor="middle">windows</text><text class="sk-t sk-b" x="110" y="194" font-size="23" text-anchor="middle">V4.1</text><path class="sk-f3" d="M182 156L208 156Q220 156 220 168L220 210Q220 222 208 222L182 222Q170 222 170 210L170 168Q170 156 182 156Z"/><path class="sk-l3 sk-hatch" d="M172.7 159.4 C172.7 159.4, 172.7 159.4, 172.7 159.4 M172.7 159.4 C172.7 159.4, 172.7 159.4, 172.7 159.4 M172 173.1 C178.6 168.7, 180.2 164.2, 184.7 161 M172.9 173.6 C177.4 167, 182.1 162.5, 185.5 159.9 M174.8 186.5 C177.4 182.1, 185.2 175.7, 198.9 160.1 M172.5 187.1 C178.7 179.3, 186.1 171.6, 197.2 158.1 M172.8 200.9 C182.8 190.1, 190.8 180.7, 207.6 158.1 M173.2 199.4 C180.1 191, 189.4 180.9, 208.2 157.9 M171.5 214.8 C190.9 193.1, 209.1 173.2, 219.8 159.6 M173.3 213 C186.3 201, 197.8 184.5, 217.9 160.6 M178 224.1 C187.7 212.4, 194.2 203.6, 220.3 175 M176.4 222.1 C191.3 207, 207.2 190.5, 219.4 174.5 M190.8 222.8 C199.6 212.6, 208.8 204.6, 217.2 190 M188.5 223 C195.9 214.3, 203.7 204.5, 220.3 188.9 M203.1 222.4 C204.1 217.3, 207.2 212, 219.1 201.1 M200.3 222.7 C205.7 217.4, 208.9 213.8, 219.5 202.4 M213.4 222.9 C215.5 220, 216.7 217, 218.7 215.7 M213.6 222.9 C215.2 220.7, 216.9 217.4, 219 216"/><path class="sk-l3" d="M180.4 155.6 C185.9 158.1, 192.8 157.1, 205.9 158.1 M182.6 155.6 C186.9 155.3, 193 155.6, 207.1 156.6 M208 156 C214.4 157.5, 220.6 161.1, 221.7 168.8 M206.1 155.9 C217.7 155.6, 220.4 157.7, 222 167.9 M220.9 167.2 C217.9 178.5, 220.6 194.3, 219.1 212 M220 168.6 C219.2 181.9, 221 196.1, 220.7 210.2 M220 210 C220.3 217.2, 218.1 224, 207 221 M220.9 208.7 C220.9 216.5, 215 220.2, 207.2 222.7 M207.9 224.1 C200.5 220.1, 196.3 220.2, 184.2 220.3 M207.3 223 C200.1 222.1, 190.3 222.1, 182.3 222.2 M182 222 C172.8 222.4, 171.9 217, 169.2 211.5 M182.6 220.5 C175.8 221.7, 171.8 218.5, 171.5 209.2 M170.9 210.8 C171.2 202.5, 170 190.4, 171.6 166.4 M169.4 210.8 C171.1 197.7, 170.3 184.7, 169 169 M170 168 C172 159, 173.2 156.5, 184.2 155.3 M172.1 167.5 C171.1 160.8, 174.8 154.7, 183.9 155.9 M182 156 C182 156, 182 156, 182 156 M182 156 C182 156, 182 156, 182 156"/><text class="sk-t sk-c3 sk-b" x="245" y="196" font-size="24" text-anchor="middle">1/8</text><path class="sk-l3" d="M271.6 106.5 C256.6 117.5, 243.7 126.1, 197.2 150.3 M271 109 C253.7 119.6, 236.9 129.2, 197.6 150.3"/><path class="sk-l3" d="M198.1 150.6 C198.6 147.7, 200.3 145.9, 204.4 138.1 M197.7 150.1 C199.7 147.4, 201.2 144.1, 204.3 138.6"/><path class="sk-l3" d="M197.7 150.2 C200.5 149.6, 203.5 150.6, 211.7 150.6 M197.8 149.8 C201.5 150.3, 204.9 149.8, 211.2 150.1"/><text class="sk-t" x="330" y="140" font-size="20" text-anchor="middle">to a quarter</text><path class="sk-lbad" d="M471.8 107.4 C475.2 118.1, 471.5 134, 472.8 167.4 M473.9 108.8 C472.9 126.4, 474.1 144.3, 475 167.5"/><path class="sk-lbad" d="M474.3 167.4 C472.4 166.3, 471.2 162.7, 467.3 157.6 M474.1 168 C472 164.5, 469.4 160.8, 467 156.6"/><path class="sk-lbad" d="M473.9 168.6 C475.7 166, 477.1 162.9, 481.2 157 M474.2 167.7 C476.4 164.2, 478.8 160.7, 480.6 156.5"/><text class="sk-t" x="474" y="198" font-size="20" text-anchor="middle">not stored</text><text class="sk-t sk-b" x="300" y="268" font-size="23" text-anchor="middle">1/2 × 1/4 = 1/8</text></svg><figcaption>In V4.1, the windows are not kept on disk. What is left shrinks to a quarter.</figcaption></figure>

[Part 5](part-5-only-the-last-128.md) explains how the model lives without the stored windows.

## The chart of page 1 {§Figure 1}

> [!PAPER] · Figure 1 · page 1
> [![Figure 1: test scores on the left, bytes per token on the right](/img/papers/deepseek-v41/p1-figure1.png)](/img/papers/deepseek-v41/p1-figure1.png)
>
> **What it says:** the cache for each token shows "approximately 4-fold and 437-fold reductions" against V4-Flash and the first model.
>
> **What it means:**
>
> Read the right side from top to bottom. The bars soon become too short to see. The first model, from November 2023, left 389,120 bytes for each token. That is a small book for every token. Now it is 890 bytes, about as much as one long paragraph of plain text.
>
> The left side shows four tests for agents. V4.1-Flash has the highest bar in three of them. In Terminal-Bench 3.0 it has 30.0, and two closed models are ahead with 43.3 and 34.4.

Our script gives the same four numbers, and $$389{,}120 / 890 \approx 437$$. The last column of our output turns this into something a server feels. Suppose 40 GB of a GPU are free, and every visitor brings 1,048,576 tokens. Then V4-Flash has room for 10 of them, and V4.1-Flash for 42.

> [!WARNING] What this count does not show
> We count packed bytes of the global memory only. A real server also needs room for the windows, for its bookkeeping and for the weights. The 40 GB are our example.

## The work for one more token {§Figure 2}

A small memory would be little help if the model had to work harder to use it. The second figure of the paper is about that.

> [!PAPER] · Figure 2 · page 5
> [![Figure 2: work per written token against the length of the text](/img/papers/deepseek-v41/p1-figure2.png)](/img/papers/deepseek-v41/p1-figure2.png)
>
> **What it says:** the work is counted "by weighting BF16, FP8, and FP4 operations by 1, 0.5, and 0.25". V4.1-Flash "maintains nearly constant Decode FLOPs as context length increases".
>
> **What it means:**
>
> **FLOPs** are small calculations, such as one multiplication. Some use numbers with 16 bits, some with 8 and some with 4. Many chips can do more of the small ones at once. So the authors count each with a weight, like coins of different value. A **GFLOP** is a billion of them. This is a count of work, not a measured time.

As a formula, with $$n$$ for how many calculations of each kind one token needs:

$$
F = 1 \cdot n_{16} + \tfrac12 \cdot n_{8} + \tfrac14 \cdot n_{4}
$$

With 10 calculations of 16 bits, 20 of 8 bits and 40 of 4 bits, this gives $$10 + 10 + 10 = 30$$. Seventy calculations count as 30.

> [!PAPER] · §1 · page 5
> [![256 times more text, one quarter more work](/img/papers/deepseek-v41/p1-quarter.png)](/img/papers/deepseek-v41/p1-quarter.png)
>
> **What it says:** making the context longer "256-fold, from 4K to 1M, increases its Decode FLOPs by only 1/4".
>
> **What it means:**
>
> A model with ordinary attention compares each new token with all old ones. So with 256 times more text, this part of the work is 256 times larger. In V4.1 a layer looks at no more than 512 chosen entries and its window of 128 tokens, however long the text is. Only the choosing still grows with the text.

We checked this on the figure itself. It is a picture, so we measured where the two blue lines stand, dot by dot:

[![Terminal: readings of two curves of Figure 2](/img/papers/deepseek-v41/v41_part1_flops-run.png)](/img/papers/deepseek-v41/v41_part1_flops-run.png)

<figure class="fig"><svg viewBox="0 0 720 320" role="img" aria-label="Work for one written token, in billions of small calculations, against the length of the text. V4-Flash rises from 16 to 60. V4.1-Flash rises from 20 to 25.6. The lines cross near 100 thousand tokens."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="270.0" x2="560" y2="270.0"/><text class="t-tick" x="56.0" y="274.0" text-anchor="end">0</text><line class="grid" x1="64" y1="190.0" x2="560" y2="190.0"/><text class="t-tick" x="56.0" y="194.0" text-anchor="end">20</text><line class="grid" x1="64" y1="110.0" x2="560" y2="110.0"/><text class="t-tick" x="56.0" y="114.0" text-anchor="end">40</text><line class="grid" x1="64" y1="30.0" x2="560" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">60</text><text class="t-tick" x="64.0" y="290.0" text-anchor="middle">4</text><text class="t-tick" x="188.0" y="290.0" text-anchor="middle">16</text><text class="t-tick" x="312.0" y="290.0" text-anchor="middle">64</text><text class="t-tick" x="374.0" y="290.0" text-anchor="middle">128</text><text class="t-tick" x="436.0" y="290.0" text-anchor="middle">256</text><text class="t-tick" x="498.0" y="290.0" text-anchor="middle">512</text><text class="t-tick" x="560.0" y="290.0" text-anchor="middle">1,024</text><line class="axis" x1="64" y1="270" x2="560" y2="270"/><polyline class="l2" points="64.0,204.6 188.0,202.5 312.0,194.2 374.0,182.6 436.0,161.4 498.0,117.7 560.0,30.4"/><g class="mark"><title>V4-Flash, 4: 16.4</title><circle class="s2 ring" cx="64.0" cy="204.6" r="5"/></g><g class="mark"><title>V4-Flash, 16: 16.9</title><circle class="s2 ring" cx="188.0" cy="202.5" r="5"/></g><g class="mark"><title>V4-Flash, 64: 19.0</title><circle class="s2 ring" cx="312.0" cy="194.2" r="5"/></g><g class="mark"><title>V4-Flash, 128: 21.9</title><circle class="s2 ring" cx="374.0" cy="182.6" r="5"/></g><g class="mark"><title>V4-Flash, 256: 27.2</title><circle class="s2 ring" cx="436.0" cy="161.4" r="5"/></g><g class="mark"><title>V4-Flash, 512: 38.1</title><circle class="s2 ring" cx="498.0" cy="117.7" r="5"/></g><g class="mark"><title>V4-Flash, 1,024: 59.9</title><circle class="s2 ring" cx="560.0" cy="30.4" r="5"/></g><polyline class="l1" points="64.0,189.9 188.0,188.9 312.0,188.1 374.0,186.9 436.0,184.1 498.0,178.7 560.0,167.7"/><g class="mark"><title>V4.1-Flash, 4: 20.0</title><circle class="s1 ring" cx="64.0" cy="189.9" r="5"/></g><g class="mark"><title>V4.1-Flash, 16: 20.3</title><circle class="s1 ring" cx="188.0" cy="188.9" r="5"/></g><g class="mark"><title>V4.1-Flash, 64: 20.5</title><circle class="s1 ring" cx="312.0" cy="188.1" r="5"/></g><g class="mark"><title>V4.1-Flash, 128: 20.8</title><circle class="s1 ring" cx="374.0" cy="186.9" r="5"/></g><g class="mark"><title>V4.1-Flash, 256: 21.5</title><circle class="s1 ring" cx="436.0" cy="184.1" r="5"/></g><g class="mark"><title>V4.1-Flash, 512: 22.8</title><circle class="s1 ring" cx="498.0" cy="178.7" r="5"/></g><g class="mark"><title>V4.1-Flash, 1,024: 25.6</title><circle class="s1 ring" cx="560.0" cy="167.7" r="5"/></g><line class="grid" x1="566.0" y1="30.4" x2="576.0" y2="30.4"/><rect class="s2" x="580.0" y="25.4" width="10" height="10" rx="2"/><text class="t-note" x="596.0" y="34.4" text-anchor="start">V4-Flash: 59.9</text><line class="grid" x1="566.0" y1="167.7" x2="576.0" y2="167.7"/><rect class="s1" x="580.0" y="162.7" width="10" height="10" rx="2"/><text class="t-note" x="596.0" y="171.7" text-anchor="start">V4.1-Flash: 25.6</text><text class="t-tick" x="312.0" y="310.0" text-anchor="middle">tokens in the context, in thousands</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">GFLOPs for one token</text></svg><figcaption>Our readings of Figure 2, with equal steps from zero on the left side. Along the bottom, each step is still a multiplication. For short texts the older model does less work.</figcaption></figure>

The line of V4.1-Flash goes from 20.0 to 25.6, so about 1.28 times. That is 28% more, close to the "1/4" of the paper. The line of V4-Flash goes up 3.7 times.

The drawing shows something that the text does not say. Up to about 64K tokens, V4-Flash needs **less** work for each written token. V4.1-Flash is the larger model, and for a short text that counts more. The lines cross somewhere between 64K and 128K. The design pays off for long texts, and that is what it was made for.

## Three levers {§1}

> [!PAPER] · §1 · page 4
> [![Architecture, precision and deployment](/img/papers/deepseek-v41/p1-levers.png)](/img/papers/deepseek-v41/p1-levers.png)
>
> **What it says:** the compression comes from "model architecture, cache precision, and deployment strategy". The authors focus on "simplifying the global branch while largely preserving the local attention design".
>
> **What it means:**
>
> Architecture is how the model is built, precision is how many bits a number gets, and deployment is how it runs on the servers. Nearly every layer looks at a text in two ways. Close up, it sees the newest 128 tokens. Far away, it sees a few chosen entries of the whole text. V4.1 leaves the close look almost as it was. It saves on the far look, and it stops storing the close one on disk.

<figure class="fig"><svg viewBox="0 0 720 270" role="img" aria-label="Who stores? 4 layers store, 34 borrow, 2 need no list: Part 4. How precisely? 4 bits for each number: Part 6. What goes to disk? No windows, they are computed again: Part 5. Who reads? Mostly the lower half of the model: Part 3."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">Four questions, four answers</text><rect class="box-2" x="20.0" y="46.0" width="210.0" height="42.0" rx="10"/><text class="t-strong" x="125.0" y="72.0" text-anchor="middle">Who stores?</text><line class="edge" x1="234.0" y1="67.0" x2="258.0" y2="67.0" marker-end="url(#ah)"/><rect class="box-1" x="262.0" y="46.0" width="384.0" height="42.0" rx="10"/><text class="t-strong" x="454.0" y="72.0" text-anchor="middle">4 layers store, 34 borrow, 2 need no list</text><text class="t-note" x="660.0" y="72.0" text-anchor="start">Part 4</text><rect class="box-2" x="20.0" y="100.0" width="210.0" height="42.0" rx="10"/><text class="t-strong" x="125.0" y="126.0" text-anchor="middle">How precisely?</text><line class="edge" x1="234.0" y1="121.0" x2="258.0" y2="121.0" marker-end="url(#ah)"/><rect class="box-1" x="262.0" y="100.0" width="384.0" height="42.0" rx="10"/><text class="t-strong" x="454.0" y="126.0" text-anchor="middle">4 bits for each number</text><text class="t-note" x="660.0" y="126.0" text-anchor="start">Part 6</text><rect class="box-2" x="20.0" y="154.0" width="210.0" height="42.0" rx="10"/><text class="t-strong" x="125.0" y="180.0" text-anchor="middle">What goes to disk?</text><line class="edge" x1="234.0" y1="175.0" x2="258.0" y2="175.0" marker-end="url(#ah)"/><rect class="box-1" x="262.0" y="154.0" width="384.0" height="42.0" rx="10"/><text class="t-strong" x="454.0" y="180.0" text-anchor="middle">no windows, they are computed again</text><text class="t-note" x="660.0" y="180.0" text-anchor="start">Part 5</text><rect class="box-2" x="20.0" y="208.0" width="210.0" height="42.0" rx="10"/><text class="t-strong" x="125.0" y="234.0" text-anchor="middle">Who reads?</text><line class="edge" x1="234.0" y1="229.0" x2="258.0" y2="229.0" marker-end="url(#ah)"/><rect class="box-1" x="262.0" y="208.0" width="384.0" height="42.0" rx="10"/><text class="t-strong" x="454.0" y="234.0" text-anchor="middle">mostly the lower half of the model</text><text class="t-note" x="660.0" y="234.0" text-anchor="start">Part 3</text></svg><figcaption>The plan of V4.1 as four questions, and where this series answers them.</figcaption></figure>

The paper has more: [a cheaper shortcut between layers](part-7-read-the-stream-once.md), [tables that the model looks things up in](part-8-look-up-and-guess-ahead.md), and [a dial for how long it thinks](part-12-a-dial-for-thinking.md). But the memory is the heart of it.

> [!TIP] Try it yourself
> A model leaves 1,200 bytes for each token. You let pairs of layers share a memory, and you store each number with half of the bits. How many bytes are left, if nothing else is stored?

<details><summary>The answer</summary>

$$1{,}200 \times \tfrac12 \times \tfrac12 = 300$$ bytes. The two cuts multiply, because one changes how many lists are stored and the other how large each list is.

</details>

> [!TAKEAWAYS]
> - V4.1-Flash has 552 billion weights in its main part. 16 billion work on a token that it writes, and 8 billion on a token that it reads.
> - The global memory is 890 bytes for each token: about 4 times less than V4-Flash and 437 times less than the model of 2023.
> - By our count, the new plan of lists gives a factor of 2.2 and 4-bit numbers give 1.8.
> - On disk, the windows are not stored either. That leaves about one eighth.
> - A text that is 256 times longer needs only about a quarter more work for each written token.
> - For texts below about 64K tokens, the smaller V4-Flash does less work for each token.

## Check yourself

<details><summary>Why can a server not simply buy more GPU memory?</summary>

It can, but every visitor brings a whole text. Suppose each text needs 50 GB and 100 GB are free. Then there is room for two. Cutting the bytes helps every visitor at once.

</details>

<details><summary>For a text of 16K tokens, does Figure 2 tell you which model reads it with less work?</summary>

No. It shows the work for **writing** one more token. There, V4-Flash needs less at this length. Reading is a different calculation. [Part 3](part-3-read-with-half-the-model.md) compares V4.1 with a model that reads with all its 40 layers, but not with V4-Flash.

</details>

<details><summary>Does 1/8 on disk mean that each stored text is exactly eight times smaller?</summary>

No. It is a rounded number for DeepSeek's service as a whole. A text with many short steps had more windows on disk, so it gains more.

</details>

Before we open the cabinets, we should know the house. [Part 2](part-2-the-whole-machine.md) walks through all 40 floors and counts the weights.

## The page on one map

<figure class="fig sketch mm"><svg viewBox="0 0 600 574" role="group" aria-label="Mind map: The big idea"><path class="sk-f0" d="M264 247L336 247Q352 247 352 263L352 311Q352 327 336 327L264 327Q248 327 248 311L248 263Q248 247 264 247Z"/><path class="sk-l0" d="M262.4 247.4 C276.8 247.3, 291.1 246, 334.4 245.5 M265.1 247.5 C289.6 247.4, 315.7 247.8, 336.1 247.9 M336 247 C346.4 244.9, 350.1 250.9, 351.9 263.3 M337 245.3 C348.2 248.6, 350.4 252.2, 352.1 262.5 M350.6 261.9 C353.3 274.9, 352.2 282, 353 312.8 M352.4 262.7 C351.8 281.5, 352.7 301.9, 352 310.9 M352 311 C353.1 322.7, 345.6 326.7, 335.9 326 M351.9 312.6 C354.4 321.4, 345.7 328.8, 335.4 327.9 M333.9 326.4 C323.4 327.6, 308.3 325.9, 266.1 328.8 M335.4 327.9 C308.5 326.6, 281.1 327, 264.2 328.1 M264 327 C251.5 327, 249.7 322.3, 247.7 308.9 M263.9 326 C253.1 326.3, 246.2 320.7, 249.2 308.8 M246.3 311.3 C248.5 296.3, 246.9 275.9, 247.8 264.9 M248 311.8 C247.9 298.7, 247.6 284.2, 248.4 263.5 M248 263 C248.5 250.8, 255.3 248.1, 265.3 246.4 M248.7 261.9 C248.1 249.9, 252.4 249, 264.9 246.2 M264 247 C264 247, 264 247, 264 247 M264 247 C264 247, 264 247, 264 247"/><text class="sk-t sk-b" x="300" y="281.1" font-size="19.5" text-anchor="middle">The big</text><text class="sk-t sk-b" x="300" y="306.1" font-size="19.5" text-anchor="middle">idea</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="180.0" rx="10"/><path class="sk-l2 sk-thick" d="M248 267.0C242 267.0 242 28.5 236 28.5"/><path class="sk-l2" d="M248 268.6C242 268.6 242 30.1 236 30.1"/><path class="sk-f2" d="M11 8L223 8Q233 8 233 18L233 39Q233 49 223 49L11 49Q1 49 1 39L1 18Q1 8 11 8Z"/><path class="sk-l2" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.5 26.3, 234.1 31.2, 232.6 41 M232.3 18.1 C232.2 24.1, 233.4 28.5, 233.4 39.9 M233 39 C231.6 45.3, 228.7 48.9, 221.7 51.2 M234.3 39.6 C231.9 44.3, 227.2 50, 220.7 46.7 M223.1 48.6 C146.5 51.1, 66.8 49.6, 12.9 50.1 M222.1 49.9 C172 48.2, 120 48.6, 11.9 48.8 M11 49 C5.9 50.8, 3 45.2, -0.7 37.6 M12.5 47.3 C4.8 51.1, 0 46.8, 3.3 40.2 M0.6 40.7 C3.1 30.3, 2.7 27, 1.4 19.3 M0.5 37.9 C0.5 30.5, 1 23.7, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">The problem</text><g class="mm-n"><path class="sk-l2" d="M7.9 54.9 C7 76.4, 9.2 101.6, 6.6 175.3 M6.8 52 C6.2 97.3, 5.3 143.8, 7.4 172.9"/><text class="sk-t" x="20" y="78" font-size="19.5" text-anchor="start">agents read a lot</text><text class="sk-t" x="20" y="112" font-size="19.5" text-anchor="start">reading is expensive</text><text class="sk-t" x="20" y="146" font-size="19.5" text-anchor="start">memories fill GPU and</text><text class="sk-t" x="20" y="171" font-size="19.5" text-anchor="start">disk</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="214.0" width="234" height="205.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 287.0C242 287.0 242 234.5 236 234.5"/><path class="sk-l1" d="M248 288.6C242 288.6 242 236.1 236 236.1"/><path class="sk-f1" d="M11 214L223 214Q233 214 233 224L233 245Q233 255 223 255L11 255Q1 255 1 245L1 224Q1 214 11 214Z"/><path class="sk-l1" d="M10.7 214.7 C54.5 213, 94.8 214.8, 223.8 213.5 M11.2 214.4 C94.1 213.6, 178 214.5, 223.8 214.8 M223 214 C229.8 216, 233.3 219.4, 234.3 223.7 M222 214.1 C229.9 211.9, 235.1 219.1, 234.6 224.7 M233.6 222.7 C233.8 231, 231.4 240.4, 233.8 247 M232 224.5 C233.5 232.1, 232.9 240.6, 232.9 243.9 M233 245 C231.3 252.5, 227.8 254.8, 221.9 256.6 M234 245.8 C231.6 253.6, 231.5 254.2, 225.1 256.3 M224.3 256.1 C177.5 256.1, 132.9 256.9, 12.9 253.1 M223 255.9 C157.7 254.2, 91.6 254.9, 10.2 255.1 M11 255 C2.6 253, 3 252.3, 1.4 247 M10.4 253.4 C5.7 255.5, 1.8 252.4, 1.1 246.5 M2.9 244.7 C-0.9 238.7, 1.1 235.5, 2.2 221.9 M1.9 245.2 C1.5 236.8, 1.8 228.7, 0.5 224.1 M1 224 C2.5 215.7, 2.5 213.8, 11.4 215.8 M2.7 224.2 C2.2 219.3, 6.8 215.1, 9.4 216.2 M11 214 C11 214, 11 214, 11 214 M11 214 C11 214, 11 214, 11 214"/><text class="sk-t sk-b" x="117" y="241.1" font-size="19.5" text-anchor="middle">On the GPU</text><g class="mm-n"><path class="sk-l1" d="M5.4 258.6 C7 290, 8.8 318.2, 4.9 407.1 M7.6 258.6 C7.7 289.2, 8.2 320.7, 6.1 405.6"/><text class="sk-t" x="20" y="284" font-size="19.5" text-anchor="start">3,514 → 890 bytes</text><text class="sk-t" x="20" y="318" font-size="19.5" text-anchor="start">new plan of lists: 2.2</text><text class="sk-t" x="20" y="343" font-size="19.5" text-anchor="start">times</text><text class="sk-t" x="20" y="377" font-size="19.5" text-anchor="start">4-bit numbers: 1.8</text><text class="sk-t" x="20" y="402" font-size="19.5" text-anchor="start">times</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="445.0" width="234" height="121.0" rx="10"/><path class="sk-l3 sk-thick" d="M248 307.0C242 307.0 242 465.5 236 465.5"/><path class="sk-l3" d="M248 308.6C242 308.6 242 467.1 236 467.1"/><path class="sk-f3" d="M11 445L223 445Q233 445 233 455L233 476Q233 486 223 486L11 486Q1 486 1 476L1 455Q1 445 11 445Z"/><path class="sk-l3" d="M12.4 443.6 C53.9 445.2, 97.6 445.4, 222.3 445.3 M11.8 445.9 C61.6 444.1, 111.5 443.8, 222.6 445.3 M223 445 C230.8 446, 233.8 448.4, 235 457 M224.7 444.7 C227.7 446.3, 231.6 447.1, 235.5 454.1 M234.2 454.8 C233.4 460.8, 232.5 466.1, 234.9 477.9 M234 455.8 C233.2 461, 233 467.1, 232.3 475.2 M233 476 C230.9 484.7, 231.3 485.8, 222.2 486.9 M233.7 477 C231.3 482.8, 230.8 488.4, 224.4 486 M221.6 484.8 C166.1 489.9, 114.2 489.2, 12.9 485 M223.8 486.8 C141.5 487, 61.4 486.2, 10.4 486.3 M11 486 C3.7 484.5, 2.9 484.4, -1 476.9 M12.7 484.6 C6.6 484.9, -1.3 483, -1.2 477.8 M0.9 478 C0 467.8, 0 460.6, 3 453.9 M1.2 475.2 C0.3 472.3, 0.5 467, 1.8 454.7 M1 455 C-1 447.8, 4.6 446.2, 10.5 446.2 M-0.9 453.8 C1.9 448, 3.4 446.3, 11.3 442.7 M11 445 C11 445, 11 445, 11 445 M11 445 C11 445, 11 445, 11 445"/><text class="sk-t sk-b" x="117" y="472.1" font-size="19.5" text-anchor="middle">On disk</text><g class="mm-n"><path class="sk-l3" d="M7.3 491.7 C4.2 502.4, 5.4 516.2, 7.5 550.6 M6.1 490.2 C7.5 506.7, 7.3 521.7, 7 552"/><text class="sk-t" x="20" y="515" font-size="19.5" text-anchor="start">windows: not stored</text><text class="sk-t" x="20" y="549" font-size="19.5" text-anchor="start">1/2 × 1/4 = 1/8</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="74.0" width="234" height="180.0" rx="10"/><path class="sk-l4 sk-thick" d="M352 277.0C358 277.0 358 94.5 364 94.5"/><path class="sk-l4" d="M352 278.6C358 278.6 358 96.1 364 96.1"/><path class="sk-f4" d="M377 74L589 74Q599 74 599 84L599 105Q599 115 589 115L377 115Q367 115 367 105L367 84Q367 74 377 74Z"/><path class="sk-l4" d="M376.2 74.5 C419.3 71.6, 462.5 73.9, 590.6 75.1 M376.6 73.5 C435.6 75.5, 493.8 74.2, 589.4 73.8 M589 74 C597.8 74, 600.4 75.4, 597.4 84 M589 73.2 C596.6 73.7, 599.2 78.1, 597.3 81.6 M600.8 85 C599.7 88.5, 600.2 93.9, 597.7 106.9 M599.8 83 C598.3 92, 598.5 100, 600 104.4 M599 105 C600.9 110.4, 596.4 114.8, 588.4 115.3 M599.5 106.2 C596.9 109.9, 596.1 115.5, 589.7 113.6 M588.7 115.3 C524.6 113, 457.6 114.6, 378.9 114.8 M588.7 115.8 C535.6 116, 483.8 115.5, 376.7 115.5 M377 115 C370.8 114, 368.8 110.1, 367 104.9 M376.6 113.7 C368.4 117.4, 366.5 111.5, 367.7 107.2 M364.9 105 C366.4 99.2, 368.7 92.1, 365.3 83.9 M366.4 105.5 C366.8 99.4, 366.8 94.9, 366.9 83.2 M367 84 C365.8 78, 368.2 72.2, 375.6 74.6 M366 85.7 C367.7 79.7, 371.1 75.6, 379.2 72.2 M377 74 C377 74, 377 74, 377 74 M377 74 C377 74, 377 74, 377 74"/><text class="sk-t sk-b" x="483" y="101.1" font-size="19.5" text-anchor="middle">The model</text><g class="mm-n"><path class="sk-l4" d="M370.8 118.4 C373.7 141.3, 370 169.4, 371.8 239.4 M372.9 119.8 C371.8 155.6, 372.9 191.8, 374 239.5"/><text class="sk-t" x="386" y="144" font-size="19.5" text-anchor="start">552 billion weights</text><text class="sk-t" x="386" y="178" font-size="19.5" text-anchor="start">16 billion at work to</text><text class="sk-t" x="386" y="203" font-size="19.5" text-anchor="start">write</text><text class="sk-t" x="386" y="237" font-size="19.5" text-anchor="start">8 billion to read</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="320.0" width="234" height="180.0" rx="10"/><path class="sk-l0 sk-thick" d="M352 297.0C358 297.0 358 340.5 364 340.5"/><path class="sk-l0" d="M352 298.6C358 298.6 358 342.1 364 342.1"/><path class="sk-f0" d="M377 320L589 320Q599 320 599 330L599 351Q599 361 589 361L377 361Q367 361 367 351L367 330Q367 320 377 320Z"/><path class="sk-l0" d="M377.8 318.5 C418.6 323.8, 461.4 320.5, 589.1 321.8 M377.3 320 C445.5 319, 512.1 318.5, 588.3 319.3 M589 320 C594.4 319, 600.9 323.9, 598.2 328 M587.3 318.7 C594.4 318.1, 600.8 321.1, 598.2 331.1 M597 332.2 C599.9 337.5, 597.4 343.1, 598.8 352.8 M599.6 329.3 C599.6 335.8, 600.2 341.5, 599.5 350.7 M599 351 C600.5 357.6, 595.5 360.7, 588.7 360.7 M599.2 352.4 C596.6 359.2, 595.4 359.6, 589.1 363.2 M589.8 362.8 C513.2 357.9, 438.9 358, 378.9 361.7 M589.6 361.8 C521.4 361.9, 453.6 361.8, 376.9 361.7 M377 361 C371.8 360.5, 368.8 357.2, 369.1 349.9 M379 359.9 C369.2 361.8, 368.4 357.1, 365.4 353.5 M367.3 349 C367.3 347.6, 367.7 340.6, 366.1 330.9 M367.8 350.5 C367.9 345.7, 367.6 339.8, 366.1 330.9 M367 330 C366.6 325.1, 370.2 319.7, 379.1 320 M366.8 330.3 C367.4 323.3, 372.8 321.8, 376 318.7 M377 320 C377 320, 377 320, 377 320 M377 320 C377 320, 377 320, 377 320"/><text class="sk-t sk-b" x="483" y="347.1" font-size="19.5" text-anchor="middle">A long text</text><g class="mm-n"><path class="sk-l0" d="M372.7 366.6 C373.5 389.9, 373.7 411.6, 374.4 486.3 M373.7 364.2 C372 406.4, 372.4 448.7, 372.7 484.9"/><text class="sk-t" x="386" y="390" font-size="19.5" text-anchor="start">256 times longer</text><text class="sk-t" x="386" y="424" font-size="19.5" text-anchor="start">about 1/4 more work</text><text class="sk-t" x="386" y="458" font-size="19.5" text-anchor="start">a million tokens: 0.93</text><text class="sk-t" x="386" y="483" font-size="19.5" text-anchor="start">GB</text></g></g></svg><figcaption>The whole page: the memory of a text is cut four times on the GPU and eight times on disk, and the work for one token hardly grows.</figcaption></figure>

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)
