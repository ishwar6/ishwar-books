---
title: "What Matters in the Design: One Change at a Time"
description: "One head or thirty-two, two layers or eight, with dropout or without. Table 3 of the paper, and a count of every weight from the shapes alone."
part: 6.3
covers: "§6.2, Table 3"
date: 2026-10-18
tags: [transformer, attention, machine-translation, bleu, nlp]
---

A cook wants to know which ingredient makes the soup good. There is only one honest way: leave one out, cook again, taste.

The authors did this with the **Transformer**. They changed one part of the base model at a time, trained it again and wrote down the score. Some parts need two or three settings that change together. This page reads that table. It also shows that you can compute the last column, the number of weights, with a pencil.

You need a few letters to read it. $$N$$ is the number of layers in each half. $$d_{\text{model}}$$ is the length of a word vector, and $$d_{ff}$$ is the wide middle of the feed-forward network. $$h$$ is the number of **attention heads**, the parallel attention steps in a layer. Each head has queries and keys of $$d_k$$ numbers and values of $$d_v$$ numbers.

**Dropout** sets some numbers to 0 in training, and **label smoothing** makes the target a little unsure ([both here](tr-dropout-and-label-smoothing.md)). **BLEU** is [the score for a translation](part-6-results-and-impact.md), and higher is better.

## Model variations {§6.2}

Section 6.2 is an **ablation study**: change one part of the base model, train it again, and see what the change costs.

> [!DEFINITION] Ablation study
> An experiment that changes or removes one part of a system and keeps everything else the same. If the result gets worse, that part was useful. The name comes from surgery, where "ablation" means removing tissue.

> [!PAPER] · Table 3
> [![Table 3 of the paper: variations of the base model in rows A to E and the big model, with columns N, d_model, d_ff, h, d_k, d_v, P_drop, epsilon_ls, train steps, perplexity, BLEU and parameters in millions. The phrase unlisted values are identical to those of the base model is highlighted](/img/papers/transformer/p6-table3.png)](/img/papers/transformer/p6-table3.png)
>
> **What it says:** "Unlisted values are identical to those of the base model. All metrics are on the English-to-German translation development set, newstest2013." The perplexities are "per-wordpiece".
>
> **What it means:**
>
> Read the table like a list of recipes that differ from a base recipe. The first row is the base model with all its settings. Each later row writes only the settings that changed; an empty cell means "same as base". So row (C) with "2" under $$N$$ is the base model with 2 layers in place of 6.
>
> The scores come from a different test set than [the main results in Table 2](part-6-results-and-impact.md): newstest2013, the **development set**. Researchers use it to pick settings, and they keep the 2014 set for the final result. This is why the base model has 25.8 here and 27.3 in Table 2. Also, there is no checkpoint averaging in this table.
>
> The two quality columns are perplexity (lower is better) and BLEU (higher is better). The last column is the size of each model in millions of weights.

> [!DEFINITION] Perplexity (PPL)
> A measure of how unsure a language model is about the next token. It is $$e$$ to the power of the average loss. A perplexity of 4.92 means that the model is as unsure as if it had to choose among about 4.92 equally likely tokens. Lower is better.

The base model has a perplexity of 4.92, so its average loss is $$\ln 4.92 = 1.59$$ per token. The big model has 4.33, a loss of $$\ln 4.33 = 1.47$$. The perplexity is per **wordpiece**, [the sub-word units of the paper](part-5-training.md#the-data), so it cannot be compared with numbers per whole word.

## More heads, or bigger heads? {§6.2}

> [!PAPER] · §6.2
> [![The rows (A) paragraph of Section 6.2, with single-head and quality also drops off with too many heads highlighted](/img/papers/transformer/p6-rows-a.png)](/img/papers/transformer/p6-rows-a.png)
>
> **What it says:** rows (A) change the number of heads and the size of each head, "keeping the amount of computation constant". "While single-head attention is 0.9 BLEU worse than the best setting, quality also drops off with too many heads."
>
> **What it means:**
>
> Think of a budget of 512 numbers for each token. You can give it to 1 head of 512, 8 heads of 64, or 32 heads of 16. The product $$h \times d_k$$ stays 512, so the work and the weights stay the same. Our count shows it: all rows (A) have 63.1 million weights, and the paper leaves the column empty for them.
>
> The result is a sweet spot. One head gets 24.9 BLEU, eight and sixteen heads get 25.8, and thirty-two heads drop back to 25.4. One head can look at only one mix of places at a time, and [several heads can look at several](tr-multi-head-attention.md). But with 32 heads, each head has only 16 numbers for its queries and keys. That may be too few to compare tokens well. The table alone cannot prove the reason.

> [!PAPER] · §6.2
> [![The paragraph about rows B to E of Table 3, with reducing the attention key size d_k hurts model quality, bigger models are better, dropout is very helpful and nearly identical highlighted](/img/papers/transformer/p6-rows-bcde.png)](/img/papers/transformer/p6-rows-bcde.png)
>
> **What it says:** "reducing the attention key size $$d_k$$ hurts model quality". In rows (C) and (D), "bigger models are better, and dropout is very helpful in avoiding over-fitting". Learned positional embeddings give "nearly identical results to the base model".
>
> **What it means:**
>
> Rows (B) confirm the lesson of rows (A) from another side. With keys of 16 numbers, BLEU falls to 25.1. The authors read this as a hint that the dot product is a weak judge of "how well do these two tokens match", and that a better match function may help. Later work mostly kept the dot product and made the models bigger.
>
> Rows (C) show a pattern that later work built on: more weights, better scores. Two layers give 23.7 BLEU; $$d_{\text{model}} = 1024$$ gives 26.0; a wider feed-forward network gives 26.2. Rows (D) show the cost of removing regularisation: with no dropout, BLEU falls from 25.8 to 24.6.
>
> Row (E) is the most surprising. [The sinusoids](tr-word-order-from-sines.md) can be replaced by position vectors that the model learns, and nothing changes: 25.7 against 25.8. The authors kept the sinusoids because they may work for sentences longer than any seen in training. BERT and GPT later chose the learned version.

The most useful rows in one table, all from Table 3 of the paper:

| row | what changed | perplexity | BLEU |
|---|---|---:|---:|
| base | nothing | 4.92 | 25.8 |
| (A) | 1 head | 5.29 | 24.9 |
| (A) | 4 heads | 5.00 | 25.5 |
| (A) | 16 heads | 4.91 | 25.8 |
| (A) | 32 heads | 5.01 | 25.4 |
| (B) | keys of 16 numbers | 5.16 | 25.1 |
| (B) | keys of 32 numbers | 5.01 | 25.4 |
| (C) | 2 layers | 6.11 | 23.7 |
| (C) | 4 layers | 5.19 | 25.3 |
| (C) | 8 layers | 4.88 | 25.5 |
| (D) | no dropout | 5.77 | 24.6 |
| (D) | dropout 0.2 | 4.95 | 25.5 |
| (D) | no label smoothing | 4.67 | 25.3 |
| (D) | label smoothing 0.2 | 5.47 | 25.7 |
| (E) | learned positions | 4.92 | 25.7 |
| big | wider, 300,000 steps | 4.33 | 26.4 |

Three things are easy to miss. Eight layers did not beat six in BLEU, although their perplexity is lower. So "bigger is better" is a trend, not a rule for every row.

Label smoothing shows the trade that §5.4 describes. Without it, the perplexity is better (4.67), but BLEU is worse (25.3).

And most gaps are small. The paper gives one score for each row and no spread between runs. So do not read much into a difference of 0.1 or 0.2.

<figure class="fig sketch"><svg viewBox="0 0 600 470" role="img" aria-label="BLEU on the development set. Base 25.8, big 26.4, learned positions 25.7, 32 heads 25.4, 1 head 24.9, no dropout 24.6, 2 layers 23.7."><text class="sk-t sk-b" x="300" y="28" font-size="22" text-anchor="middle">change one thing, train again</text><text class="sk-t" x="190" y="75" font-size="20" text-anchor="end">the base model</text><path class="sk-f1" d="M208 46L425.6 46Q431.6 46 431.6 52L431.6 82Q431.6 88 425.6 88L208 88Q202 88 202 82L202 52Q202 46 208 46Z"/><path class="sk-l1 sk-hatch" d="M205.3 48.6 C205.3 48.6, 205.3 48.6, 205.3 48.6 M205.3 48.6 C205.3 48.6, 205.3 48.6, 205.3 48.6 M203.3 64.4 C209.8 59.3, 212.5 56.5, 218 49.3 M204.2 63 C208.3 59.7, 211.6 56.6, 215.8 49.6 M205.9 77.9 C215.3 67.8, 224.2 55.4, 229.4 49.9 M204.4 77 C210.6 68.5, 218.2 60.7, 228.8 49 M207.4 84.6 C219.1 75.3, 230.8 63.1, 239.4 47.3 M208.4 85.8 C218.4 74.1, 228.3 64.9, 240.8 48.6 M221.7 83.8 C228.5 75.5, 233.4 67.4, 252.1 50.6 M222.3 84.1 C233.2 73.1, 244.9 59.4, 252.6 49.7 M234.1 83.5 C241.2 75.4, 250.7 66.4, 262.8 48.1 M233.8 84.9 C244.1 72, 254.8 60.4, 265.1 49.4 M245.1 85.2 C252.8 73.5, 262 61.3, 275.6 47.9 M244.8 86.2 C252.6 77.2, 258.9 69, 275.5 48.6 M257.3 85.8 C261.2 77.1, 271.6 69.2, 287 51.3 M256.1 84.5 C265.2 75.8, 271.6 66.8, 288.7 50.1 M270.1 84.7 C275.3 75.8, 283.2 67.4, 300.5 48.1 M268.5 84.6 C280.6 72.3, 290.5 59.3, 301.3 48.7 M279 85.1 C292.3 76.4, 298 63.4, 310.7 47.3 M281.6 84.2 C288.8 76.5, 295.3 68.4, 313.2 49.2 M291 84.5 C302.7 72.9, 314.8 59.9, 325.1 47.1 M293.5 85.1 C303.9 73, 313.8 61.3, 323.8 49.8 M303.5 82.8 C317.3 71, 329.8 57.3, 336.5 50.5 M304.3 84.4 C316.1 70.1, 330.1 57.1, 336.3 48.8 M315.9 86.5 C323.3 77.7, 332.7 70.9, 349.7 48.6 M315.5 86.3 C327 72.2, 339.6 60.1, 347.6 49.3 M328.2 87.4 C338.9 74.2, 351.4 61.7, 360.9 50.9 M329.4 85.5 C334.4 77.2, 342.8 70, 359.4 49.6 M340.5 83.4 C353.9 71.7, 364.9 56.3, 371.9 50.2 M340.6 85 C350.1 75.1, 357.8 65.2, 371.4 49.9 M352.1 84.1 C361.2 77, 369.7 65.7, 383.2 48.8 M353.6 84.3 C362.8 73.3, 373.7 61.8, 384 49 M363.8 83.1 C373 75.4, 384.7 62.9, 398 50.4 M364.1 84 C373.2 75.8, 381.5 65, 396.4 49.7 M373.7 85.9 C388.9 70.6, 398.5 59.6, 408.4 49.1 M375.5 84.9 C384.1 77.3, 390.8 68.4, 409.1 49.5 M387.7 86.6 C397.4 72.5, 409 59.8, 421.1 48.4 M387.6 86.5 C397.1 74.5, 405.8 65, 420 50.3 M398.3 86.2 C406.4 78.5, 416.7 66.5, 430.8 50.2 M399.4 85.1 C407.9 76.2, 415.1 68.1, 429.1 51.5 M412.8 83.3 C419.1 78.5, 423.3 71.4, 428 65.3 M412.7 86.1 C417.6 78.2, 424.4 72.7, 429.5 65.1 M423.4 84.5 C425.4 84.3, 426.1 82.3, 428.8 79.1 M423.7 85 C425.4 83.9, 426.5 82.6, 428.3 79.5"/><path class="sk-l1" d="M208.8 47.6 C251 43.8, 296.5 44.6, 425.3 47.1 M207.8 45.2 C289.2 44.4, 369.1 45.8, 425.9 45.1 M425.6 46 C431.4 44.1, 431.6 46.7, 432.5 50.5 M425.4 46.4 C428.4 47.2, 430.4 48.7, 432.7 53.4 M431.9 50.1 C430.1 59.7, 431.4 66.8, 429.6 84 M431.9 52.3 C431.7 59, 431 64.2, 430.6 81.9 M431.6 82 C432.3 84, 428.2 90.1, 424.4 87.7 M432.7 80.5 C432.9 86.3, 429.3 88.1, 425.5 90 M424.4 88.3 C341.2 87.1, 255.7 88.7, 209.9 89.5 M426.1 88.9 C365.9 88.1, 304.3 87.7, 208 87.9 M208 88 C206.1 87.9, 204 83.9, 203.5 80.1 M206.3 86.4 C204.9 89.3, 201.9 86.9, 200.6 80.8 M200.6 80.5 C202 74, 202.8 63.8, 202.8 53.8 M202.2 81.5 C202 73.2, 201.3 65.3, 201.9 51.2 M202 52 C203.1 45.8, 205.6 45.1, 206.6 45.9 M203.2 52.9 C203.4 46.1, 203.1 44.4, 208 45.5 M208 46 C208 46, 208 46, 208 46 M208 46 C208 46, 208 46, 208 46"/><text class="sk-t sk-b" x="443.6" y="75" font-size="20" text-anchor="start">25.8</text><text class="sk-t" x="190" y="133" font-size="20" text-anchor="end">the big model</text><path class="sk-f3" d="M208 104L474.7999999999999 104Q480.7999999999999 104 480.7999999999999 110L480.7999999999999 140Q480.7999999999999 146 474.7999999999999 146L208 146Q202 146 202 140L202 110Q202 104 208 104Z"/><path class="sk-l3 sk-hatch" d="M205.2 106.8 C205.2 106.8, 205.2 106.8, 205.2 106.8 M205.2 106.8 C205.2 106.8, 205.2 106.8, 205.2 106.8 M203.8 121.3 C210.8 116.7, 212.5 111.9, 217.2 108.5 M204.7 121.8 C209.5 114.9, 214.4 110.1, 218.1 107.4 M206.6 134.6 C209.2 130.2, 217.1 123.9, 230.8 108.2 M204.3 135.3 C210.5 127.4, 217.9 119.7, 229 106.2 M207.9 145.3 C217.1 135.5, 224.2 127.1, 239.4 106.3 M208.3 143.8 C214.5 136.3, 223 127.1, 240 106.1 M217.8 146.4 C232.1 130.5, 245.3 116.3, 253.6 105.5 M219.5 144.6 C229.2 136.3, 237.2 123.8, 251.7 106.5 M232.2 146.7 C240 137, 244.7 130.4, 265.9 107.3 M230.5 144.6 C242.4 132.8, 255.5 119.7, 265 106.9 M245 145.3 C254.8 134, 264.8 125, 274.7 108.7 M242.7 145.5 C250.8 135.8, 259.5 125.1, 277.7 107.7 M257.2 144.9 C261.6 135.7, 268 126.6, 289 105.5 M254.5 145.2 C263.6 135.5, 270.6 127.7, 289.3 106.8 M267.8 146 C279.5 130.7, 289.7 115.6, 299.2 107.2 M268.2 146 C278.7 133.4, 289.1 118.4, 299.9 108 M280.2 144.2 C294.2 130.1, 305.3 118.4, 310.7 106.3 M280.3 144.3 C290.6 132.6, 301.8 119, 312.7 106.8 M288.9 146.6 C304.5 132.3, 317.4 114.5, 325.2 105.5 M290 144.9 C302.2 132.9, 313.2 120.2, 323.5 107 M302.3 143.9 C315.3 132.5, 326.3 118, 338.3 104.8 M303.3 146 C309.8 137.1, 318.4 126, 336.4 107.6 M316.2 143.9 C326.5 130.2, 337.4 119.3, 346.4 107.8 M314.5 145.8 C326 134.2, 334.5 121.1, 347.7 106.1 M328.5 143.3 C337.1 135.1, 345.9 121.8, 359.1 107 M327.5 145.5 C334.3 136.6, 343.8 127.3, 360.3 106.3 M338.4 144.5 C351.5 130.2, 364.6 116.6, 373.6 109.4 M338.5 145.2 C346.6 137.6, 353.5 129, 371.1 107.6 M352.4 144.2 C364.1 130.9, 375 115.4, 384.1 107.6 M349.5 146.3 C357.1 137.3, 364.3 130.2, 384.5 107.8 M360.8 146.8 C376 135.1, 384.5 120.1, 395.3 105.2 M363.1 146.3 C373.6 131.6, 385.8 119, 396.9 107.2 M376 143.2 C383.1 133.4, 392.5 125, 409.6 106.7 M375.4 144.4 C384.8 132.5, 396 122.5, 407.9 107.9 M386.8 145.9 C393.3 134.6, 404.7 126.5, 419.6 105.6 M385.8 145.2 C393.8 137.8, 399.7 129.6, 419.1 105.8 M399.5 143 C407.5 133.5, 419.8 122, 430.7 105.4 M397.7 145.4 C407.4 134, 416.2 124, 431.9 107.1 M412.1 144.3 C419.5 133.3, 430.9 117.7, 443.2 109.3 M410.5 144.8 C417.5 135.6, 426.7 126.1, 443 106.5 M420.3 144.2 C431.1 135, 440.3 121.1, 453.9 105.3 M422.5 146.1 C432.3 133.3, 444 119.9, 456.1 107.3 M433.3 147.5 C443.4 134.7, 451.4 125.2, 469 108.4 M433.8 145.3 C444.9 131.1, 456.4 119.3, 466.4 106.6 M446.2 144.6 C455.7 132.7, 467.6 121.7, 477.4 107.7 M446.2 144.2 C456.9 133.9, 466.8 123.2, 479.7 107.3 M456.1 146.5 C462.3 137.9, 468.8 136.9, 477.9 123 M457.9 145.1 C465.4 137.6, 472.2 128.5, 479.3 122.7 M471.4 146 C474.3 142.7, 477.6 136.6, 478.6 133.8 M470.3 144.3 C472.1 141.5, 474.9 138.8, 478.8 134.7"/><path class="sk-l3" d="M206.8 103.7 C260.3 108.1, 315.1 107.3, 473.1 105.7 M208.4 103.7 C264.4 105.1, 321.8 105.4, 474.1 104.5 M474.8 104 C477.2 105.5, 481.4 107.1, 482.5 110.8 M472.9 103.9 C480.5 103.6, 481.2 103.7, 482.8 109.9 M481.7 109.2 C478.8 116.9, 481.6 129.1, 479.9 142 M480.8 110.6 C480 120, 481.9 130.2, 481.5 140.2 M480.8 140 C481.1 143.2, 480.9 148, 473.8 145 M481.7 138.7 C481.7 142.5, 477.8 144.2, 474 146.7 M474.7 147.7 C410.8 144.3, 349.4 144.3, 209.7 144.7 M474.3 146.8 C383.3 146.1, 290.3 146, 208.2 146.1 M208 146 C202.8 146.4, 203.9 143, 201.2 141.5 M208.6 144.5 C205.8 145.7, 203.8 144.5, 203.5 139.2 M202.9 140.8 C203.1 135.1, 201.9 125.6, 203.6 108.4 M201.4 140.8 C203.1 131.3, 202.2 121.9, 201 111 M202 110 C204 105, 203.2 104.5, 210.2 103.3 M204.1 109.5 C203.1 106.8, 204.8 102.7, 209.9 103.9 M208 104 C208 104, 208 104, 208 104 M208 104 C208 104, 208 104, 208 104"/><text class="sk-t sk-b" x="492.7999999999999" y="133" font-size="20" text-anchor="start">26.4</text><text class="sk-t" x="190" y="191" font-size="20" text-anchor="end">learned positions</text><path class="sk-f1" d="M208 162L417.4 162Q423.4 162 423.4 168L423.4 198Q423.4 204 417.4 204L208 204Q202 204 202 198L202 168Q202 162 208 162Z"/><path class="sk-l1 sk-hatch" d="M205 165 C205 165, 205 165, 205 165 M205 165 C205 165, 205 165, 205 165 M205.1 177.5 C209.1 176.2, 211.1 168.6, 215.7 164.4 M205.9 177.8 C208.9 175, 212.5 169.8, 217.6 163.9 M203 191.4 C211.8 182.7, 219.1 176.6, 228.3 165.9 M204.2 193.7 C210.6 184, 218 176.2, 229.9 164.9 M211 203.1 C217.2 194.4, 223.4 186.2, 239.5 165.2 M208.6 201 C222 187.6, 232.7 174, 241.5 165.7 M222.2 200 C230.8 186.4, 244.4 175.1, 250.7 164.8 M220.7 200.5 C232.2 189, 244 173.8, 253 165.6 M234.2 200.9 C243.8 187.9, 257.9 172.9, 264.5 166.6 M233.4 202.1 C244.6 187.6, 254.2 176.6, 264.9 164.3 M243.8 201.8 C253.4 191.3, 263.2 182.3, 277.5 165.9 M246.1 201 C253.5 191.8, 261.4 182, 277 165.3 M256 200.3 C264.5 192.4, 270.4 183, 290.3 164.9 M256.1 202.1 C263.4 192.5, 270 184.8, 289.3 164.3 M268.7 199.2 C280.6 186.7, 290.2 177.8, 302.9 165.6 M269 201.4 C280.4 188.7, 290.5 177.2, 301.3 164.4 M279.6 200.2 C290.5 192.8, 295.2 182, 310.8 165.2 M279.5 201.3 C290.1 190.8, 296.5 182.2, 312.2 164.4 M290.8 199.9 C302.4 192.6, 308.3 183.4, 325.2 163.8 M292.6 202.4 C304.2 189.7, 312.8 177.5, 323.1 164.2 M304.9 200.5 C316 190.2, 324.1 180.8, 335.6 163.5 M304 200.8 C313.8 191.1, 324.4 180.2, 336.5 164.3 M315.4 202 C325.3 192.2, 334.3 181.6, 346.7 163.2 M316.7 201.6 C324.9 191.6, 330.4 183.1, 347.1 165.9 M327.8 199.8 C336.7 193.2, 345.5 180.1, 362.4 166.8 M329 201.8 C336.7 190.7, 346.8 180.1, 359.7 164.4 M339 202.5 C354.2 186.1, 363.9 170.9, 370.9 164.1 M339.1 202.4 C351.4 188.2, 363.3 176.7, 370.8 165.4 M352.2 199.8 C364.1 188.5, 374.1 177.6, 384.9 166.4 M351.7 201.7 C363 190.4, 372 179.4, 382.7 164.4 M366.2 201.6 C376.2 190.9, 384.7 175, 397 164.5 M363.9 201.9 C371.4 194.6, 377.8 184.8, 395.3 164.7 M377.2 201 C385.2 186, 399.9 173.9, 406.4 164.4 M376.5 202.3 C386.7 187.3, 399.2 175.2, 406.8 164.1 M389.2 201.5 C397.9 186.8, 409.9 177.1, 421.8 163.5 M387.2 200.1 C398.3 189.6, 406.9 178.8, 419.8 164.3 M399.6 200.4 C406.4 191.1, 415.3 182, 421.8 175.7 M399.4 201.8 C405.9 195.1, 411.9 188.1, 421.6 177.8 M410.3 202.1 C414.6 198.9, 416.4 194.7, 421.5 191.1 M411.2 202.3 C415.3 198, 418 194.7, 421.6 190.4"/><path class="sk-l1" d="M208.3 163.5 C248.1 163.3, 291.1 164.6, 417.9 160.7 M207.2 162.2 C261.9 162.3, 315.3 161.5, 417.4 162 M417.4 162 C420.8 162.5, 424.5 163.1, 421.4 166.8 M418.2 161.4 C420.9 160, 425.4 163.8, 421.3 166.3 M424.9 168.4 C421.7 178.5, 421.5 191.4, 423.7 199.9 M423.2 169 C423.9 175, 423.9 182, 423.6 198.4 M423.4 198 C423.3 202.4, 422.6 206, 416.7 202.4 M424 196.9 C424 203.7, 419.7 205.4, 415.9 203.3 M418.5 203.5 C359.4 204.9, 300.7 203.4, 209.9 203.4 M417.7 204.8 C371.7 204, 326.5 204.3, 208.5 204.4 M208 204 C203.9 204.9, 203.9 202.1, 203.2 198.4 M206.5 202.6 C201.6 202.1, 200.6 202.1, 201.2 197.5 M200.9 196.8 C203.3 185.8, 200.1 175.5, 199.9 167.4 M202.9 197.9 C201.2 189.5, 202.3 178.5, 202.4 168.5 M202 168 C200.4 164.1, 205.3 163.9, 209.3 160.7 M200.6 166 C202.8 162.4, 206.5 160.9, 206.7 162.4 M208 162 C208 162, 208 162, 208 162 M208 162 C208 162, 208 162, 208 162"/><text class="sk-t sk-b" x="435.4" y="191" font-size="20" text-anchor="start">25.7</text><text class="sk-t" x="190" y="249" font-size="20" text-anchor="end">32 heads</text><path class="sk-f2" d="M208 220L392.7999999999999 220Q398.7999999999999 220 398.7999999999999 226L398.7999999999999 256Q398.7999999999999 262 392.7999999999999 262L208 262Q202 262 202 256L202 226Q202 220 208 220Z"/><path class="sk-l2 sk-hatch" d="M204.9 223.1 C204.9 223.1, 204.9 223.1, 204.9 223.1 M204.9 223.1 C204.9 223.1, 204.9 223.1, 204.9 223.1 M205.6 238.3 C207.4 232.3, 209.9 229.7, 218.2 224.2 M204.4 236.6 C207.5 233.2, 210.1 229.4, 217.2 222.5 M203.7 252.5 C214.9 240.3, 221.6 234.7, 229.6 224.2 M204.2 249.8 C210.5 243, 217.7 235.3, 227.9 222.1 M209.1 257.2 C218.8 246.4, 230.8 235.2, 240.2 223.4 M210.4 258.9 C219.7 247.9, 228.7 236.9, 241.3 222.4 M220.3 260.4 C232.7 247.2, 243.2 233.6, 252.3 224.1 M219.9 258.7 C230.6 250.6, 238.2 239.3, 252.2 222.4 M234.3 257.4 C244.2 248.6, 253 236.4, 263.2 221.4 M232.1 259.6 C243.2 246.9, 254.5 232.8, 264.8 223.9 M245 260.4 C250.7 250.1, 260.8 240.5, 275.9 223 M245.3 258.7 C253.8 249.5, 261.3 240, 276.3 222.9 M257.3 257.9 C265.8 250.9, 271.7 245, 287.3 224.3 M258 259.1 C264.9 252.1, 271.5 243.9, 289.3 224 M267.7 259.1 C279.3 248.8, 288.9 241, 301.5 224.7 M270 259 C279.3 246.6, 289.6 235.8, 299.9 223.7 M282.7 257 C293.9 244.8, 303.4 231.5, 311.4 223.4 M280.2 259 C293.4 245.1, 306.3 231.5, 312.3 223.4 M290.8 259.8 C301 250.6, 311.4 237.4, 325.3 222.1 M293.2 259.9 C303.9 246.7, 313 236.4, 325 223.7 M305.6 259.3 C311 249.3, 321.3 239.9, 337.4 222.3 M304.9 260.1 C315.3 246.9, 326.3 233.4, 336.7 223.1 M317 258 C323.8 251.3, 331.6 244.5, 347.1 223.1 M317 259.7 C328.7 246.4, 340.2 232.5, 348.8 223.4 M329.5 258.6 C334.8 253, 343.9 244.1, 360.6 223 M328.5 258.1 C339.8 246.7, 348.5 236.6, 360.7 223.3 M338.9 256.9 C353.4 243, 364.4 230.1, 373.3 222.5 M341.2 258.2 C349.5 248.7, 360.4 238.9, 371.2 222.4 M350.7 257 C362.6 251.9, 368 240.5, 382.1 224.4 M352.5 258.5 C365.8 244.7, 376.9 231.3, 383.9 222.5 M365.2 258.6 C376 249, 385.1 235.8, 394.3 223.8 M364.9 259.8 C373.1 248.9, 382.8 238.1, 395.9 222.2 M376.5 261.2 C381.8 251.9, 384.1 246.1, 395.8 235.7 M375.6 260.2 C381.4 254.1, 384.4 247.6, 396.1 236.1 M389 259.3 C391.5 255.6, 392.5 253.8, 396 249.2 M388.6 259.4 C390.2 257.6, 392.2 255.2, 396.5 250"/><path class="sk-l2" d="M205.8 219.4 C246.6 218.5, 279.9 222.4, 391.6 219.4 M207.9 220.8 C262.3 222.8, 318.7 222.8, 393.8 219.5 M392.8 220 C397.2 219.5, 400.5 223.5, 397.6 227.2 M391.9 219 C399.1 221.5, 397.3 223.8, 397.6 227.9 M400.9 227.6 C397.4 234, 398.6 237.2, 400.2 257.9 M398.4 225.1 C398.4 235.9, 398.8 245.8, 398.4 256.7 M398.8 256 C398.3 261.5, 397.1 264, 392.3 264.2 M399.1 255.1 C399.1 259.9, 394.3 261.6, 390.7 259.9 M390.9 263.2 C331.6 261.8, 269.9 262.7, 210.1 262.3 M391.9 262.9 C340 264, 288 262.6, 208.9 262.7 M208 262 C205 263.5, 203.8 261.2, 200.9 255.4 M208.8 260.8 C202.5 263.6, 202.5 259.7, 204.1 255.8 M203.3 257.2 C204.4 246.8, 203.6 241.8, 200.7 226.4 M202.1 254.9 C202.3 245.4, 201.1 235, 201.5 226.1 M202 226 C201.2 223.2, 202.9 219, 208.4 218.1 M201.4 227 C202.5 223.1, 203.1 219.2, 208.6 220.9 M208 220 C208 220, 208 220, 208 220 M208 220 C208 220, 208 220, 208 220"/><text class="sk-t sk-b" x="410.7999999999999" y="249" font-size="20" text-anchor="start">25.4</text><text class="sk-t" x="190" y="307" font-size="20" text-anchor="end">1 head</text><path class="sk-f2" d="M208 278L351.7999999999999 278Q357.7999999999999 278 357.7999999999999 284L357.7999999999999 314Q357.7999999999999 320 351.7999999999999 320L208 320Q202 320 202 314L202 284Q202 278 208 278Z"/><path class="sk-l2 sk-hatch" d="M204.7 281.3 C204.7 281.3, 204.7 281.3, 204.7 281.3 M204.7 281.3 C204.7 281.3, 204.7 281.3, 204.7 281.3 M206.2 295.2 C208.1 289.6, 213.4 285.2, 216.7 280.2 M204.9 295.3 C208.8 288.8, 214.7 285.5, 216.8 281 M205 308.5 C213.3 296.8, 223.4 287.6, 230.9 282.6 M204.8 307.5 C210.9 301.4, 217.7 294, 228.1 281.5 M210.9 316.4 C217.8 306.4, 229.3 295, 240.3 282.4 M209.4 317.5 C216.8 307.6, 226.3 299.1, 240.6 279.8 M223.4 315.5 C231.8 302.9, 243.5 291.3, 254.5 282.7 M221.9 316.2 C232.8 304.1, 246.9 289.6, 252 280.7 M235 317.5 C240.8 307.7, 253.1 294, 266.9 279.9 M233.7 316.4 C245.7 302.4, 256.4 289.7, 265.4 280.6 M246.2 319.1 C252.4 309, 258.4 303.2, 274.3 280.2 M244.5 316.4 C252.8 307.1, 262.2 295.8, 275.7 280.6 M258.5 315.6 C262.8 309.4, 272.9 302.7, 288.6 279.3 M257.6 318.2 C269.5 303.5, 282.5 289.9, 289.3 281.5 M271 319 C278.1 310.9, 283.1 299.8, 300.1 279.5 M268.9 316.7 C277.2 306.7, 287.7 294.5, 300.6 280.9 M280.7 318.9 C290.4 309.2, 293.9 300.7, 311.4 282.4 M280.3 317.6 C289.7 306.6, 300.7 295.2, 311.7 281 M291.4 318.9 C304.7 303.4, 315.1 290.8, 326 279.7 M292.4 316.7 C304.3 304.3, 313.8 291.6, 325.3 280.1 M306.3 318.2 C310.3 309.3, 318.5 299.9, 334.7 281 M303.7 317.2 C310.6 309.9, 317.8 301.1, 336.8 281.9 M318.6 318.3 C327.7 307.6, 336.2 293, 347.5 283 M317.2 317.8 C326.2 305.3, 335.3 295.4, 348.2 280.9 M326.7 317.3 C338.3 306.9, 347.9 292.4, 354.3 284.4 M328 316.6 C338.9 306.7, 346.9 294.7, 354.9 285.3 M342.5 316.4 C345.4 311.7, 351.5 304.1, 354.3 300.5 M340.5 316.9 C343.1 312.2, 346.9 308.4, 356.7 299.1 M352.6 317.6 C353.3 315.9, 354.4 314.1, 355.5 312.8 M352.6 316.8 C353.5 316, 354.4 314.9, 355.9 313.4"/><path class="sk-l2" d="M207.7 279.6 C237.7 278.2, 266.7 275.7, 353.2 278.3 M208.7 277.2 C257.2 278.2, 306.7 279.2, 351.5 276.9 M351.8 278 C357.2 276.4, 355.6 279.5, 357.4 283.1 M353.7 276.5 C355.9 277.9, 357.9 278.9, 357.5 284.3 M356.1 282.3 C356.6 291.2, 359.3 299.5, 356 315.8 M357.2 283.5 C356.5 290.9, 357.3 297.6, 356.9 314.9 M357.8 314 C356.9 316.3, 355.2 321.9, 351.6 321.5 M357.9 313.3 C357.8 316.1, 357.7 317.7, 354.1 321.5 M351.2 318.6 C295.8 322.7, 243.8 321.9, 210.1 321.3 M351.9 320.9 C301.2 321.5, 249.4 320.6, 206.9 321 M208 320 C206.1 322, 203.8 315.9, 202.9 312.4 M206.7 318.9 C203.3 320.1, 204.3 317.3, 201.8 314.2 M201.3 313.2 C200.3 301.9, 201.8 291.7, 201.4 285.4 M201.3 314.2 C201.2 303.5, 202 291.6, 202.9 283.6 M202 284 C202 277.9, 204.9 278.4, 207.5 279.9 M202.3 283.6 C202.2 278.8, 204.8 277.4, 210.5 279.4 M208 278 C208 278, 208 278, 208 278 M208 278 C208 278, 208 278, 208 278"/><text class="sk-t sk-b" x="369.7999999999999" y="307" font-size="20" text-anchor="start">24.9</text><text class="sk-t" x="190" y="365" font-size="20" text-anchor="end">no dropout</text><path class="sk-f2" d="M208 336L327.2000000000001 336Q333.2000000000001 336 333.2000000000001 342L333.2000000000001 372Q333.2000000000001 378 327.2000000000001 378L208 378Q202 378 202 372L202 342Q202 336 208 336Z"/><path class="sk-l2 sk-hatch" d="M205.2 338.7 C205.2 338.7, 205.2 338.7, 205.2 338.7 M205.2 338.7 C205.2 338.7, 205.2 338.7, 205.2 338.7 M206.7 352.2 C206 349.7, 211.8 346.2, 215.2 340 M205.4 352.1 C207.4 349.3, 212.3 345.3, 216.4 339.6 M205.7 365.3 C210.9 359.3, 215.6 351.7, 227.8 341 M204.7 365.8 C210.1 359.8, 216.8 352.5, 228.2 338.7 M208.4 375.7 C215.9 366.4, 222.5 359.2, 240.4 336.9 M208.4 376.2 C220.2 361.5, 234.3 346, 239.8 339.5 M221.5 375.9 C229.4 364.5, 242.3 355, 251.6 337.6 M221.1 374.4 C230.3 365.7, 240.2 352.9, 253.3 339.8 M235 374 C241.2 367.5, 248.2 356.6, 265.5 339.2 M232.4 376.1 C244.4 361.7, 256.7 348.2, 265.3 338 M243.6 377.1 C256.7 359.9, 269.3 346.2, 277.8 336.5 M244.4 375.6 C254.6 364, 263.7 353.1, 277.8 339.7 M255.4 377.6 C264.1 367.9, 269.8 360.4, 290 338.7 M257.3 375.2 C268.8 362.3, 281.9 348.2, 289.2 339 M270 374.5 C278.7 361.4, 294.3 348.5, 298.8 338.6 M267.7 374.3 C278.4 363.7, 286.8 354.5, 299.2 340.2 M278.8 376.5 C292.2 365.5, 300.5 350.2, 311.4 336.9 M280.3 376.1 C287.3 366.7, 294.1 359.7, 311.2 338.6 M291.3 374.4 C301.4 365.1, 305.5 360.1, 326 338 M293 374.3 C304 362.6, 313.9 349.7, 325 339.5 M303.3 376.3 C314.4 363.2, 324.2 353.6, 331.2 345.7 M305.2 375.7 C311.2 366.8, 319.3 359.5, 329.5 344.6 M315.8 374.2 C321.1 371.7, 324.2 365.8, 330.8 358 M315.3 375.9 C319.7 371.3, 322.3 367.9, 330.6 358.1 M328.3 375.6 C328.9 374.9, 329.7 374.2, 330.5 373.3 M328.2 375.4 C329.1 374.5, 329.6 373.7, 330.4 373.2"/><path class="sk-l2" d="M209.6 335.3 C232.1 333.8, 255.6 333.7, 326.9 337.2 M207.3 335.7 C254.8 334.4, 300.2 334.1, 327.8 336.6 M327.2 336 C329.2 337.8, 331.6 340, 333.5 343.5 M327.4 334.1 C329.1 334.3, 334.9 338.9, 333.8 340.8 M332.1 341.5 C332.3 352.8, 332 361.8, 332.5 373.8 M332.4 341.8 C333.2 351.9, 332.1 363.6, 334 371 M333.2 372 C331.9 375.4, 329.7 379.9, 327.2 378.9 M333 371.5 C332.9 377.3, 332.4 378.9, 328.8 378.2 M327.9 378.3 C301.5 379.1, 275.7 381, 210.1 375.9 M328.2 378.9 C301.3 379, 274.5 378.5, 207.2 377 M208 378 C202.7 376.1, 203.7 375, 200.5 373.7 M209 377.1 C204.2 376.5, 201.2 374.9, 199.6 372.5 M203.7 373.5 C200.5 362.9, 200.1 353.6, 202.2 340 M202.7 371.2 C201.5 361.6, 202.2 348.2, 202 341.1 M202 342 C202.9 337, 202.6 337.8, 206.6 337.4 M203.1 340.2 C201.9 339.5, 206.4 335.6, 207.3 337.9 M208 336 C208 336, 208 336, 208 336 M208 336 C208 336, 208 336, 208 336"/><text class="sk-t sk-b" x="345.2000000000001" y="365" font-size="20" text-anchor="start">24.6</text><text class="sk-t" x="190" y="423" font-size="20" text-anchor="end">2 layers</text><path class="sk-fbad" d="M208 394L253.39999999999992 394Q259.3999999999999 394 259.3999999999999 400L259.3999999999999 430Q259.3999999999999 436 253.39999999999992 436L208 436Q202 436 202 430L202 400Q202 394 208 394Z"/><path class="sk-lbad sk-hatch" d="M205.1 396.9 C205.1 396.9, 205.1 396.9, 205.1 396.9 M205.1 396.9 C205.1 396.9, 205.1 396.9, 205.1 396.9 M203.9 412.3 C211.3 406.3, 211.9 401.1, 218.3 395.2 M204.6 410.2 C209 406.8, 210.8 404.1, 216.6 397.4 M206.4 426.4 C209.8 416.7, 218.4 409.4, 229.8 398.6 M204.7 424.2 C210.2 416.4, 216.8 409, 229.1 397.3 M208.9 436.4 C220.4 419.2, 233.3 404, 240.5 395.9 M208.2 434.2 C219.5 422.2, 230.2 411, 241.2 396.9 M218.3 433.3 C231.3 426.4, 237 414.2, 253.1 396.9 M219 434.1 C227.7 428.5, 233.6 419.3, 252.5 396.6 M233.1 437.2 C239.3 426.4, 245.2 418.7, 260.9 402.2 M231.4 435.9 C242.8 423, 254 409.3, 261.9 401.4 M242.9 433.6 C251.5 426.8, 255 418.3, 260.4 416.2 M243.8 435.6 C249.5 428.9, 254.1 423.1, 261.4 415.4"/><path class="sk-lbad" d="M207.1 395.4 C216.6 396, 224.8 393.9, 251.3 396 M208 394.3 C218.1 393.4, 229.4 394.1, 252.7 394.1 M253.4 394 C256.4 394.8, 258.3 396, 260.5 399.5 M251.9 396 C258.2 395.7, 257.6 393.9, 260.9 402.3 M259 400.7 C258 410, 259.1 424, 259.9 431.7 M258.4 400.2 C259.3 406.9, 260.8 415.4, 259.7 429.2 M259.4 430 C257.7 434.6, 259.4 437.9, 253.7 436.3 M258.9 429.6 C258.8 433.5, 257.9 435, 254.3 434.8 M255.4 438.1 C240.5 434.9, 227.7 435.1, 210.1 434.9 M253.2 436.8 C241.2 435.7, 226.3 435.6, 207.5 435.3 M208 436 C203.8 434.6, 203.7 434.2, 202.6 430.7 M206.9 435.2 C205 438, 203 432.5, 202.4 430.8 M201.7 429.5 C201.6 424, 203.5 415.5, 203 399 M202 430.5 C202.6 417.6, 200.9 406.9, 201.1 400.9 M202 400 C203.7 396.1, 204.6 392.8, 210.1 394.8 M204 401.1 C201.7 395.1, 203.1 393.9, 209.2 396.4 M208 394 C208 394, 208 394, 208 394 M208 394 C208 394, 208 394, 208 394"/><text class="sk-t sk-b" x="271.3999999999999" y="423" font-size="20" text-anchor="start">23.7</text></svg><figcaption>In short: what one change does to the BLEU score of the base model on the development set. The bars start at 23.</figcaption></figure>

## Counting the parameters by hand

The last column of Table 3 follows from the shapes alone. Each encoder layer has one attention block (four matrices: $$W^Q$$, $$W^K$$, $$W^V$$ and $$W^O$$), one feed-forward network (two matrices) and two layer norms. Each decoder layer has two attention blocks. The embedding matrix is [shared by the encoder input, the decoder input and the output layer](tr-feed-forward-and-embeddings.md#embeddings-and-the-shared-matrix). We count each matrix with its bias, and use the paper's shared vocabulary of about 37,000 tokens:

$$
\underbrace{4 \cdot 512^2}_{\text{attention}} + \underbrace{2 \cdot 512 \cdot 2048}_{\text{feed-forward}} = 1{,}048{,}576 + 2{,}097{,}152 = 3{,}145{,}728
$$

That is the main part of one encoder layer.

Now go on to the total. With the biases and the two norms, the layer has 3,152,384 weights. A decoder layer has one more attention block and one more norm: 4,204,032. Six of each make 44,138,496. The shared table adds $$37{,}000 \times 512 = 18{,}944{,}000$$. Together that is 63,082,496, or 63.1 million.

Our script adds up all the pieces for each row:

```text
row                             ours (M) paper (M)
base                                63.1        65
(A) h=1, dk=dv=512                  63.1      same
(A) h=16, dk=dv=32                  63.1      same
(B) dk=16                           56.0        58
(C) N=2                             33.7        36
(C) N=8                             77.8        80
(C) d_model=256, dk=dv=32           26.8        28
(C) d_model=1024, dk=dv=128        163.9       168
(C) d_ff=4096                       88.3        90
big                                214.2       213
base split: encoder 18.9 M, decoder 25.2 M, shared embedding 18.9 M
```

Our counts are 1 to 4 million below the paper's numbers, except for the big model, where we are 1.2 million over it. The paper does not give the exact vocabulary size or how it counted, so a small gap is expected. The pattern matches well: from row to row, our count and the paper's move by similar amounts.

The split is worth a look. The shared embedding alone is 18.9 million weights, as much as the whole encoder stack. The released Marian model has 74.4 million weights mostly for this reason. Its vocabulary of 58,101 tokens adds $$21{,}101 \times 512 = 10{,}803{,}712$$, or 10.8 million, weights to the embedding.

### The count in code

**Method 1: from scratch.** The count is a function of the shapes in Table 3's columns. Each line of it names one matrix or bias of the network. Note $$d_k$$ and $$d_v$$. The query and key projections make $$h$$ heads of $$d_k$$ numbers each. $$W^O$$ takes the $$h \times d_v$$ joined head outputs back to $$d_{\text{model}}$$.

```python
def count_params(N=6, d_model=512, d_ff=2048, h=8, d_k=None, d_v=None, vocab=37000):
    d_k = d_k or d_model // h
    d_v = d_v or d_model // h
    attention = (d_model * h * d_k + h * d_k        # W_Q and its bias: d_model -> h heads of d_k
                 + d_model * h * d_k + h * d_k      # W_K
                 + d_model * h * d_v + h * d_v      # W_V
                 + h * d_v * d_model + d_model)     # W_O: the joined heads -> d_model
    ffn = d_model * d_ff + d_ff + d_ff * d_model + d_model   # two linear layers with biases
    norm = 2 * d_model                                        # LayerNorm: a gain and a bias
    encoder_layer = attention + ffn + 2 * norm                # self-attention, FFN, 2 norms
    decoder_layer = 2 * attention + ffn + 3 * norm            # + attention over the encoder, 3 norms
    embedding = vocab * d_model                               # one matrix, shared 3 ways (Part 2)
    return N * encoder_layer + N * decoder_layer + embedding
```

**Method 2: with the library.** PyTorch has ready-made layers with the paper's structure: `nn.TransformerEncoderLayer` and `nn.TransformerDecoderLayer`. We build $$N$$ of each with the shapes of a row and let PyTorch count. The `meta` device creates the shapes without real numbers, so even the big model takes no memory.

```python
def count_with_torch(N=6, d_model=512, d_ff=2048, h=8, vocab=37000):
    """The same shapes built from PyTorch layers on the 'meta' device: no memory, only shapes."""
    with torch.device('meta'):
        enc = nn.ModuleList([nn.TransformerEncoderLayer(d_model, h, d_ff) for _ in range(N)])
        dec = nn.ModuleList([nn.TransformerDecoderLayer(d_model, h, d_ff) for _ in range(N)])
        emb = nn.Embedding(vocab, d_model)
    return sum(p.numel() for m in (enc, dec, emb) for p in m.parameters())
```

```text
row                  shapes (M) PyTorch (M) paper (M)
base                      63.08       63.08 =        65
(A) h=1, d_k=512          63.08       63.08 =         -
(A) h=4, d_k=128          63.08       63.08 =         -
(A) h=16, d_k=32          63.08       63.08 =         -
(A) h=32, d_k=16          63.08       63.08 =         -
(B) d_k=16                55.99    (cannot)        58
(B) d_k=32                58.35    (cannot)        60
(C) N=2                   33.66       33.66 =        36
(C) N=4                   48.37       48.37 =        50
(C) N=8                   77.80       77.80 =        80
(C) d_model=256           26.83       26.83 =        28
(C) d_model=1024         163.89      163.89 =       168
(C) d_ff=1024             50.49       50.49 =        53
(C) d_ff=4096             88.27       88.27 =        90
big                      214.25      214.25 =       213
Marian: count_params(vocab=58,101) = 73,886,208;  sum of the model's own tensors = 74,410,496;  difference 524,288
  the difference is the two stored tables of sinusoidal positions, 2 x 512 x 512 = 524,288
```

Our function and PyTorch agree to the last weight on every row they can both build ("="). PyTorch's attention cannot build rows (B). It always splits $$d_{\text{model}}$$ into $$h$$ equal heads, so $$d_k = d_{\text{model}}/h = 64$$; a key size of 16 or 32 with 8 heads needs our own code. This table also has the rows that the first one left out. Each follows the same pattern: our count is 1 to 4 million below the paper's, except for the big model.

The last two lines test the function on a real network. With Marian's vocabulary, it gives 73,886,208 weights. Marian itself holds 524,288 more, exactly $$2 \times 512 \times 512$$. Marian stores its sine-wave positions as two tables of 512 positions × 512 numbers, one for the encoder and one for the decoder. The paper computes those values with a formula, so our function does not count them. Everything else matches to the last weight.

> [!TIP] Try it yourself
> Count the weights of one encoder layer with $$d_{\text{model}} = 256$$ and $$d_{ff} = 1024$$, without biases and layer norms.
>
> <details><summary>Show the answer</summary>
>
> Attention: $$4 \times 256^2 = 262{,}144$$. Feed-forward: $$2 \times 256 \times 1024 = 524{,}288$$. Together: 786,432. That is a quarter of the base layer.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Eight or sixteen heads did best.** One head lost 0.9 BLEU, and thirty-two heads lost 0.4, for the same number of weights.
> - **Small keys hurt, and more layers helped up to six.** Two layers gave only 23.7.
> - **Dropout matters:** without it, 24.6 in place of 25.8. Learned positions changed almost nothing.
> - **The number of weights follows from the shapes.** We count 63.1 million for the base model, and the paper says 65.

## Check yourself

<details><summary>Why do all the rows (A) have the same number of weights?</summary>

The product of heads and numbers per head stays 512, so the matrices keep their size.

</details>

<details><summary>Why does the base model have 25.8 here and 27.3 in Table 2?</summary>

It is another test set, newstest2013, and this table uses no checkpoint averaging.

</details>

<details><summary>What does an ablation not tell you?</summary>

How changes work together, and why a score moves. It shows only that it moved.

</details>

**Next:** does the design work for something that is not a translation? [Grammar trees](tr-parsing-and-what-came-next.md).

## The paper and the code

`tx_part6.py` and `tx_part6_code.py` count the weights in two ways.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §6.2 and Table 3 · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

