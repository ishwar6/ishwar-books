---
title: "The Maths of Attention, 6: Linear Memory"
description: "How a whole text fits into one small matrix, why it mixes up facts, and why correcting it is one step of learning."
date: 2027-01-01
tags: [attention, maths, llm]
series: "Attention, From the Ground Up"
series_part: 33
motif: grid
accent: "#f2c14e"
---

Write the fact "A is 10" into a small matrix, and then "B is 5". Ask for A, and the matrix says **13**. The two facts share one place, and a part of B leaks into A.

Yet 36 of the 48 layers in Qwen3-Next remember the past in such a matrix. This page shows how a text fits into it, how large the leak is, and how three small changes control it. Each change is proved, and at the end one map joins all equations of this section. The symbols are those of [the first maths page](attention-maths-scores-and-softmax.md).

> [!TIP] The whole idea in one minute
> Replace the power $$e^{q \cdot k}$$ by a product of two parts, one from the query and one from the key. Then the brackets can move, and all keys and values add up into one matrix $$S$$.
>
> Keys that are not at right angles disturb each other. The **delta rule** writes only the error, and that is one step of gradient descent. A **forget gate** fades old facts like a radioactive sample. Gated DeltaNet does both.

## Scores that split in two

Softmax uses the score function $$e^{q \cdot k}$$. Any function $$\operatorname{sim}(q, k)$$ that measures a match could take its place, if it is never below 0 and the total stays above 0. Some of these functions are a dot product of new vectors. They are called **kernels**:

$$
\operatorname{sim}(q, k) = \phi(q) \cdot \phi(k)
$$

$$\phi$$ is the **feature map**. For example, $$(q \cdot k)^2$$ with two numbers each is $$q_1^2k_1^2 + q_2^2k_2^2 + 2q_1q_2k_1k_2$$. So $$\phi(q) = (q_1^2,\, q_2^2,\, \sqrt{2}\,q_1q_2)$$ does it. For $$q = (1, 2)$$ and $$k = (3, 1)$$, both ways give 25.

Can $$e^{q \cdot k}$$ be split as well? Yes, but only with endlessly many features. Take random vectors $$g$$ of independent normal numbers with mean 0 and variance 1. For those, the mean of $$e^{g \cdot u}$$ is $$e^{\lVert u \rVert^2/2}$$. Put $$u = q + k$$, and multiply out the square:

$$
e^{q \cdot k} = \mathbb{E}_g\Big[\, e^{\,g \cdot q - \lVert q \rVert^2/2}\; e^{\,g \cdot k - \lVert k \rVert^2/2} \,\Big]
$$

Each factor belongs to one side only. The Performer (2020) averages over a limited number of such $$g$$ and comes close to softmax attention. (For the usual $$e^{q \cdot k/\sqrt{d}}$$, divide $$q$$ and $$k$$ by $$d^{1/4}$$ first.) Linear attention takes a simpler map and a new score, and trains the model with it:

$$
\phi(x) = \operatorname{elu}(x) + 1 = \begin{cases} x + 1 & x > 0 \\ e^x & x \le 0 \end{cases}
$$

So 2 becomes 3, and −2 becomes 0.14. The result is always positive, as shares must be.

## Move the brackets

Matrix products can be grouped in any way. Entry by entry, both sides add the same terms $$Q_{ic}K_{jc}V_{jr}$$:

$$
(QK^\top)\,V = Q\,(K^\top V)
$$

On the left stands an $$n \times n$$ grid, and on the right a matrix of $$d \times d_v$$. Count multiplications: $$n^2(d + d_v)$$ against $$2n\,d\,d_v$$. For 1,000 words and 16 numbers each, that is 32 million against 0.5 million. Softmax between $$QK^\top$$ and $$V$$ would block the move. It raises e to every entry of the grid, so the grid must come first.

Now do it for one word $$t$$ that sees only the past. Divide by the total, so that the shares add up to 1:

$$
o_t = \frac{\sum_{j \le t} \big(\phi(q_t) \cdot \phi(k_j)\big)\, v_j}{\sum_{j \le t} \phi(q_t) \cdot \phi(k_j)}
$$

A number times a vector can be written as $$(\phi(k_j)^\top \phi(q_t))\, v_j = v_j \phi(k_j)^\top \phi(q_t)$$. The query is the same in every term, so it leaves the sum:

$$
o_t = \frac{S_t\, \phi(q_t)}{\zeta_t \cdot \phi(q_t)}, \qquad
\begin{aligned} S_t &= S_{t-1} + v_t\, \phi(k_t)^\top \\ \zeta_t &= \zeta_{t-1} + \phi(k_t) \end{aligned}
$$

$$S_t$$ has one row for each number of the value and one column for each number of $$\phi(k)$$. Both $$S$$ and $$\zeta$$ start at 0, get one more term with each word, and never grow. A network that carries a state of fixed size from step to step is an RNN.

By hand, with $$\phi$$ already applied: keys (2, 1) and (1, 2), values 3 and 6, query (1, 1). The memory is 3 × (2, 1) + 6 × (1, 2) = (12, 15), and $$\zeta$$ = (3, 3). The answer is 27 ÷ 6 = 4.5. With the list, the scores are 3 and 3, and (3 × 3 + 3 × 6) ÷ 6 = 4.5.

The answers differ from softmax, because the score is a new one. For a query of 1, keys 0 and 1, and values 3 and 6, softmax gives 5.19. Linear attention gives (2 × 3 + 4 × 6) ÷ 6 = 5.

<figure class="fig sketch"><svg viewBox="0 0 600 392" role="img" aria-label="First way: Q times K turned gives an n by n grid, and then V is mixed. Second way: K turned times V gives a small d by d matrix, and then Q reads it."><text class="sk-t sk-cbad sk-b" x="16" y="26" font-size="21" text-anchor="start">pairs first</text><text class="sk-t" x="20" y="110" font-size="56" text-anchor="middle">(</text><path class="sk-f2" d="M46 40L62 40Q74 40 74 52L74 148Q74 160 62 160L46 160Q34 160 34 148L34 52Q34 40 46 40Z"/><path class="sk-l2" d="M44.2 38.9 C50.8 40.2, 52.5 40, 60.6 38.9 M45.5 39.9 C50.8 39.9, 57.7 39.9, 61.9 39.4 M62 40 C69.1 38.6, 73.7 43.7, 74.5 53.7 M62.7 40.6 C72.4 39.5, 74.5 43.7, 74.7 54.2 M74 53.9 C74.9 83.5, 75.5 111.4, 73.6 150 M73.3 52.1 C72.4 78.2, 73.7 102.8, 74.4 148.9 M74 148 C72.6 155.7, 69.1 159.9, 60.7 162.2 M75.3 148.6 C72.9 154.7, 67.5 161, 59.7 157.7 M62.1 159.6 C57 160.7, 49.1 159.3, 47.7 161 M61.2 160.8 C58.5 159.9, 53.9 160.2, 46.8 159.8 M46 160 C39.6 161.8, 36 155.5, 32.3 146.6 M47.5 158.3 C38.5 162.1, 33 157.1, 36.3 149.2 M33.6 149.7 C36.1 114.4, 35.6 86.2, 34.4 53.3 M33.5 146.9 C32.8 111.7, 33.3 77.2, 34.3 52.6 M34 52 C34.7 45.7, 38.5 38.4, 47.3 38 M34.8 53.6 C35.5 43.3, 38.8 40.8, 47.6 41.7 M46 40 C46 40, 46 40, 46 40 M46 40 C46 40, 46 40, 46 40"/><text class="sk-t sk-b" x="54" y="106.8" font-size="20" text-anchor="middle">Q</text><path class="sk-f1" d="M96 80L192 80Q204 80 204 92L204 108Q204 120 192 120L96 120Q84 120 84 108L84 92Q84 80 96 80Z"/><path class="sk-l1" d="M96.9 81.9 C114.6 78.4, 136.1 79.4, 191.6 81.3 M95.8 79 C132.2 78.9, 166.9 80.5, 192.4 78.9 M192 80 C201.8 78.1, 204 82.7, 204.9 90.5 M191.8 80.4 C198.8 81.2, 202.8 84.7, 205.1 93.4 M204.2 90.5 C202.8 96.3, 203.8 100.1, 202.4 109.6 M204.2 92.2 C204.1 95.8, 203.5 98.3, 203.2 107.9 M204 108 C204.7 114, 198.6 122.1, 190.8 119.7 M205.1 106.5 C205.3 116.3, 199.7 120.1, 191.9 122 M190.6 120.4 C154.9 119.5, 116.5 121.3, 98.2 121.7 M192.6 121 C166.1 120.5, 137.9 120, 96 119.9 M96 120 C90.1 119.9, 86 113.9, 85.5 106.1 M94.3 118.4 C88.9 121.3, 83.9 116.9, 82.6 106.8 M82.8 106.8 C84.1 104, 84.7 98.1, 84.7 93.4 M84.2 107.6 C84 103.2, 83.4 99.2, 83.9 91.4 M84 92 C85.1 81.8, 89.6 79.1, 94.6 79.9 M85.2 92.9 C85.4 82.1, 87.1 78.4, 96 79.5 M96 80 C96 80, 96 80, 96 80 M96 80 C96 80, 96 80, 96 80"/><text class="sk-t sk-b" x="144" y="106.8" font-size="20" text-anchor="middle">K</text><text class="sk-t" x="216" y="110" font-size="56" text-anchor="middle">)</text><path class="sk-f4" d="M246 40L262 40Q274 40 274 52L274 148Q274 160 262 160L246 160Q234 160 234 148L234 52Q234 40 246 40Z"/><path class="sk-l4" d="M245.7 40.6 C250.2 38.7, 251.5 40.4, 262.8 39.6 M246.1 40.3 C252.2 39.4, 259.2 40.2, 262.7 40.7 M262 40 C270.1 42, 274.3 46.1, 275.3 51.7 M261 40.1 C270.2 37.9, 276.1 45.7, 275.6 52.7 M274.6 50.7 C275.6 86.6, 273.2 123.5, 274.8 150 M273 52.5 C273.5 88.2, 273 124.7, 273.9 146.9 M274 148 C272.3 156.8, 268.2 159.8, 260.9 161.6 M275 148.8 C272.6 157.9, 271.9 159.2, 264.1 161.3 M263.2 161 C258.1 159.4, 255.1 160.1, 247.7 158.3 M262 160.8 C257.7 159.4, 252.7 160.1, 245.2 160 M246 160 C236.3 158, 236 156.6, 234.4 150 M245.4 158.4 C239.4 160.5, 234.8 156.7, 234.1 149.5 M235.9 147.7 C231.2 122.5, 233.1 100.1, 235.2 49.9 M234.9 148.2 C234.5 110.5, 234.9 73.2, 233.5 52.1 M234 52 C235.5 42.4, 236.2 39.8, 246.4 41.8 M235.7 52.2 C235.2 46, 240.5 41.1, 244.4 42.2 M246 40 C246 40, 246 40, 246 40 M246 40 C246 40, 246 40, 246 40"/><text class="sk-t sk-b" x="254" y="106.8" font-size="20" text-anchor="middle">V</text><path class="sk-l0" d="M290.4 99.6 C299.5 102.4, 310 101.3, 333.9 102.1 M292.6 99.6 C300.7 99.4, 310.6 99.8, 335.1 100.6"/><path class="sk-l0" d="M336.6 99.5 C334 101.7, 332.3 103.1, 324.6 106.8 M336.3 100.4 C333.7 102, 331.1 103.5, 324.7 106.8"/><path class="sk-l0" d="M336.1 100.6 C333.1 98.6, 331.3 97.8, 325 92.8 M335.7 100.1 C333.2 98.6, 330.3 96.6, 324.9 93.3"/><path class="sk-fbad" d="M362 40L458 40Q470 40 470 52L470 148Q470 160 458 160L362 160Q350 160 350 148L350 52Q350 40 362 40Z"/><path class="sk-lbad sk-hatch" d="M352.9 43.1 C352.9 43.1, 352.9 43.1, 352.9 43.1 M352.9 43.1 C352.9 43.1, 352.9 43.1, 352.9 43.1 M353.7 58.3 C355.4 52.3, 357.9 49.6, 366.2 44.2 M352.4 56.5 C355.5 53.2, 358.1 49.3, 365.2 42.4 M351.7 72.5 C362.9 60.2, 369.6 54.7, 377.7 44.2 M352.2 69.8 C358.6 63, 365.8 55.3, 375.9 42 M352.6 82.4 C363.8 69.8, 377.5 56.7, 388.3 43.4 M353.8 84.1 C364.6 71.5, 375.1 58.8, 389.4 42.3 M352.6 98.4 C370.3 78.9, 386.3 58.9, 400.3 44.1 M352.2 96.8 C367.5 83.6, 379.6 67.2, 400.2 42.4 M354.1 109.8 C373.5 90.3, 391.8 67.2, 411.2 41.4 M352 112 C373 88, 394.3 62.3, 412.8 43.9 M353 126.4 C368.5 105.3, 388.1 84.7, 423.9 43 M353.3 124.7 C372.1 102.6, 390.6 80.6, 424.4 42.9 M353.5 137.5 C373.8 117.2, 391 98.1, 435.3 44.3 M354.2 138.6 C372.5 119.8, 389.9 99.2, 437.3 44 M351.4 153 C381.6 122, 409 93.5, 449.5 44.7 M353.8 152.9 C383.8 116.8, 414.6 82.5, 447.9 43.7 M362.5 155.4 C397.6 116, 430.9 75.3, 459.5 43.4 M360 157.5 C399.9 114, 438.7 70.5, 460.3 43.4 M371.2 157.5 C401.1 126, 430.7 90.6, 468.7 47.3 M373.7 157.6 C405.9 120.5, 436.1 85.8, 468.4 48.9 M386.1 157 C404.9 130.8, 429 105.6, 469 61.1 M385.4 157.8 C414.6 123.4, 443.8 88.9, 468.3 61.9 M397.4 155.6 C412.7 139.8, 428.5 123.8, 467 75.5 M397.4 157.4 C423.5 127.7, 449.6 97, 468.6 75.8 M409.9 156.3 C421 144.1, 436 128.3, 468 89.7 M409 155.8 C428.9 134.6, 446.1 114.9, 468.1 90.1 M418.7 155.3 C439.3 134.4, 456.5 114.4, 468.9 102.8 M421 156.6 C434.1 141.9, 449.5 126.8, 466.7 102.8 M430.5 155.4 C443.4 149.2, 449.7 136.7, 465.8 118.4 M432.3 157 C447.2 141.3, 459.9 126.1, 467.6 116.4 M445.7 156.3 C453.5 150.1, 459.7 140.3, 466.3 131.3 M445.4 157.5 C450.9 149.5, 458.1 141.7, 467.8 129.7 M456.9 158.6 C459.9 152.3, 460.5 149.1, 467.7 143.3 M456.1 157.8 C459.8 154.1, 461 150.1, 468 143.7"/><path class="sk-lbad" d="M359.8 39.4 C382.9 38.3, 398.4 42.2, 456.8 39.4 M361.9 40.8 C389.8 41.6, 419.6 41.7, 459 39.5 M458 40 C466.4 39.5, 471.7 45.5, 468.8 53.2 M457.1 39 C468.3 41.5, 468.5 45.8, 468.8 53.9 M472.1 53.6 C468.4 74.3, 469.6 91.8, 471.4 149.9 M469.6 51.1 C469.2 84.2, 469.6 116.3, 469.6 148.7 M470 148 C469.5 157.5, 466.3 162, 457.5 162.2 M470.3 147.1 C470.3 155.9, 463.5 159.6, 455.9 157.9 M456.1 161.2 C426.1 159.5, 393.7 160.4, 364.1 160.3 M457.1 160.9 C430.5 161.5, 403.7 160.1, 362.9 160.7 M362 160 C355 161.5, 351.8 157.2, 348.9 147.4 M362.8 158.8 C352.5 161.6, 350.5 155.7, 352.1 147.8 M351.3 149.2 C353.2 121.4, 352.4 98.9, 348.7 52.4 M350.1 146.9 C350 114.9, 348.8 82.2, 349.5 52.1 M350 52 C349.2 45.2, 352.9 39, 362.4 38.1 M349.4 53 C350.5 45.1, 353.1 39.2, 362.6 40.9 M362 40 C362 40, 362 40, 362 40 M362 40 C362 40, 362 40, 362 40"/><text class="sk-t sk-b" x="410" y="106.8" font-size="20" text-anchor="middle">n × n</text><text class="sk-t" x="484" y="96" font-size="20" text-anchor="start">grows</text><text class="sk-t" x="484" y="122" font-size="20" text-anchor="start">with n²</text><path class="sk-l0 sk-dash" d="M16.4 185.3 C129.3 189.5, 243.1 188, 584 186.8 M16.1 186 C198.2 184.7, 379.5 184.4, 583.7 185.7"/><text class="sk-t sk-c3 sk-b" x="16" y="220" font-size="21" text-anchor="start">memory first</text><path class="sk-f2" d="M32 240L48 240Q60 240 60 252L60 348Q60 360 48 360L32 360Q20 360 20 348L20 252Q20 240 32 240Z"/><path class="sk-l2" d="M31.8 241.3 C36 240.5, 39.3 238.5, 49.1 240.2 M32.5 239.3 C37.5 240, 43.3 240.8, 47.7 239.2 M48 240 C57.4 238.4, 57.8 243.5, 59.6 251.1 M49.9 238.5 C56.1 239.9, 60.1 242.9, 59.7 252.3 M58.3 250.3 C59 277.4, 61.7 304, 58.2 349.8 M59.4 251.5 C58.1 274.9, 58.9 297.6, 59.1 348.9 M60 348 C59.1 354.3, 55.4 361.9, 47.8 361.5 M60.1 347.3 C60 354.1, 57.9 357.7, 50.3 361.5 M47.5 358.9 C40.6 361.6, 36.3 361, 33.7 361 M48 360.7 C42.5 360.5, 36.1 359.7, 31.1 360.8 M32 360 C26.1 362, 21.8 353.9, 20.9 346.4 M30.7 358.9 C23.3 360.1, 22.3 355.3, 19.8 348.2 M19.3 347.2 C18.3 310.3, 19.9 274.5, 19.4 253.4 M19.3 348.2 C19.5 313.7, 20.4 278.1, 20.9 251.6 M20 252 C20 241.9, 24.9 240.4, 31.5 241.9 M20.3 251.6 C20.2 242.8, 24.8 239.4, 34.5 241.4 M32 240 C32 240, 32 240, 32 240 M32 240 C32 240, 32 240, 32 240"/><text class="sk-t sk-b" x="40" y="306.8" font-size="20" text-anchor="middle">Q</text><text class="sk-t" x="76" y="310" font-size="56" text-anchor="middle">(</text><path class="sk-f1" d="M100 280L196 280Q208 280 208 292L208 308Q208 320 196 320L100 320Q88 320 88 308L88 292Q88 280 100 280Z"/><path class="sk-l1" d="M98.4 280.4 C117.6 280.5, 136.7 279.1, 194.4 278.5 M101.1 280.5 C134.3 280.7, 169.1 281, 196.1 280.9 M196 280 C203.7 277.9, 206.1 282.5, 207.9 292.3 M197 278.3 C205.5 281.6, 206.4 283.9, 208.1 291.5 M206.9 291.1 C208.9 296.9, 208.1 298, 208.8 309.4 M208.3 291.7 C207.8 298, 208.5 305.4, 208 308 M208 308 C209.1 317.1, 203 319.7, 195.9 319 M207.9 309.6 C210.4 315.7, 203 321.8, 195.4 320.9 M193.9 319.4 C178.6 320.4, 158.7 318.8, 102.1 321.8 M195.4 320.9 C159.2 319.9, 122.4 320.2, 100.2 321.1 M100 320 C90.2 320, 89.7 316.7, 87.7 305.9 M99.9 319 C91.7 319.3, 86.2 315.1, 89.2 305.8 M86.6 308.3 C88.5 304.1, 87.2 295.6, 87.9 293.5 M88 308.6 C87.7 304.2, 87.4 298.6, 88.3 292.4 M88 292 C88.5 282.5, 94 281.1, 101.3 279.4 M88.7 290.9 C88.1 281.6, 91.1 282, 100.9 279.2 M100 280 C100 280, 100 280, 100 280 M100 280 C100 280, 100 280, 100 280"/><text class="sk-t sk-b" x="148" y="306.8" font-size="20" text-anchor="middle">K</text><path class="sk-f4" d="M230 240L246 240Q258 240 258 252L258 348Q258 360 246 360L230 360Q218 360 218 348L218 252Q218 240 230 240Z"/><path class="sk-l4" d="M231.3 239.4 C233.4 238.9, 236.3 238.9, 245.7 240.9 M229.4 239.8 C237 239.5, 242.8 239.3, 246.5 240.5 M246 240 C252 241.8, 256.4 246, 258.3 253.5 M246.2 238.1 C251.9 238.3, 259.7 244.9, 258.6 250.8 M256.9 251.5 C257.7 285, 257.3 316.1, 257.3 349.8 M257.2 251.8 C257.2 284.8, 256.1 319.5, 258.8 347 M258 348 C256.7 355.4, 252.5 361.9, 246 360.9 M257.8 347.5 C257.7 357.3, 255.2 360.9, 247.6 360.2 M246.6 360.3 C243.2 360.3, 240.4 361.8, 231.7 358.3 M246.8 360.7 C243 360, 239.2 359.6, 229.4 359.2 M230 360 C220.7 358.1, 219.7 355, 216.5 349.7 M231 359.1 C222.2 358.5, 217.2 354.9, 215.6 348.5 M219.7 349.5 C215.8 318.4, 215.3 288.5, 218.2 250 M218.7 347.2 C216.7 312.6, 217.3 274, 218 251.1 M218 252 C218.9 243, 220.6 241.8, 228.6 241.4 M219.1 250.2 C217.9 245.5, 224.4 239.6, 229.3 241.9 M230 240 C230 240, 230 240, 230 240 M230 240 C230 240, 230 240, 230 240"/><text class="sk-t sk-b" x="238" y="306.8" font-size="20" text-anchor="middle">V</text><text class="sk-t" x="272" y="310" font-size="56" text-anchor="middle">)</text><path class="sk-l0" d="M292.3 298.1 C312.5 298.1, 330.3 299.2, 385 299.4 M291.6 298.9 C311.3 299.2, 329.5 300.5, 385.1 300.3"/><path class="sk-l0" d="M383.7 300.5 C381.6 301.8, 379.1 302.4, 372.1 307.4 M384 300.1 C381.4 301.2, 379.2 303, 372.6 306.7"/><path class="sk-l0" d="M383.2 300.1 C382.2 298.8, 379.6 297.2, 372.6 293.4 M384.1 299.8 C381 297.9, 378.4 296.3, 372.8 293.2"/><path class="sk-f3" d="M410 278L430 278Q442 278 442 290L442 310Q442 322 430 322L410 322Q398 322 398 310L398 290Q398 278 410 278Z"/><path class="sk-l3" d="M410.9 277.1 C412.9 277.7, 419.8 278.1, 430.6 276.5 M410.8 278.9 C416.1 278.9, 421.8 278.3, 430.3 277.5 M430 278 C438 277.8, 441.5 280, 443.9 291.9 M431.2 279.5 C436.6 278.1, 441.8 282, 444.4 290.7 M442.2 291.9 C441 295, 443.5 301.2, 443.6 311.7 M443 290.5 C443.2 296.3, 442.8 304, 441.8 309.5 M442 310 C439.9 319.8, 439.1 323.8, 430.5 321.6 M441.2 309.8 C441 315.7, 437.8 324.2, 430.2 324.4 M428.9 321.4 C421.5 323.4, 417.7 321.8, 412.1 321.9 M430.8 322.8 C422.1 322.5, 416.1 322.8, 409.8 321.5 M410 322 C402.9 321.1, 399.6 319.3, 396.2 309.7 M411.3 321.4 C403.9 322.4, 395.9 316, 396.2 311.2 M400.1 311.9 C397.9 304.6, 397.9 294.5, 399.7 290 M397.2 309.5 C397.5 305.9, 397.8 301.9, 398.5 290.4 M398 290 C396.1 283.2, 400.3 278.2, 411.2 278.2 M396.4 289.7 C397.4 283.8, 402.7 278.1, 408 275.9 M410 278 C410 278, 410 278, 410 278 M410 278 C410 278, 410 278, 410 278"/><text class="sk-t sk-b" x="420" y="306.8" font-size="20" text-anchor="middle">S</text><text class="sk-t" x="484" y="296" font-size="20" text-anchor="start">never</text><text class="sk-t" x="484" y="322" font-size="20" text-anchor="start">grows</text><text class="sk-t sk-cq" x="300" y="384" font-size="19.5" text-anchor="middle">the same three matrices</text></svg><figcaption>In short: the same three matrices, grouped in two ways. One way builds a grid of all pairs, and the other a small square.</figcaption></figure>

## How much fits in

From here on, leave out $$\phi$$ and the division, as the newer designs do. Read the memory with a stored key $$k_i$$:

$$
\begin{gathered}
S k_i = \sum_j v_j\,(k_j \cdot k_i) \\[6pt]
= \underbrace{v_i \lVert k_i \rVert^2}_{\text{the fact}} + \underbrace{\sum_{j \ne i} v_j\,(k_j \cdot k_i)}_{\text{crosstalk } \varepsilon}
\end{gathered}
$$

With A = 10 at the key (1, 0) and B = 5 at (0.6, 0.8), asking for A gives 10 + 5 × 0.6 = 13. Only keys at right angles are safe for any values, and $$d$$ numbers have room for only $$d$$ such directions.

How large is the leak for random keys of length 1? By symmetry, every coordinate of a random direction has the same average square. The $$d$$ squares add up to 1, so each is $$1/d$$ on average. Turn the axes so that $$k_i$$ is the first axis. Then $$k_j \cdot k_i$$ is one coordinate of $$k_j$$, so its average square is $$1/d$$.

The keys are independent of each other and of the values, so the mixed terms cancel on average, as in [the proof of √d](attention-maths-scaling-and-gradients.md#how-far-a-random-sum-spreads). Their squares add up. With values of equal length:

$$
\begin{gathered}
\frac{\mathbb{E}\lVert \varepsilon \rVert^2}{\lVert v_i \rVert^2} = \frac{n-1}{d}, \\[6pt]
\text{typical relative error} = \sqrt{\frac{n-1}{d}}
\end{gathered}
$$

("Typical" means the root of the average square.) For $$d$$ = 64, 16 facts give 0.48 and 64 facts give 0.99. Measured, with random facts in a memory of 64 × 64: 0.49 and 1.00.

> [!PAPER] Schlag, Irie, Schmidhuber (2021), Linear Transformers Are Secretly Fast Weight Programmers · Section 4.1 · page 3
> [![The passage of Schlag et al. that says the keys need to be orthogonal and that storing more associations than dimensions gives a retrieval error](/img/attention/papers/p6-fwp-capacity.png)](/img/attention/papers/p6-fwp-capacity.png)
>
> **What it says:** To keep facts apart, "the respective keys need to be orthogonal". A space of $$d_{\text{dot}}$$ numbers has no more than $$d_{\text{dot}}$$ orthogonal vectors, so storing more "will result in a retrieval error".
>
> **What it means:**
>
> *Orthogonal* means at a right angle. The paper gives the hard limit for perfect keys, and the root above gives the typical error long before that limit, for random keys. The same paper brought the delta rule to transformers.

## The delta rule is one step of learning

Adding has a second fault: it cannot replace. Write x = 1 and later x = 5, and the memory says 6. So ask the memory first, and measure its error for the new pair:

$$
\begin{gathered}
\mathcal{L}_t(S) = \tfrac{1}{2}\, \lVert v_t - S k_t \rVert^2 \\[6pt]
= \tfrac{1}{2} \sum_r \Big(v_r - \sum_c S_{rc}\, k_c\Big)^2
\end{gathered}
$$

The entry $$S_{rc}$$ appears only in line $$r$$, with the factor $$-k_c$$. So the slope is $$-(v_r - \sum_{c'} S_{rc'} k_{c'})\,k_c$$, and for the whole matrix $$-(v_t - S k_t)\,k_t^\top$$. Take one step of size $$\beta_t$$ against it:

$$
S_t = S_{t-1} + \beta_t\,(v_t - S_{t-1} k_t)\, k_t^\top
$$

That is the **delta rule**. The memory learns while it reads, one step for each word. If it says 1 and the new value is 5, a step of 1 gives 5 and a step of 0.5 gives 3.

What is left of the error after the step? Multiply by $$k_t$$:

$$
v_t - S_t k_t = \big(1 - \beta_t \lVert k_t \rVert^2\big)\,(v_t - S_{t-1} k_t)
$$

With a key of length 1 and $$\beta_t = 1$$, nothing is left: **the newest fact is always recalled exactly.** With a key of length 2, the correction would be 4 times too large. That is why the keys are scaled to length 1.

### The same step as a projection

Sort the terms by what touches the old memory:

$$
S_t = S_{t-1}\big(I - \beta_t\, k_t k_t^\top\big) + \beta_t\, v_t k_t^\top
$$

What does $$I - \beta k k^\top$$ do to a vector? Along $$k$$ it gives $$k - \beta k (k \cdot k) = (1 - \beta)\,k$$. To a vector $$u$$ at a right angle it gives $$u - \beta k (k \cdot u) = u$$. Every vector is a sum of two such parts. So the part along $$k$$ shrinks, and the part at a right angle stays. With $$\beta = 1$$ it flattens the space onto the plane at a right angle to $$k$$. That is a **projection**: doing it twice changes nothing more.

For $$k$$ = (0.6, 0.8) and $$\beta = 1$$ the matrix has the rows (0.64, −0.48) and (−0.48, 0.36). Apply it to the memory (10, 0) to get (6.4, −4.8), and write 5 × (0.6, 0.8) = (3, 4). The sum is (9.4, −0.8). It answers 5 for B, as it should, and 9.4 for A instead of 13.

<figure class="scene3d"><div class="scene3d-box" data-scene="attn_project"></div><figcaption>A cloud of directions, and one key. The matrix in the brackets pulls every point towards the plane at a right angle to the key. At ½ it goes half of the way, at 1 the ball is flat, and at 2 every point comes out on the other side.</figcaption></figure>

When are *all* facts recalled exactly? If the keys stand at right angles, a later write does not touch an earlier direction. So with full writes ($$\beta = 1$$) every fact stays exact, up to $$d$$ of them. If the keys overlap but none is a mix of the others, one pass usually leaves errors. Many rounds over the same facts make them as small as you like. In my check, 4 facts in 6 numbers had no error above $$10^{-15}$$ after 400 rounds. A model reads its text only once, so it must live with the rest.

<figure class="scene3d"><div class="scene3d-box" data-scene="attn_lab_memory"></div><figcaption>It starts with A = 10 and B = 5 from the text, simply added. Switch to the delta rule: B becomes exact, and A is 9.4. Then write A and B again, five times each in turn, and both are right to two decimals. Leave the forget gate α at 1 for now. The next section explains it.</figcaption></figure>

### A third way to say it

Both rules are also the answer to a small search: change the memory as little as possible, and fit a target $$u$$.

$$
S_t = \arg\min_S\; \lVert S - S_{t-1} \rVert^2 - 2\,(S k_t) \cdot u
$$

The slope is $$2(S - S_{t-1}) - 2\,u k_t^\top$$, and it is 0 at $$S = S_{t-1} + u k_t^\top$$. With $$u = v_t$$ this is plain adding. With $$u = \beta_t (v_t - S_{t-1}k_t)$$ it is the delta rule. The designs differ only in what they ask the memory to fit.

## The forget gate fades like a half-life

Multiply the whole memory by a number $$\alpha$$ between 0 and 1 before each write. Put the rule into itself again and again:

$$
S_t = \alpha S_{t-1} + v_t k_t^\top = \sum_{j \le t} \alpha^{\,t-j}\, v_j k_j^\top
$$

A fact that is $$m$$ steps old has the weight $$\alpha^m$$. Half is left when $$\alpha^m = \tfrac{1}{2}$$, so the half-life is $$m = \ln 2 / (-\ln \alpha)$$. In a very long text, all weights together form a geometric series. Call its sum $$y = 1 + \alpha + \alpha^2 + \dots$$. Then $$\alpha y = y - 1$$, so $$y = 1/(1 - \alpha)$$.

| $$\alpha$$ | Half-life | Sum of all weights |
|---|---|---|
| 0.9 | 6.6 words | 10 |
| 0.99 | 69 words | 100 |
| 0.999 | 693 words | 1,000 |

After 10 words, 0.9 has kept 0.35 of a fact. After 500 words, 0.999 has kept 0.61.

Forgetting also limits the crosstalk. The leak of a fact that is $$m$$ steps old now counts $$\alpha^{2m}$$ in the sum of squares. For the newest fact, the sum $$\alpha^2 + \alpha^4 + \dots$$ takes the place of $$n - 1$$:

$$
\begin{gathered}
\text{relative error of the newest fact} \\[6pt]
\approx \sqrt{\frac{\alpha^2}{(1 - \alpha^2)\,d}}
\end{gathered}
$$

With $$\alpha$$ = 0.99 and $$d$$ = 64 the error rises to 0.88 and stays there, however long the text is. (Measured with 300 memories of 1,000 random facts each: 0.88.) The price is that old facts are gone.

<figure class="fig sketch"><svg viewBox="0 0 600 312" role="img" aria-label="A fact with the gate 0.99. After 69 words half is left, after 138 words a quarter and after 207 words an eighth."><path class="sk-l0" d="M59.1 249.4 C164.8 251.7, 268.1 251.5, 579.3 249.4 M59.8 249.9 C241.3 252.6, 423.7 252.6, 580 249.7"/><path class="sk-l0" d="M580.3 250.7 C577.6 251.1, 576.2 252.8, 568.7 257.1 M579.9 249.7 C576 252.3, 571.6 255.4, 569 256.3"/><path class="sk-l0" d="M579.9 250.3 C578.2 248, 575.1 247.5, 569.2 243.1 M580.1 250.1 C575.6 247.1, 571.6 244.8, 569.2 243.6"/><path class="sk-l0" d="M58.6 249.7 C57.1 207.5, 58.6 162.6, 58.2 31.8 M60.5 249.7 C57.6 202.2, 58.1 155.5, 59.2 30.5"/><path class="sk-l0" d="M60.6 29.5 C61.6 32.5, 63.5 34.8, 66.4 41.3 M60.3 30.4 C61.9 33, 63.5 35.5, 66.6 41.2"/><path class="sk-l0" d="M60.1 30.6 C57.9 32.2, 57 34.9, 53.5 40.6 M59.7 30.1 C58.4 33.2, 56.6 35.7, 53.3 41.2"/><path class="sk-l2 sk-thick" d="M60.6 49.6 C64.3 52.9, 74.3 62.9, 81.1 69.1 C87.9 75.2, 94.2 81.1, 101.3 86.8 C108.3 92.4, 116.1 98, 123.2 102.8 C130.3 107.7, 137.2 111.7, 143.8 116 C150.5 120.3, 156.5 124.6, 163.3 128.6 C170.1 132.6, 177.5 136.2, 184.6 140 C191.6 143.9, 198.7 148.3, 205.6 151.6 C212.4 154.8, 218.8 156.8, 225.9 159.7 C232.9 162.6, 241 166, 247.9 168.9 C254.9 171.7, 260.6 174.3, 267.7 176.8 C274.7 179.3, 282.9 181.7, 290.1 183.8 C297.2 185.9, 303.8 187.4, 310.6 189.3 C317.4 191.3, 324.1 193.7, 330.8 195.5 C337.6 197.3, 344.1 198.5, 351 200.1 C358 201.8, 365.8 203.9, 372.8 205.6 C379.9 207.3, 386.5 208.9, 393.4 210.2 C400.3 211.5, 407.2 212.1, 414 213.4 C420.8 214.7, 427.2 216.8, 434.2 218 C441.2 219.2, 449.3 219.7, 456.3 220.7 C463.2 221.7, 469.3 223, 476 223.7 C482.7 224.5, 489.4 224.4, 496.6 225.2 C503.8 226.1, 511.9 227.9, 519.1 228.9 C526.3 229.8, 532.8 230.4, 539.7 230.8 C546.7 231.2, 557.4 231, 560.7 231.2 M59.8 48.6 C63.4 52.1, 73.7 64.1, 80.5 70.2 C87.3 76.3, 93.2 79.9, 100.5 85.1 C107.7 90.3, 116.7 96.1, 123.8 101.3 C130.8 106.5, 136.3 111.8, 143 116.2 C149.7 120.6, 156.9 123.4, 163.9 127.6 C170.9 131.9, 178.1 137.6, 184.9 141.6 C191.7 145.6, 197.6 148.3, 204.6 151.6 C211.6 154.8, 219.6 158.3, 227 161.1 C234.3 163.9, 242 165.7, 248.7 168.4 C255.5 171.1, 260.8 175, 267.6 177.5 C274.3 180.1, 282.2 181.2, 289.4 183.5 C296.7 185.7, 304.3 189.1, 311.1 191.1 C317.9 193.1, 323.6 193.4, 330.3 195.2 C336.9 197, 343.7 200.2, 351 202.1 C358.2 204, 366.9 205, 373.8 206.5 C380.7 208, 386 209.8, 392.5 211 C399 212.1, 405.8 212.2, 413 213.5 C420.2 214.8, 428.2 217.6, 435.5 218.6 C442.9 219.6, 449.8 218.7, 456.8 219.5 C463.9 220.3, 471.1 221.9, 477.6 223.1 C484.2 224.3, 489.4 225.8, 496.4 226.7 C503.3 227.6, 512.5 228, 519.5 228.6 C526.6 229.2, 531.8 230.1, 538.5 230.5 C545.1 230.9, 556 230.7, 559.5 231"/><circle class="sk-f3" cx="60" cy="50" r="7"/><path class="sk-l3" d="M58.1 44.3 C59.2 44.1, 61.5 43.4, 62.9 44 C64.3 44.6, 65.9 46.3, 66.3 47.7 C66.6 49.1, 65.5 51.2, 65.1 52.4 C64.7 53.7, 64.9 54.3, 63.9 55 C62.9 55.8, 60.5 56.8, 59.1 56.8 C57.6 56.9, 56.3 56.4, 55.2 55.1 C54.2 53.8, 52.8 50.7, 52.9 49.2 C53 47.6, 54.6 46.5, 55.7 45.7 C56.7 44.8, 58.3 44.6, 59.1 44.1 C59.8 43.6, 60.4 43.1, 60.4 43 M61.6 45 C62.4 45.2, 63.6 45.3, 64.5 46.6 C65.4 48, 67 51.8, 67.1 53.1 C67.2 54.4, 66.2 53.8, 65.2 54.4 C64.1 55, 62.6 56.4, 60.8 56.6 C59 56.9, 55.1 56.9, 54.1 56 C53.2 55.1, 54.9 53, 54.8 51.4 C54.8 49.9, 53.2 48.2, 53.6 46.7 C54.1 45.1, 56.1 42.8, 57.5 42.2 C58.9 41.7, 61.5 43.4, 62.3 43.5 C63.2 43.7, 62.9 43, 62.8 43.3"/><text class="sk-t sk-c3 sk-b" x="74" y="38" font-size="23" text-anchor="start">1</text><text class="sk-t" x="60" y="278" font-size="20" text-anchor="middle">0</text><path class="sk-l3 sk-dash" d="M204.7 148.3 C202.3 171.6, 202.7 187.9, 203.9 252.1 M204 150 C205.2 182.3, 203.7 213.7, 203 249.2"/><circle class="sk-f3" cx="203.75" cy="150" r="7"/><path class="sk-l3" d="M206.8 142.7 C208.2 143.1, 209.7 145.6, 210.3 147 C211 148.3, 211.1 149.2, 210.7 150.8 C210.2 152.3, 209 155.1, 207.7 156.1 C206.3 157.2, 204 157, 202.6 156.9 C201.2 156.8, 200 156.6, 199.3 155.5 C198.6 154.5, 198.6 152.2, 198.2 150.6 C197.8 149, 196.6 147.2, 197.1 146.1 C197.6 145, 199.8 144.7, 201.3 144.1 C202.9 143.6, 205.4 142.8, 206.4 143 C207.5 143.3, 207.8 145.6, 207.8 145.8 M204.3 142.4 C205.5 142.5, 206.7 144.4, 207.9 145.4 C209.2 146.3, 211.8 146.8, 211.8 148 C211.8 149.3, 209.2 151.3, 208 152.9 C206.8 154.5, 206.1 157.3, 204.8 157.7 C203.5 158, 201.2 155.9, 200.3 154.9 C199.3 154, 199.9 153.4, 199.2 152.1 C198.5 150.8, 196.2 148.5, 196.2 147.1 C196.1 145.7, 197.9 144.4, 199 143.7 C200.1 142.9, 201.9 142.9, 202.7 142.6 C203.5 142.3, 203.8 141.4, 203.8 141.9"/><text class="sk-t sk-c3 sk-b" x="217.75" y="138" font-size="23" text-anchor="start">0.5</text><text class="sk-t" x="203.75" y="278" font-size="20" text-anchor="middle">69</text><path class="sk-l3 sk-dash" d="M345.9 200.4 C345.8 209.8, 345.8 218.5, 345.9 248.5 M348.6 200.5 C347 218, 347 236.5, 347.6 250.9"/><circle class="sk-f3" cx="347.5" cy="200" r="7"/><path class="sk-l3" d="M346.3 192.5 C347.5 192.3, 349.2 193.5, 350.6 194.5 C352 195.5, 354 197.4, 354.6 198.5 C355.3 199.7, 355.3 200.2, 354.6 201.6 C353.9 203.1, 352 206.1, 350.6 207.1 C349.1 208.1, 347.5 207.9, 346 207.5 C344.5 207.2, 342.5 206.4, 341.8 205.1 C341 203.9, 341.3 202, 341.5 200.2 C341.7 198.4, 341.9 195.9, 343.2 194.5 C344.5 193.2, 348 192.3, 349.4 192.2 C350.8 192.1, 351.8 193.7, 351.5 194 M346.9 193.8 C348.5 193.7, 349.9 194.2, 350.9 194.6 C351.8 195, 352 195.2, 352.4 196.2 C352.9 197.3, 353.6 199.5, 353.5 200.9 C353.4 202.4, 353 203.7, 351.9 204.6 C350.7 205.6, 347.9 206.3, 346.7 206.5 C345.4 206.7, 345.4 206.7, 344.2 205.8 C343 204.9, 339.9 202.8, 339.4 201.1 C338.8 199.4, 339.7 197.2, 340.8 195.7 C342 194.3, 345.7 192.7, 346.4 192.4 C347 192.2, 344.6 194.5, 344.7 194.5"/><text class="sk-t sk-c3 sk-b" x="361.5" y="188" font-size="23" text-anchor="start">0.25</text><text class="sk-t" x="347.5" y="278" font-size="20" text-anchor="middle">138</text><path class="sk-l3 sk-dash" d="M491.6 223.1 C493.4 227.9, 492.8 234, 492.3 249.4 M490.9 223.9 C491.5 229.5, 490.7 236, 492.3 250.3"/><circle class="sk-f3" cx="491.25" cy="225" r="7"/><path class="sk-l3" d="M492.9 218 C494 218.4, 495.3 221, 496 222.5 C496.6 223.9, 497.1 225.4, 497 226.7 C496.8 228.1, 496 229.7, 495.1 230.5 C494.2 231.4, 493 231.8, 491.6 231.9 C490.1 232, 487.3 232.3, 486.2 231.3 C485 230.2, 484.7 227.1, 484.6 225.6 C484.5 224, 484.9 223.3, 485.6 222 C486.3 220.7, 487.3 218.5, 488.7 217.8 C490.2 217.1, 493.5 217.9, 494.4 218 C495.3 218, 494.3 217.8, 494.4 218.1 M493.2 217.4 C494.6 217.5, 498.3 219.2, 499 220.8 C499.6 222.4, 497.9 225.3, 497.3 226.9 C496.6 228.5, 496.6 229.5, 495.2 230.4 C493.8 231.2, 490.3 232.2, 488.8 232.1 C487.4 232.1, 487 231.4, 486.5 230.1 C486 228.8, 485.8 226.2, 485.9 224.4 C486.1 222.6, 487.1 220.4, 487.5 219.4 C487.9 218.4, 487.3 218.5, 488.4 218.3 C489.5 218, 492.6 217.5, 493.8 217.7 C495.1 217.8, 495.8 219.1, 495.9 219.1"/><text class="sk-t sk-c3 sk-b" x="505.25" y="213" font-size="23" text-anchor="start">0.125</text><text class="sk-t" x="491.25" y="278" font-size="20" text-anchor="middle">207</text><text class="sk-t sk-cq" x="576" y="304" font-size="19.5" text-anchor="end">words later</text><text class="sk-t sk-b" x="330" y="52" font-size="20" text-anchor="start">gate 0.99: half is gone</text><text class="sk-t" x="330" y="78" font-size="20" text-anchor="start">every 69 words</text></svg><figcaption>In short: every step keeps the same part of what is there. After one half-life half is left, after two a quarter.</figcaption></figure>

## Both together: Gated DeltaNet, and one gate for each channel

**Gated DeltaNet** first forgets and then corrects. Call the faded memory $$\tilde{S} = \alpha_t S_{t-1}$$, and use the delta rule on it. Sorted by terms:

$$
\begin{gathered}
S_t = \alpha_t\, S_{t-1}\big(I - \beta_t\, k_t k_t^\top\big) \\[6pt]
+ \beta_t\, v_t k_t^\top, \\[6pt]
o_t = S_t\, q_t
\end{gathered}
$$

The memory holds 4, the new value is 10, and both gates are 0.5. Forget: 2. The gap is 8, and half of it is written: 6. With the formula: 0.5 × 4 × 0.5 + 0.5 × 10 = 6.

**Kimi Delta Attention** gives each number of the key its own gate. $$\alpha_t$$ is now a list, and $$\operatorname{Diag}(\alpha_t)$$ has it on the diagonal:

$$
\begin{gathered}
\tilde{S}_t = S_{t-1} \operatorname{Diag}(\alpha_t), \\[6pt]
S_t = \tilde{S}_t + \beta_t\,(v_t - \tilde{S}_t k_t)\,k_t^\top
\end{gathered}
$$

A diagonal matrix on the right scales columns: $$(\tilde{S}_t)_{rc} = (S_{t-1})_{rc}\,\alpha_{t,c}$$. Two columns hold 10 and 10, and the gates are 0.9 and 0.1. They become 9 and 1. Then correct with the key (1, 0), the value 5 and $$\beta$$ = 0.5: the first column goes to 9 − 2 = 7, and the second stays 1.

## The gate from a continuous equation

State-space models reach the same place from physics. Let one number $$s$$ leak away at the rate $$\nu$$ while an input $$u$$ flows in:

$$
\frac{ds}{dt} = -\nu\, s(t) + u
$$

Hold $$u$$ fixed for a step of length $$\Delta$$. To solve it, look at $$s - u/\nu$$. Its slope is $$-\nu(s - u/\nu)$$, so it only decays, by the factor $$e^{-\nu\Delta}$$. Bring $$u/\nu$$ back to the other side:

$$
s_{\text{new}} = \alpha\, s_{\text{old}} + \frac{1 - \alpha}{\nu}\, u, \qquad \alpha = e^{-\nu \Delta}
$$

With $$\nu$$ = 0.5, $$\Delta$$ = 0.8, $$s$$ = 2 and $$u$$ = 3: $$\alpha = e^{-0.4}$$ = 0.670, and the result is 1.3406 + 0.6594 × 3 = 3.319. For many numbers at once, $$ds/dt = \mathbf{A}s + \mathbf{B}u$$ becomes $$s_{\text{new}} = e^{\Delta \mathbf{A}} s_{\text{old}} + \mathbf{A}^{-1}(e^{\Delta \mathbf{A}} - I)\,\mathbf{B}u$$, by the same steps, if $$\mathbf{A}$$ has an inverse.

**So a forget gate is a leak, seen after one step.** The step $$\Delta$$ may depend on the word. An important word can then count as a long time, in which much is forgotten. The code of Qwen3-Next computes its gates like this:

$$
\begin{gathered}
\alpha_t = \exp\!\big(-\nu \operatorname{softplus}(e_t)\big), \\[6pt]
\beta_t = \operatorname{sigmoid}(b_t)
\end{gathered}
$$

$$e_t$$ and $$b_t$$ come from the word through learned layers, $$\nu = e^A$$ is a learned positive number for each head, and $$\operatorname{softplus}(x) = \ln(1 + e^x)$$ is always positive. Compare it with $$e^{-\nu\Delta}$$: the softplus is the length of the step. With $$\nu = 1$$, $$e_t = -4$$ gives a gate of 0.98, and $$e_t = 3$$ gives 0.05.

> [!PAPER] Gu, Dao (2023), Mamba · Section 3.5.1 · page 8, Theorem 1
> [![Theorem 1 of the Mamba paper: with one state, A equal to minus 1 and a softplus step, the selective state-space model becomes a classical gate](/img/attention/papers/p6-mamba-gate.png)](/img/attention/papers/p6-mamba-gate.png)
>
> **What it says:** With one state, a leak of 1, an input factor of 1 and a softplus step, the model becomes $$h_t = (1 - g_t)h_{t-1} + g_t x_t$$. Here $$g_t$$ is the sigmoid $$\sigma$$ of a linear layer.
>
> **What it means:**
>
> Put $$\nu = 1$$ into our gate: $$e^{-\ln(1 + e^x)} = 1/(1 + e^x)$$, which is 1 minus a sigmoid. So the old gate of an RNN and the leak of a continuous equation are one formula.

## One equation, and everything that follows from it

Every design of this section gives each word a weighted sum of earlier values:

$$
o_t = \sum_{j \le t} w_{tj}\; v_j
$$

The designs differ in the weight $$w_{tj}$$ that word $$t$$ gives to word $$j$$:

| Change this | And you get |
|---|---|
| $$w_{tj} = e^{q_t \cdot k_j/\sqrt{d}}$$ ÷ total | softmax attention |
| turn $$q$$ and $$k$$ by their places | RoPE |
| times $$e^{-\mu(t-j)}$$, before dividing | ALiBi |
| weight 0 for $$t - j \ge w$$ | sliding window |
| weight 0 outside the best $$k$$ | sparse attention |
| one $$k_j, v_j$$ for several heads | MQA, GQA |
| $$k_j, v_j$$ opened from a note $$c_j$$ | MLA |
| $$w_{tj} = \phi(q_t) \cdot \phi(k_j)$$ ÷ total | linear attention, one matrix $$S$$ |
| $$w_{tj} = \alpha_{j+1} \cdots \alpha_t\,(q_t \cdot k_j)$$ | forget gates, Mamba-2 |
| $$v_j$$ replaced by the gap $$\beta_j(v_j - S_{j-1}k_j)$$ | delta rule |
| the gap after forgetting, $$\beta_j(v_j - \tilde{S}_j k_j)$$, and the gates | Gated DeltaNet, KDA |

The line between the two halves is softmax. Its score $$e^{q \cdot k}$$ does not split into a few features, so the model keeps a list. Replace $$e^{q \cdot k}$$ by a score that splits into a few features, and the past fits into one matrix.

<figure class="fig sketch"><svg viewBox="0 0 600 440" role="img" aria-label="One weighted sum of earlier values. With softmax a model keeps a list: turn, cut, choose, share or open a note. Without softmax it keeps one matrix: add, forget, correct, or both."><path class="sk-f3" d="M142 10L458 10Q470 10 470 22L470 60Q470 72 458 72L142 72Q130 72 130 60L130 22Q130 10 142 10Z"/><path class="sk-l3" d="M140.4 9 C206.6 11.8, 268.5 11.6, 456.8 9 M141.6 9.9 C251.7 12.6, 363.3 12.7, 458 9.4 M458 10 C465.1 8.6, 469.7 13.7, 470.5 23.7 M458.7 10.6 C468.4 9.5, 470.5 13.7, 470.7 24.2 M470 23.9 C470.6 35.6, 471.2 45.7, 469.6 62 M469.3 22.1 C469 32.7, 470.3 41.6, 470.4 60.9 M470 60 C468.6 67.7, 465.1 71.9, 456.7 74.2 M471.3 60.6 C468.9 66.7, 463.5 73, 455.7 69.7 M458.1 71.7 C343.4 74.3, 226.2 73.1, 143.5 72.9 M457.3 72.7 C381.8 71.1, 304.6 71.4, 142.7 71.9 M142 72 C135.6 73.8, 132 67.5, 128.3 58.6 M143.5 70.3 C134.5 74.1, 129 69.1, 132.3 61.2 M129.6 61.7 C132.1 45.7, 131.7 36.7, 130.4 23.3 M129.5 58.9 C129.3 45.2, 129.8 32.1, 130.3 22.6 M130 22 C130.7 15.7, 134.5 8.4, 143.3 8 M130.8 23.6 C131.5 13.3, 134.8 10.8, 143.6 11.7 M142 10 C142 10, 142 10, 142 10 M142 10 C142 10, 142 10, 142 10"/><text class="sk-t sk-b" x="300" y="35" font-size="20" text-anchor="middle">a weighted sum of</text><text class="sk-t sk-b" x="300" y="60.6" font-size="20" text-anchor="middle">earlier values</text><path class="sk-l1 sk-thick" d="M220.9 77.9 C205.5 81.4, 193.8 88, 149.6 105.3 M219.8 75 C194.3 86.3, 167.4 98.2, 150.4 102.9"/><path class="sk-l1" d="M149.9 104.3 C152 101.3, 152.7 100, 158.2 93.5 M150.1 104.1 C153.1 99.7, 156.5 96, 158.2 93.9"/><path class="sk-l1" d="M149.4 103.9 C152.1 105.1, 155.3 105.2, 162.1 106.8 M150.2 103.9 C152.5 104.2, 155.4 104.7, 162.5 106.3"/><path class="sk-l4 sk-thick" d="M381.6 74.5 C394.9 82.3, 410.4 88.1, 449.2 104.3 M381 77 C397.2 82.9, 413.7 89.2, 449.6 104.3"/><path class="sk-l4" d="M450.1 104.6 C446.7 104.3, 444.6 105.3, 437.4 105.6 M449.7 104.1 C446.8 104.8, 443.4 105.1, 437.2 106.1"/><path class="sk-l4" d="M449.7 104.2 C448.4 101.6, 447.2 100.5, 442.8 94.1 M449.8 103.8 C447.8 101.3, 445.4 97.9, 442.3 93.6"/><path class="sk-f1" d="M28 108L274 108Q286 108 286 120L286 158Q286 170 274 170L28 170Q16 170 16 158L16 120Q16 108 28 108Z"/><path class="sk-l1" d="M26.2 107.5 C78.6 106.9, 124.8 110, 273 107.5 M27.9 108.6 C100.8 110.9, 175.3 110.9, 274.8 107.6 M274 108 C282.4 107.5, 287.7 113.5, 284.8 121.2 M273.1 107 C284.3 109.5, 284.5 113.8, 284.8 121.9 M288.1 121.6 C284.5 129.8, 285.8 134.7, 287.4 159.9 M285.6 119.1 C285.6 132.6, 285.9 145.2, 285.6 158.7 M286 158 C285.5 167.5, 282.3 172, 273.5 172.2 M286.3 157.1 C286.3 165.9, 279.5 169.6, 271.9 167.9 M272.4 171 C192.7 170, 110.8 170.8, 29.8 170.3 M273.2 170.8 C203.8 171.9, 134.3 170.8, 28.7 170.6 M28 170 C21 171.5, 17.8 167.2, 14.9 157.4 M28.8 168.8 C18.5 171.6, 16.5 165.7, 18.1 157.8 M17.3 159.2 C18.5 146.7, 17.7 139.6, 14.7 120.4 M16.1 156.9 C16.3 144.7, 15.1 131.6, 15.5 120.1 M16 120 C15.2 113.2, 18.9 107, 28.4 106.1 M15.4 121 C16.5 113.1, 19.1 107.2, 28.6 108.9 M28 108 C28 108, 28 108, 28 108 M28 108 C28 108, 28 108, 28 108"/><text class="sk-t sk-b" x="151" y="133" font-size="20" text-anchor="middle">with softmax</text><text class="sk-t" x="151" y="158.6" font-size="20" text-anchor="middle">keep a list</text><path class="sk-f4" d="M326 108L572 108Q584 108 584 120L584 158Q584 170 572 170L326 170Q314 170 314 158L314 120Q314 108 326 108Z"/><path class="sk-l4" d="M326.8 106.6 C374.5 111.9, 424.1 108.8, 572.1 109.7 M326.2 108 C405.3 106.9, 482.9 106.4, 571.4 107.4 M572 108 C578.7 107, 585.9 112.5, 583.2 118 M570.3 106.7 C578.7 106.1, 585.8 109.8, 583.2 121.1 M582 122.2 C584.9 133.4, 582.4 144.9, 583.8 159.8 M584.6 119.3 C584.7 130.8, 585.3 141.3, 584.5 157.7 M584 158 C585.5 165.9, 579.9 169.7, 571.7 169.7 M584.2 159.4 C581.6 167.5, 579.7 168.6, 572.1 172.2 M572.8 171.7 C484.2 166.9, 397.8 166.9, 327.8 170.7 M572.6 170.7 C493.5 171, 414.9 170.9, 325.9 170.7 M326 170 C319.5 169.5, 315.8 165.6, 316.1 156.9 M328 168.9 C316.9 170.8, 315.4 165.5, 312.4 160.5 M314.3 156 C314.4 150.7, 314.8 139.9, 313.1 120.9 M314.8 157.5 C314.9 148.4, 314.7 138.3, 313.1 120.9 M314 120 C313.6 113.7, 317.9 107.7, 328.1 108 M313.8 120.3 C314.4 112, 320.5 109.8, 325 106.7 M326 108 C326 108, 326 108, 326 108 M326 108 C326 108, 326 108, 326 108"/><text class="sk-t sk-b" x="449" y="133" font-size="20" text-anchor="middle">without softmax</text><text class="sk-t" x="449" y="158.6" font-size="20" text-anchor="middle">keep one matrix</text><text class="sk-t" x="22" y="208" font-size="20" text-anchor="start">turn by place</text><text class="sk-t sk-c1 sk-b" x="284" y="208" font-size="20" text-anchor="end">RoPE</text><text class="sk-t" x="22" y="256" font-size="20" text-anchor="start">cut the distance</text><text class="sk-t sk-c1 sk-b" x="284" y="256" font-size="20" text-anchor="end">window</text><text class="sk-t" x="22" y="304" font-size="20" text-anchor="start">choose the best</text><text class="sk-t sk-c1 sk-b" x="284" y="304" font-size="20" text-anchor="end">sparse</text><text class="sk-t" x="22" y="352" font-size="20" text-anchor="start">share the pair</text><text class="sk-t sk-c1 sk-b" x="284" y="352" font-size="20" text-anchor="end">GQA</text><text class="sk-t" x="22" y="400" font-size="20" text-anchor="start">store a note</text><text class="sk-t sk-c1 sk-b" x="284" y="400" font-size="20" text-anchor="end">MLA</text><text class="sk-t" x="320" y="208" font-size="20" text-anchor="start">add</text><text class="sk-t sk-c4 sk-b" x="584" y="208" font-size="20" text-anchor="end">linear</text><text class="sk-t" x="320" y="256" font-size="20" text-anchor="start">forget</text><text class="sk-t sk-c4 sk-b" x="584" y="256" font-size="20" text-anchor="end">Mamba-2</text><text class="sk-t" x="320" y="304" font-size="20" text-anchor="start">correct</text><text class="sk-t sk-c4 sk-b" x="584" y="304" font-size="20" text-anchor="end">delta rule</text><text class="sk-t" x="320" y="352" font-size="20" text-anchor="start">both</text><text class="sk-t sk-c4 sk-b" x="584" y="352" font-size="20" text-anchor="end">Gated DeltaNet</text><text class="sk-t" x="320" y="400" font-size="20" text-anchor="start">per channel</text><text class="sk-t sk-c4 sk-b" x="584" y="400" font-size="20" text-anchor="end">KDA</text><path class="sk-l0 sk-dash" d="M299.7 187.3 C300.1 234.2, 300.2 279.7, 301.2 424.3 M300.6 185.3 C298.3 267.3, 298.6 349.4, 299.7 423.1"/></svg><figcaption>In short: one weighted sum. Going left keeps the list and saves on it. Going right removes softmax and keeps one matrix.</figcaption></figure>

## Summary

<figure class="fig sketch mm"><svg viewBox="0 0 600 976" role="group" aria-label="Mind map: Linear memory"><path class="sk-f0" d="M264 448L336 448Q352 448 352 464L352 512Q352 528 336 528L264 528Q248 528 248 512L248 464Q248 448 264 448Z"/><path class="sk-l0" d="M264.3 446.1 C280.5 446.1, 294.3 447.2, 337 447.4 M263.6 446.9 C279.2 447.2, 293.2 448.5, 337.1 448.3 M336 448 C347.4 449.3, 350.6 454.3, 352.7 462.3 M335.3 445.8 C346 448, 352 455.3, 353 462 M351.2 464.1 C353.7 476.2, 354 489.4, 354.1 513.8 M352.2 464 C350.9 477.8, 352.2 493.3, 351.4 512.2 M352 512 C352.7 520.5, 344.7 527.7, 336.2 526.4 M351.6 513.7 C354.1 520.5, 345 527.9, 334.7 527.5 M335.2 529.2 C318.4 527, 298.6 528, 266.1 526.4 M336.4 528.8 C318.3 529.4, 298.8 528, 264.5 527.1 M264 528 C252.6 528.6, 249.7 524.5, 249.7 513.2 M266.2 527.1 C253.9 525.7, 248.1 521.3, 247 510.1 M248.7 510.3 C249.8 497.4, 250.6 487.9, 248.6 462.5 M247.3 511.9 C247.9 497.3, 247.4 485.2, 247.6 464 M248 464 C249.3 452.9, 252.9 446.1, 264.4 446.9 M249.6 465.9 C247.8 453.6, 254.1 450.3, 261.7 447.7 M264 448 C264 448, 264 448, 264 448 M264 448 C264 448, 264 448, 264 448"/><text class="sk-t sk-b" x="300" y="482.1" font-size="19.5" text-anchor="middle">Linear</text><text class="sk-t sk-b" x="300" y="507.1" font-size="19.5" text-anchor="middle">memory</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="339.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 468.0C242 468.0 242 41.0 236 41.0"/><path class="sk-l1" d="M248 469.6C242 469.6 242 42.6 236 42.6"/><path class="sk-f1" d="M11 8L223 8Q233 8 233 18L233 64Q233 74 223 74L11 74Q1 74 1 64L1 18Q1 8 11 8Z"/><path class="sk-l1" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.7 34.1, 234.3 46.6, 232.6 66 M232.3 18.1 C231.9 30.8, 233.2 41.9, 233.4 64.9 M233 64 C231.6 70.3, 228.7 73.9, 221.7 76.2 M234.3 64.6 C231.9 69.3, 227.2 75, 220.7 71.7 M223.1 73.6 C146.5 76.1, 66.8 74.6, 12.9 75.1 M222.1 74.9 C172 73.2, 120 73.6, 11.9 73.8 M11 74 C5.9 75.8, 3 70.2, -0.7 62.6 M12.5 72.3 C4.8 76.1, 0 71.8, 3.3 65.2 M0.6 65.7 C3.1 47, 2.7 35.4, 1.4 19.3 M0.5 62.9 C0.3 46.2, 0.8 30.2, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">How does a text fit</text><text class="sk-t sk-b" x="117" y="60.1" font-size="19.5" text-anchor="middle">in one matrix?</text><g class="mm-n"><path class="sk-l1" d="M7.8 79.5 C7.5 128.4, 9.3 180.2, 6.7 334 M6.8 77.2 C5.2 172.1, 4.5 268, 7.3 332.1"/><text class="sk-t" x="20" y="103" font-size="19.5" text-anchor="start">a score that splits:</text><text class="sk-t" x="20" y="128" font-size="19.5" text-anchor="start">f(q) · f(k)</text><text class="sk-t" x="20" y="162" font-size="19.5" text-anchor="start">then Q(K turned × V):</text><text class="sk-t" x="20" y="187" font-size="19.5" text-anchor="start">no grid of all pairs</text><text class="sk-t" x="20" y="221" font-size="19.5" text-anchor="start">each word adds value</text><text class="sk-t" x="20" y="246" font-size="19.5" text-anchor="start">× key to S</text><text class="sk-t" x="20" y="280" font-size="19.5" text-anchor="start">softmax blocks this:</text><text class="sk-t" x="20" y="305" font-size="19.5" text-anchor="start">its score does not</text><text class="sk-t" x="20" y="330" font-size="19.5" text-anchor="start">split</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="373.0" width="234" height="230.0" rx="10"/><path class="sk-lbad sk-thick" d="M248 488.0C242 488.0 242 393.5 236 393.5"/><path class="sk-lbad" d="M248 489.6C242 489.6 242 395.1 236 395.1"/><path class="sk-fbad" d="M11 373L223 373Q233 373 233 383L233 404Q233 414 223 414L11 414Q1 414 1 404L1 383Q1 373 11 373Z"/><path class="sk-lbad" d="M10.7 373.7 C54.5 372, 94.8 373.8, 223.8 372.5 M11.2 373.4 C94.1 372.6, 178 373.5, 223.8 373.8 M223 373 C229.8 375, 233.3 378.4, 234.3 382.7 M222 373.1 C229.9 370.9, 235.1 378.1, 234.6 383.7 M233.6 381.7 C233.8 390, 231.4 399.4, 233.8 406 M232 383.5 C233.5 391.1, 232.9 399.6, 232.9 402.9 M233 404 C231.3 411.5, 227.8 413.8, 221.9 415.6 M234 404.8 C231.6 412.6, 231.5 413.2, 225.1 415.3 M224.3 415.1 C177.5 415.1, 132.9 415.9, 12.9 412.1 M223 414.9 C157.7 413.2, 91.6 413.9, 10.2 414.1 M11 414 C2.6 412, 3 411.3, 1.4 406 M10.4 412.4 C5.7 414.5, 1.8 411.4, 1.1 405.5 M2.9 403.7 C-0.9 397.7, 1.1 394.5, 2.2 380.9 M1.9 404.2 C1.5 395.8, 1.8 387.7, 0.5 383.1 M1 383 C2.5 374.7, 2.5 372.8, 11.4 374.8 M2.7 383.2 C2.2 378.3, 6.8 374.1, 9.4 375.2 M11 373 C11 373, 11 373, 11 373 M11 373 C11 373, 11 373, 11 373"/><text class="sk-t sk-b" x="117" y="400.1" font-size="19.5" text-anchor="middle">What goes wrong?</text><g class="mm-n"><path class="sk-lbad" d="M5.4 417.6 C7.3 454, 9 487.2, 4.9 591.1 M7.6 417.6 C8 453.6, 8.5 490.4, 6.1 589.6"/><text class="sk-t" x="20" y="443" font-size="19.5" text-anchor="start">keys that overlap leak</text><text class="sk-t" x="20" y="468" font-size="19.5" text-anchor="start">into each other</text><text class="sk-t" x="20" y="502" font-size="19.5" text-anchor="start">A = 10 and B = 5:</text><text class="sk-t" x="20" y="527" font-size="19.5" text-anchor="start">asking A gives 13</text><text class="sk-t" x="20" y="561" font-size="19.5" text-anchor="start">random keys: error</text><text class="sk-t" x="20" y="586" font-size="19.5" text-anchor="start">√((n − 1) ÷ d)</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="629.0" width="234" height="339.0" rx="10"/><path class="sk-l3 sk-thick" d="M248 508.0C242 508.0 242 662.0 236 662.0"/><path class="sk-l3" d="M248 509.6C242 509.6 242 663.6 236 663.6"/><path class="sk-f3" d="M11 629L223 629Q233 629 233 639L233 685Q233 695 223 695L11 695Q1 695 1 685L1 639Q1 629 11 629Z"/><path class="sk-l3" d="M12.4 627.6 C53.9 629.2, 97.6 629.4, 222.3 629.3 M11.8 629.9 C61.6 628.1, 111.5 627.8, 222.6 629.3 M223 629 C230.8 630, 233.8 632.4, 235 641 M224.7 628.7 C227.7 630.3, 231.6 631.1, 235.5 638.1 M234.2 638.8 C233.2 650.5, 232.2 661.5, 234.9 686.9 M234 639.8 C233.4 651.9, 233.3 665.1, 232.3 684.2 M233 685 C230.9 693.7, 231.3 694.8, 222.2 695.9 M233.7 686 C231.3 691.8, 230.8 697.4, 224.4 695 M221.6 693.8 C166.1 698.9, 114.2 698.2, 12.9 694 M223.8 695.8 C141.5 696, 61.4 695.2, 10.4 695.3 M11 695 C3.7 693.5, 2.9 693.4, -1 685.9 M12.7 693.6 C6.6 693.9, -1.3 692, -1.2 686.8 M0.9 687 C0.1 667.4, 0 650.7, 3 637.9 M1.2 684.2 C0.6 676, 0.7 665.5, 1.8 638.7 M1 639 C-1 631.8, 4.6 630.2, 10.5 630.2 M-0.9 637.8 C1.9 632, 3.4 630.3, 11.3 626.7 M11 629 C11 629, 11 629, 11 629 M11 629 C11 629, 11 629, 11 629"/><text class="sk-t sk-b" x="117" y="656.1" font-size="19.5" text-anchor="middle">How does the delta</text><text class="sk-t sk-b" x="117" y="681.1" font-size="19.5" text-anchor="middle">rule fix it?</text><g class="mm-n"><path class="sk-l3" d="M7.3 700.4 C2.8 750, 3.7 802.1, 7.4 952.9 M6.3 699.2 C8 765, 7.7 829.6, 7 954"/><text class="sk-t" x="20" y="724" font-size="19.5" text-anchor="start">ask first, then write</text><text class="sk-t" x="20" y="749" font-size="19.5" text-anchor="start">only the gap</text><text class="sk-t" x="20" y="783" font-size="19.5" text-anchor="start">gap = value − what S</text><text class="sk-t" x="20" y="808" font-size="19.5" text-anchor="start">says for the key</text><text class="sk-t" x="20" y="842" font-size="19.5" text-anchor="start">one step of gradient</text><text class="sk-t" x="20" y="867" font-size="19.5" text-anchor="start">descent</text><text class="sk-t" x="20" y="901" font-size="19.5" text-anchor="start">full strength, key of</text><text class="sk-t" x="20" y="926" font-size="19.5" text-anchor="start">length 1: newest fact</text><text class="sk-t" x="20" y="951" font-size="19.5" text-anchor="start">is exact</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="8.0" width="234" height="280.0" rx="10"/><path class="sk-l0 sk-thick" d="M352 468.0C358 468.0 358 41.0 364 41.0"/><path class="sk-l0" d="M352 469.6C358 469.6 358 42.6 364 42.6"/><path class="sk-f0" d="M377 8L589 8Q599 8 599 18L599 64Q599 74 589 74L377 74Q367 74 367 64L367 18Q367 8 377 8Z"/><path class="sk-l0" d="M376.2 8.5 C419.3 5.6, 462.5 7.9, 590.6 9.1 M376.6 7.5 C435.6 9.5, 493.8 8.2, 589.4 7.8 M589 8 C597.8 8, 600.4 9.4, 597.4 18 M589 7.2 C596.6 7.7, 599.2 12.1, 597.3 15.6 M600.8 19 C599.5 29.6, 600 42.3, 597.7 65.9 M599.8 17 C598.5 35.6, 598.7 53.2, 600 63.4 M599 64 C600.9 69.4, 596.4 73.8, 588.4 74.3 M599.5 65.2 C596.9 68.9, 596.1 74.5, 589.7 72.6 M588.7 74.3 C524.6 72, 457.6 73.6, 378.9 73.8 M588.7 74.8 C535.6 75, 483.8 74.5, 376.7 74.5 M377 74 C370.8 73, 368.8 69.1, 367 63.9 M376.6 72.7 C368.4 76.4, 366.5 70.5, 367.7 66.2 M364.9 64 C366.1 50.6, 368.5 36, 365.3 17.9 M366.4 64.5 C366.6 52.6, 366.6 42.4, 366.9 17.2 M367 18 C365.8 12, 368.2 6.2, 375.6 8.6 M366 19.7 C367.7 13.7, 371.1 9.6, 379.2 6.2 M377 8 C377 8, 377 8, 377 8 M377 8 C377 8, 377 8, 377 8"/><text class="sk-t sk-b" x="483" y="35.1" font-size="19.5" text-anchor="middle">What happens to old</text><text class="sk-t sk-b" x="483" y="60.1" font-size="19.5" text-anchor="middle">facts?</text><g class="mm-n"><path class="sk-l0" d="M370.8 77.4 C373.1 115.3, 369.4 158.4, 371.8 273.4 M372.9 78.8 C371.6 137, 372.7 195.6, 374 273.5"/><text class="sk-t" x="386" y="103" font-size="19.5" text-anchor="start">only the part of S</text><text class="sk-t" x="386" y="128" font-size="19.5" text-anchor="start">along the new key</text><text class="sk-t" x="386" y="153" font-size="19.5" text-anchor="start">changes</text><text class="sk-t" x="386" y="187" font-size="19.5" text-anchor="start">B is exact at 5, A</text><text class="sk-t" x="386" y="212" font-size="19.5" text-anchor="start">moves from 10 to 9.4</text><text class="sk-t" x="386" y="246" font-size="19.5" text-anchor="start">keys at right angles:</text><text class="sk-t" x="386" y="271" font-size="19.5" text-anchor="start">nothing is disturbed</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="318.5" width="234" height="339.0" rx="10"/><path class="sk-l2 sk-thick" d="M352 488.0C358 488.0 358 351.5 364 351.5"/><path class="sk-l2" d="M352 489.6C358 489.6 358 353.1 364 353.1"/><path class="sk-f2" d="M377 318.5L589 318.5Q599 318.5 599 328.5L599 374.5Q599 384.5 589 384.5L377 384.5Q367 384.5 367 374.5L367 328.5Q367 318.5 377 318.5Z"/><path class="sk-l2" d="M377.8 317 C418.6 322.3, 461.4 319, 589.1 320.3 M377.3 318.5 C445.5 317.5, 512.1 317, 588.3 317.8 M589 318.5 C594.4 317.5, 600.9 322.4, 598.2 326.5 M587.3 317.2 C594.4 316.6, 600.8 319.6, 598.2 329.6 M597 330.7 C599.9 344.7, 597.4 359, 598.8 376.3 M599.6 327.8 C599.8 341.6, 600.3 354.5, 599.5 374.2 M599 374.5 C600.5 381.1, 595.5 384.2, 588.7 384.2 M599.2 375.9 C596.6 382.7, 595.4 383.1, 589.1 386.7 M589.8 386.3 C513.2 381.4, 438.9 381.5, 378.9 385.2 M589.6 385.3 C521.4 385.4, 453.6 385.3, 376.9 385.2 M377 384.5 C371.8 384, 368.8 380.7, 369.1 373.4 M379 383.4 C369.2 385.3, 368.4 380.6, 365.4 377 M367.3 372.5 C367.4 365.4, 367.8 352.8, 366.1 329.4 M367.8 374 C367.9 362.9, 367.7 350.8, 366.1 329.4 M367 328.5 C366.6 323.6, 370.2 318.2, 379.1 318.5 M366.8 328.8 C367.4 321.8, 372.8 320.3, 376 317.2 M377 318.5 C377 318.5, 377 318.5, 377 318.5 M377 318.5 C377 318.5, 377 318.5, 377 318.5"/><text class="sk-t sk-b" x="483" y="345.6" font-size="19.5" text-anchor="middle">What does a forget</text><text class="sk-t sk-b" x="483" y="370.6" font-size="19.5" text-anchor="middle">gate do?</text><g class="mm-n"><path class="sk-l2" d="M372.7 389.8 C373 440.1, 373.2 489, 374.2 643.7 M373.6 387.8 C371.3 475.6, 371.6 563.5, 372.7 642.7"/><text class="sk-t" x="386" y="413.5" font-size="19.5" text-anchor="start">multiply S by a gate</text><text class="sk-t" x="386" y="438.5" font-size="19.5" text-anchor="start">from 0 to 1 before</text><text class="sk-t" x="386" y="463.5" font-size="19.5" text-anchor="start">each write</text><text class="sk-t" x="386" y="497.5" font-size="19.5" text-anchor="start">half-life at a gate of</text><text class="sk-t" x="386" y="522.5" font-size="19.5" text-anchor="start">0.99: 69 words</text><text class="sk-t" x="386" y="556.5" font-size="19.5" text-anchor="start">a continuous leak,</text><text class="sk-t" x="386" y="581.5" font-size="19.5" text-anchor="start">seen after one step</text><text class="sk-t" x="386" y="615.5" font-size="19.5" text-anchor="start">Gated DeltaNet: fade,</text><text class="sk-t" x="386" y="640.5" font-size="19.5" text-anchor="start">then correct</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="688.0" width="234" height="280.0" rx="10"/><path class="sk-l4 sk-thick" d="M352 508.0C358 508.0 358 721.0 364 721.0"/><path class="sk-l4" d="M352 509.6C358 509.6 358 722.6 364 722.6"/><path class="sk-f4" d="M377 688L589 688Q599 688 599 698L599 744Q599 754 589 754L377 754Q367 754 367 744L367 698Q367 688 377 688Z"/><path class="sk-l4" d="M375.6 688.4 C418 689.1, 460.4 688, 587.6 686.7 M377.9 688.5 C453.4 689.5, 530.4 689.8, 589.1 688.8 M589 688 C595.4 685.9, 597.1 689.9, 598.9 698.3 M590 686.3 C597.2 689.6, 597.4 691.2, 599.1 697.5 M597.6 696.9 C600.3 709.5, 599.2 716.2, 600 745.8 M599.4 697.7 C598.8 715.7, 599.7 735.3, 599 743.9 M599 744 C600.1 751.7, 594.6 753.7, 588.9 753 M598.9 745.6 C601.4 750.4, 594.7 755.8, 588.4 754.9 M587.1 753.5 C548 753.7, 504.9 752.3, 378.9 755.6 M588.5 754.8 C507.1 754.8, 425.2 755.1, 377.2 755 M377 754 C368.5 754, 368.7 751.3, 366.7 741.9 M376.9 753 C370.1 753.3, 365.2 749.7, 368.2 741.8 M365.3 744.3 C367.5 730, 365.9 710.3, 366.8 699.9 M367 744.8 C366.9 732.2, 366.5 718.2, 367.4 698.5 M367 698 C367.5 689.8, 372.3 689.1, 378.3 687.4 M367.7 696.9 C367.1 688.9, 369.4 690, 377.9 687.2 M377 688 C377 688, 377 688, 377 688 M377 688 C377 688, 377 688, 377 688"/><text class="sk-t sk-b" x="483" y="715.1" font-size="19.5" text-anchor="middle">What joins all</text><text class="sk-t sk-b" x="483" y="740.1" font-size="19.5" text-anchor="middle">designs?</text><g class="mm-n"><path class="sk-l4" d="M374.6 757.3 C373.4 796, 373.1 835.2, 372.7 955.2 M372.3 757.7 C376.3 832.9, 375.9 908, 373.6 954.6"/><text class="sk-t" x="386" y="783" font-size="19.5" text-anchor="start">a weighted sum of</text><text class="sk-t" x="386" y="808" font-size="19.5" text-anchor="start">earlier values</text><text class="sk-t" x="386" y="842" font-size="19.5" text-anchor="start">with softmax: keep</text><text class="sk-t" x="386" y="867" font-size="19.5" text-anchor="start">the list</text><text class="sk-t" x="386" y="901" font-size="19.5" text-anchor="start">with a score that</text><text class="sk-t" x="386" y="926" font-size="19.5" text-anchor="start">splits: keep one</text><text class="sk-t" x="386" y="951" font-size="19.5" text-anchor="start">matrix</text></g></g></svg><figcaption>Without softmax a whole text fits into one small matrix, and correcting and forgetting keep its facts apart.</figcaption></figure>

- A score $$\phi(q) \cdot \phi(k)$$ lets the brackets move. The past becomes one matrix of fixed size (and a vector $$\zeta$$, if you divide).
- Random keys leak with a relative error of $$\sqrt{(n-1)/d}$$.
- The delta rule is one step of gradient descent on $$\frac{1}{2}\lVert v - Sk \rVert^2$$. With keys of length 1 and a full write, it recalls the newest fact exactly, and all facts if the keys stand at right angles.
- $$I - \beta k k^\top$$ shrinks the part along $$k$$ and leaves the rest.
- A gate $$\alpha$$ has the half-life $$\ln 2/(-\ln\alpha)$$, and it is a continuous leak seen after one step.

<details>
<summary>Run the checks yourself</summary>

[`code/attention/part6_check.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part6_check.py) tests the equations and the worked numbers of the six maths pages. It needs numpy and torch, and it reads the saved results in `code/attention/results`.

```bash
python part6_check.py     # one line for each check, and a total at the end
```

</details>

**Next:** [every equation of this section on one page](attention-every-equation.md), to look things up.

## References

1. A. Katharopoulos et al. [*Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*](https://arxiv.org/abs/2006.16236). ICML 2020.
2. K. Choromanski et al. [*Rethinking Attention with Performers*](https://arxiv.org/abs/2009.14794). ICLR 2021.
3. I. Schlag, K. Irie, J. Schmidhuber. [*Linear Transformers Are Secretly Fast Weight Programmers*](https://arxiv.org/abs/2102.11174). ICML 2021.
4. S. Yang, J. Kautz, A. Hatamizadeh. [*Gated Delta Networks: Improving Mamba2 with Delta Rule*](https://arxiv.org/abs/2412.06464). ICLR 2025.
5. Kimi Team. [*Kimi Linear: An Expressive, Efficient Attention Architecture*](https://arxiv.org/abs/2510.26692). 2025.
6. A. Gu, T. Dao. [*Mamba: Linear-Time Sequence Modeling with Selective State Spaces*](https://arxiv.org/abs/2312.00752). 2023.
7. T. Dao, A. Gu. [*Transformers are SSMs*](https://arxiv.org/abs/2405.21060). ICML 2024.
8. Qwen3-Next code: Hugging Face `transformers`, `models/qwen3_next/modeling_qwen3_next.py`.
