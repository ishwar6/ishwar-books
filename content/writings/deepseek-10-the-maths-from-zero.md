---
title: "The Maths of DeepSeek, From Zero"
description: "The first tools behind every DeepSeek equation, built from school arithmetic: the weighted sum, the dot product, the matrix, softmax and the sigmoid."
date: 2027-01-01
tags: [deepseek, maths, attention, mixture-of-experts, grpo, reinforcement-learning, llm]
series: "DeepSeek, From the Ground Up"
series_part: 34
motif: grid
accent: "#e0a84f"
---

DeepSeek-R1-Zero went from 15.6% to 77.9% on AIME 2024, a hard maths competition for school students. One kind of training rule did that, called GRPO. [The page on R1](deepseek-4-r1-and-reasoning-by-rl.md) tells the story. Here is GRPO as the DeepSeekMath paper first wrote it:

$$
\mathcal{J}(\theta) = \frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big\{\min\big[\rho_{i,t}\hat{A}_{i,t},\ \operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\,\hat{A}_{i,t}\big]-\beta\,\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big]\Big\}
$$

It looks heavy. But every step in it is a small one: add, subtract, multiply, divide, or pick the smaller or larger of two numbers. Only three tools go beyond that: the square root, the exponential and the logarithm. The six maths pages build them from school arithmetic. At rung 14 you compute this whole line with a pencil for a group of four answers. The result is 0.123.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.1, equation 3 · page 13
> [![DeepSeekMath page 13: GRPO samples a group of outputs from the old policy and optimizes the policy model by maximizing the following objective, followed by equation 3 with the min, the clip and the KL term](/img/deepseek/papers/p10-grpo-eq.png)](/img/deepseek/papers/p10-grpo-eq.png)
>
> **What it says:** GRPO samples a group of outputs and optimizes the policy model "by maximizing the following objective".
>
> **What it means:**
>
> This is the same line as above, in the paper's own print. Its first row, with the letter E, only says "on average over questions and over groups of answers". The fraction inside the min is a ratio of two probabilities. The letter A with a hat is a score for one answer, compared with the other answers of its group. The last term is a distance between two models.
>
> Each of the three needs a few smaller ideas first. A probability needs softmax. A distance between models needs the logarithm. The reason why this line trains a model at all needs the slope. So the ladder starts far below this line and climbs to it.

> [!TIP] The whole idea in one minute
> A language model does one thing many times: it multiplies numbers in pairs and adds the products. That is the **dot product**. Stack dot products and you get a **matrix**.
>
> **Softmax** turns a list of scores into shares that add up to 1. Minus the **logarithm** of the share of the right token is the **loss**, and the **slope** of the loss says how to change the weights.
>
> DeepSeek's own equations use these pieces again. **Attention** is dot products, a softmax and a weighted sum. **MLA** writes one big matrix as two small ones. The **router** keeps the 8 best of 256 scores.
>
> **FP8** rounds numbers to a coarse grid. **Sparse attention** keeps the best 2,048 scores. **GRPO** compares each answer with the mean of its group.

The pages before this one, up to [the late-2026 releases](deepseek-late-2026-releases.md), tell what DeepSeek built. These last six pages hold the maths under it.

The ladder has 15 rungs on six pages. This page holds rungs 1 to 3. Read the six pages in order once. After that, come in from any page of the series, because every rung has its own heading. Each rung also says where its idea came from and why DeepSeek needs it.

<figure class="fig sketch"><svg viewBox="0 0 600 440" role="img" aria-label="A stair of six steps. One: scores and shares, rungs 1 to 3. Two: one training step, rungs 4 and 5. Three: the model, rungs 6 to 8. Four: saving work, rungs 9 to 11. Five: learning from a reward, rungs 12 and 13. Six: the GRPO objective, rungs 14 and 15. You are on step one."><path class="sk-f2" d="M23 372L263 372Q272 372 272 381L272 419Q272 428 263 428L23 428Q14 428 14 419L14 381Q14 372 23 372Z"/><path class="sk-l2 sk-hatch" d="M16.9 375.1 C16.9 375.1, 16.9 375.1, 16.9 375.1 M16.9 375.1 C16.9 375.1, 16.9 375.1, 16.9 375.1 M15.6 390.1 C22.1 385, 24.8 382.2, 30.2 375 M16.5 388.7 C20.6 385.4, 23.8 382.3, 28 375.3 M17.5 404.4 C27.1 394, 36.2 381.3, 41.7 375.6 M15.9 403.4 C22.4 394.7, 30.1 386.7, 41.1 374.7 M15.1 415.6 C28.1 404.6, 41.2 390.8, 51.6 373 M16.1 416.8 C27.4 403.6, 38.7 392.8, 53.1 374.3 M21.5 423.9 C30.8 412.6, 38.3 401.5, 63.7 377.1 M22.1 424.2 C37.4 408.3, 53.5 389.6, 64.1 376.2 M33.9 423.5 C44 412.1, 56.6 399.5, 74.4 374.6 M33.6 424.9 C47.7 407.5, 62.3 391.4, 76.7 375.9 M45.5 424.5 C56.8 408.4, 69.7 391.9, 87.9 373.7 M45.2 425.5 C55.8 413.2, 65 401.6, 87.8 374.3 M57.1 425.8 C63.6 414.3, 76.6 403.4, 99.2 377 M55.9 424.6 C67.9 412.3, 77.4 399.6, 101 375.8 M69.9 424.7 C77.7 412.7, 88.5 401.1, 112.8 373.8 M68.3 424.7 C84.8 407.3, 99 389.2, 113.6 374.4 M78.8 425.2 C95.8 412.3, 105.2 395, 123 373 M81.4 424.3 C91.4 413.3, 100.6 402.1, 125.5 374.9 M90.8 424.5 C106.3 408.6, 122.2 391.2, 136.7 373.6 M93.3 425.1 C107.4 408.7, 121.1 392.6, 135.4 376.3 M103.3 422.9 C121.5 405.9, 138.5 387.1, 148.1 377 M104.1 424.5 C120.4 405, 139 386.7, 147.9 375.3 M116.3 425.8 C126.6 413.9, 138.8 403.9, 162 374.4 M116 425.6 C131.8 406.6, 148.7 389.5, 159.8 375 M128 427.5 C143 409, 159.8 391.5, 173.1 376.6 M129.1 425.5 C136.9 414.3, 147.9 404, 171.6 375.3 M140.3 423.5 C158.6 406, 174.6 384.9, 184.1 375.9 M140.3 425 C153.5 411.2, 164.6 397.3, 183.6 375.6 M151.9 424.1 C163.8 413.7, 175.3 399, 194.8 375.3 M153.3 424.3 C166.4 409.1, 181.1 393.2, 195.6 375.4 M163.5 423.2 C176.7 411.1, 192.1 394.2, 209.6 376.9 M163.9 424 C176.1 412.3, 187.5 397.8, 207.9 376.2 M174.2 425.2 C193.2 405.4, 206.7 389.8, 220 375.5 M175.9 424.2 C187.3 413.4, 196.7 401.5, 220.6 376 M188.1 425.9 C201.5 407.3, 216.9 390.3, 233.4 374.1 M188.1 425.8 C200.8 409.8, 213 396.2, 232.3 376 M198.1 426.3 C210.4 414.2, 224.6 397.7, 245.6 372.9 M199.1 425.2 C211.8 411.5, 223.1 398.7, 243.9 374.2 M212.5 423.3 C229.2 407.1, 243.4 388.4, 254.7 374.4 M212.5 426.2 C226.4 407.7, 242.6 391.4, 256.2 374.2 M222 423.6 C234.3 415.3, 242.8 401.9, 267.4 373.5 M222.8 424.9 C234.7 413.5, 244.8 401.8, 266.2 374.6 M235.8 424.7 C242.2 416.7, 251.9 404.1, 267.2 387.7 M235.9 425.9 C247.1 409.6, 260.3 397.8, 268.3 386.5 M246.6 425.4 C252.9 422.3, 255 416.6, 270.9 401.6 M247.8 424.1 C254.4 417.4, 261.9 408.8, 269 399.1 M259.6 424.4 C263.1 423.6, 265 419.7, 269.9 413.4 M259.2 425.9 C262.6 421.6, 265.4 417.2, 269.4 413.1"/><path class="sk-l2" d="M23.8 373.6 C70.5 369.7, 120.4 370.5, 262.7 373 M22.8 371.2 C112.5 370.4, 200.7 371.7, 263.3 371.1 M263 372 C270.8 370.1, 272 373.7, 272.9 379.5 M262.8 372.4 C267.8 373.2, 270.8 375.7, 273.1 382.4 M272.3 379.1 C270.6 390.6, 271.9 399.7, 270 421 M272.3 381.3 C272.1 389.8, 271.4 396.8, 271 418.9 M272 419 C272.7 423, 267.6 430.1, 261.8 427.7 M273.1 417.5 C273.3 425.3, 268.7 428.1, 262.9 430 M261.8 428.3 C169.9 427.1, 75.8 428.6, 24.8 429.5 M263.5 428.8 C197.1 428.1, 129.4 427.7, 23 427.9 M23 428 C19.1 427.9, 16 422.9, 15.5 417.1 M21.3 426.4 C17.9 429.3, 13.9 425.9, 12.6 417.8 M12.6 417.5 C14 408.7, 14.8 396.1, 14.8 382.8 M14.2 418.5 C13.9 408, 13.2 397.9, 13.9 380.2 M14 381 C15.1 372.8, 18.6 371.1, 21.6 371.9 M15.2 381.9 C15.4 373.1, 16.1 370.4, 23 371.5 M23 372 C23 372, 23 372, 23 372 M23 372 C23 372, 23 372, 23 372"/><text class="sk-t sk-b" x="143" y="406.8" font-size="20" text-anchor="middle">scores and shares</text><text class="sk-t sk-c2 sk-b" x="284" y="407" font-size="20" text-anchor="start">rungs 1 to 3: start here</text><path class="sk-f0" d="M61 304L301 304Q310 304 310 313L310 351Q310 360 301 360L61 360Q52 360 52 351L52 313Q52 304 61 304Z"/><path class="sk-l0" d="M60.7 304.6 C110 303.1, 156.1 304.9, 301.8 303.6 M61.1 304.3 C155.1 303.7, 250 304.5, 301.7 304.7 M301 304 C307.1 306, 310.3 309.1, 311.3 312.7 M300 304.1 C307.2 301.9, 312.1 308.7, 311.6 313.7 M310.6 311.7 C310.9 326.2, 308.6 341.9, 310.8 353 M309 313.5 C310.3 327.5, 309.7 342.3, 309.9 349.9 M310 351 C308.3 357.8, 305.2 359.8, 299.9 361.6 M311 351.8 C308.6 358.9, 308.9 359.2, 303.1 361.3 M302.2 361 C249.6 361.3, 199 362.1, 62.8 358.2 M301 360.8 C227 359.2, 152.1 359.9, 60.2 360 M61 360 C53.3 358, 54 357.6, 52.4 353 M60.4 358.4 C56.4 360.5, 52.8 357.7, 52.1 352.5 M53.9 350.7 C49.9 340.3, 51.9 332.8, 53.2 310.9 M52.9 351.2 C52.5 336.1, 52.8 321.4, 51.5 313.1 M52 313 C53.5 305.4, 53.2 303.8, 61.4 305.8 M53.7 313.2 C53.2 309, 57.5 305.1, 59.4 306.2 M61 304 C61 304, 61 304, 61 304 M61 304 C61 304, 61 304, 61 304"/><text class="sk-t sk-b" x="181" y="338.8" font-size="20" text-anchor="middle">one training step</text><text class="sk-t sk-cq" x="322" y="339" font-size="20" text-anchor="start">rungs 4, 5</text><path class="sk-f0" d="M99 236L339 236Q348 236 348 245L348 283Q348 292 339 292L99 292Q90 292 90 283L90 245Q90 236 99 236Z"/><path class="sk-l0" d="M97.7 235.7 C145.9 240.1, 195.4 239.2, 337.2 237.8 M99.5 235.7 C149.7 237, 201.4 237.3, 338.3 236.5 M339 236 C343.4 237.5, 348.6 240.1, 349.7 245.8 M337.1 235.9 C346.7 235.6, 348.4 236.7, 350 244.9 M348.9 244.2 C345.9 254.3, 348.7 268.9, 347.1 285 M348 245.6 C347.2 257.6, 349 270.5, 348.7 283.2 M348 283 C348.3 288.2, 347.1 294, 338 291 M348.9 281.7 C348.9 287.5, 344 290.2, 338.2 292.7 M338.9 293.8 C281.3 290.2, 226.3 290.2, 100.8 290.6 M338.5 292.8 C256.9 292.1, 173.1 292, 99.2 292.2 M99 292 C91.8 292.4, 91.9 288, 89.2 284.5 M99.6 290.5 C94.8 291.7, 91.8 289.5, 91.5 282.2 M90.9 283.8 C91.1 276.4, 89.9 265.2, 91.6 243.4 M89.4 283.8 C91.1 271.9, 90.2 260.1, 89 246 M90 245 C92 238, 92.2 236.5, 101.2 235.3 M92.1 244.5 C91.1 239.8, 93.8 234.7, 100.9 235.9 M99 236 C99 236, 99 236, 99 236 M99 236 C99 236, 99 236, 99 236"/><text class="sk-t sk-b" x="219" y="270.8" font-size="20" text-anchor="middle">the model</text><text class="sk-t sk-cq" x="360" y="271" font-size="20" text-anchor="start">rungs 6 to 8</text><path class="sk-f0" d="M137 168L377 168Q386 168 386 177L386 215Q386 224 377 224L137 224Q128 224 128 215L128 177Q128 168 137 168Z"/><path class="sk-l0" d="M138.3 166.7 C185.5 168.1, 234.7 168.3, 376.3 168.3 M137.8 168.8 C194.1 166.9, 250.6 166.7, 376.6 168.3 M377 168 C384.1 169, 386.8 171.1, 388 179 M378.7 167.7 C381 169.3, 384.6 169.7, 388.5 176.1 M387.2 176.8 C386.3 186.7, 385.3 195.9, 387.9 216.9 M387 177.8 C386.4 187.7, 386.2 198.6, 385.3 214.2 M386 215 C383.9 223, 384.7 223.8, 376.2 224.9 M386.7 216 C384.3 221.1, 384.1 226.4, 378.4 224 M375.6 222.8 C312.9 228, 253.6 227.3, 138.8 223 M377.8 224.8 C284.9 225, 194.1 224.2, 136.4 224.3 M137 224 C130.4 222.5, 129.9 222.7, 126 215.9 M138.7 222.6 C133.2 222.9, 125.7 221.3, 125.8 216.8 M127.9 217 C127 200.4, 127 186.7, 130 175.9 M128.2 214.2 C127.5 207.7, 127.6 198.8, 128.8 176.7 M128 177 C126 170.5, 131.2 169.2, 136.5 169.2 M126.1 175.8 C128.9 170.6, 130.1 169.3, 137.3 165.7 M137 168 C137 168, 137 168, 137 168 M137 168 C137 168, 137 168, 137 168"/><text class="sk-t sk-b" x="257" y="202.8" font-size="20" text-anchor="middle">saving work</text><text class="sk-t sk-cq" x="398" y="203" font-size="20" text-anchor="start">rungs 9 to 11</text><path class="sk-f0" d="M175 100L415 100Q424 100 424 109L424 147Q424 156 415 156L175 156Q166 156 166 147L166 109Q166 100 175 100Z"/><path class="sk-l0" d="M175.3 101.4 C221.3 101.5, 270.4 102.6, 415.4 98.8 M174.3 100.2 C236.7 100.2, 298 99.5, 415 100 M415 100 C420.4 100.5, 425.1 102.1, 422 107.8 M415.8 99.4 C420.5 98, 426 102.8, 421.9 107.3 M425.5 109.4 C422.2 122.3, 422 138.1, 424.3 148.9 M423.8 110 C424.5 117.8, 424.5 126.7, 424.2 147.4 M424 147 C423.9 153.4, 422.2 158, 414.3 154.4 M424.6 145.9 C424.6 154.7, 419.3 157.4, 413.5 155.3 M416 155.6 C348.3 156.9, 280.9 155.5, 176.8 155.4 M415.3 156.8 C362.8 156.1, 311 156.4, 175.5 156.4 M175 156 C168.9 156.9, 167.9 153.1, 167.2 147.4 M173.5 154.6 C166.6 154.1, 164.6 153.1, 165.2 146.5 M164.9 145.8 C167.3 132, 164.1 119.1, 163.9 108.4 M166.9 146.9 C165.1 135.9, 166.2 122.4, 166.4 109.5 M166 109 C164.4 103.1, 170.3 101.9, 176.3 98.7 M164.6 107 C166.8 101.4, 171.5 98.9, 173.7 100.4 M175 100 C175 100, 175 100, 175 100 M175 100 C175 100, 175 100, 175 100"/><text class="sk-t sk-b" x="295" y="134.8" font-size="20" text-anchor="middle">learning from a reward</text><text class="sk-t sk-cq" x="436" y="135" font-size="20" text-anchor="start">rungs 12, 13</text><path class="sk-f3" d="M213 32L453 32Q462 32 462 41L462 79Q462 88 453 88L213 88Q204 88 204 79L204 41Q204 32 213 32Z"/><path class="sk-l3 sk-hatch" d="M206.7 35.3 C206.7 35.3, 206.7 35.3, 206.7 35.3 M206.7 35.3 C206.7 35.3, 206.7 35.3, 206.7 35.3 M207.5 50.5 C209.3 44.5, 211.8 41.8, 220 36.4 M206.3 48.7 C209.4 45.4, 211.9 41.5, 219.1 34.6 M206.2 63.9 C217.2 51.9, 223.6 46.6, 231.5 36.4 M206.7 61.2 C212.9 54.6, 219.9 47.1, 229.7 34.2 M206.4 74.6 C217.7 62, 231.3 48.9, 242.1 35.6 M207.7 76.3 C218.5 63.7, 228.9 51, 243.2 34.5 M210.4 86.1 C227 67.9, 241.8 49.3, 254.8 35.5 M209.9 84.5 C224.4 72.3, 235.5 57, 254.7 33.8 M224.3 83.1 C238.4 69.6, 251.4 52.6, 265.7 32.8 M222.2 85.4 C237.7 67.6, 253.4 48.4, 267.3 35.3 M235 86.2 C243.7 72.7, 256.6 59.8, 277.8 35.2 M235.3 84.4 C246.9 71.4, 257.6 58.2, 278.2 35.1 M247.4 83.6 C258.6 73.6, 267 64.7, 289.1 36.5 M248 84.8 C257.5 75.1, 266.6 64.1, 291.2 36.2 M257.7 84.8 C272.8 70.7, 285.6 59.1, 303.4 36.9 M260.1 84.7 C273.2 68, 287.2 52.9, 301.7 35.9 M272.1 83.5 C287.7 66.3, 301.5 48, 313.3 35.6 M269.6 85.5 C287.7 66.2, 305.3 47.1, 314.1 35.6 M280.8 85.5 C295 71.9, 309.1 54.4, 327.8 33.5 M283.3 85.7 C298.2 67.7, 311.5 52.6, 327.5 35.1 M295.7 85.1 C304.1 71.3, 317.6 58.3, 339.2 34.4 M295 85.8 C309.7 67.7, 324.9 49.4, 338.5 35.3 M307 83.7 C316.4 74.3, 326.6 64.7, 349 35.2 M307 85.4 C323 67.2, 339 48.2, 350.7 35.5 M319.5 84.3 C327.4 75.9, 339.1 63.9, 362.5 35.1 M318.6 83.8 C333.6 68.1, 346.1 53.8, 362.6 35.5 M328.3 83.4 C347.6 63.9, 363.6 45.4, 375.2 34.6 M330.6 84.7 C342.7 71, 357.2 57, 373 34.6 M340.1 83.4 C355.1 74.8, 363.5 60, 383.9 36.6 M341.9 85 C360.3 65.6, 376.4 46.4, 385.8 34.6 M355.3 84.3 C370.4 69.8, 383.8 51.5, 396.9 35.2 M355 85.5 C366.9 70.3, 380.3 55.3, 398.4 33.6 M366.5 86.9 C377.9 70.8, 386.4 58, 409.4 34.2 M365.7 86 C376.9 73.5, 385.7 60.4, 409.8 34.7 M379.7 85.1 C392.6 68.9, 402.7 56.1, 421.5 33.6 M378.9 85.2 C388.7 74.5, 399 62.5, 422.3 34.9 M392.2 85.8 C397.5 76.6, 407.4 64.9, 432.1 33.2 M391.3 84.1 C401.7 71.6, 411.8 59.4, 432.7 35.7 M400.5 87.5 C414.8 73.1, 423 59.6, 447.4 33 M402.4 85.6 C412 73.4, 422.3 60, 445.8 33.9 M412.2 84.3 C427.5 70.8, 438.6 55.1, 456.9 33.2 M413 85.4 C426.5 69.6, 442.5 53.6, 457.2 34.9 M423.7 83.4 C433.7 73.2, 442.9 60.7, 460.2 48.1 M424.9 85.4 C437.3 71, 447.9 59.2, 458.9 45 M436.6 86.6 C443.8 78, 451.5 69.3, 461.3 61.9 M438.5 85.8 C444.9 77.4, 451.7 70, 458.6 59.1 M451.3 83.4 C452.2 83.1, 453 79.1, 458.3 73.2 M449.7 84.2 C452.1 82.8, 454.6 79.3, 459.1 73.2"/><path class="sk-l3" d="M211.2 31.5 C262.4 30.9, 307.3 34.1, 452 31.5 M212.9 32.6 C284 34.9, 356.7 34.9, 453.8 31.6 M453 32 C459.4 31.5, 463.7 36.5, 460.8 42.2 M452.1 31 C461.3 33.5, 460.5 36.8, 460.8 42.9 M464.1 42.6 C460.5 50.8, 461.8 55.7, 463.4 80.9 M461.6 40.1 C461.6 53.6, 461.9 66.2, 461.6 79.7 M462 79 C461.5 86.5, 459.3 90, 452.5 90.2 M462.3 78.1 C462.3 84.9, 456.5 87.6, 450.9 85.9 M451.4 89 C373.6 88, 293.8 88.8, 214.8 88.3 M452.2 88.8 C384.5 89.9, 316.7 88.7, 213.7 88.6 M213 88 C208 89.5, 205.8 86.2, 202.9 78.4 M213.8 86.8 C205.5 89.6, 204.5 84.7, 206.1 78.8 M205.3 80.2 C206.5 67.7, 205.7 60.6, 202.7 41.4 M204.1 77.9 C204.3 65.7, 203.1 52.6, 203.5 41.1 M204 41 C203.2 36.2, 205.9 31, 213.4 30.1 M203.4 42 C204.5 36.1, 206.1 31.2, 213.6 32.9 M213 32 C213 32, 213 32, 213 32 M213 32 C213 32, 213 32, 213 32"/><text class="sk-t sk-b" x="333" y="66.8" font-size="20" text-anchor="middle">the GRPO objective</text><text class="sk-t sk-c3 sk-b" x="92" y="30" font-size="20" text-anchor="middle">the whole line,</text><text class="sk-t sk-c3 sk-b" x="92" y="56" font-size="20" text-anchor="middle">by hand</text><path class="sk-l3" d="M168.9 42.3 C173.1 48, 179.5 46.2, 198.1 56.1 M168.3 44 C178.3 47.2, 186.5 49.8, 197.2 53.2"/><path class="sk-l3" d="M197.9 54.6 C195.8 54.8, 193.3 54.5, 185.8 56.9 M198.2 53.7 C193.7 55, 189.5 56.3, 185.2 56.5"/><path class="sk-l3" d="M197.4 54.2 C195.8 51.9, 194 49.5, 189 43.6 M198.4 54.2 C194.7 50.3, 191.7 46.8, 189.6 44.4"/></svg><figcaption>The path of the six maths pages. You are on the first: rungs 1 to 3, scores and shares. Then come one training step, the model, saving work, learning from a reward, and the GRPO objective.</figcaption></figure>

| Rung | After it you can compute | Used on the page about |
|---|---|---|
| [1](#rung-1-the-weighted-sum-and-the-dot-product) | a score between two lists of numbers | every topic |
| [2](#rung-2-a-matrix-times-a-vector) | what a layer does to a vector | the V3 architecture, V4 |
| [3](#rung-3-softmax-and-sigmoid) | shares that add up to 1 | the V3 architecture, R1 |
| [4](deepseek-the-maths-of-one-training-step.md#rung-4-the-logarithm-and-cross-entropy) | the loss of next-token prediction | training V3, R1 |
| [5](deepseek-the-maths-of-one-training-step.md#rung-5-the-slope-and-one-training-step) | one step of training | training V3, R1 |
| [6](deepseek-the-maths-of-the-model.md#rung-6-attention-and-its-square-cost) | one attention output, and its cost | sparse attention |
| [7](deepseek-the-maths-of-the-model.md#rung-7-low-rank-and-the-bytes-for-each-token) | the 70,272 bytes of MLA | the V3 architecture, V4 |
| [8](deepseek-the-maths-of-the-model.md#rung-8-the-gate-that-picks-the-top-experts) | the gates of a mixture of experts | the V3 architecture |
| [9](deepseek-the-maths-of-saving-work.md#rung-9-the-loss-of-multi-token-prediction) | the loss with a second prediction | the V3 architecture |
| [10](deepseek-the-maths-of-saving-work.md#rung-10-rounding-to-8-and-4-bits) | the error that FP8 and FP4 leave | training V3, V4 |
| [11](deepseek-the-maths-of-saving-work.md#rung-11-top-k-selection-in-sparse-attention) | the cost of sparse attention | sparse attention, V4 |
| [12](deepseek-the-maths-of-learning-to-reason.md#rung-12-the-policy-gradient) | why a reward can train a model | R1 |
| [13](deepseek-the-maths-of-learning-to-reason.md#rung-13-the-advantage) | the advantage of each answer | R1, the specialised models |
| [14](deepseek-the-maths-of-the-grpo-objective.md#rung-14-the-ratio-the-clip-and-the-kl-term) | the GRPO objective | R1 |
| [15](deepseek-the-maths-of-the-grpo-objective.md#rung-15-passk-and-majority-voting) | Pass@K and a majority vote | R1, the specialised models |

## Five signs you will see everywhere

**A small number below a letter is a label.** $$r_1$$, $$r_2$$ and $$r_3$$ are three numbers with one family name. $$r_i$$ means "one of them, number $$i$$". Two labels work the same way: $$s_{i,t}$$ is the score of expert $$i$$ for token $$t$$.

**The sign $$\sum$$ means "add them all".** The line below it says where the label starts, and the line above says where it stops:

$$
\sum_{i=1}^{3} r_i = r_1 + r_2 + r_3
$$

With $$r = (2, 1, 3)$$ the sum is 6. Nothing else hides in the sign.

**A vector is a list of numbers in a fixed order.** We write it in brackets: $$x = (3, 1, 2)$$. A model keeps one long vector for each token. In DeepSeek-V3 that vector has 7,168 numbers, and the papers call it the hidden state.

**A small number above a number is a power.** It says how often to multiply: $$3^2 = 3 \times 3 = 9$$. A minus sign above means "divide" in place of "multiply", so $$10^{-4}$$ is 1 divided by 10 four times, 0.0001. The **square root** goes the other way. $$\sqrt{9} = 3$$, because $$3 \times 3 = 9$$.

**A letter with brackets is a rule.** $$f(w)$$ means "put the number $$w$$ in, and the rule $$f$$ gives a number back". With the rule $$f(w) = w^2$$, $$f(3)$$ is 9.

The pages print rounded numbers, and the script behind them keeps all digits. So your own last digit can differ by one or two.

Greek letters are only names. Each one is said aloud at its first use: $$\eta$$ is eta, $$\theta$$ is theta, and so on.

## Rung 1: the weighted sum and the dot product

A school report gives three marks: 2, 1 and 3. The exam counts for half of the result, the homework for 0.2 and the project for 0.3. The final mark multiplies each mark by its weight and adds the products.

$$
0.5 \times 2 + 0.2 \times 1 + 0.3 \times 3 = 1.0 + 0.2 + 0.9 = 2.1
$$

That is a **weighted sum**. With the sum sign it is one short line:

$$
y = \sum_{j=1}^{n} w_j \, x_j
$$

Here $$x_j$$ is value number $$j$$, $$w_j$$ is its weight, $$n$$ is how many pairs there are, and $$y$$ is the result.

The **dot product** is the same sum with a different name. It takes two vectors of the same length, multiplies them place by place, and adds. We write it with a dot:

$$
q \cdot k = \sum_{j=1}^{n} q_j \, k_j
$$

> [!DEFINITION] Dot product
> One number made from two vectors of equal length: multiply the first numbers, the second numbers and so on, then add all the products. It is large and positive when the two vectors point the same way. It is zero when they are at a right angle, and negative when they point in opposite ways.

With $$q = (1, 2)$$ and $$k = (3, 1)$$:

$$
q \cdot k = 1 \times 3 + 2 \times 1 = 5
$$

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="The dot product of (1, 2) and (3, 1). The first numbers give 1 times 3 = 3, the second numbers give 2 times 1 = 2, and the sum is 5."><text class="sk-t sk-c2 sk-b" x="40" y="62" font-size="24" text-anchor="middle">q</text><text class="sk-t sk-c1 sk-b" x="40" y="172" font-size="24" text-anchor="middle">k</text><path class="sk-f2" d="M122 28L208 28Q220 28 220 40L220 70Q220 82 208 82L122 82Q110 82 110 70L110 40Q110 28 122 28Z"/><path class="sk-l2" d="M119.8 26.6 C141.1 28.8, 156.5 28.5, 206.3 26.6 M121.4 27.8 C151 28.8, 182.8 28.8, 207.9 27.2 M208 28 C215.1 26.6, 219.7 31.7, 220.5 41.7 M208.7 28.6 C218.4 27.5, 220.5 31.7, 220.7 42.2 M220 41.9 C220.6 51.1, 221.2 58.7, 219.6 72 M219.3 40.1 C219.1 48.5, 220.4 55.4, 220.4 70.9 M220 70 C218.6 77.7, 215.1 81.9, 206.7 84.2 M221.3 70.6 C218.9 76.7, 213.5 83, 205.7 79.7 M208.2 81.5 C177.6 83.4, 143.7 81.7, 124.2 83.3 M207 83 C187.6 81.6, 166 82, 123 81.8 M122 82 C115.6 83.8, 112 77.5, 108.3 68.6 M123.5 80.3 C114.5 84.1, 109 79.1, 112.3 71.2 M109.6 71.7 C112.1 58.3, 111.7 52, 110.4 41.3 M109.5 68.9 C109.4 58.1, 109.9 48.1, 110.3 40.6 M110 40 C110.7 33.7, 114.5 26.4, 123.3 26 M110.8 41.6 C111.5 31.3, 114.8 28.8, 123.6 29.7 M122 28 C122 28, 122 28, 122 28 M122 28 C122 28, 122 28, 122 28"/><text class="sk-t sk-b" x="165" y="61.8" font-size="20" text-anchor="middle">1</text><text class="sk-t sk-b" x="165" y="120" font-size="26" text-anchor="middle">×</text><path class="sk-f1" d="M122 138L208 138Q220 138 220 150L220 180Q220 192 208 192L122 192Q110 192 110 180L110 150Q110 138 122 138Z"/><path class="sk-l1" d="M122.9 139.9 C138.6 136.5, 158.1 137.5, 207.6 139.3 M121.8 137 C154.5 136.9, 185.4 138.5, 208.4 136.9 M208 138 C217.8 136.1, 220 140.7, 220.9 148.5 M207.8 138.4 C214.8 139.2, 218.8 142.7, 221.1 151.4 M220.3 148.1 C218.5 157.7, 219.8 164.8, 218 182 M220.3 150.3 C220.1 157, 219.4 162.2, 219 179.9 M220 180 C220.7 186, 214.6 194.1, 206.8 191.7 M221.1 178.5 C221.3 188.3, 215.7 192.1, 207.9 194 M206.6 192.4 C174.8 191.5, 140.3 193.3, 124.2 193.7 M208.6 193 C184.8 192.5, 159.5 192, 122 191.9 M122 192 C116.1 191.9, 112 185.9, 111.5 178.1 M120.3 190.4 C114.9 193.3, 109.9 188.9, 108.6 178.8 M108.6 178.5 C110 172, 110.8 161.8, 110.8 151.8 M110.2 179.5 C110 171.2, 109.3 163.3, 109.9 149.2 M110 150 C111.1 139.8, 115.6 137.1, 120.6 137.9 M111.2 150.9 C111.4 140.1, 113.1 136.4, 122 137.5 M122 138 C122 138, 122 138, 122 138 M122 138 C122 138, 122 138, 122 138"/><text class="sk-t sk-b" x="165" y="171.8" font-size="20" text-anchor="middle">3</text><path class="sk-l0" d="M164.7 198.7 C166.5 203.9, 164.1 213.7, 165.9 235.5 M165.2 198.4 C164.9 212.2, 165.8 228, 165.9 236.9"/><path class="sk-l0" d="M164.4 235.9 C163.1 234.4, 162.4 231.8, 157.5 225.6 M165.2 235.9 C163.3 233.3, 162 231, 158 225.1"/><path class="sk-l0" d="M165.6 235.5 C166.5 234.1, 168.3 231.9, 171.4 225 M165.3 236.4 C166.9 233.7, 168.6 231, 171.6 225"/><path class="sk-f0" d="M102 242L228 242Q240 242 240 254L240 284Q240 296 228 296L102 296Q90 296 90 284L90 254Q90 242 102 242Z"/><path class="sk-l0" d="M102.3 243.7 C125.2 242.9, 151.6 244.3, 228.5 240.6 M101.1 242.2 C134.6 242.5, 166.6 241.6, 228 242 M228 242 C235.4 242.5, 241.1 245.1, 238 252.8 M228.8 241.4 C235.5 240, 242 245.8, 237.9 252.3 M241.5 254.4 C238.3 264.5, 238.1 277.4, 240.3 285.9 M239.8 255 C240.5 261, 240.5 268, 240.2 284.4 M240 284 C239.9 292.4, 237.2 298, 227.3 294.4 M240.6 282.9 C240.6 293.7, 234.3 297.4, 226.5 295.3 M229.2 295.5 C193.8 297, 158.7 295.3, 104.2 295.3 M228.3 296.9 C200.2 295.8, 173 296.2, 102.6 296.4 M102 296 C93.9 296.9, 91.9 292.1, 91.2 284.4 M100.5 294.6 C91.6 294.1, 88.6 292.1, 89.2 283.5 M88.9 282.8 C91.3 271.8, 88.1 261.5, 87.9 253.4 M90.9 283.9 C89.2 275.5, 90.3 264.5, 90.4 254.5 M90 254 C88.4 246.1, 95.3 243.9, 103.3 240.7 M88.6 252 C90.8 244.4, 96.5 240.9, 100.7 242.4 M102 242 C102 242, 102 242, 102 242 M102 242 C102 242, 102 242, 102 242"/><text class="sk-t" x="165" y="275.8" font-size="20" text-anchor="middle">1 × 3 = 3</text><path class="sk-f2" d="M312 28L398 28Q410 28 410 40L410 70Q410 82 398 82L312 82Q300 82 300 70L300 40Q300 28 312 28Z"/><path class="sk-l2" d="M311.1 28.6 C329 26.3, 347.2 28.9, 399.9 29.2 M311.5 27.4 C335.6 29.1, 358.8 27.5, 398.5 27.8 M398 28 C408.1 28, 411.4 30.1, 408.4 40 M398 27.2 C406.9 27.7, 410.2 32.8, 408.3 37.6 M411.8 41 C410.6 47, 411.1 55.1, 408.7 71.9 M410.8 39 C409.4 51.5, 409.6 62.9, 411 69.4 M410 70 C411.9 76.7, 406.8 81.8, 397.4 82.3 M410.5 71.2 C407.9 76.3, 406.4 82.5, 398.7 80.6 M397.7 82.4 C372.3 81.1, 343.6 82.9, 314.1 81.8 M397.7 82.9 C376.1 82.6, 355.9 82.1, 311.6 82.6 M312 82 C304.4 81, 301.8 76.5, 300 69.9 M311.6 80.7 C302 84.4, 299.5 77.9, 300.7 72.2 M297.9 70 C299.3 61.5, 301.7 51.7, 298.3 39.9 M299.4 70.5 C299.7 62.3, 299.7 55.8, 299.9 39.2 M300 40 C298.8 32.6, 301.9 26.2, 310.6 28.6 M299 41.7 C300.7 34.3, 304.8 29.6, 314.2 26.2 M312 28 C312 28, 312 28, 312 28 M312 28 C312 28, 312 28, 312 28"/><text class="sk-t sk-b" x="355" y="61.8" font-size="20" text-anchor="middle">2</text><text class="sk-t sk-b" x="355" y="120" font-size="26" text-anchor="middle">×</text><path class="sk-f1" d="M312 138L398 138Q410 138 410 150L410 180Q410 192 398 192L312 192Q300 192 300 180L300 150Q300 138 312 138Z"/><path class="sk-l1" d="M309.8 137.4 C330.9 136.3, 344.4 140.1, 396.8 137.4 M311.9 138.8 C336.8 139.5, 363.6 139.5, 399 137.5 M398 138 C406.4 137.5, 411.7 143.5, 408.8 151.2 M397.1 137 C408.3 139.5, 408.5 143.8, 408.8 151.9 M412.1 151.6 C408.6 158, 409.8 161.2, 411.4 181.9 M409.6 149.1 C409.6 159.9, 410 169.8, 409.6 180.7 M410 180 C409.5 189.5, 406.3 194, 397.5 194.2 M410.3 179.1 C410.3 187.9, 403.5 191.6, 395.9 189.9 M396.1 193.2 C369.4 191.4, 340.3 192.4, 314.1 192.3 M397.1 192.9 C373.3 193.5, 349.4 192.1, 312.9 192.7 M312 192 C305 193.5, 301.8 189.2, 298.9 179.4 M312.8 190.8 C302.5 193.6, 300.5 187.7, 302.1 179.8 M301.3 181.2 C302.4 170.8, 301.6 165.8, 298.7 150.4 M300.1 178.9 C300.3 169.4, 299.1 159, 299.5 150.1 M300 150 C299.2 143.2, 302.9 137, 312.4 136.1 M299.4 151 C300.5 143.1, 303.1 137.2, 312.6 138.9 M312 138 C312 138, 312 138, 312 138 M312 138 C312 138, 312 138, 312 138"/><text class="sk-t sk-b" x="355" y="171.8" font-size="20" text-anchor="middle">1</text><path class="sk-l0" d="M355.9 196.3 C353.9 207.2, 354.3 211.1, 355.1 238.1 M355.3 198 C355.9 210.4, 354.5 222, 354.2 235.2"/><path class="sk-l0" d="M354.9 236.6 C354 234, 352.7 230.9, 348.8 225 M355.2 235.7 C352.8 232.2, 350.6 228.7, 348.2 224.5"/><path class="sk-l0" d="M354.4 236.2 C355.8 233.7, 357.1 231, 361.1 224.3 M355.4 236.2 C357.2 231.9, 359.6 228, 361.8 225.2"/><path class="sk-f0" d="M292 242L418 242Q430 242 430 254L430 284Q430 296 418 296L292 296Q280 296 280 284L280 254Q280 242 292 242Z"/><path class="sk-l0" d="M293.6 241.3 C317.5 239.8, 342.3 239.7, 417.7 243.2 M291.3 241.7 C341.4 240.3, 389.5 240, 418.6 242.6 M418 242 C424 243.8, 428.4 248, 430.3 255.5 M418.2 240.1 C423.9 240.3, 431.7 246.9, 430.6 252.8 M428.9 253.5 C429.1 264.8, 428.8 273.8, 429.3 285.8 M429.2 253.8 C430 263.9, 428.9 275.6, 430.8 283 M430 284 C428.7 291.4, 424.5 297.9, 418 296.9 M429.8 283.5 C429.7 293.3, 427.2 296.9, 419.6 296.2 M418.7 296.3 C390.8 297.2, 363.4 299.1, 294.1 293.9 M419 296.9 C390.6 297.1, 362.3 296.5, 291.2 295 M292 296 C282.7 294.1, 281.7 291, 278.5 285.7 M293 295.1 C284.2 294.5, 279.2 290.9, 277.6 284.5 M281.7 285.5 C278.5 274.9, 278.1 265.6, 280.2 252 M280.7 283.2 C279.5 273.6, 280.2 260.2, 280 253.1 M280 254 C280.9 245, 282.6 243.8, 290.6 243.4 M281.1 252.2 C279.9 247.5, 286.4 241.6, 291.3 243.9 M292 242 C292 242, 292 242, 292 242 M292 242 C292 242, 292 242, 292 242"/><text class="sk-t" x="355" y="275.8" font-size="20" text-anchor="middle">2 × 1 = 2</text><text class="sk-t sk-b" x="260" y="278" font-size="28" text-anchor="middle">+</text><path class="sk-l0 sk-thick" d="M434.3 267.1 C444.9 267, 453.1 268.1, 479 268.4 M433.6 267.9 C443.4 268.3, 451.7 269.6, 479.1 269.3"/><path class="sk-l0" d="M477.7 269.5 C475.6 270.8, 473.1 271.4, 466.1 276.4 M478 269.1 C475.4 270.2, 473.2 272, 466.6 275.7"/><path class="sk-l0" d="M477.2 269.1 C476.2 267.8, 473.6 266.2, 466.6 262.4 M478.1 268.8 C475 266.9, 472.4 265.3, 466.8 262.2"/><path class="sk-f3" d="M496 236L572 236Q584 236 584 248L584 290Q584 302 572 302L496 302Q484 302 484 290L484 248Q484 236 496 236Z"/><path class="sk-l3 sk-hatch" d="M486.9 239.1 C486.9 239.1, 486.9 239.1, 486.9 239.1 M486.9 239.1 C486.9 239.1, 486.9 239.1, 486.9 239.1 M488.8 252.6 C490.6 248.7, 496.3 240.2, 498.2 240 M487.4 252.3 C490.5 250, 493 247, 499 238.1 M485.2 266.5 C493.9 254.9, 503.7 248.4, 511.6 238.9 M486.7 267.8 C494.2 255.9, 504.1 245.9, 511.4 238.1 M488.8 281 C495.2 270.3, 502.4 264.4, 523.3 240.7 M487.2 280.1 C500.5 265.7, 512.9 251.2, 523.9 238.3 M487.4 293.1 C502.5 273.6, 522.7 254.8, 533.1 240.8 M487.6 293 C504.1 275.4, 520.7 255.1, 534.4 239 M494 301 C513.3 276.7, 531.8 257.1, 548.6 240.1 M493.6 300.1 C508.9 281.1, 523.9 264.1, 546 238.7 M505.5 298.5 C525 280.8, 540.7 262.1, 558 238.7 M506.8 300.1 C524 279.4, 540.2 259.3, 558.2 238.7 M518 300 C528.5 286.3, 543.3 268.9, 571.7 236.9 M517.1 300.3 C531 284.9, 543 268.6, 570.8 239.1 M531.3 298.1 C542.9 282.1, 559 268.5, 583.4 240 M530.8 299 C544.3 282.5, 557.1 268.1, 581.4 240.9 M541.6 299.4 C555.9 284.8, 565.9 271.9, 580.4 256.6 M540.4 300.4 C555.1 284.2, 566.5 271.3, 579.9 253.7 M552.2 298.8 C563 292.4, 567.4 282.5, 581.1 267.4 M554.6 300.5 C561.5 291.3, 567.3 282.6, 580.2 267.2 M563.9 300.2 C570.5 297.6, 570.8 292.7, 582.4 280.7 M565.3 299.7 C568.5 296.1, 571.7 292.6, 581 281 M577.5 299.3 C578.3 298, 579.5 296.4, 580.7 295.3 M577.9 299.4 C578.7 298.3, 579.1 297.3, 580.6 295.8"/><path class="sk-l3" d="M495.7 234 C511.9 234, 525.4 235.6, 573.9 237.1 M495 236.1 C518.2 236.9, 540.2 235.6, 572.7 235.2 M572 236 C578.3 235.3, 583.7 241.4, 581.9 246.6 M572.3 237.3 C580 237.8, 582.1 241, 581.8 248 M584.5 246 C585.2 262.7, 584 281.6, 584 291.7 M583.8 248.7 C583.2 260.1, 583 273.5, 584.6 290.7 M584 290 C584 298.1, 580.7 301.6, 572.7 303.5 M583.1 292.1 C585.4 297.3, 581.9 303.3, 574.4 303.8 M573.8 302.3 C547.4 302.4, 521.1 299.9, 498.1 302.3 M572.2 302.8 C541.5 300.6, 511.8 302.2, 497 301.7 M496 302 C489.4 303.6, 485.6 297.6, 485.4 289.2 M494 301.4 C490.3 301.6, 482.8 295.8, 483.6 288.8 M485.1 288.6 C482.7 276.5, 483.9 263.8, 486.1 248.5 M483.9 290.2 C484.2 276.8, 483.3 262.8, 484.1 247.1 M484 248 C482.5 241.8, 487.3 236.9, 494.6 238.1 M482.9 247 C483.2 240.6, 487 233.7, 497.5 236.6 M496 236 C496 236, 496 236, 496 236 M496 236 C496 236, 496 236, 496 236"/><text class="sk-t sk-b" x="534" y="277.8" font-size="26" text-anchor="middle">5</text><text class="sk-t sk-b" x="300" y="350" font-size="21" text-anchor="middle">multiply place by place, then add</text><text class="sk-t sk-cq" x="300" y="380" font-size="19.5" text-anchor="middle">one number says how much two lists agree</text></svg><figcaption>In short: a dot product multiplies two lists place by place and adds the products. (1, 2) and (3, 1) give 3 + 2 = 5.</figcaption></figure>

So the dot product is a score for "how much do these two agree". Draw $$q$$ as an arrow from the centre of a sheet: 1 step right, 2 steps up. The arrow $$(-2, 1)$$ stands at a right angle to it, and the score is $$1 \times (-2) + 2 \times 1 = 0$$. The arrow $$(-1, -2)$$ points the opposite way, and the score is $$-1 - 4 = -5$$.

Why does a right angle give exactly 0? Pythagoras answers that. Write $$|q|$$ for the length of an arrow. By Pythagoras its square is the sum of the squares of its numbers, so $$|q|^2 = 1^2 + 2^2 = 5$$. That is also $$q \cdot q$$.

Now join the two tips. The arrow from the tip of $$k$$ to the tip of $$q$$ is $$q - k$$, taken place by place. The school rule $$(a - b)^2 = a^2 + b^2 - 2ab$$ holds at each place. Add all the places:

$$
|q - k|^2 = |q|^2 + |k|^2 - 2\,(q \cdot k)
$$

The three arrows form a triangle. For a right angle at the centre, Pythagoras says $$|q - k|^2 = |q|^2 + |k|^2$$. So the last term must be 0. A smaller angle brings the tips closer together, so $$q \cdot k$$ is above 0. A wider angle pushes them apart, and it is below 0.

Check it with $$q = (1, 2)$$ and $$k = (3, 1)$$. The arrow $$q - k$$ is $$(-2, 1)$$, with the squared length 5. The right side is $$5 + 10 - 2 \times 5 = 5$$.

Length counts too. Make $$k$$ twice as long, $$(6, 2)$$, and the score is twice as large, 10. So a high score can mean "same direction" or "long vector". Rung 6 comes back to that.

There is a second way to see the same number. Hold a lamp above the line of $$q$$, and look at the shadow that $$k$$ throws on that line. Split $$k$$ into two arrows: the shadow, which runs along $$q$$, and a rest at a right angle to $$q$$. The rest adds 0. For two arrows on one line, the dot product is the product of their lengths. So

$$
q \cdot k = |q| \times (\text{length of the shadow of } k \text{ on } q)
$$

The shadow counts as negative when it falls on the far side of the centre. Three numbers make an arrow in space, and the rule is the same.

Take $$q = (1, 2, 2)$$ and $$k = (2, 2, 1)$$. The dot product is $$2 + 4 + 2 = 8$$. The length of $$q$$ is $$\sqrt{1 + 4 + 4} = 3$$, so the shadow is $$8 / 3 = 2.667$$ long.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_p10_shadow"></div><figcaption>Two arrows in space, q = (1, 2, 2) and k. The dot product is the length of q, 3, times the shadow of k on the line of q. For k = (2, 2, 1) the shadow is 2.667 and the score is 8. At a right angle the shadow is a point and the score is 0. For the opposite arrow it is -9.</figcaption></figure>

Some papers write the same thing as $$q^{\top} k$$. The small T means "laid on its side". It is a habit from matrix algebra, and the number is the same.

**Where it comes from.** The dot product came into textbooks with the vector algebra that J. Willard Gibbs taught at Yale in the 1880s ([the book made from his classes](https://en.wikipedia.org/wiki/Vector_Analysis)). The two rules above are school geometry, and the steps are ours.

**Why DeepSeek needs it.** A model must compare things all the time: a question with a note, a token with an expert. The dot product does that with one multiplication and one addition for each pair of numbers. So almost every score in the series is one.

The router of [the V3 architecture](deepseek-2-the-v3-architecture.md) scores an expert with $$u_t^{\top} e_i$$: the token's 7,168 numbers against the expert's 7,168. Attention compares a query with a key. The indexer of [sparse attention](deepseek-5-sparse-attention-and-v3-2.md) does it with 128 numbers.

When a text says "multiply-adds", it counts the pairs inside these sums: one multiplication and one addition for each pair. A dot product of two vectors of 7,168 numbers is 7,168 multiply-adds. Hardware people count each multiply-add as 2 operations, called FLOPs.

## Rung 2: a matrix times a vector

One dot product gives one number. A layer needs many numbers at once, so it does many dot products with the same input. Write the weight vectors under each other and you have a **matrix**.

> [!DEFINITION] Matrix
> A grid of numbers with rows and columns. A matrix with 2 rows and 3 columns is "2 × 3" and holds 6 numbers. Multiplying it by a vector means: take the dot product of each row with the vector. The result has one number for each row.

In symbols, for a matrix $$W$$ with $$m$$ rows and a vector $$x$$ with $$n$$ numbers:

$$
y_i = \sum_{j=1}^{n} W_{i,j} \, x_j \qquad \text{for each row } i = 1, \ldots, m
$$

$$W_{i,j}$$ is the number in row $$i$$ and column $$j$$. $$y_i$$ is output number $$i$$. The short form is $$y = W x$$.

By hand, with 2 rows and 3 columns:

$$
\begin{pmatrix} 1 & 0 & 2 \\ 0 & 1 & 1 \end{pmatrix} \begin{pmatrix} 3 \\ 1 \\ 2 \end{pmatrix} = \begin{pmatrix} 1 \times 3 + 0 \times 1 + 2 \times 2 \\ 0 \times 3 + 1 \times 1 + 1 \times 2 \end{pmatrix} = \begin{pmatrix} 7 \\ 3 \end{pmatrix}
$$

Three numbers went in and two came out. A matrix with fewer rows than columns makes a vector shorter. One with more rows makes it longer. Rung 7 is built on this fact.

Count the cost too. The matrix holds $$m \times n$$ numbers, and one product uses each of them once. So a matrix costs $$m \times n$$ numbers of memory and $$m \times n$$ multiply-adds for each vector. The matrix above costs 6 of each.

The numbers in a model's matrices are its **weights**, also called parameters. When a model "has 671 billion parameters", most of them sit in matrices like this one. Training changes them; rung 5 shows how.

**Why DeepSeek needs it.** Nearly all the weights and nearly all the work of a model sit in products of this kind. So every saving in this series makes a matrix smaller or uses it less often. The matrix $$W^{DKV}$$ of V3 has 512 rows and 7,168 columns ([the V3 architecture](deepseek-2-the-v3-architecture.md)). It turns the hidden state of a token into 512 numbers, and it holds $$512 \times 7{,}168 = 3{,}670{,}016$$ weights.

[The page on V4](deepseek-6-v4-and-v4-1.md) has a small one you can check. V4 mixes its residual streams with a matrix whose entries are never negative and whose rows and columns each add up to 1:

$$
\begin{pmatrix} 0.366 & 0.634 \\ 0.634 & 0.366 \end{pmatrix} \begin{pmatrix} 4 \\ 2 \end{pmatrix} = \begin{pmatrix} 2.732 \\ 3.268 \end{pmatrix}
$$

The first row gives $$0.366 \times 4 + 0.634 \times 2 = 2.732$$. Add the two outputs: 6.000, the same as $$4 + 2$$. A matrix of that kind moves signal between the streams but cannot make it grow. That is the reason for the design called mHC. (In the real model the sums are 1 only very nearly, and each layer still adds its own output.)

Why must the total stay the same? Add up all the outputs, and collect the terms that belong to one input $$x_j$$. The order of adding does not change a sum:

$$
\sum_{i} y_i = \sum_{i} \sum_{j} W_{i,j}\, x_j = \sum_{j} \Big( \sum_{i} W_{i,j} \Big) x_j = \sum_{j} x_j
$$

The bracket is the sum of column $$j$$, and that is 1. So each input is shared out among the outputs, and nothing is lost or made. The rows do the second half of the work. A row holds no negative number and adds up to 1, so each output is a weighted mean of the inputs. A mean never lies above the largest input or below the smallest one.

**Where it comes from.** Sylvester gave the matrix its name in 1850, and Cayley wrote down its algebra in 1858 ([a short history](https://mathshistory.st-andrews.ac.uk/HistTopics/Matrices_and_determinants/)). The rule for the mixing matrix is equation 6 of [the mHC paper](https://arxiv.org/abs/2512.24880), where it is called "doubly stochastic". The proof in one line above is ours.

## Rung 3: softmax and sigmoid

A model ends with one score for each possible next token. Scores can be any size and can be negative. To pick a token we need **shares**: numbers above zero that add up to 1, like slices of a pie. **Softmax** makes shares from scores.

It needs one new tool, the **exponential**. Take the fixed number $$e \approx 2.718$$ and raise it to the score: $$e^{x}$$. For whole numbers this is repeated multiplication: $$e^{2} = 2.718 \times 2.718 = 7.389$$. One step down divides by 2.718 once, so $$e^{0} = 2.718 / 2.718 = 1$$ and $$e^{-1} = 1 / 2.718 = 0.368$$. Between the whole numbers the values rise smoothly, and a calculator gives them: $$e^{0.5} = 1.649$$.

Two facts make the exponential useful here. It is always above zero, and each step of 1 in the score multiplies the result by 2.718.

| $$x$$ | $$-1$$ | 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|
| $$e^{x}$$ | 0.368 | 1 | 2.718 | 7.389 | 20.086 |

One rule comes back many times: **adding in the exponent is multiplying outside**, $$e^{a+b} = e^{a} \times e^{b}$$. The reason is counting: $$a$$ factors of 2.718 followed by $$b$$ more are $$a + b$$ factors. Check it: $$e^{3} = 20.086$$, and $$e^{2} \times e^{1}$$ is the same number.

Softmax does two steps. It raises $$e$$ to each score. Then it divides each result by the sum of all of them:

$$
p_i = \frac{e^{z_i}}{\sum_{j=1}^{n} e^{z_j}}
$$

$$z_i$$ is the score of item $$i$$ (papers call the scores **logits**). $$n$$ is the number of items. $$p_i$$ is the share of item $$i$$. The bottom of the fraction is the same for every item, so the shares add up to 1.

> [!DEFINITION] Softmax
> A rule that turns any list of scores into shares that are all above zero and add up to 1. A higher score gets a larger share. Only the differences between the scores count.

By hand, for three scores $$z = (2, 1, 0)$$. The three exponentials are 7.389, 2.718 and 1, and their sum is 11.107.

$$
p = \left( \frac{7.389}{11.107},\ \frac{2.718}{11.107},\ \frac{1}{11.107} \right) = (0.665,\ 0.245,\ 0.090)
$$

Add them: 1.000. The score 2 is only twice the score 1, but its share is 2.7 times larger. Softmax looks at the difference, 1, and a gap of 1 between two scores always means a factor of 2.718 between their shares.

That is why only differences count. Add the same number $$c$$ to every score. By the rule for exponents, each exponential grows by the same factor $$e^{c}$$, above and below the line, and the factor cancels:

$$
\frac{e^{z_i + c}}{\sum_{j} e^{z_j + c}} = \frac{e^{c}\, e^{z_i}}{e^{c} \sum_{j} e^{z_j}} = \frac{e^{z_i}}{\sum_{j} e^{z_j}} = p_i
$$

So $$(12, 11, 10)$$ gives the same shares, 0.665, 0.245 and 0.090. The quotient of two shares shows it too. The bottom cancels, and $$p_i / p_k = e^{z_i} / e^{z_k} = e^{z_i - z_k}$$.

Programs use this rule every time. The number $$e^{1002}$$ is too large for a computer to hold, so the scores $$(1002, 1001, 1000)$$ would break the plain formula. So the program first takes the largest score, $$m$$, away from all of them:

$$
p_i = \frac{e^{z_i - m}}{\sum_{j} e^{z_j - m}}, \qquad m = \max_j z_j
$$

That leaves $$(0, -1, -2)$$, and the shares are 0.665, 0.245 and 0.090 once more. No exponential is now above 1.

**Why the exponential, and not something easier?** Softmax is a choice, not a law. The easy way divides each score by the sum of the scores. That breaks at once: scores can be negative, and the sum of $$(1, 0, -1)$$ is 0. The exponential makes every score positive first.

It is also the natural choice if only differences should count. Then a gap of 1 between two scores must always mean the same factor between their two shares, whatever the scores are. Raising a fixed number to the score does exactly that. The base could be 2 or 10. The base $$e$$ has the simplest slope, as rung 5 shows.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="Four bars drawn to scale. The scores -1, 0, 1 and 2 give 0.368, 1, 2.718 and 7.389. Each bar is 2.718 times as high as the one before."><path class="sk-l0 sk-thick" d="M29.1 329.4 C140.8 331.8, 250.1 331.6, 579.3 329.4 M29.8 329.9 C221.8 332.7, 414.7 332.7, 580 329.7"/><path class="sk-f1" d="M64.416 316.752L139.584 316.752Q144 316.752 144 321.168L144 325.584Q144 330 139.584 330L64.416 330Q60 330 60 325.584L60 321.168Q60 316.752 64.416 316.752Z"/><path class="sk-l1" d="M65.4 318.6 C78.8 315.4, 96.2 316.3, 139.2 318 M64.2 315.8 C92.9 315.8, 119.8 317.3, 140 315.7 M139.6 316.8 C144.3 314.9, 144 316.9, 144.9 319.6 M139.4 317.1 C141.3 317.9, 142.8 318.9, 145.1 322.6 M144.1 320.7 C143.7 322.3, 143.9 323.4, 143.6 326 M144.1 321.2 C144 322.2, 143.9 322.9, 143.8 325.6 M144 325.6 C144.7 326.6, 141.1 332.1, 138.4 329.7 M145.1 324.1 C145.3 328.8, 142.2 330.1, 139.4 332 M138.2 330.4 C110.6 329.6, 80.3 331.4, 66.6 331.7 M140.2 331 C119.4 330.6, 97.1 330.1, 64.4 329.9 M64.4 330 C63.6 329.9, 62 326.4, 61.5 323.7 M62.7 328.4 C62.4 331.3, 59.9 329.4, 58.6 324.4 M59.7 325.2 C60 324.5, 60.2 322.9, 60.2 321.6 M60 325.5 C60 324.3, 59.8 323.1, 60 321 M60 321.2 C61.1 316.1, 63 315.8, 63.1 316.6 M61.2 322.1 C61.4 316.3, 60.6 315.2, 64.4 316.2 M64.4 316.8 C64.4 316.8, 64.4 316.8, 64.4 316.8 M64.4 316.8 C64.4 316.8, 64.4 316.8, 64.4 316.8"/><text class="sk-t sk-c1 sk-b" x="102" y="302.752" font-size="21" text-anchor="middle">0.368</text><text class="sk-t sk-b" x="102" y="362" font-size="21" text-anchor="middle">−1</text><path class="sk-l2" d="M135.8 276.6 C140.5 273.3, 153.1 261, 163 257.4 C173 253.9, 189.8 255.7, 195.3 255.5 M134.6 275.7 C139.3 272.1, 152.1 259.3, 162.5 256.1 C172.9 252.8, 191.5 256.5, 197.2 256.3"/><path class="sk-l2" d="M195.4 255.9 C193.1 257.4, 191.2 257.8, 182.9 260.8 M196.2 255.9 C193.1 256.5, 190.7 257.5, 183.3 260.3"/><path class="sk-l2" d="M196.6 255.5 C194.3 254.5, 192.9 252.8, 186.3 247.1 M196.3 256.4 C194.2 254.3, 192 252.1, 186.5 247.1"/><path class="sk-f1" d="M202 294L270 294Q278 294 278 302L278 322Q278 330 270 330L202 330Q194 330 194 322L194 302Q194 294 202 294Z"/><path class="sk-l1" d="M202.3 295.7 C213.6 294.5, 228.4 295.9, 270.5 292.6 M201.1 294.2 C219.7 294.7, 236.9 293.8, 270 294 M270 294 C274.8 294.5, 279.1 295.8, 276 300.8 M270.8 293.4 C274.8 292, 280 296.4, 275.9 300.3 M279.5 302.4 C276.4 308.9, 276.1 318.2, 278.3 323.9 M277.8 303 C278.6 306.7, 278.6 311.4, 278.2 322.4 M278 322 C277.9 327.7, 276.5 332, 269.3 328.4 M278.6 320.9 C278.6 329, 273.6 331.4, 268.5 329.3 M271.2 329.5 C252.2 330.9, 233.6 329.2, 204.2 329.3 M270.3 330.9 C254.7 329.7, 239.9 330, 202.6 330.4 M202 330 C196.6 330.9, 195.9 327.4, 195.2 322.4 M200.5 328.6 C194.3 328.1, 192.6 327.4, 193.2 321.5 M192.9 320.8 C195.4 313.2, 192.2 306.3, 191.9 301.4 M194.9 321.9 C193.3 316.7, 194.5 308.9, 194.4 302.5 M194 302 C192.4 296.7, 197.9 295.9, 203.3 292.7 M192.6 300 C194.8 295.1, 199.1 292.9, 200.7 294.4 M202 294 C202 294, 202 294, 202 294 M202 294 C202 294, 202 294, 202 294"/><text class="sk-t sk-c1 sk-b" x="236" y="280" font-size="21" text-anchor="middle">1</text><text class="sk-t sk-b" x="236" y="362" font-size="21" text-anchor="middle">0</text><path class="sk-l2" d="M270.6 253.6 C274.6 247.5, 283.4 226.8, 293.2 216.9 C303 207.1, 323.3 198.2, 329.6 194.5 M269.8 252.6 C273.8 246.7, 282.7 228, 292.6 218.1 C302.4 208.1, 322.3 197, 328.8 192.9"/><path class="sk-l2" d="M329.2 194 C328.8 195.4, 325.8 198.7, 320.9 203.7 M330 194.4 C327.1 197.1, 324.9 200.1, 321.7 203.7"/><path class="sk-l2" d="M330.3 193.6 C327.2 194, 324.8 192.1, 317.4 191.8 M330.1 194.1 C326.2 193.3, 321.6 192.1, 317.1 190.8"/><path class="sk-f1" d="M336 232.152L404 232.152Q412 232.152 412 240.152L412 322Q412 330 404 330L336 330Q328 330 328 322L328 240.152Q328 232.152 336 232.152Z"/><path class="sk-l1" d="M335.7 233.7 C350.6 232.6, 364.4 230.1, 405.4 232.5 M336.7 231.3 C359.3 232.3, 382.9 233.2, 403.7 231.1 M404 232.2 C410.8 230.6, 409.8 234.4, 411.6 239.3 M405.9 230.7 C409.4 232, 412.1 233.7, 411.7 240.5 M410.3 238.5 C411 261.7, 413.6 284.3, 410.2 323.8 M411.4 239.6 C410.3 259.6, 411 278.9, 411.1 322.9 M412 322 C411.1 325.6, 408.7 331.9, 403.8 331.5 M412.1 321.3 C412 325.4, 411.2 327.7, 406.3 331.5 M403.4 328.6 C376.6 332.3, 353.2 331.5, 338.1 331.3 M404.1 330.9 C380.2 330.9, 355.2 330, 334.9 331 M336 330 C332.7 332, 329.8 325.3, 328.9 320.4 M334.7 328.9 C330 330.1, 330.3 326.6, 327.8 322.2 M327.3 321.2 C326.3 289.8, 327.8 259.5, 327.4 241.6 M327.3 322.2 C327.5 292.8, 328.3 262.3, 328.9 239.7 M328 240.2 C328 232.7, 331.6 232.5, 335.5 234.1 M328.3 239.8 C328.2 233.6, 331.4 231.6, 338.5 233.6 M336 232.2 C336 232.2, 336 232.2, 336 232.2 M336 232.2 C336 232.2, 336 232.2, 336 232.2"/><text class="sk-t sk-c1 sk-b" x="370" y="218.152" font-size="21" text-anchor="middle">2.718</text><text class="sk-t sk-b" x="370" y="362" font-size="21" text-anchor="middle">1</text><path class="sk-l2" d="M403.5 191.5 C407.5 185.5, 417.3 165.4, 427.3 155.9 C437.4 146.5, 457.9 138.4, 463.9 134.9 M404.9 193.2 C408.9 187.3, 417 166.4, 426.7 156.8 C436.4 147.2, 457.2 139.1, 463.3 135.5"/><path class="sk-l2" d="M464.6 135.3 C462.3 137.1, 460.4 139, 454.9 145.4 M463.7 135.5 C461 139.1, 457.4 142.6, 455.2 145.2"/><path class="sk-l2" d="M464.1 134.9 C462.2 134.1, 459.5 133.8, 451.8 131.9 M463.9 135.2 C461.6 134.7, 458.7 134.4, 451.9 132.2"/><path class="sk-f3" d="M470 63.99599999999998L538 63.99599999999998Q546 63.99599999999998 546 71.99599999999998L546 322Q546 330 538 330L470 330Q462 330 462 322L462 71.99599999999998Q462 63.99599999999998 470 63.99599999999998Z"/><path class="sk-l3" d="M469.1 65.4 C483.2 66.2, 495.9 64.2, 535.9 66 M470 64.3 C485.2 63.5, 501.7 64.2, 537.3 64.1 M538 64 C542.4 64.8, 544.9 66.6, 547.1 71.5 M536.5 66 C544.1 65.7, 544.2 64.6, 547.5 74.3 M545.6 72.6 C542.5 169.3, 543.4 269.9, 546.4 323.4 M545.2 72.1 C548 134.6, 549.2 198.6, 546.2 321.4 M546 322 C544.3 327.9, 545.4 331.9, 538.3 330.3 M545.5 321.6 C545.4 326.8, 543.8 329, 538.9 328.8 M540 332.1 C519 329.2, 500.1 329.3, 472.1 328.9 M537.8 330.8 C519.2 330, 497.7 329.9, 469.5 329.3 M470 330 C464.5 328.6, 463.7 327.5, 462.6 322.7 M468.9 329.2 C465.7 332, 463 325.8, 462.4 322.8 M461.7 321.6 C462.3 264.1, 463.9 204.2, 462.8 71.2 M462 322.4 C461.9 221.6, 460.4 122.8, 461.3 72.7 M462 72 C463.7 66.8, 465.3 62.8, 472.1 64.8 M464 73.1 C461.7 65.8, 463.7 63.9, 471.2 66.4 M470 64 C470 64, 470 64, 470 64 M470 64 C470 64, 470 64, 470 64"/><text class="sk-t sk-c3 sk-b" x="504" y="49.99599999999998" font-size="21" text-anchor="middle">7.389</text><text class="sk-t sk-b" x="504" y="362" font-size="21" text-anchor="middle">2</text><text class="sk-t sk-cq" x="300" y="390" font-size="20" text-anchor="middle">the score</text><text class="sk-t sk-c2 sk-b" x="196" y="120" font-size="21" text-anchor="middle">each step: × 2.718</text></svg><figcaption>In short: each step of 1 in the score multiplies the result by 2.718. The bars for the scores -1, 0, 1 and 2 are 0.368, 1, 2.718 and 7.389 high, and none is negative.</figcaption></figure>

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_p10_softmax"></div><figcaption>Three bars are the shares that softmax gives to three scores. Raise the first score from 2 to 3 and its share grows from 0.665 to 0.844, while the other two shrink to 0.114 and 0.042. The three always add up to 1.</figcaption></figure>

**Temperature.** One knob changes how sharp the shares are. Divide every score by a number $$T$$ before the softmax:

$$
p_i = \frac{e^{z_i / T}}{\sum_{j=1}^{n} e^{z_j / T}}
$$

$$T$$ is the **temperature**. With $$T = 1$$ nothing changes. With $$T = 2$$ the scores $$(2, 1, 0)$$ become $$(1, 0.5, 0)$$ and the shares flatten to $$(0.506, 0.307, 0.186)$$. With $$T = 0.5$$ they become $$(4, 2, 0)$$ and the shares sharpen to $$(0.867, 0.117, 0.016)$$.

The reason: dividing all scores by $$T$$ divides every gap by $$T$$, and only the gaps count. So a high temperature makes the model try unusual tokens more often. R1-Zero sampled its training answers at $$T = 1$$.

**Sigmoid** is the same idea for one score that stands alone. It answers "how much, between 0 and 1?" with no other item to compete with:

$$
\mathrm{Sigmoid}(x) = \frac{1}{1 + e^{-x}}
$$

A score of 0 gives $$1 / (1 + 1) = 0.5$$. For a score of 2, $$e^{-2} = 1 / 7.389 = 0.135$$, and the result is $$1 / (1 + 0.135) = 0.881$$. A score of $$-2$$ gives $$1 / (1 + 7.389) = 0.119$$.

It is a softmax over two items, the score $$x$$ and a fixed score of 0. The share of the first is $$e^{x} / (e^{x} + 1)$$. Divide the top and the bottom by $$e^{x}$$, and that is $$1 / (1 + e^{-x})$$.

**Where it comes from.** Physicists have used this formula since Boltzmann in 1868, for the chance of each state of a gas ([history](https://en.wikipedia.org/wiki/Softmax_function)). John Bridle brought it to neural networks and called it softmax, in [a paper of 1989](https://proceedings.neurips.cc/paper/1989/hash/0336dcbab05b9d5ad24f4333c7658a0e-Abstract.html). The sigmoid is older still: Verhulst used the curve from 1838 to describe [how a population grows](https://en.wikipedia.org/wiki/Logistic_function).

**Why DeepSeek needs it.** Without shares there is no next token to pick and no loss to train on. Softmax makes the final shares of the 129,280 tokens in V3's vocabulary, and the weights inside attention (rung 6).

The router is where the two rules differ. DeepSeek-V2 gave its experts softmax scores (equation 22 of [its report](https://arxiv.org/abs/2405.04434)), so all experts shared a total of 1. V3 uses sigmoid (equation 15 of [its report](https://arxiv.org/abs/2412.19437)). So each expert gets its own score between 0 and 1, and a second good expert does not lower the first ([the V3 architecture](deepseek-2-the-v3-architecture.md)).

## What you have now

> [!TAKEAWAYS]
> - A **weighted sum** multiplies values by weights and adds. A **dot product** is the same sum for two vectors: $$(1, 2) \cdot (3, 1) = 5$$.
> - A dot product is the length of one arrow times the shadow of the other on it. At a right angle it is 0.
> - A **matrix** times a vector is one dot product for each row. A matrix of $$m$$ rows and $$n$$ columns costs $$m \times n$$ numbers and $$m \times n$$ multiply-adds.
> - If every column of a matrix adds up to 1, the total of the vector does not change.
> - **Softmax** turns scores into shares that add up to 1. Scores $$(2, 1, 0)$$ give $$(0.665, 0.245, 0.090)$$, and only differences count.
> - **Sigmoid** gives one score its own value between 0 and 1.

**Next:** [the maths of one training step](deepseek-the-maths-of-one-training-step.md) turns a share into a loss, and the loss into a change of the weights.

## References

1. Z. Shao et al. [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300). 2024. Equation 3, the GRPO objective.
2. DeepSeek-AI. [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437). 2024. The sizes of V3 and the sigmoid of its router.
3. DeepSeek-AI. [*DeepSeek-V2*](https://arxiv.org/abs/2405.04434). 2024. The softmax of its router.
4. DeepSeek-AI. [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948). 2025. The AIME figures and the sampling temperature.
5. J. Bridle. [*Training Stochastic Model Recognition Algorithms as Networks can Lead to Maximum Mutual Information Estimation of Parameters*](https://proceedings.neurips.cc/paper/1989/hash/0336dcbab05b9d5ad24f4333c7658a0e-Abstract.html). 1989. Softmax in neural networks.
6. Z. Xie et al. [*mHC: Manifold-Constrained Hyper-Connections*](https://arxiv.org/abs/2512.24880). 2025. Equation 6, the mixing matrix.

