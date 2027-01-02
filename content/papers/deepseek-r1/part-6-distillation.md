---
title: "Distillation: How a Small Model Copies R1"
description: "Where distillation came from, what its loss asks of the student, and how R1's 800k samples teach six small models. Each step derived and coded by hand."
part: 6.1
covers: "§1, §1.1, §2.3.3, §2.4"
date: 2026-11-21
tags: [deepseek, distillation, knowledge-distillation, sft, reasoning]
---

DeepSeek-R1 has 671 billion parameters, and few people can run it. Yet much of its reasoning can be copied into a laptop model: DeepSeek-R1-Distill-Qwen-1.5B, with about 1.78 billion parameters. The small model needs no reinforcement learning: it only reads written answers, most of them from R1's own training.

## The promise {§1}

> [!PAPER] · §1 · page 3
> [![The paragraph of the introduction about distillation, with direct distillation from DeepSeek-R1 outperforms applying RL on it, reasoning patterns discovered by larger base models are crucial, and distilled 14B model outperforms state-of-the-art open-source QwQ-32B-Preview highlighted](/img/papers/deepseek-r1/p6-intro.png)](/img/papers/deepseek-r1/p6-intro.png)
>
> **What it says:** on Qwen2.5-32B, "direct distillation from DeepSeek-R1 outperforms applying RL on it". The authors conclude that "the reasoning patterns discovered by larger base models are crucial". The distilled 14B model beats QwQ-32B-Preview, and the distilled 32B and 70B models "set a new record" among dense models.
>
> **What it means:**
>
> The introduction gives the whole result of this part in four sentences. There are two ways to give a 32-billion-parameter model the skill to reason. The first way is the R1-Zero way: reinforcement learning on the model itself. The second way is to let it copy the answers of a bigger model that already reasons. The second way won.
>
> The reason the authors give is in the phrase "reasoning patterns discovered by larger base models". A pattern here is a habit of thought: try a method, check the result, notice an error, go back. R1 found these habits through RL on a 671B model. A small model that copies them does not have to find them again.
>
> "Dense" means that every token goes through the same feed-forward networks. R1 is a mixture-of-experts model: each token goes through only a few chosen experts. The students are ordinary dense models from the Qwen2.5 and Llama 3 families.

> [!PAPER] · §1.1 · page 4
> [![The Distillation contribution bullets, with reasoning patterns of larger models can be distilled into smaller, better performance compared to the reasoning patterns discovered, and DeepSeek-R1-Distill-Qwen-7B achieves 55.5% on AIME 2024 highlighted](/img/papers/deepseek-r1/p6-contrib.png)](/img/papers/deepseek-r1/p6-contrib.png)
>
> **What it says:** "the reasoning patterns of larger models can be distilled into smaller models, resulting in better performance compared to the reasoning patterns discovered through RL on small models." The distilled 7B gets 55.5% on AIME 2024; the distilled 32B gets 72.6% on AIME 2024 and 94.3% on MATH-500. Six checkpoints are released: 1.5B, 7B, 8B, 14B, 32B and 70B.
>
> **What it means:**
>
> The first bullet is a comparison, not only a claim that distillation works. It puts two sources of reasoning side by side: patterns that a large model found, and patterns that a small model finds by itself. The large model's patterns win. Section 4.1 is the experiment behind this sentence, and [the next page](r1-distilled-models-tested.md#distillation-or-rl) reads it.
>
> The second bullet is about weights you can download. The six models are on Hugging Face under names such as DeepSeek-R1-Distill-Qwen-1.5B. That is the model we run in this series.

## Background: what distillation is, and where it came from

In 2006, [Buciluă, Caruana and Niculescu-Mizil](https://www.cs.cornell.edu/~caruana/compression.kdd06.pdf) trained one small model to imitate a large group of models. Hinton and his colleagues took the idea further in 2015 and called it distillation.

> [!DEFINITION] Knowledge distillation
> Training a small model (the **student**) to behave like a large trained model (the **teacher**). The student learns from the teacher's outputs, not only from the original labels. The teacher stays frozen; only the student changes.

### Soft labels: the first form

> [!PAPER] Hinton et al. (2015), Distilling the Knowledge in a Neural Network · §1 · page 2
> [![A paragraph of Hinton, Vinyals and Dean, with use the class probabilities produced by the cumbersome model as soft targets highlighted](/img/papers/deepseek-r1/p6-hinton.png)](/img/papers/deepseek-r1/p6-hinton.png)
>
> **What it says:** to move what a large ("cumbersome") model knows into a small one, "use the class probabilities produced by the cumbersome model as 'soft targets'" for the small model. When soft targets "have high entropy", they give "much more information per training case" than hard targets.
>
> **What it means:**
>
> A classifier ends with a list of probabilities, one for each class. The normal label of a photo of a dog says "dog: 1, everything else: 0". That is a **hard label**. The teacher's output says something like "dog: 0.9, wolf: 0.08, cat: 0.02". That is a **soft label**, and the student is trained to match the whole list.
>
> The key idea is that the student copies a distribution, not a single answer. The paper also uses a temperature $$T$$ to make the list flatter, so that the small numbers become visible. R1 does not need it, but it is the best known equation of distillation, so we work it out below.

> [!PAPER] Hinton et al. (2015), Distilling the Knowledge in a Neural Network · §1 · page 2
> [![The BMW example of Hinton, Vinyals and Dean, with relative probabilities of incorrect answers, An image of a BMW and mistaken for a garbage truck highlighted](/img/papers/deepseek-r1/p6-hinton-bmw.png)](/img/papers/deepseek-r1/p6-hinton-bmw.png)
>
> **What it says:** "The relative probabilities of incorrect answers" show how the teacher generalises. "An image of a BMW" has a very small chance of being "mistaken for a garbage truck", but that mistake is many times more probable than a mistake for a carrot.
>
> **What it means:**
>
> This is why soft labels help. A hard label says only "BMW". The teacher's probabilities also say "this looks a little like a truck, and not at all like a vegetable". That is knowledge about how the classes relate, and the student gets it for free.
>
> In R1's case the "classes" are the next tokens of a text. The question is whether the student copies the teacher's full list of probabilities at each token, or only the text that the teacher wrote.

### The temperature, and the slope it leaves

A good teacher is often too sure of itself. If it says "dog: 0.99999", the wolf and the cat are both almost 0, and the difference between them has very little influence on the loss. Hinton et al. divide every score by a number $$T$$ before the softmax. This is their Equation 1:

$$
q_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$

$$z_i$$ is the score (logit) of class $$i$$, and $$q_i$$ is its probability. The sum at the bottom runs over all classes, so that the probabilities add up to 1. $$T$$ is the temperature, and $$T = 1$$ is [the ordinary softmax](/writings/deepseek-10-the-maths-from-zero#rung-3-softmax-and-sigmoid).

This is a design choice, not a derived law, but we can see why it works. Divide two of the probabilities. The bottom is the same for both, so it cancels, and $$q_i / q_j = e^{(z_i - z_j)/T}$$. A larger $$T$$ makes every gap between scores smaller, so the ratio moves toward 1. The order of the classes never changes.

Take the scores 5, 3 and 1 for dog, wolf and cat. At $$T = 1$$ the probabilities are 0.867, 0.117 and 0.016. At $$T = 2$$ they are 0.665, 0.245 and 0.090. The dog was $$e^{4} = 54.6$$ times as likely as the cat, and now it is only $$e^{2} = 7.4$$ times as likely.

<figure class="fig sketch"><svg viewBox="0 0 600 390" role="img" aria-label="Before and after a higher temperature. At T = 1 the bars of dog, wolf and cat are 0.867, 0.117 and 0.016. At T = 2 they are 0.665, 0.245 and 0.090."><text class="sk-t sk-b" x="142" y="34" font-size="23" text-anchor="middle">T = 1</text><path class="sk-l0 sk-thick" d="M12.2 318.9 C66.8 321.7, 116.5 321.5, 268.6 318.9 M13.5 319.9 C102.6 322.4, 193.5 322.4, 269.9 319.4"/><path class="sk-f0" d="M30 120.59L82 120.59Q88 120.59 88 126.59L88 314Q88 320 82 320L30 320Q24 320 24 314L24 126.59Q24 120.59 30 120.59Z"/><path class="sk-l0" d="M30.9 122.5 C39.8 119.4, 52.5 120.3, 81.6 121.8 M29.8 119.6 C49.8 119.7, 68.2 121.3, 82.4 119.5 M82 120.6 C87.8 118.7, 88 121.3, 88.9 125.1 M81.8 120.9 C84.8 121.8, 86.8 123.3, 89.1 128 M88.3 124.7 C87.8 171.8, 89.1 216.4, 86 316 M88.3 126.9 C88.4 168.4, 87.7 208.5, 87 313.9 M88 314 C88.7 316, 84.6 322.1, 80.8 319.7 M89.1 312.5 C89.3 318.3, 85.7 320.1, 81.9 322 M80.6 320.4 C62 319.6, 40.7 321.4, 32.2 321.7 M82.6 321 C68.3 320.6, 52.3 320.1, 30 319.9 M30 320 C28.1 319.9, 26 315.9, 25.5 312.1 M28.3 318.4 C26.9 321.3, 23.9 318.9, 22.6 312.8 M22.6 312.5 C23 259.8, 23.8 203.2, 24.8 128.4 M24.2 313.5 C23.3 261.1, 22.6 209.2, 23.9 125.8 M24 126.6 C25.1 120.4, 27.6 119.7, 28.6 120.5 M25.2 127.5 C25.4 120.7, 25.1 119, 30 120 M30 120.6 C30 120.6, 30 120.6, 30 120.6 M30 120.6 C30 120.6, 30 120.6, 30 120.6"/><text class="sk-t" x="56" y="108.59" font-size="20" text-anchor="middle">0.867</text><text class="sk-t" x="56" y="348" font-size="20" text-anchor="middle">dog</text><path class="sk-f0" d="M116 293.09L168 293.09Q174 293.09 174 299.09L174 314Q174 320 168 320L116 320Q110 320 110 314L110 299.09Q110 293.09 116 293.09Z"/><path class="sk-l0" d="M115.7 293.8 C127.6 291.5, 135.7 293.7, 168.9 292.6 M116.2 293.5 C136.3 292.4, 157.6 293.4, 168.9 293.9 M168 293.1 C172.1 295.1, 174.3 297.2, 175.3 298.7 M167 293.2 C172.2 291, 176.1 296.8, 175.6 299.7 M174.4 298.1 C174.6 304, 172.8 310.7, 174.6 315.5 M173.3 299.4 C174.4 304.9, 174 310.9, 173.9 313.2 M174 314 C172.3 318.8, 170.2 319.8, 166.9 321.6 M175 314.8 C172.6 319.9, 173.9 319.2, 170.1 321.3 M169.5 321.3 C156.4 319.5, 145.8 320.5, 118.2 317.8 M168 321 C152.7 319.3, 136.4 320.1, 115.1 320.1 M116 320 C110.3 318, 112 318.6, 110.4 316 M115.4 318.4 C113.4 320.5, 110.8 318.7, 110.1 315.5 M111.5 313.7 C108.6 309.5, 110.1 307.3, 110.9 297.5 M110.7 314.1 C110.4 308.2, 110.6 302.4, 109.6 299.2 M110 299.1 C111.5 293.5, 110.2 292.9, 116.4 294.9 M111.7 299.3 C111.2 297.1, 114.5 294.2, 114.4 295.3 M116 293.1 C116 293.1, 116 293.1, 116 293.1 M116 293.1 C116 293.1, 116 293.1, 116 293.1"/><text class="sk-t" x="142" y="281.09" font-size="20" text-anchor="middle">0.117</text><text class="sk-t" x="142" y="348" font-size="20" text-anchor="middle">wolf</text><path class="sk-f2" d="M198 316L258 316Q260 316 260 318L260 318Q260 320 258 320L198 320Q196 320 196 318L196 318Q196 316 198 316Z"/><path class="sk-l2" d="M196.4 315.6 C208.7 318.6, 222.4 317.5, 255.9 318.1 M198.6 315.6 C210.1 315.6, 223.5 315.9, 257.1 316.6 M258 316 C257.8 317.5, 260.6 317.8, 261.7 318.8 M256.1 315.9 C261 315.6, 260.4 314.4, 262 317.9 M260 318 C260 318, 260 318, 260 318 M260 318 C260 318, 260 318, 260 318 M260 318 C260.3 318.5, 261.4 322, 257 319 M260.9 316.7 C260.9 317.8, 258.3 318.2, 257.2 320.7 M257.9 322.1 C242.5 318.1, 230.3 318.1, 200.2 318.3 M257.3 321 C238.3 320.1, 216.7 320.1, 198.3 320.2 M198 320 C195.5 320.4, 197.9 318.3, 195.2 319.5 M198.6 318.5 C198.5 319.7, 197.8 319.8, 197.5 317.2 M196 318 C196 318, 196 318, 196 318 M196 318 C196 318, 196 318, 196 318 M196 318 C198 315.6, 195.9 316.5, 200.2 315.3 M198.1 317.5 C197.1 317.5, 197.5 314.7, 199.9 315.9 M198 316 C198 316, 198 316, 198 316 M198 316 C198 316, 198 316, 198 316"/><text class="sk-t sk-b" x="228" y="304" font-size="20" text-anchor="middle">0.016</text><text class="sk-t" x="228" y="348" font-size="20" text-anchor="middle">cat</text><text class="sk-t sk-b" x="458" y="34" font-size="23" text-anchor="middle">T = 2</text><path class="sk-l0 sk-thick" d="M331.3 318.8 C381.6 320.1, 434.1 320.2, 585.4 320.3 M330.8 320.8 C390.9 318.8, 451.1 318.6, 585.7 320.2"/><path class="sk-f3" d="M346 167.04999999999998L398 167.04999999999998Q404 167.04999999999998 404 173.04999999999998L404 314Q404 320 398 320L346 320Q340 320 340 314L340 173.04999999999998Q340 167.04999999999998 346 167.04999999999998Z"/><path class="sk-l3" d="M346.3 168.8 C354.4 167.4, 366 168.8, 398.5 165.6 M345.1 167.2 C359.6 167.8, 372.7 166.8, 398 167.1 M398 167 C401.4 167.5, 405.1 168.2, 402 171.9 M398.8 166.5 C401.5 165, 406 168.8, 401.9 171.4 M405.5 173.5 C401.4 223.1, 401.2 275.7, 404.3 315.9 M403.8 174 C404.1 205.7, 404.1 238.5, 404.2 314.4 M404 314 C403.9 318.4, 403.2 322, 397.3 318.4 M404.6 312.9 C404.6 319.7, 400.3 321.4, 396.5 319.3 M399.2 319.5 C384.7 320.9, 370.6 319.2, 348.2 319.3 M398.3 320.9 C386.1 319.6, 374.8 320, 346.6 320.4 M346 320 C341.9 320.9, 341.9 318.1, 341.2 314.4 M344.5 318.6 C339.6 318.1, 338.6 318.1, 339.2 313.5 M338.9 312.8 C341 263.9, 337.8 215.9, 337.9 172.5 M340.9 313.9 C337.8 270, 338.9 223.5, 340.4 173.6 M340 173 C338.4 169.1, 343.3 169, 347.3 165.8 M338.6 171.1 C340.8 167.5, 344.5 166, 344.7 167.5 M346 167 C346 167, 346 167, 346 167 M346 167 C346 167, 346 167, 346 167"/><text class="sk-t" x="372" y="155.04999999999998" font-size="20" text-anchor="middle">0.665</text><text class="sk-t" x="372" y="348" font-size="20" text-anchor="middle">dog</text><path class="sk-f3" d="M432 263.65L484 263.65Q490 263.65 490 269.65L490 314Q490 320 484 320L432 320Q426 320 426 314L426 269.65Q426 263.65 432 263.65Z"/><path class="sk-l3" d="M431.1 264.2 C442.2 262.2, 453.6 264.9, 485.9 264.9 M431.5 263 C446.1 264.6, 459.9 263, 484.5 263.4 M484 263.6 C490.1 263.6, 491.4 263.8, 488.4 269.6 M484 262.9 C488.9 263.4, 490.2 266.5, 488.3 267.2 M491.8 270.6 C490.6 280.8, 491 293, 488.7 315.9 M490.8 268.6 C489.5 286.6, 489.7 303.6, 491 313.4 M490 314 C491.9 316.7, 488.8 319.8, 483.4 320.3 M490.5 315.2 C487.9 316.3, 488.4 320.5, 484.7 318.6 M483.7 320.4 C468.7 319.4, 450.5 321.3, 434.1 319.8 M483.7 320.9 C470.6 320.5, 458.9 320, 431.6 320.6 M432 320 C428.4 319, 427.8 316.5, 426 313.9 M431.6 318.7 C426 322.4, 425.5 317.9, 426.7 316.2 M423.9 314 C425.1 301.1, 427.5 287, 424.3 269.6 M425.4 314.5 C425.6 303, 425.6 293.2, 425.9 268.8 M426 269.6 C424.8 266.3, 425.9 261.9, 430.6 264.3 M425 271.4 C426.7 268, 428.8 265.2, 434.2 261.8 M432 263.6 C432 263.6, 432 263.6, 432 263.6 M432 263.6 C432 263.6, 432 263.6, 432 263.6"/><text class="sk-t" x="458" y="251.64999999999998" font-size="20" text-anchor="middle">0.245</text><text class="sk-t" x="458" y="348" font-size="20" text-anchor="middle">wolf</text><path class="sk-f2" d="M518 299.3L570 299.3Q576 299.3 576 305.3L576 314Q576 320 570 320L518 320Q512 320 512 314L512 305.3Q512 299.3 518 299.3Z"/><path class="sk-l2 sk-hatch" d="M515.2 302.1 C515.2 302.1, 515.2 302.1, 515.2 302.1 M515.2 302.1 C515.2 302.1, 515.2 302.1, 515.2 302.1 M513.6 317.5 C520.7 309.7, 524 306.7, 527.8 300 M514.4 315.5 C518.3 311.3, 522.7 307.6, 526.3 301.6 M525.6 317.9 C531.1 312.7, 535.5 307.8, 537.9 301.9 M525.7 317.1 C529.8 312.7, 536 307.3, 537.7 303.5 M535.9 318.5 C538.7 314.2, 545.4 309, 550 301.3 M536.9 317.7 C543.4 311.9, 547.6 306.6, 549.6 302.8 M548.1 317.1 C551.2 313.1, 554.7 309.2, 563.4 303.7 M550.4 316.6 C554.9 313.4, 559.6 307.7, 563.3 302.9 M560.9 316.6 C567 314.2, 569.2 310.6, 571.7 304.5 M561.4 318.1 C564.5 313.3, 568.2 310.5, 572.8 304"/><path class="sk-l2" d="M518.9 297.6 C527.5 301.6, 538.4 297.8, 570.1 301.4 M518.3 299.3 C535.3 299.2, 550.5 298.6, 569.2 298.5 M570 299.3 C572.7 298.3, 577.9 301.8, 575.2 303.3 M568.3 298 C572.7 297.4, 577.8 299.1, 575.2 306.4 M575.1 306.2 C576.4 308.4, 575.3 310.7, 575.9 314.8 M576.3 305 C576.3 307.7, 576.5 310, 576.2 313.9 M576 314 C577.5 317.9, 573.9 319.7, 569.7 319.7 M576.2 315.4 C573.6 319.5, 573.7 318.6, 570.1 322.2 M571 322.1 C550.6 317.9, 533 317.9, 520.1 320.8 M570.7 320.9 C553.4 320, 536.6 319.9, 517.9 320.8 M518 320 C515.5 319.5, 513.8 317.6, 514.1 312.9 M520 318.9 C512.9 320.8, 513.4 317.5, 510.4 316.5 M512.1 313.1 C512.1 312.6, 512.3 309.7, 511.6 305.7 M512.4 313.8 C512.4 311.8, 512.3 309.4, 511.6 305.7 M512 305.3 C511.6 303, 513.9 299, 520.1 299.3 M511.8 305.6 C512.4 301.3, 516.5 301.1, 517 298 M518 299.3 C518 299.3, 518 299.3, 518 299.3 M518 299.3 C518 299.3, 518 299.3, 518 299.3"/><text class="sk-t sk-b" x="544" y="287.3" font-size="20" text-anchor="middle">0.090</text><text class="sk-t" x="544" y="348" font-size="20" text-anchor="middle">cat</text><path class="sk-l0 sk-thick" d="M275.7 191.6 C286.2 190.5, 295.5 188, 323.4 190.3 M276.7 189.2 C291.7 190.1, 307.9 191.1, 321.7 188.9"/><path class="sk-l0" d="M321.4 190.2 C319.2 191.2, 316.9 192.1, 310.3 196.2 M322.4 190.2 C317.8 192.3, 313.7 194.9, 310.9 197"/><path class="sk-l0" d="M322.6 189.7 C319.9 188.3, 317.5 186.9, 310.7 183.7 M321.7 189.9 C318 187.3, 313.6 184.7, 311.1 183.5"/><text class="sk-t sk-cq" x="300" y="380" font-size="20" text-anchor="middle">same scores: 5, 3 and 1</text></svg><figcaption>In short: the same three scores through the softmax twice. At temperature 1 the dog takes 0.867 and the cat almost vanishes at 0.016. At temperature 2 the cat gets 0.090, so the student can see it.</figcaption></figure>

Teacher and student use the same high $$T$$ in training. The student goes back to $$T = 1$$ when it is used.

**What the student feels.** Training follows the slope of the loss for each student score. Call the teacher's scores $$v_i$$ and its soft probabilities $$p_i$$. The loss is the cross-entropy $$C = -\sum_j p_j \ln q_j$$: the student's log-probabilities, weighted by the teacher. We get the slope in three moves.

1. Take the logarithm of Equation 1: $$\ln q_j = z_j / T - \ln \sum_k e^{z_k / T}$$. The second part is the same for every $$j$$, and the $$p_j$$ add up to 1. So $$C = -\sum_j p_j z_j / T + \ln \sum_k e^{z_k / T}$$.
2. Change only $$z_i$$. The first part has the slope $$-p_i / T$$. The slope of a logarithm is one over its content, times the slope of the content. So the second part gives $$\frac{1}{T} e^{z_i / T} / \sum_k e^{z_k / T}$$, which is $$q_i / T$$.
3. Add the two. For a large $$T$$ there is one more step: $$e^{x/T}$$ is close to $$1 + x/T$$. Let both lists of scores have mean 0. Then the bottom of the softmax is close to $$N$$, the number of classes, and $$q_i$$ is close to $$(1 + z_i / T)/N$$. The same holds for $$p_i$$ with $$v_i$$.

$$
\frac{\partial C}{\partial z_i} = \frac{1}{T}\,(q_i - p_i) \approx \frac{1}{N T^2}\,(z_i - v_i)
$$

These are Equations 2 and 4 of the paper. The slope is the student's probability minus the teacher's, divided by $$T$$, so it is 0 when they agree. On the right it is simply "my score minus your score".

Now look at $$T^2$$ at the bottom. Take teacher scores 2, 0 and -2 and student scores 1, 0 and -1. For the first score, the slope is $$-0.2016$$ at $$T = 1$$ and $$-0.00346$$ at $$T = 10$$. The short form on the right gives $$-1/(3 \times 100) = -0.00333$$ there. So at $$T = 10$$ the soft targets push 58 times less.

That matters when the loss also has a part for the hard labels, which keeps its size. The soft part would almost disappear. So the paper multiplies the soft loss by $$T^2$$: $$-0.00346 \times 100 = -0.346$$, the size of an ordinary slope again. The paper describes the full loss in words. As an equation:

$$
L = (1 - \alpha)\,\Big[ - \log q^{(1)}_{\text{right}} \Big] + \alpha \, T^2 \, C
$$

$$q^{(1)}_{\text{right}}$$ is the student's ordinary probability, at $$T = 1$$, for the right class. $$C$$ is the soft loss from above. $$\alpha$$ is a number between 0 and 1 that we choose: the weight of the soft part. In our example, let the first class be right and $$\alpha = 0.5$$. The hard part has the slope $$0.665 - 1 = -0.335$$, and the soft part has $$-0.346$$. The mean of the two is $$-0.340$$, and both parts count.

### Sequence-level distillation: copy the text

> [!PAPER] Kim and Rush (2016), Sequence-Level Knowledge Distillation · §1 · page 2
> [![A paragraph of Kim and Rush, with sequence-level (as opposed to word-level) and trained on a newly generated dataset that is the result of running beam search with the teacher network highlighted](/img/papers/deepseek-r1/p6-kimrush.png)](/img/papers/deepseek-r1/p6-kimrush.png)
>
> **What it says:** for translation, the student can match the teacher at the "sequence-level (as opposed to word-level)". In practice the student is "trained on a newly generated dataset that is the result of running beam search with the teacher network".
>
> **What it means:**
>
> A translation model makes a sentence one word at a time. Beam search is a way to write with it: keep the few best partial sentences at each word, and return the best full one. Word-level distillation applies Hinton's idea at every word: the student matches the teacher's probabilities for each next word. Sequence-level distillation is simpler. The teacher writes whole translations, and the student is trained on them as if they were the correct answers.
>
> This turns distillation into ordinary fine-tuning on a new dataset. The student never sees the teacher's probabilities, only its text. Kim and Rush found that this works well.

> [!DEFINITION] Sequence-level distillation
> The teacher generates complete outputs for many inputs, and the student is fine-tuned on these outputs with the normal next-token loss. The teacher's text replaces the human-written answers. R1's distillation is of this kind, with sampling and a correctness filter in place of beam search.

### The two losses, side by side

Look at one position of a text. Let $$p_T(v)$$ be the teacher's probability that the next token is $$v$$, and $$p_S(v)$$ the student's. Word-level distillation uses the cross-entropy between the two lists:

$$
\mathcal{L}_{\text{word}} = - \sum_{v} p_T(v) \, \log p_S(v)
$$

Sequence-level distillation keeps only the token $$\hat{y}$$ that the teacher actually wrote at that position:

$$
\mathcal{L}_{\text{seq}} = - \log p_S(\hat{y})
$$

The first is the loss $$\mathcal{L}_{\text{WORD-KD}}$$ of §3.1 of Kim and Rush, for one position. The second is one token of the approximation in their §3.2. They write $$q$$ for the teacher and $$p$$ for the student; we write $$p_T$$ and $$p_S$$. (From here on, the letter T in $$p_T$$ means "teacher", not temperature.)

Read them from left to right. The sum runs over every token of the vocabulary. Each term is the teacher's probability for that token times the student's log-probability for it. The second loss has no sum: one token, one log-probability. Both are added up over all positions of the text.

A tiny example. Take a vocabulary of three tokens, A, B and C. The teacher gives (0.7, 0.2, 0.1) and the student gives (0.5, 0.3, 0.2). The word-level loss is

$$
-(0.7 \ln 0.5 + 0.2 \ln 0.3 + 0.1 \ln 0.2) = 0.485 + 0.241 + 0.161 = 0.887
$$

We use the natural logarithm $$\ln$$, so the unit of every loss on this page is the **nat**. A loss of 0 nats means the student was sure of the token. For one written token, a loss of 0.693 nats means that the student gave it a chance of one half.

Suppose the teacher sampled A. The sequence-level loss is $$-\ln 0.5 = 0.693$$. If it had sampled C, the loss would be $$-\ln 0.2 = 1.609$$. If it had sampled B, the loss would be $$-\ln 0.3 = 1.204$$. Now sample many times from the teacher: A comes 70% of the time, B 20% and C 10%. The average sequence-level loss is then $$0.7 \times 0.693 + 0.2 \times 1.204 + 0.1 \times 1.609 = 0.887$$, the word-level loss.

This is no accident. The mean over samples weights each token's loss with the chance that the teacher writes it, and that is the definition of the word-level loss:

$$
\sum_{\hat{y}} p_T(\hat{y}) \, \big[ - \log p_S(\hat{y}) \big] = - \sum_{v} p_T(v) \, \log p_S(v) = \mathcal{L}_{\text{word}}
$$

So a token sampled from the teacher gives a noisy but fair estimate of the word-level loss at that position. Added over a whole sampled answer, it estimates the loss of whole answers, which we meet below.

One limit: in real data almost every long beginning of a text occurs only once. So the student never sees many samples of the same position. It must learn from many similar ones.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_r6_samples"></div><figcaption>Tokens fall from the teacher onto three columns, A, B and C. The frames show the teacher's own probabilities, 0.7, 0.2 and 0.1. After 10 tokens the columns are 7, 1 and 2, and the student's mean loss is 0.927. After 1,000 tokens they are 687, 205 and 108, the columns fill their frames, and the mean loss is 0.897. The word-level loss is 0.887.</figcaption></figure>

### What the student is really asked to do

The cross-entropy of our example was 0.887. Can training bring it to 0? No. Even a perfect student keeps a loss, because the teacher itself is not sure. To see how much, split the student's log-probability with the rule for the logarithm of a quotient: $$\log p_S = \log p_T - \log (p_T / p_S)$$. Put this into the word-level loss, and it falls into two sums:

$$
- \sum_{v} p_T(v) \log p_S(v) = \underbrace{- \sum_{v} p_T(v) \log p_T(v)}_{\text{entropy of the teacher}} + \underbrace{\sum_{v} p_T(v) \log \frac{p_T(v)}{p_S(v)}}_{\text{KL divergence}}
$$

The first sum has no student in it. It is the **entropy**: how unsure the teacher is. Training cannot change it. The second sum is the [KL divergence](/writings/deepseek-the-maths-of-the-grpo-objective#the-kl-term), the distance from the teacher's list to the student's.

The KL divergence is never negative. For every positive $$x$$, $$\ln x$$ is at most $$x - 1$$. Use $$x = p_S / p_T$$ and take the mean with the weights $$p_T$$. The right side becomes $$\sum p_S - \sum p_T = 1 - 1 = 0$$. So minus the KL is at most 0, and it is 0 only when the two lists are equal.

By hand: the teacher (0.7, 0.2, 0.1) has an entropy of $$0.250 + 0.322 + 0.230 = 0.802$$. The KL to the student (0.5, 0.3, 0.2) is 0.085. Together they are 0.887, the loss from above. Lowering the loss and moving the student to the teacher are the same thing, and 0.802 is the floor.

<figure class="fig sketch"><svg viewBox="0 0 600 390" role="img" aria-label="One stacked bar drawn to scale. The lower part is the doubt of the teacher, 0.802. The thin upper part is the distance to the teacher, 0.085. Together they are the loss, 0.887."><path class="sk-f0" d="M200 83.32L342 83.32Q346 83.32 346 87.32L346 352Q346 356 342 356L200 356Q196 356 196 352L196 87.32Q196 83.32 200 83.32Z"/><path class="sk-l0" d="M197.8 81.9 C230.3 84.6, 256.9 84.3, 340.3 81.9 M199.4 83.2 C248.6 84.8, 299.9 84.8, 341.9 82.5 M342 83.3 C343.8 82, 345.7 84.3, 346.5 89 M342.7 83.9 C347.1 82.8, 346.5 84.3, 346.7 89.5 M346 88.8 C347.5 170.4, 347.9 250.7, 345.7 353.6 M345.4 87.4 C343.4 158.8, 344.4 228.8, 346.3 352.7 M346 352 C344.6 354.3, 343.7 355.9, 340.7 358.2 M347.3 352.6 C344.9 353.3, 342.2 357, 339.7 353.7 M342.2 355.5 C291.2 357.9, 236.8 356.1, 202.2 357.3 M341 357 C308 355.4, 272.8 355.8, 201 355.8 M200 356 C198.9 357.8, 198 354.2, 194.3 350.6 M201.5 354.3 C197.8 358.1, 195 355.8, 198.3 353.2 M195.7 353.3 C197.5 262.7, 197.2 177.7, 196.4 88.4 M195.6 351.1 C193.9 253.5, 194.3 156.4, 196.2 87.8 M196 87.3 C196.7 86.3, 197.9 81.7, 201.3 81.3 M196.8 88.9 C197.5 84, 198.1 84.2, 201.6 85.1 M200 83.3 C200 83.3, 200 83.3, 200 83.3 M200 83.3 C200 83.3, 200 83.3, 200 83.3"/><text class="sk-t sk-b" x="271" y="227.8" font-size="24" text-anchor="middle">0.802</text><path class="sk-f3" d="M200 54.41999999999999L342 54.41999999999999Q346 54.41999999999999 346 58.41999999999999L346 79.32Q346 83.32 342 83.32L200 83.32Q196 83.32 196 79.32L196 58.41999999999999Q196 54.41999999999999 200 54.41999999999999Z"/><path class="sk-l3 sk-hatch" d="M198.9 57.6 C198.9 57.6, 198.9 57.6, 198.9 57.6 M198.9 57.6 C198.9 57.6, 198.9 57.6, 198.9 57.6 M199.9 72 C201.4 68.6, 206.4 64.3, 211.5 58.4 M198.7 70.5 C203.1 66.6, 206 61.7, 210.8 58 M202.5 83.1 C205.4 76.8, 211 70.6, 222.2 56 M200.6 81.9 C208.8 71.9, 218.9 62.3, 223.2 56.7 M214.6 84.2 C222.5 73.7, 231.1 64.3, 233.7 58.1 M213.1 83 C222.1 74, 228.6 64.4, 235.8 57.6 M224.8 84 C233.8 76.2, 239.4 64.6, 247.1 55 M226 81 C230.6 77.7, 234.9 72.1, 247.5 57.2 M235.4 82.5 C242.8 76.6, 249.6 71.7, 260.2 59.8 M237.7 83.3 C242.9 77.3, 246.8 71.6, 257.5 58 M247.6 82.3 C255.3 76.7, 261.7 67.6, 271.3 55.6 M249.6 81.8 C254.2 76.7, 259 69.2, 269.4 56.5 M259.8 82.4 C263.9 76.1, 267.8 72.4, 281.9 55.7 M261.2 83 C268.7 73.3, 276 65.4, 281.9 58 M271.5 82.4 C277.2 78.7, 283.1 70.9, 296.3 59 M272 81.2 C280 72.7, 287.6 65.1, 294.9 56.4 M284.4 81.7 C294 74.1, 301.1 63.6, 305 58.1 M284.6 82.4 C290 75.3, 295.8 67.9, 306.1 58.2 M295.1 82.2 C300 74.5, 306.3 70.6, 316.6 56.2 M296.8 82.7 C302.7 77.4, 306.3 71.9, 318.3 57.2 M309.5 83 C314.7 78.3, 320.4 71.1, 331 57.6 M309.4 81.5 C312.3 77, 318 71.4, 330 57 M320.8 84.5 C326.3 74.7, 333.2 67.3, 342 57.7 M320.9 83.1 C328 74.4, 336.1 65.9, 341.6 58.3 M333.1 82.4 C338.3 79.5, 340.1 72, 349.6 61.2 M332.1 82.5 C338.4 75.6, 343.4 69.4, 348.4 62.3"/><path class="sk-l3" d="M199.7 55.2 C229.6 53.1, 255.7 55.2, 342.9 53.9 M200.2 54.8 C255.6 53.9, 312.2 54.9, 342.9 55.3 M342 54.4 C344.8 56.4, 346.3 57.8, 347.3 58.1 M341 54.5 C344.9 52.3, 348.1 57.5, 347.6 59.1 M346.6 57.1 C346.8 65.4, 344.4 74.7, 346.8 81.3 M345 58.9 C346.5 66.5, 345.9 75, 345.9 78.3 M346 79.3 C344.3 82.8, 342.8 83.2, 340.9 84.9 M347 80.1 C344.6 83.9, 346.5 82.5, 344.1 84.7 M343.5 84.6 C311.3 83.8, 281.6 84.8, 202.2 81.2 M342 84.3 C298.7 82.5, 254.3 83.3, 199.1 83.4 M200 83.3 C195.6 81.3, 198 82.6, 196.4 81.3 M199.4 81.8 C198.7 83.8, 196.8 82.7, 196.1 80.8 M197.9 79 C194.1 73, 196.1 69.9, 197.2 56.3 M196.9 79.5 C196.5 71.1, 196.8 63, 195.5 58.5 M196 58.4 C197.5 54.2, 195.5 54.2, 200.4 56.2 M197.7 58.6 C197.2 57.7, 199.8 55.5, 198.4 56.7 M200 54.4 C200 54.4, 200 54.4, 200 54.4 M200 54.4 C200 54.4, 200 54.4, 200 54.4"/><text class="sk-t sk-c3 sk-b" x="366" y="60.41999999999999" font-size="20" text-anchor="start">the distance: 0.085</text><text class="sk-t" x="366" y="86.41999999999999" font-size="19.5" text-anchor="start">training removes this</text><text class="sk-t sk-b" x="366" y="226" font-size="20" text-anchor="start">the teacher's doubt</text><text class="sk-t" x="366" y="252" font-size="19.5" text-anchor="start">this part stays</text><path class="sk-l0" d="M158.9 54.1 C161.1 116.1, 162.4 175.6, 158.4 357.5 M160.4 54.1 C161.6 118.1, 162 182.8, 159.4 356.4"/><path class="sk-l0" d="M151.6 52.9 C154.5 55.2, 160 55.4, 169.2 54.8 M151 55.4 C155.6 55.3, 160.4 55, 169.6 54.7"/><path class="sk-l0" d="M150.3 357.7 C152 356.1, 157.2 357.5, 170.5 354.6 M149.1 356.2 C155.4 356.8, 160.3 355.9, 170 356"/><text class="sk-t sk-b" x="84" y="200" font-size="21" text-anchor="middle">the loss</text><text class="sk-t sk-b" x="84" y="230" font-size="24" text-anchor="middle">0.887</text></svg><figcaption>In short: the loss of 0.887 is a stack of two parts, drawn to scale. The teacher's own doubt, 0.802, always stays. Only the distance from the teacher, 0.085, can be trained away.</figcaption></figure>

This matters when you read a loss curve. A distillation loss that stops at 0.8 may be a perfect copy of an unsure teacher. (The floor holds for the mean over endless samples. With a small fixed set of texts, a student can learn the texts by heart and go below it.)

### From one token to a whole answer

Real answers have thousands of tokens. A model writes them one by one. So the chance of a whole answer $$y$$ to a prompt $$x$$ is a product of the chances of its tokens. The logarithm turns that product into a sum:

$$
\log p_S(y \mid x) = \sum_{t} \log p_S(y_t \mid x, y_{<t})
$$

$$y_t$$ is token $$t$$ of the answer, and $$y_{<t}$$ is all the tokens before it. Three tokens with chances 0.5, 0.25 and 0.8 make an answer with chance $$0.5 \times 0.25 \times 0.8 = 0.1$$. Both sides are $$\ln 0.1 = -2.303$$. So the loss of a whole answer is just the next-token loss, added up over its tokens.

Now treat each whole answer as one "class", as Hinton did with dogs and wolves. Kim and Rush define the sequence-level loss in this way:

$$
\mathcal{L}_{\text{SEQ-KD}} = - \sum_{y} p_T(y \mid x) \, \log p_S(y \mid x)
$$

The sum runs over every possible answer $$y$$. Nobody can compute it: with 100,000 possible tokens, even answers of two tokens are ten billion. So one must take a few texts that stand for all. Kim and Rush take one, the most likely text that beam search finds. Their footnote names the other way: sample from the teacher. R1 samples.

**What the filter changes.** R1's data is not plain samples either. For each prompt the authors sample several answers and keep only the correct ones ([Part 5](r1-reasoning-rl-and-rejection-sampling.md#our-rejection-sampling-run) runs this rejection sampling). Version 1 does not give the sampling temperature for this step; the 0.6 of §3 is for evaluation. So the student copies the teacher's good answers, not its full distribution. That is a choice, and it fits the goal: we want the student to reason well, not to copy R1's mistakes.

The filter has an exact meaning. Suppose we keep every right sample and drop every wrong one. The chance of a kept answer is its old chance, divided by the total chance of all right answers. The division makes the new chances add up to 1:

$$
p_{\text{kept}}(y \mid x) = \frac{p_T(y \mid x)}{\sum_{y' \text{ right}} p_T(y' \mid x)} \quad \text{for a right answer } y, \text{ and 0 for a wrong one}
$$

This is our own step, the definition of a conditional probability. Say a teacher writes three different answers with chances 0.5, 0.3 and 0.2, and the second is wrong. The right ones add up to 0.7. After the filter the chances are $$0.5/0.7 = 0.714$$, 0 and $$0.2/0.7 = 0.286$$.

So a perfect student of the filtered data would be better than its teacher on these prompts: it would never write the wrong answer. A real student is not perfect, and the paper does not say how many answers it kept for each prompt.

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="Word-level distillation trains the student on the teacher's whole probability distribution for the next token. Sequence-level distillation, used by R1, trains it on one text the teacher wrote, so each position has a single target token."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Two ways to copy a teacher</text><text class="t-note" x="20.0" y="52.0" text-anchor="start">Word-level (Hinton et al., 2015)</text><text class="t-muted" x="20.0" y="70.0" text-anchor="start">target = the teacher's whole next-token distribution</text><text class="t-tick" x="20.0" y="94.0" text-anchor="start">after "...ay at the farmers' market." (blank line)</text><text class="t-mono" x="110.0" y="123.0" text-anchor="end">'Wait'</text><g class="mark"><title>'Wait': p = 0.900</title><path class="s1" d="M118,111H294.0Q298.0,111 298.0,115V123Q298.0,127 294.0,127H118Z"/></g><text class="t-val" x="304.0" y="124.0" text-anchor="start">0.900</text><text class="t-mono" x="110.0" y="149.0" text-anchor="end">'Let'</text><g class="mark"><title>'Let': p = 0.074</title><path class="s1" d="M118,137H128.8Q132.8,137 132.8,141V149Q132.8,153 128.8,153H118Z"/></g><text class="t-val" x="138.8" y="150.0" text-anchor="start">0.074</text><text class="t-mono" x="110.0" y="175.0" text-anchor="end">'Hmm'</text><g class="mark"><title>'Hmm': p = 0.011</title><path class="s1" d="M118,163H118.0Q120.2,163 120.2,165.2V176.8Q120.2,179 118.0,179H118Z"/></g><text class="t-val" x="126.2" y="176.0" text-anchor="start">0.011</text><text class="t-mono" x="110.0" y="201.0" text-anchor="end">'But'</text><g class="mark"><title>'But': p = 0.005</title><path class="s1" d="M118,189H118Q120,189 120,191V203Q120,205 118,205H118Z"/></g><text class="t-val" x="125.0" y="202.0" text-anchor="start">0.005</text><text class="t-mono" x="110.0" y="227.0" text-anchor="end">'Hold'</text><g class="mark"><title>'Hold': p = 0.005</title><path class="s1" d="M118,215H118Q120,215 120,217V229Q120,231 118,231H118Z"/></g><text class="t-val" x="125.0" y="228.0" text-anchor="start">0.005</text><text class="t-muted" x="20.0" y="250.0" text-anchor="start">the student matches every bar,</text><text class="t-muted" x="20.0" y="266.0" text-anchor="start">at every position of the text</text><text class="t-note" x="380.0" y="52.0" text-anchor="start">Sequence-level (Kim and Rush, 2016; R1)</text><text class="t-muted" x="380.0" y="70.0" text-anchor="start">target = one text the teacher wrote</text><text class="t-tick" x="380.0" y="94.0" text-anchor="start">the same position in R1-style training data:</text><text class="t-mono" x="470.0" y="123.0" text-anchor="end">'Wait'</text><g class="mark"><title>'Wait': target probability 1</title><path class="s2" d="M478,111H674Q678,111 678,115V123Q678,127 674,127H478Z"/></g><text class="t-val" x="684.0" y="124.0" text-anchor="start">1</text><text class="t-muted" x="380.0" y="160.0" text-anchor="start">The teacher gave 'Wait' p = 0.900; the sampled</text><text class="t-muted" x="380.0" y="176.0" text-anchor="start">text keeps only that token, as a hard label.</text><text class="t-note" x="380.0" y="214.0" text-anchor="start">needs: the teacher's text only</text><text class="t-muted" x="380.0" y="232.0" text-anchor="start">(no logits, any tokenizer, any API)</text><text class="t-muted" x="20.0" y="292.0" text-anchor="start">Left: what a soft-label student sees. Right: what an R1 student sees. Numbers from our run.</text></svg><figcaption>One real position of an answer to a maths problem about ducks, which this page uses below, with R1-Distill-Qwen-1.5B as the teacher, seen both ways. The probabilities are the model's own, at temperature 1. On the left, the teacher's top five next tokens and their probabilities, which a word-level student would match. On the right, the one token that the sampled text keeps, which is all that an R1 student sees.</figcaption></figure>

Why did DeepSeek choose the text and not the probabilities? Three reasons follow from the setup, although the paper does not list them. None of the six students uses R1's tokenizer, so R1's probabilities over its own tokens do not line up with a student's tokens. Storing a full probability list for every token of 800k long answers would be huge, while text is small. The third reason: the 800k samples already existed. They were made for R1's own training.

How huge? R1 uses the vocabulary of DeepSeek-V3, 129,280 tokens. At 2 bytes for each probability, one position needs 258,560 bytes. One token id needs 4. So the full lists take 64,640 times the space of the text. For one answer of 872 tokens, that is 225 million bytes against 3,488.

## The data: 800k samples {§2.3.3}

> [!PAPER] · §2.3.3 · page 11
> [![The end of the Non-Reasoning data paragraph, with approximately 200k training samples and about 800k samples highlighted](/img/papers/deepseek-r1/p6-800k.png)](/img/papers/deepseek-r1/p6-800k.png)
>
> **What it says:** besides about 600k reasoning samples, the authors collect "approximately 200k training samples" for writing, factual questions, self-cognition and translation. R1's stage-3 SFT uses the whole set of "about 800k samples".
>
> **What it means:**
>
> [Part 5](part-5-the-r1-pipeline.md) explains how this set was built. In short: an RL checkpoint of R1 wrote many answers for each reasoning prompt, and only the correct and readable ones were kept. The other 200k come from DeepSeek-V3 and its own fine-tuning data.
>
> The important fact for this part is that the data was made once and used twice. It fine-tunes DeepSeek-V3-Base on the way to R1, and it fine-tunes the six small students. The same text teaches a 671B model and a 1.5B model.

## Distillation: fine-tune small models on R1's answers {§2.4}

<figure class="fig"><svg viewBox="0 0 720 440" role="img" aria-label="Pipeline diagram. DeepSeek-V3-Base goes through cold start SFT and reasoning RL. Rejection sampling from that checkpoint gives about 600k reasoning samples, and the DeepSeek-V3 pipeline adds about 200k others. The 800k samples are used twice: for SFT of a fresh DeepSeek-V3-Base, which becomes DeepSeek-R1 after one more RL stage, and for SFT alone of six smaller open models, four Qwen2.5 models and two Llama models."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Where distillation sits: one data set, used twice</text><rect class="box" x="20.0" y="46.0" width="150.0" height="34.0" rx="6"/><text class="t-note" x="95.0" y="67.5" text-anchor="middle">DeepSeek-V3-Base</text><rect class="box-1" x="206.0" y="46.0" width="130.0" height="34.0" rx="6"/><text class="t-note" x="271.0" y="67.5" text-anchor="middle">cold start SFT</text><rect class="box-1" x="372.0" y="46.0" width="150.0" height="34.0" rx="6"/><text class="t-note" x="447.0" y="67.5" text-anchor="middle">reasoning RL</text><line class="edge" x1="170.0" y1="63.0" x2="202.0" y2="63.0" marker-end="url(#ah)"/><line class="edge" x1="336.0" y1="63.0" x2="368.0" y2="63.0" marker-end="url(#ah)"/><line class="edge" x1="447.0" y1="80.0" x2="447.0" y2="110.0" marker-end="url(#ah)"/><text class="t-muted" x="540.0" y="68.0" text-anchor="start">Part 5 (§2.3)</text><rect class="box" x="20.0" y="114.0" width="150.0" height="34.0" rx="6"/><text class="t-note" x="95.0" y="135.5" text-anchor="middle">DeepSeek-V3 pipeline</text><rect class="box-1" x="372.0" y="114.0" width="150.0" height="34.0" rx="6"/><text class="t-note" x="447.0" y="135.5" text-anchor="middle">rejection sampling</text><text class="t-muted" x="20.0" y="166.0" text-anchor="start">about 200k other samples</text><text class="t-muted" x="372.0" y="166.0" text-anchor="start">about 600k reasoning samples</text><rect class="box-on" x="186.0" y="190.0" width="170.0" height="34.0" rx="6"/><text class="t-note" x="271.0" y="211.5" text-anchor="middle">800k samples</text><line class="edge-on" x1="170.0" y1="131.0" x2="232.0" y2="187.0" marker-end="url(#ah-on)"/><line class="edge-on" x1="372.0" y1="131.0" x2="310.0" y2="187.0" marker-end="url(#ah-on)"/><text class="t-tick" x="366.0" y="212.0" text-anchor="start">§2.3.3</text><rect class="box" x="20.0" y="262.0" width="190.0" height="34.0" rx="6"/><text class="t-note" x="115.0" y="283.5" text-anchor="middle">a fresh DeepSeek-V3-Base</text><rect class="box-1" x="20.0" y="316.0" width="190.0" height="34.0" rx="6"/><text class="t-note" x="115.0" y="337.5" text-anchor="middle">SFT, then RL for all</text><rect class="box-on" x="20.0" y="370.0" width="190.0" height="34.0" rx="6"/><text class="t-note" x="115.0" y="391.5" text-anchor="middle">DeepSeek-R1</text><line class="edge-on" x1="226.0" y1="224.0" x2="130.0" y2="259.0" marker-end="url(#ah-on)"/><line class="edge" x1="115.0" y1="296.0" x2="115.0" y2="313.0" marker-end="url(#ah)"/><line class="edge" x1="115.0" y1="350.0" x2="115.0" y2="367.0" marker-end="url(#ah)"/><rect class="box" x="262.0" y="262.0" width="440.0" height="150.0" rx="10"/><line class="edge-on" x1="316.0" y1="224.0" x2="400.0" y2="259.0" marker-end="url(#ah-on)"/><text class="t-note" x="482.0" y="282.0" text-anchor="middle">six students: SFT only, no RL stage (§2.4)</text><g class="mark"><title>Qwen2.5-Math-1.5B fine-tuned on the 800k samples gives R1-Distill-Qwen-1.5B</title><rect class="box" x="272.0" y="296.0" width="136.0" height="22.0" rx="6"/><text class="t-tick" x="340.0" y="311.5" text-anchor="middle">Qwen2.5-Math-1.5B</text><text class="t-tick" x="340.0" y="333.0" text-anchor="middle">R1-Distill-Qwen-1.5B</text></g><g class="mark"><title>Qwen2.5-Math-7B fine-tuned on the 800k samples gives R1-Distill-Qwen-7B</title><rect class="box" x="414.0" y="296.0" width="136.0" height="22.0" rx="6"/><text class="t-tick" x="482.0" y="311.5" text-anchor="middle">Qwen2.5-Math-7B</text><text class="t-tick" x="482.0" y="333.0" text-anchor="middle">R1-Distill-Qwen-7B</text></g><g class="mark"><title>Qwen2.5-14B fine-tuned on the 800k samples gives R1-Distill-Qwen-14B</title><rect class="box" x="556.0" y="296.0" width="136.0" height="22.0" rx="6"/><text class="t-tick" x="624.0" y="311.5" text-anchor="middle">Qwen2.5-14B</text><text class="t-tick" x="624.0" y="333.0" text-anchor="middle">R1-Distill-Qwen-14B</text></g><g class="mark"><title>Qwen2.5-32B fine-tuned on the 800k samples gives R1-Distill-Qwen-32B</title><rect class="box" x="272.0" y="352.0" width="136.0" height="22.0" rx="6"/><text class="t-tick" x="340.0" y="367.5" text-anchor="middle">Qwen2.5-32B</text><text class="t-tick" x="340.0" y="389.0" text-anchor="middle">R1-Distill-Qwen-32B</text></g><g class="mark"><title>Llama-3.1-8B fine-tuned on the 800k samples gives R1-Distill-Llama-8B</title><rect class="box" x="414.0" y="352.0" width="136.0" height="22.0" rx="6"/><text class="t-tick" x="482.0" y="367.5" text-anchor="middle">Llama-3.1-8B</text><text class="t-tick" x="482.0" y="389.0" text-anchor="middle">R1-Distill-Llama-8B</text></g><g class="mark"><title>Llama-3.3-70B-Instruct fine-tuned on the 800k samples gives R1-Distill-Llama-70B</title><rect class="box" x="556.0" y="352.0" width="136.0" height="22.0" rx="6"/><text class="t-tick" x="624.0" y="367.5" text-anchor="middle">Llama-3.3-70B-Inst.</text><text class="t-tick" x="624.0" y="389.0" text-anchor="middle">R1-Distill-Llama-70B</text></g><text class="t-muted" x="262.0" y="430.0" text-anchor="start">in the box: the base model; below it: the released model</text></svg><figcaption>You are here. In Part 5, the model after reasoning RL writes about 600k filtered answers, and the DeepSeek-V3 pipeline adds about 200k others. This set trains a fresh DeepSeek-V3-Base on the way to R1. Section 2.4 fine-tunes six open models on the same set, with no RL stage.</figcaption></figure>

> [!PAPER] · §2.4 · page 11
> [![The first lines of Section 2.4, with directly fine-tuned open-source models like Qwen, the 800k samples curated with DeepSeek-R1 and this straightforward distillation method significantly enhances the reasoning abilities of smaller highlighted](/img/papers/deepseek-r1/p6-s24-a.png)](/img/papers/deepseek-r1/p6-s24-a.png)
>
> **What it says:** the authors "directly fine-tuned open-source models" like Qwen and Llama "using the 800k samples curated with DeepSeek-R1". They find that "this straightforward distillation method significantly enhances the reasoning abilities of smaller models".
>
> **What it means:**
>
> There is no cold start, no reward and no RL here. The recipe is an ordinary one: take a pretrained model and fine-tune it on examples of the behaviour you want.
>
> Each example is a prompt and an answer. For a maths problem, the answer is R1's full reasoning between the thinking tags, then a short summary with the final result. The student learns to write that whole text, token by token.

> [!PAPER] · §2.4 · page 11
> [![The list of base models, with Qwen2.5-Math-1.5B, Qwen2.5-Math-7B, Qwen2.5-14B, Qwen2.5-32B, Llama-3.1-8B and Llama-3.3-70B-Instruct highlighted, and the reason for Llama-3.3](/img/papers/deepseek-r1/p6-s24-b.png)](/img/papers/deepseek-r1/p6-s24-b.png)
>
> **What it says:** the students are "Qwen2.5-Math-1.5B, Qwen2.5-Math-7B, Qwen2.5-14B, Qwen2.5-32B, Llama-3.1-8B, and Llama-3.3-70B-Instruct". Llama-3.3 was chosen because "its reasoning capability is slightly better than that of Llama-3.1".
>
> **What it means:**
>
> Look at the list closely, because it is not uniform. The two smallest Qwen students are maths specialists: Qwen2.5-Math models were trained on extra maths text before any of this. The 14B and 32B Qwen students are general base models. The 70B Llama student is an instruct model, already fine-tuned to chat, while the 8B Llama is a base model.
>
> So the students start from different places. Keep this in mind when you read Table 5. The 1.5B student had a head start in maths. The 70B student had a head start in following instructions.

> [!PAPER] · §2.4 · page 11
> [![The second paragraph of Section 2.4, with we apply only SFT and do not include an RL stage, could substantially boost model performance and demonstrate the effectiveness of the distillation technique highlighted](/img/papers/deepseek-r1/p6-s24-c.png)](/img/papers/deepseek-r1/p6-s24-c.png)
>
> **What it says:** "we apply only SFT and do not include an RL stage", even though RL "could substantially boost model performance". The goal is to "demonstrate the effectiveness of the distillation technique".
>
> **What it means:**
>
> This is a choice made for science, not for the best scores. If the students also got RL, a reader could not tell which gains came from R1's text and which from the RL. With SFT only, RL on the student is ruled out. But the data also holds about 200k other samples, and the paper does not separate their effect.
>
> The recipe is also simpler than RL: no reward and no sampling during training. It is not free. The 70B student still needs many GPUs.

> [!PAPER] DeepSeek-AI, arXiv v2 (January 2026, long version) · Appendix B.4.3 · page 35
> [![Appendix B.4.3 of the later version, with 2 to 3 epochs, cosine decay learning rate scheduler, one-tenth of its initial value, batch size is 64, Qwen2.5-Math-1.5B and 1 times 10 to the minus 4 highlighted](/img/papers/deepseek-r1/p6-hparams.png)](/img/papers/deepseek-r1/p6-hparams.png)
>
> **What it says:** each base model is fine-tuned "for 2–3 epochs" on the 800k data, with a "cosine decay learning rate scheduler" that ends at "one-tenth of its initial value". The maximum context is 32,768 tokens and the "batch size is 64". The 1.5B student starts at a learning rate of $$1 \times 10^{-4}$$; the 70B student starts at $$2 \times 10^{-5}$$.
>
> **What it means:**
>
> Version 1 of the paper gives none of these numbers; the later long version adds them. They are ordinary fine-tuning settings. A cosine decay lowers the learning rate along a smooth curve, fast in the middle and slow at both ends. Inside each family, the smaller model gets the larger learning rate. The four Qwen students go from $$1 \times 10^{-4}$$ down to $$6 \times 10^{-5}$$. The two Llama students use $$5 \times 10^{-5}$$ and $$2 \times 10^{-5}$$.
>
> A quick count shows the size of the job. With 800k samples and a batch of 64, one epoch is 800,000 / 64 = 12,500 steps. Two to three epochs make 25,000 to 37,500 steps. Each step is one forward and one backward pass, with no sampling.

**The cosine decay, as an equation.** It comes from [Loshchilov and Hutter (2016)](https://arxiv.org/abs/1608.03983), their Equation 5:

$$
\eta(s) = \eta_{\min} + \frac{1}{2}\,(\eta_{\max} - \eta_{\min})\,\big(1 + \cos(\pi s)\big)
$$

$$\eta$$ is the learning rate, $$\eta_{\max}$$ the first value and $$\eta_{\min}$$ the last. $$s$$ is the share of the training that is done, from 0 to 1; the paper writes it as $$T_{cur}/T_i$$. The shape is a choice, and it is easy to check. At $$s = 0$$ the cosine is 1, the bracket is 2, and we get $$\eta_{\max}$$. At $$s = 1$$ the cosine is $$-1$$, the bracket is 0, and we get $$\eta_{\min}$$.

For the 1.5B student, $$\eta_{\max} = 10^{-4}$$ and $$\eta_{\min} = 10^{-5}$$. After a quarter of the training the rate is still $$8.68 \times 10^{-5}$$. Halfway it is $$5.5 \times 10^{-5}$$, and after three quarters $$2.32 \times 10^{-5}$$.

### The loss of distillation, written out

Every step of this SFT uses one loss. It asks the student, at each word of the teacher's answer, "how surprised were you by this word?". We grade the student only on the answer part, not on the question, because the question is given. This is a common choice; the paper does not say if DeepSeek did the same.

$$
\mathcal{L}_{\text{SFT}} = - \frac{1}{N} \sum_{t \in \text{response}} \log p_\theta\left(y_t \mid y_{<t}\right)
$$

Read it from left to right. $$N$$ is the number of response tokens. The sum runs only over positions in the response, the teacher's answer. $$y_t$$ is the token that the teacher wrote at position $$t$$, and $$y_{<t}$$ is everything before it, the prompt included. $$p_\theta$$ is the student's probability, with its weights $$\theta$$. The minus sign turns "high probability" into "low loss".

The paper does not print this loss; it says only "SFT". It is the standard next-token loss, which the [Background page](background-the-road-to-r1.md#how-a-language-model-learns) builds up. It is also the log-probability of a whole answer from the section above, with its sign turned and divided by $$N$$. The division turns a total into a mean for one token, so that texts of different lengths can be compared.

It also changes the weights. Divide each answer by its own $$N$$, and a token of a short answer counts more than one of a long answer. Then the mean over samples is no longer exactly the loss of whole answers from above.

A tiny example: a response of three tokens that the student gives probabilities 0.5, 0.25 and 0.8. The loss is $$-(\ln 0.5 + \ln 0.25 + \ln 0.8)/3 = (0.693 + 1.386 + 0.223)/3 = 0.768$$. The prompt tokens add nothing, however unlikely they are.

> [!DEFINITION] Perplexity
> $$e^{\mathcal{L}}$$, the exponential of the mean loss per token. It is 1 divided by the geometric mean of the chances that the model gave to the tokens of the text. With a perplexity of 2, the mean loss is the same as for guessing the tosses of a fair coin. With $$n$$ equal choices, each has the chance $$1/n$$, the loss is $$\ln n$$, and $$e^{\ln n} = n$$.
>
> It does not count the tokens that the model hesitates between. A token with a chance of 0.01 has a perplexity of 100, even if only two tokens are possible. Our three-token example has a perplexity of $$e^{0.7675} = 2.15$$.

How does a program know which tokens are the response? The usual way is to give every prompt token the label $$-100$$, a number that no real token has. The loss function skips those positions. The student must also predict token $$t+1$$ from position $$t$$, so the labels are shifted by one.

#### Method 1: the loss from scratch

We use a real R1-style example. The distilled 1.5B model solved the first problem of the GSM8K test set, about a farmer's ducks and eggs:

```text
question: Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?
gold answer: 18
generated tokens: 872, finished with end token: True
trace starts: "Okay, so I have this problem about Janet and her ducks. Let me try to break it down step by step. I need to figure out how much money Janet makes every day at the farmers' market. Hmm, let's see.\n\nFirst, the problem says"
trace ends:   "ells for $2. Therefore, the total money she makes per day is:\n\n\\[\n9 \\times 2 = 18\n\\]\n\nThus, Janet makes \\(\\boxed{18}\\) dollars every day at the farmers' market."
```

Then we tokenise it the way SFT does. The prompt comes from the chat template and ends with the thinking tag; the response is the teacher's text plus the end token.

```python
SUFFIX = '\nPlease reason step by step, and put your final answer within \\boxed{}.'


def build_example(tok, question, response):
    """Tokenise one distillation example the way SFT sees it.
    prompt: the chat template up to where the assistant starts (it ends with '<think>\\n' for the R1 template).
    response: the teacher's text plus the end-of-sequence token. Only the response is trained on."""
    msgs = [{'role': 'user', 'content': question + SUFFIX}]
    prompt_ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)   # list of P ids
    if not isinstance(prompt_ids, list):
        prompt_ids = prompt_ids['input_ids']
    response_ids = tok(response + tok.eos_token, add_special_tokens=False)['input_ids']  # list of N ids
    input_ids = prompt_ids + response_ids                                                 # P + N ids
    labels = [-100] * len(prompt_ids) + response_ids                                      # -100 = "no loss here"
    return input_ids, labels, len(prompt_ids)
```

<figure class="fig"><svg viewBox="0 0 720 170" role="img" aria-label="The tokens around the boundary between prompt and response in our real example, with their labels. Prompt tokens get the label minus 100 and add nothing to the loss; response tokens keep their own id."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">One SFT example: the prompt is masked, the response is trained on</text><rect class="box" x="20.0" y="50.0" width="46.0" height="30.0" rx="6"/><text class="t-mono" x="43.0" y="69.5" text-anchor="middle">{}.</text><text class="t-tick" x="43.0" y="100.0" text-anchor="middle">-100</text><rect class="box" x="72.0" y="50.0" width="122.6" height="30.0" rx="6"/><text class="t-mono" x="133.3" y="69.5" text-anchor="middle">&lt;｜Assistant｜&gt;</text><text class="t-tick" x="133.3" y="100.0" text-anchor="middle">-100</text><rect class="box" x="200.6" y="50.0" width="73.4" height="30.0" rx="6"/><text class="t-mono" x="237.3" y="69.5" text-anchor="middle">&lt;think&gt;</text><text class="t-tick" x="237.3" y="100.0" text-anchor="middle">-100</text><rect class="box" x="280.0" y="50.0" width="46.0" height="30.0" rx="6"/><text class="t-mono" x="303.0" y="69.5" text-anchor="middle">\n</text><text class="t-tick" x="303.0" y="100.0" text-anchor="middle">-100</text><rect class="box-on" x="332.0" y="50.0" width="48.8" height="30.0" rx="6"/><text class="t-mono" x="356.4" y="69.5" text-anchor="middle">Okay</text><text class="t-tick" x="356.4" y="100.0" text-anchor="middle">32313</text><rect class="box-on" x="386.8" y="50.0" width="46.0" height="30.0" rx="6"/><text class="t-mono" x="409.8" y="69.5" text-anchor="middle">,</text><text class="t-tick" x="409.8" y="100.0" text-anchor="middle">11</text><rect class="box-on" x="438.8" y="50.0" width="46.0" height="30.0" rx="6"/><text class="t-mono" x="461.8" y="69.5" text-anchor="middle"> so</text><text class="t-tick" x="461.8" y="100.0" text-anchor="middle">773</text><rect class="box-on" x="490.8" y="50.0" width="46.0" height="30.0" rx="6"/><text class="t-mono" x="513.8" y="69.5" text-anchor="middle"> I</text><text class="t-tick" x="513.8" y="100.0" text-anchor="middle">358</text><rect class="box-on" x="542.8" y="50.0" width="57.0" height="30.0" rx="6"/><text class="t-mono" x="571.3" y="69.5" text-anchor="middle"> have</text><text class="t-tick" x="571.3" y="100.0" text-anchor="middle">614</text><text class="t-muted" x="20.0" y="122.0" text-anchor="start">label</text><text class="t-muted" x="20.0" y="148.0" text-anchor="start">Plain boxes: prompt tokens, label -100, no loss.  Outlined boxes: response tokens, label = the token id, trained on.</text></svg><figcaption>The tokens of our real example around the boundary between prompt and response. Prompt tokens carry the label minus 100; response tokens carry their own token id.</figcaption></figure>

```text
tokens: 957 in total, 85 prompt tokens (label -100), 872 response tokens
  position  82  token '<｜Assistant｜>'        label -100
  position  83  token '<think>'              label -100
  position  84  token '\n'                   label -100
  position  85  token 'Okay'                 label 32313
  position  86  token ','                    label 11
  position  87  token ' so'                  label 773
```

Now the loss itself, with the log-softmax written by hand. A model returns one row of scores (logits) for each position. The softmax turns a row into probabilities, and we need their log.

```python
def sft_loss_from_scratch(logits, labels):
    """Method 1. logits: (T, V) floats, one row per position. labels: (T,) ids, -100 where there is no loss.
    The model at position t predicts the token at t + 1, so we shift by one."""
    logits = logits[:-1]                                      # (T-1, V): predictions made at positions 0 .. T-2
    target = labels[1:]                                       # (T-1,):   the tokens at positions 1 .. T-1
    keep = target != -100                                     # (T-1,):   True only on response tokens
    m = logits.max(dim=-1, keepdim=True).values               # (T-1, 1): row maximum, for a stable log-sum-exp
    logsumexp = m + torch.log(torch.exp(logits - m).sum(dim=-1, keepdim=True))   # (T-1, 1)
    logprobs = logits - logsumexp                             # (T-1, V): log-softmax by hand
    picked = logprobs[keep].gather(1, target[keep].unsqueeze(1)).squeeze(1)      # (N,): log p(correct token)
    nll = -picked                                             # (N,): loss of each response token
    return nll.mean(), nll                                    # mean over response tokens only
```

#### Method 2: the same loss from the libraries

The student here is Qwen2.5-Math-1.5B, the base model that became R1-Distill-Qwen-1.5B. We give it the same example three more ways. transformers computes the loss itself when it gets `labels`. PyTorch's `cross_entropy` skips the $$-100$$ labels with `ignore_index`. And TRL's `SFTTrainer`, the trainer most people use for this job, tokenises the prompt and completion, builds its own labels and computes its own loss. Here `dtok` is the distilled model's tokenizer, `bmodel` the base model, `q` the question and `trace` the answer.

The first lines load our saved example. Run them from `code/papers/deepseek-r1`, with the two functions above.

```python
import json, os, torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer
from r1_part6 import BASE, DEV, DISTILL, RESULTS, load

dtok = AutoTokenizer.from_pretrained(DISTILL)
_, bmodel = load(BASE)
with open('results/part6_loss.json') as f:
    example = json.load(f)['trace']
q, trace = example['question'], example['text']

input_ids, labels, P = build_example(dtok, q, trace)
ids, lab = torch.tensor([input_ids], device=DEV), torch.tensor([labels], device=DEV)   # (1, 957) each
with torch.no_grad():
    logits = bmodel(ids).logits[0].float()                           # (957, 151936)
msgs = [{'role': 'user', 'content': q + SUFFIX}]
prompt_text = dtok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)   # for TRL

loss1, nll1 = sft_loss_from_scratch(logits, lab[0])                  # Method 1, our function

# Method 2a: transformers computes the loss itself when we pass labels
loss2 = bmodel(ids, labels=lab).loss.float()
# Method 2b: PyTorch's cross_entropy with ignore_index=-100
loss2b = F.cross_entropy(logits[:-1], lab[0, 1:], ignore_index=-100)
# Method 2c: TRL's SFTTrainer builds the example (tokenise, mask the prompt) and computes the loss
ds = Dataset.from_list([{'prompt': prompt_text, 'completion': trace + dtok.eos_token}])
cfg = SFTConfig(output_dir=os.path.join(RESULTS, '.part6_trl_tmp'), report_to=[], completion_only_loss=True,
                max_length=None, per_device_eval_batch_size=1)
trainer = SFTTrainer(model=bmodel, args=cfg, train_dataset=ds, processing_class=dtok)
ex = trainer.train_dataset[0]
same_ids = list(ex['input_ids']) == input_ids
same_labels = list(ex['labels']) == labels
batch = trainer.data_collator([ex])
loss3 = trainer.compute_loss(bmodel, {k: v.to(DEV) for k, v in batch.items()}).float()
```

```text
logits shape: (957, 151936)
Method 1 (from scratch)        loss = 0.927018  over 872 tokens
Method 2a (model(labels=...))  loss = 0.927019
Method 2b (F.cross_entropy)    loss = 0.927019
Method 2c (TRL SFTTrainer.compute_loss) loss = 0.927019
TRL tokenised example: same input ids as ours: True, same labels (prompt masked): True
largest difference between methods: 1.25e-06  (agree to 1e-5: True)
first 12 response tokens and their loss under the student (nats):
  'Okay':12.07  ',':0.17  ' so':3.67  ' I':4.01  ' have':2.57  ' this':3.09  ' problem':0.67  ' about':3.20  ' Janet':0.93  ' and':1.18  ' her':0.08  ' ducks':0.14
```

All four numbers are 0.927 nats per token. Our function and the libraries differ by $$1.25 \times 10^{-6}$$, which is rounding in 32-bit floats, well inside $$10^{-5}$$. TRL also built exactly our token ids and exactly our labels, with the 85 prompt tokens masked. So the loss of SFT distillation fits in two short functions: build the labels, then take the mean of the negative log-probabilities of the response. Training then follows the slope of this loss to update the student's weights.

<figure class="fig sketch"><svg viewBox="0 0 600 456" role="img" aria-label="One training example of 957 tokens. The 85 prompt tokens give no loss. The first response token, Okay, at position 85, is enlarged: its loss is 12.07. The mean of the 872 response losses is 0.927."><text class="sk-t sk-b" x="14" y="30" font-size="22" text-anchor="start">one training example: 957 tokens</text><text class="sk-t" x="14" y="64" font-size="20" text-anchor="start">prompt: 85 tokens,</text><text class="sk-t sk-cbad sk-b" x="184" y="64" font-size="20" text-anchor="start">no loss here</text><path class="sk-f0" d="M20 78L60 78Q66 78 66 84L66 128Q66 134 60 134L20 134Q14 134 14 128L14 84Q14 78 20 78Z"/><path class="sk-l0" d="M17.8 76.6 C29.9 78.5, 36.1 78.2, 58.3 76.6 M19.4 77.8 C33 78.2, 48.6 78.2, 59.9 77.2 M60 78 C63.1 76.6, 65.7 79.7, 66.5 85.7 M60.7 78.6 C66.4 77.5, 66.5 79.7, 66.7 86.2 M66 85.9 C66.7 99.4, 67.3 111.4, 65.6 130 M65.3 84.1 C64.9 96.3, 66.2 106.9, 66.4 128.9 M66 128 C64.6 131.7, 63.1 133.9, 58.7 136.2 M67.3 128.6 C64.9 130.7, 61.5 135, 57.7 131.7 M60.2 133.5 C46.4 135, 29.2 133.3, 22.2 135.3 M59 135 C50.7 133.8, 40.2 134.2, 21 133.8 M20 134 C17.6 135.8, 16 131.5, 12.3 126.6 M21.5 132.3 C16.5 136.1, 13 133.1, 16.3 129.2 M13.6 129.7 C16.1 111.7, 15.7 100.7, 14.4 85.3 M13.5 126.9 C13.3 111, 13.8 95.7, 14.3 84.6 M14 84 C14.7 81.7, 16.5 76.4, 21.3 76 M14.8 85.6 C15.5 79.3, 16.8 78.8, 21.6 79.7 M20 78 C20 78, 20 78, 20 78 M20 78 C20 78, 20 78, 20 78"/><path class="sk-f1" d="M82 78L574 78Q586 78 586 90L586 122Q586 134 574 134L82 134Q70 134 70 122L70 90Q70 78 82 78Z"/><path class="sk-l1" d="M82.4 78.8 C180.2 76, 279.5 76.4, 573.8 78.5 M81.9 77.6 C264.7 76.6, 446.7 77.2, 574.2 77.6 M574 78 C583.8 76.1, 586 80.7, 586.9 88.5 M573.8 78.4 C580.8 79.2, 584.8 82.7, 587.1 91.4 M586.3 88.1 C584.5 98.2, 585.9 105.8, 584 124 M586.3 90.3 C586.1 97.5, 585.4 103.1, 585 121.9 M586 122 C586.7 128, 580.6 136.1, 572.8 133.7 M587.1 120.5 C587.3 130.3, 581.7 134.1, 573.9 136 M573.4 134.2 C382.9 133.2, 191.2 133.9, 82.9 134.7 M574.2 134.4 C438.1 133.8, 301.2 133.6, 82 134 M82 134 C76.1 133.9, 72 127.9, 71.5 120.1 M80.3 132.4 C74.9 135.3, 69.9 130.9, 68.6 120.8 M68.6 120.5 C70 113.5, 70.8 102.6, 70.8 91.8 M70.2 121.5 C70 112.6, 69.3 104.2, 69.9 89.2 M70 90 C71.1 79.8, 75.6 77.1, 80.6 77.9 M71.2 90.9 C71.4 80.1, 73.1 76.4, 82 77.5 M82 78 C82 78, 82 78, 82 78 M82 78 C82 78, 82 78, 82 78"/><text class="sk-t" x="328" y="112.8" font-size="20" text-anchor="middle">response: 872 tokens</text><path class="sk-f2" d="M76 83L88 83Q91 83 91 86L91 126Q91 129 88 129L76 129Q73 129 73 126L73 86Q73 83 76 83Z"/><path class="sk-l2" d="M75.8 83.4 C79.1 82, 80.1 83.3, 88.6 82.7 M76.1 83.3 C80.7 82.6, 85.9 83.1, 88.5 83.5 M88 83 C90.1 85, 91.3 86.1, 92.3 85.7 M87 83.1 C90.2 80.9, 93.1 85.7, 92.6 86.7 M91.6 84.7 C92 100, 89.6 116.3, 91.8 128 M90 86.5 C91.2 101.2, 90.7 116.8, 90.9 124.9 M91 126 C89.3 128.8, 88.2 128.8, 86.9 130.6 M92 126.8 C89.6 129.9, 91.9 128.2, 90.1 130.3 M88.9 129.8 C85.1 128.5, 82.8 129.1, 77.3 127.7 M88 129.6 C84.8 128.6, 81 129.1, 75.4 129 M76 129 C72.3 127, 75 128.6, 73.4 128 M75.4 127.4 C75.4 129.5, 73.8 128.7, 73.1 127.5 M74.9 125.7 C70.8 114.8, 72.8 106.8, 74.2 83.9 M73.9 126.2 C73.5 110.4, 73.8 94.8, 72.5 86.1 M73 86 C74.5 82.4, 72.2 82.8, 76.4 84.8 M74.7 86.2 C74.2 86, 76.5 84.1, 74.4 85.2 M76 83 C76 83, 76 83, 76 83 M76 83 C76 83, 76 83, 76 83"/><path class="sk-l2 sk-dash" d="M71.4 131.6 C98.4 154.3, 125.9 172, 199.9 228.1 M73.6 131.6 C100.8 152.3, 128.8 172.7, 201.1 226.6"/><path class="sk-l2 sk-dash" d="M91.6 131.4 C190.3 150.6, 289.5 169.4, 583.7 226.1 M91.4 132.4 C206.9 152.5, 322.7 174.5, 583.8 226.1"/><path class="sk-f2" d="M212 228L574 228Q586 228 586 240L586 328Q586 340 574 340L212 340Q200 340 200 328L200 240Q200 228 212 228Z"/><path class="sk-l2" d="M212.2 229.1 C283.1 229.7, 356.3 230.6, 574.3 227.1 M211.5 228.1 C304.9 228, 397.5 227.4, 574 228 M574 228 C581.4 228.5, 587.1 231.1, 584 238.8 M574.8 227.4 C581.5 226, 588 231.8, 583.9 238.3 M587.5 240.4 C583.8 271.2, 583.6 304.8, 586.3 329.9 M585.8 241 C586.3 260.4, 586.3 280.9, 586.2 328.4 M586 328 C585.9 336.4, 583.2 342, 573.3 338.4 M586.6 326.9 C586.6 337.7, 580.3 341.4, 572.5 339.3 M574.8 339.7 C472.5 340.8, 370.4 339.7, 213.4 339.6 M574.2 340.6 C495.7 340.3, 417.6 340.5, 212.4 340.3 M212 340 C203.9 340.9, 201.9 336.1, 201.2 328.4 M210.5 338.6 C201.6 338.1, 198.6 336.1, 199.2 327.5 M198.9 326.8 C201.2 296, 197.9 266, 197.9 239.4 M200.9 327.9 C198.5 300.9, 199.6 271.4, 200.4 240.5 M200 240 C198.4 232.1, 205.3 229.9, 213.3 226.7 M198.6 238 C200.8 230.4, 206.5 226.9, 210.7 228.4 M212 228 C212 228, 212 228, 212 228 M212 228 C212 228, 212 228, 212 228"/><text class="sk-t sk-b" x="393" y="265.2" font-size="20" text-anchor="middle">first response token: "Okay"</text><text class="sk-t" x="393" y="290.8" font-size="20" text-anchor="middle">position 85, loss = −log(its chance)</text><text class="sk-t" x="393" y="316.4" font-size="20" text-anchor="middle">= 12.07</text><text class="sk-t sk-cq" x="14" y="278" font-size="20" text-anchor="start">zoom in on</text><text class="sk-t sk-cq" x="14" y="304" font-size="20" text-anchor="start">the first one</text><path class="sk-l0" d="M135.1 284.6 C147 282.6, 159.2 285.2, 193.9 285.2 M135.5 283.4 C151.2 284.9, 166.1 283.4, 192.5 283.8"/><path class="sk-l0" d="M191.2 283.8 C190.3 284.7, 186.8 287.4, 180.4 290.5 M192 284.3 C188.3 286.1, 185.4 288.1, 181.2 290.5"/><path class="sk-l0" d="M192.3 283.4 C189.5 283.1, 187.4 280.5, 180.9 278 M192.1 284 C188.6 282, 184.6 279.6, 180.6 277"/><path class="sk-l0 sk-thick" d="M392.7 345.6 C383.2 352, 372.8 356.7, 341.4 380.3 M393.7 343.2 C374.6 356.3, 356.9 369.5, 339.7 378.9"/><path class="sk-l0" d="M339.4 380.2 C340.5 377.6, 341.6 374.7, 344.9 367.7 M340.4 380.2 C341.8 375.7, 343.7 371.5, 345.5 368.5"/><path class="sk-l0" d="M340.6 379.7 C342.7 379.4, 345.2 379.2, 352.9 379.7 M339.7 379.9 C345.3 379.5, 350.2 379.1, 353.2 379.5"/><path class="sk-f3" d="M112 384L488 384Q500 384 500 396L500 432Q500 444 488 444L112 444Q100 444 100 432L100 396Q100 384 112 384Z"/><path class="sk-l3 sk-hatch" d="M103.3 386.6 C103.3 386.6, 103.3 386.6, 103.3 386.6 M103.3 386.6 C103.3 386.6, 103.3 386.6, 103.3 386.6 M101.5 402.7 C108.9 396.7, 109.5 391.5, 115.9 385.7 M102.2 400.6 C106.6 397.2, 108.4 394.6, 114.2 387.8 M104.7 416.1 C107.8 406.6, 116.3 399.6, 127.4 389.1 M102.9 413.9 C108.3 406.3, 114.7 399.1, 126.7 387.8 M103.8 429.9 C116.6 411.2, 130.8 394.5, 138.7 385.6 M103.2 427.7 C115.6 414.4, 127.4 402, 139.5 386.6 M102.1 439.6 C119.3 428.1, 129.1 411.1, 151.4 386.6 M102.8 440.4 C114.5 431.6, 123.4 419.1, 150.7 386.3 M117.6 442.8 C127.4 427.9, 137 415.9, 162.4 388.2 M115.8 441.5 C133.7 421, 151.5 399.7, 163.4 387.4 M126.7 439.9 C145.8 420.6, 160 399.7, 173.8 388.6 M127.6 441.9 C142.6 424.6, 156.2 408.5, 174.8 387.8 M139.1 443.1 C151.8 430.1, 161 417.7, 185.2 387.8 M139.4 442.2 C155.4 422.2, 174.4 401, 185.3 386.2 M151.5 442.2 C165.1 425.5, 181.4 407.7, 200.1 387.5 M151.2 442 C163 426.5, 176 410.7, 198.2 387 M163.8 441.8 C174.3 429.7, 184.3 419.9, 209.7 385.6 M162.9 440.3 C177.6 422.4, 194 404.2, 211.1 385.9 M173.7 442.1 C187.2 425.6, 204.8 407, 224.3 386 M176.1 441.9 C192.8 422.3, 208.8 402.7, 222.9 386.4 M186.5 442.9 C205.4 420.8, 221.2 401.9, 232.7 387.3 M186.5 440.7 C201.9 423.7, 217 406.1, 233.7 386.4 M199.9 442.4 C218.6 419.5, 232.6 398.6, 246.5 388 M198 441.8 C215.7 422.5, 234.3 402.2, 245.4 388 M212.6 442.7 C223.2 427.2, 239.8 409.3, 258 385.5 M211.7 441.4 C220.6 430.1, 231.2 418.5, 257.4 387.6 M223.5 443.3 C240.7 419.4, 257.9 397.4, 268 385.2 M223.7 442.2 C236.6 425.3, 250.9 407.9, 270.7 387.7 M235.6 442.8 C244.1 427.6, 254.4 416.4, 283 386.1 M235.5 441.4 C248.9 427.1, 260.4 411.7, 281.4 386.4 M245.4 441.1 C263.5 423, 280.3 402.3, 293.9 386.1 M246.6 440.5 C262.3 423, 276.4 404.2, 294.3 385.9 M256.7 440.6 C275.2 419.6, 293.3 402.1, 305.7 388.5 M257.6 442 C268.9 427.5, 282.5 414.1, 305.6 386.7 M268.9 440.8 C281 430.3, 291.1 416.2, 315.8 389.3 M269.7 441.1 C287.4 420.7, 303.8 400.8, 318.4 387.9 M283.4 442.5 C297.5 424.5, 313.4 405.8, 329 385.5 M282.7 442.4 C294.2 429.9, 304.3 417.1, 329.7 386.9 M295.6 443 C310.1 423.4, 326.7 403.5, 341.7 388 M295 440.6 C310.4 421.2, 326.9 403.7, 341.5 387.8 M305.2 440.8 C323.1 420.7, 342.3 401.6, 351.8 385.6 M306 441.7 C315.1 430.8, 324.3 420.2, 353.5 385.8 M318.8 442.1 C333.3 425.1, 350.7 403.5, 364.1 385.4 M318.8 440.5 C333 423.9, 346.9 407.9, 364.7 387 M328.7 439.9 C345.1 427.6, 357 412.4, 375 389.2 M329.2 441.7 C345.6 424.4, 359.6 406.8, 376 388.4 M341 443.4 C352.2 429.9, 364 415.3, 389.9 386 M341.5 441.2 C356.4 426.2, 370.6 409.6, 388.2 386.6 M355.1 443.2 C367.7 422, 383.7 404.7, 400.3 385.2 M354.9 441.8 C371.2 420.8, 388.5 400.5, 401.6 386.2 M365.1 441.3 C383.9 418.7, 400.8 395.8, 414.3 386.7 M365.8 441.3 C382.7 421.8, 400 402.8, 414 386.4 M378.4 442.4 C393.8 422.3, 407.7 406, 423.8 388.7 M377.3 440.1 C394.9 420.2, 413 400.2, 425.6 387.5 M387.9 439.2 C410.5 421.1, 425.8 399.1, 436.6 387.5 M389.9 440.7 C401.2 427.2, 414.1 413.3, 436.7 387.7 M403.3 443.2 C415.9 422.2, 432.2 403.7, 448.3 389 M400.4 440.6 C418.5 421.2, 435.5 401.4, 448.4 387.4 M413.3 440.5 C425.2 429.2, 437.4 415.8, 459.5 387.9 M412.6 441.6 C430 422, 448.4 403.7, 460 386.5 M426.8 439.5 C438.5 431.9, 446.9 419, 470.5 388.1 M426 441.8 C443.5 420.4, 461.9 401, 471.8 386.8 M438.9 440 C449 426.2, 462 412.7, 485.2 386 M438.4 441.1 C455.8 419.7, 473.1 401, 483.9 386.9 M449.8 441.9 C466.7 421.7, 488.9 399.8, 496.4 386.5 M450.5 441.9 C465.1 424.8, 479.5 405.7, 496.1 386.9 M462.3 439.9 C472 429.2, 478.3 420, 503.4 391.7 M461.1 441.4 C468 432.4, 477.9 421, 503.3 393.2 M472.8 442.1 C485.3 430.5, 493.1 417.3, 502.9 405.5 M472.8 441.8 C480.9 433.2, 488.9 422.5, 502.8 406.9 M484 441.7 C487.9 435.1, 492.3 429.9, 501.9 420.8 M485.6 441.2 C491.9 435.2, 496.7 427.3, 502.4 420.9"/><path class="sk-l3" d="M111.4 384.9 C187 387.7, 261.7 386.4, 486.8 385.2 M112 384.2 C197.2 384.6, 283.2 385, 487.6 384 M488 384 C495 384.8, 498.9 388, 501.1 395.5 M486.5 386 C496.8 385.7, 498.2 385.9, 501.5 398.3 M499.6 396.7 C498.5 408.3, 499.6 424.8, 500.5 433.7 M499 396.2 C500 404.4, 501.5 414.4, 500.3 431.2 M500 432 C498.3 440.6, 498 445.9, 488.3 444.3 M499.5 431.6 C499.4 439.5, 496.5 443, 488.9 442.8 M489.2 445.3 C385.5 445.5, 283.1 445.6, 113.3 443.3 M487.9 444.5 C378.8 446.5, 268 446.4, 111.7 443.6 M112 444 C103.8 442.6, 101.7 440.2, 100.6 432.7 M110.9 443.2 C105 446, 101 438.5, 100.4 432.8 M99.7 431.5 C99.6 424.6, 101.6 414.7, 101 395 M100 432.5 C100.6 417.2, 98.9 404.1, 99.1 396.9 M100 396 C101.7 388.1, 104.6 382.8, 114.1 384.8 M102 397.1 C99.7 387.1, 103.1 383.9, 113.2 386.4 M112 384 C112 384, 112 384, 112 384 M112 384 C112 384, 112 384, 112 384"/><text class="sk-t sk-b" x="300" y="420.8" font-size="20" text-anchor="middle">mean of the 872 losses: 0.927</text></svg><figcaption>In short: one training example has 957 tokens, and the 85 prompt tokens give no loss. Each of the 872 response tokens gives one loss, such as 12.07 for "Okay", the first of them. Their mean is 0.927.</figcaption></figure>

The per-token losses are worth a look. The base model gives the first word, "Okay", a loss of 12.07 nats: it almost never goes on like that after this prompt.

The prompt may add to its surprise. We used the distilled model's tokenizer, and some of its ids mean something else to the base model. Id 151648 is `<think>` here, but `<|box_start|>` in the base tokenizer. We did not measure that effect.

A few tokens later, " her" and " ducks" cost under 0.15 nats, because the question already said them. Distillation must teach the student the first kind of token, the voice and habits of R1. The second kind it already knows.

[![Terminal output of r1_part6.py: the trace, the mask, the four losses and the base against distilled comparison](/img/papers/deepseek-r1/part6_loss-run.png)](/img/papers/deepseek-r1/part6_loss-run.png)

> [!TAKEAWAYS] Key takeaways
> - Distillation trains a small student on the outputs of a large teacher. R1 is the teacher, and six open models are the students.
> - Hinton et al. (2015) let the student match the teacher's probabilities, softened by a temperature. The slope of that loss shrinks like $$1/T^2$$, so they multiply it by $$T^2$$.
> - R1's form is sequence-level distillation (Kim and Rush, 2016): the student learns R1's text, not its probabilities. At a fixed position, a token sampled from the teacher gives the word-level loss on average.
> - The word-level loss is the teacher's entropy plus the KL divergence. Training can remove only the KL part.
> - Keeping only right answers changes the target: the student copies the teacher's right answers, not the whole teacher.
> - R1's recipe is plain SFT on purpose: the 800k samples of R1's stage 3, and no RL stage. The later version adds 2 to 3 epochs, batch 64 and a cosine decay from 1e-4 for the 1.5B.
> - Only the response tokens count; prompt tokens get the label -100. Our from-scratch loss matched transformers, PyTorch and TRL to $$1.25 \times 10^{-6}$$.

**Next:** [The distilled models, tested](r1-distilled-models-tested.md): Table 5 row by row, why the copy works, and distillation against RL.

