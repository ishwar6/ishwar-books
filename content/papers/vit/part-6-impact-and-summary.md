---
title: "After ViT: Less Data, More Tasks, Bigger Models"
description: "The conclusion of the paper names three challenges, and its huge dataset is a fourth. We follow DeiT, Swin and ViT-22B through these doors and work one key equation of each by hand."
part: 6.1
covers: "§5, and DeiT, AugReg, Swin and ViT-22B"
date: 2027-01-02
tags: [vit, vision-transformer, deit, swin, scaling]
---

A cook publishes a recipe with two honest notes at the bottom. "I only tried it for dinner. And you need a very large garden." Soon other cooks write back. One makes it with a small garden. One serves it for breakfast. One cooks it for a whole city.

The ViT paper ends in the same way. It says what worked, and then it names what is missing. This page reads that ending, and then the letters that came back. Part 6 has two more pages: [learning without labels](vit-learning-without-labels.md), and [the limits, with the whole paper on one page](vit-limits-and-the-paper-on-one-page.md).

## What the paper claims at the end {§5}

> [!PAPER] · §5 · page 9
> [![The conclusion, first half: no image-specific inductive biases](/img/papers/vit/p6-conclusion-1.png)](/img/papers/vit/p6-conclusion-1.png)
> [![The conclusion, second half: simple, scalable, cheap to pre-train](/img/papers/vit/p6-conclusion-2.png)](/img/papers/vit/p6-conclusion-2.png)
>
> **What it says:** "we do not introduce image-specific inductive biases into the architecture apart from the initial patch extraction step". This "simple, yet scalable, strategy works surprisingly well when coupled with pre-training on large datasets".
>
> **What it means:**
>
> The claim has a condition in it: "when coupled with". The design alone does not win. The design together with a lot of data does. [The data experiment](vit-how-much-data.md) showed both sides of that.
>
> The words "apart from" are careful too. Cutting into patches does use one fact about pictures: near pixels belong together. Some of the fine-tuning does as well, when it stretches the position map in two dimensions.

> [!PAPER] · §5 · page 9
> [![The three challenges that remain](/img/papers/vit/p6-challenges.png)](/img/papers/vit/p6-challenges.png)
>
> **What it says:** "many challenges remain". One is "detection and segmentation". Another is "self-supervised pre-training", where there is "still large gap". Finally, "further scaling of ViT would likely lead to improved performance".
>
> **What it means:**
>
> Three open doors: other tasks, learning without labels, and larger models. There is a fourth that the paper does not list. The best results needed 303 million pictures that nobody outside Google could use.

<figure class="fig sketch"><svg viewBox="0 0 600 320" role="img" aria-label="Four open doors. Less data: DeiT. Many things in one picture: Swin. No labels: BEiT, MAE, DINO and CLIP. Larger: ViT-22B."><path class="sk-f0" d="M28 70L128 70Q130 70 130 72L130 236Q130 238 128 238L28 238Q26 238 26 236L26 72Q26 70 28 70Z"/><path class="sk-l0" d="M25.8 68.6 C49.9 70.9, 68.1 70.6, 126.3 68.6 M27.4 69.8 C61.9 71, 98.6 71, 127.9 69.2 M128 70 C128.4 68.6, 129.7 70.3, 130.5 73.7 M128.7 70.6 C131.8 69.5, 130.5 70.3, 130.7 74.2 M130 73.9 C131.3 124.4, 131.9 173.4, 129.6 238 M129.3 72.1 C127.7 116.5, 129 159.3, 130.4 236.9 M130 236 C128.6 237, 128.4 237.9, 126.7 240.2 M131.3 236.6 C128.9 236, 126.8 239, 125.7 235.7 M128.2 237.5 C92.5 239.5, 53.4 237.8, 30.2 239.3 M127 239 C104.2 237.6, 79.2 238, 29 237.8 M28 238 C28.3 239.8, 28 236.8, 24.3 234.6 M29.5 236.3 C27.2 240.1, 25 238.4, 28.3 237.2 M25.6 237.7 C28 179.8, 27.6 129, 26.4 73.3 M25.5 234.9 C24.3 174.6, 24.7 114.9, 26.3 72.6 M26 72 C26.7 72.4, 27.2 68.4, 29.3 68 M26.8 73.6 C27.5 70, 27.5 70.8, 29.6 71.7 M28 70 C28 70, 28 70, 28 70 M28 70 C28 70, 28 70, 28 70"/><path class="sk-f1" d="M26 70L92 88L92 256L26 238Z"/><path class="sk-l1" d="M26.9 71.9 C38.7 72.3, 54.2 76.8, 91.6 89.3 M25.8 69 C50.8 75.7, 74.4 84, 92.4 86.9 M90.1 88 C89.1 144.9, 90.8 203.2, 93.2 254.9 M91.3 88.7 C92 146.5, 90 203.8, 92.3 255.8 M90.3 256.3 C68.8 251.4, 49.9 245.2, 26.8 236.6 M91.4 255.8 C78.9 251.2, 64.2 249.5, 26.6 237.3 M26.3 237.7 C24.3 190.5, 22.3 138.4, 24.6 70.4 M26.8 239.1 C27 185.6, 27.1 133.6, 26.6 71"/><circle class="sk-f0" cx="80" cy="172" r="4.5"/><path class="sk-l0" d="M80.2 167.7 C81 167.9, 82.9 168.1, 83.8 168.8 C84.6 169.5, 85.4 170.9, 85.3 172 C85.2 173.1, 83.8 174.4, 83.1 175.2 C82.4 175.9, 82.1 176.2, 81.1 176.5 C80.1 176.8, 77.9 177.2, 77.1 176.8 C76.3 176.5, 76.2 175.4, 76.2 174.4 C76.2 173.4, 76.6 172.1, 76.9 171 C77.1 169.9, 76.8 168.6, 77.7 168 C78.7 167.5, 81.5 167.8, 82.4 167.8 C83.2 167.7, 83.1 167.3, 82.9 167.4 M82 168.5 C83 169.1, 83.9 169.6, 84.3 170.2 C84.7 170.9, 84.9 171.4, 84.5 172.3 C84.2 173.1, 83 174.8, 82.3 175.3 C81.6 175.7, 80.9 174.9, 80.3 175.2 C79.7 175.4, 79.1 176.7, 78.7 176.7 C78.2 176.6, 78.3 175.8, 77.5 174.9 C76.8 174.1, 74.6 172.6, 74.4 171.6 C74.2 170.6, 75.1 169.4, 76.3 168.8 C77.5 168.1, 81 167.8, 81.7 167.9 C82.5 167.9, 81.1 169.1, 80.9 168.9"/><text class="sk-t sk-b" x="80" y="26" font-size="20" text-anchor="middle">less</text><text class="sk-t sk-b" x="80" y="51.6" font-size="20" text-anchor="middle">data</text><text class="sk-t sk-c1 sk-b" x="80" y="290.8" font-size="20" text-anchor="middle">DeiT</text><path class="sk-f0" d="M176 70L276 70Q278 70 278 72L278 236Q278 238 276 238L176 238Q174 238 174 236L174 72Q174 70 176 70Z"/><path class="sk-l0" d="M174.4 69.6 C194.7 73.1, 216.4 72.1, 273.9 72.1 M176.6 69.6 C196.7 70, 218.6 70.3, 275.1 70.6 M276 70 C275.8 71.5, 278.6 71.8, 279.7 72.8 M274.1 69.9 C279 69.6, 278.4 68.4, 280 71.9 M278.9 71.2 C274.3 118.8, 277 170.9, 277.1 238 M278 72.6 C277.1 125.7, 278.9 179.7, 278.7 236.2 M278 236 C278.3 236.5, 279.4 240, 275 237 M278.9 234.7 C278.9 235.8, 276.3 236.2, 275.2 238.7 M275.9 240.1 C251 236, 229.4 236.1, 178.2 236.3 M275.3 239 C242.5 238.1, 207 238.1, 176.3 238.2 M176 238 C173.5 238.4, 175.9 236.3, 173.2 237.5 M176.6 236.5 C176.5 237.7, 175.8 237.8, 175.5 235.2 M174.9 236.8 C176.2 202, 175 163.4, 175.6 70.4 M173.4 236.8 C175.7 187.1, 174.8 137.5, 173 73 M174 72 C176 69.6, 173.9 70.5, 178.2 69.3 M176.1 71.5 C175.1 71.5, 175.5 68.7, 177.9 69.9 M176 70 C176 70, 176 70, 176 70 M176 70 C176 70, 176 70, 176 70"/><path class="sk-f2" d="M174 70L240 88L240 256L174 238Z"/><path class="sk-l2" d="M175.6 68.5 C187.9 74.3, 202.6 78.1, 239.2 88.3 M175 71 C190.3 74.6, 205.9 78.6, 239.6 88.3 M241 88.8 C242.1 155.6, 241.7 222, 239.2 254.3 M239.2 87.1 C239.5 147.8, 238.7 206.7, 240.5 255.9 M239.5 257.8 C214.5 252.1, 192.3 243.2, 174.2 237.5 M239.6 256.5 C217 250.3, 196.8 243.2, 174.4 238.5 M174.1 239 C176.1 177.5, 172.7 120.9, 172.4 68.6 M174.4 239.1 C171.7 205, 171.2 170.4, 174.9 71"/><circle class="sk-f0" cx="228" cy="172" r="4.5"/><path class="sk-l0" d="M229.4 168.8 C230.4 169, 231.7 168.7, 232.1 169.5 C232.5 170.2, 231.9 172.5, 231.6 173.4 C231.4 174.2, 231.3 174.1, 230.7 174.6 C230 175.1, 228.6 176.5, 227.8 176.5 C227 176.6, 226.5 175.8, 225.9 175.1 C225.2 174.4, 223.9 173.5, 223.7 172.4 C223.5 171.4, 224.1 169.4, 224.5 168.6 C225 167.8, 225.3 167.5, 226.3 167.6 C227.3 167.7, 229.9 168.7, 230.6 169 C231.2 169.3, 230.4 169.5, 230.3 169.3 M227.8 167.9 C228.8 167.6, 229.7 166.5, 230.3 167 C231 167.5, 231.1 170.2, 231.5 170.9 C231.9 171.7, 232.7 171.1, 232.5 171.6 C232.4 172.1, 231.1 173.1, 230.6 174 C230.1 174.8, 230.1 176.4, 229.5 176.5 C228.9 176.5, 227.8 175, 226.7 174.2 C225.7 173.3, 223.8 171.9, 223.4 171.4 C222.9 171, 223.3 172, 224 171.4 C224.7 170.8, 226.9 168.6, 227.5 168 C228 167.5, 227.6 168.1, 227.5 168.3"/><text class="sk-t sk-b" x="228" y="26" font-size="20" text-anchor="middle">many things</text><text class="sk-t sk-b" x="228" y="51.6" font-size="20" text-anchor="middle">at once</text><text class="sk-t sk-c2 sk-b" x="228" y="290.8" font-size="20" text-anchor="middle">Swin</text><path class="sk-f0" d="M324 70L424 70Q426 70 426 72L426 236Q426 238 424 238L324 238Q322 238 322 236L322 72Q322 70 324 70Z"/><path class="sk-l0" d="M323.1 70.6 C343.8 68.2, 364.8 70.8, 425.9 71.2 M323.5 69.4 C351.4 71.1, 378.6 69.6, 424.5 69.8 M424 70 C427.5 70, 427.4 68.8, 424.4 72 M424 69.2 C426.2 69.7, 426.2 71.5, 424.3 69.6 M427.8 73 C425.9 117.5, 426.4 164, 424.7 237.9 M426.8 71 C426.5 135, 426.6 197.9, 427 235.4 M426 236 C427.9 236.1, 426.1 237.8, 423.4 238.3 M426.5 237.2 C423.9 235.6, 425.8 238.5, 424.7 236.6 M423.7 238.4 C394 236.9, 361.1 238.7, 326.1 237.8 M423.7 238.9 C398.6 238.7, 374.9 238.1, 323.6 238.6 M324 238 C323.1 237, 323.8 235.8, 322 235.9 M323.6 236.7 C320.7 240.4, 321.5 237.2, 322.7 238.2 M319.9 236 C320.1 186.9, 322.5 136.6, 320.3 71.9 M321.4 236.5 C320.6 197.5, 320.6 160.1, 321.9 71.2 M322 72 C320.8 71.3, 320.5 68.2, 322.6 70.6 M321 73.7 C322.7 73, 323.4 71.6, 326.2 68.2 M324 70 C324 70, 324 70, 324 70 M324 70 C324 70, 324 70, 324 70"/><path class="sk-f3" d="M322 70L388 88L388 256L322 238Z"/><path class="sk-l3" d="M319.8 69.4 C336.7 71.9, 346.2 79.3, 386.8 87.4 M321.9 70.8 C340.8 76.6, 361.6 82.1, 389 87.5 M387.5 89.7 C390.7 128.3, 388.2 169.3, 389.6 258 M387.1 87.8 C387.1 149.1, 387.5 207.5, 388.8 255.9 M388.8 254.9 C373.8 252, 357.2 248.5, 321.7 238.4 M387.8 257.1 C370.5 252.6, 353.5 248, 322.2 237.5 M321.9 235.9 C323.5 202.5, 323.2 166.2, 320.1 71.2 M322.1 239.1 C323 188.7, 322 140.1, 321.1 70.9"/><circle class="sk-f0" cx="376" cy="172" r="4.5"/><path class="sk-l0" d="M374 166.9 C374.9 166.5, 376.3 168.3, 377.2 168.8 C378.2 169.4, 379.1 169.5, 379.7 170.2 C380.3 170.8, 380.9 171.8, 380.8 172.7 C380.6 173.7, 379.6 175.3, 378.9 175.8 C378.2 176.3, 377.5 175.8, 376.5 175.6 C375.6 175.4, 374.1 175.3, 373.1 174.8 C372.2 174.3, 371.4 173.6, 371.1 172.7 C370.8 171.8, 370.6 170.1, 371.1 169.5 C371.7 168.8, 373.5 169.2, 374.3 168.8 C375 168.3, 375.6 167, 375.6 166.9 M378.2 166.3 C379.3 166.7, 379.9 168.7, 380.2 169.4 C380.4 170.2, 379.5 169.7, 379.6 170.8 C379.7 171.8, 381.2 175, 380.7 175.7 C380.2 176.4, 378 175.2, 376.6 175.2 C375.3 175.1, 373.1 175.9, 372.6 175.5 C372 175.2, 373.3 174, 373.3 173.1 C373.3 172.1, 372.5 170.8, 372.8 169.8 C373 168.8, 374.2 167.4, 375 167 C375.9 166.6, 377.2 167.4, 377.8 167.4 C378.4 167.3, 378.6 166.8, 378.6 166.8"/><text class="sk-t sk-b" x="376" y="26" font-size="20" text-anchor="middle">no</text><text class="sk-t sk-b" x="376" y="51.6" font-size="20" text-anchor="middle">labels</text><text class="sk-t sk-c3 sk-b" x="376" y="278" font-size="20" text-anchor="middle">BEiT, MAE,</text><text class="sk-t sk-c3 sk-b" x="376" y="303.6" font-size="20" text-anchor="middle">DINO, CLIP</text><path class="sk-f0" d="M472 70L572 70Q574 70 574 72L574 236Q574 238 572 238L472 238Q470 238 470 236L470 72Q470 70 472 70Z"/><path class="sk-l0" d="M471.7 71.6 C493 70.4, 513.2 67.8, 573.4 70.3 M472.7 69.2 C506.2 70.1, 540.7 71.1, 571.7 68.9 M572 70 C574.8 68.4, 571.8 70.2, 573.6 71.1 M573.9 68.5 C573.4 69.9, 574.1 69.5, 573.7 72.3 M572.3 70.3 C573.2 116.2, 575.9 161.5, 572.2 237.8 M573.4 71.5 C571.5 111.4, 572.2 150.5, 573.1 236.9 M574 236 C573.1 235.6, 572.7 239.9, 571.8 239.5 M574.1 235.3 C574 235.4, 575.2 235.7, 574.3 239.5 M571.4 236.6 C532.5 240.4, 497.1 239.7, 474.1 239.3 M572.1 238.9 C536.8 239.2, 500.6 238.2, 470.9 239 M472 238 C472.7 240, 471.8 235.3, 470.9 234.4 M470.7 236.9 C470 238.1, 472.3 236.6, 469.8 236.2 M469.3 235.2 C468.3 171.9, 469.9 109.8, 469.4 73.4 M469.3 236.2 C469.9 177.3, 470.7 117.1, 470.9 71.6 M470 72 C470 68.6, 471.6 70.4, 471.5 71.9 M470.3 71.6 C470.2 69.4, 471.4 69.4, 474.5 71.4 M472 70 C472 70, 472 70, 472 70 M472 70 C472 70, 472 70, 472 70"/><path class="sk-f4" d="M470 70L536 88L536 256L470 238Z"/><path class="sk-l4" d="M468.4 70.4 C481.6 73.8, 494.7 76.1, 534.4 86.5 M471.1 70.5 C493.4 76.9, 517.4 83.8, 536.1 88.9 M533.9 86.1 C534.9 139, 534.6 188.1, 535.6 257.3 M535 88.5 C534.7 148.3, 534 210.4, 537 256 M538.1 256.4 C520 252.7, 500 246.5, 469.1 239.3 M536 255.5 C510.8 249.5, 483.9 241.8, 470 238.8 M469.7 237.1 C470.8 189.5, 469.2 144.3, 467.9 69.4 M469.7 239.1 C469.9 174.5, 468.3 109.7, 469.4 70.9"/><circle class="sk-f0" cx="524" cy="172" r="4.5"/><path class="sk-l0" d="M523.2 166.9 C524 166.9, 525 167.9, 526 168.7 C526.9 169.4, 528.4 170.7, 528.9 171.4 C529.4 172.1, 529.4 171.9, 528.9 172.8 C528.3 173.7, 526.9 176.2, 525.9 176.9 C524.9 177.6, 523.9 177.3, 522.9 177.1 C521.9 176.8, 520.5 176.3, 520.1 175.5 C519.7 174.7, 520.1 173.4, 520.4 172.2 C520.6 171, 520.6 169, 521.5 168.1 C522.4 167.2, 524.6 166.7, 525.6 166.7 C526.5 166.7, 527.2 167.9, 526.9 168.2 M524 168.2 C525.1 168.3, 525.9 168.7, 526.4 168.9 C526.8 169.1, 526.6 168.7, 526.8 169.3 C527 169.8, 527.7 171.4, 527.8 172.3 C527.8 173.2, 527.7 174, 527 174.6 C526.3 175.2, 524.1 175.8, 523.4 176 C522.6 176.2, 523.2 176.5, 522.3 176 C521.5 175.5, 518.8 174, 518.2 172.9 C517.7 171.7, 518.4 170.2, 519.3 169.2 C520.2 168.2, 523.1 166.9, 523.5 166.9 C523.9 166.8, 521.7 168.9, 521.9 168.8"/><text class="sk-t sk-b" x="524" y="26" font-size="20" text-anchor="middle">larger</text><text class="sk-t sk-b" x="524" y="51.6" font-size="20" text-anchor="middle">models</text><text class="sk-t sk-c4 sk-b" x="524" y="290.8" font-size="20" text-anchor="middle">ViT-22B</text></svg><figcaption>The open questions of the paper, and the answers that this part covers.</figcaption></figure>

## Door one: do you really need 303 million pictures?

Two months after ViT, a team showed that the smaller public set can be enough.

> [!PAPER] Touvron et al. (2020), DeiT · Abstract · page 1
> [![DeiT: trained on ImageNet only, on one computer](/img/papers/vit/p6-deit.png)](/img/papers/vit/p6-deit.png)
>
> **What it says:** "we produce competitive convolution-free transformers by training on Imagenet only". They train "on a single computer in less than 3 days", and a model with 86M parameters "achieves top-1 accuracy of 83.1%".
>
> **What it means:**
>
> Same design as ViT-B, same 1.3 million pictures on which the ViT paper's own ViT-B/16 reached 77.9%. What changed is the training. The pictures are mixed, cut and recoloured much more strongly, so the model hardly ever sees the same one twice. The 83.1% also includes a last fine-tuning on larger pictures. Without it, the model has 81.8%.

DeiT also adds a teacher. The teacher is a trained CNN. The student learns from two voices: the label, and the teacher's own answer.

> [!PAPER] Touvron et al. (2020), DeiT · §4 · page 6
> [![DeiT, Equation 3: hard-label distillation](/img/papers/vit/p6-deit-eq.png)](/img/papers/vit/p6-deit-eq.png)
>
> **What it says:** "we take the hard decision of the teacher as a true label".
>
> **What it means:**
>
> "Hard decision" means only the name of the class, not how sure the teacher is. Older methods copy all of the teacher's percentages. The authors found that the plain name works better here.

$$
\mathcal{L} = \tfrac12\, \mathcal{L}_{CE}\big(\psi(Z_s), y\big) + \tfrac12\, \mathcal{L}_{CE}\big(\psi(Z_s), y_t\big)
$$

| Symbol | Meaning |
|---|---|
| $$Z_s$$ | the scores of the student |
| $$\psi$$ | softmax: it turns scores into probabilities |
| $$y$$ | the label of the picture |
| $$y_t$$ | the class that the teacher names |
| $$\mathcal{L}_{CE}$$ | cross-entropy: minus the logarithm of the probability of the right class |

Let the student have the scores 2, 1 and 0 for cat, dog and fox. Softmax gives 0.665, 0.245 and 0.090. The label says cat and the teacher says dog. Then:

$$
\mathcal{L} = \tfrac12 (-\ln 0.665) + \tfrac12 (-\ln 0.245) \approx \tfrac12 (0.408 + 1.408) = 0.908
$$

<figure class="fig sketch"><svg viewBox="0 0 600 290" role="img" aria-label="A student listens to two voices. The label says cat, the teacher says dog. Each voice counts one half. The loss is 0.908."><path class="sk-f1" d="M28 24L180 24Q192 24 192 36L192 94Q192 106 180 106L28 106Q16 106 16 94L16 36Q16 24 28 24Z"/><path class="sk-l1" d="M25.8 22.6 C60.3 25.3, 88.9 25, 178.3 22.6 M27.4 23.8 C80.1 25.6, 134.9 25.6, 179.9 23.2 M180 24 C187.1 22.6, 191.7 27.7, 192.5 37.7 M180.7 24.6 C190.4 23.5, 192.5 27.7, 192.7 38.2 M192 37.9 C192.7 55.8, 193.3 72, 191.6 96 M191.3 36.1 C190.8 52, 192.1 66.4, 192.4 94.9 M192 94 C190.6 101.7, 187.1 105.9, 178.7 108.2 M193.3 94.6 C190.9 100.7, 185.5 107, 177.7 103.7 M180.2 105.5 C125.5 107.9, 67.5 106.2, 30.2 107.3 M179 107 C143.6 105.4, 106 105.8, 29 105.8 M28 106 C21.6 107.8, 18 101.5, 14.3 92.6 M29.5 104.3 C20.5 108.1, 15 103.1, 18.3 95.2 M15.6 95.7 C18.1 73, 17.7 57.4, 16.4 37.3 M15.5 92.9 C15.2 71.8, 15.7 51.3, 16.3 36.6 M16 36 C16.7 29.7, 20.5 22.4, 29.3 22 M16.8 37.6 C17.5 27.3, 20.8 24.8, 29.6 25.7 M28 24 C28 24, 28 24, 28 24 M28 24 C28 24, 28 24, 28 24"/><text class="sk-t" x="104" y="59" font-size="20" text-anchor="middle">the label:</text><text class="sk-t sk-b" x="104" y="84.6" font-size="20" text-anchor="middle">cat</text><path class="sk-f2" d="M28 170L180 170Q192 170 192 182L192 240Q192 252 180 252L28 252Q16 252 16 240L16 182Q16 170 28 170Z"/><path class="sk-l2" d="M28.9 171.9 C57.8 168, 90.5 168.9, 179.6 171.3 M27.8 169 C84.9 168.6, 140.4 170.1, 180.4 168.9 M180 170 C189.8 168.1, 192 172.7, 192.9 180.5 M179.8 170.4 C186.8 171.2, 190.8 174.7, 193.1 183.4 M192.3 180.1 C190.7 196.4, 192.1 210.2, 190 242 M192.3 182.3 C192.2 195.2, 191.4 206.6, 191 239.9 M192 240 C192.7 246, 186.6 254.1, 178.8 251.7 M193.1 238.5 C193.3 248.3, 187.7 252.1, 179.9 254 M178.6 252.4 C121.1 251.3, 61 253.1, 30.2 253.7 M180.6 253 C138.6 252.3, 94.9 251.9, 28 251.9 M28 252 C22.1 251.9, 18 245.9, 17.5 238.1 M26.3 250.4 C20.9 253.3, 15.9 248.9, 14.6 238.8 M14.6 238.5 C15.8 223.8, 16.6 205.3, 16.8 183.8 M16.2 239.5 C15.8 223.4, 15.1 207.7, 15.9 181.2 M16 182 C17.1 171.8, 21.6 169.1, 26.6 169.9 M17.2 182.9 C17.4 172.1, 19.1 168.4, 28 169.5 M28 170 C28 170, 28 170, 28 170 M28 170 C28 170, 28 170, 28 170"/><text class="sk-t" x="104" y="205" font-size="20" text-anchor="middle">the teacher:</text><text class="sk-t sk-b" x="104" y="230.6" font-size="20" text-anchor="middle">dog</text><circle class="sk-f3" cx="316" cy="138" r="46"/><path class="sk-l3" d="M323.4 91.7 C330.9 92.6, 340.4 97.5, 346.3 103.3 C352.3 109.1, 357.4 118.2, 359.2 126.6 C361 134.9, 359.6 145.4, 357 153.4 C354.4 161.5, 349.7 169.6, 343.5 175 C337.2 180.4, 327.4 185, 319.6 186 C311.8 187, 303.2 184.9, 296.5 181 C289.8 177.1, 283.3 170, 279.3 162.5 C275.3 155, 272 144.6, 272.4 136 C272.8 127.4, 276.8 117.9, 281.5 110.9 C286.2 103.8, 292.8 96.5, 300.7 93.6 C308.6 90.7, 323.4 93.1, 328.9 93.4 C334.3 93.8, 333.8 94.8, 333.4 95.6 M332.2 94.4 C339 96.6, 345.8 104.1, 350.3 110.7 C354.7 117.3, 358.2 125.6, 358.9 134.1 C359.5 142.7, 358 154.2, 354.4 162 C350.9 169.9, 345 177.1, 337.6 181.2 C330.3 185.2, 318.8 187.1, 310.5 186.2 C302.2 185.4, 293.6 181.4, 287.9 176.1 C282.2 170.7, 278.4 162.1, 276.1 154.2 C273.8 146.2, 272.4 137.1, 274 128.5 C275.6 119.8, 280.1 108.3, 285.6 102.3 C291.1 96.4, 299.2 94, 306.7 92.7 C314.2 91.4, 326.7 94.2, 330.6 94.6 C334.5 94.9, 330.1 94, 330.2 94.7"/><text class="sk-t sk-b" x="316" y="144.8" font-size="20" text-anchor="middle">student</text><path class="sk-l1" d="M195.1 65.3 C202.3 67.9, 225.8 73.7, 238.4 82.2 C251 90.6, 265.4 110.7, 270.8 116.2 M196.3 67 C203.5 69.6, 225.2 74.7, 237.6 83.1 C250 91.4, 265 111.9, 270.6 117.3"/><path class="sk-l1" d="M270.6 115.5 C267.9 115, 266.2 113.8, 258.5 109.6 M270.3 116.4 C267.7 114.9, 265.1 113.3, 258.6 109.6"/><path class="sk-l1" d="M270.1 116.6 C269.5 113.4, 270 111.3, 270.6 102.5 M269.7 116.1 C270.2 113, 270.2 109.3, 270.5 103"/><text class="sk-t sk-c1 sk-b" x="250" y="70" font-size="26" text-anchor="middle">½</text><path class="sk-l2" d="M196.6 209.6 C203.9 207.1, 226.5 202.2, 238.7 194.3 C250.9 186.4, 264.3 167.6, 269.6 162.3 M195.8 208.6 C203 206.3, 225.9 203.4, 238.1 195.5 C250.3 187.5, 263.3 166.4, 268.8 160.7"/><path class="sk-l2" d="M269.2 161.8 C270.6 163.9, 269.3 167.9, 269.8 174.8 M270 162.3 C269.7 166, 270.2 169.9, 270.6 174.8"/><path class="sk-l2" d="M270.3 161.4 C267.4 163.7, 265.3 163.7, 258.7 169 M270.1 162 C266.6 164.1, 262.5 165.9, 258.4 168"/><text class="sk-t sk-c2 sk-b" x="250" y="222" font-size="26" text-anchor="middle">½</text><path class="sk-l0" d="M365.7 139.6 C373.4 138.6, 379.9 136, 399.4 138.3 M366.7 137.2 C377 138.1, 388.3 139, 397.7 136.9"/><path class="sk-l0" d="M397.4 138.2 C395.2 139.2, 392.9 140.1, 386.3 144.2 M398.4 138.2 C393.8 140.3, 389.7 142.9, 386.9 145"/><path class="sk-l0" d="M398.6 137.7 C395.9 136.3, 393.5 134.9, 386.7 131.7 M397.7 137.9 C394 135.3, 389.6 132.7, 387.1 131.5"/><path class="sk-f0" d="M414 74L574 74Q586 74 586 86L586 190Q586 202 574 202L414 202Q402 202 402 190L402 86Q402 74 414 74Z"/><path class="sk-l0" d="M414.3 72.1 C448.1 72.2, 479.5 73.4, 575 73.4 M413.6 72.9 C447.3 73, 479.4 74.3, 575.1 74.3 M574 74 C582.7 75.3, 584.6 79, 586.7 84.3 M573.3 71.8 C581.3 74, 586 80, 587 84 M585.2 86.1 C588.3 113, 588.6 141.2, 588.1 191.8 M586.2 86 C584.9 116.6, 586.1 148.9, 585.4 190.2 M586 190 C586.7 195.8, 580.1 201.7, 574.2 200.4 M585.6 191.7 C588.1 195.9, 580.3 201.9, 572.7 201.5 M573.2 203.2 C534.6 200.7, 492.9 201.7, 416.1 200.4 M574.4 202.8 C533.7 204.4, 491.5 203, 414.5 201.1 M414 202 C405.3 202.6, 403.7 199.8, 403.7 191.2 M416.2 201.1 C406.6 199.7, 402.1 196.7, 401 188.1 M402.7 188.3 C404.3 160.1, 405.1 135.3, 402.6 84.5 M401.3 189.9 C401.5 159, 400.9 130.7, 401.6 86 M402 86 C403.3 77.6, 405.6 72.1, 414.4 72.9 M403.6 87.9 C401.8 78.3, 406.7 76.3, 411.7 73.7 M414 74 C414 74, 414 74, 414 74 M414 74 C414 74, 414 74, 414 74"/><text class="sk-t" x="494" y="119.2" font-size="20" text-anchor="middle">cat   0.665</text><text class="sk-t" x="494" y="144.8" font-size="20" text-anchor="middle">dog   0.245</text><text class="sk-t" x="494" y="170.4" font-size="20" text-anchor="middle">fox   0.090</text><text class="sk-t sk-b" x="494" y="54" font-size="20" text-anchor="middle">its shares</text><text class="sk-t sk-cbad sk-b" x="494" y="236" font-size="20" text-anchor="middle">loss 0.908</text></svg><figcaption>The small example. The student gives most of its share to cat, and the teacher pulls it towards dog.</figcaption></figure>

(We add with the unrounded shares.) If both say cat, the loss is only 0.408. So when label and teacher disagree, the student is pulled both ways. That can be useful. After a strong crop, the cat may be out of the picture, and the teacher names what is really there.

In practice DeiT gives each voice its own ear, so there are two predictions. The [class] token answers to the label. A second extra token, the **distillation token**, answers to the teacher. For a new picture, the shares of both are added, and the highest total wins.

> [!PAPER] Steiner et al. (2021), How to train your ViT? · Abstract · page 1
> [![AugReg: regularisation and augmentation can replace ten times more data](/img/papers/vit/p6-augreg.png)](/img/papers/vit/p6-augreg.png)
>
> **What it says:** With more compute and the right training tricks, models reach "the same performance as models trained on an order of magnitude more training data".
>
> **What it means:**
>
> "An order of magnitude" is ten times. Several of these authors also wrote the ViT paper. They trained many ViTs and measured what careful training is worth.
>
> *Augmentation* makes changed copies of the pictures. *Regularisation* makes it harder to learn pictures by heart. Together they can stand in for a good part of the data, but not for all of it.

## Door two: pictures with many things in them

To find every car in a street, you need a fine grid for the far cars, which cover only a few pixels. You also need a coarse view for the near ones. ViT has only one coarse grid. A finer one is possible, but its pairs grow with the square.

> [!PAPER] Liu et al. (2021), Swin Transformer · Figure 1 · page 1
> [![Swin: small patches first, merged later, attention inside windows](/img/papers/vit/p6-swin-fig1.png)](/img/papers/vit/p6-swin-fig1.png)
>
> **What it says:** Swin "builds hierarchical feature maps by merging image patches" and has "linear computation complexity to input image size". Earlier ViTs have "a single low resolution" and "quadratic computation complexity".
>
> **What it means:**
>
> Look at the left tower from below. It starts with small patches of 4 × 4 pixels. Higher up, groups of four patches merge into one. The red lines are windows. A patch only looks at patches inside its own window.
>
> At the right stands ViT: the same coarse grid on every floor, and one window for everything.

> [!PAPER] Liu et al. (2021), Swin Transformer · §3.2 · page 4
> [![Swin, Equations 1 and 2: the cost of full and window attention](/img/papers/vit/p6-swin-eq.png)](/img/papers/vit/p6-swin-eq.png)
>
> **What it says:** "the former is quadratic to patch number $$hw$$, and the latter is linear when $$M$$ is fixed (set to 7 by default)".
>
> **What it means:**
>
> These are the first two terms from [our count of a layer](part-5-scaling-and-inside-vit.md#where-does-224-come-from), without the MLP. The sign Ω counts the multiply-adds. MSA is full attention and W-MSA is attention in windows. Only the second term changes. With twice as many patches, it grows four times for MSA and two times for W-MSA.

$$
\Omega(\text{MSA}) = 4hwC^2 + 2(hw)^2C \qquad\qquad \Omega(\text{W-MSA}) = 4hwC^2 + 2M^2hwC
$$

| Symbol | Meaning | First stage of Swin-T |
|---|---|---|
| $$h, w$$ | patches from top to bottom, and across | 56 and 56 |
| $$C$$ | numbers in one token | 96 |
| $$M$$ | patches along one side of a window | 7 |

Why the new term? Each of the $$hw$$ patches used to meet $$hw$$ others. Now it meets $$M^2 = 49$$. So one $$hw$$ becomes $$M^2$$.

For $$56 \times 56 = 3{,}136$$ patches, full attention costs 2,004 million multiply-adds. Windows cost 145 million. That is 13.8 times less. At $$14 \times 14$$ patches, the grid of a ViT-B/16 at 224 pixels, the gain with the same $$C$$ would be only 1.6 times.

<figure class="fig"><svg viewBox="0 0 650 368" role="img" aria-label="Bars on a scale where each step is ten times more: cost of one attention step for four grid sizes. 14 by 14 patches: 15 against 9 million; 28 by 28 patches: 147 against 36 million; 56 by 56 patches: 2,004 against 145 million; 112 by 112 patches: 30,674 against 580 million."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-tick" x="32.0" y="40.0" text-anchor="start">million multiply-adds</text><line class="grid" x1="76" y1="316.0" x2="616" y2="316.0"/><text class="t-tick" x="68.0" y="320.0" text-anchor="end">1</text><line class="grid" x1="76" y1="264.0" x2="616" y2="264.0"/><text class="t-tick" x="68.0" y="268.0" text-anchor="end">10</text><line class="grid" x1="76" y1="212.0" x2="616" y2="212.0"/><text class="t-tick" x="68.0" y="216.0" text-anchor="end">100</text><line class="grid" x1="76" y1="160.0" x2="616" y2="160.0"/><text class="t-tick" x="68.0" y="164.0" text-anchor="end">1,000</text><line class="grid" x1="76" y1="108.0" x2="616" y2="108.0"/><text class="t-tick" x="68.0" y="112.0" text-anchor="end">10,000</text><line class="grid" x1="76" y1="56.0" x2="616" y2="56.0"/><text class="t-tick" x="68.0" y="60.0" text-anchor="end">100,000</text><line class="axis" x1="76" y1="316" x2="616" y2="316"/><g class="mark"><title>14 × 14 patches, all patches: 15 million</title><rect class="s2" x="106" y="255.5" width="40" height="60.5" rx="3"/></g><text class="t-val" x="126.0" y="249.5" text-anchor="middle">15</text><g class="mark"><title>14 × 14 patches, windows of 7 × 7: 9 million</title><rect class="s1" x="150" y="266.2" width="40" height="49.8" rx="3"/></g><text class="t-val" x="170.0" y="260.2" text-anchor="middle">9</text><text class="t-note" x="148.0" y="336.0" text-anchor="middle">14 × 14</text><text class="t-tick" x="148.0" y="356.0" text-anchor="middle">1.6 × less</text><g class="mark"><title>28 × 28 patches, all patches: 147 million</title><rect class="s2" x="234" y="203.3" width="40" height="112.7" rx="3"/></g><text class="t-val" x="254.0" y="197.3" text-anchor="middle">147</text><g class="mark"><title>28 × 28 patches, windows of 7 × 7: 36 million</title><rect class="s1" x="278" y="234.9" width="40" height="81.1" rx="3"/></g><text class="t-val" x="298.0" y="228.9" text-anchor="middle">36</text><text class="t-note" x="276.0" y="336.0" text-anchor="middle">28 × 28</text><text class="t-tick" x="276.0" y="356.0" text-anchor="middle">4.0 × less</text><g class="mark"><title>56 × 56 patches, all patches: 2,004 million</title><rect class="s2" x="362" y="144.3" width="40" height="171.7" rx="3"/></g><text class="t-val" x="382.0" y="138.3" text-anchor="middle">2,004</text><g class="mark"><title>56 × 56 patches, windows of 7 × 7: 145 million</title><rect class="s1" x="406" y="203.6" width="40" height="112.4" rx="3"/></g><text class="t-val" x="426.0" y="197.6" text-anchor="middle">145</text><text class="t-note" x="404.0" y="336.0" text-anchor="middle">56 × 56</text><text class="t-tick" x="404.0" y="356.0" text-anchor="middle">13.8 × less</text><g class="mark"><title>112 × 112 patches, all patches: 30,674 million</title><rect class="s2" x="490" y="82.7" width="40" height="233.3" rx="3"/></g><text class="t-val" x="510.0" y="76.7" text-anchor="middle">30,674</text><g class="mark"><title>112 × 112 patches, windows of 7 × 7: 580 million</title><rect class="s1" x="534" y="172.3" width="40" height="143.7" rx="3"/></g><text class="t-val" x="554.0" y="166.3" text-anchor="middle">580</text><text class="t-note" x="532.0" y="336.0" text-anchor="middle">112 × 112</text><text class="t-tick" x="532.0" y="356.0" text-anchor="middle">52.8 × less</text><g class="mark"><title>all patches</title><circle class="s2 ring" cx="252.0" cy="18.0" r="5"/></g><text class="t-tick" x="263.0" y="22.0" text-anchor="start">all patches</text><g class="mark"><title>windows of 7 × 7</title><circle class="s1 ring" cx="372.0" cy="18.0" r="5"/></g><text class="t-tick" x="383.0" y="22.0" text-anchor="start">windows of 7 × 7</text></svg><figcaption>The cost of one attention step by the two equations, with C = 96. Full attention climbs with the square of the number of patches. Windows climb in a straight line with it.</figcaption></figure>

### But now the windows are walls

A patch at the edge of a window cannot see its neighbour on the other side. So in every second layer, Swin moves all windows by half their size.

> [!PAPER] Liu et al. (2021), Swin Transformer · Figure 2 · page 2
> [![Swin: the windows move in the next layer](/img/papers/vit/p6-swin-fig2.png)](/img/papers/vit/p6-swin-fig2.png)
>
> **What it says:** In the next layer "the window partitioning is shifted", so attention "crosses the boundaries of the previous windows".
>
> **What it means:**
>
> Think of school classes. If the groups never change, a rumour stays in its group forever. Let the groups overlap in a new way every day, and soon the whole school knows.

We counted how far the rumour gets. One patch in a grid of 56 × 56 patches knows something, and every layer shares it inside each window. With fixed windows, 49 patches know it after six layers, as many as after one. With moving windows it is 49, 196, 441, 784, 1,225 and 1,764. After the first move, the 49 patches lie in four windows, and $$4 \times 49 = 196$$.

(This is our simulation with six equal layers. The real Swin also merges patches after every few layers, which spreads news too.)

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_vt_windows"></div><figcaption>One patch knows something, and each layer spreads it inside the windows. With fixed windows the news stops at the wall. With shifted windows, which move by 3 patches, its square gets 7 patches wider with each layer. Our count, on a grid of 56 × 56 patches.</figcaption></figure>

[![Terminal: window attention, and the other calculations of this page](/img/papers/vit/p6-run-after.png)](/img/papers/vit/p6-run-after.png)

Notice what happened here. Small windows and growing patches are ideas from CNNs. Swin puts a part of the inductive bias back, because these tasks need it at a price one can pay.

## Door three: how large can it get?

> [!PAPER] Dehghani et al. (2023), ViT-22B · Abstract · page 1
> [![ViT-22B: a ViT with 22 billion parameters](/img/papers/vit/p6-vit22b.png)](/img/papers/vit/p6-vit22b.png)
>
> **What it says:** "We present a recipe for highly efficient and stable training of a 22B-parameter ViT". It shows "increasing performance with scale".
>
> **What it means:**
>
> ViT-H, the giant of 2020, has 632 million parameters. This one has 21,743 million, 34 times more. The guess of the ViT paper held for many tests, although accuracy on ImageNet itself had almost stopped rising by then. But a plain ViT could not simply be made larger. It broke, and the paper says how.

<figure class="fig"><svg viewBox="0 0 680 252" role="img" aria-label="Bars of the number of parameters: ViT-B 86 million, ViT-L 307 million, ViT-H 632 million, ViT-G 1,843 million, ViT-22B 21,743 million."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-tick" x="20.0" y="24.0" text-anchor="start">million parameters; each thin line is ten times more</text><line class="grid" x1="90.0" y1="38" x2="90.0" y2="222"/><text class="t-tick" x="90.0" y="240.0" text-anchor="middle">10</text><line class="grid" x1="240.0" y1="38" x2="240.0" y2="222"/><text class="t-tick" x="240.0" y="240.0" text-anchor="middle">100</text><line class="grid" x1="390.0" y1="38" x2="390.0" y2="222"/><text class="t-tick" x="390.0" y="240.0" text-anchor="middle">1,000</text><line class="grid" x1="540.0" y1="38" x2="540.0" y2="222"/><text class="t-tick" x="540.0" y="240.0" text-anchor="middle">10,000</text><g class="mark"><title>ViT-B: 86 million</title><rect class="s3" x="90" y="46" width="140.2" height="22" rx="3"/></g><text class="t-note" x="80.0" y="62.0" text-anchor="end">ViT-B</text><text class="t-val" x="238.2" y="62.0" text-anchor="start">86</text><g class="mark"><title>ViT-L: 307 million</title><rect class="s3" x="90" y="81" width="223.1" height="22" rx="3"/></g><text class="t-note" x="80.0" y="97.0" text-anchor="end">ViT-L</text><text class="t-val" x="321.1" y="97.0" text-anchor="start">307</text><g class="mark"><title>ViT-H: 632 million</title><rect class="s3" x="90" y="116" width="270.1" height="22" rx="3"/></g><text class="t-note" x="80.0" y="132.0" text-anchor="end">ViT-H</text><text class="t-val" x="368.1" y="132.0" text-anchor="start">632</text><g class="mark"><title>ViT-G: 1,843 million</title><rect class="s1" x="90" y="151" width="339.8" height="22" rx="3"/></g><text class="t-note" x="80.0" y="167.0" text-anchor="end">ViT-G</text><text class="t-val" x="437.8" y="167.0" text-anchor="start">1,843</text><g class="mark"><title>ViT-22B: 21,743 million</title><rect class="s1" x="90" y="186" width="500.6" height="22" rx="3"/></g><text class="t-note" x="80.0" y="202.0" text-anchor="end">ViT-22B</text><text class="t-val" x="598.6" y="202.0" text-anchor="start">21,743</text></svg><figcaption>Parameters of plain ViTs, in millions. Each step on the scale is ten times more. The first three sizes are from the ViT paper, the last two from Table 1 of the ViT-22B paper.</figcaption></figure>

> [!PAPER] Dehghani et al. (2023), ViT-22B · §2 · page 2
> [![Parallel layers](/img/papers/vit/p6-22b-parallel.png)](/img/papers/vit/p6-22b-parallel.png)
> [![Query-key normalisation](/img/papers/vit/p6-22b-qk.png)](/img/papers/vit/p6-22b-qk.png)
>
> **What it says:** ViT-22B applies attention and MLP "in parallel, instead of sequentially". And because of "extremely large values in attention logits", it "applies LayerNorm" to the queries and keys.
>
> **What it means:**
>
> Two changes, one for speed and one for safety. We take them in turn. (A third, smaller one leaves out some constants: the biases, and the step of LayerNorm that subtracts the mean.)

**Parallel layers.** In ViT, the MLP waits for the attention. Here both read the same input and their results are added:

$$
y' = \mathrm{LN}(x) \qquad\qquad y = x + \mathrm{MLP}(y') + \mathrm{Attention}(y')
$$

Now the chip can join the first multiplication of both into one large one. But it is a different model, not only a different order. The MLP no longer sees what the attention found in this layer. It sees it one layer later.

**Query-key normalisation.** Softmax cares how far apart the scores are. Scores of 2, 1 and 0 give the shares 0.665, 0.245 and 0.090. Make them ten times larger, and the shares are 1.000, 0.000 and 0.000. One token takes everything, and the model can hardly learn which other token would have been better. At about 8 billion parameters, the training fell apart for this reason.

The cure puts both lists on a fixed scale before they meet:

$$
A = \mathrm{softmax}\!\left(\frac{\mathrm{LN}(q)\cdot \mathrm{LN}(k)^{\top}}{\sqrt{d}}\right)
$$

LayerNorm here divides each list of $$d$$ numbers so that its length becomes $$\sqrt{d}$$. (ViT-22B also lets the model learn a scale for each number, which we leave out. With such scales a score can be larger.) A dot product is never larger than the two lengths multiplied, here $$\sqrt{d} \times \sqrt{d} = d$$. So after the division, no score can pass $$d / \sqrt{d} = \sqrt{d}$$.

Try $$q = (300, -100, 200, 0)$$ and $$k = (150, 50, -250, 50)$$. The raw score is $$-10{,}000 / 2 = -5{,}000$$. The lengths are 374.2 and 300, and LayerNorm makes both 2. So the product is multiplied by $$2/374.2$$ and by $$2/300$$, and then divided by 2: $$2 \times (-10{,}000) / (374.2 \times 300) = -0.18$$. It can never pass 2.

> [!TAKEAWAYS]
> - The paper names three open challenges: other tasks, learning without labels, and larger models.
> - DeiT trained a ViT-B on ImageNet alone to 83.1%, with stronger picture changes. A teacher adds a second label for each picture.
> - Swin looks inside windows of 7 × 7 patches. The pairs then grow in a line, not as a square. Moving the windows lets news travel.
> - ViT-22B is 34 times larger than ViT-H. It runs attention and MLP side by side, and puts queries and keys on a fixed scale.
> - All three keep the idea: patches in, Transformer, answer out.

## Check yourself

<details><summary>Why does shifting by half a window help more than making no shift at all?</summary>

Without a shift, no patch sees over the wall until patches are merged. After a shift, each new window covers parts of up to four old ones, so their news can mix.

</details>

<details><summary>What would happen to Swin's cost if its windows were as large as the picture?</summary>

Then $$M^2 = hw$$, and the second equation becomes the first. It would be full attention again.

</details>

Next: the challenge that got the most answers, [learning without labels](vit-learning-without-labels.md).

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [DeiT](https://arxiv.org/abs/2012.12877) · [How to train your ViT?](https://arxiv.org/abs/2106.10270) · [Swin](https://arxiv.org/abs/2103.14030) · [ViT-22B](https://arxiv.org/abs/2302.05442) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vit)
