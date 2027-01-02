---
title: "Where JEPA Came From: From 1992 to AMI Labs"
description: "The idea behind JEPA is thirty years older than its name. The papers of 1992, signatures on a credit card, V-JEPA, a new company and a loud quarrel."
date: 2027-01-02
tags: [jepa, history, self-supervised-learning]
series: "JEPA, From the Ground Up"
motif: timeline
accent: "#4fd1a1"
series_part: 4
---

In January 1992 two researchers in Toronto described a network with two halves. Each half looked at its own small piece of a picture. Nobody gave them labels. They only had to **agree** with each other.

Then came the warning. If you train them to make their outputs similar, the paper says, this "usually causes each module to produce the same constant output that is unaffected by the input".

That is collapse, the problem that fills half of this section, in a paper that is **30 years older** than the name JEPA. This page tells how the idea was found, left alone, found again and made large. At the end comes the question over which people still quarrel: what is new in it?

> [!TIP] The whole story in one minute
> In 1992 two papers let one network agree with, or predict, the output of another. Both saw that constant outputs are a trap, and both had a way out. In 1993 a pair of equal networks compared signatures. Then the idea lived on in a few papers. Between 2018 and 2021, large computers made it work without labels on real photos, and new guards against collapse appeared.
>
> In 2022 Yann LeCun gave the family a name and a place in a larger plan. Since then it has grown from photos to video to robots, and since 2026 there is a company around it.

<figure class="fig"><svg class="fits" viewBox="0 0 360 628" role="img" aria-label="Timeline: 1992: Becker and Hinton, two halves agree, but stay different. 1992: Schmidhuber and Prelinger, PMAX, predict an output, not an input. 1993: Siamese network, two equal networks compare signatures. 2006: DrLIM, pull pairs together, push others apart. 2018: CPC, predict the future between embeddings. 2020: SPR and BYOL, a predictor and a slow copy. 2021: VICReg, three terms, no slow copy. 2022: JEPA gets its name, LeCun's position paper. 2023: I-JEPA, photos with holes. 2024: V-JEPA, 2 million videos. 2025: V-JEPA 2 and LeJEPA, a robot arm, and no slow copy. 2026: AMI Labs, 1.03 billion dollars, March. 2026: LeWorldModel, V-JEPA 2.1, H-JEPA, small world models, and a stack of them"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="axis" x1="56" y1="20" x2="56" y2="600"/><circle class="s1 ring" cx="56" cy="32" r="8"/><text class="t-note" x="36.0" y="37.0" text-anchor="end">1992</text><text class="t-title" x="80.0" y="31.0" text-anchor="start">Becker and Hinton</text><text class="t-note" x="80.0" y="49.0" text-anchor="start">two halves agree, but stay different</text><circle class="s2 ring" cx="56" cy="78" r="8"/><text class="t-note" x="36.0" y="83.0" text-anchor="end">1992</text><text class="t-title" x="80.0" y="77.0" text-anchor="start">Schmidhuber and Prelinger, PMAX</text><text class="t-note" x="80.0" y="95.0" text-anchor="start">predict an output, not an input</text><circle class="s1 ring" cx="56" cy="124" r="8"/><text class="t-note" x="36.0" y="129.0" text-anchor="end">1993</text><text class="t-title" x="80.0" y="123.0" text-anchor="start">Siamese network</text><text class="t-note" x="80.0" y="141.0" text-anchor="start">two equal networks compare signatures</text><circle class="s1 ring" cx="56" cy="170" r="8"/><text class="t-note" x="36.0" y="175.0" text-anchor="end">2006</text><text class="t-title" x="80.0" y="169.0" text-anchor="start">DrLIM</text><text class="t-note" x="80.0" y="187.0" text-anchor="start">pull pairs together, push others apart</text><circle class="s2 ring" cx="56" cy="216" r="8"/><text class="t-note" x="36.0" y="221.0" text-anchor="end">2018</text><text class="t-title" x="80.0" y="215.0" text-anchor="start">CPC</text><text class="t-note" x="80.0" y="233.0" text-anchor="start">predict the future between embeddings</text><circle class="s2 ring" cx="56" cy="262" r="8"/><text class="t-note" x="36.0" y="267.0" text-anchor="end">2020</text><text class="t-title" x="80.0" y="261.0" text-anchor="start">SPR and BYOL</text><text class="t-note" x="80.0" y="279.0" text-anchor="start">a predictor and a slow copy</text><circle class="s1 ring" cx="56" cy="308" r="8"/><text class="t-note" x="36.0" y="313.0" text-anchor="end">2021</text><text class="t-title" x="80.0" y="307.0" text-anchor="start">VICReg</text><text class="t-note" x="80.0" y="325.0" text-anchor="start">three terms, no slow copy</text><circle class="s3 ring" cx="56" cy="354" r="8"/><text class="t-note" x="36.0" y="359.0" text-anchor="end">2022</text><text class="t-title" x="80.0" y="353.0" text-anchor="start">JEPA gets its name</text><text class="t-note" x="80.0" y="371.0" text-anchor="start">LeCun's position paper</text><circle class="s3 ring" cx="56" cy="400" r="8"/><text class="t-note" x="36.0" y="405.0" text-anchor="end">2023</text><text class="t-title" x="80.0" y="399.0" text-anchor="start">I-JEPA</text><text class="t-note" x="80.0" y="417.0" text-anchor="start">photos with holes</text><circle class="s3 ring" cx="56" cy="446" r="8"/><text class="t-note" x="36.0" y="451.0" text-anchor="end">2024</text><text class="t-title" x="80.0" y="445.0" text-anchor="start">V-JEPA</text><text class="t-note" x="80.0" y="463.0" text-anchor="start">2 million videos</text><circle class="s3 ring" cx="56" cy="492" r="8"/><text class="t-note" x="36.0" y="497.0" text-anchor="end">2025</text><text class="t-title" x="80.0" y="491.0" text-anchor="start">V-JEPA 2 and LeJEPA</text><text class="t-note" x="80.0" y="509.0" text-anchor="start">a robot arm, and no slow copy</text><circle class="t-bad" cx="56" cy="538" r="8"/><text class="t-note" x="36.0" y="543.0" text-anchor="end">2026</text><text class="t-title" x="80.0" y="537.0" text-anchor="start">AMI Labs</text><text class="t-note" x="80.0" y="555.0" text-anchor="start">1.03 billion dollars, March</text><circle class="s3 ring" cx="56" cy="584" r="8"/><text class="t-note" x="36.0" y="589.0" text-anchor="end">2026</text><text class="t-title" x="80.0" y="583.0" text-anchor="start">LeWorldModel, V-JEPA 2.1, H-JEPA</text><text class="t-note" x="80.0" y="601.0" text-anchor="start">small world models, and a stack of them</text></svg><figcaption>The road to JEPA. Blue: networks that should agree. Orange: networks that predict an output of another network. Green: models with the name JEPA. Red: the company. The steps are not to scale.</figcaption></figure>

## 1992: two halves that must agree

Suzanna Becker and Geoffrey Hinton used pictures made of random dots, one for the left eye and one for the right. Each picture alone is pure noise. Only when you compare the two do you see a surface with a depth.

One half of the network saw a small patch of the surface through **both** eyes. The other half saw the patch beside it, also through both eyes. What could the two agree on? Not on the dots, because these are random. Only on the **depth**, because a surface is smooth.

> [!PAPER] Becker and Hinton (1992), Self-organizing neural network that discovers surfaces in random-dot stereograms · Nature 355 · page 161
> [![A paragraph of the paper about constant outputs, and its figure with two modules that look at neighbouring patches and maximise the mutual information between their outputs](/img/jepa/papers/g1-becker-hinton.png)](/img/jepa/papers/g1-becker-hinton.png)
>
> **What it says:** To make the outputs agree is not enough, because both modules may give "the same constant output". The outputs should agree **and** carry information about the input.
>
> **What it means:**
>
> Read this as a description of collapse, long before the word was used for it. Two people who always say "yes" agree perfectly, and you learn nothing from them.
>
> Then look at the drawing. Two inputs, two networks, one comparison on top: a joint-embedding architecture. What is missing, compared with JEPA, is a predictor between the two sides. But it is near. In a later figure of the same paper, extra units predict the output of one module from its **neighbours**.

Their way out was a score to make large. Let $$a$$ and $$b$$ be the outputs of the two halves and $$V$$ the variance over many cases:

$$
I = \tfrac12 \log \frac{V(a+b)}{V(a-b)}
$$

The bottom is small when the two agree. The top is large when they **vary** together. Suppose that both outputs are the same bell-curve signal plus independent bell-curve noise. Then $$I$$ is the information that their average carries about the signal.

**By hand.** Four cases, with $$a = (1, -1, 1, -1)$$ and $$b = (1, -1, 1, 1)$$. They agree three times out of four.

- $$a + b = (2, -2, 2, 0)$$, with mean 0.5 and variance $$3 - 0.25 = 2.75$$
- $$a - b = (0, 0, 0, -2)$$, with mean −0.5 and variance $$1 - 0.25 = 0.75$$
- $$I = \tfrac12 \ln(2.75 / 0.75) = 0.65$$

Now shrink all outputs to half. Both variances fall to a quarter, and $$I$$ stays at 0.65. So shrinking no longer pays. (The score is not a complete guard. It does not notice when $$b$$ is always 100 larger than $$a$$. For constant outputs it is 0 divided by 0.) You can watch both rules here.

<figure class="scene3d"><div class="scene3d-box" data-scene="jp_g1_agree"></div><figcaption>Eight cases, two halves. Blue and green balls are the two outputs for the same case, and a red rod joins them. With "only agree" everything moves to one height. With the score I, the mean squared gap becomes four times smaller and the cases stay apart.</figcaption></figure>

In 2021 the [VICReg](jepa-vicreg.md) loss asked for the same two things in separate terms: be close, and keep a variance. The idea had waited for nearly thirty years.

## 1992 again: one network predicts another

In November of the same year, Jürgen Schmidhuber and Daniel Prelinger wrote a report with the title *Discovering Predictable Classifications*. It begins with the same thought as this section. You cannot predict the next word after "Henrietta eats", but you can predict that it will be some kind of food. So predict the **class** and not the word.

> [!PAPER] Schmidhuber and Prelinger (1992), Discovering Predictable Classifications · University of Colorado, CU-CS-626-92 · page 2
> [![A paragraph and the first equation of the report: the first network should predict the output of the second network, and the error between the two outputs is made small](/img/jepa/papers/g1-pmax.png)](/img/jepa/papers/g1-pmax.png)
>
> **What it says:** The task of the first network "is not to predict T2's raw environmental input but to predict T2's output instead". Equation 1 is the squared distance between the two outputs.
>
> **What it means:**
>
> This is the sentence that matters. The input is not predicted. The **output of another network** is. With our names: the target is an embedding.
>
> The report also sees the trap and adds a second term, $$D_2$$. It makes the outputs of the second network tell different inputs apart. With $$M$$ for the error between the two outputs, the first network makes $$M$$ small. The second one makes $$\varepsilon M + (1 - \varepsilon) D_2$$ small. Be predictable, and do not collapse.
>
> Some JEPAs of today, such as LeJEPA, have a loss of this form. I-JEPA has no second term and uses a slow copy.

<figure class="fig sketch"><svg viewBox="0 0 600 424" role="img" aria-label="PMAX of 1992 beside JEPA. In PMAX, network T1 reads one input and its output should equal the output of T2, which reads another input. In JEPA there is an extra predictor between the two outputs."><text class="sk-t sk-b" x="146" y="28" font-size="20" text-anchor="middle">PMAX, 1992</text><text class="sk-t sk-b" x="454" y="28" font-size="20" text-anchor="middle">JEPA, 2022</text><path class="sk-l0 sk-dash" d="M298.7 13.2 C301.7 93.3, 300.6 172.4, 299 409.2 M299.7 13.9 C300.6 152.2, 301.6 290.6, 300 409.5"/><path class="sk-f1" d="M30 350L122 350Q134 350 134 362L134 388Q134 400 122 400L30 400Q18 400 18 388L18 362Q18 350 30 350Z"/><path class="sk-l1" d="M30.9 351.9 C47.8 348.5, 68.5 349.4, 121.6 351.3 M29.8 349 C64.7 348.9, 97.9 350.5, 122.4 348.9 M122 350 C131.8 348.1, 134 352.7, 134.9 360.5 M121.8 350.4 C128.8 351.2, 132.8 354.7, 135.1 363.4 M134.3 360.1 C132.5 368.8, 133.8 374.9, 132 390 M134.3 362.3 C134.1 368.1, 133.4 372.5, 133 387.9 M134 388 C134.7 394, 128.6 402.1, 120.8 399.7 M135.1 386.5 C135.3 396.3, 129.7 400.1, 121.9 402 M120.6 400.4 C86.5 399.5, 49.7 401.3, 32.2 401.7 M122.6 401 C97.2 400.5, 70.2 400, 30 399.9 M30 400 C24.1 399.9, 20 393.9, 19.5 386.1 M28.3 398.4 C22.9 401.3, 17.9 396.9, 16.6 386.8 M16.6 386.5 C18.1 381.2, 18.8 372.1, 18.8 363.8 M18.2 387.5 C18 380.3, 17.3 373.6, 17.9 361.2 M18 362 C19.1 351.8, 23.6 349.1, 28.6 349.9 M19.2 362.9 C19.4 352.1, 21.1 348.4, 30 349.5 M30 350 C30 350, 30 350, 30 350 M30 350 C30 350, 30 350, 30 350"/><text class="sk-t" x="76" y="381.8" font-size="20" text-anchor="middle">input 1</text><path class="sk-l1 sk-thick" d="M75.7 346.7 C76.9 335.5, 74.5 328.9, 76.9 301.5 M76.2 346.4 C76 328, 76.9 311.7, 76.9 302.9"/><path class="sk-l1" d="M75.4 301.9 C76.9 304.9, 78.9 306.8, 81.9 313.9 M76.2 301.9 C77.3 304.1, 78.9 306.6, 82.4 313.3"/><path class="sk-l1" d="M76.6 301.5 C74.9 304.5, 74.1 306.8, 69 313.3 M76.3 302.4 C74.7 305, 73.2 307.5, 69.1 313.2"/><path class="sk-f1" d="M30 246L122 246Q134 246 134 258L134 286Q134 298 122 298L30 298Q18 298 18 286L18 258Q18 246 30 246Z"/><path class="sk-l1" d="M30.3 247.7 C46.4 246.6, 66 248.1, 122.5 244.6 M29.1 246.2 C53.9 246.6, 77.2 245.7, 122 246 M122 246 C129.4 246.5, 135.1 249.1, 132 256.8 M122.8 245.4 C129.5 244, 136 249.8, 131.9 256.3 M135.5 258.4 C132.3 267.7, 132.1 279.9, 134.3 287.9 M133.8 259 C134.5 264.5, 134.5 271.1, 134.2 286.4 M134 286 C133.9 294.4, 131.2 300, 121.3 296.4 M134.6 284.9 C134.6 295.7, 128.3 299.4, 120.5 297.3 M123.2 297.5 C97.4 298.9, 72 297.3, 32.2 297.3 M122.3 298.9 C101.5 297.7, 81.6 298.1, 30.6 298.4 M30 298 C21.9 298.9, 19.9 294.1, 19.2 286.4 M28.5 296.6 C19.6 296.1, 16.6 294.1, 17.2 285.5 M16.9 284.8 C19.3 274.4, 16.1 264.9, 15.9 257.4 M18.9 285.9 C17.2 278.1, 18.4 267.8, 18.4 258.5 M18 258 C16.4 250.1, 23.3 247.9, 31.3 244.7 M16.6 256 C18.8 248.4, 24.5 244.9, 28.7 246.4 M30 246 C30 246, 30 246, 30 246 M30 246 C30 246, 30 246, 30 246"/><text class="sk-t" x="76" y="278.8" font-size="20" text-anchor="middle">T1</text><path class="sk-f3" d="M172 350L264 350Q276 350 276 362L276 388Q276 400 264 400L172 400Q160 400 160 388L160 362Q160 350 172 350Z"/><path class="sk-l3" d="M171.1 350.6 C190.2 348.3, 209.6 350.9, 265.9 351.2 M171.5 349.4 C197.2 351.1, 222.1 349.6, 264.5 349.8 M264 350 C274.1 350, 277.4 352.1, 274.4 362 M264 349.2 C272.9 349.7, 276.2 354.8, 274.3 359.6 M277.8 363 C276.6 367.9, 277.1 374.8, 274.7 389.9 M276.8 361 C275.3 371.9, 275.5 381.8, 277 387.4 M276 388 C277.9 394.7, 272.8 399.8, 263.4 400.3 M276.5 389.2 C273.9 394.3, 272.4 400.5, 264.7 398.6 M263.7 400.4 C236.4 399, 206 400.8, 174.1 399.8 M263.7 400.9 C240.6 400.6, 218.9 400.1, 171.6 400.6 M172 400 C164.4 399, 161.8 394.5, 160 387.9 M171.6 398.7 C162 402.4, 159.5 395.9, 160.7 390.2 M157.9 388 C159.3 380.7, 161.7 372.1, 158.3 361.9 M159.4 388.5 C159.8 381.2, 159.7 375.6, 159.9 361.2 M160 362 C158.8 354.6, 161.9 348.2, 170.6 350.6 M159 363.7 C160.7 356.3, 164.8 351.6, 174.2 348.2 M172 350 C172 350, 172 350, 172 350 M172 350 C172 350, 172 350, 172 350"/><text class="sk-t" x="218" y="381.8" font-size="20" text-anchor="middle">input 2</text><path class="sk-l3 sk-thick" d="M215.8 345.4 C220 335.3, 216.3 330.3, 216.8 301.4 M217.9 346.8 C217.2 333.3, 218.3 320.2, 219 301.5"/><path class="sk-l3" d="M218.3 301.4 C219 304.8, 220.5 305.7, 224.7 313.9 M218.1 302 C220.4 305.6, 222.1 309, 224.4 312.9"/><path class="sk-l3" d="M217.9 302.6 C217 304.5, 215.7 305.8, 211.8 313.2 M218.2 301.7 C215.7 305.8, 213.5 310, 211.2 312.8"/><path class="sk-f3" d="M172 246L264 246Q276 246 276 258L276 286Q276 298 264 298L172 298Q160 298 160 286L160 258Q160 246 172 246Z"/><path class="sk-l3" d="M170.4 246.4 C188.8 246.4, 207.1 245.1, 262.4 244.5 M173.1 246.5 C204.8 246.6, 238.2 247, 264.1 246.9 M264 246 C271.7 243.9, 274.1 248.5, 275.9 258.3 M265 244.3 C273.5 247.6, 274.4 249.9, 276.1 257.5 M274.6 256.9 C277.2 265.8, 276.1 268.8, 277 287.8 M276.4 257.7 C275.8 268.6, 276.7 281.1, 276 285.9 M276 286 C277.1 295.1, 271 297.7, 263.9 297 M275.9 287.6 C278.4 293.7, 271 299.8, 263.4 298.9 M261.9 297.4 C247.4 298.4, 228.3 296.8, 174.1 299.8 M263.4 298.9 C228.7 297.8, 193.5 298.2, 172.2 299.1 M172 298 C162.2 298, 161.7 294.7, 159.7 283.9 M171.9 297 C163.7 297.3, 158.2 293.1, 161.2 283.8 M158.3 286.3 C160.6 278.3, 159 264.9, 159.8 259.9 M160 286.8 C159.8 279.1, 159.4 270, 160.4 258.5 M160 258 C160.5 248.5, 166 247.1, 173.3 245.4 M160.7 256.9 C160.1 247.6, 163.1 248, 172.9 245.2 M172 246 C172 246, 172 246, 172 246 M172 246 C172 246, 172 246, 172 246"/><text class="sk-t" x="218" y="278.8" font-size="20" text-anchor="middle">T2</text><path class="sk-l1 sk-thick" d="M77.6 241.3 C76.2 214.8, 75.8 188.7, 75.7 113.2 M75.3 241.7 C75.5 191.6, 75.1 141.4, 76.6 112.6"/><path class="sk-l1" d="M76.1 111.3 C78.1 113.5, 79.2 116.1, 83.1 122.9 M75.9 111.6 C77.5 114.1, 78.6 116.8, 83.1 123.3"/><path class="sk-l1" d="M75.7 112.5 C74.5 114.7, 72.9 116.2, 68.6 123.9 M76 112.1 C74.4 114.2, 73.3 117, 69.1 123.2"/><path class="sk-l3 sk-thick" d="M215.8 242.3 C218.4 216.5, 217.3 189.6, 217.3 112.3 M218.4 241.5 C218.5 208.7, 219.2 176.5, 217.8 111.8"/><path class="sk-l3" d="M218.3 111.7 C219 114.1, 221.4 116.5, 224.9 122.6 M218.3 112.3 C220.1 115.3, 222 118.1, 224.8 123"/><path class="sk-l3" d="M217.9 111.3 C217 113.8, 215 116.6, 212 123.5 M217.6 112 C216.2 115.5, 214.2 118.3, 211.6 122.9"/><path class="sk-fbad" d="M34 56L260 56Q272 56 272 68L272 96Q272 108 260 108L34 108Q22 108 22 96L22 68Q22 56 34 56Z"/><path class="sk-lbad" d="M32.7 57.1 C77.6 58.2, 125 56.8, 259 55.4 M33.5 55.4 C104.2 58.1, 174.4 58.4, 259.1 55.1 M260 56 C269 54.8, 272 60.4, 270.2 67.8 M259.5 57.1 C269.4 54.5, 273.4 62.1, 270.3 67.2 M272.8 66.6 C271.2 78.5, 270.7 87.3, 270.4 97.6 M272.8 68.9 C272.3 74.3, 272.3 81.9, 271.2 95.7 M272 96 C274 102.5, 268.2 109.8, 260.8 107 M271 96 C270.7 104.9, 267 108.3, 259.6 109.1 M260.2 109 C177.9 105.4, 96.2 106.3, 35.8 108.7 M259.6 108.7 C207.7 106.5, 155.4 107.1, 34 107.8 M34 108 C28 107.7, 23.5 102, 22.2 94.7 M33.2 107.5 C23.7 106.8, 21.7 101.6, 23 97.5 M22.1 95.8 C22.9 86.3, 20.8 78.4, 20.1 69 M22.6 96.8 C21.9 90.3, 22 83, 21.6 67.9 M22 68 C21 57.9, 26.3 57.7, 34.3 55.6 M21.3 66.3 C21.1 59.4, 28.4 56.4, 33.9 54.4 M34 56 C34 56, 34 56, 34 56 M34 56 C34 56, 34 56, 34 56"/><text class="sk-t" x="147" y="88.8" font-size="20" text-anchor="middle">small distance</text><text class="sk-t" x="147" y="156" font-size="19.5" text-anchor="middle">T1 itself</text><text class="sk-t" x="147" y="182" font-size="19.5" text-anchor="middle">guesses T2</text><path class="sk-f1" d="M336 350L428 350Q440 350 440 362L440 388Q440 400 428 400L336 400Q324 400 324 388L324 362Q324 350 336 350Z"/><path class="sk-l1" d="M337.6 350.1 C354.4 352.3, 375 352, 428.2 352 M335.8 350.7 C367.8 349.4, 397.6 349.1, 427.4 350.9 M428 350 C435.3 348.3, 440.3 353.4, 438.6 363 M426.6 350.8 C433.8 350.3, 439.7 352, 438.7 360.4 M441.1 361.2 C441.5 368.7, 441.8 376.7, 441.2 389.6 M439.5 363.1 C440.6 368.7, 440.8 374.3, 440.1 388.9 M440 388 C439.6 397.3, 435.8 399.6, 428.9 400.9 M438.8 385.9 C441.1 398.5, 437.2 399.4, 429.8 400.4 M426.7 402 C392 398.9, 354.5 399.1, 338.1 401.3 M426.9 400.8 C403.6 400.2, 378.2 400.1, 335.1 399.9 M336 400 C326.1 402.1, 325.5 396.7, 323.1 386.1 M336.3 399.6 C326.1 398, 324.7 398.5, 326.4 387.1 M323.1 389 C322.8 382.4, 322 375.4, 322.4 363.5 M323.1 387.2 C324.5 378.1, 323.4 370.1, 323.2 362.8 M324 362 C323.4 352.5, 329.3 348, 338.1 351.5 M323.7 364 C322.9 352.2, 328.7 348, 334.3 351.1 M336 350 C336 350, 336 350, 336 350 M336 350 C336 350, 336 350, 336 350"/><text class="sk-t" x="382" y="381.8" font-size="20" text-anchor="middle">x</text><path class="sk-l1 sk-thick" d="M382.3 345 C384.2 337.5, 381.7 329.5, 383.5 302.2 M382.1 345.9 C383 330.5, 381.7 314, 381.9 302.6"/><path class="sk-l1" d="M381.7 301.2 C383.1 304, 385 307, 388.1 312.6 M382.2 301.7 C384.5 306.2, 387.2 310.6, 388.8 313.3"/><path class="sk-l1" d="M381.2 302.4 C381 303.7, 378.6 307.1, 375.2 313.5 M382.3 302.2 C379.1 306.3, 376.5 310.8, 375.6 313.2"/><path class="sk-f1" d="M336 246L428 246Q440 246 440 258L440 286Q440 298 428 298L336 298Q324 298 324 286L324 258Q324 246 336 246Z"/><path class="sk-l1" d="M336.9 245.9 C353 248.1, 372.6 248.2, 429.1 245.3 M335.1 245.6 C357 244.9, 376.9 244.4, 427.1 245.8 M428 246 C437.4 246.6, 441.4 249.9, 440.2 259.3 M427.6 245.9 C434.5 248.1, 437.8 252.2, 440.5 258.4 M437.9 259.5 C442 267.7, 440.8 277.3, 439.1 287.5 M439.1 257.5 C439.6 265, 440.5 270.7, 439 285.3 M440 286 C438.8 293.2, 434 297.5, 429.4 297.6 M438.3 284.3 C440.5 292.9, 435.8 298.7, 428.4 295.6 M429.3 299.1 C403 298.4, 376.9 299.4, 338.1 296.9 M428.9 298.7 C410.1 297.4, 389.6 298.1, 335.6 298.4 M336 298 C328.3 296.8, 325.4 292.6, 322.7 286.5 M336.6 297.8 C327.9 297.9, 323.4 295.7, 322 285.8 M323.4 287.4 C324.1 275.7, 323.7 268.3, 324 257.1 M323.8 285.6 C324.4 275.7, 325.2 264, 323.7 257.9 M324 258 C325 250.7, 329 246.8, 336.3 246.4 M325.4 257.1 C322.4 248.6, 327 244.4, 338.1 248.1 M336 246 C336 246, 336 246, 336 246 M336 246 C336 246, 336 246, 336 246"/><text class="sk-t" x="382" y="278.8" font-size="20" text-anchor="middle">encoder</text><path class="sk-f3" d="M480 350L572 350Q584 350 584 362L584 388Q584 400 572 400L480 400Q468 400 468 388L468 362Q468 350 480 350Z"/><path class="sk-l3" d="M479.7 348.8 C498.9 352.1, 518.1 349, 570 351.9 M479.5 351 C502.3 349.4, 523.8 350.4, 571.5 349.5 M572 350 C579.7 350.1, 585.7 352.9, 584.6 360.1 M570.8 349.7 C579.9 348.8, 585.1 352.2, 585 361.6 M582.2 364.1 C583.3 367.9, 582.7 376.6, 585.8 389.5 M584.1 361.7 C583.9 372.5, 585 381.5, 583.9 388.5 M584 388 C584.8 398, 581.9 401.7, 573.5 401.5 M582.2 388.6 C581.8 396.5, 582 399.8, 569.6 402 M571.7 402 C544 398.4, 517.2 398.6, 482.1 399.4 M572.2 400.7 C551.2 400.3, 528.9 400.2, 480.9 400.6 M480 400 C472.8 401.2, 469.4 397.3, 469.9 388 M481.7 399.9 C472.3 399.1, 468.3 397.5, 467.4 390.5 M466.4 386.1 C466.1 381.9, 466.8 375.3, 468.3 361.6 M468.5 388.2 C468.3 381.2, 467.9 372.1, 467.3 362.8 M468 362 C469.5 355.3, 474 351.5, 482.1 347.9 M469.9 360.4 C466.2 356.4, 474.4 351.1, 480.5 349.8 M480 350 C480 350, 480 350, 480 350 M480 350 C480 350, 480 350, 480 350"/><text class="sk-t" x="526" y="381.8" font-size="20" text-anchor="middle">y</text><path class="sk-l3 sk-thick" d="M524.4 348.1 C523.7 337.3, 524.3 326.6, 525.3 302.2 M525.9 346.2 C525 333.6, 526.2 322.5, 526 301.3"/><path class="sk-l3" d="M526.6 302.3 C527.3 304, 528.7 306, 532.9 312.6 M526.1 301.8 C527.5 304.7, 529.7 308.6, 532.9 312.8"/><path class="sk-l3" d="M526.1 301.9 C525.3 303.6, 524 306.1, 520 313.5 M526.2 302.3 C524.2 305.7, 522.3 308.8, 519.6 313.5"/><path class="sk-f3" d="M480 246L572 246Q584 246 584 258L584 286Q584 298 572 298L480 298Q468 298 468 286L468 258Q468 246 480 246Z"/><path class="sk-l3" d="M479.1 244.6 C497.5 247.8, 515.7 245.2, 570.9 245.3 M481 246 C509.9 247.1, 539.9 245.6, 571.2 246.7 M572 246 C581.7 244.1, 582.4 249.3, 586.1 256.5 M571.8 244.8 C580.6 246.6, 583.2 252.3, 581.7 259.6 M583.5 258.1 C583.8 265.8, 586.1 270.6, 583.7 287.4 M583.7 258.4 C584.3 269.2, 583.9 280.7, 585 287 M584 286 C584 293.9, 580.1 299.6, 574 298.2 M586 286.9 C586.2 295.9, 580.5 299.1, 573.3 297.2 M569.9 299.1 C554.9 297.9, 535.2 299, 482.1 299.4 M572 298.7 C537.1 297.5, 503.6 298.2, 479.2 299.1 M480 298 C470.6 295.9, 469.3 293.2, 469.6 283.9 M482 298.2 C474 299.1, 467 294.7, 468 284.1 M466.8 284.5 C467.4 279.6, 468.5 268.3, 469.8 259.6 M467 286.5 C468.2 276.7, 467.5 266.2, 467.8 257.8 M468 258 C466.7 249.1, 473.7 246, 480.3 247.1 M467.2 258 C465.6 247.7, 472.7 247.6, 479.2 246.8 M480 246 C480 246, 480 246, 480 246 M480 246 C480 246, 480 246, 480 246"/><text class="sk-t" x="526" y="278.8" font-size="20" text-anchor="middle">encoder</text><path class="sk-l1 sk-thick" d="M379.8 243.9 C382.5 236.8, 382.1 229.4, 382.2 213.9 M381.2 241.2 C381.3 232.1, 380.9 221.8, 381.7 212.4"/><path class="sk-l1" d="M382.3 212.3 C382.7 214.2, 385.3 216.3, 389.3 223.2 M381.9 212.2 C384.9 216.2, 387 220.1, 388.7 223.2"/><path class="sk-l1" d="M381.9 211.9 C380.7 213.8, 379 216.4, 374.8 222.6 M382 211.9 C379.5 216.4, 376.4 220.3, 375.5 223.1"/><path class="sk-f2" d="M332 156L432 156Q444 156 444 168L444 196Q444 208 432 208L332 208Q320 208 320 196L320 168Q320 156 332 156Z"/><path class="sk-l2" d="M330.4 154.5 C354.1 153.1, 372.8 155.4, 431.8 157 M332.4 155 C352.8 156.7, 374.6 157.1, 433 155.6 M432 156 C439.3 156.4, 443.5 159.7, 443.2 166.8 M432.8 153.8 C441.2 158.5, 446.4 161.4, 443.6 166.5 M444.7 166 C444.3 178.3, 445.1 188.6, 446 197.3 M443.3 166.9 C443.3 173.5, 443.6 179, 444 195.3 M444 196 C443.3 201.9, 438.3 209.6, 430.1 207 M445.5 197.3 C445.6 202.3, 439.1 210.4, 432 209.5 M432.5 208.2 C400.7 209.4, 371.6 207, 334.1 206.9 M431.7 208.6 C401.2 209, 369.9 208.4, 331.8 207.4 M332 208 C324.8 206.9, 321.2 205.4, 321.3 196.3 M334.2 208.5 C322.7 205.9, 317.7 203.8, 320.5 194.8 M319.2 194.8 C320.7 185.4, 322.2 178.7, 319 167.2 M319.6 196.8 C319.5 184.8, 320.6 175.7, 320.3 166.9 M320 168 C320.4 161.3, 325.4 154.4, 330.5 155.9 M320.9 169.5 C322.1 158, 323 158.1, 330 157.8 M332 156 C332 156, 332 156, 332 156 M332 156 C332 156, 332 156, 332 156"/><text class="sk-t sk-b" x="382" y="188.8" font-size="20" text-anchor="middle">predictor</text><path class="sk-l2 sk-thick" d="M383.6 153.8 C381.7 145.5, 380.2 136.6, 383.2 111.2 M382.8 152.4 C381.5 142.4, 381.8 132.9, 381.3 111.3"/><path class="sk-l2" d="M382.1 112.2 C383.8 114.5, 384.5 116.8, 388 123.8 M381.6 111.8 C383.9 114.6, 385.6 117.9, 388.6 122.8"/><path class="sk-l2" d="M381.7 111.8 C380.2 114.1, 379.7 116.9, 375.1 123.2 M381.8 112.3 C380.2 114.8, 378.2 118.1, 375.4 123.5"/><path class="sk-l3 sk-thick" d="M523.8 240.3 C526.4 214.7, 524.1 191.4, 526.7 110.3 M525.7 242.1 C526.4 202.5, 527.7 164, 526.7 112.7"/><path class="sk-l3" d="M526.3 112.6 C526.7 113.4, 528.7 117.1, 533.4 123.5 M526 111.8 C528.5 115.9, 530.2 119.3, 532.3 123.3"/><path class="sk-l3" d="M525.9 112.2 C524.7 114.7, 523.9 117.2, 518.9 122.9 M526.2 112.3 C523.9 116.1, 521.8 119.5, 519.1 123.2"/><path class="sk-fbad" d="M342 56L568 56Q580 56 580 68L580 96Q580 108 568 108L342 108Q330 108 330 96L330 68Q330 56 342 56Z"/><path class="sk-lbad" d="M340.7 55.4 C388.8 58.6, 431.4 56.5, 568.3 57.6 M342.8 55.9 C423.3 58, 505 58.4, 567.9 55.9 M568 56 C576.6 57.3, 581.4 61.6, 581.9 66.3 M567.3 56.6 C577.1 55.4, 580.4 58.5, 577.7 66.2 M578.4 70.1 C578.3 75.4, 579.7 81.5, 579.5 97.1 M579.6 68.1 C579.1 74.8, 580.7 83.2, 579.3 95.1 M580 96 C580.1 103.7, 575.6 107.2, 567 107 M580.6 95.7 C577.9 103.5, 575.2 108.9, 568.2 109.7 M566.7 109.6 C510.3 107.5, 449.5 107.8, 343.7 106.3 M567.8 108.4 C487.2 107.6, 406.1 107.4, 341.7 108.3 M342 108 C334.1 106.6, 331 102.7, 331.8 97.1 M343.5 109 C335.7 110.5, 329.2 102.4, 330.3 98.5 M330.9 94.3 C330.2 87.8, 331.3 82.2, 331.6 66.3 M330.2 96.8 C330.4 86, 329.8 76.6, 329.5 68.6 M330 68 C328.9 60.8, 333.7 55, 344 56.1 M329.5 68.9 C331.1 59.9, 336.3 56.4, 344 57 M342 56 C342 56, 342 56, 342 56 M342 56 C342 56, 342 56, 342 56"/><text class="sk-t" x="455" y="88.8" font-size="20" text-anchor="middle">small distance</text></svg><figcaption>In short: in both, a network guesses the output of another network and not its input. Most JEPAs put a separate predictor between the two sides. The authors of PMAX thought of this too and left it out.</figcaption></figure>

The authors called it predictability maximisation, and it is often written PMAX. The tests were small, as they had to be in 1992.

## 1993 to 2006: signatures and the word "collapsed"

In 1993 a group at Bell Labs, with LeCun among the authors, had a practical problem. Is this signature real? For the training they took two copies of the same network, gave each one signature, and compared the two outputs. Because the two networks are equal, like twins, they called it a **Siamese** network. Later one copy was enough. Its output was compared with a small model of the person's last six signatures.

The output had to be tiny. The signature had to fit on the magnetic strip of a credit card, in 80 bytes. One of the networks needed only 38. Perhaps this was the first embedding with a strict budget. Training took a few days. The data came from 219 people, and the paper remarks that some of them had signed as "Mickey Mouse".

They avoided collapse with labels. The data had real pairs and forged pairs, so the network knew what should be close and what should be far.

In 2006, Raia Hadsell, Sumit Chopra and LeCun wrote down a general rule for this, known as DrLIM. Pull similar pairs together, and push the others apart until they have a certain distance. They also say what happens with similar pairs alone: it "will usually lead to a collapsed solution". Here the word appears in the sense that we use.

The price of pushing is visible in the same paper. For 30,000 similar pairs they used about 18 million pairs that were not similar. [Push apart or balance](jepa-push-apart-or-balance.md) explains why pushing gets so expensive.

## 2018 to 2021: it begins to work

After 2012 most researchers trained on labels, but not all. In 2015, [Carl Vondrick and others](https://arxiv.org/abs/1504.08023) took 600 hours of video from the web. They predicted the embedding of a picture 1 to 5 seconds ahead. They even used a hidden variable for several possible futures. The encoder of the target was not learned, but came from an older network.

Then the labels became the limit, and the old idea came back with much more computing power. At the NIPS conference in December 2016, LeCun used a picture that many still know. If intelligence is a cake, learning without labels is the cake itself, and labels are only the icing.

Five papers of this time each hold one piece of JEPA.

| Year | Paper | The piece it holds |
|---|---|---|
| 2018 | CPC | predicts the future **in embedding space**, with many wrong examples to push against |
| 2020 | SPR | predicts its own future embeddings, **given the actions**, for playing Atari games |
| 2020 | BYOL | no wrong examples. A predictor **and** a slow copy are enough |
| 2021 | VICReg | no slow copy. One term keeps every number varying, one keeps the numbers from saying the same |
| February 2022 | data2vec | hides parts of an input and predicts the embeddings of the **whole** input, for photos, speech and text |

**CPC** from DeepMind says in its abstract that it learns by "predicting the future in latent space". It is the same reason as ours: a model that rebuilds every detail wastes its capacity.

**SPR** is the one that is often forgotten. It has an encoder, a predictor that takes an action, a copy of the encoder for the target, and a loss between embeddings. Today one would call it an action-conditioned JEPA, used beside normal reinforcement learning.

After only 100,000 steps per game, its best version beat human players in 7 of 26 games. That version also changed the pictures at random, and its copy was not slow but always up to date.

**BYOL** surprised everybody. Its loss has a collapsed answer with a perfect score, and still the training did not go there. It learned without any negative examples. A linear classifier on its frozen embeddings then reached 74.3% on ImageNet. Both parts are needed: without the predictor, or without the copy, a shorter test fell to 0.3% or less.

Why it does not collapse kept theorists busy for years. [The slow teacher](jepa-the-slow-teacher.md) has the best answer so far.

**data2vec** came four months before LeCun's paper and is the nearest relative of I-JEPA.

So in early 2022 all pieces were on the table: prediction between embeddings, actions, a slow copy, and terms against collapse.

## 2022: a name and a plan

On 27 June 2022, LeCun put a position paper on the OpenReview site, *A Path Towards Autonomous Machine Intelligence*. Meta had already described its main ideas in February. It contains no experiment that made it famous. Its effect was of another kind:

- It gave the family **one name** and one drawing. Before, each method had its own story.
- It gave the predictor an optional latent $$z$$ for what $$x$$ cannot tell.
- It gave the model a **job**: to be the world model in a machine that plans. [LeCun's plan](jepa-lecuns-plan.md) is about this.
- It put JEPAs on top of each other, for long plans.

(We could not read the paper itself. This list comes from Meta's post and from the lecture notes of Anna Dawid and LeCun.)

## 2023 to 2026: from a photo to a robot

Then the name became models. All of the following numbers are from their authors.

| When | Model | What was new |
|---|---|---|
| January 2023 | I-JEPA | holes in photos. A ViT-H model was trained on ImageNet with 16 graphics cards in less than 72 hours |
| February 2024 | V-JEPA | 2 million videos, and only a loss between embeddings |
| June 2025 | V-JEPA 2 | over 1 million hours of video. For V-JEPA 2-AC, a new predictor then learned from less than 62 hours of recorded robot videos |
| November 2025 | LeJEPA | no slow copy, no stopped gradient, one extra term |
| March 2026 | LeWorldModel | a small world model trained from pixels with two terms, on one graphics card |
| March 2026 | V-JEPA 2.1 | better embeddings for each place in the picture |
| October 2026 | H-JEPA | several JEPAs on top of each other, for long plans |

Two lines run through this table. The first goes up in size: photos, videos, a robot arm. The second goes down in tricks: the slow copy disappears, and then most of the knobs. The later pages follow both.

## Leaving Meta

In November 2025 LeCun announced that he would leave Meta at the end of the year. He had been there for twelve years, five as the founding director of its research lab FAIR and seven as chief AI scientist.

What is confirmed about the new company, AMI Labs (Advanced Machine Intelligence)?

- In December 2025 the press reported its chief executive, Alexandre LeBrun, who had led the medical company Nabla. LeCun is executive chairman and stays a professor at New York University.
- On 10 March 2026 the company announced **1.03 billion dollars** of first money, about 890 million euros, from a group with five leading investors. Press reports give a value of 3.5 billion dollars before this money.
- It has offices in Paris, New York, Montreal and Singapore.
- In March 2026 it had no product, and said that the first year would be for research.

We found no product announcement up to the start of 2027. So nobody outside can say yet whether the plan works as a business. Money shows that investors believe in an idea. It is not a measurement.

## The quarrel: who was first?

On 31 March 2026 Schmidhuber published a note with a clear claim: JEPA "is essentially identical" to his PMAX of 1992. He updated it twice, the last time on 28 December 2026. The argument ran on social media through the whole year. We quote LeCun's replies as the note reproduces them, because we could not open the original posts.

**LeCun's side.** "No one is claiming it's new. You didn't invent it either." He says that ideas are cheap, and that the credit belongs to those who make them work. He also says that PMAX has no predictor of the JEPA kind, and that its errors are made large and not small.

**Schmidhuber's side.** He says that this last point confuses PMAX with his other method, PMIN, where the networks try **not** to be predictable. He points to equations 1 to 3 of the report.

Both have a reason. In PMAX as a whole, the error between the two networks is made small. But one of the ways to fill $$D_2$$ uses PMIN inside. There, small helper networks guess each number of an embedding from its other numbers, and the embedding learns to make **their** errors large.

We read the report. Here is what the pages support:

| Question | What the 1992 report shows |
|---|---|
| Is the target the output of a network? | Yes, in so many words |
| Is the error between the outputs made small? | Yes. Equation 1 is a distance to be minimised |
| Is there a term against collapse? | Yes, $$D_2$$ |
| Is there a separate predictor between two encoders? | Not in the tests. The report says that one "could introduce" such networks and calls them "unnecessary additional complexity" |
| A latent $$z$$, planning, a stack of levels? | No |
| Tests on real photos or videos? | No, small artificial tasks |

So on the direction of the error the report agrees with Schmidhuber. On the parts that were added later it agrees with LeCun. "Essentially identical" goes further than we would go. And "no predictor" hides that the authors had thought of one and decided against it. And there is a nice detail. In the same note Schmidhuber says that he does not think PMAX was so important, and that he would keep predicting pixels.

Becker and Hinton had published ten months before. The 1992 report compares itself with an even earlier report of theirs, from 1989. The Siamese paper, too, credits an earlier network for fingerprints, by Pierre Baldi and Yves Chauvin. Ideas rarely have one father.

## So what is new?

Our own judgement, after reading these papers side by side:

- **Not new:** to let networks agree, to predict an output and not an input, to see collapse, and to fight it with a second term.
- **New around 2020:** guards that work on real photos at a large scale. The surprise was that a predictor with a slow copy can be enough.
- **New in 2022:** the whole as a plan. One recipe for images, video and action, with a world model that is used for planning.
- **New since 2023:** proof that it runs. Two million videos, a robot arm that moves things after training on 62 hours of robot videos, and losses with fewer tricks.

To have an idea and to make it work are two different things, and both deserve a name in the history.

## Summary

- Becker and Hinton described collapse in January 1992 and prevented it with a score for agreement and variation.
- Schmidhuber and Prelinger predicted the output of a network, not its input, in November 1992, with a term against collapse.
- The Siamese network of 1993 stored a signature in less than 80 bytes. In 2006, DrLIM used the word "collapsed".
- CPC, SPR, BYOL, VICReg and data2vec (2018 to early 2022) brought all the pieces, now at scale.
- In 2022 LeCun gave the family a name, an optional latent $$z$$ and a place in a planning machine.
- The models grew from photos to over a million hours of video, and lost tricks on the way.
- AMI Labs was founded at the end of 2025. In March 2026 it announced 1.03 billion dollars. We found no product so far.

**Next:** [Energy](jepa-energy.md). One number that says how well two things fit, and the first step into the mathematics.

## References

1. S. Becker, G. E. Hinton. [*Self-organizing neural network that discovers surfaces in random-dot stereograms*](https://www.cs.toronto.edu/~hinton/absps/naturebecker.pdf). Nature 355, 9 January 1992.
2. J. Schmidhuber, D. Prelinger. [*Discovering Predictable Classifications*](https://people.idsia.ch/~juergen/predmax1992.pdf). CU-CS-626-92, November 1992.
3. J. Bromley et al. [*Signature Verification using a "Siamese" Time Delay Neural Network*](https://proceedings.neurips.cc/paper/1993/file/288cc0ff022877bd3df94bc9360b9c5d-Paper.pdf). 1993.
4. R. Hadsell, S. Chopra, Y. LeCun. [*Dimensionality Reduction by Learning an Invariant Mapping*](https://cs.nyu.edu/~sumit/publications/assets/cvpr06.pdf). 2006.
5. A. van den Oord et al. [*CPC*](https://arxiv.org/abs/1807.03748), 2018. M. Schwarzer et al. [*SPR*](https://arxiv.org/abs/2007.05929), 2020. J.-B. Grill et al. [*BYOL*](https://arxiv.org/abs/2006.07733), 2020. A. Bardes et al. [*VICReg*](https://arxiv.org/abs/2105.04906), 2021. A. Baevski et al. [*data2vec*](https://arxiv.org/abs/2202.03555), 2022. C. Vondrick et al. [*Anticipating Visual Representations from Unlabeled Video*](https://arxiv.org/abs/1504.08023), 2015.
6. Y. LeCun. [*A Path Towards Autonomous Machine Intelligence*](https://openreview.net/forum?id=BZ5a1r-kVsf). June 2022. Not read for this page. The open sources are [Meta's post](https://ai.meta.com/blog/yann-lecun-advances-in-ai-research/) and the [lecture notes](https://arxiv.org/abs/2306.02572).
7. [*I-JEPA*](https://arxiv.org/abs/2301.08243), [*V-JEPA*](https://arxiv.org/abs/2404.08471), [*V-JEPA 2*](https://arxiv.org/abs/2506.09985), [*LeJEPA*](https://arxiv.org/abs/2511.08544), [*LeWorldModel*](https://arxiv.org/abs/2603.19312), [*V-JEPA 2.1*](https://arxiv.org/abs/2603.14482), [*H-JEPA*](https://arxiv.org/abs/2610.06805).
8. On the company: The Decoder, [20 November 2025](https://the-decoder.com/yann-lecun-leaves-meta-to-launch-new-ai-startup/). heise online, [22 December 2025](https://heise.de/-11122545). AMI Labs, [10 March 2026](https://amilabs.xyz/updates). The Next Web, [10 March 2026](https://thenextweb.com/news/yann-lecun-ami-labs-world-models-billion).
9. J. Schmidhuber. [*Who invented JEPA?*](https://people.idsia.ch/~juergen/who-invented-jepa.html) Technical note IDSIA-3-22, version 3, 28 December 2026.
10. N. Lao. [*Notes of the conference NIPS 2016*](https://noon99jaki.github.io/publication/2016-nips.pdf). The cake is on page 7.
