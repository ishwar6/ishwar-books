---
title: "How AI Got Here: a Brain Cell Drawn as a Switch"
description: "The start of the whole story, 1943 to 1958: a doctor and a teenager turn a brain cell into logic, Turing asks his question, and a machine learns from its own mistakes."
date: 2026-10-21
tags: [history, deep-learning, llm]
series: "How AI Got Here"
series_part: 1
motif: timeline
accent: "#e0a96d"
---

In the winter of 1917 a teacher at Haverford College asked a new student what he wanted to do with his life. He did not know. But he had one question: "What is a number, that a man may know it, and a man, that he may know a number?" The teacher smiled. "Friend, thee will be busy as long as thee lives."

The student was Warren McCulloch, and he told this story [in a lecture in 1960](https://vordenker.de/ggphilosophy/mcculloch_what-is-a-number.pdf). His question led him to describe a brain cell as a switch. That is where our story begins.

> [!TIP] Welcome: what this series is
> You ask a computer a question, and it answers in full sentences. This series tells how we got here, from 1943 to 2026, in the order in which it happened. It follows neural networks up to today's assistants, then goes back for classical machine learning and for learning from reward. It ends inside a modern language model. Each page takes about 15 minutes. You meet the people, try their ideas with small numbers, and see old machines rebuilt and running.

<figure class="fig"><svg viewBox="0 0 720 360" role="img" aria-label="A timeline of seven overlapping eras of neural network AI, from the first artificial neurons in 1943 to reasoning models and agents in 2026. The later eras are much shorter than the early ones."><text class="t-title" x="10" y="22">Seven eras on one axis, 1940 to 2026</text><line class="grid" x1="250" y1="34" x2="250" y2="322"/><line class="grid" x1="354" y1="34" x2="354" y2="322"/><line class="grid" x1="458" y1="34" x2="458" y2="322"/><line class="grid" x1="562" y1="34" x2="562" y2="322"/><line class="grid" x1="666" y1="34" x2="666" y2="322"/><text class="t-note" x="10" y="52">First neurons, the perceptron</text><text class="t-tick" x="10" y="68">1943 to 1969</text><rect class="box-1" x="266.6" y="42" width="128.6" height="22" rx="4"/><text class="t-note" x="10" y="92">Rules, expert systems, winters</text><text class="t-tick" x="10" y="108">1969 to early 1990s</text><rect class="box-4" x="400.8" y="82" width="124.8" height="22" rx="4"/><text class="t-note" x="10" y="132">Backprop, CNNs, RNNs, LSTMs</text><text class="t-tick" x="10" y="148">1982 to 2006</text><rect class="box-2" x="468.4" y="122" width="124.8" height="22" rx="4"/><text class="t-note" x="10" y="172">Deep learning on GPUs</text><text class="t-tick" x="10" y="188">2006 to 2017</text><rect class="box-1" x="593.2" y="162" width="57.2" height="22" rx="4"/><text class="t-note" x="10" y="212">Transformers, pre-training</text><text class="t-tick" x="10" y="228">2017 to 2022</text><rect class="box-2" x="650.4" y="202" width="26" height="22" rx="4"/><text class="t-note" x="10" y="252">Assistants, RLHF, open models</text><text class="t-tick" x="10" y="268">2022 to 2026</text><rect class="box-3" x="676.4" y="242" width="20.8" height="22" rx="4"/><text class="t-note" x="10" y="292">Reasoning models, agents</text><text class="t-tick" x="10" y="308">2024 to 2026</text><rect class="box-4" x="686.8" y="282" width="10.4" height="22" rx="4"/><line class="axis" x1="250" y1="324" x2="700" y2="324"/><text class="t-tick" x="238" y="344">1940</text><text class="t-tick" x="342" y="344">1960</text><text class="t-tick" x="446" y="344">1980</text><text class="t-tick" x="550" y="344">2000</text><text class="t-tick" x="654" y="344">2020</text></svg><figcaption>The eras overlap, and they get shorter. This page covers the first one, up to 1958.</figcaption></figure>

> [!NOTE] One thread for the whole story
> A machine that learns needs three things. It needs a **model** with knobs to turn, **data** or experience that shows what is good, and **compute** to turn the knobs many times. In each era, look for the one that is missing.

## Before the machines: the brain is made of cells

At the end of the 1800s, people could look at brain tissue, but they saw a tangle. The Italian doctor Camillo Golgi found a stain that colours only a few cells, and colours them completely. The Spanish scientist Santiago Ramón y Cajal used that stain, and drew what he saw by hand.

<figure class="narrow"><img src="/img/writings/history/img-cajal.png" alt="Three hand-drawn columns of human cortex by Ramón y Cajal, showing many neurons with branching fibres in layers" loading="lazy" /><figcaption>Neurons in three areas of the human cortex, drawn by Santiago Ramón y Cajal and published in 1899. Public domain, via Wikimedia Commons.</figcaption></figure>

The two men read the same kind of picture in opposite ways. Golgi believed in one connected web. Cajal saw separate cells that touch. They shared the Nobel Prize in Physiology or Medicine in 1906. Cajal used his lecture to defend the cells, and still left a door open:

> "We cannot reject, a priori, the possibility that the inextricable forest of the brain [...] does not still possess some enigmatic system of filaments binding the neuronal whole."
>
> Santiago Ramón y Cajal, Nobel Prize in Physiology or Medicine 1906, [Nobel lecture](https://www.nobelprize.org/uploads/2018/06/cajal-lecture.pdf), 1906

The brain cell got a name: the **neuron**. It has many thin branches that collect signals from other cells. It has one long fibre that sends a signal on.

## 1943: McCulloch and Pitts

### How the idea came

McCulloch studied philosophy and psychology, and then became a doctor to learn how the nervous system works. In the 1920s he looked for the smallest possible event of the mind. He called it a "psychon". It should either happen or not happen, and nothing in between.

Then came the link. "In 1929 it dawned on me that these events might be regarded as the all-or-none impulses of neurons," he said in the same lecture. A neuron fires or it does not. A statement in logic is true or it is false. Perhaps a net of neurons is a net of statements.

For more than ten years he could not make the mathematics work. Signals that run in a circle defeated him. In Chicago he met Walter Pitts, "then in his teens, who promptly set me right in matters of theory". Their joint paper came out in 1943.

<figure class="narrow"><img src="/img/writings/history/h1-pitts.jpg" alt="Two men with glasses lean over a frog that one of them holds on his open hand" loading="lazy" /><figcaption>Walter Pitts and Jerome Lettvin with a frog from their later experiments on vision. Photo uploaded by Iapx86, CC BY-SA 3.0, via Wikimedia Commons.</figcaption></figure>

> [!PAPER] McCulloch and Pitts (1943), A Logical Calculus of the Ideas Immanent in Nervous Activity · page 1 of the 1990 reprint
> [![The title and abstract of the 1943 paper, with the words all-or-none and can be treated by means of propositional logic marked](/img/writings/history/h1-mcculloch.png)](/img/writings/history/h1-mcculloch.png)
>
> **What it says:** because nerve activity is "all-or-none", neural events "can be treated by means of propositional logic".
>
> **What it means:**
>
> Propositional logic is the logic of AND, OR and NOT. The authors say that you can write down what a net of neurons does as a formula. They also go the other way. Give them a formula of the right kind, and they can build a net that computes it.

### The switch

Think of a light that turns on only when enough of its switches are pressed. That is the whole model.

> [!DEFINITION] Artificial neuron
> A small unit of computation. It takes several numbers, combines them into one, and gives an output. In the 1943 version, inputs and output are only 0 or 1. The output is 1 when enough inputs are 1. "Enough" is a fixed number, the **threshold**.

<figure class="fig sketch"><svg viewBox="0 0 600 360" role="img" aria-label="Two small neurons with two inputs each. The first needs 2 signals to fire, so it computes AND. The second needs 1 signal, so it computes OR."><text class="sk-t sk-c1 sk-b" x="145" y="36" font-size="24" text-anchor="middle">A and B</text><circle class="sk-f0" cx="55" cy="110" r="26"/><path class="sk-l0" d="M46.7 85.2 C51 83, 57.6 82.6, 62.7 84.7 C67.7 86.7, 74.3 92.5, 76.9 97.4 C79.5 102.3, 79.2 108.8, 78.1 114.1 C77 119.4, 74.5 125.4, 70.5 129.2 C66.6 133, 59.8 136.8, 54.6 136.9 C49.3 137.1, 42.9 133.7, 38.8 130 C34.7 126.3, 30.7 120.3, 30 114.7 C29.3 109.1, 31.8 101.3, 34.6 96.3 C37.4 91.3, 44.6 86.6, 46.9 84.8 C49.2 83, 48.2 85, 48.5 85.5 M66.6 86.4 C71 88.8, 75.9 95.3, 77.8 100.5 C79.7 105.8, 79.3 112.5, 78 117.8 C76.6 123.1, 73.8 129.3, 69.7 132.4 C65.6 135.6, 58.7 137.6, 53.3 136.8 C47.8 136, 40.6 131.9, 37.1 127.5 C33.5 123.2, 32.5 116.4, 32 110.7 C31.5 105, 31.5 97.8, 34.2 93.4 C37 89.1, 43.3 85.6, 48.5 84.5 C53.7 83.5, 62.2 87.1, 65.3 87.4 C68.4 87.6, 67 85.5, 67 86"/><text class="sk-t sk-b" x="55" y="116.8" font-size="20" text-anchor="middle">A</text><circle class="sk-f0" cx="55" cy="220" r="26"/><path class="sk-l0" d="M67 196.5 C71.6 198.8, 75.4 205.2, 77.4 210.2 C79.5 215.3, 80.7 221.5, 79.3 226.8 C77.9 232.1, 73.6 238.7, 68.9 242 C64.2 245.4, 56.4 247.6, 51.1 246.9 C45.7 246.2, 39.8 241.9, 36.5 237.8 C33.2 233.6, 31.9 227.3, 31.5 221.8 C31.1 216.3, 31.4 209, 34.3 204.5 C37.2 200, 42.6 195.7, 48.7 195.1 C54.8 194.4, 66.4 198.7, 70.8 200.6 C75.2 202.5, 75 206.1, 74.9 206.5 M61.7 195.2 C66.5 196.5, 71.5 202.1, 74.8 206.8 C78 211.6, 81.7 218.5, 80.9 223.8 C80.1 229, 74.2 234.6, 70.1 238.3 C66 242.1, 61.3 246, 56.4 246.2 C51.5 246.4, 44.4 243.1, 40.4 239.5 C36.4 235.8, 33.6 229.9, 32.5 224.3 C31.4 218.8, 31.2 211, 33.5 206.2 C35.7 201.5, 41.2 197.7, 46.1 195.9 C50.9 194.1, 60 195.7, 62.6 195.3 C65.1 194.9, 61.7 193.4, 61.3 193.7"/><text class="sk-t sk-b" x="55" y="226.8" font-size="20" text-anchor="middle">B</text><path class="sk-l1 sk-thick" d="M84.7 118.7 C94 122, 99.3 129.8, 123.9 145.5 M85.2 118.4 C99.8 128.3, 115.6 140.2, 123.9 146.9"/><path class="sk-l1" d="M122.4 145.9 C119.9 146.3, 118 145.7, 109.3 145.5 M123.2 145.9 C120 145.3, 117.4 145.2, 109.7 145"/><path class="sk-l1" d="M123.6 145.5 C122.1 143.9, 121.6 141.6, 117.7 134.1 M123.3 146.4 C122.2 143.6, 121.1 140.7, 117.9 134.1"/><path class="sk-l1 sk-thick" d="M85.3 213.7 C90.9 206.6, 99.8 202.4, 123.5 182.6 M84.1 212.2 C94.9 205.6, 104.4 197.5, 123 184"/><path class="sk-l1" d="M122.7 184.2 C121.9 186.1, 121.2 189.4, 118.7 196.4 M122.8 183.8 C121.4 187.5, 119.8 190.3, 118.2 195.9"/><path class="sk-l1" d="M122.2 183.8 C121 183.6, 117.1 185.2, 109.6 185 M123 184.3 C118.8 184.4, 115.3 184.8, 110.4 185"/><circle class="sk-f1" cx="165" cy="165" r="46"/><path class="sk-l1" d="M146.9 123 C153.5 119.3, 163.6 120.2, 171.4 121.7 C179.3 123.1, 187.9 126.7, 193.8 131.9 C199.8 137.1, 205.2 145.1, 207.3 152.8 C209.4 160.6, 208.9 170.9, 206.6 178.5 C204.3 186, 199.5 193.2, 193.5 198.3 C187.5 203.3, 178.5 207.5, 170.6 208.7 C162.7 209.8, 153.2 208.7, 146 205.3 C138.8 201.9, 131.5 195, 127.3 188.5 C123.1 181.9, 120.8 173.9, 121 165.8 C121.3 157.6, 123.8 147, 128.8 139.7 C133.8 132.4, 146.3 125, 151 122 C155.7 118.9, 156.7 120.5, 156.9 121.4 M144.5 123.6 C151 119.7, 162.9 120.2, 170.8 121 C178.7 121.8, 186.4 123.7, 192.1 128.6 C197.8 133.4, 202.3 142.4, 205 150.2 C207.8 158, 210.2 167.6, 208.6 175.4 C207.1 183.3, 201.4 191.6, 195.6 197.1 C189.9 202.5, 181.8 206.5, 174.1 208 C166.4 209.6, 156.7 209.3, 149.6 206.3 C142.4 203.3, 135.7 196.6, 131.2 190 C126.6 183.4, 123 174.6, 122.3 166.6 C121.6 158.7, 123.1 149.2, 127.1 142.3 C131.1 135.3, 143.2 127.8, 146.2 125 C149.3 122.3, 145.2 124.9, 145.4 125.7"/><text class="sk-t sk-b" x="165" y="175.2" font-size="30" text-anchor="middle">2</text><path class="sk-l1 sk-thick" d="M214.7 166.6 C224.4 165.5, 232.9 163, 258.4 165.3 M215.7 164.2 C229.4 165.1, 244.1 166, 256.7 163.9"/><path class="sk-l1" d="M256.4 165.2 C254.2 166.2, 251.9 167.1, 245.3 171.2 M257.4 165.2 C252.8 167.3, 248.7 169.9, 245.9 172"/><path class="sk-l1" d="M257.6 164.7 C254.9 163.3, 252.5 161.9, 245.7 158.7 M256.7 164.9 C253 162.3, 248.6 159.7, 246.1 158.5"/><text class="sk-t" x="145" y="288" font-size="20" text-anchor="middle">fires when 2 or</text><text class="sk-t" x="145" y="314" font-size="20" text-anchor="middle">more inputs are on</text><text class="sk-t sk-c3 sk-b" x="445" y="36" font-size="24" text-anchor="middle">A or B</text><circle class="sk-f0" cx="355" cy="110" r="26"/><path class="sk-l0" d="M344.8 86 C349 83.4, 356.4 82.8, 361.2 84.1 C366 85.4, 370.6 89.4, 373.7 93.9 C376.8 98.5, 380.1 105.5, 379.8 111.2 C379.4 117, 375.5 124.4, 371.8 128.5 C368 132.6, 362.2 135, 357.2 135.8 C352.3 136.5, 346.4 136, 342.2 133 C337.9 130.1, 333.5 123.4, 331.8 117.9 C330 112.3, 328.8 105.5, 331.6 99.9 C334.4 94.3, 345.1 86.7, 348.7 84.1 C352.2 81.4, 352.9 83.4, 352.7 84 M344.6 87.4 C349 85.1, 355.6 84.8, 360.8 85.9 C366.1 87.1, 373 89.8, 376.1 94.4 C379.3 98.9, 380.3 107.3, 379.5 113.2 C378.8 119.1, 375.6 125.7, 371.9 129.8 C368.1 133.9, 362 137.5, 357.1 137.8 C352.1 138.1, 346.5 135.1, 342.2 131.5 C337.9 128, 332.7 121.9, 331.2 116.4 C329.7 111, 331.1 104, 333 98.8 C335 93.6, 341 87.1, 343 85.2 C345 83.3, 344.8 86.7, 345.1 87.3"/><text class="sk-t sk-b" x="355" y="116.8" font-size="20" text-anchor="middle">A</text><circle class="sk-f0" cx="355" cy="220" r="26"/><path class="sk-l0" d="M362.8 194.7 C367.5 196.3, 372.7 202.7, 375.3 207.8 C377.9 212.9, 379.2 219.7, 378.4 225.2 C377.6 230.6, 374.2 236.9, 370.3 240.4 C366.5 244, 360.6 246.2, 355.3 246.3 C349.9 246.5, 342.5 244.9, 338.4 241.1 C334.3 237.4, 331.4 229.5, 330.7 223.9 C329.9 218.2, 331.2 212.1, 333.8 207.2 C336.4 202.3, 341.1 196.5, 346.4 194.5 C351.7 192.5, 362.2 195, 365.6 195.3 C369 195.6, 366.7 195.9, 366.7 196.5 M365.6 195.3 C370.3 197.1, 377.4 203.2, 379.4 208.6 C381.5 214.1, 379.9 222.6, 378 228.1 C376.2 233.7, 373 238.9, 368.3 241.9 C363.7 245, 355.2 247, 349.9 246.4 C344.7 245.7, 339.8 242.4, 336.8 238 C333.8 233.6, 331.7 225.8, 331.7 219.9 C331.8 214, 334.4 206.6, 337.2 202.3 C340 198, 343.8 195.3, 348.6 194.2 C353.4 193.1, 362.9 195.1, 366.1 195.6 C369.4 196.1, 368.1 197.1, 368.1 197.4"/><text class="sk-t sk-b" x="355" y="226.8" font-size="20" text-anchor="middle">B</text><path class="sk-l3 sk-thick" d="M382.8 118.3 C394.2 123.9, 400.7 128.7, 422.3 146.3 M385.4 117.5 C393.3 124.4, 403.4 131.4, 422.8 145.8"/><path class="sk-l3" d="M423.3 145.7 C420 145.5, 418.5 145.4, 410.3 144.3 M423.3 146.3 C419.8 146.1, 416.4 145.5, 410.1 144.6"/><path class="sk-l3" d="M422.9 145.3 C422.2 143.1, 420.6 141.3, 418.7 134.4 M422.6 146 C421.5 142.8, 420 138.9, 418.3 133.7"/><path class="sk-l3 sk-thick" d="M383.4 213.2 C391.1 208.6, 401.2 201.4, 421.8 183.4 M384.4 211.3 C396.6 204.2, 407.9 195.8, 422 183"/><path class="sk-l3" d="M423.6 184 C421.9 186.8, 421.7 189.1, 418.1 196.7 M422.9 184.2 C421.7 188.2, 419.8 192.1, 417.8 196.3"/><path class="sk-l3" d="M423.1 183.6 C421.1 184.4, 417.6 184.9, 410.6 185.3 M423.1 184 C418.6 184.5, 413.5 184.6, 410 185.4"/><circle class="sk-f3" cx="465" cy="165" r="46"/><path class="sk-l3" d="M443 127.2 C449 122.6, 457.5 119.2, 465.4 119.3 C473.3 119.4, 483.8 122.9, 490.4 127.7 C496.9 132.5, 501.9 140.5, 504.7 148 C507.4 155.5, 508.2 164.5, 506.9 172.5 C505.6 180.5, 502 189.7, 497 195.8 C492 201.8, 484.2 206.9, 476.7 208.8 C469.2 210.8, 459.6 210, 451.9 207.5 C444.3 204.9, 435.7 199.8, 430.8 193.7 C426 187.5, 423.3 178.5, 422.6 170.6 C422 162.6, 423.1 153.5, 426.9 145.8 C430.7 138.2, 441.8 128.2, 445.6 124.7 C449.4 121.1, 449.4 123.8, 449.6 124.5 M467 121.3 C474.5 121, 483.1 124.8, 489.7 129 C496.3 133.2, 503.8 139.6, 506.6 146.5 C509.4 153.5, 508 162.8, 506.6 170.9 C505.2 179.1, 503.6 189.4, 498.3 195.6 C493 201.9, 482.7 206.5, 474.7 208.3 C466.8 210.1, 457.9 208.8, 450.7 206.6 C443.5 204.4, 436.2 200.8, 431.5 194.9 C426.9 189, 423.8 179.6, 422.7 171.1 C421.7 162.6, 421.8 151.2, 425.3 143.8 C428.7 136.4, 436.6 131, 443.3 126.8 C450 122.6, 461.8 119.6, 465.5 118.6 C469.1 117.6, 465.3 119.9, 465.2 120.6"/><text class="sk-t sk-b" x="465" y="175.2" font-size="30" text-anchor="middle">1</text><path class="sk-l3 sk-thick" d="M512.8 166.1 C524.6 163.1, 530 166.3, 556.8 166.1 M515.9 165.4 C530.9 165.3, 547.8 165.3, 557.8 165.1"/><path class="sk-l3" d="M557.3 165 C554.3 167, 552.4 168.4, 546.2 171.5 M556.7 164.9 C554.8 166.4, 552.3 167.6, 545.5 171.6"/><path class="sk-l3" d="M556.9 164.6 C554.9 163.9, 553 161.5, 545.2 159 M556.8 165.4 C554.4 163.2, 551.5 161.9, 545.7 158.1"/><text class="sk-t" x="445" y="288" font-size="20" text-anchor="middle">fires when 1 or</text><text class="sk-t" x="445" y="314" font-size="20" text-anchor="middle">more inputs are on</text><path class="sk-l0 sk-dash" d="M298.9 21.5 C299.3 82.1, 299.7 142.8, 299.5 330.1 M299.9 20.2 C302.4 100.6, 303.2 182, 300 329.5"/><text class="sk-t" x="300" y="350" font-size="20" text-anchor="middle">Same cell. Only the threshold changed.</text></svg><figcaption>With a threshold of 2, the cell fires only when both inputs are on. With a threshold of 1, either input is enough. There were also inputs that could forbid the cell to fire. Add one input that is always on, and a forbidding input gives NOT.</figcaption></figure>

AND, OR and NOT are the parts from which every logic circuit is made. So nets of these cells can do what logic circuits do. The last lines of the theory go further. With a tape to write on, a net can compute what a Turing machine can, and nothing more. John von Neumann used the paper when he taught the theory of computing machines, McCulloch recalled.

### What was missing

Who sets the threshold, and who decides which cell connects to which? In 1943 the answer was: a person. The authors knew that real brains change with experience. They showed that learning could be imitated by a fixed net with circles in it. They gave no method by which a net could find its own connections.

In 1949 the psychologist Donald Hebb offered a guess about living brains in his book [*The Organization of Behavior*](https://pure.mpg.de/rest/items/item_2346268_3/component/file_2346267/content). If cell A often helps to fire cell B, some change makes A better at firing B. Practice strengthens the link. It was an idea about biology, in words, and not yet a recipe for a machine.

## 1950: Turing asks the question

In 1950 the British mathematician Alan Turing published ["Computing Machinery and Intelligence"](https://courses.cs.umbc.edu/471/papers/turing.pdf). He found the question "Can machines think?" "too meaningless to deserve discussion". So he replaced it with a game.

A judge exchanges typed messages with a person and a machine, and must say which is which. He called it the **imitation game**. We call it the Turing test.

<figure class="narrow"><img src="/img/writings/history/img-turing.jpg" alt="A black-and-white school portrait of Alan Turing as a teenager in a suit and tie" loading="lazy" /><figcaption>A passport photo of Alan Turing at about 16, taken around 1928. Photographer possibly Arthur Reginald Chaffin. Public domain, via Wikimedia Commons.</figcaption></figure>

He also made a forecast with numbers, which is rare and brave. Here it is next to what he needed:

| Turing's forecast of 1950 | His number |
|---|---|
| When | in about 50 years, so around 2000 |
| Memory of the computer | about 10⁹, which he counted in binary digits (bits) |
| Length of the talk | 5 minutes |
| Result | the average judge is right no more than 70% of the time |

10⁹ bits is 125 million bytes, or 125 MB. A phone of today has dozens of times more working memory. Memory was not the missing part.

The boldest part of the paper comes near the end. Why write a program for an adult mind at all?

> "Instead of trying to produce a programme to simulate the adult mind, why not rather try to produce one which simulates the child's?"
>
> Alan Turing, [Computing Machinery and Intelligence](https://courses.cs.umbc.edu/471/papers/turing.pdf), 1950

Build a simple "child machine", he said, and then teach it. He had tried it himself with rewards and punishments. He admitted that his teaching method was "too unorthodox for the experiment to be considered really successful". The rest of this series is about that one suggestion.

## 1956: a summer school names the field

In the summer of 1956 a workshop at Dartmouth College gave the field its name. Four people had asked for the money a year before: John McCarthy, Marvin Minsky, Nathaniel Rochester and Claude Shannon. Their proposal is usually given as the first use of the words "artificial intelligence".

> [!PAPER] McCarthy, Minsky, Rochester and Shannon (1955), A Proposal for the Dartmouth Summer Research Project on Artificial Intelligence · page 2
> [![The first paragraph of the Dartmouth proposal, with the conjecture that every aspect of learning or any other feature of intelligence can in principle be so precisely described that a machine can be made to simulate it highlighted](/img/writings/history/h-dartmouth.png)](/img/writings/history/h-dartmouth.png)
>
> **What it says:** the authors propose a 2 month, 10 man study. It rests on a guess that "every aspect of learning or any other feature of intelligence" can be described so precisely "that a machine can be made to simulate it".
>
> **What it means:**
>
> If you can describe thinking, you can program it. The same page lists "Neuron Nets" as one topic among seven. So two roads were open from the first day. On one, people write the description. On the other, the machine learns it. For about thirty years, most of the money went to the first road.

## 1958: the perceptron learns

### A psychologist with a different question

Frank Rosenblatt was a psychologist at the Cornell Aeronautical Laboratory in Buffalo. He did not begin with logic. He began with memory: in what form does a brain keep what it has seen?

Some people thought of stored pictures. Rosenblatt took the other side. [His 1958 paper](https://homepages.math.uic.edu/~lreyzin/papers/rosenblatt58.pdf) says that what we keep "must somehow be stored as a preference for a particular response". Nothing is filed. Connections change, and the next answer comes out different.

He also said why he left logic behind. Brains are wired partly by chance, and no two are the same. So he used the mathematics of probability, which can describe a system whose exact wiring nobody knows.

On 7 July 1958 he and the US Office of Naval Research showed the idea to the press. An IBM 704, a computer the size of a room, got punch cards marked on the left or on the right. [After 50 trials](https://news.cornell.edu/stories/2019/09/professors-perceptron-paved-way-ai-60-years-too-soon) it had taught itself to tell them apart. That first perceptron was a program. The machine made of wires, the **Mark I Perceptron**, came after it.

<figure><img src="/img/writings/history/img-mark1.png" alt="A labelled photograph of the Mark I Perceptron: a camera on a stand in front of racks of wiring, with labels for the sensory units, the association units, the response panel and the plugboard" loading="lazy" /><figcaption>The Mark I Perceptron, Figure 2 of its operators' manual of 15 February 1960. The camera on the left is its eye. Picture credited to John C. Hay and Albert E. Murray, public domain, via Wikimedia Commons.</figcaption></figure>

### One neuron with knobs

> [!DEFINITION] Weight and bias
> A **weight** is a number that says how much one input matters. A positive weight pushes the output up, and a negative weight pushes it down. The **bias** is one extra number that moves the threshold, so the neuron fires more or less easily.

Go back to the switch with a threshold of 2. Instead of asking "are there 2 signals?", you can subtract a little less than 2 and ask "is anything left?". That is the bias. And some inputs may matter more than others. That is the weights. In Python the whole neuron is two lines:

```python
score = w1 * x1 + w2 * x2 + b
y = int(score > 0)
```

For any number of inputs, mathematics writes it like this:

$$
y = \begin{cases} 1 & \text{if } \sum_{i} w_i x_i + b > 0 \\ 0 & \text{otherwise} \end{cases}
$$

Here $$x_i$$ is input number $$i$$, and $$w_i$$ is its weight. The sign $$\sum_i$$ says: multiply each input by its weight, and add the results. Then add the bias $$b$$. The output $$y$$ is 1 when the total is above zero, and 0 when it is not.

Take two inputs, with $$w_1 = w_2 = 1$$ and $$b = -1.5$$. For the input $$(1, 1)$$ the total is $$1 + 1 - 1.5 = 0.5$$, so $$y = 1$$. For $$(1, 0)$$ the total is $$1 - 1.5 = -0.5$$, so $$y = 0$$.

This perceptron computes AND. We chose the numbers by hand, as people did in 1943. They also have a shape. The places where the total is exactly 0 form a straight line. On one side the neuron says 1, on the other side 0.

### The rule that turns the knobs

Now comes the new part. Show the machine an example. If its answer is right, leave it alone. If it is wrong, move each weight a little in the direction that would have helped.

$$
w_i \leftarrow w_i + \eta\,(t - y)\,x_i
$$

The arrow means "replace with". The letter $$t$$ is the correct answer. The symbol $$\eta$$ (eta) is the **learning rate**, a small number that sets the size of a step.

The error $$(t - y)$$ is $$+1$$ if the machine said 0 and should have said 1. It is $$-1$$ in the opposite case, and 0 when the answer is right. The last factor, $$x_i$$, protects inputs that were off. They had no part in the mistake, so their weights stay. The bias follows the same rule, with $$x_i$$ replaced by 1.

Start with all weights and the bias at 0, and $$\eta = 1$$. Show $$(1, 1)$$ with the answer $$t = 1$$. The total is 0, which is not above 0, so $$y = 0$$ and the error is $$+1$$. Both weights and the bias become 1. Show $$(1, 1)$$ again: the total is 3, and the answer is right.

<figure class="fig sketch"><svg viewBox="0 0 600 390" role="img" aria-label="The learning rule as a loop. Show a card, the machine answers, compare with the teacher. Right: change nothing. Wrong: push each weight that took part, then show the next card."><path class="sk-f4" d="M32 30L168 30Q180 30 180 42L180 94Q180 106 168 106L32 106Q20 106 20 94L20 42Q20 30 32 30Z"/><path class="sk-l4" d="M29.8 28.6 C61.1 31.2, 86.5 30.9, 166.3 28.6 M31.4 29.8 C78.5 31.4, 127.7 31.4, 167.9 29.2 M168 30 C175.1 28.6, 179.7 33.7, 180.5 43.7 M168.7 30.6 C178.4 29.5, 180.5 33.7, 180.7 44.2 M180 43.9 C180.7 59.9, 181.3 74.3, 179.6 96 M179.3 42.1 C178.9 56.4, 180.1 69.2, 180.4 94.9 M180 94 C178.6 101.7, 175.1 105.9, 166.7 108.2 M181.3 94.6 C178.9 100.7, 173.5 107, 165.7 103.7 M168.2 105.5 C119.4 107.8, 67.1 106.1, 34.2 107.3 M167 107 C135.5 105.4, 101.7 105.8, 33 105.8 M32 106 C25.6 107.8, 22 101.5, 18.3 92.6 M33.5 104.3 C24.5 108.1, 19 103.1, 22.3 95.2 M19.6 95.7 C22.1 75, 21.7 61.4, 20.4 43.3 M19.5 92.9 C19.2 74, 19.7 55.8, 20.3 42.6 M20 42 C20.7 35.7, 24.5 28.4, 33.3 28 M20.8 43.6 C21.5 33.3, 24.8 30.8, 33.6 31.7 M32 30 C32 30, 32 30, 32 30 M32 30 C32 30, 32 30, 32 30"/><text class="sk-t sk-b" x="100" y="74.8" font-size="20" text-anchor="middle">show a card</text><path class="sk-l0 sk-thick" d="M184.9 69.9 C191 66.9, 200.9 67.9, 221.6 69.3 M183.8 67 C198.7 67.2, 211.8 68.8, 222.4 66.9"/><path class="sk-l0" d="M221.9 68.3 C220.2 68.7, 217.2 70.8, 211.2 74.5 M222.1 68.1 C217.6 70.4, 213.6 73.3, 211.2 75"/><path class="sk-l0" d="M221.4 67.9 C219.3 67.2, 217.7 65.5, 210.1 62 M222.2 67.9 C219.4 66.2, 217.2 64.9, 210.5 61.5"/><path class="sk-f1" d="M238 30L362 30Q374 30 374 42L374 94Q374 106 362 106L238 106Q226 106 226 94L226 42Q226 30 238 30Z"/><path class="sk-l1" d="M239.6 28.5 C263.3 30.5, 289.6 30.7, 361.2 30.3 M239 31 C268 29.8, 297.3 29.5, 361.6 30.3 M362 30 C371.1 31, 374.8 34.1, 376 44 M363.7 29.7 C368 31.3, 372.6 32.7, 376.5 41.1 M375.2 41.8 C374.1 54.9, 373.2 67.2, 375.9 95.9 M375 42.8 C374.5 56.6, 374.3 71.4, 373.3 93.2 M374 94 C371.9 104, 371.7 105.8, 361.2 106.9 M374.7 95 C372.3 102.1, 371.1 108.4, 363.4 106 M360.4 104.6 C327.7 109.3, 299 108.5, 240.2 104.8 M362.9 107 C313.9 107.1, 267.3 106.1, 237.3 106.3 M238 106 C229.4 104.5, 227.9 103.7, 224 94.9 M239.7 104.6 C232.2 104.9, 223.7 102.3, 223.8 95.8 M225.9 96 C225.1 74.1, 225.1 55.1, 228 40.9 M226.2 93.2 C225.6 83.8, 225.8 72, 226.8 41.7 M226 42 C224 33.5, 230.2 31.2, 237.5 31.2 M224.1 40.8 C226.9 33.6, 229.1 31.3, 238.3 27.7 M238 30 C238 30, 238 30, 238 30 M238 30 C238 30, 238 30, 238 30"/><text class="sk-t sk-b" x="300" y="62" font-size="20" text-anchor="middle">machine</text><text class="sk-t" x="300" y="87.6" font-size="20" text-anchor="middle">answers</text><path class="sk-l0 sk-thick" d="M378.3 69.7 C383.6 68.2, 392.4 69.6, 416.5 66.6 M377.1 68.2 C388 68.8, 397.5 67.8, 416 68"/><path class="sk-l0" d="M415.7 68.2 C413.7 69, 411.8 71.3, 405.5 75.1 M415.8 67.8 C412.7 70.1, 409.4 71.4, 405 74.6"/><path class="sk-l0" d="M415.2 67.8 C414.4 66, 410.9 66, 404.4 61.1 M416 68.3 C412.3 66.1, 409.4 64.1, 405.2 61.1"/><path class="sk-f0" d="M432 30L568 30Q580 30 580 42L580 94Q580 106 568 106L432 106Q420 106 420 94L420 42Q420 30 432 30Z"/><path class="sk-l0" d="M432.9 28.3 C458.3 33.3, 486 29.6, 568.1 32.1 M432.3 30 C476.2 29.4, 518.3 28.8, 567.2 29.2 M568 30 C574.7 29, 581.9 34.5, 579.2 40 M566.3 28.7 C574.7 28.1, 581.8 31.8, 579.2 43.1 M578 44.2 C580.9 60.2, 578.4 76.6, 579.8 95.8 M580.6 41.3 C580.8 56.8, 581.3 71.4, 580.5 93.7 M580 94 C581.5 101.9, 575.9 105.7, 567.7 105.7 M580.2 95.4 C577.6 103.5, 575.7 104.6, 568.1 108.2 M569 108.1 C518.9 103.1, 471.6 103.2, 434.1 106.8 M568.7 106.9 C524.6 106.5, 481 106.4, 431.9 106.8 M432 106 C425.5 105.5, 421.8 101.6, 422.1 92.9 M434 104.9 C422.9 106.8, 421.4 101.5, 418.4 96.5 M420.3 92 C420.5 83.6, 420.8 69.6, 419.1 42.9 M420.8 93.5 C420.9 80.9, 420.7 67.3, 419.1 42.9 M420 42 C419.6 35.7, 423.9 29.7, 434.1 30 M419.8 42.3 C420.4 34, 426.5 31.8, 431 28.7 M432 30 C432 30, 432 30, 432 30 M432 30 C432 30, 432 30, 432 30"/><text class="sk-t sk-b" x="500" y="62" font-size="20" text-anchor="middle">teacher</text><text class="sk-t" x="500" y="87.6" font-size="20" text-anchor="middle">checks</text><path class="sk-lbad sk-thick" d="M539.7 111.6 C540.7 125.9, 540.9 138.6, 541.4 186.3 M540.7 109.2 C539.4 136, 539.8 162.9, 539.7 184.9"/><path class="sk-lbad" d="M539.4 186.2 C538.1 183.7, 536.7 181, 532.7 174.3 M540.4 186.2 C537.4 181.9, 534.9 177.9, 533.4 175.2"/><path class="sk-lbad" d="M540.6 185.7 C541.4 183.3, 542.6 181.1, 546.6 175.3 M539.7 185.9 C542.9 181.5, 545.3 177.2, 546.9 175.1"/><text class="sk-t sk-cbad" x="526" y="156" font-size="20" text-anchor="end">wrong</text><path class="sk-l3 sk-thick" d="M440.3 108.3 C404.1 123, 365.5 139.2, 250.9 185.5 M439.7 109 C401 125.6, 361.2 142.3, 251 186.3"/><path class="sk-l3" d="M249.7 186.5 C251.4 184.5, 252.6 181.7, 257.1 176.4 M250 186.1 C251.7 183.4, 253.8 181.3, 257.6 175.7"/><path class="sk-l3" d="M249.2 186.1 C253.1 186.6, 255.2 186.7, 262.6 188.2 M250.1 185.8 C252.9 186.2, 256.3 186.8, 262.8 188"/><text class="sk-t sk-c3" x="300" y="146" font-size="20" text-anchor="middle">right</text><path class="sk-f3" d="M72 192L268 192Q280 192 280 204L280 256Q280 268 268 268L72 268Q60 268 60 256L60 204Q60 192 72 192Z"/><path class="sk-l3" d="M72.9 191.1 C110.1 192.9, 152.3 193.3, 268.6 190.5 M72.8 192.9 C125.6 191.7, 178.7 191.1, 268.3 191.5 M268 192 C276 191.8, 279.5 194, 281.9 205.9 M269.2 193.5 C274.6 192.1, 279.8 196, 282.4 204.7 M280.2 205.9 C278.7 217.1, 281.2 231.5, 281.6 257.7 M281 204.5 C281.4 221.7, 281.1 240.9, 279.8 255.5 M280 256 C277.9 265.8, 277.1 269.8, 268.5 267.6 M279.2 255.8 C279 261.7, 275.8 270.2, 268.2 270.4 M266.9 267.4 C203.4 271.7, 143.5 270.1, 74.1 267.9 M268.8 268.8 C196.5 266.6, 126.9 266.9, 71.8 267.5 M72 268 C64.9 267.1, 61.6 265.3, 58.2 255.7 M73.3 267.4 C65.9 268.4, 57.9 262, 58.2 257.2 M62.1 257.9 C59.7 239.2, 59.6 217.6, 61.7 204 M59.2 255.5 C59.7 244.8, 60 233.8, 60.5 204.4 M60 204 C58.1 197.2, 62.3 192.2, 73.2 192.2 M58.4 203.7 C59.4 197.8, 64.7 192.1, 70 189.9 M72 192 C72 192, 72 192, 72 192 M72 192 C72 192, 72 192, 72 192"/><text class="sk-t" x="170" y="236.8" font-size="20" text-anchor="middle">change nothing</text><path class="sk-f2" d="M342 192L568 192Q580 192 580 204L580 300Q580 312 568 312L342 312Q330 312 330 300L330 204Q330 192 342 192Z"/><path class="sk-l2" d="M341.7 190.3 C387.8 189.1, 431.6 190.5, 569.6 193 M341.1 192.1 C407.9 192.9, 473.6 191.8, 568.6 191.4 M568 192 C574.3 191.3, 579.7 197.4, 577.9 202.6 M568.3 193.3 C576 193.8, 578.1 197, 577.8 204 M580.5 202 C580.9 239.5, 579.7 279.2, 580 301.7 M579.8 204.7 C578.9 232.9, 578.7 263.1, 580.6 300.7 M580 300 C580 308.1, 576.7 311.6, 568.7 313.5 M579.1 302.1 C581.4 307.3, 577.9 313.3, 570.4 313.8 M569.5 312.2 C491.9 312.5, 414.3 310.3, 343.8 312.3 M568.1 312.7 C478.1 309.6, 389.1 311, 342.9 311.7 M342 312 C335.4 313.6, 331.6 307.6, 331.4 299.2 M340 311.4 C336.3 311.6, 328.8 305.8, 329.6 298.8 M331.1 298.6 C329.4 269.3, 330.6 239.3, 332.1 204.5 M329.9 300.2 C330.7 269, 329.8 237.2, 330.1 203.1 M330 204 C328.5 197.8, 333.3 192.9, 340.6 194.1 M328.9 203 C329.2 196.6, 333 189.7, 343.5 192.6 M342 192 C342 192, 342 192, 342 192 M342 192 C342 192, 342 192, 342 192"/><text class="sk-t sk-b" x="455" y="233.2" font-size="20" text-anchor="middle">push the weights</text><text class="sk-t" x="455" y="258.8" font-size="20" text-anchor="middle">of active inputs</text><text class="sk-t" x="455" y="284.4" font-size="20" text-anchor="middle">and the bias</text><path class="sk-l0" d="M168.4 273.2 C155.3 287.6, 145.8 299.6, 108.8 339.4 M169.4 271.3 C150.3 293.3, 131.1 314.9, 109 339"/><path class="sk-l0" d="M110.6 340 C110.5 337.9, 111.8 335.2, 112.4 327.9 M109.9 340.2 C111.1 335.9, 111.6 331.5, 112.1 327.5"/><path class="sk-l0" d="M110.1 339.6 C113.2 339.3, 114.8 338.8, 122.9 336.2 M110.1 340 C114.6 338.6, 118.5 336.9, 122.4 336.3"/><path class="sk-l0" d="M329.1 287.8 C299 299.1, 270.6 312, 178.4 342.5 M330.5 289.1 C273.3 309.6, 217.3 330.6, 180.4 344.4"/><path class="sk-l0" d="M179.2 344.4 C182.1 341.4, 182.6 340.5, 188.1 334.3 M180.3 344.2 C183 340, 186.3 336, 188.5 334"/><path class="sk-l0" d="M180.3 344 C182.1 345.2, 185 345.7, 193.1 346.3 M179.7 343.9 C183.1 344.4, 185.8 344.7, 192.4 346.5"/><text class="sk-t" x="110" y="370" font-size="20" text-anchor="middle">next card</text></svg><figcaption>The whole method. Under this rule, a right answer changes nothing. All the learning comes from mistakes.</figcaption></figure>

<details><summary>Try it: now show (0, 0), where the answer should be 0. What happens?</summary>

The total is the bias, which is 1. So the machine says 1, and that is wrong. Both inputs are off, so both weights stay. Only the bias falls, from 1 to 0. But now look again: has it kept everything that it knew? Each correction can disturb an earlier one.
</details>

> [!WARNING] A common mix-up
> This is the learning rule in its short modern form. The perceptron of 1958 had a layer of fixed random connections between the eye and the weights that learn. Only the last layer learned. The paper of 1958 also tried several ways to reward and correct it.

### Run it: the cards of July 1958

We wrote the rule in a few lines of Python and gave it two jobs. The first is the AND table. The second copies the spirit of the public demonstration. Each card has 20 by 20 dots, with one small square mark in the left half or the right half. For the machine, a card is a list of 400 numbers: 1 for a dark dot and 0 for a white one.

[![Terminal: the perceptron learns AND in 6 rounds. Then it learns to sort marked cards, from 48.0 to 97.7 percent right](/img/writings/history/h1_perceptron-run.png)](/img/writings/history/h1_perceptron-run.png)

Look at the AND table first. The rule does not walk straight to the answer. It makes 1 mistake, then 3, then 3 again, and in round 6 it makes none. Nobody told it the weights 2 and 1 and the bias $$-2$$. They are also different from ours, and just as good.

You can watch the rule at work on the AND table.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_h1_plane"></div><figcaption>The total of one neuron, drawn as a tilted sheet over the four inputs of the AND table. Where the sheet crosses height 0, it makes the straight border between yes and no. Press "Learned" and watch each mistake tilt or move the sheet, until round 6 has none.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 720 330" role="img" aria-label="Share of new cards that a perceptron sorts correctly, against the number of cards it has seen: 48% at the start, 94% after 50 cards, 98% after 100."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="280.0" x2="590" y2="280.0"/><text class="t-tick" x="56.0" y="284.0" text-anchor="end">40%</text><line class="grid" x1="64" y1="196.7" x2="590" y2="196.7"/><text class="t-tick" x="56.0" y="200.7" text-anchor="end">60%</text><line class="grid" x1="64" y1="113.3" x2="590" y2="113.3"/><text class="t-tick" x="56.0" y="117.3" text-anchor="end">80%</text><line class="grid" x1="64" y1="30.0" x2="590" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">100%</text><text class="t-tick" x="64.0" y="300.0" text-anchor="middle">0</text><text class="t-tick" x="169.2" y="300.0" text-anchor="middle">20</text><text class="t-tick" x="274.4" y="300.0" text-anchor="middle">40</text><text class="t-tick" x="379.6" y="300.0" text-anchor="middle">60</text><text class="t-tick" x="484.8" y="300.0" text-anchor="middle">80</text><text class="t-tick" x="590.0" y="300.0" text-anchor="middle">100</text><line class="axis" x1="64" y1="280" x2="590" y2="280"/><polyline class="l1" points="64.0,246.7 90.3,183.7 116.6,141.6 169.2,94.5 221.8,75.0 274.4,64.4 327.0,56.2 379.6,50.9 432.2,47.3 484.8,43.1 537.4,40.9 590.0,39.6"/><g class="mark"><title>right, 0: 48%</title><circle class="s1 ring" cx="64.0" cy="246.7" r="5"/></g><g class="mark"><title>right, 5: 63%</title><circle class="s1 ring" cx="90.3" cy="183.7" r="5"/></g><g class="mark"><title>right, 10: 73%</title><circle class="s1 ring" cx="116.6" cy="141.6" r="5"/></g><g class="mark"><title>right, 20: 85%</title><circle class="s1 ring" cx="169.2" cy="94.5" r="5"/></g><g class="mark"><title>right, 30: 89%</title><circle class="s1 ring" cx="221.8" cy="75.0" r="5"/></g><g class="mark"><title>right, 40: 92%</title><circle class="s1 ring" cx="274.4" cy="64.4" r="5"/></g><g class="mark"><title>right, 50: 94%</title><circle class="s1 ring" cx="327.0" cy="56.2" r="5"/></g><g class="mark"><title>right, 60: 95%</title><circle class="s1 ring" cx="379.6" cy="50.9" r="5"/></g><g class="mark"><title>right, 70: 96%</title><circle class="s1 ring" cx="432.2" cy="47.3" r="5"/></g><g class="mark"><title>right, 80: 97%</title><circle class="s1 ring" cx="484.8" cy="43.1" r="5"/></g><g class="mark"><title>right, 90: 97%</title><circle class="s1 ring" cx="537.4" cy="40.9" r="5"/></g><g class="mark"><title>right, 100: 98%</title><circle class="s1 ring" cx="590.0" cy="39.6" r="5"/></g><line class="grid" x1="596.0" y1="39.6" x2="606.0" y2="39.6"/><rect class="s1" x="610.0" y="34.6" width="10" height="10" rx="2"/><text class="t-note" x="626.0" y="43.6" text-anchor="start">right: 98%</text><text class="t-tick" x="327.0" y="320.0" text-anchor="middle">cards seen</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">% of new cards right</text></svg><figcaption>New cards that our perceptron sorts correctly, against the number of cards it has seen. It starts at chance. After 50 cards it is right 94% of the time. Mean of 200 perceptrons.</figcaption></figure>

The three things from the start are all here. The **model** is one neuron with 400 weights. The **data** are marked cards with answers. The **compute** is many small corrections. The test uses freshly drawn cards. Only 238 different cards exist, so some of them look like a card from the training.

This is our own small copy. We do not have the cards of 1958 or the exact program, so the numbers say nothing about Rosenblatt's machine. They show only that the rule is strong enough for such a job.

### A promise with an "if"

Rosenblatt and others later proved a surprising fact about the rule. If one straight line can separate the two groups, the rule finds such a line after a finite number of corrections. This is the **perceptron convergence theorem**. A machine with a proof that it will learn was something new.

The newspapers heard something else. Rosenblatt himself wrote of "a machine capable of perceiving, recognizing and identifying its surroundings without any human training or control". *The New York Times* reported that the Navy expected the machine to walk, talk, see, write and be conscious.

The trouble was hidden in the word "if". What happens when no straight line can do the job?

## What came of it, and what may come next

Look inside a language model of 2026, and the sum $$\sum_i w_i x_i$$ is still there, billions of times. Three things changed: the sharp step became a smooth curve, one layer became many, and the rule for the weights became a better one. The next pages tell how.

The link to the brain grew weaker. Real neurons send pulses in time, and no one has shown that they learn with the rules that we use in computers. How a brain decides which connection to change is still an open question.

> [!NOTE] A thought
> McCulloch wanted to understand people, and he helped to start an industry. Turing wanted to end an argument, and he started a longer one. I find it useful that neither was trying to build a product. A good question can be worth more than a good plan, if somebody stays busy with it for a lifetime.

> [!TAKEAWAYS]
> - In 1943 McCulloch and Pitts described a brain cell as a switch with a threshold. Nets of such cells can compute logic, but a person had to set every connection.
> - In 1950 Turing proposed to teach a simple "child machine" instead of writing an adult mind.
> - In 1955 the Dartmouth proposal used the name "artificial intelligence", and most researchers chose to write rules by hand.
> - In 1958 Rosenblatt's perceptron changed its own weights after each mistake.
> - The rule has a proof behind it, but only for problems that one straight line can solve.

## Check yourself

<details><summary>What could a perceptron of 1958 do that a neuron of 1943 could not?</summary>

It could find its own weights from examples. The neuron of 1943 had to be set by a person.
</details>

<details><summary>A perceptron has weights 1 and 1 and bias −0.5. What does it compute?</summary>

For (0, 0) the total is −0.5, so the output is 0. For (1, 0) and (0, 1) it is 0.5, and for (1, 1) it is 1.5, so the output is 1. That is OR.
</details>

<details><summary>The weights are 0, 0 and the bias is 0. The input is (1, 0) and the correct answer is 1. What does the rule do, with learning rate 1?</summary>

The total is 0, so the output is 0 and the error is +1. The first weight becomes 1 and the bias becomes 1. The second weight stays 0, because its input was off.
</details>

<details><summary>Why did Turing prefer a child machine to an adult machine?</summary>

He hoped that a child's mind has little built-in structure, so that it is easy to program. Education then does the rest of the work.
</details>

Next, the "if" comes due: [A Limit, a Chatbot and Two Winters](history-a-limit-and-two-winters.md).

