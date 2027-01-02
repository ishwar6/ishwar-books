---
title: "LeCun's Plan: Six Modules and a World Model in the Middle"
description: "The machine that Yann LeCun proposed in 2022: what its six parts do, how planning means making one cost small, and what has been built so far."
date: 2027-01-02
tags: [jepa, world-models, history]
series: "JEPA, From the Ground Up"
motif: blocks
accent: "#4fd1a1"
series_part: 3
---

A teenager who has never driven a car can learn it in about **20 hours**. The best self-driving systems need millions or billions of labelled examples, and millions of trials in a simulator. With this comparison Meta opened [its post of 23 February 2022](https://ai.meta.com/blog/yann-lecun-advances-in-ai-research/) about the ideas of Yann LeCun. It is an illustration, not a measurement.

What does the teenager have that the car does not? LeCun's answer: an idea of how the world works, learned in the years before, mostly by watching. The teenager may never have driven on snow, says the post, but knows that it is slippery. So they can imagine a crash, and they do not have to cause one to learn from it.

Such an inner picture is a **world model**. LeCun drew a whole machine around it, and JEPA is his way to train the part in the middle. This page shows the machine, calculates a small plan with it, and says which parts exist today.

> [!TIP] The whole idea in one minute
> The machine has six parts. **Perception** says how the world is now, and the **actor** proposes actions. The **world model** imagines what they would lead to. The **cost** says how bad that would be. **Memory** keeps the states and their costs. The **configurator** sets up the others for the task.
>
> To decide means to search for the actions with the smallest imagined cost. Take the first one, look again, and plan again.

> [!NOTE] Our sources
> The plan was published as a position paper in June 2022, [*A Path Towards Autonomous Machine Intelligence*](https://openreview.net/forum?id=BZ5a1r-kVsf). We could not download that paper, so this page does not quote it. It uses three open sources. They are Meta's post of February 2022, the [lecture notes](https://arxiv.org/abs/2306.02572) of Anna Dawid and LeCun, and [LeCun's slides](https://www.ece.uw.edu/wp-content/uploads/2024/01/lecun-20240124-uw-lyttle.pdf) of January 2024. Each fact below names its source.

## The six parts

<figure class="fig sketch"><svg viewBox="0 0 600 470" role="img" aria-label="The machine. The world sends a picture to perception. Perception gives the state to the world model. The actor proposes actions to the world model. The world model gives imagined states to the cost. The cost answers the actor. Memory stores states. The configurator sets up all of them. The actor sends one action to the world."><path class="sk-f4" d="M26 14L574 14Q586 14 586 26L586 52Q586 64 574 64L26 64Q14 64 14 52L14 26Q14 14 26 14Z"/><path class="sk-l4" d="M25.1 13.4 C136.4 15.7, 245.3 15.6, 573.3 13.4 M25.8 13.9 C217.1 16.7, 409.3 16.7, 574 13.7 M574 14 C581.1 12.6, 585.7 17.7, 586.5 27.7 M574.7 14.6 C584.4 13.5, 586.5 17.7, 586.7 28.2 M586 27.9 C586.6 35.9, 587.2 42.2, 585.6 54 M585.3 26.1 C585.1 33.5, 586.4 39.2, 586.4 52.9 M586 52 C584.6 59.7, 581.1 63.9, 572.7 66.2 M587.3 52.6 C584.9 58.7, 579.5 65, 571.7 61.7 M574.1 63.8 C374.4 66.1, 173.3 65.4, 26.9 64.5 M573.6 64.4 C441.4 63.1, 308.4 63.3, 26.4 63.9 M26 64 C19.6 65.8, 16 59.5, 12.3 50.6 M27.5 62.3 C18.5 66.1, 13 61.1, 16.3 53.2 M13.6 53.7 C16.1 41.6, 15.7 36.7, 14.4 27.3 M13.5 50.9 C13.4 41.6, 13.9 33, 14.3 26.6 M14 26 C14.7 19.7, 18.5 12.4, 27.3 12 M14.8 27.6 C15.5 17.3, 18.8 14.8, 27.6 15.7 M26 14 C26 14, 26 14, 26 14 M26 14 C26 14, 26 14, 26 14"/><text class="sk-t" x="300" y="45.8" font-size="20" text-anchor="middle">configurator: sets up all the others for the task</text><path class="sk-f1" d="M26 104L162 104Q174 104 174 116L174 152Q174 164 162 164L26 164Q14 164 14 152L14 116Q14 104 26 104Z"/><path class="sk-l1" d="M26.9 105.9 C52.6 102.1, 82.1 103.1, 161.6 105.3 M25.8 103 C77 102.6, 126.5 104.2, 162.4 102.9 M162 104 C171.8 102.1, 174 106.7, 174.9 114.5 M161.8 104.4 C168.8 105.2, 172.8 108.7, 175.1 117.4 M174.3 114.1 C172.6 125.1, 173.9 133.7, 172 154 M174.3 116.3 C174.1 124.3, 173.4 130.9, 173 151.9 M174 152 C174.7 158, 168.6 166.1, 160.8 163.7 M175.1 150.5 C175.3 160.3, 169.7 164.1, 161.9 166 M160.6 164.4 C109.4 163.3, 55.5 165.1, 28.2 165.7 M162.6 165 C125 164.4, 85.8 163.9, 26 163.9 M26 164 C20.1 163.9, 16 157.9, 15.5 150.1 M24.3 162.4 C18.9 165.3, 13.9 160.9, 12.6 150.8 M12.6 150.5 C14 142.3, 14.8 130.2, 14.8 117.8 M14.2 151.5 C13.9 141.5, 13.2 132, 13.9 115.2 M14 116 C15.1 105.8, 19.6 103.1, 24.6 103.9 M15.2 116.9 C15.4 106.1, 17.1 102.4, 26 103.5 M26 104 C26 104, 26 104, 26 104 M26 104 C26 104, 26 104, 26 104"/><text class="sk-t sk-b" x="94" y="140.8" font-size="20" text-anchor="middle">perception</text><path class="sk-f2" d="M234 176L382 176Q394 176 394 188L394 244Q394 256 382 256L234 256Q222 256 222 244L222 188Q222 176 234 176Z"/><path class="sk-l2" d="M233.7 176.7 C264.8 174.7, 292.1 176.8, 382.9 175.5 M234.2 176.4 C292 175.5, 350.9 176.4, 382.9 176.9 M382 176 C390.1 178, 394.3 182.1, 395.3 187.7 M381 176.1 C390.2 173.9, 396.1 181.7, 395.6 188.7 M394.6 186.7 C395.1 207.9, 392.8 230.1, 394.8 246 M393 188.5 C394 209.2, 393.5 230.8, 393.9 242.9 M394 244 C392.3 252.8, 388.2 255.8, 380.9 257.6 M395 244.8 C392.6 253.9, 391.9 255.2, 384.1 257.3 M383.5 257.3 C350 256.6, 319.1 257.5, 236.2 253.8 M382 257 C336.8 255.1, 290.6 256, 233.1 256.1 M234 256 C224.3 254, 224 252.6, 222.4 246 M233.4 254.4 C227.4 256.5, 222.8 252.7, 222.1 245.5 M223.9 243.7 C219.6 228.7, 221.6 216.6, 223.2 185.9 M222.9 244.2 C222.5 222.1, 222.8 200.4, 221.5 188.1 M222 188 C223.5 178.4, 224.2 175.8, 234.4 177.8 M223.7 188.2 C223.2 182, 228.5 177.1, 232.4 178.2 M234 176 C234 176, 234 176, 234 176 M234 176 C234 176, 234 176, 234 176"/><text class="sk-t sk-b" x="308" y="210" font-size="20" text-anchor="middle">world model</text><text class="sk-t sk-cq" x="308" y="235.6" font-size="19.5" text-anchor="middle">what if?</text><path class="sk-f0" d="M438 104L574 104Q586 104 586 116L586 152Q586 164 574 164L438 164Q426 164 426 152L426 116Q426 104 438 104Z"/><path class="sk-l0" d="M436.4 103.6 C463.9 107.5, 492.9 106.5, 571.9 106.1 M438.6 103.6 C466.4 104.3, 495.9 104.6, 573.1 104.6 M574 104 C580.4 105.5, 586.6 109.1, 587.7 116.8 M572.1 103.9 C583.7 103.6, 586.4 105.7, 588 115.9 M586.9 115.2 C583.9 124.7, 586.7 138.7, 585.1 154 M586 116.6 C585.2 128, 587 140.2, 586.7 152.2 M586 152 C586.3 159.2, 584.1 166, 573 163 M586.9 150.7 C586.9 158.5, 581 162.2, 573.2 164.7 M573.9 166.1 C540.6 162, 510.5 162, 440.2 162.3 M573.3 165 C528 164.1, 480.1 164.1, 438.3 164.2 M438 164 C428.8 164.4, 427.9 159, 425.2 153.5 M438.6 162.5 C431.8 163.7, 427.8 160.5, 427.5 151.2 M426.9 152.8 C427.1 145.8, 425.9 135, 427.6 114.4 M425.4 152.8 C427.1 141.5, 426.2 130.3, 425 117 M426 116 C428 107, 429.2 104.5, 440.2 103.3 M428.1 115.5 C427.1 108.8, 430.8 102.7, 439.9 103.9 M438 104 C438 104, 438 104, 438 104 M438 104 C438 104, 438 104, 438 104"/><text class="sk-t sk-b" x="506" y="140.8" font-size="20" text-anchor="middle">memory</text><path class="sk-fbad" d="M438 268L574 268Q586 268 586 280L586 340Q586 352 574 352L438 352Q426 352 426 340L426 280Q426 268 438 268Z"/><path class="sk-lbad" d="M439.6 266.5 C465.7 268.5, 494.4 268.7, 573.2 268.3 M439 269 C470.9 267.7, 502.9 267.4, 573.6 268.3 M574 268 C583.1 269, 586.8 272.1, 588 282 M575.7 267.7 C580 269.3, 584.6 270.7, 588.5 279.1 M587.2 279.8 C586 294.7, 585.1 308.9, 587.9 341.9 M587 280.8 C586.6 296.9, 586.4 313.9, 585.3 339.2 M586 340 C583.9 350, 583.7 351.8, 573.2 352.9 M586.7 341 C584.3 348.1, 583.1 354.4, 575.4 352 M572.4 350.6 C536.6 355.5, 504.8 354.7, 440.2 350.8 M574.9 353 C521.3 353.1, 470.2 352.1, 437.3 352.3 M438 352 C429.4 350.5, 427.9 349.7, 424 340.9 M439.7 350.6 C432.2 350.9, 423.7 348.3, 423.8 341.8 M425.9 342 C425.1 317.1, 425.1 295, 428 278.9 M426.2 339.2 C425.7 328.1, 425.8 314.6, 426.8 279.7 M426 280 C424 271.5, 430.2 269.2, 437.5 269.2 M424.1 278.8 C426.9 271.6, 429.1 269.3, 438.3 265.7 M438 268 C438 268, 438 268, 438 268 M438 268 C438 268, 438 268, 438 268"/><text class="sk-t sk-b" x="506" y="304" font-size="20" text-anchor="middle">cost</text><text class="sk-t sk-cq" x="506" y="329.6" font-size="19.5" text-anchor="middle">how bad?</text><path class="sk-f2" d="M26 268L162 268Q174 268 174 280L174 340Q174 352 162 352L26 352Q14 352 14 340L14 280Q14 268 26 268Z"/><path class="sk-l2" d="M26.3 269.7 C51.2 269, 79.6 270.4, 162.5 266.6 M25.1 268.2 C61.1 268.5, 95.7 267.6, 162 268 M162 268 C169.4 268.5, 175.1 271.1, 172 278.8 M162.8 267.4 C169.5 266, 176 271.8, 171.9 278.3 M175.5 280.4 C172.1 301.2, 171.8 324.8, 174.3 341.9 M173.8 281 C174.4 293.9, 174.4 307.9, 174.2 340.4 M174 340 C173.9 348.4, 171.2 354, 161.3 350.4 M174.6 338.9 C174.6 349.7, 168.3 353.4, 160.5 351.3 M163.2 351.5 C125 353, 87.1 351.3, 28.2 351.3 M162.3 352.9 C132.1 351.8, 102.6 352.2, 26.6 352.4 M26 352 C17.9 352.9, 15.9 348.1, 15.2 340.4 M24.5 350.6 C15.6 350.1, 12.6 348.1, 13.2 339.5 M12.9 338.8 C15.2 317.5, 12 297.1, 11.9 279.4 M14.9 339.9 C12.8 321.9, 14 301.3, 14.4 280.5 M14 280 C12.4 272.1, 19.3 269.9, 27.3 266.7 M12.6 278 C14.8 270.4, 20.5 266.9, 24.7 268.4 M26 268 C26 268, 26 268, 26 268 M26 268 C26 268, 26 268, 26 268"/><text class="sk-t sk-b" x="94" y="304" font-size="20" text-anchor="middle">actor</text><text class="sk-t sk-cq" x="94" y="329.6" font-size="19.5" text-anchor="middle">tries plans</text><path class="sk-l1 sk-thick" d="M119.1 168.6 C138.6 173.8, 158.8 184.1, 217.9 207.2 M119.5 167.4 C145.8 179.7, 171.8 188.7, 216.5 205.8"/><path class="sk-l1" d="M215.2 205.8 C214 205.7, 210.1 207.5, 202.7 207.9 M216 206.3 C211.8 206.7, 208.4 207.3, 203.5 208"/><path class="sk-l1" d="M216.3 205.4 C214.1 204.4, 212.7 201.1, 208.1 196.4 M216.1 206 C213.7 202.8, 210.6 199.3, 207.8 195.4"/><text class="sk-t sk-c1" x="196" y="166" font-size="19.5" text-anchor="start">now</text><path class="sk-l0" d="M397.7 201.6 C413.5 194, 428.1 185.1, 471.4 168.3 M398.7 199.2 C422.9 189.2, 447.9 179.2, 469.7 166.9"/><path class="sk-l0" d="M469.4 168.2 C467.9 170, 466.4 171.7, 462 178.1 M470.4 168.2 C467.1 171.8, 464.4 175.8, 462.6 179"/><path class="sk-l0" d="M470.6 167.7 C467.5 167.3, 464.8 167, 457 166.8 M469.7 167.9 C465.4 167.3, 460.3 166.6, 457.3 166.6"/><path class="sk-l0 sk-thick" d="M398.3 234.1 C410.2 239.6, 419.6 246.3, 449 263.4 M397.6 234.9 C408.5 241, 418 248.1, 449.1 264.3"/><path class="sk-l0" d="M447.7 264.5 C445.2 264.5, 442.3 263.8, 434.3 265.1 M448 264.1 C445 263.8, 442.4 264.1, 434.8 264.4"/><path class="sk-l0" d="M447.2 264.1 C447.2 261.9, 445.5 259.4, 441.3 252.8 M448.1 263.8 C446.2 260.8, 444.8 258, 441.5 252.6"/><path class="sk-l2 sk-thick" d="M130.9 263.1 C145.8 258.2, 166 252.5, 216.6 232.5 M130.8 264.9 C153.9 256.3, 177.4 247.7, 216.3 233.5"/><path class="sk-l2" d="M215.9 233.3 C214.7 235.6, 212.4 238.1, 208.4 244.4 M215.6 234 C213.7 237.2, 211.2 239.7, 207.9 243.7"/><path class="sk-l2" d="M215.4 234.4 C212.8 234.2, 211.1 233.1, 202.9 231.1 M215.8 233.7 C211.9 233.3, 207.7 232.6, 202.9 231"/><path class="sk-lbad sk-thick" d="M421.3 322.1 C372 320.5, 325.8 320.2, 180.1 323.7 M419.8 322.6 C340.8 324.4, 259.9 324.2, 179.5 322.8"/><path class="sk-lbad" d="M180.1 321.6 C182.9 320.7, 184.3 319.7, 191.7 315.4 M180.1 322 C184.2 319.7, 187.7 317, 191.1 315.5"/><path class="sk-lbad" d="M179.7 321.2 C182 323.2, 184.8 325.2, 190.6 328.2 M180.2 321.7 C184.1 324.5, 188.5 327.3, 191.3 328.8"/><text class="sk-t" x="300" y="312" font-size="19.5" text-anchor="middle">this plan costs 2.25</text><path class="sk-f3" d="M26 404L574 404Q586 404 586 416L586 444Q586 456 574 456L26 456Q14 456 14 444L14 416Q14 404 26 404Z"/><path class="sk-l3" d="M25.1 404.4 C136.1 401.4, 244.6 402.7, 573.9 404.4 M26.4 404.2 C243.7 406.5, 461.8 406.6, 574.3 404 M574 404 C580.7 405.1, 587.1 408.8, 585.8 416.2 M574.5 404.1 C584.1 404.4, 585.5 409.2, 586.1 417.2 M588 417 C585.7 423.4, 588.1 427.7, 586.7 445.5 M586.3 415.4 C586.8 424.5, 585.3 431.6, 586.4 444.2 M586 444 C587.2 452.9, 580.4 457.7, 575.3 458.1 M584.4 444.4 C584.1 454.3, 579.6 457.6, 572.2 454.3 M573.4 456.1 C432.1 454.8, 288.9 453.8, 26.8 455.4 M573.7 456.3 C372.1 455.8, 169.4 455.5, 26.2 456.1 M26 456 C17.7 456.7, 15.4 452.2, 13.9 445 M25.4 455.8 C17.4 456.7, 12.4 453.9, 15.6 446.2 M14.4 444.2 C16.2 434.5, 14.5 426.8, 13.6 414.6 M13.1 442.9 C13.9 436.4, 13.7 428.3, 14.1 415 M14 416 C14.6 408.2, 18 404.1, 24.6 402.4 M15 415.8 C12.5 407.7, 18.7 404.8, 24.6 403.4 M26 404 C26 404, 26 404, 26 404 M26 404 C26 404, 26 404, 26 404"/><text class="sk-t sk-b" x="300" y="436.8" font-size="20" text-anchor="middle">the world</text><path class="sk-l2 sk-thick" d="M50.9 355.9 C48.6 366.7, 49.7 375.6, 51.1 399.3 M49.1 355.6 C50.5 365.2, 50.2 374.3, 49.1 399.8"/><path class="sk-l2" d="M49.9 399.6 C48.8 398.1, 47.8 394.8, 42.6 389.6 M49.8 400.4 C48.4 397.1, 46.6 394.8, 43.1 388.7"/><path class="sk-l2" d="M49.4 400.7 C50.6 397.8, 52.1 394.9, 56.5 388.9 M50 400.1 C51.5 396.8, 53.7 394, 56.7 388.6"/><text class="sk-t sk-c2" x="64" y="386" font-size="19.5" text-anchor="start">only the first action</text><path class="sk-l1 sk-dash" d="M5.5 420.7 C5.1 400.6, 3 338.3, 2.4 299.9 C1.7 261.5, 0.8 215.6, 1.6 190 C2.5 164.4, 6.4 153.6, 7.4 146.3 M7 420.2 C6.5 400.2, 2.9 339.2, 1.9 301 C0.8 262.8, 0 216.7, 0.9 191.1 C1.8 165.4, 5.9 154.8, 7.2 147.3"/><path class="sk-l1" d="M12.1 137.9 C12.3 140, 12 142.7, 11 151.3 M12.2 138.3 C11.7 142.3, 11.4 145.9, 10.7 151.2"/><path class="sk-l1" d="M11.7 137.5 C9.2 139.5, 6.7 139.5, -0.6 142.3 M12.4 138 C8 139.7, 4 140.7, -0.5 142.8"/></svg><figcaption>In short: the world model stands in the middle. The actor asks "what if?", the world model answers, and the cost says how bad that is. The world itself is only touched at the end.</figcaption></figure>

| Module | Its job | Does it learn? |
|---|---|---|
| Perception | estimates the state of the world now | yes |
| World model | fills in what perception misses, and predicts future states for imagined actions | yes |
| Cost: intrinsic | measures discomfort now: damage, a broken rule, wasted energy | no, it is fixed |
| Cost: critic | predicts the discomfort that will come later | yes |
| Actor | proposes sequences of actions and finds the cheapest | yes |
| Short-term memory | keeps states, imagined states and their costs | a store |
| Configurator | sets up the other modules for the task | yes |

The jobs are from Meta's post. That makes seven rows for six modules, because the cost has two halves.

> [!PAPER] Dawid and LeCun (2023), Introduction to Latent Variable Energy-Based Models · Figure 1 · page 6
> [![A drawing of a brain with labels for configurator, perception, world model, actor, short-term memory and the two halves of the cost. An arrow called action goes to the Earth, and an arrow called percept comes back](/img/jepa/papers/g1-six-modules.png)](/img/jepa/papers/g1-six-modules.png)
>
> **What it says:** An autonomous AI has separate parts. The intrinsic cost is "not trainable, hard-wired". The critic is trainable and predicts the future intrinsic cost.
>
> **What it means:**
>
> The brain is decoration, so do not look for real brain areas. The important thing is the split of the cost.
>
> Why must one half stay fixed? A machine that may change its own goals can make itself happy by lowering the bar. So the basic needs are built in and no training touches them.
>
> The critic is different. It is like the experience that tells you, long before the pain, that this path ends badly. That must be learned. The notes add that culture, norms and other people act on the critic.

LeCun's later slides split the cost in another way: a **task objective** (how far is the goal?) and **guardrail objectives** (what must never happen?). The guardrails are fixed too. This is the basis of a large claim on those slides, that such a machine could be safe and controllable "by design, not by fine-tuning". No experiment on the slides tests this claim.

We add two remarks of our own. A guardrail can only protect against what the world model predicts correctly. And a cost is not a wall: if breaking the rule saves more than it costs, the cheapest plan breaks it. To be safe, a rule must be a hard limit or cost more than any goal is worth.

## To plan is to make a cost small

The actor does not know the best action. It searches for it. In our notation:

$$
\begin{aligned}
a^*_{0:H-1} &= \arg\min_{a_0, \dots, a_{H-1}} J, \qquad J = \sum_{t=0}^{H-1} c(s_t, a_t) + C(s_H) \\
s_{t+1} &= g_\phi(s_t, a_t), \qquad s_0 = f_\theta(x)
\end{aligned}
$$

- $$s_0$$ is the embedding of what the machine sees now. The encoder $$f_\theta$$ is the perception module.
- $$g_\phi$$ is the predictor. It takes a state and an action $$a_t$$ and gives the next state. It is the world model.
- $$c$$ is the cost of one step, $$C$$ the cost of the place where the plan ends, and $$J$$ the cost of the whole plan.
- $$H$$ is the **horizon**: how many steps we look ahead.
- $$\arg\min$$ means: the actions that make the sum smallest.

The actions are no output of a network here. They are the **answer of a search**. During the search the weights stay as they are.

One thing is missing in these lines. Nobody knows the wind in advance. In the full plan the predictor gets a latent $$z_t$$ for it. Then one plan has many futures, and the machine needs a rule, for example the smallest **average** cost. We leave $$z_t$$ out here.

### By hand

A cart stands at 0 on a straight rail. The goal is at 3. It has two steps, and each action adds to its place: $$s_{t+1} = s_t + a_t$$. Being far from the goal costs, and so does energy. To keep it short we count the distance only at the end:

$$
J = (s_2 - 3)^2 + \tfrac12\,(a_0^2 + a_1^2), \qquad s_2 = a_0 + a_1
$$

LeCun wants every module to be differentiable, so that the search can follow the slope. The slope for each action is

$$
\frac{\partial J}{\partial a_0} = 2\,(a_0 + a_1 - 3) + a_0
$$

and the same with $$a_1$$ at the end. Start with "do nothing" and go down the slope, both actions at once, with a step size of 0.1:

| Round | Both actions | Ends at | Cost | Slope |
|---|---|---|---|---|
| 0 | 0 | 0 | 9 | −6 |
| 1 | 0.6 | 1.2 | 3.24 + 0.36 = 3.60 | −3 |
| 2 | 0.9 | 1.8 | 1.44 + 0.81 = 2.25 | −1.5 |
| 3 | 1.05 | 2.1 | 0.81 + 1.10 = 1.91 | −0.75 |
| ... | 1.2 | 2.4 | 0.36 + 1.44 = **1.80** | 0 |

Each round halves the distance to 1.2, because $$a - 0.1\,(5a - 6) = 0.5\,a + 0.6$$. This cost is a bowl with one lowest point, so the slope must lead there. With a learned world model the landscape has many valleys, and the search can get stuck in a bad one.

The best plan stops at 2.4 and not at 3. That is no mistake. The last part of the way costs more energy than it saves. **The cost decides what the machine wants.** Write a careless cost, and it will look for a careless plan with great care.

Notice what did not happen. The cart never moved while it planned. A learner that can only try things out in the real world must pay there for each bad idea.

### Then look again

Now the cart does its first action, 1.2, and a wind that nobody predicted pushes it back by 0.6. It stands at 0.6. The old plan says: go 1.2 again. That would end at 1.8, and from here it costs 1.44 + 0.72 = 2.16.

Now let it plan again from where it really is. One step is left, so $$J = (0.6 + a - 3)^2 + \tfrac12 a^2$$, with the slope $$3a - 4.8$$. The best last action is 1.6. It ends at 2.2 and costs 0.64 + 1.28 = **1.92**.

To plan many steps, do only the first one, look, and plan again is an old method of engineers, called model-predictive control, MPC. The notes, the post and the slides all make this comparison. Learned models were used in this way before, for example by [Nagabandi and others in 2017](https://arxiv.org/abs/1708.02596). LeCun's proposal is to learn the model **in embeddings**, mostly by watching, and on several levels. [The page on planning](jepa-planning.md) does it with a real search.

<figure class="scene3d"><div class="scene3d-box" data-scene="jp_g1_plan"></div><figcaption>A cart on a floor with a hole. Orange: the thirteen plans it imagines. The thick one is the cheapest of them: short, and away from the hole. Blue: where it really went. A side wind, which its world model does not know, pushes it at every step. "Plan once" follows the first plan with closed eyes. "Look again" plans after every step.</figcaption></figure>

### Two ways to act

You do not plan every step when you walk. The lecture notes compare this with two kinds of thinking that the psychologist Daniel Kahneman described. "System 1" is fast and without thought, like one pass through a network. "System 2" is slow and weighs the results, like the search above.

Articles about the 2022 paper usually call the two **Mode-1** and **Mode-2**. In Mode-1 a trained reaction goes directly from perception to action. Mode-2 plans with the world model. They also say that plans from Mode-2 can teach Mode-1, as slow practice becomes a habit. We have not read this part in the paper itself, so take the names from here and not the details.

## A plan for the trip, a plan for the steps

How do you travel from an office in New York to Paris? You do not plan the movement of each muscle. LeCun's slides use this example. At the top the plan is: get to the airport, take a plane. "Be at the airport" then becomes the **goal** of the level below: go down to the street, take a taxi. That becomes the goal of the next level, and so on.

<figure class="fig sketch"><svg viewBox="0 0 600 378" role="img" aria-label="Two levels of a plan. The upper level: office, airport, Paris. The lower level: door, street, taxi, airport. The airport of the upper level is the goal of the lower level."><text class="sk-t sk-b" x="14" y="30" font-size="20" text-anchor="start">upper level: hours</text><path class="sk-f1" d="M26 48L132 48Q144 48 144 60L144 94Q144 106 132 106L26 106Q14 106 14 94L14 60Q14 48 26 48Z"/><path class="sk-l1" d="M23.8 46.6 C49.1 49, 68.5 48.7, 130.3 46.6 M25.4 47.8 C62 49, 100.8 49, 131.9 47.2 M132 48 C139.1 46.6, 143.7 51.7, 144.5 61.7 M132.7 48.6 C142.4 47.5, 144.5 51.7, 144.7 62.2 M144 61.9 C144.6 72.4, 145.2 81.2, 143.6 96 M143.3 60.1 C143 69.6, 144.3 77.5, 144.4 94.9 M144 94 C142.6 101.7, 139.1 105.9, 130.7 108.2 M145.3 94.6 C142.9 100.7, 137.5 107, 129.7 103.7 M132.2 105.5 C94.3 107.6, 53 105.8, 28.2 107.3 M131 107 C106.8 105.5, 80.3 105.9, 27 105.8 M26 106 C19.6 107.8, 16 101.5, 12.3 92.6 M27.5 104.3 C18.5 108.1, 13 103.1, 16.3 95.2 M13.6 95.7 C16.1 81, 15.7 73.4, 14.4 61.3 M13.5 92.9 C13.4 80.7, 13.9 69.1, 14.3 60.6 M14 60 C14.7 53.7, 18.5 46.4, 27.3 46 M14.8 61.6 C15.5 51.3, 18.8 48.8, 27.6 49.7 M26 48 C26 48, 26 48, 26 48 M26 48 C26 48, 26 48, 26 48"/><text class="sk-t" x="79" y="83.8" font-size="20" text-anchor="middle">office</text><path class="sk-l2 sk-thick" d="M150.9 78.9 C163.8 75.6, 180.5 76.6, 221.6 78.3 M149.8 76 C177.3 76, 203.1 77.6, 222.4 75.9"/><path class="sk-l2" d="M221.9 77.3 C220.2 77.7, 217.2 79.8, 211.2 83.5 M222.1 77.1 C217.6 79.4, 213.6 82.3, 211.2 84"/><path class="sk-l2" d="M221.4 76.9 C219.3 76.2, 217.7 74.5, 210.1 71 M222.2 76.9 C219.4 75.2, 217.2 73.9, 210.5 70.5"/><path class="sk-f2" d="M240 48L356 48Q368 48 368 60L368 94Q368 106 356 106L240 106Q228 106 228 94L228 60Q228 48 240 48Z"/><path class="sk-l2" d="M241.6 46.5 C263.7 48.5, 288.4 48.7, 355.2 48.3 M241 49 C268.2 47.9, 295.5 47.6, 355.6 48.3 M356 48 C365.1 49, 368.8 52.1, 370 62 M357.7 47.7 C362 49.3, 366.6 50.7, 370.5 59.1 M369.2 59.8 C368.3 68.8, 367.4 77.1, 369.9 95.9 M369 60.8 C368.3 69.6, 368.1 79.4, 367.3 93.2 M368 94 C365.9 104, 365.7 105.8, 355.2 106.9 M368.7 95 C366.3 102.1, 365.1 108.4, 357.4 106 M354.4 104.6 C323.7 109.2, 297.1 108.4, 242.2 104.8 M356.9 107 C311 107, 267.4 106.1, 239.3 106.3 M240 106 C231.4 104.5, 229.9 103.7, 226 94.9 M241.7 104.6 C234.2 104.9, 225.7 102.3, 225.8 95.8 M227.9 96 C227 80.9, 227 68.8, 230 58.9 M228.2 93.2 C227.5 87.6, 227.6 79.5, 228.8 59.7 M228 60 C226 51.5, 232.2 49.2, 239.5 49.2 M226.1 58.8 C228.9 51.6, 231.1 49.3, 240.3 45.7 M240 48 C240 48, 240 48, 240 48 M240 48 C240 48, 240 48, 240 48"/><text class="sk-t sk-b" x="298" y="83.8" font-size="20" text-anchor="middle">airport</text><path class="sk-l2 sk-thick" d="M374.3 78.7 C386.4 77.5, 402 78.9, 446.5 75.6 M373.1 77.2 C392.7 77.7, 410.9 76.7, 446 77"/><path class="sk-l2" d="M445.7 77.2 C443.7 78, 441.8 80.3, 435.5 84.1 M445.8 76.8 C442.7 79.1, 439.4 80.4, 435 83.6"/><path class="sk-l2" d="M445.2 76.8 C444.4 75, 440.9 75, 434.4 70.1 M446 77.3 C442.3 75.1, 439.4 73.1, 435.2 70.1"/><path class="sk-f3" d="M464 48L574 48Q586 48 586 60L586 94Q586 106 574 106L464 106Q452 106 452 94L452 60Q452 48 464 48Z"/><path class="sk-l3" d="M464.9 46.3 C485.1 51, 507.6 47.2, 574.1 50.1 M464.3 48 C499.9 47.5, 533.7 46.9, 573.2 47.2 M574 48 C580.7 47, 587.9 52.5, 585.2 58 M572.3 46.7 C580.7 46.1, 587.8 49.8, 585.2 61.1 M584 62.2 C586.9 72, 584.4 82.1, 585.8 95.8 M586.6 59.3 C586.7 69.6, 587.3 79, 586.5 93.7 M586 94 C587.5 101.9, 581.9 105.7, 573.7 105.7 M586.2 95.4 C583.6 103.5, 581.7 104.6, 574.1 108.2 M575 108.1 C534.1 103.4, 496 103.4, 466.1 106.8 M574.7 106.9 C538.9 106.3, 503.6 106.3, 463.9 106.8 M464 106 C457.5 105.5, 453.8 101.6, 454.1 92.9 M466 104.9 C454.9 106.8, 453.4 101.5, 450.4 96.5 M452.3 92 C452.3 87.6, 452.7 77.8, 451.1 60.9 M452.8 93.5 C452.9 85.4, 452.7 76.3, 451.1 60.9 M452 60 C451.6 53.7, 455.9 47.7, 466.1 48 M451.8 60.3 C452.4 52, 458.5 49.8, 463 46.7 M464 48 C464 48, 464 48, 464 48 M464 48 C464 48, 464 48, 464 48"/><text class="sk-t sk-b" x="519" y="83.8" font-size="20" text-anchor="middle">Paris</text><path class="sk-l3 sk-dash sk-thick" d="M297.7 113.6 C298.8 123.9, 298.9 132.6, 299.4 168.3 M298.7 111.2 C297.6 131.2, 297.9 151.3, 297.7 166.9"/><path class="sk-l3" d="M297.4 168.2 C296.1 165.7, 294.7 163, 290.7 156.3 M298.4 168.2 C295.4 163.9, 292.9 159.9, 291.4 157.2"/><path class="sk-l3" d="M298.6 167.7 C299.4 165.3, 300.6 163.1, 304.6 157.3 M297.7 167.9 C300.9 163.5, 303.3 159.2, 304.9 157.1"/><text class="sk-t sk-c3" x="314" y="148" font-size="20" text-anchor="start">becomes the goal below</text><text class="sk-t sk-b" x="14" y="196" font-size="20" text-anchor="start">lower level: minutes</text><path class="sk-f1" d="M26 216L112 216Q124 216 124 228L124 258Q124 270 112 270L26 270Q14 270 14 258L14 228Q14 216 26 216Z"/><path class="sk-l1" d="M26.3 214.1 C45.3 214.1, 61.9 215.2, 113 215.4 M25.6 214.9 C44.1 215.2, 61 216.5, 113.1 216.3 M112 216 C120.7 217.3, 122.6 221, 124.7 226.3 M111.3 213.8 C119.3 216, 124 222, 125 226 M123.2 228.1 C125.5 235.4, 125.8 243.9, 126.1 259.8 M124.2 228 C122.9 236.4, 124.2 246.5, 123.4 258.2 M124 258 C124.7 263.8, 118.1 269.7, 112.2 268.4 M123.6 259.7 C126.1 263.9, 118.3 269.9, 110.7 269.5 M111.2 271.2 C90.9 269, 67.6 270, 28.1 268.4 M112.4 270.8 C90.7 271.6, 67.6 270.1, 26.5 269.1 M26 270 C17.3 270.6, 15.7 267.8, 15.7 259.2 M28.2 269.1 C18.6 267.7, 14.1 264.7, 13 256.1 M14.7 256.3 C15.6 248.3, 16.4 243.7, 14.6 226.5 M13.3 257.9 C14.1 248.5, 13.5 241.6, 13.6 228 M14 228 C15.3 219.6, 17.6 214.1, 26.4 214.9 M15.6 229.9 C13.8 220.3, 18.7 218.3, 23.7 215.7 M26 216 C26 216, 26 216, 26 216 M26 216 C26 216, 26 216, 26 216"/><text class="sk-t" x="69" y="249.8" font-size="20" text-anchor="middle">office</text><path class="sk-l2 sk-thick" d="M127.1 244.4 C134 244.8, 139.5 242.7, 157.9 245 M128 243.3 C135 242.4, 143.3 243, 159.3 243.1"/><path class="sk-l2" d="M159.2 243.1 C158.3 244.5, 155.7 245.6, 148.6 249.8 M160.1 242.8 C156.9 244.2, 154.4 245.9, 148.8 249.6"/><path class="sk-l2" d="M160.3 242.7 C157.3 241.5, 156.2 240.2, 149.1 235.8 M160.3 243.3 C157.3 241.6, 154.3 239.6, 149 236.1"/><path class="sk-f2" d="M178 216L264 216Q276 216 276 228L276 258Q276 270 264 270L178 270Q166 270 166 258L166 228Q166 216 178 216Z"/><path class="sk-l2" d="M177.7 214 C195.9 213.9, 211.4 215.5, 265.9 217.1 M177 216.1 C203.2 216.9, 228.1 215.7, 264.7 215.2 M264 216 C270.3 215.3, 275.7 221.4, 273.9 226.6 M264.3 217.3 C272 217.8, 274.1 221, 273.8 228 M276.5 226 C277.2 238.1, 276.1 252.4, 276 259.7 M275.8 228.7 C275.3 236.4, 275.1 246, 276.6 258.7 M276 258 C276 266.1, 272.7 269.6, 264.7 271.5 M275.1 260.1 C277.4 265.3, 273.9 271.3, 266.4 271.8 M265.8 270.3 C236 270.4, 206.3 267.9, 180.1 270.3 M264.2 270.8 C229.5 268.5, 195.9 270.1, 179 269.7 M178 270 C171.4 271.6, 167.6 265.6, 167.4 257.2 M176 269.4 C172.3 269.6, 164.8 263.8, 165.6 256.8 M167.1 256.6 C164.6 248.4, 165.7 239.5, 168.1 228.5 M165.9 258.2 C166.1 248.7, 165.2 238.8, 166.1 227.1 M166 228 C164.5 221.8, 169.3 216.9, 176.6 218.1 M164.9 227 C165.2 220.6, 169 213.7, 179.5 216.6 M178 216 C178 216, 178 216, 178 216 M178 216 C178 216, 178 216, 178 216"/><text class="sk-t" x="221" y="249.8" font-size="20" text-anchor="middle">street</text><path class="sk-l2 sk-thick" d="M278.4 244.2 C284.6 245.2, 293.4 243.6, 310.8 242.4 M279.4 242.3 C289.5 243.9, 299 244.2, 311 242"/><path class="sk-l2" d="M312.6 243 C309.7 244.7, 308.3 245.9, 300.9 250.4 M311.9 243.2 C308.7 245.4, 304.6 247.6, 300.7 250"/><path class="sk-l2" d="M312.1 242.6 C310.5 241.8, 307.3 240.7, 301.4 236.4 M312.1 243 C308.3 240.7, 303.8 238, 300.8 236.5"/><path class="sk-f2" d="M330 216L416 216Q428 216 428 228L428 258Q428 270 416 270L330 270Q318 270 318 258L318 228Q318 216 330 216Z"/><path class="sk-l2" d="M329.1 213.8 C346.5 215.9, 365.4 218, 414.4 214.5 M330.5 215.1 C362.2 216.4, 395.1 217, 416.4 216.4 M416 216 C424.3 217.6, 428.8 221.8, 427.4 227 M417.3 216.4 C424.7 214.7, 429.3 220.1, 427.6 230 M429.7 228.4 C429.8 239.3, 427.1 244.5, 425.9 259.6 M427.3 227.2 C427.7 238.5, 428.3 247.8, 427.6 257 M428 258 C427.2 264.1, 422.9 269.5, 417.2 270.3 M426.6 256.1 C428.8 266.7, 424.5 267.5, 417.1 269 M416 269.4 C393.9 271.8, 374.9 270.2, 332.1 267.9 M415.9 270.7 C387.7 269.9, 358.6 270.1, 329.4 270.2 M330 270 C321.2 268.3, 319.5 267.9, 319.1 259.5 M328.2 269.7 C321 271.5, 315.5 268.1, 318.2 257.5 M319.4 257 C317.1 248.5, 318.6 235.3, 317.2 226.1 M318.6 258.5 C317.3 246.8, 318.3 235.9, 318.6 228.4 M318 228 C318.2 219.6, 321 215.4, 331.2 216.9 M318.6 228.6 C316.6 220.9, 324.4 214.2, 330.2 217.6 M330 216 C330 216, 330 216, 330 216 M330 216 C330 216, 330 216, 330 216"/><text class="sk-t" x="373" y="249.8" font-size="20" text-anchor="middle">taxi</text><path class="sk-l2 sk-thick" d="M429.8 244.1 C439.6 241.1, 443 244.4, 463.8 244.1 M432.9 243.4 C444 243.1, 456.8 243.2, 464.8 243.1"/><path class="sk-l2" d="M464.3 243 C461.3 245, 459.4 246.4, 453.2 249.5 M463.7 242.9 C461.8 244.4, 459.3 245.6, 452.5 249.6"/><path class="sk-l2" d="M463.9 242.6 C461.9 241.9, 460 239.5, 452.2 237 M463.8 243.4 C461.4 241.2, 458.5 239.9, 452.7 236.1"/><path class="sk-f3" d="M482 216L574 216Q586 216 586 228L586 258Q586 270 574 270L482 270Q470 270 470 258L470 228Q470 216 482 216Z"/><path class="sk-l3" d="M480.4 218.1 C498.3 215.7, 517.3 213.9, 573.3 216.2 M481.9 216.2 C505.7 215.9, 530.9 216.3, 574 215.3 M574 216 C580 215.6, 587.9 217.9, 586.9 227.3 M572 215.5 C583.3 216.5, 585.4 219.2, 587.4 226.9 M584.5 226.3 C587.6 236, 587.7 241.1, 586.2 259.5 M584.9 227.9 C586.9 238.5, 586 247.4, 586.7 257.5 M586 258 C584.4 266.4, 583.5 269.5, 575.7 269 M584 256.5 C586.1 268.1, 581.1 268.8, 573.8 271.3 M572.2 268.5 C543 268.9, 511.2 272.6, 484.1 269.9 M573.6 270.7 C548 269, 524 270.2, 481.9 270.7 M482 270 C475.4 269.3, 471.4 265.7, 470.8 257.5 M480.5 270 C474.7 268.4, 471.2 267.3, 470.8 258.2 M471.8 257.3 C470.4 250.2, 467.9 243.1, 470.7 228.1 M469 258.8 C470.8 250.8, 469.2 245, 471 227.4 M470 228 C471.9 221.8, 472.7 213.8, 481.4 215.8 M467.9 230.1 C468.1 221.3, 474.7 214.7, 480.9 213.6 M482 216 C482 216, 482 216, 482 216 M482 216 C482 216, 482 216, 482 216"/><text class="sk-t sk-b" x="528" y="249.8" font-size="20" text-anchor="middle">airport</text><path class="sk-l0 sk-dash" d="M223.6 276.9 C222 283.5, 222.3 291.3, 222.7 316.4 M222.3 275.4 C220.8 286.8, 221.6 300.7, 222.5 317"/><path class="sk-l0" d="M222.1 317.9 C221.2 315.2, 219.9 313.1, 216 307.2 M222.2 318.3 C220.1 315, 218.2 311.2, 215.6 307.2"/><path class="sk-l0" d="M221.7 317.5 C222.9 316.4, 224.2 313.2, 228.3 306.6 M222.4 318 C224.2 314.6, 226.4 310.5, 228.4 307.1"/><text class="sk-t" x="300" y="350" font-size="20" text-anchor="middle">and below that: doors, stairs, single steps</text></svg><figcaption>In short: the upper floor plans few, large steps with few details. Each step it predicts is the goal for the floor below.</figcaption></figure>

The slides give the rule in one line: the predicted state at level $$k$$ sets the task for level $$k-1$$. As a cost, in our notation:

$$
C^{(k-1)} = D\big(f^{(k)}(s^{(k-1)}_{\text{end}}),\ \hat s^{(k)}_{1}\big)
$$

$$\hat s^{(k)}_1$$ is the first state that the upper level predicts, and $$s^{(k-1)}_{\text{end}}$$ is where the plan of the lower level ends. The two levels use different numbers. So the encoder $$f^{(k)}$$ of the upper level first translates the lower state, and then $$D$$ compares.

Small numbers show why this helps. Take 60 steps with 2 choices each. A search over all of them has $$2^{60}$$ plans, a number with 19 digits. Now let the upper level choose between 2 ways for each block of ten steps. That makes $$2^6 = 64$$ plans on top. Then each of the six blocks needs $$2^{10} = 1024$$ plans, so 6,208 in all.

This has a price. If the upper level chose badly, the lower one cannot repair it, and the best plan may never be seen.

It also helps the predictions. Meta's post has a nice example. "A cook is making crêpes" lets you predict the next ten minutes: flour, milk, eggs, a hot pan. The path of the cook's hand can be predicted for a moment only. **Less detail, longer view.**

> [!PAPER] Dawid and LeCun (2023), Introduction to Latent Variable Energy-Based Models · Figure 11 · page 22
> [![Two JEPAs on top of each other. The lower one predicts the embedding of the next input. The upper one takes the embeddings of the lower one and predicts the embedding of a later input](/img/jepa/papers/g1-hjepa.png)](/img/jepa/papers/g1-hjepa.png)
>
> **What it says:** The lower JEPA-1 makes "short-time predictions based on many details". The higher JEPA-2 makes predictions for the longer term with fewer details.
>
> **What it means:**
>
> Follow the blue arrows up. The second encoder does not read the picture. It reads the embedding of the first one, and it may drop more. So each floor has its own predictor, its own comparison and its own idea of what matters.
>
> This is a drawing of 2022, not a result. The slides of January 2024 still list it under work on "toy planning problems". Trained versions came in 2026. In October came one that is close to this drawing, with its own embeddings on each floor, and [it has its own page](jepa-hierarchy.md).

## What LeCun tells others to give up

One slide of January 2024 makes the plan into four pieces of advice. They are short and sharp, so they are often quoted. Here they are with a remark of ours on each.

| Give up | Use in its place | Our remark |
|---|---|---|
| generative models | joint embedding | the reason is the wasted detail. [The blur alone](jepa-why-not-pixels.md) is no longer a good reason |
| probabilistic models | energy-based models | the score alone does not say how probable an answer is. [Two pages](jepa-energy.md) weigh this |
| contrastive methods | regularised methods | not all JEPAs follow: VL-JEPA is trained with a contrastive loss |
| reinforcement learning | model-predictive control | the slide itself allows an exception |

The exception is often left out. The slide says to use reinforcement learning when a plan does not give the predicted result, to adjust the world model or the critic. In an [interview of March 2024](https://lexfridman.com/yann-lecun-3-transcript/) LeCun also said that it should not be abandoned completely. But its use should be small, because it needs so many samples.

## What exists, and what is still a drawing

The post ends with honest words: many parts "are still to be defined", and the effort comes with "no guarantees of success". Five years later the plan looks like this, as far as this section covers it:

| Part | State at the start of 2027 |
|---|---|
| Perception | built: [I-JEPA](jepa-i-jepa.md), [V-JEPA](jepa-v-jepa.md) and their followers |
| World model with actions | built for robot arms and small simulated worlds: [V-JEPA 2-AC](jepa-robots.md), [LeWorldModel](jepa-leworldmodel.md) |
| Planning by search | works for short tasks. Long ones are [the weak point](jepa-good-prediction-bad-plan.md) |
| Hierarchy | trained in 2026. [One system](https://arxiv.org/abs/2604.03208) plans on two levels with one embedding space, also on a real robot arm. [H-JEPA](jepa-hierarchy.md) of October learns a space for each level, so far in simulation and on recorded robot videos |
| Cost | usually just the distance to a goal picture. We found no built-in needs and rarely a learned critic |
| Latent $$z$$ | missing in most models. [S-JEPA](https://arxiv.org/abs/2611.09302) of November 2026 trains one, for photos |
| Memory, configurator | we found no JEPA paper that trains them as the plan describes |

So JEPA, the learning part, has grown a lot. The machine around it is still mostly a drawing. Do not confuse the two when somebody says that "JEPA plans" or "JEPA reasons".

LeCun's own list of open problems, on slide 75 of January 2024, agrees with much of this. It names a JEPA with a latent $$z$$ that may hold only a little information, and learning the cost. It also names planning when the future is uncertain or the world model is partly wrong.

## Summary

- The plan has six modules: perception, world model, cost, actor, short-term memory and configurator.
- The cost has a fixed half (basic needs, rules) and a learned half, the critic.
- To plan is to search for actions that make the imagined cost small. The weights do not change during the search.
- In the cart example, the slope leads from cost 9 to 1.80. After a surprise, the rest of the way cost 1.92 with a new plan and 2.16 with the old one.
- This is model-predictive control with a learned model: take the first step, look, plan again.
- H-JEPA puts such models on top of each other. What the upper level predicts is the goal of the level below.
- Perception and small world models exist. The configurator and the memory are still mostly on paper, and a real $$z$$ is rare.

**Next:** [Where JEPA came from](jepa-where-it-came-from.md). Thirty years before the name, two papers had the same idea and the same problem.

## References

1. Meta AI. [*Yann LeCun on a vision to make AI systems learn and reason like animals and humans*](https://ai.meta.com/blog/yann-lecun-advances-in-ai-research/). 23 February 2022.
2. A. Dawid, Y. LeCun. [*Introduction to Latent Variable Energy-Based Models: A Path Towards Autonomous Machine Intelligence*](https://arxiv.org/abs/2306.02572). 2023.
3. Y. LeCun. [*Objective-Driven AI*](https://www.ece.uw.edu/wp-content/uploads/2024/01/lecun-20240124-uw-lyttle.pdf), slides of a lecture at the University of Washington. 24 January 2024. Modules: slide 31. MPC: 33. Hierarchy: 35 to 37. Advice: 50. Open problems: 75.
4. Y. LeCun. [*A Path Towards Autonomous Machine Intelligence*](https://openreview.net/forum?id=BZ5a1r-kVsf), version 0.9.2. 27 June 2022. Not read for this page.
5. L. Fridman. [*Yann LeCun: Meta AI, Open Source, Limits of LLMs, AGI and the Future of AI*](https://lexfridman.com/yann-lecun-3-transcript/), transcript. March 2024.
6. W. Zhang et al. [*Hierarchical Planning with Latent World Models*](https://arxiv.org/abs/2604.03208). Preprint, April 2026.
