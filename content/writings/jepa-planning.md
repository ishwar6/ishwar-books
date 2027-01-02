---
title: "Planning With a World Model: CEM, MPPI and MPC by Hand"
description: "How a world model chooses actions: imagine many plans, keep the best, repeat. CEM, MPPI and gradients worked out by hand, and a wall that stops all three."
date: 2027-01-02
tags: [jepa, world-models, robotics, maths]
series: "JEPA, From the Ground Up"
motif: graph
accent: "#4fd1a1"
series_part: 22
---

An agent stands in a room. The goal is in the next room, and there is a door. The agent has a **perfect** model of this world: whatever it imagines is exactly what would happen. Before each step it imagines 200 plans, five times over. Then it does the first step of the average of the best twenty.

We let it try 60 times. It reached the goal **0** times. Each time it walked straight to the wall and stayed there, looking at the goal through the bricks.

Then we changed one line of the program. Not the model, not the search, only how "far from the goal" is measured. It reached the goal **60** times out of 60.

This page explains both numbers. It needs no neural network, only a small grid and some sums.

> [!TIP] The whole idea in one minute
> A world model says what happens if you act. Planning turns this around: which actions make the thing happen that I want? Give every plan an **energy**: how far from the goal does it end? Then search for the plan with the lowest energy. The usual search tries many random plans, keeps the best few, tries new ones near them, and repeats. Then do only the **first** step, look at the world again, and plan anew.

## Planning is learning with the roles swapped

Training a network means: the data stand still, and the weights move until the loss is small. Planning is the mirror image. The weights stand still, and the **actions** move until the energy is small.

We need four things. $$s_0$$ is the embedding of what the agent knows now: [the state](jepa-world-models.md), not only one picture. $$s_g$$ is the embedding of the goal, for example of a goal picture. $$g_\phi$$ is the predictor, and $$H$$ is the **horizon**, the number of steps that we look ahead. First comes the imagination, step by step:

$$
\hat s_0 = s_0, \qquad \hat s_{t+1} = g_\phi(\hat s_t, a_t)
$$

Then the [energy](jepa-energy.md) of the whole plan. It is low if the plan ends near the goal:

$$
E(a_0, \dots, a_{H-1}) = D(\hat s_H, s_g)
$$

$$D$$ is a distance, such as the sum of squared differences. And planning is this line:

$$
a^*_{0:H-1} = \arg\min_{a_0, \dots, a_{H-1}} E(a_0, \dots, a_{H-1})
$$

In words: among all allowed lists of $$H$$ actions, take the one with the lowest energy. The star marks the winner.

Often the energy adds up the distance at every step, not only at the last one:

$$
E_{\text{all}} = \sum_{t=1}^{H} D(\hat s_t, s_g)
$$

This version likes plans that arrive **early**. We will see that the difference is not small.

> [!PAPER] Assran et al. (2025), V-JEPA 2 · §3 · page 11
> [![Planning with V-JEPA 2-AC: two predictors in a row, a goal image and the distance between them](/img/jepa/papers/g6-vjepa2-planning.png)](/img/jepa/papers/g6-vjepa2-planning.png)
>
> **What it says:** a plan is found by "minimizing the L1 distance between" the imagined state and the goal. The loss is optimised "with respect to the actions", and the search is the cross-entropy method.
>
> **What it means:** read it from left to right. The same encoder turns the picture of now and the picture of the goal into embeddings. Between them, the predictor walks step by step with the actions $$a_1$$ to $$a_t$$. The hills above the actions are bell curves: the plan starts as pure chance, and the search makes the hills narrow. No arrow goes back into the networks. They are finished.

## Six plans on a grid

Now with numbers. Let the embedding be the place of the agent, and let the model be $$\hat s_{t+1} = \hat s_t + a_t$$. The start is $$(0,0)$$, the goal is $$(3,1)$$, and we look $$H = 3$$ steps ahead. The energy is the squared distance from the last place to the goal. Places and actions may be any numbers. We chose six plans with whole numbers, so that you can check them:

| Plan | $$a_0$$ | $$a_1$$ | $$a_2$$ | Ends at | Energy |
|---|---|---|---|---|---|
| A | (1, 0) | (1, 0) | (1, 0) | (3, 0) | 1 |
| B | (1, 1) | (1, 0) | (0, 0) | (2, 1) | 1 |
| C | (0, 1) | (0, 1) | (1, 0) | (1, 2) | 5 |
| D | (1, 0) | (1, 1) | (1, 0) | (3, 1) | **0** |
| E | (1, −1) | (1, 0) | (1, 0) | (3, −1) | 4 |
| F | (−1, 0) | (0, 0) | (1, 1) | (0, 1) | 9 |

Check one: plan C ends at $$(1,2)$$, so its energy is $$(1-3)^2 + (2-1)^2 = 5$$.

<figure class="fig sketch"><svg viewBox="0 0 600 420" role="img" aria-label="The six plans of the example on a grid. The start is at 0, 0 and the goal at 3, 1. Plan D ends on the goal. Plans A and B end one field away. Plans C, E and F end further away."><path class="sk-l0 sk-dash" d="M36.4 31 C39.9 95.3, 38.6 158.3, 36.8 347 M37.6 31.9 C38.5 142.2, 39.7 252.6, 38 347.4"/><path class="sk-l0 sk-dash" d="M150.7 33.3 C150.6 94.7, 152.2 158.5, 149.7 348.9 M149.9 31.3 C148 148.8, 147.3 267.1, 150.3 347.2"/><path class="sk-l0 sk-dash" d="M261.8 32.5 C264.4 94, 262.8 158.8, 262.7 347.6 M262.1 32.3 C261.8 155.4, 262.4 280, 262.6 348.6"/><path class="sk-l0 sk-dash" d="M372.9 31.7 C375.1 96.5, 376.4 159, 372.5 349.5 M374.4 31.7 C375.6 98.8, 376 166.5, 373.4 348.4"/><path class="sk-l0 sk-dash" d="M487.1 30.9 C488.9 95.8, 490 159.2, 485.4 348.2 M486.7 32.7 C485.1 107, 485.2 181, 485.7 348.2"/><path class="sk-l0 sk-dash" d="M24.1 328.7 C121.6 329.5, 220.5 330.1, 516.2 327.4 M23.6 328.1 C150.2 327.9, 276.1 327.5, 516 328"/><path class="sk-l0 sk-dash" d="M23.6 236.2 C122.4 233.9, 221.2 235, 516.8 236.5 M23.8 235.7 C160.4 237.3, 296.7 236.7, 516.2 235.9"/><path class="sk-l0 sk-dash" d="M23.1 143.8 C123.1 143.7, 220 145.2, 515.5 143.8 M24 144.3 C170.7 146.7, 318.2 146.8, 516.4 143.8"/><path class="sk-l0 sk-dash" d="M24.4 51.3 C122.1 55.2, 220.7 53.7, 516 52.9 M24.1 52 C181.8 50.8, 338.8 50.6, 515.7 51.7"/><path class="sk-lbad" d="M142.7 230.6 C144.3 211.3, 144.5 190.3, 144.4 137.3 M143.7 228.2 C143.8 197.6, 144.2 167.1, 142.7 135.9"/><path class="sk-lbad" d="M142.4 137.2 C143.8 139.2, 145.1 140.9, 149.1 147.6 M143.4 137.2 C145.2 141, 147.7 145.2, 149.8 148.5"/><path class="sk-lbad" d="M143.6 136.7 C141.8 138.8, 140.3 141, 136.2 148.6 M142.7 136.9 C140.9 141.2, 138.1 145.4, 136.5 148.4"/><path class="sk-lbad" d="M143.3 135.1 C144.8 116.5, 144.2 99.2, 144 44.4 M142.6 135.9 C143.8 117.5, 143 99.9, 144.1 45.3"/><path class="sk-lbad" d="M142.7 45.5 C144.2 47.8, 145.2 49.3, 149 56.9 M143 45.1 C144.5 47.3, 146.4 50, 149.5 56.2"/><path class="sk-lbad" d="M142.2 45.1 C142.2 47.4, 140.5 49.3, 136 56.2 M143.1 44.8 C141 47.4, 139.5 50.1, 136.2 56.1"/><path class="sk-lbad" d="M143.9 44.1 C164.3 45.3, 189.7 45.7, 255.6 43.5 M143.8 45.9 C173.9 45.3, 204.4 44.7, 255.3 44.5"/><path class="sk-lbad" d="M254.9 44.3 C253.1 45.9, 250.2 47.8, 244.5 52.1 M254.6 45 C251.8 47.2, 248.5 48.7, 244.1 51.4"/><path class="sk-lbad" d="M254.4 45.4 C252.2 44.4, 250.8 42.5, 243.5 38.1 M254.8 44.7 C251.4 43.1, 247.7 41.1, 243.5 37.9"/><path class="sk-lbad" d="M158.6 243.1 C178.5 264, 203.1 282, 269.2 337 M156.8 243.7 C195.8 272.9, 232.3 303.4, 268.4 335.9"/><path class="sk-lbad" d="M269.1 334.6 C267.1 334.7, 263.6 334.7, 256.7 333.2 M269.1 335 C264.6 334.4, 259.6 333.4, 256.1 333.3"/><path class="sk-lbad" d="M268.7 334.2 C267.9 332.3, 267.6 330.6, 264.1 322.2 M269.2 334.7 C267.3 330.4, 265.9 326, 264.8 322.9"/><path class="sk-lbad" d="M266.8 336.1 C292.6 332.4, 312 335.7, 380.8 336.1 M269.9 335.4 C312.8 336.1, 357.5 336.2, 381.8 335.1"/><path class="sk-lbad" d="M381.3 335 C378.3 337, 376.4 338.4, 370.2 341.5 M380.7 334.9 C378.8 336.4, 376.3 337.6, 369.5 341.6"/><path class="sk-lbad" d="M380.9 334.6 C378.9 333.9, 377 331.5, 369.2 329 M380.8 335.4 C378.4 333.2, 375.5 331.9, 369.7 328.1"/><path class="sk-lbad" d="M379.4 337.1 C401.3 334.6, 424.3 332.8, 492.3 335.2 M380.9 335.2 C409.9 335.1, 440.4 335.4, 493 334.3"/><path class="sk-lbad" d="M493.6 335.3 C490.7 336, 488.6 337.1, 482.1 341.1 M493.1 334.8 C489.5 336.6, 486.6 339.2, 482 341.3"/><path class="sk-lbad" d="M493.1 334.9 C491.3 333.1, 489.1 331.9, 482.6 328.7 M493.2 335.3 C489.8 333.3, 486.5 331, 482.2 328.6"/><path class="sk-lbad" d="M146.1 231.6 C123.6 234.5, 101 231.9, 33.9 232.3 M148 233 C110.4 233.3, 73.9 231.8, 34.2 233.7"/><path class="sk-lbad" d="M34.2 233.7 C37.5 232, 39.6 230.2, 46.2 227 M34.7 232.7 C38.6 230.9, 42.4 228.6, 46 226.4"/><path class="sk-lbad" d="M35.3 233.3 C36.6 234.3, 40.1 235.5, 46.7 239.7 M34.9 233.2 C39.5 235.5, 43.3 237.8, 46.2 239.7"/><path class="sk-lbad" d="M34.7 232.6 C58.5 214.3, 79.9 196.9, 145.5 139.4 M35 232.8 C79.5 197.3, 122 160.2, 147.6 140.8"/><path class="sk-lbad" d="M146.4 140.5 C146.8 142.8, 145.5 146, 142.6 153.6 M147.1 140.6 C146 143.5, 145.3 146.3, 143 153.1"/><path class="sk-lbad" d="M147.6 141.6 C144.2 141.9, 141.1 142, 134.5 142.6 M147.3 141.1 C143.7 141.4, 140.8 141.8, 133.9 142.6"/><path class="sk-l3 sk-thick" d="M156.3 242.6 C179.8 243.9, 200.4 244.2, 266.1 243.9 M155 241.5 C185.1 241.1, 213.4 242.4, 267.8 241"/><path class="sk-l3" d="M267.7 241.8 C265.3 243.2, 263.9 245.1, 256.7 248.7 M267.8 242.3 C265 243.6, 261.7 245.7, 256.9 249"/><path class="sk-l3" d="M267.2 241.4 C266 240.2, 262.9 239.8, 257.1 234.7 M267.9 242 C264.5 239.6, 261.7 237.7, 257.1 235.5"/><path class="sk-l3 sk-thick" d="M268.9 243.6 C288.5 238.8, 312.7 242.7, 382.1 243 M268.1 241.3 C304.6 242.3, 338.9 241.7, 378.9 242.4"/><path class="sk-l3" d="M379.9 242.2 C377.8 243.8, 376.1 245.4, 368.5 248.4 M380.2 242.3 C376.4 244.6, 372.8 246.4, 368.7 248.7"/><path class="sk-l3" d="M379.4 241.8 C378.4 240.7, 375 238.5, 369 235.9 M380.3 242 C375.9 239.8, 371.9 237.5, 368.8 235.3"/><path class="sk-l3 sk-thick" d="M381.6 240.2 C401.6 241, 425.1 239.8, 493.6 242.1 M379.1 241.1 C421.9 241.2, 466.7 241, 492.3 241.6"/><path class="sk-l3" d="M492.1 242.5 C490.2 242.8, 488.2 244.1, 480.4 248.1 M491.8 242.2 C490 243.5, 487.5 244.5, 481.1 248.5"/><path class="sk-l3" d="M491.7 242.1 C489.3 241.4, 487.2 239, 480.8 235.6 M491.9 241.9 C489.5 240.5, 486.7 239.2, 480.5 235"/><path class="sk-l3 sk-thick" d="M142.8 230.2 C168.6 213.8, 191.3 193.4, 258.2 138.1 M145.2 232.1 C171.1 209.5, 199.4 186.9, 256.5 140"/><path class="sk-l3" d="M257.3 138.3 C255.3 141.5, 256 143.7, 252 151.9 M257.2 139.1 C256.2 142.2, 254.4 145.3, 252.6 151.5"/><path class="sk-l3" d="M256.9 139.5 C254.3 139.1, 251.6 139.7, 244 140.9 M257.4 138.8 C253.4 139.4, 249.7 140.3, 244.3 141"/><path class="sk-l3 sk-thick" d="M255.4 139.1 C280.9 138, 302.8 139.7, 369.8 137.2 M256.2 139.8 C291.6 139.1, 325.9 139.5, 369.9 139.2"/><path class="sk-l3" d="M369.6 138.6 C366.4 141, 363.9 141.9, 358.6 146 M368.9 139 C365 141, 361.8 143.9, 357.6 145.7"/><path class="sk-l3" d="M369.1 138.2 C367 138, 364.4 136.5, 357.5 132 M369 138.7 C365.3 137, 361 134.4, 357.7 132.2"/><path class="sk-l3 sk-thick" d="M149.1 237.1 C170.7 237.2, 196.2 238.2, 262.4 237.7 M150.4 236.6 C192.1 237.2, 234.7 235.7, 262.1 235.3"/><path class="sk-l3" d="M261.2 236 C259.8 237, 257 239.1, 251.5 242.7 M262.3 235.9 C257.5 238.8, 253.1 241.5, 251.1 242.4"/><path class="sk-l3" d="M262.3 235.6 C260.4 234, 257.5 233.8, 250.4 228.7 M261.6 235.6 C259.2 234.7, 257.5 233.1, 251.2 229.7"/><path class="sk-l3 sk-thick" d="M261.7 238.1 C282.8 218.1, 307.5 199.9, 374 144.8 M261.3 236.4 C289.5 214.2, 315.7 191.1, 373.3 144.7"/><path class="sk-l3" d="M373.4 144.3 C373.5 146.7, 371.8 149.7, 370.1 155.9 M373.9 143.8 C372.9 147.2, 371.4 150.5, 369.6 156.4"/><path class="sk-l3" d="M374.6 143.9 C371 144.2, 369 144, 360.5 146.5 M374 144.3 C370.1 144.5, 366.8 145, 361.2 146"/><path class="sk-l3 sk-thick" d="M374.3 142.7 C397 142.3, 420.9 141.8, 485.5 143.9 M374.5 144.2 C408.8 143.1, 440.9 144.5, 486.7 143.9"/><path class="sk-l3" d="M485.7 144.7 C483 144.6, 481.2 146.2, 475.2 150 M486.3 143.8 C482.5 145.9, 479 148.4, 474.5 150.6"/><path class="sk-l3" d="M485.2 144.3 C483.7 143.2, 481.8 141, 474.1 137.6 M485.7 144.3 C482.1 141.3, 478.1 139.1, 474.6 137.1"/><circle class="sk-f1" cx="150" cy="236" r="15"/><path class="sk-l1" d="M147.8 220.7 C150.4 220.2, 154.9 221.3, 157.7 223.3 C160.5 225.3, 163.5 229.5, 164.4 232.6 C165.4 235.7, 165 239.1, 163.5 241.8 C162.1 244.4, 158.9 247, 155.9 248.6 C152.9 250.1, 148.1 251.7, 145.3 251 C142.5 250.3, 140.8 247, 139.1 244.4 C137.3 241.7, 134.9 238.1, 135 234.9 C135 231.7, 136.5 227.5, 139.4 225 C142.2 222.5, 149.5 220.5, 152.1 220.1 C154.7 219.8, 155 222.2, 155 222.7 M144.7 220.3 C147.7 219, 152.7 220.6, 155.9 222.1 C159 223.7, 162.3 226.3, 163.6 229.4 C164.9 232.5, 164.9 237.9, 163.7 240.9 C162.6 243.9, 159.4 245.7, 156.7 247.3 C154 248.9, 150 250.3, 147.4 250.4 C144.7 250.5, 142.5 250, 140.6 247.8 C138.8 245.7, 136.3 241.1, 136.2 237.5 C136 233.9, 138.1 228.9, 139.6 226.2 C141.1 223.5, 144.1 222.1, 145.2 221.3 C146.3 220.5, 146.2 220.9, 146.4 221.3"/><circle class="sk-f3" cx="486" cy="144" r="17"/><path class="sk-l3" d="M480 127.9 C483 126.6, 487.9 127.6, 491.4 128.7 C494.9 129.7, 498.9 131.3, 500.7 134.2 C502.5 137.2, 502.8 142.6, 501.9 146.4 C501.1 150.3, 498.1 155.1, 495.7 157.4 C493.3 159.8, 490.6 160.6, 487.3 160.6 C484 160.6, 478.5 159.7, 475.8 157.6 C473.1 155.4, 471.9 151.2, 471.3 147.7 C470.6 144.3, 470.2 140.2, 471.9 136.7 C473.6 133.2, 479.8 128.1, 481.7 126.6 C483.6 125.1, 483 126.9, 483.1 127.5 M479.9 127.9 C482.6 126.4, 485.8 126.5, 489 127.6 C492.1 128.6, 496.4 131.4, 498.6 134.3 C500.9 137.2, 502.5 141.1, 502.4 145 C502.4 148.8, 500.9 154.5, 498.2 157.4 C495.5 160.4, 489.6 162.4, 486.2 162.6 C482.7 162.7, 480.3 160.9, 477.4 158.4 C474.5 155.9, 470 151.5, 469 147.7 C467.9 143.9, 469.2 139, 470.9 135.7 C472.6 132.5, 477.6 129.4, 479.2 128.1 C480.8 126.8, 480.4 127.6, 480.7 127.8"/><text class="sk-t sk-c1 sk-b" x="144" y="276" font-size="20" text-anchor="middle">start</text><text class="sk-t sk-c3 sk-b" x="516" y="116" font-size="20" text-anchor="middle">goal</text><text class="sk-t sk-c3 sk-b" x="548" y="152" font-size="20" text-anchor="middle">D: 0</text><text class="sk-t sk-c3 sk-b" x="534" y="240" font-size="20" text-anchor="middle">A: 1</text><text class="sk-t sk-c3 sk-b" x="370" y="124" font-size="20" text-anchor="middle">B: 1</text><text class="sk-t sk-cbad sk-b" x="302" y="50" font-size="20" text-anchor="middle">C: 5</text><text class="sk-t sk-cbad sk-b" x="534" y="342" font-size="20" text-anchor="middle">E: 4</text><text class="sk-t sk-cbad sk-b" x="70" y="142" font-size="20" text-anchor="middle">F: 9</text><text class="sk-t sk-b" x="300" y="402" font-size="20" text-anchor="middle">the number is the energy of the plan</text></svg><figcaption>In short: six random walks from the same start. Only the end of a walk counts here. Green: the three that the search keeps.</figcaption></figure>

Plan D is a gift. In a real problem, with 7 numbers per action, no random plan hits the goal. So what do we do with plans that are only **nearly** good?

## The cross-entropy method: keep the best, try again near them

> [!DEFINITION] Cross-entropy method (CEM)
> A search that draws many random plans from a bell curve and keeps the best few, the **elites**. It moves and narrows the curve until it fits them, and draws again.

One round has three steps:

1. Draw $$N$$ plans. Every action $$a_h$$ comes from a bell curve with mean $$\mu_h$$ and standard deviation $$\sigma_h$$.
2. Imagine all of them with the model, and sort them by energy.
3. Keep the $$K$$ best, and compute the new curve from them:

$$
\mu_h = \frac1K \sum_{k \in \text{elites}} a_h^{(k)}, \qquad \sigma_h^2 = \frac1K \sum_{k \in \text{elites}} \big(a_h^{(k)} - \mu_h\big)^2
$$

Here $$a_h^{(k)}$$ is step $$h$$ of plan $$k$$. The two formulas are only the average and the spread of the good plans, for each number of an action on its own.

On our grid with $$K = 3$$ the elites are D, A and B. The new mean of the first step is $$\big((1,0) + (1,0) + (1,1)\big)/3 = (1, 0.33)$$. The second step gives $$(1, 0.33)$$ and the third $$(0.67, 0)$$. This average plan ends at $$(2.67, 0.67)$$, with the energy $$0.33^2 + 0.33^2 = 0.22$$.

The spread tells us even more. All three elites begin with one step to the right, so the spread of that number is **0**. They disagree about up or down, so there it is 0.47. The next round draws plans that surely go right and still try both heights. The search has learned something about the problem.

In practice, one small care is needed: a spread of exactly 0 never grows again. With six plans this happens at once. With hundreds of plans and noise in the numbers it is rare, and many programs also set a lower limit.

Nothing here needs a gradient. The model may be a neural network, a game or a wall with a hard edge. CEM only asks: which plan was better?

## Do one step, then plan again

> [!DEFINITION] Model predictive control (MPC)
> Plan $$H$$ steps, do only the first one (or the first few), look at the real world, and plan again from there.

<figure class="fig sketch"><svg viewBox="0 0 600 356" role="img" aria-label="The loop of model predictive control: look at the world, imagine many plans, keep the best plan, do only its first step, and look again."><path class="sk-f1" d="M32 40L168 40Q180 40 180 52L180 110Q180 122 168 122L32 122Q20 122 20 110L20 52Q20 40 32 40Z"/><path class="sk-l1" d="M29.8 38.6 C61.1 41.2, 86.5 40.9, 166.3 38.6 M31.4 39.8 C78.5 41.4, 127.7 41.4, 167.9 39.2 M168 40 C175.1 38.6, 179.7 43.7, 180.5 53.7 M168.7 40.6 C178.4 39.5, 180.5 43.7, 180.7 54.2 M180 53.9 C180.7 71.8, 181.3 88, 179.6 112 M179.3 52.1 C178.8 68, 180.1 82.4, 180.4 110.9 M180 110 C178.6 117.7, 175.1 121.9, 166.7 124.2 M181.3 110.6 C178.9 116.7, 173.5 123, 165.7 119.7 M168.2 121.5 C119.4 123.8, 67.1 122.1, 34.2 123.3 M167 123 C135.5 121.4, 101.7 121.8, 33 121.8 M32 122 C25.6 123.8, 22 117.5, 18.3 108.6 M33.5 120.3 C24.5 124.1, 19 119.1, 22.3 111.2 M19.6 111.7 C22.1 89, 21.7 73.4, 20.4 53.3 M19.5 108.9 C19.2 87.8, 19.7 67.3, 20.3 52.6 M20 52 C20.7 45.7, 24.5 38.4, 33.3 38 M20.8 53.6 C21.5 43.3, 24.8 40.8, 33.6 41.7 M32 40 C32 40, 32 40, 32 40 M32 40 C32 40, 32 40, 32 40"/><text class="sk-t sk-b" x="100" y="75" font-size="20" text-anchor="middle">1. look</text><text class="sk-t" x="100" y="100.6" font-size="20" text-anchor="middle">encode now</text><path class="sk-f4" d="M232 40L368 40Q380 40 380 52L380 110Q380 122 368 122L232 122Q220 122 220 110L220 52Q220 40 232 40Z"/><path class="sk-l4" d="M232.9 41.9 C258.6 38.1, 288.1 39.1, 367.6 41.3 M231.8 39 C283 38.6, 332.5 40.2, 368.4 38.9 M368 40 C377.8 38.1, 380 42.7, 380.9 50.5 M367.8 40.4 C374.8 41.2, 378.8 44.7, 381.1 53.4 M380.3 50.1 C378.7 66.4, 380.1 80.2, 378 112 M380.3 52.3 C380.2 65.2, 379.4 76.6, 379 109.9 M380 110 C380.7 116, 374.6 124.1, 366.8 121.7 M381.1 108.5 C381.3 118.3, 375.7 122.1, 367.9 124 M366.6 122.4 C315.4 121.3, 261.5 123.1, 234.2 123.7 M368.6 123 C331 122.4, 291.8 121.9, 232 121.9 M232 122 C226.1 121.9, 222 115.9, 221.5 108.1 M230.3 120.4 C224.9 123.3, 219.9 118.9, 218.6 108.8 M218.6 108.5 C219.8 93.8, 220.6 75.3, 220.8 53.8 M220.2 109.5 C219.8 93.4, 219.1 77.7, 219.9 51.2 M220 52 C221.1 41.8, 225.6 39.1, 230.6 39.9 M221.2 52.9 C221.4 42.1, 223.1 38.4, 232 39.5 M232 40 C232 40, 232 40, 232 40 M232 40 C232 40, 232 40, 232 40"/><text class="sk-t sk-b" x="300" y="75" font-size="20" text-anchor="middle">2. imagine</text><text class="sk-t" x="300" y="100.6" font-size="20" text-anchor="middle">many plans</text><path class="sk-f3" d="M432 40L568 40Q580 40 580 52L580 110Q580 122 568 122L432 122Q420 122 420 110L420 52Q420 40 432 40Z"/><path class="sk-l3" d="M431.7 40.7 C460.4 38.6, 485.3 40.8, 568.9 39.5 M432.2 40.4 C485.3 39.5, 539.5 40.4, 568.9 40.9 M568 40 C576.1 42, 580.3 46.1, 581.3 51.7 M567 40.1 C576.2 37.9, 582.1 45.7, 581.6 52.7 M580.6 50.7 C581.2 72.6, 578.8 95.6, 580.8 112 M579 52.5 C580 74, 579.5 96.3, 579.9 108.9 M580 110 C578.3 118.8, 574.2 121.8, 566.9 123.6 M581 110.8 C578.6 119.9, 577.9 121.2, 570.1 123.3 M569.5 123.3 C538.6 122.4, 510.2 123.4, 434.2 119.8 M568 123 C526.5 121.1, 484.1 122, 431.1 122.1 M432 122 C422.3 120, 422 118.6, 420.4 112 M431.4 120.4 C425.4 122.5, 420.8 118.7, 420.1 111.5 M421.9 109.7 C417.6 94.2, 419.6 81.6, 421.2 49.9 M420.9 110.2 C420.5 87.3, 420.8 64.8, 419.5 52.1 M420 52 C421.5 42.4, 422.2 39.8, 432.4 41.8 M421.7 52.2 C421.2 46, 426.5 41.1, 430.4 42.2 M432 40 C432 40, 432 40, 432 40 M432 40 C432 40, 432 40, 432 40"/><text class="sk-t sk-b" x="500" y="75" font-size="20" text-anchor="middle">3. choose</text><text class="sk-t" x="500" y="100.6" font-size="20" text-anchor="middle">low energy</text><path class="sk-l0 sk-thick" d="M184.4 79.6 C190.3 82.2, 197.6 81.1, 211.9 82.1 M186.6 79.6 C191.3 79.3, 197.8 79.6, 213.1 80.6"/><path class="sk-l0" d="M214.6 79.5 C212 81.7, 210.3 83.1, 202.6 86.8 M214.3 80.4 C211.7 82, 209.1 83.5, 202.7 86.8"/><path class="sk-l0" d="M214.1 80.6 C211.1 78.6, 209.3 77.8, 203 72.8 M213.7 80.1 C211.2 78.6, 208.3 76.6, 202.9 73.3"/><path class="sk-l0 sk-thick" d="M385.1 80.6 C391.4 78.8, 398 81.4, 415.9 81.2 M385.5 79.4 C393.5 80.8, 400.6 79.2, 414.5 79.8"/><path class="sk-l0" d="M413.2 79.8 C412.3 80.7, 408.8 83.4, 402.4 86.5 M414 80.3 C410.3 82.1, 407.4 84.1, 403.2 86.5"/><path class="sk-l0" d="M414.3 79.4 C411.5 79.1, 409.4 76.5, 402.9 74 M414.1 80 C410.6 78, 406.6 75.6, 402.6 73"/><path class="sk-f2" d="M232 196L368 196Q380 196 380 208L380 272Q380 284 368 284L232 284Q220 284 220 272L220 208Q220 196 232 196Z"/><path class="sk-l2" d="M231.7 197.6 C260.2 196.2, 287.6 193.7, 369.4 196.3 M232.7 195.2 C278.5 196.2, 325.3 197.2, 367.7 194.9 M368 196 C377.4 194.4, 377.8 199.5, 379.6 207.1 M369.9 194.5 C376.1 195.9, 380.1 198.9, 379.7 208.3 M378.3 206.3 C378.9 224.6, 381.6 242.3, 378.2 273.8 M379.4 207.5 C378.4 223.2, 379.2 238.1, 379.1 272.9 M380 272 C379.1 278.3, 375.4 285.9, 367.8 285.5 M380.1 271.3 C380 278.1, 377.9 281.7, 370.3 285.5 M367.4 282.6 C314.9 286.6, 265.9 285.9, 234.1 285.3 M368.1 284.9 C320.1 285.5, 271.1 284.5, 230.9 285 M232 284 C226.1 286, 221.8 277.9, 220.9 270.4 M230.7 282.9 C223.3 284.1, 222.3 279.3, 219.8 272.2 M219.3 271.2 C218.3 246.7, 219.8 223.3, 219.4 209.4 M219.3 272.2 C219.4 249.3, 220.2 225.1, 220.9 207.6 M220 208 C220 197.9, 224.9 196.4, 231.5 197.9 M220.3 207.6 C220.2 198.8, 224.8 195.4, 234.5 197.4 M232 196 C232 196, 232 196, 232 196 M232 196 C232 196, 232 196, 232 196"/><text class="sk-t sk-b" x="300" y="234" font-size="20" text-anchor="middle">4. do</text><text class="sk-t" x="300" y="259.6" font-size="20" text-anchor="middle">only step one</text><path class="sk-l0 sk-thick" d="M499.5 127.3 C493.7 139.6, 483.2 184, 464.6 201.3 C446 218.6, 400.8 226.3, 387.9 231.3 M500.9 129 C495.1 141.4, 482.9 185, 464 202.2 C445 219.3, 400 227, 387.3 231.9"/><path class="sk-l0" d="M388.6 231.7 C390.1 229.9, 392.1 228.3, 398.1 224.4 M387.7 231.9 C392.2 228.7, 396 225.5, 398.4 224.2"/><path class="sk-l0" d="M388.1 231.3 C391.1 232.3, 393.3 233.8, 400.2 237.1 M387.9 231.6 C390.6 232.9, 392.7 234.4, 400.3 237.4"/><path class="sk-l0 sk-thick" d="M213.1 239.6 C200.4 233.9, 155.5 224.8, 136.8 206.4 C118 188, 106.8 142.3, 100.6 129.4 M214.4 238.6 C201.7 233, 155.3 225.6, 136.3 207.5 C117.3 189.4, 106.4 143.2, 100.3 130.2"/><path class="sk-l0" d="M99.2 130.1 C102.3 132.1, 103.6 133.7, 108.4 139.8 M100.1 129.8 C101.8 132.1, 104.2 134.5, 108.6 139.6"/><path class="sk-l0" d="M100.3 129.7 C98.8 132.3, 98.9 134.8, 95.7 141.7 M100.3 130.3 C99.1 133.7, 97.9 136.7, 95.6 142"/><text class="sk-t sk-c2 sk-b" x="300" y="330" font-size="20" text-anchor="middle">the rest of the plan is thrown away</text></svg><figcaption>In short: the plan is long, but the promise is short. Every look at the world starts again from the truth.</figcaption></figure>

It sounds wasteful to throw away most of a plan. But errors can add up. Say a model exaggerates, and each step multiplies its error by 1.1. After five steps the factor is $$1.1^5 = 1.61$$.

A fresh look starts again from the real state, as far as the camera shows it. It does not undo a bad step, and it does not repair the model. But the model is trusted only for a short time.

Here is the whole machine at work in our two rooms.

<figure class="scene3d"><div class="scene3d-box" data-scene="jp_g6_plan"></div><figcaption>Our planner, calculated live. 40 imagined plans in each round, and the six best of them in green. Three rounds of drawing and choosing, then the agent does one step. Compare the three buttons.</figcaption></figure>

## MPPI: everybody votes, good plans vote louder

CEM cuts hard: plan 3 counts fully, plan 4 not at all. **MPPI** (model predictive path integral control, 2015) gives every plan a weight instead:

$$
w_k = \frac{e^{-E_k/\lambda}}{\sum_j e^{-E_j/\lambda}}, \qquad \mu_h = \sum_k w_k\, a_h^{(k)}
$$

$$E_k$$ is the energy of plan $$k$$. The number $$\lambda$$ is a **temperature**. (In this section $$\lambda$$ is otherwise the weight of the anti-collapse term. Here we follow the papers on control.) You know this formula: it is a softmax over minus the energies.

With $$\lambda = 1$$ we need $$e^0 = 1$$ for D, $$e^{-1} = 0.368$$ for A and for B, $$e^{-4} = 0.018$$ for E, $$e^{-5} = 0.007$$ for C and almost nothing for F. The sum is 1.761. So D gets $$1/1.761 = 0.568$$, A and B get 0.209 each, E 0.010, C 0.004. The weighted plan ends at $$(2.78, 0.77)$$, with an energy of 0.098. That is better than the 0.22 of CEM, because D has the loudest voice.

<figure class="fig"><svg viewBox="0 0 680 300" role="img" aria-label="Weights of the six plans A to F in MPPI for three temperatures. With lambda 0.25 plan D has 0.96 of the weight, with lambda 1 it has 0.57, with lambda 100 all plans have about one sixth."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-tick" x="16.0" y="22.0" text-anchor="start">weight of the plan</text><line class="grid" x1="52" y1="230.0" x2="664" y2="230.0"/><text class="t-tick" x="44.0" y="234.0" text-anchor="end">0</text><line class="grid" x1="52" y1="183.5" x2="664" y2="183.5"/><text class="t-tick" x="44.0" y="187.5" text-anchor="end">0.25</text><line class="grid" x1="52" y1="137.0" x2="664" y2="137.0"/><text class="t-tick" x="44.0" y="141.0" text-anchor="end">0.5</text><line class="grid" x1="52" y1="90.5" x2="664" y2="90.5"/><text class="t-tick" x="44.0" y="94.5" text-anchor="end">0.75</text><line class="grid" x1="52" y1="44.0" x2="664" y2="44.0"/><text class="t-tick" x="44.0" y="48.0" text-anchor="end">1</text><g class="mark"><title>plan A, lambda 0.25: 0.018</title><path class="s3" d="M66,230.0V230.0Q66,226.71367386868008 69.28632613131991,226.71367386868008H84.71367386868009Q88,226.71367386868008 88,230.0V230.0Z"/></g><g class="mark"><title>plan A, lambda 1: 0.209</title><path class="s2" d="M91,230.00000000000003V195.14249422060084Q91,191.14249422060084 95,191.14249422060084H109Q113,191.14249422060084 113,195.14249422060084V230.00000000000003Z"/></g><g class="mark"><title>plan A, lambda 100: 0.171</title><path class="s1" d="M116,230.0V202.28320836515178Q116,198.28320836515178 120,198.28320836515178H134Q138,198.28320836515178 138,202.28320836515178V230.0Z"/></g><text class="t-note" x="102.0" y="250.0" text-anchor="middle">plan A</text><text class="t-tick" x="102.0" y="267.0" text-anchor="middle">energy 1</text><g class="mark"><title>plan B, lambda 0.25: 0.018</title><path class="s3" d="M166,230.0V230.0Q166,226.71367386868008 169.28632613131992,226.71367386868008H184.71367386868008Q188,226.71367386868008 188,230.0V230.0Z"/></g><g class="mark"><title>plan B, lambda 1: 0.209</title><path class="s2" d="M191,230.00000000000003V195.14249422060084Q191,191.14249422060084 195,191.14249422060084H209Q213,191.14249422060084 213,195.14249422060084V230.00000000000003Z"/></g><g class="mark"><title>plan B, lambda 100: 0.171</title><path class="s1" d="M216,230.0V202.28320836515178Q216,198.28320836515178 220,198.28320836515178H234Q238,198.28320836515178 238,202.28320836515178V230.0Z"/></g><text class="t-note" x="202.0" y="250.0" text-anchor="middle">plan B</text><text class="t-tick" x="202.0" y="267.0" text-anchor="middle">energy 1</text><g class="mark"><title>plan C, lambda 0.25: 0.000</title><path class="s3" d="M266,231.4999996301727V231.4999996301727Q266,229.9999996301727 267.5,229.9999996301727H286.5Q288,229.9999996301727 288,231.4999996301727V231.4999996301727Z"/></g><g class="mark"><title>plan C, lambda 1: 0.004</title><path class="s2" d="M291,230.78829995602763V230.78829995602763Q291,229.28829995602763 292.5,229.28829995602763H311.5Q313,229.28829995602763 313,230.78829995602763V230.78829995602763Z"/></g><g class="mark"><title>plan C, lambda 100: 0.164</title><path class="s1" d="M316,230.0V203.5268415534431Q316,199.5268415534431 320,199.5268415534431H334Q338,199.5268415534431 338,203.5268415534431V230.0Z"/></g><text class="t-note" x="302.0" y="250.0" text-anchor="middle">plan C</text><text class="t-tick" x="302.0" y="267.0" text-anchor="middle">energy 5</text><g class="mark"><title>plan D, lambda 0.25: 0.965</title><path class="s3" d="M366,230.0V54.572672824352765Q366,50.572672824352765 370,50.572672824352765H384Q388,50.572672824352765 388,54.572672824352765V230.0Z"/></g><text class="t-val" x="377.0" y="44.6" text-anchor="middle">0.96</text><g class="mark"><title>plan D, lambda 1: 0.568</title><path class="s2" d="M391,230.0V128.37434814061686Q391,124.37434814061687 395,124.37434814061687H409Q413,124.37434814061687 413,128.37434814061686V230.0Z"/></g><text class="t-val" x="402.0" y="118.4" text-anchor="middle">0.57</text><g class="mark"><title>plan D, lambda 100: 0.172</title><path class="s1" d="M416,230.0V201.96444930984782Q416,197.96444930984782 420,197.96444930984782H434Q438,197.96444930984782 438,201.96444930984782V230.0Z"/></g><text class="t-val" x="427.0" y="192.0" text-anchor="middle">0.17</text><text class="t-note" x="402.0" y="250.0" text-anchor="middle">plan D</text><text class="t-tick" x="402.0" y="267.0" text-anchor="middle">energy 0</text><g class="mark"><title>plan E, lambda 0.25: 0.000</title><path class="s3" d="M466,231.49997980811438V231.49997980811438Q466,229.99997980811438 467.5,229.99997980811438H486.5Q488,229.99997980811438 488,231.49997980811438V231.49997980811438Z"/></g><g class="mark"><title>plan E, lambda 1: 0.010</title><path class="s2" d="M491,230.0V230.0Q491,228.06539870315638 492.9346012968436,228.06539870315638H511.0653987031564Q513,228.06539870315638 513,230.0V230.0Z"/></g><g class="mark"><title>plan E, lambda 100: 0.165</title><path class="s1" d="M516,230.0V203.22058121947285Q516,199.22058121947285 520,199.22058121947285H534Q538,199.22058121947285 538,203.22058121947285V230.0Z"/></g><text class="t-note" x="502.0" y="250.0" text-anchor="middle">plan E</text><text class="t-tick" x="502.0" y="267.0" text-anchor="middle">energy 4</text><g class="mark"><title>plan F, lambda 0.25: 0.000</title><path class="s3" d="M566,231.49999999999997V231.49999999999997Q566,229.99999999999997 567.5,229.99999999999997H586.5Q588,229.99999999999997 588,231.49999999999997V231.49999999999997Z"/></g><g class="mark"><title>plan F, lambda 1: 0.000</title><path class="s2" d="M591,231.4869647589975V231.4869647589975Q591,229.9869647589975 592.5,229.9869647589975H611.5Q613,229.9869647589975 613,231.4869647589975V231.4869647589975Z"/></g><g class="mark"><title>plan F, lambda 100: 0.157</title><path class="s1" d="M616,230.0V204.7217111869327Q616,200.7217111869327 620,200.7217111869327H634Q638,200.7217111869327 638,204.7217111869327V230.0Z"/></g><text class="t-note" x="602.0" y="250.0" text-anchor="middle">plan F</text><text class="t-tick" x="602.0" y="267.0" text-anchor="middle">energy 9</text><line class="axis" x1="52" y1="230" x2="664" y2="230"/><rect class="s3" x="300" y="12" width="11" height="11" rx="2"/><text class="t-note" x="316.0" y="22.0" text-anchor="start">λ = 0.25</text><rect class="s2" x="425" y="12" width="11" height="11" rx="2"/><text class="t-note" x="441.0" y="22.0" text-anchor="start">λ = 1</text><rect class="s1" x="550" y="12" width="11" height="11" rx="2"/><text class="t-note" x="566.0" y="22.0" text-anchor="start">λ = 100</text></svg><figcaption>The weights of the six plans for three temperatures, from our script. Cold (0.25): plan D decides nearly alone. Hot (100): everybody has about one sixth, and the energy no longer matters.</figcaption></figure>

A low temperature trusts the best plan, and a high one averages everything. With $$\lambda = 100$$ the mixed plan has an energy of 1.06, worse than plan A. With $$\lambda = 0.25$$ it has 0.0006. Cold looks best here, but only because D is perfect and the model is exact. If one plan looks good by an error of the model, a cold MPPI believes it.

> [!PAPER] Williams et al. (2015), MPPI · §III · page 6
> [![A sentence on the meaning of the MPPI update](/img/jepa/papers/g6-mppi-update.png)](/img/jepa/papers/g6-mppi-update.png)
>
> **What it says:** the update is "simply a reward-weighted average" of random changes to the control.
>
> **What it means:** the paper needs four pages of stochastic calculus to get there, and then sums it up in one sentence. The authors use it for a simulated car and a simulated quadrotor, with a model from physics. Ten years later the same idea plans through learned embeddings, for example in PLDM and TD-MPC2. Details differ: the paper also counts the cost of the control itself, and TD-MPC2 lets only the best 64 of its 512 plans vote.

## Gradients: fast, until something blocks the view

If the model is a neural network, we can also ask for the slope. How does the energy change if I change this action a little? Then we walk downhill:

$$
a_h \leftarrow a_h - \eta\, \frac{\partial E}{\partial a_h}
$$

$$\eta$$ is the step size. In our grid world the energy is $$\lVert a_0 + a_1 + a_2 - s_g \rVert^2$$, so the slope is $$2(\hat s_3 - s_g)$$ for each of the three actions. It points away from the goal, and the minus sign turns us round.

Start with the lazy plan "stand still three times". It ends at $$(0,0)$$, with the energy $$9 + 1 = 10$$. With $$\eta = 0.1$$ every action moves by $$0.1 \cdot 2 \cdot (3,1) = (0.6, 0.2)$$. Together they end at $$(1.8, 0.6)$$, so the energy is $$1.2^2 + 0.4^2 = 1.6$$. The next rounds give 0.256 and 0.041: each leaves 16% of the energy.

For a network, one backward pass gives all slopes at once. That can be far cheaper than hundreds of random plans.

But the slope knows only the next centimetre. Put a wall in between. Before the wall, the slope says "go right". At the wall, pushing harder changes nothing, so that slope is zero, and the plan stays. Such a place, lower than everything near it but not the goal, is called a **local minimum**. The energy of a network can have many.

In the [DINO-WM](jepa-dino-wm-and-pldm.md) paper, gradient planning without new looks reached 0.22 in a maze and 0.28 on a pushing task. CEM reached 0.80 and 0.86 there. A [larger study of 2025](https://arxiv.org/abs/2512.24497) found gradients best on two smooth arm tasks, and poor on navigation.

But the embedding has a say too. [Temporal straightening](https://arxiv.org/abs/2603.12231) (preprint, March 2026) trains an encoder so that films become straighter lines in its space. Its authors report that planning with gradients and fresh looks then rises from 7% to 100% in a world with a wall.

## The wall that no planner could pass

Back to the two rooms. Each room is 5 wide and 10 high. The start is $$(2,2)$$. The goal is $$(4,6)$$ in the same room, or $$(8,2)$$ in the other. The door is far up, between 7 and 8.5.

A step has a length of at most 1. The horizon is 5, and the energy is the squared distance, added up over the five steps.

Each planner got 60 tries (three seeds with 20 tries each). A try counts if the agent comes closer than 0.5 to the goal within 30 steps.

```python
def cem(rng, s, g, H, cost, every=True, N=200, K=20, rounds=5):
    m, d = np.zeros((H, 2)), np.ones((H, 2))              # mean and spread of every action
    for _ in range(rounds):
        p = m + d * rng.standard_normal((N, H, 2))        # 200 plans
        top = np.argsort(roll(s, p, g, cost, every))[:K]  # imagine, sort, keep 20
        m, d = p[top].mean(0), p[top].std(0)
    return m
```

| Goal | Energy | CEM | MPPI | Gradient |
|---|---|---|---|---|
| same room | straight line | 100% | 100% | 100% |
| other room | straight line | **0%** | **0%** | **0%** |
| other room | way on foot | 100% | 100% | 100% |

All three planners fail in the same way: they end near $$(5, 2)$$, flat against the wall. Compare two plans from $$(4.95, 2)$$, where the goal is 3.05 away. Standing still for five steps costs $$5 \cdot 3.05^2 = 46.5$$. Five steps up, towards the door, cost $$46.5 + 1 + 4 + 9 + 16 + 25 = 101.5$$. So the search is not wrong. It prefers the cheaper plan, and the cheaper plan stays at the wall.

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="Two rooms with a wall between them and a door at the top. The agent stands at the wall, near the goal in a straight line, and cannot go on. The way through the door is longer and would reach the goal."><path class="sk-f0" d="M42 30L558 30Q570 30 570 42L570 288Q570 300 558 300L42 300Q30 300 30 288L30 42Q30 30 42 30Z"/><path class="sk-l0" d="M41.1 29.4 C146 31.6, 248.5 31.5, 557.3 29.4 M41.8 29.9 C221.9 32.5, 402.9 32.5, 558 29.7 M558 30 C565.1 28.6, 569.7 33.7, 570.5 43.7 M558.7 30.6 C568.4 29.5, 570.5 33.7, 570.7 44.2 M570 43.6 C571.4 119.4, 571.9 193.9, 569.7 289.7 M569.4 42.1 C567.5 108.4, 568.5 173.5, 570.3 288.7 M570 288 C568.6 295.7, 565.1 299.9, 556.7 302.2 M571.3 288.6 C568.9 294.7, 563.5 301, 555.7 297.7 M558.1 299.8 C370 302, 180.6 301.3, 42.9 300.5 M557.6 300.4 C433.2 299.2, 307.9 299.3, 42.4 299.9 M42 300 C35.6 301.8, 32 295.5, 28.3 286.6 M43.5 298.3 C34.5 302.1, 29 297.1, 32.3 289.2 M29.6 289.4 C31.6 204.9, 31.3 126.2, 30.4 43.1 M29.6 287.1 C28 196.4, 28.4 106.2, 30.3 42.5 M30 42 C30.7 35.7, 34.5 28.4, 43.3 28 M30.8 43.6 C31.5 33.3, 34.8 30.8, 43.6 31.7 M42 30 C42 30, 42 30, 42 30 M42 30 C42 30, 42 30, 42 30"/><path class="sk-l0 sk-thick" d="M300.9 31.9 C299.5 35.6, 301.8 43, 299.6 63.3 M299.8 29 C300.2 41.3, 299.3 54.8, 300.4 60.9"/><path class="sk-l0 sk-thick" d="M299.7 124.7 C302.5 157.5, 300.1 194.9, 300.9 299.5 M300.2 124.4 C299.8 192.3, 300.7 262.3, 300.9 300.9"/><circle class="sk-fbad" cx="284" cy="226" r="14"/><path class="sk-lbad" d="M282.9 211.9 C285.5 211.5, 288.2 213.2, 290.4 215 C292.5 216.9, 295 219.9, 295.8 222.9 C296.6 225.8, 296.4 230, 295.3 232.6 C294.2 235.1, 291.9 237.2, 289.3 238.4 C286.8 239.7, 282.6 240.7, 279.8 239.9 C277 239.1, 274 236, 272.6 233.6 C271.2 231.2, 271 228.8, 271.4 225.7 C271.8 222.6, 272.8 217.4, 275 215.1 C277.1 212.7, 282.6 212.5, 284.2 211.8 C285.8 211, 284.9 210.5, 284.7 210.8 M283.9 210 C286.4 209.5, 290.2 210.7, 292.2 213 C294.2 215.3, 295.5 220.6, 296 223.8 C296.5 226.9, 296.5 229, 295.1 231.7 C293.6 234.5, 289.7 239.2, 287.3 240.4 C284.9 241.6, 282.9 240.2, 280.7 239.1 C278.5 238.1, 275.8 236.5, 274.2 234 C272.5 231.5, 270.6 227.1, 270.8 224.1 C271 221.1, 273.3 218.1, 275.3 216.1 C277.2 214, 280.9 212.3, 282.5 211.8 C284.2 211.2, 284.9 212.5, 285.3 212.7"/><circle class="sk-f3" cx="470" cy="226" r="17"/><path class="sk-l3" d="M465 210 C467.8 208.4, 471.6 208.2, 474.6 209.2 C477.5 210.2, 480.9 212.6, 482.9 216 C484.9 219.4, 486.9 225.4, 486.7 229.4 C486.5 233.5, 484.3 237.6, 481.8 240.2 C479.2 242.7, 475.1 244.9, 471.6 244.8 C468.1 244.8, 463.7 242, 460.9 239.6 C458 237.3, 455.3 234.3, 454.6 230.7 C453.9 227.2, 454.4 221.9, 456.8 218.2 C459.2 214.5, 466.2 210.1, 468.9 208.7 C471.6 207.3, 473 209.3, 472.9 209.7 M466 207.7 C469.2 206.4, 473.2 207, 476.6 209.1 C479.9 211.2, 484.7 216.6, 486.1 220.5 C487.5 224.3, 486.2 228.8, 485.1 232.3 C483.9 235.7, 481.8 238.9, 479.1 241 C476.4 243.2, 472 245.7, 468.7 245 C465.4 244.4, 461.6 240.6, 459.3 237.4 C457.1 234.2, 455.4 229.3, 455.3 225.8 C455.3 222.2, 457.1 218.9, 459 216 C461 213.2, 465.6 209.8, 466.8 208.7 C468.1 207.6, 466.7 209.4, 466.6 209.4"/><circle class="sk-f1" cx="110" cy="226" r="13"/><path class="sk-l1" d="M114.7 215.5 C117.3 216.3, 120.3 217.7, 121.4 220 C122.5 222.3, 122.1 226.9, 121.4 229.4 C120.7 231.9, 119.3 233.7, 117.3 235.2 C115.3 236.7, 111.7 238.6, 109.2 238.6 C106.7 238.5, 104.1 236.7, 102.2 234.8 C100.3 232.9, 98.1 230, 97.7 227.2 C97.3 224.4, 98.5 220.2, 99.9 218 C101.3 215.8, 103.3 214.1, 106.2 213.8 C109 213.5, 115 215.6, 116.9 216.2 C118.8 216.8, 117.7 217.4, 117.5 217.3 M106.9 214.3 C109.4 213.4, 112.8 212.3, 115 213.4 C117.2 214.5, 119.2 218.6, 120.4 220.8 C121.6 223.1, 122.9 224.7, 122.4 226.9 C122 229.1, 119.6 232.1, 117.8 234.1 C116 236, 114 238.5, 111.6 238.5 C109.2 238.6, 106 236.3, 103.7 234.4 C101.3 232.5, 98.2 229.1, 97.5 226.9 C96.7 224.8, 97.5 223.5, 99 221.5 C100.6 219.4, 105.3 215.6, 106.6 214.5 C107.9 213.4, 106.7 214.6, 106.7 214.9"/><path class="sk-lbad sk-thick" d="M127.1 226.6 C155 223.9, 183.2 226.5, 265.9 227.2 M127.5 225.4 C165.4 227.3, 202.5 225.8, 264.5 225.8"/><path class="sk-lbad" d="M263.2 225.8 C262.3 226.7, 258.8 229.4, 252.4 232.5 M264 226.3 C260.3 228.1, 257.4 230.1, 253.2 232.5"/><path class="sk-lbad" d="M264.3 225.4 C261.5 225.1, 259.4 222.5, 252.9 220 M264.1 226 C260.6 224, 256.6 221.6, 252.6 219"/><path class="sk-lbad sk-dash" d="M315.7 227.6 C343.4 226.2, 370 223.7, 449.4 226.3 M316.7 225.2 C361.1 226.2, 406.6 227.2, 447.7 224.9"/><path class="sk-l3 sk-thick" d="M116.6 210.4 C151.6 187.7, 186.3 163.3, 290.5 92.7 M118.9 210.5 C180.5 169.1, 243.6 127.3, 292.1 94.8"/><path class="sk-l3" d="M292.6 93.7 C291 96, 289.8 98.3, 286.3 106.2 M291.7 93.9 C290.3 98.4, 288 102.8, 286.7 106"/><path class="sk-l3" d="M292.1 93.3 C290.2 93.4, 287.3 93.9, 279.4 94.4 M291.9 93.6 C289.5 93.9, 286.5 94.5, 279.4 94.7"/><path class="sk-l3 sk-thick" d="M307.1 95.4 C337.8 120, 366.5 140.8, 453.9 210 M308 94.3 C342 119.8, 376.7 146.3, 455.3 208.1"/><path class="sk-l3" d="M455.2 208.1 C453.9 207.9, 450.9 207.3, 442.8 206.6 M456.1 207.8 C452.5 207.2, 449.5 206.8, 443 206.4"/><path class="sk-l3" d="M456.3 207.7 C454.6 205.4, 454.7 203.1, 451.5 195.4 M456.3 208.3 C455 205.1, 453.8 201.6, 451.4 195.7"/><text class="sk-t sk-c1 sk-b" x="110" y="266" font-size="20" text-anchor="middle">start</text><text class="sk-t sk-c3 sk-b" x="470" y="268" font-size="20" text-anchor="middle">goal</text><text class="sk-t sk-cbad sk-b" x="232" y="266" font-size="20" text-anchor="middle">stuck</text><text class="sk-t sk-b" x="352" y="80" font-size="20" text-anchor="middle">door</text><text class="sk-t sk-cbad sk-b" x="300" y="334" font-size="20" text-anchor="middle">red: near in a straight line, far on foot</text><text class="sk-t sk-c3 sk-b" x="300" y="364" font-size="20" text-anchor="middle">green: first away from the goal, then there</text></svg><figcaption>In short: the energy asks "how near does it look?" The agent needs to know "how long do I still walk?"</figcaption></figure>

A bigger search did not help here. With 2,000 plans and ten rounds it was again 0 of 15 tries.

What about a longer look? A plan by hand needs 12 steps through the door. So we gave CEM 15 steps and the energy of the last place only, where this plan has an energy of almost 0. Still 0 of 60 tries, and 0 of 15 with 2,000 plans.

We counted why. Of 1.8 million imagined plans, 3,572 went through the door, about one in 500. **None** of them ended at the goal.

A plan that has just passed the door stands at about $$(5.5, 7.5)$$, and its energy is $$2.5^2 + 5.5^2 = 36.5$$. A plan that waits at the wall has 9. So the search saw the door and threw it away: only 14 of those plans became elites.

Then the one changed line. We measure the **way on foot**. As long as the wall is between the agent and the goal, the distance goes through the middle of the door, $$d = (5, 7.75)$$:

$$
D(s, s_g) = \big(\lVert s - d \rVert + \lVert d - s_g \rVert\big)^2
$$

Everything else stays, also the short horizon. Now standing still at the wall costs 748.6, and five steps up cost 436.5. The agent goes.

CEM and MPPI need 12 steps on average, as many as our plan by hand, and the gradient needs 15.6. We helped, of course: we told the energy where the door is.

Can an embedding learn such a distance from films? [A study](https://arxiv.org/abs/2601.00844) (January 2026) trains it to match the cost of reaching the goal. Its authors report 0.63 instead of 0.54 in small mazes. That helps, but it is far from solved. More on [its own page](jepa-good-prediction-bad-plan.md).

Another way out is to plan on two levels: [first the door, then the steps](jepa-hierarchy.md).

One more line from our runs. We let CEM look only at the energy of the **last** step, with the goal in the same room. It reached the goal in 82% of the tries, against 100% with the sum over all steps. "Be there in five steps" is a true promise, also if you renew it for ever. The authors of the EB-JEPA library report the same direction for a learned model and MPPI: 89% against 97%.

## What one decision costs

Planning is paid in **imagined steps**: plans × rounds × steps ahead.

| Planner | Plans | Rounds | Steps ahead | Imagined steps for one decision |
|---|---|---|---|---|
| PlaNet (2018) | 1,000 | 10 | 12 | 120,000 |
| V-JEPA 2-AC (2025) | 800 | 10 | 1 | 8,000 |
| Cosmos, in the V-JEPA 2 paper | 80 | 10 | 1 | 800 |
| our two rooms | 200 | 5 | 5 | 5,000 |

The last column is our multiplication. Our gradient planner was no bargain: it measured its slopes by trial, which cost 10,000 imagined steps. A network would use backward passes.

The authors of V-JEPA 2 report 16 seconds for one decision, and 4 minutes with Cosmos, on the same card. That is 15 times longer, with a tenth of the plans. Per imagined step the factor is 150.

To guess an embedding was much cheaper here than to make a video. This is the strongest practical argument for planning with a JEPA.

Two details decide more than they seem to:

- **The number of steps ahead.** The price grows with $$H$$, and so do the errors. V-JEPA 2-AC looked one step ahead on the real robot.
- **How the noise is drawn.** Some models take five small actions as one block. If you draw the five independently, they partly cancel: their average has a spread of $$1/\sqrt5 = 0.45$$, not 1. The cloud then stays near the agent. A [preprint of November 2026](https://arxiv.org/abs/2611.41001) found this in published planners. Drawing one action per block and repeating it was better in all nine main comparisons.

## Summary

- Planning means: weights fixed, actions free, find the plan with the lowest energy.
- CEM draws plans, keeps the best few, and fits mean and spread to them. In our example one round gives the energy 0.22.
- MPPI weights all plans by $$e^{-E/\lambda}$$. With $$\lambda = 1$$ the same six plans give 0.098.
- Gradients follow the slope of the energy. They can be cheap, but they stop in local minima.
- MPC does one step and plans again, so the model is trusted only for a short time.
- With a perfect model and a straight-line energy, all three planners reached a goal in the next room in 0% of the tries. With the way on foot it was 100%.
- The price is plans × rounds × steps. Cheap imagined steps are what makes a JEPA planner usable.

We had the true world as our model. Now we have to learn one from films, and the first question is [whether to train the eye as well](jepa-dino-wm-and-pldm.md).

## References

- Hafner et al. (2018), [Learning Latent Dynamics for Planning from Pixels](https://arxiv.org/abs/1811.04551) (PlaNet, CEM in a learned state space).
- Williams, Aldrich and Theodorou (2015), [Model Predictive Path Integral Control](https://arxiv.org/abs/1509.01149).
- Assran et al. (2025), [V-JEPA 2](https://arxiv.org/abs/2506.09985), section 3 and table 3.
- Zhou et al. (2024), [DINO-WM](https://arxiv.org/abs/2411.04983), table 8.
- Terver et al. (2025), [What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?](https://arxiv.org/abs/2512.24497)
- Terver et al. (2026), [EB-JEPA](https://arxiv.org/abs/2602.03604), table 4.
- [Preprint 2611.41001](https://arxiv.org/abs/2611.41001) (November 2026), on how the noise of sampling planners is drawn.
- Wang et al. (2026), [Temporal Straightening for Latent Planning](https://arxiv.org/abs/2603.12231), table 1.
- Destrade et al. (2026), [Value-guided Action Planning with JEPA World Models](https://arxiv.org/abs/2601.00844), table 2.
- Our script: `code/jepa/g6_planning.py`.
