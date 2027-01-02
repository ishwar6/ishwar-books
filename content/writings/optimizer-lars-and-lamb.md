---
title: "LARS and LAMB: One Step Size for Each Layer"
description: "With a very large batch there are few steps, so each one must be long. LARS and LAMB give every layer a step in proportion to its own size. The idea, the maths, a run with digits, and what later tests found."
date: 2027-01-02
tags: [optimizers, deep-learning, large-batch, training]
series: "Optimizers from the Ground Up"
series_part: 10
motif: waves
accent: "#7c9cff"
---

AdamW gives every weight its own step. So why would anyone need another optimizer? The trouble starts when you train on hundreds of GPUs at the same time.

To use many GPUs, you give each one a part of the batch. More GPUs means a larger batch. But the data stays the same, so a larger batch means **fewer steps**. To go equally far in fewer steps, each step must be longer. And long steps make training break.

A group at Facebook found the limit in 2017. They [trained ResNet-50](https://arxiv.org/abs/1706.02677) with a batch of 8,192 pictures and lost no accuracy. With larger batches the accuracy fell.

> [!TIP] The whole idea in one minute
> One learning rate for the whole model is a compromise. For one layer the step is tiny, for another it is larger than the layer itself. **LARS** measures each layer and its gradient, and makes every step a fixed share of the layer's length, such as 1%. **LAMB** does the same with the step of Adam.

## The failure: one rate, two layers

The size of a layer is its length as one long list of numbers. Square every weight, add the squares, and take the root:

$$
\lVert w \rVert = \sqrt{w_1^2 + w_2^2 + \dots + w_n^2}
$$

Now take two small layers and a learning rate $$\eta = 0.1$$.

| | Weights | Length | Gradient | Its length | Step $$\eta \lVert g \rVert$$ | Share of the layer |
|---|---|---|---|---|---|---|
| Layer A | (3, 4) | 5 | (0.3, 0.4) | 0.5 | 0.05 | 1% |
| Layer B | (0.06, 0.08) | 0.1 | (6, 8) | 10 | 1 | 1,000% |

Layer A barely moves. Layer B is thrown ten times its own length away, and everything that it had learned is gone. A smaller rate saves B and freezes A. No single rate is right for both.

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="Two layers with the same learning rate of 0.1. Layer A has length 5 and a gradient of length 0.5, so it moves 0.05, which is 1 percent of its length. Layer B has length 0.1 and a gradient of length 10, so it moves 1, which is ten times its length."><text class="sk-t sk-b" x="20" y="34" font-size="22" text-anchor="start">one learning rate, 0.1, for both layers</text><text class="sk-t sk-c1 sk-b" x="20" y="88" font-size="20" text-anchor="start">layer A</text><path class="sk-f1" d="M114 66L406 66Q410 66 410 70L410 96Q410 100 406 100L114 100Q110 100 110 96L110 70Q110 66 114 66Z"/><path class="sk-l1" d="M112.4 65 C173.9 67.8, 230.9 67.6, 404.7 65 M113.6 65.9 C215.3 68.6, 318.6 68.6, 405.9 65.4 M406 66 C407.8 64.6, 409.7 67, 410.5 71.7 M406.7 66.6 C411.1 65.5, 410.5 67, 410.7 72.2 M410 71.9 C410.6 79.9, 411.2 86.2, 409.6 98 M409.3 70.1 C409.1 77.5, 410.4 83.2, 410.4 96.9 M410 96 C408.6 98.3, 407.7 99.9, 404.7 102.2 M411.3 96.6 C408.9 97.3, 406.2 101, 403.7 97.7 M406.1 99.6 C300.2 102.3, 191.6 101, 115.6 100.9 M405.2 100.8 C335.6 99.1, 264.3 99.4, 114.7 99.9 M114 100 C112.9 101.8, 112 98.2, 108.3 94.6 M115.5 98.3 C111.8 102.1, 109 99.8, 112.3 97.2 M109.6 97.7 C112.1 85.6, 111.7 80.7, 110.4 71.3 M109.5 94.9 C109.4 85.6, 109.9 77, 110.3 70.6 M110 70 C110.7 69, 111.9 64.4, 115.3 64 M110.8 71.6 C111.5 66.6, 112.1 66.8, 115.6 67.7 M114 66 C114 66, 114 66, 114 66 M114 66 C114 66, 114 66, 114 66"/><text class="sk-t" x="260" y="89.8" font-size="20" text-anchor="middle">length 5</text><path class="sk-l2 sk-thick" d="M110.2 124.4 C110.7 123.8, 111.9 124, 113.9 124.3 M110 123.8 C111.6 123.9, 112.9 124.2, 114.1 123.8"/><text class="sk-t sk-c2" x="128" y="131" font-size="20" text-anchor="start">step 0.05</text><text class="sk-t sk-c3 sk-b" x="430" y="90" font-size="20" text-anchor="start">1% of it</text><text class="sk-t" x="430" y="118" font-size="20" text-anchor="start">too timid</text><path class="sk-l0 sk-dash" d="M19.9 156.3 C132.5 155.8, 243.6 156.7, 580.4 155.8 M20.1 156.2 C239.6 156, 459.6 156.4, 580.3 156.3"/><text class="sk-t sk-c1 sk-b" x="20" y="212" font-size="20" text-anchor="start">layer B</text><path class="sk-f1" d="M113 190L121 190Q124 190 124 193L124 221Q124 224 121 224L113 224Q110 224 110 221L110 193Q110 190 113 190Z"/><path class="sk-l1" d="M112.4 189.8 C114.1 190.8, 116.4 190.4, 120.1 190.8 M113.2 189.8 C114.4 189.7, 116.4 189.8, 120.6 190.2 M121 190 C121.4 191.5, 124.6 192.1, 125.7 193.8 M119.1 189.9 C124.7 189.6, 124.4 188.7, 126 192.9 M124.9 192.2 C122 199.3, 124.8 210.9, 123.1 223 M124 193.6 C123.2 202.3, 125.1 211.9, 124.7 221.2 M124 221 C124.3 222.2, 125.1 226, 120 223 M124.9 219.7 C124.9 221.5, 122 222.2, 120.2 224.7 M121 224.9 C118.6 223.2, 117.5 223.3, 113.9 223.3 M120.7 224.4 C118.7 224, 115.6 224, 113.1 224.1 M113 224 C109.8 224.4, 111.9 222, 109.2 222.5 M113.6 222.5 C112.8 223.7, 111.8 223.5, 111.5 220.2 M110.9 221.8 C111.1 216.5, 109.9 207.5, 111.6 191.4 M109.4 221.8 C111.1 212.9, 110.2 204.1, 109 194 M110 193 C112 190, 110.2 190.5, 115.2 189.3 M112.1 192.5 C111.1 191.8, 111.8 188.7, 114.9 189.9 M113 190 C113 190, 113 190, 113 190 M113 190 C113 190, 113 190, 113 190"/><text class="sk-t" x="138" y="213" font-size="20" text-anchor="start">length 0.1</text><path class="sk-l2 sk-thick" d="M111.6 248.5 C146.5 250.3, 184 250.5, 289.2 250.3 M111 251 C153.2 249.3, 195.6 249, 289.6 250.3"/><path class="sk-l2" d="M290.1 250.6 C287 251.3, 285.2 253.1, 279 256.2 M289.7 250.1 C287.3 252, 284.3 253.4, 278.9 256.7"/><path class="sk-l2" d="M289.7 250.2 C287.7 248.4, 285.9 248, 279.5 243.7 M289.8 249.8 C286.8 248.3, 283.5 245.9, 279 243.2"/><text class="sk-t sk-c2" x="128" y="284" font-size="20" text-anchor="start">step 1</text><text class="sk-t sk-cbad sk-b" x="330" y="232" font-size="20" text-anchor="start">ten times its length</text><text class="sk-t" x="330" y="262" font-size="20" text-anchor="start">the layer is gone</text><text class="sk-t" x="20" y="318" font-size="19.5" text-anchor="start">(B is drawn larger than it is)</text><text class="sk-t sk-b" x="300" y="360" font-size="21" text-anchor="middle">LARS: step 1% of each layer’s own length</text></svg><figcaption>The same learning rate is careful with one layer and destroys the other.</figcaption></figure>

Real networks look like this. The LARS paper measured $$\lVert w \rVert / \lVert g \rVert$$ in an AlexNet after one step. It was 5.76 in the first layer and 1,345 in the last one.

![A highlighted paragraph of the LARS paper on the ratio between the size of the weights and of the gradient](/img/writings/optimizers/o3-lars-ratio.png)

*From [Large Batch Training of Convolutional Networks](https://arxiv.org/abs/1708.03888), You, Gitman and Ginsburg, 2017. The paper writes λ for the learning rate.*

## The idea: a stride that fits the leg

A child and an adult walk together. If you tell both to take steps of one metre, the child falls. If you tell both to take steps of half a leg length, both walk well.

LARS says this to the layers. It does not say "move by 0.1". It says "move by 1% of your own length". The name means **layer-wise adaptive rate scaling**.

> [!DEFINITION] Trust ratio
> The length of a layer's weights divided by the length of the step it was going to take. Multiply the step by this ratio, and the step becomes as long as the layer. The learning rate then says what share of that length to use.

## The equation, and where it comes from

We want a step $$\Delta w$$ for one layer with two properties:

1. It goes straight down the slope, so it points along $$-g$$.
2. Its length is $$\eta$$ times the length of the layer.

A vector divided by its own length has length 1 and keeps its direction. So $$-g / \lVert g \rVert$$ is a step of length 1 down the slope. Multiply it by the length that we want:

$$
\Delta w = -\,\eta\, \lVert w \rVert\, \frac{g}{\lVert g \rVert} = -\,\eta\, \frac{\lVert w \rVert}{\lVert g \rVert}\, g
$$

- $$w$$ and $$g$$ are the weights and the gradient of **one layer**, not of the whole model.
- $$\lVert w \rVert / \lVert g \rVert$$ is the trust ratio. It is one number for each layer.
- $$\eta$$ is the share of its length that a layer moves at each step.

Check the length: $$\lVert \Delta w \rVert = \eta \lVert w \rVert \cdot \lVert g \rVert / \lVert g \rVert = \eta \lVert w \rVert$$. The size of the gradient is gone. Layer A has ratio $$5 / 0.5 = 10$$ and layer B has ratio $$0.1 / 10 = 0.01$$. With $$\eta = 0.01$$ both move by exactly 1%.

### LARS: add momentum and weight decay

The full rule keeps a [momentum](optimizer-momentum.md) average $$v$$ and adds weight decay $$\lambda$$:

$$
v_t = \beta v_{t-1} + \eta\, \frac{\lVert w_t \rVert}{\lVert g_t \rVert + \lambda \lVert w_t \rVert}\,(g_t + \lambda w_t), \qquad w_{t+1} = w_t - v_t
$$

The lower part of the fraction is the sum of the two lengths that make up the step. With momentum, the step is no longer exactly $$\eta \lVert w \rVert$$, because old steps are added to it.

The paper splits our $$\eta$$ in two: a global learning rate $$\gamma$$ that follows a schedule, and a fixed "trust coefficient" of 0.001. Only their product counts, so we write one number.

### LAMB: the same with Adam

LARS starts from plain momentum. Transformers train better with [Adam](optimizer-adam.md). So You and others changed the first box of the recipe in 2019. They took the step that Adam wants:

$$
u_t = \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda w_t, \qquad w_{t+1} = w_t - \eta\, \frac{\lVert w_t \rVert}{\lVert u_t \rVert}\, u_t
$$

$$\hat m_t$$ and $$\hat v_t$$ are Adam's two averages after bias correction, and $$\lambda w_t$$ is the weight decay of [AdamW](optimizer-adamw.md). Inside a layer, Adam decides how the weights share the step. Between layers, the trust ratio decides how long the step is.

<figure class="fig sketch"><svg viewBox="0 0 600 300" role="img" aria-label="The recipe of LAMB in four boxes: take the step that Adam wants, divide it by its own length, multiply by the length of the layer, multiply by the learning rate."><path class="sk-f1" d="M22 70L128 70Q140 70 140 82L140 142Q140 154 128 154L22 154Q10 154 10 142L10 82Q10 70 22 70Z"/><path class="sk-l1" d="M19.8 68.6 C45.1 71, 64.5 70.7, 126.3 68.6 M21.4 69.8 C58 71, 96.8 71, 127.9 69.2 M128 70 C135.1 68.6, 139.7 73.7, 140.5 83.7 M128.7 70.6 C138.4 69.5, 140.5 73.7, 140.7 84.2 M140 83.9 C140.7 102.4, 141.3 119.2, 139.6 144 M139.3 82.1 C138.8 98.6, 140.1 113.5, 140.4 142.9 M140 142 C138.6 149.7, 135.1 153.9, 126.7 156.2 M141.3 142.6 C138.9 148.7, 133.5 155, 125.7 151.7 M128.2 153.5 C90.3 155.6, 49 153.8, 24.2 155.3 M127 155 C102.8 153.5, 76.3 153.9, 23 153.8 M22 154 C15.6 155.8, 12 149.5, 8.3 140.6 M23.5 152.3 C14.5 156.1, 9 151.1, 12.3 143.2 M9.6 143.7 C12.1 120.3, 11.7 104.1, 10.4 83.3 M9.5 140.9 C9.1 119, 9.6 97.9, 10.3 82.6 M10 82 C10.7 75.7, 14.5 68.4, 23.3 68 M10.8 83.6 C11.5 73.3, 14.8 70.8, 23.6 71.7 M22 70 C22 70, 22 70, 22 70 M22 70 C22 70, 22 70, 22 70"/><text class="sk-t sk-b" x="75" y="106" font-size="20" text-anchor="middle">Adam’s</text><text class="sk-t" x="75" y="131.6" font-size="20" text-anchor="middle">step u</text><path class="sk-f4" d="M172 70L278 70Q290 70 290 82L290 142Q290 154 278 154L172 154Q160 154 160 142L160 82Q160 70 172 70Z"/><path class="sk-l4" d="M172.9 71.9 C192.6 68.4, 216.1 69.3, 277.6 71.3 M171.8 69 C211.9 68.8, 250.3 70.4, 278.4 68.9 M278 70 C287.8 68.1, 290 72.7, 290.9 80.5 M277.8 70.4 C284.8 71.2, 288.8 74.7, 291.1 83.4 M290.3 80.1 C288.8 96.8, 290.1 111.1, 288 144 M290.3 82.3 C290.2 95.6, 289.4 107.5, 289 141.9 M290 142 C290.7 148, 284.6 156.1, 276.8 153.7 M291.1 140.5 C291.3 150.3, 285.7 154.1, 277.9 156 M276.6 154.4 C237 153.4, 194.8 155.2, 174.2 155.7 M278.6 155 C249.3 154.5, 218.4 154, 172 153.9 M172 154 C166.1 153.9, 162 147.9, 161.5 140.1 M170.3 152.4 C164.9 155.3, 159.9 150.9, 158.6 140.8 M158.6 140.5 C159.8 125.2, 160.6 106.1, 160.8 83.8 M160.2 141.5 C159.8 124.8, 159.1 108.5, 159.9 81.2 M160 82 C161.1 71.8, 165.6 69.1, 170.6 69.9 M161.2 82.9 C161.4 72.1, 163.1 68.4, 172 69.5 M172 70 C172 70, 172 70, 172 70 M172 70 C172 70, 172 70, 172 70"/><text class="sk-t" x="225" y="106" font-size="20" text-anchor="middle">divide by</text><text class="sk-t" x="225" y="131.6" font-size="20" text-anchor="middle">its length</text><path class="sk-f2" d="M322 70L428 70Q440 70 440 82L440 142Q440 154 428 154L322 154Q310 154 310 142L310 82Q310 70 322 70Z"/><path class="sk-l2" d="M321.7 70.7 C344.4 68.6, 363.3 70.7, 428.9 69.5 M322.2 70.4 C363.5 69.4, 406 70.4, 428.9 70.9 M428 70 C436.1 72, 440.3 76.1, 441.3 81.7 M427 70.1 C436.2 67.9, 442.1 75.7, 441.6 82.7 M440.6 80.7 C441.2 103.3, 438.8 127.1, 440.8 144 M439 82.5 C440 104.7, 439.4 127.8, 439.9 140.9 M440 142 C438.3 150.8, 434.2 153.8, 426.9 155.6 M441 142.8 C438.6 151.9, 437.9 153.2, 430.1 155.3 M429.5 155.3 C404.9 154.1, 382.9 155, 324.2 151.8 M428 155 C395.9 153.2, 362.7 154, 321.1 154.1 M322 154 C312.3 152, 312 150.6, 310.4 144 M321.4 152.4 C315.4 154.5, 310.8 150.7, 310.1 143.5 M311.9 141.7 C307.6 125.7, 309.6 112.6, 311.2 79.9 M310.9 142.2 C310.5 118.6, 310.8 95.2, 309.5 82.1 M310 82 C311.5 72.4, 312.2 69.8, 322.4 71.8 M311.7 82.2 C311.2 76, 316.5 71.1, 320.4 72.2 M322 70 C322 70, 322 70, 322 70 M322 70 C322 70, 322 70, 322 70"/><text class="sk-t" x="375" y="106" font-size="20" text-anchor="middle">times length</text><text class="sk-t" x="375" y="131.6" font-size="20" text-anchor="middle">of the layer</text><path class="sk-f3" d="M472 70L578 70Q590 70 590 82L590 142Q590 154 578 154L472 154Q460 154 460 142L460 82Q460 70 472 70Z"/><path class="sk-l3" d="M470.4 69.6 C491.9 73.2, 514.8 72.1, 575.9 72.1 M472.6 69.6 C494 70, 517.1 70.3, 577.1 70.6 M578 70 C584.4 71.5, 590.6 75.1, 591.7 82.8 M576.1 69.9 C587.7 69.6, 590.4 71.7, 592 81.9 M590.9 81.2 C587.6 97.8, 590.4 119, 589.1 144 M590 82.6 C589.2 101.8, 591 121.8, 590.7 142.2 M590 142 C590.3 149.2, 588.1 156, 577 153 M590.9 140.7 C590.9 148.5, 585 152.2, 577.2 154.7 M577.9 156.1 C551.6 152, 528.6 152.1, 474.2 152.3 M577.3 155 C542.4 154.1, 504.9 154.1, 472.3 154.2 M472 154 C462.8 154.4, 461.9 149, 459.2 143.5 M472.6 152.5 C465.8 153.7, 461.8 150.5, 461.5 141.2 M460.9 142.8 C461.3 130.6, 460.1 114.6, 461.6 80.4 M459.4 142.8 C461.2 124.3, 460.3 105.9, 459 83 M460 82 C462 73, 463.2 70.5, 474.2 69.3 M462.1 81.5 C461.1 74.8, 464.8 68.7, 473.9 69.9 M472 70 C472 70, 472 70, 472 70 M472 70 C472 70, 472 70, 472 70"/><text class="sk-t" x="525" y="106" font-size="20" text-anchor="middle">times the</text><text class="sk-t" x="525" y="131.6" font-size="20" text-anchor="middle">rate, 1%</text><path class="sk-l0" d="M142.3 110.7 C144.9 112.7, 149.5 112.9, 157.3 112.3 M141.8 112.9 C145.8 112.7, 149.9 112.5, 157.6 112.3"/><path class="sk-l0" d="M158.1 112.6 C155 113.3, 153.2 115.1, 147 118.2 M157.7 112.1 C155.3 114, 152.3 115.4, 146.9 118.7"/><path class="sk-l0" d="M157.7 112.2 C155.7 110.4, 153.9 110, 147.5 105.7 M157.8 111.8 C154.8 110.3, 151.5 107.9, 147 105.2"/><path class="sk-l0" d="M289.1 111.5 C295.8 110.4, 296.1 113.7, 307 111.5 M290.9 112.7 C295.3 112.6, 301.4 112.6, 308.8 111.6"/><path class="sk-l0" d="M308.3 111.4 C305.4 113.8, 303.4 113.8, 296.9 119.4 M308.1 112 C304.7 114.3, 300.6 116.2, 296.6 118.4"/><path class="sk-l0" d="M307.9 112.6 C306.1 110.9, 304 108.7, 297.4 105.4 M308.2 111.7 C304.2 109.7, 300.6 107.8, 296.7 104.9"/><path class="sk-l0" d="M439.7 112.4 C443.1 111.9, 446.4 110.8, 456.6 110.8 M441.9 112.5 C446.7 112, 452.8 112.3, 458.1 112.7"/><path class="sk-l0" d="M458.6 111.7 C455.9 113, 453.5 114.3, 446.7 119.1 M457.7 111.9 C454.1 114.5, 449.7 117, 447.1 118.9"/><path class="sk-l0" d="M458.1 111.3 C456.5 109.9, 454.1 109, 447.2 105.1 M457.9 111.6 C455.9 110.4, 453.3 109.5, 447.2 105.4"/><text class="sk-t sk-c1" x="75" y="44" font-size="20" text-anchor="middle">direction</text><text class="sk-t sk-c4" x="225" y="44" font-size="20" text-anchor="middle">length is now 1</text><text class="sk-t sk-c2" x="375" y="190" font-size="20" text-anchor="middle">in proportion</text><text class="sk-t sk-c3" x="525" y="190" font-size="20" text-anchor="middle">your choice</text><text class="sk-t" x="300" y="244" font-size="21" text-anchor="middle">put the gradient in the first box,</text><text class="sk-t sk-b" x="300" y="274" font-size="21" text-anchor="middle">add momentum, and you have LARS</text></svg><figcaption>LAMB in four boxes. LARS is the same recipe with another first box.</figcaption></figure>

## Three steps by hand

Take the valley of this section, $$f(x, y) = (x^2 + 20y^2)/2$$, from $$(10, 1)$$. Let each weight be its own layer, and let each step be 10% of the length. A layer with one weight has $$\lVert w \rVert = |w|$$ and $$g / \lVert g \rVert = \pm 1$$.

| Step | $$x$$ | Gradient $$x$$ | Move | $$y$$ | Gradient $$20y$$ | Move | New place | Loss |
|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 10 | −1 | 1 | 20 | −0.1 | (9, 0.9) | 48.60 |
| 2 | 9 | 9 | −0.9 | 0.9 | 18 | −0.09 | (8.1, 0.81) | 39.37 |
| 3 | 8.1 | 8.1 | −0.81 | 0.81 | 16.2 | −0.081 | (7.29, 0.729) | 31.89 |

The steep direction has twice the gradient, but it does not zigzag. Both weights shrink by 10% a step. Plain gradient descent breaks down on this valley above a learning rate of 0.1.

The example also shows a weakness. A layer whose weights are all zero has length 0, so its step is 0. **It can never move.** This is why real code treats biases and the scales of normalization layers apart: they get the plain rule without a trust ratio.

## In code

```python
def lamb_step(w, g, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-6, wd=0.01):
    m = b1 * m + (1 - b1) * g                       # Adam's first average
    v = b2 * v + (1 - b2) * g * g                   # Adam's second average
    u = (m / (1 - b1**t)) / ((v / (1 - b2**t)).sqrt() + eps) + wd * w
    trust = w.norm() / u.norm() if w.dim() > 1 else 1.0    # matrices only
    return w - lr * trust * u, m, v
```

Take away the `trust` line and you have AdamW again. We tested that: with the ratio fixed at 1 and no weight decay, 25 steps of our LAMB match `torch.optim.Adam` to 16 digits. PyTorch has no LARS or LAMB of its own. The `timm` library has both.

## A real run: 50,000 digits in 30 steps

We trained a network with five layers on pictures of digits. First we measured the ratio $$\lVert w \rVert / \lVert g \rVert$$ at the first step. It was between 217 and 265 in the first four layers and 39 in the last one. One rate for all is already a compromise here.

Then we trained with batches of 128 and of 8,192. Every optimizer got the same number of learning rates to try, chosen on digits kept apart. The best one then ran with five new random starts.

| Batch and steps | Momentum | LARS | AdamW | LAMB |
|---|---|---|---|---|
| 128, 1,950 steps | 98.3% | 98.4% | 98.4% | 98.3% |
| 8,192, 120 steps | 92.1% | 98.0% | 96.8% | 97.8% |
| 8,192, 30 steps | 72.4% | 87.3% | 88.1% | 88.2% |

<figure class="fig"><svg viewBox="0 0 720 476" role="img" aria-label="Test accuracy of four optimizers on digits. batch 128, 1,950 steps: momentum 98.3%, LARS 98.4%, AdamW 98.4%, LAMB 98.3%. batch 8,192, 120 steps: momentum 92.1%, LARS 98.0%, AdamW 96.8%, LAMB 97.8%. batch 8,192, 30 steps: momentum 72.4%, LARS 87.3%, AdamW 88.1%, LAMB 88.2%."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="190.0" y1="20" x2="190.0" y2="442"/><text class="t-tick" x="190.0" y="458.0" text-anchor="middle">55</text><line class="grid" x1="238.9" y1="20" x2="238.9" y2="442"/><text class="t-tick" x="238.9" y="458.0" text-anchor="middle">60</text><line class="grid" x1="287.8" y1="20" x2="287.8" y2="442"/><text class="t-tick" x="287.8" y="458.0" text-anchor="middle">65</text><line class="grid" x1="336.7" y1="20" x2="336.7" y2="442"/><text class="t-tick" x="336.7" y="458.0" text-anchor="middle">70</text><line class="grid" x1="385.6" y1="20" x2="385.6" y2="442"/><text class="t-tick" x="385.6" y="458.0" text-anchor="middle">75</text><line class="grid" x1="434.4" y1="20" x2="434.4" y2="442"/><text class="t-tick" x="434.4" y="458.0" text-anchor="middle">80</text><line class="grid" x1="483.3" y1="20" x2="483.3" y2="442"/><text class="t-tick" x="483.3" y="458.0" text-anchor="middle">85</text><line class="grid" x1="532.2" y1="20" x2="532.2" y2="442"/><text class="t-tick" x="532.2" y="458.0" text-anchor="middle">90</text><line class="grid" x1="581.1" y1="20" x2="581.1" y2="442"/><text class="t-tick" x="581.1" y="458.0" text-anchor="middle">95</text><line class="grid" x1="630.0" y1="20" x2="630.0" y2="442"/><text class="t-tick" x="630.0" y="458.0" text-anchor="middle">100</text><text class="t-title" x="12.0" y="34.0" text-anchor="start">batch 128, 1,950 steps</text><text class="t-note" x="178.0" y="62.0" text-anchor="end">momentum</text><line class="l1" x1="611.8" y1="58" x2="614.9" y2="58"/><g class="mark"><title>momentum: 98.3, from 98.1 to 98.5</title><circle class="s1 ring" cx="613.6" cy="58" r="6"/></g><text class="t-note" x="644.0" y="62.0" text-anchor="start">98.3</text><text class="t-note" x="178.0" y="89.0" text-anchor="end">LARS</text><line class="l2" x1="612.9" y1="85" x2="615.7" y2="85"/><g class="mark"><title>LARS: 98.4, from 98.3 to 98.5</title><circle class="s2 ring" cx="613.9" cy="85" r="6"/></g><text class="t-note" x="644.0" y="89.0" text-anchor="start">98.4</text><text class="t-note" x="178.0" y="116.0" text-anchor="end">AdamW</text><line class="l3" x1="613.2" y1="112" x2="615.9" y2="112"/><g class="mark"><title>AdamW: 98.4, from 98.3 to 98.6</title><circle class="s3 ring" cx="614.3" cy="112" r="6"/></g><text class="t-note" x="644.0" y="116.0" text-anchor="start">98.4</text><text class="t-note" x="178.0" y="143.0" text-anchor="end">LAMB</text><line class="l4" x1="613.1" y1="139" x2="614.6" y2="139"/><g class="mark"><title>LAMB: 98.3, from 98.3 to 98.4</title><circle class="s4 ring" cx="613.8" cy="139" r="6"/></g><text class="t-note" x="644.0" y="143.0" text-anchor="start">98.3</text><text class="t-title" x="12.0" y="176.0" text-anchor="start">batch 8,192, 120 steps</text><text class="t-note" x="178.0" y="204.0" text-anchor="end">momentum</text><line class="l1" x1="545.4" y1="200" x2="556.9" y2="200"/><g class="mark"><title>momentum: 92.1, from 91.4 to 92.5</title><circle class="s1 ring" cx="552.3" cy="200" r="6"/></g><text class="t-note" x="644.0" y="204.0" text-anchor="start">92.1</text><text class="t-note" x="178.0" y="231.0" text-anchor="end">LARS</text><line class="l2" x1="609.3" y1="227" x2="611.8" y2="227"/><g class="mark"><title>LARS: 98.0, from 97.9 to 98.1</title><circle class="s2 ring" cx="610.4" cy="227" r="6"/></g><text class="t-note" x="644.0" y="231.0" text-anchor="start">98.0</text><text class="t-note" x="178.0" y="258.0" text-anchor="end">AdamW</text><line class="l3" x1="596.2" y1="254" x2="600.1" y2="254"/><g class="mark"><title>AdamW: 96.8, from 96.5 to 96.9</title><circle class="s3 ring" cx="598.6" cy="254" r="6"/></g><text class="t-note" x="644.0" y="258.0" text-anchor="start">96.8</text><text class="t-note" x="178.0" y="285.0" text-anchor="end">LAMB</text><line class="l4" x1="606.9" y1="281" x2="609.7" y2="281"/><g class="mark"><title>LAMB: 97.8, from 97.6 to 97.9</title><circle class="s4 ring" cx="608.3" cy="281" r="6"/></g><text class="t-note" x="644.0" y="285.0" text-anchor="start">97.8</text><text class="t-title" x="12.0" y="318.0" text-anchor="start">batch 8,192, 30 steps</text><text class="t-note" x="178.0" y="346.0" text-anchor="end">momentum</text><line class="l1" x1="199.3" y1="342" x2="461.9" y2="342"/><g class="mark"><title>momentum: 72.4, from 55.9 to 82.8</title><circle class="s1 ring" cx="360.0" cy="342" r="6"/></g><text class="t-note" x="644.0" y="346.0" text-anchor="start">72.4</text><text class="t-note" x="178.0" y="373.0" text-anchor="end">LARS</text><line class="l2" x1="493.2" y1="369" x2="519.4" y2="369"/><g class="mark"><title>LARS: 87.3, from 86.0 to 88.7</title><circle class="s2 ring" cx="506.0" cy="369" r="6"/></g><text class="t-note" x="644.0" y="373.0" text-anchor="start">87.3</text><text class="t-note" x="178.0" y="400.0" text-anchor="end">AdamW</text><line class="l3" x1="509.1" y1="396" x2="516.2" y2="396"/><g class="mark"><title>AdamW: 88.1, from 87.6 to 88.4</title><circle class="s3 ring" cx="513.4" cy="396" r="6"/></g><text class="t-note" x="644.0" y="400.0" text-anchor="start">88.1</text><text class="t-note" x="178.0" y="427.0" text-anchor="end">LAMB</text><line class="l4" x1="505.0" y1="423" x2="524.5" y2="423"/><g class="mark"><title>LAMB: 88.2, from 87.2 to 89.2</title><circle class="s4 ring" cx="515.1" cy="423" r="6"/></g><text class="t-note" x="644.0" y="427.0" text-anchor="start">88.2</text><text class="t-tick" x="410.0" y="474.0" text-anchor="middle">test accuracy in %, five seeds</text></svg><figcaption>Accuracy on test digits. A dot is the average of five random starts, and the line goes from the worst to the best one.</figcaption></figure>

With the small batch all four are equal. With the large batch, the trust ratio lifts momentum by 6 points in 120 steps and by 15 points in 30 steps. Adam gains far less: 1 point in 120 steps and almost nothing in 30. The first and the last row see the data about the same number of times. So the large batch lost accuracy, and no optimizer brought all of it back.

![A terminal window with the output of the script: the valley, the ratio of each layer and the accuracy of each optimizer](/img/writings/optimizers/o3_layers-run.png)

*The output of our script `o3_layers.py`.*

**What this does not show.** The network is small, the digits are easy, and we tuned only the learning rate. We used no weight decay. A longer warm-up or other settings could help momentum more.

## What the papers claim, and what came after

These are the numbers of the authors. We did not repeat them.

- **LARS, 2017.** AlexNet fell from 58.8% at a batch of 512 to 44.8% at 8,192. With LARS it reached 58.2%. ResNet-50 kept 72.3% at a batch of 32,768, against 73.0% at 256.
- **[LAMB](https://arxiv.org/abs/1904.00962), 2019.** BERT trained in 76 minutes with a batch of up to 65,536, against 81.4 hours for the baseline on a far smaller machine. The authors say that AdamW stopped working beyond 16,384.

Then a group at Google looked again. They tuned the old optimizers with the same care and got another answer.

![The abstract of the paper that compares LARS and LAMB with well tuned Nesterov momentum and Adam, with the main result highlighted](/img/writings/optimizers/o3-reality-check.png)

*From [A Large Batch Optimizer Reality Check](https://arxiv.org/abs/2102.06356), Nado and others, 2021.*

At a batch of 32,768, [Nesterov momentum](optimizer-nesterov.md) got 75.93% on ResNet-50, and LARS 75.97%. On BERT, Adam got a score of 91.58, and LAMB 91.48. Part of the old gap came from small things. The Adam in the first BERT code had no bias correction, and its learning rate schedule had a sudden jump.

So the trust ratio is not the only way to train with large batches. What it gives is a step that fits every layer. You still have to search for the best share.

## LARS and LAMB at a glance

| | |
|---|---|
| Stores per weight | LARS: 1 number (momentum). LAMB: 2 numbers (as Adam) |
| Extra cost | two lengths for each layer at every step; very small |
| Settings | $$\eta$$ as a share of the layer, with warm-up; no trust ratio for biases and normalization |
| Good at | batches of many thousands, models whose layers differ a lot |
| Weak at | small batches, where it added nothing in our run; a layer at zero cannot move |
| Used by | [SimCLR](https://arxiv.org/abs/2002.05709) (LARS, batch 4,096); [ResNet strikes back](https://arxiv.org/abs/2110.00476) (LAMB, batch 2,048) |

Use them when you have many GPUs and few steps. With a normal batch, stay with AdamW.

> [!TAKEAWAYS]
> - A larger batch means fewer steps, and so each step must be longer.
> - One learning rate can be too small for one layer and far too large for another.
> - The trust ratio $$\lVert w \rVert / \lVert u \rVert$$ makes each step a fixed share of the layer's length.
> - LARS applies it to momentum, LAMB to the step of Adam.
> - Well tuned Nesterov momentum and Adam matched both in a later test.

## Check yourself

<details>
<summary>A layer has length 20 and its gradient has length 4. How far does LARS move it with a rate of 0.01, without momentum?</summary>

By $$0.01 \times 20 = 0.2$$. The length of the gradient does not count; only its direction does.

</details>

<details>
<summary>Why do biases often get no trust ratio?</summary>

They often start at zero. The ratio is then zero, and they would never move.

</details>

<details>
<summary>What is the difference between LARS and LAMB?</summary>

The step that gets scaled. LARS scales the gradient and adds momentum. LAMB scales the full step of Adam, with weight decay.

</details>

## The next problem

LAMB keeps two extra numbers for every weight, as Adam does. In a model with billions of weights, those two numbers need more memory than the model itself. Can we get the same step and store less? That is [Adafactor and 8-bit Adam](optimizer-adafactor-and-8-bit-adam.md).

