---
title: "Racing AdamW on a Laptop: A Research Log"
description: "Seventeen rounds of optimizer experiments on one laptop: what beat AdamW, what failed, and what each idea was really worth."
date: 2026-12-27
tags: [optimizers, muon, adamw, training]
motif: waves
accent: "#7c9cff"
---

A small language model learns to write children's stories on a laptop. With the standard optimizer, AdamW, it needs **17 million tokens** of training to reach a set quality. With a different recipe it needs **8.5 million**, and half the time. I measured that on five fresh seeds, and five out of five agreed.

This piece is the log of how I got there, one week of experiments on one machine. It holds seventeen rounds. A few of them worked. Most did not, and one of my best-looking results turned out to be a bug in my own measuring code. I kept all of it, because the failures explain the wins.

> [!TIP] The whole log in one minute
> I asked one question: can a small language model reach a fixed validation loss in less training time than AdamW allows? The answer on this machine is yes. A recipe built on the **Muon** optimizer reaches the target in about half the time, at three model sizes.
>
> The surprise is where the gain came from. Swapping the optimizer gave the largest part. The next largest parts came from two plain settings: how long the schedule was, and one learning rate nobody had tuned. Every clever new step rule I tried after that was worth 7% or less.

## The race

Every experiment here is the same race. A model starts from random weights and reads stories. After every few hundred steps I measure its loss on stories it has never seen. The race ends when that loss first drops to **2.09**.

> [!DEFINITION] Validation loss
> The model reads a story and, at each position, gives a probability to every possible next word piece. The loss is the average of $$-\ln p$$, where $$p$$ is the probability it gave to the piece that really came next. A loss of 2.09 means the model gave the right piece a probability of about $$e^{-2.09} = 0.12$$ on average. Random guessing over 8,192 pieces gives a loss of 9.01.

The setup stays fixed through the whole log, so that only the optimizer changes.

| Part | Choice |
|---|---|
| Data | TinyStories, one training shard: 529,875 stories, 119 million tokens |
| Vocabulary | 8,192 word pieces |
| Model | GPT-2 style Transformer, context of 256 tokens, in three sizes: 6.9, 17.4 and 64.4 million parameters |
| One step | 64 sequences of 256 tokens, so 16,384 tokens |
| Schedule | 100 warm-up steps, then a cosine curve down to 10% of the peak learning rate |
| Machine | Apple M5 Pro laptop, 64 GB, PyTorch 2.16 on the Apple GPU, 32-bit floats |

I record two numbers for each run. **Tokens to target** is how many training tokens the model had read when its loss reached 2.09. **Seconds to target** is the training time it took. Tokens tell me how good each step was. Seconds tell me whether that quality was worth its cost.

The target was not chosen for convenience. I tuned AdamW first, took the loss of its best run at 24 million tokens, and rounded it up. Then I froze that number before I trained anything else.

One finding from the first day shaped everything that follows. About 7% of the stories in the official validation file were exact copies of training stories. I removed them, and I set half of the remaining file aside as a sealed test set.

Here is one of the races from later in this log, drawn from its real measurements. The green sheet is the target. A run wins when its curve cuts through the sheet first.

<figure class="scene3d"><div class="scene3d-box" data-scene="race"></div><figcaption>A real race on the 17.4M model, seed 33: tuned AdamW against the best recipe of this log, which the sections below build up part by part. Both start from a loss of 9.06, and the picture shows the part below 3.</figcaption></figure>

### A laptop is a poor stopwatch

Time is hard to measure on a laptop. The same AdamW run took 665 seconds once and 820 seconds another time. The machine warms up, the battery state changes, and other programs take their share.

So I stopped trusting whole-run times. In every comparison that makes a time claim, the two methods train as an **interleaved pair**.

> [!DEFINITION] Interleaved pair
> Two training runs with the same seed and the same data order, inside one process. They take turns: ten steps of one, then ten steps of the other, with the order flipped each round. Each run's clock counts only its own turns. If the machine slows down, both runs slow down together, so their ratio stays fair.

I also wrote the pass rule for each round into the journal before the round ran. A typical rule reads: "supported only if the candidate is faster on 3 of 3 fresh seeds". A rule written afterwards can always be bent to fit the result.

## Two ways to take a step

Training repeats one move. Compute the gradient, which says how the loss changes when each weight changes. Then change the weights a little in the direction that lowers the loss. Optimizers differ in how they turn the gradient into that change.

### AdamW: one step size per weight

Think of each weight as a walker on its own path. Some paths are steep and some are almost flat. Suppose every walker stepped in proportion to the slope. Those on steep paths would leap, and those on flat paths would hardly move. AdamW gives each walker a step of about the same length, whatever the slope.

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1)\, g_t \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)\, g_t^2
$$

$$
w_t = w_{t-1} - \eta \left( \frac{m_t}{\sqrt{v_t} + \epsilon} + \lambda\, w_{t-1} \right)
$$

Here $$g_t$$ is the gradient of one weight at step $$t$$. The first line keeps two running averages. $$m_t$$ is the average gradient, and $$v_t$$ is the average squared gradient. The second line moves the weight $$w$$ by the learning rate $$\eta$$ times their ratio. The term $$\lambda w$$ is weight decay, which pulls every weight slowly towards zero. The full method also corrects both averages for their start at zero, which I leave out here.

Take a weight whose gradient is 0.5 at every step. Then $$m$$ settles at 0.5 and $$v$$ at 0.25, so the ratio is $$0.5 / \sqrt{0.25} = 1$$. Now take a weight whose gradient is always 0.001. Its ratio is $$0.001 / \sqrt{0.000001} = 1$$ as well. Both weights move by $$\eta$$ per step. The size of the gradient has dropped out, and only its steadiness matters.

Two weights are enough to see it. In the valley below, one weight is steep and the other is almost flat. At the same distance from the lowest point, the slope of the second is 200 times smaller. Gradient descent steps in proportion to the slope, so it jumps from wall to wall and hardly moves along the floor. AdamW moves both weights by about the same amount, so it walks straight down.

<figure class="scene3d"><div class="scene3d-box" data-scene="adamw"></div><figcaption>A toy loss with two weights. Both walkers start at the same point and take 60 steps. Watch the dots: gradient descent takes long steps across the valley and tiny ones along it. AdamW takes steps of about the same length in both.</figcaption></figure>

In my runs, AdamW used $$\beta_1 = 0.9$$, $$\beta_2 = 0.95$$ and $$\lambda = 0.1$$. Its best learning rate fell as the model grew: 0.003, 0.002 and 0.001 at the three sizes.

### Muon: one step size per direction of a matrix

AdamW treats a weight matrix as a bag of separate numbers. A matrix is more than that. It takes an input vector and turns it into an output vector, and it stretches some input directions more than others. Those stretch factors are its **singular values**.

Muon looks at the update as a matrix too. It keeps the directions the gradient points along, and it throws away how hard the gradient pushes along each one. Every direction gets the same push.

> [!DEFINITION] Muon
> An optimizer for the weight matrices inside a network. It keeps a running average of the gradient, as momentum does. Then it replaces that matrix by the nearest matrix whose stretch is 1 in every direction, and steps along that. The replacement step is called orthogonalization.

$$
M_t = \beta M_{t-1} + (1-\beta)\, G_t \qquad M_t = U \Sigma V^{\top}
$$

$$
W_t = W_{t-1} - \eta\, \sqrt{\max(1,\ \text{rows}/\text{columns})}\;\, U V^{\top}
$$

$$G_t$$ is the gradient of one whole weight matrix, and $$M_t$$ is its running average with $$\beta = 0.95$$. The second equation splits $$M_t$$ into its directions ($$U$$ and $$V$$) and its stretch factors (the diagonal of $$\Sigma$$). The update uses $$U V^{\top}$$, which is $$M_t$$ with every stretch factor set to 1. The square root is a fixed factor for matrices that are taller than they are wide.

A small case shows it. Suppose the momentum matrix is

$$
M = \begin{pmatrix} 3 & 0 \\ 0 & 0.2 \end{pmatrix}
$$

It pushes 15 times harder along the first direction than along the second. Its directions are the two axes, so $$U V^{\top}$$ is the identity matrix. Muon steps by $$\eta$$ along both. The weak direction gets as large a step as the strong one.

<figure class="fig"><svg viewBox="0 0 760 245" role="img" aria-label="A hand example. The momentum matrix stretches its three directions by 3, 1 and 0.2. Muon keeps the directions and sets every stretch to 1."><text class="t-title" x="60.0" y="30.0" text-anchor="start">momentum matrix: stretch along its 3 directions</text><line class="axis" x1="60.0" y1="210.0" x2="340.0" y2="210.0"/><rect class="s1" x="80.0" y="60.0" width="60.0" height="150.0" rx="3"/><text class="t-val" x="110.0" y="54.0" text-anchor="middle">3</text><text class="t-tick" x="110.0" y="228.0" text-anchor="middle">direction 1</text><rect class="s1" x="170.0" y="160.0" width="60.0" height="50.0" rx="3"/><text class="t-val" x="200.0" y="154.0" text-anchor="middle">1</text><text class="t-tick" x="200.0" y="228.0" text-anchor="middle">direction 2</text><rect class="s1" x="260.0" y="200.0" width="60.0" height="10.0" rx="3"/><text class="t-val" x="290.0" y="194.0" text-anchor="middle">0.2</text><text class="t-tick" x="290.0" y="228.0" text-anchor="middle">direction 3</text><text class="t-title" x="420.0" y="30.0" text-anchor="start">Muon step: every direction stretched by 1</text><line class="axis" x1="420.0" y1="210.0" x2="700.0" y2="210.0"/><rect class="s2" x="440.0" y="160.0" width="60.0" height="50.0" rx="3"/><text class="t-val" x="470.0" y="154.0" text-anchor="middle">1</text><text class="t-tick" x="470.0" y="228.0" text-anchor="middle">direction 1</text><rect class="s2" x="530.0" y="160.0" width="60.0" height="50.0" rx="3"/><text class="t-val" x="560.0" y="154.0" text-anchor="middle">1</text><text class="t-tick" x="560.0" y="228.0" text-anchor="middle">direction 2</text><rect class="s2" x="620.0" y="160.0" width="60.0" height="50.0" rx="3"/><text class="t-val" x="650.0" y="154.0" text-anchor="middle">1</text><text class="t-tick" x="650.0" y="228.0" text-anchor="middle">direction 3</text><text class="t-title" x="380.0" y="130.0" text-anchor="middle">→</text></svg><figcaption>Orthogonalization by hand. The momentum matrix pushes along three directions with strengths 3, 1 and 0.2. Muon keeps the directions and makes every strength 1, so rare directions learn as fast as common ones.</figcaption></figure>

Computing $$U$$ and $$V$$ exactly is slow. Muon instead applies a fixed polynomial to the matrix five times, a method called Newton-Schulz iteration. I checked what that produces on random matrices: the stretch factors land between 0.68 and 1.13, not exactly at 1. That is close enough to work.

The scene below runs those five steps on a 3 × 3 matrix. Think of the matrix as a machine that takes in a ball of vectors and gives back a stretched one. The long, flat shape is the momentum. Each step rounds it out, and the three coloured directions never turn.

<figure class="scene3d"><div class="scene3d-box" data-scene="muon"></div><figcaption>The hand example again, with stretches 3, 1 and 0.2 along three tilted directions. The five steps bring every stretch close to 1. The wire shape keeps the outline of the momentum they started from.</figcaption></figure>

Muon only handles matrices. In all my runs it updates the hidden weight matrices. AdamW still updates the rest: the table of word-piece vectors (the embeddings) and the small LayerNorm gains. That second, quiet learning rate matters later.

## Round 1: Muon against AdamW

Both optimizers got the same tuning budget: four learning rates, about three times apart, on one seed. AdamW's best was 0.003 and Muon's was 0.01. Then I ran three interleaved pairs on fresh seeds, at the smallest size.

| Seed | AdamW tokens to 2.09 | Muon tokens to 2.09 | Seconds ratio |
|---|---|---|---|
| 1 | 23.93M | 16.09M | 0.700 |
| 2 | 23.81M | 16.14M | 0.700 |
| 3 | 23.90M | 16.20M | 0.706 |

Muon reached the target with 32% fewer tokens and 30% less time, on three seeds out of three. Each Muon step cost about 4% more time than an AdamW step, and each one was worth much more.

At equal tokens Muon's final loss was 0.126 to 0.128 lower. The spread between seeds was about 0.002, so the gap is around 55 times the noise.

## Three plain levers

The next gains did not come from a new step rule. They came from three plain things.

### The schedule was too long

Muon crossed the target near 16 million tokens, with the learning rate still at 54% of its peak. The schedule was built for 30 million tokens, so most of its careful slow ending came after the race was over.

I tried shorter schedules on one seed. With an 18 million token schedule Muon reached the target at 13.93 million tokens, against 15.95 million before. That is 13% fewer tokens for changing one number. A 12 million token schedule was too short, and that run never reached the target.

### Score the average of the weights

At a high learning rate the weights jitter around a good point. The average of the last few hundred sets of weights sits closer to that point than any single set.

> [!DEFINITION] Weight average
> A second copy of the weights that follows the first one slowly. After each step, $$A \leftarrow d\,A + (1-d)\,W$$, where $$W$$ is the trained weights and $$d$$ is close to 1. The average is only scored. It never feeds back into training, so it cannot disturb the run.

By hand, with $$d = 0.9$$: the average is 2.0 and the weight jumps to 3.0, so the average moves to $$0.9 \times 2.0 + 0.1 \times 3.0 = 2.1$$. The weight moved by 1 and the average by 0.1.

<figure class="scene3d"><div class="scene3d-box" data-scene="average"></div><figcaption>A toy bowl. The weights take steps of fixed length with noisy gradients, so they never settle at the bottom. Their average can. With d = 0.9 it still shakes. With d = 0.99 it is calm but takes longer to arrive.</figcaption></figure>

With $$d = 0.99$$ the averaged weights reached the target with 7% fewer tokens than the raw weights, on three seeds. The cost in time is close to zero. From here on, both sides of every comparison are scored on their averaged weights, AdamW included.

Averaging helped AdamW less. Its tokens to target dropped by 8%, against 16% for the full recipe below.

### One learning rate nobody tuned

Muon's hidden matrices had a tuned learning rate. The embeddings and LayerNorm gains used AdamW with a rate I had simply borrowed from the AdamW runs, 0.003. I only looked at it in round 2, as one item on a list.

| Embedding and LayerNorm learning rate | Tokens to 2.09 (6.9M model, seed 0) |
|---|---|
| 0.001 | never reached |
| 0.003 (used until then) | 12.31M |
| 0.01 | 11.18M |
| 0.02 | 10.94M |
| 0.03 | 10.96M |

Raising it from 0.003 to 0.02 saved 11% of tokens. That is more than any optimizer trick in this log. A split test showed that the embeddings carry most of it: raising their rate alone recovered 79% of the gain.

> [!WARNING] A gain can hide in a default
> Every Muon run up to this point had used the borrowed rate. So every earlier comparison between Muon variants was made on a base that was held back. I had to check the earlier winners again on the tuned base, and one of them did not survive.

## Published ideas, tested one by one

Other people have improved Muon, so I tested their ideas on my benchmark, one change per run.

**Row norm** (from the NorMuon paper) kept its gain. After orthogonalization, some rows of the update are still larger than others. Row norm divides each row by its own running size and then restores the size of the whole update. It saved 6.2% of tokens at the smallest size, 4.4% at the middle size and 4.2% at the largest, on three fresh seeds each. It also held on the sealed test set, which I opened once: 6.2% there too.

**Polar Express** replaces the five-step polynomial by a better one, so the stretch factors land closer to 1. On the untuned base it saved 1.4% of tokens. On the tuned base it saved 0.3%, and it was faster on only two seeds of three. My rule needed three, so I dropped it.

**Fixed norm**, **linear decay to zero** and **cautious weight decay** did not help here. Fixed norm cost 4.6% at the usual learning rate. Linear decay cost 2.8%, most likely because the weight average already does the job of a slow ending. Cautious weight decay changed nothing.

These are results on one small benchmark. They say nothing against the papers, which test much larger models.

## The combined method against tuned AdamW

The recipe that came out of rounds 1 to 4 has four parts. Muon updates the hidden matrices, with row norm. The embedding learning rate is 0.02. The averaged weights are the ones scored. I call it the combined method.

Then I gave AdamW a fair fight. At each size it got its own learning-rate and schedule sweep, with more tuning runs than the combined method got. At the middle size I also swept its weight decay and both of its averaging constants. None of those seven changes beat its defaults.

<figure class="fig"><svg viewBox="0 0 760 300" role="img" aria-label="The combined method needs about half the seconds and half the tokens of tuned AdamW at 6.9, 17.4 and 64.4 million parameters."><line class="grid" x1="80.0" y1="240.0" x2="700.0" y2="240.0"/><text class="t-tick" x="72.0" y="244.0" text-anchor="end">0.00</text><line class="grid" x1="80.0" y1="192.5" x2="700.0" y2="192.5"/><text class="t-tick" x="72.0" y="196.5" text-anchor="end">0.25</text><line class="grid" x1="80.0" y1="145.0" x2="700.0" y2="145.0"/><text class="t-tick" x="72.0" y="149.0" text-anchor="end">0.50</text><line class="grid" x1="80.0" y1="97.5" x2="700.0" y2="97.5"/><text class="t-tick" x="72.0" y="101.5" text-anchor="end">0.75</text><line class="grid" x1="80.0" y1="50.0" x2="700.0" y2="50.0"/><text class="t-tick" x="72.0" y="54.0" text-anchor="end">1.00</text><text class="t-tick" x="72.0" y="36.0" text-anchor="start">cost relative to tuned AdamW (1.00 = the same)</text><rect class="s1" x="130.0" y="145.2" width="54.0" height="94.8" rx="3"/><text class="t-val" x="157.0" y="139.2" text-anchor="middle">0.499</text><rect class="s2" x="192.0" y="147.5" width="54.0" height="92.5" rx="3"/><text class="t-val" x="219.0" y="141.5" text-anchor="middle">0.487</text><text class="t-tick" x="188.0" y="258.0" text-anchor="middle">6.9M parameters</text><text class="t-tick" x="188.0" y="274.0" text-anchor="middle">3 of 3 pairs faster</text><rect class="s1" x="330.0" y="138.2" width="54.0" height="101.8" rx="3"/><text class="t-val" x="357.0" y="132.2" text-anchor="middle">0.536</text><rect class="s2" x="392.0" y="145.0" width="54.0" height="95.0" rx="3"/><text class="t-val" x="419.0" y="139.0" text-anchor="middle">0.500</text><text class="t-tick" x="388.0" y="258.0" text-anchor="middle">17.4M parameters</text><text class="t-tick" x="388.0" y="274.0" text-anchor="middle">5 of 5 pairs faster</text><rect class="s1" x="530.0" y="137.0" width="54.0" height="103.0" rx="3"/><text class="t-val" x="557.0" y="131.0" text-anchor="middle">0.542</text><rect class="s2" x="592.0" y="148.8" width="54.0" height="91.2" rx="3"/><text class="t-val" x="619.0" y="142.8" text-anchor="middle">0.480</text><text class="t-tick" x="588.0" y="258.0" text-anchor="middle">64.4M parameters</text><text class="t-tick" x="588.0" y="274.0" text-anchor="middle">3 of 3 pairs faster</text><line class="axis" x1="80.0" y1="240.0" x2="700.0" y2="240.0"/><rect class="s1" x="80.0" y="5.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="98.0" y="16.0" text-anchor="start">seconds to 2.09</text><rect class="s2" x="225.0" y="5.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="243.0" y="16.0" text-anchor="start">tokens to 2.09</text></svg><figcaption>Cost of the combined method relative to tuned AdamW, to reach validation loss 2.09. Each bar is the mean over interleaved pairs on fresh seeds. Both sides are scored on averaged weights.</figcaption></figure>

| Model size | Seconds ratio | Tokens ratio | Pairs faster |
|---|---|---|---|
| 6.9M | 0.499 | 0.487 | 3 of 3 |
| 17.4M | 0.536 | 0.500 | 5 of 5 |
| 64.4M | 0.542 | 0.480 | 3 of 3 |

The combined method reaches the target in about half the time at all three sizes. The seconds ratio is a little worse than the tokens ratio, because each combined step costs 6% to 8% more time.

<figure class="fig"><svg viewBox="0 0 760 360" role="img" aria-label="Validation loss against training tokens on the 17.4M model, seed 33. The combined method crosses 2.09 near 8.5 million tokens and AdamW near 17 million. After 30 million tokens AdamW ends at 1.918 and the combined method at 1.766."><line class="grid" x1="70.0" y1="284.0" x2="710.0" y2="284.0"/><text class="t-tick" x="62.0" y="288.0" text-anchor="end">1.8</text><line class="grid" x1="70.0" y1="232.0" x2="710.0" y2="232.0"/><text class="t-tick" x="62.0" y="236.0" text-anchor="end">2.0</text><line class="grid" x1="70.0" y1="180.0" x2="710.0" y2="180.0"/><text class="t-tick" x="62.0" y="184.0" text-anchor="end">2.2</text><line class="grid" x1="70.0" y1="128.0" x2="710.0" y2="128.0"/><text class="t-tick" x="62.0" y="132.0" text-anchor="end">2.4</text><line class="grid" x1="70.0" y1="76.0" x2="710.0" y2="76.0"/><text class="t-tick" x="62.0" y="80.0" text-anchor="end">2.6</text><text class="t-tick" x="70.0" y="328.0" text-anchor="middle">0M</text><text class="t-tick" x="176.7" y="328.0" text-anchor="middle">5M</text><text class="t-tick" x="283.3" y="328.0" text-anchor="middle">10M</text><text class="t-tick" x="390.0" y="328.0" text-anchor="middle">15M</text><text class="t-tick" x="496.7" y="328.0" text-anchor="middle">20M</text><text class="t-tick" x="603.3" y="328.0" text-anchor="middle">25M</text><text class="t-tick" x="710.0" y="328.0" text-anchor="middle">30M</text><line class="axis" x1="70.0" y1="310.0" x2="710.0" y2="310.0"/><text class="t-tick" x="390.0" y="350.0" text-anchor="middle">training tokens</text><text class="t-tick" x="62.0" y="38.0" text-anchor="start">validation loss of the averaged weights</text><line class="base-line" x1="70.0" y1="208.6" x2="710.0" y2="208.6"/><text class="t-val" x="706.0" y="202.6" text-anchor="end">target 2.09</text><polyline class="l2" points="197.9,58.9 208.8,74.4 219.2,87.5 230.1,99.8 240.6,110.6 251.4,120.5 261.9,129.3 272.7,137.6 283.2,144.9 294.0,152.0 304.5,158.5 315.4,164.6 325.9,170.0 336.7,175.3 347.2,180.1 358.0,184.7 368.5,189.0 379.3,193.1 390.2,197.1 400.7,200.7 411.5,204.2 422.0,207.5 432.8,210.7 443.3,213.6 454.1,216.5 464.6,219.0 475.4,221.5 485.9,223.9 496.8,226.2 507.3,228.4 518.1,230.6 528.6,232.5 539.4,234.4 549.9,236.2 560.7,238.0 571.2,239.5 582.1,241.0 592.5,242.4 603.4,243.8 613.9,244.9 624.7,246.1 635.2,247.2 646.0,248.2 656.5,249.2 667.3,250.1 677.8,250.9 688.7,251.7 699.1,252.4 710.0,253.2"/><polyline class="l3" points="144.8,70.5 155.3,98.9 166.1,121.8 176.6,139.6 187.4,154.6 197.9,166.2 208.8,176.8 219.2,185.4 230.1,193.3 240.6,199.8 251.4,206.0 261.9,211.7 272.7,216.7 283.2,221.0 294.0,225.1 304.5,228.9 315.4,232.4 325.9,235.7 336.7,239.2 347.2,242.1 358.0,244.9 368.5,247.7 379.3,250.2 390.2,252.7 400.7,255.1 411.5,257.4 422.0,259.5 432.8,261.5 443.3,263.5 454.1,265.3 464.6,267.0 475.4,268.7 485.9,270.3 496.8,271.8 507.3,273.4 518.1,275.0 528.6,276.5 539.4,277.9 549.9,279.2 560.7,280.5 571.2,281.7 582.1,282.8 592.5,283.9 603.4,285.0 613.9,285.9 624.7,286.9 635.2,287.7 646.0,288.6 656.5,289.4 667.3,290.2 677.8,290.9 688.7,291.6 699.1,292.2 710.0,292.9"/><polyline class="l1" points="144.8,70.6 155.3,99.0 165.8,121.6 176.6,140.3 187.4,155.6 197.9,167.7 208.4,178.2 219.2,187.6 230.1,196.0 240.6,203.0 251.1,209.2 261.9,215.0 272.7,219.9 283.2,224.1 293.7,227.7 304.5,230.9 315.4,233.7 325.9,236.1"/><line class="l2" x1="70.0" y1="12.0" x2="92.0" y2="12.0"/><text class="t-tick" x="98.0" y="16.0" text-anchor="start">AdamW, 30M schedule</text><line class="l1" x1="253.0" y1="12.0" x2="275.0" y2="12.0"/><text class="t-tick" x="281.0" y="16.0" text-anchor="start">combined method, 12M schedule</text><line class="l3" x1="506.0" y1="12.0" x2="528.0" y2="12.0"/><text class="t-tick" x="534.0" y="16.0" text-anchor="start">combined method, 30M schedule</text></svg><figcaption>Validation loss on the 17.4M model, seed 33. The combined method crosses the target near 8.5 million tokens and AdamW near 17 million. When both train for 30 million tokens, the combined method also ends lower.</figcaption></figure>

One caveat belongs next to that table. To win the race, the combined method uses a 12 million token schedule and then stops. AdamW's 30 million token run keeps going and ends 0.06 lower. So I also ran the combined method for the full 30 million tokens on three seeds. It ended at 1.763 to 1.769, against 1.917 to 1.920 for AdamW. It was stopped early, not worse.

## Looking for a new step rule

Half the time is a good result, but every part of that recipe was already published. I wanted to find something of my own. Rounds 8 to 15 are that search.

### A measurement first

Before guessing, I measured. At the end of a training run I recorded what each hidden matrix receives as input. The inputs do not fill the space evenly. In the early layers a single direction holds 40% to 50% of all the input energy.

That matters for Muon. Muon makes the update matrix stretch every direction equally. But the layer's output changes by the update times the input. If the inputs crowd into a few directions, an "even" update still moves the output unevenly. A step that knows the input shape should do better. My one-step estimate said by a factor of 1.5 to 1.9.

### The data-aware step

Think of a road crew with a fixed budget. Muon spends the same on every road. A crew that counts the traffic spends less on roads that are already busy and well served, and more on quiet ones.

$$
C = \text{average of } x\,x^{\top} \qquad P = \left( \frac{C}{c} + \lambda I \right)^{-1} \qquad \Delta W = \mathrm{orth}(M\,P)
$$

$$x$$ is one input vector to the layer, and $$C$$ averages $$x x^{\top}$$ over a batch. So $$C$$ records how much input energy lies along each direction. $$c$$ is the mean of its diagonal, which scales $$C$$ to an average of 1. $$\lambda = 0.1$$ keeps the inverse from blowing up in empty directions. $$\mathrm{orth}$$ is the same orthogonalization as before, now applied to the momentum times $$P$$. This form is the published Newton-Muon step.

By hand, with two input directions where the first carries four times the energy: $$C/c = \mathrm{diag}(1.6,\ 0.4)$$. Then $$P = \mathrm{diag}(1/1.7,\ 1/0.5) = \mathrm{diag}(0.59,\ 2.0)$$. The busy direction is turned down and the quiet one is turned up before the step is evened out.

The smallest layer that has the problem shows why this helps. Give a layer one output and a squared error. Its gradient is then the change you want times $$C$$. So the gradient leans towards the busy inputs, whether or not the change is needed there. With one output, Muon can only fix the length of the step, so the lean stays. Multiplying by $$P$$ takes almost all of it out, since $$P$$ is close to the inverse of $$C/c$$.

<figure class="scene3d"><div class="scene3d-box" data-scene="inputs"></div><figcaption>A toy layer with three inputs and one output. The cloud is its inputs, stretched along one busy direction. Muon leans towards the cloud, and the data-aware step turns back to the change that is wanted. With even inputs the two steps are the same.</figcaption></figure>

I screened two forms of this step and a control on one seed of the 17.4M model. The control used a matrix $$P$$ rotated at random, so it had the right strengths in the wrong directions. The base needed 8.52M tokens. The Newton form above needed 8.04M. A second form, which applies $$P$$ on both sides of the orthogonalization, needed 8.86M, and the rotated control needed 9.02M. Only the Newton form went forward.

My own part was making it cheap. The published step needs a matrix decomposition for every layer. I replaced it by one plain 32-bit matrix inverse on a sample of 4,096 positions, refreshed every 20 steps. The cheap form kept the full gain.

<figure class="fig"><svg viewBox="0 0 760 300" role="img" aria-label="The data-aware step saves 2.3, 7.1 and 6.8 percent of tokens at the three sizes, and 0, 4.0 and 2.2 percent of seconds."><line class="grid" x1="80.0" y1="240.0" x2="700.0" y2="240.0"/><text class="t-tick" x="72.0" y="244.0" text-anchor="end">0%</text><line class="grid" x1="80.0" y1="202.0" x2="700.0" y2="202.0"/><text class="t-tick" x="72.0" y="206.0" text-anchor="end">2%</text><line class="grid" x1="80.0" y1="164.0" x2="700.0" y2="164.0"/><text class="t-tick" x="72.0" y="168.0" text-anchor="end">4%</text><line class="grid" x1="80.0" y1="126.0" x2="700.0" y2="126.0"/><text class="t-tick" x="72.0" y="130.0" text-anchor="end">6%</text><line class="grid" x1="80.0" y1="88.0" x2="700.0" y2="88.0"/><text class="t-tick" x="72.0" y="92.0" text-anchor="end">8%</text><line class="grid" x1="80.0" y1="50.0" x2="700.0" y2="50.0"/><text class="t-tick" x="72.0" y="54.0" text-anchor="end">10%</text><text class="t-tick" x="72.0" y="36.0" text-anchor="start">saved against the combined method</text><rect class="s2" x="130.0" y="196.3" width="54.0" height="43.7" rx="3"/><text class="t-val" x="157.0" y="190.3" text-anchor="middle">2.3%</text><rect class="s1" x="192.0" y="240.0" width="54.0" height="0.0" rx="3"/><text class="t-val" x="219.0" y="234.0" text-anchor="middle">0.0%</text><text class="t-tick" x="188.0" y="258.0" text-anchor="middle">6.9M parameters</text><text class="t-tick" x="188.0" y="274.0" text-anchor="middle">3 fresh seeds</text><rect class="s2" x="330.0" y="105.1" width="54.0" height="134.9" rx="3"/><text class="t-val" x="357.0" y="99.1" text-anchor="middle">7.1%</text><rect class="s1" x="392.0" y="164.0" width="54.0" height="76.0" rx="3"/><text class="t-val" x="419.0" y="158.0" text-anchor="middle">4.0%</text><text class="t-tick" x="388.0" y="258.0" text-anchor="middle">17.4M parameters</text><text class="t-tick" x="388.0" y="274.0" text-anchor="middle">5 fresh seeds</text><rect class="s2" x="530.0" y="110.8" width="54.0" height="129.2" rx="3"/><text class="t-val" x="557.0" y="104.8" text-anchor="middle">6.8%</text><rect class="s1" x="592.0" y="198.2" width="54.0" height="41.8" rx="3"/><text class="t-val" x="619.0" y="192.2" text-anchor="middle">2.2%</text><text class="t-tick" x="588.0" y="258.0" text-anchor="middle">64.4M parameters</text><text class="t-tick" x="588.0" y="274.0" text-anchor="middle">3 fresh seeds</text><line class="axis" x1="80.0" y1="240.0" x2="700.0" y2="240.0"/><rect class="s2" x="80.0" y="5.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="98.0" y="16.0" text-anchor="start">tokens to 2.09</text><rect class="s1" x="218.0" y="5.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="236.0" y="16.0" text-anchor="start">seconds to 2.09</text></svg><figcaption>What the data-aware step saves on top of the combined method, at three model sizes. Token savings are real at the two larger sizes. Time savings are smaller, because each step costs more.</figcaption></figure>

At 17.4M it saved 7.1% of tokens on five fresh seeds out of five. At 64.4M it saved 6.8% on three out of three. At 6.9M it saved only 2.3%, which failed the rule I had written. In time it saved 4% and 2% at the two larger sizes.

That is far from the factor of 1.5 my measurement had promised. A one-step estimate says how much better the next step could be. It does not say what happens when every later step also changes.

<figure class="fig"><svg viewBox="0 0 760 146" role="img" aria-label="Of 1,448 ms per step, the forward and backward pass takes 1,223 ms, the Muon step 181 ms, and the data-aware extras 44 ms."><text class="t-title" x="40.0" y="26.0" text-anchor="start">one training step of the 64.4M model with the data-aware step: 1,448 ms</text><rect class="s1" x="40.0" y="44.0" width="572.3" height="46.0" rx="3"/><text class="t-tick" x="327.2" y="110.0" text-anchor="middle">forward and backward pass: 1,223 ms</text><rect class="s2" x="614.3" y="44.0" width="83.0" height="46.0" rx="3"/><rect class="s3" x="699.3" y="44.0" width="8.8" height="46.0" rx="3"/><rect class="s4" x="710.1" y="44.0" width="7.9" height="46.0" rx="3"/><text class="t-tick" x="720.0" y="132.0" text-anchor="end">extra products 23 ms, statistics refresh 21 ms (averaged per step)</text></svg><figcaption>Where the time goes in one training step of the 64.4M model. The forward and backward pass dominates. The data-aware extras add about 3%.</figcaption></figure>

I guessed that the matrix inverse was eating the time, and tested it by refreshing five times less often. The guess was wrong. The run was no faster and its final loss was worse. A direct timing settled it: the extras cost about 3% of a step, half for the refresh and half for the extra matrix products.

### Four ideas that failed

**A rule for paired neurons.** In a Transformer block one matrix writes into a hidden layer and the next reads from it. I tried balancing each neuron's incoming and outgoing update. Result: 8.51M tokens against 8.52M. Nothing.

**A frequency-weighted token table.** Common word pieces get many gradient updates and rare ones get few. I gave the embedding table a Muon-style step weighted by how often each piece appears. The best setting needed 15% more tokens than the base. The plain AdamW rule for embeddings was better at every learning rate I tried.

**An average-direction shortcut.** Since one input direction dominates, I modelled the inputs as that one direction plus an even remainder. That needs no matrix inverse at all. It saved 3.8% of tokens, about half of what the full data-aware step saves.

**The output side.** The data-aware step uses what a layer's inputs look like. The matching other half is what the gradients at its outputs look like. Adding it saved under 1% more and made each run a third slower. Muon's orthogonalization already evens out the output side.

<figure class="fig"><svg viewBox="0 0 760 470" role="img" aria-label="Tokens saved by each change, largest first. Muon in place of AdamW saves 32 percent, a shorter schedule 13 percent, a higher embedding learning rate 11 percent, and most later ideas save less than 1 percent or cost tokens."><text class="t-tick" x="370.0" y="24.0" text-anchor="middle">tokens saved to reach the target (percent)</text><line class="axis" x1="370.0" y1="38.0" x2="370.0" y2="434.0"/><rect class="s1" x="370.0" y="48.0" width="210.6" height="16.0" rx="3"/><text class="t-tick" x="586.6" y="61.0" text-anchor="start">+32.4%  (6.9M, 3 pairs)</text><text class="t-note" x="362.0" y="61.0" text-anchor="end">Muon in place of AdamW</text><rect class="s3" x="370.0" y="74.0" width="82.5" height="16.0" rx="3"/><text class="t-tick" x="458.6" y="87.0" text-anchor="start">+12.7%  (6.9M, seed 0)</text><text class="t-note" x="362.0" y="87.0" text-anchor="end">Shorter schedule (30M to 18M tokens)</text><rect class="s3" x="370.0" y="100.0" width="72.1" height="16.0" rx="3"/><text class="t-tick" x="448.1" y="113.0" text-anchor="start">+11.1%  (6.9M, seed 0)</text><text class="t-note" x="362.0" y="113.0" text-anchor="end">Embedding learning rate 0.003 to 0.02</text><rect class="s1" x="370.0" y="126.0" width="44.9" height="16.0" rx="3"/><text class="t-tick" x="420.9" y="139.0" text-anchor="start">+6.9%  (6.9M, 3 seeds)</text><text class="t-note" x="362.0" y="139.0" text-anchor="end">Average of recent weights</text><rect class="s1" x="370.0" y="152.0" width="46.1" height="16.0" rx="3"/><text class="t-tick" x="422.1" y="165.0" text-anchor="start">+7.1%  (17.4M, 5 pairs)</text><text class="t-note" x="362.0" y="165.0" text-anchor="end">Data-aware step</text><rect class="s1" x="370.0" y="178.0" width="40.3" height="16.0" rx="3"/><text class="t-tick" x="416.3" y="191.0" text-anchor="start">+6.2%  (6.9M, 3 pairs)</text><text class="t-note" x="362.0" y="191.0" text-anchor="end">Row norm</text><rect class="s3" x="370.0" y="204.0" width="24.7" height="16.0" rx="3"/><text class="t-tick" x="400.7" y="217.0" text-anchor="start">+3.8%  (17.4M, seed 0)</text><text class="t-note" x="362.0" y="217.0" text-anchor="end">Average-direction shortcut</text><rect class="s3" x="370.0" y="230.0" width="5.2" height="16.0" rx="3"/><text class="t-tick" x="381.2" y="243.0" text-anchor="start">+0.8%  (17.4M, seed 0)</text><text class="t-note" x="362.0" y="243.0" text-anchor="end">Output side added to the data-aware step</text><rect class="s1" x="370.0" y="256.0" width="1.9" height="16.0" rx="3"/><text class="t-tick" x="377.9" y="269.0" text-anchor="start">+0.3%  (6.9M, 3 pairs)</text><text class="t-note" x="362.0" y="269.0" text-anchor="end">Polar Express on the tuned base</text><rect class="s3" x="370.0" y="282.0" width="0.7" height="16.0" rx="3"/><text class="t-tick" x="376.6" y="295.0" text-anchor="start">+0.1%  (17.4M, seed 0)</text><text class="t-note" x="362.0" y="295.0" text-anchor="end">Paired-neuron rule</text><rect class="s3" x="368.1" y="308.0" width="1.9" height="16.0" rx="3"/><text class="t-tick" x="376.0" y="321.0" text-anchor="start">-0.3%  (6.9M, seed 0)</text><text class="t-note" x="360.1" y="321.0" text-anchor="end">Cautious weight decay</text><rect class="s1" x="368.1" y="334.0" width="1.9" height="16.0" rx="3"/><text class="t-tick" x="376.0" y="347.0" text-anchor="start">-0.3%  (6.9M, 3 pairs)</text><text class="t-note" x="360.1" y="347.0" text-anchor="end">Separate LayerNorm rate</text><rect class="s3" x="351.8" y="360.0" width="18.2" height="16.0" rx="3"/><text class="t-tick" x="376.0" y="373.0" text-anchor="start">-2.8%  (6.9M, seed 0)</text><text class="t-note" x="343.8" y="373.0" text-anchor="end">Linear decay to zero</text><rect class="s3" x="340.1" y="386.0" width="29.9" height="16.0" rx="3"/><text class="t-tick" x="376.0" y="399.0" text-anchor="start">-4.6%  (6.9M, seed 0)</text><text class="t-note" x="332.1" y="399.0" text-anchor="end">Fixed norm at the same rate</text><rect class="s3" x="272.5" y="412.0" width="97.5" height="16.0" rx="3"/><text class="t-tick" x="376.0" y="425.0" text-anchor="start">-15.0%  (17.4M, seed 0)</text><text class="t-note" x="264.5" y="425.0" text-anchor="end">Frequency-weighted token table</text><rect class="s1" x="20.0" y="445.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="38.0" y="456.0" text-anchor="start">confirmed on fresh seeds</text><rect class="s3" x="228.0" y="445.0" width="12.0" height="12.0" rx="2"/><text class="t-tick" x="246.0" y="456.0" text-anchor="start">one-seed screen</text></svg><figcaption>What each change was worth, in tokens saved to reach the target. The legend separates changes confirmed on fresh seeds from one-seed screens, which are only hints. Changes are measured against the best recipe at the time, at the size shown.</figcaption></figure>

## A result that was too good

After eight rounds on the step direction I changed the axis. Every run had used 64 sequences per step, and I had never tuned that. Muon's step size does not depend on how large the gradient is, so a very exact gradient may be wasted.

The first screen looked like the best result of the week. A batch of 16 reached the target with 25% fewer tokens. Then a batch of 8 came back with 52% fewer, and a final loss far below anything before.

That was too good, so I checked the measuring code before the idea. My validation function scored "40 batches" of the training batch size. A run trained with a batch of 8 was graded on 320 validation windows. A run with 64 was graded on 2,560. The runs had sat different, smaller exams.

> [!WARNING] Check the ruler before the result
> When a number looks surprisingly good, the first suspect is the measurement. Here the validation set changed size with a training setting. All earlier rounds used the same batch size on both sides, so they were not affected.

I fixed the validation set at 2,560 windows for every run and ran the batch-size rounds again.

The corrected screen is far more modest. It used the 17.4M model on one seed. The combined method kept its 12 million token schedule and tuned AdamW its 30 million token schedule.

| Sequences per step | Combined method, tokens to 2.09 | Tuned AdamW, tokens to 2.09 |
|---|---|---|
| 64 (used everywhere else) | 8.52M | 16.93M |
| 32 | 7.57M | 15.74M |
| 16 | 8.26M | 16.74M |
| 8 | 11.18M | not run |

Halving the batch to 32 saves 11% of tokens for the combined method and 7% for AdamW. Going smaller gives the gain back for both. For the combined method a batch of 8 is much worse than 64. The comparison between the two optimizers hardly moves. The token ratio is 0.50 at a batch of 64 and 0.48 at a batch of 32.

So a batch of 32 is a better setting for both optimizers on this model, and it is not a finding about Muon. It is one seed, which makes it a hint. The 52% that started this section was never real.

## What the log taught me

> [!TAKEAWAYS]
> - On this benchmark a Muon-based recipe reaches the target in about half the time of tuned AdamW, at 6.9, 17.4 and 64.4 million parameters.
> - The optimizer swap gave the largest single gain, 32% of tokens. The next two were a shorter schedule (13%) and one untuned learning rate (11%).
> - A weight average saved 7% and row norm 4% to 6%, on fresh seeds and on a sealed test set.
> - The data-aware step saved 7% of tokens at the two larger sizes, and 2% to 4% of time.
> - Eight other ideas saved under 1% or cost tokens.
> - A gain measured on an untuned base can vanish on a tuned one. Polar Express went from 1.4% to 0.3%.
> - A one-step estimate of a gain can be many times larger than the gain over a whole run.
> - Whole-run times on a laptop are not evidence. Interleaved pairs and token counts are.
> - Write the pass rule before the run, and keep the failures in the log.

Every claim here is about these three models, this data set and this laptop. The largest model has 64 million parameters and trains for under one pass over the data. Nothing in this log says what happens at a billion parameters, with longer training, or on other hardware.

## Reproduce it

The code is in the repository under `code/optimizer-lab/`: the model, the training loop, both optimizers and the analysis script. The three commands below prepare the data, run the tuned AdamW baseline and run the combined method at the middle size.

```bash
python prepare_data.py

python train.py --name adamw --optimizer adamw --lr 0.002 --weight-decay 0.1 \
  --tokens 30e6 --n-evals 60 --n-layer 8 --n-head 6 --n-embd 384 --ema 0.99 --seed 33 --data-seed 33

python train.py --name combined --optimizer muon --lr 0.01 --aux-lr 0.02 --row-norm \
  --tokens 12e6 --n-evals 24 --n-layer 8 --n-head 6 --n-embd 384 --ema 0.99 --seed 33 --data-seed 33

python analyze.py --target 2.09
```

Add `--input-rule newton --input-damp 0.1 --input-sub 4096 --lr 0.02` to the second command for the data-aware step.

## References

**Papers**

1. Kingma, Ba. [*Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980). 2014.
2. Loshchilov, Hutter. [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101). 2017.
3. Eldan, Li. [*TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*](https://arxiv.org/abs/2305.07759). 2023.
4. Li, Liu, Liang and others. [*NorMuon: Making Muon more efficient and scalable*](https://arxiv.org/abs/2510.05491). 2025.
5. Amsel, Persson, Musco and others. [*The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm*](https://arxiv.org/abs/2505.16932). 2025.
6. Du, Su. [*The Newton-Muon Optimizer*](https://arxiv.org/abs/2604.01472). 2026.
7. Wen, Dang, Lyu and others. [*Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization*](https://arxiv.org/abs/2606.16899). 2026.
8. Bergsma, Dey, Gosal and others. [*Straight to Zero: Why Linearly Decaying the Learning Rate to Zero Works Best for LLMs*](https://arxiv.org/abs/2502.15938). 2025.
9. Chen, Li, Liang and others. [*Cautious Weight Decay*](https://arxiv.org/abs/2510.12402). 2025.

**Posts and code**

10. Keller Jordan. [*Muon: An optimizer for hidden layers in neural networks*](https://kellerjordan.github.io/posts/muon/).
11. [Muon reference implementation](https://github.com/KellerJordan/Muon).
12. [TinyStories data set](https://huggingface.co/datasets/roneneldan/TinyStories).
