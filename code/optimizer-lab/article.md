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

{{SCENE:race|A real race on the 17.4M model, seed 33: tuned AdamW against the best recipe of this log, which the sections below build up part by part. Both start from a loss of 9.06, and the picture shows the part below 3.}}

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

{{SCENE:adamw|A toy loss with two weights. Both walkers start at the same point and take 60 steps. Watch the dots: gradient descent takes long steps across the valley and tiny ones along it. AdamW takes steps of about the same length in both.}}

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

{{FIG:ortho|Orthogonalization by hand. The momentum matrix pushes along three directions with strengths 3, 1 and 0.2. Muon keeps the directions and makes every strength 1, so rare directions learn as fast as common ones.}}

Computing $$U$$ and $$V$$ exactly is slow. Muon instead applies a fixed polynomial to the matrix five times, a method called Newton-Schulz iteration. I checked what that produces on random matrices: the stretch factors land between 0.68 and 1.13, not exactly at 1. That is close enough to work.

The scene below runs those five steps on a 3 × 3 matrix. Think of the matrix as a machine that takes in a ball of vectors and gives back a stretched one. The long, flat shape is the momentum. Each step rounds it out, and the three coloured directions never turn.

{{SCENE:muon|The hand example again, with stretches 3, 1 and 0.2 along three tilted directions. The five steps bring every stretch close to 1. The wire shape keeps the outline of the momentum they started from.}}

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

{{SCENE:average|A toy bowl. The weights take steps of fixed length with noisy gradients, so they never settle at the bottom. Their average can. With d = 0.9 it still shakes. With d = 0.99 it is calm but takes longer to arrive.}}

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

{{FIG:sizes|Cost of the combined method relative to tuned AdamW, to reach validation loss 2.09. Each bar is the mean over interleaved pairs on fresh seeds. Both sides are scored on averaged weights.}}

| Model size | Seconds ratio | Tokens ratio | Pairs faster |
|---|---|---|---|
| 6.9M | 0.499 | 0.487 | 3 of 3 |
| 17.4M | 0.536 | 0.500 | 5 of 5 |
| 64.4M | 0.542 | 0.480 | 3 of 3 |

The combined method reaches the target in about half the time at all three sizes. The seconds ratio is a little worse than the tokens ratio, because each combined step costs 6% to 8% more time.

{{FIG:curves|Validation loss on the 17.4M model, seed 33. The combined method crosses the target near 8.5 million tokens and AdamW near 17 million. When both train for 30 million tokens, the combined method also ends lower.}}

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

{{SCENE:inputs|A toy layer with three inputs and one output. The cloud is its inputs, stretched along one busy direction. Muon leans towards the cloud, and the data-aware step turns back to the change that is wanted. With even inputs the two steps are the same.}}

I screened two forms of this step and a control on one seed of the 17.4M model. The control used a matrix $$P$$ rotated at random, so it had the right strengths in the wrong directions. The base needed 8.52M tokens. The Newton form above needed 8.04M. A second form, which applies $$P$$ on both sides of the orthogonalization, needed 8.86M, and the rotated control needed 9.02M. Only the Newton form went forward.

My own part was making it cheap. The published step needs a matrix decomposition for every layer. I replaced it by one plain 32-bit matrix inverse on a sample of 4,096 positions, refreshed every 20 steps. The cheap form kept the full gain.

{{FIG:dataaware|What the data-aware step saves on top of the combined method, at three model sizes. Token savings are real at the two larger sizes. Time savings are smaller, because each step costs more.}}

At 17.4M it saved 7.1% of tokens on five fresh seeds out of five. At 64.4M it saved 6.8% on three out of three. At 6.9M it saved only 2.3%, which failed the rule I had written. In time it saved 4% and 2% at the two larger sizes.

That is far from the factor of 1.5 my measurement had promised. A one-step estimate says how much better the next step could be. It does not say what happens when every later step also changes.

{{FIG:steptime|Where the time goes in one training step of the 64.4M model. The forward and backward pass dominates. The data-aware extras add about 3%.}}

I guessed that the matrix inverse was eating the time, and tested it by refreshing five times less often. The guess was wrong. The run was no faster and its final loss was worse. A direct timing settled it: the extras cost about 3% of a step, half for the refresh and half for the extra matrix products.

### Four ideas that failed

**A rule for paired neurons.** In a Transformer block one matrix writes into a hidden layer and the next reads from it. I tried balancing each neuron's incoming and outgoing update. Result: 8.51M tokens against 8.52M. Nothing.

**A frequency-weighted token table.** Common word pieces get many gradient updates and rare ones get few. I gave the embedding table a Muon-style step weighted by how often each piece appears. The best setting needed 15% more tokens than the base. The plain AdamW rule for embeddings was better at every learning rate I tried.

**An average-direction shortcut.** Since one input direction dominates, I modelled the inputs as that one direction plus an even remainder. That needs no matrix inverse at all. It saved 3.8% of tokens, about half of what the full data-aware step saves.

**The output side.** The data-aware step uses what a layer's inputs look like. The matching other half is what the gradients at its outputs look like. Adding it saved under 1% more and made each run a third slower. Muon's orthogonalization already evens out the output side.

{{FIG:ladder|What each change was worth, in tokens saved to reach the target. The legend separates changes confirmed on fresh seeds from one-seed screens, which are only hints. Changes are measured against the best recipe at the time, at the size shown.}}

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
