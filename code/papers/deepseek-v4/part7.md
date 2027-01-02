---
title: "Muon: Let Every Direction Be Heard"
description: "The optimizer behind DeepSeek-V4, step by step: why a few directions drown the others, how ten small steps bring them close together, and a race against AdamW on a small model."
part: 7
covers: "§2.4, Algorithm 1, equation 28, §3.4.1"
date: 2027-01-01
tags: [deepseek, optimizer, muon, training, llm]
---

A choir practises a new song. Two singers are very loud, and the others are hardly heard. The conductor raises a hand, and everybody sings about equally loud. Now you can hear the whole chord.

Training a model has the same problem. After each step, we know how the weights should change. But in this change, a few directions are very loud and most are almost silent.

**Muon** is the conductor.

{{FIG:rk7_choir|The raw change comes from this step and earlier ones. It has a few strong directions. Muon makes most of them about equally strong, and keeps what they are.}}

## Why V4 changed its optimizer {§2.4}

> [!DEFINITION] Gradient and optimizer
> The **gradient** is the slope of the error for each weight. If the slope is positive, a slightly smaller weight lowers the error. If it is negative, a slightly larger one does. The **optimizer** is the rule that turns gradients into changes.

> [!PAPER] · §2.4 · page 14
> [![Why V4 uses Muon](/img/papers/deepseek-v4/p7-why.png)](/img/papers/deepseek-v4/p7-why.png)
>
> **What it says:** V4 uses Muon for most of the model "due to its faster convergence and improved training stability".
>
> **What it means:**
>
> "Faster convergence" means that the error falls in fewer steps. The paper states this, but shows no curve that compares the two for V4. We try it on a small model below.

V3 was trained with **AdamW**, the usual choice. AdamW looks at each weight alone. It keeps two running averages: one of the gradient, and one of its square. Both start at 0, so it first corrects them for that. Then it divides the first by the root of the second, plus a tiny constant. So each weight gets a step size that fits its own history.

Muon looks at a whole matrix at once. Why should that matter? Because a matrix is more than a list of numbers.

## What a matrix does

A square matrix does three simple things: it turns, it stretches, and it turns again. (A turn may also include a mirror.) In symbols:

$$
M = U \, \Sigma \, V^T
$$

| Symbol | Meaning |
|---|---|
| $$U, V$$ | the two turns. Their columns have length 1 and stand at right angles |
| $$V^T$$ | the **transpose** of $$V$$: rows and columns change places |
| $$\Sigma$$ | the stretches, one for each direction |

The stretches are called **singular values**. They tell how loud each direction is. This way of writing a matrix is the singular value decomposition, or SVD.

{{FIG:rk7_stretch|A matrix turns a circle of radius 1 into an ellipse. The longest and the shortest distance from its centre to the edge are the singular values. Muon brings them close to 1.}}

Muon wants $$U V^T$$: the same turns, with all stretches equal to 1. If the matrix is square, the result is called **orthogonal**. Most matrices in a model are not square. For $$n$$ rows and $$m$$ columns there are only $$r = \min(n, m)$$ stretches, and the result is called semi-orthogonal.

We use the short form of the SVD: $$U$$ is $$n \times r$$, $$\Sigma$$ is $$r \times r$$ and $$V$$ is $$m \times r$$. If the matrix is wider than it is tall, $$V^T$$ does more than turn. It keeps only $$r$$ directions of the input. Some of them may have a stretch of 0, and these add nothing.

## The algorithm {§Algorithm 1}

> [!PAPER] · Algorithm 1 · page 14
> [![Muon in nine lines](/img/papers/deepseek-v4/p7-algorithm.png)](/img/papers/deepseek-v4/p7-algorithm.png)
>
> **What it says:** "Muon Optimizer for DeepSeek-V4", in nine lines. The heart is line 5, "HybridNewtonSchulz".
>
> **What it means:**
>
> Lines 3 and 4 collect gradients. Line 5 brings most directions to about the same strength. Line 6 sets the size, and line 7 changes the weights.

{{FIG:flow|The five steps of Algorithm 1. The blue one is the heart of Muon. The one after it gives the result a size that fits the settings of AdamW.}}

$$
M_t = \mu M_{t-1} + G_t, \qquad
O'_t = \text{NS}(\mu M_t + G_t), \qquad
O_t = O'_t \cdot \sqrt{\max(n, m)} \cdot \gamma
$$

$$
W_t = W_{t-1} (1 - \eta \lambda) - \eta \, O_t
$$

| Symbol | Meaning | V4 uses |
|---|---|---|
| $$G_t$$ | the gradient of this step | |
| $$M_t$$ | a memory of the last gradients, called momentum | |
| $$O'_t, O_t$$ | the change after line 5, and after line 6 | |
| $$W_t$$ | the weights after this step | |
| $$\mu$$ | how much of the memory is kept | 0.95 |
| $$\text{NS}$$ | the ten small steps that bring most strengths close to 1 | |
| $$n, m$$ | rows and columns of the matrix | |
| $$\gamma$$ | the typical size of an entry of $$O_t$$ | 0.18 |
| $$\lambda$$ | weight decay: each step also shrinks the weights a little | 0.1 |
| $$\eta$$ | the learning rate | at most 0.00027 for Flash |

**Line 4 by hand.** The memory holds 2 and the new gradient is 1. Then $$M = 0.95 \times 2 + 1 = 2.9$$. Line 5 looks one step ahead and uses $$0.95 \times 2.9 + 1 = 3.755$$. This is the "Nesterov trick".

**Line 6 by hand.** Why the root? The larger an orthogonal matrix is, the smaller are its entries. Take 2 rows and 2 columns, with 1 on the diagonal and 0 elsewhere. The average square is $$2/4 = 0.5$$, so a typical entry is $$\sqrt{0.5} = 0.707$$. That is $$1/\sqrt{2}$$.

If all stretches are exactly 1, a typical entry is $$1/\sqrt{\max(n, m)}$$. Multiply by the root, and it is 1 for every size. Multiply by 0.18, and it is 0.18. The ten steps are not exact, and a stretch of 0 stays 0. So it is close to 0.18 if nearly all stretches come close to 1.

Then line 7 multiplies by the learning rate. At the highest rate of Flash, this moves a typical weight by only $$0.00027 \times 0.18 \approx 0.00005$$. Weight decay comes on top. The paper gives the reason for line 6: this way the settings of AdamW can be used again.

## Ten steps toward equal directions {§2.4}

An exact SVD is slow on a GPU. Multiplying matrices is fast. Is there a way with multiplications only?

> [!PAPER] · §2.4 · page 14
> [![Equation 28, the hybrid Newton-Schulz steps](/img/papers/deepseek-v4/p7-schulz.png)](/img/papers/deepseek-v4/p7-schulz.png)
>
> **What it says:** the steps "approximately orthogonalize" the matrix. The first 8 "drive rapid convergence", and the last 2 "stabilize the singular values precisely at 1".
>
> **What it means:**
>
> Two sets of numbers are used, one after the other. The first lifts quiet values quickly. The second brings values near 1 much closer to 1. Extremely quiet values can stay small, as we will see.

Equation 28 is one of these small steps. Be careful: $$t$$ counted the training steps, and $$k$$ now counts the ten small steps inside one of them. Line 5 starts with the matrix $$\mu M_t + G_t$$, divided by its size. That is $$M_0$$ here, and $$M_{10}$$ is the result $$O'_t$$.

$$
M_k = a M_{k-1} + b (M_{k-1} M_{k-1}^T) M_{k-1} + c (M_{k-1} M_{k-1}^T)^2 M_{k-1}
$$

It looks heavy, but it does something simple. Put $$M = U \Sigma V^T$$ into it. The transpose turns back, so $$V^T V$$ and $$U^T U$$ do nothing at all:

$$
M M^T M = U \Sigma (V^T V) \Sigma (U^T U) \Sigma V^T = U \Sigma^3 V^T
$$

In the last term of equation 28 it is $$U \Sigma^5 V^T$$. So the turns stay, and each singular value $$s$$ changes alone:

$$
s_{\text{new}} = a s + b s^3 + c s^5
$$

Now we can follow one value with a pocket calculator. The fast numbers are $$(3.4445, -4.7750, 2.0315)$$. Start with a quiet direction, $$s = 0.1$$:

- First step: $$0.34445 - 0.00478 + 0.00002 = 0.3397$$.
- Second step: $$0.992$$.

Very close to 0, each fast step multiplies a value by about 3.44. If it stayed tiny for 8 steps, that would be a factor of almost 20,000. The growth slows down as the value comes up, as you just saw. After all ten steps, with the two calm ones below, even a start of 0.0001 ends at about 1.002. But a start of 0.000001 reaches only 0.08, and an exact 0 stays 0.

But the fast numbers never rest. At $$s = 1$$ they give $$3.4445 - 4.775 + 2.0315 = 0.701$$. So the values go on jumping between about 0.7 and 1.2. The calm numbers $$(2, -1.5, 0.5)$$ give $$2 - 1.5 + 0.5 = 1$$. Once at 1, a value stays there.

They also pull the neighbours in: 0.7 becomes 0.970, and then 1.000. Why so quickly? The slope of the curve at 1 is $$2 - 4.5 + 2.5 = 0$$. So a small error is almost wiped out.

Now take three directions at once, and look at the matrix as a shape:

{{SCENE:pp_v4_even|A matrix turns a ball into a stretched shape. Ten steps make three very different directions equal. Try ten fast or ten calm steps, and see why V4 uses both kinds.}}

{{FIG:steps|Three directions with very different strength. The 8 fast steps bring them up, and the 2 calm steps finish the work.}}

> [!NOTE]
> Before the first step, the matrix is divided by its total size, the root of the sum of all squares. No singular value can be larger than that. So all values start between 0 and 1. If every entry is 0, there is nothing to divide by, and our code returns 0.

### On a real gradient

We took the gradient of one matrix of Qwen2.5-0.5B and ran the ten steps:

[![Terminal: singular values of a real gradient before and after the steps](/img/papers/deepseek-v4/v4_part7_schulz-run.png)](/img/papers/deepseek-v4/v4_part7_schulz-run.png)

At the start, the loudest direction has a strength of 0.564, and the middle one only 0.0107. That is about 50 times less. These are our two loud singers and the quiet rest.

After the 8 fast steps, the values lie between about 0.682 and 1.134, and only 2% are within 1% of 1. The 2 calm steps bring all of them there. With ten fast steps and no calm ones, only 0.8% arrive. So the calm steps are needed.

Are the fast ones needed too? Not here: ten calm steps also bring every value within 1% of 1. But nine would leave 6% of them outside. A calm step almost doubles a very quiet value, but it slows down on the way to 1. Our quietest value starts at 0.0022, and nine calm steps lift it only to 0.85.

Take a quieter direction that starts at 0.001. Ten calm steps lift it to only 0.81, but 8 fast and 2 calm ones reach 1.00. So the fast steps help the very quiet directions.

The line with 16 bits uses rougher numbers for the same 8 + 2 steps. The largest error is still only about 0.31%. That fits what the paper says about 16 bits, as you will see below.

## Who gets Muon, and who does not {§2.4}

> [!PAPER] · §2.4 · page 14
> [![Which parts stay with AdamW](/img/papers/deepseek-v4/p7-who.png)](/img/papers/deepseek-v4/p7-who.png)
>
> **What it says:** AdamW stays for the embedding, the prediction head, the "static biases and gating factors" of mHC and the RMSNorm weights. "All other modules are updated with Muon."
>
> **What it means:**
>
> Muon needs a matrix that really acts as a matrix. A norm has only a list of factors. And the embedding is a table: its gradient fills only the rows of the tokens that appeared. In mHC, AdamW gets the static biases, which do not depend on the input, and the gating factors, which scale the part that does. You met both in [Part 3](part-3-safer-shortcuts.md).

The paper does not explain the choice. The reason in the box above is ours, and it is the usual one.

> [!PAPER] · §2.4 · page 14
> [![No clipping of questions and keys](/img/papers/deepseek-v4/p7-clip.png)](/img/papers/deepseek-v4/p7-clip.png)
>
> **What it says:** because V4 can "directly apply RMSNorm on the attention queries and KV entries", it does "not employ the QK-Clip technique".
>
> **What it means:**
>
> The team of [Kimi K2](https://arxiv.org/abs/2507.20534) saw the matches in attention explode with Muon. Their QK-Clip makes the weights for questions and keys smaller after a step, if the matches got too large. V4 does not need this. Its questions and cards are brought to a normal size anyway, as you saw in [Part 5](part-5-heavily-compressed-attention.md).

## The race on a small model

We trained a small language model with 4 layers on WikiText-2, a set of Wikipedia articles. It predicts the next byte, and a plain English letter is one byte.

There were two setups, built like the paper's. In the first, AdamW changes everything. In the second, Muon changes the matrices inside the layers, and AdamW the rest, with a fixed peak rate of 0.003. In both setups, all rates rise at the start and fall in the second half. For each setup we tried four peak rates. Then the best one ran three times with new random starts:

[![Terminal: the loss of AdamW and Muon during training](/img/papers/deepseek-v4/v4_part7_train-run.png)](/img/papers/deepseek-v4/v4_part7_train-run.png)

{{FIG:train|The same model, the same data and the same number of steps. "Muon" means Muon inside the layers and AdamW for the rest. Lower is better.}}

After 600 steps, the setup with Muon reached an average loss of 1.549, and AdamW alone 1.722. All three Muon runs were better than all three AdamW runs. At 400 steps, Muon was already below the final loss of AdamW.

One detail is in favour of AdamW: its best learning rate lies in the middle of our list. For Muon the lowest one was the best, so an even lower one might do better still.

> [!WARNING] What this test does not show
> This model has under two million weights and trained for 600 steps. V4-Pro has 1.6 trillion and saw 33 trillion tokens. Our test also counts steps, not time: a Muon step needs more work than an AdamW step.
>
> Four learning rates are few. We chose them on the same piece of text that gives the final losses, so both losses may look a little too good. And the two setups differ in their learning rates too, so not all of the gap must come from Muon itself.

## When the model does not fit on one GPU {§3.4.1}

Muon has one practical problem. AdamW works number by number, so you can cut a matrix anywhere and give the pieces to different GPUs. Muon needs the whole matrix.

> [!PAPER] · §3.4.1 · pages 19 and 20
> [![Muon and the split of the work](/img/papers/deepseek-v4/p7-zero.png)](/img/papers/deepseek-v4/p7-zero.png)
>
> [![The end of the sentence, on the next page](/img/papers/deepseek-v4/p7-zero2.png)](/img/papers/deepseek-v4/p7-zero2.png)
>
> **What it says:** Muon "requires the full gradient matrix". V4 uses a "knapsack algorithm" to spread whole matrices over the GPUs. For the matrices outside the experts, the empty space "typically incurs less than 10% memory overhead in our setup".
>
> **What it means:**
>
> ZeRO is the usual way to split the memory of an optimizer over many GPUs. Here it may only move whole matrices, like boxes into vans. The boxes should fill all vans about equally. In this setup, each GPU updates at most five such matrices. If training runs more copies of the model side by side than this plan covers, the extra groups compute the same Muon updates again. That costs computing but saves memory.

{{FIG:rk7_bins|Five matrices, two GPUs. With a good packing both hold the same, and nothing is cut.}}

The experts are easier. There are so many, all of the same size, that they can be dealt out like cards.

> [!PAPER] · §3.4.1 · page 20
> [![16-bit gradients](/img/papers/deepseek-v4/p7-bf16.png)](/img/papers/deepseek-v4/p7-bf16.png)
>
> **What it says:** the steps "remain stable when computed with BF16 matrix multiplications". So the gradients of the experts are sent in BF16, "halving the communication volume".
>
> **What it means:**
>
> Numbers with 16 bits are rough. BF16 has no exact 0.3. Its neighbours are 0.298828125 and 0.30078125. So V4 rounds by chance.
>
> The value 0.3 lies 60% of the way up, so it goes up with a chance of 60% and down with 40%. One value is then slightly wrong, but the errors cancel on average. And the final sum is done with 32 bits.

> [!TIP] Try it yourself
> Use the calm numbers on $$s = 0.9$$. What comes out?

<details><summary>The answer</summary>

$$2 \times 0.9 - 1.5 \times 0.729 + 0.5 \times 0.59049 = 1.8 - 1.0935 + 0.2952 = 1.0017$$. The error fell from 0.1 to less than 0.002.

</details>

> [!TAKEAWAYS]
> - Muon mixes the gradient with momentum. This mix has a few loud directions. Muon keeps the directions and brings their strengths close to 1, except for extremely quiet ones.
> - It does this with ten steps of plain multiplication: 8 fast ones and 2 calm ones.
> - Each step changes only the singular values, with $$a s + b s^3 + c s^5$$.
> - The result is scaled to a typical size of about 0.18, before the learning rate. So the settings of AdamW can be used again.
> - The first and last table, the norms, and the static biases and gating factors of mHC stay with AdamW. On many GPUs, whole matrices are packed like boxes.

## Check yourself

<details><summary>What do the ten small steps keep from their input, and what do they change?</summary>

The input is the gradient mixed with the momentum. The steps keep its directions, the two turns. They change how strong each direction is, and bring most strengths close to 1. Extremely quiet ones can stay small, and 0 stays 0.

</details>

<details><summary>Why not use the fast numbers for all ten steps?</summary>

They never settle. At 1 they give 0.701, so the values keep jumping between about 0.7 and 1.2.

</details>

<details><summary>Why can AdamW be split over GPUs more easily than Muon?</summary>

AdamW treats each number alone, so a matrix can be cut anywhere. Muon multiplies the matrix with its own transpose, and needs all of it.

</details>

The rule for learning is ready. Now it has to run on many chips without waiting. [Part 8](part-8-the-engine-room.md) goes down to the engine room.

## The page on one map

{{MAP:part-7-the-muon-optimizer}}

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [Muon at large scale, the paper V4 follows](https://arxiv.org/abs/2502.16982) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)
