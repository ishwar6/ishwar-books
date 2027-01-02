---
title: "How DeepSeek-V3 Was Trained on 2,048 GPUs"
description: "How DeepSeek-V3 was trained: 14.8T tokens on 2,048 GPUs, a schedule that hides network time, 8-bit numbers, and what the $5.576M covers."
date: 2026-11-10
tags: [deepseek, training, fp8, parallelism, llm]
series: "DeepSeek, From the Ground Up"
series_part: 3
motif: grid
accent: "#5b9cf5"
---

In December 2024, one small table in a technical report went round the world. It says that the full training of DeepSeek-V3 took **2.788 million GPU hours**. At $2 per hour, that is **$5.576M**. Headlines made it "the $6 million model".

The table is correct, and it is easy to misread. It counts one run on **2,048 GPUs** that read **14.8 trillion tokens** in less than two months. It does not count the years of work that made that run possible.

[The page on the V3 architecture](deepseek-2-the-v3-architecture.md) took the model apart: 671B parameters, of which 37B work on each token. This page is about the run that trained it. First we work out the bill by hand and test it against the laws of arithmetic. Then we follow the run itself: the data, the learning rate and the stretch to long inputs.

Three more pages finish the story. [The cluster and DualPipe](deepseek-dualpipe-and-the-training-cluster.md) shows how 2,048 GPUs shared one model. [FP8 numbers](deepseek-fp8-training.md) shows what one byte can hold. [FP8 sums](deepseek-fp8-sums-and-mixed-precision.md) shows how to add such numbers up, and what stays in a wider format.

{{SK:d3_map|The path of this page. The first two stops are about the number in the headlines. The next three follow the run from the data to a 128K-token window. The three boxes at the bottom are the pages that come after this one.}}

> [!TIP] The whole idea in one minute
> V3 was pre-trained on **14.8T tokens** on **2,048 NVIDIA H800** GPUs. The H800 is a version of the H100 with slower links between GPUs. The run took **2.788M GPU hours**. The $5.576M is that number times an assumed rental price of $2. It leaves out research and test runs, and it does not say what DeepSeek really spent on machines, people and data.
>
> Three ideas kept the run small. DeepSeek cut the model into **16 pipeline stages** and spread the experts of each layer over **64 GPUs**. It never split one matrix across GPUs. A schedule called **DualPipe** lets the GPU compute while the network moves data. And most matrix products ran in **FP8**, an 8-bit number format, with one scale for each small group of numbers.

{{FIG:timeline|The whole training of DeepSeek-V3. Pre-training on 4K-token sequences takes 95.6% of the GPU hours. Two short phases then stretch the context to 32K and 128K tokens, and post-training takes only 5K GPU hours.}}

Pre-training is next-token prediction with a cross-entropy loss. The [training overview](how-models-are-trained-today.md) on this site walks through that loop, so this page does not repeat it.

## The bill, worked by hand

> [!DEFINITION] GPU hour
> One GPU that runs for one hour. It is a unit of work, like a person-day. Eight GPUs that run for three hours use 8 × 3 = 24 GPU hours. So do 24 GPUs that run for one hour.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · Table 1 and §1 · page 5
> [![Table 1: training costs in H800 GPU hours, pre-training 2664K, context extension 119K, post-training 5K, total 2788K, and in USD 5.328M, 0.238M, 0.01M and 5.576M, assuming 2 dollars per GPU hour](/img/deepseek/papers/p3-cost.png)](/img/deepseek/papers/p3-cost.png)
> [![The cost paragraph on page 5, with 180K H800 GPU hours, 3.7 days on our cluster with 2048 H800 GPUs, and excluding the costs associated with prior research and ablation experiments highlighted](/img/deepseek/papers/p3-cost-text.png)](/img/deepseek/papers/p3-cost-text.png)
>
> **What it says:** each trillion tokens takes "180K H800 GPU hours, i.e., 3.7 days on our cluster with 2048 H800 GPUs". Pre-training costs 2,664K GPU hours, context extension 119K and post-training 5K, so 2.788M in total. At "$2 per GPU hour", that is $5.576M. The costs "include only the official training of DeepSeek-V3, excluding the costs associated with prior research and ablation experiments on architectures, algorithms, or data".
>
> **What it means:**
>
> The table is GPU hours, priced as if rented. It is a valuation, not a bill that somebody paid. The number answers one narrow question: what would the final run cost on rented H800s at $2 per hour?
>
> The last sentence is the important one, and many headlines dropped it. The design of V3 came out of many smaller test runs: MLA or not, how many experts, FP8 or BF16. None of that work is in the $5.576M.

Four small equations turn tokens into dollars. The report does this sum in a sentence and prints no formula, so the letters are ours. You can check every line with a phone calculator.

### From tokens to GPU hours

The report gives a rate: how much GPU work one trillion tokens needs. Work is the rate times the amount.

$$
H = r \times D
$$

$$H$$ is the GPU hours. $$r$$ is the rate, in GPU hours for each trillion tokens. $$D$$ is the number of training tokens, in trillions.

A small example first. Say a small model needs 10 GPU hours for each trillion tokens, and you train it on 3 trillion. Then $$H = 10 \times 3 = 30$$ GPU hours.

Now V3. The report gives $$r$$ = 180K GPU hours and $$D$$ = 14.8:

$$
H = 180\text{K} \times 14.8 = 2{,}664\text{K GPU hours}
$$

That is the pre-training row of the table. Add the two other rows to get the total: 2,664K + 119K + 5K = **2,788K GPU hours**.

{{SK:d3_bill|In short: three rows of GPU hours, drawn to scale. Pre-training is 95.6% of the work. The dollars are the total times an assumed $2.}}

### From GPU hours to days

GPU hours say how much work was done, not how long it took. Divide the work by the number of GPUs and you get hours on the clock. Divide by 24 and you get days.

$$
\text{days} = \frac{H}{G \times 24}
$$

$$G$$ is the number of GPUs that work at the same time. The example from the definition: 24 GPU hours on 8 GPUs is $$24 / 8 = 3$$ hours.

For V3, $$G$$ = 2,048. One trillion tokens takes $$180{,}000 / (2{,}048 \times 24) = 3.66$$ days, which the report rounds to 3.7. The whole of pre-training takes $$2{,}664{,}000 / (2{,}048 \times 24) = 54.2$$ days. That matches "less than two months". Our script checks every row:

```
4. The cost paragraph (V3 p.5), checked
   180K GPU hours per trillion tokens x 14.8 = 2,664K GPU hours (paper: 2,664K)
   180K GPU hours / 2,048 GPUs / 24 = 3.66 days per trillion tokens (paper: 3.7)
   pre-training        2,664K GPU hours =  54.2 days on 2,048 GPUs = $5.328M at $2/hour
   context extension     119K GPU hours =   2.4 days on 2,048 GPUs = $0.238M at $2/hour
   post-training           5K GPU hours =   0.1 days on 2,048 GPUs = $0.010M at $2/hour
   total               2,788K GPU hours =  56.7 days on 2,048 GPUs = $5.576M at $2/hour
```

The days assume that all 2,048 GPUs worked on this run the whole time. The report states the 3.7 days in the same way.

### From GPU hours to dollars

The last step is the only one with a guess in it.

$$
\text{cost} = H \times p
$$

$$p$$ is the price of one GPU hour. With the small example, 30 GPU hours at $2 cost $60. For V3:

$$
\text{cost} = 2{,}788{,}000 \times \$2 = \$5{,}576{,}000
$$

The GPU hours are a measurement. The $2 is an assumption that the report states openly: "assuming the rental price of H800 is $2 per GPU hour". If you think the fair price is $1, the total is $2.788M. At $4, it is $11.152M. The equation stays the same, and the number of GPU hours does not move.

### The same rate, turned round

A rate of 180K GPU hours for each trillion tokens is hard to picture. Turn it over, and it says how many tokens one GPU reads in one hour.

$$
\text{tokens for each GPU hour} = \frac{10^{12}}{r}
$$

In the small example, $$10^{12} / 10$$ gives 100 billion tokens for each GPU hour. For V3 the result is far smaller, because the model is far larger:

```
4b. The rate, turned round (DERIVED from "180K GPU hours per trillion tokens")
   tokens per GPU hour: 1e12 / 180,000 = 5,555,556
   tokens per GPU second: 5,555,556 / 3,600 = 1,543
   whole cluster: 2,048 x 1,543.21 = 3,160,494 tokens per second, or 273.1B a day
   one full step of 62,914,560 tokens: 19.9 seconds
   at $2 per GPU hour: $0.36 per million tokens, $360,000 per trillion tokens
```

So the run trained on about **1,543 tokens** each second for every GPU. That is a share, not a trip: no single GPU holds the whole model, so each token visits many GPUs. The whole cluster read about 3.16 million tokens a second. One step at the full batch held about 63 million tokens, so it took about 20 seconds. At the assumed price, a million training tokens cost $0.36.

These lines are our arithmetic, but DeepSeek later published a measurement to test them. Table 4 of its hardware paper (Zhao et al., page 10) times V3 training on 2,048 GPUs. It lists **19.926 seconds** for a step and **272.8B tokens** a day. We derived 19.9 seconds and 273.1B.

### What the number counts, and what it does not

> [!DEFINITION] Ablation
> A test run that removes or changes one part of a design to see if the part matters. A lab runs many of them, at smaller scale, before the final run.

The report excludes "prior research and ablation experiments" in so many words. V3 needed many of them. The FP8 test runs on models of 16B and 230B parameters, on [the page on FP8 sums](deepseek-fp8-sums-and-mixed-precision.md), are two examples.

{{FIG:cost|What the $5.576M counts and what it does not. Only the GPU hours of the final run, at an assumed rental price, are inside. The paper names research and ablations as excluded. The other items on the right are our reading. A rental price can include power, cooling and wear, but the report gives no breakdown of the $2.}}

Two more things are outside, and they are less obvious. First, V3's reasoning training data came from "an internal DeepSeek-R1 model" (report, pages 28 and 29). The cost of that model is not in the 5K post-training hours. Second, the R1 paper later gave its own cost: $294K for R1-Zero and R1 on top of the V3 base. [The page on R1](deepseek-4-r1-and-reasoning-by-rl.md) covers that number and what it excludes.

> [!WARNING] Third-party estimates are not DeepSeek's numbers
> The analysts at SemiAnalysis (31 January 2025) estimated that DeepSeek has access to about 50,000 Hopper GPUs and server spending of about $1.6B. These are **estimates by an outside firm**, not confirmed by DeepSeek. The hardware is also shared with other work, so the estimates are not a training cost either. They do not change what the table measures.

So the honest reading is narrow. The table says what the final run would cost on rented H800s at $2 an hour. The next section asks if 2.788M GPU hours is a believable amount of work for this model.

## Does the compute add up?

The bill rests on one measured number, the GPU hours. Can we check 2,664K GPU hours from first principles? There is a well-known rule of thumb for the arithmetic of training.

In a matrix product, every weight does one multiply and one add for each token in the forward pass. Those are 2 floating-point operations (**FLOPs**). The backward pass does about twice the forward work: one product for the gradient of the input, one for the gradient of the weight. So each weight costs about 6 FLOPs for each token.

$$
C \approx 6 \, N \, D
$$

$$C$$ is the total compute in FLOPs. $$N$$ is the number of parameters each token uses. For a mixture-of-experts model that is the **active** parameters, not the total. $$D$$ is the number of training tokens. The rule ignores attention's own arithmetic, which grows with sequence length, and it treats all 37B as matrix weights. An embedding is really a table, and a token only reads one row of it.

The rule comes from OpenAI's paper on scaling laws ([Kaplan et al., 2020](https://arxiv.org/abs/2001.08361), Section 2.1), which writes the tokens as batch size times steps.

You can count the 6 on a small matrix. Take 2 inputs, 3 outputs and so 6 weights. Forward, each output needs 2 multiplies and 2 adds, if we count the add that starts the sum from zero. That is $$3 \times 4 = 12$$ operations, 2 for each weight.

Backward, the gradient of the 2 inputs needs $$2 \times 6 = 12$$. The gradient of the 6 weights needs a multiply and an add each, so 12 more. The total is 36, which is 6 for each weight.

A tiny example: a dense model of 1B parameters on 1B tokens needs about $$6 \times 10^9 \times 10^9 = 6 \times 10^{18}$$ FLOPs. For V3, with 37B active parameters and 14.8T tokens:

$$
C \approx 6 \times 37 \times 10^{9} \times 14.8 \times 10^{12} \approx 3.3 \times 10^{24} \text{ FLOPs}
$$

The ISCA paper gives a more careful number: about 250 GFLOPs for each token at sequence length 4,096, which includes attention. That gives $$250 \times 10^{9} \times 14.8 \times 10^{12} = 3.7 \times 10^{24}$$ FLOPs.

> [!PAPER] Zhao et al. (2025), Insights into DeepSeek-V3 · Table 2 · page 4
> [![Table 2 of the ISCA paper: training cost per token at sequence length 4096, DeepSeek-V2 MoE 155 GFLOPS per token, DeepSeek-V3 MoE 250, Qwen-72B dense 394, LLaMA-405B dense 2448, with V3 highlighted](/img/deepseek/papers/p3-isca-flops.png)](/img/deepseek/papers/p3-isca-flops.png)
>
> **What it says:** at "sequence length of 4096", training costs "250 GFLOPS/Token" for V3 with 671B parameters, against 394 for the dense Qwen-72B and 2,448 for the dense LLaMA-405B.
>
> **What it means:**
>
> 6 × 37B is 222 GFLOPs, so the extra 28 is roughly attention and the other parts our rule skips. The comparison is the point of the table. V3 has nine times the parameters of Qwen-72B, yet each token costs less to train. That is the mixture-of-experts bargain from [the architecture page](deepseek-2-the-v3-architecture.md), measured in FLOPs.

Now divide by the time. The speed each GPU must reach is

$$
\text{speed} = \frac{C}{H \times 3{,}600}
$$

$$H$$ is the GPU hours of pre-training, and 3,600 turns hours into seconds. With the tiny example on 100 GPU hours: $$6 \times 10^{18} / 360{,}000 = 1.7 \times 10^{13}$$ FLOPs a second, or 17 TFLOPS. For V3, 2,664K GPU hours is $$9.59 \times 10^{9}$$ GPU-seconds:

```
5. Compute estimate (pre-training only)
   6 x N x D = 6 x 37e9 x 14.8e12 = 3.286e+24 FLOPs
   ISCA paper, 250 GFLOPs per token x 14.8e12 = 3.700e+24 FLOPs
   GPU-seconds: 2,664,000 x 3,600 = 9.5904e+09
   6ND : 343 TFLOPS per GPU on average = 35% of dense BF16 peak (990), 17% of dense FP8 peak (1979)
   ISCA: 386 TFLOPS per GPU on average = 39% of dense BF16 peak (990), 19% of dense FP8 peak (1979)
```

So each GPU did about 340 to 390 trillion useful operations a second, averaged over the run. The peaks come from NVIDIA's H100 SXM page, which lists 1,979 BF16 and 3,958 FP8 TFLOPS "with sparsity"; dense is half. We assume the H800 has the same Tensor Cores, because the ISCA paper says it is "similar to the H100" apart from FP64 and NVLink.

Is 19% of the FP8 peak low? Not for this job. Attention, normalisation, the gate and the output head run in BF16 or FP32. Scaling and moving subtotals take time. A part of each GPU drives the network and does no arithmetic. And real models never reach the peak.

DeepSeek's own measurement agrees. The same Table 4 lists **385 TFLOPS** for each GPU, or 38.94% of the BF16 peak. That counts only the half of the attention scores that a left-to-right model needs. Our line from the 250 GFLOPs figure gives 386 TFLOPS and 39%.

The useful conclusion is the reverse one: the claimed GPU hours are physically reasonable. They need no hidden extra compute, and they are not so small that they need a miracle.

> [!WARNING] This check has error bars
> 6ND is an approximation, and the 250 GFLOPs and the 385 TFLOPS both come from DeepSeek. The numbers fit together, and they fit the hardware. No outsider has measured the run.

## The data: 14.8 trillion tokens

DeepSeek says little about its data, but what it says is specific. The report changes three things compared with V2: more maths and code, more languages, and less repetition.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §4.1 · pages 21 and 22
> [![The opening of section 4.1 on page 21, with enhancing the ratio of mathematical and programming samples and expanding multilingual coverage highlighted](/img/deepseek/papers/p3-data.png)](/img/deepseek/papers/p3-data.png)
> [![Page 22: the rest of the data paragraph, the FIM paragraph with the PSM format and the tokenizer paragraph, with do not incorporate cross-sample attention masking, 14.8T high-quality and diverse, the FIM rate of 0.1, Byte-level BPE and 128K tokens highlighted](/img/deepseek/papers/p3-data2.png)](/img/deepseek/papers/p3-data2.png)
>
> **What it says:** the corpus raises "the ratio of mathematical and programming samples" and widens languages beyond English and Chinese. Documents are packed together, but the authors "do not incorporate cross-sample attention masking". The corpus holds "14.8T high-quality and diverse tokens". Fill-in-the-middle is "applied at a rate of 0.1". The tokenizer is "Byte-level BPE" with "128K tokens".
>
> **What it means:**
>
> A training sequence is 4,096 tokens long, but most documents are shorter. So the pipeline packs several documents end to end into one sequence, like suitcases in a car boot. Without a mask, a token at the start of document two can still look back at document one. DeepSeek accepts that small leak. V4 changed its mind: its report says it now masks between documents.
>
> The report gives no table of sources and no percentages. It does not say how many tokens are code or maths, or how often a document repeats. We know the direction of the changes, not their size.

> [!DEFINITION] Fill-in-the-middle (FIM)
> A way to teach a left-to-right model to fill a gap. Cut a document into prefix, middle and suffix, then reorder it as prefix, suffix, middle, with special marker tokens. The model still only predicts the next token, but now it learns to write a middle that fits both sides. Code editors need exactly this.

{{FIG:fim|Fill-in-the-middle in the PSM order of the V3 report. The file is cut in three, and the middle moves to the end, so ordinary next-token training learns to complete a gap. V3 does this to 10% of documents.}}

<details><summary>Research notes: what the R1 paper later added about the data</summary>

The Nature version of the R1 paper (arXiv 2501.12948 v2, Supplementary A.1, page 13) adds a disclosure about the V3 base: "we exclusively use plain web pages and e-books, without incorporating any synthetic data." It then admits that "some web pages contain a significant number of OpenAI-model-generated answers", so the base model may learn from other models indirectly. The same document gives the knowledge cutoff of V3-Base as July 2024 and describes 10-gram decontamination that removed about six million potential maths texts (page 40). None of this is in the V3 report itself.

</details>

## The schedule: learning rate and batch size

A training run does not use one learning rate from start to end. V3's starts with a short warm-up of 2,000 steps. Then come four parts, which the report gives in tokens.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §4.2 · pages 22 and 23
> [![The training hyper-parameters paragraph on page 22, with the warm-up to 2.2e-4 in 2K steps, the constant rate until 10T tokens, the cosine decay to 2.2e-5 in 4.3T tokens and the final 500B tokens highlighted](/img/deepseek/papers/p3-lr.png)](/img/deepseek/papers/p3-lr.png)
> [![Page 23: the batch size grows from 3072 to 15360 in the first 469B tokens, and routed experts are spread over 64 GPUs on 8 nodes, highlighted](/img/deepseek/papers/p3-batch.png)](/img/deepseek/papers/p3-batch.png)
>
> **What it says:** the learning rate rises "linearly" from 0 to 2.2 × 10⁻⁴ "during the first 2K steps". It stays constant "until the model consumes 10T" tokens, then decays to 2.2 × 10⁻⁵ "in 4.3T tokens, following a cosine decay curve". The "final 500B tokens" use 2.2 × 10⁻⁵ for 333B tokens, then 7.3 × 10⁻⁶ for 167B. The "batch size is gradually increased from 3072 to 15360 in the training of the first 469B tokens".
>
> **What it means:**
>
> Think of learning to park a car. At first you make big turns of the wheel, because you are far from the spot. Near the end you make tiny corrections. A learning rate schedule does the same.
>
> The long flat part covers two thirds of the run. The cosine part slowly brakes. The last two small steps are the final, careful touches.
>
> The batch ramp follows the same logic from the other side. Early on, the weights are bad and almost any batch points in a useful direction, so small, cheap batches are enough. Later, the useful signal is subtle and noisy, and a bigger batch averages away more noise. The report does not say how the batch grows: in steps or in a straight line.

The warm-up is a straight line. After $$n$$ steps, the learning rate is

$$
\eta_n = \eta_{\max} \times \frac{n}{2{,}000}, \qquad n \le 2{,}000
$$

$$\eta_{\max} = 2.2 \times 10^{-4}$$ is the full rate. At step 500 it is a quarter of that, $$5.5 \times 10^{-5}$$. The report gives the words and the numbers, and the formula is ours. Without a warm-up, the first steps would be full-size steps in directions measured on random weights.

The cosine part has a standard formula. The report names the curve but does not print it, so this is the usual form, from Equation 5 of [SGDR](https://arxiv.org/abs/1608.03983) (Loshchilov and Hutter, 2016):

$$
\eta(t) = \eta_{\min} + \frac{1}{2}\left(\eta_{\max} - \eta_{\min}\right)\left(1 + \cos\frac{\pi t}{T_{d}}\right)
$$

Here $$\eta(t)$$ is the learning rate after $$t$$ tokens of the decay phase. $$\eta_{\max}$$ is where it starts and $$\eta_{\min} = 2.2 \times 10^{-5}$$ is where it ends. $$T_d = 4.3\text{T}$$ is the length of the decay.

You can build it from the cosine in three moves. Over the decay, $$\cos(\pi t / T_d)$$ falls from 1 to $$-1$$. Add 1 and take half, and it falls from 1 to 0. Multiply by the gap $$\eta_{\max} - \eta_{\min}$$ and add the floor $$\eta_{\min}$$, and it falls from the first rate to the last.

The curve is a choice, not a law. A straight line would also join the two rates, but it turns sharply at both ends. The cosine is flat there, so the brake goes on and comes off gently.

Check the middle by hand. At $$t = T_d / 2$$ the cosine is 0, so $$\eta = 2.2 \times 10^{-5} + 0.5 \times 1.98 \times 10^{-4} = 1.21 \times 10^{-4}$$. Our script prints the same value at 12.15T tokens. The four parts, with the warm-up inside the first, also add up: 10 + 4.3 + 0.333 + 0.167 = 14.8T tokens.

{{FIG:schedule|The two schedules of V3's pre-training, drawn from the numbers on pages 22 and 23. The warm-up of 2,000 steps covers only about 0.2% of the tokens if the batch ramp is a straight line, so it looks vertical. The learning rate then stays flat until 10T tokens and brakes along a cosine. The batch grows five times over the first 469B tokens; the report does not give the shape of that ramp.}}

How many steps did the run take? The report does not say, but the batch sizes let us estimate it. One step reads a batch of sequences, so

$$
\text{tokens in a step} = \text{batch size} \times \text{sequence length}, \qquad \text{steps} = \frac{\text{tokens}}{\text{tokens in a step}}
$$

A small example: a batch of 2 sequences of 4 tokens is 8 tokens in a step, so 80 tokens take 10 steps. At V3's full batch, a step holds $$15{,}360 \times 4{,}096 = 62{,}914{,}560$$ tokens. The 14.331T tokens after the ramp take $$14.331 \times 10^{12} / 62{,}914{,}560 = 227{,}785$$ steps.

The ramp needs one more formula, because the batch changes while the tokens go by. Assume that it grows in a straight line with the tokens read (the report does not say). Then after $$D$$ tokens of the ramp, the batch is $$b(D) = b_0 + (b_1 - b_0) D / D_r$$. A small piece of $$dD$$ tokens takes $$dD / (L \, b(D))$$ steps. The integral adds all the pieces, and the integral of one over a straight line is a logarithm:

$$
\text{steps in the ramp} = \int_0^{D_r} \frac{dD}{L \, b(D)} = \frac{D_r}{L \, (b_1 - b_0)} \, \ln\frac{b_1}{b_0}
$$

$$D_r$$ is the tokens in the ramp and $$L$$ is the sequence length. $$b_0$$ and $$b_1$$ are the first and last batch sizes, and $$\ln$$ is the natural logarithm. This formula is our own. A small case: 80 tokens, sequences of 4, and a batch that grows from 1 to 2 give $$80 / (4 \times 1) \times 0.693 = 13.9$$ steps. That lies between the 20 steps of batch 1 and the 10 of batch 2.

For V3, $$\ln(15{,}360 / 3{,}072) = \ln 5 = 1.6094$$, so the ramp takes $$469 \times 10^{9} / (4{,}096 \times 12{,}288) \times 1.6094 = 14{,}997$$ steps. That gives about **243,000 steps** for the whole run.

```
2. Tokens per optimizer step
   start: 3,072 x 4,096 = 12,582,912 tokens   full: 15,360 x 4,096 = 62,914,560 tokens
   steps in the 469B-token ramp (linear ramp assumed): 14,997
   steps after the ramp: (14.8T - 469B) / 62,914,560 = 227,785
   total: about 242,782 steps
```

The same paragraph sets the other knobs. The optimizer is AdamW with $$\beta_1 = 0.9$$, $$\beta_2 = 0.95$$ and weight decay 0.1. [The page on FP8 sums](deepseek-fp8-sums-and-mixed-precision.md#the-adamw-step-and-why-master-weights-stay-wide) writes out its step. Gradients are clipped at a norm of 1.0, and the initial weights have a standard deviation of 0.006.

Two knobs from [the architecture page](deepseek-2-the-v3-architecture.md) also change during the run. The multi-token prediction loss weight drops from 0.3 to 0.1 after 10T tokens. The bias update speed of the aux-loss-free balancer is 0.001 until 14.3T tokens, then 0. So the balancing biases stop moving for the last 500B tokens.

## Stretching the context to 128K tokens

Pre-training used 4K-token sequences, because attention costs grow with sequence length. A chat model must read much longer inputs. So after pre-training, DeepSeek ran two short phases on longer sequences.

A model trained at 4K positions has never seen the RoPE angles of position 100,000 ([the architecture page](deepseek-2-the-v3-architecture.md) explains RoPE).

> [!DEFINITION] YaRN
> A recipe to stretch RoPE to longer inputs. It slows down the rotations, so long positions map to angles the model already knows. It treats the slow and fast parts of the rotation differently, and scales attention up a little to keep it sharp. A short training phase then lets the model adapt.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §4.3 · page 23
> [![Section 4.3 on page 23, with two additional training phases each comprising 1000 steps, from 4K to 32K and then to 128K, 32K with batch size 1920 and 128K with batch size 480 highlighted](/img/deepseek/papers/p3-yarn.png)](/img/deepseek/papers/p3-yarn.png)
>
> **What it says:** after pre-training, DeepSeek applies YaRN and runs "two additional training phases, each comprising 1000 steps", growing the window "from 4K to 32K and then to 128K". Phase 1 uses "32K, and the batch size is 1920". Phase 2 uses 128K, and "the batch size is reduced to 480". The report says YaRN is applied to the decoupled RoPE key, with scale $$s = 40$$, and the learning rate is $$7.3 \times 10^{-6}$$ in both phases.
>
> **What it means:**
>
> Look at the two batch sizes. Four times longer sequences, four times fewer of them. So each step holds the same number of tokens: $$1{,}920 \times 32{,}768$$ and $$480 \times 131{,}072$$ are both about 62.9M. Each phase reads about 62.9B tokens, less than half a percent of pre-training.
>
> The decoupled key ties back to MLA on [the architecture page](deepseek-2-the-v3-architecture.md). In MLA, position lives in a small separate part of 64 numbers. The query has such a part and the key has one. Both rotate, and the released code gives both the same stretched angles. The rest of the query and the key does not rotate, so it needs no stretching. The learning rate is the final one of pre-training, so the model changes gently.

### Which rotations YaRN slows down

The position key of V3 has 64 numbers, and RoPE rotates them as 32 pairs. Each pair turns at its own speed, like the hands of a clock. Pair $$k$$, counted from 0 to 31, turns by an angle $$\theta_k$$ for each token, so one full turn takes $$\lambda_k$$ tokens:

$$
\theta_k = 10{,}000^{-2k/64}, \qquad \lambda_k = \frac{2\pi}{\theta_k}
$$

Pair 0 has $$\theta_0 = 1$$, so a full turn takes $$2\pi = 6.3$$ tokens. Pair 31 needs 47,117 tokens. The question is what each pair has seen in training. Count its turns in a window of $$L = 4{,}096$$ tokens:

$$
r_k = \frac{L}{\lambda_k}
$$

Pair 0 made 652 turns, so its angles cover the whole circle closely. A longer input adds only angles between the known ones. Pair 31 made only 0.087 of a turn. Two tokens 131,072 apart differ by 2.78 turns, far outside the small arc the model saw. So the slow pairs must be slowed further, and the fast ones left alone, because they tell near tokens apart.

{{SCENE:ds_p3_clocks|The fastest and the slowest of the 32 rotating pairs, as hands of two clocks. Blue is what training covered. Press the second button: in a window of 131,072 tokens the slow hand runs into angles it never saw. Press the third to see YaRN slow it down by 40 times.}}

YaRN writes that rule with a weight $$\gamma_k$$ that says how much of the old speed to keep:

$$
\gamma_k = \min\left(1, \max\left(0, \frac{r_k - \alpha}{\beta - \alpha}\right)\right), \qquad \theta'_k = (1 - \gamma_k) \frac{\theta_k}{s} + \gamma_k \, \theta_k
$$

$$\theta'_k$$ is the new speed, and $$s = 40$$ is the scale. The limits are $$\alpha = 1$$ turn and $$\beta = 32$$ turns. Below 1 turn, $$\gamma_k = 0$$ and the pair turns 40 times slower. Above 32 turns, $$\gamma_k = 1$$ and nothing changes. In between, the pair gets a mix.

These are Equations 8, 10, 11 and 13 of [the YaRN paper](https://arxiv.org/abs/2309.00071), and the V3 report gives the three constants. The limits are a choice, found by experiment on Llama models.

By hand, for pair 16: $$\theta_{16} = 0.01$$, $$\lambda_{16} = 628.3$$ and $$r_{16} = 6.52$$. So $$\gamma_{16} = 5.52 / 31 = 0.178$$, and the new speed is $$0.822 \times 0.00025 + 0.178 \times 0.01 = 0.00199$$. That is 5.0 times slower. Pair 31 now makes $$2.78 / 40 = 0.07$$ of a turn over 131,072 tokens, less than the 0.087 it knew.

{{SK:d3_yarn|In short: 32 pairs, from fast to slow. The released code leaves the first 11 pairs alone, blends 12, and slows the last 9 by 40 times. Only the slow pairs leave the arc they saw in training.}}

DeepSeek's released code uses the same two ends but a different ramp between them. It rounds the limits to pairs 10 and 23 and falls in a straight line with the pair number, not with the turns:

$$
\gamma^{\text{code}}_k = \min\left(1, \max\left(0, \frac{23 - k}{23 - 10}\right)\right)
$$

Pair 16 gets $$\gamma = 7/13 = 0.538$$. It keeps $$0.538 + 0.462 / 40 = 0.55$$ of its speed, so it turns 1.8 times slower, not 5.0.

### Sharper scores for longer inputs

A long input spreads attention over many more tokens, so each one gets a smaller share. YaRN makes up for that with one fixed factor that multiplies the scores. The report gives it as

$$
\sqrt{t} = 0.1 \ln s + 1
$$

$$s$$ is the scale of the stretch, which DeepSeek sets to 40. $$\ln$$ is the natural logarithm. $$\sqrt{t}$$ is the factor that the query side and the key side each get. A check with a round number: for $$s = 1$$, no stretch, $$\ln 1 = 0$$ and the factor is exactly 1. For $$s = 40$$, $$\ln 40 = 3.689$$, so the factor is $$0.1 \times 3.689 + 1 = 1.369$$.

There is no derivation behind the 0.1. The YaRN authors tried many scales on LLaMA models, looked for the factor with the best result, and fitted this curve (Section 3.3, Equation 15). They write the left side as $$\sqrt{1/t}$$, because their $$t$$ divides the scores. The V3 report prints $$\sqrt{t}$$. The number is the same.

A score is a product of a query and a key, so the factor enters twice. The released inference code (`model.py`) multiplies every attention score by its square, $$1.369^2 = 1.874$$. The gaps between scores grow, and softmax turns gaps into shares. For two scores 0 and 1, the second token's share rises from 73.1% to 86.7%. It does so when the model is set up for a window longer than 4,096 tokens. The report does not say why $$s$$ is 40 and not 32, the ratio of 128K to 4K.

These two phases cost 119K GPU hours for about 126B tokens. With the first equation of this page turned round, that is $$119\text{K} / 0.1258 = 946\text{K}$$ GPU hours per trillion tokens, 5.3 times the pre-training rate. The report does not explain the gap. Attention costs grow with the length of a sequence, but that is not all of it. By our count of V3's attention scores, the arithmetic for each token grows only about 3.3 times.

The V3.1 model card, months later, gives a useful cross-check. It says the 32K phase "has been increased 10-fold to 630B tokens" and the 128K phase "extended by 3.3x to 209B tokens". Our numbers give 10.0 and 3.32 times the V3 phases.

**That is the bill and the run.** The cost is GPU hours times an assumed price, for the final run only, and the hours fit the arithmetic of the model. The run itself is plain: one pass over 14.8T tokens with a long flat learning rate, then two short phases for long inputs.

> [!TAKEAWAYS]
> - The cost is **2.788M H800 GPU hours**, or **$5.576M** at an assumed $2 per hour. It excludes research and ablations, and it does not show data work, salaries or the R1 model that made V3's reasoning data.
> - The rate is 180K GPU hours for each trillion tokens. Turned round, one GPU trained on about **1,543 tokens a second**, and pre-training took **54.2 days** on 2,048 GPUs.
> - 6ND gives about **3.3 × 10²⁴** FLOPs, about 340 TFLOPS for each GPU over the run. DeepSeek's own measurement is **385 TFLOPS**, 39% of the BF16 peak.
> - The corpus has **14.8T tokens**, with more maths, code and languages than V2's. The report gives no table of sources.
> - After a warm-up of 2,000 steps, the learning rate held at **2.2 × 10⁻⁴** until 10T tokens. It fell along a cosine to 2.2 × 10⁻⁵, and ended at 7.3 × 10⁻⁶. The batch grew from 3,072 to **15,360** sequences, about 63M tokens in a step.
> - YaRN stretched the context from 4K to **128K** tokens in two phases of 1,000 steps, about 62.9B tokens each. Those phases cost 5.3 times more GPU hours for each token than pre-training.

**Next.** A bill this small needs a cluster that wastes little time. [The cluster and DualPipe](deepseek-dualpipe-and-the-training-cluster.md) shows the 2,048 GPUs and the plan that splits one model over them. It ends with the schedule that hides the network behind the compute.

## References

- DeepSeek-AI (2024). DeepSeek-V3 Technical Report. [arXiv 2412.19437](https://arxiv.org/abs/2412.19437)
- Zhao et al. (2025). Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures (ISCA 2025). [arXiv 2505.09343](https://arxiv.org/abs/2505.09343)
- DeepSeek-AI (2025). DeepSeek-R1 (the Nature version, for the data disclosure). [arXiv 2501.12948](https://arxiv.org/abs/2501.12948)
- Peng et al. (2023). YaRN: Efficient Context Window Extension of Large Language Models. [arXiv 2309.00071](https://arxiv.org/abs/2309.00071)
- DeepSeek-V3.1 model card: [huggingface.co/deepseek-ai/DeepSeek-V3.1](https://huggingface.co/deepseek-ai/DeepSeek-V3.1)
- DeepSeek-V3 inference code, `model.py`: [github.com/deepseek-ai/DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)
- NVIDIA H100 specifications: [nvidia.com/en-us/data-center/h100](https://www.nvidia.com/en-us/data-center/h100/)
- Third-party views: [SemiAnalysis, DeepSeek Debates](https://newsletter.semianalysis.com/p/deepseek-debates)
- Kaplan et al. (2020). Scaling Laws for Neural Language Models. [arXiv 2001.08361](https://arxiv.org/abs/2001.08361)
- Loshchilov and Hutter (2016). SGDR: Stochastic Gradient Descent with Warm Restarts. [arXiv 1608.03983](https://arxiv.org/abs/1608.03983)
- Our scripts: `code/deepseek/part3_numbers.py`, `figs_part3.py`, `shots_part3.py`, `sketches_p3.mjs`

<!--PAGE
slug: deepseek-dualpipe-and-the-training-cluster
title: "DualPipe and the Cluster That Trained DeepSeek-V3"
description: "How 2,048 H800 GPUs shared one model: pipeline and expert parallelism, no tensor parallelism, and DualPipe, the schedule that hides network time."
-->

[The page before this one](deepseek-3-training-v3.md) worked out the bill of DeepSeek-V3: 2.788 million GPU hours on 2,048 GPUs. This page opens the machine room. The GPUs had one weak link, and DeepSeek built its whole plan round it.

Two ideas carry the page. The first is the way one model is split over 2,048 GPUs. The second is **DualPipe**, a schedule that gives every GPU something to compute while the network is busy. In our toy version, it cuts the idle time of a GPU from 9 time units to 3.

## The machine: 2,048 GPUs with one weak link

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §3.1 · page 11
> [![Section 3.1 Compute Clusters, with 2048 NVIDIA H800 GPUs, 8 GPUs connected by NVLink and NVSwitch within nodes and InfiniBand interconnects highlighted](/img/deepseek/papers/p3-cluster.png)](/img/deepseek/papers/p3-cluster.png)
>
> **What it says:** V3 is trained on a cluster with "2048 NVIDIA H800 GPUs". Each node has "8 GPUs connected by NVLink and NVSwitch within nodes", and nodes talk over "InfiniBand (IB) interconnects".
>
> **What it means:**
>
> 2,048 GPUs in nodes of 8 is 256 nodes. Inside a node, GPUs share a fast private network. Between nodes, data goes through network cards and switches, which are slower. Almost every design choice on this page follows from that gap.

What is an H800? DeepSeek's later hardware paper, shown at the ISCA 2025 conference (we call it the ISCA paper), answers it.

> [!PAPER] Zhao et al. (2025), Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures · §4.1 and §4.2 · page 7
> [![Section 4.1 of the ISCA paper: the H800 is similar to the H100 but has reduced FP64 performance and NVLink bandwidth for regulatory compliance, from 900 GB/s to 400 GB/s, with eight 400G InfiniBand CX7 NICs per node, and section 4.2 avoidance of tensor parallelism because of limited NVLink bandwidth, highlighted](/img/deepseek/papers/p3-isca-h800.png)](/img/deepseek/papers/p3-isca-h800.png)
>
> **What it says:** the H800 is "built on the Hopper architecture, similar to the H100", but with "reduced FP64 computational performance and NVLink bandwidth for regulatory compliance". NVLink drops "from 900 GB/s to 400 GB/s". To make up for it, each node has "eight 400G Infiniband (IB) CX7 NICs". The first design rule that follows is "Avoidance of Tensor Parallelism (TP)", because of its "inefficiency under limited NVLink bandwidth".
>
> **What it means:**
>
> The H800 is the H100 made for export to China under US rules. The calculating part is the same Hopper chip; FP64 is the 64-bit maths of scientific computing, which language models do not use. What hurts is NVLink: under half the bandwidth inside a node.
>
> So DeepSeek had a cluster where the link inside a node was weakened, and the links between nodes were normal. In one direction, NVLink gives 200 GB/s on paper and about 160 GB/s in use. An InfiniBand card gives 50 GB/s on paper, and the ISCA paper counts 40 GB/s in use. A plan built for H100s would be slow on this machine. DeepSeek built a plan for this machine.

{{FIG:node|One H800 node. Eight GPUs share an NVSwitch, and each GPU has its own 400 Gb/s InfiniBand card to the rest of the cluster. The NVLink figure is 400 GB/s per GPU on the H800, against 900 GB/s on the H100.}}

This is the same habit as the Fire-Flyer 2 cluster in [Part 1](deepseek-1-every-model-and-what-is-open.md): accept a limited link, then hide it with software and scheduling.

### Four ways to split a model

One GPU cannot train V3. In BF16, a 16-bit number format, the weights alone are about 1.3 TB. With gradients and optimizer state, our estimate near the end of this page is about 9.6 TB. (A gradient says how to change a weight. The optimizer state is what the training rule remembers between steps.) The work must be split, and there are four standard ways to split it.

> [!DEFINITION] Pipeline parallelism (PP)
> The layers are cut into consecutive **stages**, one per GPU group, like stations on an assembly line. A batch is cut into **micro-batches** that flow through the stages one after another.

> [!DEFINITION] Expert parallelism (EP)
> The experts of a mixture-of-experts layer are spread over many GPUs. Each token travels to the GPUs that hold its experts and comes back. [The inference series](llm-inference-7-beyond-one-gpu.md) shows the same idea for serving.

> [!DEFINITION] Tensor parallelism (TP)
> Single weight matrices are cut across GPUs. Every layer then needs the GPUs to swap partial results several times, so TP needs a very fast link and usually stays inside one node.

> [!DEFINITION] Data parallelism (DP) and ZeRO-1
> In data parallelism, several copies of the same weights read different data and average their gradients. ZeRO-1 saves memory on top of it. The optimizer state is the AdamW moments plus the 32-bit master weights. With ZeRO-1, each of N copies keeps only 1/N of that state and updates only its own slice. Then the copies send each other the new slices, so all of them start the next step with the same weights.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §3.2 · page 12
> [![Section 3.2 Training Framework, with 16-way Pipeline Parallelism, 64-way Expert Parallelism spanning 8 nodes and ZeRO-1 Data Parallelism highlighted](/img/deepseek/papers/p3-framework.png)](/img/deepseek/papers/p3-framework.png)
>
> **What it says:** training runs on HAI-LLM, DeepSeek's own framework. V3 "applies 16-way Pipeline Parallelism (PP), 64-way Expert Parallelism (EP) spanning 8 nodes, and ZeRO-1 Data Parallelism (DP)". The same page says careful memory work lets them train "without using costly Tensor Parallelism (TP)".
>
> **What it means:**
>
> Notice what is missing: tensor parallelism. It is the standard tool for big dense models, and it is exactly the one that needs fast NVLink. On the H800, DeepSeek dropped it.
>
> The three that remain fit the hardware. Pipeline parallelism sends only one activation tensor from stage to stage, which is cheap. Expert parallelism is heavy, but its traffic can be planned. Data parallelism averages gradients and shares the updated slices once in each step, not once in each layer.

The report gives the three degrees but not the full layout. Here is our reading, and it uses only division.

- 2,048 GPUs over 16 stages is $$2{,}048 / 16 = 128$$ GPUs for each stage, or 16 nodes.
- Expert parallelism spans 64 GPUs on 8 nodes, so each stage holds $$128 / 64 = 2$$ expert-parallel groups.
- Each mixture-of-experts (MoE) layer has 256 routed experts, and $$256 / 64 = 4$$ experts sit on each GPU. The ISCA paper confirms "4 experts per GPU" for this 8-node setup.

The two groups of a stage hold the same experts and read different data. So they are data-parallel copies of each other.

{{SK:d3_tree|In short: three divisions. 2,048 GPUs make 16 stages of 128. A stage makes 2 groups of 64. A group spreads the 256 experts of an MoE layer, 4 on each GPU.}}

{{FIG:parallel|Our reading of V3's layout. Sixteen pipeline stages of about four layers each. Each stage runs on 128 GPUs: two expert-parallel groups of 64 GPUs on 8 nodes. Inside a group, each GPU holds 4 of the 256 routed experts of every MoE layer in its stage. The first three of the 61 layers have no experts.}}

## DualPipe: work while the network is busy

The plan above has two costs. A pipeline leaves GPUs idle at the start and the end of each step. And expert parallelism fills the network. DualPipe is one schedule that attacks both.

### The bubble problem

A pipeline has a well-known flaw. At the start, stage 4 waits until the first micro-batch has passed through stages 1, 2 and 3. At the end, the gradients travel back the other way. Stage 4 is done first, and it waits while stage 1 finishes the last backward chunk.

> [!DEFINITION] Bubble
> The time a GPU in a pipeline sits idle because its input has not arrived yet, or because its own work is done and the step is not.

Our toy simulator shows it with 4 stages and 8 micro-batches. A forward pass takes 1 time unit and a backward pass takes 2, because backward does about twice the arithmetic. The simulator runs two classic orders. GPipe does all forwards first and then all backwards. 1F1B ("one forward, one backward") alternates as soon as it can.

{{FIG:bubbles|Our toy pipeline simulation with 4 stages and 8 micro-batches. In both orders, each GPU sits idle for 9 of 33 time units. 1F1B does not shrink the bubble; it starts backward passes earlier, so each GPU stores fewer activations at once.}}

```
6b. Toy simulation: 4 pipeline stages, 8 micro-batches, F = 1, B = 2
   GPipe  total time 33, idle time per device 9 = 27% of the run (formula (S-1)(F+B) = 9)
   1F1B   total time 33, idle time per device 9 = 27% of the run (formula (S-1)(F+B) = 9)
   the difference between them is memory: at its peak, stage 0 holds activations of 8 micro-batches in GPipe and 4 in 1F1B
```

The idle time follows a short rule. Take the last stage. It can do nothing until the first micro-batch has crossed all the stages before it. At the end, it has nothing left to do while the last gradient travels back through those same stages. Each of the $$PP - 1$$ other stages adds one forward and one backward of waiting:

$$
\text{bubble}_{\text{1F1B}} = (PP - 1)(F + B)
$$

$$PP$$ is the number of pipeline stages. $$F$$ is the time of one forward chunk, and $$B$$ is the time of one backward chunk. A chunk is the work of one stage on one micro-batch.

Check it by hand with the toy: 4 stages, $$F = 1$$ and $$B = 2$$ give $$(4 - 1) \times (1 + 2) = 9$$ units. The last GPU waits 3 units at the start and 6 at the end, and the simulator also measured 9. For V3's 16 stages with the same toy times, the rule gives $$15 \times 3 = 45$$ units. The rule is the first row of Table 2 in the V3 report, shown below, and it goes back to the pipeline papers before it.

More micro-batches make the useful work longer, so the bubble becomes a smaller share. With $$m$$ micro-batches, a GPU works for $$m(F + B)$$ units, so the idle share is

$$
\text{idle share} = \frac{\text{bubble}}{m(F + B) + \text{bubble}} = \frac{PP - 1}{m + PP - 1}
$$

The toy has $$m = 8$$ and gives $$3 / 11 = 27\%$$, as the simulator printed. With 80 micro-batches it is $$3 / 83 = 3.6\%$$. But 16 stages with 8 micro-batches waste $$15 / 23 = 65\%$$. So a long pipeline needs many micro-batches or a better schedule. The share never reaches zero.

### The network problem

V3 has a second, bigger problem. Each mixture-of-experts layer sends every token to its experts and back, across nodes. The report measures how bad that is.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §3.2.1 · page 12
> [![The start of section 3.2.1, with an inefficient computation-to-communication ratio of approximately 1:1 highlighted](/img/deepseek/papers/p3-dualpipe-ratio.png)](/img/deepseek/papers/p3-dualpipe-ratio.png)
>
> **What it says:** cross-node expert parallelism gives "an inefficient computation-to-communication ratio of approximately 1:1". The key idea of DualPipe "is to overlap the computation and communication within a pair of individual forward and backward chunks". Each chunk is split into "attention, all-to-all dispatch, MLP, and all-to-all combine".
>
> **What it means:**
>
> A 1:1 ratio means the GPU spends as long waiting for the network as it spends computing. Run naively, half the cluster's time is waiting. That is far worse than the bubble.
>
> The way out is an old one: do two things at once. A GPU can compute on some of its cores while other cores drive the network. The trick is to always have something to compute while the network is busy. A forward chunk of one micro-batch and a backward chunk of another are independent, so one can send while the other computes.

How much can that save? Take one pair, a forward and a backward chunk. Say the pair computes for $$C$$ units and sends for $$N$$ units. In turn, the two times add. At the same time, only the longer one counts:

$$
T_{\text{in turn}} = C + N, \qquad T_{\text{overlapped}} = \max(C, N)
$$

With $$C = N = 3$$, a pair takes 6 units in turn. In a long overlapped run, each pair adds 3. At DeepSeek's ratio of 1:1, a perfect overlap halves the time, and that is the best case. If sending took twice as long as computing, 3 against 6, the network would still set the pace: 9 units would only fall to 6. This is our own simple model of a long run. A short run also pays for its ends, where a chunk has no partner. So the two pairs in the figure below take 8 units, not 6.

{{SK:d3_balance|In short: on V3's cluster, sending takes as long as computing. Done one after the other, half of the time is waiting. DualPipe puts the sending of one chunk under the computing of another.}}

{{FIG:overlap|A toy timing of the idea, with sending as slow as computing. Run one after the other, two forward and backward pairs take 12 units. Overlapped, the network sends one chunk while the GPU computes the next, and they take 8. With long runs, each pair costs half.}}

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · Figure 4 · page 12
> [![Figure 4: a computation row with MLP backward, MLP weights, MLP forward, attention backward, attention weights and attention forward, above a communication row with dispatch and combine for forward and backward and a PP block](/img/deepseek/papers/p3-fig4.png)](/img/deepseek/papers/p3-fig4.png)
>
> **What it says:** the figure shows one forward chunk and one backward chunk woven together. The top row is computation, the bottom row is communication. "Both all-to-all and PP communication can be fully hidden."
>
> **What it means:**
>
> Read it column by column. While the GPU computes the MLP backward of one micro-batch, the network dispatches tokens for the forward of the other. While it computes attention, the network combines results. No column has the network working alone.
>
> The backward is split in two: "backward for input" (green), which the previous stage needs soon, and "backward for weights" (blue), which can wait. That trick comes from the ZeroBubble paper. The weight part becomes filler that plugs holes in the schedule.

### Feeding the pipeline from both ends

The name DualPipe comes from the full schedule. Micro-batches enter from both ends of the pipeline at once.

{{FIG:dualdir|A sketch of DualPipe's two directions on four GPUs. One copy of the model runs left to right, another right to left. Each GPU holds one stage of each copy, so it stores twice the parameters but rarely runs out of work.}}

Why does that help? In a one-way pipeline, the last GPU has nothing to do until the first micro-batch reaches it. With a second copy of the model that runs the other way, the last GPU holds stage 1 of that copy. It starts at time zero.

The two copies read different micro-batches, so they get different gradients. Before the update, the matching stages add their gradients together, as [DeepSeek's example](https://github.com/deepseek-ai/DualPipe/blob/main/examples/example_dualpipe.py) does:

$$
g = g_{\rightarrow} + g_{\leftarrow}
$$

$$g_{\rightarrow}$$ is the gradient of a weight from the left-to-right copy, and $$g_{\leftarrow}$$ is the one from the right-to-left copy. If they are 2 and 6, both copies use 8, or 4 if the loss is an average over the two halves. Without this step, the copies would drift apart into two different models.

We tested the two directions on the same toy: 4 GPUs, 8 micro-batches, forward 1 unit, backward 2. Half of the micro-batches enter at the left and half at the right. The chunks are plain: no overlap with the network, and no other trick.

```
6c. Toy schedule fed from BOTH ends (plain chunks: no overlap, no split backward), F = 1, B = 2
   4 stages, 8 + 0 micro-batches    total time 33, idle time per device 9 = 27% of the run ((S-1)(F+B) = 9)
      most activations held at once on GPU 1 to 4: 8, 8, 8, 8
   4 stages, 4 + 4 micro-batches    total time 27, idle time per device 3 = 11% of the run ((S/2-1)(F+B) = 3)
      most activations held at once on GPU 1 to 4: 7, 8, 8, 7
   8 stages, 10 + 10 micro-batches  total time 69, idle time per device 9 = 13% of the run ((S/2-1)(F+B) = 9)
   16 stages, 16 + 16 micro-batches total time 117, idle time per device 21 = 18% of the run ((S/2-1)(F+B) = 21)
```

{{SCENE:ds_p3_pipe|A toy pipeline of four GPUs and eight micro-batches. Orange blocks are forward chunks and blue blocks are backward chunks. Each small pink cube under a GPU is one time unit in which it had nothing to do. Fed from one end, every GPU waits 9 of 33 time units. Fed from both ends, every GPU waits 3 of 27. This is our plain toy schedule, not DeepSeek's full DualPipe.}}

The same work finishes in 27 units, not 33, and each GPU waits 3 units, not 9. Over the four GPUs together, that is 12 idle units against 36.

Our toy pays for that speed with memory. A GPU must keep the activations of a micro-batch from its forward chunk to its backward chunk. In the toy, a GPU holds up to 8 at once, against 4 in the 1F1B order of the figure above. The real DualPipe orders its chunks with care and needs only $$PP + 1$$, as the table below shows. The public code also asks for an even number of stages, an even number of micro-batches, and at least twice as many micro-batches as GPUs in the pipeline.

The measured idle time fits a rule that looks like the first one, with half the stages:

$$
\text{bubble}_{\text{two ends, plain}} = \left(\frac{PP}{2} - 1\right)(F + B)
$$

The reason is distance, and we can derive it. Take one of the two GPUs in the middle. The nearest end is $$PP/2 - 1$$ stages away.

1. At the start, its first input must cross those stages, one forward each. It waits at least $$(PP/2 - 1) F$$.
2. At the end, its last gradient must still cross the same number of stages on its way out, one backward each. So it stops at least $$(PP/2 - 1) B$$ before the step is over.
3. Add the two waits, and you get the rule as the least possible idle time of this GPU.
4. Every GPU has the same amount of work in the same total time. So every GPU has the same idle time.

Our toy reaches this minimum. By hand: $$(4/2 - 1) \times 3 = 3$$ for 4 stages and $$(16/2 - 1) \times 3 = 21$$ for 16, and the simulator agrees with both. The rule is ours, for plain chunks. The report prints a smaller bubble, because the real DualPipe adds two more tricks.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · Figure 5 and Table 2 · page 13
> [![Figure 5: the DualPipe schedule for 8 devices and 20 micro-batches, with forward cells in orange, backward in green and blue, and overlapped pairs outlined](/img/deepseek/papers/p3-fig5.png)](/img/deepseek/papers/p3-fig5.png)
> [![Table 2: bubble and memory of 1F1B, ZB1P and DualPipe. DualPipe has bubble (PP/2 - 1)(F&B + B - 3W), 2x parameters and PP + 1 activations](/img/deepseek/papers/p3-table2.png)](/img/deepseek/papers/p3-table2.png)
>
> **What it says:** an example schedule "for 8 PP ranks and 20 micro-batches in two directions". Table 2 compares bubbles and memory: 1F1B has $$(PP-1)(F+B)$$, ZB1P has $$(PP-1)(F+B-2W)$$, DualPipe has $$(\tfrac{PP}{2}-1)(F\&B+B-3W)$$, with "2×" the parameters and $$PP+1$$ activations.
>
> **What it means:**
>
> In Figure 5, device 0 starts with micro-batches 0 to 6 of the forward direction, while device 7 starts the reverse direction. The step has three phases. It fills up with plain forwards. In the middle, most cells are double: a forward and a backward overlapped. At the end it drains with plain backwards and leftover weight parts. The white gaps are the remaining bubbles, and there are few.
>
> The price is in the table: two copies of the parameters. The report says this "does not significantly increase the memory consumption since we use a large EP size". Our memory budget near the end of this page agrees: expert weights shrink 64 times, so a second stage on each GPU costs little.

Here are the three bubble formulas of Table 2, side by side.

$$
\text{1F1B: } (PP-1)(F+B) \qquad \text{ZB1P: } (PP-1)(F+B-2W) \qquad \text{DualPipe: } \left(\frac{PP}{2}-1\right)(F\&B+B-3W)
$$

Two symbols are new. $$W$$ is the time of the "backward for weights" part of a backward chunk. $$F\&B$$ is the time of one forward chunk and one backward chunk that run overlapped on one GPU, as in Figure 4. ZB1P is the schedule that the [ZeroBubble paper](https://arxiv.org/abs/2401.10241) calls ZB-H1 (its Table 2). That paper writes $$T_B$$ for the input part alone, so its $$T_F + T_B - T_W$$ is the same number as $$F + B - 2W$$ here.

Why is $$W$$ subtracted twice? Look again at the last GPU of a one-way pipeline.

- **Once, because the gradient travels faster.** The stage before needs only the input part, which takes $$B - W$$. So the last gradient crosses the $$PP - 1$$ other stages in $$(PP - 1)(B - W)$$.
- **Once more, because the weight parts fill the wait.** The last GPU keeps $$PP - 1$$ of its weight parts for the end. It does them while that gradient travels, so $$(PP - 1)W$$ of the wait becomes work.

Together with the wait $$(PP - 1)F$$ at the start, that leaves $$(PP - 1)(F + B - 2W)$$.

The report prints the DualPipe formula with no derivation. Its first bracket is the "half the stages" factor that we just derived. For the second bracket we have no short proof, so we tested it. We copied the list of steps from [DeepSeek's released code](https://github.com/deepseek-ai/DualPipe) and replayed it with toy times.

The report does not print real values of $$F$$, $$B$$ and $$W$$. Take $$F = 1$$, $$B = 2$$, of which $$W = 1$$ is the weight part. Assume no gain from overlapping compute, so $$F\&B = F + B = 3$$.

| Schedule | Formula with the toy times | 4 stages | 16 stages (V3) |
|---|---|---|---|
| 1F1B | $$(PP-1) \times 3$$ | 9 | 45 |
| ZB1P | $$(PP-1) \times (3 - 2)$$ | 3 | 15 |
| Two ends, plain chunks (our toy) | $$(PP/2-1) \times 3$$ | 3 | 21 |
| DualPipe | $$(PP/2-1) \times (3 + 2 - 3)$$ | 2 | 14 |

Check one cell by hand: DualPipe at 16 stages is $$(16/2 - 1) \times (3 + 2 - 3) = 7 \times 2 = 14$$ units. The replay gives the same numbers, for every GPU:

```
6d. The two split-backward schedules, replayed with F = 1, B = 2 (of which W = 1), F&B = 3
    4 stages, 8 micro-batches: idle time per GPU  ZB1P 3 (formula 3)   DualPipe 2 (formula 2), activations held 5
    8 stages, 16 micro-batches: idle time per GPU  ZB1P 7 (formula 7)   DualPipe 6 (formula 6), activations held 9
   16 stages, 32 micro-batches: idle time per GPU  ZB1P 15 (formula 15)   DualPipe 14 (formula 14), activations held 17
```

The last column is the $$PP + 1$$ of Table 2, for 4, 8 and 16 stages. With uneven times, for example an input part longer than a forward, the chunks no longer line up. The replay can then differ from the formula. Against ZB1P, the gain in the formula looks small: 14 against 15. The large gain is the network time that Figure 4 hides, and the bubble formulas do not show it.

DeepSeek open-sourced DualPipe in February 2025. The repository also has DualPipeV, a "cut-in-half" variant that the README credits to Sea AI Lab. Its table gives DualPipeV the same bubble formula on half the devices.

## Sending tokens across nodes

DualPipe can only hide the network time if the network part is fast. The report's all-to-all design is a direct answer to the H800's links. "All-to-all" means that every GPU of a group may send tokens to every other GPU of the group, and get them back.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §3.2.2 · pages 13 and 14
> [![Page 13: NVLink offers 160 GB/s, about 3.2 times IB at 50 GB/s; each token goes to at most 4 nodes, first over IB to the GPU with the same in-node index, then forwarded via NVLink, highlighted](/img/deepseek/papers/p3-alltoall.png)](/img/deepseek/papers/p3-alltoall.png)
> [![Page 14: the routing could scale to a maximum of 13 experts, and only 20 SMs are enough to use the full IB and NVLink bandwidth, highlighted](/img/deepseek/papers/p3-sms.png)](/img/deepseek/papers/p3-sms.png)
>
> **What it says:** "NVLink offers a bandwidth of 160 GB/s, roughly 3.2 times that of IB (50 GB/s)". So each token goes to "at most 4 nodes". It travels "via IB to the GPUs with the same in-node index on its target nodes", then is "forwarded via NVLink". With this design "only 20 SMs are sufficient to fully utilize the bandwidths of IB and NVLink".
>
> **What it means:**
>
> The rule "at most 4 nodes" is the node-limited routing of [the architecture page](deepseek-2-the-v3-architecture.md). It caps the slow traffic per token at 4 sends, whatever experts it picks. The report adds that a token could pick up to 13 experts (4 nodes × 3.2 experts per node) at the same network cost; V3 uses 8.

{{FIG:route|The path of one token. It crosses InfiniBand once per target node, to the GPU with the same number, then NVLink copies it to the GPUs that hold its experts.}}

An SM (streaming multiprocessor) is one of the independent processing units of an NVIDIA GPU. DeepSeek reserves 20 of them to move data and leaves the rest to compute, so the two run at the same time.

The custom kernels behind this became DeepEP, an open-source library for expert-parallel communication, released in February 2025.

## How much memory does the model state take?

Without tensor parallelism, each GPU must hold more of the model. Our script makes a rough budget. It assumes even stages, and two stages on each GPU because of DualPipe's two copies. It uses the formats the report states: BF16 weights, 32-bit gradients and master weights, BF16 AdamW moments.

The budget counts the model state only, in bytes. The formula is ours:

$$
\text{bytes on a GPU} = P \times (2 + 4) + \frac{P_{\text{shared}} \times 8}{128} + \frac{P_{\text{expert}} \times 8}{2}
$$

$$P$$ is the number of parameters a GPU holds. Each one needs 2 bytes for its BF16 weight and 4 for its 32-bit gradient. The optimizer state needs 8 more bytes: 4 for the master weight and 2 for each of the two AdamW moments. ZeRO-1 divides that state by the number of copies. $$P_{\text{shared}}$$, the part outside the routed experts, has 128 copies in a stage. $$P_{\text{expert}}$$, the routed experts, has 2.

A small example: 1B parameters with no sharing need $$10^9 \times (6 + 8) = 14$$ GB. For V3, count the routed experts first. There are 58 expert layers, and the multi-token prediction module adds one more. Each has 256 experts of three matrices: $$59 \times 256 \times 3 \times 7{,}168 \times 2{,}048 = 665.2\text{B}$$. Everything else, mostly attention, adds 17.45B. For one GPU, two divisions follow. The shared part is $$17.45\text{B} \times 2/16 = 2.18\text{B}$$, for two stages of 16. The expert part is $$665.2\text{B} \times 2/(16 \times 64) = 1.30\text{B}$$, because experts are also split 64 ways. The script does the rest:

```
7. Rough memory budget per GPU (DERIVED; our reading of the plan, not a number from the paper)
   parameters outside the routed experts: 17.5B   routed experts: 665.2B   (main model 671.0B + MTP module)
   per GPU: 2.18B non-expert + 1.30B routed-expert parameters = 3.48B (4 routed experts per layer per GPU)
   BF16 weights + FP32 gradients: 20.9 GB
   FP32 master weights + BF16 Adam moments (8 bytes per parameter): 27.8 GB without sharing, 5.3 GB with ZeRO-1
   total for the model state: 26.2 GB of 80 GB; the rest is for activations and buffers
   the whole model state on ONE GPU would be 9.6 TB
```

The surprise is how small the expert share is. Routed experts are 97% of the parameters, but a GPU holds only 4 of 256 per layer, so they shrink 64 times. What stays large is the attention and shared part, which every GPU of a stage keeps whole. ZeRO-1 cuts its optimizer state 128 ways. The 80 GB is our assumption: the papers do not state the H800's memory, and the H100 SXM has 80 GB.

Check the three terms by hand. Weights and gradients: $$3.48\text{B} \times 6 = 20.9$$ GB. Shared optimizer state: $$2.18\text{B} \times 8 / 128 = 0.14$$ GB. Expert optimizer state: $$1.30\text{B} \times 8 / 2 = 5.2$$ GB. The sum is 26.2 GB.

One assumption matters here. DualPipe keeps a second, mirrored copy of every stage on other GPUs. We do not count it as a ZeRO-1 copy, because the report does not say how the state is shared. If it does count, both optimizer terms halve, and the total falls to 23.6 GB.

That leaves about 54 GB for everything else: activations, network buffers and work space. We cannot say how full the GPUs were, because the report does not give those sizes. The stages are not even either. GPU 0 holds both the embedding and the output head, which need 11.1 GB for weights and gradients alone.

The report does name three ways in which DeepSeek saved memory.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §3.2.3 · page 14
> [![Section 3.2.3 with three techniques: recompute all RMSNorm operations and MLA up-projections during back-propagation, EMA stored in CPU memory and updated asynchronously, and the shallowest and deepest layers on the same PP rank, highlighted](/img/deepseek/papers/p3-memsave.png)](/img/deepseek/papers/p3-memsave.png)
>
> **What it says:** they "recompute all RMSNorm operations and MLA up-projections during back-propagation". The exponential moving average of the weights is "stored in CPU memory and are updated asynchronously". And DualPipe puts "the shallowest layers (including the embedding layer) and deepest layers (including the output head) of the model on the same PP rank".
>
> **What it means:**
>
> The backward pass needs the values that the forward pass computed. Storing all of them costs memory; computing some again costs time. Normalisation and MLA's up-projections are cheap to compute and large to store, so DeepSeek throws them away and recomputes them. It trades a little arithmetic for a lot of memory.
>
> The moving average is a smoothed copy of the weights, used to judge how the model would do after the learning rate decays. It is useful but not urgent, so it lives in ordinary CPU memory and updates in the background. The last trick uses DualPipe's layout. GPU 0 holds the first and the last stage, so the embedding and the output head, shared with the MTP module, sit together.

> [!TAKEAWAYS]
> - The cluster had **2,048 H800 GPUs** in 256 nodes of 8. The H800 is an H100-class chip whose NVLink was cut from 900 to **400 GB/s**.
> - The plan used **16-way pipeline**, **64-way expert** and **ZeRO-1 data** parallelism, and **no tensor parallelism**, which the weak NVLink would have made slow.
> - By division: 128 GPUs for each stage, two expert groups of 64 GPUs, and **4 routed experts** of each MoE layer on a GPU.
> - A plain pipeline leaves each GPU idle for $$(PP-1)(F+B)$$ time units: 9 of 33 in our toy with 4 stages.
> - Cross-node expert traffic made the compute-to-network ratio about **1:1**. **DualPipe** pairs a forward chunk with a backward chunk, so the network time hides under compute.
> - DualPipe feeds micro-batches from both ends, at the cost of two parameter copies. In our plain toy, that alone cut the idle time from 9 units to 3.
> - Each token crosses InfiniBand to **at most 4 nodes**, and 20 of a GPU's processing units are enough to move the data.
> - Our rough budget puts the model state at **26.2 GB** on each GPU. Routed experts are 97% of the parameters, but each GPU holds only 4 of 256.

**Next.** The schedule saves time. The number format saves time, memory and network at once. [The page on FP8](deepseek-fp8-training.md) shows how V3 did most of its arithmetic on one-byte numbers without breaking the run.

## References

- DeepSeek-AI (2024). DeepSeek-V3 Technical Report. [arXiv 2412.19437](https://arxiv.org/abs/2412.19437)
- Zhao et al. (2025). Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures (ISCA 2025). [arXiv 2505.09343](https://arxiv.org/abs/2505.09343)
- An et al. (2024). Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning (SC24). [arXiv 2408.14158](https://arxiv.org/abs/2408.14158)
- Qi et al. (2023). Zero Bubble Pipeline Parallelism. [arXiv 2401.10241](https://arxiv.org/abs/2401.10241)
- Code: [DualPipe](https://github.com/deepseek-ai/DualPipe), [DeepEP](https://github.com/deepseek-ai/DeepEP), [open-infra-index](https://github.com/deepseek-ai/open-infra-index)
- Our scripts: `code/deepseek/part3_numbers.py`, `figs_part3.py`, `shots_part3.py`, `sketches_p3.mjs`

<!--PAGE
slug: deepseek-fp8-training
title: "FP8: What One Byte Can Hold, and Why Groups Need Scales"
description: "FP8 from the bits up: what one byte can hold, how to round by hand, why one scale for a whole tensor breaks, and how 1 x 128 tiles repair it."
-->

[The page before this one](deepseek-dualpipe-and-the-training-cluster.md) showed how 2,048 GPUs shared the training of DeepSeek-V3. This page is about the numbers inside those GPUs. Most of V3's matrix products ran on numbers that take **one byte**, where the usual formats take two or four.

One byte can hold only 256 different values. So the question of this page is how a 671B-parameter model can learn from arithmetic that coarse. We build the format from its bits, break it with one large number, and then repair it the way DeepSeek did. A small experiment on a laptop CPU shows each step. [The page after this one](deepseek-fp8-sums-and-mixed-precision.md) adds such numbers up.

## Why train in 8 bits

This is the part of the report that other labs studied most closely. V3 does most of its matrix products in **FP8**. The report says it was the first time FP8 training was validated "on an extremely large-scale model".

The reason is speed and space. The report says FP8 "theoretically doubles the computational speed compared with the original BF16 method". FP8 numbers also take half the memory and half the network traffic of BF16, the 16-bit format that most training uses.

## What eight bits can hold

A floating-point number is scientific notation in binary: a sign, an exponent and a mantissa. The exponent says which power of two the number is near. The mantissa says how far it is above that power.

> [!DEFINITION] FP32, BF16 and FP8
> **FP32** uses 32 bits: 8 for the exponent, 23 for the mantissa. **BF16** uses 16 bits: the same 8-bit exponent, so almost the same range, but only 7 mantissa bits. **FP8** uses 8 bits in two common forms. **E4M3** has 4 exponent and 3 mantissa bits, and its largest number is 448. **E5M2** has 5 and 2: more range, less precision.

{{FIG:formats|The bits of four number formats. Every bit of exponent buys range and every bit of mantissa buys precision. FP8 E4M3 can hold numbers up to 448, with only 8 steps between 1 and 2.}}

V3 uses E4M3 for all its FP8 numbers. The format comes from a paper by NVIDIA, Arm and Intel ([Micikevicius et al., 2022](https://arxiv.org/abs/2209.05433), Table 1). Its eight bits are one sign bit, four exponent bits and three mantissa bits, and they stand for this number:

$$
x = (-1)^{S} \times 2^{E - 7} \times \left(1 + \frac{M}{8}\right)
$$

$$S$$ is the sign bit, 0 or 1. $$E$$ is the four exponent bits read as a whole number, from 1 to 15. $$M$$ is the three mantissa bits read as a whole number, from 0 to 7. So $$M/8$$ moves the value in steps of one eighth between one power of two and the next. The $$-7$$ is a choice called the bias. It puts 1 near the middle of the range, so the format has room for both large and small numbers.

Try the byte `0 1000 100`. The sign is 0, so the number is positive. $$E = 8$$ gives $$2^{8-7} = 2$$. $$M = 4$$ gives $$1 + 4/8 = 1.5$$. The number is $$2 \times 1.5 = 3$$.

Two limits follow from the same equation. The largest value has $$E = 15$$ and $$M = 6$$: $$2^{8} \times 1.75 = 448$$. (The code with $$M = 7$$ is kept for "not a number".) The smallest normal value has $$E = 1$$ and $$M = 0$$: $$2^{-6} = 0.015625$$. 
Below that, the code $$E = 0$$ marks a special band. Here the leading 1 is dropped, and the power stays at $$2^{-6}$$:

$$
x = (-1)^{S} \times 2^{-6} \times \frac{M}{8} = (-1)^{S} \times M \times 2^{-9}
$$

The values are plain steps of $$2^{-9} = 0.00195$$, from $$M = 7$$ down to 0. For example, the byte `0 0000 010` is $$2 \times 0.00195 = 0.0039$$. Without this band, zero would have no code, and the values would jump from 0.0156 straight to nothing.

### Rounding a number by hand

Storing a number in FP8 means moving it to the nearest value that the equation can make. Take 300.

1. Find the power of two below it: $$2^{8} = 256$$.
2. Divide: $$300 / 256 = 1.172$$. That is $$1 + 1.375/8$$.
3. The mantissa must be a whole number of eighths. 1.375 rounds to 1.
4. Build the number again: $$256 \times (1 + 1/8) = 288$$.

So 300 is stored as 288, an error of 4%. The next value up is $$256 \times (1 + 2/8) = 320$$, which is further away. From 256 up, the only values left are 256, 288, 320, 352, 384, 416 and 448, which is the end of the range.

{{SK:d3_line|In short: between 1 and 2, FP8 has only the eight marks of a coarse ruler. The number 1.1 must move to the nearest mark, 1.125. Between 256 and 512 the marks are 32 apart, so 300 moves to 288.}}

The same steps work for any normal number up to 448. A larger number has no place in the format, so it must be scaled down first. Our script does them in pure Python, and real PyTorch casts to `torch.float8_e4m3fn` give the same values:

```
8. FP8 E4M3 by hand: value = 2^(E-7) x (1 + M/8) for E = 1..15; below 2^-6 the steps are 2^-9
   largest: E = 15, M = 6: 2^8 x (1 + 6/8) = 448   smallest normal: 2^-6 = 0.015625   smallest above zero: 2^-9 = 0.00195312
        300 -> 2^8 x (1 + 1/8) = 288   (error 4.0%)
        1.1 -> 2^0 x (1 + 1/8) = 1.125   (error 2.3%)
       2.24 -> 2^1 x (1 + 1/8) = 2.25   (error 0.4%)
    0.00448 -> 2 x 2^-9 = 0.00390625   (error 12.8%)
```

```
A. FP8 E4M3 (4 exponent bits, 3 mantissa bits)
   largest number: 448   smallest normal: 0.015625   smallest above zero: 0.00195312
          1 -> stored as 1
        1.1 -> stored as 1.125
        0.3 -> stored as 0.3125
        300 -> stored as 288
      0.004 -> stored as 0.00390625
     0.0001 -> stored as 0
   between 1 and 2 there are only 8 steps: 1, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75, 1.875, 2
```

Two kinds of damage show up. First, a number moves to the nearest mark. Second, very small numbers fall off the bottom: 0.0001 becomes 0.

The first kind has a limit, for every normal number up to 448:

$$
\frac{|\mathrm{fp8}(x) - x|}{|x|} \le \frac{1}{16} = 6.25\%
$$

Three moves show why. Let $$p$$ be the power of two just below $$|x|$$. The marks near $$x$$ are $$p/8$$ apart. The nearest mark is at most half a step away, so the move is at most $$p/16$$. And $$|x|$$ is at least $$p$$, so the move divided by $$|x|$$ is at most $$1/16$$.

The worst real case is 1.0625, halfway between 1 and 1.125: it moves by 0.0625, which is 5.9%. So the error follows the size of the number. That is why FP8 can hold 0.02 and 400 in one format.

## Why one scale for a whole tensor breaks

FP8 has a narrow window of sizes, from about 0.002 to 448. Real activations do not sit in that window by themselves. So before a group of numbers is stored, every number in it is multiplied by one shared **scale** that moves the largest one to 448. This is called **quantization**. To read the numbers back, divide by the same scale. The report describes this rule in words (Section 3.3.2), and the letters are ours:

$$
s = \frac{448}{\max_{i \in G} |x_i|}, \qquad q_i = \mathrm{fp8}(s \, x_i), \qquad \hat{x}_i = \frac{q_i}{s}
$$

$$G$$ is the group that shares one scale. $$x_i$$ is one number of the group, and the bars mean its size without the sign. $$s$$ is the scale, chosen so that the largest number in the group lands on 448. $$\mathrm{fp8}$$ is the rounding of the last section. $$q_i$$ is the stored one-byte number, and $$\hat{x}_i$$ is what comes back. If every number in the group is 0, the bottom would be 0. Code therefore puts a tiny floor under it, such as $$10^{-12}$$ in our script.

Work it for a group of four numbers: 0.5, −1.2, 2.0 and 0.01. Follow the smallest one.

1. The largest size is 2.0, so $$s = 448 / 2 = 224$$.
2. $$0.01 \times 224 = 2.24$$. FP8 stores 2.25, as in the table above.
3. Back: $$2.25 / 224 = 0.010045$$. The error is 0.4%.

Now change one number. The group is 0.5, −1.2, **1,000** and 0.01.

1. The largest size is 1,000, so $$s = 448 / 1{,}000 = 0.448$$.
2. $$0.01 \times 0.448 = 0.00448$$. That is below the smallest normal value, in the band of plain steps. FP8 stores $$2 \times 2^{-9} = 0.0039$$.
3. Back: $$0.0039062 / 0.448 = 0.00872$$. The error is 12.8%.

```
A2. Worked example: scale, round, scale back
   group [0.5, -1.2, 2.0, 0.01]: scale = 448 / 2 = 224
      0.01 x scale = 2.24 -> FP8 2.25 -> back 0.010045  (error 0.4%)
   group [0.5, -1.2, 1000.0, 0.01]: scale = 448 / 1000 = 0.448
      0.01 x scale = 0.00448 -> FP8 0.0039062 -> back 0.0087193  (error 12.8%)
```

{{SK:d3_scale|In short: the largest number of a group sets the scale for all of them. Next to 2, the number 0.01 comes back with 0.4% error. Next to 1,000, it is pushed to the bottom of the range and comes back 12.8% wrong.}}

The number, the format and the rounding did not change. Only the company changed. A number that is much larger than the rest of its group is an **outlier**, and transformer activations have them.

> [!DEFINITION] Tensor Cores and CUDA cores
> Two kinds of arithmetic units on an NVIDIA GPU. **Tensor Cores** do matrix products very fast, in a few fixed number formats. **CUDA cores** are the general units: slower for matrix products, but they can do any operation.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · Figure 7 and §3.3.2 · page 16
> [![Figure 7 of the report: (a) fine-grained quantization, with one scaling factor per 1 x NC strip of the input and per NC x NC block of the weight, applied on CUDA cores after the Tensor Core product; (b) accumulation in Tensor Cores for 4 WGMMAs, then promotion to FP32 registers on CUDA cores every NC elements](/img/deepseek/papers/p3-fig7.png)](/img/deepseek/papers/p3-fig7.png)
> [![The fine-grained quantization paragraph on page 16, with highly sensitive to activation outliers, 1x128 tile basis per token per 128 channels and 128x128 block basis highlighted](/img/deepseek/papers/p3-tiles.png)](/img/deepseek/papers/p3-tiles.png)
>
> **What it says:** standard practice scales "the maximum absolute value of the input tensor to the maximum representable value of FP8". This makes training "highly sensitive to activation outliers". DeepSeek instead groups "on a 1x128 tile basis (i.e., per token per 128 channels)" for activations and "on a 128x128 block basis" for weights.
>
> **What it means:**
>
> One scale for a whole tensor works if the numbers are of similar size. But transformer activations have outliers: a few values hundreds or thousands of times larger than the rest. The outlier sets the scale, as the 1,000 did in our group of four. The ordinary numbers get pushed down towards the bottom of the window, where steps are coarse or zero.
>
> The fix is to give small groups their own scale. An outlier then damages only its own group of 128 numbers. Everyone else keeps a scale that fits them. In Figure 7 (a), the small coloured squares are those scales, one per strip of the input and one per block of the weight.

{{FIG:scaling|Who shares a scale with an outlier. With one scale per tensor, every number does. With 1 × 128 tiles, only the numbers in the outlier's row-piece do; with 128 × 128 blocks, its whole block does.}}

One detail returns later on this page. DeepSeek also uses scales that are a power of two, because such a scale changes only the exponent and adds no rounding of its own:

$$
s_2 = 2^{\lfloor \log_2 s \rfloor}
$$

$$s$$ is the plain scale from before, and the half brackets mean "round down to a whole number". Rounding down keeps the largest number inside the range: it lands above 224 and at most at 448. For a largest number of 1,000, the plain scale is 0.448. Its $$\log_2$$ is $$-1.16$$, which rounds down to $$-2$$, so $$s_2 = 2^{-2} = 0.25$$. Then 1,000 becomes 250. The nearest FP8 value is 256, and it comes back as $$256 / 0.25 = 1{,}024$$, an error of 2.4%. All of that error is the FP8 rounding, and none comes from the scale. V3 uses these scales for some of the activations it saves or sends (report, page 18). The report gives the rule in words; the formula is ours.

### What the scales cost

Smaller groups mean more scales to store. If one scale takes 4 bytes and serves $$n$$ numbers of one byte, the bytes for each number are

$$
\text{bytes for each number} = 1 + \frac{4}{n}
$$

For a 1 × 128 tile that is $$1 + 4/128 = 1.031$$, so the scales add 3.1%. For a 128 × 128 block, $$n = 16{,}384$$ and they add 0.02%. A private scale for every number would need 5 bytes, more than plain FP32. The report does not state the format of its scales, so the 4 bytes are our assumption. This sum is ours too. It shows why a group cannot be tiny, and the page on FP8 sums gives a second reason for 128.

## The three products of a linear layer

FP8 is for matrix products, so here are the ones that a layer needs. The experiment below uses the second one.

> [!DEFINITION] GEMM
> General matrix multiply: the product of two matrices, the operation that fills most of a transformer's time. A linear layer needs three in training. **Fprop** is the forward product. **Dgrad** gives the gradient for the layer's input. **Wgrad** gives the gradient for its weights.

The three products, for a layer with input $$X$$, weights $$W$$ and output $$Y$$:

$$
Y = X W, \qquad G_X = G \, W^{\top}, \qquad G_W = X^{\top} G
$$

$$G$$ is the gradient that arrives from the next layer. $$G_X$$ is the gradient for the input, and $$G_W$$ is the gradient for the weights. In order, they are Fprop, Dgrad and Wgrad.

The two backward products come from the chain rule. One output is $$Y_{ij} = \sum_k X_{ik} W_{kj}$$. Raise the input $$X_{ik}$$ by a tiny $$\delta$$, and output $$Y_{ij}$$ moves by $$W_{kj} \delta$$. $$G_{ij}$$ says how much the loss moves for each unit of $$Y_{ij}$$, so the loss moves by $$G_{ij} W_{kj} \delta$$. The gradient is that move divided by $$\delta$$: $$G_{ij} W_{kj}$$. Input $$X_{ik}$$ feeds every output $$j$$ of its row, so add over $$j$$: $$\sum_j G_{ij} W_{kj}$$. That sum is entry $$(i, k)$$ of $$G W^{\top}$$. The same steps for the weight $$W_{kj}$$ add over the tokens $$i$$, which gives $$\sum_i X_{ik} G_{ij}$$, entry $$(k, j)$$ of $$X^{\top} G$$. Look at what each product adds over. Fprop adds over the channels $$k$$ of one token, so a 1 × 128 tile fits it. Wgrad adds over the tokens $$i$$ of one channel, so it needs groups of 128 tokens with one scale: 128 × 1 tiles. The old scales do not fit the new groups, so V3 must scale those activations again.

These are the standard equations of backpropagation, and the names of the three products are the report's.

Try the smallest case: one token with two channels, $$X = [2, 3]$$, weights 4 and 5 in one column, and $$G = 2$$. Fprop gives $$2 \times 4 + 3 \times 5 = 23$$. Dgrad gives $$2 \times [4, 5] = [8, 10]$$. Wgrad gives $$2 \times [2, 3]$$, so 4 and 6.

## Our experiment: one scale against small groups

Now the real test, on a full matrix. Our script builds a 128 × 1,024 activation matrix of random normal numbers. That is 131,072 numbers: 128 tokens, each with 1,024 channels. It quantizes the matrix three ways: one scale, 1 × 128 tiles and 128 × 128 blocks. The tile function is short:

```python
def per_tile(x, n=128):
    """One scale per row-piece of n channels (1 x n tiles): per token, per 128 channels."""
    r, c = x.shape
    t = x.reshape(r, c // n, n)
    scale = FMAX / t.abs().amax(dim=2, keepdim=True).clamp(min=1e-12)
    return to_fp8_and_back(t, scale).reshape(r, c)
```

The reshape cuts each row into pieces of 128. `amax` finds the largest size in each piece. Each piece gets its own scale. The shared function then clamps, casts to FP8 and divides the scale back out.

We measure the damage with one number, the relative error of the ordinary numbers. This is the standard measure for a list:

$$
\text{error} = \frac{\lVert \hat{x} - x \rVert}{\lVert x \rVert}
$$

$$x$$ is the list of the true numbers and $$\hat{x}$$ is what came back. The double bars are the length of a list: square every entry, add them up, take the root. For two numbers 3 and 4 that come back as 3 and 5, the error is $$\sqrt{0^2 + 1^2} / \sqrt{3^2 + 4^2} = 1/5 = 20\%$$.

First, one outlier of growing size, put at row 5, column 300. We measure the error of all the other numbers:

```
B. Activation matrix 128 x 1024, random normal (typical |x| about 0.8), one outlier at row 5, column 300
    outlier |      error of the ordinary numbers       |   ordinary numbers turned into 0  
            |       tensor    1x128 tile   128x128 blk |     tensor       tile      block
          0 |       2.65%         2.57%         2.63% |      0.00%      0.00%      0.00%
        100 |       2.67%         2.57%         2.63% |      0.01%      0.00%      0.00%
      1,000 |       2.65%         2.57%         2.63% |      0.19%      0.00%      0.03%
     10,000 |       2.72%         2.57%         2.65% |      1.78%      0.00%      0.24%
    100,000 |      12.56%         2.60%         5.07% |     17.28%      0.02%      2.14%
   for comparison: BF16 (7 stored mantissa bits) gives 0.17% on the same numbers
```

The result surprised us a little, and it is worth reading slowly. E4M3 has a floating exponent, so moderate outliers do almost no harm even with one scale. Up to 10,000, the error stays near 2.7%, although 1.78% of the numbers already become zero. At 100,000, the next size we tried, one scale breaks: 12.56% error, and 17.28% of the ordinary numbers become zero. Tiles stay at 2.6% from the first row to the last. Blocks are in between, because the outlier's block is 128 rows tall.

{{SCENE:ds_p3_scale|Our FP8 test as a landscape. The floor is the 128 × 1,024 matrix; each plate is one 1 × 128 tile. One outlier of 100,000 stands in it like a tower. With one scale for the whole tensor, every plate shares its scale: the error of the ordinary numbers is 12.56% and 17.28% of them turn into zero. With 128 × 128 blocks, only one column of plates shares it: 5.07% and 2.14%. With 1 × 128 tiles, one plate does: 2.60% and 0.02%.}}

Why so many zeros? A stored value below half of the smallest step, $$2^{-10}$$, rounds to zero. Undo the scale, and you get the size below which an ordinary number is lost:

$$
|x| < \frac{2^{-10} \times A}{448} = \frac{A}{458{,}752}
$$

$$A$$ is the largest size in the group. This holds for the plain scale $$448/A$$. For any other scale $$s$$, such as a power of two, the limit is $$2^{-10}/s$$. For $$A = 1{,}000$$, only numbers below 0.0022 are lost. For $$A = 100{,}000$$, everything below 0.218 is lost. A table of the normal distribution says that 17.3% of random normal numbers are that small. Our experiment lost 17.28%.

The counts explain the three results. With one scale, all 131,071 other numbers share a scale with the outlier. With blocks, the 16,383 others of its 128 × 128 block do. With tiles, only the 127 others of its tile do.

Second, a harder and more realistic case. In gradients, whole rows (tokens) can differ in size by many powers of ten. Appendix B.2 of the report calls these "token-correlated outliers". We multiply each row by $$10^{u}$$, with $$u$$ random between $$-S$$ and 0. So at $$S = 6$$, the smallest rows can be a million times smaller than the largest.

One number for the whole matrix would hide the small rows, because the large rows fill the sum. So here we take the error of each row and then the average over the $$R$$ rows:

$$
\text{row error} = \frac{1}{R} \sum_{i=1}^{R} \frac{\lVert \hat{x}_i - x_i \rVert}{\lVert x_i \rVert}
$$

$$x_i$$ is row $$i$$ and $$\hat{x}_i$$ is what came back. Take two rows with one number each, 100 and 1, that come back as 100 and 0. The error of the whole list is $$1 / \sqrt{100^2 + 1^2} = 1\%$$. The row error is $$(0\% + 100\%) / 2 = 50\%$$, and it shows that a row is gone.

The table calls this matrix $$G$$, for gradient. $$W$$ is a weight matrix, and $$W^{\top}$$ is $$W$$ with rows and columns swapped. The product $$G W^{\top}$$ is Dgrad, so the right half measures that product. There, $$W$$ is always stored with 128 × 128 block scales, as in V3, and only the scales of $$G$$ change.

```
C. Rows (tokens) of very different sizes: row i is multiplied by 10**u, u uniform in [-S, 0]
   (activation gradients look like this: some tokens carry far larger values than others)
   error = mean over rows of each row's relative error, so small rows count as much as large ones
     S |              error of G              |            error of G W^T           
       |     tensor         tile        block |     tensor         tile        block
     0 |      2.64%        2.56%        2.66% |      3.74%        3.67%        3.73%
     2 |      2.64%        2.58%        2.64% |      3.74%        3.70%        3.72%
     4 |      2.75%        2.57%        2.68% |      3.82%        3.70%        3.78%
     6 |     17.52%        2.57%       16.31% |     18.30%        3.68%       17.14%
     8 |     31.53%        2.56%       30.85% |     32.20%        3.69%       31.53%
```

{{FIG:fp8err|Our FP8 test on random data. A: one outlier in the matrix; one scale fails at 100,000, the largest outlier we tried. B: rows of very different sizes; one scale and 128 × 128 blocks fail when rows differ by up to a million times, while 1 × 128 tiles stay at 2.6%.}}

At $$S = 6$$, both one scale and 128 × 128 blocks lose the small rows: about 17% error, and about 31% at $$S = 8$$. The 1 × 128 tiles do not care, because every token gets its own scales. The right half of the table shows that the damage survives a matrix product with a weight matrix. This is why V3 uses tiles for activations and blocks only for weights, which are smooth.

The report learned the same lesson the hard way, in an appendix:

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · Appendix B.2 · pages 47 and 48
> [![Appendix B.2 on page 47: an experiment quantizing all Dgrad tensors block-wise, with block-wise quantization of activation gradients leads to highlighted](/img/deepseek/papers/p3-blockwise.png)](/img/deepseek/papers/p3-blockwise.png)
> [![Page 48: model divergence on an MoE model comprising approximately 16B total parameters, and token-correlated outliers, highlighted](/img/deepseek/papers/p3-blockwise2.png)](/img/deepseek/papers/p3-blockwise2.png)
>
> **What it says:** quantizing activation gradients with 128 × 128 blocks, like weights, "leads to model divergence on an MoE model comprising approximately 16B total parameters", trained for about 300B tokens. The authors guess the cause: gradients are imbalanced among tokens, "resulting in token-correlated outliers".
>
> **What it means:**
>
> Blocks would have been simpler. A block can be transposed for the backward pass without re-scaling, while a 1 × 128 tile must become a 128 × 1 tile. DeepSeek tried the simple way, and a 16B model diverged: its loss blew up and never came back. Our part C shows how that could happen, on random numbers. One huge token row sets the scale for 127 quiet rows, and the quiet rows lose their detail or drop to zero.

> [!TAKEAWAYS]
> - **FP8 E4M3** stores a sign and a normal size of $$2^{E-7} \times (1 + M/8)$$: eight steps between two powers of two, nothing above 448, and a rounding error of at most 6.25% for a normal number.
> - Before storing, a group of numbers is multiplied by one **scale** that moves its largest number to 448. A power-of-two scale moves it to between 224 and 448, and adds no rounding of its own.
> - One outlier in a group pushes every other number towards zero. With the plain scale, numbers smaller than the outlier divided by 458,752 become exactly zero.
> - V3 gives each **1 × 128** activation tile and each **128 × 128** weight block its own scale. In our CPU test, tiles kept 2.6% error where one scale reached 31%.
> - Block scales for activation gradients made a 16B model diverge. The report blames outliers that follow whole tokens.

**Next.** The numbers are stored well. Now they must be multiplied and added, thousands at a time. [FP8 sums](deepseek-fp8-sums-and-mixed-precision.md) shows how the chip loses small numbers in a long sum, how V3 stops that, and which parts never went to FP8.

## References

- DeepSeek-AI (2024). DeepSeek-V3 Technical Report. [arXiv 2412.19437](https://arxiv.org/abs/2412.19437)
- Micikevicius et al. (2022). FP8 Formats for Deep Learning. [arXiv 2209.05433](https://arxiv.org/abs/2209.05433)
- Our scripts: `code/deepseek/part3_fp8.py`, `part3_numbers.py`, `figs_part3.py`, `shots_part3.py`, `sketches_p3.mjs`

<!--PAGE
slug: deepseek-fp8-sums-and-mixed-precision
title: "FP8 Sums: How DeepSeek-V3 Kept One-Byte Training Exact Enough"
description: "Why a long FP8 sum loses small numbers, the move to FP32 every 128 products, what stays in a wider format, and how later models were trained."
-->

[The page before this one](deepseek-fp8-training.md) stored numbers in one byte and gave each group of 128 its own scale. This page puts those numbers to work in matrix products. It is the last of four pages on how DeepSeek-V3 was trained.

Two questions carry the page. How do you add thousands of coarse products without losing the small ones? And which numbers must never be coarse? Then we look at whether the run held, and at how the later models changed the recipe.

## The second problem: adding up

A matrix product is a long sum. Each output number is a dot product: multiply pairs, then add up thousands of products.

$$
y = \sum_{k=1}^{K} a_k \, b_k
$$

$$a_k$$ and $$b_k$$ are the two numbers of pair $$k$$, and $$K$$ is how many pairs there are. This is the textbook dot product. In the report's test, $$K$$ = 4,096. The products of FP8 numbers are fine. The running sum needs more care, because the chip keeps only the top bits of it.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §3.3.2 · page 17
> [![The Increasing Accumulation Precision paragraph, with limited to retaining around 14 bits, maximum relative error of nearly 2% and copied to FP32 registers on CUDA Cores highlighted](/img/deepseek/papers/p3-accum.png)](/img/deepseek/papers/p3-accum.png)
> [![The end of the paragraph: setting NC = 128 elements, equivalent to 4 WGMMAs, is the minimal interval that improves precision without substantial overhead; and E4M3 on all tensors, highlighted](/img/deepseek/papers/p3-nc128.png)](/img/deepseek/papers/p3-nc128.png)
>
> **What it says:** the FP8 matrix units of the H800 add up with a precision "limited to retaining around 14 bits", far below FP32. For two random matrices with inner size 4,096, this gives "a maximum relative error of nearly 2%". The fix: every so often, the partial sums are "copied to FP32 registers on CUDA Cores". "Setting $$N_C$$ = 128 elements, equivalent to 4 WGMMAs" is the smallest interval that helps without much slowdown. The page also says V3 uses E4M3 "on all tensors".
>
> **What it means:**
>
> Picture adding up a long shopping list on a calculator that shows only four digits. The first items are fine. But once the total is in the thousands, small items like 0.35 vanish in the rounding, and the error grows with every line. The fix is to add 128 lines on the small calculator, write the subtotal on paper in full, clear the calculator, and continue.
>
> The cost is that Tensor Cores must stop and hand partial sums to slower CUDA Cores. DeepSeek hides that too: on the H800, two groups of threads take turns, so one copies while the other multiplies. The same stop is the moment to divide out the scales of each group, which we come to below.

A tiny version, with decimal digits. Say the register keeps 3 significant digits. The running sum is 100, and ten more products of 0.4 arrive.

- **All in the narrow register.** $$100 + 0.4 = 100.4$$, which is cut to 100. The same happens ten times. The result is 100. The true sum is 104, so the error is $$4 / 104 = 3.8\%$$.
- **In pieces.** Add the ten small products in a fresh register: 0.4, 0.8, 1.2, up to 4.0. Every one fits in 3 digits. Then add that subtotal to a wide total: $$100 + 4 = 104$$. The error is zero.

{{SCENE:ds_p3_pieces|The tiny version in 3D: a running sum of 100 and ten products of 0.4. Add them one at a time and each one vanishes. Then press “In pieces”: they are added to each other first, and the sum is 104. The plates are not to scale.}}

How much can one addition lose? Take a simple register that keeps the top 14 bits of each result and cuts the rest. If the running sum $$y$$ lies between $$2^{e}$$ and $$2^{e+1}$$, the last bit it keeps is worth $$2^{e-13}$$. Everything below that bit is cut:

$$
\text{loss in one addition} < 2^{e-13} \le \frac{|y|}{2^{13}} = \frac{|y|}{8{,}192}
$$

For a sum of 1,000, $$e = 9$$, because 1,000 lies between 512 and 1,024. The last bit is worth $$2^{-4} = 0.0625$$, so a product of 0.05 disappears. That is up to about 0.012% of the sum each time, and 4,096 additions can lose it again and again. A short sum of 128 products stays small, so its last bit is worth less. This bound is ours, and it is for the simple register.

The real chip differs in one way. The ISCA paper (page 6) names its format: **FP22**, with 1 sign bit, 8 exponent bits and 13 mantissa bits. It lines up 32 products at a time to the largest one and cuts off the bits below, and only then adds. So the loss follows the largest product, not the result. In $$1 - 1 + 2^{-16}$$, the last term is cut before the sum, and the result is 0. When large terms cancel, the error can be the whole answer.

{{SK:d3_loop|In short: a loop. Add 128 products in the fast, narrow register. Copy the subtotal to a wide FP32 total. Clear the register and go round again, 32 times for 4,096 products.}}

We cannot run the H800's Tensor Cores on a laptop, so we built a model of the idea. Our accumulator keeps only 14 significant bits and cuts off the rest after every addition. It adds products one at a time, not 32 together as the chip does. We add 4,096 products of FP8-rounded random numbers, for 4,096 dot products, two ways:

```python
for k in range(K):
    low = keep_bits(low + prod[:, k])                 # (1) everything in the narrow accumulator
    part = keep_bits(part + prod[:, k])               # (2) narrow accumulator for 128 terms...
    if (k + 1) % 128 == 0:
        total = (total + part).float().double()       # ...then moved into an FP32 total
        part.zero_()
```

```
D. SIMULATION: 4,096 dot products of length K = 4,096 (FP8-rounded random inputs)
   narrow accumulator for all 4,096 terms   max error 0.4638%   mean error 0.0643%
   narrow for 128 terms, then FP32          max error 0.0045%   mean error 0.0009%
   (error = |result - exact sum| / sum of |terms|, so it does not blow up when the sum is near zero)
```

The error here is measured against the size of the terms, not of the result:

$$
\text{error} = \frac{|\hat{y} - y|}{\sum_{k} |a_k \, b_k|}
$$

$$\hat{y}$$ is the result of the narrow sum and $$y$$ is the exact sum. The bottom adds the sizes of all products. In the tiny example above, the bottom is $$100 + 10 \times 0.4 = 104$$, and the error is $$4 / 104 = 3.8\%$$. Dividing by the result itself would explode when positive and negative products cancel to a sum near zero.

{{FIG:accum|Our simulation of a 14-bit accumulator. Adding all 4,096 products in it gives a worst-case error of 0.46%; moving the subtotal to FP32 every 128 products cuts it about 100 times. This is a model of the effect, not of the chip.}}

Moving the subtotal every 128 terms cuts the worst error of our 4,096 trials about 100 times. Do not set our 0.46% beside the report's "nearly 2%". The report does not say what it divides by, and its circuit is not our plain cut-off. Only the direction of the result carries over.

### Why 128 fits both ideas

The two repairs meet in one number. Products are added in pieces of 128, and scales also change every 128 numbers. Each piece has its own scales, so each subtotal must be scaled back before it joins the total. The report says this in words, and the equation is ours. It takes two moves:

1. A stored number is close to the true number times its scale. So $$a_k \approx q^{a}_{k} / s^{a}_{g}$$ and $$b_k \approx q^{b}_{k} / s^{b}_{g}$$, and the product of a pair is $$q^{a}_{k} q^{b}_{k} / (s^{a}_{g} s^{b}_{g})$$.
2. Inside one piece, all 128 pairs share the same two scales. A shared divisor can be taken out of the sum:

$$
\hat{y} = \sum_{g} \frac{\sum_{k \in g} q^{a}_{k} \, q^{b}_{k}}{s^{a}_{g} \, s^{b}_{g}}
$$

$$g$$ counts the pieces of 128 products. $$q^{a}_{k}$$ and $$q^{b}_{k}$$ are the stored one-byte numbers of pair $$k$$. $$s^{a}_{g}$$ and $$s^{b}_{g}$$ are the two scales of piece $$g$$, and $$\hat{y}$$ is the finished sum.

Take two pieces with subtotals 80 and 120. Their scale products are 8 and 4. The answer is $$80/8 + 120/4 = 10 + 30 = 40$$. Adding first gives 200, and no single scale can turn that into the right answer for every input. So the chip must stop at each piece anyway, and the move to FP32 comes at the same stop.

## What stays in higher precision

FP8 is not used everywhere. Figure 6 shows the plan for one linear layer.

The three products of that layer, **Fprop**, **Dgrad** and **Wgrad**, are on [the page before](deepseek-fp8-training.md#the-three-products-of-a-linear-layer).

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · Figure 6 and §3.3.1 · page 15
> [![Figure 6: the three GEMMs of a linear layer, Fprop, Dgrad and Wgrad, each taking FP8 inputs and accumulating in FP32, with BF16 inputs and outputs and FP32 master weights, weight gradients and optimizer states](/img/deepseek/papers/p3-fig6.png)](/img/deepseek/papers/p3-fig6.png)
> [![Page 15: original precision kept for the embedding module, the output head, MoE gating modules, normalization operators and attention operators, highlighted](/img/deepseek/papers/p3-fp8-keep.png)](/img/deepseek/papers/p3-fp8-keep.png)
>
> **What it says:** all three GEMMs of a linear layer run in FP8: Fprop (forward), Dgrad (gradient for the input) and Wgrad (gradient for the weights). Figure 6 shows each one with a sum in FP32. The original precision, BF16 or FP32, is kept for "the embedding module, the output head, MoE gating modules, normalization operators, and attention operators".
>
> **What it means:**
>
> The rule is: FP8 where the arithmetic is, high precision where the risk is. The linear layers hold almost all the FLOPs, so they go to FP8. The parts that are cheap or touchy stay wide. The gate picks experts, and a small rounding error there would send a token to the wrong expert. Normalisation divides by a computed size. The output head turns numbers into probabilities over 128K tokens.
>
> The FP32 sum is the two-step sum of this page: 128 products in the narrow register, then FP32.
>
> Note the converters in the figure, marked "To FP8" and "To BF16". Every arrow is a cast with its own fine-grained scale. The master copy of every weight stays in FP32, and the FP8 weights are made from it. Some FP8 activations live longer: V3 saves them for the backward pass or sends them to other GPUs.

The rest of the precision plan, from §3.3.3 (page 18), fits in a table:

| Item | Format in V3 | Why |
|---|---|---|
| Linear layer products (Fprop, Dgrad, Wgrad) | FP8 E4M3 inputs; 128 products in the narrow register, then FP32 | Most of the arithmetic |
| Master weights, weight gradients | FP32 | Small updates must not round away |
| AdamW first and second moments | BF16 | Report: no "observable performance degradation" |
| Activations saved for backward | FP8, tile-scaled | Memory |
| Input of the linear after attention | Custom E5M6 | Attention's backward needs it; precision-sensitive |
| SwiGLU input in MoE | FP8, output recomputed | Memory |
| Token dispatch to experts | FP8 | Halves network traffic |
| Combine back from experts | BF16 | Report: kept to "preserve training precision" |
| Embedding, output head, gate, norms, attention | BF16 or FP32 | Sensitive or cheap |

### The AdamW step, and why master weights stay wide

The table keeps the master weights in FP32, because small updates must not round away. The training rule shows how small an update is. V3 uses **AdamW**. For one weight $$w$$, a step is

$$
\Delta w = -\eta \left( \frac{\hat m}{\sqrt{\hat v} + \epsilon} + \lambda w \right)
$$

$$\eta$$ is the learning rate. $$\hat m$$ is a running average of the weight's gradient, and $$\hat v$$ is one of its square. The hats mean that both are corrected for their start at zero. $$\epsilon$$ is a tiny number that stops a division by zero, and $$\lambda = 0.1$$ is the weight decay. The rule comes from the [AdamW paper](https://arxiv.org/abs/1711.05101), Algorithm 2, line 12. We write it as PyTorch does, where the learning rate also multiplies the decay. The V3 report gives the constants and no equation. [The maths page](deepseek-10-the-maths-from-zero.md#the-step-that-deepseek-v3-takes) builds the two averages step by step.

The point here is the size. If the gradient is always 2, then $$\hat m = 2$$ and $$\hat v = 4$$, and the fraction is $$2 / \sqrt{4} = 1$$, if we leave out the tiny $$\epsilon$$. If it is always 200, the fraction is $$200 / \sqrt{40{,}000} = 1$$ again. The gradient's size cancels. So for a small weight, a step is about as large as the learning rate, or smaller when the gradient changes sign.

Now compare that step with the gap between two neighbouring numbers of the format. Rounding goes to the nearest mark, so a weight that sits on a mark stays there when

$$
|\Delta w| < \frac{\text{gap}}{2}
$$

This is our own reading of the rounding rule. V3's weights start at random with a standard deviation of 0.006. Near 0.006, BF16 numbers are $$2^{-15} = 0.0000305$$ apart. At the end of the run the learning rate is only 0.0000073, and half a gap is 0.0000153:

```
10. One weight near 0.006 and one optimizer step: does the step survive the rounding?
   the BF16 number nearest to 0.006 is 0.006012; the marks there are 2^-15 = 0.0000305 apart
   a step of 0.0002200: a BF16 weight moves by 0.0002136, an FP32 weight by 0.0002200
   a step of 0.0000073: a BF16 weight moves by 0.0000000, an FP32 weight by 0.0000073
```

A BF16 weight of this size would stay where it is, step after step, and the end of the run would teach it nothing. For a smaller weight, the marks are closer. Near 0.001, half a gap is only 0.0000038, and the same step survives. So BF16 would freeze the larger weights first. The FP32 master copy adds up the small steps, and the FP8 copy moves when they reach a mark.

{{SK:d3_zoom|In short: a zoom on the BF16 numbers near 0.006. The marks are 0.0000305 apart, and one late step is 0.0000073. The BF16 weight falls back to its old mark. The FP32 weight keeps the step.}}

Did it work? The report checked FP8 against BF16 before trusting it.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §3.3 · page 15
> [![The FP8 introduction on page 15, with tile-wise grouping with 1 x Nc elements, block-wise grouping with Nc x Nc, and relative loss error remains consistently below 0.25% highlighted](/img/deepseek/papers/p3-fp8-025.png)](/img/deepseek/papers/p3-fp8-025.png)
>
> **What it says:** on two smaller models similar to V2-Lite and V2, each trained for about 1T tokens, "the relative loss error of our FP8-training model remains consistently below 0.25%" compared with BF16, "a level well within the acceptable range of training randomness".
>
> **What it means:**
>
> Before betting a two-month run on FP8, DeepSeek ran the same models twice, once in each format, and compared the loss curves. Appendix B.1 gives the sizes: about 16B parameters on 1.33T tokens, and about 230B on 0.9T tokens. A gap under 0.25% is small enough, in the report's judgement, to pass as the normal randomness of training.
>
> This is a test at a smaller scale. The 671B run itself has no BF16 twin. The evidence for full size is the model's results and the stability claim below.

The FP8 kernels became DeepGEMM, released in February 2025. The report itself says its tile-and-block design is "highly consistent with the idea of microscaling formats", which NVIDIA's Blackwell GPUs support in hardware.

> [!TIP] In production
> The main training libraries behind V3 are public, from DeepSeek's Open-Source Week in February 2025. They are **DualPipe** (the schedule), **DeepEP** (expert-parallel all-to-all), **DeepGEMM** (FP8 GEMMs) and **3FS** (the file system). The released V3 checkpoint also ships in FP8 E4M3 with 128 × 128 block scales, the same block size that training used for weights.

## Did it hold?

A cheap number format is only worth something if the run finishes cleanly.

### No irrecoverable loss spikes, no rollbacks

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §1 · page 4
> [![Page 4: during pre-training on 14.8T high-quality and diverse tokens, we did not encounter any irrecoverable loss spikes or have to roll back, highlighted](/img/deepseek/papers/p3-stable.png)](/img/deepseek/papers/p3-stable.png)
>
> **What it says:** "The pre-training process is remarkably stable. Throughout the entire training process, we did not encounter any irrecoverable loss spikes or have to roll back."
>
> **What it means:**
>
> In a long run, the loss sometimes jumps up suddenly. Usually it recovers. Sometimes it does not, and the team must reload a checkpoint from hours or days before, change something and try again. That is a **rollback**, and each one burns GPU time that a cost table may or may not show.
>
> The word "irrecoverable" matters. The sentence does not say the loss never jumped. It says no jump needed a rollback. The report shows no loss curve for the 14.8T-token run, so this is a statement we cannot check.

The claim matters because FP8 was new at this scale. A stable run also supports the cost table: 2,664K hours for one clean pass.

### When stability is not free: V4

V3's clean run is easier to value next to a run that was not clean. The V4 report is open about trouble:

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §4.2.3 · page 26
> [![Section 4.2.3 of the V4 report: we encountered notable instability challenges during training; simple rollbacks could temporarily restore the training state; the occurrence of spikes is consistently tied to outliers in the MoE layers, highlighted](/img/deepseek/papers/p3-v4-instability.png)](/img/deepseek/papers/p3-v4-instability.png)
>
> **What it says:** "We encountered notable instability challenges during training." Rollbacks "could temporarily restore the training state" but did not stop spikes from coming back. The spikes are "consistently tied to outliers in the MoE layers".
>
> **What it means:**
>
> V4 is bigger: 1.6T parameters for V4-Pro. It also trains with a new optimizer and new attention. Spikes came back, and DeepSeek fixed them with two tricks, described in the V4 report. One computes the routing from slightly older weights only when a spike starts; the other clamps SwiGLU values. The lesson for V3: its stability was real, but not automatic. The next, larger model did not get it for free.

## How V3.1, V3.2 and V4 were trained differently

DeepSeek did not train every later model from scratch. The table collects what each source states; where a cell is empty, the source does not say.

| Model | Starting point | New training tokens | Context | Precision | Hardware and cost |
|---|---|---|---|---|---|
| V3 (Dec 2024) | Random weights | 14.8T at 4K, plus 2 × 62.9B for long context | 128K | FP8, 1 × 128 and 128 × 128 scales | 2,048 H800; 2.788M GPU hours |
| V3.1 (Aug 2025) | The V3 base checkpoint | 630B at 32K and 209B at 128K | 128K | FP8 with UE8M0 scales | Not stated |
| V3.2 (Dec 2025) | The base checkpoint of V3.1-Terminus | 2.1B indexer warm-up, then 943.7B with sparse attention | 128K | Not restated | Not stated |
| V4-Flash / V4-Pro (Apr 2026) | Random weights | 32T / 33T | 4K growing to 1M during pre-training | FP8 framework; experts prepared for FP4 in post-training | Not stated |
| V4.1-Flash (Sep 2026) | Random weights | 45T multimodal tokens | 64K, then 1M | Released file: FP4 experts, FP8 for most other weights, BF16 or FP32 for the rest | NVIDIA and Ascend 950DT; counts and cost not stated |

Sources: V3.1 model card; V3.2 report (arXiv 2512.02556, page 4); V4 report (arXiv 2606.19348, pages 5 and 25); V4.1-Flash report (arXiv 2609.19969, page 22) and the [API change log](https://api-docs.deepseek.com/updates/) of 14 December 2026.

Three changes stand out. First, V3.1 and V3.2 continue training V3's weights; they are not new pre-training runs. V3.1 also changed the form of the FP8 scales to UE8M0, in which every scale is a power of two. Its model card says this is for "compatibility with microscaling data formats". V3.2 added sparse attention ([the page on sparse attention](deepseek-5-sparse-attention-and-v3-2.md)) in about 946B more tokens.

Second, V4 is a new run, and the recipe changed a lot. It trains on twice the data and uses the Muon optimizer for most weights instead of AdamW alone. It grows the sequence length to 1M tokens during pre-training. Its routed experts are served in FP4, a 4-bit format. They learn it in post-training: the FP32 master weight is rounded to FP4, turned back into FP8, and used in an FP8 product. So the gradient steps of the experts still use FP8 arithmetic, and it can "fully reuse the existing FP8 training framework" (V4 report, pages 33 and 34). V4's sparse-attention indexer is the exception: its scores are computed in FP4. V4.1-Flash keeps a fixed batch of 100.6 million tokens and reports training "with no instability".

Third, the reports of V3.2, V4 and V4.1 and the card of V3.1 give no GPU hours. Only R1 has a second public table: 147K GPU hours on top of the V3 base, or $294K (R1 paper, page 37). Any cost you read for V4 is somebody's estimate.

We checked this again on 1 January 2027. The two newest releases, V4.1-Flash-1017 and V4.1-Flash-1214 (14 December 2026), come with release notes and no new report. The change log says that V4.1-Flash "was jointly trained on NVIDIA and Ascend 950DT GPUs". It gives no training tokens, no number of chips and no cost. [The page on the late-2026 models](deepseek-late-2026-releases.md) explains what training the same network again can change. The training libraries are still maintained: the DeepGEMM news of 26 November 2026 lists faster fused kernels for expert layers and stochastic rounding for FP8 products.

**That is the whole of V3's training.** A bill of GPU hours, a plan that fits a weak link, a schedule that hides the network, and one-byte numbers with a scale for each small group.

> [!TAKEAWAYS]
> - The H800 keeps only about 14 significant bits when it adds FP8 products. V3 scales each subtotal back and moves the subtotal to **FP32 every 128** products.
> - An AdamW step is about as large as the learning rate. Late in the run that is smaller than half a BF16 gap for weights near 0.006 and above, so the **master weights stay in FP32**.
> - The embedding, the output head, the gate, the norms and attention stay in BF16 or FP32. On two smaller models, the FP8 loss stayed within **0.25%** of BF16.
> - The report claims **no irrecoverable loss spikes and no rollbacks**. V4's report, by contrast, describes spikes and rollbacks.
> - V3.1 and V3.2 continued V3's weights. V4 is a new run with FP4 experts. DeepSeek has published no GPU hours for V3.1, V3.2, V4 or V4.1.

**Next.** The run on these pages made **V3-Base**. Two families grew from it. V3, the chat model, is the base plus 5K GPU hours of post-training. It learned from 1.5M example conversations in two passes, this time with a mask between packed examples. Then came reinforcement learning with GRPO (report, Section 5). R1, which made DeepSeek famous a month later, started from the same base and used reinforcement learning. [The page on R1](deepseek-4-r1-and-reasoning-by-rl.md) explains GRPO, R1-Zero, the four-stage R1 pipeline and the $294K figure. The equations of the whole series, from zero, are on [the maths page](deepseek-10-the-maths-from-zero.md).

## References

- DeepSeek-AI (2024). DeepSeek-V3 Technical Report. [arXiv 2412.19437](https://arxiv.org/abs/2412.19437)
- DeepSeek-AI (2025). DeepSeek-V3.2. [arXiv 2512.02556](https://arxiv.org/abs/2512.02556)
- DeepSeek-AI (2026). DeepSeek-V4. [arXiv 2606.19348](https://arxiv.org/abs/2606.19348)
- DeepSeek-AI (2026). DeepSeek-V4.1-Flash. [arXiv 2609.19969](https://arxiv.org/abs/2609.19969)
- DeepSeek-V3.1 model card: [huggingface.co/deepseek-ai/DeepSeek-V3.1](https://huggingface.co/deepseek-ai/DeepSeek-V3.1)
- Loshchilov and Hutter (2017). Decoupled Weight Decay Regularization (AdamW). [arXiv 1711.05101](https://arxiv.org/abs/1711.05101)
- Zhao et al. (2025). Insights into DeepSeek-V3 (ISCA 2025). [arXiv 2505.09343](https://arxiv.org/abs/2505.09343)
- Code: [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [DualPipe](https://github.com/deepseek-ai/DualPipe), [DeepEP](https://github.com/deepseek-ai/DeepEP), [3FS](https://github.com/deepseek-ai/3FS)
- DeepSeek API news, 14 December 2026: [DeepSeek-V4.1-Flash-1214 Release](https://api-docs.deepseek.com/news/news261214)
- Our scripts: `code/deepseek/part3_fp8.py`, `part3_numbers.py`, `figs_part3.py`, `shots_part3.py`, `sketches_p3.mjs`
