---
title: "How an LLM Writes: Prefill and Decode"
description: "Why the first word takes a moment and the rest stream steadily. Prefill, decode, the GPU's two speeds, the roofline and batching, measured on a real model: reading 512 tokens takes 27 ms, writing 512 takes 5.2 s."
date: 2026-09-28
tags: [inference, llm, vllm]
series: "LLM Inference from the Ground Up"
series_part: 1
motif: timeline
accent: "#7c9cff"
---

You type a question into a chatbot and press enter. There is a short pause. Then the first word appears, and the rest of the answer streams out at a steady pace, word after word.

The pause and the stream are two different jobs. I measured both on a small model. **Reading 512 tokens took 27 milliseconds. Writing 512 tokens took 5.2 seconds**, about 190 times longer. The same model did both, on the same GPU.

This page explains that gap, and then the trick that every LLM server uses to live with it.

{{SK:s1_map|The path of this page. The first five stops are the main idea, in order. The last two go inside the GPU, for readers who want to know where every millisecond goes or which GPU to pick.}}

> [!TIP] The whole idea in one minute
> An LLM reads your whole question in one fast step, then writes the answer one token per step. Every step must bring the entire model from the GPU's memory to its compute cores. That trip, not the arithmetic, sets the speed of writing. So a server writes for many conversations in the same step: one trip then serves all of them.

Every measured number comes from Qwen2.5-0.5B on the GPU of an Apple M5 Pro (64 GB) with PyTorch. The model is small, so the times are small too. The shapes are the same on a data-centre GPU, and where it matters I give the numbers for an NVIDIA H100.

## Two phases: reading and writing

A language model does one narrow thing. It takes all the tokens so far and runs them through its layers, 24 in our model. Out comes a score for every token that could come next. Pick a likely one, add it to the end, and run the model again.

{{FIG:loop|The generation loop. Everything so far goes in, one new token comes out, it is added to the end, and the whole model runs again.}}

A 500-token answer needs 500 runs, one after another, because each run needs the token from the run before it. Every trick in this series makes this loop faster, or lets one GPU run more loops at once.

### One request, step by step

Say you ask:

> What is the capital of France?

The tokenizer cuts that question into 7 tokens: `What`, `is`, `the`, `capital`, `of`, `France`, `?`.

{{FIG:request_steps|One request, step by step. Step 0 takes in all seven prompt tokens together and produces the first word. Every later step takes in one word and produces the next.}}

**Step 0 is prefill.** The whole question already exists, so the model takes in all 7 tokens at the same time. They travel through every layer side by side, as one block of numbers. At the end the model has picked the first word of the answer, `The`. It has also written **notes** about each of the 7 tokens, so that it never has to read them again. Those notes come back later on this page, because they fill the memory.

**Every later step is decode.** To produce the second word, the model needs the first. To produce the third, it needs the second. So each step takes in exactly one token, the one it just wrote, and produces one more.

| Step | Goes in | Comes out | Phase |
|---|---|---|---|
| 0 | `What is the capital of France?` (7 tokens, together) | `The` | prefill |
| 1 | `The` | `capital` | decode |
| 2 | `capital` | `is` | decode |
| 3 | `is` | `Paris` | decode |
| 4 | `Paris` | `.` | decode |

The answer cannot be written all at once, because it does not exist yet. You can take in a finished page at a glance, but each word you write waits for the one before it.

{{SCENE:phases|Read at once, write one by one. The 512 tokens of a prompt pass through all the layers side by side, in a single step. After that, each new token makes the whole trip alone. Times are measured and played 100 times slower.}}

### The pause and the stream

These two phases are what you feel as a user, and they are the two numbers on every serving dashboard.

| Number | What you feel | In our run |
|---|---|---|
| **TTFT**, time to first token | the pause before anything appears | about 27 ms |
| **TPOT**, time per output token | how fast the words stream after that | about 10 ms |

Prefill sets the first one, plus any time the request waits in a queue. The length of one decode step sets the second.

{{FIG:timeline|The two phases drawn to scale from a real run with a 512-token prompt: one wide prefill step, then a long run of narrow decode steps, one for each new token.}}

{{SK:s1_phases|In short: the prompt already exists, so the model reads all of it in one step. The answer does not exist yet, so the model writes it one token per step. Times from our run with a 512-token prompt.}}

## Why writing is 190 times slower

Here is the measurement again. It is the same number of tokens in both bars.

{{FIG:read_vs_write|Reading 512 tokens versus writing 512 tokens, measured on Qwen2.5-0.5B. The prefill bar is so short it is barely visible.}}

Nothing is broken. LLMs on other GPUs show the same pattern. The reason is in how a GPU is built.

### A GPU has two speeds

To run a model, the GPU multiplies the input by the model's weights, layer by layer. Our model has 494 million weights at 2 bytes each, so it is **0.99 GB** of numbers. Llama 3.1 8B is about 16 GB.

The weights sit in the GPU's main memory, called **HBM** (high-bandwidth memory). The compute cores can only work on numbers that have already arrived from there. So a GPU has two speeds: how fast it calculates, and how fast its memory delivers.

{{FIG:gpu_parts|A GPU reduced to the two parts that matter here: memory that holds the weights, compute cores that do the arithmetic, and a link between them with a fixed bandwidth.}}

An H100 can do about 989 trillion 16-bit operations per second (989 TFLOP/s, where a FLOP is one multiplication or one addition). It can move 3.35 trillion bytes per second (3.35 TB/s). Divide one by the other. In the time it takes to bring in **one byte**, the cores could do about **295 operations**. The cores are far faster than the delivery.

### A kitchen with a narrow door

Picture a chef who cooks extremely fast, at a counter with room for only a few jars. All the ingredients sit in a big pantry behind a narrow door. This kitchen has one strange rule: each round of cooking needs **every jar in the pantry**, once.

With one dish per round, every jar comes through the door for a single dish, and the chef mostly waits. With 512 dishes per round, each jar is used 512 times before it goes back. Now the chef is the busy one.

The pantry is HBM, and the jars are the weights. The door is the memory bandwidth. The counter is the small, fast memory beside the cores, far too small to keep a whole model. That is why every step must bring all the weights in again.

{{SK:s1_door|In short: every step brings all the weights through the narrow door of memory bandwidth. Decode cooks one dish with them and the chef waits. Prefill cooks 512 dishes with the same jars.}}

### The same weights, for one token or for four

Most of a layer is matrix multiplication. Each weight is multiplied by an input number and added to a running total. That is 2 FLOPs.

Take a tiny 3 × 3 weight matrix. Its 9 weights cost 18 bytes to read. For one token, each weight does one multiply-add: 18 FLOPs, or **1 FLOP for every byte** read. For four tokens at once you still read the 9 weights once, but each now does four multiply-adds: 72 FLOPs, or **4 FLOPs per byte**.

{{FIG:matmul|A 3 × 3 weight matrix times one token, and the same matrix times four tokens. The weights are read once in both cases; four tokens get four times the work out of the same read.}}

Decode is panel A at a huge scale: one token, a matrix-vector multiplication. Prefill is panel B with 512 columns instead of 4, a matrix-matrix multiplication. Both read every weight once per pass. Prefill gets 512 tokens of work out of that read. Decode gets one.

### Check it against the clock

Our GPU moves 262 GB/s, which I measured, and the weights are 0.99 GB. So one read of the weights takes at least 0.99 ÷ 262 = **3.8 ms**. No decode step can be faster than that. The arithmetic for one token is about 0.99 billion FLOPs, which the cores could finish in a small fraction of that time.

{{FIG:step_budget|Where the 10 ms of one decode step go at batch 1: at least 3.8 ms reading weights, most of the rest fixed overhead, and almost no time on arithmetic.}}

A decode step took **10 ms**. The weight read is over a third of it. Most of the rest is the fixed cost of starting hundreds of small GPU jobs, called **kernels**, one after another. [Inside one step](#inside-one-step-from-python-to-the-gpu) follows them. Almost none of the 10 ms is arithmetic.

> [!NOTE] The one idea
> **Decode is limited by how fast the GPU can move the weights, not by how fast it can multiply.** Engineers call that **memory-bound**: the cores wait for data. Prefill uses each weight for many tokens, so it is **compute-bound**: the data waits for the cores.

The introduction of the vLLM paper states the same fact.

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §1 · page 1
> [![The paragraph about autoregressive generation, with one at a time, repeated until the model outputs a termination token, and memory-bound, underutilizing the computation power of GPUs highlighted](/img/papers/vllm/p1-intro-autoregressive.png)](/img/papers/vllm/p1-intro-autoregressive.png)
>
> **What it says:** the model generates tokens "one at a time", and this is "repeated until the model outputs a termination token". The result is a workload that is "memory-bound, underutilizing the computation power of GPUs".
>
> **What it means:**
>
> "Autoregressive" is the generation loop: each token is produced from all the tokens before it. A termination token is a special token that means "the answer is finished", so the loop stops there. The last sentence is the chef at the door. The GPU's compute cores sit mostly idle because the loop feeds them one token at a time.
>
> This is the problem the whole vLLM paper sets out to fix. It cannot make one decode step do more arithmetic per byte for a single user. It can make each step serve many users, which is the fix on this page.

<details>
<summary>The same paper on the two kinds of multiplication</summary>

Two paragraphs on page 3 name panel A and panel B of the 3 × 3 example.

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §2.2 · page 3
> [![The paragraph on the prompt phase, with The prompt phase and parallelized using matrix-matrix multiplication operations highlighted](/img/papers/vllm/p2-prompt-phase.png)](/img/papers/vllm/p2-prompt-phase.png)
>
> **What it says:** in "the prompt phase", the work "can be parallelized using matrix-matrix multiplication operations", so it "can efficiently use the parallelism inherent in GPUs".
>
> **What it means:**
>
> The paper's "prompt phase" is our prefill. The symbols $$x_1, \ldots, x_n$$ are the $$n$$ prompt tokens, and $$P(x_{n+1} \mid x_1, \ldots, x_n)$$ means "the chance of each possible next token, given the prompt". The key vectors $$k$$ and value vectors $$v$$ are the notes the model writes on each prompt token.
>
> The point of the highlight is panel B of the 3 × 3 example. All prompt tokens are known, so they form a matrix with one column per token, and each weight is used once for every column.

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §2.2 · page 3
> [![The paragraph on the autoregressive generation phase, with only the new key and value vector, maximum length, end-of-sequence token, matrix-vector multiplication and becomes memory-bound highlighted](/img/papers/vllm/p2-gen-phase.png)](/img/papers/vllm/p2-gen-phase.png)
>
> **What it says:** the generation phase "often uses matrix-vector multiplication, which is less efficient", so it "becomes memory-bound" and is responsible for most of the time a single request takes.
>
> **What it means:**
>
> This is decode, panel A. At each step $$t$$ the model takes in one token and computes the notes for that one token only. The older notes were saved in earlier steps. The step multiplies every weight matrix by a single vector, so each weight gives only one multiply-add for the bytes it cost to read.
>
> The paper also says when decode stops: at a maximum length, or when the model writes the end-of-sequence token. Until then, every step reads the whole model again. That is why decode, and not prefill, fills most of the 5.2 seconds in our measurement.

</details>

## The roofline: both limits in one picture

The 3 × 3 example gives a number to put on any job: how many FLOPs it does for each byte it reads. Engineers call it **arithmetic intensity**, and it decides which of the two speeds is in charge.

$$
\text{arithmetic intensity} = \frac{\text{FLOPs done}}{\text{bytes read from memory}}
$$

Each weight costs 2 bytes and gives 2 FLOPs per token. So the intensity is about **1 FLOP per byte for each token** that uses the weights in the same pass. Decode for one conversation is at about 1. A 512-token prefill is at about 512.

Now compare those with the H100's balance point of 295. Below it, memory cannot deliver bytes fast enough to keep the cores busy. Above it, the cores are the limit.

{{SK:s1_roof|In short: more work per byte moves a job up the slope, until it reaches the roof. Decode for one conversation starts at the bottom. A 512-token prefill is already on the roof. Numbers for an H100.}}

### Build it in three steps

A **roofline** is that picture drawn as a chart. It shows the most speed a GPU can give to a job, for every amount of work per byte.

1. **The memory limit.** Memory delivers 3.35 trillion bytes per second, and each byte gives you $$I$$ FLOPs. So you cannot do more than 3.35 × $$I$$ trillion FLOP/s. This line rises with $$I$$.
2. **The compute limit.** The cores cannot go faster than 989 TFLOP/s, however many FLOPs per byte you have. This line is flat: the roof.
3. **The roofline** is the lower of the two. It bends at the **ridge point**: 989 ÷ 3.35 ≈ 295 FLOPs per byte.

{{FIG:roofline_build|The roofline built in three steps for an H100: a sloped memory limit, a flat compute limit, and the lower of the two, which bends at the ridge point.}}

$$
\text{highest speed} = \min\left(\text{peak FLOP/s},\ \text{bandwidth} \times I\right)
$$

Read it left to right: the highest speed is the smaller of the roof and the bandwidth times the work per byte. For decode at $$I = 1$$ on an H100, 3.35 × 1 = 3.35 TFLOP/s, which is **0.3%** of what the GPU can compute. For prefill at $$I = 512$$, 3.35 × 512 = 1,715. That is above the roof, so the limit is the full 989 TFLOP/s.

### Our two jobs, measured

The roofline is only a ceiling. Real jobs sit below it, because of the fixed cost of each step. Our M5 Pro shows the same pattern.

| Job (measured on the M5 Pro) | FLOPs per byte | Real speed |
|---|---|---|
| decode, one sequence, 10.0 ms per step | 1 | 0.10 TFLOP/s |
| prefill, 512 tokens in 27.4 ms | about 371 | 13.4 TFLOP/s |

Prefill did over 100 times more arithmetic per second on the same chip. That is the cause of the 190x gap. (The prefill intensity is 371 and not 512, because prefill needs the large output layer only for the last token.)

### Short and long prompts

Prefill has a slope of its own. Here it is on our model for prompts from 16 to 8,192 tokens.

| Prompt length | Prefill time | Tokens per second |
|---|---|---|
| 16 | 10.8 ms | 1,484 |
| 256 | 17.7 ms | 14,483 |
| 1,024 | 47.9 ms | 21,371 |
| 2,048 | 95.0 ms | 21,551 |
| 8,192 | 450.5 ms | 18,185 |

A 16-token prefill takes about as long as one decode step, because the fixed cost per step is larger than the work. As the prompt grows, the GPU stays busy, and the rate climbs to about 21,500 tokens per second. At 8,192 tokens it dips a little. Most of that dip comes from attention, whose work grows with the square of the length. [Part 2](llm-inference-2-kv-cache.md) explains attention.

<details>
<summary>Research notes: how the roofline numbers were counted</summary>

The FLOP counts use the usual rule of 2 FLOPs per weight per token. Our model has 494,032,768 weights. Of these, 136,134,656 are the token embedding, which the model also uses as its output layer. A decode step uses every weight once per token, so it does 0.988 GFLOP per token. Prefill keeps the output only for the last prompt token, so its other tokens skip the output layer: 0.716 GFLOP per token. The counts leave out attention, which is small at these lengths.

The H100 numbers come from NVIDIA's specification: 3.35 TB/s of memory bandwidth and 1,979 TFLOP/s of BF16 with sparsity. For the dense matrices that LLMs use, that is about 989 TFLOP/s. The M5 Pro's bandwidth, 262 GB/s, was measured for this series. The script `p1_roofline.py` prints every number in this section.

</details>

Sarathi-Serve, a paper on scheduling these two phases, says the same in one sentence and names the way out.

> [!PAPER] Agrawal et al. (2024), Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve · §1 · page 2
> [![The introduction's paragraph on the two phases, with The prefill phase is compute-bound, the decode phase is memory-bound and decodes benefit significantly from batching highlighted](/img/writings/llm-inference/p1-sarathi-phases.png)](/img/writings/llm-inference/p1-sarathi-phases.png)
>
> **What it says:** "The prefill phase is compute-bound" because it handles all prompt tokens in parallel, while "the decode phase is memory-bound" because it handles one token per request at a time. "Therefore, decodes benefit significantly from batching".
>
> **What it means:**
>
> This is the roofline in words. Prefill is already on the roof, so giving it more work in the same pass gains little. Decode sits low on the slope, so anything that adds work per byte moves it up the slope.
>
> The last highlight names that thing: batching.

## The fix: write many answers in one step

Decode wastes each trip to memory on a single token. The 3 × 3 example shows the way out: put more tokens into each trip. A real server has many users at the same time, and each of them needs a next token. So run **one step for all of them together**. The group is called a **batch**.

### The bus

Think of a bus between two towns. The trip costs the same fuel and the same time whether one passenger rides or forty. In decode, the trip is one read of all the weights. The passengers are the conversations in the batch.

{{SK:s1_bus|In short: the bus is one read of all the weights, and each passenger is a conversation that needs its next token. Four passengers make the trip only 1.1 ms longer. Measured on our small model.}}

### Inside one shared step

Four users share this step. Each is at a different point in a different conversation.

{{FIG:batch_step|One decode step for one sequence and for four. With four, the newest token of each sequence is stacked into a small matrix, every weight is read once, and four next tokens come out.}}

1. **Stack the newest tokens.** The step puts the latest token of each conversation side by side, one column for each. This is panel B of the 3 × 3 example.
2. **Read each weight once and use it four times.** The arithmetic is four times larger, but it is still cheap.
3. **Give each conversation its own next token.** Each output column goes to the end of its own text.

The conversations share only the trip to memory. User A's answer about Paris never mixes with user B's answer about the sky.

One step for one conversation takes **10.0 ms**. One step for four takes **11.1 ms**. That is 361 tokens per second instead of 100, for 1.1 ms more per step.

### From 1 to 128 conversations

{{SCENE:batch|One trip through memory serves every conversation. Each step moves all the weights through the narrow door once. With more conversations on the bus, the same trip writes more tokens.}}

We measured our model with 1 to 128 sequences, each with a 512-token context. A sequence is one conversation in the batch.

{{FIG:batch_bars|Tokens per second as more sequences are decoded together. Hover a bar to see the time per step.}}

| Sequences at once | Time per step | Tokens per second (all users) | Tokens per second (each user) |
|---|---|---|---|
| 1 | 10.0 ms | 100 | 100 |
| 2 | 10.6 ms | 190 | 94 |
| 4 | 11.1 ms | 361 | 90 |
| 8 | 11.9 ms | 670 | 84 |
| 16 | 12.8 ms | 1,247 | 78 |
| 32 | 15.1 ms | 2,120 | 66 |
| 64 | 19.7 ms | 3,242 | 51 |
| 128 | 29.3 ms | 4,367 | 34 |

Read the table in three stretches.

- **1 to 8: almost free.** Eight sequences make 6.7 times the tokens, and each step is only 19% longer.
- **8 to 32: still a bargain.** The step grows from 11.9 to 15.1 ms, and tokens per second more than triple.
- **32 to 128: each sequence now costs time.** The last doubling adds 9.6 ms to the step and only 35% more tokens per second.

From 1 to 128, each step became about 3 times slower but produced about **44 times more tokens**. Each user's answer streams more slowly, from 100 to 34 tokens per second. The total across all users is the **throughput** of the GPU, and batching is the biggest lever on it.

Sarathi-Serve measured the same shape on a larger model and a data-centre GPU.

> [!PAPER] Agrawal et al. (2024), Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve · Figure 3 · page 5
> [![Figure 3 of Sarathi-Serve: prefill and decode throughput against batch size for Mistral-7B on one A100, with prefills are much more efficient than decode and batching boosts decode throughput almost linearly highlighted](/img/writings/llm-inference/p1-sarathi-fig3.png)](/img/writings/llm-inference/p1-sarathi-fig3.png)
>
> **What it says:** for Mistral-7B on one A100 GPU, "prefills are much more efficient than decode", and "batching boosts decode throughput almost linearly but has a marginal effect on prefill throughput".
>
> **What it means:**
>
> Look at the two y-axes first. The prefill panel counts in thousands of tokens per second; the decode panel counts in hundreds. At batch 1 the decode bar is barely visible. This is the same kind of gap as our 190x, on a different model and a different GPU.
>
> Then look at the shapes. Doubling the decode batch roughly doubles decode's tokens per second. Adding prefills to a batch does almost nothing, because prefill is already on the roof. Our own decode measurements rise in the same way.

### Where the step time goes

Each step costs a **fixed part** of about 10.6 ms, plus about **0.146 ms for each sequence**. This line, fitted to the measurements from batch 8 to 128, matches every measured step from batch 4 to 128 within 0.2 ms.

{{FIG:step_parts|Decode step time split into a fixed part and a part that grows with each sequence. The dots are the measured step times; the bars are the fitted line, 10.6 ms plus 0.146 ms per sequence.}}

The fixed part is the trip: reading the weights, plus starting the kernels. The part per sequence is its own arithmetic, and reading its own notes from memory. At batch 4 the fixed part is 95% of the step. At batch 128 the part per sequence is 18.6 ms, larger than the fixed part.

The same line shows the end of the road. In a very large batch the fixed part stops mattering, and each token costs 0.146 ms. So this GPU can never make more than about **6,865 tokens per second** on this model. At 128 sequences it is already at 4,367.

### Up the slope of the roofline

Every sequence in the batch adds about one FLOP for each byte of weights. So batching moves decode to the right on the roofline, and up.

{{FIG:roofline_batch|Decode climbs the memory slope of the H100 roofline as the batch grows. Each sequence in the batch adds about one FLOP per byte of weights.}}

On an H100, batch 1 can use at most 0.3% of the compute roof. Batch 64 can reach 21.7%, and batch 128 can reach 43.4%. Decode only reaches the roof near batch 295. Real points sit lower, because each sequence also reads its own notes.

## What stops the batch

If one more passenger is almost free, why not run a thousand sequences in every step? Two limits stop you.

{{SK:s1_limits|In short: two things stop the batch. Every step gets slower for everyone, and every conversation brings its own notes, which must fit in GPU memory next to the weights. Memory is usually full first.}}

### Limit 1: everyone waits for the whole step

At batch 1, a user gets a new token every 10.0 ms. At batch 128, every user waits 29.3 ms per token. That is still fast enough to read, but the cost keeps growing.

On a large GPU the same thing happens at the roof. Past the ridge point, a step has more arithmetic than the memory read can hide. Then the step time grows in step with the batch, and tokens per second stop growing. The bus is full: one more passenger needs one more trip.

### Limit 2: every conversation brings its own notes

Remember the notes from prefill. They are called the **KV cache**, and [Part 2](llm-inference-2-kv-cache.md) explains what is in them. They are different for every conversation, so the batch cannot share them the way it shares the weights. They stay in GPU memory for as long as the conversation runs.

| Model and GPU | Notes for one token | One conversation | What fits beside the weights |
|---|---|---|---|
| our 0.5B model | 12 KiB | 512 tokens: 6 MiB | 128 of them take **0.81 GB**; the weights take 0.99 GB |
| Llama 3.1 8B on an 80 GB H100 | 128 KiB | 4,096 tokens: 512 MiB | at most **119** |
| the same, with the full context | 128 KiB | 128K tokens: 16 GiB | at most **3** |

{{FIG:memory_fill|GPU memory split between the weights and the notes of every sequence in the batch. The notes grow with the size of the batch and with the length of each conversation.}}

So on a real server, memory for the notes usually stops the batch long before the compute roof does. The vLLM paper says this in one line.

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §1 · page 2
> [![The next lines of the introduction, with the way the KV cache is managed is critical in determining the maximum batch size highlighted](/img/papers/vllm/p1-intro-batch-limit.png)](/img/papers/vllm/p1-intro-batch-limit.png)
>
> **What it says:** "the way the KV cache is managed is critical in determining the maximum batch size". Managed badly, the cache "can significantly limit the batch size and consequently the throughput".
>
> **What it means:**
>
> The weights are fixed, and the short-lived working numbers of a step are small. So the one part of memory that changes with the batch is the KV cache. Every byte wasted there is a sequence that cannot join the batch, and every missing sequence is lost throughput.
>
> Part 2 measures how big the notes get. Part 3 shows how vLLM stores them so that almost no memory is wasted.

### Choose where to stop

The batch size sets one goal against another. **Latency** is how long one user waits. **Throughput** is how many tokens the whole GPU makes per second.

{{SK:s1_trade|In short: the batch size is a dial. At one end each user gets fast tokens and the GPU makes few. At the other end each user waits about three times longer and the GPU makes 44 times more. Measured on our small model.}}

| You care about | You want | What it costs |
|---|---|---|
| one user, fast | small batches | low TPOT, but an expensive GPU sits mostly idle |
| many users, cheap | large batches | high throughput per GPU, but each token arrives later |
| a quick first word | prefills that are not stuck behind other work | a scheduler that stops long prompts from blocking short ones (Part 3) |

Real users make this harder: they do not arrive together, and their answers have different lengths. The background section of the vLLM paper names both problems, and Part 3 shows how vLLM solves them.

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §2.3 · page 3
> [![The paragraph on batching, with amortized across the requests in a batch, arrive at different times, queueing delays, pad the inputs and wasting highlighted](/img/papers/vllm/p2-batching.png)](/img/papers/vllm/p2-batching.png)
>
> **What it says:** "Because the requests share the same model weights, the overhead of moving weights is amortized across the requests in a batch". Then two problems: requests "arrive at different times", and a simple batch would "pad the inputs" to the same length, "wasting" compute and memory.
>
> **What it means:**
>
> "Amortized" means the cost of one weight read is split across all requests in the batch. With 4 requests, each pays a quarter of the trip. With 64, each pays a sixty-fourth. This is the bus.
>
> The two problems are real. Users do not arrive together, and their answers have different lengths. A naive server would make early users wait for late ones, or fill short answers with empty padding. Part 3 shows how vLLM refills the batch at every step so that neither happens.

> [!IMPORTANT] The rule of Part 1
> **To make a GPU productive, decode many sequences in the same step.** One read of the weights then serves the whole batch. Stop when the steps become too slow for your users, or when their notes fill the memory. On real servers, the memory is usually full first.

That is the main idea of this page. The next two sections go deeper into the hardware: where the fixed cost of a step comes from, and how to compare real GPUs. If you only want the next idea in the series, go to [Part 2](llm-inference-2-kv-cache.md).

## Inside one step: from Python to the GPU

The fixed part of a step was about 10.6 ms, but reading the weights explains only 3.8 ms of it. To find the rest, follow one line of Python into the GPU.

Think of a building site. A foreman (the CPU) reads the plan and shouts one order at a time to a huge crew (the GPU). Each order takes a moment to shout, however small the job. If every job is small, the crew finishes before the next order arrives, and then it stands and waits.

### One line of PyTorch

On NVIDIA GPUs the software between your program and the chip is **CUDA**. It has a language, a driver, and libraries of ready-made kernels that PyTorch calls for you. This is what happens for `y = x @ W`.

{{FIG:cuda_path|One line of PyTorch on an NVIDIA GPU. The CPU launches a kernel. Its blocks of threads are spread over the streaming multiprocessors (SMs). The threads read W and x from HBM through the L2 cache into their own fast on-chip memory, do the multiply-adds, and write y back to HBM.}}

1. **The CPU picks a kernel** from NVIDIA's libraries, sized for these matrices.
2. **The CPU launches it.** It sends the kernel's code, the addresses of `x`, `W` and `y`, and how many **threads** to start. Then it moves on at once, without waiting for the answer.
3. **The GPU spreads the work.** Threads come in **thread blocks**, often a few hundred threads that share data. The GPU hands the blocks to its **streaming multiprocessors** (SMs), the processor units that hold the compute cores. An H100 has 132 of them.
4. **Each block reads, computes and writes.** It copies its part of `W` and `x` from HBM into fast memory on the chip and does the multiply-adds. Then it writes its tile of `y` back.

The CUDA programming guide says it in two sentences. A kernel, "when called", is "executed N times in parallel by N different CUDA threads". And when the CPU launches it, "the blocks of the grid are enumerated and distributed to multiprocessors with available execution capacity".

### Why the weights cannot stay on the chip

The kitchen's small counter is really a ladder of memories. The upper ones are **SRAM**, built into the chip itself. They are much faster than HBM, and tiny.

| Memory | Where it is | Size on an H100 SXM |
|---|---|---|
| registers | inside each SM | 256 KB per SM |
| shared memory and L1 cache | inside each SM | 256 KB per SM, together |
| L2 cache | on the chip, shared by all SMs | 50 MB |
| HBM | memory chips beside the GPU | 80 GB, at 3.35 TB/s |

All 132 SMs together have about 34 MB of registers and about 34 MB of shared memory. With the L2 cache that is about 118 MB on the whole chip. Llama 3.1 8B needs 16.1 GB, about **136 times more**. So every decode step must pull the weights from HBM again, at 3.35 TB/s. That read is the floor under every step.

{{SCENE:chip|The memories of an H100, with every volume to scale. The large cube is HBM, and the blue layer in it is Llama 3.1 8B. The specks on the right are the 132 SMs. One decode step moves the whole blue layer through them.}}

### 880 orders for one token

Now back to the foreman. Each launch has a fixed cost, however small the kernel is. This **launch overhead** is the CPU work in PyTorch and the driver, plus the start of the kernel on the GPU.

We counted. One decode step of our model at batch 1 runs **880 GPU operations**, about 37 per layer. A tiny operation, an add on 16 numbers, took **3.4 microseconds** with almost no arithmetic inside. So the launches alone cost about 880 × 3.4 µs = **3.0 ms** per step.

Add the 3.8 ms floor for reading the weights, and about 6.8 ms of the 10 ms step is explained. These two numbers do not cover the rest. Some kernels cost more than a tiny add to start, and each one does some work too.

A batch of 64 runs the same 880 operations, each on more numbers. That is why this cost sits in the fixed part of [the step time](#where-the-step-time-goes).

> [!NOTE] Measured on Apple's GPU, not on CUDA
> Our measurements ran through Apple's Metal framework (PyTorch's `mps` device). Apple has its own names, such as GPU cores instead of SMs, but the ideas are the same. There is one launch per operation, with a fixed cost. There is small, fast memory on the chip and big, slow memory beside it. The scripts run on an NVIDIA GPU if you change `mps` to `cuda`.

### Two fixes: CUDA graphs and kernel fusion

**A CUDA graph** is a recording of a whole step. The engine runs one decode step while CUDA records its kernels. From then on, the CPU launches all of them with one call, and the GPU runs them back to back.

{{SK:s1_launch|In short: without a graph, the CPU gives 880 orders for each token, and the GPU waits between them. With a CUDA graph it gives one order, and the recorded kernels run back to back. The count is from our model.}}

A graph only fits the shapes it was recorded with, so engines record one for each of many batch sizes. By default, vLLM records full CUDA graphs for decode steps. For prefill and mixed steps, it uses graphs for the parts between the attention calls.

**Kernel fusion** joins several small operations into one kernel. The data is read from HBM once, and the numbers in between stay in registers on the chip. Fewer kernels also means fewer launches.

{{FIG:fusion|Kernel fusion. Three small kernels make three reads and three writes to HBM. One fused kernel does the same three steps with one read and one write, because the in-between numbers stay in registers.}}

Neither fix changes the floor. The weights must still come from HBM once per step, and only batching spreads that read over many users.

## Choosing a GPU: three numbers

A GPU's spec sheet lists dozens of numbers. For decode, three of them matter.

{{SK:s1_gpu|In short: capacity decides what fits, bandwidth decides how fast one user's words can stream, and compute decides how large a batch the GPU can use. Numbers for an H100 and Llama 3.1 8B.}}

| GPU | Memory | Bandwidth | Dense BF16 compute | Ridge point (FLOPs per byte) |
|---|---|---|---|---|
| NVIDIA A100 80GB SXM | 80 GB | 2.04 TB/s | 312 TFLOP/s | 153 |
| NVIDIA H100 SXM | 80 GB | 3.35 TB/s | 989 TFLOP/s | 295 |
| NVIDIA H200 SXM | 141 GB | 4.8 TB/s | 989 TFLOP/s | 206 |
| NVIDIA B200, HGX | 180 GB | 7.7 TB/s | 2,250 TFLOP/s | 292 |
| AMD Instinct MI300X | 192 GB | 5.3 TB/s | 1,307 TFLOP/s | 247 |

These come from each vendor's own spec page or datasheet. BF16 is the 16-bit format of the weights on this page. Some sheets also show a compute number "with sparsity", which is twice as large. It counts a mode that skips half of the weights. LLM serving uses dense matrices, so use the dense number.

### One user on each GPU

Take Llama 3.1 8B, 16.1 GB of weights. At batch 1, every decode step must read all of it. On an H100 that is 16.1 GB ÷ 3.35 TB/s = 4.79 ms. One step gives one token, so one user can get at most 1,000 ÷ 4.79 = **209 tokens per second**.

$$
\text{least time per step} = \frac{\text{weight bytes}}{\text{bandwidth}}, \qquad \text{most tokens/s for one user} = \frac{1}{\text{least time per step}}
$$

Read it left to right: bytes to move, divided by bytes per second, gives seconds. The same arithmetic on every GPU:

| GPU | Least time per decode step | Most tokens/s for one user |
|---|---|---|
| A100 80GB | 7.9 ms | 127 |
| H100 SXM | 4.8 ms | 209 |
| H200 SXM | 3.4 ms | 299 |
| B200 | 2.1 ms | 479 |
| MI300X | 3.0 ms | 330 |

{{FIG:gpu_bars|Left: the most tokens per second one user can get from Llama 3.1 8B at batch 1, which is set by bandwidth alone. Right: each GPU's ridge point, about the batch size where decode stops being limited by memory.}}

These are upper limits, and real steps are slower. But the order holds. The H200 has exactly the H100's compute, and it is 43% faster for one user only because its memory is faster.

### How large a batch each GPU can use

Each sequence adds about one FLOP per byte of weights. So the ridge point is about the batch size at which decode stops waiting for memory. That is about 150 on an A100, and about 300 on an H100 or a B200.

From the A100 to the B200, compute grew 7.2 times and bandwidth grew 3.8 times. So the ridge point almost doubled. It does not rise with every chip: the H200 is an H100 with faster memory, and its ridge fell to 206. But over the generations arithmetic has become cheaper faster than memory traffic, so batching matters more.

### When one GPU is not enough

Llama 3.1 70B has 141 GB of weights in BF16, more than an 80 GB H100 can hold. Data-centre GPUs often come eight to a server, joined by **NVLink**, NVIDIA's direct link between GPUs. An H100 has 900 GB/s of it and a B200 has 1.8 TB/s, still slower than the GPU's own HBM. [Part 7](llm-inference-7-beyond-one-gpu.md) shows how a model is split across them and what that costs.

## The idle cores can guess

One earlier measurement deserves a second look. A prefill of **16 tokens took 10.8 ms**. A decode step for **1 token took 10.0 ms**. Sixteen times the tokens cost 8% more time.

That suggests a clever move. A cheap helper model guesses the next few tokens. The big model then checks all the guesses in one pass, for about the cost of one decode step. If most guesses are right, you get several tokens for the price of one step.

This is **speculative decoding**, and it can be done without changing the big model's output. [Part 4](llm-inference-4-speculative-decoding.md) builds it from scratch.

## Summary

> [!TAKEAWAYS]
> - An LLM writes by running the whole model once per token. **Prefill** reads the prompt in one pass and sets the pause before the first word. **Decode** writes one token per step and sets the speed of the stream.
> - Every step reads all the weights. Prefill uses that read for the whole prompt, so it is **compute-bound**. Decode uses it for one token, so it is **memory-bound**.
> - Measured: reading 512 tokens took **27 ms**; writing 512 tokens took **5.2 s**.
> - **Batching** shares one read of the weights: 128 sequences gave **44x** the tokens per second for about **3x** the step time.
> - The batch stops when steps get too slow, or when the notes of the conversations, the **KV cache**, fill the memory. On real servers, memory is usually full first.
> - The fixed cost of a step is the weight read plus the launches: **880** GPU operations at about **3.4 µs** each in our model. CUDA graphs and kernel fusion cut the launches, but not the read.
> - To compare GPUs for decode, read three things. Capacity says what fits. Bandwidth says how fast one user can go. The ridge point says how large a batch the GPU can use.

<details>
<summary>The benchmark script</summary>

```python
"""Prefill vs decode, measured. Qwen2.5-0.5B (BF16) on a GPU via PyTorch.
Random token ids: the content of the text does not change how long the math takes."""
import statistics, time
import torch
from transformers import AutoModelForCausalLM, DynamicCache

DEV = "mps"                      # "cuda" on an NVIDIA GPU
sync = torch.mps.synchronize     # torch.cuda.synchronize on NVIDIA
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16).to(DEV).eval()
V = model.config.vocab_size

def ids(b, n):
    return torch.randint(0, V, (b, n), device=DEV)

@torch.inference_mode()
def prefill(x):
    out = model(input_ids=x, past_key_values=DynamicCache(), logits_to_keep=1)
    return out.logits[:, -1:].argmax(-1), out.past_key_values

@torch.inference_mode()
def decode_step_ms(batch, context, steps=24):
    tok, cache = prefill(ids(batch, context))
    times = []
    for _ in range(steps):
        sync(); t = time.perf_counter()
        out = model(input_ids=tok, past_key_values=cache, logits_to_keep=1)
        tok, cache = out.logits[:, -1:].argmax(-1), out.past_key_values
        sync(); times.append(time.perf_counter() - t)
    return statistics.median(times[3:]) * 1000

x = ids(1, 512)
prefill(x); sync()
t = time.perf_counter(); prefill(x); sync()
print(f"prefill 512 tokens: {(time.perf_counter() - t) * 1000:.1f} ms")
for b in (1, 8, 32, 64, 128):
    ms = decode_step_ms(b, 512)
    print(f"batch {b:3d}: {ms:6.2f} ms per step, {b / ms * 1000:7.0f} tokens/s")
```

The roofline, batching and memory numbers on this page come from `code/writings/llm-inference/p1_roofline.py`. It counts the model's weights and works out each number from the measured step times.

The kernel count and the launch cost come from `p1_kernels.py`, run on the same Apple GPU. The GPU table and the decode floors come from `p1_gpus.py`, which only does arithmetic on the vendor specs. Their outputs:

```text
device: mps, torch 2.14.1
one decode step (batch 1, 512-token context): 1328 PyTorch operations, 448 of them views or no-op type checks, 880 that do work on the GPU
most common working ops: mul 220, linear 169, add 146, cat 97, pow 49, mean 49, rsqrt 49, neg 48, scaled_dot_product_attention 24, silu 24
per layer (24 layers): about 37 working ops
tiny op 'add on 16 numbers': 3.4 microseconds per op (median of 7 runs of 2,000)
tiny op '16x16 matrix times a vector': 27.7 microseconds per op (median of 7 runs of 2,000)
880 working ops x 3.4 us = 3.0 ms of launch cost per decode step, if each op costs what a tiny op costs
decode step measured now: 15.0 ms (published Part 1 value: 10.0 ms)
```

```text
Llama 3.1 8B weights in BF16: 16.1 GB
GPU              HBM GB   TB/s  TFLOP/s  ridge  floor ms  max tok/s  weights % of HBM
A100 80GB SXM        80   2.04      312    153      7.88        127              20%
H100 SXM             80   3.35      989    295      4.79        209              20%
H200 SXM            141   4.80      989    206      3.35        299              11%
B200 (HGX)          180   7.70     2250    292      2.09        479               9%
MI300X              192   5.30     1307    247      3.03        330               8%
A100 -> B200: compute x7.2, bandwidth x3.8, ridge 153 -> 292
A100 -> H100: compute x3.2, bandwidth x1.6
H100 -> H200: same compute, bandwidth x1.43, ridge 295 -> 206
batch needed to reach the ridge (weights only, about 1 FLOP per byte per sequence): A100 80GB SXM 153, H100 SXM 295, H200 SXM 206, B200 (HGX) 292, MI300X 247
source A100 80GB SXM: nvidia.com/en-us/data-center/a100: 80GB HBM2e, 2,039 GB/s, BF16 312 TFLOPS (624 with sparsity)
source H100 SXM: nvidia.com/en-us/data-center/h100: 80GB, 3.35TB/s, BF16 1,979 TFLOPS with sparsity -> 989 dense
source H200 SXM: nvidia.com/en-us/data-center/h200: 141GB, 4.8TB/s, BF16 1,979 TFLOPS with sparsity -> 989 dense
source B200 (HGX): NVIDIA Blackwell datasheet, HGX B200 per GPU: 180 GB HBM3E, 7.7 TB/s, FP16/BF16 4.5 PFLOPS sparse -> 2,250 dense
source MI300X: amd.com MI300X page and data sheet: 192 GB HBM3, 5.3 TB/s, BF16 1307.4 TFLOPS dense
```

The kernel run measured a decode step of 15.0 ms, not 10.0 ms. The machine was busier during that run than during the earlier measurements, and the tables on this page keep the earlier values.

</details>

## References

1. NVIDIA, [H100 Tensor Core GPU specifications](https://www.nvidia.com/en-us/data-center/h100/) (3.35 TB/s memory bandwidth; 1,979 TFLOPS BF16 with sparsity, so about 989 dense).
2. S. Williams, A. Waterman, D. Patterson. *Roofline: an insightful visual performance model for multicore architectures.* Communications of the ACM, 2009.
3. W. Kwon et al. [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180). SOSP 2023.
4. A. Agrawal et al. [*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*](https://arxiv.org/abs/2403.02310). OSDI 2024.
5. NVIDIA, [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html) (kernels, thread blocks, warps of 32 threads).
6. NVIDIA, [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) (132 SMs in the H100 SXM5, 256 KB register file and 256 KB of shared memory and L1 per SM, 50 MB L2).
7. vLLM documentation: [CUDA Graphs](https://docs.vllm.ai/en/stable/design/cuda_graphs/) (the default mode, `FULL_AND_PIECEWISE`, uses full graphs for decode batches).
8. Specs used in the GPU table: NVIDIA [A100](https://www.nvidia.com/en-us/data-center/a100/) (80 GB, 2,039 GB/s, BF16 312 TFLOPS dense), [H200](https://www.nvidia.com/en-us/data-center/h200/) (141 GB, 4.8 TB/s, BF16 1,979 TFLOPS with sparsity), the [Blackwell datasheet](https://dam-cdn.nvd.orangelogic.com/AssetLink/y441155802qub41q118b2852i557jem5.pdf) (HGX B200 per GPU: 180 GB, 7.7 TB/s, BF16 4.5 PFLOPS with sparsity, dense is half), the [HGX platform page](https://www.nvidia.com/en-us/data-center/hgx/) (B200 NVLink 1.8 TB/s per GPU) and AMD [Instinct MI300X](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html) (192 GB, 5.3 TB/s, BF16 1,307.4 TFLOPS dense). The H100's 900 GB/s of NVLink is on its spec page, reference 1.

**Next: [Part 2, The KV Cache](llm-inference-2-kv-cache.md).** What the notes of a conversation are, how big they get, and why they decide how many people one GPU can serve.
