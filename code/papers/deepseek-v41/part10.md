---
title: "The Engine Room: Never Let a Chip Wait"
description: "Sending, loading and calculating can all happen at once, if you plan it. We draw the schedule, derive the rule for loading pictures, and check it on 328 real ones."
part: 10
covers: "§3.1.1, §3.2 introduction"
date: 2027-01-02
tags: [deepseek, infrastructure, distributed-training, inference, llm]
---

Below the archive there is an engine room. Nobody there reads a book. They carry crates, and they have one rule: the reading machines must never stand still.

"You are carrying a crate," the foreman tells a new worker. "Good. But why did the machine stop while you carried it?"

Most of this page is the answer to that question, three times over. The ideas are simple, and they work in any kitchen too.

## Send while you work {§3.1.1}

The part of the model that sees pictures is first trained on pairs: a picture and its text. For each pair, the model turns both into a list of numbers. In each training step, a picture should fit its own text better than all other texts of this step, and the other way round.

"All other texts" is the trouble. The pairs are spread over many machines. So each machine needs the lists of all the others.

> [!PAPER] · §3.1.1 · page 16
> [![Gathering features while the next pass runs](/img/papers/deepseek-v41/p10-overlap.png)](/img/papers/deepseek-v41/p10-overlap.png)
>
> **What it says:** the lists "must be all-gathered across data-parallel ranks". The correction for the texts needs from the other machines only "the gathered visual features", and the other way round. So each gathering can run during a calculation "instead of stalling the pipeline".
>
> **What it means:**
>
> **All-gather** is a round of sending in which everybody gets everything. A **rank** is one worker in the team, usually one GPU. The sign ∥ in the formula means "at the same time".
>
> The trick is to ask: who needs what, and when? The picture lists are ready first. They are needed only after the texts are done. So they travel while the chips work on the texts.
>
> Then comes the way back, marked with ∇: how must the weights change? It starts with the texts, and for this each chip needs only the picture lists, which are there. Meanwhile the text lists travel. When the way back reaches the pictures, they have arrived.

Let us put times on it. Say that the pictures take 30 units, the texts 20, and one round of sending 12. The way back takes 22 for the texts and 33 for the pictures. One after the other:

$$
30 + 20 + 12 + 12 + 22 + 33 = 129
$$

With overlap, each sending runs next to a calculation. Then only the longer of the two counts. We leave out the small calculations between the stages:

$$
30 + \max(20, 12) + \max(22, 12) + 33 = 105
$$

{{FIG:lanes|The times are our example. In the lower plan, the network works while the chips work.}}

The sending did not become faster. It became invisible. This works as long as the sending is shorter than the work beside it.

## Three phases, no mixing {§3.1.1}

> [!PAPER] · §3.1.1 · page 17
> [![Each training step has three phases](/img/papers/deepseek-v41/p10-phases.png)](/img/papers/deepseek-v41/p10-phases.png)
>
> **What it says:** each training step has "three phases": the vision encoder forward, the language model forward and backward, and the vision encoder backward. This "prevents interference", and the middle phase stays "free of vision computation".
>
> **What it means:**
>
> Now the picture network and the language model are trained together, to predict the next token after words and pictures. (The paper has some steps before this, which we leave out.)
>
> Pictures are uneven work. One text has none, the next has fifty. If each machine handled the pictures of its own texts, some would be busy and others idle. So first, all pictures are shared out evenly and turned into tokens. Then the language model learns from words and picture tokens together, with its usual plan. At the end, the corrections for the picture part are done, again evenly.

## Load while you train {§3.1.1}

Training texts come from a disk. Pictures are heavy. One long text can hold hundreds of them.

> [!PAPER] · §3.1.1 · page 17
> [![Balanced image sharding, and the rule for loading](/img/papers/deepseek-v41/p10-rule.png)](/img/papers/deepseek-v41/p10-rule.png)
>
> **What it says:** the pictures of a text are spread over the machines "with load balancing, and each image is loaded exactly once". Loading stays hidden if a certain rule holds. "The criterion involves only per-token quantities", "independent of sequence length and cluster size". It fails "only for small models with low per-token compute".
>
> **What it means:**
>
> The machines that work on one long text together share its pictures. Nobody loads a picture that somebody else already has. And then there is a pretty result: whether loading is fast enough does not depend on the length of the text. Only the bytes and the work for each token must stay the same, and so must the two speeds.

Here is why. A text has $$N$$ tokens. Each brings $$\rho$$ bytes from disk and needs $$C$$ calculations. The disk gives $$B_{IO}$$ bytes in a second, and the GPU does $$B_{GPU}$$ calculations in a second. While the GPU trains on one batch, the disk loads the next one of the same kind. So loading is hidden if it is shorter than training:

$$
\frac{N \rho}{B_{IO}} < \frac{N C}{B_{GPU}}
$$

| Sign | Meaning | Our example |
|---|---|---|
| $$\rho$$ | bytes for each token | 338 |
| $$C$$ | calculations for each token | $$6 \times 16$$ billion |
| $$B_{IO}$$ | speed of the disk, for one GPU | 1 GB in a second |
| $$B_{GPU}$$ | speed of the GPU | $$10^{15}$$ calculations in a second |

Why 6? Our estimate: each active weight takes part in 2 calculations on the way forward and 4 on the way back.

Both sides have an $$N$$. Divide by it, multiply by $$B_{IO}$$, and it is gone:

$$
\rho < \frac{B_{IO}}{B_{GPU}}\, C
$$

{{FIG:rk10_race|Two bars for one token, not to scale: the lower one is really 280 times longer. For a longer text, both total times grow together.}}

The 338 is from real files. We took 328 pictures on this website and estimated their tokens with the rule from [Part 2](part-2-the-whole-machine.md). The published code also changes the size of small pictures, so its number would differ a little. Text has about 4.5 bytes for each token. So a picture token is about 75 times heavier on the disk.

[![Terminal: the schedule, the pictures, and the loading rule](/img/papers/deepseek-v41/v41_part10_load-run.png)](/img/papers/deepseek-v41/v41_part10_load-run.png)

In one microsecond, our disk gives 1,000 bytes and our GPU does a billion calculations. So a token needs 0.34 microseconds to load and 96 to train on. Loading wins easily. Now take a model with 1,000 times less work for each token. It needs 0.096 microseconds to train, and the disk is too slow. This is what the paper means with small models: cheap tests suffer from the disk, and the large model does not.

## Share the pictures with a plan {§3.1.1}

"With load balancing" is worth a look. Suppose 8 machines share our 328 pictures. The simple way is to cut the list into 8 equal parts. But some pictures are large.

{{FIG:machines|Our 328 pictures on 8 machines. Everybody has to wait for the largest load.}}

In order, one machine gets 1.20 times the average number of bytes. If all disks are equally fast, all others wait for it. The better plan is an old one. Take the pictures from large to small. Give each to the machine with the least work so far. Then the largest load is 1.005 times the average, which the picture rounds to 1.00.

{{SCENE:pp_v41_share|The same 328 pictures as boxes, and the line of a fair share. Give them out in order, then with the plan, and compare the towers.}}

When the model practises by trial and reward, the same pictures are needed again and again. There, the system sends only new pictures, and stores the prepared ones for the next time.

Layers that share a list can sit on different machines during training. How the authors handle that is not a topic of this series.

## Few programs, no gaps {§3.2}

Now from training to service. On a GPU, each small program, called a **kernel**, must be started. Between two kernels there is often a gap. [Part 7](part-7-read-the-stream-once.md) showed a second cost: separate kernels often fetch the same data again from the large memory.

> [!PAPER] · §3.2 · page 18
> [![A small number of fused kernels](/img/papers/deepseek-v41/p10-kernels.png)](/img/papers/deepseek-v41/p10-kernels.png)
>
> **What it says:** efficient service is "a first-class concern". Although the design is complex, the flow of kernels "is remarkably concise", with a "small number of fused kernels".
>
> **What it means:**
>
> To **fuse** kernels is to put several steps into one program. The data stays in the fast memory of the chip between the steps. Attention, experts and the shortcut each have such a fused kernel.

> [!PAPER] · §3.2 · page 19
> [![15 kernels for reading, 11 for writing, and three groups of machines](/img/papers/deepseek-v41/p10-epd.png)](/img/papers/deepseek-v41/p10-epd.png)
>
> **What it says:** most layers "execute with only 15 kernels during prefill and 11 during decode". The system separates three jobs, so that "vision encoding, prefill, and decoding" can "scale independently".
>
> **What it means:**
>
> **Prefill** is reading, and **decode** is writing. Most layers borrow two things from a layer below ([Part 4](part-4-one-memory-for-many-layers.md)). One is the stored memory of the text, and the other the choice of what to read in it. So they skip two jobs. The rest is fused, and so it needs few programs. 30 of the 40 layers are of this kind.
>
> The three jobs run on three groups of machines. The paper calls this **EPD**: encode, prefill, decode.

{{FIG:rk10_epd|Three groups with different work. Picture tokens move to the second one, and the memory moves to the third.}}

Why separate them? The jobs are different. Turning a picture into tokens is short and comes in bursts. Reading handles thousands of tokens at once. Writing makes one small step after another, and each user notices a delay. If they share a machine, a long file can delay everybody who is waiting for the next word.

And the groups can have different sizes. On a day with many long files, you add machines for reading only.

There is a link to [Part 3](part-3-read-with-half-the-model.md). Reading now needs hardly more than the lower half of the model. Most tokens stop there, because the far memory of the upper half is made from their state at the end of the lower half. So for long new texts, the reading group has nearly half as much to calculate.

> [!WARNING] What these numbers do not show
> The times of the schedule and the speeds of the machine are our examples. Our pictures are screenshots, and photos have other sizes. The paper gives no measured times for these parts. So we can show why the plan works, but not how much DeepSeek gained.

> [!TIP] Try it yourself
> Take our example times, but let one round of sending take 25 units. How long does a step take with overlap?

<details><summary>The answer</summary>

$$30 + \max(20, 25) + \max(22, 25) + 33 = 113$$ units. Now the sending is longer than the work beside it, so a small part of the wait comes back: 8 units.

</details>

> [!TAKEAWAYS]
> - Ask who needs what, and when. Then send it while something else is running.
> - Loading is hidden if the bytes for each token are few compared with the work for each token. The length of the text does not matter.
> - Each picture is loaded by one machine only, and a simple plan makes the loads even.
> - In service, most layers need only 15 kernels to read and 11 to write.
> - Pictures, reading and writing have their own machines, so each group can grow alone.

## Check yourself

<details><summary>Why can the picture lists travel during the text step, but not during the picture step?</summary>

They must exist before they can be sent. At the end of the picture step they are ready, and they are needed only after the text step.

</details>

<details><summary>A text becomes ten times longer. Is loading now more likely to be too slow?</summary>

No, if each token still brings as many bytes and needs as much work as before. Loading takes ten times longer, and training too. Only the bytes and the work for each token matter.

</details>

<details><summary>Why do small test models suffer more from a slow disk?</summary>

They need little work for each token, so the GPU is done quickly. The bytes of a picture stay the same. Then the disk is the slowest part.

</details>

The machines run. Now the model must learn to act, and for that it needs places to practise. [Part 11](part-11-worlds-to-practise-in.md) visits them.

## The page on one map

{{MAP:part-10-the-engine-room}}

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)
