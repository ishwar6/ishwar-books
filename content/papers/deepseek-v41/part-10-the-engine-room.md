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

<figure class="fig"><svg viewBox="0 0 720 276" role="img" aria-label="Without overlap the step takes 129 units, because the chips wait for the network twice. With overlap it takes 105, and both sends happen during work on the texts."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">One training step on pictures and texts, with our example times</text><text class="t-strong" x="20.0" y="60.0" text-anchor="start">one after the other</text><text class="t-note" x="20.0" y="90.0" text-anchor="start">chips</text><text class="t-note" x="20.0" y="126.0" text-anchor="start">network</text><g class="mark"><title>pictures: 30</title><rect class="s1" x="100.0" y="70" width="136.0" height="30" rx="3"/></g><text class="t-tick" x="169.0" y="90.0" text-anchor="middle" style="fill:#fff;font-weight:600">pictures</text><g class="mark"><title>texts: 20</title><rect class="s1" x="238.0" y="70" width="90.0" height="30" rx="3"/></g><text class="t-tick" x="284.0" y="90.0" text-anchor="middle" style="fill:#fff;font-weight:600">texts</text><g class="mark"><title>send: 12</title><rect class="s2" x="330.0" y="106" width="53.2" height="30" rx="3"/></g><text class="t-tick" x="357.6" y="126.0" text-anchor="middle" style="fill:#fff;font-weight:600">send</text><g class="mark"><title>send: 12</title><rect class="s2" x="385.2" y="106" width="53.2" height="30" rx="3"/></g><text class="t-tick" x="412.8" y="126.0" text-anchor="middle" style="fill:#fff;font-weight:600">send</text><g class="mark"><title>texts back: 22</title><rect class="s1" x="440.4" y="70" width="99.2" height="30" rx="3"/></g><text class="t-tick" x="491.0" y="90.0" text-anchor="middle" style="fill:#fff;font-weight:600">texts back</text><g class="mark"><title>pictures back: 33</title><rect class="s1" x="541.6" y="70" width="149.8" height="30" rx="3"/></g><text class="t-tick" x="617.5" y="90.0" text-anchor="middle" style="fill:#fff;font-weight:600">pictures back</text><text class="t-strong" x="699.4" y="90.0" text-anchor="start">129</text><text class="t-strong" x="20.0" y="186.0" text-anchor="start">with overlap</text><text class="t-note" x="20.0" y="216.0" text-anchor="start">chips</text><text class="t-note" x="20.0" y="252.0" text-anchor="start">network</text><g class="mark"><title>pictures: 30</title><rect class="s1" x="100.0" y="196" width="136.0" height="30" rx="3"/></g><text class="t-tick" x="169.0" y="216.0" text-anchor="middle" style="fill:#fff;font-weight:600">pictures</text><g class="mark"><title>texts: 20</title><rect class="s1" x="238.0" y="196" width="90.0" height="30" rx="3"/></g><text class="t-tick" x="284.0" y="216.0" text-anchor="middle" style="fill:#fff;font-weight:600">texts</text><g class="mark"><title>send: 12</title><rect class="s2" x="238.0" y="232" width="53.2" height="30" rx="3"/></g><text class="t-tick" x="265.6" y="252.0" text-anchor="middle" style="fill:#fff;font-weight:600">send</text><g class="mark"><title>texts back: 22</title><rect class="s1" x="330.0" y="196" width="99.2" height="30" rx="3"/></g><text class="t-tick" x="380.6" y="216.0" text-anchor="middle" style="fill:#fff;font-weight:600">texts back</text><g class="mark"><title>send: 12</title><rect class="s2" x="330.0" y="232" width="53.2" height="30" rx="3"/></g><text class="t-tick" x="357.6" y="252.0" text-anchor="middle" style="fill:#fff;font-weight:600">send</text><g class="mark"><title>pictures back: 33</title><rect class="s1" x="431.2" y="196" width="149.8" height="30" rx="3"/></g><text class="t-tick" x="507.1" y="216.0" text-anchor="middle" style="fill:#fff;font-weight:600">pictures back</text><text class="t-strong" x="589.0" y="216.0" text-anchor="start">105</text></svg><figcaption>The times are our example. In the lower plan, the network works while the chips work.</figcaption></figure>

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

<figure class="fig sketch"><svg viewBox="0 0 600 270" role="img" aria-label="Two conveyor belts for one token. Loading takes a third of a microsecond, training 96. Loading is always finished first."><text class="sk-t sk-b" x="90" y="74" font-size="22" text-anchor="middle">load</text><path class="sk-f3" d="M172 48L172 48Q184 48 184 60L184 76Q184 88 172 88L172 88Q160 88 160 76L160 60Q160 48 172 48Z"/><path class="sk-l3" d="M172 48 C172 48, 172 48, 172 48 M172 48 C172 48, 172 48, 172 48 M172 48 C179.1 46.6, 183.7 51.7, 184.5 61.7 M172.7 48.6 C182.4 47.5, 184.5 51.7, 184.7 62.2 M184 61.5 C184.4 66.4, 184.9 70, 183.7 77.6 M183.4 60.1 C183.3 64.7, 184.4 68, 184.3 76.7 M184 76 C182.6 83.7, 179.1 87.9, 170.7 90.2 M185.3 76.6 C182.9 82.7, 177.5 89, 169.7 85.7 M172 88 C172 88, 172 88, 172 88 M172 88 C172 88, 172 88, 172 88 M172 88 C165.6 89.8, 162 83.5, 158.3 74.6 M173.5 86.3 C164.5 90.1, 159 85.1, 162.3 77.2 M159.6 77.4 C161.7 69.3, 161.4 66.9, 160.4 61 M159.6 75.1 C159.6 69.5, 160 64.4, 160.2 60.5 M160 60 C160.7 53.7, 164.5 46.4, 173.3 46 M160.8 61.6 C161.5 51.3, 164.8 48.8, 173.6 49.7 M172 48 C172 48, 172 48, 172 48 M172 48 C172 48, 172 48, 172 48"/><text class="sk-t sk-c3" x="300" y="76" font-size="21" text-anchor="middle">0.34 microseconds</text><text class="sk-t sk-b" x="90" y="164" font-size="22" text-anchor="middle">train</text><path class="sk-f2" d="M172 138L568 138Q580 138 580 150L580 166Q580 178 568 178L172 178Q160 178 160 166L160 150Q160 138 172 138Z"/><path class="sk-l2" d="M172.5 139.1 C250.9 135.7, 331.4 136.2, 567.8 138.7 M171.9 137.4 C319.2 136.3, 465.5 137.2, 568.2 137.4 M568 138 C577.8 136.1, 580 140.7, 580.9 148.5 M567.8 138.4 C574.8 139.2, 578.8 142.7, 581.1 151.4 M580.2 148.5 C578.8 154.3, 579.8 158.1, 578.4 167.6 M580.2 150.2 C580.1 153.8, 579.5 156.3, 579.2 165.9 M580 166 C580.7 172, 574.6 180.1, 566.8 177.7 M581.1 164.5 C581.3 174.3, 575.7 178.1, 567.9 180 M567.2 178.2 C414.2 177.1, 259.7 178.1, 173.2 179 M568.3 178.6 C458.7 177.8, 348.2 177.5, 172 178 M172 178 C166.1 177.9, 162 171.9, 161.5 164.1 M170.3 176.4 C164.9 179.3, 159.9 174.9, 158.6 164.8 M158.8 164.8 C160.1 162, 160.7 156.1, 160.7 151.4 M160.2 165.6 C160 161.2, 159.4 157.2, 159.9 149.4 M160 150 C161.1 139.8, 165.6 137.1, 170.6 137.9 M161.2 150.9 C161.4 140.1, 163.1 136.4, 172 137.5 M172 138 C172 138, 172 138, 172 138 M172 138 C172 138, 172 138, 172 138"/><text class="sk-t" x="370" y="165.1" font-size="21" text-anchor="middle">96 microseconds</text><text class="sk-t" x="300" y="232" font-size="21" text-anchor="middle">twice as many tokens? both total times double</text></svg><figcaption>Two bars for one token, not to scale: the lower one is really 280 times longer. For a longer text, both total times grow together.</figcaption></figure>

The 338 is from real files. We took 328 pictures on this website and estimated their tokens with the rule from [Part 2](part-2-the-whole-machine.md). The published code also changes the size of small pictures, so its number would differ a little. Text has about 4.5 bytes for each token. So a picture token is about 75 times heavier on the disk.

[![Terminal: the schedule, the pictures, and the loading rule](/img/papers/deepseek-v41/v41_part10_load-run.png)](/img/papers/deepseek-v41/v41_part10_load-run.png)

In one microsecond, our disk gives 1,000 bytes and our GPU does a billion calculations. So a token needs 0.34 microseconds to load and 96 to train on. Loading wins easily. Now take a model with 1,000 times less work for each token. It needs 0.096 microseconds to train, and the disk is too slow. This is what the paper means with small models: cheap tests suffer from the disk, and the large model does not.

## Share the pictures with a plan {§3.1.1}

"With load balancing" is worth a look. Suppose 8 machines share our 328 pictures. The simple way is to cut the list into 8 equal parts. But some pictures are large.

<figure class="fig"><svg viewBox="0 0 720 260" role="img" aria-label="In order: the largest load is 1.20 times the average. With a plan: 1.00."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">Bytes of pictures for each of 8 machines. The line is a fair share</text><text class="t-strong" x="185.0" y="54.0" text-anchor="middle">shared out in order</text><g class="mark"><title>1.06</title><rect class="s2" x="30" y="99.2" width="30" height="126.8" rx="3"/></g><g class="mark"><title>0.90</title><rect class="s2" x="69" y="117.7" width="30" height="108.3" rx="3"/></g><g class="mark"><title>1.01</title><rect class="s2" x="108" y="104.7" width="30" height="121.3" rx="3"/></g><g class="mark"><title>1.02</title><rect class="s2" x="147" y="104.0" width="30" height="122.0" rx="3"/></g><g class="mark"><title>1.14</title><rect class="s2" x="186" y="88.6" width="30" height="137.4" rx="3"/></g><g class="mark"><title>1.20</title><rect class="s2" x="225" y="82.5" width="30" height="143.5" rx="3"/></g><g class="mark"><title>0.90</title><rect class="s2" x="264" y="117.6" width="30" height="108.4" rx="3"/></g><g class="mark"><title>0.77</title><rect class="s2" x="303" y="133.7" width="30" height="92.3" rx="3"/></g><line class="base-line" x1="24" y1="106" x2="342" y2="106"/><text class="t-note" x="185.0" y="248.0" text-anchor="middle">largest: 1.20 times the average</text><text class="t-strong" x="530.0" y="54.0" text-anchor="middle">shared out with a plan</text><g class="mark"><title>1.00</title><rect class="s1" x="375" y="106.1" width="30" height="119.9" rx="3"/></g><g class="mark"><title>1.00</title><rect class="s1" x="414" y="106.1" width="30" height="119.9" rx="3"/></g><g class="mark"><title>1.00</title><rect class="s1" x="453" y="106.1" width="30" height="119.9" rx="3"/></g><g class="mark"><title>1.00</title><rect class="s1" x="492" y="106.1" width="30" height="119.9" rx="3"/></g><g class="mark"><title>1.00</title><rect class="s1" x="531" y="106.1" width="30" height="119.9" rx="3"/></g><g class="mark"><title>1.00</title><rect class="s1" x="570" y="106.0" width="30" height="120.0" rx="3"/></g><g class="mark"><title>1.00</title><rect class="s1" x="609" y="106.0" width="30" height="120.0" rx="3"/></g><g class="mark"><title>1.00</title><rect class="s1" x="648" y="105.4" width="30" height="120.6" rx="3"/></g><line class="base-line" x1="369" y1="106" x2="687" y2="106"/><text class="t-note" x="530.0" y="248.0" text-anchor="middle">largest: 1.00 times the average</text></svg><figcaption>Our 328 pictures on 8 machines. Everybody has to wait for the largest load.</figcaption></figure>

In order, one machine gets 1.20 times the average number of bytes. If all disks are equally fast, all others wait for it. The better plan is an old one. Take the pictures from large to small. Give each to the machine with the least work so far. Then the largest load is 1.005 times the average, which the picture rounds to 1.00.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_v41_share"></div><figcaption>The same 328 pictures as boxes, and the line of a fair share. Give them out in order, then with the plan, and compare the towers.</figcaption></figure>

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

<figure class="fig sketch"><svg viewBox="0 0 600 320" role="img" aria-label="Three groups of machines. One turns pictures into tokens, one reads, one writes. Each group can grow alone."><path class="sk-f2" d="M32 96L168 96Q180 96 180 108L180 174Q180 186 168 186L32 186Q20 186 20 174L20 108Q20 96 32 96Z"/><path class="sk-l2" d="M29.8 94.6 C61.1 97.2, 86.5 96.9, 166.3 94.6 M31.4 95.8 C78.5 97.4, 127.7 97.4, 167.9 95.2 M168 96 C175.1 94.6, 179.7 99.7, 180.5 109.7 M168.7 96.6 C178.4 95.5, 180.5 99.7, 180.7 110.2 M180 109.9 C180.8 130.2, 181.4 148.9, 179.6 176 M179.3 108.1 C178.7 126.2, 180 142.7, 180.4 174.9 M180 174 C178.6 181.7, 175.1 185.9, 166.7 188.2 M181.3 174.6 C178.9 180.7, 173.5 187, 165.7 183.7 M168.2 185.5 C119.4 187.8, 67.1 186.1, 34.2 187.3 M167 187 C135.5 185.4, 101.7 185.8, 33 185.8 M32 186 C25.6 187.8, 22 181.5, 18.3 172.6 M33.5 184.3 C24.5 188.1, 19 183.1, 22.3 175.2 M19.6 175.7 C22.1 150.3, 21.7 132.1, 20.4 109.3 M19.5 172.9 C19.1 148.8, 19.6 125.4, 20.3 108.6 M20 108 C20.7 101.7, 24.5 94.4, 33.3 94 M20.8 109.6 C21.5 99.3, 24.8 96.8, 33.6 97.7 M32 96 C32 96, 32 96, 32 96 M32 96 C32 96, 32 96, 32 96"/><text class="sk-t sk-b" x="100" y="135" font-size="20" text-anchor="middle">pictures</text><text class="sk-t" x="100" y="160.6" font-size="20" text-anchor="middle">to tokens</text><path class="sk-f1" d="M232 60L368 60Q380 60 380 72L380 208Q380 220 368 220L232 220Q220 220 220 208L220 72Q220 60 232 60Z"/><path class="sk-l1" d="M232.9 61.9 C258.6 58.1, 288.1 59.1, 367.6 61.3 M231.8 59 C283 58.6, 332.5 60.2, 368.4 58.9 M368 60 C377.8 58.1, 380 62.7, 380.9 70.5 M367.8 60.4 C374.8 61.2, 378.8 64.7, 381.1 73.4 M380.3 70.1 C379.4 104.9, 380.7 137.3, 378 210 M380.3 72.3 C380.3 102.5, 379.6 131.1, 379 207.9 M380 208 C380.7 214, 374.6 222.1, 366.8 219.7 M381.1 206.5 C381.3 216.3, 375.7 220.1, 367.9 222 M366.6 220.4 C315.4 219.3, 261.5 221.1, 234.2 221.7 M368.6 221 C331 220.4, 291.8 219.9, 232 219.9 M232 220 C226.1 219.9, 222 213.9, 221.5 206.1 M230.3 218.4 C224.9 221.3, 219.9 216.9, 218.6 206.8 M218.6 206.5 C219.3 168.9, 220.1 127.4, 220.8 73.8 M220.2 207.5 C219.5 169.5, 218.8 132, 219.9 71.2 M220 72 C221.1 61.8, 225.6 59.1, 230.6 59.9 M221.2 72.9 C221.4 62.1, 223.1 58.4, 232 59.5 M232 60 C232 60, 232 60, 232 60 M232 60 C232 60, 232 60, 232 60"/><text class="sk-t sk-b" x="300" y="121.2" font-size="20" text-anchor="middle">reading</text><text class="sk-t" x="300" y="146.8" font-size="20" text-anchor="middle">lower half,</text><text class="sk-t" x="300" y="172.4" font-size="20" text-anchor="middle">many tokens</text><path class="sk-f3" d="M432 96L568 96Q580 96 580 108L580 174Q580 186 568 186L432 186Q420 186 420 174L420 108Q420 96 432 96Z"/><path class="sk-l3" d="M431.7 96.7 C460.4 94.6, 485.3 96.8, 568.9 95.5 M432.2 96.4 C485.3 95.5, 539.5 96.4, 568.9 96.9 M568 96 C576.1 98, 580.3 102.1, 581.3 107.7 M567 96.1 C576.2 93.9, 582.1 101.7, 581.6 108.7 M580.6 106.7 C581.2 131.5, 578.9 157.5, 580.8 176 M579 108.5 C579.9 133, 579.4 158.3, 579.9 172.9 M580 174 C578.3 182.8, 574.2 185.8, 566.9 187.6 M581 174.8 C578.6 183.9, 577.9 185.2, 570.1 187.3 M569.5 187.3 C538.6 186.4, 510.2 187.4, 434.2 183.8 M568 187 C526.5 185.1, 484.1 186, 431.1 186.1 M432 186 C422.3 184, 422 182.6, 420.4 176 M431.4 184.4 C425.4 186.5, 420.8 182.7, 420.1 175.5 M421.9 173.7 C417.5 156.2, 419.5 141.5, 421.2 105.9 M420.9 174.2 C420.5 148.2, 420.8 122.6, 419.5 108.1 M420 108 C421.5 98.4, 422.2 95.8, 432.4 97.8 M421.7 108.2 C421.2 102, 426.5 97.1, 430.4 98.2 M432 96 C432 96, 432 96, 432 96 M432 96 C432 96, 432 96, 432 96"/><text class="sk-t sk-b" x="500" y="135" font-size="20" text-anchor="middle">writing</text><text class="sk-t" x="500" y="160.6" font-size="20" text-anchor="middle">one by one</text><path class="sk-l0" d="M182.4 139.6 C189.1 142.2, 197.2 141.2, 213.9 142.1 M184.6 139.6 C190.2 139.3, 197.5 139.7, 215.1 140.6"/><path class="sk-l0" d="M216.6 139.5 C214 141.7, 212.3 143.1, 204.6 146.8 M216.3 140.4 C213.7 142, 211.1 143.5, 204.7 146.8"/><path class="sk-l0" d="M216.1 140.6 C213.1 138.6, 211.3 137.8, 205 132.8 M215.7 140.1 C213.2 138.6, 210.3 136.6, 204.9 133.3"/><path class="sk-l0" d="M383.1 140.6 C390.2 138.8, 397.6 141.4, 417.9 141.2 M383.5 139.4 C392.6 140.8, 400.8 139.3, 416.5 139.8"/><path class="sk-l0" d="M415.2 139.8 C414.3 140.7, 410.8 143.4, 404.4 146.5 M416 140.3 C412.3 142.1, 409.4 144.1, 405.2 146.5"/><path class="sk-l0" d="M416.3 139.4 C413.5 139.1, 411.4 136.5, 404.9 134 M416.1 140 C412.6 138, 408.6 135.6, 404.6 133"/><text class="sk-t" x="400" y="46" font-size="20" text-anchor="middle">the memory moves</text><path class="sk-l0 sk-dash" d="M399.7 57.6 C400.7 70.7, 400.9 82.2, 401.4 126.3 M400.7 55.2 C399.4 79.9, 399.8 104.8, 399.7 124.9"/><path class="sk-l0" d="M399.4 126.2 C398.1 123.7, 396.7 121, 392.7 114.3 M400.4 126.2 C397.4 121.9, 394.9 117.9, 393.4 115.2"/><path class="sk-l0" d="M400.6 125.7 C401.4 123.3, 402.6 121.1, 406.6 115.3 M399.7 125.9 C402.9 121.5, 405.3 117.2, 406.9 115.1"/><text class="sk-t" x="300" y="264" font-size="21" text-anchor="middle">many long files today? add machines to the middle</text><text class="sk-t" x="300" y="298" font-size="20" text-anchor="middle">the others stay as they are</text></svg><figcaption>Three groups with different work. Picture tokens move to the second one, and the memory moves to the third.</figcaption></figure>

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

<figure class="fig sketch mm"><svg viewBox="0 0 600 556" role="group" aria-label="Mind map: The engine room"><path class="sk-f0" d="M264 225.5L336 225.5Q352 225.5 352 241.5L352 314.5Q352 330.5 336 330.5L264 330.5Q248 330.5 248 314.5L248 241.5Q248 225.5 264 225.5Z"/><path class="sk-l0" d="M262.4 225.9 C276.8 225.8, 291.1 224.5, 334.4 224 M265.1 226 C289.6 225.9, 315.7 226.3, 336.1 226.4 M336 225.5 C346.4 223.4, 350.1 229.4, 351.9 241.8 M337 223.8 C348.2 227.1, 350.4 230.7, 352.1 241 M350.6 240.4 C353.4 258.6, 352.4 270.8, 353 316.3 M352.4 241.2 C351.9 269.9, 352.8 300.1, 352 314.4 M352 314.5 C353.1 326.2, 345.6 330.2, 335.9 329.5 M351.9 316.1 C354.4 324.9, 345.7 332.3, 335.4 331.4 M333.9 329.9 C323.4 331.1, 308.3 329.4, 266.1 332.3 M335.4 331.4 C308.5 330.1, 281.1 330.5, 264.2 331.6 M264 330.5 C251.5 330.5, 249.7 325.8, 247.7 312.4 M263.9 329.5 C253.1 329.8, 246.2 324.2, 249.2 312.3 M246.3 314.8 C248.3 291.1, 246.7 261.9, 247.8 243.4 M248 315.3 C248.2 295.5, 247.8 274.2, 248.4 242 M248 241.5 C248.5 229.3, 255.3 226.6, 265.3 224.9 M248.7 240.4 C248.1 228.4, 252.4 227.5, 264.9 224.7 M264 225.5 C264 225.5, 264 225.5, 264 225.5 M264 225.5 C264 225.5, 264 225.5, 264 225.5"/><text class="sk-t sk-b" x="300" y="259.7" font-size="19.5" text-anchor="middle">The</text><text class="sk-t sk-b" x="300" y="284.6" font-size="19.5" text-anchor="middle">engine</text><text class="sk-t sk-b" x="300" y="309.6" font-size="19.5" text-anchor="middle">room</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="171.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 258.0C242 258.0 242 28.5 236 28.5"/><path class="sk-l1" d="M248 259.6C242 259.6 242 30.1 236 30.1"/><path class="sk-f1" d="M11 8L223 8Q233 8 233 18L233 39Q233 49 223 49L11 49Q1 49 1 39L1 18Q1 8 11 8Z"/><path class="sk-l1" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.5 26.3, 234.1 31.2, 232.6 41 M232.3 18.1 C232.2 24.1, 233.4 28.5, 233.4 39.9 M233 39 C231.6 45.3, 228.7 48.9, 221.7 51.2 M234.3 39.6 C231.9 44.3, 227.2 50, 220.7 46.7 M223.1 48.6 C146.5 51.1, 66.8 49.6, 12.9 50.1 M222.1 49.9 C172 48.2, 120 48.6, 11.9 48.8 M11 49 C5.9 50.8, 3 45.2, -0.7 37.6 M12.5 47.3 C4.8 51.1, 0 46.8, 3.3 40.2 M0.6 40.7 C3.1 30.3, 2.7 27, 1.4 19.3 M0.5 37.9 C0.5 30.5, 1 23.7, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">Send while you work</text><g class="mm-n"><path class="sk-l1" d="M7.9 54.9 C6.9 74.6, 9.2 98, 6.6 166.3 M6.8 52 C6.3 94, 5.4 137.1, 7.4 163.9"/><text class="sk-t" x="20" y="78" font-size="19.5" text-anchor="start">pictures travel during</text><text class="sk-t" x="20" y="103" font-size="19.5" text-anchor="start">the text step</text><text class="sk-t" x="20" y="137" font-size="19.5" text-anchor="start">129 becomes 105 in</text><text class="sk-t" x="20" y="162" font-size="19.5" text-anchor="start">our example</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="205.0" width="234" height="146.0" rx="10"/><path class="sk-l3 sk-thick" d="M248 278.0C242 278.0 242 225.5 236 225.5"/><path class="sk-l3" d="M248 279.6C242 279.6 242 227.1 236 227.1"/><path class="sk-f3" d="M11 205L223 205Q233 205 233 215L233 236Q233 246 223 246L11 246Q1 246 1 236L1 215Q1 205 11 205Z"/><path class="sk-l3" d="M10.7 205.7 C54.5 204, 94.8 205.8, 223.8 204.5 M11.2 205.4 C94.1 204.6, 178 205.5, 223.8 205.8 M223 205 C229.8 207, 233.3 210.4, 234.3 214.7 M222 205.1 C229.9 202.9, 235.1 210.1, 234.6 215.7 M233.6 213.7 C233.8 222, 231.4 231.4, 233.8 238 M232 215.5 C233.5 223.1, 232.9 231.6, 232.9 234.9 M233 236 C231.3 243.5, 227.8 245.8, 221.9 247.6 M234 236.8 C231.6 244.6, 231.5 245.2, 225.1 247.3 M224.3 247.1 C177.5 247.1, 132.9 247.9, 12.9 244.1 M223 246.9 C157.7 245.2, 91.6 245.9, 10.2 246.1 M11 246 C2.6 244, 3 243.3, 1.4 238 M10.4 244.4 C5.7 246.5, 1.8 243.4, 1.1 237.5 M2.9 235.7 C-0.9 229.7, 1.1 226.5, 2.2 212.9 M1.9 236.2 C1.5 227.8, 1.8 219.7, 0.5 215.1 M1 215 C2.5 206.7, 2.5 204.8, 11.4 206.8 M2.7 215.2 C2.2 210.3, 6.8 206.1, 9.4 207.2 M11 205 C11 205, 11 205, 11 205 M11 205 C11 205, 11 205, 11 205"/><text class="sk-t sk-b" x="117" y="232.1" font-size="19.5" text-anchor="middle">Load while you train</text><g class="mm-n"><path class="sk-l3" d="M5.4 249.6 C6.5 269.2, 8.2 285.6, 4.9 339.1 M7.6 249.6 C7.2 267.6, 7.7 286.5, 6.1 337.6"/><text class="sk-t" x="20" y="275" font-size="19.5" text-anchor="start">bytes for a token,</text><text class="sk-t" x="20" y="300" font-size="19.5" text-anchor="start">work for a token</text><text class="sk-t" x="20" y="334" font-size="19.5" text-anchor="start">the length cancels out</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="377.0" width="234" height="171.0" rx="10"/><path class="sk-l2 sk-thick" d="M248 298.0C242 298.0 242 397.5 236 397.5"/><path class="sk-l2" d="M248 299.6C242 299.6 242 399.1 236 399.1"/><path class="sk-f2" d="M11 377L223 377Q233 377 233 387L233 408Q233 418 223 418L11 418Q1 418 1 408L1 387Q1 377 11 377Z"/><path class="sk-l2" d="M12.4 375.6 C53.9 377.2, 97.6 377.4, 222.3 377.3 M11.8 377.9 C61.6 376.1, 111.5 375.8, 222.6 377.3 M223 377 C230.8 378, 233.8 380.4, 235 389 M224.7 376.7 C227.7 378.3, 231.6 379.1, 235.5 386.1 M234.2 386.8 C233.4 392.8, 232.5 398.1, 234.9 409.9 M234 387.8 C233.2 393, 233 399.1, 232.3 407.2 M233 408 C230.9 416.7, 231.3 417.8, 222.2 418.9 M233.7 409 C231.3 414.8, 230.8 420.4, 224.4 418 M221.6 416.8 C166.1 421.9, 114.2 421.2, 12.9 417 M223.8 418.8 C141.5 419, 61.4 418.2, 10.4 418.3 M11 418 C3.7 416.5, 2.9 416.4, -1 408.9 M12.7 416.6 C6.6 416.9, -1.3 415, -1.2 409.8 M0.9 410 C0 399.8, 0 392.6, 3 385.9 M1.2 407.2 C0.3 404.3, 0.5 399, 1.8 386.7 M1 387 C-1 379.8, 4.6 378.2, 10.5 378.2 M-0.9 385.8 C1.9 380, 3.4 378.3, 11.3 374.7 M11 377 C11 377, 11 377, 11 377 M11 377 C11 377, 11 377, 11 377"/><text class="sk-t sk-b" x="117" y="404.1" font-size="19.5" text-anchor="middle">Share the pictures</text><g class="mm-n"><path class="sk-l2" d="M7.3 423.7 C3.6 444.4, 4.8 468.2, 7.5 532.6 M6.1 422.2 C7.7 451.5, 7.4 479.3, 7 534"/><text class="sk-t" x="20" y="447" font-size="19.5" text-anchor="start">each picture is loaded</text><text class="sk-t" x="20" y="472" font-size="19.5" text-anchor="start">once</text><text class="sk-t" x="20" y="506" font-size="19.5" text-anchor="start">a plan makes loads</text><text class="sk-t" x="20" y="531" font-size="19.5" text-anchor="start">even</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="111.5" width="234" height="121.0" rx="10"/><path class="sk-l4 sk-thick" d="M352 268.0C358 268.0 358 132.0 364 132.0"/><path class="sk-l4" d="M352 269.6C358 269.6 358 133.6 364 133.6"/><path class="sk-f4" d="M377 111.5L589 111.5Q599 111.5 599 121.5L599 142.5Q599 152.5 589 152.5L377 152.5Q367 152.5 367 142.5L367 121.5Q367 111.5 377 111.5Z"/><path class="sk-l4" d="M376.2 112 C419.3 109.1, 462.5 111.4, 590.6 112.6 M376.6 111 C435.6 113, 493.8 111.7, 589.4 111.3 M589 111.5 C597.8 111.5, 600.4 112.9, 597.4 121.5 M589 110.7 C596.6 111.2, 599.2 115.6, 597.3 119.1 M600.8 122.5 C599.7 126, 600.2 131.4, 597.7 144.4 M599.8 120.5 C598.3 129.5, 598.5 137.5, 600 141.9 M599 142.5 C600.9 147.9, 596.4 152.3, 588.4 152.8 M599.5 143.7 C596.9 147.4, 596.1 153, 589.7 151.1 M588.7 152.8 C524.6 150.5, 457.6 152.1, 378.9 152.3 M588.7 153.3 C535.6 153.5, 483.8 153, 376.7 153 M377 152.5 C370.8 151.5, 368.8 147.6, 367 142.4 M376.6 151.2 C368.4 154.9, 366.5 149, 367.7 144.7 M364.9 142.5 C366.4 136.7, 368.7 129.6, 365.3 121.4 M366.4 143 C366.8 136.9, 366.8 132.4, 366.9 120.7 M367 121.5 C365.8 115.5, 368.2 109.7, 375.6 112.1 M366 123.2 C367.7 117.2, 371.1 113.1, 379.2 109.7 M377 111.5 C377 111.5, 377 111.5, 377 111.5 M377 111.5 C377 111.5, 377 111.5, 377 111.5"/><text class="sk-t sk-b" x="483" y="138.6" font-size="19.5" text-anchor="middle">Few programs</text><g class="mm-n"><path class="sk-l4" d="M370.8 155.9 C374.2 167, 370.5 183.3, 371.8 217.9 M372.9 157.3 C371.9 175.5, 373.1 194, 374 218"/><text class="sk-t" x="386" y="181.5" font-size="19.5" text-anchor="start">15 for reading a layer</text><text class="sk-t" x="386" y="215.5" font-size="19.5" text-anchor="start">11 for writing</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="298.5" width="234" height="146.0" rx="10"/><path class="sk-l0 sk-thick" d="M352 288.0C358 288.0 358 319.0 364 319.0"/><path class="sk-l0" d="M352 289.6C358 289.6 358 320.6 364 320.6"/><path class="sk-f0" d="M377 298.5L589 298.5Q599 298.5 599 308.5L599 329.5Q599 339.5 589 339.5L377 339.5Q367 339.5 367 329.5L367 308.5Q367 298.5 377 298.5Z"/><path class="sk-l0" d="M377.8 297 C418.6 302.3, 461.4 299, 589.1 300.3 M377.3 298.5 C445.5 297.5, 512.1 297, 588.3 297.8 M589 298.5 C594.4 297.5, 600.9 302.4, 598.2 306.5 M587.3 297.2 C594.4 296.6, 600.8 299.6, 598.2 309.6 M597 310.7 C599.9 316, 597.4 321.6, 598.8 331.3 M599.6 307.8 C599.6 314.3, 600.2 320, 599.5 329.2 M599 329.5 C600.5 336.1, 595.5 339.2, 588.7 339.2 M599.2 330.9 C596.6 337.7, 595.4 338.1, 589.1 341.7 M589.8 341.3 C513.2 336.4, 438.9 336.5, 378.9 340.2 M589.6 340.3 C521.4 340.4, 453.6 340.3, 376.9 340.2 M377 339.5 C371.8 339, 368.8 335.7, 369.1 328.4 M379 338.4 C369.2 340.3, 368.4 335.6, 365.4 332 M367.3 327.5 C367.3 326.1, 367.7 319.1, 366.1 309.4 M367.8 329 C367.9 324.2, 367.6 318.3, 366.1 309.4 M367 308.5 C366.6 303.6, 370.2 298.2, 379.1 298.5 M366.8 308.8 C367.4 301.8, 372.8 300.3, 376 297.2 M377 298.5 C377 298.5, 377 298.5, 377 298.5 M377 298.5 C377 298.5, 377 298.5, 377 298.5"/><text class="sk-t sk-b" x="483" y="325.6" font-size="19.5" text-anchor="middle">Three groups</text><g class="mm-n"><path class="sk-l0" d="M372.7 345.1 C373.7 361.6, 373.8 376.5, 374.4 430.8 M373.7 342.7 C372.3 373.2, 372.7 403.9, 372.7 429.4"/><text class="sk-t" x="386" y="368.5" font-size="19.5" text-anchor="start">pictures, reading,</text><text class="sk-t" x="386" y="393.5" font-size="19.5" text-anchor="start">writing</text><text class="sk-t" x="386" y="427.5" font-size="19.5" text-anchor="start">each grows alone</text></g></g></svg><figcaption>The whole page: a chip should never wait, so sending hides behind work, loading hides behind training, and jobs get their own machines.</figcaption></figure>

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)
