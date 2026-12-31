---
title: "MLA, Multi-Token Prediction and the 671B Count"
description: "DeepSeek-V3 keeps 70,272 bytes per token in memory, predicts two tokens ahead, and uses 37.55B of its 671B parameters per token. All counted."
date: 2026-11-10
tags: [deepseek, mixture-of-experts, mla, attention, llm, architecture]
series: "DeepSeek, From the Ground Up"
series_part: 6
motif: blocks
accent: "#4f8cff"
---

The pages before this one covered the feed-forward half of a DeepSeek-V3 layer: [the experts and the router](deepseek-2-the-v3-architecture.md), and [the bias that keeps the experts busy](deepseek-keeping-the-experts-busy.md#load-balancing-keeping-256-experts-busy). This page covers the other half, attention. Then it covers the one extra layer outside the main stack, and counts every parameter of the model.

Here the striking number is small. For every token of a conversation, V3 keeps **70,272 bytes** in memory. Plain attention with the same 128 heads and 61 layers would keep 4,997,120 bytes, about 71 times more.

> [!TIP] The whole idea in one minute
> **MLA** (multi-head latent attention) does not store a key and a value for every head. It stores one short **latent** vector of 512 numbers, from which all keys and values can be computed, and a position key of 64 numbers. At run time the keys are never computed at all: the query is moved into the space of the latent once, and compared with the stored vectors directly.
>
> **Multi-token prediction (MTP)** adds one layer that learns to predict the token **after** the next one. Counted from `config.json`, the main model has **671,026,419,200** parameters, and a token uses **37.55 billion** of them. The model page says 685B because the checkpoint also holds the MTP layer.

## MLA: a small memory for long conversations

Attention has a different problem from the experts: memory, not arithmetic.

While a model writes, it keeps a key and a value of every earlier token, for every head in every layer. That store is the KV cache; [LLM Inference, Part 2](llm-inference-2-kv-cache.md) explains it from zero. [Attention, Part 2](attention-2-mqa-gqa-mla.md) builds the attention variants MHA, GQA, MQA and MLA from scratch and compares them. Here we focus on V3's real numbers.

### Compress, then cache the compressed version

The idea in one sentence: do not store the keys and values, store one short vector from which both can be computed.

$$
c^{KV}_t = W^{DKV} h_t, \qquad k^{C}_t = W^{UK} c^{KV}_t, \qquad v^{C}_t = W^{UV} c^{KV}_t
$$

- $$h_t$$ is the hidden state of token $$t$$ as it enters attention (7,168 numbers in V3).
- $$W^{DKV}$$ is the down-projection, a matrix that maps $$h_t$$ to the short vector $$c^{KV}_t$$ (512 numbers). D stands for down.
- $$W^{UK}$$ and $$W^{UV}$$ are the up-projections (U for up). They map $$c^{KV}_t$$ to the keys $$k^{C}_t$$ and the values $$v^{C}_t$$ of all heads.

A toy case you can check. Let $$h = (2, 1, 1, 0)$$ and let $$W^{DKV}$$ add the first two numbers and the last two: $$c = (2 + 1,\ 1 + 0) = (3, 1)$$. Four numbers became two. Now let $$W^{UK} = \begin{pmatrix} 1 & 2 \\ 0 & 1 \end{pmatrix}$$. The key is $$(1 \cdot 3 + 2 \cdot 1,\ 0 \cdot 3 + 1 \cdot 1) = (5, 1)$$. The model stores only $$(3, 1)$$ and can compute the key again at any time.

These are the equations of the V2 paper. The released V3 code adds one step that the toy case leaves out: an RMSNorm rescales the latent before it is cached (the V3 report mentions these extra norms on page 22).

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V2 · §2.1.2 · page 7
> [![The low-rank key-value joint compression section of the DeepSeek-V2 paper: equations 9 to 11 compress the hidden state into a latent vector c and rebuild keys and values from it; MLA only needs to cache c, and the up-projections can be absorbed](/img/deepseek/papers/p2-v2-mla-cache.png)](/img/deepseek/papers/p2-v2-mla-cache.png)
>
> **What it says:** $$c^{KV}_t = W^{DKV} h_t$$, $$k^C_t = W^{UK} c^{KV}_t$$, $$v^C_t = W^{UV} c^{KV}_t$$. "During inference, MLA only needs to cache $$c^{KV}_t$$". Also, since $$W^{UK}$$ and $$W^{UV}$$ "can be absorbed" into the query and output matrices, "we even do not need to compute keys and values out for attention."
>
> **What it means:**
>
> Instead of storing 128 keys and 128 values for each token, MLA stores one short vector $$c$$. It rebuilds the keys and values from it when needed. It is like keeping a zip file instead of the folder: smaller on disk, and the folder can be rebuilt.
>
> The second sentence is the clever part. You do not even need to unzip. The rebuild matrices can be moved into the query side and the output side, so attention works directly on the compressed vectors. We check that below with real V3 shapes.

> [!DEFINITION] Latent vector
> A short vector that is not a key or a value itself, but from which keys and values can be computed by a fixed matrix. "Low-rank" means it is much shorter than what it replaces: 512 numbers in V3, against 128 heads × 128 numbers × 2 for full keys and values.

In V3's sizes: the hidden state has 7,168 numbers. $$W^{DKV}$$ maps it to $$d_c = 512$$ (`kv_lora_rank`). $$W^{UK}$$ and $$W^{UV}$$ map those 512 numbers back to 128 keys and 128 values of 128 numbers each. Queries get their own compression to 1,536 numbers (`q_lora_rank`). That does not shrink the cache; the paper says it saves activation memory in training.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="A fan-out. One token leaves one note of 512 numbers and a position key of 64 numbers. All 128 heads read the same note, each through its own matrix. Nothing else is stored for the token in this layer."><text class="sk-t sk-c3 sk-b" x="120" y="30" font-size="22" text-anchor="middle">stored once</text><path class="sk-f3" d="M32 110L208 110Q220 110 220 122L220 182Q220 194 208 194L32 194Q20 194 20 182L20 122Q20 110 32 110Z"/><path class="sk-l3 sk-hatch" d="M23.1 112.9 C23.1 112.9, 23.1 112.9, 23.1 112.9 M23.1 112.9 C23.1 112.9, 23.1 112.9, 23.1 112.9 M21.1 128.7 C27.9 123.3, 30.8 120.3, 36.5 112.8 M22 127.2 C26.3 123.8, 29.8 120.4, 34.2 113.1 M23.7 142.1 C33.1 132, 42 119.7, 47.3 114.1 M22.2 141.2 C28.4 132.7, 36 124.9, 46.6 113.3 M21.3 153.3 C34.1 142.6, 47.1 129, 57.2 111.5 M22.3 154.6 C33.5 141.5, 44.5 131, 58.6 112.8 M23.1 166.9 C33.4 154.4, 42 142.2, 69.9 114.8 M23.7 167.2 C40.8 149.4, 58.6 128.8, 70.4 113.9 M23.7 180.2 C38 163.9, 54.9 146.5, 80.6 112.3 M23.4 181.5 C42.8 157.8, 62.9 135.5, 82.9 113.6 M26.8 190.9 C45.5 165.5, 66.3 140.1, 94.1 111.4 M26.5 192 C43 172.5, 58 154.1, 94 112 M39 191.5 C50.5 174.3, 68.7 157.5, 105.4 114.7 M37.9 190.2 C55.6 170.9, 71.2 151.2, 107.2 113.6 M51.2 191.1 C64.3 173.1, 80.5 155.2, 118.3 112.3 M49.6 191.1 C74.5 163.8, 97.4 135.7, 119.1 112.9 M60.1 191.6 C84.3 170.5, 100.9 145, 128.5 111.5 M62.7 190.7 C78.2 173.4, 92.7 156, 131 113.4 M72.1 191 C95.6 165.8, 119.4 139.3, 142.9 111.4 M74.6 191.6 C96.7 165.9, 118.4 140.6, 141.6 114.1 M84.6 189.3 C112.3 161.4, 138.6 131.8, 154.3 114.8 M85.4 190.9 C111.1 160.4, 139.6 130.8, 154.1 113 M97.6 192.2 C113.9 173.8, 131.9 157.2, 168.2 112.1 M97.3 192 C122.2 162.7, 148.3 135, 166 112.8 M109.2 193.9 C132.8 165.1, 158.4 137.6, 179.3 114.4 M110.4 192 C123.5 174.9, 139.9 158.4, 177.8 113 M121.6 189.9 C149.5 161.2, 175.1 129.1, 189.7 114.4 M121.6 191.5 C141.7 169.9, 159.6 148.2, 189.2 114.1 M133.2 190.6 C151.1 173.2, 168.9 151.2, 201 113.1 M134.6 190.7 C155.8 166.5, 178.5 141.4, 201.8 113.2 M144.8 189.6 C166.1 168.2, 189.7 141.9, 215.9 114.6 M145.2 190.5 C163.8 171.1, 182 148.9, 214.2 113.9 M155.5 191.6 C180.1 165.2, 199.5 142.9, 217.6 123.1 M157.2 190.6 C172.7 175.3, 186 158.9, 218.3 123.5 M169.4 192.3 C184.2 172, 201.1 153.2, 219.3 135.3 M169.4 192.2 C183.4 174.6, 197 159.5, 218.1 137.2 M179.4 192.7 C189.5 182.9, 201.7 168.8, 219.1 148.3 M180.4 191.6 C190.9 180.4, 200.1 170.1, 217.3 149.7 M193.8 189.8 C202.9 181.9, 209.8 171.7, 216.3 163.5 M193.8 192.6 C201.1 181.9, 210.4 173.4, 217.8 163.3 M203.4 190.1 C208.7 189.6, 210.6 184, 217.9 175.5 M204.1 191.3 C208.8 188.3, 211.8 184.8, 216.7 176.5"/><path class="sk-l3" d="M32.9 111.9 C66.6 107.8, 104.1 108.7, 207.6 111.3 M31.8 109 C97.8 108.4, 162.2 110, 208.4 108.9 M208 110 C217.8 108.1, 220 112.7, 220.9 120.5 M207.8 110.4 C214.8 111.2, 218.8 114.7, 221.1 123.4 M220.3 120.1 C218.8 136.8, 220.1 151.1, 218 184 M220.3 122.3 C220.2 135.6, 219.4 147.5, 219 181.9 M220 182 C220.7 188, 214.6 196.1, 206.8 193.7 M221.1 180.5 C221.3 190.3, 215.7 194.1, 207.9 196 M206.6 194.4 C139.8 193.2, 70.4 195, 34.2 195.7 M208.6 195 C159.9 194.3, 109.6 193.8, 32 193.9 M32 194 C26.1 193.9, 22 187.9, 21.5 180.1 M30.3 192.4 C24.9 195.3, 19.9 190.9, 18.6 180.8 M18.6 180.5 C19.8 165.2, 20.6 146.1, 20.8 123.8 M20.2 181.5 C19.8 164.8, 19.1 148.5, 19.9 121.2 M20 122 C21.1 111.8, 25.6 109.1, 30.6 109.9 M21.2 122.9 C21.4 112.1, 23.1 108.4, 32 109.5 M32 110 C32 110, 32 110, 32 110 M32 110 C32 110, 32 110, 32 110"/><text class="sk-t sk-b" x="120" y="146" font-size="20" text-anchor="middle">the note</text><text class="sk-t sk-cq" x="120" y="171.6" font-size="19.5" text-anchor="middle">512 numbers</text><path class="sk-f2" d="M32 206L208 206Q220 206 220 218L220 260Q220 272 208 272L32 272Q20 272 20 260L20 218Q20 206 32 206Z"/><path class="sk-l2" d="M31.7 206.7 C68.4 204.7, 101.3 206.9, 208.9 205.5 M32.2 206.4 C101 205.5, 170.9 206.5, 208.9 206.9 M208 206 C216.1 208, 220.3 212.1, 221.3 217.7 M207 206.1 C216.2 203.9, 222.1 211.7, 221.6 218.7 M220.6 216.7 C221 232.7, 218.6 249.8, 220.8 262 M219 218.5 C220.2 234, 219.7 250.3, 219.9 258.9 M220 260 C218.3 268.8, 214.2 271.8, 206.9 273.6 M221 260.8 C218.6 269.9, 217.9 271.2, 210.1 273.3 M209.5 273.3 C170.1 272.9, 133.2 273.8, 34.2 269.8 M208 273 C154.1 271.1, 99.1 271.9, 31.1 272.1 M32 272 C22.3 270, 22 268.6, 20.4 262 M31.4 270.4 C25.4 272.5, 20.8 268.7, 20.1 261.5 M21.9 259.7 C17.8 248.3, 19.8 239.8, 21.2 215.9 M20.9 260.2 C20.5 243.6, 20.8 227.3, 19.5 218.1 M20 218 C21.5 208.4, 22.2 205.8, 32.4 207.8 M21.7 218.2 C21.2 212, 26.5 207.1, 30.4 208.2 M32 206 C32 206, 32 206, 32 206 M32 206 C32 206, 32 206, 32 206"/><text class="sk-t sk-b" x="120" y="233" font-size="20" text-anchor="middle">position key</text><text class="sk-t sk-cq" x="120" y="258.6" font-size="19.5" text-anchor="middle">64 numbers</text><text class="sk-t sk-b" x="470" y="30" font-size="22" text-anchor="middle">read by 128 heads</text><path class="sk-l0" d="M222.4 151.6 C251.5 139.7, 282.9 122.7, 369.9 74.1 M224.6 151.6 C254.2 135.3, 286.3 118.6, 371.1 72.6"/><path class="sk-l0" d="M372.6 71.5 C370.9 74.6, 370.1 76.9, 365.1 83.3 M372.3 72.4 C370.7 75, 369.2 77.6, 365.2 83.3"/><path class="sk-l0" d="M372.1 72.6 C368.7 71.8, 366.5 72.2, 359.2 70.9 M371.7 72.1 C368.8 72.2, 365.4 71.7, 359 71.4"/><path class="sk-f1" d="M390 48L556 48Q568 48 568 60L568 84Q568 96 556 96L390 96Q378 96 378 84L378 60Q378 48 390 48Z"/><path class="sk-l1" d="M389.1 48.6 C423 45.6, 457.2 48.3, 557.9 49.2 M389.5 47.4 C435.8 49.5, 481.2 47.9, 556.5 47.8 M556 48 C566.1 48, 569.4 50.1, 566.4 60 M556 47.2 C564.9 47.7, 568.2 52.8, 566.3 57.6 M569.8 61 C568.7 65.3, 569.2 71.7, 566.7 85.9 M568.8 59 C567.3 69.2, 567.5 78.3, 569 83.4 M568 84 C569.9 90.7, 564.8 95.8, 555.4 96.3 M568.5 85.2 C565.9 90.3, 564.4 96.5, 556.7 94.6 M555.7 96.4 C505.7 94.2, 452.6 96, 392.1 95.8 M555.7 96.9 C514.1 96.9, 473.9 96.4, 389.6 96.6 M390 96 C382.4 95, 379.8 90.5, 378 83.9 M389.6 94.7 C380 98.4, 377.5 91.9, 378.7 86.2 M375.9 84 C377.3 77.3, 379.7 69.3, 376.3 59.9 M377.4 84.5 C377.8 77.7, 377.8 72.5, 377.9 59.2 M378 60 C376.8 52.6, 379.9 46.2, 388.6 48.6 M377 61.7 C378.7 54.3, 382.8 49.6, 392.2 46.2 M390 48 C390 48, 390 48, 390 48 M390 48 C390 48, 390 48, 390 48"/><text class="sk-t" x="473" y="78.8" font-size="20" text-anchor="middle">head 1</text><path class="sk-l0" d="M221.8 151.4 C255.4 146.8, 281.3 147.1, 370.8 133.4 M223.9 152.8 C267.4 148.9, 312.8 143.6, 373 133.5"/><path class="sk-l0" d="M372.3 133.4 C369.6 136.1, 367.7 136.4, 361.8 142.7 M372.1 134 C369 136.7, 365.2 139, 361.5 141.7"/><path class="sk-l0" d="M371.9 134.6 C370 133.2, 367.7 131.2, 360.6 128.8 M372.2 133.7 C368 132.2, 364.1 130.7, 360 128.3"/><path class="sk-f1" d="M390 110L556 110Q568 110 568 122L568 146Q568 158 556 158L390 158Q378 158 378 146L378 122Q378 110 390 110Z"/><path class="sk-l1" d="M388.4 110.4 C421.6 111, 454.8 109.7, 554.4 108.5 M391.1 110.5 C449.7 111.3, 509.9 111.6, 556.1 110.9 M556 110 C563.7 107.9, 566.1 112.5, 567.9 122.3 M557 108.3 C565.5 111.6, 566.4 113.9, 568.1 121.5 M566.6 120.9 C569.2 129, 568.1 131.2, 569 147.8 M568.4 121.7 C567.8 131, 568.7 141.9, 568 145.9 M568 146 C569.1 155.1, 563 157.7, 555.9 157 M567.9 147.6 C570.4 153.7, 563 159.8, 555.4 158.9 M553.9 157.4 C524.5 158, 490.6 156.3, 392.1 159.8 M555.4 158.9 C492 158.5, 428.1 158.8, 390.2 159.1 M390 158 C380.2 158, 379.7 154.7, 377.7 143.9 M389.9 157 C381.7 157.3, 376.2 153.1, 379.2 143.8 M376.3 146.3 C378.6 139.7, 377 127.6, 377.8 123.9 M378 146.8 C377.7 140.2, 377.3 132.1, 378.4 122.5 M378 122 C378.5 112.5, 384 111.1, 391.3 109.4 M378.7 120.9 C378.1 111.6, 381.1 112, 390.9 109.2 M390 110 C390 110, 390 110, 390 110 M390 110 C390 110, 390 110, 390 110"/><text class="sk-t" x="473" y="140.8" font-size="20" text-anchor="middle">head 2</text><path class="sk-l0" d="M225.6 151.3 C253.9 158.4, 283.2 167.1, 371.7 197.2 M223.3 151.7 C282.4 167, 338.9 183.6, 372.6 196.6"/><path class="sk-l0" d="M372.1 195.3 C370.2 195.9, 367.5 196.9, 359.8 199 M371.9 195.6 C369.5 196.5, 366.7 197.6, 359.8 199.4"/><path class="sk-l0" d="M371.7 196.5 C370.1 194.5, 368 191.9, 362.5 187.1 M372 196.1 C369.9 193.5, 368.3 191.6, 363 186.4"/><path class="sk-f1" d="M390 172L556 172Q568 172 568 184L568 208Q568 220 556 220L390 220Q378 220 378 208L378 184Q378 172 390 172Z"/><path class="sk-l1" d="M387.8 172.3 C424.6 171.9, 456.7 171.1, 555.3 172.3 M390.4 171.5 C430.4 173, 472.3 173.1, 555.8 171.8 M556 172 C565.7 172.3, 567.2 175, 569.5 184.7 M558 173.8 C566.2 170.4, 569.5 175, 570 185.5 M567.9 185.3 C569 193, 566.4 200.2, 566.9 209.7 M568 184.4 C568.2 188.1, 567.7 193.8, 566.9 208.4 M568 208 C568.3 215, 565.6 219.6, 556.4 222.2 M567.4 209.9 C569.7 217.1, 561.6 218.1, 554.1 218.1 M556.5 218.5 C505.7 221.8, 457.7 221, 392.1 219.4 M555.2 220.8 C500.9 217.9, 448.6 216.9, 390.7 219.4 M390 220 C382.4 221.1, 379.6 214.5, 377.4 208.2 M390.1 219.3 C383.5 221.2, 380 214.3, 379.8 206.5 M376.7 208.7 C379.9 197.7, 378.7 190.4, 379.3 183.5 M378.7 206.9 C377 200.5, 378.5 193.9, 378.9 183.5 M378 184 C380.1 176.7, 383.6 171.5, 389.5 170.3 M376 184.4 C377.5 173.9, 384.4 169.5, 389.6 172.1 M390 172 C390 172, 390 172, 390 172 M390 172 C390 172, 390 172, 390 172"/><text class="sk-t" x="473" y="202.8" font-size="20" text-anchor="middle">head 3</text><path class="sk-l0" d="M224.9 151.1 C253.5 173.8, 286.1 195.4, 372.6 256.5 M224.8 152.9 C264.6 180.6, 304.8 208.6, 372.3 257.5"/><path class="sk-l0" d="M371.9 257.3 C369.7 257.4, 366.5 257.7, 359.7 257.4 M371.6 258 C368.3 258, 364.4 257.2, 359.3 256.7"/><path class="sk-l0" d="M371.4 258.4 C370.4 256.4, 370.2 253.4, 366.4 245.8 M371.8 257.7 C370.3 254.5, 368.5 250.9, 366.5 245.7"/><path class="sk-f1" d="M390 234L556 234Q568 234 568 246L568 270Q568 282 556 282L390 282Q378 282 378 270L378 246Q378 234 390 234Z"/><path class="sk-l1" d="M391.6 234.1 C423.2 237.2, 458.6 236.9, 556.2 236 M389.8 234.7 C446.5 232.6, 501 232.4, 555.4 234.9 M556 234 C563.3 232.3, 568.3 237.4, 566.6 247 M554.6 234.8 C561.8 234.3, 567.7 236, 566.7 244.4 M569.1 245.2 C569.5 252.2, 569.8 259.7, 569.2 271.6 M567.5 247.1 C568.7 252.2, 568.8 257.4, 568.1 270.9 M568 270 C567.6 279.3, 563.8 281.6, 556.9 282.9 M566.8 267.9 C569.1 280.5, 565.2 281.4, 557.8 282.4 M554.7 284 C491.2 281.2, 424.9 281.3, 392.1 283.3 M554.9 282.8 C512 281.7, 466.9 281.6, 389.1 281.9 M390 282 C380.1 284.1, 379.5 278.7, 377.1 268.1 M390.3 281.6 C380.1 280, 378.7 280.5, 380.4 269.1 M377.1 271 C376.8 264.9, 376 258.3, 376.4 247.5 M377.1 269.2 C378.5 260.8, 377.4 253.5, 377.2 246.8 M378 246 C377.4 236.5, 383.3 232, 392.1 235.5 M377.7 248 C376.9 236.2, 382.7 232, 388.3 235.1 M390 234 C390 234, 390 234, 390 234 M390 234 C390 234, 390 234, 390 234"/><text class="sk-t" x="473" y="264.8" font-size="20" text-anchor="middle">…</text><path class="sk-l0" d="M224.3 151.1 C254.1 185.4, 281.6 219.7, 373.3 320.2 M224.1 151.9 C275.2 211.4, 326.6 270.3, 371.9 320.5"/><path class="sk-l0" d="M371.7 319.2 C369.3 318.9, 367.4 318.9, 359.1 315.5 M372.2 319.7 C367.3 318.5, 362.8 317.2, 359.7 316.2"/><path class="sk-l0" d="M371.2 320.4 C372 316.9, 370.4 315.5, 369.6 307.6 M372.3 320.2 C370.7 314.8, 369.9 309.7, 370 307.2"/><path class="sk-f1" d="M390 296L556 296Q568 296 568 308L568 332Q568 344 556 344L390 344Q378 344 378 332L378 308Q378 296 390 296Z"/><path class="sk-l1" d="M390.9 295.9 C421.8 298.2, 456.2 298.3, 557.1 295.3 M389.1 295.6 C427.2 294.4, 463.3 293.8, 555.1 295.8 M556 296 C565.4 296.6, 569.4 299.9, 568.2 309.3 M555.6 295.9 C562.5 298.1, 565.8 302.2, 568.5 308.4 M565.9 309.5 C570 316.3, 568.7 324.4, 567.1 333.5 M567.1 307.5 C567.5 314.1, 568.5 318.9, 567 331.3 M568 332 C566.8 339.2, 562 343.5, 557.4 343.6 M566.3 330.3 C568.5 338.9, 563.8 344.7, 556.4 341.6 M557.3 345.1 C510 345, 462.9 346, 392.1 342.9 M556.9 344.7 C523.1 343.3, 487.5 344, 389.6 344.4 M390 344 C382.3 342.8, 379.4 338.6, 376.7 332.5 M390.6 343.8 C381.9 343.9, 377.4 341.7, 376 331.8 M377.4 333.4 C378.1 322.9, 377.7 316.7, 378 307.1 M377.8 331.6 C378.4 323.3, 379.2 313.1, 377.7 307.9 M378 308 C379 300.7, 383 296.8, 390.3 296.4 M379.4 307.1 C376.4 298.6, 381 294.4, 392.1 298.1 M390 296 C390 296, 390 296, 390 296 M390 296 C390 296, 390 296, 390 296"/><text class="sk-t" x="473" y="326.8" font-size="20" text-anchor="middle">head 128</text><text class="sk-t sk-b" x="300" y="376" font-size="20" text-anchor="middle">each head reads it through its own matrix</text></svg><figcaption>In short: a token leaves one note of 512 numbers and a position key of 64. All 128 heads read the same note, each through its own matrix.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 780 324" role="img" aria-label="MLA data flow in DeepSeek-V3: the hidden state is compressed to a 512-number latent plus a 64-number RoPE key, which are cached; keys and values for 128 heads come from the latent."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">MLA in DeepSeek-V3, one layer, one token (sizes from config.json)</text><rect class="box" x="300.0" y="40.0" width="180.0" height="40.0" rx="8"/><text class="t-note" x="390.0" y="57.0" text-anchor="middle">hidden state h</text><text class="t-tick" x="390.0" y="73.0" text-anchor="middle">7,168 numbers</text><rect class="box" x="30.0" y="120.0" width="200.0" height="40.0" rx="8"/><text class="t-note" x="130.0" y="137.0" text-anchor="middle">query latent</text><text class="t-tick" x="130.0" y="153.0" text-anchor="middle">1,536 (q_lora_rank)</text><rect class="box-2" x="30.0" y="200.0" width="200.0" height="52.0" rx="8"/><text class="t-note" x="130.0" y="223.0" text-anchor="middle">queries, 128 heads</text><text class="t-tick" x="130.0" y="239.0" text-anchor="middle">128 content + 64 RoPE each</text><rect class="box-on" x="300.0" y="120.0" width="180.0" height="40.0" rx="8"/><text class="t-note" x="390.0" y="137.0" text-anchor="middle">KV latent c</text><text class="t-tick" x="390.0" y="153.0" text-anchor="middle">512 (kv_lora_rank)</text><rect class="box-on" x="520.0" y="120.0" width="200.0" height="40.0" rx="8"/><text class="t-note" x="620.0" y="137.0" text-anchor="middle">RoPE key k_R</text><text class="t-tick" x="620.0" y="153.0" text-anchor="middle">64, shared by all heads</text><rect class="box" x="300.0" y="200.0" width="180.0" height="52.0" rx="8"/><text class="t-note" x="390.0" y="223.0" text-anchor="middle">keys, 128 heads</text><text class="t-tick" x="390.0" y="239.0" text-anchor="middle">128 content (+ k_R)</text><rect class="box" x="520.0" y="200.0" width="200.0" height="52.0" rx="8"/><text class="t-note" x="620.0" y="223.0" text-anchor="middle">values, 128 heads</text><text class="t-tick" x="620.0" y="239.0" text-anchor="middle">128 each</text><line class="edge" x1="340.0" y1="80.0" x2="140.0" y2="118.0" marker-end="url(#ah)"/><line class="edge" x1="390.0" y1="80.0" x2="390.0" y2="118.0" marker-end="url(#ah)"/><line class="edge" x1="440.0" y1="80.0" x2="610.0" y2="118.0" marker-end="url(#ah)"/><line class="edge" x1="130.0" y1="160.0" x2="130.0" y2="198.0" marker-end="url(#ah)"/><line class="edge" x1="380.0" y1="160.0" x2="380.0" y2="198.0" marker-end="url(#ah)"/><line class="edge" x1="430.0" y1="160.0" x2="600.0" y2="198.0" marker-end="url(#ah)"/><text class="t-tick" x="150.0" y="100.0" text-anchor="middle">W_DQ</text><text class="t-tick" x="400.0" y="104.0" text-anchor="start">W_DKV</text><text class="t-tick" x="540.0" y="100.0" text-anchor="start">W_KR + RoPE</text><text class="t-tick" x="140.0" y="184.0" text-anchor="start">W_UQ, W_QR</text><text class="t-tick" x="390.0" y="184.0" text-anchor="start">W_UK</text><text class="t-tick" x="520.0" y="184.0" text-anchor="start">W_UV</text><rect class="box-ghost" x="290.0" y="112.0" width="440.0" height="56.0" rx="10"/><text class="t-tick" x="735.0" y="145.0" text-anchor="start"></text><text class="t-s1" x="510.0" y="290.0" text-anchor="middle">Cached: 512 + 64 = 576 numbers per token per layer (the two highlighted boxes).</text><text class="t-tick" x="510.0" y="310.0" text-anchor="middle">Keys and values are never stored; with the absorb trick they are never even built.</text></svg><figcaption>MLA in one DeepSeek-V3 layer, with every size from config.json. The hidden state is compressed into a 512-number KV latent and a 64-number RoPE key. Only those two (highlighted) are cached. Keys and values for 128 heads are computed from the latent, and queries come from their own 1,536-number latent.</figcaption></figure>

The figure shows a second cached piece: a key of 64 numbers that carries the position of the token. It cannot be computed from the latent, so it is stored too. The section on position, below, explains it. Together they give the full cache entry:

$$
\text{MLA cache per token} = (d_c + d^R_h) \times l \times b
$$

- $$d_c$$ is the size of the latent and $$d^R_h$$ the size of the position key.
- $$l$$ is the number of layers, and $$b$$ is the number of bytes for each stored number.

A toy model with a latent of 4, a position key of 1, 2 layers and 2 bytes per number stores $$(4 + 1) \times 2 \times 2 = 20$$ bytes per token. For V3, the config gives $$d_c = 512$$, $$d^R_h = 64$$ and $$l = 61$$, and the numbers are stored in BF16:

$$
(512 + 64) \times 61 \times 2 = 70{,}272 \text{ bytes} = 68.6 \text{ KiB}
$$

> [!DEFINITION] BF16, FP8 and KiB
> **BF16** stores a number in 16 bits, which is 2 bytes. **FP8** stores it in 8 bits, 1 byte, with less precision. A **KiB** is 1,024 bytes and a **GiB** is $$1{,}024^3$$ bytes.

### How small is 70,272 bytes?

Compare it with what V3 would store with other kinds of attention. Plain multi-head attention (MHA) keeps a full key and a full value for every head. With V3's head shapes, a key has 192 numbers (128 for content, 64 for position) and a value has 128:

$$
\underbrace{128}_{\text{heads}} \times \underbrace{(192 + 128)}_{\text{key + value}} \times \underbrace{61}_{\text{layers}} \times \underbrace{2}_{\text{bytes}} = 4{,}997{,}120 \text{ bytes}
$$

That is 4,880 KiB, and $$4{,}997{,}120 / 70{,}272 = 71.1$$. Our script `part2_kv.py` prints this and four more rows:

```text
== KV cache per token, 61 layers ==
  MLA stores d_c + d_R = 512 + 64 = 576 numbers per layer; x 61 layers x 2 bytes = 70,272 bytes
  MHA, V3 head shapes (K 192, V 128 per head)           4,997,120 B/token    4880.0 KiB   71.11x MLA   128K tokens:  610.00 GiB
  MHA, textbook (2 x 128 heads x 128)                   3,997,696 B/token    3904.0 KiB   56.89x MLA   128K tokens:  488.00 GiB
  GQA, 8 KV groups x 128                                  249,856 B/token     244.0 KiB    3.56x MLA   128K tokens:   30.50 GiB
  MQA, 1 KV head x 128                                     31,232 B/token      30.5 KiB    0.44x MLA   128K tokens:    3.81 GiB
  MLA, BF16 (512 latent + 64 RoPE key)                     70,272 B/token      68.6 KiB    1.00x MLA   128K tokens:    8.58 GiB
  MLA, FP8 layout (512 B + 16 B scales + 128 B RoPE)       40,016 B/token      39.1 KiB    0.57x MLA   128K tokens:    4.88 GiB
```

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="Three bars drawn to scale: the memory that one token leaves in the 61 layers. Plain multi-head attention with the head sizes of V3: 4,880 KiB. Grouped-query attention with 8 groups: 244 KiB. MLA: 68.6 KiB, which is 71 times less than the first bar."><text class="sk-t sk-b" x="14" y="30" font-size="22" text-anchor="start">what one token leaves in memory</text><text class="sk-t" x="14" y="72" font-size="20" text-anchor="start">plain attention (MHA)</text><text class="sk-t sk-cbad sk-b" x="586" y="72" font-size="20" text-anchor="end">4,880 KiB</text><path class="sk-fbad" d="M20 84L580 84Q586 84 586 90L586 118Q586 124 580 124L20 124Q14 124 14 118L14 90Q14 84 20 84Z"/><path class="sk-lbad" d="M19.1 83.4 C132.8 85.8, 244.1 85.7, 579.3 83.4 M19.8 83.9 C215.3 86.8, 411.7 86.8, 580 83.7 M580 84 C583.1 82.6, 585.7 85.7, 586.5 91.7 M580.7 84.6 C586.4 83.5, 586.5 85.7, 586.7 92.2 M586 91.9 C586.6 100.5, 587.2 107.5, 585.6 120 M585.3 90.1 C585.1 98, 586.4 104.3, 586.4 118.9 M586 118 C584.6 121.7, 583.1 123.9, 578.7 126.2 M587.3 118.6 C584.9 120.7, 581.5 125, 577.7 121.7 M580.1 123.8 C376 126.1, 170.5 125.4, 20.9 124.5 M579.6 124.4 C444.5 123.1, 308.5 123.3, 20.4 123.9 M20 124 C17.6 125.8, 16 121.5, 12.3 116.6 M21.5 122.3 C16.5 126.1, 13 123.1, 16.3 119.2 M13.6 119.7 C16.1 107, 15.7 101.3, 14.4 91.3 M13.5 116.9 C13.4 106.9, 13.9 97.5, 14.3 90.6 M14 90 C14.7 87.7, 16.5 82.4, 21.3 82 M14.8 91.6 C15.5 85.3, 16.8 84.8, 21.6 85.7 M20 84 C20 84, 20 84, 20 84 M20 84 C20 84, 20 84, 20 84"/><text class="sk-t" x="14" y="172" font-size="20" text-anchor="start">GQA, 8 groups</text><text class="sk-t sk-b" x="586" y="172" font-size="20" text-anchor="end">244 KiB</text><path class="sk-f1" d="M18 184L38.6 184Q42.6 184 42.6 188L42.6 220Q42.6 224 38.6 224L18 224Q14 224 14 220L14 188Q14 184 18 184Z"/><path class="sk-l1" d="M18.9 185.9 C21.5 183.1, 27.9 184, 38.2 185.3 M17.8 183 C26.2 183.3, 32.9 184.9, 39 182.9 M38.6 184 C43.1 182.1, 42.6 184, 43.5 186.5 M38.4 184.4 C40.1 185.2, 41.4 186, 43.7 189.4 M42.9 186.1 C41.1 196.2, 42.5 203.8, 40.6 222 M42.9 188.3 C42.7 195.5, 42 201.1, 41.6 219.9 M42.6 220 C43.3 220.7, 39.9 226.1, 37.4 223.7 M43.7 218.5 C43.9 223, 40.9 224.1, 38.5 226 M37.2 224.4 C30.8 223.8, 21.8 225.6, 20.2 225.7 M39.2 225 C33.6 224.7, 26.3 224.2, 18 223.9 M18 224 C17.5 223.9, 16 220.5, 15.5 218.1 M16.3 222.4 C16.3 225.3, 13.9 223.6, 12.6 218.8 M12.6 218.5 C14 211.5, 14.8 200.6, 14.8 189.8 M14.2 219.5 C14 210.6, 13.3 202.2, 13.9 187.2 M14 188 C15.1 183.2, 16.9 183.1, 16.6 183.9 M15.2 188.9 C15.4 183.5, 14.4 182.4, 18 183.5 M18 184 C18 184, 18 184, 18 184 M18 184 C18 184, 18 184, 18 184"/><text class="sk-t sk-c3 sk-b" x="14" y="272" font-size="20" text-anchor="start">MLA</text><text class="sk-t sk-c3 sk-b" x="586" y="272" font-size="20" text-anchor="end">68.6 KiB</text><path class="sk-f3" d="M16 284L20 284Q22 284 22 286L22 322Q22 324 20 324L16 324Q14 324 14 322L14 286Q14 284 16 284Z"/><path class="sk-l3" d="M15.9 284.1 C17 283.7, 17.4 284.1, 20.2 283.9 M16 284.1 C17.6 283.9, 19.3 284, 20.2 284.2 M20 284 C21.4 286, 22.3 286.7, 23.3 285.7 M19 284.1 C21.6 281.9, 24.1 286.4, 23.6 286.7 M22.6 284.7 C22.9 298.5, 20.6 313.4, 22.8 324 M21 286.5 C22.3 299.7, 21.7 313.8, 21.9 320.9 M22 322 C20.3 324.2, 19.5 323.8, 18.9 325.6 M23 322.8 C20.6 325.2, 23.2 323.2, 22.1 325.3 M20.3 324.3 C19 323.8, 18.3 324, 16.4 323.6 M20 324.2 C18.9 323.9, 17.7 324, 15.8 324 M16 324 C12.9 322, 16 324, 14.4 324 M15.4 322.4 C16 324.5, 14.8 324, 14.1 323.5 M15.9 321.7 C11.9 311.8, 13.9 304.8, 15.2 283.9 M14.9 322.2 C14.5 307.9, 14.8 294, 13.5 286.1 M14 286 C15.5 283.1, 12.9 283.8, 16.4 285.8 M15.7 286.2 C15.2 286.7, 17.1 285.1, 14.4 286.2 M16 284 C16 284, 16 284, 16 284 M16 284 C16 284, 16 284, 16 284"/><path class="sk-l3" d="M118.4 303.6 C101.1 304.7, 85.2 303.6, 29.9 306.1 M120.6 303.6 C100.5 302.3, 82.3 302.6, 31.1 304.6"/><path class="sk-l3" d="M32.6 303.5 C34.4 303, 37.1 301.7, 42.9 297.4 M32.3 304.4 C35 302.7, 37.6 301.1, 43 297.4"/><path class="sk-l3" d="M32.1 304.6 C33.5 305.4, 36.1 307.2, 43.3 310.2 M31.7 304.1 C35 306, 37.7 307.4, 43.2 310.7"/><text class="sk-t" x="130" y="311" font-size="20" text-anchor="start">71 times less than the first bar</text><text class="sk-t sk-cq" x="300" y="372" font-size="19.5" text-anchor="middle">the bars are drawn to scale</text></svg><figcaption>In short: what one token leaves in memory, drawn to scale. MLA stores 68.6 KiB where plain attention with the same heads would store 4,880 KiB.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 780 286" role="img" aria-label="KV cache per token for DeepSeek-V3 shapes: MHA 4,880 KiB, GQA-8 244 KiB, MLA 68.6 KiB in BF16 and 39.1 KiB in the FP8 layout, MQA 30.5 KiB."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><g class="mark"><title>MHA (V3 head shapes): 4,997,120 bytes per token</title><path class="s2 bar-mark" d="M200,20H616.0Q620.0,20 620.0,24V40Q620.0,44 616.0,44H200Z"/></g><text class="t-note" x="190.0" y="37.0" text-anchor="end">MHA (V3 head shapes)</text><text class="t-val" x="628.0" y="37.0" text-anchor="start">4,880.0 KiB, 610.0 GiB</text><g class="mark"><title>MHA (textbook, 128 x 128): 3,997,696 bytes per token</title><path class="s2 bar-mark" d="M200,60H532.0Q536.0,60 536.0,64V80Q536.0,84 532.0,84H200Z"/></g><text class="t-note" x="190.0" y="77.0" text-anchor="end">MHA (textbook, 128 x 128)</text><text class="t-val" x="544.0" y="77.0" text-anchor="start">3,904.0 KiB, 488.0 GiB</text><g class="mark"><title>GQA, 8 groups: 249,856 bytes per token</title><path class="s3 bar-mark" d="M200,100H217.0Q221.0,100 221.0,104V120Q221.0,124 217.0,124H200Z"/></g><text class="t-note" x="190.0" y="117.0" text-anchor="end">GQA, 8 groups</text><text class="t-val" x="229.0" y="117.0" text-anchor="start">244.0 KiB, 30.5 GiB</text><g class="mark"><title>MLA, BF16: 70,272 bytes per token</title><path class="s1 bar-mark" d="M200,140H201.90625Q205.90625,140 205.90625,144V160Q205.90625,164 201.90625,164H200Z"/></g><text class="t-note" x="190.0" y="157.0" text-anchor="end">MLA, BF16</text><text class="t-val" x="213.9" y="157.0" text-anchor="start">68.6 KiB, 8.6 GiB</text><g class="mark"><title>MLA, FP8 layout: 40,016 bytes per token</title><path class="s1 bar-mark" d="M200,180H200.0Q203.36328125,180 203.36328125,183.36328125V200.63671875Q203.36328125,204 200.0,204H200Z"/></g><text class="t-note" x="190.0" y="197.0" text-anchor="end">MLA, FP8 layout</text><text class="t-val" x="211.4" y="197.0" text-anchor="start">39.1 KiB, 4.9 GiB</text><g class="mark"><title>MQA, 1 head: 31,232 bytes per token</title><path class="s3 bar-mark" d="M200,220H200Q203,220 203,223V241Q203,244 200,244H200Z"/></g><text class="t-note" x="190.0" y="237.0" text-anchor="end">MQA, 1 head</text><text class="t-val" x="211.0" y="237.0" text-anchor="start">30.5 KiB, 3.8 GiB</text><line class="axis" x1="200" y1="16" x2="200" y2="250"/><text class="t-tick" x="20.0" y="272.0" text-anchor="start">Per token in KiB, then the cache for one 128K-token (131,072) conversation in GiB. All with 61 layers.</text></svg><figcaption>KV cache per token for attention types with DeepSeek-V3's 61 layers and 128 heads, and the cache for one 128K-token conversation. MLA in BF16 needs 68.6 KiB per token and 8.6 GiB at 128K; full MHA with V3's head shapes would need 4,880 KiB and 610 GiB.</figcaption></figure>

Read the 128K column. A conversation of 128K tokens is 131,072 tokens. With plain MHA its cache would need 610 GiB. That is more than eight 80 GB GPUs hold together (640 GB, or 596 GiB). With MLA it needs $$70{,}272 \times 131{,}072 = 8.58$$ GiB. That is the difference between one long chat per server and dozens.

The "GQA, 8 KV groups" row is grouped-query attention, the choice of most other large models: heads share keys and values in groups. MLA stores 3.56 times less than that row. DeepSeek's later paper on V3's hardware lists the same 70.272 KB for V3 (2505.09343, Table 1). The same table gives 327.680 KB for Qwen-2.5 72B and 516.096 KB for LLaMA-3.1 405B, both GQA models, all in BF16.

The FP8 row is our estimate. It applies the "FP8 with scale" cache layout that DeepSeek's FlashMLA kernels documented for V3.2 (in the README before its September 2026 rewrite) to V3's 61 layers. It keeps 512 bytes of FP8 latent, 16 bytes of scales and the 64-number position key in BF16. That is 656 bytes per layer, and $$656 \times 61 = 40{,}016$$ bytes per token.

> [!WARNING] The cache is small, but attention is not free
> MLA shrinks memory, not the number of tokens each new token attends to. Every step still reads the whole cache, so cost grows with context length. Cutting that growth is the job of DeepSeek Sparse Attention, on [the page on sparse attention and V3.2](deepseek-5-sparse-attention-and-v3-2.md).

<details><summary>Research notes: the cache formulas in the V2 paper, and its "93.3% smaller KV cache"</summary>

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V2 · §2.1.4, Table 1 · page 9
> [![Table 1 of DeepSeek-V2: KV cache per token in elements for MHA (2 n_h d_h l), GQA (2 n_g d_h l), MQA (2 d_h l) and MLA ((d_c + d_h^R) l, about 9/2 d_h l), with MLA marked stronger; the caption says it equals GQA with only 2.25 groups](/img/deepseek/papers/p2-v2-table1.png)](/img/deepseek/papers/p2-v2-table1.png)
>
> **What it says:** MHA stores $$2 n_h d_h l$$ numbers per token, GQA $$2 n_g d_h l$$, MQA $$2 d_h l$$, and MLA $$(d_c + d^R_h) l \approx \tfrac{9}{2} d_h l$$. MLA's cache is "equal to GQA with only 2.25 groups", "but its performance is stronger than MHA."
>
> **What it means:**
>
> With $$d_h = 128$$, MLA's $$512 + 64 = 576$$ numbers equal $$4.5 \times 128$$. A GQA model with $$n_g$$ groups stores $$2 n_g \times 128$$. Set them equal and $$n_g = 2.25$$. So MLA costs about as much memory as GQA with two and a quarter key/value heads.
>
> The bold claim is the last column: MLA beats full MHA in their tests (Appendix D.2 of the V2 paper). Keep in mind that this comparison comes from DeepSeek's own small and large MoE models, not an independent study.

The V2 abstract says V2 "reduces the KV cache by 93.3%" against DeepSeek 67B. The arithmetic only works with mixed precisions. V2 caches $$(512 + 64) \times 60 = 34{,}560$$ numbers per token, and the paper deploys it with the cache quantised to about 6 bits on average, so 25,920 bytes. DeepSeek 67B uses GQA with 8 KV heads: $$2 \times 8 \times 128 \times 95 = 194{,}560$$ numbers, 389,120 bytes in BF16. And $$1 - 25{,}920 / 389{,}120 = 93.3\%$$. At equal BF16 precision the saving is $$1 - 69{,}120 / 389{,}120 = 82.2\%$$. The paper does not spell this out; the derivation is from the research dossier for this series, and it matches to the decimal.

</details>

## Absorption: never rebuild the keys at all

The V2 paper says the keys and values need not be computed at all. Why can the rebuild be skipped? An attention score is a dot product of a query $$q$$ with a key $$k = W^{UK} c$$. Matrix products can be regrouped:

$$
q^{\top} \big(W^{UK} c\big) \;=\; \big(W^{UK\top} q\big)^{\top} c
$$

- $$q$$ is one head's query (128 numbers) for the token being written.
- $$c$$ is one cached latent (512 numbers) of an earlier token.
- $$W^{UK}$$ is that head's slice of the key up-projection, a 128 × 512 matrix. $$W^{UK\top}$$ is the same matrix with rows and columns swapped.

The left side computes the key again for **every** cached token, then compares. The right side moves the query into the 512-number latent space **once**, then compares it with every cached $$c$$ directly. Same number, very different cost. The value side works the same way: take the weighted sum of the latents first, then apply $$W^{UV}$$ once.

<figure class="fig"><svg viewBox="0 0 780 226" role="img" aria-label="Weight absorption: instead of rebuilding a key from the cached latent for every token, the query is moved into the latent space once."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Two orders for the same attention score (one head, one cached token)</text><text class="t-note" x="20.0" y="44.0" text-anchor="start">Naive: rebuild the key, then compare</text><rect class="box-on" x="20.0" y="50.0" width="150.0" height="40.0" rx="8"/><text class="t-note" x="95.0" y="67.0" text-anchor="middle">cached c</text><text class="t-tick" x="95.0" y="83.0" text-anchor="middle">512</text><rect class="box" x="220.0" y="50.0" width="150.0" height="40.0" rx="8"/><text class="t-note" x="295.0" y="67.0" text-anchor="middle">key = W_UK c</text><text class="t-tick" x="295.0" y="83.0" text-anchor="middle">128, rebuilt</text><rect class="box-2" x="420.0" y="50.0" width="150.0" height="40.0" rx="8"/><text class="t-note" x="495.0" y="67.0" text-anchor="middle">query q</text><text class="t-tick" x="495.0" y="83.0" text-anchor="middle">128</text><rect class="box" x="620.0" y="50.0" width="140.0" height="40.0" rx="8"/><text class="t-note" x="690.0" y="67.0" text-anchor="middle">score q . key</text><text class="t-tick" x="690.0" y="83.0" text-anchor="middle">1 number</text><line class="edge" x1="170.0" y1="70.0" x2="218.0" y2="70.0" marker-end="url(#ah)"/><line class="edge" x1="370.0" y1="70.0" x2="618.0" y2="70.0" marker-end="url(#ah)"/><line class="edge" x1="570.0" y1="70.0" x2="618.0" y2="70.0" marker-end="url(#ah)"/><text class="t-note" x="20.0" y="134.0" text-anchor="start">Absorbed: move W_UK to the query side once, compare with the cache directly</text><rect class="box-2" x="20.0" y="140.0" width="150.0" height="40.0" rx="8"/><text class="t-note" x="95.0" y="157.0" text-anchor="middle">query q</text><text class="t-tick" x="95.0" y="173.0" text-anchor="middle">128</text><rect class="box" x="220.0" y="140.0" width="150.0" height="40.0" rx="8"/><text class="t-note" x="295.0" y="157.0" text-anchor="middle">q_lat = W_UK^T q</text><text class="t-tick" x="295.0" y="173.0" text-anchor="middle">512, once per step</text><rect class="box-on" x="420.0" y="140.0" width="150.0" height="40.0" rx="8"/><text class="t-note" x="495.0" y="157.0" text-anchor="middle">cached c</text><text class="t-tick" x="495.0" y="173.0" text-anchor="middle">512</text><rect class="box" x="620.0" y="140.0" width="140.0" height="40.0" rx="8"/><text class="t-note" x="690.0" y="157.0" text-anchor="middle">score q_lat . c</text><text class="t-tick" x="690.0" y="173.0" text-anchor="middle">same number</text><line class="edge" x1="170.0" y1="160.0" x2="218.0" y2="160.0" marker-end="url(#ah)"/><line class="edge" x1="370.0" y1="160.0" x2="618.0" y2="160.0" marker-end="url(#ah)"/><line class="edge" x1="570.0" y1="160.0" x2="618.0" y2="160.0" marker-end="url(#ah)"/><text class="t-tick" x="20.0" y="212.0" text-anchor="start">q . (W_UK c) = (W_UK^T q) . c : the same product, grouped differently. The value side works the same way with W_UV.</text></svg><figcaption>Two orders for the same attention score. Naive: rebuild a 128-number key from each cached latent, then compare it with the query. Absorbed: move the query into the 512-number latent space once per step, then compare it with each cached latent directly.</figcaption></figure>

A score becomes an attention weight in the usual way. The scores of one head against all cached tokens are multiplied by a scale $$\beta$$ and passed through a softmax, and the weights mix the values:

$$
a_j = \frac{e^{\beta\, q^{\top} k_j}}{\sum_{m} e^{\beta\, q^{\top} k_m}}, \qquad o = \sum_j a_j\, v_j
$$

- $$a_j$$ is the weight of cached token $$j$$; the sum over $$m$$ runs over all cached tokens, so the weights add up to 1.
- $$\beta = 1/\sqrt{192}$$ in the V2 paper: 192 is the full length of a key, 128 for content plus 64 for position. In the code below it is `scale`.
- $$o$$ is the output of the head, the weighted sum of the values $$v_j$$.

By hand, with two cached tokens that score 7 and 0: the scaled scores are $$7/\sqrt{192} = 0.505$$ and 0, and the weights are 0.62 and 0.38. Absorption changes none of this. It only changes how $$q^{\top} k_j$$ and the sum of values are computed.

The toy case from the MLA section, continued. $$W^{UK} = \begin{pmatrix} 1 & 2 \\ 0 & 1 \end{pmatrix}$$, $$c = (3, 1)$$ and $$q = (1, 1)$$. Naive: the key is $$(5, 1)$$, and the score is $$1 \cdot 5 + 1 \cdot 1 = 6$$. Absorbed: $$W^{UK\top} q = (1 \cdot 1 + 0 \cdot 1,\ 2 \cdot 1 + 1 \cdot 1) = (1, 3)$$, and the score is $$1 \cdot 3 + 3 \cdot 1 = 6$$.

`part2_kv.py` runs both orders with V3's real per-head shapes, random weights and 64 cached tokens. The shapes are 128 heads, latent 512, content head 128, position part 64 and value head 128. The core of both methods:

```python
# Method 1: naive. Rebuild keys and values of every head for every cached token.
k_c = torch.einsum('hdc,tc->htd', W_uk, c_kv)                    # (128, T, 128)
v_c = torch.einsum('hdc,tc->htd', W_uv, c_kv)                    # (128, T, 128)
scores1 = (torch.einsum('hd,htd->ht', q_c, k_c) + q_r @ k_r.T) * scale
o1 = torch.einsum('ht,htd->hd', scores1.softmax(-1), v_c)        # (128, 128)

# Method 2: absorbed. Move W^UK onto the query side and W^UV after the weighted sum.
q_lat = torch.einsum('hd,hdc->hc', q_c, W_uk)                    # (128, 512): query seen in latent space
scores2 = (q_lat @ c_kv.T + q_r @ k_r.T) * scale                 # score straight against the cache
x = scores2.softmax(-1) @ c_kv                                   # (128, 512): weighted sum of latents
o2 = torch.einsum('hc,hdc->hd', x, W_uv)                         # apply W^UV once, at the end
```

```text
== MLA, naive vs absorbed, V3 shapes, random weights ==
  cache: c_kv (64, 512) + k_r (64, 64) = 576 numbers per token
  naive  : rebuilt keys + values hold 2,097,152 numbers for 64 tokens
  absorbed: reads only the cache, 36,864 numbers for 64 tokens
  largest score difference 4.9e-15; largest output difference (relative) 1.5e-15
  multiply-adds per cached token per layer: naive 16,818,176, absorbed 139,264
```

The two methods agree to 15 decimal places (float64), so absorption is exact, not an approximation.

The cost line counts multiply-adds: one multiplication and one addition, the unit of work in a matrix product. For one cached token in one layer, the naive order computes 128 keys and 128 values of 128 numbers each, $$128 \times (128 + 128) = 32{,}768$$ numbers. Each number is a dot product with the 512-number latent:

$$
\underbrace{32{,}768 \times 512}_{\text{rebuild keys and values}} + \underbrace{128 \times (192 + 128)}_{\text{score and mix}} = 16{,}818{,}176
$$

The absorbed order works on the cache entry directly. Each of the 128 heads reads the 576 cached numbers for the score and the 512 latent numbers for the weighted sum:

$$
128 \times (576 + 512) = 139{,}264
$$

That is about 120 times less for each cached token. The absorbed order also pays a fixed cost once per step: it moves the query in and the result out through the up-projections, $$2 \times 128 \times 128 \times 512 = 16{,}777{,}216$$ multiply-adds. With the 64 cached tokens of our run the whole step is 42 times cheaper, and the gain approaches 120 as the context grows. V3's inference code uses this order by default (`attn_impl = "absorb"`). Its other mode, `naive`, does not rebuild at every step: it caches the full keys and values, and pays in memory.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_p2_absorb"></div><figcaption>Two orders for one step of MLA. "Rebuild": above each cached note (512 numbers, with its 64-number position key) a tower of keys and values for all 128 heads is built, 32,768 numbers and 16,818,176 multiply-adds for each cached token. "Absorbed": the query is moved into the space of the notes once and reads them as they are, with 139,264 multiply-adds for each cached token. The score is the same.</figcaption></figure>

## Why position needs its own small key

There is one catch, and it explains the "+ 64" in V3's cache.

> [!DEFINITION] RoPE (rotary position embedding)
> The way most modern models tell attention where each token sits. Before the query and key are compared, each pair of their numbers is rotated by an angle that depends on the token's position. The score then depends on how far apart the two tokens are. [Attention, Part 2](attention-2-mqa-gqa-mla.md) shows it turn.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V2 · §2.1.3 · page 8
> [![The decoupled RoPE section: RoPE is incompatible with low-rank KV compression because a position-dependent rotation would sit between W^Q and W^UK, so keys for all prefix tokens would have to be recomputed; the fix uses extra multi-head queries and a shared key to carry RoPE](/img/deepseek/papers/p2-v2-rope.png)](/img/deepseek/papers/p2-v2-rope.png)
>
> **What it says:** "RoPE is incompatible with low-rank KV compression." If keys were rotated, a position-dependent matrix would sit between $$W^Q$$ and $$W^{UK}$$, so "we must recompute the keys for all the prefix tokens during inference". The fix is a "decoupled RoPE strategy" with extra query parts and one shared key that carry position.
>
> **What it means:**
>
> Absorption works because $$W^{UK}$$ is the **same** matrix for every cached token, so it can be moved to the query side once. A rotation that depends on each token's position breaks that: each cached token would need its own rotated matrix, and the regrouping fails.
>
> So V3 splits each key into two parts. The **content** part (128 numbers per head) comes from the latent and has no rotation, so it can be absorbed. The **position** part is a separate 64-number key $$k^R$$, rotated by RoPE, and shared by all 128 heads. That small key must be cached too, because it cannot be rebuilt from $$c$$.

So the key of head $$i$$ for token $$t$$ has two parts, and so does the query. The score is the sum of two dot products:

$$
q_{t,i}^{\top} k_{j,i} = \underbrace{q^{C\,\top}_{t,i}\, k^{C}_{j,i}}_{\text{content: what is it?}} + \underbrace{q^{R\,\top}_{t,i}\, k^{R}_{j}}_{\text{position: where is it?}}
$$

- $$q^{C}_{t,i}$$ and $$k^{C}_{j,i}$$ are the content parts (128 numbers) of the query of token $$t$$ and the key of token $$j$$, for head $$i$$.
- $$q^{R}_{t,i}$$ is the position part of the query (64 numbers), rotated by RoPE. $$k^{R}_{j}$$ is the position key of token $$j$$. It has no head index because all 128 heads share it.

By hand: if the content parts are $$(1, 2)$$ and $$(3, 1)$$, and the position parts are $$(1, 0)$$ and $$(2, 0)$$, the score is $$(1 \cdot 3 + 2 \cdot 1) + (1 \cdot 2 + 0 \cdot 0) = 7$$. The position part has an even number of entries, because RoPE rotates them in pairs. In V3 the first term is computed against the 512-number latent by absorption. The second is computed against the cached 64-number key. In the code above these are the two terms of `scores2`.

## Multi-token prediction: learning to see two tokens ahead

The last new piece of V3 sits outside the main stack. It changes how V3 is trained, and it can make writing faster.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §2.2, Figure 3 · page 10
> [![Figure 3 of the DeepSeek-V3 report: the main model predicts the next token; MTP module 1 takes the main model's representation plus the embedding of the next input token, passes them through RMSNorms, a linear projection and one transformer block, and predicts the token after next; embedding and output head are shared](/img/deepseek/papers/p2-v3-mtp-figure.png)](/img/deepseek/papers/p2-v3-mtp-figure.png)
> [![The MTP modules paragraph: each module has a shared embedding layer, a shared output head, a transformer block and a projection matrix](/img/deepseek/papers/p2-v3-mtp-modules.png)](/img/deepseek/papers/p2-v3-mtp-modules.png)
>
> **What it says:** "We keep the complete causal chain for the prediction of each token at each depth." The $$k$$-th MTP module has "a shared embedding layer", "a shared output head", "a Transformer block" and "a projection matrix" $$M_k$$ of size $$d \times 2d$$.
>
> **What it means:**
>
> Look at one column of the figure. The main model reads $$t_1$$ and predicts $$t_2$$, as usual. The MTP module takes the main model's last hidden state at $$t_1$$ **plus** the embedding of the real $$t_2$$. It mixes them, runs one more transformer block, and predicts $$t_3$$.
>
> "Causal chain" is the key phrase. An earlier design (Gloeckle et al., 2024) predicted $$t_2$$ and $$t_3$$ with independent heads from the same state. DeepSeek's module first learns what $$t_2$$ actually is, then guesses $$t_3$$. It is the difference between guessing two words blind and guessing the second after hearing the first.

The idea in one sentence: give one extra layer the model's state and the true next token. Train it to predict the token after that. In symbols, for depth $$k$$ (V3 uses only $$k = 1$$):

$$
h'^{k}_i = M_k\big[\mathrm{RMSNorm}(h^{k-1}_i);\ \mathrm{RMSNorm}(\mathrm{Emb}(t_{i+k}))\big], \qquad
h^{k}_{1:T-k} = \mathrm{TRM}_k\big(h'^{k}_{1:T-k}\big), \qquad
P^{k}_{i+k+1} = \mathrm{OutHead}\big(h^{k}_i\big)
$$

- $$h^{k-1}_i$$ is the hidden state at position $$i$$ from the level below; for $$k = 1$$ it is the main model's output.
- $$\mathrm{Emb}(t_{i+k})$$ is the embedding of the real token $$k$$ steps ahead; $$[\,\cdot\,;\,\cdot\,]$$ joins two vectors of 7,168 into one of 14,336.
- $$M_k$$ maps 14,336 numbers back to 7,168; $$\mathrm{TRM}_k$$ is one full transformer block (MLA plus an MoE layer in V3). It works on all positions $$1$$ to $$T-k$$ together, so position $$i$$ can attend to the positions before it.
- $$\mathrm{OutHead}$$ is the output head of the main model. $$P^{k}_{i+k+1}$$ is the predicted distribution for the token $$k+1$$ steps ahead.

Our toy run prints which targets each part learns, on a 6-token sentence:

```text
== Which token each depth predicts (T = 6 tokens, D = 1) ==
  position 1 (The): main model predicts t2 = 'cat'  MTP module (also given the embedding of t2) predicts t3 = 'sat'
  position 2 (cat): main model predicts t3 = 'sat'  MTP module (also given the embedding of t3) predicts t4 = 'on'
  position 3 (sat): main model predicts t4 = 'on'   MTP module (also given the embedding of t4) predicts t5 = 'the'
  position 4 ( on): main model predicts t5 = 'the'  MTP module (also given the embedding of t5) predicts t6 = 'mat'
```

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="The sentence: The cat sat on. At the word cat, the main model predicts the next word, sat. The extra layer is given the word sat and predicts the word after it, on."><path class="sk-f0" d="M32 150L130 150Q142 150 142 162L142 194Q142 206 130 206L32 206Q20 206 20 194L20 162Q20 150 32 150Z"/><path class="sk-l0" d="M29.8 148.6 C53.5 150.9, 71.3 150.6, 128.3 148.6 M31.4 149.8 C65.2 150.9, 101.2 150.9, 129.9 149.2 M130 150 C137.1 148.6, 141.7 153.7, 142.5 163.7 M130.7 150.6 C140.4 149.5, 142.5 153.7, 142.7 164.2 M142 163.9 C142.6 173.7, 143.2 181.9, 141.6 196 M141.3 162.1 C141 171.1, 142.3 178.4, 142.4 194.9 M142 194 C140.6 201.7, 137.1 205.9, 128.7 208.2 M143.3 194.6 C140.9 200.7, 135.5 207, 127.7 203.7 M130.2 205.5 C95.2 207.5, 56.9 205.8, 34.2 207.3 M129 207 C106.7 205.6, 82.1 206, 33 205.8 M32 206 C25.6 207.8, 22 201.5, 18.3 192.6 M33.5 204.3 C24.5 208.1, 19 203.1, 22.3 195.2 M19.6 195.7 C22.1 181.6, 21.7 174.7, 20.4 163.3 M19.5 192.9 C19.4 181.4, 19.9 170.6, 20.3 162.6 M20 162 C20.7 155.7, 24.5 148.4, 33.3 148 M20.8 163.6 C21.5 153.3, 24.8 150.8, 33.6 151.7 M32 150 C32 150, 32 150, 32 150 M32 150 C32 150, 32 150, 32 150"/><text class="sk-t" x="81" y="184.8" font-size="20" text-anchor="middle">The</text><path class="sk-f2" d="M178 150L276 150Q288 150 288 162L288 194Q288 206 276 206L178 206Q166 206 166 194L166 162Q166 150 178 150Z"/><path class="sk-l2" d="M178.9 151.9 C197 148.4, 218.9 149.4, 275.6 151.3 M177.8 149 C214.9 148.9, 250.3 150.5, 276.4 148.9 M276 150 C285.8 148.1, 288 152.7, 288.9 160.5 M275.8 150.4 C282.8 151.2, 286.8 154.7, 289.1 163.4 M288.3 160.1 C286.5 170.2, 287.9 177.8, 286 196 M288.3 162.3 C288.1 169.5, 287.4 175.1, 287 193.9 M288 194 C288.7 200, 282.6 208.1, 274.8 205.7 M289.1 192.5 C289.3 202.3, 283.7 206.1, 275.9 208 M274.6 206.4 C238.1 205.5, 199 207.3, 180.2 207.7 M276.6 207 C249.5 206.5, 220.8 206, 178 205.9 M178 206 C172.1 205.9, 168 199.9, 167.5 192.1 M176.3 204.4 C170.9 207.3, 165.9 202.9, 164.6 192.8 M164.6 192.5 C166 185.5, 166.8 174.6, 166.8 163.8 M166.2 193.5 C166 184.6, 165.3 176.2, 165.9 161.2 M166 162 C167.1 151.8, 171.6 149.1, 176.6 149.9 M167.2 162.9 C167.4 152.1, 169.1 148.4, 178 149.5 M178 150 C178 150, 178 150, 178 150 M178 150 C178 150, 178 150, 178 150"/><text class="sk-t sk-b" x="227" y="184.8" font-size="20" text-anchor="middle">cat</text><path class="sk-f0" d="M324 150L422 150Q434 150 434 162L434 194Q434 206 422 206L324 206Q312 206 312 194L312 162Q312 150 324 150Z"/><path class="sk-l0" d="M323.7 150.7 C344.8 148.5, 362.1 150.7, 422.9 149.5 M324.2 150.4 C362.4 149.4, 401.7 150.4, 422.9 150.9 M422 150 C430.1 152, 434.3 156.1, 435.3 161.7 M421 150.1 C430.2 147.9, 436.1 155.7, 435.6 162.7 M434.6 160.7 C434.9 173, 432.5 186.4, 434.8 196 M433 162.5 C434.3 174.3, 433.8 186.8, 433.9 192.9 M434 194 C432.3 202.8, 428.2 205.8, 420.9 207.6 M435 194.8 C432.6 203.9, 431.9 205.2, 424.1 207.3 M423.5 207.3 C400.6 206, 380.3 207, 326.2 203.8 M422 207 C392.4 205.2, 361.7 206, 323.1 206.1 M324 206 C314.3 204, 314 202.6, 312.4 196 M323.4 204.4 C317.4 206.5, 312.8 202.7, 312.1 195.5 M313.9 193.7 C309.9 184.9, 311.9 178.9, 313.2 159.9 M312.9 194.2 C312.5 181.5, 312.8 169.1, 311.5 162.1 M312 162 C313.5 152.4, 314.2 149.8, 324.4 151.8 M313.7 162.2 C313.2 156, 318.5 151.1, 322.4 152.2 M324 150 C324 150, 324 150, 324 150 M324 150 C324 150, 324 150, 324 150"/><text class="sk-t" x="373" y="184.8" font-size="20" text-anchor="middle">sat</text><path class="sk-f0" d="M470 150L568 150Q580 150 580 162L580 194Q580 206 568 206L470 206Q458 206 458 194L458 162Q458 150 470 150Z"/><path class="sk-l0" d="M468.4 149.6 C488.3 153.1, 509.6 152, 565.9 152.1 M470.6 149.6 C490.3 149.9, 511.7 150.3, 567.1 150.6 M568 150 C574.4 151.5, 580.6 155.1, 581.7 162.8 M566.1 149.9 C577.7 149.6, 580.4 151.7, 582 161.9 M580.9 161.2 C578 169.5, 580.7 182.3, 579.1 196 M580 162.6 C579.2 172.6, 581.1 183.5, 580.7 194.2 M580 194 C580.3 201.2, 578.1 208, 567 205 M580.9 192.7 C580.9 200.5, 575 204.2, 567.2 206.7 M567.9 208.1 C543.5 204, 522.4 204.1, 472.2 204.3 M567.3 207 C535.2 206.1, 500.4 206.1, 470.3 206.2 M470 206 C460.8 206.4, 459.9 201, 457.2 195.5 M470.6 204.5 C463.8 205.7, 459.8 202.5, 459.5 193.2 M458.9 194.8 C459.1 188.7, 457.9 178.8, 459.6 160.4 M457.4 194.8 C459.1 184.7, 458.2 174.7, 457 163 M458 162 C460 153, 461.2 150.5, 472.2 149.3 M460.1 161.5 C459.1 154.8, 462.8 148.7, 471.9 149.9 M470 150 C470 150, 470 150, 470 150 M470 150 C470 150, 470 150, 470 150"/><text class="sk-t" x="519" y="184.8" font-size="20" text-anchor="middle">on</text><path class="sk-l1 sk-thick" d="M227.2 144.7 C239.4 137.2, 275 100.2, 299.4 100.2 C323.7 100.3, 361 137.6, 373.4 144.9 M226.2 144.2 C238.8 136.9, 276.6 98.8, 301.1 98.7 C325.6 98.6, 360.8 135.9, 373 143.5"/><path class="sk-l1" d="M373.1 144.6 C369.8 143.3, 367.7 143.1, 360.6 140.3 M372.7 144.1 C369.9 143.5, 366.6 142.3, 360.4 140.8"/><path class="sk-l1" d="M372.7 144.2 C372.4 141.1, 372.1 139.5, 370.6 131.8 M372.8 143.8 C372.1 140.7, 371.1 136.7, 370.1 131.3"/><text class="sk-t sk-c1 sk-b" x="300" y="50" font-size="20" text-anchor="middle">main model: the next word</text><path class="sk-l3 sk-thick" d="M226.8 211.1 C250.4 222, 320.3 276, 367.4 276.7 C414.4 277.4, 485.3 225.3, 509.2 215.1 M225.6 212.6 C249.1 223.3, 319 274.9, 366.5 275.4 C414.1 276, 487.3 225.6, 511 215.7"/><path class="sk-l3" d="M510.3 215.4 C508.7 218.9, 507.9 220, 505.2 228.8 M510.1 216 C508.7 220, 506.7 223.6, 504.9 227.8"/><path class="sk-l3" d="M509.9 216.6 C507.8 216.5, 505.2 215.9, 497.6 217.5 M510.2 215.7 C505.6 216.5, 501.3 217.3, 497 217"/><text class="sk-t sk-c3 sk-b" x="300" y="296" font-size="20" text-anchor="middle">extra layer: the word after it</text><text class="sk-t sk-cq" x="300" y="324" font-size="19.5" text-anchor="middle">it is told that the next word is sat</text><text class="sk-t" x="300" y="362" font-size="20" text-anchor="middle">two targets from every position</text></svg><figcaption>In short: at each position the main model predicts the next token. The extra layer is told that token and predicts the one after it.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 780 284" role="img" aria-label="Multi-token prediction on a short sentence: the main model predicts the next token, the MTP module uses that state and the next token embedding to predict the token after it."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Training: at each position, the main model predicts the next token, the MTP module the one after</text><rect class="box" x="40.0" y="210.0" width="130.0" height="30.0" rx="8"/><text class="t-note" x="105.0" y="230.0" text-anchor="middle">input t1 = The</text><rect class="box-1" x="40.0" y="150.0" width="130.0" height="34.0" rx="8"/><text class="t-note" x="105.0" y="164.0" text-anchor="middle">main model</text><text class="t-tick" x="105.0" y="180.0" text-anchor="middle">h1</text><rect class="box-3" x="40.0" y="90.0" width="130.0" height="34.0" rx="8"/><text class="t-note" x="105.0" y="104.0" text-anchor="middle">MTP module</text><text class="t-tick" x="105.0" y="120.0" text-anchor="middle">+ Emb(t2)</text><line class="edge" x1="105.0" y1="210.0" x2="105.0" y2="186.0" marker-end="url(#ah)"/><line class="edge" x1="105.0" y1="150.0" x2="105.0" y2="126.0" marker-end="url(#ah)"/><text class="t-s1" x="175.0" y="172.0" text-anchor="start">-&gt; cat</text><text class="t-s3" x="105.0" y="70.0" text-anchor="middle">predicts t3 = sat</text><rect class="box" x="220.0" y="210.0" width="130.0" height="30.0" rx="8"/><text class="t-note" x="285.0" y="230.0" text-anchor="middle">input t2 = cat</text><rect class="box-1" x="220.0" y="150.0" width="130.0" height="34.0" rx="8"/><text class="t-note" x="285.0" y="164.0" text-anchor="middle">main model</text><text class="t-tick" x="285.0" y="180.0" text-anchor="middle">h2</text><rect class="box-3" x="220.0" y="90.0" width="130.0" height="34.0" rx="8"/><text class="t-note" x="285.0" y="104.0" text-anchor="middle">MTP module</text><text class="t-tick" x="285.0" y="120.0" text-anchor="middle">+ Emb(t3)</text><line class="edge" x1="285.0" y1="210.0" x2="285.0" y2="186.0" marker-end="url(#ah)"/><line class="edge" x1="285.0" y1="150.0" x2="285.0" y2="126.0" marker-end="url(#ah)"/><text class="t-s1" x="355.0" y="172.0" text-anchor="start">-&gt; sat</text><text class="t-s3" x="285.0" y="70.0" text-anchor="middle">predicts t4 = on</text><rect class="box" x="400.0" y="210.0" width="130.0" height="30.0" rx="8"/><text class="t-note" x="465.0" y="230.0" text-anchor="middle">input t3 = sat</text><rect class="box-1" x="400.0" y="150.0" width="130.0" height="34.0" rx="8"/><text class="t-note" x="465.0" y="164.0" text-anchor="middle">main model</text><text class="t-tick" x="465.0" y="180.0" text-anchor="middle">h3</text><rect class="box-3" x="400.0" y="90.0" width="130.0" height="34.0" rx="8"/><text class="t-note" x="465.0" y="104.0" text-anchor="middle">MTP module</text><text class="t-tick" x="465.0" y="120.0" text-anchor="middle">+ Emb(t4)</text><line class="edge" x1="465.0" y1="210.0" x2="465.0" y2="186.0" marker-end="url(#ah)"/><line class="edge" x1="465.0" y1="150.0" x2="465.0" y2="126.0" marker-end="url(#ah)"/><text class="t-s1" x="535.0" y="172.0" text-anchor="start">-&gt; on</text><text class="t-s3" x="465.0" y="70.0" text-anchor="middle">predicts t5 = the</text><rect class="box" x="580.0" y="210.0" width="130.0" height="30.0" rx="8"/><text class="t-note" x="645.0" y="230.0" text-anchor="middle">input t4 = on</text><rect class="box-1" x="580.0" y="150.0" width="130.0" height="34.0" rx="8"/><text class="t-note" x="645.0" y="164.0" text-anchor="middle">main model</text><text class="t-tick" x="645.0" y="180.0" text-anchor="middle">h4</text><rect class="box-3" x="580.0" y="90.0" width="130.0" height="34.0" rx="8"/><text class="t-note" x="645.0" y="104.0" text-anchor="middle">MTP module</text><text class="t-tick" x="645.0" y="120.0" text-anchor="middle">+ Emb(t5)</text><line class="edge" x1="645.0" y1="210.0" x2="645.0" y2="186.0" marker-end="url(#ah)"/><line class="edge" x1="645.0" y1="150.0" x2="645.0" y2="126.0" marker-end="url(#ah)"/><text class="t-s1" x="715.0" y="172.0" text-anchor="start">-&gt; the</text><text class="t-s3" x="645.0" y="70.0" text-anchor="middle">predicts t6 = mat</text><text class="t-tick" x="20.0" y="270.0" text-anchor="start">Inference: keep the module as a drafter. The main model checks the draft in its next pass; DeepSeek reports 85% to 90% accepted.</text></svg><figcaption>Multi-token prediction on a short sentence. At each position the main model predicts the next token. The MTP module takes the main model's hidden state and the embedding of that next token, and predicts the token after it.</figcaption></figure>

Training adds the loss of this extra prediction to the usual loss:

$$
\mathcal{L}^{k}_{\mathrm{MTP}} = -\frac{1}{T} \sum_{i=2+k}^{T+1} \log P^{k}_i[t_i], \qquad
\mathcal{L} = \mathcal{L}_{\mathrm{main}} + \frac{\lambda}{D} \sum_{k=1}^{D} \mathcal{L}^{k}_{\mathrm{MTP}}
$$

- $$P^{k}_i[t_i]$$ is the probability that module $$k$$ gave to the true token $$t_i$$. $$-\log$$ of it is the cross-entropy: 0 when the probability is 1, and larger when the module was less sure.
- $$T$$ is the number of positions that have a next token. A text of 6 tokens, as in the run above, has $$T = 5$$ in this formula (the run's own header counts the 6 tokens). The sum runs over the positions that have a target.
- $$\mathcal{L}_{\mathrm{main}}$$ is the same loss for the main model's next-token prediction.
- $$D = 1$$ is the number of MTP modules, and $$\lambda$$ is their weight in the total loss.

By hand: a module that gives the true token a probability of 0.25 has a loss of $$-\log 0.25 = 1.386$$ at that position (natural logarithm). At 0.5 the loss is 0.693.

The weight $$\lambda$$ was 0.3 for the first 10T training tokens and 0.1 for the last 4.8T (page 23). Take an illustrative main loss of 2.0 and MTP loss of 2.6; we chose these, they are not from the paper. The total is $$2.0 + 0.3 \times 2.6 = 2.78$$ early in training and $$2.0 + 0.1 \times 2.6 = 2.26$$ late. The extra signal is strong early and fades as training ends.

Why bother? The paper says MTP "densifies the training signals" and "may enable the model to pre-plan its representations". Its ablation (Table 4, page 26) adds one MTP module to a 228.7B-parameter MoE model trained on 540B tokens. Most scores go up, for example HumanEval from 44.5 to 53.7 and GSM8K from 72.3 to 74.0. A few go down slightly, such as MMLU from 67.5 to 66.6.

### At inference: drop it, or use it as a drafter

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §2.2 and §5.4.3 · pages 11 and 35
> [![The MTP in inference paragraph: the MTP modules can be discarded, or repurposed for speculative decoding](/img/deepseek/papers/p2-v3-mtp-inference.png)](/img/deepseek/papers/p2-v3-mtp-inference.png)
> [![The MTP evaluation paragraph: the acceptance rate of the second token prediction ranges between 85% and 90% across generation topics, giving 1.8 times tokens per second](/img/deepseek/papers/p2-v3-mtp-accept.png)](/img/deepseek/papers/p2-v3-mtp-accept.png)
>
> **What it says:** "we can directly discard the MTP modules and the main model can function independently", or "repurpose these MTP modules for speculative decoding". The "acceptance rate of the second token prediction ranges between 85% and 90%", "delivering 1.8 times TPS (Tokens Per Second)."
>
> **What it means:**
>
> The module was built to improve training. Throwing it away costs nothing: the main model is complete without it. But it already predicts the token after next, which is exactly what a **draft** model in speculative decoding does ([LLM Inference, Part 4](llm-inference-4-speculative-decoding.md)).
>
> So at each step, the main model writes token $$n$$ and the MTP module guesses token $$n+1$$. In the next pass, the main model checks that guess while it computes the following token. If the guess is accepted, two tokens come out of one pass. If it is rejected, the main model's own token is used and only the guess is lost. The report does not give its exact acceptance rule.

With one draft token accepted with probability $$p$$, each step yields 1 token for sure and a second one with probability $$p$$:

$$
\text{tokens per step} = 1 + p
$$

With $$p = 0.5$$, two steps give 3 tokens on average. With the paper's 85% to 90%:

```text
== Tokens per decoding step with one draft token ==
  acceptance 85%: 1 + 0.85 = 1.85 tokens per step (upper bound on the speed-up)
  acceptance 90%: 1 + 0.90 = 1.90 tokens per step (upper bound on the speed-up)
  reported by DeepSeek: 1.8x tokens per second; the gap is the cost of running the MTP layer and verifying
```

The reported 1.8× sits just under our 1.85 to 1.90 ceiling, which is what you would expect once the extra layer's cost is paid. In the V4 releases from July 2026, DeepSeek replaced this drafter with a new one called DSpark; [the page on V4 and V4.1](deepseek-6-v4-and-v4-1.md) covers it.

## The 671B and 37B, counted from config.json

Now we can count everything. The idea in one sentence: add up every weight matrix for the total, then leave out the experts a token did not pick.

`part2_params.py` reads the real V3 `config.json` and counts each weight matrix with a formula (Method 1). Then it builds `DeepseekV3ForCausalLM` from the same config on PyTorch's "meta" device, which creates every tensor's shape but no memory. It counts what transformers made (Method 2).

A SwiGLU FFN of hidden size $$d$$ and middle width $$w$$ has three matrices, so it holds $$3 \times d \times w$$ parameters. One expert of V3 ($$d = 7{,}168$$, $$w = 2{,}048$$) holds 44,040,192. Attention needs one more formula. It follows the parts of MLA, one by one:

$$
\begin{aligned}
\text{MLA, one layer} ={}& \underbrace{d\,r_q + r_q}_{\text{query down, norm}} + \underbrace{r_q\,n_h\,(d_h + d^R_h)}_{\text{query up}} + \underbrace{d\,(d_c + d^R_h) + d_c}_{\text{KV down, norm}} \\
&+ \underbrace{d_c\,n_h\,(d_h + d_v)}_{\text{KV up}} + \underbrace{n_h\,d_v\,d}_{\text{output}}
\end{aligned}
$$

- $$d = 7{,}168$$ is the hidden size and $$n_h = 128$$ the number of heads.
- $$r_q = 1{,}536$$ is the size of the query latent and $$d_c = 512$$ the size of the KV latent.
- $$d_h = 128$$ is the content part of a key or query for one head, $$d^R_h = 64$$ the position part, and $$d_v = 128$$ the value for one head.
- Each "norm" term is the weight of one RMSNorm: one number per entry of the vector it scales.

With V3's numbers the five groups are 11,011,584 and 37,748,736, then 4,129,280, 16,777,216 and 117,440,512. Their sum is **187,107,328** parameters for the attention of one layer. In the script it is one line:

```python
    q = d * nh * (nope + rope) if qr is None else d * qr + qr + qr * nh * (nope + rope)
    attn = q + d * (kvr + rope) + kvr + kvr * nh * (nope + vd) + nh * vd * d
```

```text
== Per-piece sizes ==
  MLA attention, one layer         187,107,328
  dense SwiGLU FFN, one layer      396,361,728
  one expert (SwiGLU)               44,040,192
  router, one MoE layer              1,835,264
  dense layers: 3, MoE layers: 58

== Method 1: our formula, total parameters ==
  embedding                         0.927B    0.14%
  output head                       0.927B    0.14%
  attention (MLA), all layers      11.414B    1.70%
  dense FFN, first layers           1.189B    0.18%
  routed experts                  653.909B   97.45%
  shared experts                    2.554B    0.38%
  routers (incl. bias)              0.106B    0.02%
  RMSNorm weights                   0.001B    0.00%
  TOTAL main model                671.026B   (671,026,419,200)

== Method 2: transformers DeepseekV3ForCausalLM on the meta device ==
  parameters + balancing bias    671.026B   (671,026,419,200)
  equal to Method 1: True
```

The two counts agree to the last parameter: 671,026,419,200. The paper's "671B" is this count, rounded to the billion. And 97.45% of the model is routed experts. Attention, the part most explanations of transformers spend their time on, is 1.7%.

Now count what one token touches. It touches everything except the routed experts it did not pick:

$$
\text{active} = \text{total} - L_{\mathrm{MoE}} \times (N_r - K_r) \times P_{\mathrm{expert}}
$$

- $$L_{\mathrm{MoE}}$$ is the number of MoE layers, and $$N_r - K_r$$ is the number of routed experts that rest in each of them.
- $$P_{\mathrm{expert}}$$ is the number of parameters of one expert.

A toy model first: 2 MoE layers, each with 4 experts of 10 parameters, 1 picked per token, and 20 parameters elsewhere. The total is $$2 \times 40 + 20 = 100$$. A token leaves out $$2 \times 3 \times 10 = 60$$, so 40 are active. For V3:

$$
671{,}026{,}419{,}200 - 58 \times 248 \times 44{,}040{,}192 = 37{,}552{,}297{,}472
$$

```text
== Active parameters for one token ==
  embedding                         0.927B
  output head                       0.927B
  attention (MLA), all layers      11.414B
  dense FFN, first layers           1.189B
  routed experts                   20.435B
  shared experts                    2.554B
  routers (incl. bias)              0.106B
  RMSNorm weights                   0.001B
  TOTAL active                     37.552B
  without the input embedding (a table lookup, not a matrix multiply):   36.626B
  share of all parameters used per token: 5.6%
```

<figure class="fig sketch"><svg viewBox="0 0 600 300" role="img" aria-label="A number line from 0 to 671 billion parameters, the whole main model. A short piece at the start, 37.55 billion, is what one token uses. That is 5.6 percent."><text class="sk-t sk-b" x="14" y="30" font-size="22" text-anchor="start">all 671B parameters, as one line</text><path class="sk-l0 sk-thick" d="M13.1 109.4 C129.2 111.8, 242.9 111.7, 585.3 109.4 M13.8 109.9 C213.5 112.8, 414.1 112.8, 586 109.7"/><path class="sk-l0" d="M14.9 97.9 C13.5 100.8, 15.8 107.4, 13.6 125.3 M13.8 95 C14.3 105.8, 13.4 117.8, 14.4 122.9"/><path class="sk-l0" d="M585.7 96.7 C587.4 99.9, 585.1 107.7, 586.9 123.5 M586.2 96.4 C585.9 106.2, 586.8 118.2, 586.9 124.9"/><text class="sk-t" x="14" y="152" font-size="20" text-anchor="start">0</text><text class="sk-t" x="586" y="152" font-size="20" text-anchor="end">671B</text><path class="sk-f3" d="M17 96L43 96Q46 96 46 99L46 121Q46 124 43 124L17 124Q14 124 14 121L14 99Q14 96 17 96Z"/><path class="sk-l3 sk-hatch" d="M16.7 99.3 C16.7 99.3, 16.7 99.3, 16.7 99.3 M16.7 99.3 C16.7 99.3, 16.7 99.3, 16.7 99.3 M18.4 112.4 C19.7 109.5, 23.5 103.4, 28 97.9 M17.2 112.8 C19.7 108.4, 23.6 106.9, 28.4 100.1 M21.9 122.7 C26.8 117, 31.5 111.6, 41.5 97.9 M19.2 123.1 C27.1 113.9, 36.8 104.7, 41.4 99.7 M30.7 121.9 C38.8 117.3, 41.3 109.2, 47.2 105.9 M30.8 122.2 C36.9 117.5, 42.9 111.5, 48.4 103.9"/><path class="sk-l3" d="M18.6 94.5 C22.7 96.8, 29.4 97, 42.2 96.3 M18 97 C24 96.8, 30.3 96.5, 42.6 96.3 M43 96 C46.1 97, 46.8 97.1, 48 101 M44.7 95.7 C43 97.3, 44.6 95.7, 48.5 98.1 M47.2 98.8 C46.4 105.1, 45.5 110.6, 47.9 122.9 M47 99.8 C46.2 105.2, 46 111.7, 45.3 120.2 M46 121 C43.9 125, 46.7 123.8, 42.2 124.9 M46.7 122 C44.3 123.1, 46.1 126.4, 44.4 124 M41.4 122.6 C34.1 126, 30.8 125.2, 19.2 122.8 M43.9 125 C32.2 124.9, 22.9 124, 16.3 124.3 M17 124 C14.4 122.5, 15.9 124.7, 12 121.9 M18.7 122.6 C17.2 122.9, 11.7 123.3, 11.8 122.8 M13.9 123 C13 112.5, 13 104.9, 16 97.9 M14.2 120.2 C13.4 117.1, 13.5 111.6, 14.8 98.7 M14 99 C12 96.5, 15.2 97.2, 16.5 97.2 M12.1 97.8 C14.9 96.6, 14.1 97.3, 17.3 93.7 M17 96 C17 96, 17 96, 17 96 M17 96 C17 96, 17 96, 17 96"/><path class="sk-l3" d="M110.3 197.7 C93.6 182.6, 79.6 171.2, 34.5 130.6 M109.1 196.2 C90.6 180.6, 70.9 163.3, 34 132"/><path class="sk-l3" d="M33.7 132.2 C36.5 132, 39.4 133.3, 47.5 134.5 M33.8 131.8 C37.4 132.8, 40.8 132.9, 47 134"/><path class="sk-l3" d="M33.2 131.8 C35.4 133.8, 34.9 137.6, 37.8 144.1 M34 132.3 C34.9 135.9, 36.6 139.5, 38.5 144.1"/><text class="sk-t sk-c3 sk-b" x="120" y="204" font-size="21" text-anchor="start">one token uses 37.55B</text><text class="sk-t" x="120" y="232" font-size="20" text-anchor="start">5.6% of the line</text><text class="sk-t" x="300" y="280" font-size="20" text-anchor="middle">the rest waits for other tokens</text></svg><figcaption>In short: of a line 671B long, one token uses the first 37.55B, which is 5.6%.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 780 304" role="img" aria-label="Where DeepSeek-V3 keeps its parameters: 97.4 percent in routed experts; for one token, routed experts are 54 percent and attention 30 percent."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="34.0" text-anchor="start">All 671.0B parameters</text><g class="mark"><title>routed experts: 653.91B (97.4%)</title><rect class="s1" x="20.0" y="44" width="721.1" height="34"/></g><g class="mark"><title>attention (MLA): 11.41B (1.7%)</title><rect class="s2" x="741.1" y="44" width="12.6" height="34"/></g><g class="mark"><title>shared experts: 2.55B (0.4%)</title><rect class="s3" x="753.7" y="44" width="2.8" height="34"/></g><g class="mark"><title>dense FFN: 1.19B (0.2%)</title><rect class="s4" x="756.5" y="44" width="1.3" height="34"/></g><g class="mark"><title>embedding, head, routers, norms: 1.96B (0.3%)</title><rect class="box" x="757.8" y="44" width="2.2" height="34"/></g><text class="t-tick" x="20.0" y="98.0" text-anchor="start">routed experts 653.9B (97.4%)  ·  attention (MLA) 11.4B (1.7%)  ·  shared experts 2.6B (0.4%)</text><text class="t-tick" x="20.0" y="116.0" text-anchor="start">dense FFN 1.2B (0.2%)  ·  embedding, head, routers, norms 2.0B (0.3%)</text><text class="t-title" x="20.0" y="154.0" text-anchor="start">Used for one token: 37.6B</text><g class="mark"><title>routed experts: 20.43B (54.4%)</title><rect class="s1" x="20.0" y="164" width="402.7" height="34"/></g><g class="mark"><title>attention (MLA): 11.41B (30.4%)</title><rect class="s2" x="422.7" y="164" width="224.9" height="34"/></g><g class="mark"><title>shared experts: 2.55B (6.8%)</title><rect class="s3" x="647.6" y="164" width="50.3" height="34"/></g><g class="mark"><title>dense FFN: 1.19B (3.2%)</title><rect class="s4" x="697.9" y="164" width="23.4" height="34"/></g><g class="mark"><title>embedding, head, routers, norms: 1.96B (5.2%)</title><rect class="box" x="721.4" y="164" width="38.6" height="34"/></g><text class="t-tick" x="20.0" y="218.0" text-anchor="start">routed experts 20.4B (54.4%)  ·  attention (MLA) 11.4B (30.4%)  ·  shared experts 2.6B (6.8%)</text><text class="t-tick" x="20.0" y="236.0" text-anchor="start">dense FFN 1.2B (3.2%)  ·  embedding, head, routers, norms 2.0B (5.2%)</text><text class="t-tick" x="20.0" y="290.0" text-anchor="start">Colours: blue routed experts, orange attention, green shared experts, yellow dense FFN, grey the rest.</text></svg><figcaption>Where DeepSeek-V3's parameters are, from our count of config.json. Top: all 671.0 billion; routed experts are 97.4 percent. Bottom: the 37.6 billion one token uses; routed experts are 54 percent, attention 30 percent.</figcaption></figure>

Per token, the picture flips. Routed experts drop to 20.4B (8 of 256 in 58 layers), and attention becomes the second-largest share at 30%. So the paper's "37B" checks out: 37.55B if you count the input embedding, 36.63B if you do not. The input embedding is a table lookup: a token reads one row of it, not the whole matrix.

DeepSeek's own [weight notes](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/README_WEIGHTS.md) agree with the second count. The copy on GitHub says 36.6B, "including 0.9B for the output Head", so it leaves out the input embedding. The copy on Hugging Face still says 36.7B and claims to include the embedding too. With both counted we get 37.55B, so we trust the GitHub text. We read both copies on 1 January 2027.

> [!TIP] In production
> Parameter count drives memory, active count drives speed. All 671B must be loaded somewhere. V3 was released mostly in FP8, one byte per parameter, so the main model is about 671 GB of weights. The files on Hugging Face, with the MTP layer, a few BF16 tensors and the FP8 scales, take 688.6 GB. But each token reads only about 37B of them. That is why V3 needs many GPUs, yet writes fast once loaded. [The page on running DeepSeek](deepseek-7-running-deepseek.md) does the full memory arithmetic.

## Why Hugging Face says 685B

The model page shows 685B, not 671B. The difference is the MTP module.

```text
== The MTP module (one extra layer, num_nextn_predict_layers = 1) ==
  enorm + hnorm + eh_proj (7168 x 14336) + one full MoE layer + final norm =   11.610B
  plus its stored copies of the embedding and output head            =    1.853B
  checkpoint on Hugging Face:  671.026B +   11.610B +    1.853B =  684.490B
```

The MTP module is a full MoE layer (11.5B of its 11.61B) plus the $$M_k$$ projection and norms. In the checkpoint it also stores its own copies of the embedding and output head. The sum is $$671.026 + 11.610 + 1.853 = 684.49$$B. Hugging Face's own metadata for the repository gives the same total, 684,489,845,504 parameters. DeepSeek's README states it as "685B, which includes 671B of the Main Model weights and 14B of the Multi-Token Prediction (MTP) Module weights." The 685B on the model page is the same model plus its drafter.

Finally, a second real config as a check of our counting. The cached DeepSeek-V2-Lite config gives:

```text
== Check on a second real config: DeepSeek-V2-Lite-Chat (published 15.7B total, 2.4B active) ==
  Method 1 total   15.706B, Method 2 total   15.706B, equal: True
  Method 1 active    2.661B, without the input embedding    2.451B
```

The total matches the paper's 15.7B. The active count comes close to its 2.4B only when the input embedding is left out (2.45B). So the paper's convention probably leaves the embedding out, but we cannot confirm it.

## What this design costs

None of these ideas is free. Many experts mean a large memory footprint: the paper's own limits section says "the recommended deployment unit for DeepSeek-V3 is relatively large, which might pose a burden for small-sized teams" (page 35). Expert parallelism needs fast networks and careful kernels. Node-limited routing gives up some choice of experts for less traffic. MLA saves memory but needs absorption tricks and special kernels to be fast.

The payoff is a model that does the work of a roughly 37B model per token, while it stores 671B parameters. Its cache is small enough for 128K-token conversations. The same skeleton, with small changes, carries every DeepSeek model through V3.2.

V4 then changed several of these pieces. Its paper (2606.19348, page 7) replaces the sigmoid with $$\sqrt{\mathrm{Softplus}(\cdot)}$$ for the affinities and removes the limit on nodes. It keeps the bias rule and the MTP module. Its attention is no longer MLA. [The page on V4 and V4.1](deepseek-6-v4-and-v4-1.md) follows those changes, and [the page on the late-2026 releases](deepseek-late-2026-releases.md) covers what came after.

> [!TAKEAWAYS]
> - **MLA** caches a 512-number latent plus a 64-number position key per layer: **70,272 bytes per token** in BF16. That is 71 times less than MHA with V3's head shapes, and 8.6 GiB for a 128K-token conversation.
> - **Absorption** is exact: scoring against the latent gives the same result as rebuilding keys (our check: 4.9e-15). It needs about 120 times fewer multiply-adds per cached token than rebuilding.
> - A rotation by position would block absorption, so position has its own key of 64 numbers, shared by all 128 heads.
> - **MTP** trains one extra layer to predict the token after next, from the main model's state and the embedding of the true next token.
> - At inference it drafts tokens with **85% to 90%** acceptance for **1.8 times** tokens per second.
> - Counted from its config.json, the main model has exactly **671,026,419,200** parameters, and 97.45% of them are routed experts.
> - One token uses **37.55B** (36.63B without the input embedding), 5.6% of the total.
> - The checkpoint is **685B** because it also holds the MTP layer (11.61B) and its copies of the embedding and output head (1.85B).

Next, [the page on training V3](deepseek-3-training-v3.md) follows this architecture through training. It covers the 14.8 trillion tokens, FP8 arithmetic and the DualPipe schedule that hides the traffic between experts. It also covers the cluster, and what the famous training cost does and does not include.

## References

- DeepSeek-AI (2024), *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*. [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- DeepSeek-AI (2024), *DeepSeek-V3 Technical Report*. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- DeepSeek-AI (2025), *Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures*. [arXiv:2505.09343](https://arxiv.org/abs/2505.09343)
- DeepSeek-V3 model card, config.json and weight notes: [huggingface.co/deepseek-ai/DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3), [README_WEIGHTS.md](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/README_WEIGHTS.md)
- DeepSeek-V3 reference inference code: [inference/model.py](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)
- FlashMLA (KV cache layouts, README at commit ba89a34): [github.com/deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md)
- DeepSeek-AI (2026), *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*. [arXiv:2606.19348](https://arxiv.org/abs/2606.19348)
- Our scripts: `code/deepseek/part2_kv.py`, `part2_mtp.py`, `part2_params.py`
