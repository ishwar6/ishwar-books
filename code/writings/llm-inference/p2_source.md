---
title: "The KV Cache: An LLM's Short-Term Memory, and Its Bill"
description: "Why an LLM keeps notes on every token, how big they get (16 GiB for one 128K-token Llama 3.1 8B chat), and why the old way of storing them wasted most of the memory."
date: 2026-09-28
tags: [inference, kv-cache, llm]
series: "LLM Inference from the Ground Up"
series_part: 2
motif: kv
accent: "#5fd4b0"
---

<figure class="wide-scroll"><a class="pp-zoom" href="/img/writings/llm-inference/p2-kv-cache-flow.png" title="Click to enlarge"><img src="/img/writings/llm-inference/p2-kv-cache-flow.png" width="2568" height="1674" alt="The KV cache: reuse has a cost. Top row: the keys and values of earlier tokens are kept in the KV cache, a new query reads these notes, and the next token comes out. That token is processed, its key and value are added to the cache, and the loop repeats. Middle row: the cache saves work, because old keys and values stay fixed; it has a memory bill, because it grows with the tokens and fewer chats fit beside the weights; and it has a read bill, because each step reads the notes. Bottom row: old booking in worst-case slabs leaves empty room, while better use allocates as needed, uses free pieces and makes the notes smaller. Signed Ishwar Jangid." /></a><figcaption>Top: one step of writing, again and again. Middle: what the notes save, and the two bills they bring. Bottom: how older systems wasted the room, and what helps.</figcaption></figure>

A chatbot writes one token at a time, and each new token depends on everything before it. I timed one such step on a small model, 8,192 tokens into a text. If the model rereads the text, the step takes 486 milliseconds. **If it keeps notes, the step takes 12.2 milliseconds.**

Those notes are called the **KV cache**. They make chatbots usable, and they are expensive. One conversation at the full length of Llama 3.1 8B needs **16 GiB** of notes, about as much memory as the model itself. And when the authors of vLLM measured three versions of an older serving system, only 20% to 38% of the memory for notes held any.

{{SK:s2_map|The path of this page. The first five stops are the main idea, in order. The last two are for readers who want to shrink the notes or to size a real GPU.}}

> [!TIP] The whole idea in one minute
> A model looks back at every earlier token each time it writes a new one. What it needs from an earlier token never changes, so it is computed once and kept. The notes grow by one entry for every token of every conversation. On a typical server they must fit in GPU memory beside the weights, so they set how many people one GPU can serve. Nobody knows how long an answer will be, so older systems booked room for the longest one, and most of that room stayed empty.

This page builds on one rule from [Part 1](llm-inference-1-prefill-and-decode.md): to write answers cheaply, a GPU must write for many conversations in the same step. The timings come from Qwen2.5-0.5B on the GPU of an Apple M5 Pro. The sizes are for Llama 3.1 8B on an NVIDIA H100, unless the text says otherwise.

## Why a model keeps notes

Take the text "The cat sat" and a new token, "it". To write the next word well, the model must find out what "it" refers to. That answer sits somewhere earlier in the text. The part of each layer that looks back is called **attention**.

### Looking back is a lookup

Each earlier word has left two things behind. Its **key** says what kind of word it is, like the label on a library card. Its **value** is the information it can give, like the text inside the card. The new word brings a **query**, the question it asks of the others. All three are lists of numbers.

The model compares the query with every key. A good match means that it takes more of that word's value.

{{FIG:lookup|The query of "it" is compared with three keys. The scores become weights that add up to 1. The answer is a mix of the three values, mostly the value of "cat". PyTorch's own attention function gives the same [0.44, 3.29].}}

Here "cat" matches best and gives 73% of the answer. Now think of the next step. The next word brings a new question, but the three earlier words still have the same keys and the same values. **Those are the two things worth keeping.** The old query is not one of them. It has done its job, and every later word asks its own.

### The same lookup in equations

At every layer, a token is a vector $$x$$ of a few hundred or a few thousand numbers. Three weight matrices, fixed after training, turn it into the query, the key and the value:

$$
q = W_q\,x \qquad k = W_k\,x \qquad v = W_v\,x
$$

This is the short form. Llama and Qwen also turn $$q$$ and $$k$$ by an angle that depends on the token's place $$i$$ in the text. Qwen adds a learned offset too:

$$
q_i = R_i\,(W_q\,x_i + b_q) \qquad k_i = R_i\,(W_k\,x_i + b_k) \qquad v_i = W_v\,x_i + b_v
$$

$$R_i$$ is the turn for place $$i$$. $$b_q$$, $$b_k$$ and $$b_v$$ are the offsets, and in Llama they are zero. In both forms, an old token keeps its key and its value, because its vector and its place stay the same.

The picture uses vectors of only 2 numbers. Real models often use 64 or 128. It has three steps:

1. **Compare.** Multiply the query and each key, number by number, and add. This is a dot product. For "cat" it is 1 × 3 + 0 × 0 = 3. For "The" it is 0, and for "sat" it is 1.
2. **Turn the scores into weights.** Divide each score by √2, the square root of the vector length. This keeps the scores of long vectors from growing too large. Then apply **softmax**: raise $$e$$ to each score, and divide by the total. The results are $$e^{0} = 1$$, $$e^{3/\sqrt{2}} \approx 8.34$$ and $$e^{1/\sqrt{2}} \approx 2.03$$, and their total is 11.37. So the weight of "cat" is 8.34 ÷ 11.37 = 0.734.
3. **Mix.** Multiply each value by its weight and add: 0.088 × [1, 0] + 0.734 × [0, 4] + 0.178 × [2, 2] = [0.44, 3.29].

One line holds all three:

$$
\text{attention}(q, K, V) = \text{softmax}\left(\frac{q\,K^\top}{\sqrt{d}}\right) V
$$

Here $$q$$ is one row of numbers. $$K$$ has one row for the key of each earlier token, and $$V$$ has one row for each value. The small $$\top$$ turns $$K$$ on its side, so that $$q$$ meets every key. So $$q\,K^\top$$ is step 1. $$d$$ is the length of one key, so $$\sqrt{d}$$ and the softmax are step 2. The product with $$V$$ is step 3.

(The new token also adds its own key and value, and looks at itself. The example leaves that out.) [The attention series](/writings/attention-1-self-attention/) builds this step from zero.

<details>
<summary>The same three vectors in the vLLM paper</summary>

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §2.1 · page 3
> [![The paragraph on self-attention with Equation 2, with self-attention layers and query, key, and value vectors highlighted](/img/papers/vllm/p2-qkv.png)](/img/papers/vllm/p2-qkv.png)
>
> **What it says:** the most important part of a transformer language model is its "self-attention layers". For each position $$i$$, a layer applies linear transformations to the hidden state $$x_i$$ to get the "query, key, and value vectors": $$q_i = W_q x_i$$, $$k_i = W_k x_i$$ and $$v_i = W_v x_i$$.
>
> **What it means:**
>
> These are the three products above. The hidden state $$x_i$$ is the vector of token $$i$$ at this layer. $$W_q$$, $$W_k$$ and $$W_v$$ are the three weight matrices, and a "linear transformation" is a matrix multiplication.

</details>

### Old notes never change

A model like Llama writes from left to right, and each token may look only at itself and at the tokens before it. So a new token at the end changes nothing about the tokens already there. The key of "cat" at layer 5 depends only on "The cat" and on the fixed weights. It was the same on step 3, and it will be the same on step 300.

Now picture a model without notes. For every new word it runs the whole text through every layer again, only to get the same keys and values as last time. It is like a writer who rereads the book from page one before each new sentence.

The fix is to compute the key and the value of each token once, at every layer, and keep them. On the next step, the model computes only the newest token and reads the rest back. That store is the **KV cache**, and each conversation has its own.

It is a short memory. An app can keep your chat as text long after the GPU has thrown its cache away. When you write again, the server must process that text again, unless it still holds the notes of its beginning.

How much work does the cache save? Take a prompt of 8 tokens and an answer of 10. Call the work for one token, through all the layers, a **column**. The first step processes the 8 prompt tokens together, and that already gives the first new token.

For the second new token, a model without notes processes all 9 tokens. With notes, it processes only the new one. This goes on until the tenth new token is written. That one is never processed, because nothing comes after it.

{{FIG:count|One row for each step, one box for each column. Without notes, the rows add up to 8 + 9 + ... + 17 = 125 columns. With notes, it is 8 columns for the prompt and 9 more, together 17.}}

The same count works for a prompt of $$P$$ tokens and an answer of $$N$$ tokens:

$$
\text{without} = N P + \frac{N (N - 1)}{2} \qquad\qquad \text{with} = P + N - 1
$$

$$N P$$ is the prompt, computed again in each of the $$N$$ steps. The fraction is the sum 0 + 1 + 2 + ... + (N − 1), the new tokens that are computed again. In the picture that is 80 + 45 = **125**, against 8 + 9 = **17**. The square is what hurts. A 500-token prompt with a 500-token answer needs 250,000 + 124,750 = 374,750 columns without notes, and 999 with them.

So at the end of an answer, the text has one token more than the cache:

$$
T_{\text{written}} = P + N \qquad\qquad T_{\text{cached}} = P + N - 1
$$

In the picture, 18 tokens exist and 17 are in the cache. From here on, $$T$$ is the number of tokens in the cache. When this page books room for a whole conversation, it rounds up and counts the last token too.

The columns do not all cost the same. Inside a column, the token is compared with itself and with every earlier token, so later columns do more. For one lookup in one layer, a text of $$m$$ tokens needs

$$
1 + 2 + \cdots + m = \frac{m(m+1)}{2} \ \text{ comparisons}
$$

With notes, each comparison is made once. The 17 processed tokens need 17 × 18 ÷ 2 = **153**. Without notes, the sum starts again in every step, for texts of 8, 9, ... up to 17 tokens:

$$
\begin{aligned}
&36 + 45 + 55 + 66 + 78 \\
&\quad + 91 + 105 + 120 + 136 + 153 = 885
\end{aligned}
$$

The 36 is the prompt alone. The 45 is the text of 9 tokens, all compared again.

> [!PAPER] Kwon et al. (2023) · §2.2 · page 3
> [![The paragraph about the KV cache, with one by one, cached for generating future tokens, KV cache of one token depends on all its previous tokens, and will be different highlighted](/img/papers/vllm/p2-kvcache.png)](/img/papers/vllm/p2-kvcache.png)
>
> **What it says:** the model generates new tokens "one by one", and each new token depends on the key and value vectors of all previous tokens. So these vectors are "cached for generating future tokens", which is the KV cache. The paper adds that the "KV cache of one token depends on all its previous tokens", so the same word at two positions "will be different".
>
> **What it means:**
>
> The first half is the idea above: compute once, keep, reuse. The second half is a warning. At layer 1 the vector of "the" is about the word alone. At deeper layers, the vector of each token has already mixed in the tokens before it, through earlier attention steps.
>
> Compare " cat" in "I saw a cat" and "I fed a cat". It is the same token in the same place, but the words before it differ. So its keys and values differ at the deeper layers, and you cannot keep one shared entry per word. Each sequence needs its own cache, built in its own order. (Two sequences can share only the part where they begin with the same tokens.)

### What the notes save, measured

I measured the time to produce one more token, for texts of 128 to 8,192 tokens. Each number is the fastest of 25 runs.

{{FIG:timing|Time to produce the next token on Qwen2.5-0.5B (Apple M5 Pro GPU). Without a cache the cost climbs with the length of the text. With a cache it stays almost flat.}}

At 128 tokens the difference is small, 1.4 times. At 2,048 tokens it is 9.4 times, and at 8,192 tokens it is **40 times**. With a cache, a step costs about the same at any of these lengths on this small model. Every serious inference engine uses one.

{{SK:s2_notes|In short: without notes, the model reads the whole text again for every new word. With notes, it reads only the newest word and looks up the rest. Measured at 8,192 tokens on our small model.}}

The cache swaps computing for **memory**, and that memory adds up fast.

## What exactly is stored

A model looks back many times for each token, not once. Llama 3.1 8B has 32 layers, and each layer does several lookups side by side, called **heads**. Each head can look for a different kind of match. The heads that make keys and values are the **KV heads**, and this model has 8 of them in every layer.

So one token leaves one key and one value for every KV head, in every layer.

{{FIG:stored|What the cache keeps for one token of Llama 3.1 8B. In each of the 32 layers, each of the 8 KV heads stores a key and a value of 128 numbers, at 2 bytes per number.}}

That gives a formula for any model that stores plain keys and values:

$$
b = 2 \times \text{layers} \times \text{KV heads} \times \text{head dim} \times \text{bytes per number}
$$

$$b$$ is the number of bytes that one token leaves behind. The 2 counts the key and the value. Layers and KV heads count how many pairs there are. Head dim is the length of each vector. Bytes per number is 2 for the 16-bit formats that models usually run in, such as bfloat16 (BF16).

Try it on a tiny model first: 2 layers, 1 KV head, vectors of 4 numbers, 2 bytes each. One token leaves 2 × 2 × 1 × 4 × 2 = 32 bytes. For Llama 3.1 8B it is $$2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$$ bytes. That is **128 KiB for every token** of every conversation the GPU serves.

{{SCENE:cache|The KV cache of Llama 3.1 8B as a block: 32 layers, the key and value heads of each layer, and one more slice for every token. At the end one slice is magnified and shows its separate keys and values. The real model has 8 heads. The choices 32 and 1 are what-ifs.}}

<details>
<summary>Check the formula on a running model, and find the four numbers in a config file</summary>

I ran 100 and then 200 tokens through Qwen2.5-0.5B and opened its cache. Layer 0 holds a key tensor of shape (1, 2, 100, 64): 1 sequence, 2 KV heads, 100 tokens and 64 numbers per key.

```text
== 2. The KV cache of a real model: Qwen2.5-0.5B, bfloat16
  config: layers 24, query heads 14, KV heads 2, head_dim 64, device mps
  100 tokens: 24 layers, key tensor of layer 0 (1, 2, 100, 64) torch.bfloat16, cache 1,228,800 bytes
  200 tokens: 24 layers, key tensor of layer 0 (1, 2, 200, 64) torch.bfloat16, cache 2,457,600 bytes
  measured: 12,288 bytes per token; formula 2 x 24 x 2 x 64 x 2 = 12,288 bytes
```

The formula and the measurement agree to the byte. The cache for 200 tokens is exactly twice the cache for 100 tokens.

The shape comes from a model's `config.json` file. Some configs leave out the head dimension. Then divide the hidden size by the number of query heads: for Qwen2.5-0.5B, 896 ÷ 14 = 64. The bytes per number follow the data type in the file, unless the engine is told to use another one for the cache.

{{KEEP:config|The four fields in the config of Llama 3.1 8B that decide the size of its KV cache: the number of layers, the number of key/value heads, the head dimension and the data type.}}

</details>

### One token is small, a conversation is not

A conversation of $$T$$ tokens needs $$T \times b$$ bytes. Llama 3.1 8B accepts up to 131,072 tokens (128K). At that length, one conversation needs $$131{,}072 \times 128$$ KiB, which is **16 GiB**. (KiB and GiB count in steps of 1,024. The GB of a data sheet counts in steps of 1,000. So 16 GiB is 17.2 GB.) The weights of the model take about as much.

| Model | Layers | KV heads | Head dim | Per token | 128K tokens |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 24 | 2 | 64 | 12 KiB | 1.5 GiB |
| Llama 3.1 8B | 32 | 8 | 128 | 128 KiB | 16 GiB |
| Llama 3.1 70B | 80 | 8 | 128 | 320 KiB | 40 GiB |
| Llama 2 7B | 32 | 32 | 128 | 512 KiB | 64 GiB |

The last column compares the models at one length. Qwen2.5-0.5B and Llama 2 7B do not accept texts that long: their limits are 32,768 and 4,096 tokens.

{{SK:s2_adds|In short: one token leaves a small note, but a conversation has many tokens. At the full length of Llama 3.1 8B, the notes of one conversation are as big as the model itself.}}

Llama 2 7B and Llama 3.1 8B are about the same size, but the older model needs **four times** more cache for each token. The difference is one number in the config, 32 KV heads against 8. [Smaller notes](#smaller-notes-share-compress-round) explains how the newer model gets away with 8.

## How many conversations fit

This is the first question about any deployment, and the size formula answers it.

Think of a car park. Staff cars take some spaces all day: the weights. A few are kept free for deliveries: the **working memory**. It holds the numbers a step creates on its way, the CUDA graphs and the GPU's own software. The rest is for visitors. How many fit depends on how long each car is, and a long conversation is a long car.

$$
\text{conversations} = \left\lfloor \frac{M - \text{working memory} - W}{T \times b} \right\rfloor
$$

$$M$$ is the memory of the GPU, and $$W$$ is the size of the weights. The top of the fraction is the room left for notes. The bottom is the notes of one conversation of $$T$$ tokens. The brackets mean "round down", because half a conversation is no use.

Take an H100 with 80 GB, and conversations of 4,096 tokens.

1. **Room for notes.** Keep 10% for working memory, and 72 GB is left. The weights take 16.1 GB (8.03 billion numbers at 2 bytes each). So the notes get 55.9 GB.
2. **The same room in tokens.** Divide the exact number, 55,939,477,504 bytes, by the 131,072 bytes of one token. The GPU has room for **426,784 tokens**.
3. **Divide by the length.** 426,784 ÷ 4,096 = 104.2, so **104 conversations** fit, with 800 token slots left.

The 10% is our assumption. The real amount depends on the engine, the model and the batch. (Part 1 kept nothing back, so its limit was 119.) And 80 GB is the number on the data sheet. For a real plan, use the memory that your own card reports.

On a real server, conversations have different lengths. Then the question is whether they fit **together**:

$$
T_1 + T_2 + \cdots + T_n \ \le\ \left\lfloor \frac{M - \text{working memory} - W}{b} \right\rfloor
$$

$$T_1$$ to $$T_n$$ are the lengths of the $$n$$ conversations. The right side is the 426,784 tokens from step 2. For example, 100 chats of 4,096 tokens and two of 8,192 use 409,600 + 16,384 = 425,984 slots, so they fit.

The count is a snapshot, because every conversation keeps growing. With 104 chats, the 800 free slots are enough for 7 more steps, if the server can give out one slot at a time. A server that gives out blocks of 16 slots has only 50 blocks left, too few for even one step of all 104. Then a conversation must wait or leave.

In the other direction, conversations that begin with the same text can share the notes of that text, and then more fit. [Part 3](llm-inference-3-vllm.md) covers both.

{{SK:s2_budget|In short: the weights and the working memory take their share first. The notes get what is left, and that space sets how many conversations fit. The 10% for working memory is our assumption.}}

Conversations of 32,768 tokens are 8 times longer, so only **13** fit. At the full 128K tokens, one cache is 17.2 GB, and only **3** fit.

**This number caps the batch.** On the server we are sizing, a step can include only the conversations whose notes are in GPU memory. (Some engines can keep part of the cache in CPU memory, and pay with extra transfers.)

The arithmetic is not the limit here. Even with all 104 conversations, the GPU spends most of its time waiting for data. For every byte it reads, it has about 25 calculations to do. To stay busy at full bandwidth, it needs about 295. [Part 1](llm-inference-1-prefill-and-decode.md#up-the-slope-of-the-roofline) works that out.

> [!PAPER] Kwon et al. (2023) · §3 · page 4
> [![The paragraph on the large KV cache, with 800 KB of space, as much as 1.6 GB and only a few tens of requests could highlighted](/img/papers/vllm/p2-large-kv.png)](/img/papers/vllm/p2-large-kv.png)
>
> **What it says:** for the 13B-parameter OPT model, the KV cache of one token needs "800 KB of space": 2 × 5,120 × 40 × 2 bytes. A request can be 2,048 tokens long, so its cache can be "as much as 1.6 GB". Even if all GPU memory went to the cache, "only a few tens of requests could" fit.
>
> **What it means:**
>
> This is our formula on an older model. OPT-13B has 40 layers and stores keys and values of 5,120 numbers per layer (all its heads together). It has no shared heads, so its cost per token is more than six times that of Llama 3.1 8B.
>
> The units are rounded: exactly, a token needs 800 KiB and a request 1.68 GB.

<details>
<summary>The paper's picture of a real card, in its Figure 1</summary>

> [!PAPER] Kwon et al. (2023) · Figure 1 · page 1
> [![Figure 1 of the paper: on a 40 GB A100 serving a 13B model, the parameters take 26 GB (65%) and the KV cache more than 30%, with a small part for other data](/img/papers/vllm/p1-figure1.png)](/img/papers/vllm/p1-figure1.png)
>
> **What it says:** when a 13B model is served on an NVIDIA A100 with 40 GB, the parameters take 26 GB, about 65% of memory, and "persist in GPU memory throughout serving". The KV cache takes more than 30%, and it is "(de)allocated per serving request".
>
> **What it means:**
>
> Look at the left box. The grey part, the weights, never changes. The red part, the cache, is the only part that changes while the server runs. Requests come and go, and each one takes cache memory when it starts and returns it when it ends.

</details>

## Every step reads all the notes

Room is the first cost of the notes. The second is the time to read them.

The cache saves the work of computing old tokens again. But the notes must still be **read**. The new token compares its query with every old key, and mixes every old value. So a step reads two things: the weights, once for the whole batch, and the notes of every conversation in it. The conversations share the weights. Each one brings its own notes.

{{SCENE:reads|One step of Llama 3.1 8B goes up through the 32 layers. In each layer it reads the weights once and the notes of every conversation. The volumes are to scale: the notes of 28 chats are as large as the weights. The 13 long chats bring as many notes as 104 short ones, for an eighth of the people.}}

That gives the least time a decode step can take:

$$
t_{\text{step}} \ \ge\ \frac{W_{\text{read}} + b \times (T_1 + T_2 + \cdots + T_n)}{\text{bandwidth}}
$$

$$W_{\text{read}}$$ is the part of the weights that a step reads, once for the whole batch. For Llama 3.1 8B it is 15.0 of the 16.1 GB. The other 1.05 GB is the table that turns each input token into a vector. A step needs only one row of it for each token. $$b$$ is the bytes per token from the size formula.

$$T_1$$ to $$T_n$$ are the lengths of the conversations. The bandwidth is how many bytes per second the memory delivers. This is a best case. It leaves out the arithmetic and the fixed cost of starting the kernels. It also assumes that every token looks at the whole text, and that no two conversations share notes.

Put in the 104 chats from above, on an H100 that reads 3,350 GB per second:

$$
t_{\text{step}} \ \ge\ \frac{15.01 + 55.83 \text{ GB}}{3{,}350 \text{ GB/s}} = 21.1 \text{ ms}
$$

The same for three batches:

| The batch | Weights | Notes | Least time for one step |
|---|---|---|---|
| one short chat | 15.0 GB, 4.5 ms | almost nothing | 4.5 ms |
| one chat of almost 128K tokens | 15.0 GB, 4.5 ms | 17.2 GB, 5.1 ms | 9.6 ms |
| 104 chats of 4,096 tokens | 15.0 GB, 4.5 ms | 55.8 GB, 16.7 ms | 21.1 ms |

(Each time is rounded on its own.) One long conversation costs as much reading time as the whole model, for every token. When the memory is full, the notes take almost four times as long to read as the weights.

{{SK:s2_read|In short: a step reads the weights once, and it also reads all the notes of every conversation in the batch. For one chat of almost 128K tokens, the notes take longer to read than the model. Least times on an H100, from bandwidth alone.}}

Our small model shows the same effect in a real run.

{{FIG:decode|Time per decode step as the context grows, on Qwen2.5-0.5B (Apple M5 Pro GPU). One sequence barely notices. Sixteen long sequences make the step 4.7 times slower.}}

For **one** sequence the line is almost flat, between 9.6 and 12.2 ms. Its cache is only 96 MiB at 8,192 tokens, tiny next to the 0.99 GB of weights. For **16** sequences the step takes 10.7 ms at 128 tokens and **50.6 ms** at 8,192. Their notes are then 1.5 GiB, more than the weights, and every step reads all of it. (This simple cache also copies its notes to a new place in every step, which adds to the time.)

A slower step can still serve more people. At 8,192 tokens, one conversation alone gets 1,000 ÷ 12.2 = 82 tokens per second. With 16, each gets only 20, but together they get 316. The server writes about 4 times as much, and each person waits longer.

So smaller notes help twice: more conversations fit, and each step has less to read.

## The wasted room

The count of 104 is the best case. It assumes that every byte of cache memory holds a real token. The first serving systems got nowhere near that, for a reason that no formula removes.

### Nobody knows how long the answer will be

When a request arrives, the server knows the length of its prompt. It does not know the length of the answer. The model decides that token by token, until it writes its end token.

How much does it vary? For the [vLLM paper series](/papers/vllm/part-2-why-memory-is-the-bottleneck/), I asked a small model, OPT-125M, the question from Part 1 twenty times. It used random sampling and a limit of 200 tokens.

{{FIG:lengths|Twenty answers to the same question from OPT-125M with random sampling. The lengths run from 2 to 200 tokens, and three answers hit the 200-token limit. Nothing in the prompt tells the server which length it will get.}}

Real answers vary as much. That series also counted 2,000 random answers from the Alpaca dataset (`tatsu-lab/alpaca`) with OPT's tokenizer, without special tokens. The median has 43 tokens. One in ten has 127 or more, and the longest has 499. A server does know an upper limit: the model's **maximum length**, or a limit set in the request, often called `max_tokens`. That says how big the notes **could** get, not how big they **will** get.

The two limits work together:

$$
T_{\max} = \min(C,\ P + G)
$$

$$T_{\max}$$ is the longest the conversation can become. $$C$$ is the maximum length of the model, which counts the prompt and the answer. $$P$$ is the length of the prompt, and $$G$$ is the limit on new tokens. With $$C$$ = 2,048, a prompt of 100 tokens and a limit of 200, the notes can reach min(2,048, 300) = 300 tokens. Without a limit in the request, they can reach 2,048.

<details>
<summary>The vLLM paper on unknown lengths</summary>

> [!PAPER] Kwon et al. (2023) · §3 · page 4
> [![The paragraph on unknown input and output lengths, with variability in their input and output lengths, exhaust available memory and deleting or swapping out the highlighted](/img/papers/vllm/p2-lengths.png)](/img/papers/vllm/p2-lengths.png)
>
> **What it says:** requests show "variability in their input and output lengths". As an output grows, its KV cache grows too, and it may "exhaust available memory". The system must then make hard choices, such as "deleting or swapping out the" KV cache of some requests.
>
> **What it means:**
>
> A server must accept a short question and a long document, side by side. Worse, a request that looks small can keep writing until memory runs out. Then some request must stop and give its memory back.
>
> So the server faces a planning problem. It must decide how much memory to give each request before it knows how much the request will use.

</details>

### Booking for the worst case

Libraries such as PyTorch usually keep a tensor **contiguous**: its numbers fill one unbroken run of addresses. That makes reading fast, because the place of any token is one multiplication and one addition away:

$$
\text{address of token } i = \text{start} + i \times s
$$

$$s$$ is the size of one step, from one token to the next inside one tensor. It is smaller than $$b$$, because the notes of a token are spread over many tensors, two for every layer. The keys of one Qwen2.5-0.5B head have 64 numbers of 2 bytes, so $$s$$ = 128 bytes. With a start at 1,000, token 5 is at 1,000 + 5 × 128 = 1,640. No list of places is needed.

But such a cache can grow in place only if the memory right behind it is free. Otherwise the whole cache must be copied to a bigger space. The first picture below shows one such tensor. Every other picture on this page draws all the notes of a token as one slot.

It is like friends at a theatre who want seats side by side. If a stranger already sits in the next seat, a late friend cannot join the row.

{{FIG:contig|Top: in a contiguous cache, the address of any token is one multiply and one add. Bottom: request A cannot grow in place, because request B owns the slot right behind it.}}

The systems before vLLM, such as FasterTransformer and Orca, chose the safe answer. When a request arrives, they book one contiguous **slab**, big enough for the longest output it could ever produce.

> [!PAPER] Kwon et al. (2023) · §3.1 · page 4
> [![The opening of §3.1, with contiguous memory, contiguous tensor, statically allocate a chunk of memory and maximum possible sequence highlighted](/img/papers/vllm/p2-existing.png)](/img/papers/vllm/p2-existing.png)
>
> **What it says:** most deep learning operators need tensors stored in "contiguous memory", so earlier serving systems stored each request's KV cache as one "contiguous tensor". Because output lengths are unpredictable, they "statically allocate a chunk of memory" based on the request's "maximum possible sequence" length.
>
> **What it means:**
>
> "Statically allocate" means the size is fixed on arrival and never changes. The system books the worst case, the maximum length, because a smaller slab might run out in the middle of an answer.

How much of a slab does a request use? Compare the tokens it holds with the slots it booked. A **slot** is the room for the notes of one token, 128 KiB for Llama 3.1 8B.

$$
\text{use} = \frac{\text{slots that hold a token}}{\text{slots booked}}
$$

Take a request with a 100-token prompt and an answer of 43 tokens, the Alpaca median. Its slab covers OPT's maximum of 2,048 tokens. At the end it fills 143 slots, so its use is 143 ÷ 2,048 = **7%**. (This counts the last token too, as the vLLM paper does.)

{{SK:s2_slab|In short: the server cannot know the length of an answer, so it books room for the longest one. A typical short answer then fills 143 of 2,048 slots. The rest stays empty until the request ends.}}

### Three kinds of empty room

Empty slots come in three kinds, and each has a different cause.

**Reserved slots** will be used later. A friend saves a row of seats at the cinema for people who arrive during the trailers. The seats will be used, but until then nobody else may sit there.

Take a 500-token answer in a slab that covers it exactly. On its first decode step, 499 of the answer slots are empty. One fills per step. At the end, none is empty. Averaged over the 500 steps, 249.5 of the 500 slots hold nothing.

**Internal fragmentation** is room that is never used. You book a restaurant table for eight, and four guests come. The other four chairs stay empty all evening, and nobody else can have them. In the 2,048-slot example, 1,905 slots are waste of this kind.

At the start, a server cannot tell these two apart. Both are only empty slots in a slab, and the end of the answer shows which was which.

{{FIG:booked|Two requests that each book 8 slots. After their prompts, both have empty slots, and nothing shows the difference. At the end, request A has used all of its 8. Request B stopped after 2 tokens, and 4 of its slots never held anything.}}

**External fragmentation** is the free room between the slabs. Picture a street with no marked parking bays, after some cars have left. The gaps add up to the length of a bus, but no single gap is long enough for one.

In a memory of 24 slots, requests A, B, C and D book 8, 4, 6 and 6. B and D finish. Now 10 slots are free, in gaps of 4 and 6. Request E needs 7 in one piece, so it must wait.

{{SK:s2_wastes|In short: the three wastes. A reserved seat is used later. An empty chair at your table is never used. Free spaces in two gaps do not make one long space.}}

<details>
<summary>Why the gaps appear, and why nobody slides the slabs together</summary>

The slabs have different sizes, because each request has its own prompt length and its own limit. Many memory allocators also round each booking up. The vLLM paper names one, the **buddy allocator**. It rounds to a power of two, such as 512, 1,024 or 2,048 slots, so a request for 513 slots gets 1,024.

Closing the gaps is called **compaction**, and it means copying the cache of every request that moves. A cache can be many gigabytes, and no request can write a token while its cache is in motion. The paper calls compaction "impractical" for a fast serving system. It would also do nothing for the first two wastes.

> [!PAPER] Kwon et al. (2023) · §3.1 · page 4
> [![The paragraph that names the three sources of waste, with three primary sources of memory wastes, reserved slots for future tokens, internal fragmentation due to and external fragmentation from the memory allocator highlighted](/img/papers/vllm/p2-wastes.png)](/img/papers/vllm/p2-wastes.png)
> [![The rest of the paragraph, with pure memory waste, eventually used, could otherwise be used to and as low as 20.4% highlighted](/img/papers/vllm/p2-wastes-2.png)](/img/papers/vllm/p2-wastes-2.png)
>
> **What it says:** slab booking has "three primary sources of memory wastes": "reserved slots for future tokens", "internal fragmentation due to" booking for the maximum length, and "external fragmentation from the memory allocator", such as the buddy allocator. The two fragmentations are "pure memory waste". Reserved memory is "eventually used", but it takes space that "could otherwise be used to" serve other requests. The memory really used can be "as low as 20.4%".
>
> **What it means:**
>
> The paper sorts the three wastes by when you can see them. External fragmentation is visible at once: the gap exists before any token is written. Internal fragmentation shows only at the end, when the answer stops and its empty slots stay empty. Reserved slots are wasted only for a while, but that while can be most of the request's life.

</details>

In a real server, all three happen at the same time. The next picture is a different memory of 24 slots, with new requests. In it, 16 slots are booked, and 8 of those hold a token. So the slabs are 8 ÷ 16 = 50% used. The free gaps are wasted too, so for the whole memory the use is 8 ÷ 24 = **33%**. The measurements in the next section count the whole memory.

{{FIG:all3|All three wastes at one moment. Of 24 slots, 8 hold tokens, 3 are reserved for later tokens, 5 will never be used, and 8 are free but cut into gaps of 3 and 5, too small for the next request of 6.}}

The vLLM paper draws the same picture with real words and real slab sizes.

> [!PAPER] Kwon et al. (2023) · Figure 3 · page 4
> [![Figure 3 of the paper: the memory of two requests. Request A has a 7-token prompt, 2 generated tokens, 2 reserved slots and 2038 slots never used. Request B has a 3-token prompt, 1 generated token, 1 reserved slot and 507 slots never used. A gap between them is external fragmentation](/img/papers/vllm/p2-figure3.png)](/img/papers/vllm/p2-figure3.png)
>
> **What it says:** "Three types of memory wastes", reserved, internal fragmentation and external fragmentation, "prevent other requests from fitting into the memory". Each slot holds the KV cache of one token.
>
> **What it means:**
>
> Read it from the left. Request A has a slab of 2,048 slots. Its prompt "Four score and seven years ago our" fills 7. It has written "fathers" and is writing "brought" now. It will still write "forth" and the end token: those 2 slots are **reserved**. The other slots will never hold anything: **internal fragmentation**.
>
> Request B has a slab of 512 slots. Its prompt "You only live" fills 3, it is writing "once", and its end token is reserved. Its last 507 slots will stay empty. The grey slots between the two slabs are a gap too small for anyone: **external fragmentation**.
>
> This is our 24-slot picture at real sizes. (The figure prints 2038 unused slots for request A. The sum gives one less: 2,048 − 7 − 2 − 2 = 2,037.)
>
> When both requests finish, only 16 of their 2,560 booked slots will ever have held a token.

### How much was really wasted

The authors measured this in real serving runs. Orca, the leading system they compared with, is not public, so they built their own version. Its three variants differ only in how much room each request books for its answer:

- **Orca (Max)** books the model's maximum length, 2,048 tokens, for every request.
- **Orca (Pow2)** rounds the real answer length up to a power of two. An answer of 25 tokens gets 32 slots.
- **Orca (Oracle)** books exactly the real answer length. No real system can do this, because it needs to know the future. It shows the best that slab booking could ever do.

> [!PAPER] Kwon et al. (2023) · Figure 2 · page 2
> [![Figure 2 of the paper: stacked bars of KV cache usage. Token states take 20.4% for Orca (Max), 26.8% for Orca (Pow2), 38.2% for Orca (Oracle) and 96.3% for vLLM; the rest is reservation, internal fragmentation and external fragmentation](/img/papers/vllm/p1-figure2.png)](/img/papers/vllm/p1-figure2.png)
>
> **What it says:** the figure shows the "average percentage of memory wastes" in each system during the paper's serving experiments. Each bar splits the KV cache memory into token states (green), reservation (orange), internal fragmentation (red) and external fragmentation and others (grey).
>
> **What it means:**
>
> Read only the green part first. It is the share of cache memory that held real keys and values. Orca (Max) used 20.4% of it. Orca (Pow2) used 26.8%. Even Orca (Oracle), which knew every answer length in advance, used only 38.2%.
>
> Now read the other colours with the three wastes in mind. In Orca (Max) the red part, internal fragmentation, is the largest at 57.3%: slabs of 2,048 for answers far shorter. In Orca (Oracle) the red part is gone, because it books the exact length. But reservation (25.2%) and the grey part, external fragmentation and others (36.6%), are still there. Knowing the future removes only one of the three wastes.
>
> The fourth bar, vLLM at 96.3%, is the answer this series reaches in Part 3.

Memory that holds nothing could have held another conversation. So the waste also makes the batch smaller.

> [!PAPER] Kwon et al. (2023) · Figure 13 · page 10
> [![Figure 13 of the paper: the average number of batched requests when serving OPT-13B. On ShareGPT, Orca (Max) 7.00, Orca (Pow2) 9.81, Orca (Oracle) 13.62 and vLLM 30.42. On Alpaca, 7.00, 43.24, 72.75 and 132.44](/img/writings/llm-inference/p2-figure13.png)](/img/writings/llm-inference/p2-figure13.png)
>
> **What it says:** the figure shows the "Average number of batched requests" when the paper serves OPT-13B on two test loads, ShareGPT (2 requests per second) and Alpaca (30 per second). The request lengths come from real datasets, and the arrival times are generated.
>
> **What it means:**
>
> On ShareGPT, which has long conversations, Orca (Max) ran on average 7.00 requests at a time. Orca (Oracle), with the same GPU and the same model, ran 13.62. Nothing changed but the booking rule, and the batch almost doubled.
>
> So the memory waste is also a throughput problem. The last bar shows what vLLM does with the same memory, and Part 3 explains how.

### What a better design must do

Each waste points to one rule:

| Waste | It comes from | A better design |
|---|---|---|
| reserved slots | booking before the tokens exist | gives memory only when a new token needs it |
| internal fragmentation | booking for the maximum length | never books much more than the request has written |
| external fragmentation | slabs of many sizes, each in one piece | uses free memory wherever it is, in pieces that all fit |

But the slabs had a reason. Attention reads the notes fast because they sit in one unbroken run. If they are spread across memory, how does attention find them?

Operating systems faced the same problem with programs in the 1960s, and solved it with an idea called **paging**. [Part 3](llm-inference-3-vllm.md) shows how vLLM applied it to the KV cache. It is not the only answer. A later system, [vAttention](https://arxiv.org/abs/2405.04437), keeps the addresses in one unbroken run and puts real memory behind them only when it is needed.

That is the main idea of this page. The next two sections go deeper: how to make the notes smaller, and how many conversations fit on real GPUs.

## Smaller notes: share, compress, round

A designer can lower three things in the size formula without a smaller model. They are the KV heads, the length of what is stored, and the bytes per number. A fourth way is to keep fewer tokens.

Most of these are fixed when the model is trained. The number of KV heads, MLA and a sliding window need different weights. The bytes per number are different. You can often choose them when you serve a model that already exists.

### Share keys and values: MHA, GQA and MQA

In the original transformer, every query head has its own key head and value head. That is **multi-head attention (MHA)**, and Llama 2 7B works this way. In newer designs, several query heads share one key head and one value head. Each query head still asks its own question. The shared keys and values go into the cache only once.

- **Multi-query attention (MQA)** shares one KV head across all query heads.
- **Grouped-query attention (GQA)** sits between the two. Llama 3.1 8B has 32 query heads in 8 groups of 4, and each group shares one KV head.

{{SK:s2_heads|In short: query heads can share one pair of keys and values, and only the pairs go into the cache. The picture shows 8 of the 32 query heads of Llama 3.1 8B. GQA is the real model, and the other two rows are calculated.}}

Only the KV heads change in the formula, so the saving is one fraction:

$$
\frac{b_{\text{shared}}}{b_{\text{MHA}}} = \frac{\text{KV heads}}{\text{query heads}}
$$

For Llama 3.1 8B that is 8 ÷ 32, a quarter. A full 128K-token conversation needs 64 GiB with MHA, 16 GiB with GQA and 2 GiB with MQA. The risk of sharing is quality, because fewer keys can give the model fewer ways to find a match. The loss is often small, as the paper below found.

> [!PAPER] Ainslie et al. (2023), GQA · Abstract · page 1
> [![The end of the GQA abstract, with grouped-query attention (GQA), an intermediate (more than one, less than and achieves quality close to multi-head attention with comparable speed to MQA highlighted](/img/writings/llm-inference/p2-gqa-abstract.png)](/img/writings/llm-inference/p2-gqa-abstract.png)
>
> **What it says:** grouped-query attention uses "an intermediate (more than one, less than" the number of query heads) number of key-value heads. It "achieves quality close to multi-head attention with comparable speed to MQA".
>
> **What it means:**
>
> GQA is the middle setting of a dial. One KV head is fast but loses some quality. One KV head per query head keeps quality but makes a big cache. A few KV heads give almost the quality of the full set with almost the speed of a single one.
>
> That trade is why many open models since 2023, Llama 3 among them, use GQA.

<details>
<summary>The 2019 paper that shared one KV head</summary>

> [!PAPER] Shazeer (2019), Fast Transformer Decoding: One Write-Head is All You Need · Abstract · page 1
> [![The abstract of the multi-query attention paper, with the memory-bandwidth cost of repeatedly loading the large, the keys and values are shared across all of the different attention and only minor quality degradation highlighted](/img/writings/llm-inference/p2-mqa-abstract.png)](/img/writings/llm-inference/p2-mqa-abstract.png)
>
> **What it says:** writing one token at a time is often slow because of "the memory-bandwidth cost of repeatedly loading the large" keys and values. In multi-query attention, "the keys and values are shared across all of the different attention" heads. The models decode much faster with "only minor quality degradation".
>
> **What it means:**
>
> This 2019 paper saw the problem of this whole page early. Its first concern was not memory size but memory reading: every decode step loads all the keys and values again. A smaller cache is faster to read, as well as cheaper to keep.

</details>

### Compress keys and values: MLA

**Multi-head latent attention (MLA)**, from DeepSeek, squeezes each token's keys and values into one short vector, called a latent vector. The cache holds that vector and one small extra key for the token's position:

$$
b_{\text{MLA}} = \text{layers} \times (d_c + d_r) \times \text{bytes per number}
$$

$$d_c$$ is the length of the latent vector, and $$d_r$$ is the length of the position key. There is no 2 and no count of heads, because all heads share the one vector. DeepSeek-V3 has 61 layers, $$d_c = 512$$ and $$d_r = 64$$. That is 61 × 576 × 2 = 70,272 bytes, or **68.6 KiB** for each token. Llama 3.1 8B needs almost twice as much, although it is a far smaller model.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V2 · Abstract · page 1
> [![The DeepSeek-V2 abstract, with Multi-head Latent Attention (MLA) and reduces the KV cache by 93.3% highlighted](/img/writings/llm-inference/p2-deepseek-kv.png)](/img/writings/llm-inference/p2-deepseek-kv.png)
>
> **What it says:** DeepSeek-V2 uses "Multi-head Latent Attention (MLA)", which compresses the KV cache into a latent vector. Compared with the earlier DeepSeek 67B, it "reduces the KV cache by 93.3%".
>
> **What it means:**
>
> A cut of 93.3% means the new model keeps about one fifteenth of the cache per token of the old one. Not all of that comes from MLA. By the two configs, DeepSeek 67B stores 2 × 95 × 8 × 128 = 194,560 numbers per token, and DeepSeek-V2 stores 60 × 576 = 34,560. That is a cut of **82%**.
>
> The rest comes from rounding. Section 3.2.3 of the paper says that the deployed cache is also compressed to 6 bits per number on average. At 0.75 bytes against 2, the sizes are 25,920 and 389,120 bytes, and 1 − 25,920 ÷ 389,120 = 93.3%.
>
> The [attention series](/writings/attention-2-mqa-gqa-mla/) builds MQA, GQA and MLA from scratch, with the shapes of every tensor.

### Round the numbers: an FP8 cache

**FP8** is an 8-bit floating-point format: 1 byte per number instead of 2, with fewer digits kept. So $$b$$ halves. For Llama 3.1 8B, an FP8 cache needs 64 KiB per token, and 8 GiB for a 128K-token conversation instead of 16. The vLLM engine offers it with the flag `--kv-cache-dtype fp8`.

FP8 covers a small range, so the numbers are first divided by a **scale**. Some checkpoints bring their own scales. If a checkpoint has none, vLLM uses 1. Its documentation recommends scales measured on a sample of data. The cost is a risk to accuracy, so measure it on your own tasks before you use it.

All of these make each token cheaper. The cache still grows by one entry per token, for as long as a conversation runs.

### Forget the oldest: a sliding window

Some models stop that growth. With **sliding-window attention**, each token looks back at the last $$S$$ tokens only, so older notes can be thrown away:

$$
\text{cache of one conversation} = b \times \min(T, S)
$$

$$T$$ is the length of the conversation, and min picks the smaller of the two. The first Mistral 7B (v0.1) has a window of $$S$$ = 4,096, and it also leaves 128 KiB per token. So its cache stops at 4,096 × 128 KiB = **512 MiB**, however long the text is. The price is that a layer cannot look directly at anything older. (Version 0.3 of the same model has no window.) [The attention series](/writings/attention-3-sliding-window-sparse/) covers these models. All the other numbers on this page are for full attention.

## Real GPUs: how many conversations fit

A newer GPU has more memory, and the weights stay the same size. So most of the extra memory goes to the notes.

{{FIG:gpu_capacity|Room for notes, and how many conversations of 4,096 tokens fit in it, with the same 10% kept back. All bars have one scale. Compare the 1 x B200 row of the 8B model with the 2 x B200 row of the 70B model. Two cards hold half as many conversations as one.}}

An FP8 cache doubles the room, and conversations of 32,768 tokens need eight times as much. The two tables show how many conversations fit. For **4,096 tokens**:

| Model and GPUs | BF16 cache | FP8 cache |
|---|---|---|
| 8B on 1 H100 (80 GB) | 104 | 208 |
| 8B on 1 H200 (141 GB) | 206 | 412 |
| 8B on 1 B200 (180 GB) | 271 | 543 |
| 70B on 4 H100 | 109 | 218 |
| 70B on 2 H200 | 83 | 167 |
| 70B on 2 B200 | 136 | 272 |

For **32,768 tokens**:

| Model and GPUs | BF16 cache | FP8 cache |
|---|---|---|
| 8B on 1 H100 | 13 | 26 |
| 8B on 1 H200 | 25 | 51 |
| 8B on 1 B200 | 33 | 67 |
| 70B on 4 H100 | 13 | 27 |
| 70B on 2 H200 | 10 | 20 |
| 70B on 2 B200 | 17 | 34 |

**Why 70B needs several GPUs.** Llama 3.1 70B has 70.6 billion weights, which is 141.1 GB in BF16. With 10% kept back, an H100 offers 72 GB and an H200 offers 127 GB, so neither holds the weights. A B200 offers 162 GB. The weights fit, but the 20.9 GB left over holds only 15 conversations of 4,096 tokens.

So the model is split, and each GPU holds a share of every layer. Two H100s would hold the weights with only 2.9 GB to spare, about 2 conversations. Four H100s leave 146.9 GB. A simple split divides the model's 8 KV heads evenly, so the usual counts are 1, 2, 4 or 8 GPUs. (With more GPUs than KV heads, vLLM keeps copies of some heads, and the copies take memory too.)

[Part 7](llm-inference-7-beyond-one-gpu.md) covers the split itself.

**A bigger model also writes bigger notes.** The 70B model needs 320 KiB per token, 2.5 times more than the 8B model. So four H100s hold about as many 70B conversations as one H100 holds for the 8B model.

## Summary

> [!TAKEAWAYS]
> - To write a token, a model compares one new **query** with the **key** of every earlier token and mixes their **values**.
> - Old keys and values never change, so they are computed once and kept in the **KV cache**. At 8,192 tokens the next token took **486 ms** without it and **12.2 ms** with it.
> - Bytes per token: $$b = 2 \times \text{layers} \times \text{KV heads} \times \text{head dim} \times \text{bytes per number}$$. Llama 3.1 8B: **128 KiB** per token, **16 GiB** for one 128K-token conversation, about as much as its weights.
> - With 10% kept for working memory, one H100 fits **104** conversations of 4,096 tokens with Llama 3.1 8B. That number caps the batch.
> - Every decode step reads the weights once and the whole cache of every conversation. On an H100, 104 chats of 4,096 tokens need at least **21.1 ms** per step. Only 4.5 ms of that is for the weights.
> - Answer lengths are unknown, so older systems booked one contiguous slab per request for the maximum length.
> - Slabs waste memory in three ways: **reserved slots** (used later), **internal fragmentation** (never used) and **external fragmentation** (free gaps too small to use).
> - In the vLLM paper, only **20.4% to 38.2%** of the cache memory held real tokens, in three versions of Orca that the authors built. The booking rule alone moved the average batch from 7.00 to 13.62 requests.
> - **GQA**, **MQA**, **MLA** and an **FP8** cache make each note smaller. GQA gives Llama 3.1 8B a quarter of the cache that MHA would need.

<details>
<summary>The scripts behind the numbers</summary>

The two timing charts come from `p2_timing.py`. Both sides process a text of exactly $$n$$ tokens and pick the next one. The fastest of 25 runs counts, because other programs can only make a run slower. The heart of the script:

```python
def next_token(x, cache=None):
    kw = {NAME: cache} if cache is not None else {}      # "cache", or "past_key_values" before Transformers 5.24
    return model(input_ids=x, use_cache=cache is not None, logits_to_keep=1, **kw).logits[:, -1].argmax(-1)

no_cache = fastest_ms(lambda: next_token(x))              # all n tokens go through the model

cache = DynamicCache(config=model.config)
next_token(x[:, :-1], cache)                             # n - 1 tokens go into the cache, not timed
with_cache = fastest_ms(lambda: next_token(x[:, -1:], cache),          # only token n goes through
                       lambda first: first or cache.crop(-1))         # before each repeat, not timed: take token n out again
```

Its full output:

```text
Qwen2.5-0.5B, bfloat16, mps, PyTorch 2.14.1, Transformers 5.18.0, fastest of 25 runs (median in brackets)
batch  1,   128 tokens: no cache   13.0 ms (13.9), cache    9.6 ms (10.1), 1.4 times
batch  1,   512 tokens: no cache   25.6 ms (26.6), cache    9.3 ms (10.0), 2.8 times
batch  1,  1024 tokens: no cache   46.6 ms (46.9), cache    9.6 ms (10.4), 4.8 times
batch  1,  2048 tokens: no cache   93.0 ms (96.5), cache    9.9 ms (10.7), 9.4 times
batch  1,  4096 tokens: no cache  202.3 ms (227.7), cache   11.0 ms (11.6), 18.4 times
batch  1,  8192 tokens: no cache  486.3 ms (517.7), cache   12.2 ms (13.0), 39.9 times
batch 16,   128 tokens: cache   10.7 ms (11.4), 1499 tokens per second together
batch 16,  1024 tokens: cache   16.6 ms (17.3), 962 tokens per second together
batch 16,  4096 tokens: cache   31.3 ms (32.1), 511 tokens per second together
batch 16,  8192 tokens: cache   50.6 ms (51.7), 316 tokens per second together
```

The other new numbers come from `p2_kv_numbers.py`: the attention example, the measured cache, the sizes, the H100 times and the slot counts. Its full output:

```text
{{STDOUT}}
```

The conversation counts for real GPUs come from `p2_gpu_capacity.py`, which only does arithmetic on the model configs and the data sheets.

</details>

## References

1. W. Kwon et al. [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180). SOSP 2023. (Figures 1, 2, 3 and 13; 800 KB per token for OPT-13B; 20.4% to 38.2% of KV memory used in existing systems.)
2. A. Vaswani et al. [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). NeurIPS 2017.
3. N. Shazeer. [*Fast Transformer Decoding: One Write-Head is All You Need*](https://arxiv.org/abs/1911.02150). 2019.
4. J. Ainslie et al. [*GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*](https://arxiv.org/abs/2305.13245). EMNLP 2023.
5. DeepSeek-AI. [*DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*](https://arxiv.org/abs/2405.04434). 2024.
6. G.-I. Yu et al. [*Orca: A Distributed Serving System for Transformer-Based Generative Models*](https://www.usenix.org/conference/osdi22/presentation/yu). OSDI 2022.
7. NVIDIA, [H100 Tensor Core GPU](https://www.nvidia.com/en-us/data-center/h100/) (3.35 TB/s memory bandwidth, 80 GB), [H200](https://www.nvidia.com/en-us/data-center/h200/) (141 GB) and the [Blackwell datasheet](https://dam-cdn.nvd.orangelogic.com/AssetLink/y441155802qub41q118b2852i557jem5.pdf) (HGX B200: 180 GB per GPU).
8. vLLM documentation: [Quantized KV cache](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache.html).
9. Model configs: [Llama 3.1 8B](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), [Llama 3.1 70B](https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct), [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B), [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3).
10. H. Touvron et al. [*Llama 2: Open Foundation and Fine-Tuned Chat Models*](https://arxiv.org/abs/2307.09288). 2023. (Context length of 4,096 tokens.)
11. A. Q. Jiang et al. [*Mistral 7B*](https://arxiv.org/abs/2310.06825). 2023. (Window of 4,096 tokens in version 0.1.)
12. R. Prabhu et al. [*vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention*](https://arxiv.org/abs/2405.04437). 2024.
13. Configs for the DeepSeek comparison: [DeepSeek 67B](https://huggingface.co/deepseek-ai/deepseek-llm-67b-base), [DeepSeek-V2](https://huggingface.co/deepseek-ai/DeepSeek-V2).

**Next:** [Part 3: How vLLM Serves Thousands](llm-inference-3-vllm.md), where paging removes almost all of this waste.
