---
title: "The Big Idea: Memory, Not Arithmetic, Limits LLM Serving"
description: "How a chat server answers many users at once, why its GPU runs out of memory before it runs out of speed, and what the paper promises. We read the title, the abstract and Figure 1."
part: 1.1
covers: "Title, Abstract, Figure 1, §1"
date: 2026-10-19
tags: [llm-serving, inference, kv-cache, gpu-memory, systems]
---

Forty people press Enter at the same moment. One GPU must answer all of them. Its arithmetic is fast enough for the whole group, and still it may serve only eight at a time. The other thirty-two wait.

What holds them back? This paper says: the memory for their conversations, and most of that memory was wasted. This page follows one chat request through a server. Then it reads the title, the abstract and the first figure of the paper.

## The title {§Title}

> [!PAPER] · Title
> [![The title of the paper: Efficient Memory Management for Large Language Model Serving with PagedAttention, with the author names and their universities](/img/papers/vllm/p1-title.png)](/img/papers/vllm/p1-title.png)
>
> **What it says:** "Efficient Memory Management for Large Language Model Serving with PagedAttention."
>
> **What it means:**
>
> Most papers about language models are about the model: a new layer, more data, a better score. This title has no new model in it. It is about the computer that runs a model after training, and about one resource of that computer: memory. The paper does not change a single weight. What the model computes stays the same, and so do its answers, apart from rounding.
>
> "Serving" is the job of answering requests from users, all day, for many users at once. "Memory management" is the job of deciding which piece of memory each request gets, and when it gives the memory back. "PagedAttention" is the paper's new idea. The word "paged" comes from operating systems, which cut memory into small pages. The rest of the paper shows why that old idea fits a new problem so well.

> [!DEFINITION] Large language model (LLM)
> A neural network that reads text and writes the next words. Its knowledge sits in billions of numbers, its **weights**. In this paper the weights never change; only the way the computer stores the model's working memory changes. [The KV Cache](background-the-kv-cache-and-paging.md) shows how such a model writes, one token at a time.

> [!DEFINITION] LLM serving
> Running a trained model as a service: users send **requests** (a prompt), and the system sends back the model's answer. A serving system decides which requests run together, where their data sits in memory, and when each one finishes.

## How LLM serving works

The abstract assumes that you know how a chat server works. So we first follow one request from start to end, then add many users.

### One chat request

You type "What is the capital of France?" and press Enter. The text goes to a server with a GPU, and the server cuts it into tokens. Say the prompt is 7 tokens. The model reads all 7 in one pass and writes the first token of the answer, "The". This first pass is the **prompt phase**.

Then the model writes one token per pass: "capital", then "is", then "Paris", then ".". This is the **generation phase**. The server sends each new token back at once, which is why a chatbot's answer appears word by word. When the model writes a special end token, the request is done.

During all of this, the model keeps a record of every token it has seen: the **KV cache**. After the prompt phase it holds 7 slots, one per prompt token. Each step of the generation phase adds one slot. When the request ends, the server frees the memory for the next request.

<figure class="fig"><svg viewBox="0 0 720 330" role="img" aria-label="A timeline of one request. It arrives, waits, then the prompt phase reads all 7 prompt tokens in one pass and writes the first answer token. Each later step writes one more token. The KV cache grows from 7 to 12 slots, one per step, and is freed when the end token appears."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">The life of one chat request</text><text class="t-tick" x="151.0" y="58.0" text-anchor="middle">arrives</text><text class="t-tick" x="197.0" y="58.0" text-anchor="middle">waits</text><text class="t-tick" x="243.0" y="58.0" text-anchor="middle">prompt</text><text class="t-tick" x="289.0" y="58.0" text-anchor="middle">step 1</text><text class="t-tick" x="335.0" y="58.0" text-anchor="middle">step 2</text><text class="t-tick" x="381.0" y="58.0" text-anchor="middle">step 3</text><text class="t-tick" x="427.0" y="58.0" text-anchor="middle">step 4</text><text class="t-tick" x="473.0" y="58.0" text-anchor="middle">step 5</text><text class="t-tick" x="519.0" y="58.0" text-anchor="middle">done</text><text class="t-tick" x="118.0" y="90.0" text-anchor="end">model output</text><rect class="box-2" x="222.0" y="74.0" width="42.0" height="26.0" rx="6"/><text class="t-tick" x="243.0" y="91.5" text-anchor="middle">The</text><rect class="box-2" x="268.0" y="74.0" width="42.0" height="26.0" rx="6"/><text class="t-tick" x="289.0" y="91.5" text-anchor="middle">capital</text><rect class="box-2" x="314.0" y="74.0" width="42.0" height="26.0" rx="6"/><text class="t-tick" x="335.0" y="91.5" text-anchor="middle">is</text><rect class="box-2" x="360.0" y="74.0" width="42.0" height="26.0" rx="6"/><text class="t-tick" x="381.0" y="91.5" text-anchor="middle">Paris</text><rect class="box-2" x="406.0" y="74.0" width="42.0" height="26.0" rx="6"/><text class="t-tick" x="427.0" y="91.5" text-anchor="middle">.</text><rect class="box-2" x="452.0" y="74.0" width="42.0" height="26.0" rx="6"/><text class="t-tick" x="473.0" y="91.5" text-anchor="middle">&lt;end&gt;</text><text class="t-tick" x="118.0" y="122.0" text-anchor="end">GPU passes</text><rect class="box" x="222.0" y="106.0" width="42.0" height="24.0" rx="6"/><text class="t-tick" x="243.0" y="122.5" text-anchor="middle">1 pass</text><rect class="box" x="268.0" y="106.0" width="42.0" height="24.0" rx="6"/><text class="t-tick" x="289.0" y="122.5" text-anchor="middle">1 pass</text><rect class="box" x="314.0" y="106.0" width="42.0" height="24.0" rx="6"/><text class="t-tick" x="335.0" y="122.5" text-anchor="middle">1 pass</text><rect class="box" x="360.0" y="106.0" width="42.0" height="24.0" rx="6"/><text class="t-tick" x="381.0" y="122.5" text-anchor="middle">1 pass</text><rect class="box" x="406.0" y="106.0" width="42.0" height="24.0" rx="6"/><text class="t-tick" x="427.0" y="122.5" text-anchor="middle">1 pass</text><rect class="box" x="452.0" y="106.0" width="42.0" height="24.0" rx="6"/><text class="t-tick" x="473.0" y="122.5" text-anchor="middle">1 pass</text><text class="t-tick" x="118.0" y="170.0" text-anchor="end">KV cache</text><text class="t-tick" x="118.0" y="186.0" text-anchor="end">held (slots)</text><text class="t-tick" x="151.0" y="296.0" text-anchor="middle">0</text><text class="t-tick" x="197.0" y="296.0" text-anchor="middle">0</text><rect class="box-1" x="232.0" y="270.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="232.0" y="260.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="232.0" y="250.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="232.0" y="240.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="232.0" y="230.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="232.0" y="220.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="232.0" y="210.0" width="22.0" height="9.0" rx="2"/><text class="t-tick" x="243.0" y="296.0" text-anchor="middle">7</text><rect class="box-1" x="278.0" y="270.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="278.0" y="260.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="278.0" y="250.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="278.0" y="240.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="278.0" y="230.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="278.0" y="220.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="278.0" y="210.0" width="22.0" height="9.0" rx="2"/><rect class="box-2" x="278.0" y="200.0" width="22.0" height="9.0" rx="2"/><text class="t-tick" x="289.0" y="296.0" text-anchor="middle">8</text><rect class="box-1" x="324.0" y="270.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="324.0" y="260.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="324.0" y="250.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="324.0" y="240.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="324.0" y="230.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="324.0" y="220.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="324.0" y="210.0" width="22.0" height="9.0" rx="2"/><rect class="box-2" x="324.0" y="200.0" width="22.0" height="9.0" rx="2"/><rect class="box-2" x="324.0" y="190.0" width="22.0" height="9.0" rx="2"/><text class="t-tick" x="335.0" y="296.0" text-anchor="middle">9</text><rect class="box-1" x="370.0" y="270.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="370.0" y="260.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="370.0" y="250.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="370.0" y="240.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="370.0" y="230.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="370.0" y="220.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="370.0" y="210.0" width="22.0" height="9.0" rx="2"/><rect class="box-2" x="370.0" y="200.0" width="22.0" height="9.0" rx="2"/><rect class="box-2" x="370.0" y="190.0" width="22.0" height="9.0" rx="2"/><rect class="box-2" x="370.0" y="180.0" width="22.0" height="9.0" rx="2"/><text class="t-tick" x="381.0" y="296.0" text-anchor="middle">10</text><rect class="box-1" x="416.0" y="270.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="416.0" y="260.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="416.0" y="250.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="416.0" y="240.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="416.0" y="230.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="416.0" y="220.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="416.0" y="210.0" width="22.0" height="9.0" rx="2"/><rect class="box-2" x="416.0" y="200.0" width="22.0" height="9.0" rx="2"/><rect class="box-2" x="416.0" y="190.0" width="22.0" height="9.0" rx="2"/><rect class="box-2" x="416.0" y="180.0" width="22.0" height="9.0" rx="2"/><rect class="box-2" x="416.0" y="170.0" width="22.0" height="9.0" rx="2"/><text class="t-tick" x="427.0" y="296.0" text-anchor="middle">11</text><rect class="box-1" x="462.0" y="270.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="462.0" y="260.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="462.0" y="250.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="462.0" y="240.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="462.0" y="230.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="462.0" y="220.0" width="22.0" height="9.0" rx="2"/><rect class="box-1" x="462.0" y="210.0" width="22.0" height="9.0" rx="2"/><rect class="box-2" x="462.0" y="200.0" width="22.0" height="9.0" rx="2"/><rect class="box-2" x="462.0" y="190.0" width="22.0" height="9.0" rx="2"/><rect class="box-2" x="462.0" y="180.0" width="22.0" height="9.0" rx="2"/><rect class="box-2" x="462.0" y="170.0" width="22.0" height="9.0" rx="2"/><rect class="box-2" x="462.0" y="160.0" width="22.0" height="9.0" rx="2"/><text class="t-tick" x="473.0" y="296.0" text-anchor="middle">12</text><text class="t-tick" x="519.0" y="296.0" text-anchor="middle">freed</text><line class="axis" x1="128" y1="281" x2="542" y2="281"/><rect class="box-1" x="560" y="150" width="12" height="12" rx="2"/><text class="t-tick" x="578.0" y="160.0" text-anchor="start">prompt tokens</text><rect class="box-2" x="560" y="172" width="12" height="12" rx="2"/><text class="t-tick" x="578.0" y="182.0" text-anchor="start">answer tokens</text><text class="t-tick" x="560.0" y="214.0" text-anchor="start">The cache grows by</text><text class="t-tick" x="560.0" y="230.0" text-anchor="start">one slot per step.</text><text class="t-tick" x="560.0" y="246.0" text-anchor="start">Nobody knows the</text><text class="t-tick" x="560.0" y="262.0" text-anchor="start">final size in advance.</text><text class="t-tick" x="20.0" y="316.0" text-anchor="start">Prompt: "What is the capital of France?" (7 tokens in this sketch). The answer streams back one token per step.</text></svg><figcaption>One chat request over time. The prompt phase reads 7 prompt tokens in one pass and writes the first answer token. Each later pass writes one more token, and the KV cache grows by one slot per step until the end token frees it.</figcaption></figure>

> [!DEFINITION] KV cache
> The keys and values that the model computed for every earlier token of a request. They stay in GPU memory, so the model does not compute them again for each new token. "KV" stands for key and value, two vectors from the attention layers. [The next page](vllm-how-large-is-the-cache.md) measures how large they get.

> [!DEFINITION] Prompt phase and generation phase
> The two phases of one request. In the **prompt phase**, the model reads all prompt tokens in one pass, because they are all known. In the **generation phase**, it writes one new token per pass, because each token depends on the one before it.

Look at the bottom row of the picture. The cache grows by one slot at every step, and nobody knows when it will stop. The answer could be 5 tokens or 500. The whole paper is about this growing, unpredictable piece of memory.

### Many users at once

A server does not answer one user and then the next. Many requests run at the same time, and the server moves them forward together. At every step, it takes the requests that are running and runs one pass of the model for all of them. That group is a **batch**.

Take four requests, A to D, that arrive at different times. In step 1 only A runs. In step 2, B arrives and joins, so the batch holds 2 requests. A ends after step 5 and leaves. C runs only in steps 4 and 5, and D joins in step 6. So the batch holds 1, 2, 2, 3, 3, 2, 2 and 1 requests:

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="A grid of four requests over eight steps. Request A runs in steps 1 to 5, B in steps 2 to 7, C in steps 4 and 5, D in steps 6 to 8. The first cell of each is its prompt phase. The batch size per step is 1, 2, 2, 3, 3, 2, 2, 1."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Many users at once: each column is one pass of the model</text><text class="t-tick" x="142.0" y="54.0" text-anchor="middle">step 1</text><text class="t-tick" x="206.0" y="54.0" text-anchor="middle">step 2</text><text class="t-tick" x="270.0" y="54.0" text-anchor="middle">step 3</text><text class="t-tick" x="334.0" y="54.0" text-anchor="middle">step 4</text><text class="t-tick" x="398.0" y="54.0" text-anchor="middle">step 5</text><text class="t-tick" x="462.0" y="54.0" text-anchor="middle">step 6</text><text class="t-tick" x="526.0" y="54.0" text-anchor="middle">step 7</text><text class="t-tick" x="590.0" y="54.0" text-anchor="middle">step 8</text><text class="t-tick t-strong" x="98.0" y="86.0" text-anchor="end">request A</text><rect class="box-1" x="113.0" y="68.0" width="58.0" height="28.0" rx="6"/><text class="t-tick" x="142.0" y="86.5" text-anchor="middle">prompt</text><rect class="box-2" x="177.0" y="68.0" width="58.0" height="28.0" rx="6"/><text class="t-tick" x="206.0" y="86.5" text-anchor="middle">token</text><rect class="box-2" x="241.0" y="68.0" width="58.0" height="28.0" rx="6"/><text class="t-tick" x="270.0" y="86.5" text-anchor="middle">token</text><rect class="box-2" x="305.0" y="68.0" width="58.0" height="28.0" rx="6"/><text class="t-tick" x="334.0" y="86.5" text-anchor="middle">token</text><rect class="box-2" x="369.0" y="68.0" width="58.0" height="28.0" rx="6"/><text class="t-tick" x="398.0" y="86.5" text-anchor="middle">token</text><text class="t-muted" x="438.0" y="86.0" text-anchor="start">done</text><text class="t-tick t-strong" x="98.0" y="122.0" text-anchor="end">request B</text><rect class="box-1" x="177.0" y="104.0" width="58.0" height="28.0" rx="6"/><text class="t-tick" x="206.0" y="122.5" text-anchor="middle">prompt</text><rect class="box-2" x="241.0" y="104.0" width="58.0" height="28.0" rx="6"/><text class="t-tick" x="270.0" y="122.5" text-anchor="middle">token</text><rect class="box-2" x="305.0" y="104.0" width="58.0" height="28.0" rx="6"/><text class="t-tick" x="334.0" y="122.5" text-anchor="middle">token</text><rect class="box-2" x="369.0" y="104.0" width="58.0" height="28.0" rx="6"/><text class="t-tick" x="398.0" y="122.5" text-anchor="middle">token</text><rect class="box-2" x="433.0" y="104.0" width="58.0" height="28.0" rx="6"/><text class="t-tick" x="462.0" y="122.5" text-anchor="middle">token</text><rect class="box-2" x="497.0" y="104.0" width="58.0" height="28.0" rx="6"/><text class="t-tick" x="526.0" y="122.5" text-anchor="middle">token</text><text class="t-muted" x="566.0" y="122.0" text-anchor="start">done</text><text class="t-tick t-strong" x="98.0" y="158.0" text-anchor="end">request C</text><rect class="box-1" x="305.0" y="140.0" width="58.0" height="28.0" rx="6"/><text class="t-tick" x="334.0" y="158.5" text-anchor="middle">prompt</text><rect class="box-2" x="369.0" y="140.0" width="58.0" height="28.0" rx="6"/><text class="t-tick" x="398.0" y="158.5" text-anchor="middle">token</text><text class="t-muted" x="438.0" y="158.0" text-anchor="start">done</text><text class="t-tick t-strong" x="98.0" y="194.0" text-anchor="end">request D</text><rect class="box-1" x="433.0" y="176.0" width="58.0" height="28.0" rx="6"/><text class="t-tick" x="462.0" y="194.5" text-anchor="middle">prompt</text><rect class="box-2" x="497.0" y="176.0" width="58.0" height="28.0" rx="6"/><text class="t-tick" x="526.0" y="194.5" text-anchor="middle">token</text><rect class="box-2" x="561.0" y="176.0" width="58.0" height="28.0" rx="6"/><text class="t-tick" x="590.0" y="194.5" text-anchor="middle">token</text><text class="t-muted" x="630.0" y="194.0" text-anchor="start">done</text><text class="t-tick t-strong" x="98.0" y="234.0" text-anchor="end">batch size</text><text class="t-val" x="142.0" y="234.0" text-anchor="middle">1</text><text class="t-val" x="206.0" y="234.0" text-anchor="middle">2</text><text class="t-val" x="270.0" y="234.0" text-anchor="middle">2</text><text class="t-val" x="334.0" y="234.0" text-anchor="middle">3</text><text class="t-val" x="398.0" y="234.0" text-anchor="middle">3</text><text class="t-val" x="462.0" y="234.0" text-anchor="middle">2</text><text class="t-val" x="526.0" y="234.0" text-anchor="middle">2</text><text class="t-val" x="590.0" y="234.0" text-anchor="middle">1</text><text class="t-tick" x="20.0" y="270.0" text-anchor="start">All requests in one column share one read of the weights. A request joins when it arrives</text><text class="t-tick" x="20.0" y="288.0" text-anchor="start">and leaves when it writes its end token, so the batch changes at every step.</text></svg><figcaption>Four requests over eight passes of the model. Each request starts with its prompt phase, then writes one token per pass. Requests join when they arrive and leave when they finish, so the batch size changes from step to step.</figcaption></figure>

> [!NOTE] Batching at every step
> Batching is older than language models. In training, a GPU always processes many images or sentences in one pass. Text generation adds a problem: requests end at different times. Earlier servers formed a batch and kept it until every request in it was done. A short request finished early and its place stayed idle, while new requests waited outside.
>
> Orca (OSDI 2022) changed this. It schedules the batch again after every pass of the model: finished requests leave, and waiting requests join. The paper calls this **iteration-level scheduling**, and vLLM uses it too. Think of a lift that stops at every floor, against a bus that only opens its doors at the last stop.

> [!DEFINITION] Batch and batch size
> A **batch** is a group of requests that the GPU processes in the same pass. The **batch size** is how many requests are in it. A larger batch uses the GPU better, until memory runs out.

> [!DEFINITION] Throughput
> How much work a system finishes per second. Here it is requests or tokens per second. Higher throughput means each request costs less.

Now connect the two pictures. Every request in the batch holds its own KV cache in GPU memory, for as long as it runs. A request can join the batch only if its cache fits. So as long as memory is the tighter limit, it sets the batch size, and the batch size sets the throughput.

## The abstract {§Abstract}

> [!PAPER] · Abstract
> [![The first sentences of the abstract, with requires batching sufficiently many requests at a time, is huge and grows and shrinks dynamically, and fragmentation and redundant duplication, limiting the batch size highlighted](/img/papers/vllm/p1-abstract-1.png)](/img/papers/vllm/p1-abstract-1.png)
>
> **What it says:** high throughput "requires batching sufficiently many requests at a time". But the key-value cache of each request "is huge and grows and shrinks dynamically", and when it is managed badly, memory is wasted by "fragmentation and redundant duplication, limiting the batch size".
>
> **What it means:**
>
> Think of a bus. Driving the bus costs about the same with one passenger or with forty. A GPU that serves a language model is the same. One step of the model costs almost the same for one request or for many. So the system wants to run many requests together, in one batch.
>
> The seats on this bus are memory. Each request needs space for its KV cache. The cache is large, and it grows with every token. Nobody knows in advance how long the answer will be. If the system books seats badly, the bus leaves half empty, and fewer requests run together.
>
> The abstract names two ways to book seats badly. **Fragmentation** means free memory that is cut into pieces nobody can use. **Redundant duplication** means two copies of the same data, where one copy shared by both would do.

> [!PAPER] · Abstract
> [![The middle of the abstract, with inspired by the classical virtual memory and paging techniques in operating systems, near-zero waste in KV cache memory, and flexible sharing of KV cache within and across requests highlighted](/img/papers/vllm/p1-abstract-2.png)](/img/papers/vllm/p1-abstract-2.png)
>
> **What it says:** the paper proposes PagedAttention, an attention algorithm "inspired by the classical virtual memory and paging techniques in operating systems". On top of it, vLLM achieves "near-zero waste in KV cache memory" and "flexible sharing of KV cache within and across requests".
>
> **What it means:**
>
> Your laptop runs a browser, an editor and a music player at the same time. Each program thinks it owns one long, unbroken stretch of memory. In fact, the operating system has cut the real memory into small pages of equal size and scattered each program's pages wherever there was room. A table per program records where each page really is. This trick is **virtual memory with paging**, and it is the reason that a program wastes little more than the ends of its last pages.
>
> PagedAttention does the same with the KV cache. The cache of a request is cut into small **blocks** of a fixed number of tokens. The blocks can sit anywhere in GPU memory, and a table per request records where. A request gets a new block only when it needs one. So the waste per request is at most the unused part of its last block: this is "near-zero waste".
>
> Blocks also make sharing easy. If two answers start from the same prompt, both tables can point to the same blocks of that prompt. One copy serves both. That is the "sharing within and across requests".

> [!DEFINITION] Virtual memory and paging
> A method of operating systems. Memory is cut into **pages** of a fixed size, often 4 KB. Each program sees its own unbroken address space, and a **page table** maps each of its pages to a real place in memory. Pages that sit next to each other for the program can be far apart in reality. [Paging](vllm-paging.md) builds it step by step.

> [!PAPER] · Abstract
> [![The end of the abstract, with by 2-4× with the same level of latency, and longer sequences, larger models, and more complex decoding algorithms highlighted](/img/papers/vllm/p1-abstract-3.png)](/img/papers/vllm/p1-abstract-3.png)
>
> **What it says:** vLLM improves the throughput of popular LLMs "by 2-4× with the same level of latency" compared with FasterTransformer and Orca. The gain is larger with "longer sequences, larger models, and more complex decoding algorithms".
>
> **What it means:**
>
> Throughput alone is easy to raise: make every user wait longer, and the GPU can collect huge batches. The claim is fair only because of the second half, "with the same level of latency". On average, users wait about as long as before, and the same GPU serves two to four times as many of them.
>
> The three conditions tell you where the gain comes from. Longer sequences mean larger caches, so wasted memory hurts more. Larger models leave less room for the cache. Complex decoding, such as several answers to one prompt, gives more chances to share. In each case memory is the tighter limit, so better memory management helps more.

> [!DEFINITION] Latency
> How long one user waits for an answer. The paper measures **normalized latency**: the time of a request divided by the number of tokens in its answer, in seconds per token.

> [!DEFINITION] FasterTransformer and Orca
> The two systems that the paper compares with. **FasterTransformer** is NVIDIA's fast inference library. **Orca** (OSDI 2022) has a better way to form batches. Orca's code was not public, so the authors built their own version, in three variants that reserve memory in different ways. [The Baselines](vllm-baselines-and-simulator.md) describes them.

> [!NOTE] How serving systems are compared
> A fair test works like a shop on a busy day. Requests arrive at a fixed rate, say a few per second, and the test measures the normalized latency of each one. At a low rate, latency stays flat, because the server keeps up. At some rate the server falls behind, a queue forms, and latency shoots up.
>
> The highest rate a system can serve before that jump is its throughput. So "2-4× with the same level of latency" means that vLLM's jump comes at a rate two to four times higher. [Latency Against Load](vllm-latency-against-load.md) reads these curves for the three OPT models.

## Why serving is expensive {§1}

> [!PAPER] · §1
> [![The first paragraph of the introduction, with very expensive, 10× more expensive than a traditional keyword query, and increasing the throughput highlighted](/img/papers/vllm/p1-intro-cost.png)](/img/papers/vllm/p1-intro-cost.png)
>
> **What it says:** running LLM applications "is very expensive", and one LLM request can be "10× more expensive than a traditional keyword query". So "increasing the throughput", and with it reducing the cost per request, matters more and more.
>
> **What it means:**
>
> A web search looks up an index that was built in advance. An LLM request runs billions of multiplications for every word of the answer. The 10× estimate comes from a news report that the paper cites, not from the authors' own measurement.
>
> The paper's goal follows from this. You cannot make the model smaller without changing its answers. You can serve more requests per GPU. Every gain in throughput is a direct cut in the cost of each request.

## Figure 1: where the memory goes {§Figure 1}

> [!PAPER] · Figure 1
> [![Figure 1 of the paper: left, the memory of a 40 GB A100 split into parameters (26 GB, 65%), KV cache (more than 30%) and others; right, memory usage and throughput against batch size for existing systems and vLLM](/img/papers/vllm/p1-figure1.png)](/img/papers/vllm/p1-figure1.png)
>
> **What it says:** the parameters of a 13B model "persist in GPU memory throughout serving". The memory for the KV cache "is (de)allocated per serving request". On the right, vLLM "smooths out the rapid growth" of KV cache memory, "leading to a notable boost in serving throughput".
>
> **What it means:**
>
> The left picture is a budget. A GPU with 40 GB holds a model of 13 billion parameters. The parameters take 26 GB, 65% of the card, and they never move. A small part, "Others", holds short-lived data of the computation. Everything else, a bit over 30%, is for the KV cache of the requests. That slice is the only part a serving system can manage, so it decides how many requests run together.
>
> The right picture has two panels that share one x-axis, the batch size. The top panel shows memory. With existing systems (orange), memory climbs steeply and hits the 40 GB ceiling at a batch of about 8 requests. With vLLM (blue), each request takes much less memory, so the line climbs slowly and reaches the ceiling at about 38. The bottom panel shows what that buys. Throughput rises with the batch size, so the system that fits 38 requests gets far more tokens per second than the one that fits 8.
>
> The figure states the whole paper in one picture. The model and the GPU are the same. Only the memory per request changes, and throughput follows it.

> [!DEFINITION] GPU memory
> The memory on the graphics card, separate from the computer's main memory. The NVIDIA A100 in the paper has 40 GB or 80 GB. The model weights and the KV cache must both sit in it during serving, because reading from main memory is far too slow.

> [!DEFINITION] FP16
> A way to store each number in 16 bits, which is 2 bytes. Models are usually served in FP16, so a model of 13 billion parameters needs 13 billion times 2 bytes, which is 26 GB.

> [!TIP] Try it yourself
> A model of 13 billion parameters in FP16 runs on a card with 80 GB. Each running request needs 1.5 GB of cache. How many requests fit, if we ignore the small rest?

<details><summary>The answer</summary>

The weights take 13 billion × 2 bytes = 26 GB. So 80 − 26 = 54 GB are left. That is room for 54 / 1.5 = 36 requests.

</details>

> [!TAKEAWAYS] Key takeaways
> - **A server runs one pass of the model for all running requests together.** Requests join and leave this batch after every step.
> - **Each running request keeps a KV cache in GPU memory.** It grows by one slot for each new token, and nobody knows when it stops.
> - **Memory sets the batch size, and the batch size sets the throughput.** On a 40 GB card, a 13B model takes 26 GB (65%), and only a bit over 30% is left for the caches.
> - **The claim of the paper:** 2 to 4 times the throughput of FasterTransformer and Orca at the same latency, with the same model.

## Check yourself

<details><summary>Why does a larger batch give more tokens per second?</summary>

One step costs almost the same for one request or for many. With more requests, each step writes more tokens.

</details>

<details><summary>Why is "with the same level of latency" an important part of the claim?</summary>

Any server can collect huge batches if users wait longer. The gain counts only if each user waits about as long as before.

</details>

<details><summary>Which part of the GPU memory can a serving system manage?</summary>

The KV cache. The weights are fixed, and the short-lived data of the computation is small.

</details>

The cache decides everything here, so how large is it, and why do we need it at all? [How Large Is the KV Cache?](vllm-how-large-is-the-cache.md) measures it on a real model.

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

