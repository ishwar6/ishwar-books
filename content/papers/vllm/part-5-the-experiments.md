---
title: "The Experiments: How to Test a Server"
description: "A load test sends requests faster and faster and watches how long users wait. We meet the three servers, the two sets of requests and the one number of the paper: seconds of waiting for each token of the answer."
part: 5.1
covers: "§6.1, Table 1, Figure 11, normalized latency"
date: 2026-10-24
tags: [llm-serving, inference, benchmarks, throughput, kv-cache]
---

A restaurant says that it can serve 200 guests in an evening. Is that good? It depends on when they come, what they order, and how long they have to wait. One number without the others says little.

The paper says that vLLM serves 2 to 4 times more requests than the systems before it. Before we believe it, we need to know how such a number is measured. This page reads the setup of the paper's tests and works the one measure behind every plot.

One term first: the **KV cache** of a request is its stored keys and values, one **slot** for each token.

A test treats the whole system as one machine: requests go in on the left, answers come out, and a stopwatch measures each request. The map below is the paper's Figure 4, redrawn. The highlighted scheduler, with its KV cache manager, is the piece that changes from one system to the next.

<figure class="fig"><svg viewBox="0 0 720 380" role="img" aria-label="The vLLM architecture as a map. Requests on the left go to a scheduler in the centre, which holds the KV cache manager with block tables and GPU and CPU block allocators. The scheduler is highlighted. On the right are workers 0 to N-1, each with a cache engine and a model shard. A band at the bottom says what the tests measure from outside."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">You are here: Part 5 tests the whole system from the outside</text><rect class="box" x="20.0" y="120.0" width="130.0" height="120.0" rx="10"/><text class="t-note" x="85.0" y="146.0" text-anchor="middle">Requests</text><text class="t-tick" x="85.0" y="170.0" text-anchor="middle">prompt lengths</text><text class="t-tick" x="85.0" y="188.0" text-anchor="middle">from ShareGPT</text><text class="t-tick" x="85.0" y="206.0" text-anchor="middle">or Alpaca, at</text><text class="t-tick" x="85.0" y="224.0" text-anchor="middle">random times</text><rect class="box-on" x="190.0" y="60.0" width="270.0" height="250.0" rx="12"/><text class="t-note" x="325.0" y="84.0" text-anchor="middle">Scheduler</text><text class="t-tick" x="325.0" y="102.0" text-anchor="middle">what the baselines replace</text><rect class="box" x="210.0" y="116.0" width="230.0" height="178.0" rx="10"/><text class="t-note" x="325.0" y="138.0" text-anchor="middle">KV cache manager</text><rect class="box-1" x="226.0" y="152.0" width="198.0" height="34.0" rx="6"/><text class="t-tick" x="325.0" y="174.0" text-anchor="middle">Block tables</text><rect class="box-1" x="226.0" y="198.0" width="198.0" height="34.0" rx="6"/><text class="t-tick" x="325.0" y="220.0" text-anchor="middle">GPU block allocator</text><rect class="box-1" x="226.0" y="244.0" width="198.0" height="34.0" rx="6"/><text class="t-tick" x="325.0" y="266.0" text-anchor="middle">CPU block allocator</text><rect class="box" x="510.0" y="60.0" width="190.0" height="74.0" rx="10"/><text class="t-note" x="522.0" y="80.0" text-anchor="start">Worker 0</text><rect class="box-2" x="522.0" y="92.0" width="80.0" height="30.0" rx="6"/><text class="t-tick" x="562.0" y="112.0" text-anchor="middle">Cache engine</text><rect class="box-3" x="610.0" y="92.0" width="80.0" height="30.0" rx="6"/><text class="t-tick" x="650.0" y="112.0" text-anchor="middle">Model shard</text><rect class="box" x="510.0" y="146.0" width="190.0" height="74.0" rx="10"/><text class="t-note" x="522.0" y="166.0" text-anchor="start">Worker 1</text><rect class="box-2" x="522.0" y="178.0" width="80.0" height="30.0" rx="6"/><text class="t-tick" x="562.0" y="198.0" text-anchor="middle">Cache engine</text><rect class="box-3" x="610.0" y="178.0" width="80.0" height="30.0" rx="6"/><text class="t-tick" x="650.0" y="198.0" text-anchor="middle">Model shard</text><rect class="box" x="510.0" y="232.0" width="190.0" height="74.0" rx="10"/><text class="t-note" x="522.0" y="252.0" text-anchor="start">Worker N-1</text><rect class="box-2" x="522.0" y="264.0" width="80.0" height="30.0" rx="6"/><text class="t-tick" x="562.0" y="284.0" text-anchor="middle">Cache engine</text><rect class="box-3" x="610.0" y="264.0" width="80.0" height="30.0" rx="6"/><text class="t-tick" x="650.0" y="284.0" text-anchor="middle">Model shard</text><line class="path" x1="150.0" y1="180.0" x2="188.0" y2="180.0" marker-end="url(#ah-on)"/><line class="edge" x1="460.0" y1="150.0" x2="508.0" y2="97.0" marker-end="url(#ah)"/><line class="edge" x1="460.0" y1="185.0" x2="508.0" y2="183.0" marker-end="url(#ah)"/><line class="edge" x1="460.0" y1="220.0" x2="508.0" y2="269.0" marker-end="url(#ah)"/><rect class="box-ghost" x="20.0" y="328.0" width="680.0" height="40.0" rx="8"/><text class="t-tick" x="360.0" y="353.0" text-anchor="middle">Measured outside: request rate in (requests per second), and for each request: time in the system / tokens written</text></svg><figcaption>The vLLM architecture, redrawn from the paper's Figure 4 as a map. The test measures it from the outside. The baselines run the same models on the same GPUs, with their own way to schedule requests and manage memory. FasterTransformer also has its own GPU code.</figcaption></figure>

## How a serving system is tested

Before we read the paper's tests, we need the shape of any serving test. It is the same for a web server, a database or a language model.

> [!NOTE] A load test
> A program called a **load generator** plays thousands of users. It sends requests at a set pace and records when each answer comes back. Then it raises the pace and repeats.
>
> Think of testing a restaurant kitchen. You send in diners at one table a minute, then two, then three. At each pace you note how long a diner waits for the food. At some pace the kitchen cannot keep up, and the waits explode. That pace is the kitchen's capacity.

A serving test has three inputs. The first is the **requests**: for us, a prompt length and an answer length each. The second is the **arrival times**: when each request reaches the server. The third is the **server** itself, the system under test. The test keeps the first two fixed and swaps the third.

The test then reads two kinds of numbers. One is how much work the server finishes per second. The other is how long each user waits. The next two boxes name them.

> [!DEFINITION] Throughput
> The work a server finishes per second: requests per second, or tokens per second. Say a server finishes 3 requests of 100 tokens each in 2 seconds. Its throughput is 1.5 requests per second, or 150 tokens per second.

> [!DEFINITION] Latency
> The time from the moment a request arrives to the moment its last token is written. It includes the time the request waits in the queue before the server starts on it.

A good server has both: high throughput and low latency. The two pull against each other. A server can raise its throughput by packing more requests into each step, but each request then waits longer. So the paper does not report one number. It reports a curve: latency at each request rate.

## The test bench {§6.1}

> [!PAPER] · §6.1 · page 10
> [![The paragraph on model and server configurations, with 13B, 66B, and 175B parameters, LLaMA with 13B parameters and NVIDIA A100 highlighted](/img/papers/vllm/p5-setup.png)](/img/papers/vllm/p5-setup.png)
> [![Table 1 of the paper: for 13B, 66B and 175B models, the GPUs, total GPU memory, parameter size, memory for KV cache and maximum number of KV cache slots, with the last two rows highlighted](/img/papers/vllm/p5-table1.png)](/img/papers/vllm/p5-table1.png)
>
> **What it says:** the tests use OPT models with "13B, 66B, and 175B parameters" and LLaMA with "13B parameters", on "NVIDIA A100" GPUs in the cloud. Table 1 gives each server's memory for the KV cache (12 GB, 21 GB and 264 GB) and the number of KV cache slots (15.7K, 9.7K and 60.1K).
>
> **What it means:**
>
> Three servers, from one GPU to eight, because [a large model needs several cards](vllm-one-model-on-many-gpus.md). The last row of the table matters most here. A slot holds the keys and values of one token. The 13B server has room for 15.7 thousand tokens of cache, all requests together, and every scheduler in this test fights over those slots.

> [!DEFINITION] KV cache slot
> Room for the keys and values of one token, in every layer of the model. For OPT-13B one slot is 800 KB. A server with 15.7K slots can keep 15.7 thousand tokens in memory at once, shared among all its running requests.

Table 1 is a division: the memory for the KV cache over the [size of one slot](vllm-how-large-is-the-cache.md). A tiny case first. If one slot were 1 MB and the cache had 10 MB, there would be 10 slots. We check the real table with the real model configurations. The function gives the bytes of one slot; look at the last two columns of the output, ours and the paper's:

```python
def kv_bytes_per_token(layers, hidden, bytes_per_value=2):
    """A key and a value (2) of `hidden` numbers in every layer, 2 bytes each in FP16."""
    return 2 * layers * hidden * bytes_per_value
```

```text
== 1. Table 1: KV cache slots = memory for the KV cache / KV cache of one token
model     layers hidden  KB/token KV memory slots (GiB)  Table 1
OPT-13B       40   5120       800     12 GB      15,729    15.7K
OPT-66B       64   9216     2,304     21 GB       9,557     9.7K
OPT-175B      96  12288     4,608    264 GB      60,075    60.1K
our simulated server: 15,728 slots (OPT-13B on one A100); with 2048-token requests that is 7.68 requests
the same 15,728 slots of OPT-125M take 580 MB, so a laptop can hold them
```

Two rows match exactly once we read "GB" as binary gigabytes (GiB, $$2^{30}$$ bytes). For OPT-66B we get 9,557 slots, a little under the table's 9.7K; the table probably rounds the memory. The first row is the server of all our simulations: 15,728 slots. Only 7.68 requests of the full 2,048 tokens fit in it.

## The workloads {§6.1}

> [!PAPER] · §6.1 · page 10
> [![The workloads paragraph, with input and output lengths to synthesize client requests, 8.4x longer input prompts and 5.8x longer outputs, and Poisson distribution highlighted](/img/papers/vllm/p5-workloads.png)](/img/papers/vllm/p5-workloads.png)
> [![Figure 11 of the paper: histograms of input and output lengths for ShareGPT, with means 161.31 and 337.99, and for Alpaca, with means 19.31 and 58.45](/img/papers/vllm/p5-figure11.png)](/img/papers/vllm/p5-figure11.png)
>
> **What it says:** the workloads come from two datasets, ShareGPT and Alpaca. The authors use only their "input and output lengths to synthesize client requests". ShareGPT has "8.4× longer input prompts and 5.8× longer outputs" than Alpaca. Arrival times follow a "Poisson distribution" at different request rates.
>
> **What it means:**
>
> A serving test needs two things: how long each request is, and when it arrives. In these tests, the words of a request do not matter to memory, only its lengths do.
>
> ShareGPT is a set of real conversations that users shared from a chat service, with long prompts and long answers. Alpaca is a set of short instructions with short answers. The two datasets are the two ends of the scale. Short requests need few slots, so many fit at once. But a system that books 2,048 slots for each one wastes even more on them.

Neither dataset says when a request was sent. So the paper has to make up the arrival times.

> [!DEFINITION] Request rate
> How many requests arrive per second, on average. A rate of 2 means 7,200 requests in an hour, but not one every half second exactly.

> [!DEFINITION] Poisson arrivals
> Each request comes at a random moment, independent of all the others, like customers walking into a shop. The gap between two arrivals follows an exponential distribution: many short gaps, a few long ones. Only the average rate is fixed.

The picture shows the difference. Both rows have the same average rate of 1 request per second. The top row is a metronome. The bottom row is one random draw of Poisson arrivals, from the same generator our simulator uses.

<figure class="fig"><svg viewBox="0 0 720 230" role="img" aria-label="Two timelines of arrivals. On the top line a request comes exactly every second. On the bottom line, drawn at random with the same average, requests come in clumps with long gaps between them."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Thirty seconds of arrivals at an average of 1 request per second</text><text class="t-note" x="108.0" y="76.0" text-anchor="end">every second</text><line class="axis" x1="120" y1="72" x2="690" y2="72"/><g class="mark"><title>every second: 1.00 s</title><circle class="s3 ring" cx="139.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 2.00 s</title><circle class="s3 ring" cx="158.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 3.00 s</title><circle class="s3 ring" cx="177.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 4.00 s</title><circle class="s3 ring" cx="196.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 5.00 s</title><circle class="s3 ring" cx="215.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 6.00 s</title><circle class="s3 ring" cx="234.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 7.00 s</title><circle class="s3 ring" cx="253.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 8.00 s</title><circle class="s3 ring" cx="272.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 9.00 s</title><circle class="s3 ring" cx="291.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 10.00 s</title><circle class="s3 ring" cx="310.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 11.00 s</title><circle class="s3 ring" cx="329.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 12.00 s</title><circle class="s3 ring" cx="348.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 13.00 s</title><circle class="s3 ring" cx="367.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 14.00 s</title><circle class="s3 ring" cx="386.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 15.00 s</title><circle class="s3 ring" cx="405.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 16.00 s</title><circle class="s3 ring" cx="424.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 17.00 s</title><circle class="s3 ring" cx="443.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 18.00 s</title><circle class="s3 ring" cx="462.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 19.00 s</title><circle class="s3 ring" cx="481.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 20.00 s</title><circle class="s3 ring" cx="500.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 21.00 s</title><circle class="s3 ring" cx="519.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 22.00 s</title><circle class="s3 ring" cx="538.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 23.00 s</title><circle class="s3 ring" cx="557.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 24.00 s</title><circle class="s3 ring" cx="576.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 25.00 s</title><circle class="s3 ring" cx="595.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 26.00 s</title><circle class="s3 ring" cx="614.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 27.00 s</title><circle class="s3 ring" cx="633.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 28.00 s</title><circle class="s3 ring" cx="652.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 29.00 s</title><circle class="s3 ring" cx="671.0" cy="72.0" r="5"/></g><g class="mark"><title>every second: 30.00 s</title><circle class="s3 ring" cx="690.0" cy="72.0" r="5"/></g><text class="t-tick" x="108.0" y="92.0" text-anchor="end">30 arrivals</text><text class="t-note" x="108.0" y="146.0" text-anchor="end">Poisson</text><line class="axis" x1="120" y1="142" x2="690" y2="142"/><g class="mark"><title>Poisson: 3.12 s</title><circle class="s1 ring" cx="179.4" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 6.08 s</title><circle class="s1 ring" cx="235.5" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 6.14 s</title><circle class="s1 ring" cx="236.6" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 6.22 s</title><circle class="s1 ring" cx="238.3" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 8.03 s</title><circle class="s1 ring" cx="272.6" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 9.36 s</title><circle class="s1 ring" cx="297.9" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 10.47 s</title><circle class="s1 ring" cx="318.9" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 10.84 s</title><circle class="s1 ring" cx="325.9" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 11.77 s</title><circle class="s1 ring" cx="343.6" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 12.70 s</title><circle class="s1 ring" cx="361.3" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 13.57 s</title><circle class="s1 ring" cx="377.9" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 13.74 s</title><circle class="s1 ring" cx="381.1" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 14.31 s</title><circle class="s1 ring" cx="391.9" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 14.81 s</title><circle class="s1 ring" cx="401.4" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 16.09 s</title><circle class="s1 ring" cx="425.7" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 21.35 s</title><circle class="s1 ring" cx="525.7" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 24.34 s</title><circle class="s1 ring" cx="582.4" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 25.12 s</title><circle class="s1 ring" cx="597.4" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 25.71 s</title><circle class="s1 ring" cx="608.5" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 26.02 s</title><circle class="s1 ring" cx="614.5" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 26.06 s</title><circle class="s1 ring" cx="615.2" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 26.09 s</title><circle class="s1 ring" cx="615.7" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 26.71 s</title><circle class="s1 ring" cx="627.6" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 27.10 s</title><circle class="s1 ring" cx="634.9" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 27.58 s</title><circle class="s1 ring" cx="643.9" cy="142.0" r="5"/></g><g class="mark"><title>Poisson: 29.80 s</title><circle class="s1 ring" cx="686.2" cy="142.0" r="5"/></g><text class="t-tick" x="108.0" y="162.0" text-anchor="end">26 arrivals</text><line class="drop" x1="425.7" y1="126" x2="525.7" y2="126"/><text class="t-tick" x="475.7" y="120.0" text-anchor="middle">a gap of 5.3 s</text><text class="t-tick" x="615.2" y="168.0" text-anchor="middle">3 within 0.06 s</text><text class="t-tick" x="120.0" y="196.0" text-anchor="middle">0</text><text class="t-tick" x="215.0" y="196.0" text-anchor="middle">5</text><text class="t-tick" x="310.0" y="196.0" text-anchor="middle">10</text><text class="t-tick" x="405.0" y="196.0" text-anchor="middle">15</text><text class="t-tick" x="500.0" y="196.0" text-anchor="middle">20</text><text class="t-tick" x="595.0" y="196.0" text-anchor="middle">25</text><text class="t-tick" x="690.0" y="196.0" text-anchor="middle">30</text><text class="t-tick" x="405.0" y="218.0" text-anchor="middle">time (seconds)</text></svg><figcaption>Regular arrivals against Poisson arrivals at the same average rate. The random row has clumps, three requests in less than a tenth of a second, and long quiet gaps. A server must absorb the clumps, so random arrivals are harder to serve than regular ones.</figcaption></figure>

```text
== 2. Figure 11: prompt and output lengths (OPT tokenizer)
dataset   requests mean prompt mean output paper prompt paper output
ShareGPT      4000       148.0       294.3       161.31       337.99
Alpaca        4000        18.2        59.1        19.31        58.45
ShareGPT / Alpaca: prompts 8.1x longer, outputs 5.0x longer (paper: 8.4x and 5.8x)
```

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="Two histograms. ShareGPT has long prompts and long answers that spread out to 2,000 tokens. Alpaca prompts and answers are short and packed near zero."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Prompt and output lengths of our requests (OPT tokenizer)</text><line class="l1" x1="540" y1="20" x2="558" y2="20"/><rect class="s1" x="545.5" y="16.5" width="7" height="7" rx="1"/><text class="t-tick" x="564.0" y="24.0" text-anchor="start">prompt</text><line class="l2" x1="637.2" y1="20" x2="655.2" y2="20"/><rect class="s2" x="642.7" y="16.5" width="7" height="7" rx="1"/><text class="t-tick" x="661.2" y="24.0" text-anchor="start">output</text><text class="t-tick t-strong" x="60.0" y="52.0" text-anchor="start">ShareGPT: mean prompt 148, mean output 294 tokens</text><rect class="s1" x="60.0" y="60.0" width="3.1" height="170.0"/><rect class="s2" x="63.6" y="194.0" width="3.1" height="36.0"/><rect class="s1" x="67.2" y="196.9" width="3.1" height="33.1"/><rect class="s2" x="70.9" y="205.6" width="3.1" height="24.4"/><rect class="s1" x="74.5" y="215.7" width="3.1" height="14.3"/><rect class="s2" x="78.1" y="203.8" width="3.1" height="26.2"/><rect class="s1" x="81.8" y="219.9" width="3.1" height="10.1"/><rect class="s2" x="85.4" y="205.7" width="3.1" height="24.3"/><rect class="s1" x="89.0" y="223.6" width="3.1" height="6.4"/><rect class="s2" x="92.6" y="203.5" width="3.1" height="26.5"/><rect class="s1" x="96.2" y="225.9" width="3.1" height="4.1"/><rect class="s2" x="99.9" y="204.6" width="3.1" height="25.4"/><rect class="s1" x="103.5" y="224.9" width="3.1" height="5.1"/><rect class="s2" x="107.1" y="207.1" width="3.1" height="22.9"/><rect class="s1" x="110.8" y="225.9" width="3.1" height="4.1"/><rect class="s2" x="114.4" y="208.0" width="3.1" height="22.0"/><rect class="s1" x="118.0" y="227.4" width="3.1" height="2.6"/><rect class="s2" x="121.6" y="216.2" width="3.1" height="13.8"/><rect class="s1" x="125.2" y="227.6" width="3.1" height="2.4"/><rect class="s2" x="128.9" y="218.2" width="3.1" height="11.8"/><rect class="s1" x="132.5" y="227.3" width="3.1" height="2.7"/><rect class="s2" x="136.1" y="220.7" width="3.1" height="9.3"/><rect class="s1" x="139.8" y="228.3" width="3.1" height="1.7"/><rect class="s2" x="143.4" y="223.4" width="3.1" height="6.6"/><rect class="s1" x="147.0" y="228.3" width="3.1" height="1.7"/><rect class="s2" x="150.6" y="225.5" width="3.1" height="4.5"/><rect class="s1" x="154.2" y="227.9" width="3.1" height="2.1"/><rect class="s2" x="157.9" y="226.6" width="3.1" height="3.4"/><rect class="s1" x="161.5" y="228.9" width="3.1" height="1.1"/><rect class="s2" x="165.1" y="226.3" width="3.1" height="3.7"/><rect class="s1" x="168.8" y="228.7" width="3.1" height="1.3"/><rect class="s2" x="172.4" y="225.0" width="3.1" height="5.0"/><rect class="s1" x="176.0" y="228.6" width="3.1" height="1.4"/><rect class="s2" x="179.6" y="226.5" width="3.1" height="3.5"/><rect class="s1" x="183.2" y="229.1" width="3.1" height="0.9"/><rect class="s2" x="186.9" y="228.4" width="3.1" height="1.6"/><rect class="s1" x="190.5" y="229.0" width="3.1" height="1.0"/><rect class="s2" x="194.1" y="229.1" width="3.1" height="0.9"/><rect class="s1" x="197.8" y="229.0" width="3.1" height="1.0"/><rect class="s2" x="201.4" y="229.1" width="3.1" height="0.9"/><rect class="s1" x="205.0" y="229.2" width="3.1" height="0.8"/><rect class="s2" x="208.6" y="229.0" width="3.1" height="1.0"/><rect class="s1" x="212.2" y="228.8" width="3.1" height="1.2"/><rect class="s2" x="215.9" y="229.5" width="3.1" height="0.5"/><rect class="s1" x="219.5" y="229.0" width="3.1" height="1.0"/><rect class="s2" x="223.1" y="229.7" width="3.1" height="0.3"/><rect class="s1" x="226.8" y="229.4" width="3.1" height="0.6"/><rect class="s2" x="230.4" y="229.7" width="3.1" height="0.3"/><rect class="s1" x="234.0" y="229.1" width="3.1" height="0.9"/><rect class="s2" x="237.6" y="229.6" width="3.1" height="0.4"/><rect class="s1" x="241.2" y="229.6" width="3.1" height="0.4"/><rect class="s2" x="244.9" y="229.4" width="3.1" height="0.6"/><rect class="s1" x="248.5" y="229.7" width="3.1" height="0.3"/><rect class="s2" x="252.1" y="229.6" width="3.1" height="0.4"/><rect class="s1" x="255.8" y="229.7" width="3.1" height="0.3"/><rect class="s2" x="259.4" y="229.9" width="3.1" height="0.1"/><rect class="s1" x="263.0" y="229.5" width="3.1" height="0.5"/><rect class="s2" x="266.6" y="229.9" width="3.1" height="0.1"/><rect class="s1" x="270.2" y="229.4" width="3.1" height="0.6"/><rect class="s2" x="273.9" y="229.9" width="3.1" height="0.1"/><rect class="s1" x="277.5" y="229.4" width="3.1" height="0.6"/><rect class="s2" x="281.1" y="229.9" width="3.1" height="0.1"/><rect class="s1" x="284.8" y="229.8" width="3.1" height="0.2"/><rect class="s2" x="288.4" y="229.9" width="3.1" height="0.1"/><rect class="s1" x="292.0" y="229.4" width="3.1" height="0.6"/><rect class="s2" x="295.6" y="229.9" width="3.1" height="0.1"/><rect class="s1" x="299.2" y="229.7" width="3.1" height="0.3"/><rect class="s2" x="302.9" y="229.9" width="3.1" height="0.1"/><rect class="s1" x="306.5" y="229.7" width="3.1" height="0.3"/><rect class="s1" x="313.8" y="229.7" width="3.1" height="0.3"/><rect class="s1" x="321.0" y="229.7" width="3.1" height="0.3"/><rect class="s2" x="324.6" y="229.9" width="3.1" height="0.1"/><rect class="s1" x="328.2" y="229.7" width="3.1" height="0.3"/><rect class="s1" x="335.5" y="229.9" width="3.1" height="0.1"/><rect class="s1" x="342.8" y="229.9" width="3.1" height="0.1"/><line class="axis" x1="60" y1="230" x2="350" y2="230"/><text class="t-tick" x="60.0" y="248.0" text-anchor="middle">0</text><text class="t-tick" x="132.5" y="248.0" text-anchor="middle">500</text><text class="t-tick" x="205.0" y="248.0" text-anchor="middle">1000</text><text class="t-tick" x="277.5" y="248.0" text-anchor="middle">1500</text><text class="t-tick" x="350.0" y="248.0" text-anchor="middle">2000</text><text class="t-tick" x="205.0" y="268.0" text-anchor="middle">tokens (bins of 50)</text><text class="t-tick t-strong" x="400.0" y="52.0" text-anchor="start">Alpaca: mean prompt 18, mean output 59 tokens</text><rect class="s1" x="400.0" y="60.0" width="3.1" height="170.0"/><rect class="s2" x="403.6" y="137.2" width="3.1" height="92.8"/><rect class="s1" x="407.2" y="225.1" width="3.1" height="4.9"/><rect class="s2" x="410.9" y="180.1" width="3.1" height="49.9"/><rect class="s1" x="414.5" y="229.5" width="3.1" height="0.5"/><rect class="s2" x="418.1" y="208.6" width="3.1" height="21.4"/><rect class="s1" x="421.8" y="230.0" width="3.1" height="0.0"/><rect class="s2" x="425.4" y="224.5" width="3.1" height="5.5"/><rect class="s2" x="432.6" y="227.1" width="3.1" height="2.9"/><rect class="s2" x="439.9" y="228.7" width="3.1" height="1.3"/><rect class="s2" x="447.1" y="229.5" width="3.1" height="0.5"/><rect class="s2" x="454.4" y="229.5" width="3.1" height="0.5"/><rect class="s2" x="461.6" y="229.6" width="3.1" height="0.4"/><rect class="s2" x="468.9" y="230.0" width="3.1" height="0.0"/><rect class="s2" x="476.1" y="230.0" width="3.1" height="0.0"/><rect class="s2" x="483.4" y="230.0" width="3.1" height="0.0"/><rect class="s2" x="490.6" y="230.0" width="3.1" height="0.0"/><line class="axis" x1="400" y1="230" x2="690" y2="230"/><text class="t-tick" x="400.0" y="248.0" text-anchor="middle">0</text><text class="t-tick" x="472.5" y="248.0" text-anchor="middle">500</text><text class="t-tick" x="545.0" y="248.0" text-anchor="middle">1000</text><text class="t-tick" x="617.5" y="248.0" text-anchor="middle">1500</text><text class="t-tick" x="690.0" y="248.0" text-anchor="middle">2000</text><text class="t-tick" x="545.0" y="268.0" text-anchor="middle">tokens (bins of 50)</text></svg><figcaption>Our requests, counted with the OPT tokenizer. ShareGPT prompts and answers spread out to 2,000 tokens; Alpaca is packed near zero. Compare with the paper's Figure 11 above.</figcaption></figure>

Alpaca matches closely: 18.2 and 59.1 tokens against the paper's 19.31 and 58.45. ShareGPT is less close. Its prompts are 8.1 times longer than Alpaca's, against 8.4 in the paper, and its answers 5.0 times longer, against 5.8. Note the long tail of ShareGPT answers: nobody knows in advance which request will be one of them.

The arrival times come from a few lines of code. Each gap is drawn from an exponential distribution with a mean of one over the rate. At 2 requests per second, the mean gap is half a second. The function adds the gaps one by one to get the arrival times:

```python
def poisson(n, rate, seed):
    """Arrival times of n requests: gaps drawn from an exponential distribution with mean 1 / rate."""
    r, t, out = random.Random(seed), 0.0, []
    for _ in range(n):
        t += r.expovariate(rate); out.append(t)
    return out
```

## Normalized latency {§6.1}

> [!PAPER] · §6.1 · page 10
> [![The key metrics paragraph, with normalized latency, end-to-end latency divided by its output length, retain low normalized latency against high request rates and 1-hour traces highlighted](/img/papers/vllm/p5-metrics.png)](/img/papers/vllm/p5-metrics.png)
>
> **What it says:** the main measure is "normalized latency": each request's "end-to-end latency divided by its output length", averaged over all requests. A high-throughput system should "retain low normalized latency against high request rates". Most tests use "1-hour traces", and those with the 175B model use 15 minutes.
>
> **What it means:**
>
> A 500-token answer naturally takes longer than a 5-token answer, so plain latency would be unfair. Dividing by the output length gives seconds per token for long and short requests alike. It includes the time spent in the queue, so a crowded server shows up as a high number.
>
> The test turns one knob, the request rate, and watches this one number. It does not ask "how many tokens per second at full load", but "how much load before the users notice".

> [!DEFINITION] Normalized latency
> For one request: (time it finished minus time it arrived) divided by the number of tokens in its answer, in seconds per token. The paper reports the mean over all requests. A request that waited 4 seconds and then wrote 100 tokens in 2 seconds has a normalized latency of 6 / 100 = 0.06 s/token.

In symbols, with $$N$$ requests, arrival times $$a_i$$, finish times $$f_i$$ and output lengths $$o_i$$:

$$
\text{normalized latency} = \frac{1}{N} \sum_{i=1}^{N} \frac{f_i - a_i}{o_i}
$$

Read it from left to right. It is an average over the $$N$$ requests. Each term is $$f_i - a_i$$, the time request $$i$$ spent waiting plus running, divided by its $$o_i$$ answer tokens.

A tiny example with three requests, small enough to check by hand:

| request | arrives | finishes | answer tokens | (finish - arrive) / tokens |
|---|---|---|---|---|
| A | 0 s | 2 s | 100 | 2 / 100 = 0.02 |
| B | 1 s | 5 s | 50 | 4 / 50 = 0.08 |
| C | 1.5 s | 3.5 s | 10 | 2 / 10 = 0.20 |

The mean is $$(0.02 + 0.08 + 0.20) / 3 = 0.10$$ s/token. Request B waited in a queue, and its number is four times that of A. Request C wrote only 10 tokens, so each of its seconds weighs heavily. The short requests count as much as the long ones in the mean. All seconds divided by all tokens would give another number, $$8 / 160 = 0.05$$.

The paper says it focuses on throughput, but it plots latency. The two are linked. The throughput of a server, in the paper's sense, is the highest request rate it can take while the normalized latency stays low. A user never sees throughput. A user sees the wait for each token.

> [!NOTE] What our counts leave out
> The request lengths are real, but the requests of ShareGPT are cut in our own way. The paper does not say exactly how it did this, so the means differ a little.

> [!TIP] Try it yourself
> Request A arrives at 0 s, finishes at 3 s and has 30 tokens. Request B arrives at 1 s, finishes at 2 s and has 5 tokens. What is the normalized latency of the two together?

<details><summary>The answer</summary>

A: 3 / 30 = 0.1 seconds per token. B: 1 / 5 = 0.2. The mean is 0.15 seconds per token.

</details>

> [!TAKEAWAYS] Key takeaways
> - **A serving test** keeps the requests and their arrival times fixed and changes only the server.
> - **Table 1 is a division:** the memory for the cache over the cache of one token. OPT-13B on one A100 has 15.7K slots, so only 7 requests fit if each books 2,048.
> - **Two kinds of requests:** ShareGPT has long ones (161 and 338 tokens on average), and Alpaca has short ones (19 and 58).
> - **Random arrivals** come in clumps, so they are harder to serve than regular ones.
> - **Normalized latency** is the time from arrival to the last token, divided by the length of the answer. It includes the wait in the queue.

## Check yourself

<details><summary>Why divide the latency by the length of the answer?</summary>

A long answer takes longer in any system. Seconds per token make short and long answers comparable.

</details>

<details><summary>Why does the paper vary the request rate and not only measure full speed?</summary>

Users notice waiting. The question is how much load a server can take before the waiting grows.

</details>

<details><summary>What about a request matters to the memory?</summary>

Only its lengths: the tokens of the prompt and of the answer. The words themselves do not.

</details>

Against whom does vLLM run? [The Baselines and a Small Simulator](vllm-baselines-and-simulator.md) shows the other systems, and builds our own test.

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

