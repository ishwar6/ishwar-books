---
title: "Batching: Let Requests Come and Go"
description: "Many requests in one pass keep the GPU busy, but they arrive at different times and end at different times. We work a case with two slots by hand, then simulate 300 requests: the mean wait falls from 927 steps to 0.2."
part: 2.3
covers: "§2.3, the start of §3"
date: 2026-10-20
tags: [llm-serving, inference, kv-cache, attention, gpu-memory]
---
A minibus leaves only when it is full, and it comes back only when the last passenger is home. Whoever gets off at the first stop leaves an empty seat for the whole trip. Whoever arrives a minute late waits for hours.

Early servers ran language models like this. One pass of the model costs nearly the same for one request as for many, so a server should run many together. This group is a **batch**. But how do you keep it full when everybody arrives and leaves at a different time? And what limits it when this is solved?

## Batching, and why it is hard {§2.3}

> [!NOTE] Request-level batching
> A simple server waits a short time, collects the requests that came in, and runs them through the model as one batch. The paper's first baseline works this way. FasterTransformer has no scheduler, so the authors add one like that of NVIDIA's Triton server. It takes up to $$B$$ of the earliest requests and runs them together (§6.1). This is **request-level batching**: a batch is formed once and stays the same until it is done.

> [!PAPER] · §2.3 · page 3
> [![The paragraph on batching, with amortized across the requests in a batch, arrive at different times, queueing delays, pad the inputs and wasting highlighted](/img/papers/vllm/p2-batching.png)](/img/papers/vllm/p2-batching.png)
>
> **What it says:** batching helps because requests share the same weights, so the cost of reading the weights is "amortized across the requests in a batch". But it is hard for two reasons. Requests "arrive at different times", so a simple method causes "queueing delays". And their lengths differ, so a simple method must "pad the inputs" and outputs, "wasting" computation and memory.
>
> **What it means:**
>
> Eight requests in one step read the weights once and do eight tokens of work. The cost of the read is split eight ways.
>
> In the minibus, the empty seat is **padding**, and the wait for its return is **queueing delay**.

> [!DEFINITION] Padding
> Filler that makes items of different lengths the same length, so they fit in one rectangular table. A batch with answers of 10 and 300 tokens is padded to 300 for both. Then 290 slots of the short answer do no useful work.

> [!DEFINITION] Queueing delay
> The time a request waits before the server starts it. Users feel it as a pause before the first word appears.

> [!PAPER] · §2.3 · page 3
> [![The paragraph on fine-grained batching, with the iteration level, completed requests are removed from the batch and new ones are added, waiting for a single iteration and eliminate the need to pad highlighted](/img/papers/vllm/p2-fine-batching.png)](/img/papers/vllm/p2-fine-batching.png)
>
> **What it says:** newer methods, such as cellular batching and iteration-level scheduling, work at "the iteration level". After each step, "completed requests are removed from the batch, and new ones are added". A new request can start after waiting for "a single iteration", if there is room for it, and special GPU kernels "eliminate the need to pad".
>
> **What it means:**
>
> Here the minibus becomes a city bus. It stops after every step. Anyone who has arrived gets off, anyone who is waiting gets on, and the bus goes on. No seat stays empty for long, and nobody waits for the whole trip to end, only for a free seat.
>
> Iteration-level scheduling comes from Orca, one of the two systems that vLLM is compared with. vLLM keeps this idea and does not claim it. The paper's point is the next step: once batching is this flexible, the next thing that limits the batch is memory.

> [!DEFINITION] Iteration
> One step of the generation phase: one pass of the model that writes one new token for every request in the batch.

> [!DEFINITION] GPU kernel
> One program that runs on the GPU, started by the CPU, such as "multiply these two matrices" or "compute attention". A model step runs many kernels, one after another.

> [!NOTE] How Orca batches requests of different lengths
> Cellular batching did this first for recurrent neural networks. Orca (OSDI 2022) brought it to Transformers and called it iteration-level scheduling.
>
> One problem had to be solved. Requests in a batch have different lengths, so their attention cannot run as one rectangular matrix product. Orca's answer is **selective batching**. Every layer except attention treats each token on its own. So Orca joins the tokens of all requests for the position-wise layers, and runs attention for each request on its own. 

The vLLM system also joins all tokens in one list. Its own attention kernel then handles requests of different lengths in one call.

Before the real simulation, here is a tiny one you can check by hand. The server has two places for running requests, called slots here, and four requests come.

A needs 2 steps and B needs 5; both arrive at step 0. C needs 2 steps and arrives at step 1. D needs 3 steps and arrives at step 2.

<figure class="fig"><svg viewBox="0 0 720 340" role="img" aria-label="Two grids of two slots over eight steps. Request-level: A and B run together until B ends at step 5, so A leaves three padding steps; C and D then wait until step 5. Iteration-level: C takes A's slot at step 2 and D takes it at step 4, so the work ends one step sooner with no padding."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Four requests, two slots: who runs at each step</text><text class="t-tick t-strong" x="20.0" y="58.0" text-anchor="start">step</text><text class="t-tick t-strong" x="20.0" y="80.0" text-anchor="start">arrives</text><text class="t-tick" x="170.0" y="58.0" text-anchor="middle">0</text><text class="t-tick" x="230.0" y="58.0" text-anchor="middle">1</text><text class="t-tick" x="290.0" y="58.0" text-anchor="middle">2</text><text class="t-tick" x="350.0" y="58.0" text-anchor="middle">3</text><text class="t-tick" x="410.0" y="58.0" text-anchor="middle">4</text><text class="t-tick" x="470.0" y="58.0" text-anchor="middle">5</text><text class="t-tick" x="530.0" y="58.0" text-anchor="middle">6</text><text class="t-tick" x="590.0" y="58.0" text-anchor="middle">7</text><text class="t-on" x="170.0" y="80.0" text-anchor="middle">A, B</text><text class="t-on" x="230.0" y="80.0" text-anchor="middle">C</text><text class="t-on" x="290.0" y="80.0" text-anchor="middle">D</text><text class="t-tick t-strong" x="20.0" y="116.0" text-anchor="start">request-level</text><text class="t-tick" x="132.0" y="143.0" text-anchor="end">slot 1</text><rect class="box-ghost" x="142.0" y="124.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="202.0" y="124.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="262.0" y="124.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="322.0" y="124.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="382.0" y="124.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="442.0" y="124.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="502.0" y="124.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="562.0" y="124.0" width="56.0" height="30.0" rx="5"/><rect class="box-1" x="142.0" y="124.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="170.0" y="143.5" text-anchor="middle">A</text><rect class="box-1" x="202.0" y="124.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="230.0" y="143.5" text-anchor="middle">A</text><rect class="waste" x="262.0" y="124.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="290.0" y="143.5" text-anchor="middle">pad</text><rect class="waste" x="322.0" y="124.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="350.0" y="143.5" text-anchor="middle">pad</text><rect class="waste" x="382.0" y="124.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="410.0" y="143.5" text-anchor="middle">pad</text><rect class="box-3" x="442.0" y="124.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="470.0" y="143.5" text-anchor="middle">C</text><rect class="box-3" x="502.0" y="124.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="530.0" y="143.5" text-anchor="middle">C</text><rect class="waste" x="562.0" y="124.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="590.0" y="143.5" text-anchor="middle">pad</text><text class="t-tick" x="132.0" y="177.0" text-anchor="end">slot 2</text><rect class="box-ghost" x="142.0" y="158.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="202.0" y="158.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="262.0" y="158.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="322.0" y="158.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="382.0" y="158.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="442.0" y="158.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="502.0" y="158.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="562.0" y="158.0" width="56.0" height="30.0" rx="5"/><rect class="box-2" x="142.0" y="158.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="170.0" y="177.5" text-anchor="middle">B</text><rect class="box-2" x="202.0" y="158.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="230.0" y="177.5" text-anchor="middle">B</text><rect class="box-2" x="262.0" y="158.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="290.0" y="177.5" text-anchor="middle">B</text><rect class="box-2" x="322.0" y="158.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="350.0" y="177.5" text-anchor="middle">B</text><rect class="box-2" x="382.0" y="158.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="410.0" y="177.5" text-anchor="middle">B</text><rect class="box-4" x="442.0" y="158.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="470.0" y="177.5" text-anchor="middle">D</text><rect class="box-4" x="502.0" y="158.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="530.0" y="177.5" text-anchor="middle">D</text><rect class="box-4" x="562.0" y="158.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="590.0" y="177.5" text-anchor="middle">D</text><text class="t-tick" x="140.0" y="212.0" text-anchor="start">8 steps; 4 slot-steps of padding; C waits 4 steps, D waits 3</text><text class="t-tick t-strong" x="20.0" y="238.0" text-anchor="start">iteration-level</text><text class="t-tick" x="132.0" y="265.0" text-anchor="end">slot 1</text><rect class="box-ghost" x="142.0" y="246.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="202.0" y="246.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="262.0" y="246.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="322.0" y="246.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="382.0" y="246.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="442.0" y="246.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="502.0" y="246.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="562.0" y="246.0" width="56.0" height="30.0" rx="5"/><rect class="box-1" x="142.0" y="246.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="170.0" y="265.5" text-anchor="middle">A</text><rect class="box-1" x="202.0" y="246.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="230.0" y="265.5" text-anchor="middle">A</text><rect class="box-3" x="262.0" y="246.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="290.0" y="265.5" text-anchor="middle">C</text><rect class="box-3" x="322.0" y="246.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="350.0" y="265.5" text-anchor="middle">C</text><rect class="box-4" x="382.0" y="246.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="410.0" y="265.5" text-anchor="middle">D</text><rect class="box-4" x="442.0" y="246.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="470.0" y="265.5" text-anchor="middle">D</text><rect class="box-4" x="502.0" y="246.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="530.0" y="265.5" text-anchor="middle">D</text><text class="t-tick" x="132.0" y="299.0" text-anchor="end">slot 2</text><rect class="box-ghost" x="142.0" y="280.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="202.0" y="280.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="262.0" y="280.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="322.0" y="280.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="382.0" y="280.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="442.0" y="280.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="502.0" y="280.0" width="56.0" height="30.0" rx="5"/><rect class="box-ghost" x="562.0" y="280.0" width="56.0" height="30.0" rx="5"/><rect class="box-2" x="142.0" y="280.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="170.0" y="299.5" text-anchor="middle">B</text><rect class="box-2" x="202.0" y="280.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="230.0" y="299.5" text-anchor="middle">B</text><rect class="box-2" x="262.0" y="280.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="290.0" y="299.5" text-anchor="middle">B</text><rect class="box-2" x="322.0" y="280.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="350.0" y="299.5" text-anchor="middle">B</text><rect class="box-2" x="382.0" y="280.0" width="56.0" height="30.0" rx="5"/><text class="t-tick" x="410.0" y="299.5" text-anchor="middle">B</text><text class="t-tick" x="140.0" y="334.0" text-anchor="start">7 steps; no padding; C waits 1 step, D waits 2</text></svg><figcaption>Four requests on a server with two slots. Top: request-level batching keeps A's slot as padding until B ends, so C and D wait until step 5. Bottom: iteration-level batching gives A's slot to C at step 2 and to D at step 4, and finishes one step sooner.</figcaption></figure>

With request-level batching, A and B start together, and the batch lasts as long as B, 5 steps. A is done after 2 steps, so its slot is padding for 3 steps. C and D wait until step 5, then run as the next batch for 3 steps. That is 8 steps in all.

With iteration-level batching, A's slot goes to C at step 2, the step after A ends. When C ends, D takes the slot at step 4. There is no padding, C waits 1 step instead of 4, and the work ends at step 7. The same rules, applied to 300 real requests, give the simulation below.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_vl_seats"></div><figcaption>The example with two slots, step by step. Pink is a slot that is held but does nothing. By request, C and D wait for the whole batch. By iteration, they get a slot as soon as one is free, and the work ends at step 7 instead of 8.</figcaption></figure>

We simulate both methods with real answer lengths. We take 300 answers from the Alpaca dataset of instructions and count their tokens with the OPT tokenizer. One request arrives every 12 steps, at a server with room for 8 requests at once. The simulation counts steps, not seconds. In the code, `OUTLEN` holds the answer lengths, `ARRIVE` the arrival steps, and `SLOTS` is 8:

```python
def request_level():
    """Method 1: take the waiting requests (up to 8) as one batch, run it until its longest answer ends, repeat.
    A request that ends early keeps its slot as padding; a request that arrives meanwhile waits."""
    t, i, waits, pad, busy = 0, 0, [], 0, 0
    batches = []
    while i < len(OUTLEN):
        t = max(t, ARRIVE[i])
        batch = [j for j in range(i, len(OUTLEN)) if ARRIVE[j] <= t][:SLOTS]
        i += len(batch)
        steps = max(OUTLEN[j] for j in batch)
        waits += [t - ARRIVE[j] for j in batch]
        pad += sum(steps - OUTLEN[j] for j in batch)
        busy += sum(OUTLEN[j] for j in batch)
        batches.append([OUTLEN[j] for j in batch])
        t += steps
    return {'steps': t, 'wait': statistics.mean(waits), 'pad': pad, 'useful': busy, 'batches': batches}

def iteration_level():
    """Method 1: after every step, finished requests leave and waiting requests take their slots at once."""
    t, i, running, waits, useful = 0, 0, [], [], 0
    while i < len(OUTLEN) or running:
        while i < len(OUTLEN) and ARRIVE[i] <= t and len(running) < SLOTS:
            waits.append(t - ARRIVE[i]); running.append(OUTLEN[i]); i += 1
        if not running:                                     # nothing to do until the next request arrives
            t = ARRIVE[i]; continue
        useful += len(running)
        running = [r - 1 for r in running if r > 1]         # one step: every running request writes one token
        t += 1
    return {'steps': t, 'wait': statistics.mean(waits), 'pad': 0, 'useful': useful}
```

The padding of a batch also has a short formula, which we use as Method 2. A batch of $$b$$ requests with lengths $$\ell_1, \ldots, \ell_b$$ runs for $$\max_j \ell_j$$ steps, so its padding is:

$$
\text{padding} = b \cdot \max_j \ell_j - \sum_{j=1}^{b} \ell_j
$$

For example, a batch with lengths 10, 40 and 50 runs 50 steps in 3 slots. That is 150 slot-steps, of which 100 write a token, so 50 are padding. Here is the result of both methods:

```text
== 4. Request-level batching (pad to the longest) against iteration-level batching (Alpaca output lengths)
300 requests, one every 12 steps; output lengths: mean 52.1, shortest 1, longest 306; batch of 8
                 steps to finish  mean wait (steps)  padding slot-steps
request-level              5,519              927.3              24,784
iteration-level            3,697                0.2                   0
useful slot-steps (one token each): 15,643 in both; padding share of request-level batches 61.3%; closed form for padding agrees: True
```

<figure class="fig"><svg viewBox="0 0 720 424" role="img" aria-label="Two panels of eight rows. In request-level batching, each batch runs until its longest request ends, so many slots sit idle as padding. In iteration-level batching, a slot is refilled as soon as its request ends."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Eight slots over the first 520 steps (our simulation, Alpaca output lengths)</text><rect class="s1" x="20" y="40" width="12" height="12" rx="2"/><text class="t-tick" x="38.0" y="50.0" text-anchor="start">writes a token</text><rect class="waste" x="158" y="40" width="12" height="12" rx="2"/><text class="t-tick" x="176.0" y="50.0" text-anchor="start">padding: request done, slot still held</text><text class="t-tick t-strong" x="100.0" y="132.0" text-anchor="end">request-level</text><rect class="s1" x="110.0" y="80.0" width="14.8" height="10.0" rx="2"/><rect class="s1" x="124.8" y="80.0" width="26.1" height="10.0" rx="2"/><rect class="s1" x="150.8" y="80.0" width="26.1" height="10.0" rx="2"/><rect class="s1" x="150.8" y="93.0" width="7.9" height="10.0" rx="2"/><rect class="waste" x="158.8" y="93.0" width="18.2" height="10.0" rx="2"/><rect class="s1" x="176.9" y="80.0" width="9.1" height="10.0" rx="2"/><rect class="s1" x="186.0" y="80.0" width="124.8" height="10.0" rx="2"/><rect class="s1" x="310.8" y="80.0" width="18.2" height="10.0" rx="2"/><rect class="waste" x="329.0" y="80.0" width="12.5" height="10.0" rx="2"/><rect class="s1" x="310.8" y="93.0" width="11.3" height="10.0" rx="2"/><rect class="waste" x="322.2" y="93.0" width="19.3" height="10.0" rx="2"/><rect class="s1" x="310.8" y="106.0" width="10.2" height="10.0" rx="2"/><rect class="waste" x="321.0" y="106.0" width="20.4" height="10.0" rx="2"/><rect class="s1" x="310.8" y="119.0" width="13.6" height="10.0" rx="2"/><rect class="waste" x="324.4" y="119.0" width="17.0" height="10.0" rx="2"/><rect class="s1" x="310.8" y="132.0" width="11.3" height="10.0" rx="2"/><rect class="waste" x="322.2" y="132.0" width="19.3" height="10.0" rx="2"/><rect class="s1" x="310.8" y="145.0" width="3.4" height="10.0" rx="2"/><rect class="waste" x="314.2" y="145.0" width="27.2" height="10.0" rx="2"/><rect class="s1" x="310.8" y="158.0" width="12.5" height="10.0" rx="2"/><rect class="waste" x="323.3" y="158.0" width="18.2" height="10.0" rx="2"/><rect class="s1" x="310.8" y="171.0" width="30.6" height="10.0" rx="2"/><rect class="s1" x="341.5" y="80.0" width="22.7" height="10.0" rx="2"/><rect class="s1" x="341.5" y="93.0" width="21.6" height="10.0" rx="2"/><rect class="waste" x="363.0" y="93.0" width="1.1" height="10.0" rx="2"/><rect class="s1" x="341.5" y="106.0" width="18.2" height="10.0" rx="2"/><rect class="waste" x="359.6" y="106.0" width="4.5" height="10.0" rx="2"/><rect class="s1" x="341.5" y="119.0" width="9.1" height="10.0" rx="2"/><rect class="waste" x="350.5" y="119.0" width="13.6" height="10.0" rx="2"/><rect class="s1" x="364.2" y="80.0" width="283.7" height="10.0" rx="2"/><rect class="s1" x="647.8" y="80.0" width="52.2" height="10.0" rx="2"/><rect class="s1" x="647.8" y="93.0" width="10.2" height="10.0" rx="2"/><rect class="waste" x="658.0" y="93.0" width="42.0" height="10.0" rx="2"/><rect class="s1" x="647.8" y="106.0" width="52.2" height="10.0" rx="2"/><rect class="s1" x="647.8" y="119.0" width="52.2" height="10.0" rx="2"/><rect class="s1" x="647.8" y="132.0" width="26.1" height="10.0" rx="2"/><rect class="waste" x="673.9" y="132.0" width="26.1" height="10.0" rx="2"/><rect class="s1" x="647.8" y="145.0" width="19.3" height="10.0" rx="2"/><rect class="waste" x="667.1" y="145.0" width="32.9" height="10.0" rx="2"/><rect class="s1" x="647.8" y="158.0" width="52.2" height="10.0" rx="2"/><rect class="s1" x="647.8" y="171.0" width="38.6" height="10.0" rx="2"/><rect class="waste" x="686.4" y="171.0" width="13.6" height="10.0" rx="2"/><text class="t-tick" x="110.0" y="200.0" text-anchor="start">27 requests started by step 520</text><text class="t-tick t-strong" x="100.0" y="292.0" text-anchor="end">iteration-level</text><rect class="s1" x="110.0" y="240.0" width="14.8" height="10.0" rx="2"/><rect class="s1" x="123.6" y="253.0" width="26.1" height="10.0" rx="2"/><rect class="s1" x="137.2" y="266.0" width="26.1" height="10.0" rx="2"/><rect class="s1" x="150.8" y="279.0" width="7.9" height="10.0" rx="2"/><rect class="s1" x="164.5" y="292.0" width="9.1" height="10.0" rx="2"/><rect class="s1" x="178.1" y="305.0" width="124.8" height="10.0" rx="2"/><rect class="s1" x="191.7" y="318.0" width="18.2" height="10.0" rx="2"/><rect class="s1" x="205.3" y="331.0" width="11.3" height="10.0" rx="2"/><rect class="s1" x="218.9" y="240.0" width="10.2" height="10.0" rx="2"/><rect class="s1" x="232.5" y="253.0" width="13.6" height="10.0" rx="2"/><rect class="s1" x="246.2" y="279.0" width="11.3" height="10.0" rx="2"/><rect class="s1" x="259.8" y="266.0" width="3.4" height="10.0" rx="2"/><rect class="s1" x="273.4" y="292.0" width="12.5" height="10.0" rx="2"/><rect class="s1" x="287.0" y="318.0" width="30.6" height="10.0" rx="2"/><rect class="s1" x="300.6" y="331.0" width="22.7" height="10.0" rx="2"/><rect class="s1" x="314.2" y="240.0" width="21.6" height="10.0" rx="2"/><rect class="s1" x="327.8" y="253.0" width="18.2" height="10.0" rx="2"/><rect class="s1" x="341.5" y="279.0" width="9.1" height="10.0" rx="2"/><rect class="s1" x="355.1" y="266.0" width="283.7" height="10.0" rx="2"/><rect class="s1" x="368.7" y="292.0" width="215.6" height="10.0" rx="2"/><rect class="s1" x="382.3" y="305.0" width="10.2" height="10.0" rx="2"/><rect class="s1" x="395.9" y="318.0" width="55.6" height="10.0" rx="2"/><rect class="s1" x="409.5" y="331.0" width="73.8" height="10.0" rx="2"/><rect class="s1" x="423.2" y="240.0" width="26.1" height="10.0" rx="2"/><rect class="s1" x="436.8" y="253.0" width="19.3" height="10.0" rx="2"/><rect class="s1" x="450.4" y="279.0" width="107.8" height="10.0" rx="2"/><rect class="s1" x="464.0" y="305.0" width="38.6" height="10.0" rx="2"/><rect class="s1" x="477.6" y="240.0" width="42.0" height="10.0" rx="2"/><rect class="s1" x="491.2" y="318.0" width="130.5" height="10.0" rx="2"/><rect class="s1" x="504.8" y="253.0" width="30.6" height="10.0" rx="2"/><rect class="s1" x="518.5" y="331.0" width="84.0" height="10.0" rx="2"/><rect class="s1" x="532.1" y="305.0" width="76.0" height="10.0" rx="2"/><rect class="s1" x="545.7" y="240.0" width="48.8" height="10.0" rx="2"/><rect class="s1" x="559.3" y="253.0" width="11.3" height="10.0" rx="2"/><rect class="s1" x="572.9" y="279.0" width="9.1" height="10.0" rx="2"/><rect class="s1" x="586.5" y="253.0" width="110.1" height="10.0" rx="2"/><rect class="s1" x="600.2" y="279.0" width="56.7" height="10.0" rx="2"/><rect class="s1" x="613.8" y="292.0" width="82.8" height="10.0" rx="2"/><rect class="s1" x="627.4" y="240.0" width="6.8" height="10.0" rx="2"/><rect class="s1" x="641.0" y="331.0" width="13.6" height="10.0" rx="2"/><rect class="s1" x="654.6" y="305.0" width="45.4" height="10.0" rx="2"/><rect class="s1" x="668.2" y="318.0" width="31.8" height="10.0" rx="2"/><rect class="s1" x="681.8" y="240.0" width="18.2" height="10.0" rx="2"/><rect class="s1" x="695.5" y="266.0" width="4.5" height="10.0" rx="2"/><text class="t-tick" x="110.0" y="360.0" text-anchor="start">44 requests started by step 520</text><text class="t-tick" x="110.0" y="388.0" text-anchor="middle">0</text><text class="t-tick" x="223.5" y="388.0" text-anchor="middle">100</text><text class="t-tick" x="336.9" y="388.0" text-anchor="middle">200</text><text class="t-tick" x="450.4" y="388.0" text-anchor="middle">300</text><text class="t-tick" x="563.8" y="388.0" text-anchor="middle">400</text><text class="t-tick" x="677.3" y="388.0" text-anchor="middle">500</text><text class="t-tick" x="405.0" y="408.0" text-anchor="middle">step</text></svg><figcaption>The first 520 steps of our simulation. Top: each batch runs until its longest answer ends; the dashed parts are slots held by requests that are already done. Bottom: a slot is refilled as soon as its request ends. By step 520, 27 requests have started at the top and 44 at the bottom.</figcaption></figure>

The two servers do the same useful work, 15,643 tokens. With request-level batching, 61.3% of the slot-steps in its batches are padding. That waste makes the server too slow for the traffic, so a queue builds up. A request waits 927 steps on average before it starts.

The picture shows why. From step 224 to step 474, a batch of one long answer of 250 tokens runs alone. Seven places stay empty for 250 steps, and the padding count does not even include them. Meanwhile, 21 new requests arrive and wait.

With iteration-level batching, a request waits 0.2 steps on average, and the work ends at step 3,697, soon after the last request arrives.

The demand is light, too: on average only about 4.3 of the 8 slots are needed (52.1 tokens per request, one request every 12 steps). Request-level batching fails anyway, because padding eats the free room. This is why vLLM, like many servers today, schedules at the iteration level. The paper's memory story has the same pattern: the same hardware serves far more when no slot is held for nothing.

Here is where batching sits in the whole system:

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="The vLLM system. Requests enter on the left. In the centre, the scheduler, highlighted for this part, holds the KV cache manager with block tables, a GPU block allocator and a CPU block allocator. On the right, workers 0 to N-1 each have a cache engine and a model shard."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">vLLM, the whole system (paper Figure 4); this part is about the scheduler</text><rect class="box" x="20.0" y="70.0" width="110.0" height="180.0" rx="10"/><text class="t-title" x="75.0" y="92.0" text-anchor="middle">Requests</text><rect class="box-1" x="32.0" y="108.0" width="86.0" height="30.0" rx="6"/><text class="t-tick" x="75.0" y="127.5" text-anchor="middle">request 1</text><rect class="box-1" x="32.0" y="152.0" width="86.0" height="30.0" rx="6"/><text class="t-tick" x="75.0" y="171.5" text-anchor="middle">request 2</text><rect class="box-1" x="32.0" y="196.0" width="86.0" height="30.0" rx="6"/><text class="t-tick" x="75.0" y="215.5" text-anchor="middle">request 3</text><line class="edge" x1="132.0" y1="160.0" x2="166.0" y2="160.0" marker-end="url(#ah)"/><rect class="box-on" x="170.0" y="50.0" width="280.0" height="210.0" rx="12"/><text class="t-title" x="310.0" y="74.0" text-anchor="middle">Scheduler</text><text class="t-tick" x="310.0" y="92.0" text-anchor="middle">picks which requests run in each step</text><rect class="box" x="188.0" y="104.0" width="244.0" height="144.0" rx="10"/><text class="t-title" x="310.0" y="124.0" text-anchor="middle">KV cache manager</text><rect class="box-2" x="200.0" y="136.0" width="220.0" height="28.0" rx="6"/><text class="t-tick" x="310.0" y="154.5" text-anchor="middle">Block tables</text><rect class="box-2" x="200.0" y="172.0" width="220.0" height="28.0" rx="6"/><text class="t-tick" x="310.0" y="190.5" text-anchor="middle">GPU block allocator</text><rect class="box-2" x="200.0" y="208.0" width="220.0" height="28.0" rx="6"/><text class="t-tick" x="310.0" y="226.5" text-anchor="middle">CPU block allocator</text><line class="edge" x1="452.0" y1="150.0" x2="488.0" y2="96.0" marker-end="url(#ah)"/><line class="edge" x1="452.0" y1="170.0" x2="488.0" y2="222.0" marker-end="url(#ah)"/><rect class="box" x="490.0" y="50.0" width="210.0" height="80.0" rx="10"/><text class="t-title" x="595.0" y="72.0" text-anchor="middle">Worker 0</text><rect class="box-3" x="500.0" y="86.0" width="92.0" height="30.0" rx="6"/><text class="t-tick" x="546.0" y="105.5" text-anchor="middle">Cache engine</text><rect class="box-3" x="598.0" y="86.0" width="92.0" height="30.0" rx="6"/><text class="t-tick" x="644.0" y="105.5" text-anchor="middle">Model shard</text><rect class="box" x="490.0" y="180.0" width="210.0" height="80.0" rx="10"/><text class="t-title" x="595.0" y="202.0" text-anchor="middle">Worker N-1</text><rect class="box-3" x="500.0" y="216.0" width="92.0" height="30.0" rx="6"/><text class="t-tick" x="546.0" y="235.5" text-anchor="middle">Cache engine</text><rect class="box-3" x="598.0" y="216.0" width="92.0" height="30.0" rx="6"/><text class="t-tick" x="644.0" y="235.5" text-anchor="middle">Model shard</text><text class="t-title" x="595.0" y="160.0" text-anchor="middle">...</text><text class="t-tick" x="20.0" y="288.0" text-anchor="start">Part 2: why every step must batch many requests, and why KV cache memory limits that batch.</text></svg><figcaption>The vLLM system, redrawn from the paper's Figure 4. Requests come in on the left. The scheduler, highlighted, picks the requests that run together in each step. Its KV cache manager decides where each request's memory lives. The workers run the model on the GPUs.</figcaption></figure>

## The real limit is memory {§3}

> [!PAPER] · §3 · page 4
> [![The opening of §3, with constrained by GPU memory capacity and memory-bound highlighted](/img/papers/vllm/p2-s3-intro.png)](/img/papers/vllm/p2-s3-intro.png)
>
> **What it says:** fine-grained batching reduces wasted computation, but the number of requests in a batch is "still constrained by GPU memory capacity", in particular the room for the KV cache. The serving system's throughput is "memory-bound".
>
> **What it means:**
>
> Batching at every step removes padding, so the next limit shows. Each running request keeps its KV cache in GPU memory. A ninth request can join the batch only if its cache fits too. So memory sets the batch size. A larger batch gives more throughput, until the arithmetic itself becomes the limit.
>
> Note that "memory-bound" has a second meaning here. In §2 of the paper it meant that one step waits on reading memory. Here it means that the amount of memory limits how many requests run. The fix for the first, bigger batches, runs straight into the second.

> [!DEFINITION] Throughput
> The number of requests, or tokens, that a server finishes per second. A server with high throughput serves many users with the same GPUs.

> [!WARNING] What this simulation does not show
> It counts steps, not seconds. It assumes that every step takes the same time, which is close to true only while the batch stays small.

> [!TIP] Try it yourself
> A batch has 4 requests with answers of 5, 20, 30 and 45 tokens. How many slot-steps are padding, and what share is that?

<details><summary>The answer</summary>

The batch runs for 45 steps in 4 slots, so 180 slot-steps. The answers need 5 + 20 + 30 + 45 = 100. The padding is 80 slot-steps, about 44%.

</details>

> [!TAKEAWAYS] Key takeaways
> - **A batch shares the cost of reading the weights.** The harder part is that requests come and go at different times.
> - **Request-level batching** keeps a batch until its longest answer ends. In our simulation, 61.3% of its slot-steps were padding, and the mean wait was 927 steps.
> - **Iteration-level batching** lets requests in and out after every step. The same traffic waited 0.2 steps on average, with no padding.
> - **Then memory is the limit.** Each running request keeps its KV cache in GPU memory, and a new one can join only if its cache fits too.

## Check yourself

<details><summary>In the case with two slots, why does batching by iteration end one step sooner?</summary>

When A ends, C takes its slot at once, and later D. By request, this slot does nothing for three steps.

</details>

<details><summary>Does iteration-level batching make one step faster?</summary>

No. It makes each step fuller, because finished requests do not hold a place.

</details>

<details><summary>The word "memory-bound" has two meanings in the paper. Which?</summary>

A step can wait for data to arrive from memory. And the number of requests can be limited by how much fits into memory.

</details>

[Three Memory Challenges](vllm-three-memory-challenges.md) asks what makes this memory so hard to manage.

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

