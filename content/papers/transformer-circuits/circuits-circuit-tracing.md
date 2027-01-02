---
title: "Following One Answer Through a Large Model"
description: "Ask for the capital of the state that contains Dallas. Inside the model, a word lights up that you never wrote. The method that shows it is built from the tools of the first paper, and it has a blind spot."
part: 7.5
covers: "Circuit Tracing (2025), On the Biology of a Large Language Model (2025)"
date: 2026-10-17
tags: [interpretability, mechanistic-interpretability, mlp, neurons, superposition, circuits]
---

"Fact: the capital of the state containing Dallas is" ... "Austin". To get there, you think of Texas. Does the model think of Texas too? Or did it only learn that Dallas and Austin often stand together?

To answer this, we need to see which parts of a model push which other parts, for one prompt. The first paper did this for attention heads in small models. This page shows how the same tools work on a large model, with readable features in place of neurons. Then it shows what they miss.

Two ideas from the first paper return. **Virtual weights** connect layers that never touch: they are [a product of matrices](circuits-virtual-weights-and-bandwidth.md) through the shared stream. And [frozen attention patterns](circuits-freeze-the-attention.md) make everything between two parts linear. A **feature** is one readable unit that a [sparse autoencoder](circuits-sparse-autoencoders.md) finds.

## Circuit tracing (2025)

Features are the parts. The 2021 paper was about how parts connect: circuits. Two papers of 2025 bring the two together. The first, *Circuit Tracing*, gives the method. The second, *On the Biology of a Large Language Model*, shows what it finds.

> [!PAPER] Circuit Tracing (2025) · Introduction
> [![Linear Attribution Between Features: the direct interactions between features are made linear for a specific input by freezing attention patterns and normalization denominators, following reference 18](/img/papers/circuits/p7-trace-linear.png)](/img/papers/circuits/p7-trace-linear.png)
>
> **What it says:** "for a specific input, the direct interactions between features are linear", because "we freeze attention patterns and normalization denominators". The citation, number 18, is *A Mathematical Framework for Transformer Circuits*.
>
> **What it means:**
>
> This is the "freezing attention patterns" trick, four years later. Fix the patterns and the rescaling numbers that one prompt produced. Then every path between two features is a product of matrices again, and the path expansion works.
>
> The new piece replaces the MLPs. A **transcoder** is an autoencoder that reads the stream before an MLP and predicts the MLP's output from sparse features. (The paper's version may also write to the MLPs of later layers.) Its features take the place of the neurons. Since they are trained to be sparse and readable, the bend of the GeLU no longer hides the meaning.

> [!PAPER] Circuit Tracing (2025) · The Local Replacement Model
> [![The local replacement model as a large fully connected network: its weights are the summed interactions over all linear paths, including via the residual stream and through attention, called virtual weights because they are not instantiated in the underlying model](/img/papers/circuits/p7-trace-local.png)](/img/papers/circuits/p7-trace-local.png)
>
> **What it says:** its weights sum the effects over all linear paths between two features, "including via the residual stream and through attention". They are called "virtual weights" because they are "not instantiated in the underlying model".
>
> **What it means:**
>
> Virtual weights are an idea of the first paper. Two layers that never touch still talk through the stream, with a weight equal to a product of their matrices. [Composition of heads](circuits-which-heads-talk.md) is the same idea.
>
> Here the nodes are features instead of heads, and the edges are virtual weights. The result is an **attribution graph**: a map of which features pushed which, on one prompt, ending at the predicted word. The 2021 vocabulary has become the method itself.

> [!DEFINITION] Attribution graph
> A diagram of how a model reached one output on one prompt. Its nodes are input tokens, active features, the output, and "error nodes" for what the features miss. Its edges show how much each node pushed the next. They follow the linear paths that remain once the attention patterns and the rescaling steps are frozen.

### One edge, by hand

How strong is an edge? The paper multiplies two things: how active the source feature is, and the virtual weight from source to target.

$$
A_{s\to t}=a_s\,w_{s\to t}
$$

Here $$a_s$$ is the activation of the source feature $$s$$. The virtual weight $$w_{s\to t}$$ starts with the direction that $$s$$ writes, $$d_s$$. It follows every linear path to the target, and ends with the direction that $$t$$ reads, $$e_t$$. For one path through a head with frozen attention weight $$A$$, it is $$w=e_t^{\top}\,(A\,W_{\mathrm{OV}})\,d_s$$. For the plain path through the stream, it is $$w=e_t^{\top}d_s$$, a dot product: multiply the numbers in pairs, and add.

Take two dimensions. The source $$s$$ stands at place 2, writes $$d_s=(1,0)$$ and has activation 2. A head at place 5 reads place 2 with weight 0.5 and swaps the two numbers. The target $$t$$ at place 5 reads $$e_t=(0,1)$$, with bias −0.2, a fixed number that it always adds. A second feature $$u$$ at place 5 writes $$(0.2,0.1)$$ and has activation 3.

- Edge from $$s$$: the head turns $$(1,0)$$ into $$(0,1)$$, times 0.5. So $$w=0.5$$, and the edge is $$2\times0.5=1.0$$.
- Edge from $$u$$: $$w=0.1$$, and the edge is $$3\times0.1=0.3$$.

The two edges and the bias give $$1.0+0.3-0.2=1.1$$. Our toy script also runs the model in the normal way:

```text
  edge through the head: 2 x 0.5 = 1.0; edge through the stream: 3 x 0.1 = 0.3; bias -0.2
  sum of edges and bias = 1.1; normal run: stream at place 5 = [0.6, 1.3], read-out 1.1
```

The edges explain the target completely: $$s$$ gave 1.0 and $$u$$ gave 0.3. This is why frozen patterns are worth so much. Without them, the weight 0.5 would itself depend on the input, and the sum would not split.

### A hidden middle step

The companion paper uses these graphs to watch a model reason.

> [!PAPER] On the Biology of a Large Language Model (2025) · Multi-step Reasoning
> [![The prompt Fact: the capital of the state containing Dallas is, completed with Austin; the completion needs two steps, inferring that the state containing Dallas is Texas, then that the capital of Texas is Austin; the model performs genuine two-step reasoning internally alongside shortcut reasoning](/img/papers/circuits/p7-bio-dallas.png)](/img/papers/circuits/p7-bio-dallas.png)
>
> **What it says:** for "Fact: the capital of the state containing Dallas is", the model answers "Austin". This needs two steps, "first, inferring that the state containing Dallas is Texas", then the capital of Texas. The paper finds "genuine two-step reasoning internally", next to a shortcut.
>
> **What it means:**
>
> The word "Texas" never appears in the prompt or the answer. If the model uses it, it must exist only inside. The attribution graph shows "Dallas" features turning on a group of "Texas" features, which then push "Austin". When the paper turns the "Dallas" features down, the "Texas" features weaken too. And when it swaps "Texas" features for "California" features, the answer becomes "Sacramento".
>
> In 2021 the main mechanism read from weights was a two-head induction circuit in a toy model. Here, in a production model, a hidden middle step of a fact lookup can be seen and changed. That is how far the program came in four years.

<figure class="fig sketch"><svg viewBox="0 0 600 356" role="img" aria-label="Two routes from Dallas to Austin. The long route: Dallas turns on Texas features, and together with the word capital they push Austin. The short route: one arrow straight from Dallas to Austin."><path class="sk-f1" d="M26 190L142 190Q154 190 154 202L154 240Q154 252 142 252L26 252Q14 252 14 240L14 202Q14 190 26 190Z"/><path class="sk-l1" d="M23.8 188.6 C51.1 191, 72.5 190.8, 140.3 188.6 M25.4 189.8 C65.5 191.2, 107.7 191.2, 141.9 189.2 M142 190 C149.1 188.6, 153.7 193.7, 154.5 203.7 M142.7 190.6 C152.4 189.5, 154.5 193.7, 154.7 204.2 M154 203.9 C154.6 215.6, 155.2 225.7, 153.6 242 M153.3 202.1 C153 212.7, 154.3 221.6, 154.4 240.9 M154 240 C152.6 247.7, 149.1 251.9, 140.7 254.2 M155.3 240.6 C152.9 246.7, 147.5 253, 139.7 249.7 M142.2 251.5 C100.7 253.6, 55.7 251.9, 28.2 253.3 M141 253 C114.3 251.5, 85.4 251.9, 27 251.8 M26 252 C19.6 253.8, 16 247.5, 12.3 238.6 M27.5 250.3 C18.5 254.1, 13 249.1, 16.3 241.2 M13.6 241.7 C16.1 225.7, 15.7 216.7, 14.4 203.3 M13.5 238.9 C13.3 225.2, 13.8 212.1, 14.3 202.6 M14 202 C14.7 195.7, 18.5 188.4, 27.3 188 M14.8 203.6 C15.5 193.3, 18.8 190.8, 27.6 191.7 M26 190 C26 190, 26 190, 26 190 M26 190 C26 190, 26 190, 26 190"/><text class="sk-t sk-b" x="84" y="227.8" font-size="20" text-anchor="middle">Dallas</text><path class="sk-f1" d="M26 40L142 40Q154 40 154 52L154 90Q154 102 142 102L26 102Q14 102 14 90L14 52Q14 40 26 40Z"/><path class="sk-l1" d="M26.9 41.9 C48.6 38.3, 74.1 39.2, 141.6 41.3 M25.8 39 C69.6 38.8, 111.7 40.4, 142.4 38.9 M142 40 C151.8 38.1, 154 42.7, 154.9 50.5 M141.8 40.4 C148.8 41.2, 152.8 44.7, 155.1 53.4 M154.3 50.1 C152.6 61.6, 153.9 70.7, 152 92 M154.3 52.3 C154.1 60.8, 153.4 67.8, 153 89.9 M154 90 C154.7 96, 148.6 104.1, 140.8 101.7 M155.1 88.5 C155.3 98.3, 149.7 102.1, 141.9 104 M140.6 102.4 C97.1 101.4, 51 103.2, 28.2 103.7 M142.6 103 C110.5 102.4, 76.9 102, 26 101.9 M26 102 C20.1 101.9, 16 95.9, 15.5 88.1 M24.3 100.4 C18.9 103.3, 13.9 98.9, 12.6 88.8 M12.6 88.5 C14 79.7, 14.8 67.1, 14.8 53.8 M14.2 89.5 C13.9 79, 13.2 68.9, 13.9 51.2 M14 52 C15.1 41.8, 19.6 39.1, 24.6 39.9 M15.2 52.9 C15.4 42.1, 17.1 38.4, 26 39.5 M26 40 C26 40, 26 40, 26 40 M26 40 C26 40, 26 40, 26 40"/><text class="sk-t sk-b" x="84" y="77.8" font-size="20" text-anchor="middle">capital</text><path class="sk-f2" d="M238 190L362 190Q374 190 374 202L374 240Q374 252 362 252L238 252Q226 252 226 240L226 202Q226 190 238 190Z"/><path class="sk-l2 sk-dash" d="M237.7 190.7 C264 188.6, 286.5 190.8, 362.9 189.5 M238.2 190.4 C286.6 189.4, 336.1 190.4, 362.9 190.9 M362 190 C370.1 192, 374.3 196.1, 375.3 201.7 M361 190.1 C370.2 187.9, 376.1 195.7, 375.6 202.7 M374.6 200.7 C374.9 215.2, 372.6 230.9, 374.8 242 M373 202.5 C374.3 216.5, 373.7 231.3, 373.9 238.9 M374 240 C372.3 248.8, 368.2 251.8, 360.9 253.6 M375 240.8 C372.6 249.9, 371.9 251.2, 364.1 253.3 M363.5 253.3 C335.1 252.3, 309.3 253.2, 240.2 249.8 M362 253 C324.3 251.2, 285.5 252, 237.1 252.1 M238 252 C228.3 250, 228 248.6, 226.4 242 M237.4 250.4 C231.4 252.5, 226.8 248.7, 226.1 241.5 M227.9 239.7 C223.9 229.3, 225.9 221.8, 227.2 199.9 M226.9 240.2 C226.5 225.1, 226.8 210.4, 225.5 202.1 M226 202 C227.5 192.4, 228.2 189.8, 238.4 191.8 M227.7 202.2 C227.2 196, 232.5 191.1, 236.4 192.2 M238 190 C238 190, 238 190, 238 190 M238 190 C238 190, 238 190, 238 190"/><text class="sk-t sk-b" x="300" y="227.8" font-size="20" text-anchor="middle">Texas</text><path class="sk-f3" d="M458 120L574 120Q586 120 586 132L586 170Q586 182 574 182L458 182Q446 182 446 170L446 132Q446 120 458 120Z"/><path class="sk-l3" d="M456.4 119.6 C479.9 123.3, 504.8 122.3, 571.9 122.1 M458.6 119.6 C482.1 120.1, 507.4 120.4, 573.1 120.6 M574 120 C580.4 121.5, 586.6 125.1, 587.7 132.8 M572.1 119.9 C583.7 119.6, 586.4 121.7, 588 131.9 M586.9 131.2 C583.9 141.3, 586.7 155.9, 585.1 172 M586 132.6 C585.2 144.6, 587 157.5, 586.7 170.2 M586 170 C586.3 177.2, 584.1 184, 573 181 M586.9 168.7 C586.9 176.5, 581 180.2, 573.2 182.7 M573.9 184.1 C545.3 180, 519.9 180, 460.2 180.3 M573.3 183 C535 182.1, 494 182.1, 458.3 182.2 M458 182 C448.8 182.4, 447.9 177, 445.2 171.5 M458.6 180.5 C451.8 181.7, 447.8 178.5, 447.5 169.2 M446.9 170.8 C447.1 163.4, 445.9 152.2, 447.6 130.4 M445.4 170.8 C447.1 158.9, 446.2 147.1, 445 133 M446 132 C448 123, 449.2 120.5, 460.2 119.3 M448.1 131.5 C447.1 124.8, 450.8 118.7, 459.9 119.9 M458 120 C458 120, 458 120, 458 120 M458 120 C458 120, 458 120, 458 120"/><text class="sk-t sk-b" x="516" y="157.8" font-size="20" text-anchor="middle">Austin</text><path class="sk-l2 sk-thick" d="M159.6 219.5 C170.9 221.7, 184.8 221.9, 219.2 221.3 M159 222 C173.5 221.4, 188.2 221.1, 219.6 221.3"/><path class="sk-l2" d="M220.1 221.6 C217 222.3, 215.2 224.1, 209 227.2 M219.7 221.1 C217.3 223, 214.3 224.4, 208.9 227.7"/><path class="sk-l2" d="M219.7 221.2 C217.7 219.4, 215.9 219, 209.5 214.7 M219.8 220.8 C216.8 219.3, 213.5 216.9, 209 214.2"/><path class="sk-l2 sk-thick" d="M375.8 211.4 C392.8 203, 401.9 199.7, 440.8 175.4 M377.9 212.8 C396.3 202.5, 416.6 191.7, 443 175.5"/><path class="sk-l2" d="M442.3 175.4 C440.4 178.8, 439.2 179.7, 435.6 188 M442.1 176 C440.2 179.7, 437.7 183.1, 435.3 187"/><path class="sk-l2" d="M441.9 176.6 C439.7 176.2, 437.2 175.2, 429.5 175.7 M442.2 175.7 C437.6 175.9, 433.3 176.1, 428.9 175.2"/><path class="sk-l1" d="M156.8 72.3 C213.6 86.2, 270.3 98, 440.8 134.9 M158.8 72.4 C260.7 96.9, 363.8 120.4, 442.1 136.7"/><path class="sk-l1" d="M442.6 135.7 C439.6 136.5, 437 137.2, 429.5 140.5 M441.7 135.9 C437.6 137.5, 432.8 139, 429.9 140.3"/><path class="sk-l1" d="M442.1 135.3 C440.9 133.5, 438.8 132.1, 433 126.8 M441.9 135.6 C440.2 134, 438 132.6, 433 127.1"/><path class="sk-l0 sk-dash" d="M83.1 255.6 C117.7 264.8, 226 310.8, 290.6 311.8 C355.2 312.8, 433.7 281.6, 470.6 261.4 C507.4 241.3, 504.7 202.8, 511.7 191.1 M84.4 254.6 C119 263.9, 225.8 311.6, 290.2 312.9 C354.5 314.2, 433.4 282.4, 470.3 262.2 C507.2 241.9, 504.8 203.3, 511.8 191.5"/><path class="sk-l0" d="M512.2 188.1 C514.4 190.6, 514.8 192.8, 516.8 200.4 M513.1 187.8 C513.6 190.7, 514.9 193.8, 517 200.3"/><path class="sk-l0" d="M513.3 187.7 C510.9 189.7, 510.1 191.7, 504.2 196.9 M513.3 188.3 C510.8 190.9, 508.5 193.2, 504.1 197.2"/><text class="sk-t sk-cq" x="300" y="170" font-size="20" text-anchor="middle">never written</text><text class="sk-t sk-cq" x="290" y="344" font-size="20" text-anchor="middle">the shortcut</text></svg><figcaption>The two routes that the 2025 paper found, much simplified. The long one goes through "Texas", a word that is in neither the prompt nor the answer. The dashed one goes straight from Dallas to Austin. Both work at the same time.</figcaption></figure>

### The blind spot

The method also has a blind spot, and we know it well.

> [!PAPER] Circuit Tracing (2025) · Example: Induction
> [![A humble 2-layer attention-only model and the prompt I always loved visiting Aunt Sally. Whenever I was feeling sad, Aunt; induction heads attend back to Sally, and the method's answer isn't very informative](/img/papers/circuits/p7-trace-induction.png)](/img/papers/circuits/p7-trace-induction.png)
> [![This misses the entire interesting story: the induction head attends to Sally because it was preceded by Aunt, which matches the present token; this case might be seen as a kind of regression](/img/papers/circuits/p7-trace-induction2.png)](/img/papers/circuits/p7-trace-induction2.png)
>
> **What it says:** on "a humble 2-layer attention-only model", with the prompt "I always loved visiting Aunt Sally. Whenever I was feeling sad, Aunt", the graph says only that "Sally" was predicted because "Sally" appeared earlier. "This misses the entire interesting story!" The head attends to "Sally" "because it was preceded by" "Aunt".
>
> **What it means:**
>
> Freezing the attention patterns makes the math linear, but it throws away the QK circuit, which decides where a head looks. The graph sees the OV side, which decides what is copied: a "Sally" was read and copied. It cannot see why the head looked at "Sally". That reason is [the work of a previous-token head](circuits-how-two-heads-do-it.md), one layer below.
>
> The authors call this "a kind of regression": the 2021 method explained it, and the 2025 method does not. It is an old warning come true: a pattern shows where a head reads, not why. The two tools see different halves of the same circuit.

We ran this exact prompt on our two attention-only models. Head 0.3 means layer 0, head 3. The models are different, so head 0.3 of one has nothing to do with head 0.3 of the other.

```text
  attn-only-1l: tokens 15; next-token top 5: ' Sally' 0.294, 'ie' 0.144, ' Mary' 0.028, ' Sue' 0.025, ' I' 0.012
    P(" Sally") = 0.294 (rank 1); strongest head of layer 0 on " Sally": 0.3 with weight 0.28
  attn-only-2l: tokens 15; next-token top 5: ' Sally' 0.779, 'ie' 0.015, ' Susan' 0.009, ' Sue' 0.009, ' Mary' 0.006
    P(" Sally") = 0.779 (rank 1); strongest head of layer 1 on " Sally": 1.6 with weight 0.40
```

Both models guess " Sally". The two-layer model is far more sure: 0.779 against 0.294. In its second layer, head 1.6 puts 0.40 of the last token's attention on " Sally". The one-layer model gets there another way. Its [copying head](circuits-heads-that-copy.md) 0.3 also reads " Sally" (weight 0.28), as a skip-trigram: "Sally … Aunt → Sally".

This is the attention-pattern lesson in miniature. Both models look at " Sally", and an attribution graph would show both as "read Sally, say Sally". Only the QK circuits tell the two stories apart. Our run does not test which head of `attn-only-2l` is an induction head; [another test](circuits-random-tokens-test.md) shows that.

## The series in one page

One idea carries all of it: a transformer can be multiplied out into pieces, and the pieces can be read.

**The stream.** The [residual stream](part-1-the-residual-stream.md) is a shared channel. Every layer reads with a linear map and writes by adding, so layers that never touch still talk through virtual weights. A zero-layer model is only a table of word pairs, $$W_{\mathrm{U}} W_{\mathrm{E}}$$.

**One head.** [A head](part-2-one-attention-head.md) has four matrices. Its four matrices collapse into two: $$W_{\mathrm{QK}}$$ decides where to read, and $$W_{\mathrm{OV}}$$ decides what to move. Read through the embedding and unembedding, they become the QK and OV circuits, tables of tokens.

**One layer.** Freeze the attention patterns, and a one-layer model [multiplies out](part-3-paths-through-the-model.md). The logits are a direct path plus one term per head. These terms can be read as [skip-trigrams](part-4-one-layer-models.md). Many heads copy, and some tables have bugs.

**Two layers.** Now heads can [compose](part-5-two-layer-models.md) through their queries, keys or values, and the expansion grows a term for each pair. The circuit that matters most is a previous-token head feeding an induction head by K-composition. It lets a model repeat what it has seen.

**The open end.** MLP layers hold two thirds of the weights and do not multiply out. Superposition is the leading explanation of why their neurons are hard to read. Sparse autoencoders and transcoders recover readable features, and attribution graphs connect them with the same virtual weights and frozen patterns this paper introduced. And the 2025 method still needs the 2021 one to see why an induction head looks where it does.

> [!TAKEAWAYS]
> - An **attribution graph** shows which features pushed which, on one prompt.
> - An edge is the source's activation times a virtual weight. The edges add up exactly once the attention patterns and the rescaling steps are frozen, and transcoders stand in for the MLPs.
> - For the Dallas prompt, the graph shows "Texas" as a hidden middle step, next to a shortcut.
> - The graph does not say **why** a head looked where it looked. On "Aunt Sally" it misses the whole induction story.
> - So the QK circuits of the first paper are still needed.

## Check yourself

<details>
<summary>Why does a graph belong to one prompt only?</summary>

The attention patterns are frozen at the values of this prompt. Another prompt gives other patterns and other edges.

</details>

<details>
<summary>How do we know that "Texas" is used, and is not just there?</summary>

The authors replaced the "Texas" features by "California" features from a similar prompt. The model then answered "Sacramento", the capital of California. So the answer really depends on this hidden step.

</details>

<details>
<summary>Two models both look at "Sally" and say "Sally". Do they work in the same way?</summary>

Not necessarily. Our one-layer model uses a copying head. Our two-layer model uses head 1.6, an induction head, which looks there because "Aunt" stands before it.

</details>

**Try it yourself.** In the hand example, the head reads place 2 with weight 0.8 and not 0.5. Compute the edge from $$s$$ and the new sum. ($$2\times0.8=1.6$$, and $$1.6+0.3-0.2=1.7$$.)

Next: the whole story again, on [one page](circuits-the-whole-paper-on-one-page.md).

<details>
<summary>Run it yourself</summary>

The two scripts behind these five pages are [`circuits_part7.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part7.py) (all measurements on real models and the trained toy models) and [`circuits_part7_toy.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part7_toy.py) (the hand-sized examples). The first one downloads `gelu-1l`, `gelu-2l` and `gpt2` the first time, and reads the WikiText-103 test set (`Salesforce/wikitext` on Hugging Face). It runs on the CPU in about ten minutes. The screenshots of the later papers come from [`shots_part7_later.mjs`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/shots_part7_later.mjs).

```bash
pip install torch pandas pyarrow "transformer_lens<4"
python circuits_part7.py        # writes results/part7.json and results/part7_stdout.txt
python circuits_part7_toy.py    # writes results/part7_toy.json
```

<figure><img src="/img/papers/circuits/p7-run.png" alt="Terminal output of circuits_part7.py: the parameter counts, the in-context learning scores and the loss by token index, and the two MLP neurons of gelu-1l" loading="lazy" /><figcaption>The first 60 lines of the output of circuits_part7.py.</figcaption></figure>

<figure><img src="/img/papers/circuits/p7-toy-run.png" alt="Terminal output of circuits_part7_toy.py: GeLU is not linear, two features in one dimension, the trace and Frobenius norm of X Y and Y X, one sparse autoencoder feature by hand, and the in-context learning score of three windows" loading="lazy" /><figcaption>The first five examples of circuits_part7_toy.py.</figcaption></figure>

</details>

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Where Does This Leave Us?" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits) · [Circuit Tracing](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) · [On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
