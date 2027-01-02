---
title: "The DeepSeek-V3 Architecture, Piece by Piece"
description: "How DeepSeek-V3 holds 671 billion parameters but uses 37 billion per token: many small experts, a fair router, a compressed memory and a second prediction head."
date: 2026-11-10
tags: [deepseek, mixture-of-experts, mla, attention, llm, architecture]
series: "DeepSeek, From the Ground Up"
series_part: 2
motif: blocks
accent: "#4f8cff"
---

You ask DeepSeek-V3 a question, and it starts to write. For every token of the answer, the model reads about **37 billion** of its numbers. The other 634 billion sit still in memory and wait for a different token.

That one fact is the key to the whole design. A model that stores 671 billion parameters uses, for each token, the parameters of a model about 18 times smaller. The same design runs inside R1 and V3.1, and with one addition inside V3.2, all listed in [Part 1](deepseek-1-every-model-and-what-is-open.md). This page and the three after it take the design apart, piece by piece, and count every parameter from the real `config.json`.

{{SK:d2_map|The path of this page: the experts and the gate. The boxes below the line are the three pages that follow: blue for the next page, violet for the one after it, green for the last.}}

> [!TIP] The whole idea in one minute
> DeepSeek-V3 is a stack of 61 transformer layers. In 58 of them, the usual feed-forward block becomes **256 small experts plus 1 shared expert**. A router sends each token to only **8** of the 256. One small number for each expert, a **bias**, moves a little after every training step. It keeps all experts nearly equally busy, with almost no help from an extra loss term.
>
> Attention uses **MLA**: each token leaves only **576 numbers per layer** in memory. That is 70,272 bytes for all 61 layers, about 71 times less than plain multi-head attention with the same heads. Counted from the config: **671.03 billion** parameters in the main model, **37.55 billion** used per token.

## A map of the model

The frame is the standard transformer block: attention, then a feed-forward network. Each of the two has an RMSNorm before it and a residual connection around it. [Inside a Modern Language Model](inside-a-modern-language-model.md) covers that frame, and [Attention, Part 1](attention-1-self-attention.md) builds attention from scratch.

> [!DEFINITION] FFN and SwiGLU
> The feed-forward network (FFN) takes one hidden state of width $$d$$ and expands it to a wider middle layer of width $$w$$. It applies a non-linear function, then shrinks the result back to $$d$$. Modern models use SwiGLU, a version with **three** weight matrices. The gate and up matrices map $$d$$ numbers to $$w$$, and the down matrix maps $$w$$ back to $$d$$. So each holds $$d \times w$$ numbers. The output is $$W_{\mathrm{down}}\big[\mathrm{SiLU}(W_{\mathrm{gate}}\,x) \odot (W_{\mathrm{up}}\,x)\big]$$, where $$\odot$$ multiplies two vectors entry by entry and $$\mathrm{SiLU}(z) = z \cdot \mathrm{Sigmoid}(z)$$.
>
> The form comes from [Shazeer (2020)](https://arxiv.org/abs/2002.05202), who tested several such gates and kept the ones that scored best.

Because the FFN returns on every page of this series, count its parameters once. Each of the three matrices holds $$d \times w$$ numbers, and V3 adds no constants to them:

$$
\text{parameters of one FFN} = 3 \times d \times w
$$

Here $$d$$ is the width of the hidden state and $$w$$ is the width of the middle layer. Take a toy FFN with $$d = 4$$ and $$w = 8$$: it holds $$3 \times 4 \times 8 = 96$$ parameters. A dense layer of DeepSeek-V3 has $$d = 7{,}168$$ and $$w = 18{,}432$$ (both from `config.json`), so it holds $$3 \times 7{,}168 \times 18{,}432 = 396{,}361{,}728$$ parameters.

DeepSeek-V3 keeps the frame and changes what is inside it. The figure is the map for this page and the three after it.

{{FIG:block|The map of DeepSeek-V3 drawn from its config.json. Left: the whole model, from token ids to the next token, with 3 dense layers, 58 MoE layers and one multi-token prediction module. Right: one MoE layer. The two highlighted boxes, MLA and DeepSeekMoE, are the two big changes this part explains.}}

The paper draws the same picture with more detail.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §2.1, Figure 2 · page 7
> [![Figure 2 of the DeepSeek-V3 report: on the left a transformer block with RMSNorm, attention and a feed-forward network; on the right the DeepSeekMoE layer with shared and routed experts and a router, and below it Multi-Head Latent Attention with the cached latent vectors marked](/img/deepseek/papers/p2-v3-figure2.png)](/img/deepseek/papers/p2-v3-figure2.png)
>
> **What it says:** "Following DeepSeek-V2, we adopt MLA and DeepSeekMoE for efficient inference and economical training."
>
> **What it means:**
>
> Look at the left column first. It is an ordinary transformer block: RMSNorm, attention, add; RMSNorm, feed-forward, add. Nothing in the frame is new.
>
> The two dashed boxes on the right zoom into the two parts DeepSeek replaced. The top box swaps one big feed-forward network for many small "experts" (blue) and a few "shared" ones (green). A router picks a few experts per token. The bottom box is attention that stores a small striped "latent" vector instead of full keys and values. The stripes mark what is "Cached During Inference".
>
> The caption gives the motive in a few words each. MLA is for **efficient inference** (small memory while writing). DeepSeekMoE is for **economical training** (less arithmetic per token). This page and the three after it follow those two boxes.

The exact sizes are in the paper's list of hyper-parameters, and they match the released `config.json` field for field.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §4.2 · page 22
> [![The model hyper-parameters paragraph of the DeepSeek-V3 report, with the MoE layout and the 671B total, 37B activated parameter count highlighted](/img/deepseek/papers/p2-v3-hyper.png)](/img/deepseek/papers/p2-v3-hyper.png)
>
> **What it says:** 61 layers, hidden size 7,168, 128 heads. "We substitute all FFNs except for the first three layers with MoE layers." Each MoE layer has "1 shared expert and 256 routed experts", "8 experts will be activated for each token", and the model "comprises 671B total parameters, of which 37B are activated for each token."
>
> **What it means:**
>
> Every number on the map comes from this paragraph. Three layers keep a normal FFN; 58 get experts. Each expert is narrow (width 2,048 against 18,432 for a normal FFN). The last sentence is the headline, and [the count](#the-671b-and-37b-counted-from-configjson) checks it with a script.
>
> Note the phrase "except for the first three layers". The earlier DeepSeekMoE paper kept only the first layer dense, because "the load balance status converges especially slower for the first layer" (Dai et al., 2024, page 15). The V3 report does not say why it chose three.

## Why mixture of experts

A dense model has a hard rule: every parameter works on every token. If you want a model that knows more, you add parameters, and every token pays for all of them. Knowledge and cost grow together.

But a token does not need all the knowledge at once. The word "mitochondria" needs biology. The token `}` in a Python file needs code. A model could keep many specialist sub-networks and run only the few that matter for each token.

> [!DEFINITION] Expert and mixture of experts (MoE)
> An **expert** is one small FFN among many in the same layer. A **mixture of experts** layer holds many experts, runs only a few of them for each token, and adds their outputs. The experts that did not run cost memory, but no arithmetic.

> [!DEFINITION] Router (gate)
> A small learned layer that gives each expert a score for the current token. In DeepSeek-V3 it is one vector per expert, called a **centroid**. The score of expert $$i$$ is the dot product of the token's hidden state with centroid $$i$$, squeezed into the range 0 to 1.

The idea is old. Shazeer and colleagues trained a sparsely-gated MoE in 2017, and Google's GShard (Lepikhin et al., 2021) scaled it up. DeepSeek's change was about the **shape** of the experts, which the next section explains.

First, look at what MoE buys. Start with a toy layer. A dense FFN has a middle width of 4. Replace it with experts of width 2, and let each token use 2 of them. The work for one token is the same: a width of 4 in total.

Now build 16 such experts. A token still does the work of width 4, but the layer stores a width of 32, eight times more.

DeepSeek-V3 does the same with real sizes. A dense V3 layer has one SwiGLU FFN of width 18,432. An MoE layer has 257 experts of width 2,048. For each token, 9 of them run: 8 picked by the router plus 1 that always runs. And $$9 \times 2{,}048 = 18{,}432$$.

$$
\underbrace{3 \times 7{,}168 \times 18{,}432}_{\text{dense FFN}} = 396{,}361{,}728 = 9 \times \underbrace{3 \times 7{,}168 \times 2{,}048}_{\text{one expert}}
$$

Read it left to right. The dense FFN has $$3 \times d \times w$$ parameters with $$d = 7{,}168$$ and $$w = 18{,}432$$. One expert has the same $$d$$ and $$w = 2{,}048$$, which gives 44,040,192 parameters. Nine experts give $$9 \times 44{,}040{,}192 = 396{,}361{,}728$$, the same as the dense FFN. So a token does **the same FFN arithmetic** in a dense layer and in an MoE layer. The MoE layer just stores 257 experts where a token uses 9.

The router adds a little: 256 dot products of 7,168 numbers, which is 1,835,008 multiply-adds, under 0.5% of the layer.

{{FIG:dense_vs_moe|A dense FFN and a DeepSeekMoE layer from DeepSeek-V3, drawn to the same budget. Both cost 396.36 million multiply-adds per token. The MoE layer stores 11.32 billion parameters, 28.6 times more, and each token uses 9 of its 257 experts (highlighted).}}

That is the trade in one picture: same work per token, 28.6 times the parameters to learn with. The 28.6 is $$257 / 9$$. The price is memory, because all 257 experts must sit somewhere. There is also a new problem: someone has to decide which 9.

## DeepSeekMoE: many small experts, plus a shared one

Earlier MoE designs used large experts and sent each token to the best 2. The DeepSeekMoE paper calls this conventional top-2 routing. DeepSeek's January 2024 paper argued that this is the wrong shape, and changed it in two steps.

> [!PAPER] Dai et al. (2024), DeepSeekMoE · §3, Figure 2 · page 5
> [![Figure 2 of the DeepSeekMoE paper: (a) conventional top-2 routing over N experts, (b) the same experts split into 2N smaller ones with top-4 routing, (c) one of them turned into an always-on shared expert with top-3 routing](/img/deepseek/papers/p2-moe-figure2.png)](/img/deepseek/papers/p2-moe-figure2.png)
>
> **What it says:** Three versions of one MoE layer: (a) conventional top-2 routing, (b) fine-grained expert segmentation, (c) shared expert isolation. "Across these three architectures, the number of expert parameters and computational costs remain constant."
>
> **What it means:**
>
> Read the three panels left to right as one experiment with a fixed budget. In (a), a router picks 2 of $$N$$ big experts. In (b), each expert is cut in half, so there are $$2N$$ experts of half the size, and the router picks 4. The total parameters and the work per token have not changed.
>
> In (c), one of those small experts (green) is taken out of the competition. Every token always goes through it, and the router now picks only 3. Again, nothing about the budget changed. Only the **arrangement** did. The paper's claim is that arrangement alone makes the model better.

### Step 1: cut each expert into smaller pieces

> [!PAPER] Dai et al. (2024), DeepSeekMoE · §3.1 · page 5
> [![The fine-grained expert segmentation paragraph: each expert FFN is split into m smaller experts and the number of activated experts is raised m times](/img/deepseek/papers/p2-moe-segment.png)](/img/deepseek/papers/p2-moe-segment.png)
>
> **What it says:** "we segment each expert FFN into $$m$$ smaller experts by reducing the FFN intermediate hidden dimension to $$1/m$$ times its original size", and "increase the number of activated experts to $$m$$ times to keep the same computation cost."
>
> **What it means:**
>
> Think of a hospital with 16 general doctors, where each patient sees 2. Each doctor must know a bit of everything, because any patient may come in. Now replace them with 64 narrower specialists and let each patient see 8. The total staff hours are the same, but each specialist can focus.
>
> The paragraph before this one gives the reason in the authors' words: with few experts, one expert "will intend to learn vastly different types of knowledge in its parameters". Smaller experts can each hold one narrow kind of knowledge, and the router combines them per token.

Check that the cost really stays the same. A token uses $$K$$ experts of width $$w$$, and each holds $$3dw$$ parameters. Cut every expert into $$m$$ pieces of width $$w/m$$, and let the token use $$mK$$ pieces:

$$
\underbrace{3 \times d \times \frac{w}{m}}_{\text{one small expert}} \times \underbrace{m \times K}_{\text{small experts used}} = 3 \times d \times w \times K
$$

The $$m$$ below the line cancels the $$m$$ above it. That works because the width enters the count of an FFN only once. The paper states the result in words (§3.1); this line of algebra is ours.

By hand, take $$d = 4$$, $$w = 8$$, $$K = 2$$ and $$m = 4$$. Before: $$2 \times 96 = 192$$ parameters used. After: 8 small experts of $$3 \times 4 \times 2 = 24$$, which is 192 again. So a finer cut is free on paper, and the only question is whether it learns better.

The second reason is combinations. The experts of one token form a team, and more experts give many more possible teams. The count of teams is the binomial coefficient:

$$
\binom{n}{k} = \frac{n!}{k!\,(n-k)!}
$$

It counts the ways to choose $$k$$ things from $$n$$ when order does not matter. Here $$n$$ is the number of experts, $$k$$ is how many a token uses, and $$n!$$ means $$n \times (n-1) \times \dots \times 1$$.

The formula comes from picking the team one expert at a time. There are $$n$$ choices for the first, $$n - 1$$ for the second, and so on for $$k$$ picks. That product is $$n!/(n-k)!$$. But it counts AB and BA as two teams. A team of $$k$$ can be picked in $$k!$$ orders, so divide by $$k!$$. By hand, 2 of 4 experts: $$4 \times 3 = 12$$ ordered picks, each team counted twice, so 6 teams: AB, AC, AD, BC, BD, CD.

{{SCENE:ds_p2_split|One layer of 16 experts, seen from above. Raised blocks work for one token. Cutting each expert into four changes neither the size of the layer nor the work, only the number of possible teams. Press the three buttons and watch which blocks rise. Turn it with the mouse or a finger.}}

> [!PAPER] Dai et al. (2024), DeepSeekMoE · §3.1 · page 6
> [![The combinatorial argument: top-2 of 16 experts gives 120 combinations; top-8 of 64 smaller experts gives 4,426,165,368](/img/deepseek/papers/p2-moe-combos.png)](/img/deepseek/papers/p2-moe-combos.png)
>
> **What it says:** "A typical top-2 routing strategy can yield $$\binom{16}{2} = 120$$ possible combinations." With each expert split into 4, "the fine-grained routing strategy can yield $$\binom{64}{8} = 4{,}426{,}165{,}368$$ potential combinations."
>
> **What it means:**
>
> $$\binom{n}{k}$$ counts the ways to choose $$k$$ things from $$n$$ when order does not matter. Choosing 2 of 16 gives 120 teams. Choosing 8 of 64 gives about 4.4 billion. Same budget, 37 million times more ways to mix knowledge for each token.
>
> DeepSeek-V3 goes much further: 8 of 256 routed experts. Our script prints the count: $$\binom{256}{8} = 409{,}663{,}695{,}276{,}000$$, about 410 trillion possible teams in every MoE layer. That count is for a free choice. In training, V3 let a token use experts on at most 4 of 8 machines; the next page explains why. That limit leaves 71,614,201,382,880 teams, about 72 trillion. (We counted the teams that touch exactly 1, 2, 3 and 4 machines, and added the four counts.)

{{SK:d2_split|In short: cut each of 16 experts into 4, and let a token use 8 where it used 2. The size and the work stay the same. The possible teams go from 120 to 4,426,165,368.}}

### Step 2: one expert that every token uses

If every expert is small and specialised, where does common knowledge go? Grammar, frequent words and basic facts are useful for almost every token.

> [!PAPER] Dai et al. (2024), DeepSeekMoE · §3.2 · page 6
> [![The shared expert isolation paragraph: routed experts may all learn the same common knowledge, so some experts are made shared and every token is assigned to them](/img/deepseek/papers/p2-moe-shared.png)](/img/deepseek/papers/p2-moe-shared.png)
>
> **What it says:** Without shared experts, "multiple experts may converge in acquiring shared knowledge", which wastes parameters. So "each token will be deterministically assigned to these shared experts", and the router picks that many fewer routed experts.
>
> **What it means:**
>
> Back to the hospital. If every specialist must also know basic first aid, you pay for first aid 64 times. It is cheaper to hire one general nurse whom every patient sees, and let the specialists drop the basics.
>
> The shared expert is that nurse. It is not routed, so it can hold what every token needs. The routed experts are then free to differ from each other. The paper credits the first version of this idea to earlier systems work (Rajbhandari et al., 2022) and says DeepSeek approached it "from an algorithmic standpoint".

> [!DEFINITION] Routed expert and shared expert
> A **routed** expert runs only when the router picks it for a token. A **shared** expert runs for every token, with no router involved. DeepSeek-V3 has 256 routed experts and 1 shared expert in each MoE layer; its predecessor V2 had 160 and 2.

### The equations of one V3 MoE layer

Now the whole layer, as DeepSeek-V3 computes it. The idea in one sentence: score all 256 routed experts, keep the best 8, and add their weighted outputs to the shared expert's output. If you want each symbol below built from zero, [the maths page](deepseek-10-the-maths-from-zero.md) does that.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §2.1.2 · pages 8 and 9
> [![The DeepSeekMoE equations in the V3 report: the output is the input plus the shared experts plus the gated routed experts; gates are normalised top-K sigmoid affinities](/img/deepseek/papers/p2-v3-moe-eqs.png)](/img/deepseek/papers/p2-v3-moe-eqs.png)
> [![The paragraph after the equations, which defines every symbol and says V3 uses the sigmoid function and normalises the selected affinity scores](/img/deepseek/papers/p2-v3-sigmoid.png)](/img/deepseek/papers/p2-v3-sigmoid.png)
>
> **What it says:** Equations 12 to 15. "Slightly different from DeepSeek-V2, DeepSeek-V3 uses the sigmoid function to compute the affinity scores, and applies a normalization among all selected affinity scores to produce the gating values."
>
> **What it means:**
>
> Four lines, four jobs. Equation 15 scores every routed expert for this token. Equation 14 keeps the top $$K_r = 8$$ scores and sets the rest to zero. Equation 13 rescales the 8 kept scores so they add up to 1. Equation 12 runs the shared expert and the 8 chosen experts, weights each routed output by its gate, and adds everything to the input.
>
> V2 used softmax for the scores, which makes all 160 scores compete for a total of 1. Sigmoid gives each expert an independent score between 0 and 1. The report does not explain the switch. The paper that introduced the bias rule of the next page does; its two reasons follow the first equation below.

The idea of a layer that adds up experts with weights is older. Shazeer et al. (2017) write it in their Equation 1 as $$y = \sum_i G(x)_i E_i(x)$$: the output of each expert, times its gate. The lines below are the V3 report's Equations 12 to 15, with a shorter list inside $$\mathrm{Topk}$$. They are design choices, so there is nothing to prove. What we can ask is why each one has this form.

Take the four lines in the order the model runs them. **First, the score.**

$$
s_{i,t} = \mathrm{Sigmoid}(u_t^{\top} e_i), \qquad \mathrm{Sigmoid}(x) = \frac{1}{1 + e^{-x}}
$$

- $$u_t$$ is the hidden state of token $$t$$ as it enters the layer (7,168 numbers).
- $$e_i$$ is the centroid of routed expert $$i$$, also 7,168 numbers. $$u_t^{\top} e_i$$ is their dot product: multiply the numbers in pairs and add.
- The sigmoid squeezes any number into the range 0 to 1. $$s_{i,t}$$ is the **affinity**: how well token $$t$$ matches expert $$i$$.

By hand: a dot product of 0 gives $$1/(1+1) = 0.5$$. A dot product of 2 gives $$1/(1 + e^{-2}) = 0.88$$, and $$-1$$ gives 0.27. A larger dot product always gives a larger affinity, because $$e^{-x}$$ shrinks when $$x$$ grows.

Why a sigmoid, and not the softmax of V2? Wang et al. (2024, Appendix C) give two reasons. Their softmax gate had a higher perplexity, which is worse, at a similar balance. And with a softmax, the gap between two experts depends on the scores of all the others, so a bias is hard to set.

(Perplexity is $$e$$ to the power of the mean loss for each token. Lower means better predictions.)

You can see the second reason by hand. A softmax turns raw scores $$z_i$$ into shares, $$e^{z_i} / \sum_j e^{z_j}$$. Two experts have dot products 1 and 0. With a softmax their scores are 0.73 and 0.27, a gap of 0.46.

Now a third expert joins with a dot product of 3. The first two fall to 0.11 and 0.04, a gap of 0.07, although nothing about them changed. With a sigmoid they are 0.73 and 0.50 in both cases.

**Second, keep the top 8 and rescale.**

$$
g'_{i,t} = \begin{cases} s_{i,t} & s_{i,t} \in \mathrm{Topk}(\{s_{j,t}\}, K_r) \\ 0 & \text{otherwise} \end{cases}, \qquad
g_{i,t} = \frac{g'_{i,t}}{\sum_{j=1}^{N_r} g'_{j,t}}
$$

- $$\mathrm{Topk}(\cdot, K_r)$$ picks the $$K_r$$ largest scores. The report writes the set with score values. The code works with the numbers of the experts, so it takes exactly $$K_r$$ of them even when two scores are equal. $$K_r = 8$$ is how many routed experts each token uses.
- $$g'_{i,t}$$ is the score if expert $$i$$ is in that set, and 0 if it is not.
- $$N_r = 256$$ is the number of routed experts. The sum runs over all of them, but only 8 terms are not zero.
- $$g_{i,t}$$ is the **gate**: the kept score divided by the sum of the kept scores.

The 8 gates add up to 1, because their sum is the sum of the kept scores divided by itself. This step has a purpose. Sigmoid scores do not add up to a fixed total. Four kept scores of 0.9 add up to 3.6, and four of 0.3 add up to 1.2. Without the division, the weights of the first token would add up to three times those of the second. The same expert outputs would then count three times as much.

**Third, mix.**

$$
h'_t = u_t + \sum_{i=1}^{N_s} \mathrm{FFN}^{(s)}_i(u_t) + \sum_{i=1}^{N_r} g_{i,t}\, \mathrm{FFN}^{(r)}_i(u_t)
$$

- $$h'_t$$ is what leaves the layer. The first term, $$u_t$$, is the residual connection: the input passes through unchanged. The paper writes one symbol $$u_t$$ everywhere. In the released code, the router and the experts read $$u_t$$ after an RMSNorm, and the residual term is $$u_t$$ before it.
- $$N_s = 1$$ shared expert. $$\mathrm{FFN}^{(s)}_i$$ is that expert, a SwiGLU of width 2,048. It has no gate.
- $$\mathrm{FFN}^{(r)}_i$$ is routed expert $$i$$. Its output is multiplied by its gate. A gate of 0 means the expert does not run at all.

> [!DEFINITION] Affinity and gate
> The **affinity** $$s_{i,t}$$ is the router's raw score of expert $$i$$ for token $$t$$. The **gate** $$g_{i,t}$$ is the weight actually used to mix that expert's output. It is zero for experts that were not picked, and the rescaled affinity for the 8 that were.

A worked example small enough to check. A toy layer has 6 routed experts and $$K_r = 4$$. For one token the affinities are 0.90, 0.60, 0.55, 0.30, 0.20 and 0.10. The top 4 are 0.90, 0.60, 0.55 and 0.30, and their sum is 2.35. So the gates are $$0.90/2.35 = 0.383$$, then 0.255, 0.234 and 0.128. They add up to 1.

The other two experts get a gate of 0. Now mix. To keep it small, let each output be one number. The input is 1.0, the shared expert gives 0.5, and the four chosen experts give 2, $$-1$$, 0 and 1. The routed part is $$(0.90 \times 2 - 0.60 \times 1 + 0.55 \times 0 + 0.30 \times 1)/2.35 = 0.638$$. So the layer output is $$1.0 + 0.5 + 0.638 = 2.138$$.

How does the router learn, when picking an expert is a yes or a no? It learns through the gates of the experts that were picked. Write $$E_k$$ for the output of chosen expert $$k$$, $$S$$ for the sum of the kept scores, and $$R = \sum_i s_i E_i / S$$ for the routed part. While the set of chosen experts stays the same, the rule for the slope of a fraction gives (this step is ours):

$$
\frac{\partial R}{\partial s_k} = \frac{E_k}{S} - \frac{\sum_i s_i E_i}{S^2} = \frac{E_k - R}{S}
$$

So a higher score for expert $$k$$ pulls the mix toward the output of $$k$$. If that lowers the loss, training raises $$s_k$$, and the centroid $$e_k$$ moves toward this kind of token. In the example, the first expert gives $$(2 - 0.638)/2.35 = 0.579$$. An expert that was not picked gets no such signal from this token. That is why an unlucky expert can stay unlucky, and why the next page is needed.

One detail is only in the code. The released model multiplies the 8 gates by `routed_scaling_factor = 2.5` from the config. So in practice the 8 gates of a token add up to 2.5, not 1. The V3 report says only that it "multiplies additional scaling factors at the width bottlenecks", as V2 did (page 22). The V2 paper names those places: the compressed latent vectors and "the intermediate hidden states of routed experts" (page 12).

Now the real numbers. We sent one random token through a router of V3's shape with random weights (`part2_router.py`). Its 256 affinities lie between 0.23 and 0.78. The 8 gates lie between 0.29 and 0.33, and they add up to 2.5.

{{SK:d2_gate|In short: 256 scores go in. The best 8 stay, are rescaled to add up to 1, and are multiplied by 2.5. The 8 gates of the token come out.}}



> [!TAKEAWAYS]
> - DeepSeek-V3 has 61 layers: 3 with a dense FFN and 58 with DeepSeekMoE.
> - An MoE layer gives each token **1 shared + 8 of 256 routed** experts. Since $$9 \times 2{,}048 = 18{,}432$$, a token does the same arithmetic as in a dense layer, with 28.6 times the parameters available.
> - **Fine-grained experts** give many more possible teams: $$\binom{256}{8} \approx 4.1 \times 10^{14}$$. The **shared expert** holds common knowledge so routed experts can specialise.
> - V3 scores experts with a **sigmoid** and rescales the 8 chosen gates to add up to 1. The released code then multiplies them by 2.5 (`routed_scaling_factor`), a value the V3 report does not give.

Next: a router that is free to choose will overload a few experts. [Keeping 256 experts busy](deepseek-2-the-v3-architecture.md#load-balancing-keeping-256-experts-busy) shows how one small number for each expert prevents that. It also shows why a token may use only 4 of the 8 machines.

## References

- Dai et al. (2024), *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models*. [arXiv:2401.06066](https://arxiv.org/abs/2401.06066)
- DeepSeek-AI (2024), *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*. [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- DeepSeek-AI (2024), *DeepSeek-V3 Technical Report*. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- Wang et al. (2024), *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts*. [arXiv:2408.15664](https://arxiv.org/abs/2408.15664)
- Shazeer et al. (2017), *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*. [arXiv:1701.06538](https://arxiv.org/abs/1701.06538)
- Shazeer (2020), *GLU Variants Improve Transformer*. [arXiv:2002.05202](https://arxiv.org/abs/2002.05202)
- DeepSeek-V3 model card, config.json and weight notes: [huggingface.co/deepseek-ai/DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3), [README_WEIGHTS.md](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/README_WEIGHTS.md)
- DeepSeek-V3 reference inference code: [inference/model.py](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)
- Our script: `code/deepseek/part2_router.py`

<!--PAGE
slug: deepseek-keeping-the-experts-busy
title: "Keeping 256 Experts Busy, on at Most 4 Machines"
description: "How DeepSeek-V3 keeps all 256 experts of a layer in use with one small bias for each, and why a token may use experts on only 4 of 8 machines."
-->

[The page before this one](deepseek-2-the-v3-architecture.md) built one MoE layer of DeepSeek-V3: 256 routed experts, 1 shared expert, and a router that sends each token to 8 of the 256. This page is about one risk of that design. A router that learns can send nearly every token to a few experts.

In our simulation of an unbalanced router, the busiest expert got **678** tokens of a batch where its fair share was 128, and 6 experts got none. V3's remedy is one number for each expert, moved by 0.001 after every step. The last section adds a limit from the hardware: a token may use experts on at most 4 of the 8 machines.

> [!TIP] The whole idea in one minute
> Each routed expert has a **bias**. It is added to the expert's score when the router chooses the top 8, and to nothing else. After each training step, until the last 500 billion tokens, the bias of an expert goes down by 0.001 if the expert got more tokens than the average, and up by 0.001 if it got fewer. No gradient is involved in this rule, so it costs the model no learning effort. V3 keeps one very weak loss term beside it, as a safety net.

A reminder of three symbols from the page before. $$s_{i,t}$$ is the **affinity**: the router's score of expert $$i$$ for token $$t$$, a number between 0 and 1. $$K_r = 8$$ is how many of the $$N_r = 256$$ routed experts a token uses. $$g_{i,t}$$ is the **gate**, the weight of expert $$i$$ in the output; it comes from the affinity of the chosen experts.

## Load balancing: keeping 256 experts busy

A learned router has a bad habit. Early in training, a few experts happen to be slightly better. The router sends them more tokens, so they train more and get better still. The others get few tokens and stay weak.

> [!PAPER] Dai et al. (2024), DeepSeekMoE · §3.3 · page 7
> [![The load balance paragraph: learned routing risks routing collapse, where the model always selects only a few experts, and load imbalance across devices; it introduces an expert-level balance loss](/img/deepseek/papers/p2-moe-collapse.png)](/img/deepseek/papers/p2-moe-collapse.png)
>
> **What it says:** Learned routing risks "routing collapse (Shazeer et al., 2017), i.e., the model always selects only a few experts, preventing other experts from sufficient training." Also, across devices, "load imbalance can exacerbate computation bottlenecks."
>
> **What it means:**
>
> There are two separate harms. The first is about learning: unused experts are wasted parameters, so the model behaves like a much smaller one. The second is about speed: if one GPU holds the popular experts, every other GPU waits for it at every layer. One slow GPU sets the pace for 64.

> [!DEFINITION] Expert load and routing collapse
> An expert's **load** is how many tokens it receives in a batch. **Routing collapse** is the end state where a few experts take almost all tokens.

The fair share is simple to compute. Every token makes $$K_r$$ picks, and the picks are spread over $$N_r$$ experts:

$$
\overline{\mathrm{load}} = \frac{T \times K_r}{N_r}
$$

Here $$T$$ is the number of tokens in the batch. A toy case: 10 tokens that each pick 2 of 4 experts make 20 picks, so the fair share is 5 tokens per expert. In our simulation below, a batch has 4,096 tokens, so the fair share is $$4{,}096 \times 8 / 256 = 128$$ tokens per expert.

The usual remedy adds a second term to the training loss, an **auxiliary loss**, that is small when the load is even. DeepSeek-V2 used one. The V3 report sets out the problem with it in one sentence, and then replaces it.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §2.1.2 · page 9
> [![The auxiliary-loss-free load balancing paragraph: an auxiliary loss that is too large impairs performance; V3 adds a bias term b_i to each affinity for top-K routing only, and moves it by gamma after each step depending on the expert's load](/img/deepseek/papers/p2-v3-auxfree.png)](/img/deepseek/papers/p2-v3-auxfree.png)
>
> **What it says:** "too large an auxiliary loss will impair the model performance". So "we introduce a bias term $$b_i$$ for each expert" and add it to the affinities to choose the top-K. "Note that the bias term is only used for routing." At the end of each step, "we will decrease the bias term by $$\gamma$$ if its corresponding expert is overloaded, and increase it by $$\gamma$$ if its corresponding expert is underloaded".
>
> **What it means:**
>
> The auxiliary loss has a hidden cost. Its gradient flows into the router, and from there into the model. Part of the model's learning effort goes into "be balanced" instead of "predict the next token". Turn it up and balance improves, but quality drops. Turn it down and experts collapse.
>
> V3's idea is to take nearly all of the balancing out of the loss. Each expert gets one extra number, a bias, that is **not learned** by gradient descent. A plain rule moves it, like a thermostat. Too many tokens last step means a slightly lower bias; too few means a slightly higher one.
>
> The bias changes **which** experts are picked. It is never added to a gate: the gate still uses the original $$s_{i,t}$$. So the model's output for a given choice of experts is untouched by balancing. A gate can still change when the bias swaps another expert of the same token, because the 8 kept scores are rescaled together.

### The bias rule, written out

The idea in one sentence: add a small number $$b_i$$ to each expert's score when choosing. After every step, move that number against the expert's load.

$$
g'_{i,t} = \begin{cases} s_{i,t} & s_{i,t} + b_i \in \mathrm{Topk}(\{s_{j,t} + b_j\}, K_r) \\ 0 & \text{otherwise} \end{cases}
\qquad\quad
b_i \leftarrow b_i - \gamma \cdot \mathrm{sign}\big(\mathrm{load}_i - \overline{\mathrm{load}}\big)
$$

- $$b_i$$ is expert $$i$$'s bias. It starts at 0 and is stored in the released weights as `e_score_correction_bias`.
- $$\mathrm{load}_i$$ is the number of tokens expert $$i$$ got in the whole batch of this step; $$\overline{\mathrm{load}}$$ is the fair share.
- $$\gamma$$ is the **bias update speed**. $$\mathrm{sign}(x)$$ is $$+1$$ if $$x > 0$$, $$-1$$ if $$x < 0$$ and 0 if $$x = 0$$.
- The arrow $$\leftarrow$$ means "replace the old value with the new one".

The left half is the choosing rule, Equation 16 of the V3 report: rank experts by $$s + b$$, but keep $$s$$ as the gate. The right half is the thermostat, which the report describes in words. The sign form is Algorithm 1 of the paper that introduced the method (Wang et al., 2024, page 4). That paper calls the speed an update rate $$u$$ and writes $$b_i + u \cdot \mathrm{sign}(\overline{\mathrm{load}} - \mathrm{load}_i)$$. The gap is turned around and the minus became a plus, so it is the same rule.

Why only the sign, and not a larger step for a larger gap? This is a choice, and Wang et al. tested the other one (their Table 3). A step in proportion to the gap balanced slightly better, with a best MaxVio of 0.028 against 0.044. (MaxVio, defined below, is 0 for perfect balance.) But it did not predict better: a perplexity of 9.51 to 9.53 against 9.50. The speed is a choice too. At 0.0001 the balance came slowly, and at 0.01 the loads swung late in training.

{{SK:d2_loop|In short: route a batch, count the tokens of each expert, move each bias by 0.001 against its load, and repeat. No gradient is involved.}}

A worked example of the right half, with $$\gamma = 0.001$$ and a fair share of 128. An expert that got 170 tokens is above 128, so its bias goes from 0 to $$-0.001$$. If it stays overloaded for 20 steps, its bias reaches $$-0.020$$. An expert that got 89 tokens moves the other way, to $$+0.001$$.

Now the left half, with two experts, A and B. A has the higher score. When does the bias hand the token to B? When B wins with the biases added. Move $$s_B$$ to the left and $$b_A$$ to the right, and the condition is easy to read:

$$
s_A + b_A < s_B + b_B \quad\Longleftrightarrow\quad s_A - s_B < b_B - b_A
$$

So the token moves only if the gap in scores is smaller than the gap in biases. After some steps in which A was overloaded, let $$b_A = -0.003$$ and $$b_B = +0.003$$, a gap of 0.006. A token that scores A at 0.62 and B at 0.60 has a gap of 0.02, so A still wins (0.617 against 0.603). A second token scores A at 0.604 and B at 0.600, a gap of 0.004. It goes to B (0.601 against 0.603). If it had stayed with A, its gate would still come from 0.604, not from 0.601.

With biases this small, only close calls flip. But one step can widen the gap in biases by $$2\gamma = 0.002$$, when A goes down and B goes up. So after more than 10 such steps, even the first token flips. Our simulation below ends with biases from −0.104 to +0.245, wide enough for calls that were not close.

{{SK:d2_tip|In short: the bias is a small weight on the pan. It decides a close call and leaves a clear call alone.}}

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §4.2 · page 23
> [![The training hyper-parameters: routed experts of each layer on 64 GPUs in 8 nodes; at most 4 nodes per token; bias update speed 0.001 for the first 14.3T tokens and 0.0 for the last 500B; balance loss alpha 0.0001](/img/deepseek/papers/p2-v3-gamma.png)](/img/deepseek/papers/p2-v3-gamma.png)
>
> **What it says:** The routed experts of each layer are "uniformly deployed on 64 GPUs belonging to 8 nodes", each token goes to "at most 4 nodes", and the "bias update speed $$\gamma$$" is 0.001 for the first 14.3T tokens and 0.0 for the remaining 500B. The balance loss uses $$\alpha = 0.0001$$.
>
> **What it means:**
>
> A step of 0.001 is tiny next to affinities between 0 and 1. That is on purpose: the bias moves a little every step and only tips close calls. Over thousands of steps it can still move a lot.
>
> Setting $$\gamma$$ to zero for the last 500 billion tokens freezes the biases. The router itself can still learn through its centroids; only the balancing stops. The model then serves with these biases. The value $$\alpha = 0.0001$$ shows how little V3 still relies on the auxiliary loss.

### A simulation: watch the bias even out the load

We cannot train V3, but we can simulate its router. `part2_balance.py` builds a V3-shaped router (256 experts, top-8) with random centroids. To make some experts "popular", it adds a fixed random offset to each expert's score, as a trained router might have. Each step, a fresh batch of 4,096 random tokens arrives. Here is the core loop:

```python
def step(offset, bias):
    u = rng.normal(0, 1, (T, D))
    s = 1 / (1 + np.exp(-(u @ centroids.T + offset)))    # affinities s_i,t (sigmoid)
    ids = np.argpartition(-(s + bias), K, axis=1)[:, :K]  # top-8 of s + b
    load = np.bincount(ids.ravel(), minlength=E)         # tokens each expert received
    return s, ids, load
```

and the update, applied after each step exactly as the paper describes it, with $$\gamma = 0.001$$:

```python
        if balance:                                       # V3's rule, applied at the end of every step
            bias -= GAMMA * np.sign(load - load.mean())
```

We measure imbalance with **MaxVio** (maximal violation), the measure of Wang et al. (2024).

$$
\mathrm{MaxVio} = \frac{\max_i \mathrm{load}_i - \overline{\mathrm{load}}}{\overline{\mathrm{load}}}
$$

This is their Equation 4. It says how far the busiest expert is above the fair share, as a fraction of the fair share. $$\max_i \mathrm{load}_i$$ is the load of the busiest expert. By hand: with a fair share of 10 and a busiest expert at 15, MaxVio is $$(15 - 10)/10 = 0.5$$. MaxVio = 0 is perfect balance. MaxVio = 1 means the busiest expert gets twice its share of tokens. That is a risk for speed: unless the other experts on its GPU are quiet, that GPU has more work than the others, and they wait for it.

```text
== A no balancing ==
  MaxVio: step 1 3.99, step 100 4.10, step 400 4.30
  tokens per expert at the last step: fair share 128, busiest 678, idlest 0, experts with no token 6
  busiest 8 experts take 13.0% of all assignments (fair: 3.1%)
  balance loss L_Bal (alpha = 1e-4): first step 1.114e-04, last step 1.114e-04

== B bias rule ==
  MaxVio: step 1 3.88, step 100 0.35, step 400 0.33
  tokens per expert at the last step: fair share 128, busiest 170, idlest 89, experts with no token 0
  busiest 8 experts take 3.8% of all assignments (fair: 3.1%)
  balance loss L_Bal (alpha = 1e-4): first step 1.115e-04, last step 1.002e-04
  bias range after 400 steps: -0.104 to +0.245; correlation with the popularity offset: -0.87
```

Without balancing, the busiest expert gets 678 tokens against a fair share of 128, and 6 experts get none. That is a MaxVio of $$(678 - 128)/128 = 4.30$$. With the bias rule, the first step looks as bad: the busiest expert gets 625 tokens, a MaxVio of 3.88. Then MaxVio falls to 0.35 by step 100. After that it moves between 0.20 and 0.45 from batch to batch. At step 400 the busiest expert gets 170 tokens, the idlest 89, and MaxVio is $$(170 - 128)/128 = 0.33$$.

{{SCENE:ds_p2_load|The 256 routed experts of one MoE layer as a field of bars. "No balancing": the height of a bar is the number of tokens the expert received in one batch, and a few bars tower over the rest (busiest 678, 6 at zero). "Bias rule": the same field at step 1 (busiest 625) and at step 400 of the bias rule, where every bar is between 89 and 170, near the fair share of 128.}}

{{FIG:maxvio|MaxVio in our simulation over 400 steps. Without balancing it stays near 4: the busiest expert does about five times its fair share. With the bias rule it falls below 0.4 in about 100 steps.}}

Two lines of the output deserve a closer look. The biases end up strongly anti-correlated with the hidden popularity offsets (−0.87). The rule found the popular experts and pushed them down, without ever seeing the offsets. And MaxVio does not reach 0, because each batch is random.

How much unevenness does chance alone make? Suppose the router were perfectly fair, so every token picks a given expert with the chance $$p = 8/256 = 1/32$$. One token adds 1 to the load with chance $$p$$, and 0 otherwise. The variance of that is $$p - p^2 = p(1-p)$$: the mean of the square, minus the square of the mean. For independent tokens the variances add, so $$T$$ tokens give $$T\,p\,(1-p)$$. The usual spread, the standard deviation, is the square root:

$$
\sqrt{T\,p\,(1-p)} = \sqrt{4{,}096 \times \tfrac{1}{32} \times \tfrac{31}{32}} = 11.1 \text{ tokens}
$$

So a fair router still gives loads of about $$128 \pm 11$$, and the busiest of 256 experts sits a few of those spreads above the mean. A larger batch helps: four times the tokens give four times the mean but only twice the spread.

> [!WARNING] What the simulation does not show
> Our router never learns; only the bias moves. It shows the balancing mechanism, not its effect on model quality. For quality we need measurements from real training. Wang et al. report them for models of 1B and 3B parameters, and the V3 report for larger ones. Both are in the section on the balance loss below.

## The balance loss that V3 kept, and what balance costs

The bias rule replaced an older remedy, but V3 still keeps a very weak version of it. So it is worth understanding.

### The classic fix: an auxiliary loss

The idea in one sentence: add a penalty to the training loss. The penalty grows when an expert is both busy and well liked by the router. The idea goes back to earlier MoE models such as GShard, which the V3 report cites. Here is V3's version, the sequence-wise balance loss (Equations 17 to 20, with Equation 19 written inside $$P_i$$):

$$
\mathcal{L}_{\mathrm{Bal}} = \alpha \sum_{i=1}^{N_r} f_i P_i, \qquad
f_i = \frac{N_r}{K_r T} \sum_{t=1}^{T} \mathbb{1}\big(\text{token } t \text{ picks expert } i\big), \qquad
P_i = \frac{1}{T} \sum_{t=1}^{T} \frac{s_{i,t}}{\sum_{j} s_{j,t}}
$$

- $$T$$ is the number of tokens in one sequence; $$N_r$$ and $$K_r$$ are 256 and 8 as before.
- $$\mathbb{1}(\cdot)$$ is 1 when the statement inside is true and 0 when it is false. So the sum in $$f_i$$ counts the tokens that pick expert $$i$$. In the paper's Equation 18, "picks" means the top $$K_r$$ by affinity alone, without the bias. Our script counts the experts that were really used.
- $$f_i$$ is expert $$i$$'s **load**, scaled so that the fair share is exactly 1.0. It is the count divided by the fair share $$T K_r / N_r$$ from above.
- $$P_i$$ is expert $$i$$'s average **normalised affinity**: how much the router likes it, on average. The shares of one token add up to 1, so all the $$P_i$$ together add up to 1 as well.
- $$\alpha$$ is the balance factor, the strength of this term.

A worked example, from `part2_balance.py`: 4 experts, each token picks 1, and 4 tokens with the same affinities in both cases.

```text
== Worked example of the balance loss: 4 experts, each token picks 1, 4 tokens ==
  collapsed (picks 0,0,0,3): f = [3.0, 0.0, 0.0, 1.0]  P = [0.48, 0.111, 0.185, 0.223]  sum f*P = 1.664
  balanced  (picks 0,1,2,3): f = [1.0, 1.0, 1.0, 1.0]  P = [0.48, 0.111, 0.185, 0.223]  sum f*P = 1.000
```

We set the picks by hand here, to change the loads and nothing else. When expert 0 takes 3 of 4 tokens, its load is $$\tfrac{4}{1 \times 4} \times 3 = 3.0$$. The sum is $$3.0 \times 0.480 + 1.0 \times 0.223 = 1.664$$ (the script uses the unrounded values of $$P$$). When every expert takes one token, every $$f_i$$ is 1 and the sum is just $$\sum P_i = 1.000$$. So the collapsed case costs 66% more.

In the real loss the picks follow from the affinities. Two experts, two tokens and one pick show it. If both tokens have the affinities $$(0.9, 0.1)$$, expert A is picked twice: $$f = (2, 0)$$ and $$P = (0.9, 0.1)$$, so the sum is 1.8. If the second token has $$(0.1, 0.9)$$, then $$f = (1, 1)$$, $$P = (0.5, 0.5)$$ and the sum is 1.0.

### Which way the loss pushes

A higher cost is not yet a push. Training follows the slope, so we need the slope of this loss with respect to one affinity. The report does not print it; the steps below are ours.

The load $$f_i$$ is a count. A tiny change of an affinity does not change a count, so $$f_i$$ acts as a fixed number. Look at one token, and write $$S = \sum_j s_j$$ for the sum of its affinities. Its part of the loss is $$\sum_i f_i\, s_i / S$$, times the constant $$\alpha / T$$. Now raise one affinity $$s_k$$ a little. The top of the fraction grows by $$f_k$$ times the change, and the bottom $$S$$ grows too. The rule for the slope of a fraction gives:

$$
\frac{\partial}{\partial s_k} \sum_i f_i\, \frac{s_i}{S} = \frac{f_k}{S} - \frac{\sum_i f_i\, s_i}{S^2} = \frac{1}{S} \Big( f_k - \sum_i f_i\, \frac{s_i}{S} \Big)
$$

The last sum is a mean of the loads, where each expert counts by how much this token likes it. So the slope compares the load of expert $$k$$ with that mean. Above the mean, the slope is positive, and training lowers $$s_k$$. Below it, training raises $$s_k$$. When every load is 1, the mean is 1 and every slope is 0: a balanced router feels no push.

By hand, the first token of the collapsed case has the affinities 0.9, 0.1, 0.1 and 0.1, so $$S = 1.2$$ and the shares are 0.75 and three times 0.083. The loads are 3, 0, 0 and 1, so the mean is $$3 \times 0.75 + 1 \times 0.083 = 2.333$$. The busy expert 0 gets a slope of $$(3 - 2.333)/1.2 = +0.556$$ and is pushed down. The idle expert 1 gets $$(0 - 2.333)/1.2 = -1.944$$ and is pulled up.

The real numbers: V3 sets $$\alpha = 0.0001$$ (page 23). In our simulation above, the sum $$\sum f_i P_i$$ over one batch, with the picks that were really made, is 1.114 with no balancing and 1.002 after 400 steps of the bias rule. Multiplied by $$\alpha$$, that is the `L_Bal` line of the output: $$1.114 \times 10^{-4}$$ and $$1.002 \times 10^{-4}$$.

That slope is also the trouble with this loss: it flows through the router into the rest of the model, and competes with the slope that improves the predictions. Wang et al. measured both sides on a model of 1B parameters (their Table 2). The loss-controlled model reached a validation perplexity of 9.56 with a MaxVio of 0.72 over the validation set. The bias rule reached 9.50 with a MaxVio of 0.04. Lower is better for both.

### A harsher test: a router that collapses

We also ran a harsher toy. We added a "rich get richer" feedback: after each step, every expert's popularity grows with its load, as if busy experts learned faster. This is our assumption, made to show collapse, not a model of real training.

```text
== C feedback, no balancing ==
  MaxVio: step 1 4.29, step 100 31.00, step 400 31.00
  tokens per expert at the last step: fair share 128, busiest 4096, idlest 0, experts with no token 248
  busiest 8 experts take 100.0% of all assignments (fair: 3.1%)

== D feedback + bias rule ==
  MaxVio: step 1 4.27, step 100 20.03, step 400 0.34
  tokens per expert at the last step: fair share 128, busiest 171, idlest 4, experts with no token 0
```

Without balancing, the router collapses completely: 8 experts take every token, and 248 are dead. MaxVio reaches 31, its maximum. An expert can get each token at most once, so its load is at most $$T$$. Put that into the formula, and the batch size cancels:

$$
\mathrm{MaxVio}_{\max} = \frac{T - T K_r / N_r}{T K_r / N_r} = \frac{N_r}{K_r} - 1 = \frac{256}{8} - 1 = 31
$$

With the bias rule, the same feedback still causes a bad start (MaxVio 20 at step 100). But the biases catch up, and by step 400 every expert is back in use.

{{FIG:load_bars|Tokens per expert in one batch, all 256 experts sorted from busiest to idlest, from our simulation without the feedback. Top: no balancing; the busiest expert gets 678 tokens and 6 get none. Bottom: after 400 steps of the bias rule with gamma = 0.001; every expert gets between 89 and 170 tokens, near the fair share of 128.}}

### What balance costs in quality

The bias rule balances over the whole **batch**. The auxiliary loss in V2 balanced each **sequence**. That difference turns out to matter.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §4.5.3 · page 27
> [![The batch-wise versus sequence-wise load balance discussion: batch-wise balancing is more flexible and lets experts specialise by domain; validation losses of 2.258 with a sequence-wise auxiliary loss against 2.253 with the auxiliary-loss-free method on 1B MoE models](/img/deepseek/papers/p2-v3-batchwise.png)](/img/deepseek/papers/p2-v3-batchwise.png)
>
> **What it says:** Batch-wise balancing "does not enforce in-domain balance on each sequence", and this flexibility "allows experts to better specialize in different domains". On 1B MoE models, validation loss is 2.258 with a sequence-wise auxiliary loss, 2.253 with the auxiliary-loss-free method, and 2.253 with a batch-wise auxiliary loss.
>
> **What it means:**
>
> Think of a sequence of Python code. A per-sequence rule forces it to spread its tokens over all experts, including those that learned poetry. A per-batch rule only asks that the whole batch, code and poetry together, comes out even. Then the code experts can take most of a code sequence.
>
> The last result is the honest part. A batch-wise auxiliary loss does as well as the bias method (2.253 both). So the gain comes mainly from balancing over the batch. The bias method is one clean way to do that, with no gradient into the model.

The report's ablation (Table 5, page 27) compares the two methods on larger models. At 228.7B total parameters and 578B training tokens, the auxiliary-loss-free model scores higher on most benchmarks. For example, HumanEval goes from 40.2 to 46.3 and GSM8K from 70.7 to 74.5. It is not better everywhere: MMLU drops from 68.3 to 67.2.

V3 still keeps a very weak sequence-wise loss as a safety net. It is the same $$f_i P_i$$ loss we worked through above, with $$T$$ as the length of one sequence. With $$\alpha = 0.0001$$ it pulls on the model in every step, but hardly. Its stated purpose is to prevent an extreme imbalance inside one sequence. The bias does the real work.

<details><summary>Research notes: the paper's own lines on the sequence-wise loss</summary>

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §2.1.2 · page 9
> [![The complementary sequence-wise auxiliary loss, equations 17 to 20, used to prevent extreme imbalance within any single sequence, with an extremely small balance factor](/img/deepseek/papers/p2-v3-seqloss.png)](/img/deepseek/papers/p2-v3-seqloss.png)
>
> **What it says:** "to prevent extreme imbalance within any single sequence, we also employ a complementary sequence-wise balance loss", with a balance factor "assigned an extremely small value".
>
> **What it means:**
>
> This is the expert-level loss of V2 (Equations 23 to 25 of the V2 paper), which also ran over one sequence. V3 changes one thing: the affinities are first divided by their sum (Equation 19). V2 did not need that step, because softmax scores already add up to 1.

</details>

> [!TIP] In production
> Balance during training does not guarantee balance while serving: real traffic can be all code, or all one language. DeepSeek serves V3 with redundant copies of hot experts, and its open EPLB library decides which experts to copy and where to place them. [LLM Inference, Part 7](llm-inference-7-beyond-one-gpu.md) walks through this; [the page on running DeepSeek](deepseek-7-running-deepseek.md) covers DeepSeek's own serving.

## Routing in V3: top-8 of 256, on at most 4 machines

So far the router looks free to pick any 8 of 256 experts, as long as the loads come out even. In real training it is not, because of where the experts live.

> [!DEFINITION] Node, NVLink and InfiniBand
> A **node** is one server, here with 8 GPUs. GPUs inside a node talk over **NVLink**, a fast direct link. GPUs in different nodes talk over **InfiniBand (IB)**, a network that is slower per GPU.

During training, each layer's 256 experts are spread over 64 GPUs in 8 nodes, 4 experts per GPU. A token whose 8 experts sit on 8 different nodes sends its hidden state to every node of the group, over the slow network.

{{FIG:cluster|Where the 256 routed experts of one MoE layer lived during DeepSeek-V3's training: 8 nodes of 8 GPUs, 4 experts per GPU, 32 experts per node. The highlighted nodes are the 4 that the example token below was allowed to use.}}

The V3 report gives the numbers that made this a problem.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §3.2.2 · page 13
> [![The cross-node communication paragraph: NVLink offers 160 GB/s, about 3.2 times InfiniBand's 50 GB/s, so each token is dispatched to at most 4 nodes; each token can use an average of 3.2 experts per node](/img/deepseek/papers/p2-v3-ib.png)](/img/deepseek/papers/p2-v3-ib.png)
>
> **What it says:** "NVLink offers a bandwidth of 160 GB/s, roughly 3.2 times that of IB (50 GB/s)." So "we limit each token to be dispatched to at most 4 nodes". A token first crosses IB once per target node, then fans out inside the node over NVLink.
>
> **What it means:**
>
> Picture a parcel service with slow trucks between cities and fast bikes inside each city. Sending one parcel per expert by truck is wasteful. It is better to send one truck to each city and let the bikes deliver to the right street.
>
> That is exactly the design. The slow hop (IB) happens once per node, not once per expert. The fast hop (NVLink) handles the rest. Capping the number of nodes caps the slow traffic. The paragraph goes on, on page 14, with a nice consequence: with this scheme, V3 "can scale up this number to a maximum of 13 experts (4 nodes × 3.2 experts/node) while preserving the same communication cost".

### How the 4 nodes are chosen

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §2.1.2 · page 10
> [![The node-limited routing and no token-dropping paragraphs: each token is sent to at most M nodes, chosen by the sum of the highest K_r/M affinity scores on each node; V3 drops no tokens in training or inference](/img/deepseek/papers/p2-v3-node.png)](/img/deepseek/papers/p2-v3-node.png)
>
> **What it says:** "each token will be sent to at most $$M$$ nodes, which are selected according to the sum of the highest $$K_r/M$$ affinity scores of the experts distributed on each node." And V3 "does not drop any tokens during training".
>
> **What it means:**
>
> The rule has two rounds, like choosing restaurants before dishes. First, give each node a score: the sum of its best $$K_r/M = 8/4 = 2$$ expert affinities. Keep the 4 best nodes. Second, pick the top 8 experts, but only from those 4 nodes.
>
> Why the **sum of the top 2**, not the single best expert? Because the token will take about 2 experts from each kept node. A node with one star and nothing else is a worse trip than a node with two good experts. V2 used the single best score per device; V3 switched to the sum. The small case below shows the difference.

> [!DEFINITION] Token dropping
> In many MoE systems, each expert has a fixed capacity per batch. When too many tokens pick the same expert, the extra tokens skip it ("are dropped") and pass through unchanged. DeepSeek-V3 says it never drops tokens, in training or in serving, because its balancing keeps loads even.

As a formula, the score of node $$n$$ for token $$t$$ is the sum of the largest $$K_r / M$$ affinities among the experts on that node:

$$
\mathrm{score}_{n,t} = \sum_{i \,\in\, \mathrm{Topk}(\{s_{j,t} + b_j \,:\, j \text{ on node } n\},\ K_r / M)} (s_{i,t} + b_i)
$$

- $$M$$ is the largest number of nodes a token may use, and $$K_r / M$$ is how many experts it takes from each node on average. For V3, $$M = 4$$ and $$K_r / M = 2$$.
- The sum runs over the best $$K_r / M$$ experts of node $$n$$. The scores include a small bias $$b_i$$ for each expert, as the reference code does. That is the bias of the sections above.

The paper gives the rule in words; the formula is our way to write it. The token keeps the $$M$$ nodes with the highest score, then takes its top $$K_r$$ experts from those nodes only.

Here is the rule on a case small enough to check by hand. There are 12 experts on 4 nodes (3 per node), $$K = 4$$, $$M = 2$$ and no bias. So each node is scored by its best 2 experts.

{{FIG:hand_route|Node-limited routing by hand. Node scores are the sums of each node's 2 best affinities: 0.90 + 0.30 = 1.20, 0.60 + 0.55 = 1.15, 0.25 + 0.20 = 0.45 and 0.85 + 0.10 = 0.95. Nodes 0 and 1 win. The top 4 experts inside them are e0, e3, e4 and e2. Expert e9, the second-best overall, is lost because its node scores too low.}}

The interesting loss is e9. With an affinity of 0.85 it is the second-best expert for this token. But its node has only one good expert, so the node loses to nodes 0 and 1. The router takes e2 (0.30) in its place.

Would the older rule of V2 do better here? It scores a node by its single best expert, so it keeps nodes 0 and 3, with 0.90 and 0.85. But then the best 4 experts are e0, e9, e2 and one with 0.10, which add up to 2.15. The rule with the sum gets $$0.90 + 0.60 + 0.55 + 0.30 = 2.35$$. If each kept node gives exactly $$K_r / M$$ experts, the affinity a token collects is the sum of its node scores. Then the highest node scores collect the most. V3 does not force that equal split, so the rule is a good guess and not always the best choice.

Losing e9 is the price of the rule: a small loss in choice for a large saving in traffic. The router is trained under this rule from the start, so it learns to work within it.

### The router, from scratch, against the library

Here is our NumPy version of the whole V3 router. Each line maps to an equation.

```python
def route_v3(u, centroids, bias, n_group, topk_group, top_k, scale):
    """u: (T, d) token vectors; centroids: (E, d); bias: (E,). Returns expert ids (T, top_k) and gates (T, top_k)."""
    s = 1 / (1 + np.exp(-(u @ centroids.T)))            # Eq. 15: affinity s_i,t = sigmoid(u_t . e_i), shape (T, E)
    choice = s + bias                                    # Eq. 16: the bias is added for choosing only
    T, E = s.shape
    per = choice.reshape(T, n_group, E // n_group)       # experts grouped by node: (T, 8 nodes, 32 experts)
    k_per_node = top_k // topk_group                     # K_r / M = 8 / 4 = 2
    node_score = np.sort(per, axis=-1)[:, :, -k_per_node:].sum(-1)   # sum of the 2 best experts on each node
    nodes = np.argsort(-node_score, axis=-1)[:, :topk_group]          # keep the 4 best nodes
    allowed = np.zeros((T, n_group), bool)
    np.put_along_axis(allowed, nodes, True, axis=1)
    masked = np.where(np.repeat(allowed, E // n_group, axis=1), choice, -np.inf)
    ids = np.argsort(-masked, axis=-1)[:, :top_k]       # Eq. 14/16: top-8 among the allowed experts
    g = np.take_along_axis(s, ids, axis=1)               # gates come from s, NOT from s + b
    g = g / g.sum(-1, keepdims=True)                     # Eq. 13: normalise the 8 gates to sum to 1
    return ids, g * scale, dict(s=s, node_score=node_score, nodes=nodes)
```

The config names map one to one: `n_group = 8` is the number of expert groups (one group for each node in V3's training), `topk_group = 4` is $$M$$, `num_experts_per_tok = 8` is $$K_r$$ and `routed_scaling_factor = 2.5` is `scale`. The `topk_method` in V3's config is `noaux_tc`, the name for this bias-based, node-limited rule.

We then built transformers' own `DeepseekV3TopkRouter` with V3's routing shape: hidden size 7,168, 256 experts, 8 groups, 4 kept, top-8. We gave it random weights and a random bias, and fed 4,096 random tokens through both. We did the same for V2's older rule with `DeepseekV2TopkRouter` on a tiny config. The output of `part2_router.py`:

```text
== 2. V3 router (256 experts, 8 nodes, 4 nodes kept, top-8, scale 2.5) vs transformers ==
  4096 random tokens: same 8 experts for every token: True; largest gate difference: 5.3e-07
  gates sum to 2.5000 (= 2.5, the routed_scaling_factor)
  nodes touched per token: max 4, mean 3.97 (limit 4)
  same tokens with no node limit: mean 5.30 nodes, 83% of tokens need more than 4

== 3. V2 router on a tiny random config (16 experts, 4 devices, 2 devices kept, top-4) vs transformers ==
  1000 random tokens: same 4 experts for every token: True; largest gate difference: 6.4e-07
```

Both routers pick the same experts for every token, and no gate differs by more than $$5.3 \times 10^{-7}$$ (float32 rounding). The last V3 line shows why the limit matters. With random weights and no limit, a token's 8 experts land on 5.3 nodes on average, and 83% of tokens would cross more than 4. A trained router is not random, so treat this as an illustration of the mechanism, not a measurement of V3.

{{FIG:route_token|One random token through a V3-shaped router (random weights). Each row is a node of 32 experts; darker cells have higher affinity. Nodes 0, 3, 4 and 7 have the highest sums of their 2 best scores (affinity plus bias) and are kept. The 8 boxed cells are the chosen experts, and their gates add up to 2.5.}}

{{SCENE:ds_p2_route|One MoE layer of DeepSeek-V3 as a field of 256 bars, in 8 rows of 32, one row for each node. First every expert gets a score for the token. Then 4 of the 8 nodes are kept: nodes 0, 3, 4 and 7. Then 8 experts light up beside the shared expert, and the other 248 rest. This is the token of the figure above.}}

> [!TAKEAWAYS]
> - A learned router can collapse: a few experts take most tokens. In our simulation with no balancing, the busiest expert got 678 tokens against a fair share of 128 (MaxVio 4.30).
> - **Auxiliary-loss-free balancing**: a per-expert bias, moved by $$\gamma = 0.001$$ each step, changes which experts are chosen. It is never added to a gate.
> - In our simulation the bias rule cut MaxVio from 3.88 to 0.35 in 100 steps, and to 0.33 at step 400.
> - Wang et al. (2024) report, for a 1B model, a perplexity of 9.50 with the bias rule against 9.56 with a balance loss, and a MaxVio of 0.04 against 0.72.
> - The bias rule balances over the **batch**, not over each sequence. The V3 report says this lets experts specialise by domain.
> - V3 keeps a very weak sequence-wise balance loss ($$\alpha = 0.0001$$) as a safety net, and stops moving the bias for the last 500B training tokens.
> - **Node-limited routing**: each token uses at most **4 of 8 nodes**, chosen by the sum of each node's 2 best scores. The reason: NVLink (160 GB/s) is about 3.2 times faster than InfiniBand (50 GB/s).

Next: the experts are most of V3's parameters, but attention sets its memory use. [The page on MLA](deepseek-2-the-v3-architecture.md#mla-a-small-memory-for-long-conversations) shows how each token leaves only 576 numbers per layer.

## References

- Dai et al. (2024), *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models*. [arXiv:2401.06066](https://arxiv.org/abs/2401.06066)
- DeepSeek-AI (2024), *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*. [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- DeepSeek-AI (2024), *DeepSeek-V3 Technical Report*. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- Wang et al. (2024), *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts*. [arXiv:2408.15664](https://arxiv.org/abs/2408.15664)
- Shazeer et al. (2017), *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*. [arXiv:1701.06538](https://arxiv.org/abs/1701.06538)
- DeepSeek-V3 reference inference code: [inference/model.py](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)
- Our scripts: `code/deepseek/part2_balance.py`, `part2_router.py`

<!--PAGE
slug: deepseek-mla-multi-token-prediction-and-the-count
title: "MLA: 576 Numbers for Each Token and Layer"
description: "How DeepSeek-V3 compresses keys and values to 70,272 bytes per token, reads them without rebuilding them, and gives position its own small key."
-->

The pages before this one covered the feed-forward half of a DeepSeek-V3 layer: [the experts and the router](deepseek-2-the-v3-architecture.md), and [the bias that keeps the experts busy](deepseek-2-the-v3-architecture.md#load-balancing-keeping-256-experts-busy). This page covers the other half, attention.

Here the striking number is small. For every token of a conversation, V3 keeps **70,272 bytes** in memory. Plain attention with the same 128 heads and 61 layers would keep 4,997,120 bytes, about 71 times more.

> [!TIP] The whole idea in one minute
> **MLA** (multi-head latent attention) does not store a key and a value for every head. It stores one short **latent** vector of 512 numbers, from which all content keys and values can be computed, and a position key of 64 numbers. While it writes, the model need not compute the content keys at all: the query is moved into the space of the latent once, and compared with the stored vectors directly.
>
> Position gets its own key for one reason. A rotation that changes with the position would sit between the query and the latent, and would break that shortcut.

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

These are Equations 9 to 11 of the V2 paper, and Equations 1, 2 and 5 of the V3 report. The released V3 code adds one step that the toy case leaves out: an RMSNorm rescales the latent before it is cached (the V3 report mentions these extra norms on page 22).

Splitting one big matrix into a thin down-matrix and a thin up-matrix is an old idea, called a low-rank factorisation. LoRA (Hu et al., 2021) made it popular for language models, and V3's config still calls the size `kv_lora_rank`. [The maths page](deepseek-10-the-maths-from-zero.md#rung-7-low-rank-and-the-bytes-for-each-token) builds it from zero.

The saving has a price. A direct matrix could make 16,384 key numbers that differ in up to 7,168 independent ways, one for each number of $$h_t$$. Through the latent, at most 512 ways are left, for the keys and the values together. Whether 512 is enough is a question for experiments. DeepSeek's answer is the comparison with full attention in Appendix D.2 of the V2 paper.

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
> A short vector that is not a key or a value itself, but from which keys and values can be computed by a fixed matrix. It is much shorter than what it replaces: 512 numbers in V3, against 128 heads × 128 numbers × 2 for full keys and values. "Low-rank" is a property of the matrix from $$h_t$$ to the keys: its rank is at most the length of the latent, 512.

In V3's sizes: the hidden state has 7,168 numbers. $$W^{DKV}$$ maps it to $$d_c = 512$$ (`kv_lora_rank`). $$W^{UK}$$ and $$W^{UV}$$ map those 512 numbers back to 128 keys and 128 values of 128 numbers each. Queries get their own compression to 1,536 numbers (`q_lora_rank`). That does not shrink the cache; the paper says it saves activation memory in training.

{{SK:d2_fan|In short: a token leaves one note of 512 numbers and a position key of 64. All 128 heads read the same note, each through its own matrix.}}

{{FIG:mla_flow|MLA in one DeepSeek-V3 layer, with every size from config.json. The hidden state is compressed into a 512-number KV latent and a 64-number RoPE key. Only those two (highlighted) are cached. Keys and values for 128 heads are computed from the latent, and queries come from their own 1,536-number latent.}}

The figure shows a second cached piece: a key of 64 numbers that carries the position of the token. It cannot be computed from the latent, so it is stored too. The section on position, below, explains it. Together they give the full cache entry:

$$
\text{MLA cache per token} = (d_c + d^R_h) \times l \times b
$$

- $$d_c$$ is the size of the latent and $$d^R_h$$ the size of the position key.
- $$l$$ is the number of layers, and $$b$$ is the number of bytes for each stored number.

This is plain counting. One layer stores the two vectors, so their lengths add. Every layer does the same, so multiply by $$l$$. The V2 paper stops there, at $$(d_c + d^R_h)\,l$$ numbers (§2.1.3); the factor $$b$$ that turns numbers into bytes is ours.

A toy model with a latent of 4, a position key of 2, 2 layers and 2 bytes per number stores $$(4 + 2) \times 2 \times 2 = 24$$ bytes per token. For V3, the config gives $$d_c = 512$$, $$d^R_h = 64$$ and $$l = 61$$, and the numbers are stored in BF16:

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

{{SK:d2_note|In short: what one token leaves in memory, drawn to scale. MLA stores 68.6 KiB where plain attention with the same heads would store 4,880 KiB.}}

{{FIG:kv_bars|KV cache per token for attention types with DeepSeek-V3's 61 layers and 128 heads, and the cache for one 128K-token conversation. MLA in BF16 needs 68.6 KiB per token and 8.6 GiB at 128K; full MHA with V3's head shapes would need 4,880 KiB and 610 GiB.}}

Read the 128K column. A conversation of 128K tokens is 131,072 tokens. With plain MHA its cache would need 610 GiB. That is nearly all the memory of eight 80 GB GPUs. (An H100 of that size reports 81,559 MiB, so eight have 637 GiB.) With MLA it needs $$70{,}272 \times 131{,}072 = 8.58$$ GiB. So the eight GPUs hold one such conversation with MHA and 74 with MLA, if nothing else were in them. In a real server, the weights must fit too.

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

The V2 paper says the keys and values need not be computed at all. Why can the rebuild be skipped? An attention score is a dot product of a query $$q$$ with a key $$k = W^{UK} c$$. Two rules of matrices answer it. First, a product can be regrouped: $$q^{\top}(W c) = (q^{\top} W)\, c$$. Both sides add up the same terms $$q_r W_{rm} c_m$$, only in a different order. Second, $$q^{\top} W$$ written as a column is $$W^{\top} q$$. Together:

$$
q^{\top} \big(W^{UK} c\big) \;=\; \big(W^{UK\top} q\big)^{\top} c
$$

- $$q$$ is one head's query (128 numbers) for the token being written.
- $$c$$ is one cached latent (512 numbers) of an earlier token.
- $$W^{UK}$$ is that head's slice of the key up-projection, a 128 × 512 matrix. $$W^{UK\top}$$ is the same matrix with rows and columns swapped.

The left side computes the key again for **every** cached token, then compares. The right side moves the query into the 512-number latent space **once**, then compares it with every cached $$c$$ directly. Same number, very different cost. The V2 paper says only that $$W^{UK}$$ "can be absorbed into" $$W^Q$$; the line above is what that means.

{{FIG:absorb|Two orders for the same attention score. Naive: rebuild a 128-number key from each cached latent, then compare it with the query. Absorbed: move the query into the 512-number latent space once per step, then compare it with each cached latent directly.}}

A score becomes an attention weight in the usual way. The scores of one head against all cached tokens are multiplied by a scale $$\beta$$ and passed through a softmax, and the weights mix the values:

$$
a_j = \frac{e^{\beta\, q^{\top} k_j}}{\sum_{m} e^{\beta\, q^{\top} k_m}}, \qquad o = \sum_j a_j\, v_j
$$

- $$a_j$$ is the weight of cached token $$j$$; the sum over $$m$$ runs over all cached tokens, so the weights add up to 1. Cached means the tokens up to and including the current one. In training, where all tokens are present, a mask gives every later token a weight of 0.
- $$\beta = 1/\sqrt{192}$$ in both papers (Equation 18 of V2, Equation 10 of V3). 192 is the full length of a key, 128 for content plus 64 for position. In the code below it is `scale`.
- $$o$$ is the output of the head, the weighted sum of the values $$v_j$$. The outputs of all 128 heads are joined and go through one more matrix, $$W^O$$.

Why divide by $$\sqrt{192}$$? The reason is from the original transformer paper (Vaswani et al., 2017). A score is a sum of 192 products. If the entries of $$q$$ and $$k$$ are independent, with mean 0 and variance 1, each product has variance 1. Variances of independent terms add, so the score has variance 192 and a spread of $$\sqrt{192} = 13.9$$. Dividing brings the spread back to 1. Without that, one weight would be close to 1 and the rest close to 0, and training would get almost no slope.

The released code multiplies $$\beta$$ once more, by 1.87, because V3 stretches its context. Its config sets a factor of 40, from 4,096 to a limit of 163,840 positions; the report trains and tests up to 128K. That number is $$(0.1 \ln 40 + 1)^2$$, computed from the YaRN settings in the config.

By hand, with two cached tokens that score 7 and 0: the scaled scores are $$7/\sqrt{192} = 0.505$$ and 0, and the weights are 0.62 and 0.38. Absorption changes none of this. It only changes how $$q^{\top} k_j$$ and the sum of values are computed.

The value side has a shortcut of its own. A matrix can be taken out of a weighted sum, because $$W(x + y) = Wx + Wy$$ and $$W(ax) = a\,Wx$$:

$$
o = \sum_j a_j \big(W^{UV} c_j\big) = W^{UV} \Big( \sum_j a_j\, c_j \Big)
$$

So mix the latents first, then apply $$W^{UV}$$ once. By hand: let $$W^{UV} = \begin{pmatrix} 1 & 0 \\ 1 & 1 \end{pmatrix}$$, with the latents $$(3, 1)$$ and $$(1, 3)$$ and weights of 0.5 each. The values are $$(3, 4)$$ and $$(1, 4)$$, and their mix is $$(2, 4)$$. The other way, the mixed latent is $$(2, 2)$$, and $$W^{UV}$$ turns it into $$(2, 4)$$.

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

The largest difference is 4.9e-15, which is the rounding of float64. The two lines of algebra above are the proof that absorption is exact; the run only confirms it.

The cost line counts multiply-adds: one multiplication and one addition, the unit of work in a matrix product. For one cached token in one layer, the naive order computes 128 keys and 128 values of 128 numbers each, $$128 \times (128 + 128) = 32{,}768$$ numbers. Each number is a dot product with the 512-number latent:

$$
\underbrace{32{,}768 \times 512}_{\text{rebuild keys and values}} + \underbrace{128 \times (192 + 128)}_{\text{score and mix}} = 16{,}818{,}176
$$

The absorbed order works on the cache entry directly. Each of the 128 heads reads the 576 cached numbers for the score and the 512 latent numbers for the weighted sum:

$$
128 \times (576 + 512) = 139{,}264
$$

That is about 120 times less for each cached token. The absorbed order also pays a fixed cost once per step: it moves the query in and the result out through the up-projections, $$2 \times 128 \times 128 \times 512 = 16{,}777{,}216$$ multiply-adds. With the 64 cached tokens of our run, the work counted here is 42 times smaller, and the gain approaches 120.8 as the context grows. (Both orders also pay the same small projections of the new token, which we left out.) V3's inference code uses this order by default (`attn_impl = "absorb"`). Its other mode, `naive`, does not rebuild at every step: it caches the full keys and values, and pays in memory.

{{SCENE:ds_p2_absorb|Two orders for one step of MLA. "Rebuild": above each cached note (512 numbers, with its 64-number position key) a tower of keys and values for all 128 heads is built, 32,768 numbers and 16,818,176 multiply-adds for each cached token. "Absorbed": the query is moved into the space of the notes once and reads them as they are, with 139,264 multiply-adds for each cached token. The score is the same.}}

## Why position needs its own small key

There is one catch, and it explains the "+ 64" in V3's cache.

> [!DEFINITION] RoPE (rotary position embedding)
> The way most modern models tell attention where each token sits. Before the query and key are compared, each pair of their numbers is rotated by an angle that depends on the token's position. The score then depends on how far apart the two tokens are. [Attention, Part 2](attention-2-mqa-gqa-mla.md) shows it turn.

RoPE comes from Su et al. (2021). Write $$R_t$$ for the rotation at position $$t$$. Rotating both sides leaves only the distance between the two tokens in the score:

$$
(R_t\, q)^{\top} (R_j\, k) = q^{\top} R_t^{\top} R_j\, k = q^{\top} R_{j-t}\, k
$$

The first step is the rule for a transposed product. The second holds because $$R_t^{\top}$$ turns back by $$t$$: back by $$t$$ and then forward by $$j$$ is a turn by $$j - t$$. By hand, take one pair, $$q = k = (1, 0)$$, and 30° for each position. At positions 3 and 1 the angle between them is 60°, and the score is 0.5. At positions 9 and 7 it is 0.5 again.

Now put the latent in: $$k = W^{UK} c_j$$. Move everything that is not $$c_j$$ to the query side, as before:

$$
q^{\top} R_{j-t}\, W^{UK} c_j = \big( W^{UK\top} R_{t-j}\, q \big)^{\top} c_j
$$

The bracket is the changed query, and now it contains $$j$$, the position of the cached token. Without the rotation, one changed query served all cached tokens. With it, 4,096 cached tokens need 4,096 changed queries, and the saving is gone.

Could we rotate the latent in place of the key? No, because the order of two matrices matters. Take the toy case: $$W^{UK} = \begin{pmatrix} 1 & 2 \\ 0 & 1 \end{pmatrix}$$, $$c = (3, 1)$$ and a turn of 90°, which sends $$(x, y)$$ to $$(-y, x)$$. The key is $$(5, 1)$$, and turned it is $$(-1, 5)$$. Turn the latent first and you get $$(-1, 3)$$, and then the key $$(5, 3)$$. These are different keys.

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

Here are the pieces, for the keys and for the queries (Equations 12 to 15 of V2; 3 and 6 to 8 of V3):

$$
k^{R}_t = \mathrm{RoPE}\big(W^{KR} h_t\big), \qquad
c^{Q}_t = W^{DQ} h_t, \qquad
q^{C}_t = W^{UQ} c^{Q}_t, \qquad
q^{R}_t = \mathrm{RoPE}\big(W^{QR} c^{Q}_t\big)
$$

- $$k^{R}_t$$ is the position key of token $$t$$. $$W^{KR}$$ maps the 7,168 numbers of $$h_t$$ to 64, and RoPE rotates them. It is made from $$h_t$$, which is not kept, so $$k^R_t$$ itself must be stored.
- $$c^{Q}_t$$ is the query latent, 1,536 numbers. The released code puts an RMSNorm on it too. $$q^{C}_t$$ holds the content queries of all heads ($$128 \times 128$$ numbers), and $$q^{R}_t$$ the position queries ($$128 \times 64$$ numbers).
- $$\mathrm{RoPE}(\cdot)$$ applies the rotation $$R_t$$ to each pair of numbers.

Sharing one position key is a choice that saves memory. A position key for each head would cost $$128 \times 64 = 8{,}192$$ numbers per token and layer, 14 times the whole entry of 576.

So the key of head $$i$$ for token $$t$$ has two parts, and so does the query. Lay the parts end to end. A dot product adds one product for each entry, so the first 128 terms and the last 64 terms can be added apart:

$$
q_{t,i}^{\top} k_{j,i} = \underbrace{q^{C\,\top}_{t,i}\, k^{C}_{j,i}}_{\text{content: what is it?}} + \underbrace{q^{R\,\top}_{t,i}\, k^{R}_{j}}_{\text{position: where is it?}}
$$

- $$q^{C}_{t,i}$$ and $$k^{C}_{j,i}$$ are the content parts (128 numbers) of the query of token $$t$$ and the key of token $$j$$, for head $$i$$.
- $$q^{R}_{t,i}$$ is the position part of the query (64 numbers), rotated by RoPE. $$k^{R}_{j}$$ is the position key of token $$j$$. It has no head index because all 128 heads share it.

The names under the braces are ours. They say what each part is for; the model itself learns what to put there.

By hand: if the content parts are $$(1, 2)$$ and $$(3, 1)$$, and the position parts are $$(1, 0)$$ and $$(2, 0)$$, the score is $$(1 \cdot 3 + 2 \cdot 1) + (1 \cdot 2 + 0 \cdot 0) = 7$$. The position part has an even number of entries, because RoPE rotates them in pairs. In V3 the first term is computed against the 512-number latent by absorption. The second is computed against the cached 64-number key. In the code above these are the two terms of `scores2`.

> [!TAKEAWAYS]
> - **MLA** caches a 512-number latent plus a 64-number position key per layer: **70,272 bytes per token** in BF16. That is 71 times less than MHA with V3's head shapes, and 8.6 GiB for a 128K-token conversation.
> - The price: all content keys and values of a token must be computable from 512 numbers.
> - **Absorption** is exact, because matrix products can be regrouped and a matrix can be taken out of a sum (our check: 4.9e-15). It needs about 120 times fewer multiply-adds per cached token than rebuilding.
> - A rotation by position would put the position of each cached token inside the changed query, and block absorption. So position has its own key of 64 numbers, shared by all 128 heads.

Next: [multi-token prediction and the count](deepseek-2-the-v3-architecture.md#multi-token-prediction-learning-to-see-two-tokens-ahead) covers the one extra layer outside the main stack. Then it counts the 671 billion parameters, and the 37 billion that one token uses.

## References

- DeepSeek-AI (2024), *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*. [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- DeepSeek-AI (2024), *DeepSeek-V3 Technical Report*. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- DeepSeek-AI (2025), *Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures*. [arXiv:2505.09343](https://arxiv.org/abs/2505.09343)
- Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding*. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
- Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Vaswani et al. (2017), *Attention Is All You Need*. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- DeepSeek-V3 reference inference code: [inference/model.py](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)
- FlashMLA (KV cache layouts, README at commit ba89a34): [github.com/deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md)
- Our script: `code/deepseek/part2_kv.py`

<!--PAGE
slug: deepseek-multi-token-prediction-and-the-count
title: "Multi-Token Prediction and the 671B Count"
description: "DeepSeek-V3 trains one extra layer to predict two tokens ahead, and uses 37.55B of its 671B parameters for each token. Every number counted."
-->

The pages before this one built a DeepSeek-V3 layer: [the experts and the router](deepseek-2-the-v3-architecture.md), then [the attention with its small memory](deepseek-2-the-v3-architecture.md#mla-a-small-memory-for-long-conversations). Two things are left. One extra layer sits outside the main stack. And the headline numbers, 671B and 37B, are still only claims.

> [!TIP] The whole idea in one minute
> **Multi-token prediction (MTP)** adds one layer that learns to predict the token **after** the next one. It is shown the true next token first. It helps training, and when the model writes it can draft tokens: DeepSeek reports **1.8 times** the tokens per second.
>
> Counted from `config.json`, the main model has **671,026,419,200** parameters, and a token uses **37.55 billion** of them. The model page says 685B because the checkpoint also holds the MTP layer.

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

The idea of a loss on several future tokens is older than V3. Gloeckle et al. (2024) train $$n$$ heads on one shared state, and add up one cross-entropy for each head:

$$
L_n = -\sum_{t} \sum_{i=1}^{n} \log P(x_{t+i} \mid z_t)
$$

- $$x_{t+i}$$ is the true token $$i$$ places after position $$t$$, and $$z_t$$ is the state of the model after reading up to position $$t$$ (they write $$z_{t:1}$$).
- Each head $$i$$ guesses alone. If two heads give the true tokens 0.5 and 0.25, position $$t$$ costs $$0.693 + 1.386 = 2.079$$.

Look at what stands behind the bar: $$z_t$$, for every $$i$$. The logarithm of a product is a sum of logarithms, so this loss scores the $$n$$ tokens as a product of chances that do not see each other. That treats the future tokens as independent once $$z_t$$ is known. Real text is not like that, and here V3 does something else.

Why does it matter that the module sees $$t_2$$? The chance of a pair of tokens can always be split into two steps:

$$
P(t_2, t_3 \mid t_1) = P(t_2 \mid t_1) \times P(t_3 \mid t_1, t_2)
$$

The bar reads "given". This is the definition of a conditional probability, so it is exact. The last factor needs $$t_2$$. A blind head has to replace it with $$P(t_3 \mid t_1)$$.

A made-up example shows the loss. After "I drink", half of the texts go on with "green tea" and half with "black coffee". A blind head can only give "tea" 0.5 and "coffee" 0.5, a loss of $$-\log 0.5 = 0.693$$ at best. Its two guesses together also give "green coffee" a chance of $$0.5 \times 0.5 = 0.25$$, though no text says it. A module that has seen "green" can give "tea" a probability of 1, a loss of 0.

So give one extra layer the model's state and the true next token, and train it to predict the token after that. In symbols (Equations 21 to 23 of the report), for depth $$k$$ (V3 uses only $$k = 1$$):

$$
h'^{k}_i = M_k\big[\mathrm{RMSNorm}(h^{k-1}_i);\ \mathrm{RMSNorm}(\mathrm{Emb}(t_{i+k}))\big], \qquad
h^{k}_{1:T-k} = \mathrm{TRM}_k\big(h'^{k}_{1:T-k}\big), \qquad
P^{k}_{i+k+1} = \mathrm{OutHead}\big(h^{k}_i\big)
$$

- $$h^{k-1}_i$$ is the hidden state at position $$i$$ from the level below; for $$k = 1$$ it is the main model's output.
- $$\mathrm{Emb}(t_{i+k})$$ is the embedding of the real token $$k$$ steps ahead; $$[\,\cdot\,;\,\cdot\,]$$ joins two vectors of 7,168 into one of 14,336.
- $$\mathrm{RMSNorm}$$ (Zhang and Sennrich, 2019) divides a vector by the root of the mean of its squares, then multiplies each entry by a learned number. For $$(3, 4)$$ the mean square is 12.5 and its root is 3.54, so the result is $$(0.85, 1.13)$$ before the learned numbers. It brings the two vectors to a similar size before they are mixed.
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

{{SK:d2_ahead|In short: at each position the main model predicts the next token. The extra layer is told that token and predicts the one after it.}}

{{FIG:mtp|Multi-token prediction on a short sentence. At each position the main model predicts the next token. The MTP module takes the main model's hidden state and the embedding of that next token, and predicts the token after it.}}

Training adds the loss of this extra prediction to the usual loss. These are the report's Equations 24 and 25; we wrote the sum with the main loss into one line. (The weak balance loss of [the page on the experts](#the-classic-fix-an-auxiliary-loss) comes on top.)

$$
\mathcal{L}^{k}_{\mathrm{MTP}} = -\frac{1}{T} \sum_{i=2+k}^{T+1} \log P^{k}_i[t_i], \qquad
\mathcal{L} = \mathcal{L}_{\mathrm{main}} + \frac{\lambda}{D} \sum_{k=1}^{D} \mathcal{L}^{k}_{\mathrm{MTP}}
$$

- $$P^{k}_i[t_i]$$ is the probability that module $$k$$ gave to the true token $$t_i$$. $$-\log$$ of it is the cross-entropy: 0 when the probability is 1, and larger when the module was less sure.
- $$T$$ is the number of positions that have a next token. A text of 6 tokens, as in the run above, has $$T = 5$$ in this formula (the run's own header counts the 6 tokens). The sum runs over the positions that have a target. That is $$T - k$$ positions, one fewer for each step ahead, but the report still divides by $$T$$.
- $$\mathcal{L}_{\mathrm{main}}$$ is the same loss for the main model's next-token prediction.
- $$D = 1$$ is the number of MTP modules, and $$\lambda$$ is their weight in the total loss.

By hand: a module that gives the true token a probability of 0.25 has a loss of $$-\log 0.25 = 1.386$$ at that position (natural logarithm). At 0.5 the loss is 0.693. In the 6-token run there are 4 such positions and $$T = 5$$. If all four get 0.25, the loss is $$4 \times 1.386 / 5 = 1.109$$. Why a logarithm? [The maths page](deepseek-10-the-maths-from-zero.md#rung-4-the-logarithm-and-cross-entropy) builds the cross-entropy from zero.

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
> So at each step, the main model writes token $$n$$ and the MTP module guesses token $$n+1$$. In the next pass, the main model checks that guess while it computes the following token. If the guess is accepted, two tokens come out of one pass. If it is rejected, the main model's own token is used and only the guess is lost. The report does not give its exact acceptance rule. When tokens are sampled, a rejected guess needs a corrected draw, which the same Part 4 explains.

{{SCENE:ds_p2_drafts|How guesses save passes. Each stair is one pass of the main model. A tall block is a settled word, a flat block is a guess. Compare no guesses, good guesses, and a wrong first guess: even then, nothing but the guess is lost.}}

Let $$p$$ be the chance that the draft token is accepted. A step then gives 2 tokens with chance $$p$$ and 1 token with chance $$1 - p$$. The mean is $$2p + (1 - p)$$:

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

The reported 1.8× sits just under this ceiling, because a step with a draft also takes a little longer. Say it takes $$1 + c$$ times as long. Then the tokens for each second grow by:

$$
\text{speed-up} = \frac{1 + p}{1 + c}
$$

With $$p = 0.85$$, a speed-up of 1.8 needs $$1.85/1.8 = 1.028$$, so $$c$$ is 2.8%. With $$p = 0.90$$ it is 5.6%. This estimate is ours, from two rounded numbers; the report does not give the cost. The gain is for one conversation. DeepSeek's later hardware paper (2505.09343, §2.3.3) says that MTP slightly hurts the total throughput of a server, and it gives 80% to 90% accepted in real use. It also shows when drafting is a bad idea: when $$p$$ is smaller than $$c$$. In the V4 releases from July 2026, DeepSeek replaced this drafter with a new one called DSpark; [the page on V4 and V4.1](deepseek-6-v4-and-v4-1.md) covers it.

## The 671B and 37B, counted from config.json

Now we can count everything. The idea in one sentence: add up every weight matrix for the total, then leave out the experts a token did not pick.

`part2_params.py` reads the real V3 `config.json` and counts each weight matrix with a formula (Method 1). Then it builds `DeepseekV3ForCausalLM` from the same config on PyTorch's "meta" device, which creates every tensor's shape but no memory. It counts what transformers made (Method 2).

A SwiGLU FFN of hidden size $$d$$ and middle width $$w$$ has three matrices, so it holds $$3 \times d \times w$$ parameters. One expert of V3 ($$d = 7{,}168$$, $$w = 2{,}048$$) holds 44,040,192. Attention needs one more formula. A matrix that maps $$n$$ numbers to $$m$$ numbers holds $$n \times m$$ parameters, and MLA is a list of such matrices. The formula is ours, and it follows them one by one:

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

Now stack the layers. The whole model is an embedding, 3 dense layers, 58 MoE layers, a last norm and an output head:

$$
\text{total} = \underbrace{2\,V d}_{\text{embedding, head}} + \underbrace{61\,(A + 2d)}_{\text{attention, norms}} + \underbrace{3\,F}_{\text{dense FFN}} + \underbrace{58\,(257\,E + G)}_{\text{experts, router}} + \underbrace{d}_{\text{last norm}}
$$

- $$V = 129{,}280$$ is the number of tokens in the vocabulary. The embedding and the output head hold one vector of $$d$$ numbers for each token.
- $$A = 187{,}107{,}328$$ is the attention of one layer, and $$2d$$ its two RMSNorms.
- $$F = 396{,}361{,}728$$ is one dense FFN and $$E = 44{,}040{,}192$$ one expert.
- $$G = 256 \times 7{,}168 + 256 = 1{,}835{,}264$$ is one router: a centroid and a bias for each routed expert.

Try the pattern on a toy first: 10 tokens in the vocabulary, $$d = 2$$, 1 dense layer and 1 MoE layer. Let $$A = 20$$, $$F = 24$$ and $$E = 6$$, with 3 routed experts and 1 shared. The router holds $$G = 3 \times 2 + 3 = 9$$. The parts are $$2 \times 10 \times 2 = 40$$, then $$2 \times (20 + 4) = 48$$, then 24, $$4 \times 6 + 9 = 33$$ and 2. The total is 147.

For V3, the five parts are 1,853,358,080 and 11,414,421,504, then 1,189,085,184, 656,569,547,264 and 7,168. They add up to **671,026,419,200**. The script does the same sum and prints it by kind:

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

Now count what one token touches. Count everything except the routed experts it did not pick. In each MoE layer, $$N_r - K_r$$ experts rest:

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

{{SK:d2_count|In short: of a line 671B long, one token uses the first 37.55B, which is 5.6%.}}

{{FIG:params|Where DeepSeek-V3's parameters are, from our count of config.json. Top: all 671.0 billion; routed experts are 97.4 percent. Bottom: the 37.6 billion one token uses; routed experts are 54 percent, attention 30 percent.}}

Per token, the picture flips. Routed experts drop to 20.4B (8 of 256 in 58 layers), and attention becomes the second-largest share at 30%. So the paper's "37B" checks out: 37.55B if you count the input embedding, 36.63B if you do not. The input embedding is a table lookup: a token reads one row of it, not the whole matrix. So the numbers a token really reads are 36.63B, and 37.55B is the usual count, which takes the whole table.

DeepSeek's own [weight notes](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/README_WEIGHTS.md) agree with the second count, in one of their two copies. The copy on Hugging Face says 36.6B, "including 0.9B for the output Head", so it leaves out the input embedding. The copy on GitHub says 36.7B and claims to include the embedding too. With both counted we get 37.55B, so we trust the Hugging Face text. We read both copies on 1 January 2027.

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

The first line of that output can be counted by hand too. The module is one more MoE layer, the projection $$M_k$$ and three norms: one on each of its two inputs, and one at its end. With the letters from above:

$$
\text{MTP module} = \underbrace{A + 2d + 257\,E + G}_{\text{one MoE layer}} + \underbrace{d \times 2d}_{M_k} + \underbrace{3d}_{\text{three norms}} = 11{,}610{,}068{,}224
$$

The MoE layer is 11,507,286,272 of that, and $$M_k$$ is $$7{,}168 \times 14{,}336 = 102{,}760{,}448$$. In the checkpoint it also stores its own copies of the embedding and output head. The sum is $$671.026 + 11.610 + 1.853 = 684.49$$B. Hugging Face's own metadata for the repository gives the same total, 684,489,845,504 parameters. DeepSeek's README states it as "685B, which includes 671B of the Main Model weights and 14B of the Multi-Token Prediction (MTP) Module weights." The 685B on the model page is the same model plus its drafter.

Finally, a second real config as a check of our counting. The cached DeepSeek-V2-Lite config gives:

```text
== Check on a second real config: DeepSeek-V2-Lite-Chat (published 15.7B total, 2.4B active) ==
  Method 1 total   15.706B, Method 2 total   15.706B, equal: True
  Method 1 active    2.661B, without the input embedding    2.451B
```

The total matches the paper's 15.7B. The active count comes close to its 2.4B only when the input embedding is left out (2.45B). So the paper's convention probably leaves the embedding out, but we cannot confirm it.

## What this design costs

None of these ideas is free. Many experts mean a large memory footprint: the paper's own limits section says "the recommended deployment unit for DeepSeek-V3 is relatively large, which might pose a burden for small-sized teams" (page 35). Expert parallelism needs fast networks and careful kernels. Node-limited routing gives up some choice of experts for less traffic. MLA saves memory but needs absorption tricks and special kernels to be fast.

The payoff is a model that does the work of a roughly 37B model per token, while it stores 671B parameters. Its cache is small enough for 128K-token conversations. The same skeleton, with small changes, carries the full-size R1, V3.1 and V3.2.

V4 then changed several of these pieces. Its paper (2606.19348, page 7) replaces the sigmoid with $$\sqrt{\mathrm{Softplus}(\cdot)}$$ for the affinities and removes the limit on nodes. It keeps the bias rule and the MTP module. Its attention is no longer MLA. [The page on V4 and V4.1](deepseek-6-v4-and-v4-1.md) follows those changes, and [the page on the late-2026 releases](deepseek-late-2026-releases.md) covers what came after.

> [!TAKEAWAYS]
> - **MTP** trains one extra layer to predict the token after next, from the main model's state and the embedding of the true next token.
> - At inference it drafts tokens with **85% to 90%** acceptance, for **1.8 times** the tokens per second in one conversation.
> - Counted from its config.json, the main model has exactly **671,026,419,200** parameters, and 97.45% of them are routed experts.
> - One token uses **37.55B** (36.63B without the input embedding), 5.6% of the total.
> - The checkpoint is **685B** because it also holds the MTP layer (11.61B) and its copies of the embedding and output head (1.85B).

Next, [the page on training V3](deepseek-3-training-v3.md) follows this architecture through training. It covers the 14.8 trillion tokens, FP8 arithmetic and the DualPipe schedule that hides the traffic between experts. It also covers the cluster, and what the famous training cost does and does not include.

## References

- DeepSeek-AI (2024), *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*. [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- DeepSeek-AI (2024), *DeepSeek-V3 Technical Report*. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- DeepSeek-AI (2025), *Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures*. [arXiv:2505.09343](https://arxiv.org/abs/2505.09343)
- Gloeckle et al. (2024), *Better & Faster Large Language Models via Multi-token Prediction*. [arXiv:2404.19737](https://arxiv.org/abs/2404.19737)
- Zhang and Sennrich (2019), *Root Mean Square Layer Normalization*. [arXiv:1910.07467](https://arxiv.org/abs/1910.07467)
- DeepSeek-V3 model card, config.json and weight notes: [huggingface.co/deepseek-ai/DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3), [README_WEIGHTS.md](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/README_WEIGHTS.md)
- DeepSeek-V3 reference inference code: [inference/model.py](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)
- DeepSeek-AI (2026), *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*. [arXiv:2606.19348](https://arxiv.org/abs/2606.19348)
- Our scripts: `code/deepseek/part2_mtp.py`, `part2_params.py`
