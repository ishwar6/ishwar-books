---
title: "mHC and 4-Bit Weights: The Rest of DeepSeek-V4"
description: "Why V4 keeps four copies of its residual stream, how Sinkhorn-Knopp stops them from exploding, and how 4-bit expert weights shrink the files."
date: 2026-11-10
tags: [deepseek, attention, kv-cache, llm, long-context]
series: "DeepSeek, From the Ground Up"
series_part: 22
motif: kv
accent: "#7c9cff"
---

The two pages before this one followed the attention of DeepSeek-V4 and V4.1-Flash, and the memory it stores ([V4](deepseek-6-v4-and-v4-1.md), [V4.1-Flash](deepseek-one-cache-for-many-layers.md)). Attention is one of three upgrades in V4. This page covers a second one, a new residual connection called mHC. Then it covers the 4-bit expert weights and the DSpark drafter. The third upgrade, the Muon optimizer, changes training and not the model's shape. A short section near the end explains it.

## mHC: a wider residual stream with a bypass that cannot explode

### Residual connections

This page has the most matrix arithmetic of the series so far. [The maths page](deepseek-10-the-maths-from-zero.md) explains matrix products and row sums from zero.

Every Transformer layer has a bypass around it. The layer's input skips past the layer and is added to its output.

> [!DEFINITION] Residual connection
> The rule $$x_{l+1} = x_l + F(x_l)$$: the output of layer $$l$$ is its input plus what the layer computes. The stream $$x$$ that runs through all layers is the **residual stream**. Because the input passes through untouched, a signal from layer 1 reaches layer 60 without being multiplied by anything.

Unroll the rule over many layers and the first input is still there, unchanged, in the last layer: $$x_L = x_l + \sum F(\ldots)$$. Gradients flow back the same way. The mHC paper calls this the **identity mapping** property.

### Hyper-connections: four streams instead of one

In 2024, [Zhu et al.](https://arxiv.org/abs/2409.19606) proposed widening the stream: keep $$n$$ copies of it, and let each layer mix them.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §2.2 · page 7
> [![The V4 paper's description of standard hyper-connections; highlighted: the residual stream is expanded by a factor n_hc, with an input mapping A, a residual transformation B and an output mapping C, and the update X_l+1 = B X_l + C F(A X_l)](/img/deepseek/papers/p6-v4-hc.png)](/img/deepseek/papers/p6-v4-hc.png)
>
> **What it says:** standard HC "expands the width of the residual stream by a factor of" $$n_{hc}$$, with an "input mapping" $$A_l$$, a "residual transformation" $$B_l$$ and an "output mapping" $$C_l$$, and updates $$X_{l+1} = B_l X_l + C_l F_l(A_l X_l)$$.
>
> **What it means:**
>
> The layer itself does not get wider; only the bypass does. V4 uses $$n_{hc} = 4$$ (`hc_mult: 4` in the config). The mixing weights are produced from the current hidden state, so each token gets its own mixing. The extra arithmetic is tiny, because 4 is tiny next to a hidden size of 4,096 or 7,168.

<figure class="fig"><svg viewBox="0 0 680 304" role="img" aria-label="A residual connection adds the layer output to an untouched input. Hyper-connections keep four copies of the stream, mix them with a 4 x 4 matrix B, read one input with A and write the output back with C."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="170.0" y="24.0" text-anchor="middle">Residual connection</text><text class="t-title" x="510.0" y="24.0" text-anchor="middle">Hyper-connections, n = 4 streams</text><rect class="box" x="40.0" y="200.0" width="120.0" height="36.0" rx="8"/><text class="t-note" x="100.0" y="223.0" text-anchor="middle">x (one stream)</text><rect class="box-1" x="180.0" y="120.0" width="120.0" height="36.0" rx="8"/><text class="t-note" x="240.0" y="143.0" text-anchor="middle">layer F</text><line class="edge" x1="100.0" y1="200.0" x2="100.0" y2="70.0" marker-end="url(#ah)"/><line class="edge" x1="160.0" y1="218.0" x2="240.0" y2="156.0" marker-end="url(#ah)"/><line class="edge" x1="240.0" y1="120.0" x2="110.0" y2="70.0" marker-end="url(#ah)"/><circle class="dot" cx="100" cy="60" r="10"/><text class="t-strong" x="100.0" y="64.0" text-anchor="middle">+</text><text class="t-muted" x="40.0" y="270.0" text-anchor="start">x + F(x): the input passes through untouched</text><rect class="box" x="372.0" y="226.0" width="92.0" height="28.0" rx="6"/><rect class="box" x="377.0" y="221.0" width="92.0" height="28.0" rx="6"/><rect class="box" x="382.0" y="216.0" width="92.0" height="28.0" rx="6"/><rect class="box" x="387.0" y="211.0" width="92.0" height="28.0" rx="6"/><text class="t-muted" x="425.0" y="272.0" text-anchor="middle">X: 4 copies, each d wide</text><rect class="box-2" x="372.0" y="130.0" width="120.0" height="36.0" rx="8"/><text class="t-note" x="432.0" y="153.0" text-anchor="middle">B mixes streams</text><rect class="box" x="520.0" y="200.0" width="130.0" height="36.0" rx="8"/><text class="t-note" x="585.0" y="223.0" text-anchor="middle">A: 4 streams to 1</text><rect class="box-1" x="520.0" y="120.0" width="130.0" height="36.0" rx="8"/><text class="t-note" x="585.0" y="143.0" text-anchor="middle">layer F</text><rect class="box" x="520.0" y="50.0" width="130.0" height="36.0" rx="8"/><text class="t-note" x="585.0" y="73.0" text-anchor="middle">C: 1 back to 4</text><line class="edge" x1="432.0" y1="208.0" x2="432.0" y2="166.0" marker-end="url(#ah)"/><line class="edge" x1="474.0" y1="225.0" x2="520.0" y2="220.0" marker-end="url(#ah)"/><line class="edge" x1="585.0" y1="200.0" x2="585.0" y2="156.0" marker-end="url(#ah)"/><line class="edge" x1="585.0" y1="120.0" x2="585.0" y2="86.0" marker-end="url(#ah)"/><line class="edge" x1="432.0" y1="130.0" x2="432.0" y2="70.0" marker-end="url(#ah)"/><line class="edge" x1="520.0" y1="66.0" x2="446.0" y2="60.0" marker-end="url(#ah)"/><circle class="dot" cx="432" cy="60" r="10"/><text class="t-strong" x="432.0" y="64.0" text-anchor="middle">+</text><text class="t-note" x="372.0" y="294.0" text-anchor="start">new X = B X + C F(A X)</text></svg><figcaption>A residual connection adds the layer's output to an untouched input. Hyper-connections keep four copies of the stream; B mixes them on the bypass, A reads one input from them and C writes the output back.</figcaption></figure>

Read the update rule symbol by symbol:

$$
X_{l+1} = B_l X_l + C_l \, F_l(A_l X_l)
$$

$$X_l$$ is the residual state before layer $$l$$: $$n$$ rows of $$d$$ numbers. $$A_l X_l$$ is one row of $$d$$ numbers, the input that layer $$F_l$$ sees. $$C_l F_l(\cdot)$$ copies the layer's output into the $$n$$ streams with $$n$$ weights. $$B_l X_l$$ is the bypass, now a mix of streams instead of a plain copy. With $$n = 1$$ and $$B = C = A = 1$$, the rule is the ordinary residual connection.

Try it with two streams of one number, 4 and 2. Let $$A = (0.5, 0.5)$$, let every entry of $$B$$ be 0.5, let $$C$$ be 1 and 0.5, and let the layer double its input. The layer reads $$0.5 \times 4 + 0.5 \times 2 = 3$$ and returns 6. The bypass gives 3 and 3. The new streams are $$3 + 6 = 9$$ and $$3 + 0.5 \times 6 = 6$$.

This is equation 1 of the V4 paper. The paper of Zhu et al. has the same rule in other letters (equation 2), and the mHC paper writes $$H^{pre}$$, $$H^{res}$$ and $$H^{post}$$ for $$A$$, $$B$$ and $$C$$. The rule is a design choice, so it has no proof. Its reason is freedom: a layer can read from one mix of streams and write to another, at almost no cost.

### Why unconstrained mixing explodes

The bypass is now a matrix. Follow the stream through two layers. Put $$X_{l+1} = B_l X_l + C_l F_l$$ into the rule for the next layer, and multiply out:

$$
X_{l+2} = B_{l+1} B_l X_l + B_{l+1} C_l F_l + C_{l+1} F_{l+1}
$$

$$F_l$$ is short for the output of layer $$l$$. The old state $$X_l$$ now carries two matrices, and the output of layer $$l$$ carries one. Each further layer puts one more matrix in front. So the state reaches layer $$L$$ multiplied by the **product** $$B_{L-1} \cdots B_{l+1} B_l$$ (mHC paper, equation 4). Products of matrices are dangerous.

A tiny example. Let every layer use $$B = \begin{pmatrix} 1.1 & 0.1 \\ 0.1 & 1.1 \end{pmatrix}$$. Each row sums to 1.2, so a signal $$[1, 1]$$ grows by 1.2 per layer. After 40 layers it is $$1.2^{40} \approx 1{,}470$$:

```text
1) A 2 x 2 matrix that is a little too big: H = [[1.1, 0.1], [0.1, 1.1]], every row sums to 1.2
   after  1 layers the signal [1, 1] becomes [1.2, 1.2]
   after 10 layers the signal [1, 1] becomes [6.2, 6.2]
   after 20 layers the signal [1, 1] becomes [38.3, 38.3]
   after 40 layers the signal [1, 1] becomes [1,469.8, 1,469.8]
```

Each matrix looks harmless, yet 20% too much per layer becomes a factor of a thousand over depth.

To measure this danger, the mHC paper uses one number for a matrix $$M$$, the gain. It is the largest row sum, taken without its sign:

$$
\text{gain}(M) = \max_i \Big| \sum_j M_{ij} \Big|
$$

$$M_{ij}$$ is the entry in row $$i$$ and column $$j$$. The gain says how much the matrix amplifies a signal whose entries are all 1. The reason is direct: output $$i$$ is $$\sum_j M_{ij} x_j$$, and with every $$x_j = 1$$ that is the row sum. The mHC paper defines this in words (page 6). For the matrix $$B$$ above, both rows give $$1.1 + 0.1 = 1.2$$, so the gain is 1.2. The paper applies it to the product of all the mixing matrices. The same sum over columns gives the gain for gradients, which flow backwards.

> [!PAPER] Xie et al. (2025), mHC: Manifold-Constrained Hyper-Connections · §3.1 · page 6
> [![The mHC paper's instability evidence; highlighted: HC exhibits an unexpected loss surge around the 12k step](/img/deepseek/papers/p6-mhc-amax.png)](/img/deepseek/papers/p6-mhc-amax.png)
>
> **What it says:** in a 27B model, "HC exhibits an unexpected loss surge around the 12k step", which tracks the gradient norm. To measure the cause, the authors take the product of the mixing matrices and compute the largest row sum (forward gain) and the largest column sum (backward gain), which they call the "Amax Gain Magnitude".
>
> **What it means:**
>
> A row sum of 3 means that equal streams of 1 come out as 3 in some place. It is a sign, not a strict limit: with entries of both signs, another signal can grow more. For a plain residual connection the answer is always 1.

> [!PAPER] Xie et al. (2025), mHC · Figure 3 · page 7
> [![Figure 3 of the mHC paper: single-layer gains of HC stay near 1, but the composite backward gain climbs to about 3,000 around layer 45 on a log scale](/img/deepseek/papers/p6-mhc-fig3.png)](/img/deepseek/papers/p6-mhc-fig3.png)
>
> **What it says:** the single-layer gain (left) stays near 1 for most layers. The composite gain (right) rises on a log scale, with "peaks of 3000" (page 6).
>
> **What it means:**
>
> This is the 2 x 2 example at full scale. The danger appears only in the product, on the right.

We reproduced the effect with random matrices: 4 streams, 120 mixing layers and 5 random seeds. A 60-block model has an attention and an MoE layer per block, so 120 mixing layers. HC uses $$I + 0.2\,G$$, a matrix near the identity with random noise $$G$$. mHC uses the projected matrix described next.

```text
3) n = 4 streams, 120 mixing layers (a 60-block model: attention + MoE per block), noise scale 0.2, 5 seeds
   layer   HC gain (median / max of seeds)   mHC gain (median / max)
       1            1.5 /          1.9         1.000 /  1.000
      10            3.1 /          4.7         1.000 /  1.000
      30            4.3 /         14.1         1.000 /  1.000
      60           15.8 /         37.1         1.000 /  1.000
      90           55.5 /        211.6         1.000 /  1.000
     120          210.6 /        420.5         1.000 /  1.000
   largest single-layer spectral norm: HC 1.824, mHC 1.000104
   NumPy Sinkhorn vs PyTorch log-domain Sinkhorn: largest difference 4.4e-16
```

<figure class="fig"><svg viewBox="0 0 680 302" role="img" aria-label="In our toy the gain of unconstrained hyper-connections grows to hundreds after 120 layers, while the Sinkhorn-projected matrices of mHC keep it at 1."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Largest gain of the product of 120 mixing matrices (4 streams, 5 random seeds)</text><line class="grid" x1="64.0" y1="250.0" x2="484.0" y2="250.0"/><text class="t-tick" x="56.0" y="254.0" text-anchor="end">1</text><line class="grid" x1="64.0" y1="180.0" x2="484.0" y2="180.0"/><text class="t-tick" x="56.0" y="184.0" text-anchor="end">10</text><line class="grid" x1="64.0" y1="110.0" x2="484.0" y2="110.0"/><text class="t-tick" x="56.0" y="114.0" text-anchor="end">100</text><line class="grid" x1="64.0" y1="40.0" x2="484.0" y2="40.0"/><text class="t-tick" x="56.0" y="44.0" text-anchor="end">1,000</text><text class="t-tick" x="64.0" y="270.0" text-anchor="middle">1</text><text class="t-tick" x="166.4" y="270.0" text-anchor="middle">30</text><text class="t-tick" x="272.2" y="270.0" text-anchor="middle">60</text><text class="t-tick" x="378.1" y="270.0" text-anchor="middle">90</text><text class="t-tick" x="484.0" y="270.0" text-anchor="middle">120</text><text class="t-tick" x="274.0" y="290.0" text-anchor="middle">layer</text><polyline class="l2" points="64.0,230.1 67.5,228.6 71.1,220.1 74.6,220.8 78.1,212.6 81.6,212.9 85.2,210.8 88.7,198.8 92.2,204.7 95.8,203.2 99.3,207.1 102.8,207.6 106.4,201.4 109.9,189.4 113.4,192.5 116.9,193.6 120.5,193.1 124.0,180.3 127.5,193.3 131.1,191.8 134.6,185.6 138.1,181.0 141.6,181.4 145.2,174.3 148.7,176.2 152.2,161.6 155.8,155.5 159.3,170.1 162.8,164.1 166.4,169.5 169.9,166.5 173.4,161.6 176.9,158.4 180.5,158.5 184.0,160.3 187.5,179.9 191.1,155.1 194.6,153.5 198.1,147.7 201.6,148.5 205.2,170.0 208.7,156.4 212.2,144.3 215.8,143.8 219.3,148.9 222.8,155.0 226.4,161.3 229.9,153.0 233.4,156.4 236.9,159.4 240.5,161.7 244.0,155.3 247.5,153.3 251.1,148.0 254.6,149.2 258.1,142.4 261.6,140.2 265.2,154.3 268.7,141.5 272.2,140.1 275.8,136.4 279.3,138.9 282.8,127.8 286.4,127.4 289.9,140.6 293.4,150.3 296.9,154.1 300.5,132.0 304.0,137.5 307.5,129.1 311.1,127.5 314.6,117.1 318.1,128.9 321.6,118.9 325.2,112.5 328.7,121.0 332.2,120.3 335.8,111.3 339.3,113.9 342.8,114.7 346.4,109.8 349.9,93.6 353.4,96.3 356.9,99.4 360.5,107.4 364.0,104.9 367.5,99.1 371.1,102.3 374.6,96.1 378.1,87.2 381.6,93.6 385.2,97.3 388.7,103.1 392.2,101.7 395.8,101.6 399.3,101.5 402.8,98.7 406.4,101.3 409.9,101.2 413.4,97.6 416.9,84.3 420.5,69.1 424.0,58.5 427.5,61.3 431.1,60.2 434.6,55.8 438.1,52.3 441.6,62.2 445.2,53.6 448.7,60.4 452.2,63.3 455.8,57.1 459.3,66.0 462.8,74.0 466.4,73.2 469.9,72.1 473.4,73.8 476.9,59.6 480.5,50.0 484.0,66.3"/><circle class="s2" cx="484.0" cy="66.3" r="4"/><text class="t-note" x="494.0" y="70.3" text-anchor="start">HC, worst seed: 420</text><polyline class="l1" points="64.0,238.4 67.5,233.6 71.1,231.5 74.6,227.7 78.1,222.4 81.6,222.6 85.2,228.6 88.7,220.1 92.2,215.8 95.8,215.8 99.3,210.0 102.8,216.0 106.4,212.2 109.9,206.0 113.4,219.0 116.9,217.7 120.5,213.2 124.0,212.1 127.5,202.1 131.1,210.1 134.6,206.6 138.1,206.0 141.6,209.7 145.2,220.2 148.7,230.9 152.2,216.3 155.8,214.8 159.3,224.2 162.8,212.5 166.4,205.6 169.9,201.3 173.4,205.6 176.9,194.3 180.5,200.6 184.0,194.6 187.5,190.8 191.1,189.6 194.6,187.9 198.1,187.0 201.6,191.0 205.2,195.4 208.7,195.9 212.2,194.4 215.8,195.8 219.3,184.3 222.8,184.9 226.4,190.5 229.9,175.8 233.4,173.7 236.9,194.9 240.5,196.5 244.0,176.6 247.5,185.7 251.1,195.1 254.6,191.5 258.1,163.2 261.6,183.9 265.2,179.8 268.7,167.4 272.2,166.2 275.8,174.5 279.3,187.1 282.8,160.8 286.4,156.2 289.9,169.0 293.4,168.8 296.9,157.6 300.5,155.7 304.0,152.4 307.5,157.5 311.1,159.3 314.6,154.9 318.1,148.2 321.6,141.8 325.2,147.1 328.7,154.3 332.2,156.6 335.8,142.8 339.3,150.5 342.8,133.9 346.4,133.2 349.9,126.2 353.4,117.5 356.9,109.5 360.5,125.5 364.0,127.2 367.5,128.7 371.1,120.9 374.6,127.2 378.1,127.9 381.6,122.4 385.2,105.9 388.7,115.4 392.2,116.6 395.8,111.5 399.3,114.6 402.8,101.7 406.4,125.3 409.9,113.2 413.4,115.3 416.9,107.1 420.5,101.7 424.0,101.9 427.5,104.1 431.1,116.2 434.6,120.0 438.1,112.2 441.6,103.9 445.2,105.0 448.7,107.7 452.2,132.4 455.8,111.4 459.3,111.9 462.8,91.8 466.4,87.2 469.9,102.0 473.4,101.4 476.9,91.3 480.5,84.9 484.0,87.4"/><circle class="s1" cx="484.0" cy="87.4" r="4"/><text class="t-note" x="494.0" y="91.4" text-anchor="start">HC, median: 211</text><polyline class="l3" points="64.0,250.0 67.5,250.0 71.1,250.0 74.6,250.0 78.1,250.0 81.6,250.0 85.2,250.0 88.7,250.0 92.2,250.0 95.8,250.0 99.3,250.0 102.8,250.0 106.4,250.0 109.9,250.0 113.4,250.0 116.9,250.0 120.5,250.0 124.0,250.0 127.5,250.0 131.1,250.0 134.6,250.0 138.1,250.0 141.6,250.0 145.2,250.0 148.7,250.0 152.2,250.0 155.8,250.0 159.3,250.0 162.8,250.0 166.4,250.0 169.9,250.0 173.4,250.0 176.9,250.0 180.5,250.0 184.0,250.0 187.5,250.0 191.1,250.0 194.6,250.0 198.1,250.0 201.6,250.0 205.2,250.0 208.7,250.0 212.2,250.0 215.8,250.0 219.3,250.0 222.8,250.0 226.4,250.0 229.9,250.0 233.4,250.0 236.9,250.0 240.5,250.0 244.0,250.0 247.5,250.0 251.1,250.0 254.6,250.0 258.1,250.0 261.6,250.0 265.2,250.0 268.7,250.0 272.2,250.0 275.8,250.0 279.3,250.0 282.8,250.0 286.4,250.0 289.9,250.0 293.4,250.0 296.9,250.0 300.5,250.0 304.0,250.0 307.5,250.0 311.1,250.0 314.6,250.0 318.1,250.0 321.6,250.0 325.2,250.0 328.7,250.0 332.2,250.0 335.8,250.0 339.3,250.0 342.8,250.0 346.4,250.0 349.9,250.0 353.4,250.0 356.9,250.0 360.5,250.0 364.0,250.0 367.5,250.0 371.1,250.0 374.6,250.0 378.1,250.0 381.6,250.0 385.2,250.0 388.7,250.0 392.2,250.0 395.8,250.0 399.3,250.0 402.8,250.0 406.4,250.0 409.9,250.0 413.4,250.0 416.9,250.0 420.5,250.0 424.0,250.0 427.5,250.0 431.1,250.0 434.6,250.0 438.1,250.0 441.6,250.0 445.2,250.0 448.7,250.0 452.2,250.0 455.8,250.0 459.3,250.0 462.8,250.0 466.4,250.0 469.9,250.0 473.4,250.0 476.9,250.0 480.5,250.0 484.0,250.0"/><circle class="s3" cx="484.0" cy="250.0" r="4"/><text class="t-note" x="494.0" y="244.0" text-anchor="start">mHC, all seeds: 1.000</text></svg><figcaption>Our toy, on a log scale: the larger of the forward and the backward gain. Unconstrained mixing matrices reach hundreds over 120 layers; the projected (mHC) matrices stay within 0.0004 of 1 in every seed.</figcaption></figure>

The noise in our toy is random, not learned. It shows only the mechanism: small errors per layer compound. The paper's 3,000 comes from a real 27B run.

### The constraint: doubly stochastic mixing

mHC keeps the four streams and the mixing, but restricts what $$B_l$$ can be.

> [!DEFINITION] Doubly stochastic matrix
> A square matrix with no negative entries in which **every row sums to 1 and every column sums to 1**. Example: $$\begin{pmatrix} 0.366 & 0.634 \\ 0.634 & 0.366 \end{pmatrix}$$. The set of all of them is called the Birkhoff polytope.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §2.2 · page 8
> [![The V4 paper's mHC section; highlighted: HC training frequently exhibits numerical instability when stacking layers; the residual mapping is constrained to doubly stochastic matrices; its spectral norm is bounded by 1; the set is closed under multiplication](/img/deepseek/papers/p6-v4-mhc-constraint.png)](/img/deepseek/papers/p6-v4-mhc-constraint.png)
>
> **What it says:** with HC, DeepSeek finds "the training will frequently exhibit numerical instability when stacking multiple layers". mHC constrains $$B_l$$ to "doubly stochastic matrices"; the spectral norm "is bounded by 1", and the set "is closed under multiplication".
>
> **What it means:**
>
> Two facts, and both are about products. The spectral norm of a matrix is the most that it can stretch the length of any vector. "At most 1" means one matrix can never make any signal longer. "Closed under multiplication" means the product of many doubly stochastic matrices is itself doubly stochastic. The 2 x 2 example cannot happen.
>
> A third fact: because every column sums to 1, the **sum** of the streams is kept exactly. With one stream, the only doubly stochastic "matrix" is the number 1, so the bypass is the plain one.
>
> Note what the guarantee covers: the bypass. The layer outputs $$C_l F_l(\cdot)$$ are still added at every layer, as in any residual network, and the constraint says nothing about their size. V4 only keeps the weights in $$A$$ between 0 and 1, and in $$C$$ between 0 and 2, with a sigmoid (equations 6 and 7).

In symbols, with $$\mathbf{1}$$ for a column of ones, the constraint is (V4 paper, equation 2):

$$
B \mathbf{1} = \mathbf{1}, \qquad \mathbf{1}^\top B = \mathbf{1}^\top, \qquad B_{ij} \ge 0
$$

$$B \mathbf{1}$$ is the list of row sums, and $$\mathbf{1}^\top B$$ is the list of column sums. The papers state the two facts without a proof. Both proofs are short.

**The product stays in the set.** Take two such matrices, $$P$$ and $$Q$$. Work from the right, one matrix at a time:

$$
(PQ)\mathbf{1} = P(Q\mathbf{1}) = P\mathbf{1} = \mathbf{1}
$$

So every row of $$PQ$$ sums to 1. The same steps from the left give the columns. Its entries are sums of products of numbers that are not negative, so they are not negative either. Repeat this for 120 matrices: the whole product is one doubly stochastic matrix.

**No signal gets longer.** Let $$y = Bx$$. Output $$y_i$$ is an average of the inputs with the weights of row $$i$$. The square of an average is never more than the average of the squares. For 4 and 2 with equal weights, $$3^2 = 9$$ and $$(16 + 4)/2 = 10$$. The difference is the variance, which is never negative. Use this for each row, then add up the rows:

$$
\sum_i y_i^2 \;\le\; \sum_i \sum_j B_{ij} x_j^2 \;=\; \sum_j x_j^2 \sum_i B_{ij} \;=\; \sum_j x_j^2
$$

The first step needs the row sums, and the last step needs the column sums. That is why the matrix must have both. With rows alone, a matrix could send stream 1 to all four places: $$[1, 0, 0, 0]$$ becomes $$[1, 1, 1, 1]$$, which is twice as long.

Here are both facts on numbers from our script. Mix the streams $$[4, 2]$$ (mean 3) with the matrix above:

$$
\begin{pmatrix} 0.366 & 0.634 \\ 0.634 & 0.366 \end{pmatrix} \begin{pmatrix} 4 \\ 2 \end{pmatrix} = \begin{pmatrix} 2.732 \\ 3.268 \end{pmatrix}
$$

The streams changed; their mean is still 3.000. Each output is a weighted average of the inputs, with weights that sum to 1, so no output can be bigger than the biggest input. The length also obeys the proof: the sum of squares falls from $$16 + 4 = 20$$ to $$7.46 + 10.68 = 18.14$$.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_p6_streams"></div><figcaption>Two streams of 4 and 2 pass 40 mixing layers. One step up is a factor of ten. With rows that sum to 1.2 both streams reach about 4,400. With rows and columns that sum to 1 they meet at their mean, 3. Press both buttons. The layer outputs are left out.</figcaption></figure>

### Getting a doubly stochastic matrix: Sinkhorn-Knopp

The network produces a raw matrix of any numbers. It is a learned table plus a small part computed from the current state (V4 paper, equation 4). An algorithm published by [Sinkhorn and Knopp in 1967](https://msp.org/pjm/1967/21-2/p14.xhtml) turns it into a doubly stochastic one:

$$
M^{(0)} = \exp(\tilde B), \qquad M^{(t)} = T_r\big(T_c(M^{(t-1)})\big), \qquad B = M^{(20)}
$$

$$\tilde B$$ is the raw matrix, and $$\exp$$ works on each entry. $$T_c$$ divides every column by its sum, and $$T_r$$ divides every row by its sum. The number in brackets counts the rounds. Sinkhorn and Knopp proved that for a matrix of positive entries the loop always converges, to exactly one limit.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §2.2, Eq. 8 · page 8
> [![The V4 paper's projection step; highlighted: the Sinkhorn-Knopp algorithm, which applies an exponential and then alternates column and row normalization, with t_max = 20 as a practical value](/img/deepseek/papers/p6-v4-sinkhorn.png)](/img/deepseek/papers/p6-v4-sinkhorn.png)
>
> **What it says:** the "Sinkhorn-Knopp algorithm" first applies an exponential, $$M^{(0)} = \exp(\tilde B_l)$$, "and then iteratively performs column and row normalization". "We choose" $$t_{max} = 20$$ "as a practical value".
>
> **What it means:**
>
> The exponential makes every entry positive. Then divide each column by its sum, then each row by its sum, and repeat. Each step fixes one kind of sum and slightly breaks the other, but the error shrinks every round.
>
> Twenty rounds is a trade. The result is close to, not exactly, doubly stochastic. Our toy measured the largest spectral norm after 20 rounds at 1.000104, not 1. The mHC paper reports the same effect at scale: the composite gain reaches about 1.6 instead of 1, far below HC's 3,000. It is the backward gain, the column sums, that moves away from 1. Rows are divided last, so they are exact up to rounding.

Run it by hand on $$\exp(\text{raw}) = \begin{pmatrix} 1 & 3 \\ 1 & 1 \end{pmatrix}$$. The column sums are 2 and 4. Dividing gives $$\begin{pmatrix} 0.5 & 0.75 \\ 0.5 & 0.25 \end{pmatrix}$$, whose rows sum to 1.25 and 0.75. Dividing each row by its sum gives $$\begin{pmatrix} 0.4 & 0.6 \\ 0.667 & 0.333 \end{pmatrix}$$. Now the columns are off a little: 1.067 and 0.933. Keep going:

```python
def sinkhorn(raw, iters=20):
    """Method 1 (NumPy). exp() makes every entry positive; then alternate column and row normalisation.
    Same order as the paper's Eq. 8/9: M(t) = T_r(T_c(M(t-1)))."""
    M = np.exp(raw)
    for _ in range(iters):
        M = M / M.sum(axis=0, keepdims=True)     # T_c: every column sums to 1
        M = M / M.sum(axis=1, keepdims=True)     # T_r: every row sums to 1
    return M
```

```text
2) Sinkhorn-Knopp on raw = [[0, ln 3], [0, 0]], so exp(raw) = [[1, 3], [1, 1]]
   step 1 columns: [[0.500, 0.750], [0.500, 0.250]]  row sums [1.25, 0.75]
   step 1 rows   : [[0.400, 0.600], [0.667, 0.333]]  column sums [1.067, 0.933]
   step 2 columns: [[0.375, 0.643], [0.625, 0.357]]  row sums [1.018, 0.982]
   step 2 rows   : [[0.368, 0.632], [0.636, 0.364]]  column sums [1.005, 0.995]
   step 3 columns: [[0.367, 0.635], [0.633, 0.365]]  row sums [1.001, 0.999]
   step 3 rows   : [[0.366, 0.634], [0.634, 0.366]]  column sums [1.0, 1.0]
   after 20 steps: [[0.3660, 0.6340], [0.6340, 0.3660]], rows [1.0, 1.0], columns [1.0, 1.0]
   mixing the streams [4, 2]: [2.732, 3.268], mean before 3.000, mean after 3.000
```

<figure class="fig"><svg viewBox="0 0 680 184" role="img" aria-label="Sinkhorn-Knopp on the 2 x 2 matrix [[1, 3], [1, 1]]: alternate column and row normalisation until every row and every column sums to 1."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Sinkhorn-Knopp: divide columns by their sums, then rows, and repeat</text><text class="t-note" x="90.0" y="54.0" text-anchor="middle">exp(raw)</text><rect class="box" x="30.0" y="66.0" width="56.0" height="32.0" rx="4"/><text class="t-val" x="58.0" y="87.0" text-anchor="middle">1</text><rect class="box" x="92.0" y="66.0" width="56.0" height="32.0" rx="4"/><text class="t-val" x="120.0" y="87.0" text-anchor="middle">3</text><rect class="box" x="30.0" y="106.0" width="56.0" height="32.0" rx="4"/><text class="t-val" x="58.0" y="127.0" text-anchor="middle">1</text><rect class="box" x="92.0" y="106.0" width="56.0" height="32.0" rx="4"/><text class="t-val" x="120.0" y="127.0" text-anchor="middle">1</text><text class="t-muted" x="90.0" y="168.0" text-anchor="middle">rows 4, 2  cols 2, 4</text><line class="edge" x1="162.0" y1="106.0" x2="188.0" y2="106.0" marker-end="url(#ah)"/><text class="t-note" x="255.0" y="54.0" text-anchor="middle">columns / sum</text><rect class="box" x="195.0" y="66.0" width="56.0" height="32.0" rx="4"/><text class="t-val" x="223.0" y="87.0" text-anchor="middle">0.5</text><rect class="box" x="257.0" y="66.0" width="56.0" height="32.0" rx="4"/><text class="t-val" x="285.0" y="87.0" text-anchor="middle">0.75</text><rect class="box" x="195.0" y="106.0" width="56.0" height="32.0" rx="4"/><text class="t-val" x="223.0" y="127.0" text-anchor="middle">0.5</text><rect class="box" x="257.0" y="106.0" width="56.0" height="32.0" rx="4"/><text class="t-val" x="285.0" y="127.0" text-anchor="middle">0.25</text><text class="t-muted" x="255.0" y="168.0" text-anchor="middle">rows 1.25, 0.75</text><line class="edge" x1="327.0" y1="106.0" x2="353.0" y2="106.0" marker-end="url(#ah)"/><text class="t-note" x="420.0" y="54.0" text-anchor="middle">rows / sum</text><rect class="box" x="360.0" y="66.0" width="56.0" height="32.0" rx="4"/><text class="t-val" x="388.0" y="87.0" text-anchor="middle">0.4</text><rect class="box" x="422.0" y="66.0" width="56.0" height="32.0" rx="4"/><text class="t-val" x="450.0" y="87.0" text-anchor="middle">0.6</text><rect class="box" x="360.0" y="106.0" width="56.0" height="32.0" rx="4"/><text class="t-val" x="388.0" y="127.0" text-anchor="middle">0.667</text><rect class="box" x="422.0" y="106.0" width="56.0" height="32.0" rx="4"/><text class="t-val" x="450.0" y="127.0" text-anchor="middle">0.333</text><text class="t-muted" x="420.0" y="168.0" text-anchor="middle">cols 1.067, 0.933</text><line class="edge" x1="492.0" y1="106.0" x2="518.0" y2="106.0" marker-end="url(#ah)"/><text class="t-note" x="585.0" y="54.0" text-anchor="middle">after 20 steps</text><rect class="box-1" x="525.0" y="66.0" width="56.0" height="32.0" rx="4"/><text class="t-val" x="553.0" y="87.0" text-anchor="middle">0.366</text><rect class="box-1" x="587.0" y="66.0" width="56.0" height="32.0" rx="4"/><text class="t-val" x="615.0" y="87.0" text-anchor="middle">0.634</text><rect class="box-1" x="525.0" y="106.0" width="56.0" height="32.0" rx="4"/><text class="t-val" x="553.0" y="127.0" text-anchor="middle">0.634</text><rect class="box-1" x="587.0" y="106.0" width="56.0" height="32.0" rx="4"/><text class="t-val" x="615.0" y="127.0" text-anchor="middle">0.366</text><text class="t-muted" x="585.0" y="168.0" text-anchor="middle">rows 1, 1  cols 1, 1</text></svg><figcaption>Sinkhorn-Knopp on a 2 x 2 matrix. Three rounds already give sums within 0.001 of 1; V4 runs 20 rounds for every 4 x 4 matrix, at every layer, for every token.</figcaption></figure>

<figure class="fig sketch"><svg viewBox="0 0 600 420" role="img" aria-label="A loop. Sinkhorn-Knopp divides each column by its sum, then each row by its sum, and repeats. On the small example the row sums are 1.25 and 0.75 after one round, and 1.001 and 0.999 after three. V4 runs 20 rounds."><text class="sk-t sk-b" x="300" y="30" font-size="21" text-anchor="middle">make every row and every column sum to 1</text><path class="sk-f1" d="M36 80L244 80Q256 80 256 92L256 152Q256 164 244 164L36 164Q24 164 24 152L24 92Q24 80 36 80Z"/><path class="sk-l1" d="M34.1 78.8 C79.3 81.6, 119.3 81.3, 242.5 78.8 M35.5 79.9 C107.8 82.1, 182 82.1, 243.9 79.3 M244 80 C251.1 78.6, 255.7 83.7, 256.5 93.7 M244.7 80.6 C254.4 79.5, 256.5 83.7, 256.7 94.2 M256 93.9 C256.7 112.4, 257.3 129.2, 255.6 154 M255.3 92.1 C254.8 108.6, 256.1 123.5, 256.4 152.9 M256 152 C254.6 159.7, 251.1 163.9, 242.7 166.2 M257.3 152.6 C254.9 158.7, 249.5 165, 241.7 161.7 M244.1 163.6 C169 166.1, 90.8 164.6, 37.9 165.1 M243.1 164.9 C194 163.2, 142.9 163.6, 36.9 163.8 M36 164 C29.6 165.8, 26 159.5, 22.3 150.6 M37.5 162.3 C28.5 166.1, 23 161.1, 26.3 153.2 M23.6 153.7 C26.1 130.3, 25.7 114.1, 24.4 93.3 M23.5 150.9 C23.1 129, 23.6 107.9, 24.3 92.6 M24 92 C24.7 85.7, 28.5 78.4, 37.3 78 M24.8 93.6 C25.5 83.3, 28.8 80.8, 37.6 81.7 M36 80 C36 80, 36 80, 36 80 M36 80 C36 80, 36 80, 36 80"/><text class="sk-t sk-b" x="140" y="116" font-size="20" text-anchor="middle">columns</text><text class="sk-t" x="140" y="141.6" font-size="20" text-anchor="middle">divide each by its sum</text><path class="sk-f2" d="M356 80L564 80Q576 80 576 92L576 152Q576 164 564 164L356 164Q344 164 344 152L344 92Q344 80 356 80Z"/><path class="sk-l2" d="M356.8 81.7 C397.1 77.8, 440.7 78.6, 563.7 81.1 M355.8 79.1 C433.6 78.4, 510 79.8, 564.3 79 M564 80 C573.8 78.1, 576 82.7, 576.9 90.5 M563.8 80.4 C570.8 81.2, 574.8 84.7, 577.1 93.4 M576.3 90.1 C574.8 106.8, 576.1 121.1, 574 154 M576.3 92.3 C576.2 105.6, 575.4 117.5, 575 151.9 M576 152 C576.7 158, 570.6 166.1, 562.8 163.7 M577.1 150.5 C577.3 160.3, 571.7 164.1, 563.9 166 M562.8 164.3 C483.4 163.2, 401.6 164.8, 357.9 165.5 M564.5 164.9 C507 164.2, 448 163.7, 356 163.9 M356 164 C350.1 163.9, 346 157.9, 345.5 150.1 M354.3 162.4 C348.9 165.3, 343.9 160.9, 342.6 150.8 M342.6 150.5 C343.8 135.2, 344.6 116.1, 344.8 93.8 M344.2 151.5 C343.8 134.8, 343.1 118.5, 343.9 91.2 M344 92 C345.1 81.8, 349.6 79.1, 354.6 79.9 M345.2 92.9 C345.4 82.1, 347.1 78.4, 356 79.5 M356 80 C356 80, 356 80, 356 80 M356 80 C356 80, 356 80, 356 80"/><text class="sk-t sk-b" x="460" y="116" font-size="20" text-anchor="middle">rows</text><text class="sk-t" x="460" y="141.6" font-size="20" text-anchor="middle">divide each by its sum</text><path class="sk-l0 sk-thick" d="M261.8 99.9 C268.4 96.2, 287.7 78.6, 300.3 78.5 C312.9 78.5, 331 95.9, 337.3 99.5 M260.6 99 C267.2 95, 286.7 76.9, 299.7 77.2 C312.8 77.4, 332.7 96.7, 339.2 100.3"/><path class="sk-l0" d="M337.4 99.9 C335 99.9, 333.1 99, 324.6 97.7 M338.2 99.9 C335 99, 332.5 98.4, 325 97.2"/><path class="sk-l0" d="M338.6 99.5 C337.5 97.8, 337.3 95.3, 334.4 87.5 M338.3 100.4 C337.6 97.4, 336.9 94.4, 334.6 87.5"/><path class="sk-l0 sk-thick" d="M337.5 146.1 C331.4 149.8, 313.3 167.2, 300.7 167.1 C288.1 167.1, 268.3 149.2, 262 145.7 M338.9 145.4 C332.9 149.2, 313.3 167.7, 300.4 167.9 C287.5 168.1, 267.6 150, 261.4 146.5"/><path class="sk-l0" d="M261.7 146.2 C264.5 146.2, 267.3 147.7, 275.3 149.4 M261.8 145.8 C265.4 147.1, 268.7 147.4, 274.8 148.9"/><path class="sk-l0" d="M261.2 145.8 C263.2 147.9, 262.5 151.7, 264.8 158.4 M262 146.3 C262.6 149.9, 264 153.7, 265.6 158.4"/><text class="sk-t sk-b" x="300" y="208" font-size="21" text-anchor="middle">20 rounds in V4</text><path class="sk-l0 sk-dash" d="M14.4 231.3 C128.1 235.5, 242.7 234, 586 232.8 M14.1 232 C197.5 230.7, 380.1 230.4, 585.7 231.7"/><text class="sk-t sk-b" x="14" y="268" font-size="20" text-anchor="start">row sums of the small example</text><path class="sk-fbad" d="M26 286L186 286Q198 286 198 298L198 358Q198 370 186 370L26 370Q14 370 14 358L14 298Q14 286 26 286Z"/><path class="sk-lbad" d="M25.7 287.6 C59 286.2, 91.2 283.6, 187.4 286.3 M26.7 285.2 C80.7 286.2, 135.7 287.2, 185.7 284.9 M186 286 C195.4 284.4, 195.8 289.5, 197.6 297.1 M187.9 284.5 C194.1 285.9, 198.1 288.9, 197.7 298.3 M196.3 296.3 C196.9 313.5, 199.6 330.1, 196.2 359.8 M197.4 297.5 C196.5 312.2, 197.2 326.1, 197.1 358.9 M198 358 C197.1 364.3, 193.4 371.9, 185.8 371.5 M198.1 357.3 C198 364.1, 195.9 367.7, 188.3 371.5 M185.4 368.6 C123.9 372.8, 65.8 372, 28.1 371.3 M186.1 370.9 C129.6 371.7, 72.1 370.7, 24.9 371 M26 370 C20.1 372, 15.8 363.9, 14.9 356.4 M24.7 368.9 C17.3 370.1, 16.3 365.3, 13.8 358.2 M13.3 357.2 C12.3 334.2, 13.8 312.4, 13.4 299.4 M13.3 358.2 C13.4 336.7, 14.2 314, 14.9 297.6 M14 298 C14 287.9, 18.9 286.4, 25.5 287.9 M14.3 297.6 C14.2 288.8, 18.8 285.4, 28.5 287.4 M26 286 C26 286, 26 286, 26 286 M26 286 C26 286, 26 286, 26 286"/><text class="sk-t sk-b" x="106" y="322" font-size="20" text-anchor="middle">1.25, 0.75</text><text class="sk-t sk-cq" x="106" y="347.6" font-size="19.5" text-anchor="middle">round 1</text><path class="sk-l0" d="M199.5 328.1 C200.7 328, 201.9 327.6, 205.5 327.6 M200.3 328.2 C202 328, 204.2 328.1, 206 328.3"/><path class="sk-l0" d="M206.6 327.7 C203.9 329, 201.5 330.3, 194.7 335.1 M205.7 327.9 C202.1 330.5, 197.7 333, 195.1 334.9"/><path class="sk-l0" d="M206.1 327.3 C204.5 325.9, 202.1 325, 195.2 321.1 M205.9 327.6 C203.9 326.4, 201.3 325.5, 195.2 321.4"/><path class="sk-f2" d="M220 286L380 286Q392 286 392 298L392 358Q392 370 380 370L220 370Q208 370 208 358L208 298Q208 286 220 286Z"/><path class="sk-l2" d="M219.1 287.4 C251.6 289.4, 282.7 287.3, 377.9 288 M220 286.3 C256.1 286, 293.5 286.6, 379.3 286.1 M380 286 C387 286.8, 390.9 290, 393.1 297.5 M378.5 288 C388.8 287.7, 390.2 287.9, 393.5 300.3 M391.6 298.7 C390.2 319.8, 391.3 345.7, 392.5 359.7 M391 298.2 C392.3 312.5, 393.7 328.5, 392.3 357.2 M392 358 C390.3 366.6, 390 371.9, 380.3 370.3 M391.5 357.6 C391.4 365.5, 388.5 369, 380.9 368.8 M382 372.1 C336 370.2, 292.1 370.3, 222.1 368.9 M379.8 370.8 C334.4 371.2, 285.9 371.1, 219.5 369.3 M220 370 C211.8 368.6, 209.7 366.2, 208.6 358.7 M218.9 369.2 C213 372, 209 364.5, 208.4 358.8 M207.7 357.5 C207.7 345, 209.7 329.4, 209 297 M208 358.5 C208.5 333.6, 206.8 310.9, 207.1 298.9 M208 298 C209.7 290.1, 212.6 284.8, 222.1 286.8 M210 299.1 C207.7 289.1, 211.1 285.9, 221.2 288.4 M220 286 C220 286, 220 286, 220 286 M220 286 C220 286, 220 286, 220 286"/><text class="sk-t sk-b" x="300" y="322" font-size="20" text-anchor="middle">1.018, 0.982</text><text class="sk-t sk-cq" x="300" y="347.6" font-size="19.5" text-anchor="middle">round 2</text><path class="sk-l0" d="M393.3 328.1 C395.6 328.1, 396.5 327.9, 399.8 328.1 M394.1 327.9 C395.2 327.8, 396.9 327.8, 399.9 327.9"/><path class="sk-l0" d="M400.3 327.7 C397.4 329.1, 396.2 330.6, 389.1 334.2 M400.3 328.3 C397.3 330.2, 394.3 331.8, 389 334.5"/><path class="sk-l0" d="M399.9 327.3 C398 326.2, 395.2 325.5, 389.5 321.7 M399.6 328 C396.8 326.3, 393.5 323.9, 389.1 321"/><path class="sk-f3" d="M414 286L574 286Q586 286 586 298L586 358Q586 370 574 370L414 370Q402 370 402 358L402 298Q402 286 414 286Z"/><path class="sk-l3 sk-hatch" d="M405.3 288.7 C405.3 288.7, 405.3 288.7, 405.3 288.7 M405.3 288.7 C405.3 288.7, 405.3 288.7, 405.3 288.7 M403.2 301.7 C406.8 297, 412.9 293.4, 418.5 288.1 M405.8 303.2 C409.3 297.7, 413.1 293.3, 416.5 288.8 M404.4 314.6 C409.8 309.1, 414 304.4, 430.8 289.5 M405.1 315.3 C412.4 306.6, 421.8 296.9, 429.5 289.7 M404.8 331.7 C419.5 314, 428.5 300.2, 441.2 287.4 M404.7 330.2 C415.5 319.6, 425.9 305.9, 441 288 M403.3 345.6 C421.9 326.6, 434.3 305.7, 453.1 287.1 M404.6 343.4 C419.3 330.7, 430.5 315.8, 452 289.5 M405.4 357.2 C426.4 336, 445.5 313.1, 465.7 290.7 M405.8 357.3 C424.9 336.2, 441.8 315.7, 464.4 289.8 M408.8 367.4 C428.7 344.8, 449.2 320.4, 475 287.3 M408.1 368.2 C431.1 340.7, 454.9 314.4, 476 287.8 M421.4 367.9 C435.7 350.8, 449.8 332.6, 486.5 288.5 M421 367.6 C434.3 349.8, 449.7 331.4, 488.6 288.8 M432.4 368.2 C446.3 351.7, 460.5 336.3, 501.2 289.8 M431.8 366.9 C449.7 348.4, 466.8 327.9, 501.3 288.7 M442.4 366.5 C460.7 353, 474.4 334.4, 512 287.5 M443.2 368.5 C460.7 349.1, 476.3 331.2, 513.2 289.9 M454.8 368.3 C478.1 339.1, 505.3 313.6, 524.6 288.5 M455.8 367.6 C474.9 347.9, 492 326.3, 523.3 289.4 M467.3 368.6 C496.3 340.5, 517.8 308.7, 535 288.5 M469 366.4 C485.9 347.8, 504.4 327, 536.3 289 M480.8 369.6 C496.4 343.3, 517.2 321.1, 547.6 289.9 M478.8 367.7 C494.4 353.2, 508.7 336.6, 548.5 289.6 M493.7 368.1 C512.9 346.3, 530.6 323.8, 560.3 289.2 M490.7 368.5 C519.5 335.8, 544.4 305.7, 558.8 288.2 M502.9 368.6 C530.3 337.3, 557 307.4, 570.2 289.7 M504.3 368.7 C521 349.9, 537.9 330.5, 571.2 289.9 M516 366.1 C541.5 338.1, 563.3 312.9, 584.6 290.5 M516.1 368.4 C536.2 344.9, 557 320, 583.2 289.8 M528.6 368.8 C544.3 351.1, 560.8 328.4, 581.4 305.2 M527.1 367.1 C545 346.6, 564.8 326.5, 584.5 302.8 M538.9 366.6 C550.2 355.3, 560.4 345.3, 584.5 317.2 M540.6 368 C549.7 356.9, 558.3 346.4, 584.2 316.2 M551.3 366.2 C556.6 357.4, 567.3 348.7, 583.2 330.1 M551.8 368.2 C562.1 354.3, 574.5 341.6, 582.9 331.1 M562.2 365.9 C570.6 357.5, 576.4 351.1, 585.4 342.8 M562.1 366.8 C568.9 360.7, 575.2 352.9, 582.5 344.1 M574.6 368 C578.5 363.9, 581.3 359.1, 584 358 M575.9 367.6 C578.2 363.5, 582.3 360.6, 583.8 357.3"/><path class="sk-l3" d="M415.6 286.1 C446 289.2, 480.2 288.8, 574.2 288 M413.8 286.7 C468.5 284.7, 521 284.4, 573.4 286.9 M574 286 C581.3 284.3, 586.3 289.4, 584.6 299 M572.6 286.8 C579.8 286.3, 585.7 288, 584.7 296.4 M587.1 297.2 C587.5 313, 587.8 329.3, 587.2 359.6 M585.5 299.1 C586.3 312, 586.5 325, 586.1 358.9 M586 358 C585.6 367.3, 581.8 369.6, 574.9 370.9 M584.8 355.9 C587.1 368.5, 583.2 369.4, 575.8 370.4 M572.7 372 C511.5 369.2, 447.6 369.3, 416.1 371.3 M572.9 370.8 C531.6 369.8, 488.1 369.6, 413.1 369.9 M414 370 C404.1 372.1, 403.5 366.7, 401.1 356.1 M414.3 369.6 C404.1 368, 402.7 368.5, 404.4 357.1 M401.1 359 C400.8 344.1, 400 328.8, 400.4 299.5 M401.1 357.2 C402.2 336.2, 401.1 316.3, 401.2 298.8 M402 298 C401.4 288.5, 407.3 284, 416.1 287.5 M401.7 300 C400.9 288.2, 406.7 284, 412.3 287.1 M414 286 C414 286, 414 286, 414 286 M414 286 C414 286, 414 286, 414 286"/><text class="sk-t sk-b" x="494" y="322" font-size="20" text-anchor="middle">1.001, 0.999</text><text class="sk-t sk-cq" x="494" y="347.6" font-size="19.5" text-anchor="middle">round 3</text><text class="sk-t" x="300" y="404" font-size="20" text-anchor="middle">the error falls about 14 times in each round</text></svg><figcaption>In short: Sinkhorn-Knopp is a loop of two steps, columns then rows. The row sums of the example go from 1.25 and 0.75 to 1.001 and 0.999 in three rounds.</figcaption></figure>

The limit can be found without the loop. Dividing a row or a column by a number never changes the ratio $$\frac{M_{11} M_{22}}{M_{12} M_{21}}$$, because each divisor appears once on top and once below. It starts at $$\frac{1 \times 1}{3 \times 1} = \frac13$$. In the limit, both diagonal entries are $$p$$ and the other two are $$1 - p$$. So

$$
\frac{p^2}{(1-p)^2} = \frac13 \quad\Rightarrow\quad \frac{p}{1-p} = \frac{1}{\sqrt3} \quad\Rightarrow\quad p = \frac{1}{1 + \sqrt3} = 0.366
$$

The speed can be found too. Near the limit, let the column sums be off by a small $$\varepsilon$$: $$1 + \varepsilon$$ and $$1 - \varepsilon$$. Divide the columns. Row 1 now sums to about $$p(1 - \varepsilon) + (1-p)(1 + \varepsilon) = 1 + (1 - 2p)\varepsilon$$. So the error moved to the rows and shrank by the factor $$1 - 2p$$. Dividing the rows moves it back and shrinks it by the same factor again. One full round gives

$$
\varepsilon_{\text{new}} \approx (1 - 2p)^2 \, \varepsilon
$$

Here $$(1 - 0.732)^2 = 0.072$$, so the error falls about 14 times per round. The row sums show it: they are off by 0.25, then 0.018, then 0.001. This is our derivation for a 2 x 2 matrix, and it also shows when the loop is slow. If the matrix almost copies each stream, $$p$$ is near 1 and the factor is near 1. We started from $$M^{(0)} = \begin{pmatrix} 100 & 3 \\ 1 & 100 \end{pmatrix}$$. There $$p = 0.983$$ and the factor is 0.93. After 20 rounds a column is still off by 0.005. This fits the small error that the mHC paper sees after 20 rounds.

The script also checks this NumPy version against a PyTorch version written in log space, the safe form for large exponents: they agree to $$4.4 \times 10^{-16}$$.

> [!PAPER] Xie et al. (2025), mHC · §4.1 · page 8
> [![The mHC paper's list of properties; highlighted: norm preservation, the spectral norm is bounded by 1; compositional closure, closed under matrix multiplication; and the mapping acts as a convex combination of permutations](/img/deepseek/papers/p6-mhc-props.png)](/img/deepseek/papers/p6-mhc-props.png)
>
> **What it says:** "Norm Preservation", "Compositional Closure", and a geometric view: the residual mapping "acts as a convex combination of permutations".
>
> **What it means:**
>
> A permutation matrix just reorders the streams: stream 1 goes to slot 3, and so on. A doubly stochastic matrix is always a weighted average of such reorderings (Birkhoff's theorem). So mHC's bypass can shuffle and blend the streams, but never amplify them.
>
> The same property has a cost that the paper states gently: repeated averaging makes the streams more and more alike. In our toy, after 120 layers of pure mixing the four streams $$[3, -1, 2, 0]$$ all became 1.000, their mean. In a real model the layer outputs $$C_l F_l(\cdot)$$ keep adding new differences, so the streams stay useful.

### What mHC costs and what it buys

Four streams mean four times more data on the bypass, and the 20 Sinkhorn rounds run at every layer.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §3.4.2 · page 20
> [![The V4 paper's mHC engineering: fused kernels, selective recomputation and an adjusted DualPipe schedule; highlighted: the wall-time overhead of mHC is only 6.7 percent of the overlapped 1F1B pipeline stage](/img/deepseek/papers/p6-v4-mhc-cost.png)](/img/deepseek/papers/p6-v4-mhc-cost.png)
>
> **What it says:** with fused kernels, recomputation and a changed pipeline schedule, "the wall-time overhead of mHC" is "only 6.7% of the overlapped 1F1B pipeline stage".
>
> **What it means:**
>
> The arithmetic of mHC is small; the memory traffic is not. The 6.7% is measured against one stage of the training pipeline, not against the whole run. DeepSeek pays it because the mHC paper's 27B tests showed clear gains over a plain residual baseline. Examples: BBH 43.8 to 51.0 and DROP 47.0 to 53.9 (mHC paper, Table 4). V4.1 later cuts the traffic further (Single-Pass mHC, below).

### Single-Pass mHC in V4.1

V4.1 keeps mHC but changes one index in the formula, to save memory traffic at inference.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4.1-Flash · §2.4.1, Eq. 6 · page 13
> [![The V4.1 paper's Single-Pass mHC: every block consumes the mixing coefficients produced by the previous one, so X_l+1 = B_l X_l + C_l F_l(A_l-1 X_l)](/img/deepseek/papers/p6-v41-single-pass.png)](/img/deepseek/papers/p6-v41-single-pass.png)
>
> **What it says:** in Single-Pass mHC "every block consumes the mixing coefficients produced by the previous one": the input uses $$A_{l-1}$$ instead of $$A_l$$. The fused Mega-mHC kernel reads and writes the residual once, "halving the activation memory traffic of our original implementation".
>
> **What it means:**
>
> The problem was a wait. To compute $$A_l$$, the kernel must read all of $$X_l$$ first. Only then can it read $$X_l$$ again to mix the input. Using last layer's $$A_{l-1}$$ removes the wait, so one pass is enough. The paper reports negligible quality loss. The traffic falls from $$(4n + 4)d$$ to the lower bound $$(2n + 2)d$$ values per layer. With $$n = 4$$ that is 20d down to 10d.

The count behind "halving" is short. The stream has $$n$$ copies of $$d$$ numbers, and there is one layer output of $$d$$ numbers. The least a layer can do is read all of them once and write all of them once. That is $$(n + 1)d$$ reads and $$(n + 1)d$$ writes, so $$(2n + 2)d$$. V4's kernels moved $$(4n + 4)d$$. With $$n = 4$$ and V4.1's $$d = 5{,}120$$, that is 102,400 numbers per layer and token before, and 51,200 after.

## FP4 expert weights

Most of a V4 model's parameters sit in its routed experts. In V4-Flash they are $$43 \times 256 \times 3 \times 4{,}096 \times 2{,}048 = 277.0$$ billion of the 284 billion, by our count from the config. The factors are the layers, the experts in a layer, the three matrices of an expert, and the two sides of a matrix. Shrinking the experts shrinks the model. V4 stores them in FP4. On the chips of that time, the paper says, an FP4 x FP8 product has the same peak speed as FP8 x FP8 (page 5). So the sure gain is memory: smaller files, and fewer bytes to move for each token.

> [!DEFINITION] FP4 and MXFP4
> **FP4** is a number format with 4 bits for each value, against 8 for FP8 and 16 for BF16. A block of values shares one **scale**, a factor that sets their range. **MXFP4** is the open standard: one 8-bit scale for every 32 values, so a value takes $$4 + 8/32 = 4.25$$ bits.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §5.2.1 · page 33
> [![The V4 paper's FP4 quantization-aware training; highlighted: MoE expert weights are a major source of GPU memory occupancy, the FP4-to-FP8 dequantization is lossless, and FP8 has 2 additional exponent bits](/img/deepseek/papers/p6-v4-qat.png)](/img/deepseek/papers/p6-v4-qat.png)
>
> **What it says:** FP4 (MXFP4) is applied to "MoE expert weights, which are a major source of GPU memory occupancy", and to the indexer's query-key path, during post-training. "Our FP4-to-FP8 dequantization is lossless" because FP8 has "2 additional exponent bits".
>
> **What it means:**
>
> In post-training, the full-precision weights are rounded to FP4 at every step, and the model learns to work well with the rounded version. This is **quantization-aware training**: the model sees its own rounding errors while it can still adapt to them.
>
> "Lossless" means an FP4 value with its scale converts into FP8 exactly, because FP8 has more exponent range. The paper adds one condition: the scales inside one FP8 block must not differ by too much. DeepSeek reports that its weights meet it. So the FP8 matrix units compute with exactly the FP4 weights the model was trained on.

The size follows from the bits. A weight in MXFP4 takes 4.25 bits, so $$P$$ weights take:

$$
\text{bytes} = P \times \frac{4.25}{8}
$$

A tiny example: 32 weights take $$32 \times 4.25 / 8 = 17$$ bytes, which is 16 bytes of values and 1 byte of scale. For the 277.0 billion routed weights of V4-Flash this gives 147.2 GB. Our script adds the rest:

```text
V4-Flash routed experts: 43 layers x 256 x 3 x 4096 x 2048 = 277.0B parameters
  in FP4 with one 1-byte scale per 32 values: 147.2 GB;  the other ~7B in FP8: ~7 GB;  estimate 154 GB  (published files: 159.6 GB)
  the same 284B in BF16 would be 568 GB
```

Our estimate of 154 GB is close to the 159.6 GB of the published V4-Flash files. Part of the gap has a known cause. The files also hold the MTP block, so Hugging Face counts 290.9B parameters, not 284B. The routed experts of that block alone are $$256 \times 3 \times 4{,}096 \times 2{,}048 = 6.44$$ billion weights, or 3.4 GB in MXFP4. Other weights are stored in BF16, such as the output head, which adds 0.5 GB. We did not account for the rest. The point is the other line: in BF16 the same model would be 568 GB. [The page on running DeepSeek](deepseek-7-running-deepseek.md) turns these sizes into GPU counts.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="Two bars drawn to scale. The 284B parameters of V4-Flash in BF16 would need 568 GB. The published files, with the experts in FP4, are 159.6 GB."><text class="sk-t sk-b" x="14" y="30" font-size="21" text-anchor="start">the files of V4-Flash, drawn to scale</text><text class="sk-t" x="14" y="76" font-size="20" text-anchor="start">284B parameters in BF16</text><path class="sk-fbad" d="M22 88L574 88Q582 88 582 96L582 136Q582 144 574 144L22 144Q14 144 14 136L14 96Q14 88 22 88Z"/><path class="sk-lbad" d="M21.1 87.4 C133.2 89.8, 242.9 89.6, 573.3 87.4 M21.8 87.9 C214.5 90.7, 408.1 90.7, 574 87.7 M574 88 C578.4 86.6, 581.7 90.3, 582.5 97.7 M574.7 88.6 C581.8 87.5, 582.5 90.3, 582.7 98.2 M582 97.9 C582.6 110.2, 583.2 120.9, 581.6 138 M581.3 96.1 C581 107.2, 582.3 116.7, 582.4 136.9 M582 136 C580.6 141, 578.4 143.9, 572.7 146.2 M583.3 136.6 C580.9 140, 576.8 145, 571.7 141.7 M574.1 143.8 C372.9 146.1, 170.3 145.4, 22.9 144.5 M573.6 144.4 C440.5 143.1, 306.4 143.3, 22.4 143.9 M22 144 C18.3 145.8, 16 140.8, 12.3 134.6 M23.5 142.3 C17.2 146.1, 13 142.4, 16.3 137.2 M13.6 137.7 C16.1 121, 15.7 111.4, 14.4 97.3 M13.5 134.9 C13.3 120.4, 13.8 106.7, 14.3 96.6 M14 96 C14.7 92.4, 17.2 86.4, 23.3 86 M14.8 97.6 C15.5 90, 17.5 88.8, 23.6 89.7 M22 88 C22 88, 22 88, 22 88 M22 88 C22 88, 22 88, 22 88"/><text class="sk-t sk-b" x="298" y="123.8" font-size="23" text-anchor="middle">568 GB</text><text class="sk-t" x="14" y="190" font-size="20" text-anchor="start">experts in FP4, the rest in FP8</text><path class="sk-f3" d="M22 202L166 202Q174 202 174 210L174 250Q174 258 166 258L22 258Q14 258 14 250L14 210Q14 202 22 202Z"/><path class="sk-l3 sk-hatch" d="M16.7 205.3 C16.7 205.3, 16.7 205.3, 16.7 205.3 M16.7 205.3 C16.7 205.3, 16.7 205.3, 16.7 205.3 M17.7 219.7 C19.3 216.3, 24.2 212, 29.4 206.1 M16.6 218.2 C20.9 214.3, 23.9 209.5, 28.7 205.7 M18.4 233.1 C21.7 226.4, 27.7 219.7, 40 203.7 M16.5 231.9 C25.4 221, 36.3 210.5, 41.1 204.5 M18 248.5 C31.5 231.8, 45.7 216, 51.5 205.8 M16.5 247.3 C30.9 232.3, 42.6 216.6, 53.6 205.3 M19.1 258.9 C35.1 242.9, 48 222.9, 65 202.7 M20.3 255.9 C30.2 246.9, 39.7 235.3, 65.4 205 M30.3 256.6 C43.7 244.3, 56 233, 78.7 206.8 M32.6 257.4 C43.5 244.8, 52.9 232.7, 76.1 205 M41.8 257.2 C56.6 243.5, 70.1 226.2, 89.1 203.4 M43.8 256.7 C54.5 244.8, 65.1 230.6, 87.3 204.3 M54.1 257.3 C63.1 245.2, 72 235.8, 99.8 203.4 M55.4 257.9 C71 238.8, 86.4 221.5, 99.7 205.7 M65.8 257.3 C76.3 248.1, 86.9 234.9, 114.2 206.7 M66.3 256.1 C82.8 237.9, 98.7 220.8, 112.7 204.1 M78.6 256.6 C96.1 239.7, 111.1 220, 122.9 205.8 M78.9 257.3 C90.7 242.9, 103.1 227.9, 124 205.9 M89.3 257.1 C100 242.6, 112.4 231.6, 135.1 203.2 M91.1 257.6 C102.6 246, 111.6 234.2, 136.8 204.2 M103.8 257.9 C115.1 246.3, 126.9 232, 148.9 205.3 M103.6 256.4 C111.8 245.8, 122.7 234.2, 147.8 204.7 M115 259.4 C127.7 241.7, 141.5 226.4, 159.8 205.4 M115.1 258 C130.5 240.3, 146.5 222.7, 159.4 206 M127.4 257.3 C138.9 246.9, 147 232.2, 171.4 204.4 M126.4 257.4 C141.8 239.9, 155.9 223.2, 170.2 205.5 M138.5 255.9 C151.5 240.8, 166 226, 172.4 221 M139.6 258.1 C149.2 244.3, 162.2 231.1, 172 218.8 M149.4 257.9 C156.5 247.2, 162.5 240.3, 173.7 233 M150.9 258 C159.1 247.8, 166.1 238.5, 171 232.1 M162 258.1 C164.8 255.9, 167.7 252.7, 171.8 248.4 M162.2 256.7 C164.8 253.8, 168.3 251.4, 171.1 247.4"/><path class="sk-l3" d="M21.7 202.7 C52 200.7, 78.5 202.8, 166.9 201.5 M22.2 202.4 C78.4 201.5, 135.8 202.4, 166.9 202.9 M166 202 C171.4 204, 174.3 206.7, 175.3 209.7 M165 202.1 C171.6 199.9, 176.1 206.4, 175.6 210.7 M174.6 208.7 C175 224, 172.6 240.3, 174.8 252 M173 210.5 C174.2 225.2, 173.7 240.8, 173.9 248.9 M174 250 C172.3 256.2, 169.5 257.8, 164.9 259.6 M175 250.8 C172.6 257.2, 173.2 257.2, 168.1 259.3 M167.5 259.3 C134.9 258.5, 104.8 259.5, 24.2 255.8 M166 259 C122 257.1, 77.1 258, 21.1 258.1 M22 258 C14.9 256, 16 256, 14.4 252 M21.4 256.4 C18 258.5, 14.8 256, 14.1 251.5 M15.9 249.7 C11.8 238.8, 13.8 230.8, 15.2 207.9 M14.9 250.2 C14.5 234.4, 14.8 218.8, 13.5 210.1 M14 210 C15.5 203.1, 14.9 201.8, 22.4 203.8 M15.7 210.2 C15.2 206.7, 19.1 203.1, 20.4 204.2 M22 202 C22 202, 22 202, 22 202 M22 202 C22 202, 22 202, 22 202"/><text class="sk-t sk-c3 sk-b" x="190" y="238" font-size="23" text-anchor="start">159.6 GB</text><text class="sk-t sk-cq" x="14" y="304" font-size="20" text-anchor="start">the files also hold the MTP block</text></svg><figcaption>In short: two bars drawn to scale. The 284B parameters of V4-Flash would need 568 GB in BF16. The published files, with the experts in FP4 and the MTP block included, are 159.6 GB.</figcaption></figure>

## Muon: equal steps in every direction

V4 trains most of its matrices with the Muon optimizer. [An earlier page](racing-adamw-on-a-laptop.md) explains it with a scene. In short, a gradient matrix pushes hard along a few directions and weakly along the rest. Those strengths are its **singular values**. Muon keeps the directions and brings the strengths close to 1, so weak directions also learn.

To compute the strengths exactly is slow. V4 applies a polynomial ten times instead (V4 paper, equation 28):

$$
M_k = a M_{k-1} + b \, (M_{k-1} M_{k-1}^\top) M_{k-1} + c \, (M_{k-1} M_{k-1}^\top)^2 M_{k-1}
$$

$$M_0$$ is the momentum (a running sum of gradients) divided by the root of the sum of its squared entries, so no strength is above 1. The numbers $$a$$, $$b$$ and $$c$$ are fixed. Why does this change only the strengths? Write $$M = U \Sigma V^\top$$, where $$U$$ and $$V$$ hold the directions and $$\Sigma$$ the strengths. In $$M M^\top M$$ the middle parts $$V^\top V$$ and $$U^\top U$$ are the identity and vanish. What is left is $$U \Sigma^3 V^\top$$. The last term becomes $$U \Sigma^5 V^\top$$ in the same way. So each strength $$s$$ follows its own small rule:

$$
s \;\rightarrow\; a s + b s^3 + c s^5
$$

The first 8 steps use $$(3.4445, -4.7750, 2.0315)$$. A weak strength grows about 3.4 times in each step: 0.1 becomes $$0.34445 - 0.00478 + 0.00002 = 0.3397$$. These steps are fast but rough. By our calculation they leave every strength that started above 0.001 between about 0.68 and 1.13. A much weaker one needs more steps, and 0 stays 0.

The last 2 steps use $$(2, -1.5, 0.5)$$. Put in $$s = 1$$: $$2 - 1.5 + 0.5 = 1$$, so 1 stays 1. The slope there is $$2 - 4.5 + 2.5 = 0$$, so an error of $$e$$ shrinks to about $$e^2 / 2$$. After these two steps, every such strength is within 0.001 of 1. The original Muon stops after a rough stage; the exact finish is V4's addition, which it calls "hybrid". The result is then multiplied by a fixed factor and the learning rate (Algorithm 1).

## DSpark and the official V4 releases

DSpark is V4's new draft model for speculative decoding. In speculative decoding a small, fast model drafts the next tokens, and the large model checks them in one pass ([LLM inference, Part 4](llm-inference-4-speculative-decoding.md)). [The page on the V3 architecture](deepseek-2-the-v3-architecture.md) shows how V3 drafted one token with its MTP module. DSpark replaces that one-token drafter.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4.1-Flash · §2.4.3 · page 14
> [![The V4.1 paper's description of DSpark; highlighted: three Transformer blocks, logits for five draft positions in parallel, a lightweight Markov head, and a confidence head](/img/deepseek/papers/p6-v41-dspark.png)](/img/deepseek/papers/p6-v41-dspark.png)
>
> **What it says:** the drafter has "three Transformer blocks" with a 128-token window. One pass gives base logits for "five draft positions in parallel", a "lightweight Markov head" models dependencies between the draft tokens, and a "confidence head predicts" how likely each draft token is to be accepted.
>
> **What it means:**
>
> Drafting five tokens at once is fast, but each position guesses without knowing the guesses before it. The Markov head is a small sequential layer that lets each draft position look at the previous one.
>
> The confidence head serves the server. When it is busy, checking drafts that will probably fail wastes batch space. So DSpark verifies only as far as a draft is likely to survive.
>
> The rule is a running product. The head gives each draft position $$i$$ a confidence $$c_i$$: the chance that it is accepted if all positions before it were. The chance that the draft survives up to position $$j$$ is
>
> $$
> a_j = c_1 \times c_2 \times \cdots \times c_j
> $$
>
> With confidences 0.9, 0.8 and 0.7, the third token survives with $$0.9 \times 0.8 \times 0.7 = 0.504$$. The scheduler compares these chances across all requests and picks how far to verify each (DSpark paper, Algorithm 1, page 8). It must not look at a later guess to decide about an earlier one, or the output probabilities change. [The page on DeepInfer, deeper](deepseek-deepinfer-deeper-and-compared.md) shows the full rule.

How many draft tokens survive on average? Let $$N$$ be the number that is accepted. Count it token by token: token $$j$$ adds 1 if the draft survives to position $$j$$, and 0 if not. The average of such a 0-or-1 count is its chance, $$a_j$$. Averages add up, even when the events depend on each other. So for $$k$$ draft tokens

$$
E[N] = \sum_{j=1}^{k} P(N \ge j) = a_1 + a_2 + \cdots + a_k
$$

$$E$$ means the average over many rounds. For the three confidences above, $$E[N] = 0.9 + 0.72 + 0.504 = 2.124$$. Check it the long way. The draft stops at 0, 1, 2 or 3 accepted tokens with chances 0.1, 0.18, 0.216 and 0.504. They add up to 1, and $$0.18 + 2 \times 0.216 + 3 \times 0.504 = 2.124$$. The large model adds one token of its own in every round, so a round gives 3.124 tokens on average.

If every confidence is the same number $$c$$, the sum has a short form:

$$
1 + E[N] = 1 + c + c^2 + \cdots + c^k = \frac{1 - c^{k+1}}{1 - c}
$$

To see it, multiply the sum by $$1 - c$$: all terms cancel in pairs except the first and the last. This is the formula of [Leviathan et al. (2022)](https://arxiv.org/abs/2211.17192), equation 1. With $$c = 0.8$$ and 5 tokens it gives $$(1 - 0.262)/0.2 = 3.69$$ tokens a round. With 50 tokens it gives almost 5, and it can never pass $$1/(1-c) = 5$$. So a long draft is soon useless, and better late guesses are worth more than extra ones.

> [!PAPER] Cheng et al. (2026), DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation · Abstract · page 1
> [![The DSpark abstract; highlighted: compared with the MTP-1 production baseline, DSpark accelerates per-user generation speeds by 60 to 85 percent at matched throughput levels](/img/deepseek/papers/p6-dspark-abstract.png)](/img/deepseek/papers/p6-dspark-abstract.png)
>
> **What it says:** in the DeepSeek-V4 serving system, under live traffic, compared with the MTP-1 baseline, DSpark "accelerates per-user generation speeds by 60%–85% at matched throughput levels".
>
> **What it means:**
>
> A server can always make one user faster by serving fewer users. Here the total tokens per second stays the same, and each user still sees text 1.6 to 1.85 times faster.

The 60 to 85% is for V4-Flash. For V4-Pro the same paper reports 57 to 78% (page 3).

DeepSeek first shipped DSpark checkpoints for the V4 preview in June. Then came the official releases. **V4-Flash-0731** "is the official release of DeepSeek-V4-Flash, superseding the preview version", with "a speculative decoding module attached" (model card). **V4-Pro-0813** is "built on the DeepSeek-V4-Pro (Preview) model structure, with a DSpark speculative decoding module attached". Its config adds DSpark fields such as `dspark_block_size: 5`. In V4.1-Flash, DSpark replaces MTP completely, and it trains after the backbone (V4.1 paper, page 14).

<details><summary>Research notes: assumptions and what we could not check</summary>

- Our size estimate for V4-Flash (154 GB) takes one byte for every weight outside the routed experts. Some of them are stored in BF16. The 159.6 GB is the size of the published files.
- The DSpark speed-up is DeepSeek's own measurement on its own service. We found no outside measurement of it.

</details>

> [!TAKEAWAYS]
> - A residual connection passes its input on unchanged. Hyper-connections keep 4 copies of the stream and mix them with a matrix in every layer.
> - Free mixing matrices multiply over depth. In a 27B model the gain of their product reached 3,000, and the loss jumped near step 12,000.
> - mHC forces each mixing matrix to be doubly stochastic: every row and every column sums to 1. A product of such matrices cannot amplify, so the bypass stays stable. With 20 rounds the matrices are only close to this, and the paper measures a gain of about 1.6.
> - Sinkhorn-Knopp makes such a matrix by dividing columns, then rows, 20 times. On our 2 x 2 example three rounds already give sums within 0.001 of 1. The loop is slower when the matrix is close to a plain copy.
> - In V4, mHC adds 6.7% to the time of one pipeline stage in training. V4.1's Single-Pass mHC halves its memory traffic at inference.
> - Routed experts are stored in FP4 (MXFP4), trained with quantization-aware training. V4-Flash's files are 159.6 GB, where BF16 would need 568 GB.
> - DSpark drafts 5 tokens per pass with a Markov head and a confidence head. The average number accepted is the sum of the survival chances. DeepSeek measured 60 to 85% faster per-user generation than MTP-1 at the same throughput.

## Next

[The page on running DeepSeek](deepseek-7-running-deepseek.md) turns all these numbers into hardware. It counts the GPUs each model needs, and what fits on one machine or on a CPU with lots of RAM. It also covers the quantized files, and how vLLM, SGLang, llama.cpp and DeepSeek's own serving system run them.

## References

- Xie et al. (2025). mHC: Manifold-Constrained Hyper-Connections. [arXiv:2512.24880](https://arxiv.org/abs/2512.24880)
- Zhu et al. (2024). Hyper-Connections. [arXiv:2409.19606](https://arxiv.org/abs/2409.19606)
- Sinkhorn and Knopp (1967). Concerning nonnegative matrices and doubly stochastic matrices. [Pacific Journal of Mathematics 21(2)](https://msp.org/pjm/1967/21-2/p14.xhtml)
- Leviathan et al. (2022). Fast Inference from Transformers via Speculative Decoding. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)
- DeepSeek-AI (2026). DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. [arXiv:2606.19348](https://arxiv.org/abs/2606.19348)
- DeepSeek-AI (2026). DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. [arXiv:2609.19969](https://arxiv.org/abs/2609.19969)
- Cheng et al. (2026). DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation. [arXiv:2607.05147](https://arxiv.org/abs/2607.05147)
- Model cards and configs: [DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash), [DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731), [DeepSeek-V4-Pro-0813](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813)
- Our scripts: `part6_mhc_toy.py`, `part6_kv_per_token.py` in `code/deepseek/`
