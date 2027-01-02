---
title: "Multi-Token Prediction and the 671B Count"
description: "DeepSeek-V3 trains one extra layer to predict two tokens ahead, and uses 37.55B of its 671B parameters for each token. Every number counted."
date: 2026-11-10
tags: [deepseek, mixture-of-experts, mla, attention, llm, architecture]
series: "DeepSeek, From the Ground Up"
series_part: 7
motif: blocks
accent: "#4f8cff"
---

The pages before this one built a DeepSeek-V3 layer: [the experts and the router](deepseek-2-the-v3-architecture.md), then [the attention with its small memory](deepseek-mla-multi-token-prediction-and-the-count.md#mla-a-small-memory-for-long-conversations). Two things are left. One extra layer sits outside the main stack. And the headline numbers, 671B and 37B, are still only claims.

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

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="The sentence: The cat sat on. At the word cat, the main model predicts the next word, sat. The extra layer is given the word sat and predicts the word after it, on."><path class="sk-f0" d="M32 150L130 150Q142 150 142 162L142 194Q142 206 130 206L32 206Q20 206 20 194L20 162Q20 150 32 150Z"/><path class="sk-l0" d="M29.8 148.6 C53.5 150.9, 71.3 150.6, 128.3 148.6 M31.4 149.8 C65.2 150.9, 101.2 150.9, 129.9 149.2 M130 150 C137.1 148.6, 141.7 153.7, 142.5 163.7 M130.7 150.6 C140.4 149.5, 142.5 153.7, 142.7 164.2 M142 163.9 C142.6 173.7, 143.2 181.9, 141.6 196 M141.3 162.1 C141 171.1, 142.3 178.4, 142.4 194.9 M142 194 C140.6 201.7, 137.1 205.9, 128.7 208.2 M143.3 194.6 C140.9 200.7, 135.5 207, 127.7 203.7 M130.2 205.5 C95.2 207.5, 56.9 205.8, 34.2 207.3 M129 207 C106.7 205.6, 82.1 206, 33 205.8 M32 206 C25.6 207.8, 22 201.5, 18.3 192.6 M33.5 204.3 C24.5 208.1, 19 203.1, 22.3 195.2 M19.6 195.7 C22.1 181.6, 21.7 174.7, 20.4 163.3 M19.5 192.9 C19.4 181.4, 19.9 170.6, 20.3 162.6 M20 162 C20.7 155.7, 24.5 148.4, 33.3 148 M20.8 163.6 C21.5 153.3, 24.8 150.8, 33.6 151.7 M32 150 C32 150, 32 150, 32 150 M32 150 C32 150, 32 150, 32 150"/><text class="sk-t" x="81" y="184.8" font-size="20" text-anchor="middle">The</text><path class="sk-f2" d="M178 150L276 150Q288 150 288 162L288 194Q288 206 276 206L178 206Q166 206 166 194L166 162Q166 150 178 150Z"/><path class="sk-l2" d="M178.9 151.9 C197 148.4, 218.9 149.4, 275.6 151.3 M177.8 149 C214.9 148.9, 250.3 150.5, 276.4 148.9 M276 150 C285.8 148.1, 288 152.7, 288.9 160.5 M275.8 150.4 C282.8 151.2, 286.8 154.7, 289.1 163.4 M288.3 160.1 C286.5 170.2, 287.9 177.8, 286 196 M288.3 162.3 C288.1 169.5, 287.4 175.1, 287 193.9 M288 194 C288.7 200, 282.6 208.1, 274.8 205.7 M289.1 192.5 C289.3 202.3, 283.7 206.1, 275.9 208 M274.6 206.4 C238.1 205.5, 199 207.3, 180.2 207.7 M276.6 207 C249.5 206.5, 220.8 206, 178 205.9 M178 206 C172.1 205.9, 168 199.9, 167.5 192.1 M176.3 204.4 C170.9 207.3, 165.9 202.9, 164.6 192.8 M164.6 192.5 C166 185.5, 166.8 174.6, 166.8 163.8 M166.2 193.5 C166 184.6, 165.3 176.2, 165.9 161.2 M166 162 C167.1 151.8, 171.6 149.1, 176.6 149.9 M167.2 162.9 C167.4 152.1, 169.1 148.4, 178 149.5 M178 150 C178 150, 178 150, 178 150 M178 150 C178 150, 178 150, 178 150"/><text class="sk-t sk-b" x="227" y="184.8" font-size="20" text-anchor="middle">cat</text><path class="sk-f0" d="M324 150L422 150Q434 150 434 162L434 194Q434 206 422 206L324 206Q312 206 312 194L312 162Q312 150 324 150Z"/><path class="sk-l0" d="M323.7 150.7 C344.8 148.5, 362.1 150.7, 422.9 149.5 M324.2 150.4 C362.4 149.4, 401.7 150.4, 422.9 150.9 M422 150 C430.1 152, 434.3 156.1, 435.3 161.7 M421 150.1 C430.2 147.9, 436.1 155.7, 435.6 162.7 M434.6 160.7 C434.9 173, 432.5 186.4, 434.8 196 M433 162.5 C434.3 174.3, 433.8 186.8, 433.9 192.9 M434 194 C432.3 202.8, 428.2 205.8, 420.9 207.6 M435 194.8 C432.6 203.9, 431.9 205.2, 424.1 207.3 M423.5 207.3 C400.6 206, 380.3 207, 326.2 203.8 M422 207 C392.4 205.2, 361.7 206, 323.1 206.1 M324 206 C314.3 204, 314 202.6, 312.4 196 M323.4 204.4 C317.4 206.5, 312.8 202.7, 312.1 195.5 M313.9 193.7 C309.9 184.9, 311.9 178.9, 313.2 159.9 M312.9 194.2 C312.5 181.5, 312.8 169.1, 311.5 162.1 M312 162 C313.5 152.4, 314.2 149.8, 324.4 151.8 M313.7 162.2 C313.2 156, 318.5 151.1, 322.4 152.2 M324 150 C324 150, 324 150, 324 150 M324 150 C324 150, 324 150, 324 150"/><text class="sk-t" x="373" y="184.8" font-size="20" text-anchor="middle">sat</text><path class="sk-f0" d="M470 150L568 150Q580 150 580 162L580 194Q580 206 568 206L470 206Q458 206 458 194L458 162Q458 150 470 150Z"/><path class="sk-l0" d="M468.4 149.6 C488.3 153.1, 509.6 152, 565.9 152.1 M470.6 149.6 C490.3 149.9, 511.7 150.3, 567.1 150.6 M568 150 C574.4 151.5, 580.6 155.1, 581.7 162.8 M566.1 149.9 C577.7 149.6, 580.4 151.7, 582 161.9 M580.9 161.2 C578 169.5, 580.7 182.3, 579.1 196 M580 162.6 C579.2 172.6, 581.1 183.5, 580.7 194.2 M580 194 C580.3 201.2, 578.1 208, 567 205 M580.9 192.7 C580.9 200.5, 575 204.2, 567.2 206.7 M567.9 208.1 C543.5 204, 522.4 204.1, 472.2 204.3 M567.3 207 C535.2 206.1, 500.4 206.1, 470.3 206.2 M470 206 C460.8 206.4, 459.9 201, 457.2 195.5 M470.6 204.5 C463.8 205.7, 459.8 202.5, 459.5 193.2 M458.9 194.8 C459.1 188.7, 457.9 178.8, 459.6 160.4 M457.4 194.8 C459.1 184.7, 458.2 174.7, 457 163 M458 162 C460 153, 461.2 150.5, 472.2 149.3 M460.1 161.5 C459.1 154.8, 462.8 148.7, 471.9 149.9 M470 150 C470 150, 470 150, 470 150 M470 150 C470 150, 470 150, 470 150"/><text class="sk-t" x="519" y="184.8" font-size="20" text-anchor="middle">on</text><path class="sk-l1 sk-thick" d="M227.2 144.7 C239.4 137.2, 275 100.2, 299.4 100.2 C323.7 100.3, 361 137.6, 373.4 144.9 M226.2 144.2 C238.8 136.9, 276.6 98.8, 301.1 98.7 C325.6 98.6, 360.8 135.9, 373 143.5"/><path class="sk-l1" d="M373.1 144.6 C369.8 143.3, 367.7 143.1, 360.6 140.3 M372.7 144.1 C369.9 143.5, 366.6 142.3, 360.4 140.8"/><path class="sk-l1" d="M372.7 144.2 C372.4 141.1, 372.1 139.5, 370.6 131.8 M372.8 143.8 C372.1 140.7, 371.1 136.7, 370.1 131.3"/><text class="sk-t sk-c1 sk-b" x="300" y="50" font-size="20" text-anchor="middle">main model: the next word</text><path class="sk-l3 sk-thick" d="M226.8 211.1 C250.4 222, 320.3 276, 367.4 276.7 C414.4 277.4, 485.3 225.3, 509.2 215.1 M225.6 212.6 C249.1 223.3, 319 274.9, 366.5 275.4 C414.1 276, 487.3 225.6, 511 215.7"/><path class="sk-l3" d="M510.3 215.4 C508.7 218.9, 507.9 220, 505.2 228.8 M510.1 216 C508.7 220, 506.7 223.6, 504.9 227.8"/><path class="sk-l3" d="M509.9 216.6 C507.8 216.5, 505.2 215.9, 497.6 217.5 M510.2 215.7 C505.6 216.5, 501.3 217.3, 497 217"/><text class="sk-t sk-c3 sk-b" x="300" y="296" font-size="20" text-anchor="middle">extra layer: the word after it</text><text class="sk-t sk-cq" x="300" y="324" font-size="19.5" text-anchor="middle">it is told that the next word is sat</text><text class="sk-t" x="300" y="362" font-size="20" text-anchor="middle">two targets from every position</text></svg><figcaption>In short: at each position the main model predicts the next token. The extra layer is told that token and predicts the one after it.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 780 284" role="img" aria-label="Multi-token prediction on a short sentence: the main model predicts the next token, the MTP module uses that state and the next token embedding to predict the token after it."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Training: at each position, the main model predicts the next token, the MTP module the one after</text><rect class="box" x="40.0" y="210.0" width="130.0" height="30.0" rx="8"/><text class="t-note" x="105.0" y="230.0" text-anchor="middle">input t1 = The</text><rect class="box-1" x="40.0" y="150.0" width="130.0" height="34.0" rx="8"/><text class="t-note" x="105.0" y="164.0" text-anchor="middle">main model</text><text class="t-tick" x="105.0" y="180.0" text-anchor="middle">h1</text><rect class="box-3" x="40.0" y="90.0" width="130.0" height="34.0" rx="8"/><text class="t-note" x="105.0" y="104.0" text-anchor="middle">MTP module</text><text class="t-tick" x="105.0" y="120.0" text-anchor="middle">+ Emb(t2)</text><line class="edge" x1="105.0" y1="210.0" x2="105.0" y2="186.0" marker-end="url(#ah)"/><line class="edge" x1="105.0" y1="150.0" x2="105.0" y2="126.0" marker-end="url(#ah)"/><text class="t-s1" x="175.0" y="172.0" text-anchor="start">-&gt; cat</text><text class="t-s3" x="105.0" y="70.0" text-anchor="middle">predicts t3 = sat</text><rect class="box" x="220.0" y="210.0" width="130.0" height="30.0" rx="8"/><text class="t-note" x="285.0" y="230.0" text-anchor="middle">input t2 = cat</text><rect class="box-1" x="220.0" y="150.0" width="130.0" height="34.0" rx="8"/><text class="t-note" x="285.0" y="164.0" text-anchor="middle">main model</text><text class="t-tick" x="285.0" y="180.0" text-anchor="middle">h2</text><rect class="box-3" x="220.0" y="90.0" width="130.0" height="34.0" rx="8"/><text class="t-note" x="285.0" y="104.0" text-anchor="middle">MTP module</text><text class="t-tick" x="285.0" y="120.0" text-anchor="middle">+ Emb(t3)</text><line class="edge" x1="285.0" y1="210.0" x2="285.0" y2="186.0" marker-end="url(#ah)"/><line class="edge" x1="285.0" y1="150.0" x2="285.0" y2="126.0" marker-end="url(#ah)"/><text class="t-s1" x="355.0" y="172.0" text-anchor="start">-&gt; sat</text><text class="t-s3" x="285.0" y="70.0" text-anchor="middle">predicts t4 = on</text><rect class="box" x="400.0" y="210.0" width="130.0" height="30.0" rx="8"/><text class="t-note" x="465.0" y="230.0" text-anchor="middle">input t3 = sat</text><rect class="box-1" x="400.0" y="150.0" width="130.0" height="34.0" rx="8"/><text class="t-note" x="465.0" y="164.0" text-anchor="middle">main model</text><text class="t-tick" x="465.0" y="180.0" text-anchor="middle">h3</text><rect class="box-3" x="400.0" y="90.0" width="130.0" height="34.0" rx="8"/><text class="t-note" x="465.0" y="104.0" text-anchor="middle">MTP module</text><text class="t-tick" x="465.0" y="120.0" text-anchor="middle">+ Emb(t4)</text><line class="edge" x1="465.0" y1="210.0" x2="465.0" y2="186.0" marker-end="url(#ah)"/><line class="edge" x1="465.0" y1="150.0" x2="465.0" y2="126.0" marker-end="url(#ah)"/><text class="t-s1" x="535.0" y="172.0" text-anchor="start">-&gt; on</text><text class="t-s3" x="465.0" y="70.0" text-anchor="middle">predicts t5 = the</text><rect class="box" x="580.0" y="210.0" width="130.0" height="30.0" rx="8"/><text class="t-note" x="645.0" y="230.0" text-anchor="middle">input t4 = on</text><rect class="box-1" x="580.0" y="150.0" width="130.0" height="34.0" rx="8"/><text class="t-note" x="645.0" y="164.0" text-anchor="middle">main model</text><text class="t-tick" x="645.0" y="180.0" text-anchor="middle">h4</text><rect class="box-3" x="580.0" y="90.0" width="130.0" height="34.0" rx="8"/><text class="t-note" x="645.0" y="104.0" text-anchor="middle">MTP module</text><text class="t-tick" x="645.0" y="120.0" text-anchor="middle">+ Emb(t5)</text><line class="edge" x1="645.0" y1="210.0" x2="645.0" y2="186.0" marker-end="url(#ah)"/><line class="edge" x1="645.0" y1="150.0" x2="645.0" y2="126.0" marker-end="url(#ah)"/><text class="t-s1" x="715.0" y="172.0" text-anchor="start">-&gt; the</text><text class="t-s3" x="645.0" y="70.0" text-anchor="middle">predicts t6 = mat</text><text class="t-tick" x="20.0" y="270.0" text-anchor="start">Inference: keep the module as a drafter. The main model checks the draft in its next pass; DeepSeek reports 85% to 90% accepted.</text></svg><figcaption>Multi-token prediction on a short sentence. At each position the main model predicts the next token. The MTP module takes the main model's hidden state and the embedding of that next token, and predicts the token after it.</figcaption></figure>

Training adds the loss of this extra prediction to the usual loss. These are the report's Equations 24 and 25; we wrote the sum with the main loss into one line. (The weak balance loss of [the page on the experts](deepseek-keeping-the-experts-busy.md#the-classic-fix-an-auxiliary-loss) comes on top.)

$$
\mathcal{L}^{k}_{\mathrm{MTP}} = -\frac{1}{T} \sum_{i=2+k}^{T+1} \log P^{k}_i[t_i], \qquad
\mathcal{L} = \mathcal{L}_{\mathrm{main}} + \frac{\lambda}{D} \sum_{k=1}^{D} \mathcal{L}^{k}_{\mathrm{MTP}}
$$

- $$P^{k}_i[t_i]$$ is the probability that module $$k$$ gave to the true token $$t_i$$. $$-\log$$ of it is the cross-entropy: 0 when the probability is 1, and larger when the module was less sure.
- $$T$$ is the number of positions that have a next token. A text of 6 tokens, as in the run above, has $$T = 5$$ in this formula (the run's own header counts the 6 tokens). The sum runs over the positions that have a target. That is $$T - k$$ positions, one fewer for each step ahead, but the report still divides by $$T$$.
- $$\mathcal{L}_{\mathrm{main}}$$ is the same loss for the main model's next-token prediction.
- $$D = 1$$ is the number of MTP modules, and $$\lambda$$ is their weight in the total loss.

By hand: a module that gives the true token a probability of 0.25 has a loss of $$-\log 0.25 = 1.386$$ at that position (natural logarithm). At 0.5 the loss is 0.693. In the 6-token run there are 4 such positions and $$T = 5$$. If all four get 0.25, the loss is $$4 \times 1.386 / 5 = 1.109$$. Why a logarithm? [The maths page](deepseek-the-maths-of-one-training-step.md#rung-4-the-logarithm-and-cross-entropy) builds the cross-entropy from zero.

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

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_p2_drafts"></div><figcaption>How guesses save passes. Each stair is one pass of the main model. A tall block is a settled word, a flat block is a guess. Compare no guesses, good guesses, and a wrong first guess: even then, nothing but the guess is lost.</figcaption></figure>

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

<figure class="fig sketch"><svg viewBox="0 0 600 300" role="img" aria-label="A number line from 0 to 671 billion parameters, the whole main model. A short piece at the start, 37.55 billion, is what one token uses. That is 5.6 percent."><text class="sk-t sk-b" x="14" y="30" font-size="22" text-anchor="start">all 671B parameters, as one line</text><path class="sk-l0 sk-thick" d="M13.1 109.4 C129.2 111.8, 242.9 111.7, 585.3 109.4 M13.8 109.9 C213.5 112.8, 414.1 112.8, 586 109.7"/><path class="sk-l0" d="M14.9 97.9 C13.5 100.8, 15.8 107.4, 13.6 125.3 M13.8 95 C14.3 105.8, 13.4 117.8, 14.4 122.9"/><path class="sk-l0" d="M585.7 96.7 C587.4 99.9, 585.1 107.7, 586.9 123.5 M586.2 96.4 C585.9 106.2, 586.8 118.2, 586.9 124.9"/><text class="sk-t" x="14" y="152" font-size="20" text-anchor="start">0</text><text class="sk-t" x="586" y="152" font-size="20" text-anchor="end">671B</text><path class="sk-f3" d="M17 96L43 96Q46 96 46 99L46 121Q46 124 43 124L17 124Q14 124 14 121L14 99Q14 96 17 96Z"/><path class="sk-l3 sk-hatch" d="M16.7 99.3 C16.7 99.3, 16.7 99.3, 16.7 99.3 M16.7 99.3 C16.7 99.3, 16.7 99.3, 16.7 99.3 M18.4 112.4 C19.7 109.5, 23.5 103.4, 28 97.9 M17.2 112.8 C19.7 108.4, 23.6 106.9, 28.4 100.1 M21.9 122.7 C26.8 117, 31.5 111.6, 41.5 97.9 M19.2 123.1 C27.1 113.9, 36.8 104.7, 41.4 99.7 M30.7 121.9 C38.8 117.3, 41.3 109.2, 47.2 105.9 M30.8 122.2 C36.9 117.5, 42.9 111.5, 48.4 103.9"/><path class="sk-l3" d="M18.6 94.5 C22.7 96.8, 29.4 97, 42.2 96.3 M18 97 C24 96.8, 30.3 96.5, 42.6 96.3 M43 96 C46.1 97, 46.8 97.1, 48 101 M44.7 95.7 C43 97.3, 44.6 95.7, 48.5 98.1 M47.2 98.8 C46.4 105.1, 45.5 110.6, 47.9 122.9 M47 99.8 C46.2 105.2, 46 111.7, 45.3 120.2 M46 121 C43.9 125, 46.7 123.8, 42.2 124.9 M46.7 122 C44.3 123.1, 46.1 126.4, 44.4 124 M41.4 122.6 C34.1 126, 30.8 125.2, 19.2 122.8 M43.9 125 C32.2 124.9, 22.9 124, 16.3 124.3 M17 124 C14.4 122.5, 15.9 124.7, 12 121.9 M18.7 122.6 C17.2 122.9, 11.7 123.3, 11.8 122.8 M13.9 123 C13 112.5, 13 104.9, 16 97.9 M14.2 120.2 C13.4 117.1, 13.5 111.6, 14.8 98.7 M14 99 C12 96.5, 15.2 97.2, 16.5 97.2 M12.1 97.8 C14.9 96.6, 14.1 97.3, 17.3 93.7 M17 96 C17 96, 17 96, 17 96 M17 96 C17 96, 17 96, 17 96"/><path class="sk-l3" d="M110.3 197.7 C93.6 182.6, 79.6 171.2, 34.5 130.6 M109.1 196.2 C90.6 180.6, 70.9 163.3, 34 132"/><path class="sk-l3" d="M33.7 132.2 C36.5 132, 39.4 133.3, 47.5 134.5 M33.8 131.8 C37.4 132.8, 40.8 132.9, 47 134"/><path class="sk-l3" d="M33.2 131.8 C35.4 133.8, 34.9 137.6, 37.8 144.1 M34 132.3 C34.9 135.9, 36.6 139.5, 38.5 144.1"/><text class="sk-t sk-c3 sk-b" x="120" y="204" font-size="21" text-anchor="start">one token uses 37.55B</text><text class="sk-t" x="120" y="232" font-size="20" text-anchor="start">5.6% of the line</text><text class="sk-t" x="300" y="280" font-size="20" text-anchor="middle">the rest waits for other tokens</text></svg><figcaption>In short: of a line 671B long, one token uses the first 37.55B, which is 5.6%.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 780 304" role="img" aria-label="Where DeepSeek-V3 keeps its parameters: 97.4 percent in routed experts; for one token, routed experts are 54 percent and attention 30 percent."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="34.0" text-anchor="start">All 671.0B parameters</text><g class="mark"><title>routed experts: 653.91B (97.4%)</title><rect class="s1" x="20.0" y="44" width="721.1" height="34"/></g><g class="mark"><title>attention (MLA): 11.41B (1.7%)</title><rect class="s2" x="741.1" y="44" width="12.6" height="34"/></g><g class="mark"><title>shared experts: 2.55B (0.4%)</title><rect class="s3" x="753.7" y="44" width="2.8" height="34"/></g><g class="mark"><title>dense FFN: 1.19B (0.2%)</title><rect class="s4" x="756.5" y="44" width="1.3" height="34"/></g><g class="mark"><title>embedding, head, routers, norms: 1.96B (0.3%)</title><rect class="box" x="757.8" y="44" width="2.2" height="34"/></g><text class="t-tick" x="20.0" y="98.0" text-anchor="start">routed experts 653.9B (97.4%)  ·  attention (MLA) 11.4B (1.7%)  ·  shared experts 2.6B (0.4%)</text><text class="t-tick" x="20.0" y="116.0" text-anchor="start">dense FFN 1.2B (0.2%)  ·  embedding, head, routers, norms 2.0B (0.3%)</text><text class="t-title" x="20.0" y="154.0" text-anchor="start">Used for one token: 37.6B</text><g class="mark"><title>routed experts: 20.43B (54.4%)</title><rect class="s1" x="20.0" y="164" width="402.7" height="34"/></g><g class="mark"><title>attention (MLA): 11.41B (30.4%)</title><rect class="s2" x="422.7" y="164" width="224.9" height="34"/></g><g class="mark"><title>shared experts: 2.55B (6.8%)</title><rect class="s3" x="647.6" y="164" width="50.3" height="34"/></g><g class="mark"><title>dense FFN: 1.19B (3.2%)</title><rect class="s4" x="697.9" y="164" width="23.4" height="34"/></g><g class="mark"><title>embedding, head, routers, norms: 1.96B (5.2%)</title><rect class="box" x="721.4" y="164" width="38.6" height="34"/></g><text class="t-tick" x="20.0" y="218.0" text-anchor="start">routed experts 20.4B (54.4%)  ·  attention (MLA) 11.4B (30.4%)  ·  shared experts 2.6B (6.8%)</text><text class="t-tick" x="20.0" y="236.0" text-anchor="start">dense FFN 1.2B (3.2%)  ·  embedding, head, routers, norms 2.0B (5.2%)</text><text class="t-tick" x="20.0" y="290.0" text-anchor="start">Colours: blue routed experts, orange attention, green shared experts, yellow dense FFN, grey the rest.</text></svg><figcaption>Where DeepSeek-V3's parameters are, from our count of config.json. Top: all 671.0 billion; routed experts are 97.4 percent. Bottom: the 37.6 billion one token uses; routed experts are 54 percent, attention 30 percent.</figcaption></figure>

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
