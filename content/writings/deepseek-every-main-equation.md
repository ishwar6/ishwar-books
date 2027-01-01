---
title: "The Main Equations of DeepSeek, on One Page"
description: "The equations behind DeepSeek's models in one list: what each one says, where it came from, why it matters, and the page that derives it by hand."
date: 2027-01-01
series: "DeepSeek, From the Ground Up"
series_part: 40
tags: [deepseek, maths, reference]
---

This page is a list to come back to. It holds the main equations of the series, in the order of the topics. Each one has its source, the reason it matters, and a link to the page that builds it step by step. If the signs are new to you, start with [the maths from zero](deepseek-10-the-maths-from-zero.md).

**How we tested them.** Every displayed equation of this series, and of our pages on [the DeepSeek-R1 paper](/papers/deepseek-r1/), has a test in [our code](https://github.com/ishwar6/ishwar-books/tree/main/code/deepseek/eqs). There are 452 tests for 493 displayed equations. A test works out the result from the definitions and compares it with the number on the page.

A derivation is checked on many random inputs, or with computer algebra. The tests check our maths. They do not check that a lab measured its own results correctly.

## The size of a model

### Every weight the model stores

$$
N_{\text{total}} = N_{\text{always}} + (E + s)\, P\, L_{\text{moe}}
$$

**Why it matters.** The total decides how much memory the model needs, used or not.

Our own step, from [Our own count from config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json). [See each step](deepseek-1-every-model-and-what-is-open.md#how-671b-becomes-37b).

### The weights that work on one token

$$
N_{\text{active}} = N_{\text{always}} + (k + s)\, P\, L_{\text{moe}}
$$

**Why it matters.** The active size decides how much work each token costs, and so the speed.

Our own step, from [Our own count; the V3 weight notes give 36.6B without the embedding](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/README_WEIGHTS.md). [See each step](deepseek-1-every-model-and-what-is-open.md#how-671b-becomes-37b).

### The bill for calling a model

$$
C = \frac{T_{\text{hit}}\, p_{\text{hit}} + T_{\text{miss}}\, p_{\text{miss}} + T_{\text{out}}\, p_{\text{out}}}{10^{6}}
$$

**Why it matters.** Three kinds of tokens have prices up to 200 times apart, so the mix decides the bill.

From [DeepSeek API docs, Models & Pricing, Deduction Rules](https://api-docs.deepseek.com/quick_start/pricing). [See each step](deepseek-open-code-data-and-api.md#how-a-bill-is-counted).


## Inside V3: experts and memory

### The score of an expert for a token

$$
s_{i,t} = \mathrm{Sigmoid}(u_t^{\top} e_i), \qquad \mathrm{Sigmoid}(x) = \frac{1}{1 + e^{-x}}
$$

**Why it matters.** With a softmax in its place, the gap between two experts would depend on all the others, and a bias would be hard to set.

From [DeepSeek-V3, Eq. 15](https://arxiv.org/abs/2412.19437). [See each step](deepseek-2-the-v3-architecture.md#the-equations-of-one-v3-moe-layer).

### Keep the top 8 and rescale them

$$
g'_{i,t} = \begin{cases} s_{i,t} & s_{i,t} \in \mathrm{Topk}(\{s_{j,t}\}, K_r) \\ 0 & \text{otherwise} \end{cases}, \qquad
g_{i,t} = \frac{g'_{i,t}}{\sum_{j=1}^{N_r} g'_{j,t}}
$$

**Why it matters.** Without the division, the size of the output would swing with how high the kept scores happen to be.

From [DeepSeek-V3, Eq. 13 and 14](https://arxiv.org/abs/2412.19437). [See each step](deepseek-2-the-v3-architecture.md#the-equations-of-one-v3-moe-layer).

### The output of a mixture-of-experts layer

$$
h'_t = u_t + \sum_{i=1}^{N_s} \mathrm{FFN}^{(s)}_i(u_t) + \sum_{i=1}^{N_r} g_{i,t}\, \mathrm{FFN}^{(r)}_i(u_t)
$$

**Why it matters.** An expert with a gate of 0 adds nothing, so it need not run: this is where the saving of work comes from.

From [DeepSeek-V3, Eq. 12; the weighted sum is from Shazeer et al. (2017), Eq. 1](https://arxiv.org/abs/2412.19437). [See each step](deepseek-2-the-v3-architecture.md#the-equations-of-one-v3-moe-layer).

### The bias that keeps the experts busy

$$
g'_{i,t} = \begin{cases} s_{i,t} & s_{i,t} + b_i \in \mathrm{Topk}(\{s_{j,t} + b_j\}, K_r) \\ 0 & \text{otherwise} \end{cases}
\qquad\quad
b_i \leftarrow b_i - \gamma \cdot \mathrm{sign}\big(\mathrm{load}_i - \overline{\mathrm{load}}\big)
$$

**Why it matters.** Without it a few experts take most tokens: the busiest one in our run got 678 where 128 is fair.

From [DeepSeek-V3, Eq. 16; Wang et al. (2024), Algorithm 1](https://arxiv.org/abs/2412.19437). [See each step](deepseek-keeping-the-experts-busy.md#the-bias-rule-written-out).

### One short vector for all keys and values

$$
c^{KV}_t = W^{DKV} h_t, \qquad k^{C}_t = W^{UK} c^{KV}_t, \qquad v^{C}_t = W^{UV} c^{KV}_t
$$

**Why it matters.** Only the short vector is stored, so the cache no longer grows with the number of heads.

From [DeepSeek-V2, Eq. 9 to 11; DeepSeek-V3, Eq. 1, 2 and 5](https://arxiv.org/abs/2405.04434). [See each step](deepseek-mla-multi-token-prediction-and-the-count.md#compress-then-cache-the-compressed-version).

### What one token leaves in memory

$$
\text{MLA cache per token} = (d_c + d^R_h) \times l \times b
$$

**Why it matters.** This number times the length of the chat is the memory a conversation holds on the GPU.

From [DeepSeek-V2, §2.1.3 and Table 1 (in numbers); the bytes are ours](https://arxiv.org/abs/2405.04434). [See each step](deepseek-mla-multi-token-prediction-and-the-count.md#compress-then-cache-the-compressed-version).

### Move the matrix to the query

$$
q^{\top} \big(W^{UK} c\big) \;=\; \big(W^{UK\top} q\big)^{\top} c
$$

**Why it matters.** Without it every key of every earlier token would be computed again at each step.

Our own step, from [Our algebra for DeepSeek-V2, §2.1.2 ("can be absorbed")](https://arxiv.org/abs/2405.04434). [See each step](deepseek-mla-multi-token-prediction-and-the-count.md#absorption-never-rebuild-the-keys-at-all).

### The loss with the extra prediction

$$
\mathcal{L}^{k}_{\mathrm{MTP}} = -\frac{1}{T} \sum_{i=2+k}^{T+1} \log P^{k}_i[t_i], \qquad
\mathcal{L} = \mathcal{L}_{\mathrm{main}} + \frac{\lambda}{D} \sum_{k=1}^{D} \mathcal{L}^{k}_{\mathrm{MTP}}
$$

**Why it matters.** The weight decides how hard the second guess pulls on the model: 0.3 early in training, 0.1 late.

From [DeepSeek-V3, Eq. 24 and 25](https://arxiv.org/abs/2412.19437). [See each step](deepseek-multi-token-prediction-and-the-count.md#multi-token-prediction-learning-to-see-two-tokens-ahead).

### The 671 billion, added up

$$
\text{total} = \underbrace{2\,V d}_{\text{embedding, head}} + \underbrace{61\,(A + 2d)}_{\text{attention, norms}} + \underbrace{3\,F}_{\text{dense FFN}} + \underbrace{58\,(257\,E + G)}_{\text{experts, router}} + \underbrace{d}_{\text{last norm}}
$$

**Why it matters.** It checks the 671B of the paper to the last parameter, and shows that nearly all of it is experts.

Our own step, from [Counted from config.json of DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json). [See each step](deepseek-multi-token-prediction-and-the-count.md#the-671b-and-37b-counted-from-configjson).

### What one token uses

$$
\text{active} = \text{total} - L_{\mathrm{MoE}} \times (N_r - K_r) \times P_{\mathrm{expert}}
$$

**Why it matters.** The stored size sets the memory you need, and the active size sets the work for each token.

Our own step, from [Counted from config.json of DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json). [See each step](deepseek-multi-token-prediction-and-the-count.md#the-671b-and-37b-counted-from-configjson).


## Training V3

### The price of the run

$$
\text{cost} = H \times p
$$

**Why it matters.** It shows that the famous $5.576M is a measurement times an assumed price.

Our own count, from [Our letters; V3, Table 1](https://arxiv.org/abs/2412.19437). [See each step](deepseek-3-training-v3.md#from-gpu-hours-to-dollars).

### The compute of training

$$
C \approx 6 \, N \, D
$$

**Why it matters.** It checks the claimed GPU hours without trusting the report.

From [Kaplan et al. 2020, Section 2.1 (C = 6NBS)](https://arxiv.org/abs/2001.08361). [See each step](deepseek-3-training-v3.md#does-the-compute-add-up).

### The slowed speeds of YaRN

$$
\gamma_k = \min\left(1, \max\left(0, \frac{r_k - \alpha}{\beta - \alpha}\right)\right), \qquad \theta'_k = (1 - \gamma_k) \frac{\theta_k}{s} + \gamma_k \, \theta_k
$$

**Why it matters.** Without it, the slow pairs reach angles that the model never saw.

From [YaRN, Eq. 11 and 13; constants from V3, Section 4.3](https://arxiv.org/abs/2309.00071). [See each step](deepseek-3-training-v3.md#which-rotations-yarn-slows-down).

### The bubble of a one-way pipeline

$$
\text{bubble}_{\text{1F1B}} = (PP - 1)(F + B)
$$

**Why it matters.** Every GPU of the pipeline waits this long in every step.

From [V3, Table 2; ZeroBubble, Table 2](https://arxiv.org/abs/2412.19437). [See each step](deepseek-dualpipe-and-the-training-cluster.md#the-bubble-problem).

### Computing and sending at the same time

$$
T_{\text{in turn}} = C + N, \qquad T_{\text{overlapped}} = \max(C, N)
$$

**Why it matters.** At a ratio of 1 to 1, it is the difference between half speed and full speed.

Our own step, from [Our simple model of V3, Section 3.2.1](https://arxiv.org/abs/2412.19437). [See each step](deepseek-dualpipe-and-the-training-cluster.md#the-network-problem).

### The three bubbles of Table 2

$$
\text{1F1B: } (PP-1)(F+B) \qquad \text{ZB1P: } (PP-1)(F+B-2W) \qquad \text{DualPipe: } \left(\frac{PP}{2}-1\right)(F\&B+B-3W)
$$

**Why it matters.** It shows what a split backward and two directions save, in the same units.

From [V3, Table 2; ZB1P from ZeroBubble, Table 2](https://arxiv.org/abs/2412.19437). [See each step](deepseek-dualpipe-and-the-training-cluster.md#feeding-the-pipeline-from-both-ends).

### The value of an FP8 byte

$$
x = (-1)^{S} \times 2^{E - 7} \times \left(1 + \frac{M}{8}\right)
$$

**Why it matters.** It fixes the few values that a byte can stand for, and so how far each number must move.

From [FP8 Formats for Deep Learning, Table 1](https://arxiv.org/abs/2209.05433). [See each step](deepseek-fp8-training.md#what-eight-bits-can-hold).

### Scale, round, scale back

$$
s = \frac{448}{\max_{i \in G} |x_i|}, \qquad q_i = \mathrm{fp8}(s \, x_i), \qquad \hat{x}_i = \frac{q_i}{s}
$$

**Why it matters.** Without a scale, activations fall outside the narrow window of FP8.

From [V3, Section 3.3.2, in words; the letters are ours](https://arxiv.org/abs/2412.19437). [See each step](deepseek-fp8-training.md#why-one-scale-for-a-whole-tensor-breaks).

### A sum of pieces with their own scales

$$
\hat{y} = \sum_{g} \frac{\sum_{k \in g} q^{a}_{k} \, q^{b}_{k}}{s^{a}_{g} \, s^{b}_{g}}
$$

**Why it matters.** Adding the pieces before scaling back gives a wrong answer.

Our own step, from [Our equation for the words of V3, Section 3.3.2](https://arxiv.org/abs/2412.19437). [See each step](deepseek-fp8-sums-and-mixed-precision.md#why-128-fits-both-ideas).


## Learning to reason

### The policy gradient with a baseline

$$
\nabla_\theta J(\theta) = \mathbb{E}_{o \sim \pi_\theta}\Big[\big(r(o) - b\big)\,\nabla_\theta \log \pi_\theta(o \mid q)\Big]
$$

**Why it matters.** It turns a score that has no slope of its own into a direction for every weight.

A textbook result, [Williams (1992), REINFORCE; PPO, Eq. 1](https://doi.org/10.1007/BF00992696). [See each step](deepseek-4-r1-and-reasoning-by-rl.md#the-policy-gradient-one-rule-that-turns-a-score-into-learning).

### The advantage of one answer in its group

$$
\hat{A}_i = \frac{r_i - \operatorname{mean}(r_1, \ldots, r_G)}{\operatorname{std}(r_1, \ldots, r_G)}
$$

**Why it matters.** Without the group mean, every answer with a positive reward is pushed up, good or bad.

From [DeepSeekMath, §4.1.2; R1 (Nature version), Eq. 3](https://arxiv.org/abs/2402.03300). [See each step](deepseek-4-r1-and-reasoning-by-rl.md#the-advantage-by-hand).

### The GRPO objective

$$
\mathcal{J}(\theta) = \frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big\{\min\big[\rho_{i,t}\hat{A}_{i,t},\ \operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\,\hat{A}_{i,t}\big]-\beta\,\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big]\Big\}
$$

**Why it matters.** It is the whole loss: which way to push, how far, and how close to stay to a reference.

From [DeepSeekMath, Eq. 3](https://arxiv.org/abs/2402.03300). [See each step](deepseek-the-grpo-objective-r1-zero-and-r1.md#the-full-objective-a-clip-and-a-leash).

### The clipped term of PPO

$$
\min\big[\rho\,\hat{A},\ \operatorname{clip}(\rho,\,1-\varepsilon,\,1+\varepsilon)\,\hat{A}\big]
$$

**Why it matters.** Without it, one old group of answers could pull the model arbitrarily far.

From [PPO, Eq. 7](https://arxiv.org/abs/1707.06347). [See each step](deepseek-the-grpo-objective-r1-zero-and-r1.md#the-clip).

### The KL estimate from one sampled token

$$
\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big] \approx \frac{\pi_{ref}(o_{i,t})}{\pi_\theta(o_{i,t})} - \log\frac{\pi_{ref}(o_{i,t})}{\pi_\theta(o_{i,t})} - 1
$$

**Why it matters.** It prices the distance to the reference without a sum over the whole vocabulary.

From [DeepSeekMath, Eq. 4, after Schulman (2020)](https://arxiv.org/abs/2402.03300). [See each step](deepseek-the-grpo-objective-r1-zero-and-r1.md#the-kl-leash).


## Sparse attention

### The number of (query, key) pairs in a prompt

$$
P(L) = 1 + 2 + \dots + L = \frac{L\,(L+1)}{2}
$$

**Why it matters.** Twice the prompt means about four times the attention work, so long prompts become the main cost.

A textbook result, [Arithmetic series; the pairs are counted from causal attention (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762). [See each step](deepseek-5-sparse-attention-and-v3-2.md#prefill-the-pairs-grow-with-the-square).

### The score of the lightning indexer

$$
I_{t,s} = \sum_{j=1}^{H^I} w^I_{t,j} \cdot \mathrm{ReLU}\big(q^I_{t,j} \cdot k^I_s\big)
$$

**Why it matters.** It ranks every earlier token for a 17th of the price of reading it, so the large attention can skip most of them.

From [DeepSeek-V3.2, Eq. 1](https://arxiv.org/abs/2512.02556). [See each step](deepseek-5-sparse-attention-and-v3-2.md#part-1-the-lightning-indexer).

### Attention over the top-k tokens only

$$
u_t = \mathrm{Attn}\big(h_t,\ \{\, c_s \mid I_{t,s} \in \text{Top-}k(I_{t,:}) \,\}\big)
$$

**Why it matters.** The expensive attention reads at most 2,048 tokens, however long the conversation is.

From [DeepSeek-V3.2, Eq. 2](https://arxiv.org/abs/2512.02556). [See each step](deepseek-what-sparse-attention-saves.md#part-2-top-k-selection-shared-by-all-heads).

### The cost of one new token, full and sparse

$$
C_{\text{full}}(t) = c_{\text{main}} \times t
\qquad
C_{\text{DSA}}(t) = c_{\text{idx}} \times t \;+\; c_{\text{main}} \times \min(t, k)
$$

**Why it matters.** The indexer still pays for every token, so DSA makes the growth cheaper but does not remove it.

Our own step, from [Our count; the paper gives only O(L²) and O(Lk), in §2.3](https://arxiv.org/abs/2512.02556). [See each step](deepseek-what-sparse-attention-saves.md#one-new-token).

### Cache bytes read for one new token

$$
B_{\text{full}}(t) = 656 \times t
\qquad
B_{\text{DSA}}(t) = 132 \times t + 656 \times \min(t, k)
$$

**Why it matters.** Decode waits for memory, so fewer bytes read is the saving that a user of a long chat gets.

Our own step, from [Our count; the indexer row from the V3.2-Exp code, the 656-byte row from the FlashMLA README](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py). [See each step](deepseek-sparse-attention-measured-and-trained.md#dsa-saves-compute-and-reads-not-storage).

### The KL loss that trains the indexer

$$
\mathcal{L}^I = \sum_t D_{\mathrm{KL}}\big(p_{t,:} \,\big\|\, \mathrm{Softmax}(I_{t,:})\big)
\qquad
D_{\mathrm{KL}}(p \,\|\, q) = \sum_s p_s \ln \frac{p_s}{q_s}
$$

**Why it matters.** The top-k cut passes no gradient, so without this loss the indexer would never learn what to pick.

From [DeepSeek-V3.2, Eq. 3; the measure is from Kullback and Leibler (1951)](https://arxiv.org/abs/2512.02556). [See each step](deepseek-sparse-attention-measured-and-trained.md#stage-1-dense-warm-up).

### How many keys one query of NSA reads

$$
N_t = \frac{t}{d} + n\,l' + w
$$

**Why it matters.** Decode is limited by reading, so this count is the expected speed-up of the paper, 11.6 times at 64K.

From [NSA, Eq. 6 with §5.2; the results are in Table 4](https://arxiv.org/abs/2502.11089). [See each step](deepseek-nsa-the-parent-of-sparse-attention.md#how-many-keys-one-query-reads).

### The bound on the work of the small top-k calls

$$
\begin{gathered}
\mathbb{E}[W] \le \left(1 + \frac{k}{B_2}\right) L \, H_m \\
m = \left\lceil \frac{N}{B} \right\rceil, \quad L = k + B + B_2 \\
H_m = \sum_{i=1}^{m} \frac{1}{i}
\end{gathered}
$$

**Why it matters.** It promises that no fixed list of scores is slow on average, however long the context is.

From [DeepSelect deep dive, the boxed bound](https://github.com/deepseek-ai/DeepSelect/blob/main/docs/DeepSelect-deep-dive.md). [See each step](deepseek-late-2026-kernels-chips-and-sandboxes.md#the-bound-read-slowly).

### Many heads fold into one query

$$
\sum_{h=1}^{H} w_{t,h} \left(q_{t,h}^{\top} k_s\right) = \left(\sum_{h=1}^{H} w_{t,h} \, q_{t,h}\right)^{\!\top} k_s = \bar{q}_t^{\top} k_s
$$

**Why it matters.** It replaces 64 dot products for each key by one, with no error of its own.

From [Linear Indexer, section 1](https://arxiv.org/abs/2612.38694). [See each step](deepseek-late-2026-kernels-chips-and-sandboxes.md#the-fold).


## A million tokens: V4

### Bytes per token with a key and a value for each KV head

$$
\text{bytes per token} = 2 \times L \times H_{kv} \times d_h \times b
$$

**Why it matters.** Without this count nobody sees that the memory of context, not arithmetic, limits long prompts.

From [DeepSeek-V2, Table 1, GQA row (elements); we multiply by the bytes](https://arxiv.org/abs/2405.04434). [See each step](deepseek-6-v4-and-v4-1.md#what-one-token-of-context-costs).

### Bytes per token when one entry stands for m tokens

$$
\text{bytes per token} = \sum_{\text{layers}} \frac{e_{\text{main}} + e_{\text{indexer}}}{m}
$$

**Why it matters.** It shows that the CSA layers hold almost the whole cache, so the next model cuts there.

Our own step, from [our count; the total matches DeepSeek-V4.1-Flash, Figure 1](https://arxiv.org/abs/2609.19969). [See each step](deepseek-6-v4-and-v4-1.md#counting-the-bytes-of-v4).

### The update of the residual streams

$$
X_{l+1} = B_l X_l + C_l \, F_l(A_l X_l)
$$

**Why it matters.** One stream forces every layer to read and write the same place; several streams give it a choice.

From [DeepSeek-V4, Eq. 1; first in Hyper-Connections (Zhu et al., 2024), Eq. 2](https://arxiv.org/abs/2606.19348). [See each step](deepseek-mhc-and-four-bit-weights.md#hyper-connections-four-streams-instead-of-one).

### The constraint on the mixing matrix

$$
B \mathbf{1} = \mathbf{1}, \qquad \mathbf{1}^\top B = \mathbf{1}^\top, \qquad B_{ij} \ge 0
$$

**Why it matters.** Without this constraint the bypass can amplify a signal hundreds of times over the depth.

From [DeepSeek-V4, Eq. 2; mHC, Eq. 6](https://arxiv.org/abs/2606.19348). [See each step](deepseek-mhc-and-four-bit-weights.md#the-constraint-doubly-stochastic-mixing).

### The Sinkhorn-Knopp loop

$$
M^{(0)} = \exp(\tilde B), \qquad M^{(t)} = T_r\big(T_c(M^{(t-1)})\big), \qquad B = M^{(20)}
$$

**Why it matters.** A network can output any numbers; this loop turns them into a matrix that cannot explode.

From [DeepSeek-V4, Eq. 8; mHC, Eq. 9; the algorithm is Sinkhorn and Knopp (1967)](https://arxiv.org/abs/2606.19348). [See each step](deepseek-mhc-and-four-bit-weights.md#getting-a-doubly-stochastic-matrix-sinkhorn-knopp).

### The average number of accepted draft tokens

$$
E[N] = \sum_{j=1}^{k} P(N \ge j) = a_1 + a_2 + \cdots + a_k
$$

**Why it matters.** The scheduler needs this average to decide if a guess is worth its place in the batch.

Our own step, from [our derivation; the sum is in DSpark, §3.2.2, page 8](https://arxiv.org/abs/2607.05147). [See each step](deepseek-mhc-and-four-bit-weights.md#dspark-and-the-official-v4-releases).


## Running and serving

### The memory of the weights

$$
M_{\text{weights}} = N \times \frac{b}{8}
$$

**Why it matters.** It is the first question for any machine: does the file fit at all.

Our own count, from Counting bits and bytes. [See each step](deepseek-7-running-deepseek.md#parameters-times-bits).

### One token in V2 and V3 (MLA)

$$
B_{\text{token}} = (d_c + d_R) \times L \times s
$$

**Why it matters.** The number of heads is gone from the formula, so a 671B model keeps smaller notes than an 8B one.

From [DeepSeek-V2, section 2.1.3 and Table 1](https://arxiv.org/abs/2405.04434). [See each step](deepseek-7-running-deepseek.md#one-token-in-v3).

### One token in V4.1-Flash

$$
B_{\text{token}} = \left(\frac{3}{2} + 1\right) \times (288 + 68) = 890
$$

**Why it matters.** A one-million-token conversation takes 0.93 GB, less than V3 needs for 16K tokens.

Our own step, from [Our own sum; the V4.1 abstract gives the 890 bytes](https://arxiv.org/abs/2609.19969). [See each step](deepseek-7-running-deepseek.md#one-token-in-v32-v4-and-v41).

### Does the model fit

$$
N \times \frac{b}{8} + B_{\text{token}} \times T \le 0.9 \times M_{\text{machine}}
$$

**Why it matters.** A file that fits alone can still fail when the cache and the engine need room.

Our own step, from Our own rule; the 10% is a choice. [See each step](deepseek-7-running-deepseek.md#the-third-part-room-to-work-and-the-whole-bill).

### The ceiling on writing speed

$$
\text{tokens per second} \le \frac{W}{R_{\text{token}}}
$$

**Why it matters.** It shows why the 671B model has a higher ceiling than a dense 70B one on the same machine.

A textbook result, [The memory limit of the roofline model (Williams et al., 2008)](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf). [See each step](deepseek-speed-and-home-tools.md#the-speed-ceiling-bytes-read-for-each-token).

### The shortest time for one token

$$
\text{TPOT} = 2 \times L \times t_{\text{trip}}
$$

**Why it matters.** With 50 GB/s wires no user can get more than 67 tokens per second, on any GPU.

From [Insights into DeepSeek-V3 (ISCA 2025), section 2.3.2](https://arxiv.org/abs/2505.09343). [See each step](deepseek-serving-at-scale.md#how-fast-can-expert-parallelism-be).

### DeepSeek's 545%

$$
m = \frac{R - C}{C}
$$

**Why it matters.** It is profit over cost at full R1 prices, so it is not the profit of the company.

Our own step, from [Our reading of the "cost profit margin" in the Day 6 overview](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md). [See each step](deepseek-serving-at-scale.md#the-famous-sum).

### Bytes of cache for each token of context

$$
\text{bytes for each token} = \sum_{\ell \in \text{owners}} \frac{b_{\text{main}} + b_{\text{index}}}{r_\ell}
$$

**Why it matters.** This number decides how many tokens of context fit in the memory of one GPU.

Our own step, from [our sum of the sizing rules in deepinfer/worker/cache_engine.py; total as in the V4.1 paper](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py). [See each step](deepseek-9-deepinfer.md#the-size-of-one-token-as-an-equation).

### How uneven the expert work is

$$
\text{moe\_lb} = \frac{\max_g L_g}{\frac{1}{G} \sum_{g=1}^{G} L_g}
$$

**Why it matters.** Every GPU waits for the slowest one, so an uneven load costs time in every expert layer.

From [DeepInfer, inference deployment Q&A ("slowest rank / mean")](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md). [See each step](deepseek-9-deepinfer.md#the-balancer-and-its-one-number).

### Expected tokens for each second, as a function of the checks

$$
\Theta(B) = \tau(B) \cdot \mathrm{SPS}(B), \qquad \tau(B) = R + \sum_{\text{chosen } (r, j)} a_{r,j}
$$

**Why it matters.** To check every guess looks free, but on a busy server it takes places from other users.

From [DSpark, §3.2.2 and Algorithm 1, page 8](https://arxiv.org/abs/2607.05147). [See each step](deepseek-deepinfer-deeper-and-compared.md#two-equations).


## Code, proofs and pictures

### Pass@K: at least one of K samples is right

$$
\text{Pass@}K = 1 - (1 - p)^K
$$

**Why it matters.** It shows what a model can find, even when its usual answer is wrong.

Our own step, from [Derived here; DeepSeekMath, Figure 7, measures it by counting](https://arxiv.org/abs/2402.03300). [See each step](deepseek-8-the-specialised-models.md#rl-enhances-majk-but-not-passk).

### Maj@K with two possible answers

$$
\text{Maj@}K = \sum_{j > K/2} \binom{K}{j}\, p^{j} (1-p)^{K-j}
$$

**Why it matters.** A vote makes the favourite answer stronger, so it helps only a model that is usually right.

A textbook result, [Binomial distribution, Condorcet (1785); DeepSeekMath, Figure 7, measures it by counting](https://arxiv.org/abs/2402.03300). [See each step](deepseek-8-the-specialised-models.md#rl-enhances-majk-but-not-passk).

### The reward of the proof writer

$$
R = R_{\text{format}} \times \left(0.76\, s + 0.24\, (1 - |s' - s|)\, m\right)
$$

**Why it matters.** It pays for an honest note about gaps, so the model learns to look for them.

From [DeepSeekMath-V2, Eq. 5 and 6 joined](https://arxiv.org/abs/2511.22570). [See each step](deepseek-proofs-and-provers.md#the-problem-a-right-answer-is-not-a-right-proof).

### The vision tokens of one image in VL2

$$
N = \underbrace{14 \times 15}_{\text{thumbnail}} + \underbrace{1}_{\text{separator}} + (r \times 14) \times (c \times 14 + 1)
$$

**Why it matters.** These places come out of the same context window as the text.

From [DeepSeek-VL2, §2, page 5](https://arxiv.org/abs/2412.10302). [See each step](deepseek-vision-and-ocr-models.md#vl2-tiles-of-any-shape).

### The vision tokens of one page in DeepSeek-OCR

$$
N_{\text{vision}} = \frac{(\text{side} / 16)^2}{16}
$$

**Why it matters.** It fixes the price of a page before a word of it is read.

From [DeepSeek-OCR, §3.2.1 and Table 1](https://arxiv.org/abs/2510.18234). [See each step](deepseek-vision-and-ocr-models.md#deepencoder-cheap-first-careful-second).

> [!TAKEAWAYS]
> - Most of these equations are not new. DeepSeek often takes a known idea and changes one part of it.
> - Each link goes to the page with the derivation, the worked example and the original paper.
> - The tests are open. You can run them yourself with one command.
