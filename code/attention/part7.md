---
title: "Every Equation of Attention, 1: One Look Back, Position and Storage"
description: "The main equations of the first three stages in reading order: what each one is for, and the page that works it out by hand."
date: 2027-01-01
tags: [attention, maths, reference]
series: "Attention, From the Ground Up"
series_part: 99
motif: grid
accent: "#f2c14e"
---

The section has 124 main equations, and they stand on two pages in the order of the parts. This page goes from the first dot product to the smaller caches. If a symbol is new, follow the link in the name: that page explains every symbol and works the equation out with small numbers.

## The idea

**[Query, key and value](attention-1-self-attention.md#one-word-asks-the-others-answer).** Turns the vector of one word into a question, a label and a content.

$$
q = x\,W_q \qquad k = x\,W_k \qquad v = x\,W_v
$$

**[Dot product](attention-1-self-attention.md#score-multiply-and-add).** Scores how well a question matches a label.

$$
q \cdot k = q_1 k_1 + q_2 k_2 + \dots + q_d k_d
$$

**[Scaled score](attention-1-self-attention.md#shrink-divide-by-d).** Keeps the typical size of a score the same for short and long vectors.

$$
s_j = \frac{q \cdot k_j}{\sqrt{d}}
$$

**[Softmax](attention-1-self-attention.md#share-softmax).** Turns any scores into shares that are positive and add up to 1.

$$
a_j = \frac{e^{s_j}}{e^{s_1} + e^{s_2} + \dots + e^{s_n}}
$$

**[The answer of one word](attention-1-self-attention.md#mix-add-up-the-values).** Adds up the contents of all words, each by its share.

$$
z = \sum_{j=1}^{n} a_j\, v_j
$$

**[Softmax with a mask](attention-all-words-at-once.md#hiding-a-word-with-minus-infinity).** Gives a hidden word a share of exactly zero, and the others still add up to 1.

$$
a_j = \frac{e^{s_j + m_j}}{\sum_{k=1}^{n} e^{s_k + m_k}}, \qquad m_j \in \{0, -\infty\}
$$

**[Scaled dot-product attention](attention-all-words-at-once.md#the-equation-for-the-whole-text).** One step of attention for all words of a text together, with a mask.

$$
\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d}} + M\right) V
$$

**[Next-word loss](attention-all-words-at-once.md#one-pass-many-lessons).** Trains a model on every place of a text in one pass.

$$
\mathcal{L} = -\frac{1}{n-1} \sum_{t=1}^{n-1} \log p(w_{t+1} \mid w_1, \dots, w_t)
$$

**[Shuffled words, shuffled answers](attention-all-words-at-once.md#what-attention-cannot-see-the-order).** Shows that attention without a mask and without positions cannot see the order of the words.

$$
\text{Attention}(PX) = P \;\text{Attention}(X)
$$

**[One head](attention-many-heads.md#many-heads-instead-of-one).** The same attention step with the head's own three matrices.

$$
\text{head}_i = \text{Attention}(X W_q^{(i)},\; X W_k^{(i)},\; X W_v^{(i)})
$$

**[Multi-head attention](attention-many-heads.md#many-heads-instead-of-one).** Puts the answers of all heads side by side and mixes them with one matrix.

$$
\text{MultiHead}(X) = \text{Concat}(\text{head}_1, ..., \text{head}_h) W_o
$$

**[Multi-head attention as a sum](attention-many-heads.md#what-the-output-matrix-does).** Shows that every head adds its own separate piece to the word.

$$
\text{MultiHead}(X) = \sum_{i=1}^{h} \text{head}_i \, W_o^{(i)}
$$

**[Weights of an attention layer](attention-many-heads.md#many-narrow-heads-cost-the-same-as-one-wide-head).** Counts the learned numbers. The number of heads drops out when the heads split the width between them.

$$
\underbrace{3 \times h \times d_{\text{model}}\, d_{\text{head}}}_{W_q,\, W_k,\, W_v} + \underbrace{h\, d_{\text{head}} \times d_{\text{model}}}_{W_o} = 4\, d_{\text{model}}^2
$$

**[Why the square root of d](attention-many-heads.md#where-d-comes-from).** Brings the spread of a score back to 1, whatever the length of the vectors.

$$
\operatorname{Var}\!\left(\frac{q \cdot k}{\sqrt{d}}\right) = \frac{d}{d} = 1
$$

**[Attention with QK normalisation](attention-many-heads.md#a-newer-fix-bring-queries-and-keys-to-one-length).** Keeps the scores in range even when the weights grow during training.

$$
\operatorname{softmax}\!\left(\frac{\operatorname{Norm}(Q)\,\operatorname{Norm}(K)^\top}{\sqrt{d}} + M\right) V
$$

**[Induction score](attention-what-real-heads-learn.md#finding-them-in-our-model).** Finds the heads that attend to what came after the last copy of a token.

$$
\text{score} = \frac{1}{T} \sum_{i=T+1}^{2T} a_{i,\; i-T+1}
$$

**[Two maps, one answer](attention-what-real-heads-learn.md#is-attention-an-explanation).** Shows why a pattern of attention does not have to be the only explanation of an output.

$$
\begin{gathered}
\sum_{j} a_j v_j = \sum_{j} a'_j v_j \\
\text{whenever} \quad \sum_{j} (a_j - a'_j)\, v_j = 0
\end{gathered}
$$

**[Differential attention](attention-what-real-heads-learn.md#cancelling-the-noise-differential-attention).** Subtracts a second attention map, so that shares on useless words cancel.

$$
\begin{aligned}
A_i &= \operatorname{softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d}}\right), \quad i = 1, 2 \\
\text{DiffAttn}(X) &= (A_1 - \lambda A_2)\, V
\end{aligned}
$$

**[Multiplications for the scores](attention-the-cost-and-flashattention.md#the-cost-that-every-other-page-tries-to-cut).** Shows that the work grows with the square of the text.

$$
\begin{aligned}
\text{multiplications} &= n^2 \times h \times d_{\text{head}} \\
&= n^2 \times d_{\text{model}}
\end{aligned}
$$

**[Work of a whole attention layer](attention-the-cost-and-flashattention.md#the-cost-that-every-other-page-tries-to-cut).** Adds the scores, the mixing and the four matrices.

$$
\text{attention layer} \approx 2\, n^2\, d_{\text{model}} + 4\, n\, d_{\text{model}}^2
$$

**[KV cache per token](attention-the-cost-and-flashattention.md#the-cost-that-every-other-page-tries-to-cut).** Counts the bytes that every word leaves behind while a model writes.

$$
\text{bytes per token} = 2 \times L \times h \times d_{\text{head}} \times b
$$

**[Softmax in blocks](attention-the-cost-and-flashattention.md#softmax-in-blocks-by-hand).** Joins two parts of a row, so that attention never needs the whole table.

$$
\begin{aligned}
m &= \max(m_1, m_2) \\
\ell &= e^{m_1 - m}\,\ell_1 + e^{m_2 - m}\,\ell_2 \\
o &= e^{m_1 - m}\,o_1 + e^{m_2 - m}\,o_2 \\
z &= o / \ell
\end{aligned}
$$

**[Memory traffic of FlashAttention](attention-the-cost-and-flashattention.md#why-this-needs-fewer-trips-to-memory).** Compares how many numbers travel between slow and fast memory.

$$
\begin{aligned}
\text{whole table:} &\quad \Theta(Nd + N^2) \\
\text{in blocks:} &\quad \frac{Nd}{M} \times Nd = \Theta\!\left(\frac{N^2 d^2}{M}\right)
\end{aligned}
$$

**[Additive attention of 2014](attention-where-it-came-from.md#where-the-idea-came-from).** Scores a match with a small network, then shares and mixes as today.

$$
\begin{aligned}
e_{ij} &= v_a^\top \tanh(W_a s_{i-1} + U_a h_j) \\[4pt]
\alpha_{ij} &= \frac{\exp(e_{ij})}{\sum_{k=1}^{T_x} \exp(e_{ik})} \\[4pt]
c_i &= \sum_{j=1}^{T_x} \alpha_{ij}\, h_j
\end{aligned}
$$

**[Three ways to score a match](attention-where-it-came-from.md#2015-simpler-scores-and-a-window).** Compares the dot product, one learned matrix, and a small network.

$$
\operatorname{score}(h_t, \bar{h}_s) =
\begin{cases}
h_t^\top \bar{h}_s & \text{dot} \\
h_t^\top W_a \bar{h}_s & \text{general} \\
v_a^\top \tanh(W_a [h_t; \bar{h}_s]) & \text{concat}
\end{cases}
$$

**[Local attention of 2015](attention-where-it-came-from.md#global-and-local-attention).** Predicts where to look, and gives words near that place more weight.

$$
\begin{aligned}
p_t &= S \cdot \operatorname{sigmoid}\!\left(v_p^\top \tanh(W_p h_t)\right) \\
\alpha_t(s) &= \operatorname{align}(h_t, \bar{h}_s)\; \exp\!\left(-\frac{(s - p_t)^2}{2\sigma^2}\right) \\
\sigma &= \frac{D}{2}
\end{aligned}
$$

**[Cross-attention](attention-where-it-came-from.md#cross-attention-one-text-asks-another).** Lets the words of one text collect information from another text.

$$
\begin{gathered}
Q = Y W_q, \quad K = X W_k, \quad V = X W_v \\
\underbrace{\operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right)}_{m \times n} \; \underbrace{V}_{n \times d_v}
\end{gathered}
$$

## Which word came first

**[Sine and cosine positions](attention-position-before-rope.md#waves-an-address-made-of-sines).** Gives every place in the text its own pattern of numbers, which is added to the word vector.

$$
\begin{gathered}
p_{t,\,2i} = \sin(\omega_i t) \qquad p_{t,\,2i+1} = \cos(\omega_i t) \\[4pt]
\omega_i = 10000^{-2i/d}
\end{gathered}
$$

**[A shift is a rotation](attention-position-before-rope.md#a-step-along-the-text-is-a-turn).** Shows that moving k places turns each pair of the position vector by a fixed angle, whatever the place.

$$
\begin{pmatrix} \sin \omega (t+k) \\ \cos \omega (t+k) \end{pmatrix}
=
\begin{pmatrix} \cos \omega k & \sin \omega k \\ -\sin \omega k & \cos \omega k \end{pmatrix}
\begin{pmatrix} \sin \omega t \\ \cos \omega t \end{pmatrix}
$$

**[Score with relative positions](attention-position-before-rope.md#distances-instead-of-places).** Lets a head prefer certain distances, with one learned vector for each distance.

$$
\begin{gathered}
s_{ij} = \frac{q_i \cdot \left(k_j + a_{\,\operatorname{clip}(j-i)}\right)}{\sqrt{d}} \\[4pt]
\operatorname{clip}(r) = \max(-K, \min(K, r))
\end{gathered}
$$

**[ALiBi](attention-position-before-rope.md#alibi-a-fixed-penalty-for-each-step).** Lowers a score by a fixed amount for each step back, so near words win when the match is equal.

$$
s_{ij} = \frac{q_i \cdot k_j}{\sqrt{d}} - m_h\,(i - j), \qquad m_h = 2^{-8h/H}
$$

**[The turn of one pair](attention-rope.md#turn-one-pair-of-numbers).** Writes the place of a word into a pair of numbers, by turning the pair.

$$
\begin{pmatrix} x_1' \\ x_2' \end{pmatrix} =
\underbrace{\begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix}}_{R_m}
\begin{pmatrix} x_1 \\ x_2 \end{pmatrix}
$$

**[The RoPE score](attention-rope.md#why-only-the-distance-remains).** Shows that the score of two turned vectors depends only on the distance between their places.

$$
(R_m q) \cdot (R_n k) = q^\top R_m^\top R_n\, k = q^\top R_{n-m}\, k
$$

**[The speeds of the pairs](attention-rope.md#many-pairs-many-speeds).** Gives every pair its own speed, so that some pairs read short distances and others read long ones.

$$
\theta_i = b^{-2(i-1)/d}, \qquad i = 1, \dots, d/2, \qquad \lambda_i = \frac{2\pi}{\theta_i}
$$

**[The fast form of RoPE](attention-rope.md#the-fast-form).** Turns all pairs with two multiplications for each number. Here c is cos mθ and s is sin mθ of each pair.

$$
R_m x =
\begin{pmatrix} x_1 \\ x_2 \\ x_3 \\ x_4 \end{pmatrix} \odot
\begin{pmatrix} c_1 \\ c_1 \\ c_2 \\ c_2 \end{pmatrix}
+
\begin{pmatrix} -x_2 \\ x_1 \\ -x_4 \\ x_3 \end{pmatrix} \odot
\begin{pmatrix} s_1 \\ s_1 \\ s_2 \\ s_2 \end{pmatrix}
$$

**[M-RoPE](attention-rope.md#pictures-and-video-three-places-at-once).** Turns three groups of pairs by time, row and column, so a score can depend on the distance in each direction.

$$
\begin{gathered}
R_{(t,h,w)} =
\begin{pmatrix}
R_t^{(1)} & & \\ & R_h^{(2)} & \\ & & R_w^{(3)}
\end{pmatrix} \\[6pt]
\text{score} = \sum_{g} q^{(g)} \cdot R^{(g)}_{\Delta_g}\, k^{(g)}
\end{gathered}
$$

**[Position interpolation](attention-longer-than-trained.md#position-interpolation-squeeze-the-places).** Squeezes a long text into the places that the model knows, by slowing every pair by the same factor.

$$
\begin{gathered}
m \;\to\; \frac{m}{s} \quad \text{or, the same thing,} \quad \theta_i' = \frac{\theta_i}{s} \\[4pt]
s = \frac{L'}{L}
\end{gathered}
$$

**[NTK-aware scaling](attention-longer-than-trained.md#ntk-aware-scaling-slow-the-slow-ones-more).** Slows the slowest pair by the full factor and leaves the fastest pair alone, with one change of the base.

$$
b' = b \cdot s^{\,d/(d-2)}
$$

**[YaRN, the speeds](attention-longer-than-trained.md#yarn-count-the-turns-then-decide).** Keeps the fast pairs, slows the slow pairs, and mixes in between, by the number of turns in the training.

$$
\begin{gathered}
\gamma_i = \operatorname{clip}\!\left(\frac{\text{turns}_i - \alpha}{\beta - \alpha},\, 0,\, 1\right) \\[4pt]
\theta_i' = (1 - \gamma_i)\,\frac{\theta_i}{s} + \gamma_i\,\theta_i
\end{gathered}
$$

**[YaRN, the temperature](attention-longer-than-trained.md#the-temperature-on-the-scores).** Makes the softmax a little sharper in longer texts, where more words compete.

$$
a_j = \operatorname{softmax}_j\!\left( t_s^{\,2}\;\frac{q \cdot k_j}{\sqrt{d_k}} \right), \qquad t_s = 0.1 \ln s + 1
$$

## Store less for each word

**[Bytes of the KV cache](attention-2-mqa-gqa-mla.md#how-big-is-it).** How much memory one token adds to the store of a chat.

$$
\text{bytes per token} = 2 \times L \times H \times d_h \times b
$$

**[Time of one step](attention-2-mqa-gqa-mla.md#why-reading-the-cache-is-the-real-cost).** The least time to write one token, when reading memory is the limit.

$$
\begin{aligned}
&t_{\text{step}} \;\geq \\[2pt]
&\frac{\text{bytes of weights} + \text{bytes of KV cache}}{\text{memory bandwidth}}
\end{aligned}
$$

**[Multi-query attention](attention-2-mqa-gqa-mla.md#multi-query-attention-mqa-one-keyvalue-head-for-everyone).** The bytes per token when all heads share one key and one value.

$$
\begin{aligned}
&\text{MQA bytes per token} \\
&\quad = 2 \times L \times 1 \times d_h \times b
\end{aligned}
$$

**[Grouped-query attention](attention-gqa.md#grouped-query-attention-gqa-a-dial-between-two-extremes).** The bytes per token when each group of query heads shares one pair.

$$
\begin{aligned}
&\text{GQA bytes per token} \\
&\quad = 2 \times L \times H_{kv} \times d_h \times b
\end{aligned}
$$

**[One head of grouped-query attention](attention-gqa.md#grouped-query-attention-gqa-a-dial-between-two-extremes).** The answer of a query head that borrows the key and the value of its group.

$$
\text{head}_h = \operatorname{softmax}\!\left(\frac{Q_h K_r^\top}{\sqrt{d_h}} + M\right) V_r
$$

**[From many heads to groups](attention-gqa.md#change-a-finished-model).** The first key and value matrix of a group, made from the heads of a finished model.

$$
\begin{aligned}
W_k^{\text{group}} &= \frac{1}{g} \sum_{i \in \text{group}} W_k^{(i)} \\
W_v^{\text{group}} &= \frac{1}{g} \sum_{i \in \text{group}} W_v^{(i)}
\end{aligned}
$$

**[The note of latent attention](attention-mla.md#the-mla-equations).** The two small things that MLA stores for one word.

$$
c = x\,W_{dkv} \qquad k^{R} = \operatorname{RoPE}(x\,W_{kr})
$$

**[Opening the note](attention-mla.md#the-mla-equations).** How each head gets its own key and value from the one stored note.

$$
k_h = c\,W_{uk}^{(h)} \qquad v_h = c\,W_{uv}^{(h)}
$$

**[Multi-head latent attention](attention-mla.md#the-mla-equations).** The bytes per token when a layer stores one note and one position key.

$$
\text{MLA bytes per token} = L \times (d_c + d_r) \times b
$$

**[Absorption](attention-mla.md#never-rebuild-the-keys).** Why the query can be changed once, so that no key is ever rebuilt.

$$
q_h \cdot k_h \;=\; q_h \cdot \big(c\,W_{uk}^{(h)}\big) \;=\; \big(q_h\,W_{uk}^{(h)\top}\big) \cdot c
$$

**[A turn in the middle](attention-mla-position-key.md#the-clash-with-absorption).** Why a turned key blocks the shortcut of latent attention.

$$
s_{m,j} = \underbrace{q_m\, R_m^\top R_j\, W^\top}_{\text{new for every } j}\; c_j^\top
$$

**[The score of latent attention](attention-mla-position-key.md#the-clash-with-absorption).** What it means and where it stands, added in one score.

$$
\text{score}_{h,j} = \frac{\big(q_h W_{uk}^{(h)\top}\big)\cdot c_j \;+\; q^R_h \cdot k^R_j}{\sqrt{d_n + d_r}}
$$

**[Four factors of a cache](attention-smaller-caches.md#four-factors).** The bytes of a whole chat as a product, so that savings on different factors multiply.

$$
\begin{aligned}
&\text{bytes of a chat} \\
&\quad = \underbrace{L_{\text{own}}}_{\text{layers}} \times \underbrace{2\, H_{kv}\, d_h}_{\text{numbers}} \\
&\qquad \times \underbrace{\frac{B}{8}}_{\text{bytes each}} \times \underbrace{T_{\text{keep}}}_{\text{tokens}}
\end{aligned}
$$

**[Rounding a group of numbers](attention-smaller-caches.md#fewer-bits-for-each-number).** Store each number as a small whole number, with one step and one lowest value for the group.

$$
\begin{aligned}
s &= \frac{\max x - \min x}{2^B - 1} \\
q &= \operatorname{round}\!\left(\frac{x - z}{s}\right) \\
x' &= q\,s + z
\end{aligned}
$$

**[Which token may go](attention-smaller-caches.md#forget-tokens-that-nobody-reads).** The attention that a stored token received, from all later tokens (H2O) or only from the last ones (SnapKV).

$$
s_j^{\text{H2O}} = \sum_{t \ge j} a_{t,j}, \qquad s_j^{\text{SnapKV}} = \sum_{t > T - w} a_{t,j}
$$

**Next:** [the second half of the list](attention-every-equation-2.md).

<!--PAGE
slug: attention-every-equation-2
title: "Every Equation of Attention, 2: Fewer Words, Fixed Memory and the Proofs"
description: "The main equations of sparse and linear attention, and the ones behind the proofs, each with a link to the page that works it out."
-->
This is the second half of the list that starts with [one look back](attention-every-equation.md). If a symbol is new, follow the link in the name: that page explains every symbol and works the equation out with small numbers.

## Look at fewer words

**[The cost of looking at everything](attention-3-sliding-window-sparse.md#the-problem-everyone-looks-at-everyone).** How many pairs of tokens one head compares when it reads a text of T tokens.

$$
1 + 2 + 3 + \dots + T = \frac{T\,(T+1)}{2}
$$

**[The cost of a window](attention-3-sliding-window-sparse.md#the-problem-everyone-looks-at-everyone).** How many pairs are left when each token looks at no more than the last W tokens, in a text of at least W tokens.

$$
\frac{W\,(W+1)}{2} + (T - W)\,W
$$

**[The mask of a sliding window](attention-3-sliding-window-sparse.md#sliding-window-attention-swa).** It hides the future and every token that is W or more steps back.

$$
M_{ij} = \begin{cases} 0 & \text{if } 0 \le i - j < W \\ -\infty & \text{otherwise} \end{cases}
$$

**[The mask with first tokens](attention-3-sliding-window-sparse.md#attention-sinks-strike-again-a-real-experiment).** A window that also keeps the first S tokens of the text visible.

$$
M_{ij} = \begin{cases} 0 & \text{if } 0 \le i - j < W \\ 0 & \text{if } j \le S \text{ and } j \le i \\ -\infty & \text{otherwise} \end{cases}
$$

**[How much of a sink a token is](attention-3-sliding-window-sparse.md#measure-it).** The average attention that token k gets from itself and from every later token.

$$
\alpha_k = \frac{1}{T - k + 1} \sum_{i=k}^{T} A_{i,k}
$$

**[Softmax with a place to rest](attention-3-sliding-window-sparse.md#give-the-model-its-own-place-to-rest).** One extra score takes the attention that a head does not need, and hands over nothing.

$$
o_i = \sum_{j \le i} \frac{e^{z_{ij}}}{e^{z_{i*}} + \sum_{r \le i} e^{z_{ir}}}\; v_j
$$

**[The reach of stacked windows](attention-what-a-window-reaches.md#but-then-the-model-forgets-everything-older-than-w).** How many tokens can have an effect on the last token after L layers.

$$
\text{reach} = L \times (W - 1) + 1
$$

**[The reach of a window with gaps](attention-what-a-window-reaches.md#leave-gaps-the-dilated-window).** Each layer adds W − 1 times the step between two looks.

$$
\text{reach} = 1 + (W - 1) \sum_{l=1}^{L} s_l
$$

**[The cost of windows in a picture](attention-what-a-window-reaches.md#move-the-borders-the-shifted-windows-of-swin).** With windows, the cost grows with the size of the picture and not with its square.

$$
\begin{aligned}
\Omega_{\text{all}} &= 4\,hw\,C^2 + 2\,(hw)^2\, C \\
\Omega_{\text{window}} &= 4\,hw\,C^2 + 2\,M^2\,hw\, C
\end{aligned}
$$

**[The place in the ring](attention-what-a-window-reaches.md#the-rolling-buffer-cache-memory-that-never-grows).** Where the cache of a window stores token i.

$$
\text{slot} = i \bmod W
$$

**[The cache of a window](attention-what-a-window-reaches.md#the-rolling-buffer-cache-memory-that-never-grows).** The memory stops growing when the text is longer than the window.

$$
\text{KV cache} = 2 L\, H_{kv}\, d_h\, b \times \min(n, W)
$$

**[The cache of local and global layers](attention-local-and-global-layers.md#the-memory-math).** Global layers keep every token, and local layers keep at most one window.

$$
\begin{aligned}
\text{KV cache} = {} & 2\, H_{kv}\, d_h\, b \\
& \times \big( L_{\text{global}}\, n \\
& \quad + L_{\text{local}} \min(n, W) \big)
\end{aligned}
$$

**[The comparisons of mixed layers](attention-local-and-global-layers.md#the-memory-math).** The work of a model in which some layers see everything and others see a window.

$$
L_{\text{global}}\, C_{\text{full}} + L_{\text{local}}\, C_{\text{window}}
$$

**[The cache of a layer with shared keys and values](attention-local-and-global-layers.md#gemma-4-make-the-global-layers-smaller-too).** One list serves as key and value, and only its turned part is stored again.

$$
\begin{aligned}
\text{shared:} &\quad H_{kv}\, d_h\, b \times (1 + p) \\
\text{normal:} &\quad H_{kv}\, d_h\, b \times 2
\end{aligned}
$$

**[The period of the slowest pair](attention-local-and-global-layers.md#why-the-two-kinds-of-layers-count-positions-differently).** After how many tokens the slowest turning pair of RoPE starts again.

$$
\text{period} = \frac{2\pi}{\theta_{d/2}} = 2\pi \cdot \text{base}^{(d-2)/d}
$$

**[The score of the lightning indexer](attention-sparse-attention-dsa.md#piece-1-the-lightning-indexer).** A cheap score that says how much token t may want to read token s.

$$
I_{t,s} = \sum_{j=1}^{H^I} w^I_{t,j} \cdot \operatorname{ReLU}\!\left(q^I_{t,j} \cdot k^I_s\right)
$$

**[Attention over the chosen tokens](attention-sparse-attention-dsa.md#piece-2-top-k-token-selection).** The normal softmax and mix, over the chosen set only.

$$
u_t = \sum_{s \in S_t} \frac{e^{z_s}}{\sum_{r \in S_t} e^{z_r}}\; v_s
$$

**[The cost of one new token with DSA](attention-sparse-attention-dsa.md#what-the-scout-costs-and-what-it-saves).** A cheap score for all n tokens, and a full read of at most k of them.

$$
\begin{aligned}
C_{\text{dense}} &= 73{,}728\, n \\
C_{\text{DSA}} &= 8{,}192\, n + 73{,}728\, \min(n, k)
\end{aligned}
$$

**[The target of the indexer](attention-sparse-attention-dsa.md#how-the-indexer-learns-two-training-stages).** Where the real model looks, summed over its heads and scaled to add up to 1.

$$
p_{t,s} = \frac{\sum_{h} A^{(h)}_{t,s}}{\sum_{s'} \sum_{h} A^{(h)}_{t,s'}}
$$

**[The loss of the indexer](attention-sparse-attention-dsa.md#how-the-indexer-learns-two-training-stages).** How far the shares of the scout are from the shares of the real attention.

$$
\mathcal{L}^I = \sum_t D_{\mathrm{KL}}\Big(p_{t,:} \,\Big\|\, \operatorname{softmax}(I_{t,:})\Big)
$$

**[The loss that trains a scout](attention-train-a-lightning-indexer.md#how-it-learns).** The scout is pushed to give large shares where the real attention gives large shares.

$$
\begin{aligned}
p_{t,s} &= \frac{1}{H} \sum_{h=1}^{H} A^{(h)}_{t,s} \\
q_{t,s} &= \frac{e^{I_{t,s}}}{\sum_{u \le t} e^{I_{t,u}}} \\
\mathcal{L}_t &= -\sum_{s \le t} p_{t,s} \ln q_{t,s}
\end{aligned}
$$

**[The loss of a flat guess](attention-train-a-lightning-indexer.md#a-real-problem-dead-indexers).** The loss when a scout gives every visible token the same score.

$$
-\sum_{s=1}^{t} p_s \ln \frac{1}{t} = \ln t
$$

**[The caught attention](attention-train-a-lightning-indexer.md#result-1-does-it-pick-the-tokens-the-model-really-attends-to).** The part of the real attention that lands on the chosen tokens.

$$
\text{caught}_t = \sum_{s \in S_t} p_{t,s}
$$

**[The best stride of a sparse pattern](attention-the-sparse-family.md#2019-a-fixed-rule).** Why a word needs to read only about 2 times the square root of n others to stay linked to all n.

$$
\begin{aligned}
\frac{d}{dl}\left( l + \frac{n}{l} \right) &= 1 - \frac{n}{l^2} = 0 \\
l = \sqrt{n} \;&\Rightarrow\; \text{reads} = 2\sqrt{n}
\end{aligned}
$$

**[A hash for similar vectors](attention-the-sparse-family.md#2020-put-similar-words-together).** It gives a vector the number of a bucket, and vectors with similar directions often get the same number.

$$
h(x) = \operatorname{arg\,max}\big( [\, xR \,;\, -xR \,] \big)
$$

**[The score of a block in MoBA](attention-the-sparse-family.md#2025-the-model-chooses-blocks).** The query is compared with the mean key of a block, and only the best blocks are read.

$$
\begin{aligned}
s_i &= q \cdot \operatorname{mean}\big(K[I_i]\big) \\
g_i &= \begin{cases} 1 & s_i \text{ in the best } k \\ 0 & \text{otherwise} \end{cases}
\end{aligned}
$$

## A memory that never grows

**[Moving the brackets](attention-4-linear-hybrid.md#linear-attention-remove-softmax-get-a-fixed-size-memory).** Without softmax, keys times values can be computed first, and the grid of all pairs is never built.

$$
(QK^\top)\,V = Q\,(K^\top V)
$$

**[Linear attention](attention-4-linear-hybrid.md#scores-that-are-always-positive).** The output of one token with positive scores phi(q) times phi(k) in place of softmax.

$$
o_t = \frac{\sum_{i \le t} \big(\phi(q_t) \cdot \phi(k_i)\big)\, v_i}{\sum_{i \le t} \phi(q_t) \cdot \phi(k_i)}
$$

**[The linear attention memory](attention-4-linear-hybrid.md#one-update-per-token).** Each token adds one outer product to a matrix of fixed size, and one key to the total for the division. Later equations store the transpose of this matrix, value times key, which holds the same numbers.

$$
\begin{aligned}
S_t &= S_{t-1} + \phi(k_t)\, v_t^\top \\
z_t &= z_{t-1} + \phi(k_t)
\end{aligned}
$$

**[The cost of the two forms](attention-4-linear-hybrid.md#one-update-per-token).** Softmax attention grows with the square of the length, linear attention with the length times the size of the memory.

$$
\begin{aligned}
\text{softmax attention:} &\quad O\big(N^2 \max(D, M)\big) \\
\text{linear attention:} &\quad O\big(N\,D\,M\big)
\end{aligned}
$$

**[Linformer](attention-4-linear-hybrid.md#linformer-keep-fewer-keys).** Two learned matrices mix the n keys and values into k rows, so each query compares with k rows and not n.

$$
\text{head} = \operatorname{softmax}\!\left(\frac{Q\,(E K)^\top}{\sqrt{d_k}}\right) (F V)
$$

**[Performer random features](attention-4-linear-hybrid.md#performer-softmax-from-random-directions).** Exp(q dot k) equals an average over random directions, so positive features phi(q) dot phi(k) estimate softmax scores.

$$
e^{\,q \cdot k} = \mathbb{E}_{\omega \sim \mathcal{N}(0, I)}\Big[\, e^{\,\omega \cdot q - \lVert q \rVert^2/2}\; e^{\,\omega \cdot k - \lVert k \rVert^2/2} \Big]
$$

**[Reading a mixed memory](attention-the-delta-rule.md#the-catch-a-fixed-size-memory-gets-confused).** Asking the memory with one key returns the wanted fact plus a part of every fact whose key overlaps.

$$
S\,k_i = \underbrace{v_i\,(k_i \cdot k_i)}_{\text{the fact you want}} + \underbrace{\sum_{j \ne i} v_j\,(k_j \cdot k_i)}_{\text{a bit of every other fact}}
$$

**[The capacity of a fixed memory](attention-the-delta-rule.md#the-catch-a-fixed-size-memory-gets-confused).** The typical error of a read grows with the square root of the number of facts divided by the key length.

$$
\text{relative error} \approx \sqrt{\frac{n - 1}{d}}
$$

**[The delta rule](attention-the-delta-rule.md#the-delta-rule-write-by-correcting).** Before writing, read what the memory says for the key, and write only a part of the gap to the new value.

$$
S_t = S_{t-1} + \beta_t \big(v_t - S_{t-1} k_t\big)\, k_t^\top
$$

**[A forget gate](attention-the-delta-rule.md#forget-gates-clearing-out-old-memories).** The whole memory is multiplied by a number between 0 and 1 before each write, so old facts fade.

$$
S_t = \alpha_t\, S_{t-1} + v_t k_t^\top, \qquad o_t = S_t\, q_t
$$

**[The delta rule as a gradient step](attention-the-delta-rule.md#every-rule-as-learning-while-reading).** One step of gradient descent on the squared error of the memory for the new key gives the delta rule.

$$
S_t = S_{t-1} - \beta_t\, (S_{t-1} k_t - v_t)\,k_t^\top
$$

**[The gated delta rule](attention-gated-deltanet-and-kda.md#gated-deltanet-correct-and-forget).** Fade the memory by alpha, then correct the value for the key by a part beta of the gap, then read with the query.

$$
\begin{aligned}
S_t &= \alpha_t\, S_{t-1}\big(I - \beta_t\, k_t k_t^\top\big) + \beta_t\, v_t k_t^\top \\
o_t &= S_t\, q_t
\end{aligned}
$$

**[The two gates of Gated DeltaNet](attention-gated-deltanet-and-kda.md#where-α-and-β-come-from).** The writing strength is a sigmoid, and the forget gate is exp of a negative number, so both lie between 0 and 1.

$$
\begin{aligned}
\beta_t &= \sigma(b_t) \\
\alpha_t &= \exp\!\big(-e^{A}\, \operatorname{softplus}(a_t + c)\big)
\end{aligned}
$$

**[The delta rule as a sum](attention-gated-deltanet-and-kda.md#training-on-a-whole-text-at-once).** The memory after t tokens is a sum of corrected values times keys, and each corrected value depends only on earlier ones.

$$
\begin{aligned}
S_t &= \sum_{i \le t} u_i\, k_i^\top \\
u_t &= \beta_t \Big(v_t - \sum_{i < t} (k_i \cdot k_t)\, u_i\Big)
\end{aligned}
$$

**[Kimi Delta Attention](attention-gated-deltanet-and-kda.md#kimi-delta-attention-a-forget-rate-for-every-channel).** The same correction as Gated DeltaNet, but the forget gate is a vector, one speed for every channel of the key.

$$
\begin{aligned}
\tilde{S}_t &= S_{t-1}\, \operatorname{Diag}(\alpha_t) \\
S_t &= \tilde{S}_t + \beta_t\, \big(v_t - \tilde{S}_t\, k_t\big)\, k_t^\top \\
o_t &= S_t\, q_t
\end{aligned}
$$

**[The memory of a hybrid](attention-hybrid-models.md#how-much-memory-does-the-hybrid-save).** The attention layers grow with the number of tokens; the memory layers add a fixed amount.

$$
\begin{aligned}
\text{memory} = {} & \underbrace{L_{\text{attn}} \times 2 \times H_{kv} \times d_h}_{\text{attention}} \\
& \times \underbrace{n \times b_{\text{list}}}_{\text{grows}} \\
& + \underbrace{L_{\text{mem}} \times H \times d_k \times d_v}_{\text{memory layers}} \\
& \times \underbrace{b_{\text{mem}}}_{\text{fixed}}
\end{aligned}
$$

**[The break-even length](attention-hybrid-models.md#how-much-memory-does-the-hybrid-save).** The number of tokens at which one attention layer stores as much as one memory layer.

$$
n^{*} = \frac{H \times d_k \times d_v \times b_{\text{mem}}}{2 \times H_{kv} \times d_h \times b_{\text{list}}}
$$

**[A state-space model](attention-state-space-models.md#from-a-rule-in-time-to-a-rule-per-token).** A hidden state changes with its own decay A and the input through B; the output reads it through C.

$$
\begin{aligned}
x'(t) &= A\,x(t) + B\,u(t) \\
y(t) &= C\,x(t)
\end{aligned}
$$

**[Discretization with a held input](attention-state-space-models.md#from-a-rule-in-time-to-a-rule-per-token).** After a step of size Delta, the old state is multiplied by exp(Delta A) and the input by the matching factor.

$$
\begin{aligned}
x_t &= \bar{A}\, x_{t-1} + \bar{B}\, u_t \\
\bar{A} &= e^{\Delta A} \\
\bar{B} &= (\Delta A)^{-1}\big(e^{\Delta A} - I\big)\,\Delta B
\end{aligned}
$$

**[The S4 convolution](attention-state-space-models.md#s4-a-fixed-step-makes-a-convolution).** With fixed matrices, the output is the input convolved with one kernel K, which can be computed with an FFT.

$$
\begin{aligned}
y_t &= C\bar{B}\,u_t + C\bar{A}\bar{B}\,u_{t-1} \\
&\quad + C\bar{A}^2\bar{B}\,u_{t-2} + \cdots \\
K &= \big(C\bar{B},\; C\bar{A}\bar{B},\; C\bar{A}^2\bar{B}, \dots\big)
\end{aligned}
$$

**[Mamba with one number](attention-state-space-models.md#mamba-the-step-comes-from-the-token).** A token with a large step replaces the state with its input; a small step keeps the state.

$$
h_t = (1 - g_t)\, h_{t-1} + g_t\, x_t, \qquad g_t = \sigma(z_t)
$$

**[Mamba-2 as attention with decay](attention-state-space-models.md#mamba-2-a-state-space-model-is-linear-attention-with-a-decay).** The state update is linear attention with a forget gate, and its outputs are a masked grid of scores times a decay.

$$
\begin{aligned}
S_t &= a_t\, S_{t-1} + v_t k_t^\top \\
y_t &= S_t\, q_t = \sum_{i \le t} \big(a_{i+1} \cdots a_t\big)\, (q_t \cdot k_i)\, v_i
\end{aligned}
$$

**[The Titans memory](attention-state-space-models.md#test-time-training-a-larger-memory-that-learns).** Surprise with momentum updates the memory, and a forget rate lets old content decay.

$$
\begin{aligned}
M_t &= (1 - \alpha_t)\, M_{t-1} + S_t \\
S_t &= \eta_t\, S_{t-1} - \theta_t\, \nabla \ell(M_{t-1};\, x_t)
\end{aligned}
$$

**[Gated attention](attention-three-small-models.md#gated-attention-a-small-fix-for-softmax-attention).** A sigmoid gate computed from the token multiplies each number of a head's output, so a head can close itself.

$$
Y' = Y \odot \sigma(X W_\theta)
$$

**[Bits per byte](attention-three-small-models.md#result-1-predicting-text).** The average number of bits a model needs for each byte of a text it did not see; lower is better.

$$
\text{bits per byte} = -\frac{1}{N} \sum_{t=1}^{N} \log_2 p_t
$$

**[Bytes per token of a model](attention-what-models-use-now.md#how-to-read-the-table).** Only layers that keep every token count; each stores keys and values per head, or one latent with a position key.

$$
\begin{aligned}
\text{GQA layer} &= H_{kv} \times (d_k + d_v) \times 2 \\
\text{MLA layer} &= (d_c + d_r) \times 2
\end{aligned}
$$

**[Attention Residuals](attention-what-models-use-now.md#new-ideas-with-their-sources).** Each layer's input is a softmax mix of earlier layers' outputs, scored by one learned query per layer.

$$
\begin{aligned}
h_l &= \sum_{i=0}^{l-1} \alpha_{i \to l}\, v_i \\
\alpha_{i \to l} &= \frac{\exp\big(w_l^\top \operatorname{RMSNorm}(v_i)\big)}{\sum_{j=0}^{l-1} \exp\big(w_l^\top \operatorname{RMSNorm}(v_j)\big)}
\end{aligned}
$$

## Behind the proofs

**[Grid of scores](attention-maths-scores-and-softmax.md#matrices-many-dot-products-at-once).** Compares every query with every key in one matrix product.

$$
G = \frac{QK^\top}{\sqrt{d}}, \qquad s_{ij} = \frac{q_i \cdot k_j}{\sqrt{d}}
$$

**[Entropy](attention-maths-scores-and-softmax.md#entropy-how-spread-the-shares-are).** Measures how widely a list of shares is spread.

$$
\mathcal{H}(a) = -\sum_{j} a_j \ln a_j
$$

**[KL divergence](attention-maths-scores-and-softmax.md#entropy-how-spread-the-shares-are).** Measures how badly one list of shares fits another.

$$
D_{\mathrm{KL}}(p \,\|\, a) = \sum_j p_j \ln \frac{p_j}{a_j}
$$

**[Smooth maximum](attention-maths-scores-and-softmax.md#softmax-is-the-slope-of-a-smooth-maximum).** The log of the softmax total: a maximum without a corner.

$$
\operatorname{lse}(s) = \ln \sum_{l=1}^{n} e^{s_l}
$$

**[Slope of softmax](attention-maths-scores-and-softmax.md#the-slope-of-softmax).** How much share i moves when score j moves.

$$
\begin{gathered}
J_{ij} = \frac{\partial a_i}{\partial s_j} = a_i(\delta_{ij} - a_j), \\[6pt]
J = \operatorname{diag}(a) - a\,a^\top
\end{gathered}
$$

**[Variance of a score](attention-maths-scaling-and-gradients.md#how-far-a-random-sum-spreads).** Why the spread of a dot product grows with the root of its length, for independent numbers with mean 0 and variance 1.

$$
\begin{gathered}
\operatorname{Var}(q \cdot k) = d, \\[6pt]
\text{spread} = \sqrt{d}, \\[6pt]
\operatorname{Var}\!\left(\frac{q \cdot k}{\sqrt{d}}\right) = \frac{d}{(\sqrt{d})^2} = 1
\end{gathered}
$$

**[Backward through a product](attention-maths-scaling-and-gradients.md#what-the-training-signal-is).** Sends the training signal back through C = AB.

$$
\begin{gathered}
C = AB \quad\Longrightarrow\quad \\[6pt]
\bar{A} = \bar{C} B^\top, \qquad \bar{B} = A^\top \bar{C}
\end{gathered}
$$

**[Backward through softmax](attention-maths-scaling-and-gradients.md#the-full-backward-pass).** The signal of a score: its share times how far its word is from the average.

$$
\bar{G}_{ij} = a_{ij}\Big(\bar{A}_{ij} - \sum_l a_{il}\, \bar{A}_{il}\Big)
$$

**[Backward to the input](attention-maths-scaling-and-gradients.md#the-full-backward-pass).** Collects the signal that the layer passes on to the layer below.

$$
\bar{X} = \bar{Q} W_Q^\top + \bar{K} W_K^\top + \bar{V} W_V^\top
$$

**[Wavelength](attention-maths-position.md#many-hands-many-speeds).** After how many words one rotating pair repeats.

$$
\lambda_r = \frac{2\pi}{\theta_r} = 2\pi \cdot \text{base}^{2(r-1)/d}
$$

**[Singular value decomposition](attention-maths-memory-and-compute.md#the-best-note-by-hand).** Sorts a matrix into directions, from the most important to the least.

$$
B = \sum_{r} \sigma_r\, u_r v_r^\top, \qquad \sigma_1 \ge \sigma_2 \ge \dots \ge 0
$$

**[Where sparse attention pays](attention-maths-work-and-sparse.md#from-which-length-does-it-pay).** The text length above which the scout saves work.

$$
n > k \cdot \frac{c_L}{c_L - c_S} = 2048 \cdot \frac{9}{8} = 2304
$$

**[Kernel](attention-maths-linear-memory.md#scores-that-split-in-two).** A score that splits into one part from the query and one from the key.

$$
\operatorname{sim}(q, k) = \phi(q) \cdot \phi(k)
$$

**[Crosstalk](attention-maths-linear-memory.md#how-much-fits-in).** What a memory returns: the fact you want, and a part of every other fact.

$$
\begin{gathered}
S k_i = \sum_j v_j\,(k_j \cdot k_i) \\[6pt]
= \underbrace{v_i \lVert k_i \rVert^2}_{\text{the fact}} + \underbrace{\sum_{j \ne i} v_j\,(k_j \cdot k_i)}_{\text{crosstalk } \varepsilon}
\end{gathered}
$$

**[Delta rule as a projection](attention-maths-linear-memory.md#the-same-step-as-a-projection).** Clears one direction of the memory, then writes the new value there.

$$
S_t = S_{t-1}\big(I - \beta_t\, k_t k_t^\top\big) + \beta_t\, v_t k_t^\top
$$

**[The general form](attention-maths-linear-memory.md#one-equation-and-everything-that-follows-from-it).** Every attention design is a choice of weights and of what is stored.

$$
o_t = \sum_{j \le t} w_{tj}\; v_j
$$

This is the end of the section. [The attention page](/attention) shows the whole path again.
