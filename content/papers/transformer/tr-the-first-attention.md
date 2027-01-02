---
title: "Attention: Look Back at Every Word"
label: "Background 3"
order: 3
description: "The idea of 2015 that the Transformer is built on: score every source word, turn the scores into weights, and mix. By hand, in code, and on a task where the older model struggles."
covers: "Bahdanau et al. 2015; Luong et al. 2015, §3.1"
date: 2026-10-18
tags: [transformer, rnn, lstm, seq2seq, attention, history]
---

You translate "the black cat" into French and you are about to write "noir". You do not recite the whole English sentence in your head. You glance back at one word: "black".

This page shows how a network learns that glance. The older design gave the writer only [one fixed vector for the whole sentence](tr-encoder-decoder-and-the-bottleneck.md). Now it keeps one vector for every source word, and it chooses what to read each time it writes a word. This is **attention**, and the three steps on this page are the heart of the Transformer.

## Attention: look back at every word

> [!PAPER] Bahdanau et al. (2015) · Abstract
> [![The abstract of the Bahdanau paper: the fixed-length vector is a bottleneck, so the model searches the source sentence for the relevant parts](/img/papers/transformer/pb-bah-abstract.png)](/img/papers/transformer/pb-bah-abstract.png)
>
> **What it says:** "The use of a fixed-length vector is a bottleneck", so the model learns to "(soft-)search for parts of a source sentence that are relevant to predicting a target word".
>
> **What it means:**
>
> The fix is to keep the book open. The encoder no longer gives one vector. It keeps one vector for each source word, called an **annotation** $$h_j$$. When the decoder writes a word, it looks back at all of the annotations and picks the ones that it needs now.
>
> "Soft" is the important word. A hard search would pick exactly one source word. A soft search gives each source word a weight between 0 and 1, and the weights add up to 1. Then it takes the weighted mix. A soft choice has a gradient, so the network can learn where to look with normal backpropagation.

<figure class="fig"><svg viewBox="0 0 760 340" role="img" aria-label="Top: a sequence to sequence model squeezes the whole input into one fixed vector c. Bottom: with attention, the decoder takes a weighted mix of all input vectors, with a new set of weights for each output word."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Seq2seq (2014): everything goes through one vector</text><rect class="box-1" x="40.0" y="80.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="75.0" y="99.5" text-anchor="middle">h1</text><text class="t-muted" x="75.0" y="132.0" text-anchor="middle">the</text><rect class="box-1" x="130.0" y="80.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="165.0" y="99.5" text-anchor="middle">h2</text><text class="t-muted" x="165.0" y="132.0" text-anchor="middle">black</text><line class="edge" x1="112.0" y1="95.0" x2="128.0" y2="95.0" marker-end="url(#ah)"/><rect class="box-1" x="220.0" y="80.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="255.0" y="99.5" text-anchor="middle">h3</text><text class="t-muted" x="255.0" y="132.0" text-anchor="middle">cat</text><line class="edge" x1="202.0" y1="95.0" x2="218.0" y2="95.0" marker-end="url(#ah)"/><rect class="box-on" x="330.0" y="76.0" width="60.0" height="38.0" rx="6"/><text class="t-note" x="360.0" y="99.5" text-anchor="middle">c</text><line class="edge" x1="292.0" y1="95.0" x2="328.0" y2="95.0" marker-end="url(#ah)"/><rect class="box-2" x="440.0" y="80.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="475.0" y="99.5" text-anchor="middle">s1</text><text class="t-muted" x="475.0" y="132.0" text-anchor="middle">le</text><rect class="box-2" x="530.0" y="80.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="565.0" y="99.5" text-anchor="middle">s2</text><text class="t-muted" x="565.0" y="132.0" text-anchor="middle">chat</text><line class="edge" x1="512.0" y1="95.0" x2="528.0" y2="95.0" marker-end="url(#ah)"/><rect class="box-2" x="620.0" y="80.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="655.0" y="99.5" text-anchor="middle">s3</text><text class="t-muted" x="655.0" y="132.0" text-anchor="middle">noir</text><line class="edge" x1="602.0" y1="95.0" x2="618.0" y2="95.0" marker-end="url(#ah)"/><line class="edge" x1="392.0" y1="95.0" x2="438.0" y2="95.0" marker-end="url(#ah)"/><text class="t-tick" x="360.0" y="60.0" text-anchor="middle">fixed size</text><text class="t-title" x="20.0" y="186.0" text-anchor="start">Attention (2015): each output word looks back at every input word</text><rect class="box-1" x="40.0" y="270.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="75.0" y="289.5" text-anchor="middle">h1</text><text class="t-muted" x="75.0" y="322.0" text-anchor="middle">the</text><rect class="box-1" x="130.0" y="270.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="165.0" y="289.5" text-anchor="middle">h2</text><text class="t-muted" x="165.0" y="322.0" text-anchor="middle">black</text><rect class="box-1" x="220.0" y="270.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="255.0" y="289.5" text-anchor="middle">h3</text><text class="t-muted" x="255.0" y="322.0" text-anchor="middle">cat</text><rect class="box-2" x="470.0" y="210.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="505.0" y="229.5" text-anchor="middle">s3</text><text class="t-muted" x="560.0" y="230.0" text-anchor="start">about to write "noir"</text><line class="edge" x1="75.0" y1="268" x2="468" y2="225"/><text class="t-tick" x="100.0" y="256.0" text-anchor="start">α = 0.04</text><line class="path" x1="165.0" y1="268" x2="468" y2="225"/><text class="t-tick" x="190.0" y="252.0" text-anchor="start">α = 0.71</text><line class="edge" x1="255.0" y1="268" x2="468" y2="225"/><text class="t-tick" x="280.0" y="248.0" text-anchor="start">α = 0.26</text><text class="t-note" x="330.0" y="322.0" text-anchor="start">c = 0.04·h1 + 0.70·h2 + 0.26·h3: a new mix for each output word</text></svg><figcaption>Top: in sequence to sequence, every input word must pass through one vector c of a fixed size. Bottom: with attention, the decoder keeps all the input vectors and makes a new mix of them for each word that it writes. The weights are the real numbers from the small example on this page.</figcaption></figure>

**The equation of attention.** This is the most important equation on this page, because [the attention of the Transformer](part-3-attention.md) builds on it directly.

> [!PAPER] Bahdanau et al. (2015) · §3.1
> [![Equations 5 and 6: the context vector is a weighted sum of annotations, and the weights are a softmax of alignment scores](/img/papers/transformer/pb-bah-context.png)](/img/papers/transformer/pb-bah-context.png)
>
> **What it says:** The context vector $$c_i$$ is "a weighted sum of these annotations", $$c_i = \sum_j \alpha_{ij} h_j$$. The weights are a softmax of scores $$e_{ij} = a(s_{i-1}, h_j)$$, where $$a$$ is an "alignment model which scores how well the inputs around position j and the output at position i match".
>
> **What it means:**
>
> There are three steps, and they are the same three steps in the Transformer. First, **score**: for each source word $$j$$, compute a number $$e_{ij}$$ that says how well it fits what the decoder needs now. The decoder's need is its state $$s_{i-1}$$. Second, **normalize**: the softmax changes the scores into weights that are positive and add up to 1. Third, **mix**: add the annotations, each one multiplied by its weight.
>
> In this paper, the score $$a$$ is a small neural network: $$e_{ij} = v^\top \tanh(W s_{i-1} + U h_j)$$. It is trained together with the rest of the model. The Transformer keeps steps two and three exactly. It changes step one to a dot product, the score that we use next.
>
> Note what is new. The context vector now has an index $$i$$. Each output word gets its own context, made for that word. The old model had one $$c$$ for all output words.

Here is the calculation by hand, with the dot product as the score so that you can check it. A **dot product** multiplies two vectors entry by entry and adds the results: $$[-1, 2] \cdot [1, 1] = -1 + 2 = 1$$. It is large when the two vectors point the same way. The source "the black cat" has three annotations of 2 numbers: $$h_1 = [1, 0]$$, $$h_2 = [0, 1]$$, $$h_3 = [1, 1]$$. The decoder is about to write "noir", and its state is $$s = [-1, 2]$$.

$$
e = [s \cdot h_1,\ s \cdot h_2,\ s \cdot h_3] = [-1,\ 2,\ 1]
$$

$$
\alpha = \text{softmax}(e) = \frac{[e^{-1},\ e^{2},\ e^{1}]}{e^{-1} + e^{2} + e^{1}} = \frac{[0.37,\ 7.39,\ 2.72]}{10.48} = [0.035,\ 0.705,\ 0.259]
$$

$$
c = 0.035 \cdot [1, 0] + 0.705 \cdot [0, 1] + 0.259 \cdot [1, 1] = [0.295,\ 0.965]
$$

(We round only at the end. With the rounded weights on this line you would get 0.294 and 0.964.)

The word "black" gets 71% of the weight, which is what the decoder needs to write "noir". The word "the" gets only 3.5%. Our script printed the same three results. The decoder then uses this mix, together with its state, to give a probability to each possible next word.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tf_look"></div><figcaption>The same three source words, read in two ways. With one vector, everything passes through one small note. With attention, the decoder reads all three, and a thicker line means more weight. Press a button to change the way, and drag to turn the picture.</figcaption></figure>

### Bahdanau's score in code

The hand calculation used the dot product as the score, to keep the numbers small. Bahdanau's own score is the small network $$e_j = v^\top \tanh(W s + U h_j)$$. We write it two ways on the same example. **Method 1** follows the equations one source word at a time. **Method 2** computes all the words at once with matrix products and `torch.softmax`, which is how real code does it.

```python
H = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])   # annotations of "the", "black", "cat": (3, 2)
s = torch.tensor([-1.0, 2.0])                             # decoder state before "noir": (2,)
Wa = torch.tensor([[1.0, 0.0], [0.0, 1.0]])               # small weights we chose by hand, so you can check
Ua = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
va = torch.tensor([-1.0, 1.0])


def additive_attention_loop(s, H, Wa, Ua, va):
    """Method 1: one source word at a time, exactly as the equations read."""
    e = []
    for h_j in H:                                          # j = 1, 2, 3
        e.append(va @ torch.tanh(Wa @ s + Ua @ h_j))      # a small network gives one score per word
    e = torch.stack(e)                                     # (3,)
    alpha = torch.exp(e) / torch.exp(e).sum()              # softmax: positive, adds up to 1
    c = sum(alpha[j] * H[j] for j in range(len(H)))        # weighted sum of the annotations
    return e, alpha, c


def additive_attention_batched(s, H, Wa, Ua, va):
    """Method 2: the same maths for all words at once, with torch's softmax and a matrix product."""
    e = torch.tanh(s @ Wa.T + H @ Ua.T) @ va               # (3, 2) -> (3,): all scores in one line
    alpha = torch.softmax(e, dim=0)
    return e, alpha, alpha @ H                             # (3,) @ (3, 2) -> (2,)
```

In a trained model, $$W$$, $$U$$ and $$v$$ are learned. Here we chose them by hand, so that you can follow every number: $$W$$ and $$U$$ are the identity matrix, and $$v = [-1, 1]$$. The three steps are the three lines of Method 1: score, softmax, weighted sum.

```text
== 4. Additive attention (Bahdanau): e_j = v . tanh(W s + U h_j), on the page example
  W s = [-1.0, 2.0]; U h_j = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
  tanh(W s + U h_j) = [[0.0, 0.964], [-0.762, 0.995], [0.0, 0.995]]
  scores e = [0.964, 1.757, 0.995]   weights alpha = [0.236, 0.521, 0.243]   context c = [0.479, 0.764]
  batched torch: e = [0.964, 1.757, 0.995]   alpha = [0.236, 0.521, 0.243]   c = [0.479, 0.764]   max difference 0.0e+00
  dot score for comparison: e = [-1.0, 2.0, 1.0]  alpha = [0.035, 0.705, 0.259]  c = [0.295, 0.965]; F.scaled_dot_product_attention (scale 1) c = [0.295, 0.965]
```

Check the score of "black" by hand. $$W s + U h_2 = [-1, 2] + [0, 1] = [-1, 3]$$, and $$\tanh$$ gives $$[-0.762, 0.995]$$. Then $$v^\top$$ of that is $$0.762 + 0.995 = 1.757$$. The loop and the batched version agree exactly.

"Black" again gets the largest weight, 52%. The dot score gave it 71%. That is an effect of our small hand-made weights, not a rule: with $$v = [-3, 3]$$ in place of $$[-1, 1]$$, the additive score gives "black" 84%.

The last line runs the dot score through PyTorch's `F.scaled_dot_product_attention`, the function that modern Transformer code calls. With the scale set to 1, it gives our hand result, $$[0.295, 0.965]$$. The Transformer's attention is this function, with a scale that [another page](tr-why-divide-by-the-square-root.md) explains.

A learner often mixes up the two kinds of score. The additive score needs a small network for every pair of decoder state and source word. The dot score needs one dot product for each pair, and all pairs together form one matrix product. In practice that is much faster, and the Transformer paper gives this as its reason to choose the dot product.

> [!PAPER] Bahdanau et al. (2015) · §3.1
> [![The paragraph that names the idea: this implements a mechanism of attention in the decoder](/img/papers/transformer/pb-bah-attention.png)](/img/papers/transformer/pb-bah-attention.png)
>
> **What it says:** "Intuitively, this implements a mechanism of attention in the decoder", and it will "relieve the encoder from the burden of having to encode all information" into a fixed-length vector.
>
> **What it means:**
>
> This is where the word **attention** enters machine translation. A person who translates does the same. To write a French word, they look back at the one or two English words that it comes from. They do not keep the whole sentence in their head at once.
>
> The burden moves. Before, the encoder had to pack everything into one vector before the decoder began. Now the encoder only has to describe each word well, in its place. The decoder fetches what it needs, when it needs it.

> [!PAPER] Bahdanau et al. (2015) · Figure 2
> [![Figure 2: BLEU score against sentence length. The attention models stay flat while the plain encoder-decoder models fall as sentences get longer](/img/papers/transformer/pb-bah-figure2.png)](/img/papers/transformer/pb-bah-figure2.png)
>
> **What it says:** The figure shows the BLEU scores of the translations "with respect to the lengths of the sentences".
>
> **What it means:**
>
> BLEU is a score from 0 to 100 that counts how many word groups of a translation also appear in a human translation. Higher is better. The x-axis is the length of the source sentence. "RNNenc" is the old model with one vector, and "RNNsearch" is the model with attention. The number 30 or 50 is the longest sentence in training.
>
> The two old curves fall after about 20 words. RNNenc-30 drops from about 21 to about 2 at 60 words. RNNsearch-50 stays near 26 to 27 from about 15 words up to 60. RNNsearch-30 also falls on sentences much longer than those in its training, but it stays above the old model. This picture is strong evidence that the fixed vector was a bottleneck, and that attention helps.

### The same drop on our digit task

We can make a small version of Figure 2 ourselves. We took the [digit-reversing model](tr-encoder-decoder-and-the-bottleneck.md#sequence-to-sequence-in-code), which reads a list of digits and writes it backwards, and trained a second copy with Bahdanau attention added. The new part is one method of the model. It scores every annotation against the decoder state, takes the softmax, and mixes:

```python
    def context(self, s, ann):                          # s (B, H), ann (B, n, H)
        e = self.va(torch.tanh(self.Wa(s).unsqueeze(1) + self.Ua(ann))).squeeze(-1)   # (B, n)
        alpha = torch.softmax(e, -1)
        return (alpha.unsqueeze(-1) * ann).sum(1), alpha                               # (B, H)
```

This is our `additive_attention_batched`, for a whole batch `B` and $$n$$ source digits. `ann` holds one annotation per input digit, the encoder state after each step, with the shape (B, n, 64). Both models had the same training plan: 2,500 steps, random lists of 3 to 12 digits. Then we tested each one on 500 random lists of each length. There are only 10,000 different lists of 4 digits, so many of those had also come up in training:

```text
== 6. The bottleneck: exact-match accuracy on 500 new lists of each length
  same model plus additive attention: 68,364 weights; last loss 0.001; 36 s
  length   no attention   with attention   (whole list right; tokens right)
       4  100.0% (100.0%)   100.0% (100.0%)
       8   95.4% (99.5%)   100.0% (100.0%)
      12   19.2% (89.3%)    97.4% (99.8%)
      16    0.4% (72.7%)    23.4% (91.3%)   longer than any training list
```

The first number in each cell is the share of lists where every digit is right. The number in brackets is the share of single tokens that are right, where the end token counts too. Without attention, the model is perfect at 4 digits and falls to 19.2% at 12 digits. It did not learn to keep 12 digits in order in its 64 + 64 numbers. With attention, it gets 97.4% at 12 digits, because at each step it can look straight at the digit that it needs. It also has more weights, 68,364 against 42,956, so this is not a perfectly equal contest.

At 16 digits, longer than any list in training, both models fail more often. But attention still gets 91.3% of the single tokens right, against 72.7%. This is a toy, and the test gives the decoder the correct earlier digits (teacher forcing), so it measures each step, not free writing. But it shows the same shape as Figure 2: the plain model drops with length, and attention keeps it up.

> [!PAPER] Bahdanau et al. (2015) · Figure 3
> [![Figure 3: four grids of attention weights between English and French words. The bright cells mostly follow the diagonal, with a reversed block where word order changes](/img/papers/transformer/pb-bah-figure3.png)](/img/papers/transformer/pb-bah-figure3.png)
>
> **What it says:** "Each pixel shows the weight $$\alpha_{ij}$$" of source word $$j$$ for target word $$i$$, from black (0) to white (1).
>
> **What it means:**
>
> Each grid is the attention of one sentence. The columns are English words, and the rows are the French words that the model wrote. A white cell means "to write this French word, the model looked at this English word".
>
> Most bright cells are on the diagonal, because English and French often keep the same order. Now look at grid (a). "European Economic Area" becomes "zone économique européenne", in the reverse order. The bright cells make a small reversed diagonal there. Nobody told the model about word order: it learned where to look from the translations alone. The Transformer paper shows [the same kind of picture](tr-inside-the-heads.md) in its appendix.

## Dot-product attention

Later in 2015, Luong, Pham and Manning tried several score functions. Their results pointed toward the one that the Transformer uses.

> [!PAPER] Luong et al. (2015) · §3.1
> [![Equation 7 of Luong et al.: the alignment vector is a softmax of scores between the current target state and every source state](/img/papers/transformer/pb-luong-score.png)](/img/papers/transformer/pb-luong-score.png)
> [![The three score functions of Luong et al.: dot, general and concat](/img/papers/transformer/pb-luong-score2.png)](/img/papers/transformer/pb-luong-score2.png)
>
> **What it says:** A "global" model will "consider all the hidden states of the encoder", and the score is a "content-based function" with three forms: $$h_t^\top \bar{h}_s$$ (dot), $$h_t^\top W_a \bar{h}_s$$ (general) and $$v_a^\top \tanh(W_a[h_t; \bar{h}_s])$$ (concat).
>
> **What it means:**
>
> The softmax and the weighted sum are the same as in Bahdanau et al. The score changes. So does its place in the decoder: Luong scores with the current state, and Bahdanau with the state before it. "Concat" is close to Bahdanau's small network. "Dot" is the most basic one: multiply the two vectors entry by entry and add. Two vectors that point the same way get a large score.
>
> The dot product has a big practical advantage. To score one decoder state against all $$n$$ source states, you do one multiplication of a vector by a matrix. To score all decoder states against all source states, you do one multiplication of two matrices. Graphics cards are made for exactly this operation. The Transformer's [scaled dot-product attention](part-3-attention.md) is close to the "general" form, with learned matrices on both sides and one more scale factor.

> [!TIP] Try it yourself
> The decoder state is now $$s = [2, 0]$$, and the three annotations stay $$[1, 0]$$, $$[0, 1]$$ and $$[1, 1]$$. Compute the scores, the weights and the mix.
>
> <details><summary>Show the answer</summary>
>
> The scores are $$[2, 0, 2]$$. Then $$e^2 = 7.39$$ and $$e^0 = 1$$, with the sum $$15.78$$. The weights are $$[0.468, 0.063, 0.468]$$. The mix is $$[0.937, 0.532]$$, if you round only at the end.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Attention has three steps:** score each source word, turn the scores into weights with a softmax, and take the weighted sum.
> - **Each output word gets its own mix.** In our example, "black" got 71% of the weight for "noir".
> - **The bottleneck is measurable.** On our digit task, the model without attention got 19.2% of the 12-digit lists right. With attention it was 97.4%.
> - **A dot-product score** turns attention into products of matrices, which graphics cards do very fast.

## Check yourself

<details><summary>Why is the search "soft" and not a hard choice of one word?</summary>

A weighted mix has a gradient, so normal training can teach the model where to look. A hard choice of one word has none.

</details>

<details><summary>What changes between Bahdanau's attention and the dot-product form?</summary>

Mainly the score. The softmax and the weighted sum stay the same. In Luong's version, the decoder also uses its current state and not the one before.

</details>

<details><summary>At 16 digits both models fail more often. Why is that not a failure of the idea?</summary>

No training list was longer than 12 digits. Attention still gets more single tokens right, 91.3% against 72.7%.

</details>

**Next:** attention repaired the memory, but [the models still read one word at a time](tr-the-price-of-one-step-at-a-time.md).

## The paper and the code

`tx_partb_scratch.py` holds both scores and the digit models.

[Bahdanau et al. 2015](https://arxiv.org/abs/1409.0473) · [Luong et al. 2015](https://arxiv.org/abs/1508.04025) · [Paper (arXiv 1706.03762)](https://arxiv.org/abs/1706.03762) · [Our code for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

