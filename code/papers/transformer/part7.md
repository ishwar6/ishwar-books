---
title: "Build It from Scratch: The Parts"
description: "Word vectors, positions, attention, heads and masks in our own Python, one small class for each box of the figure, and each one checked against PyTorch."
part: 7
covers: "§3.2, §3.4, §3.5 in code"
date: 2026-10-18
tags: [transformer, pytorch, from-scratch, attention, training, beam-search]
---

You can read ten books about bicycles and still not know if you can build one. So take the parts and build it.

These four pages do that with the **Transformer**, a model that turns one sequence of tokens into another, such as English into German. A token is a word or a piece of a word. One half, the encoder, turns the input into vectors. The other half, the decoder, reads those vectors and writes the output one token at a time.

 We write all of it ourselves, in about 300 lines of Python, and we test it in three steps. First, each block gives the same numbers as PyTorch's own version. Second, the weights of a released translator, copied into our code, give the same translations as the official library. Third, our code learns a task from nothing, on a laptop. This page builds the parts: vectors, positions, [attention](part-3-attention.md) and masks.

{{FIG:sk7_proof|In short: the three checks of our code.}}

## The package: Figure 1 as code {§3}

The code lives in one folder, [code/papers/transformer/scratch](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer/scratch). The main file, `model.py`, has one small class for each block of Figure 1. It uses only the basic parts of PyTorch: `nn.Linear`, `nn.Embedding`, `nn.LayerNorm` and `nn.Dropout`. It does not use `nn.MultiheadAttention` or `nn.Transformer`, because those would hide the parts we want to see.

> [!DEFINITION] PyTorch module
> A class that holds learned weights and has a `forward` function. You call the module like a function, and PyTorch runs `forward`. Modules can hold other modules, so a whole model is a tree of small modules.

{{FIG:p7_package|The classes of model.py, arranged like Figure 1 of the paper. The encoder (left) and the decoder (right) use the same embedding table, and the final layer reuses that table too.}}

| File | What it holds |
|---|---|
| `model.py` | Every block of the model, the masks, greedy decoding and beam search |
| `load_marian.py` | Copies the weights of a released translation model into `model.py` |
| `toy_task.py` | A small task: turn `2021-03-12` into `12 March 2021` |
| `train_toy.py` | Trains a small model on that task, on a laptop CPU, in about 4 minutes |

The comments in the code give the shape of each tensor. The same letters appear everywhere: `b` sentences in a batch, `n` source tokens, `t` target tokens, `h` heads, and the paper's `d_model`, `d_k` and `d_ff`.

> [!DEFINITION] Tensor and shape
> A tensor is a table of numbers with any number of axes. Its shape lists the size of each axis. A batch of 2 sentences with 10 tokens each, 512 numbers per token, has the shape (2, 10, 512).

For each block, you see the lines of the paper, our code, and a check. The check runs the same input through our block and through PyTorch's block with the same weights. Then it prints the largest difference between the two outputs.

## Token embeddings {§3.4}

> [!PAPER] · §3.4
> [![Section 3.4 of the paper: the same weight matrix is shared between the two embedding layers and the pre-softmax linear transformation, and in the embedding layers the weights are multiplied by the square root of d_model](/img/papers/transformer/p7-embed.png)](/img/papers/transformer/p7-embed.png)
>
> **What it says:** "we share the same weight matrix between the two embedding layers and the pre-softmax linear transformation". "In the embedding layers, we multiply those weights by $$\sqrt{d_{\text{model}}}$$."
>
> **What it means:**
>
> One table does three jobs. It turns each source token into a vector, and it does the same for each target token. At the end, it turns the decoder's output vector back into a score for each token. In code, that is one `nn.Embedding` that three places use.
>
> The multiplication by $$\sqrt{d_{\text{model}}}$$ sets the size of the numbers. We start the table with small values, about $$1/\sqrt{d_{\text{model}}}$$, which suit the final layer. The embedding layers then scale them up to about 1, the same size as the position vectors that get added next. [The page on the big table](tr-feed-forward-and-embeddings.md) explains this choice in detail.

```python
class TokenEmbedding(nn.Module):
    """Look up one learned vector per token, then multiply it by sqrt(d_model) (§3.4)."""

    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.table = nn.Embedding(vocab_size, d_model)  # (vocab_size, d_model): one row per token
        self.scale = math.sqrt(d_model)                 # 22.6 for d_model = 512
        # Small start values (std 1/sqrt(d_model)), so that after the scale each number has std about 1.
        nn.init.normal_(self.table.weight, mean=0.0, std=d_model ** -0.5)

    def forward(self, ids):                     # ids: (b, n) integers
        return self.table(ids) * self.scale     # (b, n, d_model)
```

The check makes a table of 1,000 tokens with $$d_{\text{model}} = 512$$ and looks up three of them:

```text
== 1. Token embedding (§3.4)
ids (1, 3) -> vectors (1, 3, 512)
std of a table row: 0.0441   after x sqrt(512) = x 22.63: 0.9599
```

The table starts with a standard deviation of 0.0441, which is close to $$1/\sqrt{512} = 0.0442$$. After the scale, the three vectors have a standard deviation of 0.96, close to 1. (The 0.0441 is for the whole table. The three rows alone have $$0.9599 / 22.63 = 0.0424$$.) Here the library and our code are the same thing, because `nn.Embedding` is only a lookup table.

## Positional encoding {§3.5}

> [!PAPER] · §3.5
> [![The positional encoding formula of section 3.5: PE(pos, 2i) = sin(pos / 10000^(2i/d_model)) and PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))](/img/papers/transformer/p7-pe.png)](/img/papers/transformer/p7-pe.png)
>
> **What it says:** "we use sine and cosine functions of different frequencies", with $$PE_{(pos,2i)} = \sin(pos/10000^{2i/d_{\text{model}}})$$ and $$PE_{(pos,2i+1)} = \cos(pos/10000^{2i/d_{\text{model}}})$$.
>
> **What it means:**
>
> Attention alone does not know the order of the tokens. If you shuffle the input, each token gets the same output, only shuffled. So the model adds a fixed vector to each token, and the vector is different for each position.
>
> Think of a row of clocks that run at different speeds. The first hand turns once every 6.3 positions, and the last hand needs about 61,000 positions for one turn. Read all the hands together and you know the position. The even columns hold the sines and the odd columns hold the cosines. [The page on word order](tr-word-order-from-sines.md#why-a-shift-is-a-rotation) shows why a shift by $$k$$ positions is a rotation of each pair of columns.

The code computes the table once. Note the `layout` option. The paper puts the sine and the cosine of each frequency side by side. [Marian, the released model that we load next](tr-load-a-released-model.md), puts all the sines first and all the cosines after them.

```python
def sinusoid_table(max_len, d_model, layout='interleaved'):
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)        # (max_len, 1): 0, 1, 2, ...
    i2 = torch.arange(0, d_model, 2, dtype=torch.float32)                # (d_model/2,): 0, 2, 4, ... (this is 2i)
    freq = 1.0 / (10000.0 ** (i2 / d_model))                             # (d_model/2,): from 1 down to about 1/10000
    angle = pos * freq                                                   # (max_len, d_model/2)
    pe = torch.zeros(max_len, d_model)
    if layout == 'interleaved':
        pe[:, 0::2] = torch.sin(angle)                                   # even columns 0, 2, 4, ...
        pe[:, 1::2] = torch.cos(angle)                                   # odd columns 1, 3, 5, ...
    elif layout == 'sin_then_cos':
        half = d_model // 2
        pe[:, :half] = torch.sin(angle)                                  # first half: all the sines
        pe[:, half:] = torch.cos(angle)                                  # second half: all the cosines
    else:
        raise ValueError(layout)
    return pe                                                            # (max_len, d_model)


class PositionalEncoding(nn.Module):
    """Add the fixed sinusoid vector of each position to the token vectors (§3.5). Nothing here is learned."""

    def __init__(self, d_model, max_len=512, layout='interleaved'):
        super().__init__()
        # A buffer moves with the model but is not trained. persistent=False: not saved, it can be computed again.
        self.register_buffer('pe', sinusoid_table(max_len, d_model, layout), persistent=False)

    def forward(self, x):                       # x: (b, n, d_model)
        n = x.size(1)
        return x + self.pe[:n].unsqueeze(0)     # (1, n, d_model) is added to every sentence in the batch
```

With a small $$d_{\text{model}} = 8$$ we can print the whole vector of position 1 in both layouts:

```text
== 2. Positional encoding (§3.5)
position 1, interleaved  (sin, cos, sin, cos, ...): tensor([0.8415, 0.5403, 0.0998, 0.9950, 0.0100, 0.9999, 0.0010, 1.0000])
position 1, sin_then_cos (sin, sin, ..., cos, cos): tensor([0.8415, 0.0998, 0.0100, 0.0010, 0.5403, 0.9950, 0.9999, 1.0000])
same numbers, other column order: True
```

The first number is $$\sin(1) = 0.8415$$ and the second is $$\cos(1) = 0.5403$$. The slower clocks barely move at position 1: 0.0998, then 0.0100, then 0.0010. Both layouts hold the same eight numbers. A model trained with one layout only works with that layout, so the loader must pick the right one.

## Scaled dot-product attention {§3.2.1}

> [!PAPER] · §3.2.1
> [![Section 3.2.1: compute the dot products of the query with all keys, divide each by the square root of d_k and apply a softmax to obtain the weights on the values, and Equation 1](/img/papers/transformer/p7-eq1.png)](/img/papers/transformer/p7-eq1.png)
>
> **What it says:** "We compute the dot products of the query with all keys, divide each by $$\sqrt{d_k}$$, and apply a softmax function to obtain the weights on the values." Then Equation 1: $$\text{Attention}(Q, K, V) = \text{softmax}(QK^T/\sqrt{d_k})V$$.
>
> **What it means:**
>
> Each token asks a question (its query) and every token offers a label (its key) and a content (its value). The dot product of a query and a key says how well they match. The softmax turns the match scores of one query into weights that add up to 1. The output is the weighted average of the values.
>
> The division by $$\sqrt{d_k}$$ keeps the scores at a size where the softmax still learns. Without it, long vectors give large scores, the softmax puts almost all weight on one key, and the gradients become very small. [Another page](tr-why-divide-by-the-square-root.md) works through this with numbers.

The code follows the equation line by line. One function, four steps:

```python
def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)   # (..., n_q, n_k): how well each query matches each key
    if mask is not None:
        # A very negative score becomes 0 after softmax: the hidden positions get no weight.
        scores = scores.masked_fill(~mask, -1e9)
    weights = torch.softmax(scores, dim=-1)              # (..., n_q, n_k): each row sums to 1
    output = weights @ V                                 # (..., n_q, d_v): weighted average of the values
    return output, weights
```

Here `n_q` is the number of queries and `n_k` the number of keys. A query and a key have `d_k` numbers each, and a value has `d_v`. The `...` in the shapes means "any axes in front". The same function works for one sentence, for a batch, and for a batch with eight heads. The `@` sign is matrix multiplication, and it works on the last two axes.

We test it on [the example that we worked by hand](part-3-attention.md#equation-1-step-by-step). It has three queries $$(1, 0)$$, $$(0, 1)$$, $$(1, 1)$$, three keys $$(2, 0)$$, $$(0, 2)$$, $$(1, 1)$$, and three values $$(10, 0)$$, $$(0, 10)$$, $$(5, 5)$$. Then we compare with PyTorch's own function, `torch.nn.functional.scaled_dot_product_attention`, on random tensors of the real size: 2 sentences, 8 heads, 10 tokens, $$d_k = 64$$.

```text
== 3. Scaled dot-product attention (Eq. 1)
weights (each row sums to 1):
tensor([[0.5760, 0.1400, 0.2840],
        [0.1400, 0.5760, 0.2840],
        [0.3333, 0.3333, 0.3333]])
output:
tensor([[7.1797, 2.8203],
        [2.8203, 7.1797],
        [5.0000, 5.0000]])
ours vs torch.nn.functional.scaled_dot_product_attention, max abs difference: 3.58e-07
with the causal mask, max abs difference: 3.58e-07
```

The first row is the hand calculation. For the query $$(1, 0)$$, the dot products with the keys are 2, 0 and 1. Divided by $$\sqrt{2}$$, they are 1.414, 0 and 0.707. Then $$e$$ to these powers gives 4.113, 1 and 2.028, with the sum 7.141. Divide by the sum: the weights are 0.576, 0.140 and 0.284, and the output is (7.18, 2.82).

The third query matches all keys equally, so it gets one third of each value. Against the library, the largest difference is 0.000000358. A 32-bit float holds about seven digits, so this is rounding noise. The library adds the numbers in a different order, nothing more.

## Multi-head attention {§3.2.2}

> [!PAPER] · §3.2.2
> [![Section 3.2.2: the head outputs are concatenated and once again projected; MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O with head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V); h = 8 heads with d_k = d_v = d_model / h = 64](/img/papers/transformer/p7-multihead.png)](/img/papers/transformer/p7-multihead.png)
>
> **What it says:** "These are concatenated and once again projected". $$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, ..., \text{head}_h)W^O$$, where $$\text{head}_i = \text{Attention}(QW^Q_i, KW^K_i, VW^V_i)$$. "we employ $$h = 8$$ parallel attention layers", with $$d_k = d_v = d_{\text{model}}/h = 64$$.
>
> **What it means:**
>
> One attention can only form one weighted average per token. Eight heads form eight averages, each with its own projections. One head can follow the previous word while another follows the subject of the verb. Each head works in a narrow space of 64 numbers, so eight heads cost about as much as one wide head.
>
> The paper writes eight small matrices $$W^Q_i$$, each 512 by 64. In code we put them side by side in one 512 by 512 matrix. One multiplication then gives all eight projections at once, and we cut the result into eight pieces of 64. The maths is the same; the cut is the only new step. (PyTorch stores each matrix transposed. So in `W_q.weight` the eight heads are eight groups of 64 rows, one below the other.)

Here is our class. The two helper functions, `split_heads` and `merge_heads`, do the cutting and the gluing. They only move numbers around; they do not compute anything.

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, bias=True, attn_dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0, 'd_model must be a multiple of the number of heads'
        self.h = n_heads
        self.d_k = d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model, bias=bias)   # all h query projections W_i^Q, side by side
        self.W_k = nn.Linear(d_model, d_model, bias=bias)   # all h key projections W_i^K
        self.W_v = nn.Linear(d_model, d_model, bias=bias)   # all h value projections W_i^V
        self.W_o = nn.Linear(d_model, d_model, bias=bias)   # W^O mixes the concatenated heads
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.last_weights = None                            # kept after each call, for drawing attention maps

    def split_heads(self, x):
        """(b, n, d_model) -> (b, h, n, d_k): cut each vector into h pieces, one per head."""
        b, n, _ = x.shape
        x = x.view(b, n, self.h, self.d_k)                  # (b, n, h, d_k)
        return x.transpose(1, 2)                            # (b, h, n, d_k): heads become a batch dimension

    def merge_heads(self, x):
        """(b, h, n, d_k) -> (b, n, d_model): put the h head outputs back side by side (the Concat)."""
        b, h, n, d_k = x.shape
        x = x.transpose(1, 2)                               # (b, n, h, d_k)
        return x.reshape(b, n, h * d_k)                     # (b, n, d_model)

    def forward(self, query, key, value, mask=None):
        # query: (b, n_q, d_model); key and value: (b, n_k, d_model)
        # In self-attention all three are the same tensor. In cross-attention key = value = encoder output.
        Q = self.split_heads(self.W_q(query))               # (b, h, n_q, d_k)
        K = self.split_heads(self.W_k(key))                 # (b, h, n_k, d_k)
        V = self.split_heads(self.W_v(value))               # (b, h, n_k, d_k)
        out, weights = scaled_dot_product_attention(Q, K, V, mask)   # out: (b, h, n_q, d_k)
        self.last_weights = weights                         # (b, h, n_q, n_k)
        out = self.merge_heads(out)                         # (b, n_q, d_model)
        return self.W_o(out)                                # (b, n_q, d_model)
```

Follow one token through `split_heads`. Its vector of 512 numbers becomes 8 rows of 64 numbers. Numbers 0 to 63 go to head 0, numbers 64 to 127 go to head 1, and so on. The `transpose` moves the head axis to the front, so the attention function sees 8 independent problems and solves them in one call. `merge_heads` reverses both steps. That reverse is the Concat of the paper.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tf_split"></div><figcaption>The long rows of 512 numbers open into eight tables of 64 numbers, one for each head, and close again. The amber row is one token. Press "Split" and "Merge": blocks move, but no number changes.</figcaption></figure>

> [!DEFINITION] Bias
> A learned vector added after a matrix multiplication: $$xW + b$$. The paper's attention formulas have no bias, but `nn.Linear` has one by default. The Marian model that we load later has them, and some newer models leave them out. Our class has a `bias` switch for both cases.

**Method 2, with the library.** PyTorch's `nn.MultiheadAttention` does the same job. It keeps the three input matrices stacked in one tensor of shape (1536, 512) called `in_proj_weight`. We copy our weights into it and run both:

```python
lib = nn.MultiheadAttention(d_model, h, batch_first=True).eval()
with torch.no_grad():
    # PyTorch keeps W_q, W_k, W_v stacked in one (3 * d_model, d_model) matrix called in_proj_weight.
    lib.in_proj_weight.copy_(torch.cat([ours.W_q.weight, ours.W_k.weight, ours.W_v.weight], dim=0))
    lib.in_proj_bias.copy_(torch.cat([ours.W_q.bias, ours.W_k.bias, ours.W_v.bias], dim=0))
    lib.out_proj.weight.copy_(ours.W_o.weight)
    lib.out_proj.bias.copy_(ours.W_o.bias)
x = torch.randn(2, 10, d_model)                          # (b=2, n=10, d_model)
ids = torch.tensor([[3] * 10, [3] * 7 + [0] * 3])        # the second sentence has 3 pad tokens at the end
with torch.no_grad():
    a = ours(x, x, x, padding_mask(ids, 0))              # our mask: True = may look
    b, wb = lib(x, x, x, key_padding_mask=(ids == 0),    # PyTorch's mask: True = pad, do NOT look
                average_attn_weights=False)
```

Note the two mask conventions. In our code `True` means "may look". In PyTorch's `key_padding_mask`, `True` means "pad, do not look". Mixing them up is a common bug, and the model still runs, only wrong.

```text
== 4. Multi-head attention (§3.2.2) vs torch.nn.MultiheadAttention
output (2, 10, 512) weights (2, 8, 10, 10)
self-attention with padding, max abs difference of outputs: 2.53e-07
max abs difference of the 8 heads' weights: 7.45e-08
cross-attention (queries from another sequence), max abs difference: 3.28e-07
```

The outputs agree to 0.00000025, and all 8 heads give the same weights to 0.00000007. The cross-attention case uses 6 queries from another sequence against the 10 keys, the shape the decoder needs. It agrees too.

## The masks {§3.2.3}

> [!PAPER] · §3.2.3
> [![Section 3.2.3: self-attention in the decoder lets each position attend to all positions up to and including that position, implemented by masking out (setting to minus infinity) the illegal connections](/img/papers/transformer/p7-mask.png)](/img/papers/transformer/p7-mask.png)
>
> **What it says:** each decoder position may attend to "all positions in the decoder up to and including that position". This is done "by masking out (setting to $$-\infty$$) all values in the input of the softmax which correspond to illegal connections."
>
> **What it means:**
>
> During training, the decoder sees the whole correct translation at once. Take the target "Die Katze". The decoder reads `<start> Die Katze` and must predict `Die Katze <end>`. At the place of "Die" it must predict "Katze", and "Katze" stands right there in the next place. Without a mask, it could copy the answer and learn nothing useful. The mask hides every later position, so each position predicts the next word from earlier words only.
>
> The trick is in the softmax. A score of $$-\infty$$ becomes $$e^{-\infty} = 0$$, so a hidden position gets weight 0. The visible positions share all the weight. The same trick hides padding tokens, which only fill short sentences up to the length of the longest one.

Our code builds both masks as tables of `True` and `False`:

```python
def padding_mask(ids, pad_id):
    """(b, n) ids -> (b, 1, 1, n) bool. False at padding, so no query looks at a pad token."""
    return (ids != pad_id).unsqueeze(1).unsqueeze(2)


def causal_mask(t, device=None):
    """(1, 1, t, t) bool. Row i is True for columns 0..i: position i may look at itself and earlier positions only."""
    i = torch.arange(t, device=device).unsqueeze(1)    # (t, 1) query positions
    j = torch.arange(t, device=device).unsqueeze(0)    # (1, t) key positions
    return (j <= i).unsqueeze(0).unsqueeze(0)          # lower triangle, including the diagonal
```

```text
== 5. Masks (True = may look)
causal_mask(4):
tensor([[1, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [1, 1, 1, 1]], dtype=torch.int32)
padding_mask for ids [7, 8, 9, 0, 0] with pad id 0: tensor([1, 1, 1, 0, 0], dtype=torch.int32)
```

Row $$i$$ of the causal mask is the list of positions that token $$i$$ may read. The extra axes of size 1 let one mask serve every sentence and every head. PyTorch copies the mask along those axes without using memory; this is broadcasting.

Two details in our code differ from the paper's words, and both are deliberate.

First, we write $$-10^9$$, not $$-\infty$$. If at least one position is visible, both give a weight of exactly 0 in our 32-bit numbers. They differ when every position of a row is hidden. Then $$-\infty$$ gives $$0/0$$, "not a number". And $$-10^9$$ gives equal weights to all the hidden positions, which is wrong too, but silent. So no row may be hidden completely, and in our use none is.

Second, the decoder uses only the causal mask, not a padding mask. Targets are padded on the right, so the causal mask already hides every pad from every real token. Marian also starts each output with its pad token, so a padding mask would hide that start token.

> [!TIP] Try it yourself
> Write the causal mask for 3 tokens, with 1 for "may look". Then hide token 1 as padding for all queries. (Count from 0.) Which cells stay 1?
>
> <details><summary>Show the answer</summary>
>
> Causal: rows 100, 110 and 111. Without column 1, the rows are 100, 100 and 101.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **One small class for each block of Figure 1,** and only four basic parts of PyTorch.
> - **Multi-head attention is one wide matrix for each role,** then a cut into heads, attention, and a merge.
> - **Our attention equals the library's** to about $$3 \times 10^{-7}$$, which is rounding.
> - **Masks are tables of True and False.** One hides the future, the other hides the padding.

## Check yourself

<details><summary>Why does our code use −10<sup>9</sup> and not minus infinity?</summary>

It avoids 0/0 when a whole row is hidden. But it does not solve that case: all hidden positions then get equal weights. With at least one visible position, both give a weight of 0.

</details>

<details><summary>Why is the table of positions a buffer and not a parameter?</summary>

It is computed from a formula. Training must not change it.

</details>

<details><summary>Does <code>split_heads</code> compute anything?</summary>

No. It only counts the same numbers in another way and moves an axis.

</details>

**Next:** the parts become [layers, and the layers become the model](tr-layers-and-the-whole-model.md).

## The paper and the code

`tx_part7.py` runs every check of this page. The blocks are in `scratch/model.py`.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) (NeurIPS 2017) · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [our scripts and the package](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

<!--PAGE
slug: tr-layers-and-the-whole-model
title: "From Blocks to the Whole Model"
description: "A feed-forward network, one line for Add and Norm, two kinds of layers and a shared table: the rest of the Transformer in code, each piece against PyTorch, and a count of its weights."
covers: "§3.1, §3.3, §3.4 in code"
-->

You have a box of parts that each work alone. Will they still work when they are screwed together?

[The parts so far](part-7-build-it-from-scratch.md) are word vectors, positions, attention and masks, all in our own Python. This page adds the small network that follows attention and the rule that joins the blocks. Then it builds an encoder layer, a decoder layer and the whole **Transformer**. After each step, we put the same input and the same weights into PyTorch's version and compare. In the shapes, `b` is the number of sentences, `n` and `t` are the source and target lengths, and every vector has `d_model` = 512 numbers.

## The feed-forward network {§3.3}

> [!PAPER] · §3.3
> [![Section 3.3: a fully connected feed-forward network applied to each position separately and identically, two linear transformations with a ReLU activation in between, FFN(x) = max(0, x W1 + b1) W2 + b2, with d_model = 512 and d_ff = 2048](/img/papers/transformer/p7-ffn.png)](/img/papers/transformer/p7-ffn.png)
>
> **What it says:** a feed-forward network "applied to each position separately and identically", made of "two linear transformations with a ReLU activation in between": $$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$, with an inner size $$d_{ff} = 2048$$.
>
> **What it means:**
>
> Attention moves information between tokens. The feed-forward network then works on each token alone. It widens the vector from 512 to 2048 numbers, keeps the positive ones, and narrows it back to 512. The same weights serve every position, but each layer has its own weights.
>
> "Separately" is the key word. In code, `nn.Linear` acts on the last axis only. A tensor of shape (b, n, 512) becomes (b, n, 2048), with no mixing between tokens. We do not need a loop over positions.

```python
class FeedForward(nn.Module):
    """§3.3: FFN(x) = max(0, x W_1 + b_1) W_2 + b_2, applied to each position on its own."""

    def __init__(self, d_model, d_ff, activation='relu', dropout=0.0):
        super().__init__()
        self.W_1 = nn.Linear(d_model, d_ff)    # 512 -> 2048: widen
        self.W_2 = nn.Linear(d_ff, d_model)    # 2048 -> 512: back to the model width
        self.activation = activation
        self.dropout = nn.Dropout(dropout)     # 0 in the paper; some code drops here too

    def forward(self, x):                      # x: (b, n, d_model)
        hidden = self.W_1(x)                   # (b, n, d_ff)
        if self.activation == 'relu':          # this `if` reads a fixed setting, not tensor data: export is fine
            hidden = F.relu(hidden)            # max(0, .) as in the paper
        else:
            hidden = F.silu(hidden)            # swish(x) = x * sigmoid(x), used by Marian
        return self.W_2(self.dropout(hidden))  # (b, n, d_model)
```

> [!DEFINITION] Swish
> The function $$\text{swish}(x) = x \cdot \sigma(x)$$, where $$\sigma$$ is the sigmoid. For large positive $$x$$ it is close to $$x$$, and for large negative $$x$$ it is close to 0, like ReLU. Near 0 it is smooth. Marian uses swish in place of ReLU; PyTorch calls it `silu`.

The check for this block comes with the encoder layer, because PyTorch has no separate feed-forward class.

## Residual connection and layer norm {§3.1}

> [!PAPER] · §3.1
> [![Section 3.1, the encoder: a residual connection around each of the two sub-layers, followed by layer normalization, so the output of each sub-layer is LayerNorm(x + Sublayer(x))](/img/papers/transformer/p7-residual.png)](/img/papers/transformer/p7-residual.png)
>
> **What it says:** "We employ a residual connection [11] around each of the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is $$\text{LayerNorm}(x + \text{Sublayer}(x))$$".
>
> **What it means:**
>
> The residual connection adds the input of a sub-layer to its output. The sub-layer only has to learn a change to the vector, not a whole new vector. If a layer has nothing useful to add, it can output values near zero, and the sum is still the old vector. The layer norm then rescales it.
>
> Layer norm then rescales each token vector to mean 0 and standard deviation 1, and applies a learned scale and shift. This keeps the numbers at a steady size through 12 layers. The norm comes after the addition, so this layout is called "post-norm". Many later models moved the norm before the sub-layer ("pre-norm"), because it trains more stably in deep stacks. [The page on Add and Norm](tr-residual-connections-and-layer-norm.md) works through the sum and the norm with numbers.

> [!PAPER] · §5.4
> [![Section 5.4, residual dropout: dropout is applied to the output of each sub-layer before it is added to the sub-layer input and normalized, and to the sums of the embeddings and the positional encodings, with a rate of 0.1 for the base model](/img/papers/transformer/p7-dropout.png)](/img/papers/transformer/p7-dropout.png)
>
> **What it says:** "We apply dropout [33] to the output of each sub-layer, before it is added to the sub-layer input and normalized. In addition, we apply dropout to the sums of the embeddings and the positional encodings". The rate is $$P_{drop} = 0.1$$.
>
> **What it means:**
>
> This line from the training section tells us where dropout goes inside the residual block. It acts on the sub-layer's output only, never on the residual path. So the full rule is $$\text{LayerNorm}(x + \text{Dropout}(\text{Sublayer}(x)))$$, and that is one line of code.
>
> During training, dropout sets 10% of the numbers to zero at random and scales the rest up by $$1/0.9$$. In evaluation mode it does nothing. That is why every check on this page calls `.eval()` first, or sets the dropout rate to 0.

```python
class AddAndNorm(nn.Module):
    """§3.1 and §5.4: output = LayerNorm(x + Dropout(Sublayer(x))). This is "post-norm", as in the paper."""

    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)      # eps 1e-5, the same as Marian and nn.TransformerEncoderLayer
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer_out):        # both: (b, n, d_model)
        return self.norm(x + self.dropout(sublayer_out))
```

The paper does not give the small number $$\epsilon$$ that layer norm adds before it divides by the standard deviation. We use $$10^{-5}$$, the value in PyTorch and in Marian.

## The encoder layer {§3.1}

Now the blocks combine. An encoder layer is self-attention, then the feed-forward network, each wrapped in `AddAndNorm`. The `forward` function is two lines, and each line is one sub-layer of Figure 1.

```python
class EncoderLayer(nn.Module):
    """Self-attention, then feed-forward. Each one is wrapped in AddAndNorm."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.bias)
        self.add_norm_1 = AddAndNorm(cfg.d_model, cfg.dropout)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.activation)
        self.add_norm_2 = AddAndNorm(cfg.d_model, cfg.dropout)

    def forward(self, x, src_mask):            # x: (b, n, d_model); src_mask: (b, 1, 1, n)
        x = self.add_norm_1(x, self.self_attn(x, x, x, src_mask))   # every word looks at every (non-pad) word
        x = self.add_norm_2(x, self.ffn(x))                         # then each position is processed alone
        return x                                                    # (b, n, d_model)
```

**Method 2, with the library.** PyTorch has a ready encoder layer, `nn.TransformerEncoderLayer`. With `norm_first=False` and `activation='relu'` it follows the paper. We copy our weights into it, one tensor at a time. Before that, we give our layer norms random scales and shifts, so that the check also tests them.

```python
lib = nn.TransformerEncoderLayer(512, 8, dim_feedforward=2048, dropout=0.0, activation='relu',
                                 batch_first=True, norm_first=False)
```

```python
    copy_attn(lib.self_attn, ours.self_attn)
    copy_linear_norm(lib.linear1, ours.ffn.W_1)          # FFN first matrix W_1, b_1
    copy_linear_norm(lib.linear2, ours.ffn.W_2)          # FFN second matrix W_2, b_2
    copy_linear_norm(lib.norm1, ours.add_norm_1.norm)    # norm after self-attention
    copy_linear_norm(lib.norm2, ours.add_norm_2.norm)    # norm after the FFN
```

```text
== 6. Encoder layer vs nn.TransformerEncoderLayer (post-norm, ReLU)
output (2, 10, 512)  max abs difference: 1.91e-06
```

The difference is 0.0000019. It is a little larger than for attention alone, because the rounding noise passes through more steps and two layer norms. This size fits rounding. A bug such as a missing residual usually gives a much larger difference. But a bug in a setting that the test does not use stays hidden, so we test padding, masks and other lengths too.

## The decoder layer {§3.1}

> [!PAPER] · §3.1
> [![Section 3.1, the decoder: a third sub-layer performs multi-head attention over the output of the encoder stack, the self-attention is masked, and the output embeddings are offset by one position](/img/papers/transformer/p7-decoder.png)](/img/papers/transformer/p7-decoder.png)
>
> **What it says:** "the decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack." The self-attention is masked, and "the output embeddings are offset by one position".
>
> **What it means:**
>
> The decoder layer has three sub-layers. Masked self-attention lets each target position read the earlier target words. Cross-attention lets it read the whole source sentence: its queries come from the decoder, and its keys and values come from the encoder output. The feed-forward network then works on each position.
>
> "Offset by one position" is the shift that makes training work. The decoder input is the target sentence moved one step to the right, with a start token in front. So at position $$i$$ the decoder sees the words before $$i$$ and must predict word $$i$$. We meet this shift again in [the training loop](tr-train-a-small-transformer.md#the-training-loop-line-by-line).

```python
class DecoderLayer(nn.Module):
    """Masked self-attention, then cross-attention to the encoder output, then feed-forward."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.bias)
        self.add_norm_1 = AddAndNorm(cfg.d_model, cfg.dropout)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.bias)
        self.add_norm_2 = AddAndNorm(cfg.d_model, cfg.dropout)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.activation)
        self.add_norm_3 = AddAndNorm(cfg.d_model, cfg.dropout)

    def forward(self, y, memory, tgt_mask, src_mask):
        # y: (b, t, d_model) target so far; memory: (b, n, d_model) encoder output
        # tgt_mask: (1, 1, t, t) causal; src_mask: (b, 1, 1, n)
        y = self.add_norm_1(y, self.self_attn(y, y, y, tgt_mask))            # look only at earlier target words
        y = self.add_norm_2(y, self.cross_attn(y, memory, memory, src_mask)) # queries from y, keys/values from source
        y = self.add_norm_3(y, self.ffn(y))
        return y                                                             # (b, t, d_model)
```

Look at the call `self.cross_attn(y, memory, memory, src_mask)`. The only difference from self-attention is which tensors go in. The same `MultiHeadAttention` class serves all three uses of attention in the paper.

The check against `nn.TransformerDecoderLayer` works the same way. PyTorch calls the cross-attention `multihead_attn`, and its causal mask uses $$-\infty$$ where ours uses `False`:

```text
== 7. Decoder layer vs nn.TransformerDecoderLayer (post-norm, ReLU)
output (2, 6, 512)  max abs difference: 9.54e-07
```

## The whole model {§3.4}

The two stacks repeat their layer $$N$$ times. Each stack first embeds the tokens, adds the positions and applies dropout. The `Transformer` class holds one embedding table and gives it to both stacks.

```python
class Encoder(nn.Module):
    def __init__(self, cfg: Config, embedding: TokenEmbedding):
        super().__init__()
        self.embed = embedding                                  # shared with the decoder (§3.4)
        self.pos = PositionalEncoding(cfg.d_model, cfg.max_len, cfg.pos_layout)
        self.dropout = nn.Dropout(cfg.dropout)                  # §5.4: dropout on embeddings + positions
        self.layers = nn.ModuleList([EncoderLayer(cfg) for _ in range(cfg.n_encoder_layers)])

    def forward(self, src_ids, src_mask):                       # src_ids: (b, n)
        x = self.dropout(self.pos(self.embed(src_ids)))         # (b, n, d_model)
        for layer in self.layers:                               # N layers, each with its own weights
            x = layer(x, src_mask)
        return x                                                # (b, n, d_model): the "memory"
```

The `Decoder` class is the same with `DecoderLayer`. The full model then has three steps: encode the source, decode the target, and score every vocabulary token.

```python
    def encode(self, src_ids):
        """(b, n) ids -> memory (b, n, d_model) and the source padding mask (b, 1, 1, n)."""
        src_mask = padding_mask(src_ids, self.cfg.pad_id)
        return self.encoder(src_ids, src_mask), src_mask

    def decode(self, tgt_ids, memory, src_mask):
        """Target so far (b, t) -> logits (b, t, vocab_size). Row k predicts token k+1."""
        t = tgt_ids.size(1)
        # Only the causal mask. Targets are padded on the right, so a real token never sees a later pad anyway.
        # (And Marian starts the decoder with the pad id itself: a padding mask here would hide that start token.)
        tgt_mask = causal_mask(t, tgt_ids.device)               # (1, 1, t, t), broadcast over the batch
        y = self.decoder(tgt_ids, memory, tgt_mask, src_mask)   # (b, t, d_model)
        return self.generator(y)

    def generator(self, y):
        """The final Linear of Figure 1, tied to the embedding table: logits = y E^T (+ bias)."""
        return y @ self.embedding.table.weight.T + self.logits_bias   # (b, t, vocab_size)
```

> [!DEFINITION] Logits
> The raw scores the model gives to every token of the vocabulary, before the softmax. A higher logit means a more likely token. The softmax turns them into probabilities; the loss function does that step itself.

The `generator` is the shared matrix at work. The embedding table $$E$$ has one row per token. Multiplying the decoder output by $$E^\top$$ gives the dot product of the output vector with every token's vector. A token gets a high logit if its vector points the same way as the output vector. The length of its vector and its bias count too.

We keep `encode` and `decode` apart on purpose. When the model writes a sentence, the source is encoded once and the decoder runs once per new token. The split also lets a tool such as ONNX export the encoder and one decoder step as two separate graphs. No `forward` function has a Python `if` that depends on the numbers inside a tensor, so the export records the same steps for every input.

## How many parameters?

Table 3 of the paper says the base model has 65 million parameters and the big model 213 million. We build both configurations from our code with a vocabulary of 37,000 tokens, the size §5.1 gives, and count:

```text
== 8. Parameter count from our code (paper, Table 3: base 65M, big 213M)
base: d_model 512, h 8, d_ff 2048, vocabulary 37,000
  shared embedding 18,944,000 | one encoder layer 3,152,384 | one decoder layer 4,204,032
  total 63,082,496 = 63.1M
  by hand, one encoder layer: attention 1,050,624 + FFN 2,099,712 + 2 norms 2,048 = 3,152,384
  share of the shared embedding table: 30.0%
big: d_model 1024, h 16, d_ff 4096, vocabulary 37,000
  shared embedding 37,888,000 | one encoder layer 12,596,224 | one decoder layer 16,796,672
  total 214,245,376 = 214.2M
```

You can check the encoder layer by hand. Attention has four 512 by 512 matrices with biases: $$4 \times (512 \times 512 + 512) = 1{,}050{,}624$$. The feed-forward network has $$512 \times 2048 + 2048 + 2048 \times 512 + 512 = 2{,}099{,}712$$. Two layer norms add $$2 \times 1{,}024 = 2{,}048$$. The sum is 3,152,384. A decoder layer adds one more attention and one more norm.

Our counts are 63.1M and 214.2M, against 65M and 213M in the paper. The paper only says "about 37000" tokens, and it does not list exactly what it counted, so we cannot close the last few percent. The order of size matches, and so does the split: in the base model, the shared table alone is 30% of all weights.

> [!TIP] Try it yourself
> How many weights does one decoder layer have? Use 1,050,624 for an attention block, 2,099,712 for the feed-forward network and 1,024 for a layer norm.
>
> <details><summary>Show the answer</summary>
>
> Two attention blocks, one network and three norms: $$2{,}101{,}248 + 2{,}099{,}712 + 3{,}072 = 4{,}204{,}032$$. This is the number that our script prints.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Add and Norm is one line of code:** the norm of $$x$$ plus the dropped-out result of the block.
> - **An encoder layer is two lines, a decoder layer three.** One attention class serves all three uses.
> - **Our layers equal PyTorch's** to about $$2 \times 10^{-6}$$.
> - **The base model has 63.1 million weights in our count.** The shared table alone is 30% of them.

## Check yourself

<details><summary>Why are <code>encode</code> and <code>decode</code> separate functions?</summary>

The source is encoded once. The decoder runs again for each new token.

</details>

<details><summary>A wrong mask gives a difference near 1, and rounding near 0.000002. Why is this gap useful?</summary>

It makes most bugs easy to see. But a small difference only speaks for the inputs and settings that we tested.

</details>

<details><summary>What changes between self-attention and cross-attention in the code?</summary>

Only the inputs. In cross-attention, the keys and values come from the encoder output.

</details>

**Next:** the hardest test: [real weights and real sentences](tr-load-a-released-model.md).

## The paper and the code

`tx_part7.py` runs the checks and counts the weights.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §3 · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [our scripts and the package](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

<!--PAGE
slug: tr-load-a-released-model
title: "Real Weights in Our Own Code"
description: "We copy 254 tensors of a released English-to-German model into our Transformer. Five sentences come out word for word the same, one funny mistake included."
covers: "§6.1 (decoding), checked against MarianMT"
-->

A copy of a piano is easy to test. Give it to a pianist, play the same piece on both, and listen.

Our piano is [the Transformer that we wrote ourselves](tr-layers-and-the-whole-model.md), and the piece is a set of trained weights. If one mask, one scale or one transpose is wrong, we should hear it. This page copies the weights of a released translator into our code. Then it writes sentences in two ways: **greedy**, which takes the best next word, and **beam search**, which keeps several sentences open.

## Loading a released model: Marian

A from-scratch model that only matches single layers could still be wrong as a whole. The strongest test is to load real trained weights and get real translations. We use `Helsinki-NLP/opus-mt-en-de`, an English to German model with the paper's base shape: 6 + 6 layers, $$d_{\text{model}} = 512$$, 8 heads, $$d_{ff} = 2048$$. It was trained with the Marian toolkit; the `transformers` library runs it as `MarianMTModel`.

Marian differs from the paper in four small ways. Our `Config` has a setting for each one, so the same code runs both. (The extra vector is always added. It starts at zero, and the loader fills it.)

| Difference | The paper | Marian | Our switch |
|---|---|---|---|
| Biases in $$W^Q, W^K, W^V, W^O$$ | none in the formulas | yes | `bias=True` |
| Extra vector added to the logits | not mentioned | `final_logits_bias` | `final_logits_bias=True` |
| Feed-forward activation | ReLU | swish | `activation='swish'` |
| Position table layout | sin, cos, sin, cos, ... | all sines, then all cosines | `pos_layout='sin_then_cos'` |

The loader maps every tensor by name. Marian calls the query matrix of layer 3 `model.encoder.layers.3.self_attn.q_proj.weight`; we call it `encoder.layers.3.self_attn.W_q.weight`. A table holds the part names and a few lines handle the layer norms:

```python
LAYER_PARTS = {
    'self_attn.q_proj': 'self_attn.W_q',
    'self_attn.k_proj': 'self_attn.W_k',
    'self_attn.v_proj': 'self_attn.W_v',
    'self_attn.out_proj': 'self_attn.W_o',
    'encoder_attn.q_proj': 'cross_attn.W_q',          # decoder only: queries from the decoder
    'encoder_attn.k_proj': 'cross_attn.W_k',          # keys and values from the encoder output
    'encoder_attn.v_proj': 'cross_attn.W_v',
    'encoder_attn.out_proj': 'cross_attn.W_o',
    'self_attn_layer_norm': 'add_norm_1.norm',        # after self-attention
    'fc1': 'ffn.W_1',
    'fc2': 'ffn.W_2',
}
```

```python
def our_name(marian_name):
    """Map one Marian tensor name to our tensor name. Returns None for tensors we do not copy (with the reason)."""
    if marian_name == 'model.shared.weight':
        return 'embedding.table.weight'                       # the one shared table (§3.4)
    if marian_name in ('model.encoder.embed_tokens.weight', 'model.decoder.embed_tokens.weight', 'lm_head.weight'):
        return None                                           # the same table again (tied); checked below
    if marian_name.endswith('embed_positions.weight'):
        return None                                           # fixed sinusoids, not learned; checked below
    if marian_name == 'final_logits_bias':
        return 'logits_bias'                                  # difference 2
    m = re.match(r'model\.(encoder|decoder)\.layers\.(\d+)\.(.+)\.(weight|bias)$', marian_name)
    if not m:
        raise KeyError(marian_name)
    stack, i, part, kind = m.groups()
    if part == 'final_layer_norm':                            # the norm after the feed-forward network
        part_ours = 'add_norm_2.norm' if stack == 'encoder' else 'add_norm_3.norm'
    elif part == 'encoder_attn_layer_norm':                   # decoder only: the norm after cross-attention
        part_ours = 'add_norm_2.norm'
    else:
        part_ours = LAYER_PARTS[part]
    return f'{stack}.layers.{i}.{part_ours}.{kind}'
```

Both libraries store an `nn.Linear` weight as (output size, input size), so each tensor copies with no transpose. After the copy, the loader checks that every one of our learned tensors was filled. It also checks that the three tied copies in Marian are really one table, and that Marian's position table equals ours.

```text
== 1. Copy the weights
Marian tensors: 259, copied into our model: 254
not copied: encoder/decoder embed_tokens and lm_head (the same table as model.shared),
            encoder/decoder embed_positions (fixed sinusoids, not learned)
our sin_then_cos table vs Marian's position table, max abs difference: 3.4e-05
parameters: ours 73,886,208, Marian 74,410,496
gap: 524,288 = 2 x 512 x 512, the two fixed position tables that Marian stores as (frozen) parameters
```

Of the 259 tensors, 254 are copied. The other five are explained: three are the shared table again, and two are position tables that our code computes. Our table differs from Marian's by at most 0.000034, because the two compute the sines with different float precision. The parameter counts differ by exactly the two position tables.

Now the real test. We send five English sentences through both models and compare three things. First, the encoder output. Second, the logits when both decoders read the same German words, which is called teacher forcing. Third, complete translations that each model writes alone. There, one early difference could change every later word.

```text
== 2. Encoder output
src (5, 15) -> memory (5, 15, 512); max abs difference on real tokens: 1.91e-06
size of the numbers: max abs value 9.03

== 3. Decoder logits (teacher forcing with Marian's own German translation)
target (5, 15) -> logits (5, 15, 58101); max abs difference: 2.67e-05
same top token at 100.0% of 55 positions

== 4. Greedy translation: ours vs MarianMTModel.generate(num_beams=1)
EN    The cat sat on the mat.
ours  Die Katze saß auf der Matte.
        (same as MarianMTModel)
EN    Attention is all you need.
ours  Achtung ist alles, was du brauchst.
        (same as MarianMTModel)
EN    The weather is nice today, so we will walk to the station.
ours  Das Wetter ist heute schön, so dass wir zum Bahnhof gehen.
        (same as MarianMTModel)
EN    I have read this book twice.
ours  Ich habe dieses Buch zweimal gelesen.
        (same as MarianMTModel)
EN    Neural networks learn from examples.
ours  Neuronale Netzwerke lernen aus Beispielen.
        (same as MarianMTModel)
identical: 5 of 5
```

After six encoder layers, the outputs agree to 0.0000019, on numbers as large as 9. After six more decoder layers and a projection onto 58,101 tokens, the logits agree to 0.000027. The top token is the same at all 55 real positions. And when each model writes alone, all five translations are identical, word for word.

"Achtung ist alles, was du brauchst" is a fun error. "Achtung" means attention in the sense of "watch out!". Both models make it, because both are the same model. Our code reproduces the trained network, including its mistakes.

## Writing a sentence: greedy decoding and beam search {§6.1}

The model predicts one token at a time. To write a whole sentence, we give it the start token and pick a next token. We add that token to the input and repeat until the model writes the end token.

{{FIG:sk7_loop|In short: the encoder runs one time, and the decoder runs again for each new token.}}

> [!DEFINITION] Greedy decoding
> At each step, take the single most likely next token. It is fast, but an early choice can never be undone, even if it leads to a poor sentence.

```python
@torch.no_grad()
def greedy_decode(model, src_ids, bos_id, eos_id, max_len=64):
    """Encode once, then add the most probable next token, one step at a time, until every row has eos.
    src_ids: (b, n). Returns (b, <= max_len + 1) ids that start with bos_id."""
    model.eval()
    memory, src_mask = model.encode(src_ids)
    b = src_ids.size(0)
    out = torch.full((b, 1), bos_id, dtype=torch.long, device=src_ids.device)   # (b, 1): start token
    done = torch.zeros(b, dtype=torch.bool, device=src_ids.device)
    for _ in range(max_len):
        logits = model.decode(out, memory, src_mask)          # (b, t, vocab): we re-run the whole prefix
        next_id = logits[:, -1].argmax(-1)                    # (b,): best token after the last position
        next_id = torch.where(done, torch.full_like(next_id, model.cfg.pad_id), next_id)  # pad finished rows
        out = torch.cat([out, next_id.unsqueeze(1)], dim=1)
        done = done | (next_id == eos_id)
        if bool(done.all()):
            break
    return out
```

Our loop runs the decoder on the whole prefix at each step. That repeats work: real systems keep the keys and values of earlier positions in a cache. We keep the slow version because it has fewer moving parts, and the outputs are the same.

> [!PAPER] · §6.1
> [![Section 6.1: beam search with a beam size of 4 and length penalty alpha = 0.6, and a maximum output length of input length + 50](/img/papers/transformer/p7-beam.png)](/img/papers/transformer/p7-beam.png)
>
> **What it says:** "We used beam search with a beam size of 4 and length penalty $$\alpha = 0.6$$". The maximum output length is "input length + 50".
>
> **What it means:**
>
> Beam search keeps the 4 best partial sentences, not only one. At each step it extends each of them by every possible token, scores all the new candidates, and keeps the best 4 again. A choice that looks second best now can win two words later.
>
> The score of a sentence is the sum of the log-probabilities of its tokens. Each new token can only lower the sum, so longer sentences tend to score lower. The length penalty divides the score by $$((5 + |Y|)/6)^{\alpha}$$, where $$|Y|$$ is the length, so that a good long sentence can beat a short one.

> [!DEFINITION] Beam search
> A search that keeps the $$k$$ best partial outputs at every step (the beam). With $$k = 1$$ it is greedy decoding. The paper uses $$k = 4$$.

Our `beam_search` in `model.py` is a simple version of this for one sentence, with the paper's beam of 4 and α of 0.6. It differs in three details. It writes at most 64 tokens, it counts the start token in the length, and it stops when four sentences are finished. Such choices can change the result. On two of our sentences:

```text
== 5. Our beam search (beam 4, length penalty alpha 0.6, as in §6.1)
EN    The weather is nice today, so we will walk to the station.
beam  Das Wetter ist heute schön, also gehen wir zum Bahnhof.
EN    I have read this book twice.
beam  Ich habe dieses Buch zweimal gelesen.
```

For the short sentence, beam search finds the greedy answer again. For the long one, it finds a different sentence: "also gehen wir zum Bahnhof" ("so we go to the station") in place of "so dass wir zum Bahnhof gehen" ("so that we go to the station"). The beam version is closer to the English meaning. One example proves nothing about quality, but it shows that the two searches can disagree.

> [!TIP] Try it yourself
> The released model starts every output with its padding token. What would go wrong if our decoder also hid padding in the target?
>
> <details><summary>Show the answer</summary>
>
> It would hide the start token. The first position would have nothing that it may look at, and the later positions would miss the start signal too.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Every tensor has a partner.** We copied 254 of the 259. The other five are the shared table again and the fixed positions.
> - **The numbers agree:** encoder outputs to $$1.9 \times 10^{-6}$$ and logits to $$2.7 \times 10^{-5}$$.
> - **All five translations are identical,** with the wrong "Achtung" for "attention" too.
> - **Greedy and beam search can disagree.** On one of our two test sentences they did.

## Check yourself

<details><summary>Why does this test say more than the tests of single layers?</summary>

It runs all blocks together, with trained weights. An error between the blocks would show.

</details>

<details><summary>What does the test not prove?</summary>

That our code can learn. It checks the forward pass only, and only with these settings and sentences.

</details>

<details><summary>Why do the two parameter counts differ by 524,288?</summary>

Marian stores two tables of positions, $$2 \times 512 \times 512$$ numbers. Our code computes them.

</details>

**Next:** the last proof: [our code learns something from nothing](tr-train-a-small-transformer.md).

## The paper and the code

`tx_part7_marian.py` runs the comparison. The loader is `scratch/load_marian.py`.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §6.1 · [the released model](https://huggingface.co/Helsinki-NLP/opus-mt-en-de) · [our scripts and the package](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

<!--PAGE
slug: tr-train-a-small-transformer
title: "Train Your Own Small Transformer"
description: "In about four minutes on a laptop, our code learns to turn 1965-05-10 into 10 May 1965. We read the loop line by line, watch the loss hit its floor and see where each head looks."
covers: "§5.3, §5.4 and the appendix, on a small task"
-->

Show a child a few hundred dates in two forms, `1965-05-10` and `10 May 1965`, and never explain the rule. At some point the child can do it. Now try the same with an empty network.

[Our own Transformer](tr-layers-and-the-whole-model.md) starts with random weights and sees only pairs of dates. To succeed, it must turn two digits into a month name, move the day to the front and drop a zero. This page trains it, tests it on 2,000 dates that it never saw, and then asks where its **attention** looked.

## Training a small Transformer

Matching a trained model is strong evidence that our forward pass is right. It does not show that our code can learn. For that we train a model from random weights.

The task must show attention at work and run on a laptop. We chose dates. The input is an ISO date such as `1965-05-10`, and the output is the same date for people: `10 May 1965`.

| Input | Output |
|---|---|
| `1965-05-10` | `10 May 1965` |
| `1963-09-01` | `1 September 1963` |

The task is small but not trivial. The day, the month and the year change places, so each output character must find the right input character. The two month digits must become a word. The day loses its leading zero, so outputs have different lengths. There are 73,049 dates from 1900 to 2099; we keep 2,000 aside for testing and never train on them.

{{FIG:sk7_date|In short: why this task is a good test for attention. Each output part must find its place in the input.}}

Both sides use characters as tokens, from one shared vocabulary of 41 tokens. It holds three special tokens (pad, start, end), the digits, the dash, the space and the letters of the month names. The model is the paper's design at a smaller size: $$d_{\text{model}} = 128$$, 4 heads, $$d_{ff} = 512$$, 2 encoder and 2 decoder layers, dropout 0.1. It has 930,944 parameters, and the file is 3.8 MB.

### The training loop, line by line

Here is the core of `train_toy.py`. Everything in it comes from our own `model.py` and from the paper.

```python
def make_batch(dates):
    src = pad_batch([encode_src(iso(d)) for d in dates])      # (b, 11): 10 characters + </s>
    tgt = pad_batch([encode_tgt(human(d)) for d in dates])    # (b, t+1): <s> ... </s>
    return src, tgt


def lrate(step):
    """Eq. 3: lrate = d_model^-0.5 * min(step^-0.5, step * warmup_steps^-1.5). Step counts from 1."""
    step = max(step, 1)
    return cfg.d_model ** -0.5 * min(step ** -0.5, step * WARMUP ** -1.5)
```

```python
    # Adam with the paper's settings (§5.3): beta1 = 0.9, beta2 = 0.98, eps = 1e-9. lr=1 so LambdaLR gives Eq. 3.
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: lrate(i + 1))

    log, snapshots, t0 = [], {}, time.time()
    for step in range(1, STEPS + 1):
        model.train()                                          # dropout on
        src, tgt = make_batch(random.sample(train_dates, BATCH))
        dec_in = tgt[:, :-1]                                   # "shifted right": <s> 1 2   M a r c h ...
        labels = tgt[:, 1:]                                    # what must come next: 1 2   M a r c h ... </s>
        logits = model(src, dec_in)                            # (b, t, vocab): teacher forcing, all positions at once
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), labels.reshape(-1),
                               ignore_index=PAD, label_smoothing=SMOOTHING)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
```

**The batch.** Each step takes 128 random training dates. The source is the 10 characters plus an end token. The target is a start token, the characters, and an end token. Shorter targets get pad tokens on the right.

**Shifting the target right.** This is the "offset by one position" of §3.1. Take the target `<s> 1 0 ␣ M a y ... </s>`. The decoder input `dec_in` drops the last token, and the labels drop the first token:

| position | 0 | 1 | 2 | 3 | 4 | ... |
|---|---|---|---|---|---|---|
| decoder input | `<s>` | `1` | `0` | `␣` | `M` | ... |
| label (must predict) | `1` | `0` | `␣` | `M` | `a` | ... |

At each position, the label is the next character after the input. The causal mask inside `model.decode` makes sure that position 3 sees only `<s> 1 0 ␣`, so it cannot copy the `M` from the input.

> [!DEFINITION] Teacher forcing
> During training, the decoder reads the correct previous tokens, not its own guesses. All positions are then trained in one pass, in parallel. At test time there is no correct answer, so the model reads its own output, one token at a time.

**One forward pass for all positions.** `model(src, dec_in)` returns logits of shape (128, t, 41): one score for every vocabulary token, at every position of every date. Thanks to teacher forcing and the causal mask, this one call trains all positions at once. An RNN would need a loop over positions here.

**The loss.** `F.cross_entropy` compares the logits with the labels. `ignore_index=PAD` skips the padded positions, so the model is not graded on filler. `label_smoothing=0.1` is the paper's $$\epsilon_{ls}$$.

> [!PAPER] · §5.4
> [![Section 5.4, label smoothing: during training, label smoothing of value 0.1 is used; this hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score](/img/papers/transformer/p7-smoothing.png)](/img/papers/transformer/p7-smoothing.png)
>
> **What it says:** "we employed label smoothing of value $$\epsilon_{ls} = 0.1$$". "This hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score."
>
> **What it means:**
>
> Without smoothing, the target says "the right token has probability 1, every other token 0". With smoothing, the target moves 10% of the probability away from the right token and spreads it over the vocabulary. The model is never asked to be fully certain.
>
> This has a visible effect on the loss: it can never reach 0. The best the model can do is to match the smoothed target exactly, and that target has a fixed amount of uncertainty. Our training curve comes very close to this floor. [Another page](tr-dropout-and-label-smoothing.md#label-smoothing) works through label smoothing with a five-word example.

**The learning rate.** `lrate` is Equation 3 of the paper, word for word. PyTorch's `LambdaLR` multiplies the base rate by the function's value, so we set the base rate to 1.

> [!PAPER] · §5.3
> [![Section 5.3: the Adam optimizer with beta1 = 0.9, beta2 = 0.98 and epsilon = 10^-9, the learning rate formula of Equation 3, and warmup_steps = 4000](/img/papers/transformer/p7-eq3.png)](/img/papers/transformer/p7-eq3.png)
>
> **What it says:** Adam with "$$\beta_1 = 0.9$$, $$\beta_2 = 0.98$$ and $$\epsilon = 10^{-9}$$", and $$lrate = d_{\text{model}}^{-0.5} \cdot \min(step\_num^{-0.5}, step\_num \cdot warmup\_steps^{-1.5})$$, with "$$warmup\_steps = 4000$$".
>
> **What it means:**
>
> The rate climbs in a straight line for the first warm-up steps, then falls slowly, with one over the square root of the step. At the start, the weights are random and Adam's running averages are still poor, so large steps would be risky. The climb gives Adam time to settle.
>
> The two parts of the $$\min$$ are equal at the end of the warm-up. Before that the straight line is smaller; after it, the falling curve is smaller. So the peak is $$d_{\text{model}}^{-0.5} \cdot warmup\_steps^{-0.5}$$. [Another page](tr-adam-and-warm-up.md#the-warm-up-schedule) plots the curve for the paper's settings.

Our model is small and our run is short, so we use 400 warm-up steps in place of 4,000. With $$d_{\text{model}} = 128$$, the peak is $$128^{-0.5} \times 400^{-0.5} = 0.0884 \times 0.05 = 0.00442$$. The training log shows the rate for the next step, so at step 400 it prints $$128^{-0.5} \times 401^{-0.5}$$:

```text
{"step": 400, "loss": 0.7041, "token_acc": 0.9958, "lr": 0.004414, "seconds": 53.5}
```

**The update.** `zero_grad` clears the old gradients, `backward` computes new ones, and `opt.step` changes the weights. Then `sched.step` moves the learning rate to the next value of Equation 3. That is one training step. We run 3,000 of them.

## What the small model learned

The run took 249 seconds on a laptop CPU. Every 50 steps the script logs the loss and the token accuracy. That is the share of correct next tokens in the current training batch, when the model reads the correct earlier ones. Every 250 steps it also writes out 500 held-out dates alone, with greedy decoding, and counts the ones that are exactly right.

The second test is harder. At step 500, 99.5% of the single tokens are right, but 479 of the 500 whole dates, which is 95.8%.

```text
== 2. Training (3,000 steps of 128 dates, CPU)
step     1  loss 4.383  token accuracy 0.021  exact match on 500 test dates 0.000
step   100  loss 0.998  token accuracy 0.907
step   200  loss 0.715  token accuracy 0.995
step   300  loss 0.699  token accuracy 0.996
step   500  loss 0.704  token accuracy 0.995  exact match on 500 test dates 0.958
step  1000  loss 0.686  token accuracy 0.999  exact match on 500 test dates 1.000
step  2000  loss 0.685  token accuracy 0.999  exact match on 500 test dates 1.000
step  3000  loss 0.684  token accuracy 0.999  exact match on 500 test dates 1.000
training time: 249 s
uniform guess over 41 tokens: ln 41 = 3.714
smoothed target: right token 0.9024, each other token 0.00244
entropy terms: 0.0926 + 0.5869
lowest possible loss with label smoothing 0.1 and 41 classes: 0.680
Eq. 3 with d_model 128, warmup 400: 128^-0.5 = 0.0884, 400^-0.5 = 0.05, peak 0.00442
```

{{FIG:p7_loss|The training loss of the date model, with a logarithmic step axis. It falls from 4.38 to about 1.0 in 100 steps, then flattens just above 0.680, the lowest loss that label smoothing allows.}}

At step 1 the loss is 4.38, a little above $$\ln 41 = 3.714$$, the loss of a model that guesses uniformly over 41 tokens. By step 100 it is below 1, and from step 300 it stays near 0.70. It never goes below 0.68, and that is the label smoothing floor at work.

We can compute the floor. PyTorch spreads $$\epsilon = 0.1$$ over all 41 tokens, so the smoothed target gives the right token $$0.9 + 0.1/41 = 0.9024$$ and each other token $$0.1/41 = 0.00244$$. The lowest loss is the entropy of that target:

$$
-\left(0.9024 \ln 0.9024 + 40 \times 0.00244 \ln 0.00244\right) = 0.0926 + 0.5869 = 0.680
$$

(The script uses the unrounded numbers.) Our final loss is 0.684, and the lowest one in the log is 0.6814. So the model has matched the smoothed target almost exactly, and little is left to learn from this loss.

{{FIG:p7_exact|Exact match on 500 held-out dates, checked every 250 steps with greedy decoding. It reaches 1.00 by step 1,000, with a few short dips while the learning rate is still high.}}

The exact match is strict: one wrong character makes the whole date wrong. It reaches 0.896 at step 250 and 1.000 at step 1,000. Later it dips to 0.954 at step 1,250 (0.990 at 1,500) and to 0.978 at step 2,750. Each time it recovers. The learning rate is still above 0.0016 at the end, so each step still moves the weights a little.

### Right outputs, wrong outputs

At the end, the model writes all 2,000 held-out dates correctly. The first six:

```text
dates 1900 to 2099: 73,049; training 71,049, held out 2,000
held-out test dates (never seen in training): exact match 100.0% of 2,000
  1965-05-10  ->  10 May 1965
  1915-06-20  ->  20 June 1915
  1977-03-18  ->  18 March 1977
  1968-04-22  ->  22 April 1968
  1956-07-26  ->  26 July 1956
  1963-09-01  ->  1 September 1963
```

The early checkpoints show how it got there. We saved the outputs for the first three test dates at a few steps:

```text
early checkpoints, same first three test dates:
  step    1: 'OOOOOOOOOOOOOOOOOOOOOOOO'   'O'                    'OOOOOOOOOOOOOOOOOOOOOOOO'
  step  100: '10 May 1965'          '20 June 19555'        '18 March 1977'     
  step  200: '10 May 1965'          '20 June 1915'         '18 March 1977'     
  step  300: '10 May 1965'          '20 June 1915'         '18 March 1977'     
  step  500: '10 May 1965'          '20 June 1915'         '18 March 1977'     
  step 1000: '10 May 1965'          '20 June 1915'         '18 March 1977'     
```

At step 1 the random model writes only the letter `O`, twice up to the length limit. By step 100 it already knows the format, but it writes `19555` for the year 1915. That is two errors: a wrong digit, and one digit too many. By step 200 these three are right.

The most useful failures come from inputs unlike the training data:

```text
outside what it was trained on:
  2150-07-04  ->  4 July 1950
  1850-11-23  ->  23 November 1950
  2021-02-30  ->  30 February 2021
  2021-13-01  ->  1 March 2021
  0001-01-01  ->  1 January 2001
```

The model never saw a year outside 1900 to 2099, so it forces 2150 and 1850 into that range: both become 1950. It writes "30 February" without complaint, because it copies digits and never learned a calendar. For month 13 it writes "March", the month whose second digit is 3. And year 0001 becomes 2001. A model learns the patterns in its data, and nothing more.

### Where the model looks

Each output digit has one matching input digit, so attention should show this alignment. After training, each `MultiHeadAttention` keeps its last weights in `last_weights`. We feed the correct output with teacher forcing and read the cross-attention of both decoder layers, for all 4 heads.

{{FIG:p7_attn|Cross-attention in decoder layer 2 for 1965-05-10 to 10 May 1965. Rows are the output characters being predicted, columns are the input characters. Head 2 (left) sends each output digit to the input digit it copies. Head 3 (right) sends the first month letter to the month digit 5.}}

Head 2 of layer 2 draws the alignment of the task. To write the day `10` it looks at the last two digits of the input. To write the year `1965` it looks at the first four, in order. The date has two `1`s, at positions 0 and 8, and the head picks the right one each time. Head 3 does a different job: when the model must write `M`, it looks at the month digit `5`.

The letters after `M` are interesting. In all four heads, `a` looks mostly at a dash. March and May both go on with `a`, so the month digit is not needed yet. For the next letter it matters, because `r` means March and `y` means May. And there head 3 looks at the month digit `5` again, with a weight of 1.000, while the other three heads stay on a dash.

A look at a dash is probably a place to rest when a head needs nothing. But this is our reading. The weights show where a head looks, not what the model needs.

One example could be luck, so we measured it on all 2,000 held-out dates. For each head we count how often its strongest weight lands on the expected place:

```text
2,000 held-out dates: 11,408 digits, 2,000 first month letters, 10,433 other month letters.
A = digit: the strongest look is at the exact input digit it copies
B = first month letter: the strongest look is at a month digit
C = other month letters: the strongest look is at a dash or </s>
  decoder layer 1, head 0:  A   1.7%   B   2.5%   C  95.7%
  decoder layer 1, head 1:  A  29.9%   B   8.8%   C  68.0%
  decoder layer 1, head 2:  A   3.0%   B   0.0%   C  92.0%
  decoder layer 1, head 3:  A  12.3%   B  91.8%   C   9.5%
  decoder layer 2, head 0:  A  82.5%   B  16.6%   C  93.9%
  decoder layer 2, head 1:  A  82.2%   B  95.0%   C 100.0%
  decoder layer 2, head 2:  A  99.4%   B  25.6%   C 100.0%
  decoder layer 2, head 3:  A  70.8%   B 100.0%   C  67.9%
```

Layer 2, head 2 looks at the exact digit it copies 99.4% of the time. Layer 2, head 3 finds the month digits for the first month letter 100% of the time. Layer 1, head 3 already does so 91.8% of the time. Most heads of layer 1 do little cross-attention work: they look at a dash or the end token. The heads split the job without being told to. The paper's appendix reports the same kind of division of labour in its full-size model (see [Inside the heads](tr-inside-the-heads.md)).

## Run it yourself

The code needs Python, `torch`, and for the Marian part `transformers` and `sentencepiece`. Everything runs on a laptop CPU.

```bash
git clone https://github.com/ishwar6/ishwar-books
cd ishwar-books/code/papers/transformer/scratch
python train_toy.py           # trains the date model: about 4 minutes, writes toy.pt and toy_log.json
python load_marian.py         # downloads opus-mt-en-de once (about 300 MB) and translates two sentences
cd ..
python tx_part7.py            # each block against PyTorch's layers, and the parameter counts
python tx_part7_marian.py     # our model with Marian's weights against MarianMTModel
python tx_part7_toy.py        # outputs, failures and cross-attention of the date model
```

Every printed block of these four pages comes from these scripts, and the logs are saved in `code/papers/transformer/results/`. To try your own date, train first (that writes `toy.pt`), then go into the folder with `cd scratch`, start Python and run:

```python
import torch
from model import Config, Transformer, greedy_decode
from toy_task import encode_src, decode_ids, BOS, EOS

ck = torch.load('toy.pt')
model = Transformer(Config(**ck['config']))
model.load_state_dict(ck['state_dict'])
out = greedy_decode(model, torch.tensor([encode_src('2021-03-12')]), BOS, EOS, max_len=24)
print(decode_ids(out[0].tolist()))   # 12 March 2021
```

Some good next experiments:

- Train with `label_smoothing=0` and watch the loss go below 0.68.
- Set `n_heads=1` and look at the attention map again.
- Reverse the task and turn `12 March 2021` back into `2021-03-12`.

## What this code does not show

Our code is the paper's architecture, but not its full training system. We do not batch sentences by length, average checkpoints, or train for 100,000 steps on 8 GPUs. We never trained a full-size model, so we report no BLEU score of our own. The Marian weights come from a different training setup, with swish, biases and another vocabulary. Matching them tests our forward pass, not the paper's training recipe.

The date task is far easier than translation. Its input always has 10 characters, each date has one correct answer, and the model reaches 100% on held-out dates. A translation model never does that. The task shows that the code learns and that attention finds the alignment, which is all we ask of it.

> [!TIP] Try it yourself
> You train with label smoothing of 0.1 and a vocabulary of 2 tokens. What is the lowest possible loss?
>
> <details><summary>Show the answer</summary>
>
> The target is $$0.95$$ and $$0.05$$. The floor is $$-(0.95 \ln 0.95 + 0.05 \ln 0.05) = 0.0487 + 0.1498 = 0.199$$.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Shift the target by one place,** and one pass trains all the positions.
> - **A model of 930,944 weights learned the task** in 249 seconds on a CPU. It got all 2,000 new dates right.
> - **The loss stopped at 0.684,** just over the floor of 0.680 that label smoothing sets.
> - **One head looks at the digit that it copies** 99.4% of the time. Another finds the month digits every time.
> - **It learned patterns, not a calendar.** It writes "30 February" without complaint.

## Check yourself

<details><summary>The step-100 model writes "19555" for 1915. Which two errors does it make?</summary>

One digit is wrong (5 in place of 1), and there is one digit too many. At step 200 both are gone.

</details>

<details><summary>Why does 2150 become 1950?</summary>

The model never saw a year outside 1900 to 2099. It writes what its training dates look like.

</details>

<details><summary>Why do some heads look at a dash?</summary>

Probably they need nothing from the input at that moment and rest on a fixed place. The weights alone do not prove it.

</details>

**Next:** the whole story in about fifteen minutes: [the paper on one page](tr-the-whole-paper-on-one-page.md).

## The paper and the code

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [our scripts and the package](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)
