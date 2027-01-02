---
title: "From Blocks to the Whole Model"
description: "A feed-forward network, one line for Add and Norm, two kinds of layers and a shared table: the rest of the Transformer in code, each piece against PyTorch, and a count of its weights."
part: 7.2
covers: "§3.1, §3.3, §3.4 in code"
date: 2026-10-18
tags: [transformer, pytorch, from-scratch, attention, training, beam-search]
---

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

