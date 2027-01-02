---
title: "A Whole Encoder from Our Own Pieces"
description: "We stack our own functions into the six-layer encoder of a released translator and get its numbers back. Then we break one detail at a time and measure the damage."
part: 2.5
covers: "§3.1 (the full encoder), checked in code"
date: 2026-10-18
tags: [transformer, attention, architecture, positional-encoding, nlp]
---

You built every part of a clock, and now you put it together. Does it keep time? The only way to know is to hold it next to a clock that you trust.

Our clock is the **encoder** of the Transformer, the half that reads the sentence. Its parts are [the residual connection and the layer norm](tr-residual-connections-and-layer-norm.md), [the feed-forward network and the embedding](tr-feed-forward-and-embeddings.md) and [the positions](tr-word-order-from-sines.md). The trusted clock is a released English-to-German model. We use its trained weights in our own code, and every number must agree.

## One encoder layer from our own pieces

We have every block of the encoder except attention, and [the pages on attention](part-3-attention.md) explain it line by line. Here we only need a working version, so that we can build a full layer. The comments give the shapes for our 12 tokens:

```python
def self_attention(x, attn):
    """Method 1: softmax(Q K^T / sqrt(d_k)) V in h = 8 heads, then the output projection W_O."""
    B, n, _ = x.shape
    Q = x @ attn.q_proj.weight.T + attn.q_proj.bias              # (1, n, 512)
    K = x @ attn.k_proj.weight.T + attn.k_proj.bias              # (1, n, 512)
    V = x @ attn.v_proj.weight.T + attn.v_proj.bias              # (1, n, 512)
    Q = Q.view(B, n, h, d_k).transpose(1, 2)                     # (1, 8, n, 64): 8 heads of 64 numbers
    K = K.view(B, n, h, d_k).transpose(1, 2)
    V = V.view(B, n, h, d_k).transpose(1, 2)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)            # (1, 8, n, n): every token against every token
    weights = torch.softmax(scores, dim=-1)                      # each row adds up to 1
    heads = weights @ V                                          # (1, 8, n, 64)
    concat = heads.transpose(1, 2).reshape(B, n, d_model)        # (1, n, 512): the 8 heads side by side
    return concat @ attn.out_proj.weight.T + attn.out_proj.bias  # (1, n, 512)
```

Each token first gives three new vectors: a query (what it looks for), a key (what it offers) and a value (what it hands over). Each is made from all 512 numbers of the token.

The new idea for this page is the shape (1, 8, 12, 64). These new vectors are cut into 8 heads of 64 numbers, and each head computes its own 12 × 12 table of scores. [The page on heads](tr-multi-head-attention.md#multi-head-attention-from-scratch-line-by-line) goes through the code. At the end, the 8 heads are put side by side again, back to 512 numbers.

```text
== 5. multi-head self-attention (shapes; Part 3 explains the formula)
  x (1, 12, 512) -> Q, K, V (1, 12, 512) -> 8 heads (1, 8, 12, 64) -> scores (1, 8, 12, 12) -> output (1, 12, 512)
  max |ours - library attention| = 1.43e-06
```

Now the whole layer is two calls of [our residual wrapper](tr-residual-connections-and-layer-norm.md#the-residual-wrapper-in-code), `add_and_norm`, with our `layer_norm` and [our `ffn`](tr-feed-forward-and-embeddings.md#the-feed-forward-network-in-code). The first wraps attention, and the second wraps the feed-forward network. Each sub-layer has its own layer norm, with its own $$\gamma$$ and $$\beta$$:

```python
def encoder_layer(x, L):
    """One encoder layer from our own pieces, with the weights of the Marian layer L."""
    ln1 = lambda t: layer_norm(t, L.self_attn_layer_norm.weight, L.self_attn_layer_norm.bias)
    ln2 = lambda t: layer_norm(t, L.final_layer_norm.weight, L.final_layer_norm.bias)
    attn = lambda t: self_attention(t, L.self_attn)
    ff = lambda t: ffn(t, L.fc1.weight.T, L.fc1.bias, L.fc2.weight.T, L.fc2.bias, swish)
    x = add_and_norm(x, attn, ln1)        # sub-layer 1: tokens exchange information
    x = add_and_norm(x, ff, ln2)          # sub-layer 2: each token alone
    return x
```

A `lambda` is a small function without a name. `ln1` is "our layer norm with the first set of $$\gamma$$ and $$\beta$$", and so on. The last three lines are Figure 1's grey box: attention with Add & Norm, then feed-forward with Add & Norm.

```text
== 6. Add & Norm, and encoder layer 1 from our pieces
  x (1, 12, 512): norm of token 1 ("▁cat") 18.9; attention adds a change of norm 3.7
  x + Sublayer(x) (1, 12, 512); after the layer norm, norm 22.6 = sqrt(512) before gamma and beta
  our encoder layer (1, 12, 512); max |ours - Marian layer 1| = 1.91e-06
```

The first line puts numbers on the residual idea. The vector of "cat" has a length of 18.9, and attention adds a change of length 3.7. So the layer edits the vector, it does not replace it.

After the normalizing step, the length is 22.6, which is $$\sqrt{512}$$. A vector of 512 numbers with mean 0 and standard deviation 1 always has this length. The learned scale and shift then change it a little. Our full layer equals the Marian layer to $$2 \times 10^{-6}$$.

### The whole encoder

The encoder is our layer six times, each time with the weights of the next Marian layer. The input is [our embedding](tr-feed-forward-and-embeddings.md#the-embedding-and-the-output-layer-in-code) plus [our position table](tr-word-order-from-sines.md#the-position-encoding-in-code):

```python
with torch.no_grad():
    z = embed(ids, E) + PE_marian.float()            # (1, 12, 512)
    for i, L in enumerate(enc.layers, 1):
        z = encoder_layer(z, L)                       # six layers, each with its own weights
        log(f'  ours, after layer {i}: {tuple(z.shape)}; max |ours - library| = {diff(z, eo.hidden_states[i]):.2e}')
log(f'  encoder output z {tuple(z.shape)}; max |ours - library encoder| = {diff(z, eo.last_hidden_state):.2e}')
```

```text
== 7. the whole encoder: our layer six times, with the weights of each Marian layer
  ours, after layer 1: (1, 12, 512); max |ours - library| = 1.91e-06
  ours, after layer 2: (1, 12, 512); max |ours - library| = 2.03e-06
  ours, after layer 3: (1, 12, 512); max |ours - library| = 1.91e-06
  ours, after layer 4: (1, 12, 512); max |ours - library| = 2.15e-06
  ours, after layer 5: (1, 12, 512); max |ours - library| = 2.38e-06
  ours, after layer 6: (1, 12, 512); max |ours - library| = 1.43e-06
  encoder output z (1, 12, 512); max |ours - library encoder| = 1.43e-06
```

The difference stays near $$2 \times 10^{-6}$$ after every layer: it does not grow. So our six functions, about 50 lines in all, are the encoder of a released translation model. The only things that we took from the library are the trained numbers. [A later page](tr-layers-and-the-whole-model.md#the-whole-model) puts the whole model, encoder and decoder, into one file of this kind.

## What goes wrong when one detail is missing

A from-scratch model can run, give tensors of the right shape, and still be wrong. To show how much each detail matters, we break one detail at a time and run the whole encoder again:

```python
def encode(ids, scale=math.sqrt(d_model), pe=PE_marian.float(), use_pe=True):
    z = E[ids] * scale + (pe if use_pe else 0)
    for L in enc.layers:
        z = encoder_layer(z, L)
    return z
```

```text
== 9. the usual mistakes, measured on the encoder output z
  forget the sqrt(d_model) scale                 max difference   8.72, mean cosine with the right z 0.113
  positions in the paper order, not sines first  max difference   4.12, mean cosine with the right z 0.776
  no position encoding at all                    max difference   1.99, mean cosine with the right z 0.641
  the decoder reads our correct z and writes:  Die Katze saß auf der Matte, weil sie müde war.
  the decoder reads the unscaled z and writes: s s ow en s  in s ow s s , s  in s
```

The cosine compares each wrong vector with the right one: 1 would mean "same direction". Without the $$\sqrt{d_{\text{model}}}$$ scale, the mean cosine falls to 0.113: the vectors point in almost unrelated directions. The word vectors are a whisper next to the positions, as [the section on the scale](tr-feed-forward-and-embeddings.md) predicted, so the encoder mostly sees positions.

The last two lines give the same decoder both versions of $$z$$. From our correct $$z$$, it writes the correct German sentence. From the unscaled $$z$$, it writes nonsense. One missing multiplication breaks the translation completely.

The other two rows are smaller, but they are still bugs. The wrong order of sines and cosines gives a mean cosine of 0.776. Without positions, it is 0.641, and the model sees a bag of words. None of these bugs gives an error message. The safe test is the one that we use on all these pages: compare your numbers with a trusted model.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="Mean cosine with the right encoder output. Our encoder: 1. Wrong order of the waves: 0.776. No positions: 0.641. No scale on the words: 0.113."><text class="sk-t sk-b" x="300" y="28" font-size="22" text-anchor="middle">how close to the right output?</text><text class="sk-t" x="246" y="80" font-size="20" text-anchor="end">our encoder</text><path class="sk-f3" d="M264 50L514 50Q520 50 520 56L520 88Q520 94 514 94L264 94Q258 94 258 88L258 56Q258 50 264 50Z"/><path class="sk-l3 sk-hatch" d="M260.8 53.2 C260.8 53.2, 260.8 53.2, 260.8 53.2 M260.8 53.2 C260.8 53.2, 260.8 53.2, 260.8 53.2 M259.5 68.2 C266 63.1, 268.7 60.3, 274.2 53.1 M260.4 66.8 C264.5 63.5, 267.8 60.3, 272 53.4 M262.1 81.7 C271.5 71.6, 280.4 59.2, 285.6 53.6 M260.5 80.7 C266.8 72.3, 274.3 64.5, 285 52.8 M261.6 90.6 C273.9 80.6, 286.2 67.7, 295.5 51.1 M262.6 91.9 C273.2 79.5, 283.7 69.6, 297 52.4 M275.9 89.9 C283.1 81.1, 288.5 72.5, 308.3 54.4 M276.5 90.2 C288.1 78.4, 300.6 63.8, 308.7 53.5 M288.3 89.5 C295.7 81.1, 305.6 71.7, 318.4 52.6 M288 90.9 C298.7 77.5, 309.9 65.5, 320.6 54 M300 90.5 C308.1 78.3, 317.7 65.6, 331.8 51.7 M299.6 91.5 C307.8 82.1, 314.4 73.5, 331.7 52.4 M312.2 91.1 C316.3 82.1, 327.1 73.9, 343.1 55.1 M311 89.8 C320.3 80.7, 327.1 71.3, 344.9 53.9 M324.4 90.7 C329.9 81.3, 338.3 72.4, 356.7 51.9 M322.7 90.6 C335.5 77.5, 346.1 63.8, 357.5 52.5 M333.2 91.2 C347.1 81.8, 353.4 68.1, 366.9 51.1 M335.8 90.3 C343.5 82.1, 350.4 73.5, 369.4 52.9 M345.2 90.5 C357.3 78.5, 369.9 65, 380.6 51.7 M347.7 91.1 C358.5 78.6, 368.9 66.4, 379.3 54.4 M357.7 88.9 C372 76.5, 385 62.2, 392 55.1 M358.6 90.5 C370.8 75.6, 385.4 62, 391.8 53.3 M370.8 91.8 C378.5 82.6, 388.2 75.5, 405.9 52.4 M370.4 91.6 C382.4 77, 395.4 64.3, 403.7 53.1 M383 92.7 C394.2 78.9, 407.2 65.9, 417 54.7 M384.2 90.8 C389.6 82.2, 398.2 74.6, 415.5 53.3 M394.7 89.5 C408.8 76.8, 420.7 60.6, 428.1 54 M394.8 91 C404.9 80.5, 413.1 70, 427.6 53.6 M406.3 90.1 C415.9 82.5, 424.8 70.7, 439.4 52.6 M407.8 90.3 C417.6 78.6, 429.2 66.4, 440.2 52.8 M418 89.2 C427.7 81, 439.7 68, 453.6 54.9 M418.3 90 C427.8 81.5, 436.4 70.2, 451.9 54.2 M428.6 91.2 C444 75.6, 453.8 64.3, 463.9 53.6 M430.3 90.2 C439.1 82.4, 446 73.3, 464.6 54 M442.6 91.9 C452.6 77.3, 464.7 64.2, 477.3 52.2 M442.5 91.8 C452.3 79.4, 461.4 69.4, 476.2 54.1 M452.5 92.3 C461.9 83.3, 473.4 69.9, 489.6 50.9 M453.6 91.2 C463.4 80.8, 471.8 71.3, 487.9 52.3 M467 89.3 C479.6 77.5, 489.9 63.4, 498.6 52.5 M467 92.2 C477.3 77.8, 489.9 65.7, 500.1 52.3 M476.5 89.6 C486.6 83.8, 493 72.9, 512 50.8 M477.2 90.9 C486.8 82.2, 494.7 73.1, 510.8 51.9 M490.2 90.7 C495.2 84.4, 503.3 73.5, 515.7 60.4 M490.4 91.9 C499.5 78.1, 510.5 68.8, 516.8 59.3 M501.1 91.4 C505.9 89.8, 506.7 85.5, 518.8 75.1 M502.3 90.1 C506.9 85.7, 512.4 79.4, 516.9 72.6 M514.5 90.4 C515.6 90.1, 516.2 88.9, 517.7 87 M514.4 90.8 C515.4 89.5, 516.3 88.1, 517.5 86.8"/><path class="sk-l3" d="M264.8 51.5 C313.5 47.7, 365.4 48.5, 513.7 51 M263.8 49.2 C357.2 48.3, 449.1 49.6, 514.3 49.1 M514 50 C519.8 48.1, 520 50.7, 520.9 54.5 M513.8 50.4 C516.8 51.2, 518.8 52.7, 521.1 57.4 M520.3 54.1 C518.5 64.2, 519.9 71.8, 518 90 M520.3 56.3 C520.1 63.5, 519.4 69.1, 519 87.9 M520 88 C520.7 90, 516.6 96.1, 512.8 93.7 M521.1 86.5 C521.3 92.3, 517.7 94.1, 513.9 96 M512.9 94.3 C417 93.1, 319 94.6, 265.8 95.4 M514.5 94.8 C445.3 94.1, 374.8 93.7, 264 93.9 M264 94 C262.1 93.9, 260 89.9, 259.5 86.1 M262.3 92.4 C260.9 95.3, 257.9 92.9, 256.6 86.8 M256.6 86.5 C258 79.5, 258.8 68.6, 258.8 57.8 M258.2 87.5 C258 78.6, 257.3 70.2, 257.9 55.2 M258 56 C259.1 49.8, 261.6 49.1, 262.6 49.9 M259.2 56.9 C259.4 50.1, 259.1 48.4, 264 49.5 M264 50 C264 50, 264 50, 264 50 M264 50 C264 50, 264 50, 264 50"/><text class="sk-t sk-b" x="532" y="80" font-size="20" text-anchor="start">1</text><text class="sk-t" x="246" y="150" font-size="20" text-anchor="end">waves in the wrong order</text><path class="sk-f2" d="M264 120L455.312 120Q461.312 120 461.312 126L461.312 158Q461.312 164 455.312 164L264 164Q258 164 258 158L258 126Q258 120 264 120Z"/><path class="sk-l2 sk-hatch" d="M260.7 123.3 C260.7 123.3, 260.7 123.3, 260.7 123.3 M260.7 123.3 C260.7 123.3, 260.7 123.3, 260.7 123.3 M260.1 137 C266.7 132.7, 268.3 128.1, 272.7 124.9 M260.9 137.5 C265.5 131, 270.1 126.4, 273.6 123.9 M262.9 150.4 C265.5 146, 273.3 139.6, 287 124 M260.5 151.1 C266.8 143.2, 274.1 135.5, 285.2 122 M262.8 162.6 C272.4 152.4, 279.8 143.6, 295.7 122 M263.2 161.1 C269.7 153.2, 278.5 143.6, 296.3 121.8 M273.4 162.9 C287.9 146.7, 301.4 132.2, 309.8 121.3 M275.1 161.1 C284.9 152.7, 293.2 139.9, 307.9 122.3 M287.1 163.9 C295.2 154, 300.2 147, 322.1 123.1 M285.5 161.9 C297.8 149.6, 311.3 135.9, 321.2 122.6 M299.9 162.6 C309.9 151.1, 320.1 141.8, 330.2 125.2 M297.6 162.7 C305.9 152.9, 314.7 142, 333.3 124.2 M312.1 162.2 C316.7 152.8, 323.2 143.5, 344.5 122 M309.4 162.4 C318.7 152.6, 325.8 144.6, 344.9 123.3 M322.7 163.3 C334.8 147.4, 345.5 131.8, 355.4 123 M323.1 163.2 C334.1 150.1, 345 134.7, 356.1 123.8 M335.1 161.4 C349.7 146.8, 361.2 134.5, 367 122 M335.3 161.5 C346 149.3, 357.6 135.2, 368.9 122.5 M343.9 163.9 C359.9 148.9, 373.3 130.6, 381.4 121.2 M344.9 162.1 C357.6 149.6, 369 136.4, 379.7 122.8 M357.2 161.2 C370.5 149.6, 381.7 134.8, 393.8 121.3 M358.2 163.2 C364.9 154.1, 373.6 142.9, 392 124.1 M371.1 161.2 C381.7 147.2, 392.7 136, 401.9 124.3 M369.4 163.1 C381.1 151.3, 389.8 137.9, 403.2 122.6 M383.5 160.6 C392.4 151.9, 401.6 138.2, 415.3 122.8 M382.5 162.8 C389.5 153.5, 399.4 143.8, 416.5 122 M393.3 161.7 C407 146.9, 420.6 132.7, 429.8 125.1 M393.4 162.5 C401.8 154.5, 409 145.6, 427.3 123.4 M407.9 160.7 C419.9 147.2, 431.1 131.3, 440.3 123.4 M405.1 162.8 C412.8 153.6, 420.1 146.4, 440.7 123.5 M415.7 164.1 C431.3 151.9, 440.3 136.4, 451.6 121 M418.1 163.6 C428.9 148.3, 441.7 135.2, 453.2 122.9 M431 160.4 C437.7 151, 446.7 143, 463.2 125.5 M430.3 161.6 C439.3 150.2, 450.1 140.7, 461.5 126.7 M441.7 163.2 C445 155.7, 453 151.5, 460.7 138.7 M440.7 162.4 C445.8 158.4, 448.9 153.6, 460.2 138.9 M454 161.1 C455.1 159.6, 458.9 156.9, 460.9 152.1 M452.9 162.5 C455.7 159.2, 457.8 156.9, 461.7 153.1"/><path class="sk-l2" d="M262.4 119.6 C301 124.3, 341 123.2, 453.2 122.1 M264.6 119.6 C304.2 120.8, 345.5 121.1, 454.4 120.6 M455.3 120 C457.7 121.5, 461.9 123.1, 463 126.8 M453.4 119.9 C461 119.6, 461.7 119.7, 463.3 125.9 M462.2 125.2 C459.3 133.5, 462 146.3, 460.5 160 M461.4 126.6 C460.5 136.6, 462.4 147.5, 462 158.2 M461.3 158 C461.6 161.2, 461.4 166, 454.4 163 M462.2 156.7 C462.3 160.5, 458.3 162.2, 454.5 164.7 M455.2 166.1 C408.8 161.9, 365.7 161.9, 266.2 162.3 M454.7 165 C390.2 164.1, 323.2 164, 264.3 164.2 M264 164 C258.8 164.4, 259.9 161, 257.2 159.5 M264.6 162.5 C261.8 163.7, 259.8 162.5, 259.5 157.2 M258.9 158.8 C259.1 152.7, 257.9 142.8, 259.6 124.4 M257.4 158.8 C259.1 148.7, 258.2 138.7, 257 127 M258 126 C260 121, 259.2 120.5, 266.2 119.3 M260.1 125.5 C259.1 122.8, 260.8 118.7, 265.9 119.9 M264 120 C264 120, 264 120, 264 120 M264 120 C264 120, 264 120, 264 120"/><text class="sk-t sk-b" x="473.312" y="150" font-size="20" text-anchor="start">0.776</text><text class="sk-t" x="246" y="220" font-size="20" text-anchor="end">no positions</text><path class="sk-f2" d="M264 190L419.942 190Q425.942 190 425.942 196L425.942 228Q425.942 234 419.942 234L264 234Q258 234 258 228L258 196Q258 190 264 190Z"/><path class="sk-l2 sk-hatch" d="M261.3 192.7 C261.3 192.7, 261.3 192.7, 261.3 192.7 M261.3 192.7 C261.3 192.7, 261.3 192.7, 261.3 192.7 M260.7 205.9 C264.7 204.7, 266.7 197.1, 271.3 192.8 M261.5 206.2 C264.5 203.5, 268.1 198.3, 273.2 192.4 M259.2 219.1 C267.9 210.6, 275 204.7, 283.9 194.3 M260.5 221.4 C266.7 211.9, 273.9 204.3, 285.5 193.3 M266 232.3 C272.4 223.3, 278.9 214.8, 295.8 192.9 M263.5 230.2 C277.5 216.3, 288.6 202.1, 297.7 193.4 M276.5 230 C285.8 215.5, 300.2 203.4, 307 192.5 M275 230.5 C287.2 218.1, 299.8 202, 309.3 193.3 M288.5 230.9 C298.9 217, 313.7 201.1, 320.8 194.3 M287.7 232.1 C299.5 216.8, 309.8 204.9, 321.2 192 M298 231.7 C308.3 220.7, 318.6 211, 333.7 193.6 M300.3 230.9 C308.3 221.2, 316.7 210.8, 333.3 193 M310.3 230.2 C319.1 222.1, 325.3 212.3, 345.9 193.4 M310.4 232.1 C318 222.1, 324.8 214.1, 344.9 192.8 M323 229.2 C335.4 216.2, 345.4 206.7, 358.5 194.1 M323.3 231.3 C335.1 218.1, 345.7 206.2, 356.9 192.9 M334.5 229.4 C345.8 221.6, 350.8 210.4, 367 192.9 M334.5 230.5 C345.4 219.6, 352.2 210.6, 368.4 192.1 M345.1 229.8 C357.2 222, 363.6 212.2, 381.5 191.5 M346.9 232.3 C359.2 218.9, 368.5 205.9, 379.4 192 M359.2 230.5 C370.9 219.5, 379.6 209.4, 391.9 191.3 M358.3 230.8 C368.7 220.4, 379.9 208.8, 392.8 192 M369.6 232 C380 221.8, 389.3 210.7, 402.3 191.7 M371 231.6 C379.5 221.2, 385.3 212.4, 402.7 194.3 M382.1 229.8 C391.3 222.7, 400.4 209.3, 418 195.3 M383.3 231.7 C391.4 220.2, 401.8 209.2, 415.3 192.9 M393.9 231.7 C407.9 216.8, 416.3 203.2, 422.6 197.1 M394 231.6 C405.2 218.8, 415.9 208.6, 422.5 198.4 M407.2 229 C414.2 223.2, 419.5 217.8, 424.8 213 M406.6 230.9 C413.3 224.8, 417.6 219.1, 422.6 211 M419.3 231.4 C420.9 230.1, 421.8 226.6, 424.3 225 M418.4 231.5 C419.8 230.4, 420.8 228.4, 423.6 225.1"/><path class="sk-l2" d="M264.3 191.7 C293.2 191.1, 325.6 192.5, 420.5 188.6 M263.1 190.2 C304.3 190.5, 344 189.5, 420 190 M419.9 190 C423.4 190.5, 427 191.1, 424 194.8 M420.8 189.4 C423.4 188, 427.9 191.8, 423.8 194.3 M427.4 196.4 C424.2 207.2, 424 220.8, 426.2 229.9 M425.8 197 C426.5 203.4, 426.5 210.9, 426.1 228.4 M425.9 228 C425.8 232.4, 425.2 236, 419.2 232.4 M426.5 226.9 C426.6 233.7, 422.2 235.4, 418.5 233.3 M421.2 233.5 C377.2 235, 333.7 233.3, 266.2 233.3 M420.3 234.9 C385.7 233.9, 352 234.3, 264.6 234.4 M264 234 C259.9 234.9, 259.9 232.1, 259.2 228.4 M262.5 232.6 C257.6 232.1, 256.6 232.1, 257.2 227.5 M256.9 226.8 C259.3 215.1, 256.1 204.2, 255.9 195.4 M258.9 227.9 C257.2 218.8, 258.3 207.2, 258.4 196.5 M258 196 C256.4 192.1, 261.3 191.9, 265.3 188.7 M256.6 194 C258.8 190.4, 262.5 188.9, 262.7 190.4 M264 190 C264 190, 264 190, 264 190 M264 190 C264 190, 264 190, 264 190"/><text class="sk-t sk-b" x="437.942" y="220" font-size="20" text-anchor="start">0.641</text><text class="sk-t" x="246" y="290" font-size="20" text-anchor="end">no scale on the words</text><path class="sk-fbad" d="M264 260L281.606 260Q287.606 260 287.606 266L287.606 298Q287.606 304 281.606 304L264 304Q258 304 258 298L258 266Q258 260 264 260Z"/><path class="sk-lbad sk-hatch" d="M261.2 262.8 C261.2 262.8, 261.2 262.8, 261.2 262.8 M261.2 262.8 C261.2 262.8, 261.2 262.8, 261.2 262.8 M261.3 278.8 C263.2 272.5, 265.8 269.7, 274.5 264 M260 277 C263.3 273.5, 266 269.4, 273.5 262.1 M260 292.2 C271 280.2, 277.4 274.9, 285.3 264.7 M260.5 289.5 C266.7 282.9, 273.7 275.4, 283.5 262.5 M263.4 299.1 C269.3 292.6, 277.7 285.6, 284.1 277.4 M264.7 300.8 C270.7 293.7, 276.4 286.4, 285.2 276.4 M275.5 301.3 C279.8 297.3, 282.6 293, 285 290.7 M275.2 300.2 C278.9 298.5, 280.5 294.9, 284.9 289.5"/><path class="sk-lbad" d="M262.1 259.5 C269 258.4, 269.3 261.8, 280.5 259.5 M263.9 260.7 C268.4 260.6, 274.7 260.6, 282.5 259.6 M281.6 260 C286 259.5, 289.3 263.5, 286.4 267.2 M280.8 259 C287.9 261.5, 286.1 263.8, 286.4 267.9 M289.7 267.6 C286.2 274.5, 287.4 278.1, 289 299.9 M287.2 265.1 C287.2 276.6, 287.6 287.2, 287.3 298.7 M287.6 298 C287.1 303.5, 285.9 306, 281.1 306.2 M287.9 297.1 C287.9 301.9, 283.2 303.6, 279.5 301.9 M279.9 305.1 C275.7 303.3, 269.2 304.2, 265.9 304.3 M280.8 304.8 C276.4 305, 271.9 303.8, 264.8 304.6 M264 304 C261 305.5, 259.8 303.2, 256.9 297.4 M264.8 302.8 C258.5 305.6, 258.5 301.7, 260.1 297.8 M259.3 299.2 C260.4 288.3, 259.6 282.8, 256.7 266.4 M258.1 296.9 C258.3 286.7, 257.1 275.7, 257.5 266.1 M258 266 C257.2 263.2, 258.9 259, 264.4 258.1 M257.4 267 C258.5 263.1, 259.1 259.2, 264.6 260.9 M264 260 C264 260, 264 260, 264 260 M264 260 C264 260, 264 260, 264 260"/><text class="sk-t sk-b" x="299.606" y="290" font-size="20" text-anchor="start">0.113</text></svg><figcaption>In short: how close each broken encoder stays to the right one. A cosine of 1 means the same direction, and 0 means a right angle.</figcaption></figure>

## What our model cannot show

MarianMT has the paper's shapes and the paper's order of operations, and it shares one table across its three jobs. But it is not the paper's model. It was trained on other data, with a larger vocabulary, and it uses swish where the paper uses ReLU. Its weights tell us how the design works; they do not tell us what the paper's own weights looked like. We report no translation scores of our own.

<figure><img src="/img/papers/transformer/part2-run.png" alt="Terminal output of tx_part2.py: the configuration and weight counts, the translation of one sentence, the shapes through the encoder, layer 1 rebuilt by hand, the feed-forward and shared-table checks, and the position encoding table" loading="lazy" /><figcaption>The first part of the output of tx_part2.py, as it ran for this article.</figcaption></figure>

> [!TIP] Try it yourself
> You build the same encoder, and your output differs from the library by 0.0037 after the first layer norm. Is it rounding?
>
> <details><summary>Show the answer</summary>
>
> No. Rounding in 32-bit numbers is near 0.000001 here. A gap of that size is a bug. One suspect is the variance with $$d - 1$$ in place of $$d$$. In our test on the input of the layer, it gave a gap of this size.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Our pieces are the real encoder.** After six layers, our output and the library's differ by less than 0.000003.
> - **A layer edits its vectors.** Attention changed the vector of "cat" by 3.7, and the vector has a length of 18.9.
> - **Small details are not optional.** Without the scale of 22.63 on the word vectors, the decoder wrote nonsense.
> - **None of these bugs gives an error message.** Compare your numbers with a model that you trust.

## Check yourself

<details><summary>Why does the whole encoder need so little code?</summary>

The six layers have one design. The same function runs six times, each time with other weights.

</details>

<details><summary>Without positions, the mean cosine with the right output was 0.641. What does the encoder see then?</summary>

A bag of words. It knows which words are there, but not in which order.

</details>

<details><summary>Why can this test not tell us how well the paper's own model translates?</summary>

The weights come from another model, with other training data. We check the design, not the score.

</details>

**Next:** the one block that we have only used so far: [attention itself](part-3-attention.md).

## The paper and the code

`python tx_part2_scratch.py` runs every block of these pages against the library, then the full encoder and the broken versions. It needs `torch`, `transformers` and `sentencepiece`, and a CPU is enough.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [the released model](https://huggingface.co/Helsinki-NLP/opus-mt-en-de) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)
