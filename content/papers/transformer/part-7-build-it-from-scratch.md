---
title: "Build It from Scratch: The Parts"
description: "Word vectors, positions, attention, heads and masks in our own Python, one small class for each box of the figure, and each one checked against PyTorch."
part: 7.1
covers: "§3.2, §3.4, §3.5 in code"
date: 2026-10-18
tags: [transformer, pytorch, from-scratch, attention, training, beam-search]
---

You can read ten books about bicycles and still not know if you can build one. So take the parts and build it.

These four pages do that with the **Transformer**, a model that turns one sequence of tokens into another, such as English into German. A token is a word or a piece of a word. One half, the encoder, turns the input into vectors. The other half, the decoder, reads those vectors and writes the output one token at a time.

 We write all of it ourselves, in about 300 lines of Python, and we test it in three steps. First, each block gives the same numbers as PyTorch's own version. Second, the weights of a released translator, copied into our code, give the same translations as the official library. Third, our code learns a task from nothing, on a laptop. This page builds the parts: vectors, positions, [attention](part-3-attention.md) and masks.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="Three proofs that the code is right: each block matches PyTorch, released weights give the same translations, and a small model learns."><text class="sk-t sk-b" x="300" y="30" font-size="22" text-anchor="middle">is our code right? three checks</text><path class="sk-f1" d="M26 56L182 56Q194 56 194 68L194 300Q194 312 182 312L26 312Q14 312 14 300L14 68Q14 56 26 56Z"/><path class="sk-l1" d="M23.8 54.6 C59.1 57.4, 88.5 57.1, 180.3 54.6 M25.4 55.8 C79.5 57.7, 135.7 57.7, 181.9 55.2 M182 56 C189.1 54.6, 193.7 59.7, 194.5 69.7 M182.7 56.6 C192.4 55.5, 194.5 59.7, 194.7 70.2 M194 69.6 C195.4 141.1, 195.9 211.3, 193.7 301.7 M193.4 68.1 C191.5 130.7, 192.6 191.9, 194.3 300.7 M194 300 C192.6 307.7, 189.1 311.9, 180.7 314.2 M195.3 300.6 C192.9 306.7, 187.5 313, 179.7 309.7 M182.2 311.5 C126.1 314, 66.5 312.3, 28.2 313.3 M181 313 C144.6 311.3, 106 311.7, 27 311.8 M26 312 C19.6 313.8, 16 307.5, 12.3 298.6 M27.5 310.3 C18.5 314.1, 13 309.1, 16.3 301.2 M13.6 301.4 C15.7 221.5, 15.3 147.5, 14.4 69.1 M13.6 299.1 C12 213.5, 12.4 128.5, 14.3 68.5 M14 68 C14.7 61.7, 18.5 54.4, 27.3 54 M14.8 69.6 C15.5 59.3, 18.8 56.8, 27.6 57.7 M26 56 C26 56, 26 56, 26 56 M26 56 C26 56, 26 56, 26 56"/><circle class="sk-f1" cx="104" cy="104" r="28"/><path class="sk-l1" d="M116.8 78.6 C121.8 81.1, 125.9 88, 128.2 93.5 C130.4 98.9, 131.6 105.7, 130.1 111.4 C128.5 117.1, 124 124.1, 118.9 127.7 C113.9 131.3, 105.6 133.7, 99.8 132.9 C94 132.1, 87.7 127.7, 84.1 123.1 C80.6 118.6, 79 111.9, 78.6 105.9 C78.2 99.9, 78.7 92.1, 81.8 87.3 C84.9 82.5, 90.7 77.8, 97.3 77.1 C103.8 76.4, 116.4 81, 121.1 83.1 C125.8 85.1, 125.6 89, 125.5 89.4 M111.3 77.2 C116.5 78.7, 121.9 84.6, 125.3 89.7 C128.8 94.9, 132.6 102.3, 131.8 108 C130.9 113.7, 124.7 119.8, 120.4 123.8 C116 127.9, 110.8 132, 105.5 132.2 C100.1 132.4, 92.5 129, 88.2 125.1 C83.9 121.2, 80.9 114.7, 79.7 108.8 C78.4 102.8, 78.4 94.4, 80.8 89.3 C83.3 84.1, 89.1 80, 94.3 78 C99.6 76, 109.4 77.7, 112.1 77.4 C114.9 77, 111.3 75.5, 110.9 75.8"/><text class="sk-t sk-b" x="104" y="112.84" font-size="26" text-anchor="middle">1</text><text class="sk-t sk-b" x="104" y="172" font-size="22" text-anchor="middle">each block</text><text class="sk-t" x="104" y="214" font-size="20" text-anchor="middle">our block =</text><text class="sk-t" x="104" y="240" font-size="20" text-anchor="middle">PyTorch's block</text><path class="sk-l3 sk-thick" d="M90.8 280.4 C93.5 280.8, 93.7 283.8, 99.8 288.5 M91.1 280.3 C94.2 283, 98 287, 99.8 289.3"/><path class="sk-l3 sk-thick" d="M97.7 288.4 C100.9 286.8, 105.9 281.9, 113.1 271.1 M99.8 288.4 C101.8 283.8, 105.7 279.9, 114.3 269.6"/><path class="sk-f2" d="M222 56L378 56Q390 56 390 68L390 300Q390 312 378 312L222 312Q210 312 210 300L210 68Q210 56 222 56Z"/><path class="sk-l2" d="M223.6 54.5 C253.7 56.4, 286.4 56.6, 377.2 56.3 M223 57 C259.6 55.5, 296.3 55.2, 377.6 56.3 M378 56 C387.1 57, 390.8 60.1, 392 70 M379.7 55.7 C384 57.3, 388.6 58.7, 392.5 67.1 M391 67.9 C388.5 121.7, 387.7 174.9, 391.6 301.6 M390.9 68.7 C392.1 132.8, 391.9 197.8, 389.4 299.3 M390 300 C387.9 310, 387.7 311.8, 377.2 312.9 M390.7 301 C388.3 308.1, 387.1 314.4, 379.4 312 M376.4 310.6 C335.4 315.7, 298.4 314.9, 224.2 310.8 M378.9 313 C317.7 313.1, 259 312.2, 221.3 312.3 M222 312 C213.4 310.5, 211.9 309.7, 208 300.9 M223.7 310.6 C216.2 310.9, 207.7 308.3, 207.8 301.8 M209.9 301.7 C209.6 211.9, 209.6 124.5, 211.7 67.1 M210.1 299.3 C211.1 251.9, 211.2 202.4, 210.7 67.7 M210 68 C208 59.5, 214.2 57.2, 221.5 57.2 M208.1 66.8 C210.9 59.6, 213.1 57.3, 222.3 53.7 M222 56 C222 56, 222 56, 222 56 M222 56 C222 56, 222 56, 222 56"/><circle class="sk-f2" cx="300" cy="104" r="28"/><path class="sk-l2" d="M310.7 80.6 C315.9 82.4, 321.8 86.9, 324.2 91.9 C326.6 97, 326.6 105.5, 325.1 111 C323.7 116.5, 320 121.5, 315.5 124.8 C311 128.1, 303.6 131, 298 130.7 C292.5 130.4, 286.3 126.9, 282.2 122.9 C278.2 118.9, 274.2 112.3, 273.6 106.5 C272.9 100.7, 275.1 92.6, 278.3 87.9 C281.4 83.2, 286.4 79.1, 292.4 78.1 C298.5 77.2, 310.6 81.2, 314.6 82.3 C318.7 83.4, 317 84.7, 316.6 84.9 M291.9 79 C297.1 76.9, 304.6 75.9, 309.7 78 C314.8 80.1, 319.8 86.7, 322.6 91.6 C325.4 96.4, 327.3 102, 326.4 107.2 C325.5 112.4, 321.2 118.9, 317.1 122.8 C313 126.8, 307.2 130.6, 301.8 130.7 C296.4 130.8, 289.4 127.3, 284.7 123.4 C280 119.5, 274.9 112.7, 273.5 107.6 C272.2 102.4, 273.7 97.2, 276.7 92.5 C279.7 87.8, 289.1 81.3, 291.6 79.2 C294.1 77.1, 291.8 79.4, 291.8 79.9"/><text class="sk-t sk-b" x="300" y="112.84" font-size="26" text-anchor="middle">2</text><text class="sk-t sk-b" x="300" y="172" font-size="22" text-anchor="middle">the whole</text><text class="sk-t" x="300" y="214" font-size="20" text-anchor="middle">real weights in,</text><text class="sk-t" x="300" y="240" font-size="20" text-anchor="middle">same German out</text><path class="sk-l3 sk-thick" d="M286.4 280.4 C288.5 281.1, 290.7 284.5, 296.4 289.5 M286.7 279.6 C289 282.9, 290.9 284.4, 295.6 288.7"/><path class="sk-l3 sk-thick" d="M293.1 288.2 C300.3 283, 299.8 282.9, 310 268.4 M295.2 289.6 C299.1 283.5, 305.1 277.6, 312.2 268.5"/><path class="sk-f3" d="M418 56L574 56Q586 56 586 68L586 300Q586 312 574 312L418 312Q406 312 406 300L406 68Q406 56 418 56Z"/><path class="sk-l3" d="M418.9 54.3 C448.3 59.6, 480 55.8, 574.1 58.1 M418.3 56 C468.6 55.2, 517.2 54.6, 573.2 55.2 M574 56 C580.7 55, 587.9 60.5, 585.2 66 M572.3 54.7 C580.7 54.1, 587.8 57.8, 585.2 69.1 M584.3 69.8 C586.8 148.6, 584.7 227.6, 585.8 301.6 M586.5 67.4 C587.5 135, 587.9 201.8, 586.4 299.7 M586 300 C587.5 307.9, 581.9 311.7, 573.7 311.7 M586.2 301.4 C583.6 309.5, 581.7 310.6, 574.1 314.2 M575 314.1 C517.9 309, 463.4 309.1, 420.1 312.8 M574.7 312.9 C524.2 312.6, 474.3 312.6, 417.9 312.8 M418 312 C411.5 311.5, 407.8 307.6, 408.1 298.9 M420 310.9 C408.9 312.8, 407.4 307.5, 404.4 302.5 M406.3 298.3 C407.3 248.7, 407.6 194.3, 405.2 68.8 M406.7 299.6 C406.8 242, 406.6 183.4, 405.2 68.8 M406 68 C405.6 61.7, 409.9 55.7, 420.1 56 M405.8 68.3 C406.4 60, 412.5 57.8, 417 54.7 M418 56 C418 56, 418 56, 418 56 M418 56 C418 56, 418 56, 418 56"/><circle class="sk-f3" cx="496" cy="104" r="28"/><path class="sk-l3" d="M506.7 77.6 C511.8 79.4, 517.6 86.1, 520.2 91.4 C522.8 96.7, 523.7 103.3, 522.3 109.2 C520.9 115.1, 516.7 122.8, 512 126.5 C507.3 130.3, 499.7 131.9, 494 131.6 C488.4 131.3, 482.1 128.8, 478.2 124.8 C474.3 120.7, 471.7 113.3, 470.8 107.3 C469.8 101.4, 469.8 93.8, 472.6 89 C475.4 84.2, 481.5 80, 487.6 78.4 C493.7 76.8, 504.9 78.4, 509.1 79.4 C513.3 80.5, 513 84, 512.8 84.5 M497.9 75.7 C503.2 75.9, 509.6 80.5, 514 84.5 C518.3 88.5, 523.3 94.2, 523.8 99.8 C524.2 105.5, 520.3 113.2, 516.7 118.5 C513.2 123.7, 507.9 130, 502.5 131.5 C497.1 133.1, 489.3 130.6, 484.5 127.8 C479.6 125.1, 476.2 120.5, 473.6 115.2 C471 109.9, 468.2 101.8, 469.1 96.1 C470.1 90.4, 475 84.3, 479.5 80.9 C484 77.6, 493.4 76.9, 496.3 76 C499.3 75.1, 497.4 74.9, 497.4 75.6"/><text class="sk-t sk-b" x="496" y="112.84" font-size="26" text-anchor="middle">3</text><text class="sk-t sk-b" x="496" y="172" font-size="22" text-anchor="middle">learning</text><text class="sk-t" x="496" y="214" font-size="20" text-anchor="middle">a small model</text><text class="sk-t" x="496" y="240" font-size="20" text-anchor="middle">learns dates</text><path class="sk-l3 sk-thick" d="M482.1 280.3 C483.7 281.7, 485.3 282.6, 490.3 287.9 M483.6 280.3 C485.7 283.2, 488.7 286.6, 491.3 289.3"/><path class="sk-l3 sk-thick" d="M492.8 288.1 C494.7 283.5, 497.5 279.5, 506.9 270.2 M490.5 288.5 C498.1 280.6, 503.9 272.7, 507.8 269.6"/></svg><figcaption>In short: the three checks of our code.</figcaption></figure>

## The package: Figure 1 as code {§3}

The code lives in one folder, [code/papers/transformer/scratch](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer/scratch). The main file, `model.py`, has one small class for each block of Figure 1. It uses only the basic parts of PyTorch: `nn.Linear`, `nn.Embedding`, `nn.LayerNorm` and `nn.Dropout`. It does not use `nn.MultiheadAttention` or `nn.Transformer`, because those would hide the parts we want to see.

> [!DEFINITION] PyTorch module
> A class that holds learned weights and has a `forward` function. You call the module like a function, and PyTorch runs `forward`. Modules can hold other modules, so a whole model is a tree of small modules.

<figure class="fig"><svg viewBox="0 0 760 440" role="img" aria-label="The classes of model.py arranged like Figure 1 of the paper. Left: TokenEmbedding, PositionalEncoding and N EncoderLayers, each with MultiHeadAttention and FeedForward wrapped in AddAndNorm, giving the memory. Right: the same embedding table, PositionalEncoding and N DecoderLayers with masked self-attention, cross-attention to the memory and FeedForward, then the generator tied to the embedding."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box" x="40.0" y="382.0" width="280.0" height="48.0" rx="8"/><text class="t-title" x="180.0" y="402.0" text-anchor="middle">TokenEmbedding × √d_model</text><text class="t-tick" x="180.0" y="420.0" text-anchor="middle">source ids → (b, n, d_model)</text><rect class="box" x="40.0" y="316.0" width="280.0" height="48.0" rx="8"/><text class="t-title" x="180.0" y="336.0" text-anchor="middle">PositionalEncoding</text><text class="t-tick" x="180.0" y="354.0" text-anchor="middle">+ fixed sinusoids (§3.5)</text><rect class="box-1" x="30.0" y="112.0" width="300.0" height="186.0" rx="10"/><text class="t-title" x="180.0" y="132.0" text-anchor="middle">EncoderLayer  × N</text><rect class="box" x="50.0" y="146.0" width="260.0" height="48.0" rx="8"/><text class="t-title" x="180.0" y="166.0" text-anchor="middle">MultiHeadAttention + AddAndNorm</text><text class="t-tick" x="180.0" y="184.0" text-anchor="middle">self-attention, padding mask</text><rect class="box" x="50.0" y="222.0" width="260.0" height="48.0" rx="8"/><text class="t-title" x="180.0" y="242.0" text-anchor="middle">FeedForward + AddAndNorm</text><text class="t-tick" x="180.0" y="260.0" text-anchor="middle">Eq. 2, each position alone</text><rect class="box" x="40.0" y="34.0" width="280.0" height="48.0" rx="8"/><text class="t-title" x="180.0" y="54.0" text-anchor="middle">memory</text><text class="t-tick" x="180.0" y="72.0" text-anchor="middle">encoder output (b, n, d_model)</text><rect class="box" x="420.0" y="382.0" width="300.0" height="48.0" rx="8"/><text class="t-title" x="570.0" y="402.0" text-anchor="middle">TokenEmbedding (the same table)</text><text class="t-tick" x="570.0" y="420.0" text-anchor="middle">target ids, shifted right</text><rect class="box" x="420.0" y="316.0" width="300.0" height="48.0" rx="8"/><text class="t-title" x="570.0" y="336.0" text-anchor="middle">PositionalEncoding</text><text class="t-tick" x="570.0" y="354.0" text-anchor="middle">+ fixed sinusoids</text><rect class="box-2" x="410.0" y="84.0" width="320.0" height="214.0" rx="10"/><text class="t-title" x="570.0" y="104.0" text-anchor="middle">DecoderLayer  × N</text><rect class="box" x="430.0" y="238.0" width="280.0" height="48.0" rx="8"/><text class="t-title" x="570.0" y="258.0" text-anchor="middle">masked self-attention + AddAndNorm</text><text class="t-tick" x="570.0" y="276.0" text-anchor="middle">causal mask</text><rect class="box" x="430.0" y="178.0" width="280.0" height="48.0" rx="8"/><text class="t-title" x="570.0" y="198.0" text-anchor="middle">cross-attention + AddAndNorm</text><text class="t-tick" x="570.0" y="216.0" text-anchor="middle">queries: decoder · keys, values: memory</text><rect class="box" x="430.0" y="118.0" width="280.0" height="48.0" rx="8"/><text class="t-title" x="570.0" y="138.0" text-anchor="middle">FeedForward + AddAndNorm</text><text class="t-tick" x="570.0" y="156.0" text-anchor="middle">Eq. 2</text><rect class="box" x="420.0" y="20.0" width="300.0" height="48.0" rx="8"/><text class="t-title" x="570.0" y="40.0" text-anchor="middle">generator: y · Eᵀ (+ bias)</text><text class="t-tick" x="570.0" y="58.0" text-anchor="middle">logits (b, t, vocab), tied to the embedding</text><line class="edge" x1="180.0" y1="382.0" x2="180.0" y2="366.0" marker-end="url(#ah)"/><line class="edge" x1="180.0" y1="316.0" x2="180.0" y2="300.0" marker-end="url(#ah)"/><line class="edge" x1="180.0" y1="112.0" x2="180.0" y2="84.0" marker-end="url(#ah)"/><line class="edge" x1="570.0" y1="382.0" x2="570.0" y2="366.0" marker-end="url(#ah)"/><line class="edge" x1="570.0" y1="316.0" x2="570.0" y2="300.0" marker-end="url(#ah)"/><line class="edge" x1="570.0" y1="84.0" x2="570.0" y2="70.0" marker-end="url(#ah)"/><line class="path" x1="320.0" y1="58.0" x2="428.0" y2="200.0" marker-end="url(#ah-on)"/></svg><figcaption>The classes of model.py, arranged like Figure 1 of the paper. The encoder (left) and the decoder (right) use the same embedding table, and the final layer reuses that table too.</figcaption></figure>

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

