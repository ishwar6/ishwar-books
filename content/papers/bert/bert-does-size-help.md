---
title: "Does a Larger BERT Help a Small Task?"
description: "Table 6 of the BERT paper: six sizes from 45.7 to 335.1 million parameters, how to count them, what perplexity means by hand and on real text, and why a large model can help with 3,600 examples."
part: 5.3
covers: "§5.2, Table 6"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

You have 3,600 pairs of sentences with labels. Will you train a model with 45 million weights or with 335 million? With so few examples, a large model can learn them by heart. Many people in 2018 would have taken the small one.

The paper trained six sizes of BERT and measured each on three tasks. This page reads that table, counts the weights that the paper does not print, and explains the one new column: perplexity.

## Effect of model size {§5.2}

> [!PAPER] · §5.2
> [![Section 5.2: we trained BERT models with a differing number of layers, hidden units and attention heads, otherwise using the same hyperparameters and training procedure. Table 6 reports the average Dev Set accuracy from 5 random restarts of fine-tuning. Larger models lead to a strict accuracy improvement across all four datasets, even for MRPC which only has 3,600 labeled training examples](/img/papers/bert/p5-size-intro.png)](/img/papers/bert/p5-size-intro.png)
>
> **What it says:** several BERT models with different numbers of layers, hidden sizes and heads, all trained the same way. Table 6 reports "the average Dev Set accuracy from 5 random restarts of fine-tuning". "Larger models lead to a strict accuracy improvement", "even for MRPC which only has 3,600 labeled training examples".
>
> **What it means:**
>
> In 2018, many people expected a huge model to overfit a tiny dataset. Think of a student who memorises the answers to 3,600 practice questions and then fails the real exam. That is overfitting.
>
> Here bigger was better even on MRPC, the smallest task. The average over 5 restarts matters: small datasets give noisy scores, and the average makes the trend easier to trust.

> [!DEFINITION] Random restarts
> Fine-tuning the same pre-trained model several times with different random choices. These are the order of the examples and the starting values of the new layer. Results vary a little between restarts, so averaging 5 of them gives a steadier number.

> [!DEFINITION] Overfitting
> When a model memorises its training examples instead of learning the general pattern, so it does well on training data but badly on new data. Big models with few examples are the classic risk.

A small inconsistency: the text says "all four datasets", but Table 6 shows three tasks (MNLI-m, MRPC, SST-2). The paper does not say what the fourth one is.

The three tasks are short to explain. **MNLI-m** asks if one sentence follows from another, contradicts it, or neither. **MRPC** asks if two sentences mean the same. **SST-2** asks if a sentence from a film review is positive or negative.

> [!PAPER] · §5.2, Table 6
> [![Table 6: ablation over BERT model size. Columns: number of layers, hidden size, number of attention heads, masked LM perplexity of held-out training data, and Dev accuracy on MNLI-m, MRPC and SST-2. Rows: 3, 768, 12, 5.84, 77.9, 79.8, 88.4. 6, 768, 3, 5.24, 80.6, 82.2, 90.7. 6, 768, 12, 4.68, 81.9, 84.8, 91.3. 12, 768, 12, 3.99, 84.4, 86.7, 92.9. 12, 1024, 16, 3.54, 85.7, 86.9, 93.3. 24, 1024, 16, 3.23, 86.6, 87.8, 93.7](/img/papers/bert/p5-table6.png)](/img/papers/bert/p5-table6.png)
>
> **What it says:** six model sizes. For each: #L (layers), #H (hidden size), #A (attention heads), "LM (ppl)", "the masked LM perplexity of held-out training data", and Dev accuracy on three tasks.
>
> **What it means:**
>
> Read the table from top to bottom: the models grow in layers, width or heads. Every column improves as you go down. Perplexity falls, and all three accuracies rise.
>
> The fourth row (12, 768, 12) is BERT-base and the last (24, 1024, 16) is BERT-large. The perplexity column measures how well each model fills in the blanks; we explain it next.

L is the number of layers, H the hidden size and A the number of heads. The new column is perplexity.

> [!DEFINITION] Perplexity (ppl)
> A measure of how surprised a language model is by real text. A perplexity of 4 means the model is, on average, as unsure as if it were choosing between 4 equally likely words. Lower is better; a perfect model would have perplexity 1.

For a masked LM, the perplexity is computed over the positions the model has to predict:

$$
\text{ppl} = \exp\!\left( -\frac{1}{N} \sum_{i=1}^{N} \log p(x_i \mid \text{context}) \right)
$$

where:

- $$N$$ is the number of predicted (masked) positions;
- $$x_i$$ is the true token at the $$i$$-th predicted position;
- $$p(x_i \mid \text{context})$$ is the probability the model gave to that true token, from its softmax over the vocabulary;
- $$\log$$ is the natural logarithm, and the minus sign makes the sum positive: the inside of the bracket is the average **cross-entropy** loss;
- $$\exp$$ ("e to the power of") undoes the logarithm, and turns an average loss into "equally likely choices".

So BERT-base's 3.99 means: on text held out from the training data, it is about as unsure as a choice between 4 words. That is the average over the masked tokens.

### How many parameters is each row?

Where the per-layer term $$12H^2 + 13H$$ comes from, piece by piece (all for one layer with hidden size $$H$$ and feed-forward size $$4H$$):

| Part | Matrices | Biases and LayerNorms | Count |
|---|---|---|---|
| Q, K, V, O projections | $$4 \times H \times H$$ | $$4H$$ | $$4H^2 + 4H$$ |
| Feed-forward | $$H \times 4H + 4H \times H$$ | $$4H + H$$ | $$8H^2 + 5H$$ |
| Two LayerNorms | | $$2 \times 2H$$ | $$4H$$ |
| **One layer** | | | $$12H^2 + 13H$$ |

For $$H = 768$$: $$12 \times 768^2 + 13 \times 768 = 7{,}077{,}888 + 9{,}984 = 7{,}087{,}872$$ parameters per layer.

<figure class="fig"><svg viewBox="0 0 760 288" role="img" aria-label="Stacked bars for the six model sizes of Table 6: embeddings, attention, feed-forward, and the small LayerNorm and pooler terms. The feed-forward networks are always two thirds of the layer parameters; the embeddings are a large share only in small models."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="14.0" y="22.0" text-anchor="start">Where the parameters of each Table 6 model live (counted, term by term)</text><rect class="s1" x="14" y="34" width="12" height="12" rx="2"/><text class="t-note" x="32.0" y="44.0" text-anchor="start">embeddings</text><rect class="s2" x="174" y="34" width="12" height="12" rx="2"/><text class="t-note" x="192.0" y="44.0" text-anchor="start">attention</text><rect class="s3" x="334" y="34" width="12" height="12" rx="2"/><text class="t-note" x="352.0" y="44.0" text-anchor="start">feed-forward</text><rect class="s4" x="494" y="34" width="12" height="12" rx="2"/><text class="t-note" x="512.0" y="44.0" text-anchor="start">LayerNorm + pooler</text><text class="t-tick" x="140.0" y="75.0" text-anchor="end">L=3, H=768, A=12</text><g class="mark"><title>embeddings: 23,837,184</title><rect class="s1" x="150.0" y="62" width="33.4" height="20"/></g><g class="mark"><title>attention: 7,087,104</title><rect class="s2" x="183.4" y="62" width="9.9" height="20"/></g><g class="mark"><title>feed-forward: 14,167,296</title><rect class="s3" x="193.4" y="62" width="19.9" height="20"/></g><g class="mark"><title>LayerNorm + pooler: 599,808</title><rect class="s4" x="213.2" y="62" width="1.5" height="20"/></g><text class="t-val" x="222.1" y="76.0" text-anchor="start">45.7M</text><text class="t-tick" x="140.0" y="109.0" text-anchor="end">L=6, H=768, A=3</text><g class="mark"><title>embeddings: 23,837,184</title><rect class="s1" x="150.0" y="96" width="33.4" height="20"/></g><g class="mark"><title>attention: 14,174,208</title><rect class="s2" x="183.4" y="96" width="19.9" height="20"/></g><g class="mark"><title>feed-forward: 28,334,592</title><rect class="s3" x="203.3" y="96" width="39.7" height="20"/></g><g class="mark"><title>LayerNorm + pooler: 609,024</title><rect class="s4" x="243.0" y="96" width="1.5" height="20"/></g><text class="t-val" x="251.9" y="110.0" text-anchor="start">67.0M</text><text class="t-tick" x="140.0" y="143.0" text-anchor="end">L=6, H=768, A=12</text><g class="mark"><title>embeddings: 23,837,184</title><rect class="s1" x="150.0" y="130" width="33.4" height="20"/></g><g class="mark"><title>attention: 14,174,208</title><rect class="s2" x="183.4" y="130" width="19.9" height="20"/></g><g class="mark"><title>feed-forward: 28,334,592</title><rect class="s3" x="203.3" y="130" width="39.7" height="20"/></g><g class="mark"><title>LayerNorm + pooler: 609,024</title><rect class="s4" x="243.0" y="130" width="1.5" height="20"/></g><text class="t-val" x="251.9" y="144.0" text-anchor="start">67.0M</text><text class="t-tick" x="140.0" y="177.0" text-anchor="end">L=12, H=768, A=12</text><g class="mark"><title>embeddings: 23,837,184</title><rect class="s1" x="150.0" y="164" width="33.4" height="20"/></g><g class="mark"><title>attention: 28,348,416</title><rect class="s2" x="183.4" y="164" width="39.8" height="20"/></g><g class="mark"><title>feed-forward: 56,669,184</title><rect class="s3" x="223.2" y="164" width="79.5" height="20"/></g><g class="mark"><title>LayerNorm + pooler: 627,456</title><rect class="s4" x="302.7" y="164" width="1.5" height="20"/></g><text class="t-val" x="311.5" y="178.0" text-anchor="start">109.5M</text><text class="t-tick" x="140.0" y="211.0" text-anchor="end">L=12, H=1024, A=16</text><g class="mark"><title>embeddings: 31,782,912</title><rect class="s1" x="150.0" y="198" width="44.6" height="20"/></g><g class="mark"><title>attention: 50,380,800</title><rect class="s2" x="194.6" y="198" width="70.7" height="20"/></g><g class="mark"><title>feed-forward: 100,724,736</title><rect class="s3" x="265.2" y="198" width="141.3" height="20"/></g><g class="mark"><title>LayerNorm + pooler: 1,098,752</title><rect class="s4" x="406.5" y="198" width="1.5" height="20"/></g><text class="t-val" x="416.0" y="212.0" text-anchor="start">184.0M</text><text class="t-tick" x="140.0" y="245.0" text-anchor="end">L=24, H=1024, A=16</text><g class="mark"><title>embeddings: 31,782,912</title><rect class="s1" x="150.0" y="232" width="44.6" height="20"/></g><g class="mark"><title>attention: 100,761,600</title><rect class="s2" x="194.6" y="232" width="141.3" height="20"/></g><g class="mark"><title>feed-forward: 201,449,472</title><rect class="s3" x="335.9" y="232" width="282.5" height="20"/></g><g class="mark"><title>LayerNorm + pooler: 1,147,904</title><rect class="s4" x="618.4" y="232" width="1.6" height="20"/></g><text class="t-val" x="628.0" y="246.0" text-anchor="start">335.1M</text><text class="t-muted" x="14.0" y="276.0" text-anchor="start">Each layer adds 12H² + 13H numbers: 7.09M at H = 768, 12.60M at H = 1024. The embedding tables do not grow with L.</text></svg><figcaption>Where the parameters of each Table 6 model live. Blue: embeddings (23.8M or 31.8M, fixed by H, not by L). Orange: attention. Green: feed-forward. The embedding tables do not grow with L, so in the 3-layer model they are half of everything.</figcaption></figure>

The paper gives parameter counts only for BERT-base and BERT-large. We built every model of Table 6 with the Hugging Face `BertConfig`: 30,522 tokens, 512 positions and a feed-forward size of 4H. PyTorch's `meta` device creates only the shapes and needs no memory. Then we counted:

```python
import torch
from transformers import BertConfig, BertModel

for L, H, A in [(3, 768, 12), (6, 768, 3), (6, 768, 12), (12, 768, 12), (12, 1024, 16), (24, 1024, 16)]:
    cfg = BertConfig(vocab_size=30522, hidden_size=H, num_hidden_layers=L, num_attention_heads=A,
                     intermediate_size=4 * H, max_position_embeddings=512, type_vocab_size=2)
    with torch.device("meta"):              # shapes only, no memory
        model = BertModel(cfg)
    print(L, H, A, sum(p.numel() for p in model.parameters()))
```

```text
 #L    #H  #A        params       formula  embeddings   ppl  MNLI-m  MRPC  SST-2
  3   768  12    45,691,392    45,691,392  23,837,184  5.84    77.9  79.8   88.4
  6   768   3    66,955,008    66,955,008  23,837,184  5.24    80.6  82.2   90.7
  6   768  12    66,955,008    66,955,008  23,837,184  4.68    81.9  84.8   91.3
 12   768  12   109,482,240   109,482,240  23,837,184  3.99    84.4  86.7   92.9
 12  1024  16   183,987,200   183,987,200  31,782,912  3.54    85.7  86.9   93.3
 24  1024  16   335,141,888   335,141,888  31,782,912  3.23    86.6  87.8   93.7
```

The "formula" column is the count by hand (embeddings, plus $$12H^2 + 13H$$ per layer, plus the $$H \times H$$ pooler). It matches the real model in every row. Three things stand out:

- **BERT-base is 109.5M** and **BERT-large is 335.1M** parameters, counted this way. The paper rounds them to "110M" and "340M". ([Inside one layer](bert-inside-one-layer.md#where-110-million-comes-from) discusses the 340M.)
- **The two 6-layer models have exactly the same number of parameters** (66,955,008). Yet 12 heads beat 3 heads on all three tasks: 81.9 against 80.6 on MNLI-m. The number of heads only changes how the same $$H \times H$$ matrices are split up, not how many numbers they hold.
- **The embeddings are a big share of small models.** In the 3-layer model, 23.8M of its 45.7M parameters (52%) are embeddings: the tables for tokens, positions and segments, with their LayerNorm.

<figure class="fig"><svg viewBox="0 0 760 350" role="img" aria-label="Table 6 as a chart: Dev accuracy on MNLI-m, MRPC and SST-2 rises with every bigger model, from 3 layers (46M parameters) to 24 layers (335M). Parameter counts are measured; accuracies are from the paper."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="56" y1="260.0" x2="640" y2="260.0"/><text class="t-tick" x="48.0" y="264.0" text-anchor="end">76</text><line class="grid" x1="56" y1="216.0" x2="640" y2="216.0"/><text class="t-tick" x="48.0" y="220.0" text-anchor="end">80</text><line class="grid" x1="56" y1="172.0" x2="640" y2="172.0"/><text class="t-tick" x="48.0" y="176.0" text-anchor="end">84</text><line class="grid" x1="56" y1="128.0" x2="640" y2="128.0"/><text class="t-tick" x="48.0" y="132.0" text-anchor="end">88</text><line class="grid" x1="56" y1="84.0" x2="640" y2="84.0"/><text class="t-tick" x="48.0" y="88.0" text-anchor="end">92</text><line class="grid" x1="56" y1="40.0" x2="640" y2="40.0"/><text class="t-tick" x="48.0" y="44.0" text-anchor="end">96</text><polyline class="l3" points="86.0,123.6 190.8,98.3 295.6,91.7 400.4,74.1 505.2,69.7 610.0,65.3"/><g class="mark"><title>SST-2, L=3 H=768 A=12: 88.4</title><circle class="s3 ring" cx="86.0" cy="123.6" r="5"/></g><g class="mark"><title>SST-2, L=6 H=768 A=3: 90.7</title><circle class="s3 ring" cx="190.8" cy="98.3" r="5"/></g><g class="mark"><title>SST-2, L=6 H=768 A=12: 91.3</title><circle class="s3 ring" cx="295.6" cy="91.7" r="5"/></g><g class="mark"><title>SST-2, L=12 H=768 A=12: 92.9</title><circle class="s3 ring" cx="400.4" cy="74.1" r="5"/></g><g class="mark"><title>SST-2, L=12 H=1024 A=16: 93.3</title><circle class="s3 ring" cx="505.2" cy="69.7" r="5"/></g><g class="mark"><title>SST-2, L=24 H=1024 A=16: 93.7</title><circle class="s3 ring" cx="610.0" cy="65.3" r="5"/></g><rect class="s3" x="626.0" y="60.3" width="10" height="10" rx="2"/><text class="t-note" x="642.0" y="69.3" text-anchor="start">SST-2 93.7</text><polyline class="l2" points="86.0,218.2 190.8,191.8 295.6,163.2 400.4,142.3 505.2,140.1 610.0,130.2"/><g class="mark"><title>MRPC, L=3 H=768 A=12: 79.8</title><circle class="s2 ring" cx="86.0" cy="218.2" r="5"/></g><g class="mark"><title>MRPC, L=6 H=768 A=3: 82.2</title><circle class="s2 ring" cx="190.8" cy="191.8" r="5"/></g><g class="mark"><title>MRPC, L=6 H=768 A=12: 84.8</title><circle class="s2 ring" cx="295.6" cy="163.2" r="5"/></g><g class="mark"><title>MRPC, L=12 H=768 A=12: 86.7</title><circle class="s2 ring" cx="400.4" cy="142.3" r="5"/></g><g class="mark"><title>MRPC, L=12 H=1024 A=16: 86.9</title><circle class="s2 ring" cx="505.2" cy="140.1" r="5"/></g><g class="mark"><title>MRPC, L=24 H=1024 A=16: 87.8</title><circle class="s2 ring" cx="610.0" cy="130.2" r="5"/></g><rect class="s2" x="626.0" y="125.2" width="10" height="10" rx="2"/><text class="t-note" x="642.0" y="134.2" text-anchor="start">MRPC 87.8</text><polyline class="l1" points="86.0,239.1 190.8,209.4 295.6,195.1 400.4,167.6 505.2,153.3 610.0,143.4"/><g class="mark"><title>MNLI-m, L=3 H=768 A=12: 77.9</title><circle class="s1 ring" cx="86.0" cy="239.1" r="5"/></g><g class="mark"><title>MNLI-m, L=6 H=768 A=3: 80.6</title><circle class="s1 ring" cx="190.8" cy="209.4" r="5"/></g><g class="mark"><title>MNLI-m, L=6 H=768 A=12: 81.9</title><circle class="s1 ring" cx="295.6" cy="195.1" r="5"/></g><g class="mark"><title>MNLI-m, L=12 H=768 A=12: 84.4</title><circle class="s1 ring" cx="400.4" cy="167.6" r="5"/></g><g class="mark"><title>MNLI-m, L=12 H=1024 A=16: 85.7</title><circle class="s1 ring" cx="505.2" cy="153.3" r="5"/></g><g class="mark"><title>MNLI-m, L=24 H=1024 A=16: 86.6</title><circle class="s1 ring" cx="610.0" cy="143.4" r="5"/></g><rect class="s1" x="626.0" y="138.4" width="10" height="10" rx="2"/><text class="t-note" x="642.0" y="147.4" text-anchor="start">MNLI-m 86.6</text><text class="t-tick" x="86.0" y="280.0" text-anchor="middle">L=3, H=768</text><text class="t-tick" x="86.0" y="296.0" text-anchor="middle">A=12</text><text class="t-muted" x="86.0" y="314.0" text-anchor="middle">46M params</text><text class="t-muted" x="86.0" y="330.0" text-anchor="middle">LM ppl 5.84</text><text class="t-tick" x="190.8" y="280.0" text-anchor="middle">L=6, H=768</text><text class="t-tick" x="190.8" y="296.0" text-anchor="middle">A=3</text><text class="t-muted" x="190.8" y="314.0" text-anchor="middle">67M params</text><text class="t-muted" x="190.8" y="330.0" text-anchor="middle">LM ppl 5.24</text><text class="t-tick" x="295.6" y="280.0" text-anchor="middle">L=6, H=768</text><text class="t-tick" x="295.6" y="296.0" text-anchor="middle">A=12</text><text class="t-muted" x="295.6" y="314.0" text-anchor="middle">67M params</text><text class="t-muted" x="295.6" y="330.0" text-anchor="middle">LM ppl 4.68</text><text class="t-tick" x="400.4" y="280.0" text-anchor="middle">L=12, H=768</text><text class="t-tick" x="400.4" y="296.0" text-anchor="middle">A=12</text><text class="t-muted" x="400.4" y="314.0" text-anchor="middle">109M params</text><text class="t-muted" x="400.4" y="330.0" text-anchor="middle">LM ppl 3.99</text><text class="t-tick" x="505.2" y="280.0" text-anchor="middle">L=12, H=1024</text><text class="t-tick" x="505.2" y="296.0" text-anchor="middle">A=16</text><text class="t-muted" x="505.2" y="314.0" text-anchor="middle">184M params</text><text class="t-muted" x="505.2" y="330.0" text-anchor="middle">LM ppl 3.54</text><text class="t-tick" x="610.0" y="280.0" text-anchor="middle">L=24, H=1024</text><text class="t-tick" x="610.0" y="296.0" text-anchor="middle">A=16</text><text class="t-muted" x="610.0" y="314.0" text-anchor="middle">335M params</text><text class="t-muted" x="610.0" y="330.0" text-anchor="middle">LM ppl 3.23</text><line class="axis" x1="56" y1="260" x2="640" y2="260"/><text class="t-tick" x="12.0" y="24.0" text-anchor="start">Dev accuracy (Table 6, average of 5 fine-tuning runs)</text></svg><figcaption>Table 6 as a chart. Accuracy rises with every step up in size, for all three tasks, including MRPC with its few thousand training examples. Parameter counts are our measurements; everything else is from the paper.</figcaption></figure>

### Was this big for 2018?

The two comparison models, in their own papers:

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · Table 3
> [![Table 3 of Attention Is All You Need: variations on the Transformer, with the big model row highlighted: N 6, d model 1024, d ff 4096, h 16, and 213 million parameters](/img/papers/bert/p5-vaswani-table3.png)](/img/papers/bert/p5-vaswani-table3.png)
>
> **What it says:** the "big" Transformer has $$N = 6$$ layers, $$d_{\text{model}} = 1024$$, $$d_{ff} = 4096$$, $$h = 16$$ heads, and **213 million** parameters in total (encoder and decoder together).
>
> **What it means:**
>
> This is the "L=6, H=1024, A=16" in the BERT paper. The "big" Transformer was built for translation, so it has an encoder and a decoder.
>
> The BERT paper counts only the encoder side, "100M parameters for the encoder". That is roughly its share of the 213M in total.

> [!PAPER] Al-Rfou et al. (2018), Character-Level Language Modeling with Deeper Self-Attention · Abstract and Table 1
> [![From the Al-Rfou et al. abstract: a deep 64-layer transformer model with fixed context outperforms RNN variants by a large margin](/img/papers/bert/p5-alrfou-abstract.png)](/img/papers/bert/p5-alrfou-abstract.png)
> [![Table 1 of Al-Rfou et al.: parameters in millions, with the T64 model at 235 million for training and 219 million for inference, bits per character 1.13 on text8](/img/papers/bert/p5-alrfou-table1.png)](/img/papers/bert/p5-alrfou-table1.png)
>
> **What it says:** "a deep (64-layer) transformer model" reaches 1.13 bits per character on text8. Table 1: T64 has **235M** parameters for training (219M at inference; the difference is extra training-only outputs).
>
> **What it means:**
>
> This model reads text one character at a time, not one word at a time, and it is very deep: 64 layers. With 235M parameters, it was the "largest Transformer" that the BERT authors had found.
>
> BERT-large, with 335M parameters by our count, was larger than both models. So the last steps of Table 6 were at the edge of 2018 practice.

Can we check these two numbers with our formula? Only roughly, because both models differ from BERT in their embeddings and outputs:

```text
Vaswani et al. 2017, big encoder: L=6, H=1024: the layers alone, if shaped like BERT's (12H^2 + 13H each) = 75,577,344   (paper says 100M for the encoder)
Al-Rfou et al. 2018: L=64, H=512: the layers alone, if shaped like BERT's (12H^2 + 13H each) = 201,752,576   (paper says 235M)
```

The layers alone give 75.6M and 201.8M. The rest of the published totals is embeddings and other parts. The vocabulary table of the big Transformer, with about 37,000 tokens of 1,024 numbers, adds roughly 38M. So the sizes agree roughly. The exact numbers depend on details that the papers do not state in the same way.

> [!PAPER] · §5.2
> [![For example, the largest Transformer explored in Vaswani et al. (2017) is (L=6, H=1024, A=16) with 100M parameters for the encoder, and the largest Transformer we have found in the literature is (L=64, H=512, A=2) with 235M parameters (Al-Rfou et al., 2018). By contrast, BERT-base contains 110M parameters and BERT-large contains 340M parameters](/img/papers/bert/p5-size-prior.png)](/img/papers/bert/p5-size-prior.png)
>
> **What it says:** the largest Transformer in *Attention Is All You Need* is (L=6, H=1024, A=16) with "100M parameters for the encoder"; the largest they found anywhere is (L=64, H=512, A=2) with 235M (Al-Rfou et al., 2018). BERT-base has 110M and BERT-large 340M.
>
> **What it means:**
>
> This sentence places BERT among the models of its time. Before BERT, a Transformer with a few hundred million parameters was rare. BERT-large was bigger than any Transformer the authors knew of.
>
> Now look at Table 6 again. Much of its gain comes from growing a small model to BERT-base: MNLI-m rises from 77.9 to 84.4. But the gain goes on above that, to 86.6 for BERT-large, at a size that was "already quite large".

> [!PAPER] · §5.2
> [![It has long been known that increasing the model size will lead to continual improvements on large-scale tasks such as machine translation and language modeling. However, we believe that this is the first work to demonstrate convincingly that scaling to extreme model sizes also leads to large improvements on very small scale tasks, provided that the model has been sufficiently pre-trained](/img/papers/bert/p5-size-claim.png)](/img/papers/bert/p5-size-claim.png)
> [![Peters et al. presented mixed results on increasing the pre-trained bi-LM size from two to four layers, and Melamud et al. found 200 to 600 hidden units helped but 1,000 did not. Both used a feature-based approach. We hypothesize that when the model is fine-tuned directly and uses only a very small number of randomly initialized additional parameters, the task-specific models can benefit from the larger, more expressive pre-trained representations even when downstream task data is very small](/img/papers/bert/p5-size-claim2.png)](/img/papers/bert/p5-size-claim2.png)
>
> **What it says:** bigger models were already known to help large tasks like translation. The new claim: "scaling to extreme model sizes also leads to large improvements on very small scale tasks, provided that the model has been sufficiently pre-trained". Earlier feature-based work found mixed results from making models bigger. The authors "hypothesize" the difference is fine-tuning: with only a few new random parameters, even a small task can use a large pre-trained model.
>
> **What it means:**
>
> The new claim is about small tasks. Bigger models were known to help when there is a lot of task data, as in translation. The surprise is that they also help when a task has only a few thousand examples, "provided that the model has been sufficiently pre-trained".
>
> Why did earlier feature-based work see mixed results? The authors "hypothesize" that the answer is fine-tuning. With only a few new random weights, almost everything the task uses was learned in pre-training. So a small task does not have to train a big model from zero.
>
> Note the careful word: the paper offers this explanation but does not test it directly. The measured fact is Table 6 itself. Still, this is the seed of the idea that shaped the following years: pre-train a bigger model, and every task benefits.

### A real perplexity, for scale

First, the definition with a toy you can follow. For $$N$$ predicted words with probabilities $$p_1, \dots, p_N$$ given to the true words:

$$
\text{NLL} = -\frac{1}{N}\sum_{n=1}^{N} \log p_n, \qquad \text{perplexity} = e^{\text{NLL}}
$$

where NLL is the mean negative log-likelihood in **nats** (natural-log units). Sanity check: a model that is uniform over 4 words gives every word $$p = 1/4$$, so NLL $$= \log 4 = 1.386$$ and perplexity $$= 4$$: "as unsure as a 4-way guess".

A real sentence, three masked words, `bert-base-uncased`:

```text
input: she opened the [MASK] with her [MASK] and walked into the [MASK] .
door     p = 0.9586   -log p = 0.0423   (top 3 guesses: door, gate, box)
key      p = 0.1324   -log p = 2.0222   (top 3 guesses: key, hand, keys)
kitchen  p = 0.1823   -log p = 1.7022   (top 3 guesses: room, kitchen, house)
mean NLL = (0.0423 + 2.0222 + 1.7022) / 3 = 1.2556 nats -> perplexity = exp(1.2556) = 3.51
GPT-2 mean NLL = 3.7035 -> perplexity 40.59  (same three words, left context only)
```

<figure class="fig"><svg viewBox="0 0 760 224" role="img" aria-label="Perplexity of bert-base-uncased on one sentence with three masked words. The model gives the true words probabilities 0.9586, 0.1324 and 0.1823; their minus logs average 1.2556; e to that power is a perplexity of 3.51."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="14.0" y="22.0" text-anchor="start">she opened the [MASK] with her [MASK] and walked into the [MASK] .</text><text class="t-note" x="14.0" y="52.0" text-anchor="start">1. probability of the true word</text><text class="t-note" x="276.0" y="52.0" text-anchor="start">2. surprise = minus log p</text><text class="t-note" x="520.0" y="52.0" text-anchor="start">3. average, then e to that</text><text class="t-tick" x="14.0" y="87.0" text-anchor="start">door</text><rect class="s1" x="80" y="74" width="143.8" height="18" rx="3"/><text class="t-val" x="229.8" y="88.0" text-anchor="start">0.9586</text><rect class="s2" x="276" y="74" width="3.1" height="18" rx="3"/><text class="t-val" x="285.1" y="88.0" text-anchor="start">0.0423</text><text class="t-tick" x="14.0" y="127.0" text-anchor="start">key</text><rect class="s1" x="80" y="114" width="19.9" height="18" rx="3"/><text class="t-val" x="105.9" y="128.0" text-anchor="start">0.1324</text><rect class="s2" x="276" y="114" width="150.0" height="18" rx="3"/><text class="t-val" x="432.0" y="128.0" text-anchor="start">2.0222</text><text class="t-tick" x="14.0" y="167.0" text-anchor="start">kitchen</text><rect class="s1" x="80" y="154" width="27.3" height="18" rx="3"/><text class="t-val" x="113.3" y="168.0" text-anchor="start">0.1823</text><rect class="s2" x="276" y="154" width="126.3" height="18" rx="3"/><text class="t-val" x="408.3" y="168.0" text-anchor="start">1.7022</text><rect class="box-on" x="520.0" y="74.0" width="226.0" height="104.0" rx="10"/><text class="t-note" x="633.0" y="100.0" text-anchor="middle">mean = 1.2556 nats</text><text class="t-big" x="633.0" y="128.0" text-anchor="middle">ppl = e^1.2556 = 3.51</text><text class="t-muted" x="633.0" y="152.0" text-anchor="middle">about as unsure as a pick</text><text class="t-muted" x="633.0" y="168.0" text-anchor="middle">among 3.5 equal words</text><text class="t-tick" x="14.0" y="210.0" text-anchor="start">Same three words for GPT-2, which sees only the left side: perplexity 40.59. "key" alone gets p = 0.0006.</text></svg><figcaption>Perplexity in three steps on one sentence. 1: the probability of each true word. 2: the surprise, minus the log of each. 3: average the surprise and raise e to it: 3.51, "about as unsure as a pick among 3.5 equal words".</figcaption></figure>

BERT's 3.51 here is close to Table 6's numbers (3.23 to 5.84), but it is one sentence. (GPT-2's 40.59 is not a fair comparison: it predicts each word from the left side only, a harder task.)

What does a masked-LM perplexity of about 4 look like on real text? We measured the released `bert-base-uncased` on the test split of WikiText-2, a public set of Wikipedia articles. The masking follows the paper: 15% of the tokens are chosen, and of those 80% become `[MASK]`, 10% are random and 10% stay. The sequences have 512 tokens, and the random seed is fixed:

```python
chosen = torch.rand(x.shape) < 0.15                    # pick 15% of positions
chosen[:, 0] = chosen[:, -1] = False                   # never [CLS] or [SEP]
r = torch.rand(x.shape)
inp = x.clone()
inp[chosen & (r < 0.8)] = tok.mask_token_id            # 80%: [MASK]
rnd = chosen & (r >= 0.8) & (r < 0.9)                  # 10%: a random token
inp[rnd] = torch.randint(len(tok), x.shape)[rnd]       # the other 10% stay unchanged
logp = torch.log_softmax(model(input_ids=inp).logits[chosen], -1)
nll += -logp.gather(1, x[chosen][:, None]).sum()       # cross-entropy on the chosen positions only
```

```text
WikiText-2 test: 261,428 WordPiece tokens -> 512 sequences of 512 ([CLS] + 510 + [SEP])
predicted positions: 38,984 of 261,120 (14.93%): 31,282 [MASK], 3,947 random, 3,755 unchanged
mean cross-entropy = 1.9967 nats -> masked-LM perplexity = 7.36   (top-1 accuracy 63.6%)
```

So on this text the released model has a perplexity of **7.36**, and its first guess is right **63.6%** of the time. That is higher (worse) than the **3.99** in Table 6. We cannot reproduce the paper's number, and the comparison is not like for like:

- The paper measured "held-out training data": text from the same BooksCorpus and Wikipedia mix BERT was trained on. WikiText-2 is a different sample, with its own formatting (we undid its `@-@` style marks and dropped headings, but other differences remain).
- Table 6's models are the ablation models, trained with the same procedure; the paper does not say the 3.99 was measured on the released checkpoint.
- Our random replacements draw from the whole vocabulary, including rarely used tokens.

The measurement shows two things. The masking recipe works as described: 14.93% of the positions are chosen, split into 80.2%, 10.1% and 9.6%. And a perplexity below 10 on this text is in the same range as the numbers of Table 6.

> [!TIP] Try it yourself
> A model gives the three hidden words the chances $$0.5$$, $$0.25$$ and $$0.125$$. What is its perplexity?

<details><summary>The answer</summary>

The losses are $$0.693$$, $$1.386$$ and $$2.079$$. Their mean is $$1.386$$, and $$e^{1.386} = 4$$. The model was on average as unsure as with 4 equal choices.

</details>

> [!TAKEAWAYS] Key takeaways
> - In Table 6, **every** step up in size improves all three tasks, also MRPC with its 3,600 examples.
> - The six models have 45.7 to 335.1 million parameters by our count. One layer has $$12H^2 + 13H$$.
> - Two models have exactly the same 66,955,008 parameters. The one with 12 heads beats the one with 3.
> - **Perplexity** is $$e$$ to the mean loss: BERT-base has 3.99. We measured 7.36 on other text, so the two cannot be compared directly.
> - The authors' explanation: in fine-tuning, almost nothing starts from random numbers. They did not test it.

## Check yourself

<details><summary>Why do more heads not add parameters?</summary>

The same matrices are cut into more, smaller pieces. With 768 numbers, 3 heads have 256 each and 12 heads have 64 each.

</details>

<details><summary>In the smallest model, half of the weights are embeddings. Why?</summary>

The embedding tables depend on the hidden size, not on the number of layers. With only 3 layers, the rest is small.

</details>

<details><summary>Why are the scores of Table 6 averages over 5 restarts?</summary>

On small data, the order of the examples and the random start change the score. One run can be lucky or unlucky. An average of five is steadier.

</details>

So far, every weight was trained for every task. Next: [what if BERT is frozen?](bert-frozen-features.md)

The counts and the perplexity come from [`bert_part5.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part5.py) and [`bert_part5_math.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part5_math.py).

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [Al-Rfou et al.](https://arxiv.org/abs/1808.04444) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

