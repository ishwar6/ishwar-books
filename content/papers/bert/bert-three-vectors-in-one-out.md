---
title: "Three Vectors In, One Vector Out"
description: "The first and the last step of BERT with real numbers: token, segment and position embeddings are added and normalised, and the outputs C and T leave the stack. Followed for the token dog."
part: 2.4
covers: "§3, Figure 2"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

"Dog bites man" and "man bites dog" have the same three words. Attention compares words by what they are, not by where they stand. Without help, it could not tell who was bitten.

So BERT gives each token its place as a second vector, and its sentence as a third. This page follows the token "dog" through that first step, number by number. Then it goes to the other end of the stack and looks at what comes out.

## Three embeddings, added together {§3}

> [!PAPER] · §3, Input/Output Representations
> [![For a given token, its input representation is constructed by summing the corresponding token, segment, and position embeddings. A visualization of this construction can be seen in Figure 2](/img/papers/bert/p2-sum.png)](/img/papers/bert/p2-sum.png)
>
> **What it says:** a token's input representation is made "by summing the corresponding token, segment, and position embeddings".
>
> **What it means:**
>
> Think of the label on a parcel: what is inside, which order it belongs to, and its place in the queue. BERT gives every token the same three facts as three vectors, and adds them into one.
>
> This is the very first computation BERT does. Everything else builds on these vectors.

> [!PAPER] · §3, Figure 2
> [![Figure 2 of the BERT paper: the input [CLS] my dog is cute [SEP] he likes play ##ing [SEP]. Below each token: its token embedding E with the token as subscript, plus a segment embedding E A for the first six tokens and E B for the rest, plus a position embedding E 0 to E 10](/img/papers/bert/p2-figure2.png)](/img/papers/bert/p2-figure2.png)
>
> **What it says:** "The input embeddings are the sum of the token embeddings, the segmentation embeddings and the position embeddings." Each column is one token; each row is one kind of embedding.
>
> **What it means:**
>
> Read each column from top to bottom. The token "dog" gets three rows: its own row of the token table, $$E_A$$ for sentence A, and the row for position 2. The three are added into one vector.
>
> Three tables, one lookup in each, one addition. That is the whole input layer. Adding, instead of joining the vectors side by side, keeps the result at $$H$$ numbers.

> [!DEFINITION] Position embedding
> A learned vector for each position in the sequence: one for position 0, one for position 1, and so on. Attention by itself does not know word order: "dog bites man" and "man bites dog" would look the same. The position vector tells the model where each token sits. BERT learns a table of 512 of them, which is why its inputs are at most 512 tokens long.

As an equation, the input embedding of the token at position $$i$$ is:

$$
E_i = \text{LayerNorm}\big(\, \text{Tok}[\,t_i\,] + \text{Seg}[\,s_i\,] + \text{Pos}[\,i\,] \,\big)
$$

where:

- $$t_i$$ is the token's id (for example 3899 for "dog"), and $$\text{Tok}$$ is the token table, 30,522 rows of 768 numbers;
- $$s_i$$ is the segment (A or B), and $$\text{Seg}$$ is the segment table, 2 rows of 768 numbers;
- $$i$$ is the position (0 to 511), and $$\text{Pos}$$ is the position table, 512 rows of 768 numbers;
- $$\text{Tok}[\,t_i\,]$$ means "row $$t_i$$ of the table", a simple lookup;
- $$\text{LayerNorm}$$ is the same normalisation as inside the layers.

<figure class="fig"><svg viewBox="0 0 760 310" role="img" aria-label="BERT input representation for a real sentence pair. Each token adds three learned vectors: its token embedding, a segment embedding (A or B) and a position embedding (0 to 9). The sum is normalised and sent to layer 1."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="30.0" text-anchor="start">The real input for the pair ("my dog is cute", "he likes playing")</text><rect class="box" x="150.0" y="52.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="176.0" y="71.5" text-anchor="middle">[CLS]</text><rect class="box" x="208.0" y="52.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="234.0" y="71.5" text-anchor="middle">my</text><rect class="box" x="266.0" y="52.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="292.0" y="71.5" text-anchor="middle">dog</text><rect class="box" x="324.0" y="52.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="350.0" y="71.5" text-anchor="middle">is</text><rect class="box" x="382.0" y="52.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="408.0" y="71.5" text-anchor="middle">cute</text><rect class="box" x="440.0" y="52.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="466.0" y="71.5" text-anchor="middle">[SEP]</text><rect class="box" x="498.0" y="52.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="524.0" y="71.5" text-anchor="middle">he</text><rect class="box" x="556.0" y="52.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="582.0" y="71.5" text-anchor="middle">likes</text><rect class="box" x="614.0" y="52.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="640.0" y="71.5" text-anchor="middle">playing</text><rect class="box" x="672.0" y="52.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="698.0" y="71.5" text-anchor="middle">[SEP]</text><text class="t-note" x="140.0" y="72.0" text-anchor="end">input</text><rect class="box-4" x="150.0" y="104.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="176.0" y="123.5" text-anchor="middle">101</text><rect class="box-4" x="208.0" y="104.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="234.0" y="123.5" text-anchor="middle">2026</text><rect class="box-4" x="266.0" y="104.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="292.0" y="123.5" text-anchor="middle">3899</text><rect class="box-4" x="324.0" y="104.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="350.0" y="123.5" text-anchor="middle">2003</text><rect class="box-4" x="382.0" y="104.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="408.0" y="123.5" text-anchor="middle">10140</text><rect class="box-4" x="440.0" y="104.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="466.0" y="123.5" text-anchor="middle">102</text><rect class="box-4" x="498.0" y="104.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="524.0" y="123.5" text-anchor="middle">2002</text><rect class="box-4" x="556.0" y="104.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="582.0" y="123.5" text-anchor="middle">7777</text><rect class="box-4" x="614.0" y="104.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="640.0" y="123.5" text-anchor="middle">2652</text><rect class="box-4" x="672.0" y="104.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="698.0" y="123.5" text-anchor="middle">102</text><text class="t-note" x="140.0" y="124.0" text-anchor="end">token id</text><rect class="box-3" x="150.0" y="156.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="176.0" y="175.5" text-anchor="middle">A</text><rect class="box-3" x="208.0" y="156.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="234.0" y="175.5" text-anchor="middle">A</text><rect class="box-3" x="266.0" y="156.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="292.0" y="175.5" text-anchor="middle">A</text><rect class="box-3" x="324.0" y="156.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="350.0" y="175.5" text-anchor="middle">A</text><rect class="box-3" x="382.0" y="156.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="408.0" y="175.5" text-anchor="middle">A</text><rect class="box-3" x="440.0" y="156.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="466.0" y="175.5" text-anchor="middle">A</text><rect class="box-1" x="498.0" y="156.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="524.0" y="175.5" text-anchor="middle">B</text><rect class="box-1" x="556.0" y="156.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="582.0" y="175.5" text-anchor="middle">B</text><rect class="box-1" x="614.0" y="156.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="640.0" y="175.5" text-anchor="middle">B</text><rect class="box-1" x="672.0" y="156.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="698.0" y="175.5" text-anchor="middle">B</text><text class="t-note" x="140.0" y="176.0" text-anchor="end">segment</text><text class="t-muted" x="176.0" y="150.0" text-anchor="middle">+</text><text class="t-muted" x="234.0" y="150.0" text-anchor="middle">+</text><text class="t-muted" x="292.0" y="150.0" text-anchor="middle">+</text><text class="t-muted" x="350.0" y="150.0" text-anchor="middle">+</text><text class="t-muted" x="408.0" y="150.0" text-anchor="middle">+</text><text class="t-muted" x="466.0" y="150.0" text-anchor="middle">+</text><text class="t-muted" x="524.0" y="150.0" text-anchor="middle">+</text><text class="t-muted" x="582.0" y="150.0" text-anchor="middle">+</text><text class="t-muted" x="640.0" y="150.0" text-anchor="middle">+</text><text class="t-muted" x="698.0" y="150.0" text-anchor="middle">+</text><rect class="box" x="150.0" y="208.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="176.0" y="227.5" text-anchor="middle">0</text><rect class="box" x="208.0" y="208.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="234.0" y="227.5" text-anchor="middle">1</text><rect class="box" x="266.0" y="208.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="292.0" y="227.5" text-anchor="middle">2</text><rect class="box" x="324.0" y="208.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="350.0" y="227.5" text-anchor="middle">3</text><rect class="box" x="382.0" y="208.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="408.0" y="227.5" text-anchor="middle">4</text><rect class="box" x="440.0" y="208.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="466.0" y="227.5" text-anchor="middle">5</text><rect class="box" x="498.0" y="208.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="524.0" y="227.5" text-anchor="middle">6</text><rect class="box" x="556.0" y="208.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="582.0" y="227.5" text-anchor="middle">7</text><rect class="box" x="614.0" y="208.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="640.0" y="227.5" text-anchor="middle">8</text><rect class="box" x="672.0" y="208.0" width="52.0" height="30.0" rx="6"/><text class="t-mono" x="698.0" y="227.5" text-anchor="middle">9</text><text class="t-note" x="140.0" y="228.0" text-anchor="end">position</text><text class="t-muted" x="176.0" y="202.0" text-anchor="middle">+</text><text class="t-muted" x="234.0" y="202.0" text-anchor="middle">+</text><text class="t-muted" x="292.0" y="202.0" text-anchor="middle">+</text><text class="t-muted" x="350.0" y="202.0" text-anchor="middle">+</text><text class="t-muted" x="408.0" y="202.0" text-anchor="middle">+</text><text class="t-muted" x="466.0" y="202.0" text-anchor="middle">+</text><text class="t-muted" x="524.0" y="202.0" text-anchor="middle">+</text><text class="t-muted" x="582.0" y="202.0" text-anchor="middle">+</text><text class="t-muted" x="640.0" y="202.0" text-anchor="middle">+</text><text class="t-muted" x="698.0" y="202.0" text-anchor="middle">+</text><text class="t-note" x="140.0" y="280.0" text-anchor="end">sum</text><rect class="box-on" x="150.0" y="260.0" width="574.0" height="30.0" rx="8"/><text class="t-tick" x="437.0" y="280.0" text-anchor="middle">add the three 768-number vectors, then LayerNorm (and dropout in training)</text></svg><figcaption>The real input for the Figure 2 pair. Each token looks up three vectors (its token id, its segment, its position), the three are added, then normalised. Note that the real tokenizer keeps "playing" as one token, so there are 10 tokens, not the 11 drawn in the paper.</figcaption></figure>

Let us follow one token through this step with real numbers: "dog" in the Figure 2 pair (token id 3899, segment A, position 2). Its input vector is

$$
E_{\text{dog}} = \text{LayerNorm}\big(\text{Tok}[3899] + \text{Seg}[A] + \text{Pos}[2]\big)
$$

All three tables are learned during pre-training. The first 6 of the 768 numbers:

```text
Tok[3899]           [-0.015,  0.012,  0.009, -0.014, -0.024, -0.009]  ...
Seg[A]              [ 0.000,  0.011,  0.004,  0.002,  0.001, -0.011]  ...
Pos[2]              [-0.011, -0.002, -0.012, -0.022, -0.010,  0.012]  ...
sum                 [-0.026,  0.021,  0.001, -0.035, -0.034, -0.008]  ...
mean of all 768 numbers of the sum: -0.0185; spread (standard deviation): 0.0517
(sum - mean)/spread [-0.141,  0.773,  0.382, -0.309, -0.292,  0.200]  ...
x gamma + beta      [-0.156,  0.665,  0.352, -0.178, -0.324,  0.166]  ...   (LayerNorm output)
model.embeddings    [-0.156,  0.665,  0.352, -0.178, -0.324,  0.166]  ...   max |difference| 0.0e+00
```

LayerNorm, written out for one vector $$x$$ of $$H$$ numbers:

$$
\mu = \frac{1}{H}\sum_{i=1}^{H} x_i, \qquad \sigma = \sqrt{\frac{1}{H}\sum_{i=1}^{H} (x_i - \mu)^2}, \qquad \text{LayerNorm}(x)_i = \gamma_i \, \frac{x_i - \mu}{\sigma} + \beta_i
$$

where $$\mu$$ is the mean, $$\sigma$$ the spread, and $$\gamma$$, $$\beta$$ are two learned vectors of $$H$$ numbers (a scale and a shift). Check the second number by hand: $$(0.021 - (-0.0185)) / 0.0517 = 0.764$$, close to the printed 0.773 (the printed inputs are rounded to three decimals). Our hand computation matches the model's own embedding layer exactly (difference 0.0).

<figure class="fig"><svg viewBox="0 0 760 372" role="img" aria-label="The input embedding of the token dog in the Figure 2 pair, using the real tables of bert-base-uncased. The first six numbers of the token row, the segment A row and the position 2 row are added, then LayerNorm subtracts the mean, divides by the spread and applies a learned scale and shift."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">The input embedding of "dog", number by number (first 6 of 768)</text><text class="t-tick" x="160.0" y="66.0" text-anchor="end">Tok[3899]  "dog"</text><g class="mark"><title>-0.0149</title><rect class="s2" x="185.0" y="48.0" width="30" height="30" rx="3" style="fill-opacity:0.64"/></g><text class="t-tick" x="200.0" y="92.0" text-anchor="middle">-0.015</text><g class="mark"><title>0.0124</title><rect class="s1" x="221.0" y="48.0" width="30" height="30" rx="3" style="fill-opacity:0.56"/></g><text class="t-tick" x="236.0" y="92.0" text-anchor="middle">0.012</text><g class="mark"><title>0.0091</title><rect class="s1" x="257.0" y="48.0" width="30" height="30" rx="3" style="fill-opacity:0.45"/></g><text class="t-tick" x="272.0" y="92.0" text-anchor="middle">0.009</text><g class="mark"><title>-0.0143</title><rect class="s2" x="293.0" y="48.0" width="30" height="30" rx="3" style="fill-opacity:0.62"/></g><text class="t-tick" x="308.0" y="92.0" text-anchor="middle">-0.014</text><g class="mark"><title>-0.0241</title><rect class="s2" x="329.0" y="48.0" width="30" height="30" rx="3" style="fill-opacity:0.95"/></g><text class="t-tick" x="344.0" y="92.0" text-anchor="middle">-0.024</text><g class="mark"><title>-0.0088</title><rect class="s2" x="365.0" y="48.0" width="30" height="30" rx="3" style="fill-opacity:0.44"/></g><text class="t-tick" x="380.0" y="92.0" text-anchor="middle">-0.009</text><text class="t-muted" x="410.0" y="66.0" text-anchor="start">token table, row 3899</text><text class="t-muted" x="405.0" y="82.0" text-anchor="start"></text><text class="t-big" x="170.0" y="120.0" text-anchor="middle">+</text><text class="t-tick" x="160.0" y="122.0" text-anchor="end">Seg[A]</text><g class="mark"><title>0.0004</title><rect class="s1" x="185.0" y="104.0" width="30" height="30" rx="3" style="fill-opacity:0.18"/></g><text class="t-tick" x="200.0" y="148.0" text-anchor="middle">0.000</text><g class="mark"><title>0.0110</title><rect class="s1" x="221.0" y="104.0" width="30" height="30" rx="3" style="fill-opacity:0.95"/></g><text class="t-tick" x="236.0" y="148.0" text-anchor="middle">0.011</text><g class="mark"><title>0.0037</title><rect class="s1" x="257.0" y="104.0" width="30" height="30" rx="3" style="fill-opacity:0.42"/></g><text class="t-tick" x="272.0" y="148.0" text-anchor="middle">0.004</text><g class="mark"><title>0.0015</title><rect class="s1" x="293.0" y="104.0" width="30" height="30" rx="3" style="fill-opacity:0.26"/></g><text class="t-tick" x="308.0" y="148.0" text-anchor="middle">0.002</text><g class="mark"><title>0.0006</title><rect class="s1" x="329.0" y="104.0" width="30" height="30" rx="3" style="fill-opacity:0.19"/></g><text class="t-tick" x="344.0" y="148.0" text-anchor="middle">0.001</text><g class="mark"><title>-0.0109</title><rect class="s2" x="365.0" y="104.0" width="30" height="30" rx="3" style="fill-opacity:0.94"/></g><text class="t-tick" x="380.0" y="148.0" text-anchor="middle">-0.011</text><text class="t-muted" x="410.0" y="122.0" text-anchor="start">segment table, row 0</text><text class="t-muted" x="405.0" y="138.0" text-anchor="start"></text><text class="t-big" x="170.0" y="176.0" text-anchor="middle">+</text><text class="t-tick" x="160.0" y="178.0" text-anchor="end">Pos[2]</text><g class="mark"><title>-0.0113</title><rect class="s2" x="185.0" y="160.0" width="30" height="30" rx="3" style="fill-opacity:0.57"/></g><text class="t-tick" x="200.0" y="204.0" text-anchor="middle">-0.011</text><g class="mark"><title>-0.0020</title><rect class="s2" x="221.0" y="160.0" width="30" height="30" rx="3" style="fill-opacity:0.22"/></g><text class="t-tick" x="236.0" y="204.0" text-anchor="middle">-0.002</text><g class="mark"><title>-0.0116</title><rect class="s2" x="257.0" y="160.0" width="30" height="30" rx="3" style="fill-opacity:0.58"/></g><text class="t-tick" x="272.0" y="204.0" text-anchor="middle">-0.012</text><g class="mark"><title>-0.0217</title><rect class="s2" x="293.0" y="160.0" width="30" height="30" rx="3" style="fill-opacity:0.95"/></g><text class="t-tick" x="308.0" y="204.0" text-anchor="middle">-0.022</text><g class="mark"><title>-0.0101</title><rect class="s2" x="329.0" y="160.0" width="30" height="30" rx="3" style="fill-opacity:0.52"/></g><text class="t-tick" x="344.0" y="204.0" text-anchor="middle">-0.010</text><g class="mark"><title>0.0116</title><rect class="s1" x="365.0" y="160.0" width="30" height="30" rx="3" style="fill-opacity:0.58"/></g><text class="t-tick" x="380.0" y="204.0" text-anchor="middle">0.012</text><text class="t-muted" x="410.0" y="178.0" text-anchor="start">position table, row 2</text><text class="t-muted" x="405.0" y="194.0" text-anchor="start"></text><line class="axis" x1="185.0" y1="208.0" x2="395.0" y2="208.0"/><text class="t-big" x="170.0" y="232.0" text-anchor="middle">=</text><text class="t-note" x="160.0" y="234.0" text-anchor="end">sum</text><g class="mark"><title>-0.0258</title><rect class="s2" x="185.0" y="216.0" width="30" height="30" rx="3" style="fill-opacity:0.75"/></g><text class="t-tick" x="200.0" y="260.0" text-anchor="middle">-0.026</text><g class="mark"><title>0.0215</title><rect class="s1" x="221.0" y="216.0" width="30" height="30" rx="3" style="fill-opacity:0.65"/></g><text class="t-tick" x="236.0" y="260.0" text-anchor="middle">0.021</text><g class="mark"><title>0.0013</title><rect class="s1" x="257.0" y="216.0" width="30" height="30" rx="3" style="fill-opacity:0.18"/></g><text class="t-tick" x="272.0" y="260.0" text-anchor="middle">0.001</text><g class="mark"><title>-0.0345</title><rect class="s2" x="293.0" y="216.0" width="30" height="30" rx="3" style="fill-opacity:0.95"/></g><text class="t-tick" x="308.0" y="260.0" text-anchor="middle">-0.035</text><g class="mark"><title>-0.0336</title><rect class="s2" x="329.0" y="216.0" width="30" height="30" rx="3" style="fill-opacity:0.93"/></g><text class="t-tick" x="344.0" y="260.0" text-anchor="middle">-0.034</text><g class="mark"><title>-0.0082</title><rect class="s2" x="365.0" y="216.0" width="30" height="30" rx="3" style="fill-opacity:0.34"/></g><text class="t-tick" x="380.0" y="260.0" text-anchor="middle">-0.008</text><text class="t-muted" x="410.0" y="234.0" text-anchor="start">add the three</text><text class="t-muted" x="405.0" y="250.0" text-anchor="start"></text><line class="edge" x1="290.0" y1="258.0" x2="290.0" y2="278.0" marker-end="url(#ah)"/><text class="t-note" x="160.0" y="296.0" text-anchor="end">LayerNorm(sum)</text><g class="mark"><title>-0.1563</title><rect class="s2" x="185.0" y="278.0" width="30" height="30" rx="3" style="fill-opacity:0.34"/></g><text class="t-tick" x="200.0" y="322.0" text-anchor="middle">-0.156</text><g class="mark"><title>0.6647</title><rect class="s1" x="221.0" y="278.0" width="30" height="30" rx="3" style="fill-opacity:0.95"/></g><text class="t-tick" x="236.0" y="322.0" text-anchor="middle">0.665</text><g class="mark"><title>0.3523</title><rect class="s1" x="257.0" y="278.0" width="30" height="30" rx="3" style="fill-opacity:0.57"/></g><text class="t-tick" x="272.0" y="322.0" text-anchor="middle">0.352</text><g class="mark"><title>-0.1776</title><rect class="s2" x="293.0" y="278.0" width="30" height="30" rx="3" style="fill-opacity:0.36"/></g><text class="t-tick" x="308.0" y="322.0" text-anchor="middle">-0.178</text><g class="mark"><title>-0.3239</title><rect class="s2" x="329.0" y="278.0" width="30" height="30" rx="3" style="fill-opacity:0.54"/></g><text class="t-tick" x="344.0" y="322.0" text-anchor="middle">-0.324</text><g class="mark"><title>0.1662</title><rect class="s1" x="365.0" y="278.0" width="30" height="30" rx="3" style="fill-opacity:0.35"/></g><text class="t-tick" x="380.0" y="322.0" text-anchor="middle">0.166</text><text class="t-muted" x="410.0" y="296.0" text-anchor="start">subtract mean -0.0185, divide by 0.0517, scale, shift</text><text class="t-muted" x="405.0" y="312.0" text-anchor="start"></text><text class="t-muted" x="20.0" y="340.0" text-anchor="start">Blue: positive. Orange: negative. Darker: larger in size (each row has its own scale).</text><text class="t-muted" x="20.0" y="358.0" text-anchor="start">Lengths of the full 768-number vectors: Tok 1.069, Seg 0.897, Pos 0.494, sum 1.522, after LayerNorm 16.659.</text></svg><figcaption>The three lookups for "dog", number by number (first 6 of 768). Blue is positive, orange negative, darker is larger. They are added, then LayerNorm rescales the sum to mean 0 and spread 1 and applies the learned scale and shift.</figcaption></figure>

Notice the sizes: the three vectors are small (lengths 1.069, 0.897 and 0.494), and the sum has length 1.522. After LayerNorm the vector has length 16.659. LayerNorm does not keep vectors short. It puts every token on the same footing, whatever the size of its raw lookups.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_bt_sum"></div><figcaption>The input vector of "dog", built from its three lookups. The arrows have their real lengths, and the green one is the sum, 1.522 long. Press "LayerNorm": the picture zooms out, because the vector grows to 16.659. Drag to see the three directions.</figcaption></figure>

The paper says "summing". The released model also applies **LayerNorm** after the sum (and **dropout** during training), which the paper does not mention in this paragraph. To check exactly what happens, we rebuilt the input embeddings from the model's own three tables and compared them with the model's embedding layer:

```python
E = model.embeddings
s = E.word_embeddings(ids) + E.token_type_embeddings(seg) + E.position_embeddings(pos)
mine = E.LayerNorm(s)
theirs = E(input_ids=ids, token_type_ids=seg)
```

```text
== 4. input embedding = LayerNorm(token + segment + position) ==
  tables: token (30522, 768), segment (2, 768), position (512, 768)
  output shape (1, 10, 768) (1 sequence, 10 tokens, 768 numbers each)
  max |difference|, our LayerNorm(sum) vs the model: 0.00e+00
  max |difference|, plain sum without LayerNorm vs the model: 9.15
```

> [!DEFINITION] Dropout
> During training, randomly setting some numbers to zero (10% of them in BERT) so the model cannot rely too much on any single number. It is switched off when the model is used, which is why our check (done in evaluation mode) has no dropout.

With LayerNorm, the difference is exactly zero: this is the model's embedding layer, bit for bit. Without LayerNorm, values differ by up to 9.15. So the precise rule is "sum, then LayerNorm". 

A note on positions: the original Transformer (Vaswani et al., 2017) used fixed sine and cosine patterns for positions. BERT instead **learns** its position vectors; they are ordinary weights in a table of 512 rows. Appendix A.2 says the last 10% of pre-training used length 512 "to learn the positional embeddings". [The training run](bert-the-training-run.md) shows why.

**Use case.** Every BERT-based system, from a spam filter to a search ranker, starts with exactly these three lookups. When an input is longer than 512 tokens, there is no position vector for token 513, so long documents must be cut into pieces. This is one of BERT's [practical limits](bert-what-it-cannot-do.md).

## The outputs: C, Tᵢ and the pooler {§3}

After 12 layers, every token has an output vector of 768 numbers: **C** for `[CLS]`, and $$T_i$$ for token $$i$$. The paper uses C for whole-sequence tasks and the T vectors for token-level tasks.

There is one honest detail here. The paper defines C as the final hidden vector of `[CLS]`. The released code adds one more small layer on top of it, called the **pooler**: a 768 × 768 matrix and a `tanh`. Its comment in `modeling.py` says:

```python
# We "pool" the model by simply taking the hidden state corresponding
# to the first token. We assume that this has been pre-trained
first_token_tensor = tf.squeeze(self.sequence_output[:, 0:1, :], axis=1)
self.pooled_output = tf.layers.dense(first_token_tensor, config.hidden_size,
                                     activation=tf.tanh, ...)   # (initializer argument shortened)
```

The pooler has $$768^2 + 768 = 590{,}592$$ parameters. We checked the formula on the downloaded model:

```text
== 6. the [CLS] vector C and the released pooler ==
  C = final hidden vector of [CLS], shape (768,)
  pooler = tanh(W C + b), W shape (768, 768); max |difference| vs model.pooler_output: 0.00e+00
```

> [!DEFINITION] tanh
> A smooth function that squeezes any number into the range from -1 to 1. Large positive numbers become close to 1, large negative numbers close to -1.

So in the released model, $$\text{pooled} = \tanh(W C + b)$$. In the original pre-training code, the next sentence prediction layer reads this pooled vector (`model.get_pooled_output()` in `run_pretraining.py`), and so does the classifier in `run_classifier.py`. So it is trained during pre-training, through next sentence prediction. For understanding the paper, think of it as part of the small output layer on top of C.

> [!TIP] Try it yourself
> Three numbers for each vector: $$\text{Tok} = (1, 0, 2)$$, $$\text{Seg} = (0, 1, 0)$$, $$\text{Pos} = (1, 1, -2)$$. Add them and apply LayerNorm, with $$\gamma = 1$$ and $$\beta = 0$$.

<details><summary>The answer</summary>

The sum is $$(2, 2, 0)$$. Its mean is $$1.333$$. The distances from the mean are $$0.667$$, $$0.667$$ and $$-1.333$$, so the spread is $$\sqrt{(0.444 + 0.444 + 1.778)/3} = 0.943$$. The result is $$(0.707, 0.707, -1.414)$$.

</details>

> [!TAKEAWAYS] Key takeaways
> - Each token gets **three** vectors: what it is, which text it is in, and where it stands. They are **added**, then LayerNorm is applied.
> - We rebuilt this step from the three tables. The difference from the model is exactly 0. Without LayerNorm it is up to 9.15.
> - The positions are **learned**, and the table has 512 rows. So BERT reads at most 512 tokens.
> - The outputs are $$C$$ for the whole input and $$T_i$$ for each token. The released code puts a small **pooler** on $$C$$.

## Check yourself

<details><summary>Why are the three vectors added and not laid side by side?</summary>

Side by side, the input would be three times as wide. Added, it stays at $$H$$ numbers, the width that every layer expects.

</details>

<details><summary>What goes wrong with 600 tokens?</summary>

There is no position vector for places 512 to 599. The text must be cut into pieces.

</details>

<details><summary>Who trains the pooler?</summary>

Next sentence prediction. In the original code, that task reads the pooled vector. Later the classifiers read it too.

</details>

We looked at a trained BERT. But every new BERT starts with random weights. Next: [how do you train a model that can see the answer?](part-3-pre-training.md)

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [BERT code](https://github.com/google-research/bert/blob/master/modeling.py) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)
