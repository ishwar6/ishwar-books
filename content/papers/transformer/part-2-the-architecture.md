---
title: "The Architecture: Stacks, Feed-Forward Layers and Positions"
description: "How the Transformer is built, block by block: the encoder and decoder stacks, the add and norm step, the feed-forward layer, the embeddings and the sine waves that give each word its place. We open a released English to German model, rebuild each piece in our own Python code and check it against the model."
part: 2
covers: "§3, Figure 1, §3.1, §3.3, §3.4, §3.5"
date: 2026-10-18
tags: [transformer, attention, architecture, positional-encoding, nlp]
---

Part 1 showed the promise: a translation model with no recurrence, built on attention. This part opens the box and names every block in Figure 1, except attention itself, which gets [Part 3](part-3-attention.md) for itself.

To make each block concrete, we load a released English to German Transformer and send one sentence through it. We also write each block from scratch and compare it with the model. Each number below comes from our scripts.

## An encoder and a decoder {§3}

> [!PAPER] · §3
> [![The first paragraph of Section 3, with encoder-decoder structure, continuous representations z, one element at a time and auto-regressive highlighted](/img/papers/transformer/p2-encoder-decoder.png)](/img/papers/transformer/p2-encoder-decoder.png)
>
> **What it says:** most strong translation models "have an encoder-decoder structure". The encoder maps the input symbols to "continuous representations z = (z1, ..., zn)". The decoder then makes the output "one element at a time", and it is "auto-regressive".
>
> **What it means:**
>
> Think of a human interpreter. First she listens to the whole English sentence and builds an understanding of it in her head. Then she speaks the German sentence, one word after the other. The encoder is the listening half. The decoder is the speaking half.
>
> The "continuous representations" are the understanding. For each input word, the encoder writes one list of numbers, a vector. So a sentence of 12 tokens becomes 12 vectors. The paper calls this set $$z$$. The decoder can look at all of $$z$$ at any time, as the interpreter can think back to any part of the sentence she heard.
>
> "Auto-regressive" says how the speaking works. To choose word 5, the decoder reads $$z$$ and also the 4 words it already said. Then word 5 joins the input for word 6. The Transformer keeps this outer design from the older models of the [Background](background-the-road-to-the-transformer.md) page. What it changes is what is inside each half.

> [!DEFINITION] Token
> One piece of text that the model reads as a unit. It can be a whole word, part of a word or a punctuation mark. A tokenizer cuts the text into tokens, and each token has a number, its **id**, in a fixed **vocabulary**.

> [!DEFINITION] Vector
> An ordered list of numbers. In this paper, almost every vector has 512 numbers. The length of the list is its **dimension**.

### Our model and one sentence

The paper's own trained weights are not easy to run today. So we use `Helsinki-NLP/opus-mt-en-de`, a released MarianMT model that translates English to German. It has the paper's base shapes: 6 encoder layers, 6 decoder layers, vectors of 512 numbers, 8 attention heads and a feed-forward size of 2048. It is a different model, trained on different data, and it has a few small differences that we point out when we meet them.

Our script reads its configuration:

```text
== 1. configuration of Helsinki-NLP/opus-mt-en-de
  d_model                    512
  encoder_layers             6
  decoder_layers             6
  encoder_attention_heads    8
  encoder_ffn_dim            2048
  vocab_size                 58101
  activation_function        swish
  scale_embedding            True
  max_position_embeddings    512
```

Then it translates one sentence:

```text
  input  : The cat sat on the mat because it was tired.
  tokens : ▁The ▁cat ▁sat ▁on ▁the ▁mat ▁because ▁it ▁was ▁tired . </s> (12 tokens)
  ids    : [36, 12064, 10369, 32, 4, 19160, 433, 56, 58, 15871, 3, 0]
  output : Die Katze saß auf der Matte, weil sie müde war.
```

The `▁` sign marks the start of a word. The tokenizer adds `</s>`, an "end of sentence" token, so the encoder sees 12 tokens. The German output is correct. The model even chose "sie" for "it", because "Katze" is a feminine noun in German.

## Figure 1: the whole model in one picture {§Figure 1}

> [!PAPER] · Figure 1
> [![Figure 1 of the paper: on the left, the encoder: Inputs go into Input Embedding, a Positional Encoding is added, then a grey box repeated N times holds Multi-Head Attention with Add and Norm, and Feed Forward with Add and Norm. On the right, the decoder: Outputs shifted right go into Output Embedding plus Positional Encoding, then a grey box repeated N times holds Masked Multi-Head Attention, Multi-Head Attention that also takes the encoder output, and Feed Forward, each with Add and Norm. On top, Linear and Softmax give Output Probabilities](/img/papers/transformer/p2-figure1.png)](/img/papers/transformer/p2-figure1.png)
>
> **What it says:** "Figure 1: The Transformer - model architecture."
>
> **What it means:**
>
> Read the figure from the bottom up. On the left, the input words become vectors (Input Embedding), and a wave sign adds their positions. The vectors then pass through a grey box. The "N×" next to it means that the box is repeated: the paper uses N = 6 copies, one on top of the other.
>
> On the right, the decoder does the same with the words it already wrote ("Outputs (shifted right)"). Its grey box has three parts, not two. The middle part receives an arrow from the encoder: this is where the German side reads the English side. At the top, a Linear layer and a Softmax turn each decoder vector into a probability for each word of the vocabulary.
>
> Notice what is missing. There is no loop and no arrow from one word to the next word. Each yellow "Add & Norm" box has a second arrow that goes around the block below it. These two facts are the whole story of this part.

<figure class="fig sketch"><svg viewBox="0 0 600 610" role="img" aria-label="The whole model. The encoder listens: words plus positions go through six layers of self-attention and feed-forward. The decoder speaks: its six layers also read the encoder output, and it gives the next word."><text class="sk-t sk-c1 sk-b" x="145" y="30" font-size="24" text-anchor="middle">listens</text><text class="sk-t sk-c2 sk-b" x="445" y="30" font-size="24" text-anchor="middle">speaks</text><path class="sk-f1" d="M32 176L258 176Q270 176 270 188L270 414Q270 426 258 426L32 426Q20 426 20 414L20 188Q20 176 32 176Z"/><path class="sk-l1" d="M30.1 174.8 C78.9 177.6, 122.5 177.4, 256.5 174.8 M31.5 175.9 C110.1 178.2, 190.5 178.2, 257.9 175.3 M258 176 C265.1 174.6, 269.7 179.7, 270.5 189.7 M258.7 176.6 C268.4 175.5, 270.5 179.7, 270.7 190.2 M270 189.6 C271.4 259.3, 271.9 327.6, 269.7 415.7 M269.4 188.1 C267.5 249.1, 268.6 308.7, 270.3 414.8 M270 414 C268.6 421.7, 265.1 425.9, 256.7 428.2 M271.3 414.6 C268.9 420.7, 263.5 427, 255.7 423.7 M258.1 425.6 C176.4 428.2, 91.7 426.7, 33.9 427.1 M257.1 426.9 C203.6 425.2, 148.2 425.5, 32.8 425.8 M32 426 C25.6 427.8, 22 421.5, 18.3 412.6 M33.5 424.3 C24.5 428.1, 19 423.1, 22.3 415.2 M19.6 415.4 C21.7 337.4, 21.3 265.5, 20.4 189.1 M19.6 413.1 C18.1 329.7, 18.5 247, 20.3 188.5 M20 188 C20.7 181.7, 24.5 174.4, 33.3 174 M20.8 189.6 C21.5 179.3, 24.8 176.8, 33.6 177.7 M32 176 C32 176, 32 176, 32 176 M32 176 C32 176, 32 176, 32 176"/><text class="sk-t sk-b" x="236" y="206" font-size="22" text-anchor="middle">× 6</text><path class="sk-f0" d="M48 222L242 222Q254 222 254 234L254 282Q254 294 242 294L48 294Q36 294 36 282L36 234Q36 222 48 222Z"/><path class="sk-l0" d="M48.9 223.9 C86.2 219.6, 127.3 220.6, 241.6 223.3 M47.8 221 C120.5 220.3, 191.5 221.9, 242.4 220.9 M242 222 C251.8 220.1, 254 224.7, 254.9 232.5 M241.8 222.4 C248.8 223.2, 252.8 226.7, 255.1 235.4 M254.3 232.1 C252.7 246, 254 257.4, 252 284 M254.3 234.3 C254.2 245, 253.4 254.2, 253 281.9 M254 282 C254.7 288, 248.6 296.1, 240.8 293.7 M255.1 280.5 C255.3 290.3, 249.7 294.1, 241.9 296 M240.6 294.4 C166.8 293.1, 90.4 294.9, 50.2 295.7 M242.6 295 C188.9 294.2, 133.7 293.7, 48 293.9 M48 294 C42.1 293.9, 38 287.9, 37.5 280.1 M46.3 292.4 C40.9 295.3, 35.9 290.9, 34.6 280.8 M34.6 280.5 C35.9 268.7, 36.7 253.2, 36.8 235.8 M36.2 281.5 C35.9 268.2, 35.2 255.3, 35.9 233.2 M36 234 C37.1 223.8, 41.6 221.1, 46.6 221.9 M37.2 234.9 C37.4 224.1, 39.1 220.4, 48 221.5 M48 222 C48 222, 48 222, 48 222 M48 222 C48 222, 48 222, 48 222"/><text class="sk-t sk-b" x="145" y="252" font-size="20" text-anchor="middle">feed-forward</text><text class="sk-t sk-cq" x="145" y="277.6" font-size="19.5" text-anchor="middle">think alone</text><path class="sk-f0" d="M48 330L242 330Q254 330 254 342L254 390Q254 402 242 402L48 402Q36 402 36 390L36 342Q36 330 48 330Z"/><path class="sk-l0" d="M47.7 330.7 C88 328.8, 124.5 330.9, 242.9 329.5 M48.2 330.4 C124 329.5, 201 330.5, 242.9 330.9 M242 330 C250.1 332, 254.3 336.1, 255.3 341.7 M241 330.1 C250.2 327.9, 256.1 335.7, 255.6 342.7 M254.6 340.7 C255.1 358.9, 252.7 378.2, 254.8 392 M253 342.5 C254.1 360.2, 253.6 378.8, 253.9 388.9 M254 390 C252.3 398.8, 248.2 401.8, 240.9 403.6 M255 390.8 C252.6 399.9, 251.9 401.2, 244.1 403.3 M243.5 403.3 C200.3 403.1, 159.5 404, 50.2 399.8 M242 403 C182.5 401.1, 121.9 401.9, 47.1 402.1 M48 402 C38.3 400, 38 398.6, 36.4 392 M47.4 400.4 C41.4 402.5, 36.8 398.7, 36.1 391.5 M37.9 389.7 C33.7 376.8, 35.7 366.7, 37.2 339.9 M36.9 390.2 C36.5 371.2, 36.8 352.6, 35.5 342.1 M36 342 C37.5 332.4, 38.2 329.8, 48.4 331.8 M37.7 342.2 C37.2 336, 42.5 331.1, 46.4 332.2 M48 330 C48 330, 48 330, 48 330 M48 330 C48 330, 48 330, 48 330"/><text class="sk-t sk-b" x="145" y="360" font-size="20" text-anchor="middle">self-attention</text><text class="sk-t sk-cq" x="145" y="385.6" font-size="19.5" text-anchor="middle">meet the other words</text><path class="sk-l0" d="M143.4 325.6 C143.4 322.4, 145.2 316, 142.9 301.1 M145.6 325.6 C144.1 319.3, 144.6 313.9, 144.1 299.6"/><path class="sk-l0" d="M145.6 298.5 C146.6 301.5, 148.5 303.8, 151.4 310.3 M145.3 299.4 C146.9 302, 148.5 304.5, 151.6 310.2"/><path class="sk-l0" d="M145.1 299.6 C142.9 301.2, 142 303.9, 138.5 309.6 M144.7 299.1 C143.4 302.2, 141.6 304.7, 138.3 310.2"/><path class="sk-l0" d="M144.1 474.6 C145.3 464.6, 146.2 458.9, 146.9 433.2 M144.5 473.4 C145.2 463, 144.6 449.8, 145.5 431.8"/><path class="sk-l0" d="M144.2 431.8 C146.9 433.6, 146.9 437.2, 151.3 442.9 M145 432.3 C146.7 435.5, 149.1 438.9, 152 443"/><path class="sk-l0" d="M145.3 431.4 C143.3 434.7, 142.1 435.6, 138.3 443.9 M145.1 432 C143.1 435.7, 140.5 439, 138 442.9"/><path class="sk-f0" d="M48 478L242 478Q254 478 254 490L254 510Q254 522 242 522L48 522Q36 522 36 510L36 490Q36 478 48 478Z"/><path class="sk-l0" d="M47.7 479.6 C87.8 478.1, 126.8 475.5, 243.4 478.3 M48.7 477.2 C114.3 478.3, 181 479.2, 241.7 476.9 M242 478 C251.4 476.4, 251.8 481.5, 253.6 489.1 M243.9 476.5 C250.1 477.9, 254.1 480.9, 253.7 490.3 M252.3 488.3 C252.8 494.4, 255.5 500, 252.2 511.8 M253.4 489.5 C252.8 494.5, 253.6 498.8, 253.1 510.9 M254 510 C253.1 516.3, 249.4 523.9, 241.8 523.5 M254.1 509.3 C254 516.1, 251.9 519.7, 244.3 523.5 M241.4 520.6 C167.1 525, 96.1 524.2, 50.1 523.3 M242.1 522.9 C173.6 523.9, 104.1 523, 46.9 523 M48 522 C42.1 524, 37.8 515.9, 36.9 508.4 M46.7 520.9 C39.3 522.1, 38.3 517.3, 35.8 510.2 M35.3 509.2 C34.3 501.8, 35.8 495.5, 35.4 491.4 M35.3 510.2 C35.2 503.1, 36 494.8, 36.9 489.6 M36 490 C36 479.9, 40.9 478.4, 47.5 479.9 M36.3 489.6 C36.2 480.8, 40.8 477.4, 50.5 479.4 M48 478 C48 478, 48 478, 48 478 M48 478 C48 478, 48 478, 48 478"/><text class="sk-t" x="145" y="506.8" font-size="20" text-anchor="middle">+ positions</text><path class="sk-l0" d="M143.4 556.4 C143.5 549.9, 143.4 542.8, 143.4 525.5 M146.1 556.5 C144.4 545.3, 144.4 535.1, 145.1 527.9"/><path class="sk-l0" d="M145.6 526.7 C146.4 528.8, 147.7 531, 151.6 538.6 M144.7 526.9 C148 531.1, 150.4 535.3, 151.9 538.4"/><path class="sk-l0" d="M145.1 526.3 C144.4 528.5, 142.9 531.1, 138.7 537.9 M144.9 526.6 C143.7 529.1, 142.1 531.8, 138.7 538.3"/><text class="sk-t sk-b" x="145" y="584" font-size="20" text-anchor="middle">English words</text><path class="sk-l1" d="M144.1 173.4 C144.4 165.8, 143.5 156.1, 142.9 136 M145 172.3 C144.6 162.6, 145.6 154.6, 144.3 134.1"/><path class="sk-l1" d="M144.2 134.1 C146.9 136.4, 147.8 138.3, 151.4 145.2 M145.1 133.8 C146.3 136.5, 148.2 139.2, 151.6 145.1"/><path class="sk-l1" d="M145.3 133.7 C143.3 136, 143 138.4, 138.5 144.6 M145.3 134.3 C143.5 137.4, 141.7 140.2, 138.4 145"/><text class="sk-t" x="145" y="106" font-size="20" text-anchor="middle">one vector</text><text class="sk-t" x="145" y="128" font-size="20" text-anchor="middle">for each word</text><path class="sk-f2" d="M332 122L570 122Q582 122 582 134L582 414Q582 426 570 426L332 426Q320 426 320 414L320 134Q320 122 332 122Z"/><path class="sk-l2" d="M331.7 120.3 C380.2 119.1, 426.4 120.5, 571.6 122.9 M331.2 122.1 C401.4 122.8, 470.5 121.8, 570.6 121.4 M570 122 C576.3 121.3, 581.7 127.4, 579.9 132.6 M570.3 123.3 C578 123.8, 580.1 127, 579.8 134 M582.4 132.5 C582 240.6, 581.1 350.4, 582 415.3 M581.8 134.5 C580.3 220.3, 580.2 307.5, 582.5 414.5 M582 414 C582 422.1, 578.7 425.6, 570.7 427.5 M581.1 416.1 C583.4 421.3, 579.9 427.3, 572.4 427.8 M571.5 426.2 C489.7 426.5, 408 424.4, 333.8 426.3 M570.1 426.7 C475.4 423.5, 381.6 424.9, 332.8 425.7 M332 426 C325.4 427.6, 321.6 421.6, 321.4 413.2 M330 425.4 C326.3 425.6, 318.8 419.8, 319.6 412.8 M320.8 413 C321.3 324.4, 322.2 235.3, 321.6 134.4 M319.9 414.1 C321.9 322.1, 321.2 229.6, 320 133.3 M320 134 C318.5 127.8, 323.3 122.9, 330.6 124.1 M318.9 133 C319.2 126.6, 323 119.7, 333.5 122.6 M332 122 C332 122, 332 122, 332 122 M332 122 C332 122, 332 122, 332 122"/><text class="sk-t sk-b" x="548" y="150" font-size="22" text-anchor="middle">× 6</text><path class="sk-f0" d="M348 160L554 160Q566 160 566 172L566 210Q566 222 554 222L348 222Q336 222 336 210L336 172Q336 160 348 160Z"/><path class="sk-l0" d="M346.6 161.1 C387.6 162.2, 431 160.8, 553 159.4 M347.4 159.4 C411.9 162.1, 475.8 162.4, 553.1 159.1 M554 160 C563 158.8, 566 164.4, 564.2 171.8 M553.5 161.1 C563.4 158.5, 567.4 166.1, 564.3 171.2 M566.8 170.6 C565.2 185.6, 564.7 197.6, 564.4 211.6 M566.8 172.9 C566.4 180.9, 566.4 191.2, 565.2 209.7 M566 210 C568 216.5, 562.2 223.8, 554.8 221 M565 210 C564.7 218.9, 561 222.3, 553.6 223.1 M554.2 223 C479.2 219.5, 404.9 220.4, 349.9 222.7 M553.6 222.7 C506.3 220.6, 458.6 221.2, 348 221.8 M348 222 C342 221.7, 337.5 216, 336.2 208.7 M347.2 221.5 C337.7 220.8, 335.7 215.6, 337 211.5 M336.1 209.8 C336.9 197.5, 334.9 186.8, 334.1 173 M336.6 210.8 C335.8 201.9, 335.9 192.2, 335.6 171.9 M336 172 C335 161.9, 340.3 161.7, 348.3 159.6 M335.3 170.3 C335.1 163.4, 342.4 160.4, 347.9 158.4 M348 160 C348 160, 348 160, 348 160 M348 160 C348 160, 348 160, 348 160"/><text class="sk-t sk-b" x="451" y="185" font-size="20" text-anchor="middle">feed-forward</text><text class="sk-t sk-cq" x="451" y="210.6" font-size="19.5" text-anchor="middle">think alone</text><path class="sk-f1" d="M348 250L554 250Q566 250 566 262L566 300Q566 312 554 312L348 312Q336 312 336 300L336 262Q336 250 348 250Z"/><path class="sk-l1" d="M349.4 250.1 C389.2 253.3, 432.4 253, 554.2 251.8 M347.8 250.6 C417.7 248.4, 485.7 248.2, 553.5 250.8 M554 250 C561.3 248.3, 566.3 253.4, 564.6 263 M552.6 250.8 C559.8 250.3, 565.7 252, 564.7 260.4 M567.1 261.2 C567.5 271.7, 567.8 282.6, 567.2 301.6 M565.5 263.1 C566.5 271.3, 566.7 279.5, 566.1 300.9 M566 300 C565.6 309.3, 561.8 311.6, 554.9 312.9 M564.8 297.9 C567.1 310.5, 563.2 311.4, 555.8 312.4 M552.8 313.8 C473.6 311.4, 391.9 311.5, 349.9 313.2 M553 312.7 C499.4 311.5, 443.8 311.4, 347.2 311.9 M348 312 C338.1 314.1, 337.5 308.7, 335.1 298.1 M348.3 311.6 C338.1 310, 336.7 310.5, 338.4 299.1 M335.1 301 C334.8 291.5, 334 281.5, 334.4 263.5 M335.1 299.2 C336.4 285.9, 335.3 273.7, 335.2 262.8 M336 262 C335.4 252.5, 341.3 248, 350.1 251.5 M335.7 264 C334.9 252.2, 340.7 248, 346.3 251.1 M348 250 C348 250, 348 250, 348 250 M348 250 C348 250, 348 250, 348 250"/><text class="sk-t sk-b" x="451" y="275" font-size="20" text-anchor="middle">cross-attention</text><text class="sk-t sk-cq" x="451" y="300.6" font-size="19.5" text-anchor="middle">ask the English side</text><path class="sk-f0" d="M348 340L554 340Q566 340 566 352L566 390Q566 402 554 402L348 402Q336 402 336 390L336 352Q336 340 348 340Z"/><path class="sk-l0" d="M348.3 339.1 C390.9 339.6, 429.9 340.3, 555.3 340.2 M348.1 339.9 C421.6 339.6, 493.6 338.8, 553.9 340.6 M554 340 C564 342.1, 566.6 342.4, 565 354.2 M556.2 340.6 C561.2 342, 563.9 343.1, 565.2 349.7 M567.4 351.8 C565.5 365.3, 566.5 378.4, 565.5 391.6 M566.5 351 C565.5 367, 565.8 380.8, 566.9 390 M566 390 C567.6 397.7, 561.3 403.8, 555 400.4 M564.7 390.2 C564.4 397.1, 560.3 400.5, 552.9 401.7 M555.4 400.7 C509.3 402.4, 465.3 401.7, 349.9 403.6 M554.4 402.7 C492.4 400.5, 431.1 401.5, 348.3 402 M348 402 C338.7 402.2, 337.5 397.1, 333.9 392 M349.5 401.6 C338.6 404.3, 337.6 400.3, 334.8 391.8 M334.1 387.8 C337.1 381.1, 337.5 376.3, 334.8 354 M335.9 389.9 C337 379.7, 336.9 370.5, 337 351.5 M336 352 C335.8 343.1, 337.9 338.7, 347.5 339 M336.2 353.3 C334.8 346.1, 339 340.6, 349.8 338.9 M348 340 C348 340, 348 340, 348 340 M348 340 C348 340, 348 340, 348 340"/><text class="sk-t sk-b" x="451" y="365" font-size="20" text-anchor="middle">masked attention</text><text class="sk-t sk-cq" x="451" y="390.6" font-size="19.5" text-anchor="middle">only earlier words</text><path class="sk-l0" d="M450.1 335.8 C450.4 333.1, 452.1 331, 449.4 315.5 M451.5 337.1 C450.9 330.1, 451.4 322.8, 451.4 317.4"/><path class="sk-l0" d="M450.2 317.4 C452.7 318.6, 453 322, 457.6 328.5 M451.3 317.2 C453.4 321.4, 456.2 325.8, 458 328.2"/><path class="sk-l0" d="M451.3 317 C449.2 319.9, 448.2 322.2, 444.7 327.9 M450.7 316.9 C449.8 319.3, 448.2 321.5, 444 328.1"/><path class="sk-l0" d="M450.7 246.8 C451.4 244.8, 452.3 237.5, 449 228.9 M450.5 249 C451.2 242.3, 450.5 238.2, 450.5 226.5"/><path class="sk-l0" d="M450.4 227.7 C451.6 229.2, 453.2 230.8, 457.5 238.2 M451 227.1 C452.7 229.6, 454.8 232.7, 457.7 237.9"/><path class="sk-l0" d="M451.6 227.3 C449.6 228.9, 448.4 230.9, 444.5 237.6 M451.1 226.8 C448.7 229.8, 447.1 233.7, 444.5 237.8"/><path class="sk-l0" d="M451.3 473.8 C452.3 463.8, 452.3 456, 453 433 M451.7 474.8 C451.3 462.1, 451.7 448.5, 451.9 432.9"/><path class="sk-l0" d="M450.7 431.5 C452.1 434.8, 453.3 436.1, 457.3 442.9 M451.4 432 C453.1 435.9, 455.3 439, 457.4 443.4"/><path class="sk-l0" d="M450.2 432.7 C450.1 434.5, 448.5 436.2, 444.4 443.8 M450.7 431.7 C448.4 436, 446 439.9, 444.2 443.3"/><path class="sk-f0" d="M348 478L554 478Q566 478 566 490L566 510Q566 522 554 522L348 522Q336 522 336 510L336 490Q336 478 348 478Z"/><path class="sk-l0" d="M348.8 478.7 C387.8 477.2, 432.3 477, 555.4 478.1 M347.7 478.5 C424.7 477, 500 476.5, 554.1 478.1 M554 478 C560.3 479.5, 564.9 483.7, 564.5 490.8 M552.1 476.3 C560.4 477, 566.8 481.3, 564.6 490.1 M566.1 491.2 C566 494.7, 565.4 502.3, 566.9 511.3 M565.5 490.8 C565.5 496, 565.5 502.2, 566.5 509 M566 510 C565.6 519.1, 561.2 523.6, 551.9 521.6 M567.8 511.1 C567.9 518.1, 561.8 521.2, 554.6 519.8 M553.3 520.6 C502.6 520.9, 453 524.2, 349.8 520.2 M554.8 522.6 C503.6 524, 452.5 523, 347.6 521.2 M348 522 C339.7 520.4, 337.2 518.3, 335.3 511.3 M347.9 522.3 C337.8 521.5, 336.9 518.3, 333.7 508.5 M337.2 510.8 C335.7 503.9, 334.9 499.4, 334.2 488.2 M336.4 509.6 C336.7 503.8, 335.7 494.6, 334.9 489.4 M336 490 C335.5 482.2, 339.4 479.4, 347.4 478.5 M336.1 488.5 C338.4 482.4, 342.3 479.8, 349.1 479.3 M348 478 C348 478, 348 478, 348 478 M348 478 C348 478, 348 478, 348 478"/><text class="sk-t" x="451" y="506.8" font-size="20" text-anchor="middle">+ positions</text><path class="sk-l0" d="M450.7 555.6 C451.5 549.1, 450.5 544.4, 449.5 525.4 M451 555.8 C451.5 544.8, 450.3 532.3, 451.6 526.8"/><path class="sk-l0" d="M450.4 526.5 C453 528.5, 453.9 531.5, 457.6 538.5 M451.1 526.6 C452.3 529.4, 454 531.8, 458.1 538"/><path class="sk-l0" d="M451.6 527.6 C449.4 529.8, 447.6 531.7, 444.7 537.9 M451.3 527.1 C449 529.5, 447.6 532, 444.1 537.9"/><text class="sk-t sk-b" x="451" y="584" font-size="20" text-anchor="middle">German words so far</text><path class="sk-l2" d="M451.3 118.6 C452.4 111.8, 450.6 105.3, 449.1 85.9 M450 117.5 C451.7 108.9, 451.6 101.6, 450.8 83"/><path class="sk-l2" d="M450.7 83.8 C451.9 86.1, 454.1 88.9, 457.5 95.2 M450.8 84.3 C452.9 86.8, 454.6 90.2, 457.8 95.5"/><path class="sk-l2" d="M450.2 83.4 C449.9 85.8, 447.7 89, 444.6 94.5 M450.9 84 C448.8 86.9, 447.2 90.3, 444.5 95.4"/><text class="sk-t sk-b" x="451" y="70" font-size="20" text-anchor="middle">the next word</text><path class="sk-l1 sk-thick" d="M210.7 112.4 C221.9 113.9, 262.9 106.6, 276.7 121.2 C290.4 135.8, 289.1 176.3, 293.1 200 C297.1 223.6, 294.5 249.3, 300.7 262.9 C307 276.4, 325.5 278.1, 330.4 281.2 M209.9 111.8 C221.2 113.3, 262.1 107.1, 276.3 122 C290.4 136.8, 290.7 177.7, 294.8 201 C299 224.2, 295.5 247.9, 301.3 261.4 C307.1 274.8, 324.5 278.3, 329.5 281.6"/><path class="sk-l1" d="M331.9 282.2 C329.4 282.9, 327.4 283.7, 318.9 284.2 M332.2 282.3 C327.8 283.2, 323.7 283.6, 319 284.5"/><path class="sk-l1" d="M331.4 281.8 C330.9 280.1, 328.2 277.2, 323.9 272.5 M332.3 282 C329 278.6, 326.1 275, 323.8 271.8"/></svg><figcaption>In short: Figure 1 again, with plain names. Read each side from the bottom up.</figcaption></figure>

> [!PAPER] · §3
> [![The sentence under Figure 1, with stacked self-attention and point-wise, fully connected layers and left and right halves of Figure 1 highlighted](/img/papers/transformer/p2-overall.png)](/img/papers/transformer/p2-overall.png)
>
> **What it says:** the Transformer uses "stacked self-attention and point-wise, fully connected layers for both the encoder and decoder", shown in the "left and right halves of Figure 1".
>
> **What it means:**
>
> This sentence lists the only two kinds of blocks in the model. "Self-attention" lets the words of one sentence exchange information. "Point-wise, fully connected layers" then work on each word alone. "Stacked" means that the model repeats this pair many times.
>
> A useful way to see it: attention is a meeting where everyone listens to everyone. The point-wise layer is the time after the meeting, where each person thinks alone about what they heard. The Transformer alternates meeting and thinking, six times on each side.

## The encoder stack {§3.1}

> [!PAPER] · §3.1
> [![The Encoder paragraph of Section 3.1, with N = 6 identical layers, multi-head self-attention mechanism, position-wise, residual connection, LayerNorm(x + Sublayer(x)) and d_model = 512 highlighted](/img/papers/transformer/p2-encoder.png)](/img/papers/transformer/p2-encoder.png)
>
> **What it says:** the encoder is "a stack of N = 6 identical layers". Each layer has two sub-layers: "multi-head self-attention" and a "position-wise fully connected feed-forward network". Each sub-layer has a "residual connection" and layer normalization, so its output is "LayerNorm(x + Sublayer(x))". All outputs have "dmodel = 512" numbers.
>
> **What it means:**
>
> "Identical" means the same design, not the same weights. Each of the six layers has its own learned numbers. A sentence goes into layer 1, and its output goes into layer 2, and so on up to layer 6.
>
> The formula $$\text{LayerNorm}(x + \text{Sublayer}(x))$$ is the "Add & Norm" box of Figure 1. The sub-layer does not replace its input. It computes a change, and the model adds that change to the input. Then a layer norm puts the numbers back into a standard range. We explain both steps below.
>
> The last sentence is a rule that makes the additions possible. You can add two vectors only if they have the same length. So every sub-layer, and the embedding too, must give vectors of exactly 512 numbers. The paper calls this number $$d_{\text{model}}$$.

> [!DEFINITION] Layer and sub-layer
> A **layer** is one copy of the grey box of Figure 1. A **sub-layer** is one block inside it, such as attention or the feed-forward network, together with its Add & Norm. An encoder layer has two sub-layers; a decoder layer has three.

<figure class="fig"><svg viewBox="0 0 680 460" role="img" aria-label="One encoder layer of the released English to German model: multi-head self-attention, add the input, layer norm, feed-forward 512 to 2048 to 512, add the input, layer norm. Every arrow carries 12 vectors of 512 numbers."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">One encoder layer (the model has 6), for the 12 tokens of our sentence</text><rect class="box" x="210.0" y="48.0" width="240.0" height="36.0" rx="8"/><text class="t-note" x="330.0" y="71.0" text-anchor="middle">x: 12 × 512</text><rect class="box-2" x="210.0" y="108.0" width="240.0" height="36.0" rx="8"/><text class="t-note" x="330.0" y="131.0" text-anchor="middle">multi-head self-attention</text><line class="edge" x1="330.0" y1="84.0" x2="330.0" y2="106.0" marker-end="url(#ah)"/><rect class="box" x="210.0" y="168.0" width="240.0" height="36.0" rx="8"/><text class="t-note" x="330.0" y="191.0" text-anchor="middle">add: x + Sublayer(x)</text><line class="edge" x1="330.0" y1="144.0" x2="330.0" y2="166.0" marker-end="url(#ah)"/><rect class="box-1" x="210.0" y="228.0" width="240.0" height="36.0" rx="8"/><text class="t-note" x="330.0" y="251.0" text-anchor="middle">layer norm → 12 × 512</text><line class="edge" x1="330.0" y1="204.0" x2="330.0" y2="226.0" marker-end="url(#ah)"/><rect class="box-2" x="210.0" y="288.0" width="240.0" height="36.0" rx="8"/><text class="t-note" x="330.0" y="311.0" text-anchor="middle">feed-forward: 512 → 2048 → 512</text><line class="edge" x1="330.0" y1="264.0" x2="330.0" y2="286.0" marker-end="url(#ah)"/><rect class="box" x="210.0" y="348.0" width="240.0" height="36.0" rx="8"/><text class="t-note" x="330.0" y="371.0" text-anchor="middle">add: x + Sublayer(x)</text><line class="edge" x1="330.0" y1="324.0" x2="330.0" y2="346.0" marker-end="url(#ah)"/><rect class="box-1" x="210.0" y="408.0" width="240.0" height="36.0" rx="8"/><text class="t-note" x="330.0" y="431.0" text-anchor="middle">layer norm → 12 × 512</text><line class="edge" x1="330.0" y1="384.0" x2="330.0" y2="406.0" marker-end="url(#ah)"/><path class="edge" d="M210.0,66 H170.0 V186 H208.0" fill="none" marker-end="url(#ah)"/><text class="t-tick" x="162.0" y="130.0" text-anchor="end">residual</text><path class="edge" d="M210.0,246 H170.0 V366 H208.0" fill="none" marker-end="url(#ah)"/><text class="t-tick" x="162.0" y="310.0" text-anchor="end">residual</text><text class="t-tick" x="466.0" y="130.0" text-anchor="start">sub-layer 1: 1,050,624 weights</text><text class="t-tick" x="466.0" y="310.0" text-anchor="start">sub-layer 2: 2,099,712 weights</text><text class="t-tick" x="466.0" y="250.0" text-anchor="start">layer norm: 1,024 weights</text><text class="t-tick" x="466.0" y="430.0" text-anchor="start">layer norm: 1,024 weights</text></svg><figcaption>One encoder layer of our model, with the real shapes for our sentence of 12 tokens. The two curved arrows are the residual connections. The weight counts come from the released model.</figcaption></figure>

Our script follows the 12 tokens through the six encoder layers:

```text
  embedding lookup           (1, 12, 512)
  times sqrt(d_model) = 22.627, plus positions (12, 512)  -> (1, 12, 512)
  after encoder layer 1      (1, 12, 512)
  after encoder layer 2      (1, 12, 512)
  after encoder layer 3      (1, 12, 512)
  after encoder layer 4      (1, 12, 512)
  after encoder layer 5      (1, 12, 512)
  after encoder layer 6      (1, 12, 512)
  encoder output z           (1, 12, 512)  (one vector of 512 numbers per input token)
```

The first number, 1, is the batch: one sentence. The shape never changes. Twelve vectors of 512 numbers go in, and twelve vectors of 512 numbers come out of each layer. What changes is the content: at the end, each vector also carries information about the other words of the sentence. This final set is the $$z$$ of Section 3.

In the sections below, we write each block of this layer as our own short Python function. Next to it is the library's version of the same block. At the end, we stack our functions into a full encoder and compare its $$z$$ with the library's $$z$$. All of that code is in `tx_part2_scratch.py`. It starts from the same sentence and turns it into a tensor of token ids:

```text
sentence: The cat sat on the mat because it was tired.
ids (1, 12): [36, 12064, 10369, 32, 4, 19160, 433, 56, 58, 15871, 3, 0]
```

The shape (1, 12) means one sentence of 12 token ids. Keep the number 12 in mind. It is $$n$$, the length of the sentence, in every shape below.

### The residual connection

Imagine you edit a document with "track changes" on. You do not write the document again. You only write your changes, and the editor adds them to the old text. If you have nothing useful to add, the document stays as it was.

A residual connection does the same for a vector. The sub-layer reads $$x$$ and computes a change. The output is the old vector plus the change:

$$
y = x + \text{Sublayer}(x)
$$

Here $$x$$ is the vector that enters, $$\text{Sublayer}(x)$$ is what attention or the feed-forward network computes from it, and $$y$$ is the result. For example, if $$x = (2, 0)$$ and the sub-layer returns $$(0.5, -1)$$, then $$y = (2.5, -1)$$.

Why is this useful? In a deep stack, a network without this path must pass all the information through every block. The path "around" the block keeps the original vector always available. In training, the error signal can also flow back along this direct path, so the lower layers keep learning. The paper takes the idea from ResNet, its reference [11].

Our model shows how much each sub-layer adds. The vectors that enter layer 1 have a length of 11 to 20. The attention outputs have a length of about 3 to 10:

```text
  x (layer input) norm per token: 19.5 18.9 19.6 19.7 14.0 18.3 19.8 20.2 20.3 18.5 15.0 11.4
  attention output norm per token: 9.7 3.7 3.7 9.3 9.3 3.2 3.9 10.4 6.5 2.9 10.1 7.2
  cosine(x, LayerNorm(x + attn)) per token: 0.67 0.71 0.76 0.71 0.62 0.74 0.77 0.72 0.81 0.74 0.66 0.68
```

The change is smaller than the input, so the output still points in a similar direction. The cosine of 0.62 to 0.81 between input and output measures this (1 would be "same direction"). The layer edits the vector; it does not rewrite it.

> [!DEFINITION] Norm (length) of a vector
> The square root of the sum of the squares of its numbers. The vector $$(3, 4)$$ has the norm $$\sqrt{9 + 16} = 5$$. **Cosine similarity** compares two vectors by direction only: 1 means the same direction, 0 means at right angles.

### The residual wrapper in code

In code, the residual connection with its layer norm is one line. We write it as a function with two arguments, the sub-layer and the norm. The same wrapper goes around attention and around the feed-forward network:

```python
def add_and_norm(x, sublayer, norm):
    """The residual wrapper of §3.1: LayerNorm(x + Sublayer(x))."""
    return norm(x + sublayer(x))
```

`sublayer` and `norm` are functions. The line reads like the paper's formula: compute `sublayer(x)`, add it to `x`, then normalize the sum. In our sentence, `x` has the shape (1, 12, 512), and `sublayer(x)` must have the same shape, or the addition fails. This is the $$d_{\text{model}}$$ rule in practice.

A common mistake is to write `norm(sublayer(x))` and forget the `+ x`. The code still runs, and the shapes still fit, but the direct path is gone. In a deep stack, such a model is much harder to train. With the released weights, its outputs would be wrong.

Another mistake is the order. `x + sublayer(norm(x))` is the "pre-norm" form of later models, explained below. It needs different weights, so it does not match this model.

### Layer normalization

After each addition, the numbers of a vector can drift: one layer may make them large, another small. Layer normalization resets each vector to a standard scale, like a sound engineer who sets each track to the same volume before the mix.

For one vector $$v$$ of $$d$$ numbers:

$$
\text{LayerNorm}(v) = \gamma \odot \frac{v - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta,
\qquad \mu = \frac{1}{d}\sum_{j=1}^{d} v_j,
\qquad \sigma^2 = \frac{1}{d}\sum_{j=1}^{d} (v_j - \mu)^2
$$

Read it from left to right. $$\mu$$ is the mean of the $$d$$ numbers, and $$\sigma^2$$ is their variance (the mean squared distance from $$\mu$$). Subtract the mean and divide by the standard deviation $$\sigma$$: now the vector has mean 0 and standard deviation 1. The small $$\epsilon$$ avoids a division by zero. Then $$\gamma$$ and $$\beta$$, two learned vectors of $$d$$ numbers, let the model scale and move each number again where that helps. The sign $$\odot$$ means "multiply number by number".

A tiny example with $$d = 4$$ and $$v = (2, 0, -1, 3)$$. The mean is $$\mu = 4/4 = 1$$. The squared distances are $$1, 1, 4, 4$$, so $$\sigma^2 = 10/4 = 2.5$$ and $$\sigma = 1.581$$. The normalized vector is $$(0.632, -0.632, -1.265, 1.265)$$, with mean 0 and standard deviation 1.

The word "layer" in the name means that the statistics come from the numbers of one vector, for one token. They do not mix tokens or sentences. In our model, for the token "sat" after the first addition, the 512 numbers had mean 0.208 and standard deviation 0.836. We computed the layer norm by hand and compared it with the model's own layer:

```text
  token 2 (▁sat): x + attn has mean 0.208 and std 0.836
  max |layer norm by hand - library layer norm| = 4.77e-07
  max |our layer 1 output - library layer 1 output| = 0.00e+00
```

The second line is the full test. We rebuilt encoder layer 1 from the formula $$\text{LayerNorm}(x + \text{Sublayer}(x))$$, twice, with the model's own weights. Our output and the library's output agree exactly. This confirms that the released model uses the same order as the paper: first add, then normalize.

The order matters. Here, the layer norm sits after the addition, on the main path. Many later models move it before the sub-layer, to the form $$x + \text{Sublayer}(\text{LayerNorm}(x))$$, which is easier to train in very deep stacks. The 2017 paper uses the form after the addition.

### Layer normalization in code

The check above used the model's layer norm on one token. Here is our own function for all 12 tokens at once, our **Method 1**. Each line is one symbol of the formula:

```python
def layer_norm(x, gamma, beta, eps=1e-5):
    """Method 1: normalise each token vector over its own d_model numbers."""
    mu = x.mean(dim=-1, keepdim=True)                       # (1, n, 1): one mean per token
    var = ((x - mu) ** 2).mean(dim=-1, keepdim=True)        # (1, n, 1): divide by d, not d - 1
    x_hat = (x - mu) / torch.sqrt(var + eps)                # mean 0, standard deviation 1
    return gamma * x_hat + beta                             # learned scale and shift, (d_model,) each
```

`dim=-1` means "along the last axis", the 512 numbers of one token. So `mu` has one mean for each of the 12 tokens. `keepdim=True` keeps that axis with size 1, so `mu` has the shape (1, 12, 1), not (1, 12). Then `x - mu` works: PyTorch repeats the one mean over the 512 numbers of its token. This repetition is called **broadcasting**, and it appears in almost every line of Transformer code.

> [!DEFINITION] Broadcasting
> PyTorch's rule for maths between tensors of different shapes. An axis of size 1 is repeated to match the other tensor. A (1, 12, 1) tensor of means minus a (1, 12, 512) tensor subtracts each token's mean from all 512 of its numbers.

**Method 2** is the model's own `nn.LayerNorm`. We feed both the input of layer 1, the 12 vectors of embedding plus position:

```python
L0 = enc.layers[0]
ln = L0.self_attn_layer_norm                                 # an nn.LayerNorm(512) with eps = 1e-5
with torch.no_grad():
    v = x0 + 0.0                                             # any (1, 12, 512) tensor works; we use layer 1's input
    ln_ours = layer_norm(v, ln.weight, ln.bias, ln.eps)
    ln_lib = ln(v)                                           # Method 2
    x_hat = layer_norm(v, torch.ones(d_model), torch.zeros(d_model))
```

```text
== 3. layer normalization
  input (1, 12, 512): token 1 ("▁cat") mean 0.255, std 0.794
  after normalising (before gamma, beta): mean -2.6e-08, std 1.0000
  gamma: mean 1.167, range 0.113 to 1.997; beta: mean -0.006
  max |ours - nn.LayerNorm| = 7.15e-07
  mistake, dividing by d - 1 (torch.var default): max |wrong - nn.LayerNorm| = 3.70e-03
```

Read the output from the top. The token "cat" enters with mean 0.255 and standard deviation 0.794. After the normalising step, its mean is 0 (the $$-2.6 \times 10^{-8}$$ is rounding) and its standard deviation is exactly 1.

Then $$\gamma$$ and $$\beta$$ act. The learned $$\gamma$$ is not 1 everywhere: its mean is 1.167, and it ranges from 0.113 to 1.997. So the model keeps some of the 512 numbers small and makes others large. Our function and `nn.LayerNorm` agree to $$7 \times 10^{-7}$$.

The last line is a real trap. `torch.var` divides by $$d - 1$$ by default, the "unbiased" variance of statistics. Layer norm divides by $$d$$. With $$d = 512$$, the difference is small, 0.0037 at most here. But it is not rounding: it is a bug, and it grows through six layers. Our function avoids it by computing the mean of the squares itself.

> [!DEFINITION] Mean, variance and standard deviation
> The **mean** is the average. The **variance** is the average of the squared distances from the mean. The **standard deviation** is the square root of the variance: a typical distance from the mean.

## The decoder stack {§3.1}

> [!PAPER] · §3.1
> [![The Decoder paragraph of Section 3.1, with inserts a third sub-layer, over the output of the encoder stack, prevent positions from attending to subsequent positions and offset by one position highlighted](/img/papers/transformer/p2-decoder.png)](/img/papers/transformer/p2-decoder.png)
>
> **What it says:** the decoder is also "a stack of N = 6 identical layers". It "inserts a third sub-layer" that attends "over the output of the encoder stack". Its self-attention is changed "to prevent positions from attending to subsequent positions", and the output embeddings are "offset by one position".
>
> **What it means:**
>
> The decoder layer has the same two sub-layers as the encoder layer, plus one in the middle. That middle sub-layer is the bridge of Figure 1. Its questions come from the German side, and its answers come from the 12 English vectors of $$z$$. Our script counts its cost: a decoder layer has 1,051,648 more weights than an encoder layer, which is one more attention block.
>
> The two last phrases solve one problem. In training, the model sees the whole German sentence at once, to train all positions in parallel. But at position 5, it must not read word 5 or any later word. That would be cheating, and in real use those words do not exist yet. So the self-attention of the decoder hides all later positions. [Part 3](part-3-attention.md) shows this mask in detail.
>
> "Offset by one position" is the other half of the trick. The decoder input is the German sentence moved one step to the right, with a start token in front. So at each position, the model reads the words before it and predicts the word at that position.

Our model shows the shift. The decoder starts from a start token, which is `<pad>` in MarianMT, and the output ends with `</s>`:

```text
  output tokens: <pad> ▁Die ▁Katze ▁saß ▁auf ▁der ▁Matt e , ▁weil ▁sie ▁müde ▁war . </s>
```

From `<pad>`, the model predicted `▁Die`. From `<pad> ▁Die`, it predicted `▁Katze`, and so on. The word "Matte" became two tokens, `▁Matt` and `e`, because the vocabulary has no single token for it.

## The feed-forward network {§3.3}

> [!PAPER] · §3.3
> [![Section 3.3, Position-wise Feed-Forward Networks, with applied to each position separately and identically, two linear transformations with a ReLU activation, different parameters, two convolutions with kernel size 1 and d_ff = 2048 highlighted, and Equation 2](/img/papers/transformer/p2-ffn.png)](/img/papers/transformer/p2-ffn.png)
>
> **What it says:** each layer has a feed-forward network, "applied to each position separately and identically". It is "two linear transformations with a ReLU activation" in between: $$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$. Each layer has "different parameters". The inner size is "dff = 2048".
>
> **What it means:**
>
> After the meeting (attention), each token thinks alone. The same small network runs on each of the 12 vectors, one at a time. "Identically" means that all positions use the same weights, so the word in position 1 and the word in position 9 get the same treatment.
>
> The network makes each vector wider and then narrow again: 512 numbers go to 2048, and then back to 512. The wide middle gives the model room to compute many features of each token. The ReLU in the middle sets the negative numbers to zero, so the network is not one big linear function.
>
> "Two convolutions with kernel size 1" is the same idea in the words of image models. A convolution of size 1 looks at one position at a time. It is a second name for "the same small network at each position".

<figure class="fig sketch"><svg viewBox="0 0 600 350" role="img" aria-label="The feed-forward network runs on each word alone. It makes 512 numbers into 2048, sets the negative ones to zero, and goes back to 512."><path class="sk-f1" d="M26 52L78 52Q90 52 90 64L90 92Q90 104 78 104L26 104Q14 104 14 92L14 64Q14 52 26 52Z"/><path class="sk-l1" d="M23.8 50.6 C38.3 52.6, 46.9 52.3, 76.3 50.6 M25.4 51.8 C43.2 52.3, 63 52.4, 77.9 51.2 M78 52 C85.1 50.6, 89.7 55.7, 90.5 65.7 M78.7 52.6 C88.4 51.5, 90.5 55.7, 90.7 66.2 M90 65.9 C90.6 74.5, 91.2 81.5, 89.6 94 M89.3 64.1 C89.1 72, 90.4 78.3, 90.4 92.9 M90 92 C88.6 99.7, 85.1 103.9, 76.7 106.2 M91.3 92.6 C88.9 98.7, 83.5 105, 75.7 101.7 M78.2 103.5 C60 105.1, 38.5 103.4, 28.2 105.3 M77 105 C65.8 103.8, 52.4 104.2, 27 103.8 M26 104 C19.6 105.8, 16 99.5, 12.3 90.6 M27.5 102.3 C18.5 106.1, 13 101.1, 16.3 93.2 M13.6 93.7 C16.1 81, 15.7 75.3, 14.4 65.3 M13.5 90.9 C13.4 80.9, 13.9 71.5, 14.3 64.6 M14 64 C14.7 57.7, 18.5 50.4, 27.3 50 M14.8 65.6 C15.5 55.3, 18.8 52.8, 27.6 53.7 M26 52 C26 52, 26 52, 26 52 M26 52 C26 52, 26 52, 26 52"/><text class="sk-t sk-b" x="52" y="84.8" font-size="20" text-anchor="middle">cat</text><path class="sk-l1" d="M94.9 79.9 C99 77, 106.9 77.9, 121.6 79.3 M93.8 77 C105 77.3, 114.4 78.9, 122.4 76.9"/><path class="sk-l1" d="M121.9 78.3 C120.2 78.7, 117.2 80.8, 111.2 84.5 M122.1 78.1 C117.6 80.4, 113.6 83.3, 111.2 85"/><path class="sk-l1" d="M121.4 77.9 C119.3 77.2, 117.7 75.5, 110.1 72 M122.2 77.9 C119.4 76.2, 117.2 74.9, 110.5 71.5"/><path class="sk-f1" d="M128 64L290 40L290 116L128 92Z"/><path class="sk-l1" d="M129.6 62.5 C160.7 59.6, 194.6 55, 289.2 40.3 M129 65 C167.1 57.8, 205.3 51.9, 289.6 40.3 M291 40.8 C291 71.5, 290.6 101.8, 289.2 114.3 M289.2 39.1 C290.2 67.4, 289.4 93.9, 290.5 115.9 M289.5 117.8 C228.7 111, 170.7 99.9, 128.2 91.5 M289.6 116.5 C234.9 107.4, 182.5 98.2, 128.4 92.5 M128.1 93 C130.1 81.2, 126.7 74.3, 126.4 62.6 M128.4 93.1 C127.1 87.2, 126.7 80.8, 128.9 65"/><path class="sk-f1" d="M302 40L464 64L464 92L302 116Z"/><path class="sk-l1" d="M302.3 41.7 C332.1 46, 365.7 52.2, 464.5 62.6 M301.1 40.2 C343.9 46.6, 385.1 51.8, 464 64 M464.5 65.1 C462.9 70.7, 463.2 73.9, 462.6 91.5 M464.6 63.3 C464.2 70.9, 464.5 75.6, 463.9 91.1 M462.5 91.4 C399.4 102.8, 340.3 113.8, 302 117.3 M463.6 91.2 C413.6 100.4, 363.9 108.7, 302.3 115.5 M303.5 114.5 C303.5 97.3, 302.7 79.4, 303.2 39.5 M301.6 117.1 C301.3 87.3, 301.4 60.7, 302.3 40.9"/><path class="sk-l1" d="M469.1 78.6 C475.4 76.8, 482 79.4, 499.9 79.2 M469.5 77.4 C477.5 78.8, 484.6 77.2, 498.5 77.8"/><path class="sk-l1" d="M497.2 77.8 C496.3 78.7, 492.8 81.4, 486.4 84.5 M498 78.3 C494.3 80.1, 491.4 82.1, 487.2 84.5"/><path class="sk-l1" d="M498.3 77.4 C495.5 77.1, 493.4 74.5, 486.9 72 M498.1 78 C494.6 76, 490.6 73.6, 486.6 71"/><path class="sk-f1" d="M516 52L574 52Q586 52 586 64L586 92Q586 104 574 104L516 104Q504 104 504 92L504 64Q504 52 516 52Z"/><path class="sk-l1" d="M515.7 53.6 C528.6 52.5, 540.4 50, 575.4 52.3 M516.7 51.2 C535.8 52.1, 556 53.1, 573.7 50.9 M574 52 C583.4 50.4, 583.8 55.5, 585.6 63.1 M575.9 50.5 C582.1 51.9, 586.1 54.9, 585.7 64.3 M584.3 62.3 C584.8 70.7, 587.5 78.4, 584.2 93.8 M585.4 63.5 C584.8 70.4, 585.5 76.6, 585.1 92.9 M586 92 C585.1 98.3, 581.4 105.9, 573.8 105.5 M586.1 91.3 C586 98.1, 583.9 101.7, 576.3 105.5 M573.4 102.6 C550.4 106.2, 530.8 105.4, 518.1 105.3 M574.1 104.9 C553.7 104.9, 532.3 103.9, 514.9 105 M516 104 C510.1 106, 505.8 97.9, 504.9 90.4 M514.7 102.9 C507.3 104.1, 506.3 99.3, 503.8 92.2 M503.3 91.2 C502.3 80.7, 503.8 71.3, 503.4 65.4 M503.3 92.2 C503.2 82.2, 504 71, 504.9 63.6 M504 64 C504 53.9, 508.9 52.4, 515.5 53.9 M504.3 63.6 C504.2 54.8, 508.8 51.4, 518.5 53.4 M516 52 C516 52, 516 52, 516 52 M516 52 C516 52, 516 52, 516 52"/><text class="sk-t sk-b" x="545" y="84.8" font-size="20" text-anchor="middle">cat</text><path class="sk-f3" d="M26 144L78 144Q90 144 90 156L90 184Q90 196 78 196L26 196Q14 196 14 184L14 156Q14 144 26 144Z"/><path class="sk-l3" d="M24.4 144.4 C34.8 144.1, 45.1 142.8, 76.4 142.5 M27.1 144.5 C44.3 144.3, 63.2 144.6, 78.1 144.9 M78 144 C85.7 141.9, 88.1 146.5, 89.9 156.3 M79 142.3 C87.5 145.6, 88.4 147.9, 90.1 155.5 M88.6 154.9 C91.2 163.8, 90.1 166.8, 91 185.8 M90.4 155.7 C89.8 166.6, 90.7 179.1, 90 183.9 M90 184 C91.1 193.1, 85 195.7, 77.9 195 M89.9 185.6 C92.4 191.7, 85 197.8, 77.4 196.9 M75.9 195.4 C69.4 196.7, 58.4 195, 28.1 197.8 M77.4 196.9 C58.2 195.5, 38.6 195.8, 26.2 197.1 M26 196 C16.2 196, 15.7 192.7, 13.7 181.9 M25.9 195 C17.7 195.3, 12.2 191.1, 15.2 181.8 M12.3 184.3 C14.6 176.3, 13 162.9, 13.8 157.9 M14 184.8 C13.8 177.1, 13.4 168, 14.4 156.5 M14 156 C14.5 146.5, 20 145.1, 27.3 143.4 M14.7 154.9 C14.1 145.6, 17.1 146, 26.9 143.2 M26 144 C26 144, 26 144, 26 144 M26 144 C26 144, 26 144, 26 144"/><text class="sk-t sk-b" x="52" y="176.8" font-size="20" text-anchor="middle">sat</text><path class="sk-l3" d="M95.6 169.3 C99.9 168.6, 105.1 168.5, 121.7 171.2 M93.3 169.7 C105.8 169.3, 116.1 169, 122.6 170.6"/><path class="sk-l3" d="M122.1 169.3 C120.5 170.6, 118.1 172.3, 111.2 176.5 M121.9 169.6 C119.8 171.2, 117.3 173, 111.2 176.8"/><path class="sk-l3" d="M121.7 170.5 C119.6 169.1, 117.1 167, 110.1 164 M122 170.1 C119.4 168.2, 117.2 166.9, 110.6 163.3"/><path class="sk-f3" d="M128 156L290 132L290 208L128 184Z"/><path class="sk-l3" d="M125.8 156.3 C161.6 151.1, 192.9 145.5, 289.3 132.3 M128.4 155.5 C167.6 151, 208.5 145.1, 289.8 131.8 M290.3 131.2 C289.3 162, 292.1 189.6, 291.3 209.9 M290.3 131.1 C289.6 149.9, 291.2 168.6, 290.6 207.3 M287.9 207.5 C238.6 201.7, 184.2 194.4, 126.4 183.5 M290.2 209.1 C242.8 201.3, 195.8 194.6, 127.7 185 M129 181.9 C126.6 177.7, 126.2 171.3, 128.5 154.5 M128.6 185.1 C127.3 177.6, 128 169.6, 127.2 156.8"/><path class="sk-f3" d="M302 132L464 156L464 184L302 208Z"/><path class="sk-l3" d="M302.9 131.1 C333.5 137.5, 368.9 142.7, 464.6 154.5 M302.8 132.9 C346.4 138.4, 390.4 144.3, 464.3 155.5 M463.8 155.5 C462.3 168, 465.8 179.7, 464.7 182.8 M463.5 155.4 C464.3 164.6, 464.9 172.6, 463.9 184.8 M465.3 185.4 C409.1 195.8, 353.6 204.2, 300.2 209.2 M464.3 183.8 C419.2 190.3, 377 196.8, 301.6 207.9 M300 207.8 C302.9 184.9, 300.6 163.1, 300.9 131.4 M301.8 209.1 C301.4 193.3, 300.4 176.3, 302.8 132.8"/><path class="sk-l3" d="M469.7 168 C476.3 168.4, 480.2 170, 499.9 171.1 M469 170.1 C478.3 170.8, 486.3 169.6, 498.7 169.2"/><path class="sk-l3" d="M497.4 170.4 C495.1 172.1, 493.7 172.9, 486.5 176.5 M497.8 169.7 C494.3 172.2, 490.7 174.5, 486.5 176.3"/><path class="sk-l3" d="M498.6 170 C495.8 169, 494.4 167.5, 486.9 164 M497.9 170.2 C494.7 168, 490.6 165.6, 486.7 163.6"/><path class="sk-f3" d="M516 144L574 144Q586 144 586 156L586 184Q586 196 574 196L516 196Q504 196 504 184L504 156Q504 144 516 144Z"/><path class="sk-l3" d="M516.3 143 C529.5 144.1, 538.6 144.9, 575.5 144.2 M516.1 143.9 C537.1 144, 556.4 143.1, 573.9 144.6 M574 144 C584 146.1, 586.6 146.4, 585 158.2 M576.2 144.6 C581.2 146, 583.9 147.1, 585.2 153.7 M587.4 155.8 C585.4 165.5, 586.4 174.9, 585.5 185.6 M586.5 155 C585.5 167.3, 585.8 177.5, 586.9 184 M586 184 C587.6 191.7, 581.3 197.8, 575 194.4 M584.7 184.2 C584.4 191.1, 580.3 194.5, 572.9 195.7 M575.5 194.5 C560.7 197.7, 548.2 197, 518.1 197.8 M574.5 196.8 C556.8 195.1, 539.9 196.3, 516.3 196 M516 196 C506.7 196.2, 505.5 191.1, 501.9 186 M517.5 195.6 C506.6 198.3, 505.6 194.3, 502.8 185.8 M502.1 181.8 C505.2 177.2, 505.5 174.4, 502.8 158 M503.9 183.9 C505 176.3, 504.9 169.7, 505 155.5 M504 156 C503.8 147.1, 505.9 142.7, 515.5 143 M504.2 157.3 C502.8 150.1, 507 144.6, 517.8 142.9 M516 144 C516 144, 516 144, 516 144 M516 144 C516 144, 516 144, 516 144"/><text class="sk-t sk-b" x="545" y="176.8" font-size="20" text-anchor="middle">sat</text><path class="sk-f4" d="M26 236L78 236Q90 236 90 248L90 276Q90 288 78 288L26 288Q14 288 14 276L14 248Q14 236 26 236Z"/><path class="sk-l4" d="M25.1 233.8 C35.7 235.7, 47.8 237.8, 76.4 234.5 M26.5 235.1 C45.4 236.2, 65.5 236.9, 78.4 236.4 M78 236 C86.3 237.6, 90.8 241.8, 89.4 247 M79.3 236.4 C86.7 234.7, 91.3 240.1, 89.6 250 M91.7 248.4 C91.8 258.7, 89.1 263.3, 87.9 277.6 M89.3 247.2 C89.7 257.9, 90.3 266.5, 89.6 275 M90 276 C89.2 282.1, 84.9 287.5, 79.2 288.3 M88.6 274.1 C90.8 284.7, 86.5 285.5, 79.1 287 M78 287.4 C64 289.6, 53 288, 28.1 285.9 M77.9 288.7 C61 288, 43.4 288.3, 25.4 288.2 M26 288 C17.2 286.3, 15.5 285.9, 15.1 277.5 M24.2 287.7 C17 289.5, 11.5 286.1, 14.2 275.5 M15.4 275 C13.1 267.2, 14.7 254.8, 13.2 246.1 M14.6 276.5 C13.3 265.5, 14.3 255.4, 14.6 248.4 M14 248 C14.2 239.6, 17 235.4, 27.2 236.9 M14.6 248.6 C12.6 240.9, 20.4 234.2, 26.2 237.6 M26 236 C26 236, 26 236, 26 236 M26 236 C26 236, 26 236, 26 236"/><text class="sk-t sk-b" x="52" y="268.8" font-size="20" text-anchor="middle">mat</text><path class="sk-l4" d="M91.8 263.1 C100.8 260.2, 103.4 263.5, 121.8 263.1 M94.9 262.4 C104.4 262.1, 115.6 262.2, 122.8 262.1"/><path class="sk-l4" d="M122.3 262 C119.3 264, 117.4 265.4, 111.2 268.5 M121.7 261.9 C119.8 263.4, 117.3 264.6, 110.5 268.6"/><path class="sk-l4" d="M121.9 261.6 C119.9 260.9, 118 258.5, 110.2 256 M121.8 262.4 C119.4 260.2, 116.5 258.9, 110.7 255.1"/><path class="sk-f4" d="M128 248L290 224L290 300L128 276Z"/><path class="sk-l4" d="M126.4 250.1 C158.2 242.7, 191.3 236, 289.3 224.2 M127.9 248.2 C169.7 242.2, 213.3 236.3, 290 223.3 M289.6 225.9 C287.6 248, 289.1 277.3, 289 301.2 M289.2 223.1 C289.2 247.6, 288.9 273.6, 290.7 301 M290.7 301.5 C243.6 292.4, 197.1 289, 129 275.4 M290.8 299.5 C248 293.2, 208.5 286.6, 127 275.2 M129.8 275.2 C126.8 268.5, 129.3 261.4, 126.2 246.5 M128.8 277 C128.3 268, 127.9 260.6, 127.6 248.7"/><path class="sk-f4" d="M302 224L464 248L464 276L302 300Z"/><path class="sk-l4" d="M303.6 224.9 C334.3 229, 367.1 233.2, 464.7 246.4 M302.3 223.4 C346.8 228, 393.4 236.7, 464.5 247 M463.1 245.8 C465.4 259.6, 463.3 269.8, 462.3 274 M464.6 247.4 C464.5 258.3, 463.1 269.6, 464 276.3 M463.7 275.1 C413.8 284.4, 366.2 290.1, 302.8 301.2 M464.9 276.4 C426.9 282.3, 390.1 289.2, 301 300.4 M300.8 301.1 C300 272.5, 300.6 242.3, 303 223.3 M302 301 C301.5 281.8, 301.7 263.6, 301 224.7"/><path class="sk-l4" d="M470.3 261.8 C477.2 260, 482.9 260.5, 500 263 M470.7 262.8 C479.1 262.8, 488 262, 498.9 262.9"/><path class="sk-l4" d="M497.7 261.5 C495.5 263.9, 493.2 264.4, 486.5 268.4 M498.4 262 C494.3 264.4, 490.7 266.1, 486.6 268.9"/><path class="sk-l4" d="M497.2 262.7 C496 260.9, 493.6 259, 486.9 256 M497.7 261.7 C493.9 259.8, 489.9 257.5, 486.7 255.4"/><path class="sk-f4" d="M516 236L574 236Q586 236 586 248L586 276Q586 288 574 288L516 288Q504 288 504 276L504 248Q504 236 516 236Z"/><path class="sk-l4" d="M516.9 236.8 C525.9 235.6, 541.2 235.5, 575.6 236.1 M515.6 236.6 C538.3 235.9, 558.9 235.3, 574.1 236.1 M574 236 C580.3 237.5, 584.9 241.7, 584.5 248.8 M572.1 234.3 C580.4 235, 586.8 239.3, 584.6 248.1 M586.1 249.2 C586 254.8, 585.4 264.6, 586.9 277.3 M585.5 248.8 C585.4 256.3, 585.4 264.9, 586.5 275 M586 276 C585.6 285.1, 581.2 289.6, 571.9 287.6 M587.8 277.1 C587.9 284.1, 581.8 287.2, 574.6 285.8 M573.2 286.4 C559.5 286.3, 546.9 290, 518.1 286 M575 288.6 C560 289.1, 545.3 288, 515.5 287.1 M516 288 C507.7 286.4, 505.2 284.3, 503.3 277.3 M515.9 288.3 C505.8 287.5, 504.9 284.3, 501.7 274.5 M505.2 276.8 C503.6 268.1, 502.8 261.9, 502.2 246.2 M504.4 275.6 C504.6 266.9, 503.7 254.9, 502.9 247.4 M504 248 C503.5 240.2, 507.4 237.4, 515.4 236.5 M504.1 246.5 C506.4 240.4, 510.3 237.8, 517.1 237.3 M516 236 C516 236, 516 236, 516 236 M516 236 C516 236, 516 236, 516 236"/><text class="sk-t sk-b" x="545" y="268.8" font-size="20" text-anchor="middle">mat</text><text class="sk-t sk-b" x="128" y="26" font-size="20" text-anchor="middle">512</text><text class="sk-t sk-b" x="296" y="26" font-size="20" text-anchor="middle">2048</text><text class="sk-t sk-b" x="464" y="26" font-size="20" text-anchor="middle">512</text><text class="sk-t" x="300" y="336" font-size="20" text-anchor="middle">The same small network for every word.</text></svg><figcaption>In short: each word goes from 512 numbers to 2048 and back to 512, alone. In the wide middle, the ReLU sets negative numbers to 0.</figcaption></figure>

> [!DEFINITION] Linear transformation
> A multiplication by a matrix of learned weights, plus a learned vector called the **bias**: $$xW + b$$. It turns a vector of one size into a vector of another size. Each number of the output is a weighted sum of all the numbers of the input.

> [!DEFINITION] ReLU
> The function $$\max(0, x)$$: it keeps a positive number and changes a negative number to 0. Without a function like this between two linear transformations, the two would collapse into one linear transformation.

Equation 2 reads from the inside out. Multiply the vector $$x$$ by $$W_1$$ (512 × 2048) and add $$b_1$$: now there are 2048 numbers. Apply the ReLU: each negative number becomes 0. Multiply by $$W_2$$ (2048 × 512) and add $$b_2$$: we are back to 512 numbers.

$$
\text{FFN}(x) = \max(0,\ xW_1 + b_1)\,W_2 + b_2
$$

A tiny example with 2 numbers in and 3 in the middle. Let $$x = (1, 2)$$ and

$$
W_1 = \begin{pmatrix} 1 & 0 & -1 \\ 0 & 1 & 1 \end{pmatrix},\quad b_1 = (0, -3, 0),\quad
W_2 = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{pmatrix},\quad b_2 = (0, 0)
$$

Then $$xW_1 = (1, 2, 1)$$, and with $$b_1$$ we get $$(1, -1, 1)$$. The ReLU changes the $$-1$$ to $$0$$: $$(1, 0, 1)$$. Multiply by $$W_2$$: $$1 \times (1, 0) + 0 \times (0, 1) + 1 \times (1, 1) = (2, 1)$$. The middle unit with a negative value had no effect on the output. This on and off switching is what makes the network more than a linear map.

Our script checks the shapes and the "separately" claim in the released model:

```text
  W1 (512, 2048)  b1 (2048,)  W2 (2048, 512)  b2 (512,)
  one token: 512 -> 2048 -> 512
  max |each token alone - whole sentence at once| = 5.72e-05
  hidden units near zero (|h| < 0.001) for this sentence: 0.2% (Marian uses swish, the paper uses ReLU)
```

We ran the network on each token alone and on all 12 tokens at once. The results agree to about 0.00006, the size of rounding differences in 32-bit numbers. So the feed-forward network never mixes tokens: only attention does that.

The last line shows one difference from the paper. MarianMT uses the **swish** function, $$x \cdot \text{sigmoid}(x)$$, in place of ReLU. Swish is close to 0 for negative inputs but not exactly 0. So only 0.2% of the hidden numbers are near zero here; with ReLU, many would be exactly zero.

The feed-forward network is small in idea but large in weights. Our script counts them:

```text
  encoder layer: attention 1,050,624  feed-forward 2,099,712  layer norms 2,048  total 3,152,384
  feed-forward share of an encoder layer: 66.6%
```

Check the feed-forward count by hand: $$512 \times 2048 + 2048 + 2048 \times 512 + 512 = 2{,}099{,}712$$. Attention has four matrices of 512 × 512 plus their biases: $$4 \times 262{,}656 = 1{,}050{,}624$$. So two thirds of each encoder layer is the feed-forward network, not attention.

### The feed-forward network in code

Equation 2 becomes two lines of code. We pass the activation function as an argument, so that we can try both swish and ReLU:

```python
def swish(z):
    return z * torch.sigmoid(z)                              # Marian's activation; the paper uses max(0, z)


def ffn(x, W1, b1, W2, b2, act):
    """Method 1: FFN(x) = act(x W1 + b1) W2 + b2, applied to every token with the same weights."""
    hidden = act(x @ W1 + b1)                                # (1, n, 512) @ (512, 2048) -> (1, n, 2048)
    return hidden @ W2 + b2                                  # (1, n, 2048) @ (2048, 512) -> (1, n, 512)
```

Now we take the weights from the model. Here is the detail that confuses almost everyone the first time. `nn.Linear` stores its weight with the shape (out, in), so `fc1.weight` is (2048, 512). The paper writes $$x W_1$$ with $$W_1$$ of the shape (512, 2048). So the paper's $$W_1$$ is the transpose, `.T`:

```python
W1, b1 = L0.fc1.weight.T, L0.fc1.bias                        # nn.Linear stores (out, in); the paper's W1 is (in, out)
W2, b2 = L0.fc2.weight.T, L0.fc2.bias
with torch.no_grad():
    s = L0.self_attn_layer_norm(x0 + L0.self_attn(x0)[0])    # the FFN input in layer 1: (1, 12, 512)
    f_ours = ffn(s, W1, b1, W2, b2, swish)
    f_lib = L0.fc2(L0.activation_fn(L0.fc1(s)))              # Method 2: two nn.Linear layers and SiLU
    f_relu = ffn(s, W1, b1, W2, b2, torch.relu)
    hid_relu = torch.relu(s @ W1 + b1)
```

The input `s` is the real input of the feed-forward network in layer 1: the 12 token vectors after attention and the first Add & Norm. **Method 2** is the library's path: `fc1`, the activation and `fc2`.

```text
== 4. position-wise feed-forward network
  W1 (512, 2048)  b1 (2048,)  W2 (2048, 512)  b2 (512,)
  x (1, 12, 512) -> x W1 + b1 (1, 12, 2048) -> act -> times W2 + b2 (1, 12, 512)
  max |ours (swish) - library fc1, SiLU, fc2| = 7.63e-06
  swish(z) = z * sigmoid(z): swish(-2) = -0.238, swish(0) = 0, swish(2) = 1.762
  with ReLU in place of swish: 93.2% of the 2048 hidden numbers are exactly 0; output changes by up to 1.59
```

Follow the shapes of the second line. The 12 vectors of 512 numbers become 12 vectors of 2048 numbers, and then 12 vectors of 512 again. The 12 never changes, because the network never mixes tokens. Our code and the library agree to about $$8 \times 10^{-6}$$, which is rounding in a sum of 2048 products.

The last two lines show how swish differs from ReLU. Swish lets a small negative value through: $$\text{swish}(-2) = -0.238$$, where ReLU gives 0. For large inputs, the two are close: $$\text{swish}(2) = 1.762$$, against 2.

If we put ReLU into this layer, 93.2% of the 2048 hidden numbers become exactly 0. So only a few units are "on" for each token. The output then changes by up to 1.59, so the swap would break this model. A model must use the activation that it was trained with.

## Embeddings and the shared matrix {§3.4}

> [!PAPER] · §3.4
> [![Section 3.4, Embeddings and Softmax, with learned embeddings, predicted next-token probabilities, share the same weight matrix between the two embedding layers and the pre-softmax linear transformation, and multiply those weights by the square root of d_model highlighted](/img/papers/transformer/p2-embeddings.png)](/img/papers/transformer/p2-embeddings.png)
>
> **What it says:** the model uses "learned embeddings" to turn tokens into vectors of $$d_{\text{model}}$$ numbers, and a linear layer and softmax to give "predicted next-token probabilities". It shares "the same weight matrix between the two embedding layers and the pre-softmax linear transformation". In the embeddings, it multiplies "those weights by √dmodel".
>
> **What it means:**
>
> An embedding is a table with one row for each token of the vocabulary. Each row is a vector of 512 learned numbers. To read the token with id 12064 ("cat"), the model takes row 12064. Training moves the rows so that tokens with similar uses get similar vectors.
>
> At the top of the decoder, the model must do the reverse. It has a vector of 512 numbers and must give a score to each token of the vocabulary. The paper uses the same table for this. The score of a token is the dot product of the decoder vector with that token's row. So a vector that is close to the row of "Katze" gives a high score to "Katze".
>
> One table does three jobs: the encoder input, the decoder input and the output scores. This needs a vocabulary that both languages share, which the paper builds in Section 5. The saving is large, as our numbers show.

> [!DEFINITION] Embedding
> A learned table that maps each token id to a vector. The table has one row per token in the vocabulary and $$d_{\text{model}}$$ columns.

> [!DEFINITION] Softmax
> A function that turns a list of scores into probabilities. It takes $$e$$ to the power of each score and divides each result by their sum. The outputs are positive and add up to 1, and the largest score gets the largest probability.

Our model shares the table in the same way:

```text
  shared embedding matrix   58,101 x 512 = 29,747,712
  encoder embedding is the shared matrix: True; decoder embedding: True; output layer: True
  without sharing: 3 x 29,747,712 = 89,243,136 numbers; with sharing: 29,747,712
```

The script checked that the three layers point to the same memory, not to three equal copies. Sharing saves about 59.5 million numbers. The whole model has 74,410,496 weights, so the shared table alone is 40% of it. For comparison, Table 3 of the paper gives 65 million weights for its base model. Its vocabulary of about 37,000 tokens is smaller than Marian's 58,101.

### Why multiply by $$\sqrt{d_{\text{model}}}$$?

The paper gives no reason for the scale, so here is our reading. The embedding and the position vector are added. If one of them is much larger than the other, the sum is mostly that one.

In our model, the rows of the table are small, and the position vectors are not:

```text
  embedding row norm: median 1.08  (min 0.00, max 2.21)
  times sqrt(512) = 22.63: median 24.5
  position vector norm: 16.00 at pos 0, 16.00 at pos 10, sqrt(256) = 16
```

A row has a typical length of 1.08. A position vector always has the length 16, because it holds 256 pairs of $$\sin$$ and $$\cos$$, and each pair gives $$\sin^2 + \cos^2 = 1$$. Without the scale, the word would be a whisper next to its position. With $$\sqrt{512} = 22.63$$, the word has a typical length of 24.5 and the position 16. The word now leads, and the position is still clearly present. The row with length 0.00 is the padding token, which the model never needs to read.

The shared table explains why the rows are small. The same rows also make the output scores, and large rows would give extreme scores. So the table stays small, and the scale is applied only where the table is used as an embedding.

### The embedding and the output layer in code

The embedding is a table lookup. In PyTorch, `E[ids]` picks one row of `E` for each id. With ids of the shape (1, 12), it gives the shape (1, 12, 512). Then we multiply by $$\sqrt{512}$$:

```python
def embed(ids, E):
    """Method 1: pick one row of the table E for each token id, then scale by sqrt(d_model)."""
    rows = E[ids]                                   # (1, n) ids -> (1, n, d_model) vectors
    return rows * math.sqrt(d_model)                # sqrt(512) = 22.627


E = model.model.shared.weight                       # (58101, 512): one row per vocabulary token
with torch.no_grad():
    x_ours = embed(ids, E)
    x_lib = enc.embed_tokens(ids) * enc.embed_scale  # Method 2: nn.Embedding, then Marian's scale
```

```text
== 1. embedding: row lookup times sqrt(d_model)
  table E (58101, 512), ids (1, 12) -> vectors (1, 12, 512)
  row 12064 ("▁cat") first 4 numbers: [0.0251, 0.0315, -0.0259, 0.0201]
  after the scale x 22.627:          [0.5674, 0.7125, -0.5864, 0.4555]
  max |ours - library| = 0.00e+00
```

The row of "cat" starts with 0.0251, 0.0315, and so on: small numbers, as the median length of 1.08 above suggests. The scale makes them 0.5674, 0.7125. Our lookup equals the library's `nn.Embedding` exactly, because `nn.Embedding` is this lookup and nothing more.

Now the other end of the model. The decoder's last layer gives one vector of 512 numbers for each German position. The output layer must turn each one into 58,101 scores. With the shared table, this is a product with the transposed table, $$h E^\top$$, plus a bias:

```python
de_ids = tok(text_target=['Die Katze saß auf der Matte, weil sie müde war.'], return_tensors='pt')['input_ids']
with torch.no_grad():
    out = model(input_ids=ids, labels=de_ids, output_hidden_states=True)
    top = out.decoder_hidden_states[-1]                       # (1, m, 512): the last decoder layer
    logits_ours = top @ E.T + model.final_logits_bias         # (1, m, 512) @ (512, 58101) -> (1, m, 58101)
```

```text
== 8. the output layer reuses the embedding table
  decoder vectors (1, 14, 512) @ E^T (512, 58101) -> logits (1, 14, 58101)
  max |ours - model logits| = 0.00e+00
  position 0 (after the start token), top 3: ▁Die 0.768, ▁Der 0.033, ▁Sie 0.015
  position 1: the row of ▁Katze gets score rank 1 of 58,101
```

Follow the shapes. The decoder gives 14 vectors, one for each German token. Each vector times $$E^\top$$ (512 × 58,101) gives 58,101 scores. The result has the shape (1, 14, 58101), and it equals the model's own logits exactly. MarianMT adds one small extra: `final_logits_bias`, a fixed bias of one number per token. The paper does not have it.

The score of a token is the dot product of the decoder vector with that token's row of $$E$$. At position 0, after the start token, the vector is closest to the row of "Die": the softmax gives it 0.768. At position 1, the row of "Katze" gets the highest score of all 58,101 rows. So the same row that told the encoder "this is a cat" now tells the decoder "write cat". This is the meaning of tied weights.

## Positional encoding {§3.5}

> [!PAPER] · §3.5
> [![The first paragraph of Section 3.5, Positional Encoding, with no recurrence and no convolution, relative or absolute position, add positional encodings and same dimension d_model highlighted](/img/papers/transformer/p2-pe-1.png)](/img/papers/transformer/p2-pe-1.png)
>
> **What it says:** because the model has "no recurrence and no convolution", it must get information about the "relative or absolute position" of the tokens. So the paper adds "positional encodings" to the input embeddings. They have the "same dimension dmodel", so that the two can be summed.
>
> **What it means:**
>
> Attention compares every token with every token, but it does not know which token came first. To attention, a sentence is a bag of words. "Dog bites man" and "man bites dog" would look the same. A recurrent model knows the order because it reads word after word. A convolution knows it because it looks at neighbours. The Transformer has neither, so it must get the order from outside.
>
> The solution is a label of position. For each position (0, 1, 2 and so on), the model has a vector of 512 numbers. It adds this vector to the embedding of the token in that position. The token "cat" in position 1 then has a different input vector than "cat" in position 7.

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="Each word vector gets a position vector added, so dog bites man and man bites dog become different inputs."><text class="sk-t sk-c1 sk-b" x="16" y="58" font-size="23" text-anchor="start">what</text><text class="sk-t sk-cq" x="16" y="82" font-size="18" text-anchor="start">word vector</text><text class="sk-t sk-c2 sk-b" x="16" y="172" font-size="23" text-anchor="start">where</text><text class="sk-t sk-cq" x="16" y="196" font-size="18" text-anchor="start">position vector</text><text class="sk-t sk-c3 sk-b" x="16" y="286" font-size="23" text-anchor="start">input</text><text class="sk-t sk-cq" x="16" y="310" font-size="18" text-anchor="start">to layer 1</text><path class="sk-f1" d="M192 34L290 34Q302 34 302 46L302 78Q302 90 290 90L192 90Q180 90 180 78L180 46Q180 34 192 34Z"/><path class="sk-l1" d="M189.8 32.6 C213.5 34.9, 231.3 34.6, 288.3 32.6 M191.4 33.8 C225.2 34.9, 261.2 34.9, 289.9 33.2 M290 34 C297.1 32.6, 301.7 37.7, 302.5 47.7 M290.7 34.6 C300.4 33.5, 302.5 37.7, 302.7 48.2 M302 47.9 C302.6 57.7, 303.2 65.9, 301.6 80 M301.3 46.1 C301 55.1, 302.3 62.4, 302.4 78.9 M302 78 C300.6 85.7, 297.1 89.9, 288.7 92.2 M303.3 78.6 C300.9 84.7, 295.5 91, 287.7 87.7 M290.2 89.5 C255.2 91.5, 216.9 89.8, 194.2 91.3 M289 91 C266.7 89.6, 242.1 90, 193 89.8 M192 90 C185.6 91.8, 182 85.5, 178.3 76.6 M193.5 88.3 C184.5 92.1, 179 87.1, 182.3 79.2 M179.6 79.7 C182.1 65.6, 181.7 58.7, 180.4 47.3 M179.5 76.9 C179.4 65.4, 179.9 54.6, 180.3 46.6 M180 46 C180.7 39.7, 184.5 32.4, 193.3 32 M180.8 47.6 C181.5 37.3, 184.8 34.8, 193.6 35.7 M192 34 C192 34, 192 34, 192 34 M192 34 C192 34, 192 34, 192 34"/><text class="sk-t sk-b" x="241" y="68.8" font-size="20" text-anchor="middle">dog</text><text class="sk-t sk-b" x="241" y="122" font-size="28" text-anchor="middle">+</text><path class="sk-f2" d="M192 142L290 142Q302 142 302 154L302 196Q302 208 290 208L192 208Q180 208 180 196L180 154Q180 142 192 142Z"/><path class="sk-l2" d="M192.9 143.9 C211 140.4, 232.9 141.4, 289.6 143.3 M191.8 141 C228.9 140.9, 264.3 142.5, 290.4 140.9 M290 142 C299.8 140.1, 302 144.7, 302.9 152.5 M289.8 142.4 C296.8 143.2, 300.8 146.7, 303.1 155.4 M302.3 152.1 C300.6 164.6, 301.9 174.6, 300 198 M302.3 154.3 C302.1 163.7, 301.4 171.6, 301 195.9 M302 196 C302.7 202, 296.6 210.1, 288.8 207.7 M303.1 194.5 C303.3 204.3, 297.7 208.1, 289.9 210 M288.6 208.4 C252.1 207.5, 213 209.3, 194.2 209.7 M290.6 209 C263.5 208.5, 234.8 208, 192 207.9 M192 208 C186.1 207.9, 182 201.9, 181.5 194.1 M190.3 206.4 C184.9 209.3, 179.9 204.9, 178.6 194.8 M178.6 194.5 C180 184.5, 180.7 170.7, 180.8 155.8 M180.2 195.5 C179.9 183.8, 179.2 172.6, 179.9 153.2 M180 154 C181.1 143.8, 185.6 141.1, 190.6 141.9 M181.2 154.9 C181.4 144.1, 183.1 140.4, 192 141.5 M192 142 C192 142, 192 142, 192 142 M192 142 C192 142, 192 142, 192 142"/><path class="sk-l2" d="M193.8 183.9 C195.6 184.6, 200.7 187.6, 203.7 188.8 C206.8 190, 209 190.3, 212.1 191.1 C215.2 191.8, 219.2 193.1, 222.4 193.4 C225.6 193.7, 228.3 193.7, 231.4 193 C234.5 192.4, 237.8 190.5, 240.9 189.3 C244.1 188, 247.4 187.1, 250.6 185.6 C253.7 184.1, 256.5 181.6, 259.8 180.2 C263 178.8, 266.7 178.1, 269.9 177.4 C273.2 176.7, 276.2 176.3, 279.3 175.9 C282.4 175.6, 287.1 175.2, 288.5 175.2 M192.6 183 C194.4 183.4, 199.6 186, 203.1 187.5 C206.7 188.9, 210.7 191.2, 214 191.9 C217.2 192.5, 219.5 191.8, 222.7 191.6 C225.9 191.5, 229.7 191.5, 233 191 C236.2 190.4, 239 189.5, 242 188.4 C245 187.4, 248.3 186.2, 251.1 184.8 C253.9 183.3, 256 181, 258.9 179.6 C261.9 178.2, 265.9 177, 269 176.4 C272.1 175.8, 274.1 176, 277.5 175.9 C280.8 175.9, 287.5 175.8, 289.1 175.9"/><text class="sk-t" x="241" y="164" font-size="18" text-anchor="middle">place 1</text><path class="sk-l3" d="M239.4 213.6 C240 223, 241.8 229.2, 238.9 252.1 M241.6 213.6 C240.7 220.7, 241.2 228.8, 240.1 250.6"/><path class="sk-l3" d="M241.6 249.5 C239.8 248.1, 239 245.9, 234 239 M241.3 250.4 C239.8 247.8, 238.3 245.1, 234.1 239"/><path class="sk-l3" d="M241.1 250.6 C241.7 247.8, 243.5 246.1, 247.9 238.4 M240.7 250.1 C242.8 247.4, 244.4 244.3, 247.7 238.9"/><path class="sk-f3" d="M192 256L290 256Q302 256 302 268L302 304Q302 316 290 316L192 316Q180 316 180 304L180 268Q180 256 192 256Z"/><path class="sk-l3 sk-hatch" d="M183.3 258.7 C183.3 258.7, 183.3 258.7, 183.3 258.7 M183.3 258.7 C183.3 258.7, 183.3 258.7, 183.3 258.7 M183.4 274.6 C185.1 268.6, 187.6 266, 195.9 260.5 M182.1 272.9 C185.2 269.5, 187.8 265.7, 194.9 258.8 M182.1 288.1 C193.1 276.1, 199.5 270.8, 207.4 260.5 M182.6 285.4 C188.8 278.8, 195.8 271.3, 205.6 258.4 M182.9 298 C194 285.6, 207.4 272.8, 218 259.7 M184.2 299.7 C194.8 287.3, 205 274.9, 219.1 258.7 M183 314 C200.7 294.5, 216.7 274.5, 230.7 259.7 M182.5 312.4 C197.9 299.2, 210 282.8, 230.6 258 M196.9 311 C212.1 296.2, 226.2 278, 241.6 257 M194.8 313.3 C211.4 294.2, 228.3 273.7, 243.2 259.5 M207 314.9 C216.7 300.1, 230.7 286, 254.3 258.6 M207.3 313.1 C220 298.6, 232 284, 254.7 258.5 M219.3 312.3 C231.4 301.3, 240.7 291.4, 265 260.6 M220 313.5 C230.3 302.9, 240.3 291, 267 260.3 M229.7 313.5 C245.9 298.1, 259.8 285.2, 279.2 261 M232 313.4 C246.4 295.2, 261.7 278.7, 277.6 260 M244.7 311.4 C261.4 292.9, 276.4 273.3, 289.2 259.7 M242.2 313.5 C261.5 292.7, 280.5 272.2, 290 259.7 M253.4 313.4 C267.5 299.8, 281.7 282.3, 300.4 261.4 M255.9 313.6 C270.8 295.6, 284.1 280.5, 300.1 263 M268.3 313 C273.8 302.8, 284.3 293.2, 300.7 275.2 M267.6 313.8 C278.2 300.3, 289.4 286.6, 300 276 M279 312.4 C283.6 308.2, 289.2 303.8, 298.6 289.6 M278.9 314.1 C286.8 305.2, 294.5 295.7, 300.3 289.9 M291.2 313.2 C292.1 312.5, 295.3 309.7, 299.5 303.8 M290.5 312.9 C294 309.8, 295.9 307.6, 299.5 304"/><path class="sk-l3" d="M189.8 255.4 C213.3 254.3, 229.2 258.2, 288.8 255.4 M191.9 256.8 C220.4 257.7, 250.8 257.7, 291 255.5 M290 256 C298.4 255.5, 303.7 261.5, 300.8 269.2 M289.1 255 C300.3 257.5, 300.5 261.8, 300.8 269.9 M304.1 269.6 C300.6 277.3, 301.8 281.8, 303.4 305.9 M301.6 267.1 C301.6 280, 302 291.9, 301.6 304.7 M302 304 C301.5 313.5, 298.3 318, 289.5 318.2 M302.3 303.1 C302.3 311.9, 295.5 315.6, 287.9 313.9 M288.1 317.2 C257.5 315.5, 224.4 316.4, 194.1 316.3 M289.1 316.9 C261.9 317.6, 234.6 316.2, 192.9 316.7 M192 316 C185 317.5, 181.8 313.2, 178.9 303.4 M192.8 314.8 C182.5 317.6, 180.5 311.7, 182.1 303.8 M181.3 305.2 C182.5 293.2, 181.6 286.6, 178.7 268.4 M180.1 302.9 C180.3 291.3, 179.1 279, 179.5 268.1 M180 268 C179.2 261.2, 182.9 255, 192.4 254.1 M179.4 269 C180.5 261.1, 183.1 255.2, 192.6 256.9 M192 256 C192 256, 192 256, 192 256 M192 256 C192 256, 192 256, 192 256"/><text class="sk-t sk-b" x="241" y="280" font-size="20" text-anchor="middle">dog</text><text class="sk-t sk-cq" x="241" y="305.6" font-size="19.5" text-anchor="middle">at 1</text><path class="sk-f1" d="M332 34L430 34Q442 34 442 46L442 78Q442 90 430 90L332 90Q320 90 320 78L320 46Q320 34 332 34Z"/><path class="sk-l1" d="M332.9 32.3 C350.7 36.8, 370.8 33.1, 430.1 36.1 M332.3 34 C364 33.6, 394 33, 429.2 33.2 M430 34 C436.7 33, 443.9 38.5, 441.2 44 M428.3 32.7 C436.7 32.1, 443.8 35.8, 441.2 47.1 M440 48.2 C442.9 57.3, 440.4 66.7, 441.8 79.8 M442.6 45.3 C442.7 55, 443.2 63.9, 442.5 77.7 M442 78 C443.5 85.9, 437.9 89.7, 429.7 89.7 M442.2 79.4 C439.6 87.5, 437.7 88.6, 430.1 92.2 M431 92.1 C394.4 87.5, 360.5 87.6, 334.1 90.8 M430.7 90.9 C398.7 90.3, 367.3 90.2, 331.9 90.8 M332 90 C325.5 89.5, 321.8 85.6, 322.1 76.9 M334 88.9 C322.9 90.8, 321.4 85.5, 318.4 80.5 M320.3 76 C320.3 72.1, 320.7 62.7, 319.1 46.9 M320.8 77.5 C320.9 69.9, 320.7 61.3, 319.1 46.9 M320 46 C319.6 39.7, 323.9 33.7, 334.1 34 M319.8 46.3 C320.4 38, 326.5 35.8, 331 32.7 M332 34 C332 34, 332 34, 332 34 M332 34 C332 34, 332 34, 332 34"/><text class="sk-t sk-b" x="381" y="68.8" font-size="20" text-anchor="middle">bites</text><text class="sk-t sk-b" x="381" y="122" font-size="28" text-anchor="middle">+</text><path class="sk-f2" d="M332 142L430 142Q442 142 442 154L442 196Q442 208 430 208L332 208Q320 208 320 196L320 154Q320 142 332 142Z"/><path class="sk-l2" d="M331.7 143.6 C352.6 142.4, 372.4 139.8, 431.4 142.3 M332.7 141.2 C365.5 142.1, 399.4 143.1, 429.7 140.9 M430 142 C439.4 140.4, 439.8 145.5, 441.6 153.1 M431.9 140.5 C438.1 141.9, 442.1 144.9, 441.7 154.3 M440.3 152.3 C440.9 164.5, 443.5 176.1, 440.2 197.8 M441.4 153.5 C440.6 163.8, 441.4 173.4, 441.1 196.9 M442 196 C441.1 202.3, 437.4 209.9, 429.8 209.5 M442.1 195.3 C442 202.1, 439.9 205.7, 432.3 209.5 M429.4 206.6 C391.3 210.4, 356.6 209.6, 334.1 209.3 M430.1 208.9 C395.6 209.2, 360 208.2, 330.9 209 M332 208 C326.1 210, 321.8 201.9, 320.9 194.4 M330.7 206.9 C323.3 208.1, 322.3 203.3, 319.8 196.2 M319.3 195.2 C318.3 179.2, 319.8 164.4, 319.4 155.4 M319.3 196.2 C319.3 181.2, 320.1 165, 320.9 153.6 M320 154 C320 143.9, 324.9 142.4, 331.5 143.9 M320.3 153.6 C320.2 144.8, 324.8 141.4, 334.5 143.4 M332 142 C332 142, 332 142, 332 142 M332 142 C332 142, 332 142, 332 142"/><path class="sk-l2" d="M333.5 190.9 C335.2 191, 340.4 192.6, 343.6 192 C346.8 191.4, 349.7 189.2, 352.7 187.1 C355.7 185.1, 358.5 181.6, 361.5 179.7 C364.6 177.9, 367.7 176.7, 371 176 C374.2 175.3, 377.7 174.5, 381.1 175.7 C384.5 176.8, 388.3 180.5, 391.3 182.8 C394.3 185.1, 396.4 187.7, 399.3 189.4 C402.2 191.1, 405.5 192.9, 408.7 193.1 C411.9 193.4, 415.5 192.6, 418.7 191 C421.9 189.4, 426.5 184.9, 428 183.5 M334.9 192.6 C336.6 192.8, 340.1 193.6, 342.9 192.8 C345.8 192, 349 189.9, 352.1 187.8 C355.1 185.7, 358 182.1, 361.4 180.2 C364.8 178.4, 368.9 177.1, 372.3 176.6 C375.8 176.1, 379.4 176.5, 382.3 177.4 C385.1 178.3, 386.3 180.1, 389.4 182 C392.6 184, 397.7 187.4, 401.1 189.1 C404.5 190.8, 406.9 191.8, 410 192.1 C413 192.5, 416.3 192.4, 419.4 191.1 C422.4 189.8, 427 185.4, 428.2 184.3"/><text class="sk-t" x="381" y="164" font-size="18" text-anchor="middle">place 2</text><path class="sk-l3" d="M382.6 213.3 C381.3 220, 380.9 227.1, 380.7 251.2 M380.3 213.7 C382.4 227.4, 382 241, 381.6 250.6"/><path class="sk-l3" d="M381.1 249.3 C380.4 247, 378.8 245.2, 374.7 238.6 M380.9 249.6 C379.8 247.5, 378.1 245.7, 374.7 239"/><path class="sk-l3" d="M380.7 250.5 C382.2 248.3, 383.2 245.4, 387 239.6 M381 250.1 C382.4 247.2, 384.3 244.9, 387.5 238.9"/><path class="sk-f3" d="M332 256L430 256Q442 256 442 268L442 304Q442 316 430 316L332 316Q320 316 320 304L320 268Q320 256 332 256Z"/><path class="sk-l3 sk-hatch" d="M322.7 259.3 C322.7 259.3, 322.7 259.3, 322.7 259.3 M322.7 259.3 C322.7 259.3, 322.7 259.3, 322.7 259.3 M322.2 273.4 C327 270.6, 328.1 266.3, 334.6 259.4 M322.9 273.2 C328.1 268.8, 331.3 262.8, 334 260.2 M321.2 286.7 C330.4 277.4, 338.1 266.5, 348.9 256.9 M323.1 286 C328.4 279.1, 334.7 272, 347.1 258.8 M321.5 298.5 C335.7 285.3, 349 273.1, 359 258.3 M322.3 300.1 C332.6 289.6, 342.4 277.8, 358.9 257.8 M324.7 313.7 C336.4 298.6, 347.1 284.1, 373.1 259.7 M324.4 312.4 C337.8 297.8, 352.6 280.1, 370.1 259.1 M337.8 313 C352.4 291.2, 369.9 271.9, 381.2 256.8 M334.7 312.8 C354 292, 373.5 271.9, 383.5 258.6 M348.1 312.4 C362.9 293.6, 377 277, 392.4 259.5 M347 313.4 C362.1 295.9, 377.8 279.9, 394.3 259.2 M360.6 314.5 C367.6 302.4, 381.2 289.1, 406.7 261 M359.3 312.9 C375.7 294.9, 392.3 275.8, 405.4 259.7 M370.6 311.4 C383.1 297.9, 398.7 282.2, 418.9 260.4 M370.2 313.4 C384.4 298.5, 397.3 283.7, 419.1 258 M382 313.1 C398.7 299.3, 410.4 281, 429.9 258.4 M383.1 312.6 C395.2 300.1, 408.2 285.7, 430.8 259.5 M393.8 311.4 C410.2 293.1, 427.7 275.2, 441.3 261.9 M394.8 313.2 C411.5 293.5, 426.8 277, 439.5 263.4 M406.7 311.9 C418.8 301.5, 427.1 288.7, 439.6 277.2 M406.9 314.5 C418.4 299.1, 431.4 286.4, 438.9 276.4 M417.3 312.1 C427.1 307.3, 430.9 300.7, 440.9 287.5 M418.4 313.6 C424.5 305.6, 431.6 299.7, 438.8 289.5 M430.3 314.6 C432.4 311.7, 434.5 309.6, 438.3 304.1 M431.1 313.6 C432.9 311.1, 435.2 308.3, 439.6 303"/><path class="sk-l3" d="M332.9 255.1 C350.5 256.2, 373.1 256.6, 430.6 254.5 M332.8 256.9 C359.2 256.3, 385.9 255.8, 430.3 255.5 M430 256 C438 255.8, 441.5 258, 443.9 269.9 M431.2 257.5 C436.6 256.1, 441.8 260, 444.4 268.7 M442.2 269.9 C440.8 277.1, 443.4 287.3, 443.6 305.7 M443 268.5 C443.3 280, 442.9 293.5, 441.8 303.5 M442 304 C439.9 313.8, 439.1 317.8, 430.5 315.6 M441.2 303.8 C441 309.7, 437.8 318.2, 430.2 318.4 M428.9 315.4 C396.6 318.4, 368 316.8, 334.1 315.9 M430.8 316.8 C393.9 315.7, 359.7 316, 331.8 315.5 M332 316 C324.9 315.1, 321.6 313.3, 318.2 303.7 M333.3 315.4 C325.9 316.4, 317.9 310, 318.2 305.2 M322.1 305.9 C319.8 292.9, 319.8 277.1, 321.7 268 M319.2 303.5 C319.6 296.4, 319.9 288.8, 320.5 268.4 M320 268 C318.1 261.2, 322.3 256.2, 333.2 256.2 M318.4 267.7 C319.4 261.8, 324.7 256.1, 330 253.9 M332 256 C332 256, 332 256, 332 256 M332 256 C332 256, 332 256, 332 256"/><text class="sk-t sk-b" x="381" y="280" font-size="20" text-anchor="middle">bites</text><text class="sk-t sk-cq" x="381" y="305.6" font-size="19.5" text-anchor="middle">at 2</text><path class="sk-f1" d="M472 34L570 34Q582 34 582 46L582 78Q582 90 570 90L472 90Q460 90 460 78L460 46Q460 34 472 34Z"/><path class="sk-l1" d="M471.7 32 C492.3 31.8, 510.2 33.4, 571.9 35.1 M471 34.1 C500.6 34.9, 529 33.7, 570.7 33.2 M570 34 C576.3 33.3, 581.7 39.4, 579.9 44.6 M570.3 35.3 C578 35.8, 580.1 39, 579.8 46 M582.5 44 C583.2 56.9, 582.1 71.9, 582 79.7 M581.8 46.7 C581.3 55, 581.1 65.3, 582.6 78.7 M582 78 C582 86.1, 578.7 89.6, 570.7 91.5 M581.1 80.1 C583.4 85.3, 579.9 91.3, 572.4 91.8 M571.8 90.3 C537.9 90.4, 504.1 87.9, 474.1 90.3 M570.2 90.8 C530.8 88.4, 492.4 90, 473 89.7 M472 90 C465.4 91.6, 461.6 85.6, 461.4 77.2 M470 89.4 C466.3 89.6, 458.8 83.8, 459.6 76.8 M461.1 76.6 C458.6 67.7, 459.7 58.2, 462.1 46.5 M459.9 78.2 C460.1 68.1, 459.2 57.4, 460.1 45.1 M460 46 C458.5 39.8, 463.3 34.9, 470.6 36.1 M458.9 45 C459.2 38.6, 463 31.7, 473.5 34.6 M472 34 C472 34, 472 34, 472 34 M472 34 C472 34, 472 34, 472 34"/><text class="sk-t sk-b" x="521" y="68.8" font-size="20" text-anchor="middle">man</text><text class="sk-t sk-b" x="521" y="122" font-size="28" text-anchor="middle">+</text><path class="sk-f2" d="M472 142L570 142Q582 142 582 154L582 196Q582 208 570 208L472 208Q460 208 460 196L460 154Q460 142 472 142Z"/><path class="sk-l2" d="M470.4 143.2 C489.8 144.3, 511.8 142.7, 568.8 141.4 M471.4 141.3 C502.1 143.4, 532.2 143.8, 569 141 M570 142 C579 140.8, 582 146.4, 580.2 153.8 M569.5 143.1 C579.4 140.5, 583.4 148.1, 580.3 153.2 M582.8 152.6 C581.1 168.9, 580.7 182.1, 580.4 197.6 M582.8 154.9 C582.4 164, 582.4 175.3, 581.2 195.7 M582 196 C584 202.5, 578.2 209.8, 570.8 207 M581 196 C580.7 204.9, 577 208.3, 569.6 209.1 M570.2 209.2 C534.8 206.4, 500.2 207.4, 474.1 208.8 M569.5 208.8 C547.2 207.3, 524.3 208, 472 207.8 M472 208 C466 207.7, 461.5 202, 460.2 194.7 M471.2 207.5 C461.7 206.8, 459.7 201.6, 461 197.5 M460.1 195.8 C461 182.3, 458.9 170.5, 458.1 155 M460.6 196.8 C459.7 186.9, 459.8 176.3, 459.6 153.9 M460 154 C459 143.9, 464.3 143.7, 472.3 141.6 M459.3 152.3 C459.1 145.4, 466.4 142.4, 471.9 140.4 M472 142 C472 142, 472 142, 472 142 M472 142 C472 142, 472 142, 472 142"/><path class="sk-l2" d="M473.1 192.8 C474.9 191.5, 480.1 186.2, 483.4 183.5 C486.8 180.7, 490.1 177.2, 493.3 176.4 C496.5 175.5, 499.4 176.3, 502.5 178.4 C505.7 180.5, 509.3 186.2, 512.4 188.8 C515.6 191.3, 518.3 194, 521.3 193.6 C524.2 193.3, 527 189.4, 530.2 186.6 C533.4 183.8, 537.5 178.5, 540.7 176.9 C543.9 175.2, 546.4 175, 549.3 176.7 C552.3 178.4, 555.1 184.1, 558.1 186.8 C561.1 189.6, 565.8 192.5, 567.4 193.3 M474.4 192.4 C476.1 191.3, 479.6 187.6, 482.7 184.7 C485.8 181.8, 489.6 175.9, 493 175 C496.3 174.1, 499.8 176.9, 502.9 179.3 C506 181.6, 508.9 186.9, 511.7 189.2 C514.5 191.5, 516.5 193.8, 519.7 193.2 C522.8 192.7, 527.1 188.6, 530.6 185.8 C534 183.1, 537.5 178.5, 540.4 176.8 C543.3 175.1, 545.1 174, 548.1 175.7 C551.1 177.4, 555.3 183.8, 558.5 186.9 C561.7 190, 565.6 193.1, 567.4 194.3"/><text class="sk-t" x="521" y="164" font-size="18" text-anchor="middle">place 3</text><path class="sk-l3" d="M521.3 213 C522.6 221.5, 520.1 229.5, 522.5 250.2 M521.1 213.9 C521 227, 519.7 238.8, 520.9 250.6"/><path class="sk-l3" d="M520.7 249.2 C519.4 247.5, 518.7 246, 513.7 238.3 M521.2 249.7 C518.4 245.8, 516.1 241.8, 514.4 239"/><path class="sk-l3" d="M520.2 250.4 C522.8 247.2, 523 246.1, 527.6 239.2 M521.3 250.2 C523.3 245.5, 526.1 241.1, 528 238.9"/><path class="sk-f3" d="M472 256L570 256Q582 256 582 268L582 304Q582 316 570 316L472 316Q460 316 460 304L460 268Q460 256 472 256Z"/><path class="sk-l3 sk-hatch" d="M462.8 259.2 C462.8 259.2, 462.8 259.2, 462.8 259.2 M462.8 259.2 C462.8 259.2, 462.8 259.2, 462.8 259.2 M461.1 272.3 C464.9 268.9, 468.6 267, 473.4 258.2 M463.6 273.5 C466.3 268.5, 469.7 265.1, 475 259.6 M464.7 285.3 C472.8 278.8, 477.4 266.7, 486 257.6 M463.5 286.7 C468 280, 473.6 273.3, 486.3 259.2 M465 298.3 C473.4 288.9, 486.5 273.1, 499.9 256.9 M463.3 299.8 C470.8 291.3, 480 280.4, 498.7 259.2 M462.1 313.4 C481.6 291.8, 496.3 271.9, 511.1 259.7 M464 312.5 C479.9 296.3, 495.2 277.4, 511.7 258.1 M473.7 315.8 C486.9 302.2, 493.9 288.4, 520.2 257.3 M474 313 C485 301.3, 497.8 290.4, 523.2 258.5 M489.2 314.3 C496.8 299.1, 510.5 286.2, 535.5 259.7 M486.8 313.8 C505.1 293, 522.4 273.1, 534.5 259.1 M497.5 312.2 C509.6 297.9, 523.1 285.5, 548.4 256.9 M498.6 312.4 C513.1 296.7, 526.9 281.4, 546 259 M511.6 313.7 C526.3 296.4, 539 282.3, 558.6 259.8 M510.6 313.5 C522.4 301.8, 533 290.9, 558.5 258.1 M523.8 314.9 C534.6 300, 543.1 287.4, 570.6 257 M524 313.9 C539.7 294.4, 554 275.2, 571.5 259.3 M533.6 314.5 C543.9 302.4, 556.3 293.7, 579.1 260.9 M535.2 313.5 C552.2 292.3, 570.4 273.7, 580.2 260.1 M545.8 314.5 C559.4 298.2, 574.6 281.9, 579.8 273.3 M547 314.4 C560.5 298.2, 573.5 281.8, 581.4 275.2 M560 311.9 C566.8 302, 578 292.5, 580 288.2 M557.9 313.1 C564.7 307.8, 569.4 300.8, 580.8 287.6 M569.2 313.1 C572.6 310.7, 577.1 305.8, 581.3 303.1 M570.3 312.9 C574.2 309.7, 577.6 305.3, 581.1 301.8"/><path class="sk-l3" d="M471.7 254.8 C492.1 258.2, 512.5 255.1, 568 257.9 M471.5 257 C495.8 255.4, 518.7 256.4, 569.5 255.5 M570 256 C577.7 256.1, 583.7 258.9, 582.6 266.1 M568.8 255.7 C577.9 254.8, 583.1 258.2, 583 267.6 M580.2 270.1 C581.1 276.8, 580.6 288.4, 583.8 305.5 M582.1 267.7 C581.9 282.3, 582.9 295.1, 581.9 304.5 M582 304 C582.8 314, 579.9 317.7, 571.5 317.5 M580.2 304.6 C579.8 312.5, 580 315.8, 567.6 318 M569.7 318 C540.2 314.4, 511.6 314.6, 474.1 315.4 M570.2 316.7 C547.8 316.3, 524.1 316.2, 472.9 316.6 M472 316 C464.8 317.2, 461.4 313.3, 461.9 304 M473.7 315.9 C464.3 315.1, 460.3 313.5, 459.4 306.5 M458.4 302.1 C458 295.4, 458.8 286.3, 460.3 267.6 M460.5 304.2 C460.1 294.2, 459.7 282.1, 459.3 268.8 M460 268 C461.5 261.3, 466 257.5, 474.1 253.9 M461.9 266.4 C458.2 262.4, 466.4 257.1, 472.5 255.8 M472 256 C472 256, 472 256, 472 256 M472 256 C472 256, 472 256, 472 256"/><text class="sk-t sk-b" x="521" y="280" font-size="20" text-anchor="middle">man</text><text class="sk-t sk-cq" x="521" y="305.6" font-size="19.5" text-anchor="middle">at 3</text><text class="sk-t" x="300" y="360" font-size="20" text-anchor="middle">"man bites dog" now gives a different input.</text></svg><figcaption>In short: the word vector says what, the position vector says where. The model adds the two.</figcaption></figure>

Our script tests the bag-of-words claim. It takes encoder layer 1 and swaps the first and fourth tokens ("The" and "on"). Without positions, the layer gives exactly the same vectors, only in the swapped order. With positions, the outputs change:

```text
  swap tokens 0 and 3 (▁The <-> ▁on), no positions: outputs are the same vectors, swapped; max difference 1.4e-06
  same swap with positions added: max difference 2.67
```

The first line is the problem in numbers: without positions, the layer cannot see that the order changed. The difference of 0.0000014 is rounding only.

> [!PAPER] · §3.5
> [![The sine and cosine formulas of Section 3.5 and the paragraph under them, with geometric progression from 2π to 10000 · 2π, attend by relative positions and PE pos+k can be represented as a linear function highlighted](/img/papers/transformer/p2-pe-2.png)](/img/papers/transformer/p2-pe-2.png)
>
> **What it says:** the encoding uses "sine and cosine functions of different frequencies": $$PE_{(pos,2i)} = \sin(pos/10000^{2i/d_{\text{model}}})$$ and $$PE_{(pos,2i+1)} = \cos(pos/10000^{2i/d_{\text{model}}})$$. The wavelengths form "a geometric progression from 2π to 10000 · 2π". The reason: "for any fixed offset k, PEpos+k can be represented as a linear function of PEpos".
>
> **What it means:**
>
> Think of a clock with many hands. The second hand turns fast, the minute hand slower, the hour hand slower still. From the positions of all hands you can read the time exactly. The position encoding is a clock with 256 hands. Each hand is one pair of numbers, a sine and a cosine, and each turns at its own speed as the position grows.
>
> The fastest hand makes a full turn every $$2\pi = 6.28$$ positions, so it tells near neighbours apart. The slowest needs about $$10000 \cdot 2\pi$$ positions, so over a sentence it moves slowly and tells the beginning from the end. Each hand is a fixed factor slower than the one before: that is a "geometric progression".
>
> The last sentence is the deep reason. To move a clock forward by 5 minutes, you turn each hand by a fixed angle, the same for any start time. In the same way, $$PE_{pos+k}$$ is $$PE_{pos}$$ turned by fixed angles that depend only on $$k$$. So "the word 3 places back" looks the same everywhere in the sentence, and a linear layer can learn to find it.

The formula, read from left to right:

$$
PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \qquad
PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
$$

- $$pos$$ is the position of the token: 0, 1, 2 and so on.
- $$i$$ numbers the pairs, from 0 to 255. Pair $$i$$ fills dimensions $$2i$$ (the sine) and $$2i + 1$$ (the cosine).
- $$10000^{2i/d_{\text{model}}}$$ sets the speed of pair $$i$$. For $$i = 0$$ it is 1, so the angle is the position itself, in radians. For larger $$i$$ it grows, and the hand turns more slowly.

A tiny example: position 1, pair 0. The angle is $$1 / 10000^{0} = 1$$ radian, so $$PE_{(1,0)} = \sin 1 = 0.8415$$ and $$PE_{(1,1)} = \cos 1 = 0.5403$$. For pair 1, the angle is $$1 / 10000^{2/512} = 0.9647$$, so $$PE_{(1,2)} = \sin 0.9647 = 0.8219$$. Our script computes the same table:

```text
  pos  dim0 sin   dim1 cos   dim2 sin   dim3 cos  ...  dim510 sin  dim511 cos
    0    0.0000    1.0000    0.0000    1.0000  ...   0.000000   1.000000
    1    0.8415    0.5403    0.8219    0.5697  ...   0.000104   1.000000
    2    0.9093   -0.4161    0.9364   -0.3509  ...   0.000207   1.000000
    3    0.1411   -0.9900    0.2451   -0.9695  ...   0.000311   1.000000
   10   -0.5440   -0.8391   -0.2200   -0.9755  ...   0.001037   0.999999
   50   -0.2624    0.9650   -0.8953   -0.4454  ...   0.005183   0.999987
```

Read the columns. The first two dimensions change a lot from one position to the next. The last two barely move: even at position 50, dimension 511 is still 0.99999. Position 0 is always $$(0, 1, 0, 1, \ldots)$$, because $$\sin 0 = 0$$ and $$\cos 0 = 1$$.

<figure class="fig"><svg viewBox="0 0 780 300" role="img" aria-label="Three dimensions of the sinusoidal position encoding for positions 0 to 63. Dimension 0 turns once every 6.3 positions, dimension 64 every 19.9 positions and dimension 128 every 62.8 positions."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="250.0" x2="530" y2="250.0"/><text class="t-tick" x="56.0" y="254.0" text-anchor="end">-1</text><line class="grid" x1="64" y1="195.0" x2="530" y2="195.0"/><text class="t-tick" x="56.0" y="199.0" text-anchor="end">-0.5</text><line class="grid" x1="64" y1="140.0" x2="530" y2="140.0"/><text class="t-tick" x="56.0" y="144.0" text-anchor="end">0</text><line class="grid" x1="64" y1="85.0" x2="530" y2="85.0"/><text class="t-tick" x="56.0" y="89.0" text-anchor="end">0.5</text><line class="grid" x1="64" y1="30.0" x2="530" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">1</text><text class="t-tick" x="64.0" y="270.0" text-anchor="middle">0</text><text class="t-tick" x="138.0" y="270.0" text-anchor="middle">10</text><text class="t-tick" x="211.9" y="270.0" text-anchor="middle">20</text><text class="t-tick" x="285.9" y="270.0" text-anchor="middle">30</text><text class="t-tick" x="359.9" y="270.0" text-anchor="middle">40</text><text class="t-tick" x="433.8" y="270.0" text-anchor="middle">50</text><text class="t-tick" x="530.0" y="270.0" text-anchor="middle">63</text><line class="axis" x1="64" y1="250" x2="530" y2="250"/><polyline class="l1" points="64.0,140.0 71.4,47.4 78.8,40.0 86.2,124.5 93.6,223.2 101.0,245.5 108.4,170.7 115.8,67.7 123.2,31.2 130.6,94.7 138.0,199.8 145.4,250.0 152.8,199.0 160.2,93.8 167.6,31.0 175.0,68.5 182.3,171.7 189.7,245.8 197.1,222.6 204.5,123.5 211.9,39.6 219.3,48.0 226.7,141.0 234.1,233.1 241.5,239.6 248.9,154.6 256.3,56.1 263.7,34.8 271.1,110.2 278.5,213.0 285.9,248.7 293.3,184.4 300.7,79.3 308.1,30.0 315.5,81.8 322.9,187.1 330.3,249.1 337.7,210.8 345.1,107.4 352.5,34.0 359.9,58.0 367.3,157.4 374.7,240.8 382.1,231.5 389.5,138.1 396.9,46.4 404.3,40.8 411.7,126.4 419.0,224.5 426.4,244.9 433.8,168.9 441.2,66.3 448.6,31.5 456.0,96.5 463.4,201.5 470.8,250.0 478.2,197.4 485.6,92.0 493.0,30.8 500.4,70.0 507.8,173.5 515.2,246.3 522.6,221.3 530.0,121.6"/><g class="mark"><title>dim 0, turn 6.3, 0: 0</title><circle class="s1 ring" cx="64.0" cy="140.0" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 1: 0.8415</title><circle class="s1 ring" cx="71.4" cy="47.4" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 2: 0.9093</title><circle class="s1 ring" cx="78.8" cy="40.0" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 3: 0.1411</title><circle class="s1 ring" cx="86.2" cy="124.5" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 4: -0.7568</title><circle class="s1 ring" cx="93.6" cy="223.2" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 5: -0.9589</title><circle class="s1 ring" cx="101.0" cy="245.5" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 6: -0.2794</title><circle class="s1 ring" cx="108.4" cy="170.7" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 7: 0.657</title><circle class="s1 ring" cx="115.8" cy="67.7" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 8: 0.9894</title><circle class="s1 ring" cx="123.2" cy="31.2" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 9: 0.4121</title><circle class="s1 ring" cx="130.6" cy="94.7" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 10: -0.544</title><circle class="s1 ring" cx="138.0" cy="199.8" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 11: -1</title><circle class="s1 ring" cx="145.4" cy="250.0" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 12: -0.5366</title><circle class="s1 ring" cx="152.8" cy="199.0" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 13: 0.4202</title><circle class="s1 ring" cx="160.2" cy="93.8" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 14: 0.9906</title><circle class="s1 ring" cx="167.6" cy="31.0" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 15: 0.6503</title><circle class="s1 ring" cx="175.0" cy="68.5" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 16: -0.2879</title><circle class="s1 ring" cx="182.3" cy="171.7" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 17: -0.9614</title><circle class="s1 ring" cx="189.7" cy="245.8" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 18: -0.751</title><circle class="s1 ring" cx="197.1" cy="222.6" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 19: 0.1499</title><circle class="s1 ring" cx="204.5" cy="123.5" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 20: 0.9129</title><circle class="s1 ring" cx="211.9" cy="39.6" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 21: 0.8367</title><circle class="s1 ring" cx="219.3" cy="48.0" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 22: -0.0089</title><circle class="s1 ring" cx="226.7" cy="141.0" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 23: -0.8462</title><circle class="s1 ring" cx="234.1" cy="233.1" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 24: -0.9056</title><circle class="s1 ring" cx="241.5" cy="239.6" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 25: -0.1324</title><circle class="s1 ring" cx="248.9" cy="154.6" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 26: 0.7626</title><circle class="s1 ring" cx="256.3" cy="56.1" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 27: 0.9564</title><circle class="s1 ring" cx="263.7" cy="34.8" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 28: 0.2709</title><circle class="s1 ring" cx="271.1" cy="110.2" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 29: -0.6636</title><circle class="s1 ring" cx="278.5" cy="213.0" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 30: -0.988</title><circle class="s1 ring" cx="285.9" cy="248.7" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 31: -0.404</title><circle class="s1 ring" cx="293.3" cy="184.4" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 32: 0.5514</title><circle class="s1 ring" cx="300.7" cy="79.3" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 33: 0.9999</title><circle class="s1 ring" cx="308.1" cy="30.0" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 34: 0.5291</title><circle class="s1 ring" cx="315.5" cy="81.8" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 35: -0.4282</title><circle class="s1 ring" cx="322.9" cy="187.1" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 36: -0.9918</title><circle class="s1 ring" cx="330.3" cy="249.1" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 37: -0.6435</title><circle class="s1 ring" cx="337.7" cy="210.8" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 38: 0.2964</title><circle class="s1 ring" cx="345.1" cy="107.4" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 39: 0.9638</title><circle class="s1 ring" cx="352.5" cy="34.0" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 40: 0.7451</title><circle class="s1 ring" cx="359.9" cy="58.0" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 41: -0.1586</title><circle class="s1 ring" cx="367.3" cy="157.4" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 42: -0.9165</title><circle class="s1 ring" cx="374.7" cy="240.8" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 43: -0.8318</title><circle class="s1 ring" cx="382.1" cy="231.5" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 44: 0.0177</title><circle class="s1 ring" cx="389.5" cy="138.1" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 45: 0.8509</title><circle class="s1 ring" cx="396.9" cy="46.4" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 46: 0.9018</title><circle class="s1 ring" cx="404.3" cy="40.8" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 47: 0.1236</title><circle class="s1 ring" cx="411.7" cy="126.4" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 48: -0.7683</title><circle class="s1 ring" cx="419.0" cy="224.5" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 49: -0.9538</title><circle class="s1 ring" cx="426.4" cy="244.9" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 50: -0.2624</title><circle class="s1 ring" cx="433.8" cy="168.9" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 51: 0.6702</title><circle class="s1 ring" cx="441.2" cy="66.3" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 52: 0.9866</title><circle class="s1 ring" cx="448.6" cy="31.5" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 53: 0.3959</title><circle class="s1 ring" cx="456.0" cy="96.5" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 54: -0.5588</title><circle class="s1 ring" cx="463.4" cy="201.5" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 55: -0.9998</title><circle class="s1 ring" cx="470.8" cy="250.0" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 56: -0.5216</title><circle class="s1 ring" cx="478.2" cy="197.4" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 57: 0.4362</title><circle class="s1 ring" cx="485.6" cy="92.0" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 58: 0.9929</title><circle class="s1 ring" cx="493.0" cy="30.8" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 59: 0.6367</title><circle class="s1 ring" cx="500.4" cy="70.0" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 60: -0.3048</title><circle class="s1 ring" cx="507.8" cy="173.5" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 61: -0.9661</title><circle class="s1 ring" cx="515.2" cy="246.3" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 62: -0.7392</title><circle class="s1 ring" cx="522.6" cy="221.3" r="5"/></g><g class="mark"><title>dim 0, turn 6.3, 63: 0.1674</title><circle class="s1 ring" cx="530.0" cy="121.6" r="5"/></g><polyline class="l2" points="64.0,140.0 71.4,105.8 78.8,75.0 86.2,50.6 93.6,35.1 101.0,30.0 108.4,35.8 115.8,52.0 123.2,76.8 130.6,108.0 138.0,142.3 145.4,176.4 152.8,206.8 160.2,230.7 167.6,245.6 175.0,249.9 182.3,243.4 189.7,226.7 197.1,201.3 204.5,169.9 211.9,135.4 219.3,101.5 226.7,71.4 234.1,48.0 241.5,33.8 248.9,30.1 256.3,37.4 263.7,54.8 271.1,80.6 278.5,112.3 285.9,146.8 293.3,180.6 300.7,210.4 308.1,233.2 315.5,246.7 322.9,249.7 330.3,241.8 337.7,223.8 345.1,197.5 352.5,165.5 359.9,130.9 367.3,97.3 374.7,67.9 382.1,45.6 389.5,32.7 396.9,30.5 404.3,39.1 411.7,57.7 419.0,84.5 426.4,116.8 433.8,151.4 441.2,184.8 448.6,213.8 456.0,235.5 463.4,247.8 470.8,249.3 478.2,240.0 485.6,220.8 493.0,193.5 500.4,161.0 507.8,126.4 515.2,93.1 522.6,64.5 530.0,43.4"/><g class="mark"><title>dim 64, turn 19.9, 0: 0</title><circle class="s2 ring" cx="64.0" cy="140.0" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 1: 0.311</title><circle class="s2 ring" cx="71.4" cy="105.8" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 2: 0.5911</title><circle class="s2 ring" cx="78.8" cy="75.0" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 3: 0.8126</title><circle class="s2 ring" cx="86.2" cy="50.6" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 4: 0.9536</title><circle class="s2 ring" cx="93.6" cy="35.1" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 5: 0.9999</title><circle class="s2 ring" cx="101.0" cy="30.0" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 6: 0.9471</title><circle class="s2 ring" cx="108.4" cy="35.8" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 7: 0.8004</title><circle class="s2 ring" cx="115.8" cy="52.0" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 8: 0.5743</title><circle class="s2 ring" cx="123.2" cy="76.8" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 9: 0.2913</title><circle class="s2 ring" cx="130.6" cy="108.0" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 10: -0.0207</title><circle class="s2 ring" cx="138.0" cy="142.3" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 11: -0.3306</title><circle class="s2 ring" cx="145.4" cy="176.4" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 12: -0.6077</title><circle class="s2 ring" cx="152.8" cy="206.8" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 13: -0.8245</title><circle class="s2 ring" cx="160.2" cy="230.7" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 14: -0.9596</title><circle class="s2 ring" cx="167.6" cy="245.6" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 15: -0.9995</title><circle class="s2 ring" cx="175.0" cy="249.9" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 16: -0.9403</title><circle class="s2 ring" cx="182.3" cy="243.4" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 17: -0.7879</title><circle class="s2 ring" cx="189.7" cy="226.7" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 18: -0.5573</title><circle class="s2 ring" cx="197.1" cy="201.3" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 19: -0.2714</title><circle class="s2 ring" cx="204.5" cy="169.9" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 20: 0.0414</title><circle class="s2 ring" cx="211.9" cy="135.4" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 21: 0.35</title><circle class="s2 ring" cx="219.3" cy="101.5" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 22: 0.624</title><circle class="s2 ring" cx="226.7" cy="71.4" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 23: 0.8361</title><circle class="s2 ring" cx="234.1" cy="48.0" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 24: 0.9652</title><circle class="s2 ring" cx="241.5" cy="33.8" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 25: 0.9987</title><circle class="s2 ring" cx="248.9" cy="30.1" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 26: 0.9331</title><circle class="s2 ring" cx="256.3" cy="37.4" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 27: 0.7749</title><circle class="s2 ring" cx="263.7" cy="54.8" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 28: 0.54</title><circle class="s2 ring" cx="271.1" cy="80.6" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 29: 0.2514</title><circle class="s2 ring" cx="278.5" cy="112.3" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 30: -0.062</title><circle class="s2 ring" cx="285.9" cy="146.8" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 31: -0.3693</title><circle class="s2 ring" cx="293.3" cy="180.6" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 32: -0.64</title><circle class="s2 ring" cx="300.7" cy="210.4" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 33: -0.8472</title><circle class="s2 ring" cx="308.1" cy="233.2" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 34: -0.9704</title><circle class="s2 ring" cx="315.5" cy="246.7" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 35: -0.9974</title><circle class="s2 ring" cx="322.9" cy="249.7" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 36: -0.9254</title><circle class="s2 ring" cx="330.3" cy="241.8" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 37: -0.7617</title><circle class="s2 ring" cx="337.7" cy="223.8" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 38: -0.5224</title><circle class="s2 ring" cx="345.1" cy="197.5" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 39: -0.2314</title><circle class="s2 ring" cx="352.5" cy="165.5" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 40: 0.0826</title><circle class="s2 ring" cx="359.9" cy="130.9" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 41: 0.3885</title><circle class="s2 ring" cx="367.3" cy="97.3" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 42: 0.6558</title><circle class="s2 ring" cx="374.7" cy="67.9" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 43: 0.858</title><circle class="s2 ring" cx="382.1" cy="45.6" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 44: 0.9752</title><circle class="s2 ring" cx="389.5" cy="32.7" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 45: 0.9957</title><circle class="s2 ring" cx="396.9" cy="30.5" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 46: 0.9174</title><circle class="s2 ring" cx="404.3" cy="39.1" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 47: 0.7481</title><circle class="s2 ring" cx="411.7" cy="57.7" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 48: 0.5047</title><circle class="s2 ring" cx="419.0" cy="84.5" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 49: 0.2112</title><circle class="s2 ring" cx="426.4" cy="116.8" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 50: -0.1032</title><circle class="s2 ring" cx="433.8" cy="151.4" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 51: -0.4074</title><circle class="s2 ring" cx="441.2" cy="184.8" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 52: -0.6712</title><circle class="s2 ring" cx="448.6" cy="213.8" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 53: -0.8685</title><circle class="s2 ring" cx="456.0" cy="235.5" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 54: -0.9796</title><circle class="s2 ring" cx="463.4" cy="247.8" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 55: -0.9935</title><circle class="s2 ring" cx="470.8" cy="249.3" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 56: -0.909</title><circle class="s2 ring" cx="478.2" cy="240.0" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 57: -0.7343</title><circle class="s2 ring" cx="485.6" cy="220.8" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 58: -0.4867</title><circle class="s2 ring" cx="493.0" cy="193.5" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 59: -0.1909</title><circle class="s2 ring" cx="500.4" cy="161.0" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 60: 0.1238</title><circle class="s2 ring" cx="507.8" cy="126.4" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 61: 0.4262</title><circle class="s2 ring" cx="515.2" cy="93.1" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 62: 0.6864</title><circle class="s2 ring" cx="522.6" cy="64.5" r="5"/></g><g class="mark"><title>dim 64, turn 19.9, 63: 0.8785</title><circle class="s2 ring" cx="530.0" cy="43.4" r="5"/></g><polyline class="l3" points="64.0,140.0 71.4,129.0 78.8,118.1 86.2,107.5 93.6,97.2 101.0,87.3 108.4,77.9 115.8,69.1 123.2,61.1 130.6,53.8 138.0,47.4 145.4,42.0 152.8,37.5 160.2,34.0 167.6,31.6 175.0,30.3 182.3,30.0 189.7,30.9 197.1,32.9 204.5,35.9 211.9,40.0 219.3,45.0 226.7,51.1 234.1,58.0 241.5,65.7 248.9,74.2 256.3,83.3 263.7,93.0 271.1,103.2 278.5,113.7 285.9,124.5 293.3,135.4 300.7,146.4 308.1,157.3 315.5,168.1 322.9,178.6 330.3,188.7 337.7,198.3 345.1,207.3 352.5,215.7 359.9,223.2 367.3,230.0 374.7,235.9 382.1,240.8 389.5,244.7 396.9,247.5 404.3,249.3 411.7,250.0 419.0,249.6 426.4,248.1 433.8,245.5 441.2,241.8 448.6,237.2 456.0,231.6 463.4,225.0 470.8,217.6 478.2,209.4 485.6,200.6 493.0,191.1 500.4,181.1 507.8,170.7 515.2,160.0 522.6,149.1 530.0,138.2"/><g class="mark"><title>dim 128, turn 62.8, 0: 0</title><circle class="s3 ring" cx="64.0" cy="140.0" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 1: 0.0998</title><circle class="s3 ring" cx="71.4" cy="129.0" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 2: 0.1987</title><circle class="s3 ring" cx="78.8" cy="118.1" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 3: 0.2955</title><circle class="s3 ring" cx="86.2" cy="107.5" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 4: 0.3894</title><circle class="s3 ring" cx="93.6" cy="97.2" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 5: 0.4794</title><circle class="s3 ring" cx="101.0" cy="87.3" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 6: 0.5646</title><circle class="s3 ring" cx="108.4" cy="77.9" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 7: 0.6442</title><circle class="s3 ring" cx="115.8" cy="69.1" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 8: 0.7174</title><circle class="s3 ring" cx="123.2" cy="61.1" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 9: 0.7833</title><circle class="s3 ring" cx="130.6" cy="53.8" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 10: 0.8415</title><circle class="s3 ring" cx="138.0" cy="47.4" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 11: 0.8912</title><circle class="s3 ring" cx="145.4" cy="42.0" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 12: 0.932</title><circle class="s3 ring" cx="152.8" cy="37.5" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 13: 0.9636</title><circle class="s3 ring" cx="160.2" cy="34.0" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 14: 0.9854</title><circle class="s3 ring" cx="167.6" cy="31.6" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 15: 0.9975</title><circle class="s3 ring" cx="175.0" cy="30.3" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 16: 0.9996</title><circle class="s3 ring" cx="182.3" cy="30.0" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 17: 0.9917</title><circle class="s3 ring" cx="189.7" cy="30.9" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 18: 0.9738</title><circle class="s3 ring" cx="197.1" cy="32.9" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 19: 0.9463</title><circle class="s3 ring" cx="204.5" cy="35.9" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 20: 0.9093</title><circle class="s3 ring" cx="211.9" cy="40.0" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 21: 0.8632</title><circle class="s3 ring" cx="219.3" cy="45.0" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 22: 0.8085</title><circle class="s3 ring" cx="226.7" cy="51.1" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 23: 0.7457</title><circle class="s3 ring" cx="234.1" cy="58.0" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 24: 0.6755</title><circle class="s3 ring" cx="241.5" cy="65.7" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 25: 0.5985</title><circle class="s3 ring" cx="248.9" cy="74.2" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 26: 0.5155</title><circle class="s3 ring" cx="256.3" cy="83.3" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 27: 0.4274</title><circle class="s3 ring" cx="263.7" cy="93.0" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 28: 0.335</title><circle class="s3 ring" cx="271.1" cy="103.2" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 29: 0.2392</title><circle class="s3 ring" cx="278.5" cy="113.7" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 30: 0.1411</title><circle class="s3 ring" cx="285.9" cy="124.5" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 31: 0.0416</title><circle class="s3 ring" cx="293.3" cy="135.4" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 32: -0.0584</title><circle class="s3 ring" cx="300.7" cy="146.4" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 33: -0.1577</title><circle class="s3 ring" cx="308.1" cy="157.3" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 34: -0.2555</title><circle class="s3 ring" cx="315.5" cy="168.1" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 35: -0.3508</title><circle class="s3 ring" cx="322.9" cy="178.6" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 36: -0.4425</title><circle class="s3 ring" cx="330.3" cy="188.7" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 37: -0.5298</title><circle class="s3 ring" cx="337.7" cy="198.3" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 38: -0.6119</title><circle class="s3 ring" cx="345.1" cy="207.3" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 39: -0.6878</title><circle class="s3 ring" cx="352.5" cy="215.7" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 40: -0.7568</title><circle class="s3 ring" cx="359.9" cy="223.2" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 41: -0.8183</title><circle class="s3 ring" cx="367.3" cy="230.0" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 42: -0.8716</title><circle class="s3 ring" cx="374.7" cy="235.9" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 43: -0.9162</title><circle class="s3 ring" cx="382.1" cy="240.8" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 44: -0.9516</title><circle class="s3 ring" cx="389.5" cy="244.7" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 45: -0.9775</title><circle class="s3 ring" cx="396.9" cy="247.5" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 46: -0.9937</title><circle class="s3 ring" cx="404.3" cy="249.3" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 47: -0.9999</title><circle class="s3 ring" cx="411.7" cy="250.0" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 48: -0.9962</title><circle class="s3 ring" cx="419.0" cy="249.6" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 49: -0.9825</title><circle class="s3 ring" cx="426.4" cy="248.1" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 50: -0.9589</title><circle class="s3 ring" cx="433.8" cy="245.5" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 51: -0.9258</title><circle class="s3 ring" cx="441.2" cy="241.8" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 52: -0.8835</title><circle class="s3 ring" cx="448.6" cy="237.2" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 53: -0.8323</title><circle class="s3 ring" cx="456.0" cy="231.6" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 54: -0.7728</title><circle class="s3 ring" cx="463.4" cy="225.0" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 55: -0.7055</title><circle class="s3 ring" cx="470.8" cy="217.6" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 56: -0.6313</title><circle class="s3 ring" cx="478.2" cy="209.4" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 57: -0.5507</title><circle class="s3 ring" cx="485.6" cy="200.6" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 58: -0.4646</title><circle class="s3 ring" cx="493.0" cy="191.1" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 59: -0.3739</title><circle class="s3 ring" cx="500.4" cy="181.1" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 60: -0.2794</title><circle class="s3 ring" cx="507.8" cy="170.7" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 61: -0.1822</title><circle class="s3 ring" cx="515.2" cy="160.0" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 62: -0.0831</title><circle class="s3 ring" cx="522.6" cy="149.1" r="5"/></g><g class="mark"><title>dim 128, turn 62.8, 63: 0.0168</title><circle class="s3 ring" cx="530.0" cy="138.2" r="5"/></g><line class="grid" x1="536.0" y1="43.4" x2="546.0" y2="43.4"/><rect class="s2" x="550.0" y="38.4" width="10" height="10" rx="2"/><text class="t-note" x="566.0" y="47.4" text-anchor="start">dim 64, turn 19.9: 0.8785</text><line class="grid" x1="536.0" y1="121.6" x2="546.0" y2="121.6"/><rect class="s1" x="550.0" y="116.6" width="10" height="10" rx="2"/><text class="t-note" x="566.0" y="125.6" text-anchor="start">dim 0, turn 6.3: 0.1674</text><line class="grid" x1="536.0" y1="138.2" x2="546.0" y2="138.6"/><rect class="s3" x="550.0" y="133.6" width="10" height="10" rx="2"/><text class="t-note" x="566.0" y="142.6" text-anchor="start">dim 128, turn 62.8: 0.0168</text><text class="t-tick" x="297.0" y="290.0" text-anchor="middle">position</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">value</text></svg><figcaption>Three dimensions of the position encoding over positions 0 to 63. Each is a sine wave with its own wavelength: 6.3, 19.9 and 62.8 positions. Low dimensions turn fast; high dimensions turn slowly.</figcaption></figure>

The wavelength of pair $$i$$ is $$2\pi \cdot 10000^{2i/d_{\text{model}}}$$:

```text
  wavelengths (positions per full turn) for i = 0, 1, 2, 32, 64, 128, 192, 255: 6.3, 6.5, 6.8, 19.9, 62.8, 628.3, 6,283.2, 60,611.5
  shortest 2*pi = 6.28; longest limit 10000*2*pi = 62,832
```

Every 64 pairs, the wavelength grows by a factor of 10: 6.3, 62.8, 628.3, 6,283.2. The last pair, $$i = 255$$, has 60,611.5, just under the limit of 62,832 that the paper names.

The released model stores the same numbers in a different order: first all 256 sines, then all 256 cosines. Our script put the paper's table in that order and compared:

```text
  max |paper formula (reordered) - model table| = 2.98e-08
```

The order of the dimensions does not matter to the model, because the first linear layer can learn any order. The values are the paper's formula.

### Why a shift is a rotation

Take one pair with the speed $$\omega = 1/10000^{2i/d_{\text{model}}}$$. At position $$pos$$ it holds $$(\sin \omega\, pos,\ \cos \omega\, pos)$$. The angle-sum rules of trigonometry give the pair at position $$pos + k$$:

$$
\begin{pmatrix} \sin \omega(pos+k) \\ \cos \omega(pos+k) \end{pmatrix}
=
\begin{pmatrix} \cos \omega k & \sin \omega k \\ -\sin \omega k & \cos \omega k \end{pmatrix}
\begin{pmatrix} \sin \omega\, pos \\ \cos \omega\, pos \end{pmatrix}
$$

The matrix in the middle depends on $$k$$ and $$\omega$$ but not on $$pos$$. It is a rotation by the angle $$\omega k$$. So "move $$k$$ places forward" is the same matrix at every position. This is the "linear function" of the paper. Our script applied this matrix with $$k = 5$$ to every pair and every position from 0 to 49:

```text
  PE(pos + 5) = rotation(k=5) applied to PE(pos), max error over pos 0..49 and all 256 pairs: 6.2e-15
```

The error is at the limit of 64-bit arithmetic: the rule is exact.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tf_clocks"></div><figcaption>Three of the 256 pairs as clock hands that move along the text. Walk from position 0 to 63 and watch each hand turn at its own speed. Then move two different positions by 5: the hands turn by the same angles at both, so the shift is one fixed rotation.</figcaption></figure>

A second consequence is useful for attention, which compares vectors with dot products. The dot product of two position vectors is $$\sum_i \cos(\omega_i k)$$, which depends only on the distance $$k$$:

```text
  dot product PE(pos) . PE(pos + k) for pos = 0, 7, 20, 40:
    k =  0:  256.00   256.00   256.00   256.00
    k =  1:  249.10   249.10   249.10   249.10
    k =  2:  231.73   231.73   231.73   231.73
    k =  5:  189.60   189.60   189.60   189.60
    k = 10:  173.79   173.79   173.79   173.79
    k = 20:  157.57   157.57   157.57   157.57
```

Each row has four equal numbers. The starting position does not matter; only the distance does. And the number falls as the distance grows, so near positions look more alike than far positions.

<figure class="fig"><svg viewBox="0 0 780 300" role="img" aria-label="The dot product of two position vectors depends only on how far apart they are. From position 0 and from position 3 the two curves lie on top of each other: 256 at offset 0, then 144.2 at offset 30 and 125.1 at offset 60."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="250.0" x2="580" y2="250.0"/><text class="t-tick" x="56.0" y="254.0" text-anchor="end">100</text><line class="grid" x1="64" y1="181.2" x2="580" y2="181.2"/><text class="t-tick" x="56.0" y="185.2" text-anchor="end">150</text><line class="grid" x1="64" y1="112.5" x2="580" y2="112.5"/><text class="t-tick" x="56.0" y="116.5" text-anchor="end">200</text><line class="grid" x1="64" y1="43.8" x2="580" y2="43.8"/><text class="t-tick" x="56.0" y="47.8" text-anchor="end">250</text><text class="t-tick" x="64.0" y="270.0" text-anchor="middle">0</text><text class="t-tick" x="151.5" y="270.0" text-anchor="middle">10</text><text class="t-tick" x="238.9" y="270.0" text-anchor="middle">20</text><text class="t-tick" x="326.4" y="270.0" text-anchor="middle">30</text><text class="t-tick" x="413.8" y="270.0" text-anchor="middle">40</text><text class="t-tick" x="501.3" y="270.0" text-anchor="middle">50</text><text class="t-tick" x="588.7" y="270.0" text-anchor="middle">60</text><line class="axis" x1="64" y1="250" x2="580" y2="250"/><polyline class="l1" points="64.0,35.5 72.7,45.0 81.5,68.9 90.2,96.3 99.0,117.1 107.7,126.8 116.5,128.7 125.2,129.2 134.0,133.2 142.7,140.7 151.5,148.5 160.2,153.3 168.9,154.5 177.7,154.6 186.4,156.4 195.2,160.5 203.9,165.4 212.7,168.8 221.4,169.9 230.2,169.9 238.9,170.8 247.7,173.5 256.4,177.0 265.2,179.7 273.9,180.8 282.6,180.8 291.4,181.3 300.1,183.1 308.9,185.9 317.6,188.2 326.4,189.3 335.1,189.3 343.9,189.6 352.6,190.9 361.4,193.1 370.1,195.1 378.8,196.2 387.6,196.3 396.3,196.4 405.1,197.3 413.8,199.1 422.6,201.0 431.3,202.0 440.1,202.2 448.8,202.2 457.6,202.8 466.3,204.3 475.1,206.0 483.8,207.1 492.5,207.3 501.3,207.3 510.0,207.7 518.8,208.9 527.5,210.4 536.3,211.5 545.0,211.8 553.8,211.7 562.5,212.0 571.3,213.0 580.0,214.4"/><g class="mark"><title>from position 0, 0: 256</title><circle class="s1 ring" cx="64.0" cy="35.5" r="5"/></g><g class="mark"><title>from position 0, 1: 249.1</title><circle class="s1 ring" cx="72.7" cy="45.0" r="5"/></g><g class="mark"><title>from position 0, 2: 231.73</title><circle class="s1 ring" cx="81.5" cy="68.9" r="5"/></g><g class="mark"><title>from position 0, 3: 211.75</title><circle class="s1 ring" cx="90.2" cy="96.3" r="5"/></g><g class="mark"><title>from position 0, 4: 196.69</title><circle class="s1 ring" cx="99.0" cy="117.1" r="5"/></g><g class="mark"><title>from position 0, 5: 189.6</title><circle class="s1 ring" cx="107.7" cy="126.8" r="5"/></g><g class="mark"><title>from position 0, 6: 188.25</title><circle class="s1 ring" cx="116.5" cy="128.7" r="5"/></g><g class="mark"><title>from position 0, 7: 187.86</title><circle class="s1 ring" cx="125.2" cy="129.2" r="5"/></g><g class="mark"><title>from position 0, 8: 184.97</title><circle class="s1 ring" cx="134.0" cy="133.2" r="5"/></g><g class="mark"><title>from position 0, 9: 179.46</title><circle class="s1 ring" cx="142.7" cy="140.7" r="5"/></g><g class="mark"><title>from position 0, 10: 173.79</title><circle class="s1 ring" cx="151.5" cy="148.5" r="5"/></g><g class="mark"><title>from position 0, 11: 170.35</title><circle class="s1 ring" cx="160.2" cy="153.3" r="5"/></g><g class="mark"><title>from position 0, 12: 169.45</title><circle class="s1 ring" cx="168.9" cy="154.5" r="5"/></g><g class="mark"><title>from position 0, 13: 169.35</title><circle class="s1 ring" cx="177.7" cy="154.6" r="5"/></g><g class="mark"><title>from position 0, 14: 168.06</title><circle class="s1 ring" cx="186.4" cy="156.4" r="5"/></g><g class="mark"><title>from position 0, 15: 165.06</title><circle class="s1 ring" cx="195.2" cy="160.5" r="5"/></g><g class="mark"><title>from position 0, 16: 161.53</title><circle class="s1 ring" cx="203.9" cy="165.4" r="5"/></g><g class="mark"><title>from position 0, 17: 159.08</title><circle class="s1 ring" cx="212.7" cy="168.8" r="5"/></g><g class="mark"><title>from position 0, 18: 158.28</title><circle class="s1 ring" cx="221.4" cy="169.9" r="5"/></g><g class="mark"><title>from position 0, 19: 158.25</title><circle class="s1 ring" cx="230.2" cy="169.9" r="5"/></g><g class="mark"><title>from position 0, 20: 157.57</title><circle class="s1 ring" cx="238.9" cy="170.8" r="5"/></g><g class="mark"><title>from position 0, 21: 155.64</title><circle class="s1 ring" cx="247.7" cy="173.5" r="5"/></g><g class="mark"><title>from position 0, 22: 153.09</title><circle class="s1 ring" cx="256.4" cy="177.0" r="5"/></g><g class="mark"><title>from position 0, 23: 151.11</title><circle class="s1 ring" cx="265.2" cy="179.7" r="5"/></g><g class="mark"><title>from position 0, 24: 150.34</title><circle class="s1 ring" cx="273.9" cy="180.8" r="5"/></g><g class="mark"><title>from position 0, 25: 150.3</title><circle class="s1 ring" cx="282.6" cy="180.8" r="5"/></g><g class="mark"><title>from position 0, 26: 149.95</title><circle class="s1 ring" cx="291.4" cy="181.3" r="5"/></g><g class="mark"><title>from position 0, 27: 148.62</title><circle class="s1 ring" cx="300.1" cy="183.1" r="5"/></g><g class="mark"><title>from position 0, 28: 146.64</title><circle class="s1 ring" cx="308.9" cy="185.9" r="5"/></g><g class="mark"><title>from position 0, 29: 144.94</title><circle class="s1 ring" cx="317.6" cy="188.2" r="5"/></g><g class="mark"><title>from position 0, 30: 144.17</title><circle class="s1 ring" cx="326.4" cy="189.3" r="5"/></g><g class="mark"><title>from position 0, 31: 144.12</title><circle class="s1 ring" cx="335.1" cy="189.3" r="5"/></g><g class="mark"><title>from position 0, 32: 143.95</title><circle class="s1 ring" cx="343.9" cy="189.6" r="5"/></g><g class="mark"><title>from position 0, 33: 143</title><circle class="s1 ring" cx="352.6" cy="190.9" r="5"/></g><g class="mark"><title>from position 0, 34: 141.41</title><circle class="s1 ring" cx="361.4" cy="193.1" r="5"/></g><g class="mark"><title>from position 0, 35: 139.91</title><circle class="s1 ring" cx="370.1" cy="195.1" r="5"/></g><g class="mark"><title>from position 0, 36: 139.14</title><circle class="s1 ring" cx="378.8" cy="196.2" r="5"/></g><g class="mark"><title>from position 0, 37: 139.05</title><circle class="s1 ring" cx="387.6" cy="196.3" r="5"/></g><g class="mark"><title>from position 0, 38: 138.99</title><circle class="s1 ring" cx="396.3" cy="196.4" r="5"/></g><g class="mark"><title>from position 0, 39: 138.33</title><circle class="s1 ring" cx="405.1" cy="197.3" r="5"/></g><g class="mark"><title>from position 0, 40: 137.03</title><circle class="s1 ring" cx="413.8" cy="199.1" r="5"/></g><g class="mark"><title>from position 0, 41: 135.67</title><circle class="s1 ring" cx="422.6" cy="201.0" r="5"/></g><g class="mark"><title>from position 0, 42: 134.89</title><circle class="s1 ring" cx="431.3" cy="202.0" r="5"/></g><g class="mark"><title>from position 0, 43: 134.76</title><circle class="s1 ring" cx="440.1" cy="202.2" r="5"/></g><g class="mark"><title>from position 0, 44: 134.77</title><circle class="s1 ring" cx="448.8" cy="202.2" r="5"/></g><g class="mark"><title>from position 0, 45: 134.31</title><circle class="s1 ring" cx="457.6" cy="202.8" r="5"/></g><g class="mark"><title>from position 0, 46: 133.24</title><circle class="s1 ring" cx="466.3" cy="204.3" r="5"/></g><g class="mark"><title>from position 0, 47: 132.01</title><circle class="s1 ring" cx="475.1" cy="206.0" r="5"/></g><g class="mark"><title>from position 0, 48: 131.22</title><circle class="s1 ring" cx="483.8" cy="207.1" r="5"/></g><g class="mark"><title>from position 0, 49: 131.04</title><circle class="s1 ring" cx="492.5" cy="207.3" r="5"/></g><g class="mark"><title>from position 0, 50: 131.09</title><circle class="s1 ring" cx="501.3" cy="207.3" r="5"/></g><g class="mark"><title>from position 0, 51: 130.79</title><circle class="s1 ring" cx="510.0" cy="207.7" r="5"/></g><g class="mark"><title>from position 0, 52: 129.92</title><circle class="s1 ring" cx="518.8" cy="208.9" r="5"/></g><g class="mark"><title>from position 0, 53: 128.79</title><circle class="s1 ring" cx="527.5" cy="210.4" r="5"/></g><g class="mark"><title>from position 0, 54: 127.99</title><circle class="s1 ring" cx="536.3" cy="211.5" r="5"/></g><g class="mark"><title>from position 0, 55: 127.76</title><circle class="s1 ring" cx="545.0" cy="211.8" r="5"/></g><g class="mark"><title>from position 0, 56: 127.83</title><circle class="s1 ring" cx="553.8" cy="211.7" r="5"/></g><g class="mark"><title>from position 0, 57: 127.66</title><circle class="s1 ring" cx="562.5" cy="212.0" r="5"/></g><g class="mark"><title>from position 0, 58: 126.94</title><circle class="s1 ring" cx="571.3" cy="213.0" r="5"/></g><g class="mark"><title>from position 0, 59: 125.92</title><circle class="s1 ring" cx="580.0" cy="214.4" r="5"/></g><polyline class="l2" points="64.0,35.5 72.7,45.0 81.5,68.9 90.2,96.3 99.0,117.1 107.7,126.8 116.5,128.7 125.2,129.2 134.0,133.2 142.7,140.7 151.5,148.5 160.2,153.3 168.9,154.5 177.7,154.6 186.4,156.4 195.2,160.5 203.9,165.4 212.7,168.8 221.4,169.9 230.2,169.9 238.9,170.8 247.7,173.5 256.4,177.0 265.2,179.7 273.9,180.8 282.6,180.8 291.4,181.3 300.1,183.1 308.9,185.9 317.6,188.2 326.4,189.3 335.1,189.3 343.9,189.6 352.6,190.9 361.4,193.1 370.1,195.1 378.8,196.2 387.6,196.3 396.3,196.4 405.1,197.3 413.8,199.1 422.6,201.0 431.3,202.0 440.1,202.2 448.8,202.2 457.6,202.8 466.3,204.3 475.1,206.0 483.8,207.1 492.5,207.3 501.3,207.3 510.0,207.7 518.8,208.9 527.5,210.4 536.3,211.5 545.0,211.8 553.8,211.7 562.5,212.0 571.3,213.0 580.0,214.4"/><g class="mark"><title>from position 3, 0: 256</title><circle class="s2 ring" cx="64.0" cy="35.5" r="5"/></g><g class="mark"><title>from position 3, 1: 249.1</title><circle class="s2 ring" cx="72.7" cy="45.0" r="5"/></g><g class="mark"><title>from position 3, 2: 231.73</title><circle class="s2 ring" cx="81.5" cy="68.9" r="5"/></g><g class="mark"><title>from position 3, 3: 211.75</title><circle class="s2 ring" cx="90.2" cy="96.3" r="5"/></g><g class="mark"><title>from position 3, 4: 196.69</title><circle class="s2 ring" cx="99.0" cy="117.1" r="5"/></g><g class="mark"><title>from position 3, 5: 189.6</title><circle class="s2 ring" cx="107.7" cy="126.8" r="5"/></g><g class="mark"><title>from position 3, 6: 188.25</title><circle class="s2 ring" cx="116.5" cy="128.7" r="5"/></g><g class="mark"><title>from position 3, 7: 187.86</title><circle class="s2 ring" cx="125.2" cy="129.2" r="5"/></g><g class="mark"><title>from position 3, 8: 184.97</title><circle class="s2 ring" cx="134.0" cy="133.2" r="5"/></g><g class="mark"><title>from position 3, 9: 179.46</title><circle class="s2 ring" cx="142.7" cy="140.7" r="5"/></g><g class="mark"><title>from position 3, 10: 173.79</title><circle class="s2 ring" cx="151.5" cy="148.5" r="5"/></g><g class="mark"><title>from position 3, 11: 170.35</title><circle class="s2 ring" cx="160.2" cy="153.3" r="5"/></g><g class="mark"><title>from position 3, 12: 169.45</title><circle class="s2 ring" cx="168.9" cy="154.5" r="5"/></g><g class="mark"><title>from position 3, 13: 169.35</title><circle class="s2 ring" cx="177.7" cy="154.6" r="5"/></g><g class="mark"><title>from position 3, 14: 168.06</title><circle class="s2 ring" cx="186.4" cy="156.4" r="5"/></g><g class="mark"><title>from position 3, 15: 165.06</title><circle class="s2 ring" cx="195.2" cy="160.5" r="5"/></g><g class="mark"><title>from position 3, 16: 161.53</title><circle class="s2 ring" cx="203.9" cy="165.4" r="5"/></g><g class="mark"><title>from position 3, 17: 159.08</title><circle class="s2 ring" cx="212.7" cy="168.8" r="5"/></g><g class="mark"><title>from position 3, 18: 158.28</title><circle class="s2 ring" cx="221.4" cy="169.9" r="5"/></g><g class="mark"><title>from position 3, 19: 158.25</title><circle class="s2 ring" cx="230.2" cy="169.9" r="5"/></g><g class="mark"><title>from position 3, 20: 157.57</title><circle class="s2 ring" cx="238.9" cy="170.8" r="5"/></g><g class="mark"><title>from position 3, 21: 155.64</title><circle class="s2 ring" cx="247.7" cy="173.5" r="5"/></g><g class="mark"><title>from position 3, 22: 153.09</title><circle class="s2 ring" cx="256.4" cy="177.0" r="5"/></g><g class="mark"><title>from position 3, 23: 151.11</title><circle class="s2 ring" cx="265.2" cy="179.7" r="5"/></g><g class="mark"><title>from position 3, 24: 150.34</title><circle class="s2 ring" cx="273.9" cy="180.8" r="5"/></g><g class="mark"><title>from position 3, 25: 150.3</title><circle class="s2 ring" cx="282.6" cy="180.8" r="5"/></g><g class="mark"><title>from position 3, 26: 149.95</title><circle class="s2 ring" cx="291.4" cy="181.3" r="5"/></g><g class="mark"><title>from position 3, 27: 148.62</title><circle class="s2 ring" cx="300.1" cy="183.1" r="5"/></g><g class="mark"><title>from position 3, 28: 146.64</title><circle class="s2 ring" cx="308.9" cy="185.9" r="5"/></g><g class="mark"><title>from position 3, 29: 144.94</title><circle class="s2 ring" cx="317.6" cy="188.2" r="5"/></g><g class="mark"><title>from position 3, 30: 144.17</title><circle class="s2 ring" cx="326.4" cy="189.3" r="5"/></g><g class="mark"><title>from position 3, 31: 144.12</title><circle class="s2 ring" cx="335.1" cy="189.3" r="5"/></g><g class="mark"><title>from position 3, 32: 143.95</title><circle class="s2 ring" cx="343.9" cy="189.6" r="5"/></g><g class="mark"><title>from position 3, 33: 143</title><circle class="s2 ring" cx="352.6" cy="190.9" r="5"/></g><g class="mark"><title>from position 3, 34: 141.41</title><circle class="s2 ring" cx="361.4" cy="193.1" r="5"/></g><g class="mark"><title>from position 3, 35: 139.91</title><circle class="s2 ring" cx="370.1" cy="195.1" r="5"/></g><g class="mark"><title>from position 3, 36: 139.14</title><circle class="s2 ring" cx="378.8" cy="196.2" r="5"/></g><g class="mark"><title>from position 3, 37: 139.05</title><circle class="s2 ring" cx="387.6" cy="196.3" r="5"/></g><g class="mark"><title>from position 3, 38: 138.99</title><circle class="s2 ring" cx="396.3" cy="196.4" r="5"/></g><g class="mark"><title>from position 3, 39: 138.33</title><circle class="s2 ring" cx="405.1" cy="197.3" r="5"/></g><g class="mark"><title>from position 3, 40: 137.03</title><circle class="s2 ring" cx="413.8" cy="199.1" r="5"/></g><g class="mark"><title>from position 3, 41: 135.67</title><circle class="s2 ring" cx="422.6" cy="201.0" r="5"/></g><g class="mark"><title>from position 3, 42: 134.89</title><circle class="s2 ring" cx="431.3" cy="202.0" r="5"/></g><g class="mark"><title>from position 3, 43: 134.76</title><circle class="s2 ring" cx="440.1" cy="202.2" r="5"/></g><g class="mark"><title>from position 3, 44: 134.77</title><circle class="s2 ring" cx="448.8" cy="202.2" r="5"/></g><g class="mark"><title>from position 3, 45: 134.31</title><circle class="s2 ring" cx="457.6" cy="202.8" r="5"/></g><g class="mark"><title>from position 3, 46: 133.24</title><circle class="s2 ring" cx="466.3" cy="204.3" r="5"/></g><g class="mark"><title>from position 3, 47: 132.01</title><circle class="s2 ring" cx="475.1" cy="206.0" r="5"/></g><g class="mark"><title>from position 3, 48: 131.22</title><circle class="s2 ring" cx="483.8" cy="207.1" r="5"/></g><g class="mark"><title>from position 3, 49: 131.04</title><circle class="s2 ring" cx="492.5" cy="207.3" r="5"/></g><g class="mark"><title>from position 3, 50: 131.09</title><circle class="s2 ring" cx="501.3" cy="207.3" r="5"/></g><g class="mark"><title>from position 3, 51: 130.79</title><circle class="s2 ring" cx="510.0" cy="207.7" r="5"/></g><g class="mark"><title>from position 3, 52: 129.92</title><circle class="s2 ring" cx="518.8" cy="208.9" r="5"/></g><g class="mark"><title>from position 3, 53: 128.79</title><circle class="s2 ring" cx="527.5" cy="210.4" r="5"/></g><g class="mark"><title>from position 3, 54: 127.99</title><circle class="s2 ring" cx="536.3" cy="211.5" r="5"/></g><g class="mark"><title>from position 3, 55: 127.76</title><circle class="s2 ring" cx="545.0" cy="211.8" r="5"/></g><g class="mark"><title>from position 3, 56: 127.83</title><circle class="s2 ring" cx="553.8" cy="211.7" r="5"/></g><g class="mark"><title>from position 3, 57: 127.66</title><circle class="s2 ring" cx="562.5" cy="212.0" r="5"/></g><g class="mark"><title>from position 3, 58: 126.94</title><circle class="s2 ring" cx="571.3" cy="213.0" r="5"/></g><g class="mark"><title>from position 3, 59: 125.92</title><circle class="s2 ring" cx="580.0" cy="214.4" r="5"/></g><line class="grid" x1="586.0" y1="214.4" x2="596.0" y2="214.4"/><rect class="s1" x="600.0" y="209.4" width="10" height="10" rx="2"/><text class="t-note" x="616.0" y="218.4" text-anchor="start">from position 0: 125.92</text><line class="grid" x1="586.0" y1="214.4" x2="596.0" y2="231.4"/><rect class="s2" x="600.0" y="226.4" width="10" height="10" rx="2"/><text class="t-note" x="616.0" y="235.4" text-anchor="start">from position 3: 125.92</text><text class="t-tick" x="322.0" y="290.0" text-anchor="middle">offset k</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">PE(pos) · PE(pos + k)</text></svg><figcaption>The dot product of two position vectors against their distance k. The curves from position 0 and from position 3 are the same: the dot product depends only on the distance.</figcaption></figure>

### The position encoding in code

Our first script filled the table above with two loops, one value at a time. Real code computes the whole table at once. Here is our **Method 1**, in the paper's order:

```python
def positional_encoding(n_pos, d_model):
    """Method 1: the formula of §3.5, in the paper's order (sin in even dimensions, cos in odd ones)."""
    pos = torch.arange(n_pos, dtype=torch.float64).unsqueeze(1)          # (n_pos, 1): 0, 1, 2, ...
    i = torch.arange(d_model // 2, dtype=torch.float64).unsqueeze(0)     # (1, 256): pair number i
    angle = pos / 10000 ** (2 * i / d_model)                             # (n_pos, 256): one angle per pair
    PE = torch.zeros(n_pos, d_model, dtype=torch.float64)
    PE[:, 0::2] = torch.sin(angle)                                       # dimensions 0, 2, 4, ...
    PE[:, 1::2] = torch.cos(angle)                                       # dimensions 1, 3, 5, ...
    return PE
```

The trick is in the two `unsqueeze` calls. `pos` becomes a column of the shape (12, 1), and `i` becomes a row of the shape (1, 256). Broadcasting turns `pos / 10000 ** (2 * i / d_model)` into a full table of the shape (12, 256): one angle for each position and each pair. Then `0::2` means "every second column, from column 0", and `1::2` "every second column, from column 1". So the sines go into the even dimensions and the cosines into the odd ones.

**Method 2** is the model's frozen table. We also build Marian's order, all sines first, and add the positions to our embeddings:

```python
with torch.no_grad():
    PE = positional_encoding(n, d_model)                                 # (12, 512)
    PE_marian = torch.cat([PE[:, 0::2], PE[:, 1::2]], dim=1)             # Marian: all 256 sines, then all 256 cosines
    PE_lib = enc.embed_positions(ids.shape)                              # Method 2: the model's frozen table
log('')
log('== 2. sinusoidal position encoding')
log(f'  PE {tuple(PE.shape)}; position 1, dims 0-3: {[round(v, 4) for v in PE[1, :4].tolist()]}')
log(f'  max |our formula (paper order) - model table| = {diff(PE.float(), PE_lib):.2f}  (different order)')
log(f'  max |our formula (sines first) - model table| = {diff(PE_marian.float(), PE_lib):.2e}')
with torch.no_grad():
    x0 = x_ours + PE_marian.float()                                      # (1, 12, 512): the input of layer 1
    eo = enc(input_ids=ids, output_hidden_states=True)
```

```text
== 2. sinusoidal position encoding
  PE (12, 512); position 1, dims 0-3: [0.8415, 0.5403, 0.8219, 0.5697]
  max |our formula (paper order) - model table| = 2.00  (different order)
  max |our formula (sines first) - model table| = 0.00e+00
  input of layer 1 = embedding + PE (1, 12, 512); max |ours - library| = 0.00e+00
```

In the paper's order, our table differs from the model's by 2.00. That is the largest possible gap between two numbers from -1 to 1. In Marian's order, the difference is exactly 0. This is a real trap for a learner who loads released weights into their own code. Both orders are correct versions of §3.5, but a trained model only works with the order that it learned. The last line shows that embedding plus position, by our code, is exactly the input of the library's layer 1.

> [!PAPER] · §3.5
> [![The last paragraph of Section 3.5, with nearly identical results and extrapolate to sequence lengths longer highlighted](/img/papers/transformer/p2-pe-3.png)](/img/papers/transformer/p2-pe-3.png)
>
> **What it says:** the team also tried "learned positional embeddings" and got "nearly identical results" (Table 3, row E). They chose the sine version because "it may allow the model to extrapolate to sequence lengths longer than the ones encountered during training".
>
> **What it means:**
>
> The other choice is a learned table, like the word embedding: one row of 512 free numbers for each position. Training fills the rows. It worked just as well, which tells us that the exact form of the label is not critical. The model mostly needs some distinct label for each position.
>
> The sine version has one advantage in theory. A learned table has rows only for the positions seen in training; a sentence longer than that has no label. The formula gives a value for any position, even position 10,000. Note the word "may": the paper does not test this claim. [Part 6](part-6-results-and-impact.md) reads row E of Table 3.

## One encoder layer from our own pieces

We now have every block of the encoder except attention. [Part 3](part-3-attention.md) explains attention line by line. Here we only need a working version, so that we can build a full layer. The comments give the shapes for our 12 tokens:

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

The only new idea for this part is the shape (1, 8, 12, 64). The 512 numbers of each token are cut into 8 heads of 64 numbers, and each head computes its own 12 × 12 table of scores. At the end, the 8 heads are put side by side again, back to 512 numbers.

```text
== 5. multi-head self-attention (shapes; Part 3 explains the formula)
  x (1, 12, 512) -> Q, K, V (1, 12, 512) -> 8 heads (1, 8, 12, 64) -> scores (1, 8, 12, 12) -> output (1, 12, 512)
  max |ours - library attention| = 1.43e-06
```

Now the whole layer is two calls of our residual wrapper. The first wraps attention, and the second wraps the feed-forward network. Each sub-layer has its own layer norm, with its own $$\gamma$$ and $$\beta$$:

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

The first line puts numbers on the residual idea. The vector of "cat" has a length of 18.9, and attention adds a change of length 3.7. So the layer edits the vector, it does not replace it. After the layer norm, the length is 22.6, which is $$\sqrt{512}$$. A vector of 512 numbers with mean 0 and standard deviation 1 always has this length. Our full layer equals the Marian layer to $$2 \times 10^{-6}$$.

### The whole encoder

The encoder is our layer six times, each time with the weights of the next Marian layer. The input is our embedding plus our position table:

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

The difference stays near $$2 \times 10^{-6}$$ after every layer: it does not grow. So our six functions, about 50 lines in all, are the encoder of a released translation model. The only things that we took from the library are the trained numbers. [Part 7](part-7-build-it-from-scratch.md) puts the whole model, encoder and decoder, into one file of this kind.

### What goes wrong when one detail is missing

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

The cosine compares each wrong vector with the right one: 1 would mean "same direction". Without the $$\sqrt{d_{\text{model}}}$$ scale, the mean cosine falls to 0.113: the encoder output has almost nothing in common with the right one. The word vectors are a whisper next to the positions, as the section on the scale predicted, so the encoder mostly sees positions.

The last two lines give the same decoder both versions of $$z$$. From our correct $$z$$, it writes the correct German sentence. From the unscaled $$z$$, it writes nonsense. One missing multiplication breaks the translation completely.

The other two rows are smaller, but they are still bugs. The wrong order of sines and cosines gives a mean cosine of 0.776. Without positions, it is 0.641, and the model sees a bag of words. None of these bugs gives an error message. The only safe test is the one that we used all through this part: compare your numbers with a trusted model.

## What our model cannot show

MarianMT has the paper's shapes and the paper's order of operations, and it shares one table across its three jobs. But it is not the paper's model. It was trained on other data, with a larger vocabulary, and it uses swish where the paper uses ReLU. Its weights tell us how the design works; they do not tell us what the paper's own weights looked like. We report no translation scores of our own.

> [!TAKEAWAYS] Key takeaways
> - **Two halves.** The encoder reads the whole input and writes one vector of 512 numbers per token ($$z$$). The decoder writes the output one token at a time, reading $$z$$ and its own earlier tokens.
> - **Six identical layers on each side,** each with its own weights. An encoder layer has two sub-layers (self-attention, feed-forward); a decoder layer has three (masked self-attention, attention over $$z$$, feed-forward).
> - **Add, then normalize.** Each sub-layer output is $$\text{LayerNorm}(x + \text{Sublayer}(x))$$. The residual path keeps the input; the layer norm resets each vector to mean 0 and standard deviation 1. We rebuilt layer 1 of the released model by hand with an exact match.
> - **The feed-forward network works on each token alone:** 512 to 2048 to 512 with a ReLU. It holds two thirds of the weights of an encoder layer (2,099,712 of 3,152,384).
> - **One table, three jobs.** In our model, the same 58,101 × 512 matrix is the encoder embedding, the decoder embedding and the output layer. This saves about 59.5 million numbers.
> - **The $$\sqrt{512} = 22.63$$ scale** lifts the small embedding rows (median length 1.08) above the position vectors (length 16).
> - **Without positions, attention sees a bag of words.** Swapping two tokens only swapped the outputs.
> - **The position encoding is a clock with 256 hands,** with wavelengths from 6.3 to about 60,612 positions. A shift by $$k$$ is a fixed rotation, and the dot product of two positions depends only on their distance.
> - **Every block fits in a few lines of our own code.** Our embedding, position table, layer norm, feed-forward network and attention, stacked six times, gave the library's encoder output to $$1.43 \times 10^{-6}$$.
> - **Small details are not optional.** Without the $$\sqrt{d_{\text{model}}}$$ scale, the encoder output had a mean cosine of 0.113 with the right one, and the decoder wrote nonsense. None of these bugs gives an error message.

**Next, in Part 3:** attention itself. The scaled dot-product formula, why it divides by $$\sqrt{d_k}$$, the 8 heads and the mask of the decoder.

<details>
<summary>Run it yourself</summary>

The script [`code/papers/transformer/tx_part2.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/transformer/tx_part2.py) loads the released English to German model, counts its weights and translates one sentence. It rebuilds encoder layer 1 by hand, tests the feed-forward network token by token and checks the shared table. It also computes the position encoding from the formula and tests the rotation rule. The second script, [`tx_part2_scratch.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/transformer/tx_part2_scratch.py), holds all the code blocks of this page. Every number of this part is in `results/part2_stdout.txt` and `results/part2_scratch_stdout.txt`.

```bash
pip install torch transformers sentencepiece
python tx_part2.py           # uses Helsinki-NLP/opus-mt-en-de (about 300 MB), CPU, a few seconds
python tx_part2_scratch.py   # every block by hand against the library, the full encoder and the usual mistakes
```

<figure><img src="/img/papers/transformer/part2-run.png" alt="Terminal output of tx_part2.py: the configuration and weight counts, the translation of one sentence, the shapes through the encoder, layer 1 rebuilt by hand, the feed-forward and shared-table checks, and the position encoding table" loading="lazy" /><figcaption>The first part of the output of tx_part2.py, as it ran for this article.</figcaption></figure>

</details>

## The paper and the code

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) (NeurIPS 2017) · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [our scripts for this part](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)
