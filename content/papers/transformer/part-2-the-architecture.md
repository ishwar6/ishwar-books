---
title: "The Architecture: Two Halves and Six Layers"
description: "The one picture of the whole model, box by box: an encoder that reads, a decoder that writes, and the same layer six times on each side. With the shapes of one real sentence."
part: 2.1
covers: "§3, Figure 1, §3.1"
date: 2026-10-18
tags: [transformer, attention, architecture, positional-encoding, nlp]
---

Open the case of a strange machine and you see wires and boxes everywhere. It gets easy when someone tells you that one box is used twelve times.

The Transformer is such a machine. It has two halves, and each half is the same kind of layer, six times. This page reads the one picture that shows it all, Figure 1, and names every box. To keep it concrete, we send one English sentence through a released English-to-German Transformer and watch the shapes.

## An encoder and a decoder {§3}

> [!PAPER] · §3
> [![The first paragraph of Section 3, with encoder-decoder structure, continuous representations z, one element at a time and auto-regressive highlighted](/img/papers/transformer/p2-encoder-decoder.png)](/img/papers/transformer/p2-encoder-decoder.png)
>
> **What it says:** most strong translation models "have an encoder-decoder structure". The encoder maps the input symbols to "continuous representations z = (z1, ..., zn)". The decoder then makes the output "one element at a time", and it is "auto-regressive".
>
> **What it means:**
>
> Think of a human interpreter. First the interpreter listens to the whole English sentence and understands it. Then comes the German sentence, one word after the other. The encoder is the listening half. The decoder is the speaking half.
>
> The "continuous representations" are the understanding. For each input word, the encoder writes one list of numbers, a vector. So a sentence of 12 tokens becomes 12 vectors. The paper calls this set $$z$$. The decoder can look at all of $$z$$ at any time, as the interpreter can think back to any part of the sentence.
>
> "Auto-regressive" says how the speaking works. To choose word 5, the decoder reads $$z$$ and also the 4 words it already said. Then word 5 joins the input for word 6. The Transformer keeps this outer design from [the older models](tr-encoder-decoder-and-the-bottleneck.md). What it changes is what is inside each half.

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
> Notice what is missing. There is no loop and no arrow from one word to the next word. Each yellow "Add & Norm" box has a second arrow that goes around the block below it. These two facts shape the whole design.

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
> A useful way to see it: attention is a meeting where everyone listens to everyone. The point-wise layer is the time after the meeting, where each person thinks alone about what they heard. The encoder alternates meeting and thinking, six times. A decoder layer has two meetings before each thinking: one among the German words, and one with the English side.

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
> The formula $$\text{LayerNorm}(x + \text{Sublayer}(x))$$ is the "Add & Norm" box of Figure 1. The sub-layer does not replace its input. It computes a change, and the model adds that change to the input. Then a layer norm puts the numbers back into a standard range. [The next page](tr-residual-connections-and-layer-norm.md) explains both steps.
>
> The last sentence is a rule that makes the additions possible. You can add two vectors only if they have the same length. So every sub-layer, and the embedding too, must give vectors of exactly 512 numbers. The paper calls this number $$d_{\text{model}}$$.

> [!DEFINITION] Layer and sub-layer
> A **layer** is one copy of the grey box of Figure 1. A **sub-layer** is one block inside it, such as attention or the feed-forward network. Each sub-layer is wrapped in an Add & Norm. An encoder layer has two sub-layers; a decoder layer has three.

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

On the next pages, we write each block of this layer as our own short Python function, next to the library's version. Then we [stack our functions into a full encoder](tr-an-encoder-layer-checked.md) and compare its $$z$$ with the library's $$z$$. That code starts from the same sentence and turns it into a tensor of token ids:

```text
sentence: The cat sat on the mat because it was tired.
ids (1, 12): [36, 12064, 10369, 32, 4, 19160, 433, 56, 58, 15871, 3, 0]
```

The shape (1, 12) means one sentence of 12 token ids. Keep the number 12 in mind. It is $$n$$, the length of the sentence, in every shape of these pages.

## The decoder stack {§3.1}

> [!PAPER] · §3.1
> [![The Decoder paragraph of Section 3.1, with inserts a third sub-layer, over the output of the encoder stack, prevent positions from attending to subsequent positions and offset by one position highlighted](/img/papers/transformer/p2-decoder.png)](/img/papers/transformer/p2-decoder.png)
>
> **What it says:** the decoder is also "a stack of N = 6 identical layers". It "inserts a third sub-layer" that attends "over the output of the encoder stack". Its self-attention is changed "to prevent positions from attending to subsequent positions", and the output embeddings are "offset by one position".
>
> **What it means:**
>
> The decoder layer has the same two sub-layers as the encoder layer, plus one in the middle. That middle sub-layer is the bridge of Figure 1. Its questions come from the German side, and its answers come from the 12 English vectors of $$z$$. Our script counts its cost: a decoder layer has 1,051,648 more weights than an encoder layer. That is one more attention block (1,050,624) and its layer norm (1,024).
>
> The two last phrases solve one problem. In training, the model sees the whole German sentence at once, to train all positions in parallel. But at position 5, it must not read word 5 or any later word. That would be cheating, and in real use those words do not exist yet. So the self-attention of the decoder hides all later positions. [A later page](tr-three-uses-of-attention.md#the-mask-no-looking-ahead) shows this mask in detail.
>
> "Offset by one position" is the other half of the trick. The decoder input is the German sentence moved one step to the right, with a start token in front. So at each position, the model reads the words before it and predicts the word at that position.

Our model shows the shift. The decoder starts from a start token, which is `<pad>` in MarianMT, and the output ends with `</s>`:

```text
  output tokens: <pad> ▁Die ▁Katze ▁saß ▁auf ▁der ▁Matt e , ▁weil ▁sie ▁müde ▁war . </s>
```

From `<pad>`, the model predicted `▁Die`. From `<pad> ▁Die`, it predicted `▁Katze`, and so on. The word "Matte" became two tokens, `▁Matt` and `e`, because the vocabulary has no single token for it.

Count the lengths. The line shows 15 tokens. The decoder reads the first 14, from `<pad>` to the full stop. It predicts the last 14, from `▁Die` to `</s>`. So the German side has 14 positions, and the English side has 12.

> [!TIP] Try it yourself
> A sentence has 20 tokens. What is the shape of the encoder output for one sentence? And for a batch of 32 such sentences?
>
> <details><summary>Show the answer</summary>
>
> (1, 20, 512), and (32, 20, 512). The number of tokens changes, the 512 does not.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Two halves.** The encoder reads the whole input and writes one vector of 512 numbers for each token. The decoder writes the output one token at a time.
> - **Six layers on each side,** each with its own weights. In the encoder, the shape (12 tokens, 512 numbers) never changes on the way.
> - **An encoder layer has two sub-layers:** attention, then a small network for each token. A decoder layer has one more, which reads the English side.
> - **The decoder may not look ahead.** Its input is the German sentence moved one step to the right, and a mask hides the later words.

## Check yourself

<details><summary>The six layers are "identical". Do they have the same weights?</summary>

No. They have the same design, and each one has its own learned numbers.

</details>

<details><summary>Where does the German side read the English side?</summary>

In the middle sub-layer of each decoder layer. Its questions come from the German side, its answers from the encoder output.

</details>

<details><summary>Why must every sub-layer give vectors of exactly 512 numbers?</summary>

Its output is added to its input, and you can add two vectors only if they have the same length.

</details>

**Next:** what the second arrow around each box does, and [what "Add & Norm" means](tr-residual-connections-and-layer-norm.md).

## The paper and the code

`tx_part2.py` prints the shapes and the weight counts.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) (NeurIPS 2017), §3 and §3.1 · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [the released model](https://huggingface.co/Helsinki-NLP/opus-mt-en-de) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

